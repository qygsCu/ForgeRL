"""Offline sampled-answer -> real reward -> GRPO update -> model export verification."""

import argparse
import json
import tempfile
from pathlib import Path
from typing import cast
from uuid import uuid4

import torch
from check_logprobs import assemble
from forgerl_pytorch_trainer import PyTorchTrainer, response_logprobs

from forgerl.config.models import PluginSelection
from forgerl.runtime.discovery import discover_plugins
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.rewards import compute_rewards
from forgerl.runtime.rollouts import generate_with_retries
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import (
    AlgorithmPlugin,
    GenerateRequest,
    PluginContext,
    PluginKind,
    RewardSample,
    RolloutBackend,
    TrainerBackend,
)


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-path", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    registry = discover_plugins()
    tokenizer = AutoTokenizer.from_pretrained(args.weights_path, local_files_only=True)

    def select(kind: PluginKind, name: str, options: dict):
        descriptor = registry.get(kind, name)
        config = validate_plugin_options(
            PluginSelection(plugin=name, options=options), kind=kind, registry=registry
        )
        return managed_plugin(descriptor, PluginContext(config))

    tasks = [
        ("0+0=", "0"),
        ("1-1=", "0"),
        ("1+0=", "1"),
        ("2-1=", "1"),
    ]
    selected = None
    attempts = 0
    observations = []
    with (
        select(
            PluginKind.ROLLOUT,
            "huggingface",
            {
                "weights_path": args.weights_path,
                "policy_version": 0,
                "max_new_tokens": 1,
                "batch_size": 4,
            },
        ) as backend,
        select(PluginKind.REWARD, "math_reward", {"match_mode": "strict"}) as scorer,
    ):
        for attempt, (prompt, reference) in enumerate(tasks):
            # Raw short completions avoid spending the single-token budget on
            # chat formatting. The tokenizer remains owned by this caller.
            tokens = tokenizer.encode(prompt, add_special_tokens=True)
            requests = [GenerateRequest(f"q{attempt}/s{i}", tuple(tokens)) for i in range(4)]
            generation = generate_with_retries(
                cast(RolloutBackend, backend), requests, expected_policy_version=0
            )
            samples = [
                RewardSample(
                    result.request_id,
                    tokenizer.decode(list(result.response_ids), skip_special_tokens=True),
                    reference,
                )
                for result in generation.results
            ]
            rewards = compute_rewards(scorer, samples, plugin_name="math_reward")
            scores = [rewards.results[request.request_id].reward for request in requests]
            observation = {
                "prompt": prompt,
                "responses": [sample.response for sample in samples],
                "scores": scores,
            }
            observations.append(observation)
            print(json.dumps(observation), flush=True)
            attempts += 1
            if len(set(scores)) > 1:
                selected = requests, generation, samples, scores
                break
    if selected is None:
        failed = args.output.with_name(args.output.stem + f"-failed-{uuid4().hex[:8]}.json")
        failed.write_text(json.dumps(observations, indent=2) + "\n", encoding="utf-8")
        raise RuntimeError("No group with varied real rewards; no effective update claimed")
    requests, generation, samples, scores = selected
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    batch = assemble(requests, generation, pad)
    # assemble is a scoring-free diagnostic helper. Here all four requests share
    # one Prompt; attach the actual reward report before training admission.
    batch.group_ids.zero_()
    batch.sequence_rewards = torch.tensor(scores, dtype=torch.float32)
    batch.validate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trainer-export-", dir=args.output.parent) as temp:
        export = Path(temp) / "current-model"
        with (
            select(
                PluginKind.TRAINER,
                "pytorch",
                {
                    "weights_path": args.weights_path,
                    "learning_rate": 1e-4,
                },
            ) as plugin,
            select(PluginKind.ALGORITHM, "grpo", {"kl_coef": 0.01}) as algorithm,
        ):
            trainer = cast(PyTorchTrainer, plugin)
            with torch.no_grad():
                before = trainer.compute_logprobs(batch)
            frozen = trainer.compute_reference_logprobs(batch)
            mask = batch.response_mask
            torch.testing.assert_close(before[mask], batch.old_logprobs[mask], atol=1e-4, rtol=1e-5)
            metrics = cast(TrainerBackend, plugin).train_step(
                batch, cast(AlgorithmPlugin, algorithm)
            )
            assert metrics["grad_norm"] > 0
            with torch.no_grad():
                after = trainer.compute_logprobs(batch)
            change = (after[mask] - before[mask]).abs().max().item()
            assert change > 0
            torch.testing.assert_close(
                trainer.compute_reference_logprobs(batch), frozen, atol=0, rtol=0
            )
            cast(TrainerBackend, plugin).save_model(str(export))
        # Release optimizer/current/reference first, then load the exported model.
        loaded = AutoModelForCausalLM.from_pretrained(
            str(export), local_files_only=True, dtype=torch.float32
        )
        loaded.eval()
        with torch.no_grad():
            restored = response_logprobs(loaded, batch)
        torch.testing.assert_close(restored[mask], after[mask], atol=1e-4, rtol=1e-5)
        del loaded  # Release any mapped weight files before temporary-directory cleanup.
        report = {
            "weights_path": args.weights_path,
            "sampled_groups": attempts,
            "responses": [sample.response for sample in samples],
            "sampling_observations": observations,
            "actual_rewards": scores,
            "metrics": metrics,
            "max_abs_logprob_change": change,
            "reference_unchanged": True,
            "export_reload_matches": True,
            "policy_version_advanced": False,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
