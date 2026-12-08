"""Offline real-model generation/teacher-forcing comparison, without training."""

import argparse
import json
from pathlib import Path
from typing import cast

import torch
from forgerl_pytorch_trainer import PyTorchTrainer

from forgerl.config.models import PluginSelection
from forgerl.runtime.discovery import discover_plugins
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.rollouts import generate_with_retries
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import (
    GenerateRequest,
    GenerationBatch,
    PluginContext,
    PluginKind,
    RolloutBackend,
    TrajectoryBatch,
)
from forgerl.sdk.schemas import TRAJECTORY_BATCH_SCHEMA_VERSION


def assemble(
    requests: list[GenerateRequest], generation: GenerationBatch, pad: int
) -> TrajectoryBatch:
    """Build a scoring-free diagnostic batch from complete, validated generation."""
    results = {result.request_id: result for result in generation.results}
    size = len(requests)
    p = max(len(request.prompt_ids) for request in requests)
    r = max(len(result.response_ids) for result in results.values())
    prompts = torch.full((size, p), pad, dtype=torch.int64)
    responses = torch.full((size, r), pad, dtype=torch.int64)
    attention = torch.zeros((size, p + r), dtype=torch.bool)
    mask = torch.zeros((size, r), dtype=torch.bool)
    old = torch.zeros((size, r), dtype=torch.float32)
    for row, request in enumerate(requests):
        result = results[request.request_id]
        plen, rlen = len(request.prompt_ids), len(result.response_ids)
        prompts[row, -plen:] = torch.tensor(request.prompt_ids)
        responses[row, :rlen] = torch.tensor(result.response_ids)
        attention[row, p - plen : p + rlen] = True
        mask[row, :rlen] = True
        old[row, :rlen] = torch.tensor(result.old_logprobs)
    return TrajectoryBatch(
        schema_version=TRAJECTORY_BATCH_SCHEMA_VERSION,
        request_ids=[request.request_id for request in requests],
        group_ids=torch.tensor([row // 2 for row in range(size)]),
        prompt_ids=prompts,
        response_ids=responses,
        attention_mask=attention,
        response_mask=mask,
        old_logprobs=old,
        sequence_rewards=None,
        policy_version=generation.policy_version,
        metadata={},
    )


def main() -> None:
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights-path", required=True)
    parser.add_argument("--output", type=Path, help="Optional JSON result file")
    args = parser.parse_args()
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.weights_path, local_files_only=True)
    requests = []
    for group, prompt in enumerate(
        ("What is 1+1?", "Please answer with a single number: what is two plus three?")
    ):
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            return_dict=False,
            add_generation_prompt=True,
        )
        for sample in range(2):
            requests.append(GenerateRequest(f"q{group}/s{sample}", tuple(tokens)))
    registry = discover_plugins()
    rollout_options = validate_plugin_options(
        PluginSelection(
            plugin="huggingface",
            options={
                "weights_path": args.weights_path,
                "policy_version": 0,
                "max_new_tokens": 4,
                "batch_size": 2,
            },
        ),
        kind=PluginKind.ROLLOUT,
        registry=registry,
    )
    with managed_plugin(
        registry.get(PluginKind.ROLLOUT, "huggingface"), PluginContext(rollout_options)
    ) as backend:
        generation = generate_with_retries(
            cast(RolloutBackend, backend), requests, expected_policy_version=0
        )
        generation.validate()
    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    batch = assemble(requests, generation, pad)
    trainer_options = validate_plugin_options(
        PluginSelection(plugin="pytorch", options={"weights_path": args.weights_path}),
        kind=PluginKind.TRAINER,
        registry=registry,
    )
    with managed_plugin(
        registry.get(PluginKind.TRAINER, "pytorch"), PluginContext(trainer_options)
    ) as plugin:
        trainer = cast(PyTorchTrainer, plugin)
        with torch.no_grad():
            current = trainer.compute_logprobs(batch)
        reference = trainer.compute_reference_logprobs(batch)
        mask = batch.response_mask
        torch.testing.assert_close(current[mask], batch.old_logprobs[mask], atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(reference[mask], current[mask], atol=1e-4, rtol=1e-5)
        for request, result in zip(requests, generation.results, strict=True):
            single = assemble([request], GenerationBatch(0, (result,), ()), pad)
            with torch.no_grad():
                value = trainer.compute_logprobs(single)[single.response_mask]
            row = batch.request_ids.index(request.request_id)
            torch.testing.assert_close(value, current[row][mask[row]], atol=1e-4, rtol=1e-5)
        difference = current[mask] - batch.old_logprobs[mask]
        ratio = difference.exp()
        report = json.dumps(
            {
                "weights_path": args.weights_path,
                "requests": len(requests),
                "valid_response_tokens": int(mask.sum()),
                "max_abs_logprob_error": difference.abs().max().item(),
                "ratio_min": ratio.min().item(),
                "ratio_max": ratio.max().item(),
                "reference_matches_current": True,
                "batched_matches_unpadded": True,
            },
            indent=2,
        )
        if args.output is not None:
            args.output.write_text(report + "\n", encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
