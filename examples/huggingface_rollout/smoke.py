"""Real-model generation -> math reward -> padded trajectories (no training)."""

from collections.abc import Mapping, Sequence
from typing import cast

from forgerl.config.models import PluginSelection
from forgerl.runtime.discovery import discover_plugins
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.rewards import compute_rewards
from forgerl.runtime.rollouts import generate_with_retries
from forgerl.runtime.trajectories import assemble_trajectories
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import (
    GenerateRequest,
    GenerationBatch,
    PluginContext,
    PluginKind,
    RewardOutput,
    RewardSample,
    RolloutBackend,
    TrajectoryBatch,
)


def _assemble_trajectories(
    requests: Sequence[GenerateRequest],
    generation: GenerationBatch,
    rewards: RewardOutput,
    *,
    groups: Mapping[str, int],
    pad_token_id: int,
) -> TrajectoryBatch:
    """Assemble complete Runtime-validated reports, in original request order.

    The caller supplies complete groups and a model-owned PAD ID. This smoke
    requires valid rewards; training group filtering is deferred. No failed
    reward is replaced by zero. Token payloads are trusted internal data.
    """
    return assemble_trajectories(
        requests,
        generation,
        rewards,
        groups=groups,
        pad_token_id=pad_token_id,
    )


def main() -> None:
    # Importing this script for assembly tests does not load optional engines.
    from transformers import AutoTokenizer

    checkpoint = "HuggingFaceTB/SmolLM2-135M-Instruct"
    registry = discover_plugins()
    rollout_config = validate_plugin_options(
        PluginSelection(
            plugin="huggingface",
            options={
                "model_name": checkpoint,
                "policy_version": 0,
                "max_new_tokens": 8,
                "batch_size": 2,
            },
        ),
        kind=PluginKind.ROLLOUT,
        registry=registry,
    )
    reward_config = validate_plugin_options(
        PluginSelection(plugin="math_reward", options={"match_mode": "strict"}),
        kind=PluginKind.REWARD,
        registry=registry,
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tasks = [
        ("What is 1+1? Reply with only the number.", "2"),
        ("What is 2+3? Reply with only the number.", "5"),
    ]
    requests: list[GenerateRequest] = []
    references: dict[str, str] = {}
    groups: dict[str, int] = {}
    for group_id, (prompt, reference) in enumerate(tasks):
        token_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            return_dict=False,
            padding=False,
            add_generation_prompt=True,
        )
        for sample_id in range(2):
            request_id = f"smoke-{group_id}-{sample_id}"
            requests.append(GenerateRequest(request_id, tuple(token_ids)))
            references[request_id] = reference
            groups[request_id] = group_id

    with managed_plugin(
        registry.get(PluginKind.ROLLOUT, "huggingface"), PluginContext(rollout_config)
    ) as plugin:
        generation = generate_with_retries(
            cast(RolloutBackend, plugin), requests, expected_policy_version=0
        )
        generation.validate()

    samples = [
        RewardSample(
            request_id=result.request_id,
            response=tokenizer.decode(list(result.response_ids), skip_special_tokens=True),
            reference_answer=references[result.request_id],
        )
        for result in generation.results
    ]
    with managed_plugin(
        registry.get(PluginKind.REWARD, "math_reward"), PluginContext(reward_config)
    ) as scorer:
        rewards = compute_rewards(scorer, samples, plugin_name="math_reward")

    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    trajectories = _assemble_trajectories(
        requests, generation, rewards, groups=groups, pad_token_id=pad
    )
    assert trajectories.request_ids == [request.request_id for request in requests]
    assert trajectories.policy_version == 0
    assert trajectories.group_ids.tolist() == [0, 0, 1, 1]
    assert all(1 <= len(result.response_ids) <= 8 for result in generation.results)
    for sample in samples:
        score = rewards.results[sample.request_id]
        print(sample.request_id, f"group={groups[sample.request_id]}", f"reward={score.reward}")
        print(repr(sample.response))
    print(
        "TrajectoryBatch validated:", trajectories.prompt_ids.shape, trajectories.response_ids.shape
    )
    print("sequence_rewards:", trajectories.sequence_rewards)


if __name__ == "__main__":
    main()
