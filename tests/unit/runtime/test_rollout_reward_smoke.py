"""Check the example's scoring/assembly without downloads or optional packages."""

import runpy
from pathlib import Path

import pytest
import torch

from forgerl.runtime.rewards import compute_rewards
from forgerl.sdk import (
    GenerateRequest,
    GenerationBatch,
    GenerationResult,
    PluginContext,
    PluginExecutionError,
    RewardOutput,
    RewardResult,
    RewardSample,
)

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def assemble():
    return runpy.run_path(str(ROOT / "examples/huggingface_rollout/smoke.py"))[
        "_assemble_trajectories"
    ]


def test_scoring_and_assembly_align_ids_groups_masks_and_probabilities(assemble):
    requests = [
        GenerateRequest("a0", (11,)),
        GenerateRequest("a1", (11,)),
        GenerateRequest("b0", (12, 13)),
        GenerateRequest("b1", (12, 13)),
    ]
    # Return records in another order to expose accidental position-based joins.
    generation = GenerationBatch(
        7,
        (
            GenerationResult("b1", (9, 8, 2), (-0.2, -0.3, -0.4), "eos"),
            GenerationResult("a1", (9, 2), (-0.5, -0.6), "eos"),
            GenerationResult("b0", (5, 2), (-0.7, -0.8), "eos"),
            GenerationResult("a0", (2,), (-0.9,), "eos"),
        ),
        (),
    )
    reward_module = runpy.run_path(
        str(ROOT / "examples/math_reward/src/forgerl_math_reward/reward.py")
    )
    scorer = reward_module["MathReward"]()
    scorer.initialize(PluginContext(reward_module["MathRewardConfig"]()))
    try:
        rewards = compute_rewards(
            scorer,
            [
                RewardSample("b1", "9", "5"),
                RewardSample("b0", "5", "5"),
                RewardSample("a1", "9", "2"),
                RewardSample("a0", "2", "2"),
            ],
            plugin_name="math_reward",
        )
    finally:
        scorer.shutdown()

    batch = assemble(
        requests,
        generation,
        rewards,
        groups={"a0": 10, "a1": 10, "b0": 42, "b1": 42},
        pad_token_id=2,  # PAD == EOS: validity must come from lengths, not IDs.
    )
    batch.validate()
    assert batch.request_ids == ["a0", "a1", "b0", "b1"]
    assert batch.group_ids.tolist() == [10, 10, 42, 42]
    assert batch.policy_version == 7
    assert batch.prompt_ids.tolist() == [[2, 11], [2, 11], [12, 13], [12, 13]]
    assert batch.response_ids.tolist() == [[2, 2, 2], [9, 2, 2], [5, 2, 2], [9, 8, 2]]
    assert batch.attention_mask.tolist() == [
        [False, True, True, False, False],
        [False, True, True, True, False],
        [True, True, True, True, False],
        [True, True, True, True, True],
    ]
    assert batch.response_mask.tolist() == [
        [True, False, False],
        [True, True, False],
        [True, True, False],
        [True, True, True],
    ]
    torch.testing.assert_close(
        batch.old_logprobs,
        torch.tensor([[-0.9, 0, 0], [-0.5, -0.6, 0], [-0.7, -0.8, 0], [-0.2, -0.3, -0.4]]),
    )
    assert batch.sequence_rewards.tolist() == [1.0, 0.0, 1.0, 0.0]
    assert batch.prompt_ids.dtype == torch.int64
    assert batch.old_logprobs.dtype == torch.float32
    assert batch.sequence_rewards.dtype == torch.float32
    assert batch.response_mask.dtype == torch.bool


@pytest.mark.parametrize("valid", [True, False])
def test_zero_reward_is_valid_but_failed_reward_is_not_filled_with_zero(assemble, valid):
    requests = [GenerateRequest("a", (11,))]
    generation = GenerationBatch(3, (GenerationResult("a", (2,), (-0.1,), "eos"),), ())
    rewards = RewardOutput(
        {"a": RewardResult(0.0, True) if valid else RewardResult(None, False, "temporary fault")}
    )
    if valid:
        batch = assemble(requests, generation, rewards, groups={"a": 9}, pad_token_id=0)
        assert batch.sequence_rewards.tolist() == [0.0]
        assert batch.response_mask.tolist() == [[True]]
    else:
        with pytest.raises(PluginExecutionError, match="a: temporary fault"):
            assemble(requests, generation, rewards, groups={"a": 9}, pad_token_id=0)
