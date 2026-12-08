"""Numerical and lifecycle tests against the independently installed plugin."""

import math

import pytest
import torch
from forgerl_grpo import GRPOAlgorithm, GRPOConfig
from forgerl_grpo.advantages import _compute_group_advantages
from pydantic import ValidationError

from forgerl.sdk import (
    SDK_API_VERSION,
    PluginContext,
    PluginExecutionError,
    PluginKind,
    ProtocolViolationError,
    TrajectoryBatch,
)
from forgerl.sdk.schemas import TRAJECTORY_BATCH_SCHEMA_VERSION


def batch(rewards: torch.Tensor | None, groups: list[int]) -> TrajectoryBatch:
    size = len(groups)
    return TrajectoryBatch(
        schema_version=TRAJECTORY_BATCH_SCHEMA_VERSION,
        request_ids=[f"r{i}" for i in range(size)],
        group_ids=torch.tensor(groups, dtype=torch.int64),
        prompt_ids=torch.ones((size, 1), dtype=torch.int64),
        response_ids=torch.ones((size, 1), dtype=torch.int64),
        attention_mask=torch.ones((size, 2), dtype=torch.bool),
        response_mask=torch.ones((size, 1), dtype=torch.bool),
        old_logprobs=-torch.ones((size, 1), dtype=torch.float32),
        sequence_rewards=rewards,
        policy_version=7,
        metadata={},
    )


def initialized(epsilon: float = 1e-6) -> GRPOAlgorithm:
    plugin = GRPOAlgorithm()
    plugin.initialize(PluginContext(GRPOConfig(advantage_epsilon=epsilon, kl_coef=0.01)))
    return plugin


def reference(rewards: list[float], groups: list[int], epsilon: float) -> list[float]:
    result = []
    for reward, group in zip(rewards, groups, strict=True):
        members = [r for r, g in zip(rewards, groups, strict=True) if g == group]
        mean = sum(members) / len(members)
        std = math.sqrt(sum((r - mean) ** 2 for r in members) / len(members))
        result.append((reward - mean) / (std + epsilon))
    return result


@pytest.mark.parametrize(
    "rewards,groups",
    [
        ([0.0, 1.0], [10, 10]),
        ([1.0, 1.0], [10, 10]),
        ([0.0, 0.0], [42, 42]),
        ([0.0, 10.0, 1.0, 12.0], [10, 42, 10, 42]),
        ([-3.0, 2.0, 5.0, 7.0, -2.0], [8, 99, 8, 99, 8]),
    ],
)
def test_matches_independent_population_std_reference(rewards, groups):
    trajectory = batch(torch.tensor(rewards, dtype=torch.float32), groups)
    actual = initialized().compute_advantages(trajectory)
    expected = torch.tensor(reference(rewards, groups, 1e-6), dtype=torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    assert actual.shape == (len(groups),)
    assert actual.dtype == trajectory.sequence_rewards.dtype
    assert actual.device == trajectory.sequence_rewards.device
    assert torch.isfinite(actual).all()
    for group in set(groups):
        assert actual[trajectory.group_ids == group].mean().item() == pytest.approx(0, abs=1e-6)


def test_epsilon_is_added_after_std_and_config_controls_computation():
    trajectory = batch(torch.tensor([0.0, 1.0]), [10, 10])
    torch.testing.assert_close(
        initialized(0.25).compute_advantages(trajectory), torch.tensor([-2 / 3, 2 / 3])
    )


def test_reordering_preserves_group_membership_and_original_positions():
    rewards = torch.tensor([0.0, 10.0, 1.0, 12.0])
    groups = torch.tensor([10, 42, 10, 42])
    order = torch.tensor([3, 0, 2, 1])
    plugin = initialized()
    original = plugin.compute_advantages(batch(rewards, groups.tolist()))
    reordered = plugin.compute_advantages(batch(rewards[order], groups[order].tolist()))
    torch.testing.assert_close(reordered, original[order])


def test_rewards_inputs_and_previous_results_are_not_mutated_or_linked_to_autograd():
    rewards = torch.tensor([0.0, 1.0], requires_grad=True)
    trajectory = batch(rewards, [10, 10])
    before = {
        name: value.clone()
        for name, value in vars(trajectory).items()
        if isinstance(value, torch.Tensor)
    }
    plugin = initialized()
    actual = plugin.compute_advantages(trajectory)
    snapshot = actual.clone()
    assert not actual.requires_grad and actual.grad_fn is None
    assert rewards.grad is None
    plugin.compute_advantages(batch(torch.tensor([7.0, 7.0]), [2, 2]))
    torch.testing.assert_close(actual, snapshot)
    for name, value in before.items():
        torch.testing.assert_close(getattr(trajectory, name), value)
    actual.fill_(123)
    torch.testing.assert_close(rewards, torch.tensor([0.0, 1.0]))


def test_validated_trajectory_is_not_revalidated(monkeypatch):
    trajectory = batch(torch.tensor([0.0, 1.0]), [10, 10])

    def reject_revalidation():
        raise AssertionError("trusted trajectory must not be revalidated")

    monkeypatch.setattr(trajectory, "validate", reject_revalidation)
    assert initialized().compute_advantages(trajectory).shape == (2,)


def test_missing_rewards_are_an_algorithm_admission_error():
    with pytest.raises(ProtocolViolationError, match="sequence_rewards"):
        initialized().compute_advantages(batch(None, [10, 10]))


@pytest.mark.parametrize("groups", [[10], [10, 10, 42]])
def test_singleton_group_fails_without_returning_a_partial_result(groups):
    with pytest.raises(ProtocolViolationError, match="at least two"):
        initialized().compute_advantages(batch(torch.zeros(len(groups)), groups))


def test_nonfinite_new_result_is_rejected_even_for_finite_input_rewards():
    rewards = torch.full((2,), torch.finfo(torch.float32).max)
    with pytest.raises(ProtocolViolationError, match="non-finite advantages"):
        initialized().compute_advantages(batch(rewards, [10, 10]))


def test_internal_math_preserves_float64_for_small_variance_reference():
    values = [1.0, 1.0 + 1e-8, 1.0 - 1e-8]
    result = _compute_group_advantages(
        torch.tensor(values, dtype=torch.float64), torch.tensor([42, 42, 42]), epsilon=1e-6
    )
    torch.testing.assert_close(
        result,
        torch.tensor(reference(values, [42, 42, 42], 1e-6), dtype=torch.float64),
        rtol=1e-10,
        atol=1e-12,
    )


def test_lifecycle_rejects_misuse_and_allows_reinitialization():
    plugin = GRPOAlgorithm()
    trajectory = batch(torch.tensor([0.0, 1.0]), [10, 10])
    plugin.shutdown()
    plugin.initialize(PluginContext(GRPOConfig(kl_coef=0.01)))
    with pytest.raises(PluginExecutionError, match="already initialized"):
        plugin.initialize(PluginContext(GRPOConfig(advantage_epsilon=0.25, kl_coef=0.01)))
    assert plugin.compute_advantages(trajectory)[1].item() > 0.99
    plugin.shutdown()
    plugin.shutdown()
    # Compute calls outside the managed lifetime violate caller preconditions.
    # Lifecycle cleanup and reinitialization remain the plugin's responsibility.
    plugin.initialize(PluginContext(GRPOConfig(advantage_epsilon=0.25, kl_coef=0.01)))
    assert plugin.compute_advantages(trajectory)[1].item() == pytest.approx(2 / 3)


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), True, "1e-6", None])
def test_config_rejects_invalid_epsilon(value):
    with pytest.raises(ValidationError):
        GRPOConfig.model_validate({"advantage_epsilon": value, "kl_coef": 0.01})


def test_config_rejects_unknown_options():
    with pytest.raises(ValidationError):
        GRPOConfig.model_validate({"unknown": 0.1, "kl_coef": 0.01})


def test_config_is_frozen_and_roundtrips_json():
    config = GRPOConfig(kl_coef=0.01)
    assert GRPOConfig.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValidationError):
        config.advantage_epsilon = 0.25


def test_metadata_declares_only_current_capabilities():
    metadata = GRPOAlgorithm.metadata
    assert metadata.kind == PluginKind.ALGORITHM and metadata.name == "grpo"
    assert metadata.api_version == SDK_API_VERSION
    assert not metadata.requires_gpu
    assert not metadata.supports_checkpoint
    assert not metadata.supports_multiprocessing
