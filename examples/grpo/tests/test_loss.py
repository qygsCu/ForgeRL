"""Independent references, clipping branches, KL, and gradient contracts."""

import math

import pytest
import torch
from forgerl_grpo import GRPOAlgorithm, GRPOConfig
from forgerl_grpo.loss import _compute_grpo_loss
from pydantic import ValidationError
from test_advantages import batch, initialized

from forgerl.config.models import PluginSelection
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.registry import PluginRegistry
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import (
    AlgorithmPlugin,
    PluginContext,
    PluginDescriptor,
    PluginKind,
    ProtocolViolationError,
)


def objective(new, old, ref, adv, mask, clip=0.2, beta=0.1):
    return _compute_grpo_loss(new, old, ref, adv, mask, clip_ratio=clip, kl_coef=beta)


def scalar_reference(new, old, ref, adv, mask, clip, beta):
    terms = []
    for row in range(len(adv)):
        for col in range(len(mask[row])):
            if mask[row][col]:
                ratio = math.exp(new[row][col] - old[row][col])
                surrogate = min(ratio * adv[row], max(1 - clip, min(1 + clip, ratio)) * adv[row])
                delta = ref[row][col] - new[row][col]
                terms.append(-surrogate + beta * (math.expm1(delta) - delta))
    return sum(terms) / len(terms)


@pytest.mark.parametrize("clip", [0.1, 0.2, 0.4])
@pytest.mark.parametrize("beta", [0.01, 0.5])
def test_matches_independent_scalar_reference_with_unequal_response_lengths(clip, beta):
    old = torch.full((2, 3), -2.0, dtype=torch.float64)
    new = old + torch.tensor(
        [[math.log(1.5), math.log(0.5), 0.1], [math.log(1.5), math.log(0.5), 0.2]]
    )
    ref = torch.tensor([[-2.1, -1.9, -2.0], [-1.8, -2.3, -1.7]], dtype=torch.float64)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float64)
    mask = torch.tensor([[True, False, False], [True, True, True]])
    actual = objective(new, old, ref, adv, mask, clip, beta)
    expected = scalar_reference(
        new.tolist(), old.tolist(), ref.tolist(), adv.tolist(), mask.tolist(), clip, beta
    )
    assert actual.item() == pytest.approx(expected, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize(
    "adv,ratio,expected,derivative",
    [
        (1.0, 1.5, -1.2, 0.0),
        (1.0, 0.5, -0.5, -0.5),
        (-1.0, 0.5, 0.8, 0.0),
        (-1.0, 1.5, 1.5, 1.5),
        (1.0, 1.1, -1.1, -1.1),
        (-1.0, 0.9, 0.9, 0.9),
    ],
)
def test_positive_and_negative_advantage_clipping_values_and_gradients(
    adv, ratio, expected, derivative
):
    old = torch.tensor([[-2.0]], dtype=torch.float64)
    new = (old + math.log(ratio)).requires_grad_()
    # Positive KL coefficient, but equal reference/current makes KL and its gradient zero.
    loss = objective(new, old, new.detach(), torch.tensor([adv]), torch.tensor([[True]]))
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert new.grad.item() == pytest.approx(derivative)


def test_k3_known_value_and_gradient_with_zero_advantage():
    new = torch.tensor([[-2.0]], dtype=torch.float64, requires_grad=True)
    ref = new.detach() + math.log(2)
    loss = objective(new, new.detach(), ref, torch.zeros(1), torch.tensor([[True]]), beta=0.3)
    assert loss.item() == pytest.approx(0.3 * (1 - math.log(2)))
    loss.backward()
    assert new.grad.item() == pytest.approx(-0.3)


def test_identical_policies_have_zero_kl_and_gradient():
    new = torch.tensor([[-1.0], [-2.0]], requires_grad=True)
    loss = objective(
        new, new.detach(), new.detach(), torch.zeros(2), torch.ones((2, 1), dtype=torch.bool)
    )
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(new.grad, torch.zeros_like(new))


def test_zero_policy_loss_can_have_nonzero_current_gradients():
    new = torch.full((2, 1), -2.0, requires_grad=True)
    loss = objective(
        new,
        new.detach(),
        new.detach(),
        torch.tensor([-1.0, 1.0]),
        torch.ones((2, 1), dtype=torch.bool),
    )
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(new.grad, torch.tensor([[0.5], [-0.5]]))


def test_padding_is_excluded_before_arithmetic_and_receives_no_gradient():
    new = torch.tensor([[-1.8, float("nan")], [-2.1, float("inf")]], requires_grad=True)
    old = torch.full((2, 2), -2.0, requires_grad=True)
    ref = torch.tensor([[-2.2, float("nan")], [-1.9, float("inf")]], requires_grad=True)
    adv = torch.tensor([-1.0, 1.0], requires_grad=True)
    mask = torch.tensor([[True, False], [True, False]])
    loss = objective(new, old, ref, adv, mask)
    expected = objective(new[:, :1], old[:, :1], ref[:, :1], adv, mask[:, :1])
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(new.grad).all()
    assert (new.grad[:, 1] == 0).all()
    assert old.grad is None and ref.grad is None and adv.grad is None


def test_full_plugin_freezes_reward_old_and_reference_gradients():
    rewards = torch.tensor([0.0, 1.0], requires_grad=True)
    trajectory = batch(rewards, [10, 10])
    trajectory.old_logprobs.requires_grad_()
    current = torch.full((2, 1), -1.1, requires_grad=True)
    reference = torch.full((2, 1), -1.2, requires_grad=True)
    plugin: AlgorithmPlugin = initialized()
    loss = plugin.compute_loss(trajectory, new_logprobs=current, ref_logprobs=reference)
    loss.backward()
    assert current.grad is not None and torch.isfinite(current.grad).all()
    assert rewards.grad is None and reference.grad is None and trajectory.old_logprobs.grad is None


def test_autograd_matches_finite_difference_away_from_clip_boundaries():
    current = torch.tensor([[-1.95, -2.05], [-1.9, -2.1]], dtype=torch.float64, requires_grad=True)
    old = torch.full_like(current, -2.0)
    ref = torch.full_like(current, -2.1)
    adv = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    mask = torch.tensor([[True, False], [True, True]])
    assert torch.autograd.gradcheck(lambda x: objective(x, old, ref, adv, mask), (current,))


def test_missing_reference_is_not_replaced_by_old_policy():
    with pytest.raises(TypeError, match="ref_logprobs"):
        initialized().compute_loss(
            batch(torch.tensor([0.0, 1.0]), [10, 10]), new_logprobs=torch.full((2, 1), -1.0)
        )


def test_empty_mask_is_rejected_at_loss_reduction():
    with pytest.raises(ProtocolViolationError, match="valid response token"):
        objective(
            torch.zeros((2, 1)),
            torch.zeros((2, 1)),
            torch.zeros((2, 1)),
            torch.zeros(2),
            torch.zeros((2, 1), dtype=torch.bool),
        )


@pytest.mark.parametrize(
    "current,old,ref,reason",
    [
        (0.0, -1000.0, 0.0, "probability ratios"),
        (-1000.0, -1000.0, 0.0, "non-finite loss"),
        (float("nan"), 0.0, 0.0, "probability ratios"),
    ],
)
def test_nonfinite_new_computations_fail_explicitly(current, old, ref, reason):
    with pytest.raises(ProtocolViolationError, match=reason):
        objective(
            torch.tensor([[current]]),
            torch.tensor([[old]]),
            torch.tensor([[ref]]),
            torch.ones(1),
            torch.tensor([[True]]),
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("kl_coef", 0.0),
        ("kl_coef", -1.0),
        ("kl_coef", float("nan")),
        ("kl_coef", float("inf")),
        ("kl_coef", True),
        ("kl_coef", "0.1"),
        ("clip_ratio", 0.0),
        ("clip_ratio", 1.0),
        ("clip_ratio", -0.1),
        ("clip_ratio", float("inf")),
        ("clip_ratio", True),
    ],
)
def test_loss_configuration_errors_are_rejected_at_configuration_boundary(field, value):
    with pytest.raises(ValidationError):
        GRPOConfig.model_validate({"kl_coef": 0.1, field: value})


def test_kl_coefficient_is_required_instead_of_silently_disabling_kl():
    with pytest.raises(ValidationError, match="kl_coef"):
        GRPOConfig()


def test_configuration_is_validated_once_upstream_not_in_compute(monkeypatch):
    registry = PluginRegistry()
    registry.register(PluginDescriptor(GRPOAlgorithm.metadata, GRPOConfig, GRPOAlgorithm))
    config = validate_plugin_options(
        PluginSelection(plugin="grpo", options={"kl_coef": 0.1}),
        kind=PluginKind.ALGORITHM,
        registry=registry,
    )
    trajectory = batch(torch.tensor([0.0, 1.0]), [10, 10])

    def reject_revalidation(*args, **kwargs):
        raise AssertionError("configuration must only be validated upstream")

    monkeypatch.setattr(GRPOConfig, "model_validate", reject_revalidation)
    monkeypatch.setattr(trajectory, "validate", reject_revalidation)
    with managed_plugin(
        registry.get(PluginKind.ALGORITHM, "grpo"), PluginContext(config)
    ) as instance:
        plugin: AlgorithmPlugin = instance
        for _ in range(2):
            current = torch.full((2, 1), -1.0, requires_grad=True)
            loss = plugin.compute_loss(
                trajectory, new_logprobs=current, ref_logprobs=current.detach()
            )
            loss.backward()
            assert torch.isfinite(current.grad).all()
