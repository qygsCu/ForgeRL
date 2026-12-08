"""GRPO tensor mathematics for already aligned, internally produced inputs."""

import torch

from forgerl.sdk import ProtocolViolationError


def _compute_grpo_loss(
    new_logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    ref_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clip_ratio: float,
    kl_coef: float,
) -> torch.Tensor:
    """Compute a token-mean clipped loss with the sampled-token k3 regularizer.

    Configuration and tensor structure are trusted preconditions. Select valid
    tokens before any arithmetic so padding cannot affect values or gradients.
    Frozen policy/reward quantities are explicitly detached at this boundary.
    """
    current = new_logprobs[response_mask]
    if current.numel() == 0:
        raise ProtocolViolationError("grpo loss requires at least one valid response token")
    old = old_logprobs.detach()[response_mask]
    reference = ref_logprobs.detach()[response_mask]
    advantage = advantages.detach().unsqueeze(-1).expand_as(new_logprobs)[response_mask]

    ratio = (current - old).exp()
    # Overflow can yield a finite clipped value but a NaN gradient (0 * inf).
    # Check this newly computed quantity, rather than rescanning its inputs.
    if not torch.isfinite(ratio).all().item():
        raise ProtocolViolationError("grpo produced non-finite probability ratios")
    surrogate = torch.minimum(
        ratio * advantage, ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage
    )
    delta = reference - current
    kl = torch.expm1(delta) - delta
    loss = (-surrogate + kl_coef * kl).mean()
    if not torch.isfinite(loss).item():
        raise ProtocolViolationError("grpo produced a non-finite loss")
    return loss
