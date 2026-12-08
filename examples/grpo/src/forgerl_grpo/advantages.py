"""Internal GRPO mathematics; callers establish tensor structure and group identity."""

import torch

from forgerl.sdk import ProtocolViolationError


@torch.no_grad()
def _compute_group_advantages(
    rewards: torch.Tensor, group_ids: torch.Tensor, *, epsilon: float
) -> torch.Tensor:
    """Normalize each group using population standard deviation plus epsilon."""
    advantages = torch.empty_like(rewards)
    for group_id in torch.unique(group_ids):
        members = group_ids == group_id
        group_rewards = rewards[members]
        if group_rewards.numel() < 2:
            raise ProtocolViolationError(
                f"grpo group {group_id.item()} must contain at least two responses"
            )
        advantages[members] = (group_rewards - group_rewards.mean()) / (
            group_rewards.std(correction=0) + epsilon
        )
    # Input validity does not guarantee a finite result of float32 arithmetic.
    if not torch.isfinite(advantages).all().item():
        raise ProtocolViolationError("grpo produced non-finite advantages")
    return advantages
