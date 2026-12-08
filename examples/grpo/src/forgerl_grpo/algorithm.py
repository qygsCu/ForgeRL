"""GRPO algorithm with group advantages, a clipped objective, and k3 KL."""

from typing import cast

import torch
from pydantic import BaseModel, ConfigDict, Field

from forgerl.sdk import (
    SDK_API_VERSION,
    PluginContext,
    PluginExecutionError,
    PluginKind,
    PluginMetadata,
    ProtocolViolationError,
    TrajectoryBatch,
)
from forgerl_grpo.advantages import _compute_group_advantages
from forgerl_grpo.loss import _compute_grpo_loss


class GRPOConfig(BaseModel):
    """Validated once by the configuration boundary, before initialization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    advantage_epsilon: float = Field(default=1e-6, gt=0, strict=True, allow_inf_nan=False)
    clip_ratio: float = Field(default=0.2, gt=0, lt=1, strict=True, allow_inf_nan=False)
    kl_coef: float = Field(gt=0, strict=True, allow_inf_nan=False)


class GRPOAlgorithm:
    """Compute the GRPO objective from scored trajectories and model logprobs.

    It owns no models, optimizer, random state, or checkpointable training state.
    A single caller owns its lifecycle, as for the existing example plugins.
    Configuration is validated upstream; compute methods assume initialization
    and must only be used within the lifecycle owner's managed scope.
    """

    metadata = PluginMetadata(
        name="grpo",
        kind=PluginKind.ALGORITHM,
        version="0.1.0.dev0",
        api_version=SDK_API_VERSION,
        required_capabilities=frozenset(),
        optional_capabilities=frozenset(),
        supports_checkpoint=False,
        supports_multiprocessing=False,
        requires_gpu=False,
    )
    config_model = GRPOConfig

    def __init__(self) -> None:
        self._config: GRPOConfig | None = None

    def initialize(self, context: PluginContext) -> None:
        if self._config is not None:
            raise PluginExecutionError("grpo is already initialized")
        # managed_plugin checks the configuration model before initialization.
        self._config = cast(GRPOConfig, context.config)

    def compute_advantages(self, trajectories: TrajectoryBatch) -> torch.Tensor:
        """Return detached [B] advantages in the original trajectory order.

        The caller supplies a valid, unchanged TrajectoryBatch. Group IDs denote
        complete sets of responses to the same prompt; their IDs and positions
        need not be contiguous. Determining the intended group size and prompt
        membership belongs to the producer/training admission boundary.

        No training admission runtime exists yet. This first algorithm consumer
        therefore rejects absent rewards and groups with fewer than two members.
        It does not repeat the trajectory's structural or per-element validation.
        The result preserves reward dtype and device and never requires gradients.
        """
        # The lifecycle owner guarantees initialization; cast adds no runtime check.
        config = cast(GRPOConfig, self._config)
        rewards = trajectories.sequence_rewards
        if rewards is None:
            raise ProtocolViolationError(
                "grpo requires sequence_rewards before computing advantages"
            )
        return _compute_group_advantages(
            rewards, trajectories.group_ids, epsilon=config.advantage_epsilon
        )

    def compute_loss(
        self,
        trajectories: TrajectoryBatch,
        *,
        new_logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor,
    ) -> torch.Tensor:
        """Return a differentiable scalar: clipped policy loss + positive k3 KL.

        The caller provides [B, R] logprobs aligned to this batch's sampled tokens,
        on the same device. new_logprobs retains its current-model gradient;
        ref_logprobs comes from the fixed training-start reference model.
        Tensor structure and actual model/version provenance are established by
        the trainer, not rediscovered here. Only current logprobs receive gradients.

        Each batch is intended for one optimizer update. No model forward,
        optimizer step, policy version increment, or weight publication occurs.
        """
        config = cast(GRPOConfig, self._config)
        advantages = self.compute_advantages(trajectories)
        return _compute_grpo_loss(
            new_logprobs,
            trajectories.old_logprobs,
            ref_logprobs,
            advantages,
            trajectories.response_mask,
            clip_ratio=config.clip_ratio,
            kl_coef=config.kl_coef,
        )

    def shutdown(self) -> None:
        """Clear configuration; safe before initialization and after shutdown."""
        self._config = None
