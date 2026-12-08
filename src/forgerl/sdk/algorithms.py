"""Minimal algorithm contract between the trainer and independently installed plugins."""

from typing import Protocol

import torch

from forgerl.sdk.lifecycle import PluginLifecycle
from forgerl.sdk.schemas import TrajectoryBatch


class AlgorithmPlugin(PluginLifecycle, Protocol):
    """Compute an objective without owning models, optimizer, or runtime state.

    The caller validates configuration once and owns the managed lifecycle.
    Calls occur after initialization and before shutdown. Do not repeatedly
    validate configuration or initialization inside compute methods.
    """

    def compute_loss(
        self,
        trajectories: TrajectoryBatch,
        *,
        new_logprobs: torch.Tensor,
        ref_logprobs: torch.Tensor,
    ) -> torch.Tensor:
        """Return a scalar loss retaining gradients only through current logprobs.

        The trainer supplies a valid scored trajectory with complete groups and
        at least one active response token per sample, plus aligned [B, R]
        current/reference logprobs on the batch device. It establishes actual
        model identity and version agreement before calling. The reference is
        fixed at training start and does not advance with the current policy.

        Batch admission and model provenance are caller obligations, not facts
        proved by TrajectoryBatch construction. Implementations retain checks
        for their own new numerical results and unsupported algorithm inputs.
        This initial contract covers the CPU synchronous MVP; it does not define
        multi-update reuse, gradient accumulation, or distributed normalization.
        """
        ...
