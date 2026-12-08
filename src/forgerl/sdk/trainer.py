"""CPU synchronous trainer operations consumed by the run coordinator."""

from typing import Protocol

from forgerl.sdk.algorithms import AlgorithmPlugin
from forgerl.sdk.lifecycle import PluginLifecycle
from forgerl.sdk.schemas import TrajectoryBatch


class TrainerBackend(PluginLifecycle, Protocol):
    """Train using a runtime-selected algorithm without importing its implementation.

    Configuration and initialization are established once by the caller. The
    coordinator admits complete scored batches matching actual current weights,
    owns policy version increments and publication, and serializes operations.
    The caller enables autograd for train_step.
    This initial interface does not support accumulation, AMP or distributed runs.
    """

    def train_step(
        self, trajectories: TrajectoryBatch, algorithm: AlgorithmPlugin
    ) -> dict[str, float]:
        """Return loss, pre-clip grad norm, reward/token/lr/time diagnostics.

        A normal return means one optimizer.step completed, not that parameters
        necessarily changed (zero gradients can be legitimate). Only the current
        model is optimized. On failure, do not advance the coordinator's version;
        an exception during the optimizer step may leave partial state and must
        terminate the run. There is no transactional rollback guarantee.
        """
        ...

    def save_model(self, directory: str) -> None:
        """Export current full model to a new directory; not a checkpoint/publication.

        Existing destinations are rejected. On failure a partial directory may
        remain and must not be consumed. The caller handles hashes, manifests,
        snapshot identity and atomic publication after export succeeds.
        """
        ...
