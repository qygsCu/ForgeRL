"""Rollout backend contract with plugin-owned initialization configuration."""

from collections.abc import Sequence
from typing import Protocol

from forgerl.sdk.lifecycle import PluginLifecycle
from forgerl.sdk.schemas import GenerateRequest, GenerationBatch, WeightSnapshot


class RolloutBackend(PluginLifecycle, Protocol):
    """Generate one attempt; the runtime owns retries and trajectory assembly.

    initialize(context) receives all backend settings, including sampling
    parameters, validated with the plugin's config_model. Keep these settings
    fixed across calls and retries until shutdown/reinitialization; there are
    no per-call sampling overrides. Each plugin validates and enforces its own
    length limits and EOS configuration.

    The system owns tokenization; implementations must not add BOS, reapply a
    chat template, or silently truncate the supplied prompt IDs. shutdown()
    releases resources, including after a partially failed initialization.

    Protocol typing describes obligations but does not enforce runtime checks.
    """

    def load_weights(self, snapshot: WeightSnapshot) -> None:
        """Synchronously load an immutable snapshot, preserving sampling settings.

        The caller serializes load and generate within the initialized lifetime.
        Verify actual artifact integrity and version before publishing loaded
        state. Return only when generation can use that version. A failed load
        must never relabel old weights as new. No concurrent hot swap is implied.
        """
        ...

    def generate(
        self,
        requests: Sequence[GenerateRequest],
        *,
        expected_policy_version: int,
    ) -> GenerationBatch:
        """Report each nonempty, uniquely identified request exactly once.

        Requests are read-only. Each request produces either a GenerationResult
        or an explicitly classified GenerationFailure;
        output ordering need not match input ordering. Do not convert unknown
        exceptions, protocol violations, or resource exhaustion into retryable
        failures. This method does not retry failed requests internally.

        The caller guarantees a nonempty sequence of valid requests with unique
        IDs and a non-negative integer version requirement (excluding bool).
        Runtime enforces these input preconditions; plugins need not repeat
        those checks. Direct callers must uphold the same preconditions.
        Reject a loaded-weight version mismatch with WeightSyncError.
        Pin those actual weights for the entire attempt; the
        output version reports the weights used, never merely the requested
        label. A backend must serialize weight changes with generation.

        Sample stochastically at temperature=1 without top-k/top-p filtering,
        penalties, or forced EOS. Return unpadded responses with natural-log
        probabilities for each actual sampled token. The first sampled EOS
        and its probability are included. Stop on EOS or max_new_tokens;
        empty responses are failures rather than successful trajectories.

        Runtime checks identity coverage, version agreement, and result
        structure. The backend checks contextual EOS/length rules against its
        initialized configuration. Full per-token validation is explicit at
        boundaries that need it; trusted internal records do not require
        repeated scans.
        """
        ...
