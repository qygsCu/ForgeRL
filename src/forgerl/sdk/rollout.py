"""Per-call generation configuration and the rollout backend contract."""

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from forgerl.sdk.lifecycle import PluginLifecycle
from forgerl.sdk.schemas import GenerateRequest, GenerationBatch


class GenerationConfig(BaseModel):
    """Immutable sampling settings shared by all requests in one call.

    Initialization settings, policy version requirements, and retry budgets
    belong to their respective callers, not to this configuration. The initial
    contract fixes temperature=1 with no distribution modifications; additional
    sampling controls require agreement on the old_logprobs semantics first.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_new_tokens: int = Field(strict=True, gt=0)


class RolloutBackend(PluginLifecycle, Protocol):
    """Generate one attempt; the runtime owns retries and trajectory assembly.

    initialize(context) receives backend-specific initialization configuration.
    The system owns tokenization; implementations must not add BOS, reapply a
    chat template, or silently truncate the supplied prompt IDs. shutdown()
    releases resources, including after a partially failed initialization.

    Protocol typing describes obligations but does not enforce runtime checks.
    """

    def generate(
        self,
        requests: Sequence[GenerateRequest],
        *,
        config: GenerationConfig,
        expected_policy_version: int,
    ) -> GenerationBatch:
        """Report each nonempty, uniquely identified request exactly once.

        Requests and configuration are read-only. Each request produces either
        a GenerationResult or an explicitly classified GenerationFailure;
        output ordering need not match input ordering. Do not convert unknown
        exceptions, protocol violations, or resource exhaustion into retryable
        failures. This method does not retry failed requests internally.

        Before generating, reject a negative/non-integer version requirement
        with ProtocolViolationError and a loaded-weight version mismatch with
        WeightSyncError. Pin those actual weights for the entire attempt; the
        output version reports the weights used, never merely the requested
        label. A backend must serialize weight changes with generation.

        Sample stochastically at temperature=1 without top-k/top-p filtering,
        penalties, or forced EOS. Return unpadded responses with natural-log
        probabilities for each actual sampled token. The first sampled EOS
        and its probability are included. Stop on EOS or max_new_tokens;
        empty responses are failures rather than successful trajectories.

        Runtime checks identity coverage, version agreement, and contextual
        EOS/length rules. Full per-token validation is explicit at boundaries
        that need it; trusted internal records do not require repeated scans.
        """
        ...
