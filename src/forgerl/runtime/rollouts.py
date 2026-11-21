"""Collect complete generation results with bounded, synchronous retries."""

import logging
from collections.abc import Sequence

from forgerl.sdk.errors import (
    ConfigurationError,
    ForgeRLError,
    PluginExecutionError,
    PluginLoadError,
    ProtocolViolationError,
    WeightSyncError,
)
from forgerl.sdk.rollout import GenerationConfig, RolloutBackend
from forgerl.sdk.schemas import GenerateRequest, GenerationBatch, GenerationResult

logger = logging.getLogger(__name__)


def generate_with_retries(
    backend: RolloutBackend,
    requests: Sequence[GenerateRequest],
    *,
    config: GenerationConfig,
    expected_policy_version: int,
    max_attempts: int = 3,
) -> GenerationBatch:
    """Return all results in input order, or raise without partial delivery.

    The caller owns initialization and shutdown. Only explicit retryable
    request failures are retried, with the original request, config, and weight
    requirement. max_attempts counts the first attempt. All reports are checked
    before accepting successes; only scalar/structural checks run here.

    Calls do not overlap. There is no callback ingestion, durable deduplication,
    crash recovery, or wall-clock deadline for a blocked backend. Actual weight
    pinning is a backend obligation; checking its reported version is not proof
    of weight provenance. EOS identity checks require model context not owned
    by this function. Generation length limits can be checked here.
    """
    if type(max_attempts) is not int or max_attempts <= 0:
        raise ConfigurationError("max_attempts must be a positive integer")
    if type(expected_policy_version) is not int or expected_policy_version < 0:
        raise ProtocolViolationError("expected_policy_version must be a non-negative integer")
    if not isinstance(config, GenerationConfig):
        raise ConfigurationError("config must be a GenerationConfig")
    if not isinstance(requests, Sequence) or isinstance(requests, (str, bytes)) or not requests:
        raise ProtocolViolationError("requests must be a non-empty sequence of GenerateRequest")

    original_requests = tuple(requests)
    requests_by_id: dict[str, GenerateRequest] = {}
    for index, request in enumerate(original_requests):
        if not isinstance(request, GenerateRequest):
            raise ProtocolViolationError(f"requests[{index}] must be a GenerateRequest")
        request.validate_structure()
        if request.request_id in requests_by_id:
            raise ProtocolViolationError(f"duplicate request_id {request.request_id!r}")
        requests_by_id[request.request_id] = request
    if not callable(getattr(backend, "generate", None)):
        raise PluginLoadError("rollout backend must provide callable generate")

    pending_requests = original_requests
    completed: dict[str, GenerationResult] = {}
    last_errors = ""
    for attempt in range(1, max_attempts + 1):
        try:
            output = backend.generate(
                pending_requests,
                config=config,
                expected_policy_version=expected_policy_version,
            )
        except (ForgeRLError, MemoryError):
            raise
        except Exception as exc:
            raise PluginExecutionError(
                f"rollout generate failed at attempt={attempt}: {exc}"
            ) from exc

        if not isinstance(output, GenerationBatch):
            raise ProtocolViolationError("rollout backend must return GenerationBatch")
        output.validate_structure()
        if output.policy_version != expected_policy_version:
            raise WeightSyncError(
                f"rollout attempt={attempt} returned policy_version={output.policy_version}; "
                f"expected {expected_policy_version}"
            )
        pending_ids = {request.request_id for request in pending_requests}
        actual_ids = {result.request_id for result in output.results} | {
            failure.request_id for failure in output.failures
        }
        if actual_ids != pending_ids:
            raise ProtocolViolationError(
                f"rollout attempt={attempt} returned mismatched request IDs: "
                f"missing={sorted(pending_ids - actual_ids)}, "
                f"unexpected={sorted(actual_ids - pending_ids)}"
            )
        for result in output.results:
            result.validate_structure()
            length = len(result.response_ids)
            if length > config.max_new_tokens or (
                result.finish_reason == "length" and length != config.max_new_tokens
            ):
                raise ProtocolViolationError(
                    f"request_id={result.request_id!r}: response length={length} "
                    f"inconsistent with max_new_tokens={config.max_new_tokens} "
                    f"and finish_reason={result.finish_reason!r}"
                )
        for failure in output.failures:
            failure.validate()  # Only scalar fields; no token scans.

        # Commit only after the entire attempt report has passed validation.
        for failure in output.failures:
            logger.warning(
                "rollout request_id=%s attempt=%d/%d retryable=%s: %s",
                failure.request_id,
                attempt,
                max_attempts,
                failure.retryable,
                failure.error_message,
            )
        terminal = [failure for failure in output.failures if not failure.retryable]
        if terminal:
            reasons = "; ".join(
                f"{failure.request_id}: {failure.error_message}" for failure in terminal
            )
            raise PluginExecutionError(
                f"rollout non-retryable failure at attempt={attempt}: {reasons}"
            )
        completed.update((result.request_id, result) for result in output.results)
        if not output.failures:
            return GenerationBatch(
                policy_version=expected_policy_version,
                results=tuple(completed[request.request_id] for request in original_requests),
                failures=(),
            )
        failed_ids = {failure.request_id for failure in output.failures}
        pending_requests = tuple(
            requests_by_id[request.request_id]
            for request in pending_requests
            if request.request_id in failed_ids
        )
        last_errors = "; ".join(
            f"{failure.request_id}: {failure.error_message}" for failure in output.failures
        )

    raise PluginExecutionError(f"rollout exhausted max_attempts={max_attempts}: {last_errors}")
