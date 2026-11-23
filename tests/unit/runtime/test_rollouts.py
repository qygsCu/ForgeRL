"""Fault injection for synchronous rollout retry and complete-result delivery."""

from collections.abc import Sequence
from typing import cast

import pytest
from pydantic import BaseModel, ConfigDict, Field

from forgerl.config.models import PluginSelection
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.registry import PluginRegistry
from forgerl.runtime.rollouts import generate_with_retries
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import (
    SDK_API_VERSION,
    ConfigurationError,
    GenerateRequest,
    GenerationBatch,
    GenerationFailure,
    GenerationResult,
    PluginContext,
    PluginDescriptor,
    PluginExecutionError,
    PluginKind,
    PluginLoadError,
    PluginMetadata,
    ProtocolViolationError,
    RolloutBackend,
    WeightSyncError,
)


def success(request_id: str) -> GenerationResult:
    return GenerationResult(request_id, (42, 2), (-0.7, -0.1), "eos")


def failed(request_id: str, retryable: bool = True) -> GenerationFailure:
    return GenerationFailure(request_id, "service unavailable", retryable)


class ScriptedRollout:
    def __init__(self, *outcomes: GenerationBatch | BaseException) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[tuple[tuple[GenerateRequest, ...], int]] = []
        self.events: list[str] = []

    def initialize(self, context: PluginContext) -> None:
        self.events.append("initialize")

    def shutdown(self) -> None:
        self.events.append("shutdown")

    def generate(
        self,
        requests: Sequence[GenerateRequest],
        *,
        expected_policy_version: int,
    ) -> GenerationBatch:
        assert isinstance(requests, tuple)
        self.calls.append((requests, expected_policy_version))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def run(backend: RolloutBackend, requests=None, **kwargs) -> GenerationBatch:
    options = dict(expected_policy_version=7)
    options.update(kwargs)
    return generate_with_retries(
        backend,
        [GenerateRequest("r0", (10,)), GenerateRequest("r1", (20,)), GenerateRequest("r2", (30,))]
        if requests is None
        else requests,
        **options,
    )


def test_retries_only_failures_and_restores_original_order_without_regeneration() -> None:
    r0, r1, r2 = success("r0"), success("r1"), success("r2")
    backend = ScriptedRollout(
        GenerationBatch(7, (r2, r0), (failed("r1"),)),
        GenerationBatch(7, (r1,), ()),
    )
    batch = run(backend)
    assert batch.results == (r0, r1, r2)
    assert batch.results[0] is r0
    assert batch.failures == ()
    assert batch.policy_version == 7
    assert [[request.request_id for request in call[0]] for call in backend.calls] == [
        ["r0", "r1", "r2"],
        ["r1"],
    ]
    assert backend.calls[1][0][0] is backend.calls[0][0][1]
    assert all(call[1] == 7 for call in backend.calls)
    assert backend.events == []  # Lifecycle belongs to the caller.


def test_all_failed_attempt_can_recover_on_last_allowed_attempt() -> None:
    failed_batch = GenerationBatch(7, (), (failed("r0"), failed("r1"), failed("r2")))
    backend = ScriptedRollout(
        failed_batch,
        failed_batch,
        GenerationBatch(7, (success("r0"), success("r1"), success("r2")), ()),
    )
    assert len(run(backend).results) == 3
    assert len(backend.calls) == 3


@pytest.mark.parametrize("budget", [1, 3])
def test_exhaustion_counts_initial_attempt_and_reports_remaining_ids(budget: int) -> None:
    backend = ScriptedRollout(
        GenerationBatch(7, (success("r0"), success("r2")), (failed("r1"),)),
        *[GenerationBatch(7, (), (failed("r1"),)) for _ in range(budget - 1)],
    )
    with pytest.raises(PluginExecutionError, match=f"exhausted max_attempts={budget}.*r1"):
        run(backend, max_attempts=budget)
    assert len(backend.calls) == budget


def test_non_retryable_failure_stops_without_consuming_retry_budget() -> None:
    backend = ScriptedRollout(
        GenerationBatch(7, (success("r0"),), (failed("r1", False), failed("r2")))
    )
    with pytest.raises(PluginExecutionError, match="non-retryable.*r1.*service unavailable"):
        run(backend)
    assert len(backend.calls) == 1


@pytest.mark.parametrize("on_retry", [False, True])
def test_changed_reported_version_aborts_without_mixing_results(on_retry: bool) -> None:
    outcomes = [GenerationBatch(8, (success("r0"), success("r1"), success("r2")), ())]
    if on_retry:
        outcomes = [
            GenerationBatch(7, (success("r0"), success("r2")), (failed("r1"),)),
            GenerationBatch(8, (success("r1"),), ()),
        ]
    backend = ScriptedRollout(*outcomes)
    with pytest.raises(WeightSyncError, match="policy_version=8"):
        run(backend)
    assert len(backend.calls) == (2 if on_retry else 1)


@pytest.mark.parametrize(
    "ids", [("r0", "r1"), ("r0", "r1", "foreign"), ("r0", "r1", "r2", "foreign")]
)
def test_report_must_exactly_cover_current_pending_ids(ids: tuple[str, ...], caplog) -> None:
    backend = ScriptedRollout(GenerationBatch(7, (), tuple(failed(rid) for rid in ids)))
    with pytest.raises(ProtocolViolationError, match="mismatched request IDs"):
        run(backend)
    assert len(backend.calls) == 1
    assert not caplog.records  # Reject the whole report before logging/retrying failures.


def test_repeated_completed_id_in_later_report_is_rejected_not_overwritten() -> None:
    backend = ScriptedRollout(
        GenerationBatch(7, (success("r0"), success("r2")), (failed("r1"),)),
        GenerationBatch(7, (success("r1"), success("r0")), ()),
    )
    with pytest.raises(ProtocolViolationError, match="unexpected=.*r0"):
        run(backend)
    assert len(backend.calls) == 2


def test_wrong_return_type_is_checked_before_accessing_policy_version() -> None:
    backend = ScriptedRollout(cast(GenerationBatch, None))
    with pytest.raises(ProtocolViolationError, match="must return GenerationBatch"):
        run(backend)


@pytest.mark.parametrize("kind", ["duplicate", "alignment", "retryable", "schema"])
def test_mutated_report_is_rechecked_without_full_token_scans(kind: str) -> None:
    r0, r1, failure = success("r0"), success("r1"), failed("r2")
    batch = GenerationBatch(7, (r0, r1), (failure,))
    if kind == "duplicate":
        object.__setattr__(r1, "request_id", "r0")
    elif kind == "alignment":
        object.__setattr__(r1, "old_logprobs", ())
    elif kind == "retryable":
        object.__setattr__(failure, "retryable", 1)
    else:
        object.__setattr__(batch, "schema_version", "unknown")
    backend = ScriptedRollout(batch)
    with pytest.raises(ProtocolViolationError):
        run(backend)
    assert len(backend.calls) == 1


@pytest.mark.parametrize("length,reason", [(5, "eos"), (3, "length")])
def test_runtime_does_not_impose_a_plugin_specific_length_limit(length: int, reason: str) -> None:
    record = GenerationResult("r0", (42,) * length, (-0.7,) * length, reason)
    backend = ScriptedRollout(GenerationBatch(7, (record,), ()))
    assert run(backend, [GenerateRequest("r0", (10,))]).results == (record,)


def test_exact_length_limit_is_a_success() -> None:
    record = GenerationResult("r0", (42,) * 4, (-0.7,) * 4, "length")
    backend = ScriptedRollout(GenerationBatch(7, (record,), ()))
    assert run(backend, [GenerateRequest("r0", (10,))]).results == (record,)


def test_trusted_payload_is_not_scanned_and_input_sequence_is_snapshotted() -> None:
    class UnscannableTuple(tuple):
        def __iter__(self):
            raise AssertionError("must not scan tokens or logprobs")

    tokens, logprobs = UnscannableTuple((42, 2)), UnscannableTuple((-0.7, -0.1))
    request = GenerateRequest("r0", tokens)
    record = GenerationResult("r0", tokens, logprobs, "eos")
    inputs = [request]

    class MutatingCallerList(ScriptedRollout):
        def generate(self, requests, **kwargs):
            inputs.clear()
            return super().generate(requests, **kwargs)

    backend = MutatingCallerList(GenerationBatch(7, (record,), ()))
    assert run(backend, inputs).results == (record,)
    assert inputs == []


@pytest.mark.parametrize(
    "requests",
    [[], "bad", {}, [object()], [GenerateRequest("r0", (1,)), GenerateRequest("r0", (2,))]],
)
def test_invalid_inputs_fail_before_backend_execution(requests: object) -> None:
    backend = ScriptedRollout()
    with pytest.raises(ProtocolViolationError):
        run(backend, requests)
    assert backend.calls == []


@pytest.mark.parametrize(
    "field,value,error_type",
    [
        ("max_attempts", 0, ConfigurationError),
        ("max_attempts", -1, ConfigurationError),
        ("max_attempts", True, ConfigurationError),
        ("max_attempts", 1.0, ConfigurationError),
        ("expected_policy_version", -1, ProtocolViolationError),
        ("expected_policy_version", True, ProtocolViolationError),
        ("expected_policy_version", 7.0, ProtocolViolationError),
    ],
)
def test_invalid_controls_fail_before_backend_execution(field, value, error_type) -> None:
    backend = ScriptedRollout()
    with pytest.raises(error_type):
        run(backend, **{field: value})
    assert backend.calls == []


@pytest.mark.parametrize(
    "error",
    [
        WeightSyncError("mismatch"),
        ProtocolViolationError("bad"),
        MemoryError("oom"),
        KeyboardInterrupt(),
    ],
)
def test_system_errors_resource_failure_and_interruptions_propagate_without_retry(error) -> None:
    backend = ScriptedRollout(error)
    with pytest.raises(type(error)) as caught:
        run(backend)
    assert caught.value is error
    assert len(backend.calls) == 1


def test_unknown_exception_is_wrapped_with_cause_without_retry() -> None:
    original = ValueError("backend bug")
    backend = ScriptedRollout(original)
    with pytest.raises(PluginExecutionError, match="attempt=1") as caught:
        run(backend)
    assert caught.value.__cause__ is original
    assert len(backend.calls) == 1


def test_missing_generate_is_a_load_error() -> None:
    with pytest.raises(PluginLoadError, match="callable generate"):
        run(cast(RolloutBackend, object()))


def test_retry_exhaustion_still_releases_resources_in_existing_lifecycle_scope() -> None:
    class BackendConfig(BaseModel):
        model_config = ConfigDict(extra="forbid")

    backend = ScriptedRollout(GenerationBatch(7, (), (failed("r0"),)))
    descriptor = PluginDescriptor(
        PluginMetadata(
            "test_rollout",
            PluginKind.ROLLOUT,
            "0.1",
            SDK_API_VERSION,
            frozenset(),
            frozenset(),
            False,
            False,
            False,
        ),
        BackendConfig,
        lambda: backend,
    )
    with pytest.raises(PluginExecutionError, match="exhausted"):
        with managed_plugin(descriptor, PluginContext(BackendConfig())) as managed:
            run(cast(RolloutBackend, managed), [GenerateRequest("r0", (10,))], max_attempts=1)
    assert backend.events == ["initialize", "shutdown"]


def test_user_options_reach_backend_initialization_and_remain_fixed_across_retries() -> None:
    class BackendConfig(BaseModel):
        model_config = ConfigDict(extra="forbid", frozen=True)
        max_new_tokens: int = Field(strict=True, gt=0)

    class ConfiguredRollout(ScriptedRollout):
        def initialize(self, context: PluginContext) -> None:
            assert isinstance(context.config, BackendConfig)
            self.config = context.config
            self.configs_used = []
            super().initialize(context)

        def generate(self, requests, *, expected_policy_version):
            self.configs_used.append(self.config)
            self.calls.append((tuple(requests), expected_policy_version))
            if len(self.calls) == 1:
                return GenerationBatch(expected_policy_version, (), (failed("r0"),))
            length = self.config.max_new_tokens
            return GenerationBatch(
                expected_policy_version,
                (GenerationResult("r0", (42,) * length, (-0.7,) * length, "length"),),
                (),
            )

    backend = ConfiguredRollout()
    descriptor = PluginDescriptor(
        PluginMetadata(
            "configured",
            PluginKind.ROLLOUT,
            "0.1",
            SDK_API_VERSION,
            frozenset(),
            frozenset(),
            False,
            False,
            False,
        ),
        BackendConfig,
        lambda: backend,
    )
    registry = PluginRegistry()
    registry.register(descriptor)
    selection = PluginSelection(plugin="configured", options={"max_new_tokens": 6})
    config = validate_plugin_options(selection, kind=PluginKind.ROLLOUT, registry=registry)
    with managed_plugin(descriptor, PluginContext(config)) as managed:
        batch = run(cast(RolloutBackend, managed), [GenerateRequest("r0", (10,))])
    assert len(batch.results[0].response_ids) == 6
    assert len(backend.calls) == 2
    assert all(item is config for item in backend.configs_used)
    assert backend.events == ["initialize", "shutdown"]
