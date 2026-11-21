"""Cheap construction preserves structure; explicit validation checks contents."""

import pickle
from dataclasses import FrozenInstanceError, replace

import pytest

from forgerl.sdk import (
    GenerateRequest,
    GenerationBatch,
    GenerationFailure,
    GenerationResult,
    ProtocolViolationError,
)


def result(request_id: str = "r0") -> GenerationResult:
    return GenerationResult(request_id, (42, 2), (-0.7, -0.1), "eos")


@pytest.mark.parametrize("request_id", ["", " \t", 1, None])
@pytest.mark.parametrize("record_type", [GenerateRequest, GenerationResult, GenerationFailure])
def test_all_records_reject_invalid_ids(request_id: object, record_type: type) -> None:
    fields: dict[str, object] = {"request_id": request_id}
    if record_type is GenerateRequest:
        fields["prompt_ids"] = (10,)
    elif record_type is GenerationResult:
        fields.update(response_ids=(42,), old_logprobs=(-0.7,), finish_reason="eos")
    else:
        fields.update(error_message="unavailable", retryable=True)
    with pytest.raises(ProtocolViolationError, match="request_id"):
        record_type(**fields)


@pytest.mark.parametrize("token_ids", [(), [], [1], "12"])
@pytest.mark.parametrize("field", ["prompt_ids", "response_ids"])
def test_construction_requires_nonempty_token_tuples(token_ids: object, field: str) -> None:
    with pytest.raises(ProtocolViolationError, match=field):
        if field == "prompt_ids":
            GenerateRequest("r0", token_ids)  # type: ignore[arg-type]
        else:
            GenerationResult("r0", token_ids, (-0.7,), "eos")  # type: ignore[arg-type]


@pytest.mark.parametrize("token_ids", [(True,), (False,), (-1,), (1.0,)])
@pytest.mark.parametrize("field", ["prompt_ids", "response_ids"])
def test_token_contents_are_checked_only_on_explicit_validation(
    token_ids: object, field: str
) -> None:
    if field == "prompt_ids":
        record = GenerateRequest("r0", token_ids)  # type: ignore[arg-type]
    else:
        record = GenerationResult("r0", token_ids, (-0.7,), "eos")  # type: ignore[arg-type]
    with pytest.raises(ProtocolViolationError, match=field):
        record.validate()


def test_request_preserves_id_and_tokens_without_model_specific_normalization() -> None:
    token_ids = (0, 1000000000)
    request = GenerateRequest(" r0 ", token_ids)
    assert request.request_id == " r0 "
    assert request.prompt_ids is token_ids
    request.validate()


@pytest.mark.parametrize(
    "logprobs",
    [
        (),
        (-0.7,),
        (-0.7, -0.1, -0.2),
        [-0.7, -0.1],
    ],
)
def test_construction_rejects_misaligned_logprobs_or_wrong_container(logprobs: object) -> None:
    with pytest.raises(ProtocolViolationError, match="old_logprobs"):
        GenerationResult("r0", (42, 2), logprobs, "eos")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "logprobs",
    [
        (0, -0.1),
        (True, -0.1),
        (None, -0.1),
        (0.1, -0.1),
        (float("nan"), -0.1),
        (float("inf"), -0.1),
        (-float("inf"), -0.1),
    ],
)
def test_invalid_logprob_values_are_checked_only_on_explicit_validation(logprobs: object) -> None:
    record = GenerationResult("r0", (42, 2), logprobs, "eos")  # type: ignore[arg-type]
    batch = GenerationBatch(0, (record,), ())
    with pytest.raises(ProtocolViolationError, match="old_logprobs"):
        record.validate()
    with pytest.raises(ProtocolViolationError, match=r"results\[0\].*old_logprobs"):
        batch.validate()


@pytest.mark.parametrize("reason", ["stop", "timeout", "", None, 1, []])
def test_result_rejects_unsupported_finish_reasons(reason: object) -> None:
    with pytest.raises(ProtocolViolationError, match="finish_reason"):
        replace(result(), finish_reason=reason)  # type: ignore[arg-type]


@pytest.mark.parametrize("reason", ["eos", "length"])
def test_result_accepts_zero_logprob_and_retains_unpadded_eos_or_length_output(reason: str) -> None:
    record = GenerationResult("r0", (42, 2), (-1000.0, 0.0), reason)  # type: ignore[arg-type]
    assert record.response_ids == (42, 2)
    assert record.old_logprobs == (-1000.0, 0.0)


@pytest.mark.parametrize("message", ["", " \t", None, 1])
def test_failure_requires_diagnostics(message: object) -> None:
    with pytest.raises(ProtocolViolationError, match="error_message"):
        GenerationFailure("r1", message, True)  # type: ignore[arg-type]


@pytest.mark.parametrize("retryable", [0, 1, "true", None])
def test_failure_requires_boolean_retry_decision(retryable: object) -> None:
    with pytest.raises(ProtocolViolationError, match="retryable"):
        GenerationFailure("r1", "unavailable", retryable)  # type: ignore[arg-type]


@pytest.mark.parametrize("retryable", [True, False])
def test_failure_keeps_reason_and_explicit_retry_decision(retryable: bool) -> None:
    failure = GenerationFailure("r1", " unavailable ", retryable)
    assert failure.error_message == " unavailable "
    assert failure.retryable is retryable


@pytest.mark.parametrize("kind", ["success", "failure", "mixed"])
def test_batch_accepts_all_success_all_failure_and_mixed_reports(kind: str) -> None:
    batch = GenerationBatch(
        policy_version=7,
        results=() if kind == "failure" else (result(),),
        failures=() if kind == "success" else (GenerationFailure("r1", "unavailable", True),),
    )
    assert batch.policy_version == 7
    assert batch.schema_version == "1.0"
    batch.validate()
    assert pickle.loads(pickle.dumps(batch)) == batch


@pytest.mark.parametrize("version", ["", "1.1", 1.0, None])
def test_batch_requires_exact_schema_version(version: object) -> None:
    with pytest.raises(ProtocolViolationError, match="schema_version"):
        GenerationBatch(0, (result(),), (), version)  # type: ignore[arg-type]


@pytest.mark.parametrize("version", [-1, True, False, 1.0, "0", None])
def test_batch_requires_nonnegative_integer_policy_version(version: object) -> None:
    with pytest.raises(ProtocolViolationError, match="policy_version"):
        GenerationBatch(version, (result(),), ())  # type: ignore[arg-type]


def test_batch_rejects_no_outcomes() -> None:
    with pytest.raises(ProtocolViolationError, match="must not be empty"):
        GenerationBatch(0, (), ())


@pytest.mark.parametrize("field", ["results", "failures"])
@pytest.mark.parametrize("value", [[], {}, (object(),)])
def test_batch_rejects_invalid_containers_or_nested_records(field: str, value: object) -> None:
    with pytest.raises(ProtocolViolationError, match=field):
        replace(GenerationBatch(0, (result(),), ()), **{field: value})


@pytest.mark.parametrize("kind", ["results", "failures", "overlap"])
def test_batch_rejects_duplicate_ids_before_any_mapping_can_overwrite_them(kind: str) -> None:
    failure = GenerationFailure("r0", "unavailable", True)
    with pytest.raises(ProtocolViolationError, match="duplicate request_id.*r0"):
        GenerationBatch(
            0,
            (result(), result())
            if kind == "results"
            else ((result(),) if kind == "overlap" else ()),
            (failure, failure) if kind == "failures" else ((failure,) if kind == "overlap" else ()),
        )


def test_batch_does_not_require_ordered_results() -> None:
    batch = GenerationBatch(0, (result("r2"), result("r0")), ())
    assert tuple(record.request_id for record in batch.results) == ("r2", "r0")


@pytest.mark.parametrize("kind", ["request", "result", "failure", "batch"])
def test_records_are_frozen(kind: str) -> None:
    records = {
        "request": GenerateRequest("r0", (10,)),
        "result": result(),
        "failure": GenerationFailure("r1", "unavailable", True),
        "batch": GenerationBatch(0, (result(),), ()),
    }
    record = records[kind]
    field = "policy_version" if kind == "batch" else "request_id"
    with pytest.raises(FrozenInstanceError):
        setattr(record, field, "changed")


@pytest.mark.parametrize("kind", ["result", "failure"])
def test_batch_revalidates_nested_records_at_consumption_boundary(kind: str) -> None:
    success = result()
    failure = GenerationFailure("r1", "unavailable", True)
    batch = GenerationBatch(0, (success,), (failure,))
    if kind == "result":
        object.__setattr__(success, "old_logprobs", (-0.7, float("nan")))
        location = r"results\[0\].*old_logprobs\[1\]"
    else:
        object.__setattr__(failure, "retryable", 1)
        location = r"failures\[0\].*retryable"
    with pytest.raises(ProtocolViolationError, match=location):
        batch.validate()


def test_request_explicit_validation_detects_corruption() -> None:
    request = GenerateRequest("r0", (10,))
    object.__setattr__(request, "prompt_ids", (True,))
    with pytest.raises(ProtocolViolationError, match=r"prompt_ids\[0\]"):
        request.validate()


def test_construction_does_not_iterate_token_or_probability_payloads() -> None:
    class UnscannableTuple(tuple):
        def __iter__(self):
            raise AssertionError("construction must not scan payloads")

    tokens = UnscannableTuple((42,) * 8192)
    logprobs = UnscannableTuple((-0.7,) * 8192)
    request = GenerateRequest("r0", tokens)
    success = GenerationResult(request.request_id, tokens, logprobs, "length")
    batch = GenerationBatch(0, (success,), ())
    assert batch.results[0].response_ids is tokens
    assert batch.results[0].old_logprobs is logprobs


def test_explicit_validation_detects_invalid_input_after_deserialization() -> None:
    request = GenerateRequest("r0", (-1,))
    restored = pickle.loads(pickle.dumps(request))
    with pytest.raises(ProtocolViolationError, match=r"prompt_ids\[0\]"):
        restored.validate()


def test_batch_construction_still_rejects_invalid_nested_id() -> None:
    success = result()
    object.__setattr__(success, "request_id", [])
    with pytest.raises(ProtocolViolationError, match=r"results\[0\].*request_id"):
        GenerationBatch(0, (success,), ())


def test_batch_rejects_a_record_in_the_wrong_outcome_collection() -> None:
    with pytest.raises(ProtocolViolationError, match=r"results\[0\].*GenerationResult"):
        GenerationBatch(0, (GenerationFailure("r0", "failed", False),), ())  # type: ignore[arg-type]
