"""Deterministic engine double checks batching and sampled-token bookkeeping."""

import hashlib
import json
import math
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from forgerl_huggingface_rollout import HuggingFaceRollout, HuggingFaceRolloutConfig

from forgerl.runtime.rollouts import generate_with_retries
from forgerl.sdk import (
    ConfigurationError,
    GenerateRequest,
    PluginExecutionError,
    ProtocolViolationError,
    WeightSnapshot,
    WeightSyncError,
)


def make_snapshot(directory, version):
    directory.mkdir()
    raw_weights = b"new model weights"
    (directory / "weights.bin").write_bytes(raw_weights)
    raw = json.dumps(
        {
            "schema_version": "1.0",
            "policy_version": version,
            "files": {"weights.bin": hashlib.sha256(raw_weights).hexdigest()},
        }
    ).encode()
    (directory / "manifest.json").write_bytes(raw)
    return WeightSnapshot(
        "1.0", version, "full", str(directory), "sha256:" + hashlib.sha256(raw).hexdigest(), {}
    )


class Model:
    def __init__(self, responses=None, eos=2, pad=2):
        self.config = SimpleNamespace(max_position_embeddings=100)
        # Poisoned saved defaults must not become the active sampling config.
        self.generation_config = SimpleNamespace(
            eos_token_id=eos,
            pad_token_id=pad,
            top_k=50,
            forced_eos_token_id=2,
        )
        self.responses = responses or {}
        self.calls = []
        self.error = None
        self.corrupt = None

    def eval(self):
        return self

    def generate(self, *, input_ids, attention_mask, generation_config):
        assert torch.is_inference_mode_enabled()
        self.calls.append((input_ids.clone(), attention_mask.clone(), generation_config))
        if self.error:
            raise self.error
        settings = generation_config
        assert settings.do_sample and settings.top_k == 0 and settings.top_p == 1.0
        assert settings.temperature == 1.0 and settings.forced_eos_token_id is None
        assert settings.num_beams == settings.num_return_sequences == 1
        rows = [self.responses.get(int(ids[-1]), [7, 2]) for ids in input_ids]
        steps = max(len(tokens) for tokens in rows)
        generated = torch.tensor(
            [tokens + [settings.pad_token_id] * (steps - len(tokens)) for tokens in rows],
            dtype=torch.int64,
        )
        scores = tuple(
            torch.stack(
                [
                    torch.arange(16, dtype=torch.float32) * (0.03 * (row + 1) + step * 0.02)
                    for row in range(len(rows))
                ]
            )
            for step in range(steps)
        )
        output = SimpleNamespace(sequences=torch.cat((input_ids, generated), 1), logits=scores)
        if self.corrupt:
            self.corrupt(output)
        return output


@pytest.fixture
def setup_backend(monkeypatch):
    module = ModuleType("transformers")
    module.GenerationConfig = SimpleNamespace
    monkeypatch.setitem(sys.modules, "transformers", module)

    def make(model=None, limit=4, batch_size=2):
        backend = HuggingFaceRollout()
        backend._config = HuggingFaceRolloutConfig(
            model_name="test/model",
            policy_version=7,
            max_new_tokens=limit,
            batch_size=batch_size,
        )
        backend._policy_version = 7
        backend._model = model or Model()
        return backend

    return make


def test_verified_load_changes_actual_model_then_version(setup_backend, monkeypatch, tmp_path):
    backend = setup_backend(Model({1: [7, 2]}))
    old_config = backend._config
    snapshot = make_snapshot(tmp_path / "v8", 8)
    calls = []

    class Loader:
        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append((source, kwargs))
            assert (Path(source) / "weights.bin").read_bytes() == b"new model weights"
            model = Model({1: [8, 2]})
            model.config.is_encoder_decoder = False
            model.can_generate = lambda: True
            model.to = lambda device: model
            return model

    monkeypatch.setattr(sys.modules["transformers"], "AutoModelForCausalLM", Loader, raising=False)
    backend.load_weights(snapshot)
    result = backend.generate([GenerateRequest("r", (1,))], expected_policy_version=8)
    assert result.policy_version == 8 and result.results[0].response_ids == (8, 2)
    assert backend._config is old_config  # Generation parameters were not rebuilt.
    assert calls[0][1]["local_files_only"] is True
    with pytest.raises(WeightSyncError):
        backend.generate([GenerateRequest("r", (1,))], expected_policy_version=7)


@pytest.mark.parametrize("failure", ["hash", "load", "model"])
def test_failed_reload_preserves_old_actual_model_and_version(
    setup_backend, monkeypatch, tmp_path, failure
):
    backend = setup_backend()
    old_model = backend._model
    snapshot = make_snapshot(tmp_path / "v8", 8)
    calls = []
    if failure == "hash":
        (Path(snapshot.uri) / "weights.bin").write_bytes(b"tampered")

    class Loader:
        @staticmethod
        def from_pretrained(source, **kwargs):
            calls.append(source)
            if failure == "load":
                raise OSError("load failed")
            model = Model()
            model.config.is_encoder_decoder = True
            model.to = lambda device: model
            return model

    monkeypatch.setattr(sys.modules["transformers"], "AutoModelForCausalLM", Loader, raising=False)
    with pytest.raises((WeightSyncError, OSError, ConfigurationError)):
        backend.load_weights(snapshot)
    assert backend._model is old_model and backend._policy_version == 7
    assert len(calls) == (0 if failure == "hash" else 1)
    assert (
        backend.generate([GenerateRequest("r", (1,))], expected_policy_version=7).policy_version
        == 7
    )


@pytest.mark.parametrize("count", [1, 2, 3, 4, 5])
def test_chunks_cover_every_request_without_empty_or_oversized_calls(setup_backend, count):
    backend = setup_backend()
    requests = [GenerateRequest(f"r{i}", (1,)) for i in range(count)]
    batch = backend.generate(requests, expected_policy_version=7)
    assert [item.request_id for item in batch.results] == [item.request_id for item in requests]
    assert [call[0].shape[0] for call in backend._model.calls] == [
        min(2, count - i) for i in range(0, count, 2)
    ]
    assert batch.policy_version == 7 and batch.failures == ()


def test_left_padding_early_eos_and_independent_probability_reference(setup_backend):
    model = Model({1: [2], 5: [8, 9, 2]})
    backend = setup_backend(model)
    batch = backend.generate(
        [GenerateRequest("short", (1,)), GenerateRequest("long", (3, 4, 5))],
        expected_policy_version=7,
    )
    ids, mask, _ = model.calls[0]
    assert ids.tolist() == [[2, 2, 1], [3, 4, 5]]
    assert mask.tolist() == [[0, 0, 1], [1, 1, 1]]
    assert batch.results[0].response_ids == (2,)
    assert batch.results[1].response_ids == (8, 9, 2)
    assert all(item.finish_reason == "eos" for item in batch.results)
    for row, item in enumerate(batch.results):
        for step, (token, actual) in enumerate(
            zip(item.response_ids, item.old_logprobs, strict=True)
        ):
            scale = 0.03 * (row + 1) + step * 0.02
            expected = token * scale - math.log(sum(math.exp(i * scale) for i in range(16)))
            assert actual == pytest.approx(expected, abs=1e-6)
    batch.validate()


def test_multiple_eos_and_generated_pad_token_are_not_confused(setup_backend):
    model = Model({1: [0, 7, 3]}, eos=[2, 3], pad=0)
    batch = setup_backend(model).generate([GenerateRequest("r", (1,))], expected_policy_version=7)
    assert batch.results[0].response_ids == (0, 7, 3)
    assert batch.results[0].finish_reason == "eos"


def test_no_eos_stops_at_limit_and_missing_pad_has_safe_fallback(setup_backend):
    model = Model({1: [6, 7, 8, 9]}, eos=None, pad=None)
    batch = setup_backend(model).generate([GenerateRequest("r", (1,))], expected_policy_version=7)
    assert batch.results[0].finish_reason == "length"
    assert batch.results[0].response_ids == (6, 7, 8, 9)
    assert model.calls[0][2].pad_token_id == 0


def test_eos_at_exact_limit_is_still_eos_completion(setup_backend):
    model = Model({1: [6, 7, 8, 2]})
    batch = setup_backend(model).generate([GenerateRequest("r", (1,))], expected_policy_version=7)
    assert batch.results[0].response_ids == (6, 7, 8, 2)
    assert batch.results[0].finish_reason == "eos"


@pytest.mark.parametrize("tokens", [[], [7], [7, 8, 9, 10, 11]])
def test_empty_premature_or_overlong_response_is_not_delivered(setup_backend, tokens):
    backend = setup_backend(Model({1: tokens}))
    with pytest.raises(ProtocolViolationError):
        backend.generate([GenerateRequest("r", (1,))], expected_policy_version=7)


@pytest.mark.parametrize("kind", ["prefix", "missing_logits", "logit_shape", "nonfinite"])
def test_bad_engine_output_rejected(setup_backend, kind):
    model = Model()

    def corrupt(output):
        if kind == "prefix":
            output.sequences[0, 0] = 15
        elif kind == "missing_logits":
            output.logits = None
        elif kind == "logit_shape":
            output.logits = (torch.zeros(16),) * 2
        else:
            output.logits[0][0, 7] = float("nan")

    model.corrupt = corrupt
    with pytest.raises(ProtocolViolationError):
        setup_backend(model).generate([GenerateRequest("r", (1,))], expected_policy_version=7)


@pytest.mark.parametrize(
    "requests", [[], "bad", [object()], [GenerateRequest("r", (1,)), GenerateRequest("r", (1,))]]
)
def test_runtime_rejects_bad_requests_before_calling_plugin(setup_backend, requests):
    backend = setup_backend()
    with pytest.raises(ProtocolViolationError):
        generate_with_retries(backend, requests, expected_policy_version=7)
    assert backend._model.calls == []


@pytest.mark.parametrize("version", [-1, True, 7.0])
def test_runtime_rejects_bad_version_before_calling_plugin(setup_backend, version):
    backend = setup_backend()
    with pytest.raises(ProtocolViolationError):
        generate_with_retries(
            backend, [GenerateRequest("r", (1,))], expected_policy_version=version
        )
    assert backend._model.calls == []


def test_version_guard_and_lifecycle(setup_backend):
    backend = setup_backend()
    with pytest.raises(WeightSyncError):
        backend.generate([GenerateRequest("r", (1,))], expected_policy_version=8)
    backend.shutdown()
    with pytest.raises(PluginExecutionError):
        backend.generate([GenerateRequest("r", (1,))], expected_policy_version=7)


def test_plugin_does_not_repeat_request_structure_validation(setup_backend, monkeypatch):
    requests = (GenerateRequest("r", (1,)),)
    backend = setup_backend()

    def unexpected_validation(self):
        raise AssertionError("request structure was validated by the caller")

    monkeypatch.setattr(GenerateRequest, "validate_structure", unexpected_validation)
    assert backend.generate(requests, expected_policy_version=7).results[0].request_id == "r"


def test_context_overflow_and_engine_exception_abort(setup_backend):
    model = Model()
    model.config.max_position_embeddings = 3
    backend = setup_backend(model)
    with pytest.raises(ConfigurationError):
        backend.generate([GenerateRequest("r", (1,))], expected_policy_version=7)
    assert model.calls == []
    model.config.max_position_embeddings = 100
    model.error = MemoryError("out of memory")
    with pytest.raises(MemoryError):
        backend.generate([GenerateRequest("r", (1,))], expected_policy_version=7)


def test_later_microbatch_failure_does_not_return_partial_results(setup_backend):
    class BrokenLater(Model):
        def generate(self, **kwargs):
            if self.calls:
                raise RuntimeError("second chunk failed")
            return super().generate(**kwargs)

    backend = setup_backend(BrokenLater(), batch_size=1)
    with pytest.raises(RuntimeError, match="second chunk"):
        backend.generate(
            [GenerateRequest("r0", (1,)), GenerateRequest("r1", (1,))], expected_policy_version=7
        )


def test_single_request_timeout_becomes_a_failure_with_no_fake_response(setup_backend):
    model = Model()
    model.error = TimeoutError("temporary generation timeout")
    batch = setup_backend(model).generate([GenerateRequest("r0", (1,))], expected_policy_version=7)
    assert batch.results == ()
    assert len(batch.failures) == 1
    assert batch.failures[0].request_id == "r0"
    assert batch.failures[0].retryable is True
    assert "timeout" in batch.failures[0].error_message
    assert len(model.calls) == 1  # Backend must not retry.


def test_empty_timeout_message_still_produces_valid_diagnostics(setup_backend):
    model = Model()
    model.error = TimeoutError()
    batch = setup_backend(model).generate([GenerateRequest("r", (1,))], expected_policy_version=7)
    assert batch.failures[0].error_message == "model.generate timed out"


def test_multi_request_timeout_is_not_misclassified_as_individual_failures(setup_backend):
    model = Model()
    error = TimeoutError("batch timed out")
    model.error = error
    with pytest.raises(TimeoutError) as caught:
        setup_backend(model).generate(
            [GenerateRequest("r0", (1,)), GenerateRequest("r1", (1,))],
            expected_policy_version=7,
        )
    assert caught.value is error
    assert len(model.calls) == 1


@pytest.mark.parametrize("use_runtime", [False, True])
def test_isolated_timeout_preserves_other_results_and_runtime_retries_only_failure(
    setup_backend, use_runtime
):
    class Flaky(Model):
        def __init__(self):
            super().__init__()
            self.attempts = []
            self.failed_once = False

        def generate(self, **kwargs):
            token = int(kwargs["input_ids"][0, -1])
            self.attempts.append(token)
            if token == 3 and not self.failed_once:
                self.failed_once = True
                raise TimeoutError("temporary timeout for one request")
            return super().generate(**kwargs)

    model = Flaky()
    backend = setup_backend(model, batch_size=1)
    requests = [
        GenerateRequest("r0", (1,)),
        GenerateRequest("r1", (3,)),
        GenerateRequest("r2", (4,)),
    ]
    if use_runtime:
        batch = generate_with_retries(backend, requests, expected_policy_version=7)
        assert [item.request_id for item in batch.results] == ["r0", "r1", "r2"]
        assert batch.failures == ()
        assert model.attempts == [1, 3, 4, 3]
    else:
        batch = backend.generate(requests, expected_policy_version=7)
        assert [item.request_id for item in batch.results] == ["r0", "r2"]
        assert [item.request_id for item in batch.failures] == ["r1"]
        assert model.attempts == [1, 3, 4]


@pytest.mark.parametrize(
    "error",
    [ConfigurationError("bad config"), RuntimeError("unknown engine bug"), MemoryError("OOM")],
)
def test_nontransient_single_request_errors_still_propagate(setup_backend, error):
    model = Model()
    model.error = error
    with pytest.raises(type(error)) as caught:
        setup_backend(model).generate([GenerateRequest("r", (1,))], expected_policy_version=7)
    assert caught.value is error
