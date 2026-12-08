"""CPU forward tests without optional Transformers or external model downloads."""

import math
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from forgerl_pytorch_trainer import PyTorchTrainer, PyTorchTrainerConfig, response_logprobs
from pydantic import ValidationError

from forgerl.config.models import PluginSelection
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.registry import PluginRegistry
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import (
    ConfigurationError,
    PluginContext,
    PluginDescriptor,
    PluginExecutionError,
    PluginKind,
    ProtocolViolationError,
    TrajectoryBatch,
)
from forgerl.sdk.schemas import TRAJECTORY_BATCH_SCHEMA_VERSION


def make_batch():
    # PAD == EOS == 2. First row terminates immediately; second uses all R tokens.
    return TrajectoryBatch(
        schema_version=TRAJECTORY_BATCH_SCHEMA_VERSION,
        request_ids=["short", "long"],
        group_ids=torch.tensor([10, 42]),
        prompt_ids=torch.tensor([[2, 2, 1], [3, 4, 5]]),
        response_ids=torch.tensor([[2, 2, 2], [6, 1, 2]]),
        attention_mask=torch.tensor(
            [[False, False, True, True, False, False], [True, True, True, True, True, True]]
        ),
        response_mask=torch.tensor([[True, False, False], [True, True, True]]),
        old_logprobs=torch.tensor([[-1.0, 0.0, 0.0], [-1.0, -1.0, -1.0]]),
        sequence_rewards=None,
        policy_version=0,
        metadata={},
    )


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(
            torch.arange(49, dtype=torch.float32).reshape(7, 7) * 0.03 + torch.eye(7) * 0.2
        )
        self.config = SimpleNamespace(is_encoder_decoder=False)
        self.calls = []
        self.corrupt = None

    def forward(self, *, input_ids, attention_mask, position_ids, use_cache):
        self.calls.append(
            (input_ids.clone(), attention_mask.clone(), position_ids.clone(), use_cache)
        )
        logits = self.table[input_ids] + position_ids.unsqueeze(-1) * torch.arange(7) * 0.01
        if self.corrupt:
            logits = self.corrupt(logits)
        return SimpleNamespace(logits=logits)


def test_shift_padding_positions_and_probabilities_match_independent_reference():
    model = TinyModel().eval()
    result = response_logprobs(model, make_batch())
    expected = torch.zeros((2, 3))
    # Predictors are last Prompt token, then previous Response tokens, not targets themselves.
    for row, previous_tokens, targets, positions in [
        (0, [1], [2], [0]),
        (1, [5, 6, 1], [6, 1, 2], [2, 3, 4]),
    ]:
        for col, (previous, target, position) in enumerate(
            zip(previous_tokens, targets, positions, strict=True)
        ):
            scores = [
                float(model.table.detach()[previous, token]) + position * token * 0.01
                for token in range(7)
            ]
            expected[row, col] = scores[target] - math.log(sum(math.exp(x) for x in scores))
    torch.testing.assert_close(result, expected, rtol=1e-6, atol=1e-6)
    ids, mask, positions, cache = model.calls[0]
    assert ids.tolist() == [[2, 2, 1, 2, 2, 2], [3, 4, 5, 6, 1, 2]]
    assert positions.tolist() == [[0, 0, 0, 1, 0, 0], [0, 1, 2, 3, 4, 5]]
    assert torch.equal(mask, make_batch().attention_mask)
    assert cache is False and result.dtype == torch.float32
    assert result.requires_grad


def test_batched_left_padding_matches_individual_unpadded_forward():
    model = TinyModel().eval()
    batch = make_batch()
    actual = response_logprobs(model, batch)
    # The short sample, stripped of padding, independently predicts the same EOS.
    single = TrajectoryBatch(
        schema_version=TRAJECTORY_BATCH_SCHEMA_VERSION,
        request_ids=["short"],
        group_ids=torch.tensor([10]),
        prompt_ids=torch.tensor([[1]]),
        response_ids=torch.tensor([[2]]),
        attention_mask=torch.ones((1, 2), dtype=torch.bool),
        response_mask=torch.ones((1, 1), dtype=torch.bool),
        old_logprobs=torch.tensor([[-1.0]]),
        sequence_rewards=None,
        policy_version=0,
        metadata={},
    )
    torch.testing.assert_close(actual[0, :1], response_logprobs(model, single)[0])


def test_gradients_flow_and_inputs_are_not_mutated_or_revalidated(monkeypatch):
    model = TinyModel().eval()
    batch = make_batch()
    tensors = {k: v.clone() for k, v in vars(batch).items() if isinstance(v, torch.Tensor)}

    def reject_validation():
        raise AssertionError("trusted trajectory must not be revalidated")

    monkeypatch.setattr(batch, "validate", reject_validation)
    result = response_logprobs(model, batch)
    result.sum().backward()
    assert torch.isfinite(model.table.grad).all() and model.table.grad.abs().sum() > 0
    for name, value in tensors.items():
        torch.testing.assert_close(getattr(batch, name), value)


def test_nonfinite_inactive_logits_do_not_poison_values_or_gradients():
    model = TinyModel().eval()

    def corrupt(logits):
        mask = torch.zeros_like(logits, dtype=torch.bool)
        mask[0, 3:5] = True  # Logits predicting inactive second/third responses.
        return logits.masked_fill(mask, float("nan"))

    model.corrupt = corrupt
    result = response_logprobs(model, make_batch())
    assert torch.isfinite(result).all() and (result[0, 1:] == 0).all()
    result.sum().backward()
    assert torch.isfinite(model.table.grad).all()


@pytest.mark.parametrize("failure", ["shape", "nonfinite"])
def test_new_engine_output_errors_are_reported(failure):
    model = TinyModel()
    if failure == "shape":
        model.corrupt = lambda logits: logits[:, :-1]
    else:
        model.corrupt = lambda logits: logits * float("nan")
    with pytest.raises(ProtocolViolationError):
        response_logprobs(model, make_batch())


@pytest.fixture
def loader(monkeypatch):
    module = ModuleType("transformers")
    calls = []
    models = []

    class Loader:
        fail_on = None
        encoder = False

        @classmethod
        def from_pretrained(cls, source, **kwargs):
            calls.append((source, kwargs))
            if len(calls) == cls.fail_on:
                raise OSError("load failed")
            model = TinyModel()
            model.config.is_encoder_decoder = cls.encoder
            models.append(model)
            return model

    module.AutoModelForCausalLM = Loader
    monkeypatch.setitem(sys.modules, "transformers", module)
    return Loader, calls, models


def test_two_models_are_independent_and_reference_stays_frozen(loader, tmp_path):
    _, calls, models = loader
    trainer = PyTorchTrainer()
    trainer.initialize(PluginContext(PyTorchTrainerConfig(weights_path=str(tmp_path))))
    assert len(calls) == 2
    assert all(kwargs == {"local_files_only": True, "dtype": torch.float32} for _, kwargs in calls)
    current, reference = models
    assert not current.training and not reference.training
    assert current.table.requires_grad and not reference.table.requires_grad
    batch = make_batch()
    initial = trainer.compute_reference_logprobs(batch).clone()
    current_result = trainer.compute_logprobs(batch)
    ref_result = trainer.compute_reference_logprobs(batch)
    torch.testing.assert_close(current_result, ref_result)
    assert current_result.requires_grad and not ref_result.requires_grad
    current_result.sum().backward()
    assert reference.table.grad is None and current.table.grad is not None
    with torch.no_grad():
        current.table[1, 2] += 0.5
    torch.testing.assert_close(trainer.compute_reference_logprobs(batch), initial)
    assert not torch.allclose(trainer.compute_logprobs(batch), initial)
    trainer.shutdown()
    trainer.shutdown()
    assert trainer._model is None and trainer._reference_model is None and trainer._config is None


def test_lifecycle_and_partial_load_failure(loader, tmp_path):
    fake, calls, _ = loader
    trainer = PyTorchTrainer()
    config = PyTorchTrainerConfig(weights_path=str(tmp_path))
    fake.fail_on = 2
    with pytest.raises(OSError, match="load failed"):
        trainer.initialize(PluginContext(config))
    assert trainer._model is None and trainer._reference_model is None and trainer._config is None
    trainer.shutdown()
    fake.fail_on = None
    trainer.initialize(PluginContext(config))
    with pytest.raises(PluginExecutionError, match="already initialized"):
        trainer.initialize(PluginContext(config))
    assert len(calls) == 4
    trainer.shutdown()
    trainer.initialize(PluginContext(config))
    trainer.shutdown()


def test_missing_local_directory_fails_before_engine_import(loader, tmp_path):
    _, calls, _ = loader
    with pytest.raises(ConfigurationError, match="directory does not exist"):
        PyTorchTrainer().initialize(
            PluginContext(PyTorchTrainerConfig(weights_path=str(tmp_path / "missing")))
        )
    assert not calls


def test_encoder_decoder_is_rejected_before_reference_loading(loader, tmp_path):
    fake, calls, _ = loader
    fake.encoder = True
    with pytest.raises(ConfigurationError, match="decoder-only"):
        PyTorchTrainer().initialize(PluginContext(PyTorchTrainerConfig(weights_path=str(tmp_path))))
    assert len(calls) == 1


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"weights_path": ""},
        {"weights_path": "  "},
        {"weights_path": 1},
        {"weights_path": "dir", "learning_rate": -1e-6},
        {"weights_path": "dir", "device": "cuda"},
    ],
)
def test_configuration_boundary_rejects_invalid_or_unimplemented_fields(options):
    with pytest.raises(ValidationError):
        PyTorchTrainerConfig.model_validate(options)


def test_configuration_is_frozen_and_compute_does_not_revalidate(loader, tmp_path, monkeypatch):
    registry = PluginRegistry()
    registry.register(
        PluginDescriptor(PyTorchTrainer.metadata, PyTorchTrainerConfig, PyTorchTrainer)
    )
    config = validate_plugin_options(
        PluginSelection(plugin="pytorch", options={"weights_path": str(tmp_path)}),
        kind=PluginKind.TRAINER,
        registry=registry,
    )
    with pytest.raises(ValidationError):
        config.weights_path = "changed"

    def reject_validation(*args, **kwargs):
        raise AssertionError("config validation belongs upstream")

    monkeypatch.setattr(PyTorchTrainerConfig, "model_validate", reject_validation)
    with managed_plugin(
        registry.get(PluginKind.TRAINER, "pytorch"), PluginContext(config)
    ) as trainer:
        for _ in range(2):
            assert trainer.compute_logprobs(make_batch()).requires_grad
            assert not trainer.compute_reference_logprobs(make_batch()).requires_grad
