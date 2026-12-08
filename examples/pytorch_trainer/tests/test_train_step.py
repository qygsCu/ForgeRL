"""Optimizer execution, algorithm injection, failure boundaries and model export."""

from pathlib import Path

import pytest
import torch
from forgerl_pytorch_trainer import PyTorchTrainer, PyTorchTrainerConfig
from pydantic import ValidationError
from test_logprobs import loader as loader
from test_logprobs import make_batch

from forgerl.sdk import PluginContext, ProtocolViolationError, TrainerBackend


class RecordingAlgorithm:
    def __init__(self):
        self.calls = []
        self.error = None
        self.mode = "normal"

    def initialize(self, context):
        pass

    def shutdown(self):
        pass

    def compute_loss(self, trajectories, *, new_logprobs, ref_logprobs):
        assert new_logprobs.requires_grad and not ref_logprobs.requires_grad
        self.calls.append(trajectories)
        if self.error:
            raise self.error
        if self.mode == "vector":
            return new_logprobs[trajectories.response_mask]
        if self.mode == "nan_loss":
            return new_logprobs.sum() * float("nan")
        if self.mode == "detached":
            return torch.tensor(1.0)
        if self.mode == "nan_gradient":
            new_logprobs.register_hook(lambda gradient: torch.full_like(gradient, float("nan")))
        if self.mode == "zero":
            return new_logprobs.sum() * 0
        advantage = torch.tensor([-1.0, 1.0]).unsqueeze(1).expand_as(new_logprobs)
        return (-new_logprobs * advantage + 0.1 * (new_logprobs - ref_logprobs).square())[
            trajectories.response_mask
        ].mean()


def training_batch():
    batch = make_batch()
    batch.prompt_ids[0] = batch.prompt_ids[1]
    batch.attention_mask[:, :3] = True
    batch.group_ids[:] = 10
    batch.sequence_rewards = torch.tensor([0.0, 1.0])
    return batch


def initialize(tmp_path, **options):
    trainer = PyTorchTrainer()
    trainer.initialize(PluginContext(PyTorchTrainerConfig(weights_path=str(tmp_path), **options)))
    return trainer


def test_real_optimizer_updates_current_and_preserves_reference(loader, tmp_path):
    _, _, models = loader
    trainer: TrainerBackend = initialize(tmp_path, learning_rate=0.01)
    current, reference = models
    before = current.table.detach().clone()
    ref_before = reference.table.detach().clone()
    algorithm = RecordingAlgorithm()
    batch = training_batch()
    metrics = trainer.train_step(batch, algorithm)
    assert algorithm.calls == [batch]
    assert not torch.equal(current.table, before)
    torch.testing.assert_close(reference.table, ref_before)
    assert reference.table.grad is None and current.table.grad is None
    assert all(type(value) is float for value in metrics.values())
    assert metrics["grad_norm"] > 0 and metrics["step_seconds"] > 0
    assert metrics["learning_rate"] == 0.01
    assert metrics["reward_mean"] == 0.5 and metrics["response_tokens"] == 4


def test_optimizer_persists_and_gradients_do_not_accumulate(loader, tmp_path):
    _, _, models = loader
    trainer = initialize(tmp_path)
    current = models[0]
    optimizer = trainer._optimizer
    batch = training_batch()
    algorithm = RecordingAlgorithm()
    current.table.grad = torch.full_like(current.table, 1000.0)
    for _ in range(2):
        with torch.no_grad():
            batch.old_logprobs = trainer.compute_logprobs(batch)
        metrics = trainer.train_step(batch, algorithm)
        assert metrics["grad_norm"] < 1000
        assert current.table.grad is None
        assert trainer._optimizer is optimizer
    assert optimizer.state[current.table]["step"].item() == 2
    trainer.shutdown()
    assert trainer._optimizer is None


def test_gradient_norm_reports_before_clipping_and_optimizer_sees_clipped_gradients(
    loader, tmp_path, monkeypatch
):
    _, _, models = loader
    trainer = initialize(tmp_path, max_grad_norm=1e-4)
    optimizer = trainer._optimizer
    actual_step = optimizer.step
    observed = []

    def checked_step():
        observed.append(models[0].table.grad.norm().item())
        actual_step()

    monkeypatch.setattr(optimizer, "step", checked_step)
    metrics = trainer.train_step(training_batch(), RecordingAlgorithm())
    assert metrics["grad_norm"] > 1e-4
    assert len(observed) == 1 and observed[0] <= 1.001e-4


@pytest.mark.parametrize(
    "mode,error",
    [
        ("vector", ProtocolViolationError),
        ("nan_loss", ProtocolViolationError),
        ("detached", RuntimeError),
        ("nan_gradient", RuntimeError),
    ],
)
def test_failure_before_step_preserves_parameters_and_cleans_gradients(
    loader, tmp_path, mode, error
):
    _, _, models = loader
    trainer = initialize(tmp_path)
    current = models[0]
    before = current.table.detach().clone()
    algorithm = RecordingAlgorithm()
    algorithm.mode = mode
    with pytest.raises(error):
        trainer.train_step(training_batch(), algorithm)
    torch.testing.assert_close(current.table, before)
    assert current.table.grad is None and not trainer._optimizer.state


def test_unknown_algorithm_exception_propagates_without_step(loader, tmp_path):
    trainer = initialize(tmp_path)
    algorithm = RecordingAlgorithm()
    algorithm.error = ValueError("algorithm failed")
    with pytest.raises(ValueError, match="algorithm failed"):
        trainer.train_step(training_batch(), algorithm)
    assert not trainer._optimizer.state


def test_zero_loss_and_zero_gradient_are_not_automatically_skipped(loader, tmp_path):
    trainer = initialize(tmp_path)
    algorithm = RecordingAlgorithm()
    algorithm.mode = "zero"
    metrics = trainer.train_step(training_batch(), algorithm)
    assert metrics["loss"] == 0 and metrics["grad_norm"] == 0
    assert trainer._optimizer.state[trainer._model.table]["step"].item() == 1


def test_optimizer_exception_is_not_claimed_as_success_or_rolled_back(
    loader, tmp_path, monkeypatch
):
    trainer = initialize(tmp_path)

    def partial_step():
        with torch.no_grad():
            trainer._model.table[0, 0] = 123
        raise RuntimeError("partial optimizer failure")

    monkeypatch.setattr(trainer._optimizer, "step", partial_step)
    with pytest.raises(RuntimeError, match="partial optimizer failure"):
        trainer.train_step(training_batch(), RecordingAlgorithm())
    assert trainer._model.table[0, 0].item() == 123
    assert trainer._model.table.grad is None


def test_save_exports_current_model_and_rejects_existing_directory(loader, tmp_path, monkeypatch):
    trainer = initialize(tmp_path)
    trainer.train_step(training_batch(), RecordingAlgorithm())

    def save(directory):
        torch.save(trainer._model.state_dict(), Path(directory) / "weights.pt")

    monkeypatch.setattr(trainer._model, "save_pretrained", save, raising=False)
    destination = tmp_path / "export"
    trainer.save_model(str(destination))
    state = torch.load(destination / "weights.pt", weights_only=True)
    torch.testing.assert_close(state["table"], trainer._model.table)
    with pytest.raises(FileExistsError):
        trainer.save_model(str(destination))


def test_save_failure_leaves_unpublished_partial_directory(loader, tmp_path, monkeypatch):
    trainer = initialize(tmp_path)

    def failed_save(directory):
        (Path(directory) / "partial").write_text("incomplete", encoding="utf-8")
        raise OSError("disk error")

    monkeypatch.setattr(trainer._model, "save_pretrained", failed_save, raising=False)
    destination = tmp_path / "failed-export"
    with pytest.raises(OSError, match="disk error"):
        trainer.save_model(str(destination))
    assert (destination / "partial").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("learning_rate", 0.0),
        ("learning_rate", -1.0),
        ("learning_rate", float("inf")),
        ("learning_rate", "0.1"),
        ("learning_rate", True),
        ("max_grad_norm", 0.0),
        ("max_grad_norm", float("nan")),
        ("max_grad_norm", True),
    ],
)
def test_training_config_is_checked_once_at_boundary(field, value):
    with pytest.raises(ValidationError):
        PyTorchTrainerConfig.model_validate({"weights_path": "dir", field: value})
