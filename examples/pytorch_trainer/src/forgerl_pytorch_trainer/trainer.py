"""CPU models, response probabilities, algorithm-driven updates and model export."""

from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any, cast

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from forgerl.sdk import (
    SDK_API_VERSION,
    AlgorithmPlugin,
    ConfigurationError,
    PluginContext,
    PluginExecutionError,
    PluginKind,
    PluginMetadata,
    ProtocolViolationError,
    TrajectoryBatch,
)


def response_logprobs(model: Any, trajectories: TrajectoryBatch) -> torch.Tensor:
    """Return [B, R] float32 logprobs without disabling the current-model graph.

    The caller owns model mode/lifecycle and provides valid CPU trajectories
    using this model's vocabulary. Tokenization, grouping, scoring and model
    provenance are upstream responsibilities; none are repeated here.
    The first sampled EOS is active when its response_mask is True, even if
    EOS == PAD. Masked output positions are zero, with zero loss gradient.
    """
    input_ids = torch.cat((trajectories.prompt_ids, trajectories.response_ids), dim=1)
    attention_mask = trajectories.attention_mask
    position_ids = attention_mask.long().cumsum(dim=1) - 1
    position_ids = position_ids.masked_fill(~attention_mask, 0)
    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=False,
    )
    logits: torch.Tensor = output.logits
    # These are fresh engine outputs, not data previously checked by Runtime.
    if logits.ndim != 3 or logits.shape[:2] != input_ids.shape:
        raise ProtocolViolationError("trainer model returned misaligned sequence logits")
    prompt_width = trajectories.prompt_ids.shape[1]
    response_width = trajectories.response_ids.shape[1]
    response_logits = logits[:, prompt_width - 1 : prompt_width + response_width - 1, :]
    mask = trajectories.response_mask
    # Mask before log_softmax: masking NaN padding only afterwards can still
    # contaminate gradients through log_softmax's backward (zero times NaN).
    response_logits = response_logits.float().masked_fill(~mask.unsqueeze(-1), 0.0)
    selected = (
        response_logits.log_softmax(dim=-1)
        .gather(dim=-1, index=trajectories.response_ids.unsqueeze(-1))
        .squeeze(-1)
    )
    if not torch.isfinite(selected[mask]).all().item():
        raise ProtocolViolationError("trainer model produced non-finite response logprobs")
    # Replace irrelevant positions, including any non-finite inactive logits.
    return selected.masked_fill(~mask, 0.0)


class PyTorchTrainerConfig(BaseModel):
    """A local full-model snapshot; CPU and float32 are fixed for this stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    weights_path: str = Field(strict=True, min_length=1)
    learning_rate: float = Field(default=1e-6, gt=0, strict=True, allow_inf_nan=False)
    max_grad_norm: float = Field(default=1.0, gt=0, strict=True, allow_inf_nan=False)

    @field_validator("weights_path")
    @classmethod
    def reject_blank_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("weights_path must not be blank")
        return value


class PyTorchTrainer:
    """Run CPU optimizer steps using an injected SDK algorithm and fixed reference.

    Methods are used only inside the upper caller's managed lifecycle. Config
    and initialization preconditions are not rechecked in the compute path.
    This backend does not certify the model's RL policy version or admission
    of scored training batches; a later training entry must establish those.
    """

    metadata = PluginMetadata(
        name="pytorch",
        kind=PluginKind.TRAINER,
        version="0.1.0.dev0",
        api_version=SDK_API_VERSION,
        required_capabilities=frozenset(),
        optional_capabilities=frozenset(),
        supports_checkpoint=False,
        supports_multiprocessing=False,
        requires_gpu=False,
    )
    config_model = PyTorchTrainerConfig

    def __init__(self) -> None:
        self._config: PyTorchTrainerConfig | None = None
        self._model: object | None = None
        self._reference_model: object | None = None
        self._optimizer: torch.optim.Optimizer | None = None

    def initialize(self, context: PluginContext) -> None:
        if (
            self._config is not None
            or self._model is not None
            or self._reference_model is not None
            or self._optimizer is not None
        ):
            raise PluginExecutionError("pytorch trainer is already initialized")
        config = cast(PyTorchTrainerConfig, context.config)
        if not Path(config.weights_path).is_dir():
            raise ConfigurationError(f"model directory does not exist: {config.weights_path}")
        loader = import_module("transformers").AutoModelForCausalLM
        model = loader.from_pretrained(
            config.weights_path, local_files_only=True, dtype=torch.float32
        )
        if model.config.is_encoder_decoder:
            raise ConfigurationError("pytorch trainer requires a decoder-only model")
        model.to("cpu")
        model.eval()
        model.requires_grad_(True)
        reference = loader.from_pretrained(
            config.weights_path, local_files_only=True, dtype=torch.float32
        )
        reference.to("cpu")
        reference.eval()
        reference.requires_grad_(False)
        # No weight decay: a default penalty must not silently alter the RL objective.
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        # Publish instance state only when both models and optimizer are ready.
        self._model = model
        self._reference_model = reference
        self._config = config
        self._optimizer = optimizer

    def compute_logprobs(self, trajectories: TrajectoryBatch) -> torch.Tensor:
        """Recompute current policy probabilities, retaining enabled autograd."""
        return response_logprobs(cast(Any, self._model), trajectories)

    @torch.no_grad()
    def compute_reference_logprobs(self, trajectories: TrajectoryBatch) -> torch.Tensor:
        """Evaluate the fixed initial reference, without a training graph."""
        return response_logprobs(cast(Any, self._reference_model), trajectories)

    def train_step(
        self, trajectories: TrajectoryBatch, algorithm: AlgorithmPlugin
    ) -> dict[str, float]:
        """Perform one optimizer step and return detached pre-update diagnostics.

        The caller admits scored, complete CPU batches from the current policy,
        maintains version identity and uses each generated batch for one update.
        It also owns both initialized plugin lifetimes and enables autograd.
        No repeated config/lifecycle/schema checks occur in this compute path.

        Failure before optimizer.step leaves parameters unchanged and clears
        gradients. Failure during optimizer.step cannot promise rollback: the
        caller must terminate that run, rather than retrying uncertain state.
        """
        config = cast(PyTorchTrainerConfig, self._config)
        model = cast(Any, self._model)
        optimizer = cast(torch.optim.Optimizer, self._optimizer)
        start = perf_counter()
        optimizer.zero_grad(set_to_none=True)
        try:
            reference = self.compute_reference_logprobs(trajectories)
            current = self.compute_logprobs(trajectories)
            loss = algorithm.compute_loss(
                trajectories, new_logprobs=current, ref_logprobs=reference
            )
            # First consumer of an independently supplied algorithm's new output.
            if loss.ndim != 0 or not torch.isfinite(loss).item():
                raise ProtocolViolationError("trainer algorithm must return a finite scalar loss")
            torch.autograd.backward(loss)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_grad_norm, error_if_nonfinite=True
            )
            # Read diagnostics before the update; there is no output validation
            # after a successful step which could hide that it has happened.
            metrics = {
                "loss": float(loss.detach().item()),
                "grad_norm": float(grad_norm.item()),
                "reward_mean": float(
                    cast(torch.Tensor, trajectories.sequence_rewards).mean().item()
                ),
                "response_tokens": float(trajectories.response_mask.sum().item()),
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
            optimizer.step()
        finally:
            # Neither a successful step nor a failed one leaks stale gradients.
            optimizer.zero_grad(set_to_none=True)
        metrics["step_seconds"] = perf_counter() - start
        return metrics

    def save_model(self, directory: str) -> None:
        """Export current HF model to a new directory, never overwrite a snapshot.

        This exports model/config files only, not reference/optimizer/RNG state.
        It is not an atomic publication or a resumable checkpoint. A failed save
        can leave a partial directory for diagnosis; callers must not publish it.
        """
        destination = Path(directory)
        destination.mkdir(parents=True, exist_ok=False)
        cast(Any, self._model).save_pretrained(str(destination))

    def shutdown(self) -> None:
        """Release held references; safe after partial initialization or repeated calls."""
        self._optimizer = None
        self._model = None
        self._reference_model = None
        self._config = None
