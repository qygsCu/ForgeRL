"""CPU Transformers rollout with bounded microbatches and unpadded results."""

from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import Any, Self, cast

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from forgerl.sdk import (
    SDK_API_VERSION,
    ConfigurationError,
    GenerateRequest,
    GenerationBatch,
    GenerationFailure,
    GenerationResult,
    PluginContext,
    PluginExecutionError,
    PluginKind,
    PluginMetadata,
    ProtocolViolationError,
    WeightSnapshot,
    WeightSyncError,
)
from forgerl.sdk.weights import verify_weight_snapshot


class HuggingFaceRolloutConfig(BaseModel):
    """Plugin-owned settings, fixed until shutdown and reinitialization.

    First implementation target: local full-model directory or Hub model, CPU, float32,
    temperature=1, no distribution modifications. Tokenization stays outside.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    weights_path: str | None = Field(default=None, strict=True, min_length=1)
    model_name: str | None = Field(default=None, strict=True, min_length=1)
    policy_version: int = Field(strict=True, ge=0)
    max_new_tokens: int = Field(strict=True, gt=0)
    batch_size: int = Field(strict=True, gt=0, default=32)

    @field_validator("weights_path", "model_name")
    @classmethod
    def reject_blank_source(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("model source must not be blank")
        return value

    @model_validator(mode="after")
    def require_one_source(self) -> Self:
        if (self.weights_path is None) == (self.model_name is None):
            raise ValueError("provide exactly one of weights_path or model_name")
        return self


class HuggingFaceRollout:
    """Generate with one fixed model version and plugin-owned sampling settings.

    No model loading in __init__. A single caller serializes synchronous weight
    replacement and generation; concurrent hot swap/internal retries are unsupported.
    """

    metadata = PluginMetadata(
        name="huggingface",
        kind=PluginKind.ROLLOUT,
        version="0.1.0.dev0",
        api_version=SDK_API_VERSION,
        required_capabilities=frozenset(),
        optional_capabilities=frozenset(),
        supports_checkpoint=False,
        supports_multiprocessing=False,
        requires_gpu=False,
    )
    config_model = HuggingFaceRolloutConfig

    def __init__(self) -> None:
        self._config: HuggingFaceRolloutConfig | None = None
        # Optional Transformers dependency is imported only during initialization.
        self._model: object | None = None
        self._policy_version: int | None = None

    def initialize(self, context: PluginContext) -> None:
        if self._model is not None or self._config is not None or self._policy_version is not None:
            raise PluginExecutionError("huggingface rollout is already initialized")
        # managed_plugin has checked config_model; the plugin trusts this boundary.
        config = cast(HuggingFaceRolloutConfig, context.config)
        if config.model_name is not None:
            source = config.model_name
            local_files_only = False
        else:
            # The validated config guarantees exactly one source.
            source = cast(str, config.weights_path)
            if Path(source).is_dir():
                local_files_only = True
            else:
                raise ConfigurationError(f"model directory does not exist: {config.weights_path}")
        import torch

        AutoModelForCausalLM = import_module("transformers").AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            source,
            local_files_only=local_files_only,
            dtype=torch.float32,
        )
        model.to("cpu")
        model.eval()
        if model.config.is_encoder_decoder or not model.can_generate():
            raise ConfigurationError("huggingface rollout requires a generative decoder-only model")
        if model.generation_config is None:
            raise ConfigurationError("model must provide generation_config")

        # Publish state only after every loading/setup step succeeds.
        self._model = model
        self._config = config
        self._policy_version = config.policy_version

    def load_weights(self, snapshot: WeightSnapshot) -> None:
        """Verify and stage full CPU weights before switching actual version.

        The upper caller owns initialization and serializes calls. The manifest
        and files are resources checked at this loading boundary, not repeated
        validation of config or caller-owned descriptor structure.
        """
        import torch

        directory = verify_weight_snapshot(snapshot)
        loader = import_module("transformers").AutoModelForCausalLM
        model = loader.from_pretrained(str(directory), local_files_only=True, dtype=torch.float32)
        model.to("cpu")
        model.eval()
        if (
            model.config.is_encoder_decoder
            or not model.can_generate()
            or model.generation_config is None
        ):
            raise ConfigurationError("snapshot requires a generative decoder-only model")
        self._model = model
        self._policy_version = snapshot.policy_version

    def generate(
        self,
        requests: Sequence[GenerateRequest],
        *,
        expected_policy_version: int,
    ) -> GenerationBatch:
        if self._model is None or self._config is None or self._policy_version is None:
            raise PluginExecutionError("huggingface rollout must be initialized before generate")
        if expected_policy_version != self._policy_version:
            raise WeightSyncError(
                f"huggingface rollout loaded policy_version={self._policy_version}; "
                f"expected {expected_policy_version}"
            )

        # Runtime owns input validation. Snapshot the container for iteration,
        # without rechecking IDs, record structure, or the version's type/range.
        inputs = tuple(requests)

        results: list[GenerationResult] = []
        failures: list[GenerationFailure] = []
        for start in range(0, len(inputs), self._config.batch_size):
            for outcome in self._generate_minibatch(
                inputs[start : start + self._config.batch_size]
            ):
                if isinstance(outcome, GenerationFailure):
                    failures.append(outcome)
                else:
                    results.append(outcome)
        return GenerationBatch(self._policy_version, tuple(results), tuple(failures))

    def _generate_minibatch(
        self, requests: tuple[GenerateRequest, ...]
    ) -> tuple[GenerationResult | GenerationFailure, ...]:
        """Process a nonempty chunk after generate's lifecycle/version checks.

        Only generate calls this private helper. Casts express that precondition
        and the optional Transformers API; they do not perform runtime checks.
        Full-vocabulary logits are released before the next chunk.
        """
        import torch

        model = cast(Any, self._model)
        config = cast(HuggingFaceRolloutConfig, self._config)
        saved_config = model.generation_config
        eos = getattr(saved_config, "eos_token_id", None)
        eos_ids = [] if eos is None else ([eos] if type(eos) is int else eos)
        if not isinstance(eos_ids, list) or any(type(t) is not int or t < 0 for t in eos_ids):
            raise ConfigurationError(
                "eos_token_id must be a non-negative int, list of ints, or None"
            )
        pad = getattr(saved_config, "pad_token_id", None)
        if pad is None:
            pad = eos_ids[0] if eos_ids else 0
        if type(pad) is not int or pad < 0:
            raise ConfigurationError("pad_token_id must be a non-negative integer")

        batch_size = len(requests)
        prompt_width = max(len(request.prompt_ids) for request in requests)
        limit = config.max_new_tokens
        context_limit = getattr(model.config, "max_position_embeddings", None)
        if type(context_limit) is int and prompt_width + limit > context_limit:
            raise ConfigurationError("prompt plus max_new_tokens exceeds model context length")
        input_ids = torch.full((batch_size, prompt_width), pad, dtype=torch.int64)
        attention_mask = torch.zeros_like(input_ids)
        for row, request in enumerate(requests):
            length = len(request.prompt_ids)
            input_ids[row, -length:] = torch.tensor(request.prompt_ids, dtype=torch.int64)
            attention_mask[row, -length:] = 1

        # Fresh HF config avoids inheriting checkpoint top-k/penalty/forced-EOS
        # settings. Only EOS/PAD are taken from the checkpoint. This is not a
        # ForgeRL public call configuration; all knobs come from initialization.
        hf_config = import_module("transformers").GenerationConfig(
            max_new_tokens=limit,
            do_sample=True,
            num_beams=1,
            num_return_sequences=1,
            temperature=1.0,
            top_k=0,
            top_p=1.0,
            repetition_penalty=1.0,
            eos_token_id=eos_ids or None,
            pad_token_id=pad,
            forced_bos_token_id=None,
            forced_eos_token_id=None,
            return_dict_in_generate=True,  # Return structured output; logits are normalized below.
            output_logits=True,
            output_scores=False,
            use_cache=True,
        )
        with torch.inference_mode():
            model.eval()
            try:
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    generation_config=hf_config,
                )
            except TimeoutError as exc:
                # Only a singleton call gives an unambiguous request identity.
                # Do not split/retry a failed multi-request call or guess which
                # rows succeeded. All other exceptions deliberately propagate.
                if batch_size != 1:
                    raise
                return (
                    GenerationFailure(
                        requests[0].request_id,
                        str(exc).strip() or "model.generate timed out",
                        retryable=True,
                    ),
                )
            sequences = getattr(output, "sequences", None)
            logits = getattr(output, "logits", None)
            if (
                not isinstance(sequences, torch.Tensor)
                or sequences.ndim != 2
                or sequences.dtype != torch.int64
                or sequences.device.type != "cpu"
                or sequences.shape[0] != batch_size
                or not torch.equal(sequences[:, :prompt_width], input_ids)
            ):
                raise ProtocolViolationError(
                    "HF returned invalid sequences or changed prompt prefix"
                )
            responses = sequences[:, prompt_width:]
            steps = responses.shape[1]
            if not 0 < steps <= limit or not isinstance(logits, tuple) or len(logits) != steps:
                raise ProtocolViolationError("HF response/logit lengths are empty or inconsistent")
            selected_logprobs = []
            for step, scores in enumerate(logits):
                if (
                    not isinstance(scores, torch.Tensor)
                    or scores.ndim != 2
                    or scores.shape[0] != batch_size
                    or not scores.is_floating_point()
                    or scores.device.type != "cpu"
                ):
                    raise ProtocolViolationError("HF returned invalid per-step logits")
                token_ids = responses[:, step : step + 1]
                if (token_ids < 0).any() or (token_ids >= scores.shape[1]).any():
                    raise ProtocolViolationError(
                        "HF returned response tokens outside the vocabulary"
                    )
                selected_logprobs.append(scores.float().log_softmax(-1).gather(1, token_ids)[:, 0])
            logprobs = torch.stack(selected_logprobs, dim=1)

            results: list[GenerationResult] = []
            eos_set = set(eos_ids)
            for row, request in enumerate(requests):
                tokens = responses[row].tolist()
                eos_position = next((i for i, token in enumerate(tokens) if token in eos_set), None)
                length = steps if eos_position is None else eos_position + 1
                if eos_position is None and length != limit:
                    raise ProtocolViolationError("HF stopped before length limit without EOS")
                values = logprobs[row, :length]
                if not torch.isfinite(values).all() or (values > 0).any():
                    raise ProtocolViolationError(
                        "HF returned invalid selected-token log probabilities"
                    )
                results.append(
                    GenerationResult(
                        request.request_id,
                        tuple(tokens[:length]),
                        tuple(values.tolist()),
                        "length" if eos_position is None else "eos",
                    )
                )
        return tuple(results)

    def shutdown(self) -> None:
        """Drop owned references; safe before initialization or after failure."""
        self._model = None
        self._config = None
        self._policy_version = None
