"""Boilerplate only: the owner implements HF-01 through HF-03 below."""

from collections.abc import Sequence
from typing import Self
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from forgerl.sdk import (
    SDK_API_VERSION,
    ConfigurationError,
    GenerateRequest,
    GenerationBatch,
    PluginContext,
    PluginExecutionError,
    PluginKind,
    PluginMetadata,
    ProtocolViolationError,
    WeightSyncError,
)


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
    """Discoverable scaffold, not yet a functional inference backend.

    No model loading in __init__. A single caller owns this instance; no weight
    hot swap, concurrent lifecycle operations, or internal retries are supported.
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
        # Refine object to the actual Transformers model type when implementing
        # HF-01. The scaffold intentionally has no Transformers import yet.
        self._model: object | None = None
        self._policy_version: int | None = None

    def initialize(self, context: PluginContext) -> None:
        if self._model is not None or self._config is not None or self._policy_version is not None:
            raise PluginExecutionError("huggingface rollout is already initialized")
        if not isinstance(context.config, HuggingFaceRolloutConfig):
            raise ConfigurationError("huggingface rollout requires HuggingFaceRolloutConfig")

        # HF-01 (owner):
        # 1. Import Transformers here. For weights_path, check the directory and
        #    use local_files_only=True; a missing path must not fall back to Hub.
        # 2. For model_name, let from_pretrained download/cache Hub files.
        #    Load actual pretrained causal-LM weights on CPU/float32 in both cases.
        # 3. Set eval mode; reject unsupported model/generation settings.
        # 4. Only after success, assign _model, _config, _policy_version together.
        #    Do not publish a version when loading or validation failed.
        config = context.config
        if config.model_name:
            source = config.model_name
            local_file_only = False
        elif config.weights_path:
            if Path.is_dir(config.weights_path):
                source = config.weights_path
                local_file_only = True
            else:
                raise ConfigurationError()
        import torch
        from transfomers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            source,
            local_file_only=local_file_only,
            dtype=torch.float32,
        )
        model.to("cpu")
        model.eval()
        
        

    def generate(
        self,
        requests: Sequence[GenerateRequest],
        *,
        expected_policy_version: int,
    ) -> GenerationBatch:
        if self._model is None or self._config is None or self._policy_version is None:
            raise PluginExecutionError("huggingface rollout must be initialized before generate")
        if type(expected_policy_version) is not int or expected_policy_version < 0:
            raise ProtocolViolationError("expected_policy_version must be a non-negative integer")
        if expected_policy_version != self._policy_version:
            raise WeightSyncError(
                f"huggingface rollout loaded policy_version={self._policy_version}; "
                f"expected {expected_policy_version}"
            )

        # HF-02 (owner): validate request structure/unique IDs; snapshot requests.
        # For each request, form [1, P] int64 input_ids + attention_mask. Call
        # model.generate under inference_mode using _config.max_new_tokens.
        # Explicitly disable distribution modifications and forced EOS; do not
        # inherit hidden sampling defaults from the saved generation_config.
        # Tokenizer/chat-template/BOS insertion belongs to the system, not here.
        #
        # HF-03 (owner): remove the prompt prefix; align each generated token
        # with its raw-logit log_softmax probability. Keep the first EOS and
        # its probability; derive finish_reason and enforce EOS/length rules.
        # Build unpadded GenerationResult records and a GenerationBatch using
        # _policy_version, not a copied caller label. Empty output is failure.
        # Unknown errors/OOM must propagate; do not mark every error retryable.
        # Start with sequential requests; any internal padding must not escape.
        raise NotImplementedError("HF-02/HF-03: implement generation and result conversion")

    def shutdown(self) -> None:
        """Drop owned references; safe before initialization or after failure."""
        self._model = None
        self._config = None
        self._policy_version = None
