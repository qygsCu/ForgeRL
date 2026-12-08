"""File-based training entry: prepare inputs, then delegate to the serial engine."""

import json
from pathlib import Path
from typing import Any, Self

from pydantic import StrictBool, StrictStr, ValidationError, model_validator

from forgerl.config.models import NonEmptyStr, StrictConfigModel
from forgerl.runtime.datasets import load_training_tasks
from forgerl.runtime.engine import (
    SerialTrainingConfig,
    SerialTrainingSettings,
    run_serial_training,
)
from forgerl.sdk import ConfigurationError, JsonValue


class DatasetConfig(StrictConfigModel):
    path: NonEmptyStr


class TokenizerConfig(StrictConfigModel):
    path: NonEmptyStr
    use_chat_template: StrictBool = True


class TrainingConfig(SerialTrainingSettings):
    """User-facing config; relative paths use the process working directory."""

    dataset: DatasetConfig
    tokenizer: TokenizerConfig
    system_prompt: StrictStr | None = None

    @model_validator(mode="after")
    def check_prompt_format(self) -> Self:
        if self.system_prompt is not None and not self.tokenizer.use_chat_template:
            raise ValueError("system_prompt requires tokenizer.use_chat_template=true")
        return self


def load_training_config(path: Path) -> TrainingConfig:
    try:
        return TrainingConfig.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValidationError) as exc:
        raise ConfigurationError(f"cannot load training config {path}: {exc}") from exc


def _load_tokenizer(path: str) -> Any:
    # Optional backend dependency: plugin inspection/help do not import Transformers.
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ConfigurationError("training tokenizer requires transformers") from exc
    if not Path(path).is_dir():
        raise ConfigurationError(f"local tokenizer directory does not exist: {path}")
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def run_training(config_path: Path) -> dict[str, JsonValue]:
    """Load all tasks before model initialization; preserve the engine's lifetime rules."""
    config = load_training_config(config_path)
    tasks = load_training_tasks(Path(config.dataset.path))
    tokenizer = _load_tokenizer(config.tokenizer.path)

    def encode(prompt: str) -> list[int]:
        if config.tokenizer.use_chat_template:
            from jinja2.exceptions import TemplateError

            messages = []
            if config.system_prompt is not None:
                messages.append({"role": "system", "content": config.system_prompt})
            messages.append({"role": "user", "content": prompt})
            try:
                return list(
                    tokenizer.apply_chat_template(
                        messages, tokenize=True, return_dict=False, add_generation_prompt=True
                    )
                )
            except (ValueError, TypeError, TemplateError) as exc:
                raise ConfigurationError(f"cannot apply tokenizer chat template: {exc}") from exc
        return list(tokenizer.encode(prompt, add_special_tokens=True))

    def decode(tokens: tuple[int, ...]) -> str:
        return str(tokenizer.decode(list(tokens), skip_special_tokens=True))

    pad = tokenizer.pad_token_id
    if pad is None:
        pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    # Both inputs have already been validated at their file boundaries. Reuse the
    # established models without another scan through the task records/options.
    settings = {name: getattr(config, name) for name in SerialTrainingSettings.model_fields}
    serial = SerialTrainingConfig.model_construct(**settings, tasks=tasks)
    result = run_serial_training(
        serial, encode_prompt=encode, decode_response=decode, pad_token_id=pad
    )
    # Keep tokenizer/prompt/source settings alongside the engine's resolved config.
    (Path(config.run.output_dir) / "training_config.json").write_text(
        json.dumps(config.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result
