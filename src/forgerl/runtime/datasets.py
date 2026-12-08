"""Read the MVP's local UTF-8 JSONL training tasks."""

import json
from pathlib import Path

from forgerl.runtime.engine import TrainingTask
from forgerl.sdk import ConfigurationError


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    record: dict[str, object] = {}
    for key, value in pairs:
        if key in record:
            raise ValueError(f"duplicate field {key!r}")
        record[key] = value
    return record


def load_training_tasks(path: Path) -> list[TrainingTask]:
    """Validate external records once; ignore blank lines, preserve task order."""
    tasks = []
    try:
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line, object_pairs_hook=_unique_fields)
                    tasks.append(TrainingTask.model_validate(record))
                except ValueError as exc:
                    raise ConfigurationError(f"dataset {path}: line {line_number}: {exc}") from exc
    except (OSError, UnicodeError) as exc:
        raise ConfigurationError(f"cannot read dataset {path}: {exc}") from exc
    if not tasks:
        raise ConfigurationError(f"dataset {path}: no training tasks")
    return tasks
