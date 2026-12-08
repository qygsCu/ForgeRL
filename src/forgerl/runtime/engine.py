"""A synchronous CPU rollout -> reward -> update -> publish -> load loop."""

import json
import logging
import random
import shutil
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from time import time_ns
from typing import Annotated, cast
from uuid import uuid4

import torch
from pydantic import Field, StrictStr

from forgerl.config.models import (
    ExecutionMode,
    PluginSelection,
    PositiveInt,
    RunConfig,
    StrictConfigModel,
)
from forgerl.runtime.discovery import discover_plugins
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.registry import PluginRegistry
from forgerl.runtime.rewards import compute_rewards
from forgerl.runtime.rollouts import generate_with_retries
from forgerl.runtime.state import RuntimeState, RuntimeStateMachine
from forgerl.runtime.trajectories import assemble_trajectories
from forgerl.runtime.validation import validate_plugin_options
from forgerl.runtime.weights import publish_weights
from forgerl.sdk import (
    AlgorithmPlugin,
    ConfigurationError,
    GenerateRequest,
    JsonValue,
    PluginCompatibilityError,
    PluginContext,
    PluginKind,
    PluginLoadError,
    RewardSample,
    RolloutBackend,
    RuntimeEvent,
    RuntimeEventType,
    TrainerBackend,
    WeightSnapshot,
)
from forgerl.sdk.schemas import RUNTIME_EVENT_SCHEMA_VERSION

logger = logging.getLogger(__name__)


class TrainingTask(StrictConfigModel):
    """One task; model/tokenizer-specific formatting belongs to the caller."""

    prompt: Annotated[StrictStr, Field(min_length=1)]
    reference_answer: StrictStr


class SerialTrainingSettings(StrictConfigModel):
    """Run settings shared by file-based and in-memory training inputs."""

    run: RunConfig
    rollout: PluginSelection
    reward: PluginSelection
    algorithm: PluginSelection
    trainer: PluginSelection
    max_steps: PositiveInt
    prompts_per_step: PositiveInt = 1
    group_size: Annotated[PositiveInt, Field(ge=2)] = 4
    max_rollout_attempts: PositiveInt = 3


class SerialTrainingConfig(SerialTrainingSettings):
    """Validated settings and tasks consumed by the CPU sequential runner."""

    tasks: Annotated[list[TrainingTask], Field(min_length=1)]


def run_serial_training(
    config: SerialTrainingConfig,
    *,
    encode_prompt: Callable[[str], Sequence[int]],
    decode_response: Callable[[tuple[int, ...]], str],
    pad_token_id: int,
    registry: PluginRegistry | None = None,
) -> dict[str, JsonValue]:
    """Own one fresh run and all plugin lifetimes; fail rather than retry updates.

    Caller validates this config once, supplies a tokenizer matching the initial
    trainer model, and serializes runs (the seeded CPU RNG is process-global).
    Tasks are cycled in order, not shuffled. Reusing output_dir overwrites logs
    and metadata and deletes the previous weights before starting again at v0.
    No checkpoint/resume, scheduler plugin, asynchronous work or GPU is implied.
    """
    if config.run.execution_mode != ExecutionMode.COLOCATED_SEQUENTIAL:
        raise ConfigurationError("serial runtime requires colocated_sequential execution_mode")
    if type(pad_token_id) is not int or pad_token_id < 0:
        raise ConfigurationError("pad_token_id must be a nonnegative integer")
    directory = Path(config.run.output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / "weights"
    # Cleanup is confined to this run's actual weights directory. Refuse a
    # symlink/junction target before deleting anything or truncating old logs.
    if weights.resolve() != weights:
        raise ConfigurationError(f"refuse to delete redirected weights directory: {weights}")
    for filename in ("config.json", "summary.json", "training_config.json"):
        (directory / filename).unlink(missing_ok=True)
    if weights.exists():
        shutil.rmtree(weights)
    weights.mkdir()
    state = RuntimeStateMachine(config.run.name)
    version = 0
    snapshot: WeightSnapshot | None = None
    loaded_version: int | None = None
    selections = {
        PluginKind.ROLLOUT: config.rollout,
        PluginKind.REWARD: config.reward,
        PluginKind.ALGORITHM: config.algorithm,
        PluginKind.TRAINER: config.trainer,
    }
    with (
        (directory / "events.jsonl").open("w", encoding="utf-8") as events,
        (directory / "metrics.jsonl").open("w", encoding="utf-8") as metrics_file,
        (directory / "samples.jsonl").open("w", encoding="utf-8") as samples_file,
    ):

        def emit(event: RuntimeEvent) -> None:
            events.write(json.dumps(asdict(event), allow_nan=False) + "\n")
            events.flush()

        def transition(target: RuntimeState, reason: str) -> None:
            emit(state.transition(target, reason=reason, policy_version=version))

        def record(kind: RuntimeEventType, payload: dict[str, JsonValue]) -> None:
            emit(
                RuntimeEvent(
                    RUNTIME_EVENT_SCHEMA_VERSION,
                    uuid4().hex,
                    kind,
                    time_ns(),
                    config.run.name,
                    None,
                    version,
                    payload,
                )
            )

        def summary() -> dict[str, JsonValue]:
            return {
                "state": state.state.value,
                "policy_version": version,
                "published_version": snapshot.policy_version if snapshot else None,
                "loaded_version": loaded_version,
                "output_dir": str(directory),
            }

        try:
            transition(RuntimeState.VALIDATING, "validate serial run")
            registry = discover_plugins() if registry is None else registry
            descriptors = {
                kind: registry.get(kind, selection.plugin) for kind, selection in selections.items()
            }
            for descriptor in descriptors.values():
                if descriptor.metadata.requires_gpu or descriptor.metadata.required_capabilities:
                    raise PluginCompatibilityError(
                        "CPU serial runtime has no GPU or required runtime capabilities"
                    )
            options = {
                kind: validate_plugin_options(selection, kind=kind, registry=registry)
                for kind, selection in selections.items()
            }
            resolved = config.model_dump(mode="json")
            for kind, plugin_options in options.items():
                resolved[kind.value]["options"] = plugin_options.model_dump(mode="json")
            (directory / "config.json").write_text(
                json.dumps(resolved, indent=2, allow_nan=False), encoding="utf-8"
            )
            random.seed(config.run.seed)
            torch.manual_seed(config.run.seed)
            tokenized = []
            for index, task in enumerate(config.tasks):
                request = GenerateRequest(f"task-{index}", tuple(encode_prompt(task.prompt)))
                request.validate()  # Tokenizer boundary, once before sampling expansion.
                tokenized.append(request.prompt_ids)
            transition(RuntimeState.INITIALIZING, "initialize persistent plugins")
            with ExitStack() as stack:
                plugins = {}
                for kind in (
                    PluginKind.ALGORITHM,
                    PluginKind.REWARD,
                    PluginKind.TRAINER,
                    PluginKind.ROLLOUT,
                ):
                    plugins[kind] = stack.enter_context(
                        managed_plugin(descriptors[kind], PluginContext(options[kind]))
                    )
                    record(
                        RuntimeEventType.PLUGIN_LOADED,
                        {
                            "kind": kind.value,
                            "name": descriptors[kind].metadata.name,
                            "version": descriptors[kind].metadata.version,
                            "api_version": descriptors[kind].metadata.api_version,
                        },
                    )
                methods = {
                    PluginKind.ROLLOUT: ("generate", "load_weights"),
                    PluginKind.REWARD: ("compute",),
                    PluginKind.ALGORITHM: ("compute_loss",),
                    PluginKind.TRAINER: ("train_step", "save_model"),
                }
                for kind, names in methods.items():
                    for name in names:
                        if not callable(getattr(plugins[kind], name, None)):
                            raise PluginLoadError(f"{kind.value} plugin must provide {name}")
                rollout = cast(RolloutBackend, plugins[PluginKind.ROLLOUT])
                trainer = cast(TrainerBackend, plugins[PluginKind.TRAINER])
                algorithm = cast(AlgorithmPlugin, plugins[PluginKind.ALGORITHM])
                snapshot = publish_weights(trainer, weights, policy_version=0)
                record(
                    RuntimeEventType.WEIGHT_PUBLISHED,
                    {"uri": snapshot.uri, "checksum": snapshot.checksum},
                )
                rollout.load_weights(snapshot)
                loaded_version = 0
                transition(RuntimeState.RUNNING, "initial trainer weights loaded by rollout")
                for step in range(config.max_steps):
                    requests = []
                    references = {}
                    groups = {}
                    task_indices = {}
                    for group in range(config.prompts_per_step):
                        task_index = (step * config.prompts_per_step + group) % len(config.tasks)
                        for sample in range(config.group_size):
                            identity = (
                                f"{config.run.name}/step-{step}/task-{task_index}"
                                f"/g-{group}/s-{sample}"
                            )
                            requests.append(GenerateRequest(identity, tokenized[task_index]))
                            references[identity] = config.tasks[task_index].reference_answer
                            groups[identity] = group
                            task_indices[identity] = task_index
                    generation = generate_with_retries(
                        rollout,
                        requests,
                        expected_policy_version=version,
                        max_attempts=config.max_rollout_attempts,
                    )
                    record(
                        RuntimeEventType.ROLLOUT_COMPLETED,
                        {"step": step, "requests": len(requests)},
                    )
                    samples = [
                        RewardSample(
                            result.request_id,
                            decode_response(result.response_ids),
                            references[result.request_id],
                        )
                        for result in generation.results
                    ]
                    rewards = compute_rewards(
                        plugins[PluginKind.REWARD], samples, plugin_name=config.reward.plugin
                    )
                    # These reports have been validated at their plugin boundaries.
                    # Join by identity, not plugin return order; retain exact scored
                    # text, including whitespace, before training admission/update.
                    results_by_id = {result.request_id: result for result in generation.results}
                    samples_by_id = {sample.request_id: sample for sample in samples}
                    for request in requests:
                        identity = request.request_id
                        generation_result = results_by_id[identity]
                        sample_record = samples_by_id[identity]
                        score = rewards.results[identity]
                        samples_file.write(
                            json.dumps(
                                {
                                    "schema_version": "1.0",
                                    "run_id": config.run.name,
                                    "step": step,
                                    "policy_version": generation.policy_version,
                                    "request_id": identity,
                                    "task_index": task_indices[identity],
                                    "group_id": groups[identity],
                                    "prompt": config.tasks[task_indices[identity]].prompt,
                                    "response": sample_record.response,
                                    "reference_answer": sample_record.reference_answer,
                                    "reward": score.reward,
                                    "reward_valid": score.valid,
                                    "reward_error": score.error_message,
                                    "finish_reason": generation_result.finish_reason,
                                    "response_tokens": len(generation_result.response_ids),
                                },
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                            + "\n"
                        )
                    samples_file.flush()
                    batch = assemble_trajectories(
                        requests,
                        generation,
                        rewards,
                        groups=groups,
                        pad_token_id=pad_token_id,
                    )
                    metrics = trainer.train_step(batch, algorithm)
                    # A successful return acknowledges the step, even for zero gradients.
                    version += 1
                    record(
                        RuntimeEventType.TRAIN_STEP_COMPLETED,
                        {"trajectory_version": batch.policy_version, "step": step},
                    )
                    metrics_file.write(
                        json.dumps(
                            {
                                "step": step,
                                "trajectory_version": batch.policy_version,
                                "policy_version": version,
                                "metrics": metrics,
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
                    metrics_file.flush()
                    snapshot = publish_weights(trainer, weights, policy_version=version)
                    record(
                        RuntimeEventType.WEIGHT_PUBLISHED,
                        {"uri": snapshot.uri, "checksum": snapshot.checksum},
                    )
                    rollout.load_weights(snapshot)
                    loaded_version = version
                transition(RuntimeState.STOPPING, "serial steps complete")
            transition(RuntimeState.FINISHED, "all plugins closed successfully")
            record(RuntimeEventType.RUN_FINISHED, {"steps": version})
        except BaseException as exc:
            try:
                if state.can_transition(RuntimeState.FAILED):
                    transition(RuntimeState.FAILED, f"{type(exc).__name__}: {exc}")
                failed = summary()
                failed["error"] = f"{type(exc).__name__}: {exc}"
                (directory / "summary.json").write_text(
                    json.dumps(failed, allow_nan=False, indent=2), encoding="utf-8"
                )
            except Exception:
                logger.exception("cannot persist runtime failure diagnostics")
            raise
        result = summary()
        (directory / "summary.json").write_text(
            json.dumps(result, allow_nan=False, indent=2), encoding="utf-8"
        )
        return result
