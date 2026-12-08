"""Serial orchestration using deterministic plugins and real snapshot artifacts."""

import json
from collections import Counter
from pathlib import Path

import pytest
import torch
from pydantic import BaseModel, ConfigDict, ValidationError

from forgerl.runtime.engine import SerialTrainingConfig, run_serial_training
from forgerl.runtime.registry import PluginRegistry
from forgerl.sdk import (
    SDK_API_VERSION,
    ForgeRLError,
    GenerationBatch,
    GenerationResult,
    PluginDescriptor,
    PluginKind,
    PluginMetadata,
    RewardOutput,
    RewardResult,
)
from forgerl.sdk.weights import verify_weight_snapshot


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")


@pytest.fixture
def harness(tmp_path):
    trace = {
        "initialized": [],
        "closed": [],
        "generated": [],
        "loaded": [],
        "batches": [],
        "value": 0,
        "fail": None,
        "instances": {},
    }

    class Lifecycle:
        def initialize(self, context):
            trace["initialized"].append(self.kind)
            trace["instances"][self.kind] = self
            if trace["fail"] == "initialize" and self.kind == "rollout":
                raise OSError("initialization failed")

        def shutdown(self):
            trace["closed"].append(self.kind)
            if trace["fail"] == "shutdown" and self.kind == "reward":
                raise OSError("shutdown failed")

    class Rollout(Lifecycle):
        kind = "rollout"
        actual = -1  # Initial config identity is deliberately not authoritative.

        def load_weights(self, snapshot):
            directory = verify_weight_snapshot(snapshot)
            value = int((directory / "weights.bin").read_text())
            assert value == snapshot.policy_version
            if trace["fail"] == "load" and value == 1:
                raise OSError("load failed")
            self.actual = value
            trace["loaded"].append(value)

        def generate(self, requests, *, expected_policy_version):
            assert self.actual == expected_policy_version
            trace["generated"].append(
                (self.actual, tuple(request.request_id for request in requests))
            )
            version = 99 if trace["fail"] == "version" else self.actual
            return GenerationBatch(
                version,
                tuple(
                    GenerationResult(request.request_id, (3 + self.actual,), (-0.5,), "length")
                    for request in reversed(requests)
                ),
                (),
            )

    class Reward(Lifecycle):
        kind = "reward"

        def compute(self, samples):
            assert all(sample.reference_answer in ("A", "B") for sample in samples)
            results = {
                sample.request_id: RewardResult(float(sample.request_id.endswith("s-0")), True)
                for sample in reversed(samples)
            }
            if trace["fail"] == "reward":
                results[samples[0].request_id] = RewardResult(None, False, "scoring failed")
            return RewardOutput(results)

    class Algorithm(Lifecycle):
        kind = "algorithm"

        def compute_loss(self, trajectories, *, new_logprobs, ref_logprobs):
            return new_logprobs.sum()

    class Trainer(Lifecycle):
        kind = "trainer"

        def train_step(self, trajectories, algorithm):
            assert trajectories.policy_version == trace["value"]
            trace["batches"].append(trajectories)
            if trace["fail"] == "update":
                raise RuntimeError("optimizer failed")
            assert algorithm is trace["instances"]["algorithm"]
            algorithm.compute_loss(
                trajectories,
                new_logprobs=torch.zeros_like(trajectories.old_logprobs),
                ref_logprobs=torch.zeros_like(trajectories.old_logprobs),
            )
            trace["value"] += 1
            if trace["fail"] == "partial":
                raise RuntimeError("partial optimizer failure")
            if trace["fail"] == "metrics":
                return {"loss": float("nan")}
            return {"loss": 0.0, "grad_norm": 1.0}

        def save_model(self, directory):
            Path(directory).mkdir()
            (Path(directory) / "weights.bin").write_text(str(trace["value"]))
            if trace["fail"] == "publish" and trace["value"] == 1:
                raise OSError("export failed")

    registry = PluginRegistry()
    for cls in (Rollout, Reward, Algorithm, Trainer):
        kind = PluginKind(cls.kind)
        metadata = PluginMetadata(
            cls.kind, kind, "0.1", SDK_API_VERSION, frozenset(), frozenset(), False, False, False
        )
        registry.register(PluginDescriptor(metadata, Options, cls))
    config = SerialTrainingConfig.model_validate(
        {
            "run": {
                "name": "test",
                "seed": 42,
                "output_dir": str(tmp_path / "run"),
                "execution_mode": "colocated_sequential",
            },
            **{kind: {"plugin": kind} for kind in ("rollout", "reward", "algorithm", "trainer")},
            "tasks": [
                {"prompt": "a", "reference_answer": "A"},
                {"prompt": "ab", "reference_answer": "B"},
            ],
            "max_steps": 3,
            "prompts_per_step": 2,
            "group_size": 2,
        }
    )

    def run():
        return run_serial_training(
            config,
            encode_prompt=lambda text: [ord(c) for c in text],
            decode_response=lambda tokens: str(tokens[0]),
            pad_token_id=2,
            registry=registry,
        )

    return trace, config, registry, run


def test_three_steps_reuse_plugins_and_follow_actual_versions(harness):
    trace, config, _, run = harness
    result = run()
    assert result["state"] == "FINISHED"
    assert result["policy_version"] == result["published_version"] == result["loaded_version"] == 3
    assert Counter(trace["initialized"]) == Counter(
        {kind: 1 for kind in ("algorithm", "trainer", "reward", "rollout")}
    )
    assert trace["closed"] == ["rollout", "trainer", "reward", "algorithm"]
    assert trace["loaded"] == [0, 1, 2, 3]
    assert [version for version, _ in trace["generated"]] == [0, 1, 2]
    identities = [identity for _, ids in trace["generated"] for identity in ids]
    assert len(set(identities)) == 12
    for batch in trace["batches"]:
        assert batch.group_ids.tolist() == [0, 0, 1, 1]
        assert batch.sequence_rewards.tolist() == [1.0, 0.0, 1.0, 0.0]
        assert batch.prompt_ids.tolist() == [[2, 97], [2, 97], [97, 98], [97, 98]]
    root = Path(config.run.output_dir)
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert [row["trajectory_version"] for row in metrics] == [0, 1, 2]
    assert [row["policy_version"] for row in metrics] == [1, 2, 3]


def test_four_steps_two_prompts_keep_groups_versions_and_task_order(harness):
    trace, config, _, run = harness
    task_type = type(config.tasks[0])
    config.tasks = [task_type(prompt=f"task-{i}", reference_answer="A") for i in range(8)]
    config.max_steps = 4
    config.prompts_per_step = 2
    config.group_size = 2
    result = run()
    assert result["policy_version"] == result["published_version"] == result["loaded_version"] == 4
    assert len(trace["batches"]) == 4
    for step, batch in enumerate(trace["batches"]):
        assert batch.policy_version == step
        assert batch.group_ids.tolist() == [0, 0, 1, 1]
        assert batch.sequence_rewards.tolist() == [1.0, 0.0, 1.0, 0.0]
        assert [f"task-{step * 2}" in identity for identity in batch.request_ids] == [
            True,
            True,
            False,
            False,
        ]
    rows = [
        json.loads(line)
        for line in (Path(config.run.output_dir) / "samples.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(rows) == 16
    assert [row["task_index"] for row in rows] == [i for i in range(8) for _ in range(2)]


def test_zero_reward_is_valid_but_invalid_reward_aborts_before_update(harness):
    trace, _, _, run = harness
    trace["fail"] = "reward"
    with pytest.raises(ForgeRLError, match="cannot train failed reward"):
        run()
    assert not trace["batches"]
    assert trace["value"] == 0 and trace["loaded"] == [0]


def test_file_training_cli_runs_existing_engine(harness, tmp_path, monkeypatch, capsys):
    from unittest.mock import Mock

    import forgerl.runtime.engine as engine
    import forgerl.runtime.training as training
    from forgerl.cli.main import main

    trace, config, registry, _ = harness
    data = tmp_path / "tasks.jsonl"
    data.write_text("\n".join(task.model_dump_json() for task in config.tasks), encoding="utf-8")
    source = config.model_dump(mode="json", exclude={"tasks"})
    source.update(
        {
            "dataset": {"path": str(data)},
            "tokenizer": {"path": "local"},
            "system_prompt": "Answer only.",
        }
    )
    path = tmp_path / "training.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    tokenizer = Mock(pad_token_id=2)
    tokenizer.apply_chat_template.side_effect = lambda messages, **kwargs: [
        ord(c) for c in messages[-1]["content"]
    ]
    tokenizer.decode.side_effect = lambda tokens, **kwargs: str(tokens[0])
    monkeypatch.setattr(training, "_load_tokenizer", lambda _: tokenizer)
    monkeypatch.setattr(engine, "discover_plugins", lambda: registry)
    assert main(["train", "--config", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["state"] == "FINISHED"
    assert report["policy_version"] == report["loaded_version"] == 3
    assert trace["loaded"] == [0, 1, 2, 3]
    assert len(trace["batches"]) == 3
    assert tokenizer.apply_chat_template.call_count == 2
    assert all(
        call.args[0][0] == {"role": "system", "content": "Answer only."}
        for call in tokenizer.apply_chat_template.call_args_list
    )


def test_sample_records_join_by_identity_and_preserve_exact_text(harness):
    _, config, registry, _ = harness
    config.tasks[0].prompt = "中文题目\n第二行"
    run_serial_training(
        config,
        encode_prompt=lambda text: [ord(char) for char in text],
        decode_response=lambda tokens: f" 答案 {tokens[0]}\n",
        pad_token_id=2,
        registry=registry,
    )
    path = Path(config.run.output_dir) / "samples.jsonl"
    raw = path.read_text(encoding="utf-8")
    assert "中文题目" in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 12
    for step in range(3):
        batch = rows[step * 4 : (step + 1) * 4]
        assert [row["request_id"] for row in batch] == [
            f"test/step-{step}/task-{task}/g-{task}/s-{sample}"
            for task in range(2)
            for sample in range(2)
        ]
        assert [row["reward"] for row in batch] == [1.0, 0.0, 1.0, 0.0]
        assert [row["reference_answer"] for row in batch] == ["A", "A", "B", "B"]
        for row in batch:
            assert row["schema_version"] == "1.0" and row["run_id"] == "test"
            assert row["step"] == row["policy_version"] == step
            assert row["task_index"] == row["group_id"]
            assert row["prompt"] == config.tasks[row["task_index"]].prompt
            assert row["response"] == f" 答案 {3 + step}\n"
            assert row["reward_valid"] is True and row["reward_error"] is None
            assert row["finish_reason"] == "length" and row["response_tokens"] == 1


@pytest.mark.parametrize("failure", ["reward", "update", "partial", "publish", "load"])
def test_scored_samples_survive_failed_training_or_publication(harness, failure):
    trace, config, _, run = harness
    trace["fail"] = failure
    with pytest.raises((ForgeRLError, OSError, RuntimeError)):
        run()
    rows = [
        json.loads(line)
        for line in (Path(config.run.output_dir) / "samples.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(rows) == 4
    assert all(row["step"] == row["policy_version"] == 0 for row in rows)
    failed = [row for row in rows if not row["reward_valid"]]
    if failure == "reward":
        assert len(failed) == 1
        assert failed[0]["reward"] is None
        assert failed[0]["reward_error"] == "scoring failed"
    else:
        assert not failed


def test_invalid_generation_does_not_produce_sample_records(harness):
    trace, config, _, run = harness
    trace["fail"] = "version"
    with pytest.raises(ForgeRLError):
        run()
    assert (Path(config.run.output_dir) / "samples.jsonl").read_text(encoding="utf-8") == ""


def test_samples_are_flushed_before_optimizer_step(harness, monkeypatch):
    _, config, registry, run = harness
    trainer_class = registry.get(PluginKind.TRAINER, "trainer").factory
    original = trainer_class.train_step

    def train(self, trajectories, algorithm):
        rows = [
            json.loads(line)
            for line in (Path(config.run.output_dir) / "samples.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        current = [row for row in rows if row["step"] == trajectories.policy_version]
        assert len(current) == len(trajectories.request_ids)
        assert [row["request_id"] for row in current] == trajectories.request_ids
        return original(self, trajectories, algorithm)

    monkeypatch.setattr(trainer_class, "train_step", train)
    run()


@pytest.mark.parametrize(
    "failure,version,published,loaded",
    [
        ("version", 0, 0, 0),
        ("reward", 0, 0, 0),
        ("update", 0, 0, 0),
        ("partial", 0, 0, 0),
        ("metrics", 1, 0, 0),
        ("publish", 1, 0, 0),
        ("load", 1, 1, 0),
        ("shutdown", 3, 3, 3),
        ("initialize", 0, None, None),
    ],
)
def test_failure_stops_loop_and_records_distinct_versions(
    harness, failure, version, published, loaded
):
    trace, config, _, run = harness
    trace["fail"] = failure
    with pytest.raises((ForgeRLError, OSError, RuntimeError, ValueError)):
        run()
    summary = json.loads((Path(config.run.output_dir) / "summary.json").read_text())
    assert summary["state"] == "FAILED"
    assert summary["policy_version"] == version
    assert summary["published_version"] == published and summary["loaded_version"] == loaded
    assert len(trace["generated"]) <= (3 if failure == "shutdown" else 1)
    assert Counter(trace["closed"]) == Counter(trace["initialized"])


def test_existing_output_overwrites_logs_and_removes_old_weights(harness):
    _, config, _, run = harness
    root = Path(config.run.output_dir)
    root.mkdir()
    (root / "keep").write_text("keep")
    for name in ("events.jsonl", "metrics.jsonl", "samples.jsonl", "config.json", "summary.json"):
        (root / name).write_text("stale contents", encoding="utf-8")
    (root / "training_config.json").write_text("stale input", encoding="utf-8")
    (root / "weights" / "policy_000000").mkdir(parents=True)
    (root / "weights" / "policy_000000" / "old.bin").write_text("old")
    (root / "weights" / "policy_999999").mkdir()
    run()
    assert (root / "keep").read_text() == "keep"
    assert not (root / "training_config.json").exists()
    assert not (root / "weights" / "policy_999999").exists()
    assert not (root / "weights" / "policy_000000" / "old.bin").exists()
    assert (root / "weights" / "policy_000000" / "weights.bin").read_text() == "0"
    for name in ("events.jsonl", "metrics.jsonl", "samples.jsonl"):
        rows = [json.loads(line) for line in (root / name).read_text(encoding="utf-8").splitlines()]
        assert rows
    assert json.loads((root / "summary.json").read_text())["state"] == "FINISHED"


def test_second_run_starts_at_zero_and_truncates_longer_old_logs(harness):
    trace, config, _, run = harness
    run()
    config.max_steps = 1
    trace["value"] = 0  # A new real Trainer initializes from its configured model.
    run()
    root = Path(config.run.output_dir)
    metrics = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
    assert len(metrics) == 1 and metrics[0]["trajectory_version"] == 0
    samples = (root / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(samples) == 4
    assert all(json.loads(line)["step"] == 0 for line in samples)
    assert not (root / "weights" / "policy_000003").exists()
    assert json.loads((root / "summary.json").read_text())["policy_version"] == 1


def test_failed_rerun_does_not_leave_previous_success_metadata(harness):
    trace, config, _, run = harness
    run()
    root = Path(config.run.output_dir)
    (root / "training_config.json").write_text("stale input", encoding="utf-8")
    trace["fail"] = "initialize"
    with pytest.raises(ForgeRLError):
        run()
    assert json.loads((root / "summary.json").read_text())["state"] == "FAILED"
    assert not (root / "training_config.json").exists()
    assert not list((root / "weights").iterdir())
    assert (root / "samples.jsonl").read_text() == ""


def test_redirected_weights_are_rejected_before_cleanup(harness, tmp_path):
    trace, config, _, run = harness
    root = Path(config.run.output_dir)
    root.mkdir()
    target = tmp_path / "other-weights"
    target.mkdir()
    (target / "keep").write_text("keep")
    (root / "events.jsonl").write_text("old log")
    try:
        (root / "weights").symlink_to(target, target_is_directory=True)
    except OSError:
        # Windows without symlink privileges: a junction has the same redirection risk.
        import subprocess

        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(root / "weights"), str(target)],
            capture_output=True,
        )
        if result.returncode:
            pytest.skip("cannot create a directory link")
    with pytest.raises(ForgeRLError, match="redirected"):
        run()
    assert (target / "keep").read_text() == "keep"
    assert (root / "events.jsonl").read_text() == "old log"
    assert not trace["initialized"]


def test_reject_old_rollout_without_load_method_at_startup(harness):
    trace, config, _, run = harness
    # Class is available after factory construction; fail capability check once.
    original = next(
        descriptor
        for descriptor in _descriptors(harness[2])
        if descriptor.metadata.kind == PluginKind.ROLLOUT
    )
    original.factory.load_weights = None
    with pytest.raises(Exception, match="load_weights"):
        run()
    assert not trace["generated"]


def _descriptors(registry):
    return registry.list_plugins()


def test_tokenization_and_plugin_configuration_happen_once(harness, monkeypatch):
    _, config, registry, _ = harness
    encoded = []
    validated = []
    original = Options.model_validate

    def validate(data):
        validated.append(data)
        return original(data)

    monkeypatch.setattr(Options, "model_validate", validate)

    def encode(text):
        encoded.append(text)
        return [ord(char) for char in text]

    run_serial_training(
        config,
        encode_prompt=encode,
        decode_response=lambda tokens: str(tokens[0]),
        pad_token_id=2,
        registry=registry,
    )
    assert encoded == ["a", "ab"]
    assert len(validated) == 4


def test_unsupported_mode_fails_before_initialization(harness):
    trace, config, _, run = harness
    config.run.execution_mode = "bounded_async"
    with pytest.raises(ForgeRLError, match="execution_mode"):
        run()
    assert not trace["initialized"]


@pytest.mark.parametrize(
    "changes", [{"group_size": 1}, {"max_steps": True}, {"tasks": []}, {"scheduler": {}}]
)
def test_runtime_config_rejects_invalid_or_unimplemented_settings(harness, changes):
    _, config, _, _ = harness
    with pytest.raises(ValidationError):
        SerialTrainingConfig.model_validate(config.model_dump() | changes)
