import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from jinja2.exceptions import TemplateError

import forgerl.runtime.training as training
from forgerl.sdk import ConfigurationError


@pytest.fixture
def inputs(tmp_path):
    data = tmp_path / "tasks.jsonl"
    data.write_text('{"prompt":"question","reference_answer":"SECRET"}\n', encoding="utf-8")
    value = {
        "run": {
            "name": "test",
            "output_dir": str(tmp_path / "run"),
            "execution_mode": "colocated_sequential",
        },
        **{kind: {"plugin": kind} for kind in ("rollout", "reward", "algorithm", "trainer")},
        "max_steps": 3,
        "dataset": {"path": str(data)},
        "tokenizer": {"path": "local-model"},
        "system_prompt": "Answer only.",
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path, value


@pytest.mark.parametrize(
    "chat,system,pad,eos,expected_pad",
    [
        (True, "Answer only.", 7, 8, 7),
        (True, None, None, 8, 8),
        (False, None, None, None, 0),
    ],
)
def test_entry_formats_prompts_without_answer_leak(
    inputs, monkeypatch, chat, system, pad, eos, expected_pad
):
    path, value = inputs
    value["tokenizer"]["use_chat_template"] = chat
    value["system_prompt"] = system
    path.write_text(json.dumps(value), encoding="utf-8")
    tokenizer = Mock(pad_token_id=pad, eos_token_id=eos)
    tokenizer.apply_chat_template.return_value = [1, 2]
    tokenizer.encode.return_value = [3, 4]
    tokenizer.decode.return_value = " 2\n"
    monkeypatch.setattr(training, "_load_tokenizer", Mock(return_value=tokenizer))

    def run(config, *, encode_prompt, decode_response, pad_token_id):
        assert config.tasks[0].reference_answer == "SECRET"
        assert config.max_steps == 3
        assert pad_token_id == expected_pad
        assert encode_prompt(config.tasks[0].prompt) == ([1, 2] if chat else [3, 4])
        assert decode_response((9,)) == " 2\n"  # Scoring semantics are not normalized.
        Path(config.run.output_dir).mkdir()
        return {"state": "FINISHED"}

    monkeypatch.setattr(training, "run_serial_training", run)
    assert training.run_training(path) == {"state": "FINISHED"}
    if chat:
        messages = [] if system is None else [{"role": "system", "content": system}]
        messages.append({"role": "user", "content": "question"})
        tokenizer.apply_chat_template.assert_called_once_with(
            messages, tokenize=True, return_dict=False, add_generation_prompt=True
        )
        tokenizer.encode.assert_not_called()
    else:
        tokenizer.encode.assert_called_once_with("question", add_special_tokens=True)
        tokenizer.apply_chat_template.assert_not_called()
    saved = json.loads(
        (Path(value["run"]["output_dir"]) / "training_config.json").read_text(encoding="utf-8")
    )
    assert saved["system_prompt"] == system


def test_bad_dataset_fails_before_tokenizer_or_engine(inputs, monkeypatch):
    path, value = inputs
    Path(value["dataset"]["path"]).write_text("{}", encoding="utf-8")
    load = Mock()
    run = Mock()
    monkeypatch.setattr(training, "_load_tokenizer", load)
    monkeypatch.setattr(training, "run_serial_training", run)
    with pytest.raises(ConfigurationError, match="line 1"):
        training.run_training(path)
    load.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("error", [ValueError("no template"), TemplateError("system unsupported")])
def test_template_failure_is_actionable(inputs, monkeypatch, error):
    path, _ = inputs
    tokenizer = Mock(pad_token_id=0)
    tokenizer.apply_chat_template.side_effect = error
    monkeypatch.setattr(training, "_load_tokenizer", lambda _: tokenizer)

    def run(config, *, encode_prompt, **kwargs):
        encode_prompt(config.tasks[0].prompt)
        pytest.fail("must reject template")

    monkeypatch.setattr(training, "run_serial_training", run)
    with pytest.raises(ConfigurationError, match="chat template"):
        training.run_training(path)


@pytest.mark.parametrize(
    "change",
    [
        {"tokenizer": {"path": "local", "use_chat_template": False}},
        {"checkpoint": {}},
        {"tasks": []},
        {"max_steps": 0},
    ],
)
def test_invalid_file_config(inputs, change):
    path, value = inputs
    value.update(change)
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ConfigurationError):
        training.load_training_config(path)


def test_missing_and_malformed_config(tmp_path):
    path = tmp_path / "config.json"
    with pytest.raises(ConfigurationError):
        training.load_training_config(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        training.load_training_config(path)
