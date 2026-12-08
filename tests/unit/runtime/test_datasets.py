import pytest

from forgerl.runtime.datasets import load_training_tasks
from forgerl.sdk import ConfigurationError


def test_jsonl_preserves_order_text_and_answers(tmp_path):
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        '\n{"prompt":"一加一？","reference_answer":"2"}\n'
        '\n{"prompt":"Half?","reference_answer":"0.5"}\n',
        encoding="utf-8",
    )
    tasks = load_training_tasks(path)
    assert [(t.prompt, t.reference_answer) for t in tasks] == [("一加一？", "2"), ("Half?", "0.5")]


@pytest.mark.parametrize(
    "record",
    [
        "{",
        "[]",
        "null",
        '{"prompt":"x"}',
        '{"prompt":"","reference_answer":"1"}',
        '{"prompt":"x","reference_answer":1}',
        '{"prompt":"x","reference_answer":"1","extra":0}',
        '{"prompt":"x","prompt":"y","reference_answer":"1"}',
    ],
)
def test_bad_record_reports_path_and_actual_line(tmp_path, record):
    path = tmp_path / "bad.jsonl"
    path.write_text("\n" + record, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="line 2") as error:
        load_training_tasks(path)
    assert str(path) in str(error.value)


@pytest.mark.parametrize("content", ["", " \n\t\n"])
def test_empty_dataset(tmp_path, content):
    path = tmp_path / "empty.jsonl"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ConfigurationError, match="no training tasks"):
        load_training_tasks(path)


def test_missing_or_invalid_utf8(tmp_path):
    path = tmp_path / "tasks.jsonl"
    with pytest.raises(ConfigurationError, match="cannot read dataset"):
        load_training_tasks(path)
    path.write_bytes(b"\xff")
    with pytest.raises(ConfigurationError, match="cannot read dataset"):
        load_training_tasks(path)
