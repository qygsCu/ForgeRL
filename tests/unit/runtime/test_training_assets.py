"""Keep the shipped CPU demo's data, prompt constraints and settings consistent."""

import json
import operator
from collections import Counter
from pathlib import Path

from forgerl.runtime.datasets import load_training_tasks
from forgerl.runtime.training import load_training_config

ROOT = Path(__file__).resolve().parents[3]


def test_simple_math_answers_and_provenance_are_consistent():
    tasks = load_training_tasks(ROOT / "data/simple-math/train.jsonl")
    provenance = json.loads((ROOT / "data/simple-math/source.json").read_text(encoding="utf-8"))
    assert len(tasks) == provenance["record_count"] == 16
    assert len({task.prompt for task in tasks}) == len(tasks)
    operations = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
    counts = Counter()
    for task in tasks:
        left, symbol, right, equals = task.prompt.split()
        assert equals == "="
        expected = operations[symbol](int(left), int(right))
        assert expected == int(task.reference_answer)
        assert task.reference_answer in "0123456789" and len(task.reference_answer) == 1
        counts[symbol] += 1
    assert set(counts) == set(operations)
    assert set(task.prompt.split()[1] for task in tasks[:8]) == set(operations)


def test_public_demo_config_covers_eight_questions_in_four_updates():
    config = load_training_config(ROOT / "configs/simple-math.example.json")
    assert (config.max_steps, config.prompts_per_step, config.group_size) == (4, 2, 2)
    assert config.tokenizer.use_chat_template and config.system_prompt
    assert config.tokenizer.path == config.trainer.options["weights_path"]
    assert config.tokenizer.path == config.rollout.options["weights_path"]
    assert config.reward.options["match_mode"] == "numeric"
