"""Use installed packages, real tiny-model forwards and CLI outside the source tree."""

import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path


def test_installed_cli_trains_four_steps_and_rejects_bad_inputs(tmp_path):
    root = Path(__file__).resolve().parents[2]
    environment = tmp_path / "venv"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "PIP_NO_INDEX": "1",
            "PIP_CONFIG_FILE": os.devnull,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )

    def run(*args, expected=0):
        result = subprocess.run(
            args,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )
        assert result.returncode == expected, result.stdout + result.stderr
        return result

    run(sys.executable, "-m", "venv", "--system-site-packages", str(environment))
    scripts = environment / ("Scripts" if os.name == "nt" else "bin")
    python = str(scripts / ("python.exe" if os.name == "nt" else "python"))
    executable = str(scripts / ("forgerl.exe" if os.name == "nt" else "forgerl"))
    packages = [
        root,
        *(
            root / "examples" / name
            for name in ("huggingface_rollout", "math_reward", "grpo", "pytorch_trainer")
        ),
    ]
    run(
        python,
        "-m",
        "pip",
        "--disable-pip-version-check",
        "install",
        "--no-index",
        "--no-deps",
        "--no-build-isolation",
        *map(str, packages),
    )
    run(
        python,
        "-c",
        """import sys
from pathlib import Path
import forgerl, forgerl_grpo, forgerl_math_reward
import forgerl_pytorch_trainer, forgerl_huggingface_rollout
packages = (forgerl, forgerl_grpo, forgerl_math_reward,
            forgerl_pytorch_trainer, forgerl_huggingface_rollout)
for package in packages:
    assert Path(package.__file__).resolve().is_relative_to(Path(sys.prefix))
""",
    )
    model = tmp_path / "tiny-model"
    run(python, str(root / "tests/fixtures/build_tiny_model.py"), str(model))
    config = json.loads((root / "configs/simple-math.example.json").read_text(encoding="utf-8"))
    config["run"]["output_dir"] = str(tmp_path / "run")
    config["dataset"]["path"] = str(root / "data/simple-math/train.jsonl")
    config["tokenizer"] = {"path": str(model), "use_chat_template": False}
    config["system_prompt"] = None
    config["trainer"]["options"]["weights_path"] = str(model)
    config["rollout"]["options"].update(weights_path=str(model), max_new_tokens=2)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    report = json.loads(run(executable, "train", "--config", str(config_path)).stdout)
    assert report["state"] == "FINISHED"
    assert report["policy_version"] == report["published_version"] == report["loaded_version"] == 4
    output = Path(config["run"]["output_dir"])
    metrics = [json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()]
    samples = [
        json.loads(line)
        for line in (output / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(metrics) == 4 and len(samples) == 16
    assert [row["task_index"] for row in samples] == [i for i in range(8) for _ in range(2)]
    for step, row in enumerate(metrics):
        assert row["step"] == row["trajectory_version"] == step
        assert row["policy_version"] == step + 1
        assert all(math.isfinite(value) for value in row["metrics"].values())
        group = samples[step * 4 : step * 4 + 4]
        assert [s["group_id"] for s in group] == [0, 0, 1, 1]
        assert all(s["reward_valid"] and s["reward"] in (0.0, 1.0) for s in group)
        assert row["metrics"]["reward_mean"] == sum(s["reward"] for s in group) / 4
    assert all(s["policy_version"] == s["step"] for s in samples)
    assert len({s["request_id"] for s in samples}) == 16
    for version in range(5):
        snapshot = output / "weights" / f"policy_{version:06d}"
        manifest = json.loads((snapshot / "manifest.json").read_text())
        assert manifest["policy_version"] == version
        for name, digest in manifest["files"].items():
            assert hashlib.sha256((snapshot / name).read_bytes()).hexdigest() == digest

    bad_data = tmp_path / "bad.jsonl"
    bad_data.write_text("{}\n", encoding="utf-8")
    config["dataset"]["path"] = str(bad_data)
    config["run"]["output_dir"] = str(tmp_path / "bad-run")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    rejected = run(executable, "train", "--config", str(config_path), expected=1)
    assert "line 1" in rejected.stderr and rejected.stdout == ""
    assert not Path(config["run"]["output_dir"]).exists()

    config["dataset"]["path"] = str(root / "data/simple-math/train.jsonl")
    config["algorithm"]["plugin"] = "missing_algorithm"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    rejected = run(executable, "train", "--config", str(config_path), expected=1)
    assert "missing_algorithm" in rejected.stderr and rejected.stdout == ""
    failed = json.loads((Path(config["run"]["output_dir"]) / "summary.json").read_text())
    assert failed["state"] == "FAILED" and failed["policy_version"] == 0
