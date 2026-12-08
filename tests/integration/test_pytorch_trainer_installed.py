"""Verify trainer installation without optional engine imports or downloads."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_installed_trainer_framework_and_forward(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    package = root / "examples" / "pytorch_trainer"
    environment = tmp_path / "venv"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PIP_NO_INDEX"] = "1"
    env["PIP_CONFIG_FILE"] = os.devnull

    def run(*args: str) -> subprocess.CompletedProcess[str]:
        result = subprocess.run(
            args,
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result

    run(sys.executable, "-m", "venv", "--system-site-packages", str(environment))
    scripts = environment / ("Scripts" if os.name == "nt" else "bin")
    python = str(scripts / ("python.exe" if os.name == "nt" else "python"))
    executable = str(scripts / ("forgerl.exe" if os.name == "nt" else "forgerl"))
    run(
        python,
        "-m",
        "pip",
        "--disable-pip-version-check",
        "install",
        "--no-index",
        "--no-deps",
        "--no-build-isolation",
        str(root),
        str(package),
    )
    inspected = json.loads(
        run(executable, "plugin", "inspect", "pytorch", "--kind", "trainer").stdout
    )
    assert inspected["metadata"]["kind"] == "trainer"
    assert inspected["metadata"]["requires_gpu"] is False
    assert inspected["config_schema"]["required"] == ["weights_path"]
    options = tmp_path / "options.json"
    options.write_text('{"weights_path": "not-loaded-by-validation"}', encoding="utf-8")
    validated = json.loads(
        run(
            executable,
            "plugin",
            "validate",
            "pytorch",
            "--kind",
            "trainer",
            "--options",
            str(options),
        ).stdout
    )
    assert validated == {
        "weights_path": "not-loaded-by-validation",
        "learning_rate": 1e-6,
        "max_grad_norm": 1.0,
    }
    run(
        python,
        "-c",
        """import sys
from pathlib import Path
import forgerl_pytorch_trainer
from forgerl_pytorch_trainer import PyTorchTrainer
assert Path(forgerl_pytorch_trainer.__file__).resolve().is_relative_to(Path(sys.prefix))
assert 'transformers' not in sys.modules
PyTorchTrainer()
assert 'transformers' not in sys.modules
""",
    )
    rules = run(
        python,
        "-m",
        "pytest",
        str(package / "tests"),
        "-c",
        str(package / "pyproject.toml"),
        "-q",
        "-p",
        "no:cacheprovider",
    )
    assert "passed" in rules.stdout
