"""Install GRPO independently and exercise real discovery outside the repository."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_installed_grpo_advantages_and_lifecycle(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    package = root / "examples" / "grpo"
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
    listed = run(executable, "plugin", "list", "--kind", "algorithm").stdout
    assert "grpo" in listed
    inspected = json.loads(
        run(executable, "plugin", "inspect", "grpo", "--kind", "algorithm").stdout
    )
    assert inspected["metadata"]["kind"] == "algorithm"
    assert inspected["config_schema"]["properties"]["advantage_epsilon"]["default"] == 1e-6
    options = tmp_path / "options.json"
    options.write_text('{"advantage_epsilon": 0.25, "kl_coef": 0.01}', encoding="utf-8")
    validated = json.loads(
        run(
            executable,
            "plugin",
            "validate",
            "grpo",
            "--kind",
            "algorithm",
            "--options",
            str(options),
        ).stdout
    )
    assert validated == {"advantage_epsilon": 0.25, "clip_ratio": 0.2, "kl_coef": 0.01}
    options.write_text('{"advantage_epsilon": 0, "kl_coef": 0.01}', encoding="utf-8")
    rejected = subprocess.run(
        [
            executable,
            "plugin",
            "validate",
            "grpo",
            "--kind",
            "algorithm",
            "--options",
            str(options),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert rejected.returncode == 1
    assert rejected.stdout == "" and "advantage_epsilon" in rejected.stderr
    check = tmp_path / "check_advantages.py"
    check.write_text(
        """from pathlib import Path
import sys
import torch
import forgerl_grpo
from forgerl.config.models import PluginSelection
from forgerl.runtime.discovery import discover_plugins
from forgerl.runtime.lifecycle import managed_plugin
from forgerl.runtime.validation import validate_plugin_options
from forgerl.sdk import AlgorithmPlugin, PluginContext, PluginKind
from typing import cast

assert Path(forgerl_grpo.__file__).resolve().is_relative_to(Path(sys.prefix))
def reject_cuda(*args, **kwargs):
    raise AssertionError("CPU GRPO must not access CUDA")
torch.cuda._lazy_init = reject_cuda
torch.cuda.is_available = reject_cuda
registry = discover_plugins()
descriptor = registry.get(PluginKind.ALGORITHM, "grpo")
config = validate_plugin_options(
    PluginSelection(plugin="grpo", options={"advantage_epsilon": 0.25, "kl_coef": 0.01}),
    kind=PluginKind.ALGORITHM, registry=registry,
)
# Use the package test fixture to construct a valid SDK batch without copying it.
import runpy
make_batch = runpy.run_path(sys.argv[1])["batch"]
with managed_plugin(descriptor, PluginContext(config)) as plugin:
    batch = make_batch(torch.tensor([0., 1.]), [10, 10])
    result = plugin.compute_advantages(batch)
    current = torch.full((2, 1), -1., requires_grad=True)
    loss = cast(AlgorithmPlugin, plugin).compute_loss(
        batch, new_logprobs=current, ref_logprobs=torch.full((2, 1), -1.2),
    )
    assert loss.ndim == 0 and loss.item() > 0
    loss.backward()
    assert torch.isfinite(current.grad).all() and current.grad.abs().sum() > 0
torch.testing.assert_close(result, torch.tensor([-2 / 3, 2 / 3]))
print("Installed GRPO verified without CUDA")
""",
        encoding="utf-8",
    )
    assert (
        "verified without CUDA"
        in run(python, str(check), str(package / "tests" / "test_advantages.py")).stdout
    )
    rule_tests = run(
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
    assert "passed" in rule_tests.stdout
