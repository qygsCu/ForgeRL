"""Demonstrate a real test failure in an installed temporary GRPO copy, then restore."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    project_source = root / "examples/grpo/src/forgerl_grpo/advantages.py"
    before = hashlib.sha256(project_source.read_bytes()).hexdigest()
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(PYTHONIOENCODING="utf-8", PIP_NO_INDEX="1", PIP_CONFIG_FILE=os.devnull)
    results = {}
    with tempfile.TemporaryDirectory(prefix="forgerl-mutation-") as temporary:
        directory = Path(temporary)
        package = directory / "grpo"
        shutil.copytree(
            root / "examples/grpo",
            package,
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "build", "dist"),
        )

        def run(*args: str) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                args,
                cwd=directory,
                env=env,
                text=True,
                encoding="utf-8",
                capture_output=True,
                timeout=180,
            )

        created = run(
            sys.executable, "-m", "venv", "--system-site-packages", str(directory / "venv")
        )
        assert created.returncode == 0, created.stdout + created.stderr
        scripts = directory / "venv" / ("Scripts" if os.name == "nt" else "bin")
        python = str(scripts / ("python.exe" if os.name == "nt" else "python"))
        installed = run(
            python,
            "-m",
            "pip",
            "--disable-pip-version-check",
            "install",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "-e",
            str(package),
        )
        assert installed.returncode == 0, installed.stdout + installed.stderr
        identity = run(
            python,
            "-c",
            "from pathlib import Path; import forgerl_grpo; "
            "assert Path(forgerl_grpo.__file__).resolve().is_relative_to(Path('grpo').resolve())",
        )
        assert identity.returncode == 0, identity.stdout + identity.stderr
        source = package / "src/forgerl_grpo/advantages.py"
        original = source.read_text(encoding="utf-8")
        assert original.count("std(correction=0)") == 1
        command = (
            python,
            "-m",
            "pytest",
            str(package / "tests/test_advantages.py")
            + "::test_matches_independent_population_std_reference",
            "-q",
            "-p",
            "no:cacheprovider",
        )
        baseline = run(*command)
        results["baseline"] = baseline.returncode
        assert baseline.returncode == 0, baseline.stdout + baseline.stderr
        try:
            # A one-line statistics bug. Equal byte length would allow stale pyc
            # reuse on fast filesystems, so also change source length explicitly.
            source.write_text(
                original.replace("std(correction=0)", "std(correction=1) # MUTANT\n"),
                encoding="utf-8",
            )
            mutant = run(*command)
            results["mutant"] = mutant.returncode
            assert mutant.returncode == 1 and "FAILED" in mutant.stdout, (
                mutant.stdout + mutant.stderr
            )
            assert "test_matches_independent_population_std_reference" in mutant.stdout
        finally:
            source.write_text(original, encoding="utf-8")
        restored = run(*command)
        results["restored"] = restored.returncode
        assert restored.returncode == 0, restored.stdout + restored.stderr
    after = hashlib.sha256(project_source.read_bytes()).hexdigest()
    assert before == after, "the project source must remain unchanged"
    report = {
        "mutation": "population std -> sample std",
        "exit_codes": results,
        "original_source_changed": False,
        "source_sha256_before": before,
        "source_sha256_after": after,
        "result": "PASS",
    }
    destination = root / "outputs/mutation-check.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
