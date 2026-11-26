"""Install and inspect the HF scaffold without loading a model or Transformers."""

import json
import os
import subprocess
import sys
from pathlib import Path


def test_huggingface_scaffold_installs_and_validates_without_inference(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    package = root / "examples" / "huggingface_rollout"
    environment = tmp_path / "venv"
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PIP_NO_INDEX"] = "1"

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
    python = scripts / ("python.exe" if os.name == "nt" else "python")
    executable = scripts / ("forgerl.exe" if os.name == "nt" else "forgerl")
    run(
        str(python),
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
        run(str(executable), "plugin", "inspect", "huggingface", "--kind", "rollout").stdout
    )
    assert inspected["metadata"]["name"] == "huggingface"
    assert inspected["metadata"]["requires_gpu"] is False
    assert set(inspected["config_schema"]["required"]) == {
        "policy_version",
        "max_new_tokens",
    }
    assert {"weights_path", "model_name"} <= set(inspected["config_schema"]["properties"])
    validated = json.loads(
        run(
            str(executable),
            "plugin",
            "validate",
            "huggingface",
            "--kind",
            "rollout",
            "--options",
            str(package / "options.example.json"),
        ).stdout
    )
    assert validated["max_new_tokens"] == 32
    hub_validated = json.loads(
        run(
            str(executable),
            "plugin",
            "validate",
            "huggingface",
            "--kind",
            "rollout",
            "--options",
            str(package / "options.hub.example.json"),
        ).stdout
    )
    assert hub_validated["model_name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert hub_validated["weights_path"] is None

    run(
        str(python),
        "-c",
        """
import sys
from pydantic import BaseModel, ValidationError
from forgerl.sdk import ConfigurationError, PluginContext, PluginExecutionError
from forgerl_huggingface_rollout import HuggingFaceRollout, HuggingFaceRolloutConfig

assert 'transformers' not in sys.modules
base = dict(weights_path=' model directory ', policy_version=0, max_new_tokens=32)
config = HuggingFaceRolloutConfig(**base)
assert config.weights_path == ' model directory '
hub = HuggingFaceRolloutConfig(
    model_name='Qwen/Qwen2.5-0.5B-Instruct', policy_version=0, max_new_tokens=32,
)
assert hub.weights_path is None
assert hub.model_name == 'Qwen/Qwen2.5-0.5B-Instruct'
for sources in ({}, {'weights_path': None, 'model_name': None},
                {'weights_path': 'directory', 'model_name': 'org/model'},
                {'model_name': ''}, {'model_name': '  '}, {'model_name': 1}):
    try:
        HuggingFaceRolloutConfig(policy_version=0, max_new_tokens=32, **sources)
    except ValidationError:
        pass
    else:
        raise AssertionError(sources)
for key, value in (
    ('weights_path', ''), ('weights_path', '  '), ('weights_path', 1),
    ('policy_version', -1), ('policy_version', True), ('policy_version', '0'),
    ('max_new_tokens', 0), ('max_new_tokens', True), ('max_new_tokens', 1.0),
    ('batch_size', 0), ('batch_size', -1), ('batch_size', True), ('batch_size', 1.0),
    ('temperature', 0.8),
):
    try:
        HuggingFaceRolloutConfig(**(base | {key: value}))
    except ValidationError:
        pass
    else:
        raise AssertionError((key, value))
try:
    config.max_new_tokens = 64
except ValidationError:
    pass
else:
    raise AssertionError('config must be frozen')

plugin = HuggingFaceRollout()
try:
    plugin.generate((), expected_policy_version=0)
except PluginExecutionError:
    pass
else:
    raise AssertionError('uninitialized generate must fail')
from types import SimpleNamespace, ModuleType
from pathlib import Path
import torch

calls = []
class FakeModel:
    config = SimpleNamespace(is_encoder_decoder=False)
    generation_config = SimpleNamespace(eos_token_id=2)
    def to(self, device):
        assert device == 'cpu'
        return self
    def eval(self):
        self.evaluated = True
        return self
    def can_generate(self):
        return True
class Loader:
    error = None
    @classmethod
    def from_pretrained(cls, source, **kwargs):
        calls.append((source, kwargs))
        if cls.error:
            raise cls.error
        return FakeModel()
module = ModuleType('transformers')
module.AutoModelForCausalLM = Loader
sys.modules['transformers'] = module
plugin.initialize(PluginContext(hub))
assert plugin._model.evaluated and plugin._policy_version == 0
assert calls[-1] == (hub.model_name, dict(local_files_only=False, dtype=torch.float32))
try:
    plugin.initialize(PluginContext(hub))
except PluginExecutionError:
    pass
else:
    raise AssertionError('duplicate initialization')
plugin.shutdown()
plugin.shutdown()
directory = Path('weights')
directory.mkdir()
local = HuggingFaceRolloutConfig(weights_path=str(directory), policy_version=7, max_new_tokens=32)
plugin.initialize(PluginContext(local))
assert plugin._policy_version == 7
assert calls[-1][1]['local_files_only'] is True
plugin.shutdown()
for settings, error in ((config, ConfigurationError), (hub, OSError)):
    Loader.error = OSError('download failed')
    try:
        plugin.initialize(PluginContext(settings))
    except error:
        pass
    else:
        raise AssertionError('loading must fail')
    assert plugin._model is None and plugin._config is None and plugin._policy_version is None
Loader.error = None
FakeModel.config = SimpleNamespace(is_encoder_decoder=True)
try:
    plugin.initialize(PluginContext(hub))
except ConfigurationError:
    pass
else:
    raise AssertionError('encoder-decoder must be rejected')
assert plugin._model is None and plugin._policy_version is None
sys.modules.pop('transformers')
""",
    )
    run(
        str(python),
        "-m",
        "pytest",
        str(package / "tests"),
        "-q",
        "-p",
        "no:cacheprovider",
    )
