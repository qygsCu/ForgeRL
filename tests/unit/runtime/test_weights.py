"""Real directory publication, integrity and failed latest replacement."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from forgerl.runtime.weights import publish_weights
from forgerl.sdk import WeightSyncError
from forgerl.sdk.weights import verify_weight_snapshot


class Exporter:
    def save_model(self, directory):
        directory = Path(directory)
        directory.mkdir()
        (directory / "weights.bin").write_bytes(b"actual weights")
        (directory / "config.json").write_text("{}", encoding="utf-8")


def test_publication_and_content_roundtrip(tmp_path):
    snapshot = publish_weights(Exporter(), tmp_path, policy_version=0)
    assert verify_weight_snapshot(snapshot) == tmp_path / "policy_000000"
    pointer = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert pointer["checksum"] == snapshot.checksum and pointer["policy_version"] == 0
    second = publish_weights(Exporter(), tmp_path, policy_version=1)
    assert second.checksum != snapshot.checksum  # Version is bound into the manifest.
    assert verify_weight_snapshot(snapshot).exists()
    with pytest.raises(WeightSyncError, match="already exists"):
        publish_weights(Exporter(), tmp_path, policy_version=1)


@pytest.mark.parametrize(
    "failure", ["weights", "manifest", "missing", "extra", "version", "format"]
)
def test_tampered_or_incomplete_snapshots_are_rejected(tmp_path, failure):
    snapshot = publish_weights(Exporter(), tmp_path, policy_version=0)
    directory = Path(snapshot.uri)
    if failure == "weights":
        (directory / "weights.bin").write_bytes(b"changed")
    elif failure == "manifest":
        (directory / "manifest.json").write_text("{}", encoding="utf-8")
    elif failure == "missing":
        (directory / "weights.bin").unlink()
    elif failure == "extra":
        (directory / "unlisted.bin").write_bytes(b"new")
    elif failure == "version":
        snapshot = replace(snapshot, policy_version=1)
    else:
        snapshot = replace(snapshot, format="lora")
    with pytest.raises(WeightSyncError):
        verify_weight_snapshot(snapshot)


@pytest.mark.parametrize(
    "relative", ["../escape", "/absolute", "C:/drive", "sub\\file", "a/./b", "manifest.json"]
)
def test_manifest_paths_are_validated_at_file_boundary(tmp_path, relative):
    snapshot = publish_weights(Exporter(), tmp_path, policy_version=0)
    raw = json.dumps(
        {"schema_version": "1.0", "policy_version": 0, "files": {relative: "0" * 64}}
    ).encode()
    (Path(snapshot.uri) / "manifest.json").write_bytes(raw)
    snapshot = replace(snapshot, checksum="sha256:" + hashlib.sha256(raw).hexdigest())
    with pytest.raises(WeightSyncError):
        verify_weight_snapshot(snapshot)


def test_failed_pointer_update_preserves_latest_and_complete_orphan(tmp_path, monkeypatch):
    first = publish_weights(Exporter(), tmp_path, policy_version=0)
    pointer = (tmp_path / "latest.json").read_bytes()
    original = Path.replace

    def failed_replace(source, destination):
        if source.name.startswith(".latest-"):
            raise OSError("pointer write failed")
        return original(source, destination)

    monkeypatch.setattr(Path, "replace", failed_replace)
    with pytest.raises(OSError, match="pointer write"):
        publish_weights(Exporter(), tmp_path, policy_version=1)
    assert (tmp_path / "latest.json").read_bytes() == pointer
    assert verify_weight_snapshot(first).exists()
    assert (tmp_path / "policy_000001" / "manifest.json").exists()


def test_export_failure_leaves_pending_but_does_not_publish(tmp_path):
    class Failed:
        def save_model(self, directory):
            Path(directory).mkdir()
            (Path(directory) / "partial").write_bytes(b"partial")
            raise OSError("export failed")

    with pytest.raises(OSError, match="export failed"):
        publish_weights(Failed(), tmp_path, policy_version=0)
    assert not (tmp_path / "latest.json").exists()
    assert list(tmp_path.glob(".pending-*/partial"))
