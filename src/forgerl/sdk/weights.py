"""Local full-model manifest verification shared by consumers, not runtime internals."""

import hashlib
import json
from pathlib import Path, PurePosixPath

from forgerl.sdk.errors import WeightSyncError
from forgerl.sdk.schemas import WeightSnapshot

WEIGHT_MANIFEST_NAME = "manifest.json"


def file_sha256(path: Path) -> str:
    """Hash file contents without loading a complete model into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_weight_snapshot(snapshot: WeightSnapshot) -> Path:
    """Verify a trusted descriptor against actual, immutable local model files.

    Descriptor construction/entry validation establishes its structure. Resource
    format, manifest identity/version, paths and bytes are checked here once by
    the loading consumer. This does not authenticate a publisher or lock files.
    """
    if snapshot.format != "full" or snapshot.uri is None:
        raise WeightSyncError("local model loading requires a full snapshot directory")
    directory = Path(snapshot.uri).resolve()
    try:
        raw = (directory / WEIGHT_MANIFEST_NAME).read_bytes()
        if "sha256:" + hashlib.sha256(raw).hexdigest() != snapshot.checksum:
            raise WeightSyncError("snapshot manifest checksum mismatch")
        manifest = json.loads(raw)
        if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
            raise WeightSyncError("unsupported weight manifest")
        if (
            type(manifest.get("policy_version")) is not int
            or manifest["policy_version"] != snapshot.policy_version
        ):
            raise WeightSyncError("snapshot manifest policy version mismatch")
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            raise WeightSyncError("snapshot manifest must list model files")
        for relative, expected in files.items():
            if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
                raise WeightSyncError("invalid snapshot relative path")
            path = PurePosixPath(relative)
            if (
                path.is_absolute()
                or ".." in path.parts
                or path.as_posix() != relative
                or relative == WEIGHT_MANIFEST_NAME
            ):
                raise WeightSyncError("invalid snapshot relative path")
            target = directory / relative
            if not target.resolve().is_relative_to(directory) or target.is_symlink():
                raise WeightSyncError("snapshot file escapes directory or is a symlink")
            if file_sha256(target) != expected:
                raise WeightSyncError(f"snapshot file checksum mismatch: {relative}")
        actual = set()
        for candidate in directory.rglob("*"):
            if candidate.is_symlink():
                raise WeightSyncError("snapshot contains a symlink")
            if candidate.is_file() and candidate != directory / WEIGHT_MANIFEST_NAME:
                actual.add(candidate.relative_to(directory).as_posix())
        if actual != set(files):
            raise WeightSyncError("snapshot contains missing or unlisted files")
    except (OSError, ValueError, TypeError) as exc:
        raise WeightSyncError(f"cannot verify snapshot directory {directory}: {exc}") from exc
    return directory
