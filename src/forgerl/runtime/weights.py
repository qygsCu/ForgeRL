"""Single-writer complete-directory publication; not a resumable checkpoint."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from forgerl.sdk import TrainerBackend, WeightSnapshot, WeightSyncError
from forgerl.sdk.schemas import WEIGHT_SNAPSHOT_SCHEMA_VERSION
from forgerl.sdk.weights import WEIGHT_MANIFEST_NAME, file_sha256


def publish_weights(
    trainer: TrainerBackend, directory: Path, *, policy_version: int
) -> WeightSnapshot:
    """Export, hash, rename complete weights, then atomically replace latest.json.

    The coordinator provides a nonnegative version and serializes publications.
    Preserve partial/orphan artifacts on failure, and never replace old model
    directories. The consumer verifies bytes when loading; this writer creates
    the descriptor rather than rescanning its own newly generated manifest.
    """
    pending = directory / f".pending-{policy_version:06d}-{uuid4().hex}"
    final = directory / f"policy_{policy_version:06d}"
    if final.exists():
        raise WeightSyncError(f"weight version already exists: {final}")
    trainer.save_model(str(pending))
    files = {}
    for path in sorted(pending.rglob("*")):
        if path.is_symlink():
            raise WeightSyncError("exported weights must not contain symlinks")
        if path.is_file():
            relative = path.relative_to(pending).as_posix()
            if relative == WEIGHT_MANIFEST_NAME:
                raise WeightSyncError("model exporter must not supply the runtime manifest")
            files[relative] = file_sha256(path)
    if not files:
        raise WeightSyncError("model exporter returned an empty directory")
    raw = json.dumps(
        {"schema_version": "1.0", "policy_version": policy_version, "files": files},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    with (pending / WEIGHT_MANIFEST_NAME).open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(final)
    snapshot = WeightSnapshot(
        schema_version=WEIGHT_SNAPSHOT_SCHEMA_VERSION,
        policy_version=policy_version,
        format="full",
        uri=str(final.resolve()),
        checksum="sha256:" + hashlib.sha256(raw).hexdigest(),
        metadata={},
    )
    pointer = directory / f".latest-{uuid4().hex}.tmp"
    with pointer.open("x", encoding="utf-8") as stream:
        json.dump(asdict(snapshot), stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    pointer.replace(directory / "latest.json")
    return snapshot
