"""Integrity manifests for exported model artifacts.

The manifest is deliberately simple and portable: each line contains a SHA-256
digest followed by two spaces and a POSIX-relative file name. Verification
rejects missing, additional, duplicated, unsafe, or modified entries before a
pickle-based model is deserialized.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST_NAME = "SHA256SUMS"
SERVING_METADATA_NAME = "serving_config.json"
_DIGEST = re.compile(r"^[0-9a-fA-F]{64}$")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_serving_metadata(
    output_path: str | Path,
    *,
    decision_threshold: float,
    model_name: str,
    model_version: str,
    model_alias: str,
) -> Path:
    """Write serving settings that must survive registry-to-image export."""

    threshold = float(decision_threshold)
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("decision_threshold must be finite and between 0 and 1")
    root = Path(output_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Model export directory does not exist: {root}")
    payload: dict[str, Any] = {
        "decision_threshold": threshold,
        "model_name": model_name,
        "model_version": str(model_version),
        "model_alias": model_alias,
    }
    destination = root / SERVING_METADATA_NAME
    temporary = root / f".{SERVING_METADATA_NAME}.tmp"
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def read_serving_metadata(output_path: str | Path) -> dict[str, Any]:
    """Read and validate exported serving settings after manifest verification."""

    root = Path(output_path)
    path = root / SERVING_METADATA_NAME
    if not path.exists():
        return {}
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Model artifact integrity check failed: invalid serving metadata")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Model artifact integrity check failed: invalid serving metadata"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Model artifact integrity check failed: invalid serving metadata")
    if "decision_threshold" in payload:
        try:
            threshold = float(payload["decision_threshold"])
        except (TypeError, ValueError) as exc:
            raise RuntimeError("Model artifact integrity check failed: invalid threshold") from exc
        if not math.isfinite(threshold) or not 0 < threshold < 1:
            raise RuntimeError("Model artifact integrity check failed: invalid threshold")
        payload["decision_threshold"] = threshold
    return payload


def _files(root: Path) -> list[Path]:
    files = []
    for path in root.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"Model artifact integrity check failed: symlink {path}")
        if path.is_file() and path != root / MANIFEST_NAME:
            files.append(path)
    return sorted(files, key=lambda path: path.relative_to(root).as_posix())


def _artifact_path(root: Path, relative: str) -> Path:
    # Manifests use POSIX paths even when they are created on another platform.
    pure = PurePosixPath(relative)
    if not relative or pure.is_absolute() or ".." in pure.parts or "\\" in relative:
        raise RuntimeError(f"Model artifact integrity check failed: unsafe path {relative!r}")
    root_resolved = root.resolve()
    artifact = (root / Path(*pure.parts)).resolve()
    try:
        artifact.relative_to(root_resolved)
    except ValueError as exc:
        raise RuntimeError(
            f"Model artifact integrity check failed: unsafe path {relative!r}"
        ) from exc
    if artifact.is_symlink() or not artifact.is_file():
        raise RuntimeError(f"Model artifact integrity check failed: missing {relative}")
    return artifact


def write_sha256_manifest(output_path: str | Path) -> Path:
    """Write a complete manifest for every regular file in an exported model."""

    root = Path(output_path)
    if not root.is_dir():
        raise FileNotFoundError(f"Model export directory does not exist: {root}")
    manifest = root / MANIFEST_NAME
    if manifest.is_symlink():
        raise RuntimeError("Model artifact integrity check failed: manifest is a symlink")
    lines = [f"{_sha256(path)}  {path.relative_to(root).as_posix()}" for path in _files(root)]
    # Replace the manifest atomically on the same filesystem.
    temporary = root / f".{MANIFEST_NAME}.tmp"
    try:
        temporary.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        temporary.replace(manifest)
    finally:
        temporary.unlink(missing_ok=True)
    return manifest


def verify_sha256_manifest(output_path: str | Path, *, required: bool = False) -> None:
    """Verify a model directory before deserialization.

    Legacy local MLflow directories may omit a manifest only when
    ``required`` is false. Production sets ``required=True`` and therefore can
    never silently deserialize an unverified artifact.
    """

    root = Path(output_path)
    if not root.is_dir():
        raise RuntimeError(f"Model artifact integrity check failed: directory {root}")
    manifest = root / MANIFEST_NAME
    if manifest.is_symlink():
        raise RuntimeError("Model artifact integrity check failed: manifest is a symlink")
    if not manifest.exists():
        if required:
            raise RuntimeError("Model artifact integrity check failed: SHA256SUMS is required")
        return

    entries: dict[str, str] = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("  ", 1)
        if len(parts) != 2 or not _DIGEST.fullmatch(parts[0]):
            raise RuntimeError("Model artifact integrity check failed: malformed manifest entry")
        expected, relative = parts[0].lower(), parts[1]
        if relative in entries:
            raise RuntimeError(f"Model artifact integrity check failed: duplicate {relative}")
        artifact = _artifact_path(root, relative)
        if _sha256(artifact) != expected:
            raise RuntimeError(f"Model artifact integrity check failed: {relative}")
        entries[relative] = expected

    actual = {path.relative_to(root).as_posix() for path in _files(root)}
    if actual != set(entries):
        raise RuntimeError(
            "Model artifact integrity check failed: manifest does not list every file"
        )
