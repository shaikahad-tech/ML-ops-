"""Shared MLflow registry locking and alias operations."""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path

from filelock import FileLock

_URI_SCHEME = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _file_store_path(tracking_uri: str | None) -> Path | None:
    """Return the local FileStore path for file URIs and bare paths."""

    if not tracking_uri:
        return None
    if tracking_uri.startswith("file:"):
        raw_path = tracking_uri.removeprefix("file:")
        # MLflow accepts file:./relative and file:///absolute forms.
        if raw_path.startswith("//") and not raw_path.startswith("///"):
            raw_path = raw_path[1:]
        return Path(raw_path).expanduser().resolve()
    if _URI_SCHEME.match(tracking_uri) and not re.match(r"^[A-Za-z]:[\\/]", tracking_uri):
        return None
    return Path(tracking_uri).expanduser().resolve()


@contextmanager
def registry_write_lock(tracking_uri: str | None):
    """Serialize registry writes for a shared legacy file store.

    The lock lives beside, not inside, the FileStore root so MLflow never sees
    an unexpected experiment directory. Remote/SQL stores use their own
    transactional controls and do not need this file lock.
    """
    store = _file_store_path(tracking_uri)
    if store is None:
        yield
        return
    lock_path = store.parent / f".{store.name}.registry-write.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path), is_singleton=True):
        yield


def set_model_alias(client, model_name: str, alias: str, version: str) -> None:
    """Set an alias using the available MLflow 2.x client spelling."""
    with registry_write_lock(getattr(client, "tracking_uri", None)):
        setter = getattr(client, "set_registered_model_alias", None)
        if setter is None:
            setter = getattr(client, "set_model_version_alias", None)
        if setter is None:
            raise AttributeError("MLflow client does not support model aliases")
        setter(model_name, alias, str(version))
