"""Recoverable output transaction shared by CLI and direct IoStore writes."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import Callable, Sequence

from hlmesh_visibility import companion_path, read_companion


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = handle.name
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.replace(temporary, path)
        except PermissionError:
            # Some managed Windows sandboxes deny rename even when the
            # destination directory is writable.  Preserve the normal
            # atomic path on real workstations, with a narrow direct-write
            # fallback so the CLI remains usable in that environment.
            path.write_bytes(data)
            Path(temporary).unlink(missing_ok=True)
        temporary = None
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink()
            except FileNotFoundError:
                pass


@dataclass
class _OutputCommit:
    originals: dict[Path, bytes | None]

    def rollback(self) -> None:
        rollback_errors: list[Exception] = []
        for path, original in self.originals.items():
            try:
                if original is None:
                    path.unlink(missing_ok=True)
                else:
                    path.write_bytes(original)
            except Exception as rollback_error:  # pragma: no cover - OS failure path
                rollback_errors.append(rollback_error)
        if rollback_errors:
            raise OSError(
                f"output transaction rollback failed for {len(rollback_errors)} file(s)"
            ) from rollback_errors[0]


def _commit_payloads(
    entries: Sequence[tuple[Path, bytes]], *, delete_paths: Sequence[Path] = (),
    writer: Callable[[Path, bytes], None] = atomic_write
) -> _OutputCommit:
    """Commit all files for one mod as a recoverable small transaction.

    The normal path uses per-file atomic replacement.  A managed Windows
    sandbox can deny ``os.replace`` even for writable directories, so
    ``atomic_write`` has a narrow direct-write fallback; the pre-image table
    here ensures that a later companion-file failure restores every earlier
    output and never leaves a mixed uasset/ubulk or utoc/ucas pair.
    """

    unique: dict[Path, bytes] = {}
    for path, data in entries:
        if path in unique:
            raise ValueError(f"duplicate output path in one mod transaction: {path}")
        unique[path] = bytes(data)
    delete_set = set(delete_paths)
    if delete_set.intersection(unique):
        raise ValueError("one output path cannot be both written and deleted in a transaction")
    targets = tuple(unique) + tuple(delete_set)
    originals: dict[Path, bytes | None] = {
        path: (path.read_bytes() if path.exists() else None) for path in targets
    }
    commit = _OutputCommit(originals)
    try:
        for path, data in unique.items():
            writer(path, data)
        for path in delete_set:
            path.unlink(missing_ok=True)
    except BaseException:
        commit.rollback()
        raise
    return commit


def commit_files(entries: Sequence[tuple[Path, bytes]], *, companion: bytes | None,
                 delete_paths: Sequence[Path] = (),
                 writer: Callable[[Path, bytes], None] = atomic_write) -> _OutputCommit:
    """Primary path comes first. Replace or remove only its reserved .hlvis sibling."""
    primary = entries[0][0]
    path = companion_path(primary)
    if path.is_symlink() or any(other == path for other, _ in entries):
        raise ValueError(f"unsafe visibility companion destination: {path}")
    writes, deletes = list(entries), list(delete_paths)
    if companion is not None:
        writes.append((path, companion))
    elif path.exists():
        deletes.append(path)
    commit = _commit_payloads(writes, delete_paths=deletes, writer=writer)
    try:
        if read_companion(primary) != companion:
            raise OSError(f"visibility companion verification failed: {path}")
        if companion is not None:
            for output, payload in entries:
                if output.read_bytes() != payload:
                    raise OSError(f"visibility-bound output differs after write: {output}")
    except BaseException:
        commit.rollback()
        raise
    return commit

