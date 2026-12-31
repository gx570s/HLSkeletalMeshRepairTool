"""Bound false visibility for OLD archives.

This sidecar is outside UE serialization. SHA-256 detects stale data and
accidental corruption. It is not a signature. Legacy OLD files have no
marker, so require_companion must be set when a sidecar is expected.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from struct import Struct
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from hlmesh_full_codec import BuildLayout, BuildProfile, CookedMeshAsset


MAGIC = b"HLVIS001"
STANDALONE, IOSTORE = 1, 2
NO_CHUNK = bytes(12)
_HEADER = Struct("<8sII32s32s")
_RECORD = Struct("<12sIII")
_MAX_RECORDS = 1 << 20
_MAX_BYTES = _HEADER.size + _RECORD.size * _MAX_RECORDS + 32
Record = tuple[bytes, int, int, int]


class VisibilityError(ValueError):
    """Missing, conflicting or invalid reverse visibility metadata."""


def validate_profile(profile: BuildProfile) -> None:
    """The v3 capture/restore contract fixes OLD at 40. NEW serializes the word."""
    from hlmesh_codec import BuildLayout

    editor = profile.editor_object_version
    if type(editor) is not int or not (
        (profile.layout is BuildLayout.OLD and editor == 40)
        or (profile.layout is BuildLayout.NEW and 41 <= editor <= 0x7fffffff)
    ):
        raise VisibilityError("visibility persistence requires OLD editor 40 or NEW editor >= 41")


class StandaloneResult(NamedTuple):
    uasset: bytes
    ubulk: bytes | None
    companion: bytes | None


def companion_path(primary: Path) -> Path:
    primary = Path(primary)
    return primary.with_name(primary.name + ".hlvis")


def read_companion(primary: Path) -> bytes | None:
    path = companion_path(primary)
    if path.is_symlink():
        raise VisibilityError(f"refusing symlink visibility companion: {path}")
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return None
    if not 0 < size <= _MAX_BYTES:
        raise VisibilityError(f"invalid visibility companion size: {path}")
    with path.open("rb") as handle:
        raw = handle.read(size + 1)
    if len(raw) != size:
        raise VisibilityError(f"visibility companion changed while reading: {path}")
    return raw


def _binding(primary: bytes, secondary: bytes | None) -> tuple[bytes, bytes]:
    return sha256(primary).digest(), bytes(32) if secondary is None else sha256(secondary).digest()


def _check_id(kind: int, chunk: bytes) -> None:
    if (kind == STANDALONE and chunk == NO_CHUNK) or (
        kind == IOSTORE and len(chunk) == 12 and chunk[-1] == 2
    ):
        return
    raise VisibilityError("wrong visibility companion kind or chunk ID")


def pack_companion(kind: int, primary: bytes, secondary: bytes | None,
                   records: list[Record]) -> bytes | None:
    if not records:
        return None
    if len(records) > _MAX_RECORDS:
        raise VisibilityError("too many visibility records")
    data = bytearray(_HEADER.pack(MAGIC, kind, len(records), *_binding(primary, secondary)))
    previous = None
    for row in sorted(records):
        _check_id(kind, row[0])
        if row == previous:
            raise VisibilityError("duplicate visibility record")
        data += _RECORD.pack(*row)
        previous = row
    data += sha256(data).digest()
    return bytes(data)


def unpack_companion(raw: bytes | None, kind: int, primary: bytes, secondary: bytes | None,
                     *, required: bool = False) -> list[Record]:
    if raw is None:
        if required:
            raise VisibilityError("missing required .hlvis visibility companion")
        return []
    if not isinstance(raw, bytes) or not _HEADER.size+32 <= len(raw) <= _MAX_BYTES:
        raise VisibilityError("invalid visibility companion length or type")
    magic, tag, count, h1, h2 = _HEADER.unpack_from(raw)
    if magic != MAGIC or tag != kind or not 1 <= count <= _MAX_RECORDS:
        raise VisibilityError("invalid visibility companion version, kind or count")
    if len(raw) != _HEADER.size + count * _RECORD.size + 32:
        raise VisibilityError("truncated or extended visibility companion")
    if sha256(raw[:-32]).digest() != raw[-32:]:
        raise VisibilityError("visibility companion checksum mismatch")
    if (h1, h2) != _binding(primary, secondary):
        raise VisibilityError("stale visibility companion: OLD file binding mismatch")
    rows = []
    for row in _RECORD.iter_unpack(raw[_HEADER.size:-32]):
        _check_id(kind, row[0])
        if rows and row <= rows[-1]:
            raise VisibilityError("duplicate or unsorted visibility records")
        rows.append(row)
    return rows


def false_sections(asset: CookedMeshAsset, chunk: bytes) -> list[Record]:
    rows = []
    for i, lod in enumerate(asset.native.lods):
        for j, section in enumerate(lod.sections):
            value = section.inserted_visible
            if section.section_index != j or (value is not None and type(value) is not bool):
                raise VisibilityError("noncanonical section index or visibility")
            if value is False:
                rows.append((chunk, asset.export_index, i, j))
    return rows


def group_records(rows: list[Record]) -> dict[tuple[bytes, int], list[Record]]:
    grouped: dict[tuple[bytes, int], list[Record]] = {}
    for row in rows:
        grouped.setdefault((row[0], row[1]), []).append(row)
    return grouped


def restore(asset: CookedMeshAsset, chunk: bytes, records: list[Record]) -> CookedMeshAsset:
    """Apply checked IDs to a private copy. Never change the caller's AST."""
    from hlmesh_codec import BuildLayout

    if asset.profile.layout != BuildLayout.OLD:
        raise VisibilityError("visibility companion requires OLD source layout")
    current = false_sections(asset, chunk)
    if (asset.migration_provenance is not None or current) and current != records:
        raise VisibilityError("visibility companion conflicts with in-memory provenance")
    lods = [replace(lod, sections=list(lod.sections)) for lod in asset.native.lods]
    for cid, export, i, j in records:
        if cid != chunk or export != asset.export_index or i >= len(lods) or j >= len(lods[i].sections):
            raise VisibilityError("unmatched visibility chunk, export, LOD or section")
        lods[i].sections[j] = replace(lods[i].sections[j], inserted_visible=False)
    return replace(asset, native=replace(asset.native, lods=lods))


def migrate_standalone(asset: CookedMeshAsset, target: BuildProfile | BuildLayout | str, *,
                       companion: bytes | None = None, require_companion: bool = False) -> StandaloneResult:
    """Persist all non-None fields together. Use plain bytes on a later reload."""
    from hlmesh_full_codec import BuildLayout, BuildProfile

    profile = target if isinstance(target, BuildProfile) else BuildProfile.for_layout(target)
    validate_profile(asset.profile)
    validate_profile(profile)
    rows = unpack_companion(companion, STANDALONE, asset.uasset, asset.ubulk, required=require_companion)
    if rows:
        if asset.encode() != (asset.uasset, asset.ubulk):
            raise VisibilityError("OLD input was modified after parsing")
        asset = restore(asset, NO_CHUNK, rows)
    removed = false_sections(asset, NO_CHUNK) if profile.layout == BuildLayout.OLD else []
    package, bulk = asset.migrate_to(profile, capture_visibility=True)
    return StandaloneResult(bytes(package), bulk, pack_companion(STANDALONE, package, bulk, removed))

