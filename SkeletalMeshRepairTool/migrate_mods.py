"""Batch migrate cooked Hogwarts Legacy mod assets.

This module is deliberately a thin orchestration layer around the bounded
codecs in :mod:`hlmesh_full_codec` and :mod:`iostore_codec`.  It never edits
the input bytes in memory until a complete migration has succeeded, writes
each output atomically, and reloads written bytes when verification is
enabled.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Iterable, Sequence

from hlmesh_codec import BuildLayout
from hlmesh_full_codec import CookedMeshAsset
from hlmesh_output import atomic_write as _atomic_write, commit_files, _OutputCommit
from hlmesh_output import _commit_payloads as _shared_commit
from hlmesh_visibility import companion_path, read_companion, migrate_standalone
from iostore_codec import (
    APP_DIR,
    IoStoreCompressionError,
    IoStoreContainer,
    IoStoreMeshMigrationError,
    load_oodle,
)


SUPPORTED_INPUT_SUFFIXES = {".utoc", ".uasset", ".pak"}
OODLE_BASENAME = "oo2core_*_win64.dll"


class CliError(ValueError):
    """A user-facing input or conversion error."""


@dataclass
class BatchOptions:
    target: BuildLayout
    recursive: bool = True
    quiet: bool = False
    copy_unchanged: bool = True
    verify: bool = True
    oodle_dll: str | None = None
    fail_fast: bool = False
    require_companion: bool = False
    external_profile_names: str = "package"


@dataclass
class BatchSummary:
    input_path: str
    target: str
    started_at: float
    scanned: int = 0
    migrated: int = 0
    unchanged: int = 0
    skipped: int = 0
    failed: int = 0
    records: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        elapsed = max(0.0, time.monotonic() - self.started_at)
        errors = [record for record in self.records if record.get("status") == "failed"]
        return {
            "input_path": self.input_path,
            "target": self.target,
            "scanned": self.scanned,
            "migrated": self.migrated,
            "unchanged": self.unchanged,
            "skipped": self.skipped,
            "failed": self.failed,
            "elapsed_seconds": round(elapsed, 3),
            "processed_files": [record.get("source") for record in self.records],
            "records": self.records,
            "errors": errors,
        }


class Telemetry:
    """Unbuffered default-mode telemetry with a single quiet-mode gate."""

    def __init__(self, quiet: bool) -> None:
        self.quiet = quiet

    def line(self, message: str = "") -> None:
        if not self.quiet:
            print(message, flush=True)

    def phase(self, number: int, title: str) -> None:
        self.line(f"  [{number}/6] {title}")

    def error(self, message: str) -> None:
        print(f"ERROR: {message}", file=sys.stderr, flush=True)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_size(value: int) -> str:
    return f"{value:,} bytes"


def _atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = handle.name
        shutil.copyfile(source, temporary)
        try:
            os.replace(temporary, destination)
        except PermissionError:
            shutil.copyfile(temporary, destination)
            Path(temporary).unlink(missing_ok=True)
        temporary = None
    finally:
        if temporary is not None:
            try:
                Path(temporary).unlink()
            except FileNotFoundError:
                pass


def _commit_payloads(
    entries: Sequence[tuple[Path, bytes]], *, delete_paths: Sequence[Path] = ()
) -> _OutputCommit:
    return _shared_commit(entries, delete_paths=delete_paths, writer=_atomic_write)


def _normalise_target(value: str) -> BuildLayout:
    lowered = value.strip().lower()
    if lowered in {"new", "hl_new"}:
        return BuildLayout.NEW
    if lowered in {"old", "hl_old"}:
        return BuildLayout.OLD
    raise argparse.ArgumentTypeError("target must be new, hl_new, old, or hl_old")


def _split_search_path(value: str) -> Iterable[Path]:
    for item in value.split(os.pathsep):
        if item.strip():
            yield Path(item.strip().strip('"'))


def discover_oodle_dll(explicit: str | None = None) -> Path | None:
    """Return the first existing Oodle DLL in the documented search roots.

    ``HL_OODLE_DLL`` may be a file, a directory, or a path-list.  The search
    also covers the current directory, the application directory, PATH, and
    common UE/SDK environment roots.  Loading remains lazy at the CLI call
    site so uncompressed containers do not require Oodle.
    """

    roots: list[Path] = []
    if explicit:
        roots.extend(_split_search_path(explicit))
    env_value = os.environ.get("HL_OODLE_DLL")
    if env_value:
        roots.extend(_split_search_path(env_value))
    roots.append(Path.cwd())
    roots.append(APP_DIR)
    roots.extend(_split_search_path(os.environ.get("PATH", "")))
    for variable in ("UE4HL_ROOT", "UNREAL_ENGINE_ROOT", "UE_ROOT", "UE4_ROOT", "OODLE_SDK"):
        value = os.environ.get(variable)
        if not value:
            continue
        root = Path(value)
        roots.extend(
            (
                root,
                root / "Engine" / "Binaries" / "ThirdParty" / "Oodle" / "Win64",
                root / "Binaries" / "ThirdParty" / "Oodle" / "Win64",
                root / "lib",
                root / "bin",
            )
        )

    seen: set[str] = set()
    for root in roots:
        try:
            resolved = root.expanduser()
        except RuntimeError:
            continue
        key = os.path.normcase(str(resolved))
        if key in seen:
            continue
        seen.add(key)
        if resolved.is_file() and resolved.name.lower().startswith("oo2core_"):
            return resolved
        if not resolved.is_dir():
            continue
        for candidate in sorted(resolved.glob(OODLE_BASENAME)):
            if candidate.is_file():
                return candidate
    return None


def _load_oodle_for_cli(path: str | None) -> Any | None:
    if path:
        candidate = discover_oodle_dll(path)
        if candidate is None:
            raise CliError(f"--oodle-dll does not identify an existing Oodle DLL: {path}")
        try:
            return load_oodle(candidate)
        except (OSError, IoStoreCompressionError) as exc:
            raise CliError(f"could not load Oodle DLL {candidate}: {exc}") from exc

    candidate = discover_oodle_dll()
    if candidate is None:
        return None
    try:
        return load_oodle(candidate)
    except (OSError, IoStoreCompressionError) as exc:
        # Auto-discovery is best-effort.  A compressed input will still fail
        # closed with the codec's actionable Oodle error during parsing.
        return None


def _scan_inputs(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        suffix = input_path.suffix.lower()
        if suffix not in SUPPORTED_INPUT_SUFFIXES:
            raise CliError("input_path must be a directory, .utoc file, .uasset file, or standalone .pak file")
        if suffix == ".pak" and (
            input_path.with_suffix(".utoc").exists()
            or input_path.with_suffix(".ucas").exists()
        ):
            raise CliError(
                f"{input_path} is paired with .utoc/.ucas data; pass the .utoc container instead"
            )
        return [input_path]
    if not input_path.is_dir():
        raise CliError(f"input path does not exist or is not a directory: {input_path}")
    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    sources: list[Path] = []
    for path in iterator:
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix in {".utoc", ".uasset"}:
            sources.append(path)
        elif suffix == ".pak" and not (
            path.with_suffix(".utoc").exists() or path.with_suffix(".ucas").exists()
        ):
            sources.append(path)
    return sorted(sources, key=lambda path: str(path).lower())


def _destination_for(source: Path, input_path: Path, output_dir: Path | None, in_place: bool) -> Path:
    if in_place:
        return source
    assert output_dir is not None
    relative = source.name if input_path.is_file() else source.relative_to(input_path)
    return output_dir / relative


def _matching_bulk(container: IoStoreContainer, export_chunk_index: int) -> int | None:
    export_chunk = container.chunks[export_chunk_index]
    matches = [
        chunk.index
        for chunk in container.chunks
        if chunk.chunk_id[11] == 3 and chunk.chunk_id[:11] == export_chunk.chunk_id[:11]
    ]
    if len(matches) > 1:
        raise CliError(
            f"container chunk {export_chunk_index} has multiple matching BulkData companions: {matches}"
        )
    return matches[0] if matches else None


def _parse_mesh_candidate(
    container: IoStoreContainer, chunk_index: int, export_index: int, external_profile_names: str = "package"
) -> tuple[CookedMeshAsset, BuildLayout]:
    export_payload = container.read_chunk(chunk_index)
    bulk_index = _matching_bulk(container, chunk_index)
    bulk_payload = None if bulk_index is None else container.read_chunk(bulk_index)
    for layout in (BuildLayout.OLD, BuildLayout.NEW):
        try:
            asset = CookedMeshAsset.parse(
                export_payload,
                bulk_payload,
                profile=layout,
                export_index=export_index,
                external_profile_names=external_profile_names,
            )
            if asset.encode() == (export_payload, bulk_payload):
                return asset, layout
        except Exception:
            continue
    raise CliError(
        f"could not parse ExportBundleData chunk {chunk_index}, export {export_index} "
        "under either supported build layout"
    )


def _mesh_telemetry(telemetry: Telemetry, asset: CookedMeshAsset, prefix: str = "") -> None:
    summary = asset.parse_summary
    optional: list[str] = []
    for lod in asset.native.lods:
        stream = lod.streamed_data
        if stream is None:
            continue
        if stream.color is not None:
            optional.append("vertex-colors")
        if stream.cloth is not None:
            optional.append("cloth")
        if stream.skin_weight_profiles.entries:
            optional.append("skin-weight-profiles")
    active = ", ".join(sorted(set(optional))) or "none"
    telemetry.line(
        f"      {prefix}export {summary['export_index']}: "
        f"LODs={summary['lod_count']}, sections={summary['render_section_count']}, "
        f"optional={active}"
    )


def _copy_unchanged_container(
    source_utoc: Path, destination_utoc: Path, telemetry: Telemetry
) -> tuple[dict[str, Any], _OutputCommit]:
    source_ucas = source_utoc.with_suffix(".ucas")
    if not source_ucas.is_file():
        raise CliError(f"missing companion UCAS file: {source_ucas}")
    destination_ucas = destination_utoc.with_suffix(".ucas")
    entries = [
        (destination_utoc, source_utoc.read_bytes()),
        (destination_ucas, source_ucas.read_bytes()),
    ]
    copied = [str(destination_utoc), str(destination_ucas)]
    source_pak = source_utoc.with_suffix(".pak")
    if source_pak.is_file():
        destination_pak = destination_utoc.with_suffix(".pak")
        entries.append((destination_pak, source_pak.read_bytes()))
        copied.append(str(destination_pak))
    commit = commit_files(entries, companion=None, writer=_atomic_write)
    telemetry.line("      UNCHANGED (0 USkeletalMesh chunks)")
    copied_bytes = sum(Path(p).stat().st_size for p in copied)
    return (
        {"copied_files": copied, "source_bytes": copied_bytes, "output_bytes": copied_bytes},
        commit,
    )


def _verify_standalone(path: Path, bulk_path: Path | None, target: BuildLayout,
                       external_profile_names: str = "package") -> dict[str, Any]:
    uasset = path.read_bytes()
    ubulk = None if bulk_path is None else bulk_path.read_bytes()
    asset = CookedMeshAsset.parse(uasset, ubulk, profile=target, external_profile_names=external_profile_names)
    if asset.encode() != (uasset, ubulk):
        raise CliError(f"verification self-encode mismatch: {path}")
    companion = read_companion(path)
    if companion is not None:
        migrate_standalone(asset, target, companion=companion)
    return asset.parse_summary


def _verify_container(
    utoc_path: Path, ucas_path: Path, target: BuildLayout, oodle: Any | None, expected_meshes: int,
    external_profile_names: str = "package",
) -> list[dict[str, Any]]:
    container = IoStoreContainer.read(utoc_path, ucas_path, oodle=oodle,
                                      mesh_parse_options={"external_profile_names": external_profile_names})
    candidates = container.find_mesh_exports() if expected_meshes else ()
    if len(candidates) != expected_meshes:
        raise CliError(
            f"verification found {len(candidates)} skeletal mesh exports, expected {expected_meshes}"
        )
    summaries: list[dict[str, Any]] = []
    for candidate in candidates:
        export_payload = container.read_chunk(candidate.chunk_index)
        bulk_index = _matching_bulk(container, candidate.chunk_index)
        bulk_payload = None if bulk_index is None else container.read_chunk(bulk_index)
        asset = CookedMeshAsset.parse(
            export_payload,
            bulk_payload,
            profile=target,
            export_index=candidate.export_index,
            external_profile_names=external_profile_names,
        )
        if asset.encode() != (export_payload, bulk_payload):
            raise CliError(
                f"verification mesh self-encode mismatch: chunk {candidate.chunk_index}, "
                f"export {candidate.export_index}"
            )
        summaries.append(asset.parse_summary)
    return summaries


def _process_standalone_pak(
    source: Path,
    destination: Path,
    options: BatchOptions,
    telemetry: Telemetry,
    oodle: Any | None,
) -> dict[str, Any]:
    del oodle
    payload = source.read_bytes()
    telemetry.phase(1, "Standalone .pak inspection")
    telemetry.line(
        f"      standalone .pak={_format_size(len(payload))}, sha256={_sha256(payload)[:12]}"
    )
    telemetry.phase(2, "Chunk scanning & Zen header parsing")
    telemetry.line("      no IoStore companion: treating .pak as opaque standalone data")
    telemetry.phase(3, "Mesh migration")
    telemetry.line("      unchanged standalone .pak")
    telemetry.phase(4, "TOC & CAS rebuild")
    telemetry.line("      not applicable to standalone .pak")
    telemetry.phase(5, "Writing output")
    commit = _commit_payloads([(destination, payload)])
    telemetry.line(f"      copied to {destination} ({_format_size(len(payload))})")
    telemetry.phase(6, "Post-migration verification")
    if options.verify:
        try:
            if destination.read_bytes() != payload:
                raise CliError(f"verification byte mismatch: {destination}")
            telemetry.line("      verified: standalone .pak bytes unchanged")
        except BaseException:
            commit.rollback()
            raise
    else:
        telemetry.line("      skipped (--no-verify)")
    return {
        "kind": "standalone_pak",
        "source_layout": "n/a",
        "target_layout": "n/a",
        "mesh_exports": 0,
        "source_bytes": len(payload),
        "output_bytes": len(payload),
        "source_sha256": {"pak": _sha256(payload)},
        "output_sha256": {"pak": _sha256(payload)},
        "verification": {"bytes": len(payload)} if options.verify else None,
    }


def _visibility_report(source: bytes | None, output: bytes | None, destination: Path,
                       telemetry: Telemetry) -> dict[str, Any]:
    if output is not None:
        telemetry.line(f"      Keep {companion_path(destination)} with OLD files for lossless restoration.")
    elif source is not None:
        telemetry.line("      restored visibility from validated .hlvis companion")
    return {
        "source_sha256": _sha256(source) if source is not None else None,
        "output_path": str(companion_path(destination)) if output is not None else None,
        "output_sha256": _sha256(output) if output is not None else None,
        "restored": source is not None and output is None,
    }


def _process_standalone(
    source: Path,
    destination: Path,
    options: BatchOptions,
    telemetry: Telemetry,
    oodle: Any | None,
) -> dict[str, Any]:
    del oodle  # Kept in the common worker signature for deterministic dispatch.
    source_bulk = source.with_suffix(".ubulk")
    source_bulk_path = source_bulk if source_bulk.is_file() else None
    telemetry.phase(1, "Package header & bulk inspection")
    source_uasset = source.read_bytes()
    source_ubulk = None if source_bulk_path is None else source_bulk_path.read_bytes()
    telemetry.line(
        f"      uasset={_format_size(len(source_uasset))}, "
        f"ubulk={_format_size(len(source_ubulk or b''))}"
    )

    telemetry.phase(2, "Chunk scanning & Zen header parsing")
    source_asset: CookedMeshAsset | None = None
    source_layout: BuildLayout | None = None
    parse_errors: list[str] = []
    for candidate_layout in (BuildLayout.OLD, BuildLayout.NEW):
        try:
            candidate = CookedMeshAsset.parse(
                source_uasset, source_ubulk, profile=candidate_layout,
                external_profile_names=options.external_profile_names,
            )
            if candidate.encode() == (source_uasset, source_ubulk):
                source_asset, source_layout = candidate, candidate_layout
                break
        except Exception as exc:
            parse_errors.append(f"{candidate_layout.value}: {exc}")
    if source_asset is None or source_layout is None:
        detail = "; ".join(parse_errors[:2])
        raise CliError(f"could not parse standalone skeletal mesh {source}: {detail}")
    telemetry.line(f"      detected source layout: {source_layout.value}")
    _mesh_telemetry(telemetry, source_asset)

    telemetry.phase(3, "Mesh migration")
    companion = read_companion(source)
    migrated_uasset, migrated_ubulk, output_companion = migrate_standalone(
        source_asset, options.target, companion=companion, require_companion=options.require_companion
    )
    if source_layout == BuildLayout.OLD and options.target == BuildLayout.NEW and companion is None:
        telemetry.line("      bare OLD has no visibility metadata, defaulting sections to true")
    telemetry.line(
        f"      uasset delta={len(migrated_uasset) - len(source_uasset):+d}, "
        f"ubulk delta={len(migrated_ubulk or b'') - len(source_ubulk or b''):+d}"
    )

    telemetry.phase(4, "TOC & CAS rebuild")
    telemetry.line("      standalone asset: no TOC/CAS rebuild required")
    telemetry.phase(5, "Writing output")
    destination_bulk = destination.with_suffix(".ubulk")
    entries = [(destination, bytes(migrated_uasset))]
    if migrated_ubulk is not None:
        entries.append((destination_bulk, bytes(migrated_ubulk)))
    stale_bulk = (
        [destination_bulk]
        if migrated_ubulk is None and destination_bulk.exists()
        else []
    )
    commit = commit_files(entries, companion=output_companion, delete_paths=stale_bulk, writer=_atomic_write)
    telemetry.line(
        f"      {destination} ({_format_size(len(migrated_uasset))}, "
        f"sha256={_sha256(migrated_uasset)[:12]})"
    )
    if migrated_ubulk is not None:
        telemetry.line(
            f"      {destination_bulk} ({_format_size(len(migrated_ubulk))}, "
            f"sha256={_sha256(migrated_ubulk)[:12]})"
        )

    telemetry.phase(6, "Post-migration verification")
    verification = None
    try:
        if options.verify:
            verification = _verify_standalone(
                destination,
                destination_bulk if migrated_ubulk is not None else None,
                options.target,
                options.external_profile_names,
            )
            telemetry.line("      verified: target parse and exact self-encode")
        else:
            telemetry.line("      skipped (--no-verify)")
    except BaseException:
        commit.rollback()
        raise
    return {
        "kind": "standalone",
        "visibility": _visibility_report(companion, output_companion, destination, telemetry),
        "external_profile_names": options.external_profile_names,
        "source_layout": source_layout.value,
        "target_layout": options.target.value,
        "mesh_exports": 1,
        "source_bytes": len(source_uasset) + len(source_ubulk or b""),
        "output_bytes": len(migrated_uasset) + len(migrated_ubulk or b""),
        "source_sha256": {"uasset": _sha256(source_uasset), "ubulk": None if source_ubulk is None else _sha256(source_ubulk)},
        "output_sha256": {"uasset": _sha256(migrated_uasset), "ubulk": None if migrated_ubulk is None else _sha256(migrated_ubulk)},
        "verification": verification,
    }


def _process_container(
    source: Path,
    destination: Path,
    options: BatchOptions,
    telemetry: Telemetry,
    oodle: Any | None,
) -> dict[str, Any]:
    source_ucas = source.with_suffix(".ucas")
    if not source_ucas.is_file():
        raise CliError(f"missing companion UCAS file: {source_ucas}")
    telemetry.phase(1, "Container header & CAS inspection")
    source_utoc = source.read_bytes()
    source_ucas_bytes = source_ucas.read_bytes()
    companion = read_companion(source)
    parse_options = {"external_profile_names": options.external_profile_names}
    container = IoStoreContainer.parse(source_utoc, source_ucas_bytes, oodle=oodle,
                                       companion=companion, mesh_parse_options=parse_options)
    telemetry.line(
        f"      TOC v{container.header.version}, ContainerId=0x{container.header.container_id:016x}, "
        f"chunks={len(container.chunks)}, blocks={len(container.compression_blocks)}, "
        f"methods={','.join(container.compression_methods)}, "
        f"UCAS={_format_size(len(source_ucas_bytes))}"
    )

    telemetry.phase(2, "Chunk scanning & Zen header parsing")
    try:
        candidates = container.find_mesh_exports()
    except IoStoreMeshMigrationError:
        if not options.copy_unchanged:
            telemetry.phase(3, "Mesh migration")
            telemetry.line("      SKIPPED (0 USkeletalMesh chunks)")
            telemetry.phase(4, "TOC & CAS rebuild")
            telemetry.line("      skipped: no mesh chunks")
            telemetry.phase(5, "Writing output")
            telemetry.line("      skipped (--skip-unchanged)")
            telemetry.phase(6, "Post-migration verification")
            telemetry.line("      skipped: no output written")
            return {
                "kind": "iostore",
                "mesh_exports": 0,
                "source_bytes": len(source_utoc) + len(source_ucas_bytes),
                "output_bytes": 0,
            }
        telemetry.phase(3, "Mesh migration")
        telemetry.line("      no mesh chunks: preserving container bytes")
        telemetry.phase(4, "TOC & CAS rebuild")
        telemetry.line("      skipped: no mesh chunks")
        telemetry.phase(5, "Writing output")
        copied, commit = _copy_unchanged_container(source, destination, telemetry)
        telemetry.phase(6, "Post-migration verification")
        verification = None
        try:
            if options.verify:
                verification = _verify_container(
                    destination,
                    destination.with_suffix(".ucas"),
                    options.target,
                    oodle,
                    0,
                )
                telemetry.line("      verified: unchanged container reload")
            else:
                telemetry.line("      skipped (--no-verify)")
        except BaseException:
            commit.rollback()
            raise
        copied.update(
            {
                "kind": "iostore",
                "mesh_exports": 0,
                "source_sha256": {"utoc": _sha256(source_utoc), "ucas": _sha256(source_ucas_bytes)},
                "verification": verification,
            }
        )
        return copied
    telemetry.line(f"      USkeletalMesh exports={len(candidates)}")

    telemetry.phase(3, "Mesh migration")
    for candidate in candidates:
        try:
            asset, source_layout = _parse_mesh_candidate(
                container, candidate.chunk_index, candidate.export_index, options.external_profile_names
            )
            if source_layout == BuildLayout.OLD and options.target == BuildLayout.NEW and companion is None:
                telemetry.line("      bare OLD has no visibility metadata, defaulting sections to true")
            _mesh_telemetry(
                telemetry,
                asset,
                prefix=f"chunk {candidate.chunk_index}, {source_layout.value}, ",
            )
        except CliError:
            # The actual migration below remains the authority.  Avoid
            # turning optional telemetry probing into a second migration gate.
            telemetry.line(
                f"      chunk {candidate.chunk_index}, export {candidate.export_index}: "
                "mesh summary unavailable before migration"
            )
    migrated = container.migrate_meshes(options.target, mesh_parse_options=parse_options,
                                         require_companion=options.require_companion)
    migrated_utoc, migrated_ucas, output_companion = migrated.encode_with_visibility()
    telemetry.line(
        f"      TOC delta={len(migrated_utoc) - len(source_utoc):+d}, "
        f"UCAS delta={len(migrated_ucas) - len(source_ucas_bytes):+d}"
    )

    telemetry.phase(4, "TOC & CAS rebuild")
    telemetry.line(
        f"      chunks={len(migrated.chunks)}, blocks={len(migrated.compression_blocks)}, "
        f"directory-index={_format_size(len(migrated.directory_index))}"
    )
    telemetry.phase(5, "Writing output")
    destination_ucas = destination.with_suffix(".ucas")
    entries = [(destination, migrated_utoc), (destination_ucas, migrated_ucas)]
    source_pak = source.with_suffix(".pak")
    destination_pak = destination.with_suffix(".pak")
    if source_pak.is_file():
        entries.append((destination_pak, source_pak.read_bytes()))
    commit = commit_files(entries, companion=output_companion, writer=_atomic_write)
    telemetry.line(
        f"      FIoChunkHash metadata refreshed for {len(candidates)} migrated mesh export(s)"
    )
    telemetry.line(
        f"      {destination} ({_format_size(len(migrated_utoc))}, "
        f"sha256={_sha256(migrated_utoc)[:12]})"
    )
    telemetry.line(
        f"      {destination_ucas} ({_format_size(len(migrated_ucas))}, "
        f"sha256={_sha256(migrated_ucas)[:12]})"
    )

    telemetry.phase(6, "Post-migration verification")
    verification = None
    try:
        if options.verify:
            verification = _verify_container(
                destination, destination_ucas, options.target, oodle, len(candidates), options.external_profile_names
            )
            telemetry.line("      verified: target container parse and mesh self-encode")
        else:
            telemetry.line("      skipped (--no-verify)")
    except BaseException:
        commit.rollback()
        raise
    return {
        "kind": "iostore",
        "source_layout": "auto",
        "visibility": _visibility_report(companion, output_companion, destination, telemetry),
        "external_profile_names": options.external_profile_names,
        "target_layout": options.target.value,
        "mesh_exports": len(candidates),
        "source_bytes": len(source_utoc) + len(source_ucas_bytes),
        "output_bytes": len(migrated_utoc) + len(migrated_ucas),
        "source_sha256": {"utoc": _sha256(source_utoc), "ucas": _sha256(source_ucas_bytes)},
        "output_sha256": {"utoc": _sha256(migrated_utoc), "ucas": _sha256(migrated_ucas)},
        "verification": verification,
    }


def _process_one(
    source: Path,
    destination: Path,
    options: BatchOptions,
    telemetry: Telemetry,
    oodle: Any | None,
) -> dict[str, Any]:
    if source.suffix.lower() == ".utoc":
        return _process_container(source, destination, options, telemetry, oodle)
    if source.suffix.lower() == ".pak":
        return _process_standalone_pak(source, destination, options, telemetry, oodle)
    return _process_standalone(source, destination, options, telemetry, oodle)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Migrate Hogwarts Legacy cooked mesh mods between hl_old and hl_new layouts."
    )
    parser.add_argument(
        "input_path", type=Path, help="input directory, .utoc, .uasset, or standalone .pak"
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument("-o", "--output-dir", type=Path, help="destination directory")
    output.add_argument("--in-place", action="store_true", help="replace input files in place")
    parser.add_argument(
        "-t", "--target", type=_normalise_target, default=BuildLayout.NEW,
        help="target layout: new/hl_new or old/hl_old (default: new)",
    )
    recursive = parser.add_mutually_exclusive_group()
    recursive.add_argument("-r", "--recursive", dest="recursive", action="store_true", default=True)
    recursive.add_argument("--no-recursive", dest="recursive", action="store_false")
    parser.add_argument("-q", "--quiet", action="store_true", help="emit only errors")
    unchanged = parser.add_mutually_exclusive_group()
    unchanged.add_argument("--copy-unchanged", dest="copy_unchanged", action="store_true", default=True)
    unchanged.add_argument("--skip-unchanged", dest="copy_unchanged", action="store_false")
    verify = parser.add_mutually_exclusive_group()
    verify.add_argument("--verify", dest="verify", action="store_true", default=True)
    verify.add_argument("--no-verify", dest="verify", action="store_false")
    parser.add_argument("--require-companion", action="store_true",
                        help="require a bound .hlvis input for each mesh file during OLD restoration")
    parser.add_argument("--external-profile-names", choices=("package", "memory"), default="package",
                        help="external skin profile keys: package FName (default) or memory FString")
    parser.add_argument("--oodle-dll", help="path to an oo2core_*_win64.dll")
    parser.add_argument("--report-json", type=Path, help="write a machine-readable batch report")
    parser.add_argument("--fail-fast", action="store_true", help="abort at the first conversion error")
    return parser


def _check_report_path(report: Path, primaries: Iterable[Path]) -> None:
    """A final report is written even on failure. Check aliases before the batch."""
    def key(path: Path) -> str:
        return str(path.resolve(strict=False)).rstrip(" .").casefold()

    try:
        report_key = key(report)
        if report_key.endswith(".hlvis") or (os.name == "nt" and ":" in report.name):
            raise CliError("report path cannot overwrite a reserved .hlvis companion or file stream")
        existing = report.exists()
        for primary in primaries:
            paths = [primary]
            if primary.suffix.lower() == ".uasset":
                paths.extend((primary.with_suffix(".ubulk"), companion_path(primary)))
            elif primary.suffix.lower() == ".utoc":
                paths.extend((primary.with_suffix(".ucas"), primary.with_suffix(".pak"), companion_path(primary)))
            for path in paths:
                if key(path) == report_key or (existing and path.exists() and report.samefile(path)):
                    raise CliError(f"report path conflicts with an input or output file: {path}")
    except (OSError, RuntimeError) as exc:
        raise CliError(f"cannot check report path {report}: {exc}") from exc


def run_batch(
    input_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    in_place: bool = False,
    options: BatchOptions | None = None,
    report_json: str | Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run a batch programmatically, returning ``(exit_code, report)``."""

    source_root = Path(input_path)
    if not in_place and output_dir is None:
        raise CliError("provide --output-dir or explicitly select --in-place")
    if in_place and output_dir is not None:
        raise CliError("--in-place and --output-dir are mutually exclusive")
    output_root = None if output_dir is None else Path(output_dir)
    options = options or BatchOptions(BuildLayout.NEW)
    sources = _scan_inputs(source_root, options.recursive)
    jobs = [(source, _destination_for(source, source_root, output_root, in_place)) for source in sources]
    if report_json is not None:
        _check_report_path(Path(report_json), (path for job in jobs for path in job))
    telemetry = Telemetry(options.quiet)
    summary = BatchSummary(str(source_root), options.target.value, time.monotonic())
    summary.scanned = len(sources)
    if not options.quiet:
        telemetry.line(f"Scanning {source_root}: {len(sources)} supported input file(s)")
    oodle = _load_oodle_for_cli(options.oodle_dll)

    for source, destination in jobs:
        record: dict[str, Any] = {"source": str(source), "output": str(destination)}
        if not options.quiet:
            telemetry.line(f"\n{source}")
        try:
            details = _process_one(source, destination, options, telemetry, oodle)
            record.update(details)
            if details.get("mesh_exports", 1) == 0:
                status = "unchanged" if details.get("output_bytes", 0) else "skipped"
                record["status"] = status
                if status == "unchanged":
                    summary.unchanged += 1
                else:
                    summary.skipped += 1
            else:
                record["status"] = "migrated"
                summary.migrated += 1
        except Exception as exc:
            record.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
            summary.failed += 1
            telemetry.error(f"{source}: {exc}")
            if options.fail_fast:
                summary.records.append(record)
                break
        summary.records.append(record)

    report = summary.as_dict()
    if report_json is not None:
        report_path = Path(report_json)
        try:
            _atomic_write(report_path, json.dumps(report, indent=2, sort_keys=True).encode("utf-8"))
        except OSError as exc:
            raise CliError(f"could not write JSON report {report_path}: {exc}") from exc
    if not options.quiet:
        telemetry.line("\nSummary")
        telemetry.line(f"  scanned:   {summary.scanned}")
        telemetry.line(f"  migrated:  {summary.migrated}")
        telemetry.line(f"  unchanged: {summary.unchanged}")
        telemetry.line(f"  skipped:   {summary.skipped}")
        telemetry.line(f"  failed:    {summary.failed}")
        telemetry.line(f"  elapsed:   {report['elapsed_seconds']:.3f}s")
    return (1 if summary.failed else 0), report


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.in_place and args.output_dir is None:
        parser.error("either --output-dir or explicit --in-place is required")
    try:
        code, _ = run_batch(
            args.input_path,
            output_dir=args.output_dir,
            in_place=args.in_place,
            options=BatchOptions(
                target=args.target,
                recursive=args.recursive,
                quiet=args.quiet,
                copy_unchanged=args.copy_unchanged,
                verify=args.verify,
                require_companion=args.require_companion,
                external_profile_names=args.external_profile_names,
                oodle_dll=args.oodle_dll,
                fail_fast=args.fail_fast,
            ),
            report_json=args.report_json,
        )
    except CliError as exc:
        print(f"ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())

