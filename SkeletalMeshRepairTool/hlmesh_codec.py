"""UE Zen package and cooked USkeletalMesh codecs.

The legacy prefix helpers remain for focused regression tests. The full
``CookedMeshAsset`` implementation is defined in ``hlmesh_full_codec`` and is
re-exported below; it parses the native field/array tree and represents only
Phase 3-approved byte-array/bulk interiors as bounded typed payload blocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import struct
from typing import Mapping, Tuple

# Preserve the original public import path while keeping the full native mesh
# parser lazy.  ``iostore_codec`` has no eager dependency on this module.
from iostore_codec import (
    CHUNK_META_SIZE,
    COMPRESSION_BLOCK_SIZE,
    CONTAINER_COMPRESSED,
    CONTAINER_ENCRYPTED,
    CONTAINER_INDEXED,
    CONTAINER_SIGNED,
    CompressionBlock,
    ChunkMeta,
    ChunkOffsetLength,
    IoStoreChunk,
    IoStoreCompressionError,
    IoStoreContainer,
    IoStoreError,
    IoStoreHeader,
    IoStoreMeshExport,
    IoStoreMeshMigrationError,
    OodleCodec,
    load_oodle,
    read_iostore,
    write_iostore,
)


class BuildLayout(str, Enum):
    OLD = "hl_old"
    NEW = "hl_new"


class WireFormatError(ValueError):
    """Raised when an archive prefix is truncated or contains an invalid bool."""


# AsyncLoading2.h defines FPackageObjectIndex as a 62-bit id plus a two-bit
# type tag.  Keep these constants local to the codec so object-index decoding
# cannot accidentally inherit Python's signed-integer or enum behaviour.
_PACKAGE_OBJECT_INDEX_MASK = (1 << 62) - 1
_PACKAGE_OBJECT_INDEX_TYPE_SHIFT = 62
_PACKAGE_OBJECT_INDEX_INVALID = (1 << 64) - 1
_MAPPED_NAME_INDEX_MASK = (1 << 30) - 1
_MAPPED_NAME_INVALID = (1 << 32) - 1


@dataclass(frozen=True)
class ZenPackageObjectIndex:
    """Decoded UE ``FPackageObjectIndex`` identity.

    ``value`` is an export ordinal for ``kind == "export"`` and the hashed
    global-import id for script/package imports.  A Zen package's ImportMap
    contains those global ids, not their source text; callers that need a
    textual imported class name must provide that external mapping.
    """

    raw: int
    kind: str
    value: int | None

    @classmethod
    def decode(cls, raw: int) -> "ZenPackageObjectIndex":
        if not isinstance(raw, int) or isinstance(raw, bool) or not 0 <= raw <= 0xFFFFFFFFFFFFFFFF:
            raise WireFormatError(f"FPackageObjectIndex is not a uint64: {raw!r}")
        if raw == _PACKAGE_OBJECT_INDEX_INVALID:
            return cls(raw, "null", None)
        type_code = raw >> _PACKAGE_OBJECT_INDEX_TYPE_SHIFT
        value = raw & _PACKAGE_OBJECT_INDEX_MASK
        if type_code == 0:
            kind = "export"
        elif type_code == 1:
            kind = "script_import"
        elif type_code == 2:
            kind = "package_import"
        else:
            raise WireFormatError(
                f"invalid FPackageObjectIndex type tag {type_code} for 0x{raw:016X}"
            )
        return cls(raw, kind, value)

    @property
    def is_null(self) -> bool:
        return self.kind == "null"

    @property
    def is_export(self) -> bool:
        return self.kind == "export"

    @property
    def is_import(self) -> bool:
        return self.kind in {"script_import", "package_import"}


@dataclass(frozen=True)
class ZenMappedName:
    """Decoded UE ``FMappedName`` pair from a summary or export entry."""

    raw_index: int
    number: int

    @property
    def is_valid(self) -> bool:
        return self.raw_index != _MAPPED_NAME_INVALID and self.number != _MAPPED_NAME_INVALID

    @property
    def map_type(self) -> int:
        return self.raw_index >> 30

    @property
    def index(self) -> int:
        return self.raw_index & _MAPPED_NAME_INDEX_MASK


def _validate_package_mapped_name(
    raw_index: int,
    number: int,
    *,
    name_count: int,
    label: str,
) -> ZenMappedName:
    """Validate one serialized ``FMappedName`` from a package map.

    AsyncLoading2 constructs package names with ``FMappedName::EType::Package``
    (type zero), then resolves the low 30-bit index and 32-bit number through
    the package NameMap.  Do this at package parse time so malformed map
    entries cannot survive until a later identity lookup.
    """
    if (
        not isinstance(raw_index, int)
        or isinstance(raw_index, bool)
        or not 0 <= raw_index <= 0xFFFFFFFF
        or not isinstance(number, int)
        or isinstance(number, bool)
        or not 0 <= number <= 0xFFFFFFFF
    ):
        raise WireFormatError(
            f"{label} FMappedName fields must be uint32 values: "
            f"index={raw_index!r}, number={number!r}"
        )
    mapped = ZenMappedName(raw_index, number)
    if not mapped.is_valid:
        raise WireFormatError(
            f"{label} contains an invalid FMappedName "
            f"(index=0x{raw_index:08X}, number=0x{number:08X})"
        )
    if mapped.map_type != 0:
        raise WireFormatError(
            f"{label} FMappedName type {mapped.map_type} is not Package type"
        )
    if mapped.index >= name_count:
        raise WireFormatError(
            f"{label} FMappedName index {mapped.index} is out of range "
            f"(count {name_count})"
        )
    return mapped


@dataclass(frozen=True)
class ZenExportIdentity:
    """Resolved identity facts for one export, including unresolved imports."""

    export_index: int
    object_name: str
    class_index: ZenPackageObjectIndex
    class_import_indices: tuple[int, ...]
    class_name: str | None


@dataclass(frozen=True)
class ZenPackageSummary:
    """UE4 Zen ``FPackageSummary`` from AsyncLoading2.h."""

    name_index: int
    name_number: int
    source_name_index: int
    source_name_number: int
    package_flags: int
    cooked_header_size: int
    name_map_names_offset: int
    name_map_names_size: int
    name_map_hashes_offset: int
    name_map_hashes_size: int
    import_map_offset: int
    export_map_offset: int
    export_bundles_offset: int
    graph_data_offset: int
    graph_data_size: int
    pad: int

    @property
    def header_size(self) -> int:
        return self.graph_data_offset + self.graph_data_size


@dataclass(frozen=True)
class ZenExportMapEntry:
    """The 72-byte UE4 Zen ``FExportMapEntry`` serialized in AsyncLoading2.cpp."""

    cooked_serial_offset: int
    cooked_serial_size: int
    object_name_index: int
    object_name_number: int
    outer_index: int
    class_index: int
    super_index: int
    template_index: int
    global_import_index: int
    object_flags: int
    filter_flags: int
    pad: bytes


@dataclass(frozen=True)
class ZenExportBundleHeader:
    """The 8-byte UE ``FExportBundleHeader`` from AsyncLoading2.h."""

    first_entry_index: int
    entry_count: int


@dataclass(frozen=True)
class ZenExportBundleEntry:
    """The 8-byte UE ``FExportBundleEntry`` from AsyncLoading2.h."""

    local_export_index: int
    command_type: int


@dataclass(frozen=True)
class LegacyPackageSummaryPrefix:
    """Verified leading fields of stock FPackageFileSummary for uncooked files."""

    tag: int
    legacy_file_version: int
    legacy_ue3_version: int
    file_version_ue4: int
    file_version_licensee_ue4: int
    custom_version_count: int


def parse_legacy_package_summary_prefix(data: bytes | bytearray | memoryview) -> LegacyPackageSummaryPrefix:
    """Read the stock FPackageFileSummary magic/version/count prefix only."""
    view = memoryview(data)
    if len(view) < 24:
        raise WireFormatError("truncated FPackageFileSummary prefix")
    tag, legacy, legacy_ue3, ue4, licensee, custom_count = struct.unpack_from("<6i", view, 0)
    if (tag & 0xFFFFFFFF) not in (0x9E2A83C1, 0xC1832A9E):
        raise WireFormatError(f"not a stock Unreal package tag: 0x{tag & 0xFFFFFFFF:08X}")
    if custom_count < 0 or custom_count > 100000:
        raise WireFormatError(f"invalid custom version count prefix: {custom_count}")
    return LegacyPackageSummaryPrefix(tag & 0xFFFFFFFF, legacy, legacy_ue3, ue4, licensee, custom_count)


@dataclass(frozen=True)
class ZenPackage:
    """Parsed package summary/maps with export payloads preserved losslessly.

    The Zen summary has no stock ``PACKAGE_FILE_TAG`` prefix. This parser uses
    the fixed, source-defined FPackageSummary layout and validates every range.
    NameMap name and hash buffers are preserved as their source-defined spans;
    package FMappedName and FPackageObjectIndex identity is resolved by the
    helpers below, while native UObject/property payloads remain separate.
    """

    raw: bytes
    summary: ZenPackageSummary
    name_map_names: bytes
    name_map_hashes: bytes
    name_map: tuple[str, ...]
    import_map: tuple[int, ...]
    export_map: tuple[ZenExportMapEntry, ...]
    export_bundle_headers: tuple[ZenExportBundleHeader, ...]
    export_bundle_entries: tuple[ZenExportBundleEntry, ...]
    export_bundles_raw: bytes

    @classmethod
    def parse(cls, data: bytes | bytearray | memoryview) -> "ZenPackage":
        raw = memoryview(data).tobytes()
        if len(raw) < 64:
            raise WireFormatError("truncated Zen FPackageSummary")
        # FPackageSummary has six uint32 fields followed by ten int32 offset/
        # size fields in AsyncLoading2.h.  Keeping the signed fields signed
        # makes negative offsets fail closed instead of becoming huge ranges.
        values = struct.unpack_from("<6I10i", raw, 0)
        summary = ZenPackageSummary(*values)
        export_map_size = summary.export_bundles_offset - summary.export_map_offset
        import_map_size = summary.export_map_offset - summary.import_map_offset
        bundle_size = summary.graph_data_offset - summary.export_bundles_offset
        spans = (
            (0, 64, "FPackageSummary"),
            (summary.name_map_names_offset, summary.name_map_names_size, "NameMap names"),
            (summary.name_map_hashes_offset, summary.name_map_hashes_size, "NameMap hashes"),
            (summary.import_map_offset, import_map_size, "ImportMap"),
            (summary.export_map_offset, export_map_size, "ExportMap"),
            (summary.export_bundles_offset, bundle_size, "export bundle data"),
            (summary.graph_data_offset, summary.graph_data_size, "GraphData"),
        )
        checked_spans: list[tuple[int, int, str]] = []
        for start, size, label in spans:
            minimum_start = 0 if label == "FPackageSummary" else 64
            if start < minimum_start or size < 0 or start + size > len(raw):
                raise WireFormatError(f"invalid {label} range ({start}, {size})")
            checked_spans.append((start, start + size, label))
        for index, (left_start, left_end, left_label) in enumerate(checked_spans):
            for right_start, right_end, right_label in checked_spans[index + 1:]:
                if max(left_start, right_start) < min(left_end, right_end):
                    raise WireFormatError(
                        f"{left_label} overlaps {right_label} ({left_start}, {left_end})"
                    )
        if summary.header_size > len(raw):
            raise WireFormatError("Zen header extends beyond package bytes")
        if import_map_size % 8:
            raise WireFormatError("ImportMap byte size is not a multiple of FPackageObjectIndex (8)")
        if export_map_size % 72:
            raise WireFormatError("ExportMap byte size is not a multiple of FExportMapEntry (72)")
        hash_size = summary.name_map_hashes_size
        if hash_size < 8 or hash_size % 8:
            raise WireFormatError("NameMap hash buffer lacks aligned version/hash entries")
        name_map = _decode_zen_name_map(
            raw[summary.name_map_names_offset:summary.name_map_names_offset + summary.name_map_names_size]
        )
        expected_name_count = hash_size // 8 - 1  # first uint64 is FNameHash algorithm version
        if len(name_map) != expected_name_count:
            raise WireFormatError(
                f"NameMap has {len(name_map)} encoded names but {expected_name_count} hash entries"
            )

        _validate_package_mapped_name(
            summary.name_index,
            summary.name_number,
            name_count=len(name_map),
            label="FPackageSummary.Name",
        )
        _validate_package_mapped_name(
            summary.source_name_index,
            summary.source_name_number,
            name_count=len(name_map),
            label="FPackageSummary.SourceName",
        )

        imports = tuple(
            struct.unpack_from("<Q", raw, offset)[0]
            for offset in range(summary.import_map_offset, summary.export_map_offset, 8)
        )
        for import_index, raw_index in enumerate(imports):
            # ImportMap entries are identities rather than local references;
            # decode every tag eagerly even when no later class lookup uses it.
            ZenPackageObjectIndex.decode(raw_index)
        exports: list[ZenExportMapEntry] = []
        for offset in range(summary.export_map_offset, summary.export_bundles_offset, 72):
            fields = struct.unpack_from("<QQIIQQQQQI B", raw, offset)
            # The format string above covers the 69-byte data prefix; the final
            # three bytes are explicit struct padding in FExportMapEntry.
            exports.append(
                ZenExportMapEntry(
                    cooked_serial_offset=fields[0],
                    cooked_serial_size=fields[1],
                    object_name_index=fields[2],
                    object_name_number=fields[3],
                    outer_index=fields[4],
                    class_index=fields[5],
                    super_index=fields[6],
                    template_index=fields[7],
                    global_import_index=fields[8],
                    object_flags=fields[9],
                    filter_flags=fields[10],
                    pad=raw[offset + 69:offset + 72],
                )
            )
        export_count = len(exports)
        for export_index, entry in enumerate(exports):
            _validate_package_mapped_name(
                entry.object_name_index,
                entry.object_name_number,
                name_count=len(name_map),
                label=f"ExportMap[{export_index}].ObjectName",
            )
            for field_name, raw_index in (
                ("OuterIndex", entry.outer_index),
                ("ClassIndex", entry.class_index),
                ("SuperIndex", entry.super_index),
                ("TemplateIndex", entry.template_index),
                ("GlobalImportIndex", entry.global_import_index),
            ):
                decoded = ZenPackageObjectIndex.decode(raw_index)
                if decoded.is_export:
                    assert decoded.value is not None
                    if decoded.value >= export_count:
                        raise WireFormatError(
                            f"ExportMap[{export_index}].{field_name} export index "
                            f"{decoded.value} is out of range ({export_count})"
                        )
        if bundle_size % 8:
            raise WireFormatError("export bundle data is not aligned to 8-byte records")
        # AsyncLoading2.cpp allocates the complete entry table as
        # ``ExportCount * FExportBundleEntry::ExportCommandType_Count``.  The
        # package-store metadata supplies ExportBundleCount, but that count is
        # not serialized in FPackageSummary; the serialized region therefore
        # has to be split using the source-defined complete entry-table size,
        # then the prefix is parsed as one or more headers.  Do not assume the
        # prefix contains one header: real packages and synthetic coverage may
        # contain several contiguous header spans.
        entry_count = export_count * 2
        entry_bytes = entry_count * 8
        if bundle_size < entry_bytes:
            raise WireFormatError(
                f"export bundle data is too small for {entry_count} FExportBundleEntry records"
            )
        header_bytes = bundle_size - entry_bytes
        if header_bytes % 8:
            raise WireFormatError(
                "export bundle data cannot be split into 8-byte headers and entries"
            )
        bundle_count = header_bytes // 8
        if export_count and bundle_count == 0:
            raise WireFormatError("non-empty ExportMap has no FExportBundleHeader records")
        bundle_raw = raw[summary.export_bundles_offset:summary.graph_data_offset]
        headers = tuple(
            ZenExportBundleHeader(*struct.unpack_from("<II", bundle_raw, offset))
            for offset in range(0, header_bytes, 8)
        )
        entries = tuple(
            ZenExportBundleEntry(*struct.unpack_from("<II", bundle_raw, header_bytes + offset))
            for offset in range(0, entry_bytes, 8)
        )
        covered = [False] * entry_count
        for bundle_index, header in enumerate(headers):
            first = header.first_entry_index
            end = first + header.entry_count
            if end < first or end > entry_count:
                raise WireFormatError(
                    f"export bundle {bundle_index} span [{first}, {end}) exceeds "
                    f"{entry_count} bundle entries"
                )
            for entry_index in range(first, end):
                if covered[entry_index]:
                    raise WireFormatError(
                        f"export bundle {bundle_index} overlaps entry {entry_index}"
                    )
                covered[entry_index] = True
        if not all(covered):
            missing = tuple(index for index, present in enumerate(covered) if not present)
            raise WireFormatError(f"export bundle headers leave entries uncovered: {missing}")
        expected_first_entry = 0
        for bundle_index, header in enumerate(headers):
            if header.first_entry_index != expected_first_entry:
                raise WireFormatError(
                    f"export bundle headers are not monotonically ordered at bundle "
                    f"{bundle_index}: expected FirstEntryIndex {expected_first_entry}, "
                    f"got {header.first_entry_index}"
                )
            expected_first_entry += header.entry_count
        if expected_first_entry != entry_count:
            raise WireFormatError(
                f"export bundle headers end at entry {expected_first_entry}, "
                f"expected {entry_count}"
            )
        command_positions: list[list[int]] = [[] for _ in range(export_count)]
        serialize_order: list[int] = []
        for entry_index, entry in enumerate(entries):
            if entry.local_export_index >= export_count:
                raise WireFormatError(
                    f"export bundle entry {entry_index} local export index "
                    f"{entry.local_export_index} is out of range ({export_count})"
                )
            if entry.command_type >= 2:
                raise WireFormatError(
                    f"export bundle entry {entry_index} has invalid command type {entry.command_type}"
                )
            command_positions[entry.local_export_index].append(entry.command_type)
            if entry.command_type == 1:
                serialize_order.append(entry.local_export_index)
        for export_index, commands in enumerate(command_positions):
            if commands.count(0) != 1 or commands.count(1) != 1:
                raise WireFormatError(
                    f"export {export_index} must have exactly one Create and one "
                    f"Serialize command, got {commands}"
                )
            if commands.index(0) > commands.index(1):
                raise WireFormatError(
                    f"export {export_index} Serialize command precedes Create command"
                )
        package = cls(
            raw=raw,
            summary=summary,
            name_map_names=raw[summary.name_map_names_offset:summary.name_map_names_offset + summary.name_map_names_size],
            name_map_hashes=raw[summary.name_map_hashes_offset:summary.name_map_hashes_offset + summary.name_map_hashes_size],
            name_map=name_map,
            import_map=imports,
            export_map=tuple(exports),
            export_bundle_headers=headers,
            export_bundle_entries=entries,
            export_bundles_raw=bundle_raw,
        )
        # Payload ranges are part of the package's export map contract.  Check
        # them while parsing so malformed or overlapping exports cannot lurk
        # until a later accessor is called.
        package._validate_export_payload_layout(tuple(serialize_order))
        return package

    @staticmethod
    def _checked_export_index(export_index: int, export_count: int) -> int:
        if not isinstance(export_index, int) or isinstance(export_index, bool):
            raise WireFormatError(f"export index must be an integer, got {export_index!r}")
        if export_index < 0 or export_index >= export_count:
            raise WireFormatError(f"export index {export_index} is out of range")
        return export_index

    @staticmethod
    def decode_object_index(raw: int) -> ZenPackageObjectIndex:
        """Decode a raw ``FPackageObjectIndex`` using AsyncLoading2.h rules."""
        return ZenPackageObjectIndex.decode(raw)

    def resolve_import_index(self, import_index: int) -> ZenPackageObjectIndex:
        """Resolve a local ImportMap slot to its global object identity."""
        if not isinstance(import_index, int) or isinstance(import_index, bool):
            raise WireFormatError(f"ImportMap index must be an integer, got {import_index!r}")
        if import_index < 0 or import_index >= len(self.import_map):
            raise WireFormatError(
                f"ImportMap index {import_index} is out of range (count {len(self.import_map)})"
            )
        return self.decode_object_index(self.import_map[import_index])

    def import_indices_for(self, object_index: int | ZenPackageObjectIndex) -> tuple[int, ...]:
        """Return local ImportMap slots carrying the supplied global identity."""
        raw = object_index.raw if isinstance(object_index, ZenPackageObjectIndex) else object_index
        if not isinstance(raw, int) or isinstance(raw, bool) or not 0 <= raw <= 0xFFFFFFFFFFFFFFFF:
            raise WireFormatError(f"global object index is not a uint64: {raw!r}")
        return tuple(i for i, candidate in enumerate(self.import_map) if candidate == raw)

    def exports_for_global_import(self, object_index: int | ZenPackageObjectIndex) -> tuple[int, ...]:
        """Find public exports carrying a matching ``GlobalImportIndex``."""
        raw = object_index.raw if isinstance(object_index, ZenPackageObjectIndex) else object_index
        if not isinstance(raw, int) or isinstance(raw, bool) or not 0 <= raw <= 0xFFFFFFFFFFFFFFFF:
            raise WireFormatError(f"global object index is not a uint64: {raw!r}")
        return tuple(
            index for index, entry in enumerate(self.export_map) if entry.global_import_index == raw
        )

    def resolve_name(self, name_index: int, number: int = 0) -> str:
        """Resolve a package ``FMappedName`` to its deterministic display name."""
        if (
            not isinstance(name_index, int)
            or isinstance(name_index, bool)
            or not 0 <= name_index <= 0xFFFFFFFF
            or not isinstance(number, int)
            or isinstance(number, bool)
            or not 0 <= number <= 0xFFFFFFFF
        ):
            raise WireFormatError(
                f"FMappedName fields must be uint32 values: index={name_index!r}, number={number!r}"
            )
        mapped = ZenMappedName(name_index, number)
        if not mapped.is_valid:
            raise WireFormatError(
                f"invalid FMappedName (index=0x{name_index:08X}, number=0x{number:08X})"
            )
        if mapped.map_type != 0:
            raise WireFormatError(
                f"FMappedName type {mapped.map_type} is not a package NameMap identity"
            )
        if mapped.index >= len(self.name_map):
            raise WireFormatError(
                f"NameMap index {mapped.index} is out of range (count {len(self.name_map)})"
            )
        base = self.name_map[mapped.index]
        # FName's serialized Number is zero for the unsuffixed name; numbered
        # names are displayed by Unreal with the preceding instance number.
        return base if number == 0 else f"{base}_{number - 1}"

    def resolve_mapped_name(self, mapped_name: ZenMappedName | tuple[int, int]) -> str:
        """Resolve an ``FMappedName`` object or ``(Index, Number)`` pair."""
        if isinstance(mapped_name, ZenMappedName):
            return self.resolve_name(mapped_name.raw_index, mapped_name.number)
        if not isinstance(mapped_name, tuple) or len(mapped_name) != 2:
            raise TypeError("mapped_name must be ZenMappedName or (index, number)")
        return self.resolve_name(mapped_name[0], mapped_name[1])

    def resolve_export_object_name(self, export_index: int) -> str:
        """Resolve one export's ``ObjectName`` through the package NameMap."""
        index = self._checked_export_index(export_index, len(self.export_map))
        entry = self.export_map[index]
        return self.resolve_name(entry.object_name_index, entry.object_name_number)

    def resolve_export_class_index(self, export_index: int) -> ZenPackageObjectIndex:
        """Decode one export's ``ClassIndex`` and validate its export target."""
        index = self._checked_export_index(export_index, len(self.export_map))
        class_index = self.decode_object_index(self.export_map[index].class_index)
        if class_index.is_export:
            assert class_index.value is not None
            self._checked_export_index(class_index.value, len(self.export_map))
        return class_index

    @staticmethod
    def _import_name(import_names: Mapping[object, str] | None,
                     *, raw: int, value: int, slots: tuple[int, ...]) -> str | None:
        # Accept the useful caller representations: local slot, raw uint64,
        # decoded low-62-bit id, or the hashable decoded identity object.
        candidates: list[object] = [*slots, raw, value]
        try:
            candidates.append(ZenPackageObjectIndex.decode(raw))
        except WireFormatError:
            pass
        resolved: list[tuple[object, str]] = []
        if import_names is not None:
            for candidate in candidates:
                if candidate in import_names:
                    name = import_names[candidate]
                    if not isinstance(name, str) or not name:
                        raise WireFormatError(f"import name for {candidate!r} is not a non-empty string")
                    resolved.append((candidate, name))
            if resolved:
                names = {name for _, name in resolved}
                if len(names) != 1:
                    raise WireFormatError(
                        f"ambiguous imported class identity for 0x{raw:016X}: "
                        f"{tuple(resolved)!r}"
                    )
                return resolved[0][1]

        # UE's Zen ImportMap stores the tagged ScriptImport identity, not a
        # local NameMap entry.  Keep the finite, evidence-backed registry as
        # the native fallback so callers do not need to reconstruct that
        # global store.  Unknown identities remain unresolved and therefore
        # fail closed in find_skeletal_mesh_exports().
        try:
            from zen_script_imports import lookup_script_class
            return lookup_script_class(raw)
        except (ImportError, ValueError):
            # ImportError keeps this module usable in the legacy focused
            # tests; ValueError covers the registry's unknown-identity error.
            return None

    def resolve_export_class_name(
        self,
        export_index: int,
        *,
        import_names: Mapping[object, str] | None = None,
    ) -> str | None:
        """Resolve an export class name through export or imported identity.

        Same-package class exports resolve directly through NameMap.  External
        script/package imports are only hashes in a Zen ImportMap, so a caller
        must provide ``import_names`` when it needs their text (keys may be a
        local import slot, raw uint64 identity, low-62-bit id, or decoded index).
        """
        class_index = self.resolve_export_class_index(export_index)
        if class_index.is_null:
            return None
        if class_index.is_export:
            assert class_index.value is not None
            return self.resolve_export_object_name(class_index.value)
        assert class_index.value is not None
        local_exports = self.exports_for_global_import(class_index)
        if len(local_exports) == 1:
            return self.resolve_export_object_name(local_exports[0])
        if len(local_exports) > 1:
            raise WireFormatError(
                f"class import 0x{class_index.raw:016X} matches multiple exports: {local_exports}"
            )
        return self._import_name(
            import_names,
            raw=class_index.raw,
            value=class_index.value,
            slots=self.import_indices_for(class_index),
        )

    def resolve_export_identity(
        self,
        export_index: int,
        *,
        import_names: Mapping[object, str] | None = None,
    ) -> ZenExportIdentity:
        """Return object/class identity facts for one bounded export."""
        index = self._checked_export_index(export_index, len(self.export_map))
        class_index = self.resolve_export_class_index(index)
        return ZenExportIdentity(
            export_index=index,
            object_name=self.resolve_export_object_name(index),
            class_index=class_index,
            class_import_indices=self.import_indices_for(class_index) if class_index.is_import else (),
            class_name=self.resolve_export_class_name(index, import_names=import_names),
        )

    def find_skeletal_mesh_exports(
        self,
        *,
        import_names: Mapping[object, str] | None = None,
    ) -> tuple[int, ...]:
        """Locate exports whose resolved class identity is ``USkeletalMesh``."""
        matches: list[int] = []
        for index in range(len(self.export_map)):
            class_index = self.resolve_export_class_index(index)
            class_name = self.resolve_export_class_name(index, import_names=import_names)
            if class_index.is_import and class_name is None:
                slots = self.import_indices_for(class_index)
                raise WireFormatError(
                    f"unresolved imported class identity for export {index}: "
                    f"0x{class_index.raw:016X} (ImportMap slots {slots}); "
                    "supply import_names keyed by local slot, raw identity, "
                    "low-62-bit identity, or ZenPackageObjectIndex"
                )
            # ScriptImport paths use the native UE class path terminal
            # ``SkeletalMesh``; export/override tables commonly spell the
            # UObject type as ``USkeletalMesh``.  Treat only this explicit
            # registry-backed alias as equivalent, never arbitrary guesses.
            if class_name in ("USkeletalMesh", "SkeletalMesh"):
                matches.append(index)
        return tuple(matches)

    # More explicit alias for callers that prefer the asset type in the name.
    skeletal_mesh_export_indices = find_skeletal_mesh_exports
    find_uskeletal_mesh_exports = find_skeletal_mesh_exports

    def _serialize_export_order(self) -> tuple[int, ...]:
        """Return exports in the order AsyncLoading2 advances its data cursor.

        ``CurrentExportDataPtr`` is advanced after every Serialize command and
        is not reset when the loader moves to the next export bundle.  This is
        the physical order of payload bytes in ExportBundleData; it is not
        necessarily the order of ``CookedSerialOffset`` values in ExportMap.
        """
        return tuple(
            entry.local_export_index
            for entry in self.export_bundle_entries
            if entry.command_type == 1
        )

    def _physical_payload_ranges(self, serialize_order: tuple[int, ...] | None = None) -> tuple[tuple[int, int], ...]:
        """Return physical ExportBundleData ranges in native cursor order."""
        order = self._serialize_export_order() if serialize_order is None else serialize_order
        if len(order) != len(self.export_map) or len(set(order)) != len(order):
            raise WireFormatError(
                "Serialize command order does not contain each export exactly once"
            )
        ranges: list[tuple[int, int] | None] = [None] * len(self.export_map)
        cursor = self.summary.header_size
        for export_index in order:
            size = self.export_map[export_index].cooked_serial_size
            end = cursor + size
            if end < cursor or end > len(self.raw):
                raise WireFormatError(
                    f"export {export_index} physical payload range is outside the "
                    f"package ({cursor}, {end})"
                )
            ranges[export_index] = (cursor, end)
            cursor = end
        return tuple(range_value for range_value in ranges if range_value is not None)

    def export_payload_ranges(self, *, reject_overlaps: bool = True) -> tuple[tuple[int, int], ...]:
        """Resolve physical payload ranges using native Serialize order.

        ``CookedSerialOffset`` is a logical archive position used by
        ``FExportArchive``.  It does not identify the byte position inside the
        ExportBundleData read buffer when a bundle serializes exports in a
        different order.  Physical ranges are consequently derived from the
        one continuous native cursor, preserving the public export-index order
        in the returned tuple.
        """
        ranges = self._physical_payload_ranges()
        if reject_overlaps:
            ordered = sorted((start, end, index) for index, (start, end) in enumerate(ranges))
            for (left_start, left_end, left_index), (right_start, right_end, right_index) in zip(ordered, ordered[1:]):
                if max(left_start, right_start) < min(left_end, right_end):
                    raise WireFormatError(f"exports {left_index} and {right_index} overlap")
        return ranges

    def _validate_export_payload_layout(self, serialize_order: tuple[int, ...] | None = None) -> None:
        """Validate payload order against AsyncLoading2's sequential data cursor."""
        ranges = self.export_payload_ranges(reject_overlaps=True)
        order = self._serialize_export_order() if serialize_order is None else serialize_order
        if len(order) != len(self.export_map) or len(set(order)) != len(order):
            raise WireFormatError(
                "Serialize command order does not contain each export exactly once"
            )

        # The physical cursor is continuous across all bundle headers.  The
        # logical CookedSerialOffset domain is validated independently below;
        # comparing logical offsets in Serialize order rejects valid packages
        # such as darkarts02, whose first Serialize command is export 1.
        cursor = self.summary.header_size
        for position, export_index in enumerate(order):
            start, end = ranges[export_index]
            if start != cursor:
                relation = "precedes" if start < cursor else "leaves a gap before"
                raise WireFormatError(
                    f"export {export_index} payload {relation} sequential "
                    f"CurrentExportDataPtr at Serialize position {position}: "
                    f"expected {cursor}, got {start}"
                )
            if start == end:
                for other_index, (other_start, other_end) in enumerate(ranges):
                    if other_index != export_index and other_start < start < other_end:
                        raise WireFormatError(
                            f"zero-length export {export_index} lies inside export "
                            f"{other_index} payload"
                        )
            cursor = end

        # CookedSerialOffset is the logical archive coordinate passed to
        # FExportArchive::ExportBufferBegin.  Native loading permits this
        # logical order to differ from Serialize order, but the logical ranges
        # themselves must be a contiguous, non-overlapping stream beginning at
        # CookedHeaderSize.  Sorting by the logical offset models that native
        # coordinate without coupling it to the physical cursor order.
        logical_cursor = self.summary.cooked_header_size
        logical_ranges = sorted(
            (
                entry.cooked_serial_offset,
                entry.cooked_serial_offset + entry.cooked_serial_size,
                export_index,
            )
            for export_index, entry in enumerate(self.export_map)
        )
        for logical_start, logical_end, export_index in logical_ranges:
            if logical_start != logical_cursor:
                raise WireFormatError(
                    f"export {export_index} logical CookedSerialOffset is not "
                    f"contiguous: expected {logical_cursor}, got {logical_start}"
                )
            logical_cursor = logical_end

    def _export_payload_range(self, export_index: int) -> tuple[int, int]:
        index = self._checked_export_index(export_index, len(self.export_map))
        return self._physical_payload_ranges()[index]

    def export_payload_range(self, export_index: int) -> tuple[int, int]:
        """Resolve one export's bounded payload without assuming export 0/EOF."""
        return self._export_payload_range(export_index)

    def export_payload(self, export_index: int) -> bytes:
        start, end = self.export_payload_range(export_index)
        return self.raw[start:end]

    def replace_export_payload(self, export_index: int, payload: bytes) -> bytes:
        """Replace one export and dynamically shift downstream cooked offsets."""
        if not isinstance(payload, bytes):
            raise TypeError("payload must be bytes")
        index = self._checked_export_index(export_index, len(self.export_map))
        ranges = self.export_payload_ranges()
        start, end = ranges[index]
        entry_offset = self.summary.export_map_offset + index * 72
        updated = bytearray(self.raw[:start] + payload + self.raw[end:])
        struct.pack_into("<Q", updated, entry_offset + 8, len(payload))
        delta = len(payload) - (end - start)
        if delta:
            serialize_order = self._serialize_export_order()
            try:
                target_position = serialize_order.index(index)
            except ValueError as exc:  # pragma: no cover - parse enforces this
                raise WireFormatError(
                    f"export {index} has no Serialize command for relocation"
                ) from exc
            for position in range(target_position + 1, len(serialize_order)):
                other_index = serialize_order[position]
                entry = self.export_map[other_index]
                # Physical bytes move by Serialize order, including across
                # bundle transitions.  CookedSerialOffset is updated in its
                # separate logical order below.
                other_start, _ = ranges[other_index]
                moved_physical_start = other_start + delta
                if not self.summary.header_size <= moved_physical_start <= len(updated):
                    raise WireFormatError(
                        f"export {other_index} relocation produced an invalid physical range"
                    )
            logical_order = tuple(
                export_index
                for _, _, export_index in sorted(
                    (
                        entry.cooked_serial_offset,
                        entry.cooked_serial_offset + entry.cooked_serial_size,
                        export_index,
                    )
                    for export_index, entry in enumerate(self.export_map)
                )
            )
            try:
                target_logical_position = logical_order.index(index)
            except ValueError as exc:  # pragma: no cover - parse enforces this
                raise WireFormatError(
                    f"export {index} has no logical CookedSerialOffset position"
                ) from exc
            for other_index in logical_order[target_logical_position + 1:]:
                entry = self.export_map[other_index]
                moved_offset = entry.cooked_serial_offset + delta
                if not self.summary.cooked_header_size <= moved_offset <= 0xFFFFFFFFFFFFFFFF:
                    raise WireFormatError(
                        f"export {other_index} relocation produced an invalid CookedSerialOffset"
                    )
                other_entry_offset = self.summary.export_map_offset + other_index * 72
                struct.pack_into("<Q", updated, other_entry_offset, moved_offset)
        return bytes(updated)


@dataclass(frozen=True)
class ZenCookedAsset:
    """Lossless cooked uasset/.ubulk container wrapper.

    This wrapper validates the Zen uasset framing and preserves .ubulk bytes
    opaquely. It is useful for exact no-op round trips; it does not claim to
    decode unversioned UObject properties, native mesh fields, or LOD buffers.
    """

    uasset_raw: bytes
    ubulk_raw: bytes | None
    package: ZenPackage

    @classmethod
    def parse(cls, uasset: bytes | bytearray | memoryview,
              ubulk: bytes | bytearray | memoryview | None = None) -> "ZenCookedAsset":
        uasset_bytes = memoryview(uasset).tobytes()
        ubulk_bytes = None if ubulk is None else memoryview(ubulk).tobytes()
        return cls(uasset_bytes, ubulk_bytes, ZenPackage.parse(uasset_bytes))

    def encode(self) -> tuple[bytes, bytes | None]:
        """Return the exact original files after validating the Zen header."""
        if self.package.raw != self.uasset_raw:
            raise WireFormatError("Zen package raw bytes no longer match asset backing bytes")
        return self.uasset_raw, self.ubulk_raw


def _decode_zen_name_map(data: bytes) -> tuple[str, ...]:
    """Decode the UE4 FSerializedNameHeader + bytes batch used by LoadNameBatch."""
    names: list[str] = []
    cursor = 0
    while cursor < len(data):
        if cursor + 2 > len(data):
            raise WireFormatError("truncated FSerializedNameHeader in NameMap")
        first, second = data[cursor], data[cursor + 1]
        is_utf16 = bool(first & 0x80)
        length = ((first & 0x7F) << 8) | second
        name_start = cursor + 2
        if is_utf16 and (name_start & 1):
            name_start += 1
        byte_width = 2 if is_utf16 else 1
        name_end = name_start + length * byte_width
        if name_end > len(data):
            raise WireFormatError("FSerializedNameHeader length exceeds NameMap names buffer")
        encoding = "utf-16-le" if is_utf16 else "latin-1"
        names.append(data[name_start:name_end].decode(encoding))
        cursor = name_end
    return tuple(names)


@dataclass(frozen=True)
class OpaqueTaggedPropertyBlock:
    """Package/UObject property bytes preserved without interpreting their tags.

    The package layer must determine the block length. This codec deliberately
    does not guess the tagged-property terminator or property value formats.
    """

    data: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise TypeError("tagged property block must be bytes")


def split_tagged_property_prefix(
    data: bytes | bytearray | memoryview, *, property_block_size: int
) -> tuple[OpaqueTaggedPropertyBlock, bytes]:
    """Split a caller-framed UObject property block from the native payload.

    ``property_block_size`` must come from the package/tag parser or another
    trusted outer framing layer; it is not inferred from the native serializer.
    """
    view = memoryview(data)
    if not isinstance(property_block_size, int) or isinstance(property_block_size, bool):
        raise TypeError("property_block_size must be an integer")
    if property_block_size < 0 or property_block_size > len(view):
        raise WireFormatError("tagged property block size is outside the supplied data")
    return (
        OpaqueTaggedPropertyBlock(view[:property_block_size].tobytes()),
        view[property_block_size:].tobytes(),
    )


def join_tagged_property_prefix(
    property_block: OpaqueTaggedPropertyBlock, native_payload: bytes | bytearray | memoryview
) -> bytes:
    """Reassemble the opaque property prefix and native bytes byte-for-byte."""
    if not isinstance(property_block, OpaqueTaggedPropertyBlock):
        raise TypeError("property_block must be OpaqueTaggedPropertyBlock")
    return property_block.data + memoryview(native_payload).tobytes()


@dataclass(frozen=True)
class RenderSectionPrefix:
    material_index: int
    base_index: int
    num_triangles: int
    recompute_tangent: bool
    mask_channel: int
    cast_shadow: bool
    base_vertex_index: int
    # FModel 2025 labels the new-build member bVisibleInRayTracing. The
    # byte-exact cooked fixture confirms this value occupies the new field.
    visible_in_ray_tracing: bool = True


@dataclass(frozen=True)
class MeshToMeshVertData:
    """One verified 64-byte ClothMappingData record."""

    position_bary_coords_and_dist: tuple[float, float, float, float]
    normal_bary_coords_and_dist: tuple[float, float, float, float]
    tangent_bary_coords_and_dist: tuple[float, float, float, float]
    source_mesh_vert_indices: tuple[int, int, int, int]
    weight: float = 0.0
    padding: int = 0


RELEASE_WEIGHT_MESH_TO_MESH_VERT_DATA = 33


def _validate_mesh_to_mesh_record(record: MeshToMeshVertData) -> None:
    if not isinstance(record, MeshToMeshVertData):
        raise TypeError("record must be MeshToMeshVertData")
    for name in (
        "position_bary_coords_and_dist",
        "normal_bary_coords_and_dist",
        "tangent_bary_coords_and_dist",
    ):
        vector = getattr(record, name)
        if len(vector) != 4:
            raise ValueError(f"{name} must contain exactly four float32 values")
    if len(record.source_mesh_vert_indices) != 4:
        raise ValueError("source_mesh_vert_indices must contain exactly four uint16 values")
    for i, value in enumerate(record.source_mesh_vert_indices):
        _check_uint(f"source_mesh_vert_indices[{i}]", value, 16)
    _check_uint("padding", record.padding, 32)


def decode_cloth_mapping_data(
    data: bytes | bytearray | memoryview, *, release_version: int, offset: int = 0
) -> tuple[list[MeshToMeshVertData], int]:
    """Decode the signed-count FMeshToMeshVertData array.

    Below release version 33, the first trailing uint32 is legacy padding and
    is discarded. At version 33 and later it is the float Weight member.
    """
    view = memoryview(data)
    raw, offset = _read_exact(view, offset, 4)
    (count,) = struct.unpack("<i", raw)
    if count < 0:
        raise WireFormatError(f"negative ClothMappingData count: {count}")
    if count > (len(view) - offset) // 64:
        raise WireFormatError("ClothMappingData count exceeds remaining 64-byte records")
    records: list[MeshToMeshVertData] = []
    for _ in range(count):
        raw, offset = _read_exact(view, offset, 56)
        values = struct.unpack("<12f4H", raw)
        raw, offset = _read_exact(view, offset, 8)
        first_u32, padding = struct.unpack("<II", raw)
        weight = (
            struct.unpack("<f", struct.pack("<I", first_u32))[0]
            if release_version >= RELEASE_WEIGHT_MESH_TO_MESH_VERT_DATA
            else 0.0
        )
        records.append(
            MeshToMeshVertData(
                position_bary_coords_and_dist=tuple(values[0:4]),
                normal_bary_coords_and_dist=tuple(values[4:8]),
                tangent_bary_coords_and_dist=tuple(values[8:12]),
                source_mesh_vert_indices=tuple(values[12:16]),
                weight=weight,
                padding=padding,
            )
        )
    return records, offset


def encode_cloth_mapping_data(
    records: list[MeshToMeshVertData] | tuple[MeshToMeshVertData, ...],
    *,
    release_version: int,
) -> bytes:
    """Encode ClothMappingData using its release-version field gate."""
    if len(records) > 0x7FFFFFFF:
        raise ValueError("ClothMappingData count exceeds signed int32")
    chunks = [struct.pack("<i", len(records))]
    for record in records:
        _validate_mesh_to_mesh_record(record)
        floats = (
            *record.position_bary_coords_and_dist,
            *record.normal_bary_coords_and_dist,
            *record.tangent_bary_coords_and_dist,
        )
        chunks.append(struct.pack("<12f4H", *floats, *record.source_mesh_vert_indices))
        if release_version >= RELEASE_WEIGHT_MESH_TO_MESH_VERT_DATA:
            chunks.append(struct.pack("<fI", record.weight, record.padding))
        else:
            chunks.append(struct.pack("<II", 0, record.padding))
    return b"".join(chunks)


def migrate_cloth_mapping_data(
    data: bytes,
    *,
    source_release_version: int,
    target_release_version: int,
) -> bytes:
    """Convert the verified ClothMappingData subarray between release gates."""
    records, end = decode_cloth_mapping_data(data, release_version=source_release_version)
    if end != len(data):
        raise WireFormatError(f"unexpected {len(data) - end} trailing bytes after ClothMappingData")
    return encode_cloth_mapping_data(records, release_version=target_release_version)


def _check_uint(name: str, value: int, bits: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    if not 0 <= value < (1 << bits):
        raise ValueError(f"{name} does not fit uint{bits}: {value}")


def _read_exact(data: memoryview, offset: int, size: int) -> Tuple[bytes, int]:
    end = offset + size
    if offset < 0 or end > len(data):
        raise WireFormatError(
            f"need {size} bytes at offset {offset}, only {max(0, len(data) - offset)} remain"
        )
    return data[offset:end].tobytes(), end


def _read_bool32(data: memoryview, offset: int, label: str) -> Tuple[bool, int]:
    raw, offset = _read_exact(data, offset, 4)
    (value,) = struct.unpack("<I", raw)
    if value not in (0, 1):
        raise WireFormatError(f"{label} is not a canonical 4-byte archive bool: {value}")
    return bool(value), offset


def decode_render_section_prefix(
    data: bytes | bytearray | memoryview,
    *,
    layout: BuildLayout,
    recompute_tangent_version: int,
    editor_object_version: int = 0,
    offset: int = 0,
) -> tuple[RenderSectionPrefix, int]:
    """Decode the fixed field prefix and return ``(record, next_offset)``.

    The mask channel is one byte when the stock recompute-tangent custom
    version is >= 2, otherwise it defaults to Green (enum value 1). The new
    build inserts a 4-byte archive bool after ``cast_shadow`` when its custom
    version is >= 0x29; below that gate the value defaults to true.
    """
    view = memoryview(data)
    raw, offset = _read_exact(view, offset, 2)
    (material_index,) = struct.unpack("<H", raw)
    raw, offset = _read_exact(view, offset, 4)
    (base_index,) = struct.unpack("<I", raw)
    raw, offset = _read_exact(view, offset, 4)
    (num_triangles,) = struct.unpack("<I", raw)
    recompute_tangent, offset = _read_bool32(view, offset, "bRecomputeTangent")

    if recompute_tangent_version >= 2:
        raw, offset = _read_exact(view, offset, 1)
        mask_channel = raw[0]
    else:
        mask_channel = 1  # ESkinVertexColorChannel::Green

    cast_shadow, offset = _read_bool32(view, offset, "bCastShadow")
    visible_in_ray_tracing = True
    if layout is BuildLayout.NEW and editor_object_version >= 0x29:
        visible_in_ray_tracing, offset = _read_bool32(view, offset, "bVisibleInRayTracing")

    raw, offset = _read_exact(view, offset, 4)
    (base_vertex_index,) = struct.unpack("<I", raw)
    return (
        RenderSectionPrefix(
            material_index=material_index,
            base_index=base_index,
            num_triangles=num_triangles,
            recompute_tangent=recompute_tangent,
            mask_channel=mask_channel,
            cast_shadow=cast_shadow,
            base_vertex_index=base_vertex_index,
            visible_in_ray_tracing=visible_in_ray_tracing,
        ),
        offset,
    )


def encode_render_section_prefix(
    section: RenderSectionPrefix,
    *,
    layout: BuildLayout,
    recompute_tangent_version: int,
    editor_object_version: int = 0,
) -> bytes:
    """Encode the verified fixed prefix for one executable layout."""
    _check_uint("material_index", section.material_index, 16)
    _check_uint("base_index", section.base_index, 32)
    _check_uint("num_triangles", section.num_triangles, 32)
    _check_uint("mask_channel", section.mask_channel, 8)
    _check_uint("base_vertex_index", section.base_vertex_index, 32)

    chunks = [
        struct.pack("<HII", section.material_index, section.base_index, section.num_triangles),
        struct.pack("<I", int(section.recompute_tangent)),
    ]
    if recompute_tangent_version >= 2:
        chunks.append(struct.pack("<B", section.mask_channel))
    chunks.append(struct.pack("<I", int(section.cast_shadow)))
    if layout is BuildLayout.NEW and editor_object_version >= 0x29:
        chunks.append(struct.pack("<I", int(section.visible_in_ray_tracing)))
    chunks.append(struct.pack("<I", section.base_vertex_index))
    return b"".join(chunks)


def migrate_render_section_prefix(
    data: bytes,
    *,
    source_layout: BuildLayout,
    target_layout: BuildLayout,
    recompute_tangent_version: int,
    source_editor_object_version: int = 0,
    target_editor_object_version: int = 0,
) -> bytes:
    """Read one source prefix and write it using the target layout.

    Returns only the converted prefix; any serialized section tail must be
    decoded and migrated by a higher-level implementation.
    """
    section, end = decode_render_section_prefix(
        data,
        layout=source_layout,
        recompute_tangent_version=recompute_tangent_version,
        editor_object_version=source_editor_object_version,
    )
    if end != len(data):
        raise WireFormatError(f"unexpected {len(data) - end} trailing bytes after prefix")
    return encode_render_section_prefix(
        section,
        layout=target_layout,
        recompute_tangent_version=recompute_tangent_version,
        editor_object_version=target_editor_object_version,
    )


def insert_fixture_section_bools(
    data: bytes | bytearray | memoryview,
    *,
    old_offsets: tuple[int, ...],
    serialized_size_offset: int,
    expected_serialized_size: int,
) -> bytes:
    """Insert the known 4-byte section bools in the supplied fixture layout.

    This is a narrow wire patcher, not a package parser. ``old_offsets`` are
    byte positions in the input at which the new bool is inserted. The caller
    must supply offsets established from an independently parsed/verified
    fixture. The 16-bit export size value is adjusted by the number of inserts.
    """
    source = bytearray(data)
    _validate_patch_offsets(old_offsets, len(source))
    _check_uint("expected_serialized_size", expected_serialized_size, 16)
    if serialized_size_offset < 0 or serialized_size_offset + 2 > len(source):
        raise WireFormatError("serialized size field is outside input")
    current_size = struct.unpack_from("<H", source, serialized_size_offset)[0]
    if current_size != expected_serialized_size:
        raise WireFormatError(
            f"unexpected serialized size {current_size}; expected {expected_serialized_size}"
        )
    target_size = current_size + 4 * len(old_offsets)
    _check_uint("target serialized size", target_size, 16)
    struct.pack_into("<H", source, serialized_size_offset, target_size)
    for offset in sorted(old_offsets, reverse=True):
        source[offset:offset] = b"\x01\x00\x00\x00"
    return bytes(source)


def remove_fixture_section_bools(
    data: bytes | bytearray | memoryview,
    *,
    new_offsets: tuple[int, ...],
    serialized_size_offset: int,
    expected_serialized_size: int,
) -> bytes:
    """Remove known inserted section bools and restore the 16-bit size.

    ``new_offsets`` are positions in the input containing the four-byte bools.
    Each value must be the canonical true value observed in the supplied
    cooked fixture. This operation is reversible with
    :func:`insert_fixture_section_bools` when paired offsets are correct.
    """
    source = bytearray(data)
    _validate_patch_offsets(new_offsets, len(source), width=4)
    _check_uint("expected_serialized_size", expected_serialized_size, 16)
    if serialized_size_offset < 0 or serialized_size_offset + 2 > len(source):
        raise WireFormatError("serialized size field is outside input")
    current_size = struct.unpack_from("<H", source, serialized_size_offset)[0]
    target_size = current_size - 4 * len(new_offsets)
    if target_size != expected_serialized_size:
        raise WireFormatError(
            f"removing bools yields size {target_size}; expected {expected_serialized_size}"
        )
    for offset in sorted(new_offsets, reverse=True):
        if source[offset:offset + 4] != b"\x01\x00\x00\x00":
            raise WireFormatError(f"expected canonical true bool at offset 0x{offset:x}")
        del source[offset:offset + 4]
    struct.pack_into("<H", source, serialized_size_offset, target_size)
    return bytes(source)


def _validate_patch_offsets(offsets: tuple[int, ...], data_size: int, *, width: int = 0) -> None:
    if not offsets or any(not isinstance(value, int) or isinstance(value, bool) for value in offsets):
        raise ValueError("offsets must be a non-empty tuple of integers")
    if tuple(sorted(set(offsets))) != offsets:
        raise ValueError("offsets must be unique and sorted in ascending order")
    if any(value < 0 or value + width > data_size for value in offsets):
        raise WireFormatError("patch offset is outside supplied data")


def insert_zen_export_bools(
    package_bytes: bytes,
    *,
    export_index: int,
    payload_offsets: tuple[int, ...],
) -> bytes:
    """Insert canonical four-byte true bools into an export and update Zen size.

    Offsets are relative to the dynamically located export payload. They must
    come from a verified native structure parser; this helper does not guess
    section boundaries.
    """
    package = ZenPackage.parse(package_bytes)
    payload = package.export_payload(export_index)
    _validate_patch_offsets(payload_offsets, len(payload))
    changed = bytearray(payload)
    for offset in sorted(payload_offsets, reverse=True):
        changed[offset:offset] = b"\x01\x00\x00\x00"
    return package.replace_export_payload(export_index, bytes(changed))


def remove_zen_export_bools(
    package_bytes: bytes,
    *,
    export_index: int,
    payload_offsets: tuple[int, ...],
) -> bytes:
    """Remove canonical four-byte true bools from an export and update Zen size."""
    package = ZenPackage.parse(package_bytes)
    payload = package.export_payload(export_index)
    _validate_patch_offsets(payload_offsets, len(payload), width=4)
    changed = bytearray(payload)
    for offset in sorted(payload_offsets, reverse=True):
        if changed[offset:offset + 4] != b"\x01\x00\x00\x00":
            raise WireFormatError(f"expected canonical true bool at payload offset 0x{offset:x}")
        del changed[offset:offset + 4]
    return package.replace_export_payload(export_index, bytes(changed))


# Full structured package/native mesh codec. Import lazily so the companion
# module can also be imported directly (it uses the package primitives above).
_FULL_CODEC_EXPORTS = frozenset({
    "Atom",
    "BuildProfile",
    "CookedMeshAsset",
    "Lod",
    "NativeMesh",
    "Section",
    "StreamArray",
    "TypedArray",
    "load_cooked_mesh_files",
})


def __getattr__(name: str):
    if name not in _FULL_CODEC_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    full_codec = import_module("hlmesh_full_codec")
    value = getattr(full_codec, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | _FULL_CODEC_EXPORTS)
