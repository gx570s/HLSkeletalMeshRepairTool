"""Structured cooked Zen USkeletalMesh codec for the verified fixture profile.

The package layer parses Zen summary/maps dynamically. The tagged UObject
property prefix is walked sequentially by FPropertyTag name/type/size and is
represented as a separately bounded ``PropertyPrefix``; reflected values are
retained in their size-bounded property payloads. The native mesh range is
parsed field-by-field, including every section and LOD framing value.
Vertex/index/skin streamed payload representation is owned by the bounded LOD
stream parser; no whole native export is retained as a tail blob.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import struct
import warnings
from typing import Any, Iterable

from hlmesh_codec import BuildLayout, ZenPackage, WireFormatError
from hlmesh_visibility import VisibilityError, validate_profile
from streamed_buffers import (
    Buffer, ClothBuffer, IndexBuffer, StreamedLOD, StreamFormatError, parse_skin_weight_profiles,
)
from streamed_buffers import _Cursor as _StreamCursor


@dataclass(frozen=True)
class BuildProfile:
    layout: BuildLayout
    editor_object_version: int
    recompute_tangent_version: int = 2
    release_weight_version: int = 33
    ue4_version: int = 0x136
    animation_object_version: int = 5
    # Current Hogwarts Legacy cooked Zen packages use the UE 4.27 tagged
    # property header features. These are package-format gates, separate from
    # the per-asset custom versions above.
    property_tag_struct_guid: bool = True
    property_tag_inner_array_type: bool = True
    property_tag_set_map_types: bool = True
    property_tag_property_guid: bool = True
    property_tag_bool_value_width: int = 1
    property_stream_has_guid_width: int = 4
    # FStripDataFlags(Ar, ..., VER_UE4_STATIC_SKELETAL_MESH_SERIALIZATION_FIX)
    # is derived from the bounded streamed records when omitted.  Explicit
    # values remain available for small synthetic/legacy callers.
    color_strip_flags_width: int | None = None
    # The paired cloth resource/fallback predicate is derived from retained
    # availability metadata or a bounded, exact candidate parse when omitted.
    cloth_payload_variant: str | None = None
    # The two audited UE specializations are selected by bounded stream
    # validation when omitted; explicit values remain supported.
    skin_weight_data_stride: int | None = None
    # Package FNames and native memory-writer FStrings can have identical lengths.
    # This setting applies to the stream, never to package availability metadata.
    stream_profile_name_mode: str = "package"
    skeletal_mesh_version: int = 12
    # Loading legacy bytes and forcing an old version on a modern saving
    # archive use different skin metadata paths in UE4.27.
    legacy_skin_save: bool = False

    def __post_init__(self) -> None:
        if self.stream_profile_name_mode not in ("package", "memory"):
            raise WireFormatError("stream_profile_name_mode must be 'package' or 'memory'")
        if not isinstance(self.legacy_skin_save, bool):
            raise TypeError("legacy_skin_save must be bool")

    @classmethod
    def for_layout(
        cls, layout: BuildLayout | str, *, color_strip_flags_width: int | None = None,
        cloth_payload_variant: str | None = None,
        skin_weight_data_stride: int | None = None,
        stream_profile_name_mode: str = "package",
    ) -> "BuildProfile":
        value = BuildLayout(layout)
        return cls(
            value, 0x28 if value is BuildLayout.OLD else 0x29,
            color_strip_flags_width=color_strip_flags_width,
            cloth_payload_variant=cloth_payload_variant,
            skin_weight_data_stride=skin_weight_data_stride,
            stream_profile_name_mode=stream_profile_name_mode,
        )


def _check_cooked_profile(profile: BuildProfile) -> None:
    """Keep the complete asset and companion layout contracts identical."""
    try:
        validate_profile(profile)
    except VisibilityError as exc:
        raise WireFormatError(str(exc)) from exc


@dataclass(frozen=True)
class Atom:
    name: str
    fmt: str
    values: tuple[Any, ...]
    raw: bytes

    def emit(self) -> bytes:
        return self.raw


@dataclass(frozen=True)
class PropertyTagRecord:
    """Decoded top-level FPropertyTag header and its bounded value range."""
    name: str
    name_index: int
    name_number: int
    type_name: str
    type_index: int
    type_number: int
    size: int
    array_index: int
    tag_start: int
    value_start: int
    value_end: int
    metadata: tuple[tuple[str, Any], ...] = ()
    has_property_guid: bool = False
    property_guid: bytes | None = None


@dataclass(frozen=True)
class TypedArray:
    name: str
    count: int
    element_type: str
    element_size: int
    payload: bytes
    count_raw: bytes
    offset: int

    def emit(self) -> bytes:
        if len(self.payload) != self.count * self.element_size:
            raise WireFormatError(f"{self.name}: payload size no longer matches count/element size")
        # The signed count is already an adjacent Atom in its parent record.
        return self.payload


@dataclass
class Section:
    fields: list[Atom | TypedArray]
    inserted_visible: bool | None
    original_layout: BuildLayout
    section_index: int

    def emit(self, profile: BuildProfile) -> bytes:
        out = bytearray()
        inserted_emitted = False
        for part in self.fields:
            if part.name.endswith(".BaseVertexIndex:uint32") and profile.layout is BuildLayout.NEW and profile.editor_object_version >= 0x29:
                if self.inserted_visible is None:
                    # Old-layout sections predate the field; UE default is true.
                    out.extend(struct.pack("<I", 1))
                else:
                    if not isinstance(self.inserted_visible, bool):
                        raise WireFormatError("section visibility must be a canonical bool")
                    out.extend(struct.pack("<I", int(self.inserted_visible)))
                inserted_emitted = True
            out.extend(part.emit())
        if profile.layout is BuildLayout.NEW and profile.editor_object_version >= 0x29 and not inserted_emitted:
            raise WireFormatError("section has no BaseVertexIndex insertion point")
        return bytes(out)

    def semantic(self, name: str, default: Any = None) -> Any:
        for part in self.fields:
            if part.name == name:
                if isinstance(part, Atom):
                    return part.values[0] if len(part.values) == 1 else part.values
                return part.count
        return default


@dataclass
class Lod:
    fields_before_sections: list[Atom | TypedArray]
    sections_count_raw: bytes
    sections: list[Section]
    fields_after_sections: list[Atom | TypedArray]
    is_inline: bool = False
    bulk_descriptor_fields: list[Atom] = field(default_factory=list)
    availability_fields: list[Atom | TypedArray] = field(default_factory=list)
    streamed_data: StreamedLOD | None = None
    external_range: tuple[int, int] | None = None
    section_index: int = 0

    @property
    def external_payload(self) -> bytes | None:
        """Current typed re-serialization for a streamed BulkData range."""
        if self.external_range is None:
            return None
        return b"" if self.streamed_data is None else self.streamed_data.encode()

    def emit(self, profile: BuildProfile) -> bytes:
        parts: list[bytes] = [x.emit() for x in self.fields_before_sections]
        parts.append(self.sections_count_raw)
        parts.extend(section.emit(profile) for section in self.sections)
        parts.extend(x.emit() for x in self.fields_after_sections)
        if self.is_inline:
            parts.append(self._emit_stream(profile))
        else:
            parts.extend(x.emit() for x in self.bulk_descriptor_fields)
            parts.extend(x.emit() for x in self.availability_fields)
        return b"".join(parts)

    def _emit_stream(self, profile: BuildProfile) -> bytes:
        if self.streamed_data is not None:
            return self.streamed_data.encode()
        return b""


@dataclass
class NativeMesh:
    property_prefix: "PropertyPrefixBlock"
    native_start_in_export: int
    root_fields_before_lods: list[Atom | TypedArray]
    lod_count_raw: bytes
    lods: list[Lod]
    trailer_fields: list[Atom | TypedArray]
    suffix: bytes
    profile: BuildProfile
    native_field_count: int

    def emit_native(self, profile: BuildProfile | None = None) -> bytes:
        target = profile or self.profile
        out = bytearray(self.property_prefix.emit())
        out.extend(b"".join(part.emit() for part in self.root_fields_before_lods))
        out.extend(self.lod_count_raw)
        out.extend(b"".join(lod.emit(target) for lod in self.lods))
        out.extend(b"".join(part.emit() for part in self.trailer_fields))
        out.extend(self.suffix)
        return bytes(out)


@dataclass(frozen=True)
class PropertyPrefixBlock:
    """Bounded tagged FProperty stream preceding native serialization.

    Top-level tag names, types, sizes, metadata and terminator are decoded in
    order. Individual reflected property values are preserved as bounded tag
    payloads because this codec does not model the full UObject class schema.
    """
    raw: bytes
    start_in_export: int
    end_in_export: int
    encoding: str = "TaggedFPropertyStream"
    contents_decoded: bool = False
    tags: tuple[PropertyTagRecord, ...] = ()
    terminator_name_index: int = -1
    terminator_name_number: int = 0
    has_guid: bool = False
    object_guid: bytes | None = None
    post_terminator_raw: bytes = b""

    def emit(self) -> bytes:
        if len(self.raw) != self.end_in_export - self.start_in_export:
            raise WireFormatError("property prefix byte count differs from its recorded boundary")
        return self.raw


class _MigrationProvenanceBytes(bytes):
    """Bytes-compatible in-memory provenance for a lossy layout migration.

    The OLD wire has no ``bVisibleInRayTracing`` member.  NEW-to-OLD migration
    therefore carries removed NEW values on the returned bytes object so an
    immediate in-memory parse/migrate cycle can restore them.  The object has
    identical bytes and file-write behavior to ``bytes``; converting it to
    plain bytes or reloading it from disk intentionally drops the provenance.
    """

    def __new__(
        cls,
        value: bytes,
        *,
        export_index: int,
        section_visibility: tuple[tuple[int, int, bool], ...],
    ) -> "_MigrationProvenanceBytes":
        obj = super().__new__(cls, value)
        obj.export_index = export_index
        obj.section_visibility = section_visibility
        obj._mesh_migration_provenance = obj
        return obj


class _CodecStreamedLOD(StreamedLOD):
    """StreamedLOD with raw, gate-only wrapper bytes owned by this codec.

    ``streamed_buffers`` intentionally models active payload branches.  The
    outer full codec also has to represent the verified case where a wrapper
    writes its FStripDataFlags but its payload branch is disabled.  Those
    flags are kept here and emitted in their original cursor positions; no
    disabled payload is synthesized or consumed.
    """

    def __init__(self, base: StreamedLOD, *, disabled_color_flags: bytes = b"",
                 disabled_color_metadata: bytes = b"",
                 disabled_cloth_flags: bytes = b"") -> None:
        super().__init__(
            base.strip_flags, base.main_indices, base.position_metadata,
            base.positions, base.static_strip_flags, base.static_metadata,
            base.tangents, base.texcoords, base.skin_strip_flags,
            base.skin_metadata, base.weights, base.lookup_strip_flags,
            base.lookup_count_raw, base.lookup, base.color_strip_flags,
            base.color_metadata,
            base.color, base.adjacency, base.cloth,
            base.skin_weight_profiles, base.ray_tracing, base.trailing,
        )
        self.disabled_color_flags = bytes(disabled_color_flags)
        self.disabled_color_metadata = bytes(disabled_color_metadata)
        self.disabled_cloth_flags = bytes(disabled_cloth_flags)

    def encode(self) -> bytes:
        out = bytearray(self.strip_flags)
        out += self.main_indices.encode()
        out += self.position_metadata + self.positions.encode()
        out += self.static_strip_flags + self.static_metadata
        out += self.tangents.encode() + self.texcoords.encode()
        out += self.skin_strip_flags + self.skin_metadata + self.weights.encode()
        out += self.lookup_strip_flags + self.lookup_count_raw
        if self.lookup is not None:
            out += self.lookup.encode()
        if self.color is not None:
            if len(self.color_metadata) != 8:
                raise StreamFormatError("ColorVertexBuffer metadata must be 8 bytes")
            if struct.unpack("<ii", self.color_metadata) != (self.color.stride, self.color.count):
                raise StreamFormatError(
                    "ColorVertexBuffer metadata disagrees with decoded resource-array metadata"
                )
            out += self.color_strip_flags + self.color_metadata + self.color.encode()
        elif self.disabled_color_metadata:
            if len(self.disabled_color_metadata) != 8:
                raise StreamFormatError("disabled ColorVertexBuffer metadata must be 8 bytes")
            out += self.disabled_color_flags + self.disabled_color_metadata
        if self.adjacency is not None:
            out += self.adjacency.encode()
        if self.cloth is not None:
            out += self.cloth.encode()
        elif self.disabled_cloth_flags:
            out += self.disabled_cloth_flags
        out += self.skin_weight_profiles.encode()
        out += self.ray_tracing.encode()
        out += self.trailing
        return bytes(out)


@dataclass
class CookedMeshAsset:
    uasset: bytes
    ubulk: bytes | None
    package: ZenPackage
    export_index: int
    profile: BuildProfile
    native: NativeMesh
    file_sha256: str
    ubulk_unowned_ranges: tuple[tuple[int, int], ...] = ()
    # A NEW->OLD result carries the removed NEW-only section values only on
    # the bytes-compatible in-memory result.  Keep the marker on the parsed
    # asset as well, so callers can request a lossless reverse migration and
    # receive a deterministic failure after the result has been copied to
    # plain bytes or reloaded from disk.
    migration_provenance: object | None = None

    @classmethod
    def parse(
        cls,
        uasset: bytes | bytearray | memoryview,
        ubulk: bytes | bytearray | memoryview | None,
        *,
        profile: BuildProfile | BuildLayout | str,
        export_index: int | None = None,
        import_names: dict[Any, str] | None = None,
        owner_has_vertex_colors: bool | None = None,
        color_archive_byte: int | None = None,
        color_payload_enabled: bool | None = None,
        cloth_payload_variant: str | None = None,
        cloth_archive_byte: int | None = None,
        external_profile_names: str | None = None,
    ) -> "CookedMeshAsset":
        prof = profile if isinstance(profile, BuildProfile) else BuildProfile.for_layout(profile)
        if external_profile_names is not None:
            prof = replace(prof, stream_profile_name_mode=external_profile_names)
        _check_cooked_profile(prof)
        migration_provenance = getattr(uasset, "_mesh_migration_provenance", None)
        raw = memoryview(uasset).tobytes()
        bulk = None if ubulk is None else memoryview(ubulk).tobytes()
        package = ZenPackage.parse(raw)
        selected_export = _select_export_index(package, export_index, import_names=import_names)
        native = _parse_native_export(
            package.export_payload(selected_export), bulk, prof, package.name_map,
            owner_has_vertex_colors=owner_has_vertex_colors,
            color_archive_byte=color_archive_byte,
            color_payload_enabled=color_payload_enabled,
            cloth_payload_variant=cloth_payload_variant,
            cloth_archive_byte=cloth_archive_byte,
        )
        if prof.stream_profile_name_mode == "memory":
            _validate_external_profile_names(native, package.name_map)
        if migration_provenance is not None:
            _restore_migration_provenance(
                native,
                migration_provenance,
                selected_export=selected_export,
                target_layout=prof.layout,
            )
        unowned = _get_unowned_bulk_ranges(native, len(bulk or b"")) if bulk is not None else ()
        return cls(
            raw, bulk, package, selected_export, prof, native,
            hashlib.sha256(raw).hexdigest(), unowned, migration_provenance,
        )

    def encode(self) -> tuple[bytes, bytes | None]:
        _check_cooked_profile(self.profile)
        payload = self.native.emit_native(self.profile)
        result = self.package.replace_export_payload(self.export_index, payload)
        return result, self._emit_ubulk()

    def migrate_to(
        self,
        target: BuildProfile | BuildLayout | str,
        *,
        require_lossless: bool = False,
        capture_visibility: bool = False,
    ) -> tuple[bytes, bytes | None]:
        """Migrate the parsed asset to ``target``.

        UE 4.27's OLD section wire has no ``bVisibleInRayTracing`` member.
        For persisted OLD bytes the only deterministic reconstruction is the
        native UE default (true). False values require a bound companion on
        disk. An in-memory NEW-to-OLD result still carries
        the removed values so nonstandard values remain exact, while malformed
        or explicitly noncanonical values are rejected.
        """
        if not isinstance(capture_visibility, bool):
            raise TypeError("capture_visibility must be a bool")
        if not isinstance(require_lossless, bool):
            raise TypeError("require_lossless must be a bool")
        prof = target if isinstance(target, BuildProfile) else BuildProfile.for_layout(target)
        _check_cooked_profile(self.profile)
        _check_cooked_profile(prof)
        if self.profile.layout is BuildLayout.OLD and prof.layout is BuildLayout.NEW:
            if require_lossless and self.migration_provenance is None:
                warnings.warn(
                    "Bare OLD cannot reconstruct false visibility without provenance. "
                    "Use hlmesh_visibility.migrate_standalone with require_companion=True "
                    "for strict restoration.", UserWarning, stacklevel=2,
                )
            for lod in self.native.lods:
                for section in lod.sections:
                    if section.inserted_visible is not None and not isinstance(section.inserted_visible, bool):
                        raise WireFormatError(
                            "OLD-to-NEW migration has noncanonical ambiguous section visibility"
                        )
        payload = self.native.emit_native(prof)
        result = self.package.replace_export_payload(self.export_index, payload)
        if self.profile.layout is BuildLayout.NEW and prof.layout is BuildLayout.OLD:
            visibility = tuple(
                (lod_index, section.section_index, bool(section.inserted_visible))
                for lod_index, lod in enumerate(self.native.lods)
                for section in lod.sections
            )
            if not capture_visibility and any(value is False for _, _, value in visibility):
                warnings.warn(
                    "Bare OLD persistence loses false ray-tracing visibility. "
                    "Use hlmesh_visibility.migrate_standalone to save the companion.",
                    UserWarning, stacklevel=2,
                )
            result = _MigrationProvenanceBytes(
                result,
                export_index=self.export_index,
                section_visibility=visibility,
            )
        return result, self._emit_ubulk()

    def _emit_ubulk(self) -> bytes | None:
        if self.ubulk is None:
            return None
        out = bytearray(self.ubulk)
        for lod in self.native.lods:
            if lod.external_range is None:
                continue
            start, end = lod.external_range
            payload = lod._emit_stream(self.profile)
            if payload is None or len(payload) != end - start:
                raise WireFormatError("external LOD payload size changed without a descriptor relocation")
            out[start:end] = payload
        return bytes(out)

    @property
    def parse_summary(self) -> dict[str, Any]:
        return {
            "export_index": self.export_index,
            "export_range": self.package.export_payload_range(self.export_index),
            "native_start_in_export": self.native.native_start_in_export,
            "property_prefix_bytes": len(self.native.property_prefix.raw),
            "property_prefix_encoding": self.native.property_prefix.encoding,
            "property_prefix_contents_decoded": self.native.property_prefix.contents_decoded,
            "lod_count": len(self.native.lods),
            "render_section_count": sum(len(x.sections) for x in self.native.lods),
            "native_wire_fields": self.native.native_field_count,
            "unparsed_native_tail_bytes": len(self.native.suffix),
            "ubulk_bytes": len(self.ubulk or b""),
            "unowned_ubulk_bytes": sum(end - start for start, end in self.ubulk_unowned_ranges),
            "has_migration_provenance": self.migration_provenance is not None,
        }


class _Cursor:
    def __init__(self, data: bytes, start: int = 0, end: int | None = None):
        self.data = data
        self.pos = start
        self.end = len(data) if end is None else end
        if not (0 <= start <= self.end <= len(data)):
            raise WireFormatError("invalid cursor bounds")

    def atom(self, name: str, fmt: str) -> Atom:
        size = struct.calcsize(fmt)
        if self.pos + size > self.end:
            raise WireFormatError(f"{name} truncated at 0x{self.pos:X}")
        raw = self.data[self.pos:self.pos + size]
        values = struct.unpack(fmt, raw)
        self.pos += size
        return Atom(name, fmt, values, raw)

    def count(self, name: str, *, maximum: int = 2_000_000) -> tuple[Atom, int]:
        atom = self.atom(name, "<i")
        n = atom.values[0]
        if n < 0 or n > maximum:
            raise WireFormatError(f"{name} invalid count {n} at 0x{self.pos - 4:X}")
        return atom, n

    def fixed_array(self, name: str, count: int, element_type: str, element_size: int) -> TypedArray:
        if count < 0 or count > 100_000_000:
            raise WireFormatError(f"{name} invalid count {count}")
        nbytes = count * element_size
        if nbytes > self.end - self.pos:
            raise WireFormatError(f"{name} payload exceeds enclosing range at 0x{self.pos:X}")
        at = self.pos
        payload = self.data[self.pos:self.pos + nbytes]
        self.pos += nbytes
        count_raw = struct.pack("<i", count)
        return TypedArray(name, count, element_type, element_size, payload, count_raw, at)

    def take(self, name: str, size: int) -> Atom:
        if size < 0 or self.pos + size > self.end:
            raise WireFormatError(f"{name} exceeds enclosing range at 0x{self.pos:X}")
        raw = self.data[self.pos:self.pos + size]
        self.pos += size
        return Atom(name, f"<raw:{size}>", (raw,), raw)


def _parse_native_export(
    export: bytes, ubulk: bytes | None, profile: BuildProfile, name_map: tuple[str, ...],
    *, owner_has_vertex_colors: bool, color_archive_byte: int | None,
    color_payload_enabled: bool | None, cloth_payload_variant: str | None,
    cloth_archive_byte: int | None,
) -> NativeMesh:
    # Walk the tagged UObject property stream from the exact Zen export start.
    # Each property value is bounded by FPropertyTag.Size; NAME_None and the
    # following bHasGuid field determine the native USkeletalMesh start.
    prefix = _walk_property_prefix(export, name_map, profile)
    return _parse_native_at(export, prefix.end_in_export, ubulk, profile, prefix,
                            owner_has_vertex_colors=owner_has_vertex_colors,
                            color_archive_byte=color_archive_byte,
                            color_payload_enabled=color_payload_enabled,
                            cloth_payload_variant=cloth_payload_variant,
                            cloth_archive_byte=cloth_archive_byte)


def _select_export_index(
    package: ZenPackage, export_index: int | None, *, import_names: dict[Any, str] | None = None,
) -> int:
    """Select a skeletal-mesh export without assuming ordinal zero."""
    if export_index is not None:
        return package._checked_export_index(export_index, len(package.export_map))
    candidates = package.find_skeletal_mesh_exports(import_names=import_names)
    if len(candidates) != 1:
        if not candidates:
            raise WireFormatError("package contains no uniquely identifiable USkeletalMesh export")
        raise WireFormatError(
            f"package contains multiple USkeletalMesh exports; supply export_index explicitly: {candidates}"
        )
    return candidates[0]


def _walk_property_prefix(
    export: bytes, name_map: tuple[str, ...], profile: BuildProfile
) -> PropertyPrefixBlock:
    """Decode top-level FPropertyTags sequentially from export offset zero."""
    pos = 0
    records: list[PropertyTagRecord] = []

    def read_fname(at: int, label: str) -> tuple[str, int, int, int]:
        if at + 8 > len(export):
            raise WireFormatError(f"truncated {label} FName at export+0x{at:X}")
        index, number = struct.unpack_from("<II", export, at)
        if index >= len(name_map):
            raise WireFormatError(f"{label} FName index {index} outside NameMap at export+0x{at:X}")
        return name_map[index], index, number, at + 8

    for tag_number in range(100_000):
        tag_start = pos
        name, name_index, name_number, pos = read_fname(pos, "property name")
        if name == "None" and name_number == 0:
            term_start = tag_start
            width = profile.property_stream_has_guid_width
            if width != 4:
                raise WireFormatError(f"unsupported post-tag bHasGuid width {width}")
            if pos + width > len(export):
                raise WireFormatError("truncated post-NAME_None bHasGuid field")
            has_guid_value = struct.unpack_from("<I", export, pos)[0]
            if has_guid_value not in (0, 1):
                raise WireFormatError(f"non-canonical bHasGuid value {has_guid_value} at export+0x{pos:X}")
            guid_offset = pos + width
            object_guid = None
            if has_guid_value:
                if guid_offset + 16 > len(export):
                    raise WireFormatError("truncated object GUID after property terminator")
                object_guid = export[guid_offset:guid_offset + 16]
                guid_offset += 16
            return PropertyPrefixBlock(
                raw=export[:guid_offset],
                start_in_export=0,
                end_in_export=guid_offset,
                encoding="TaggedFPropertyStream",
                contents_decoded=False,
                tags=tuple(records),
                terminator_name_index=name_index,
                terminator_name_number=name_number,
                has_guid=bool(has_guid_value),
                object_guid=object_guid,
                post_terminator_raw=export[pos:guid_offset],
            )

        type_name, type_index, type_number, pos = read_fname(pos, "property type")
        if pos + 8 > len(export):
            raise WireFormatError(f"truncated Size/ArrayIndex in property tag {name!r}")
        size, array_index = struct.unpack_from("<ii", export, pos)
        pos += 8
        if size < 0:
            raise WireFormatError(f"negative property size {size} in {name!r}")

        metadata: list[tuple[str, Any]] = []

        def read_meta_fname(meta_name: str) -> tuple[str, int, int]:
            nonlocal pos
            value, idx, num, next_pos = read_fname(pos, f"{name}.{meta_name}")
            pos = next_pos
            metadata.append((meta_name, (value, idx, num)))
            return value, idx, num

        # PropertyTag.cpp gates the type-specific metadata switch on
        # Tag.Type.GetNumber() == 0. Numbered property type FNames therefore
        # carry no StructName/EnumName/container type metadata.
        if type_number == 0:
            if type_name == "StructProperty":
                read_meta_fname("StructName")
                if profile.property_tag_struct_guid:
                    if pos + 16 > len(export):
                        raise WireFormatError(f"truncated StructGuid for property {name!r}")
                    metadata.append(("StructGuid", export[pos:pos + 16]))
                    pos += 16
            elif type_name == "BoolProperty":
                width = profile.property_tag_bool_value_width
                if width != 1 or pos + width > len(export):
                    raise WireFormatError(f"unsupported/truncated BoolProperty tag value for {name!r}")
                bool_value = export[pos]
                metadata.append(("BoolVal", bool_value))
                pos += width
            elif type_name in ("ByteProperty", "EnumProperty"):
                read_meta_fname("EnumName")
            elif type_name == "ArrayProperty" and profile.property_tag_inner_array_type:
                read_meta_fname("InnerType")
            elif type_name == "SetProperty" and profile.property_tag_set_map_types:
                read_meta_fname("InnerType")
            elif type_name == "MapProperty" and profile.property_tag_set_map_types:
                read_meta_fname("InnerType")
                read_meta_fname("ValueType")

        has_property_guid = False
        property_guid = None
        if profile.property_tag_property_guid:
            if pos >= len(export):
                raise WireFormatError(f"truncated HasPropertyGuid in property {name!r}")
            has_property_guid_value = export[pos]
            pos += 1
            if has_property_guid_value not in (0, 1):
                raise WireFormatError(f"non-canonical HasPropertyGuid in property {name!r}")
            has_property_guid = bool(has_property_guid_value)
            if has_property_guid:
                if pos + 16 > len(export):
                    raise WireFormatError(f"truncated PropertyGuid in property {name!r}")
                property_guid = export[pos:pos + 16]
                pos += 16

        value_start = pos
        value_end = value_start + size
        if value_end > len(export):
            raise WireFormatError(f"property {name!r} size {size} exceeds export at 0x{value_start:X}")
        records.append(PropertyTagRecord(
            name=name,
            name_index=name_index,
            name_number=name_number,
            type_name=type_name,
            type_index=type_index,
            type_number=type_number,
            size=size,
            array_index=array_index,
            tag_start=tag_start,
            value_start=value_start,
            value_end=value_end,
            metadata=tuple(metadata),
            has_property_guid=has_property_guid,
            property_guid=property_guid,
        ))
        pos = value_end

    raise WireFormatError("tagged property stream exceeded 100000 top-level tags without NAME_None")


def _restore_migration_provenance(
    native: NativeMesh,
    provenance: object,
    *,
    selected_export: int,
    target_layout: BuildLayout,
) -> None:
    """Restore NEW-only section values carried by an in-memory OLD result."""
    if target_layout is not BuildLayout.OLD:
        raise WireFormatError("migration provenance is only valid for an OLD intermediate asset")
    if getattr(provenance, "export_index", None) != selected_export:
        raise WireFormatError("migration provenance targets a different export")
    visibility = getattr(provenance, "section_visibility", None)
    if not isinstance(visibility, tuple):
        raise WireFormatError("malformed migration provenance section table")
    expected = sum(len(lod.sections) for lod in native.lods)
    if len(visibility) != expected:
        raise WireFormatError(
            f"migration provenance has {len(visibility)} sections; expected {expected}"
        )
    seen: set[tuple[int, int]] = set()
    for lod_index, section_index, visible in visibility:
        if (
            not isinstance(lod_index, int)
            or isinstance(lod_index, bool)
            or not isinstance(section_index, int)
            or isinstance(section_index, bool)
            or not isinstance(visible, bool)
        ):
            raise WireFormatError("migration provenance contains invalid section identity/value")
        if lod_index < 0 or lod_index >= len(native.lods):
            raise WireFormatError("migration provenance LOD index is out of range")
        if section_index < 0 or section_index >= len(native.lods[lod_index].sections):
            raise WireFormatError("migration provenance section index is out of range")
        key = (lod_index, section_index)
        if key in seen:
            raise WireFormatError("migration provenance contains a duplicate section")
        seen.add(key)
        native.lods[lod_index].sections[section_index].inserted_visible = visible
    if len(seen) != expected:
        raise WireFormatError("migration provenance does not cover every render section")


def _validate_external_profile_names(native: NativeMesh, names: tuple[str, ...]) -> None:
    """Match the package's availability keys to the external FMemoryWriter spellings."""
    for li, lod in enumerate(native.lods):
        if lod.external_range is None:
            continue
        keys = next(field.payload for field in lod.availability_fields
                    if field.name.endswith(".SkinWeightProfilesData.ProfileNames:FName"))
        entries = lod.streamed_data.skin_weight_profiles.entries
        for entry, (index, number) in zip(entries, struct.iter_unpack("<II", keys), strict=True):
            if index >= len(names) or number > 0x7fffffff:
                raise WireFormatError(f"LOD[{li}] invalid package profile name reference")
            expected = names[index] + (f"_{number - 1}" if number else "")
            if entry.name_text != expected:
                raise WireFormatError(f"LOD[{li}] memory profile spelling disagrees with package name")


def _get_unowned_bulk_ranges(native: NativeMesh, bulk_size: int) -> tuple[tuple[int, int], ...]:
    ranges = sorted(lod.external_range for lod in native.lods if lod.external_range is not None)
    gaps: list[tuple[int, int]] = []
    cursor = 0
    for start, end in ranges:
        if start < cursor:
            raise WireFormatError("overlapping LOD external bulk spans")
        if start > cursor:
            gaps.append((cursor, start))
        cursor = end
    if cursor < bulk_size:
        gaps.append((cursor, bulk_size))
    return tuple(gaps)


def _parse_native_at(
    export: bytes, native_start: int, ubulk: bytes | None, profile: BuildProfile,
    property_prefix: PropertyPrefixBlock, *, owner_has_vertex_colors: bool,
    color_archive_byte: int | None, color_payload_enabled: bool | None,
    cloth_payload_variant: str | None, cloth_archive_byte: int | None,
) -> NativeMesh:
    c = _Cursor(export, native_start)
    fields: list[Atom | TypedArray] = []
    fields.append(c.atom("RootStripFlags.Global", "<B"))
    fields.append(c.atom("RootStripFlags.Class", "<B"))
    bounds = c.take("ImportedBounds:FBoxSphereBounds(28 bytes)", 28)
    fields.append(bounds)
    mat_count_atom, mat_count = c.count("Materials.Num")
    fields.append(mat_count_atom)
    for i in range(mat_count):
        fields.append(c.atom(f"Materials[{i}].MaterialInterface.PackageIndex", "<i"))
        fields.append(c.atom(f"Materials[{i}].MaterialSlotName.FName", "<II"))
        bool_atom = c.atom(f"Materials[{i}].bSerializeImportedMaterialSlotName", "<I")
        _check_archive_bool(bool_atom, "Materials imported slot-name bool")
        fields.append(bool_atom)
        if bool_atom.values[0]:
            fields.append(c.atom(f"Materials[{i}].ImportedMaterialSlotName.FName", "<II"))
        fields.append(c.atom(f"Materials[{i}].UVChannelData", "<II4f"))

    bone_count_atom, bone_count = c.count("RefSkeleton.RawRefBoneInfo.Num", maximum=100_000)
    fields.append(bone_count_atom)
    fields.append(c.fixed_array("RefSkeleton.RawRefBoneInfo.FMeshBoneInfo(Name:FName,Parent:int32)", bone_count, "FMeshBoneInfo[8-byte FName + int32]", 12))
    pose_count_atom, pose_count = c.count("RefSkeleton.RawRefBonePose.Num", maximum=100_000)
    if pose_count != bone_count:
        raise WireFormatError("ReferenceSkeleton bone/pose count mismatch")
    fields.append(pose_count_atom)
    fields.append(c.fixed_array("RefSkeleton.RawRefBonePose.FTransform", pose_count, "FTransform(10*float32)", 40))
    map_count_atom, map_count = c.count("RefSkeleton.RawNameToIndexMap.Num", maximum=100_000)
    fields.append(map_count_atom)
    fields.append(c.fixed_array("RefSkeleton.RawNameToIndexMap.TMap<FName,int32>", map_count, "TMapEntry(FName,int32)", 12))
    cooked = c.atom("USkeletalMesh.bCooked", "<I")
    _check_archive_bool(cooked, "bCooked")
    fields.append(cooked)
    lod_count_atom, lod_count = c.count("FSkeletalMeshRenderData.LODCount", maximum=64)
    if lod_count == 0:
        raise WireFormatError("no render LODs")
    lods: list[Lod] = []
    for li in range(lod_count):
        lod = _parse_lod(export, c, li, profile, ubulk,
                         owner_has_vertex_colors=owner_has_vertex_colors,
                         color_archive_byte=color_archive_byte,
                         color_payload_enabled=color_payload_enabled,
                         cloth_payload_variant=cloth_payload_variant,
                         cloth_archive_byte=cloth_archive_byte)
        lods.append(lod)
    trailer: list[Atom | TypedArray] = [
        c.atom("FSkeletalMeshRenderData.NumInlinedLODs:uint8", "<B"),
        c.atom("FSkeletalMeshRenderData.NumNonOptionalLODs:uint8", "<B"),
    ]
    dummy_count_atom, dummy_count = c.count("USkeletalMesh.DummyObjs.Num", maximum=100_000)
    trailer.append(dummy_count_atom)
    if dummy_count:
        # UObject references depend on the package reference context and are
        # explicit fields rather than a claimed native-tail passthrough.
        trailer.append(c.fixed_array("USkeletalMesh.DummyObjs.PackageObjectIndex", dummy_count, "FPackageObjectIndex:uint64", 8))
    suffix = c.take("NativeSuffix", c.end - c.pos).raw if c.pos < c.end else b""
    # This fixture profile requires exact native export consumption.
    if suffix:
        raise WireFormatError(f"{len(suffix)} bytes remain after known native fields")
    # A cooked skeletal mesh must have material and
    # skeleton records, bCooked=true, and at least one render LOD.
    value_by_name = {part.name: part.values[0] for part in fields if isinstance(part, Atom) and part.values}
    if value_by_name.get("Materials.Num", 0) <= 0:
        raise WireFormatError("candidate native root has no Materials records")
    if value_by_name.get("RefSkeleton.RawRefBoneInfo.Num", 0) <= 0:
        raise WireFormatError("candidate native root has no reference bones")
    if value_by_name.get("USkeletalMesh.bCooked") != 1:
        raise WireFormatError("candidate native root is not the cooked runtime branch")
    wire_field_count = len(fields) + 1 + len(trailer)
    for lod in lods:
        wire_field_count += len(lod.fields_before_sections) + 1 + len(lod.fields_after_sections)
        wire_field_count += sum(len(section.fields) + int(section.inserted_visible is not None) for section in lod.sections)
        wire_field_count += len(lod.bulk_descriptor_fields) + len(lod.availability_fields)
        wire_field_count += int(lod.streamed_data is not None)
    return NativeMesh(property_prefix, native_start, fields, lod_count_atom.raw, lods, trailer, suffix, profile,
                      wire_field_count)


def _parse_lod(export: bytes, c: _Cursor, li: int, profile: BuildProfile, ubulk: bytes | None,
               *, owner_has_vertex_colors: bool, color_archive_byte: int | None,
               color_payload_enabled: bool | None, cloth_payload_variant: str | None,
               cloth_archive_byte: int | None) -> Lod:
    before: list[Atom | TypedArray] = [
        c.atom(f"LOD[{li}].StripFlags.Global", "<B"),
        c.atom(f"LOD[{li}].StripFlags.Class", "<B"),
    ]
    cookedout = c.atom(f"LOD[{li}].bIsLODCookedOut", "<I"); _check_archive_bool(cookedout, "bIsLODCookedOut"); before.append(cookedout)
    inlined = c.atom(f"LOD[{li}].bInlined", "<I"); _check_archive_bool(inlined, "bInlined"); before.append(inlined)
    req_count_atom, req_count = c.count(f"LOD[{li}].RequiredBones.Num", maximum=100_000)
    before.append(req_count_atom); before.append(c.fixed_array(f"LOD[{li}].RequiredBones:uint16", req_count, "uint16", 2))
    if cookedout.values[0] and not inlined.values[0]:
        raise WireFormatError(f"LOD[{li}] cooked-out data must be marked inline")
    if before[0].values[0] & 2 or cookedout.values[0]:
        # A skipped render body contains no section count, even a zero count.
        return Lod(before, b"", [], [], is_inline=bool(inlined.values[0]))
    sec_count_atom, sec_count = c.count(f"LOD[{li}].RenderSections.Num", maximum=100_000)
    sections = [_parse_section(c, li, si, profile) for si in range(sec_count)]
    after: list[Atom | TypedArray] = []
    active_count_atom, active_count = c.count(f"LOD[{li}].ActiveBoneIndices.Num", maximum=100_000)
    after.append(active_count_atom); after.append(c.fixed_array(f"LOD[{li}].ActiveBoneIndices:uint16", active_count, "uint16", 2))
    buffers_size = c.atom(f"LOD[{li}].BuffersSize:uint32", "<I"); after.append(buffers_size)
    size = buffers_size.values[0]
    lod = Lod(before, sec_count_atom.raw, sections, after)
    if inlined.values[0]:
        if size > c.end - c.pos:
            raise WireFormatError(f"LOD[{li}] inline streamed buffer exceeds export")
        start = c.pos
        stream = c.data[start:start + size]
        c.pos += size
        lod.is_inline = True
        lod.streamed_data = _parse_streamed_lod(
            stream, li, sections, replace(profile, stream_profile_name_mode="package"),
            None, class_strip_flags=before[1].values[0],
            owner_has_vertex_colors=owner_has_vertex_colors,
            color_archive_byte=color_archive_byte,
            color_payload_enabled=color_payload_enabled,
            cloth_payload_variant=cloth_payload_variant,
            cloth_archive_byte=cloth_archive_byte)
    else:
        desc_fields: list[Atom] = []
        flags = c.atom(f"LOD[{li}].StreamingBulkData.Flags:uint32", "<I"); desc_fields.append(flags)
        if flags.values[0] & 0x2000:
            elem_count = c.atom(f"LOD[{li}].StreamingBulkData.ElementCount:int64", "<q"); desc_fields.append(elem_count)
            disk_size = c.atom(f"LOD[{li}].StreamingBulkData.SizeOnDisk:int64", "<q"); desc_fields.append(disk_size)
        else:
            elem_count = c.atom(f"LOD[{li}].StreamingBulkData.ElementCount:int32", "<i"); desc_fields.append(elem_count)
            disk_size = c.atom(f"LOD[{li}].StreamingBulkData.SizeOnDisk:int32", "<i"); desc_fields.append(disk_size)
        offset = c.atom(f"LOD[{li}].StreamingBulkData.OffsetInFile:int64", "<q"); desc_fields.append(offset)
        if flags.values[0] & 0x8000:
            desc_fields.append(c.atom(f"LOD[{li}].StreamingBulkData.BadDataVersion:uint16", "<H"))
        lod.bulk_descriptor_fields = desc_fields
        # The cooked profile carries uncompressed FByteBulkData. A discarded
        # optional still archives its measured pre-discard BuffersSize.
        if elem_count.values[0] < 0 or elem_count.values[0] != disk_size.values[0]:
            raise WireFormatError(f"LOD[{li}] invalid external byte bulk lengths")
        if elem_count.values[0] == 0:
            return lod
        # Direct external ranges require both PayloadAtEndOfFile and
        # PayloadInSeperateFile. Compression, unused, inline and duplicate
        # payloads have different framing and cannot share this range reader.
        transport = flags.values[0]
        if (transport & 0x101) != 0x101 or transport & (0x2 | 0x20 | 0x40 | 0x200 | 0x4000):
            raise WireFormatError(f"LOD[{li}] unsupported external bulk transport flags {transport:#x}")
        has_cloth = _sections_have_cloth(sections)
        lod.availability_fields, availability = _parse_availability(
            c, li, lod.fields_before_sections[1].values[0], has_cloth=has_cloth, profile=profile
        )
        if ubulk is not None:
            off, n = offset.values[0], disk_size.values[0]
            if off < 0 or n < 0 or off + n > len(ubulk):
                raise WireFormatError(f"LOD[{li}] external bulk span outside .ubulk")
            payload = ubulk[off:off + n]
            if n != size:
                raise WireFormatError(f"LOD[{li}] BuffersSize {size} differs from BulkDataSizeOnDisk {n}")
            lod.external_range = (off, off + n)
            lod.streamed_data = _parse_streamed_lod(
                payload, li, sections, profile, availability,
                class_strip_flags=before[1].values[0],
                owner_has_vertex_colors=owner_has_vertex_colors,
                color_archive_byte=color_archive_byte,
                color_payload_enabled=color_payload_enabled,
                cloth_payload_variant=cloth_payload_variant,
                cloth_archive_byte=cloth_archive_byte)
        else:
            raise WireFormatError("external LOD has no paired .ubulk")
    data = lod.streamed_data
    if (data.strip_flags[1] ^ before[1].values[0]) & 1:
        raise WireFormatError(f"LOD[{li}] adjacency strip bit disagrees with stream")
    # This archive is a cooked load, never a memory-counting pass. A
    # stripped optional wrapper without an array remains a valid branch.
    for label, strip in (("LOD", data.strip_flags), ("static", data.static_strip_flags),
                         ("skin", data.skin_strip_flags), ("lookup", data.lookup_strip_flags),
                         ("color", data.color_strip_flags if data.color else b""),
                         ("cloth", data.cloth.strip_flags if data.cloth else b"")):
        if strip and strip[0] & 2:
            raise WireFormatError(f"LOD[{li}] server-stripped {label} wrapper retained its payload")
    if not lod.is_inline:
        if data.static_metadata != availability["static_metadata"]:
            raise WireFormatError(f"LOD[{li}] static metadata disagrees with availability")
        if data.skin_metadata + data.lookup_count_raw != availability["skin_metadata"]:
            raise WireFormatError(f"LOD[{li}] skin or lookup metadata disagrees with availability")
    return lod


def _parse_section(c: _Cursor, li: int, si: int, profile: BuildProfile) -> Section:
    fields: list[Atom | TypedArray] = []
    fields += [c.atom(f"LOD[{li}].Section[{si}].StripFlags.Global", "<B"),
               c.atom(f"LOD[{li}].Section[{si}].StripFlags.Class", "<B")]
    fields.append(c.atom(f"LOD[{li}].Section[{si}].MaterialIndex:uint16", "<H"))
    fields.append(c.atom(f"LOD[{li}].Section[{si}].BaseIndex:uint32", "<I"))
    fields.append(c.atom(f"LOD[{li}].Section[{si}].NumTriangles:uint32", "<I"))
    b = c.atom(f"LOD[{li}].Section[{si}].bRecomputeTangent:bool32", "<I"); _check_archive_bool(b, "bRecomputeTangent"); fields.append(b)
    if profile.recompute_tangent_version >= 2:
        fields.append(c.atom(f"LOD[{li}].Section[{si}].RecomputeTangentsVertexMaskChannel:uint8", "<B"))
    b = c.atom(f"LOD[{li}].Section[{si}].bCastShadow:bool32", "<I"); _check_archive_bool(b, "bCastShadow"); fields.append(b)
    inserted = None
    if profile.layout is BuildLayout.NEW and profile.editor_object_version >= 0x29:
        b = c.atom(f"LOD[{li}].Section[{si}].bVisibleInRayTracing:bool32", "<I"); _check_archive_bool(b, "bVisibleInRayTracing"); inserted = bool(b.values[0])
    fields.append(c.atom(f"LOD[{li}].Section[{si}].BaseVertexIndex:uint32", "<I"))
    cloth_count_atom, cloth_count = c.count(f"LOD[{li}].Section[{si}].ClothMappingData.Num", maximum=10_000_000)
    fields.append(cloth_count_atom)
    fields.append(c.fixed_array(f"LOD[{li}].Section[{si}].ClothMappingData:FMeshToMeshVertData", cloth_count, "FMeshToMeshVertData(64 bytes)", 64))
    bone_count_atom, bone_count = c.count(f"LOD[{li}].Section[{si}].BoneMap.Num", maximum=100_000)
    fields.append(bone_count_atom); fields.append(c.fixed_array(f"LOD[{li}].Section[{si}].BoneMap:uint16", bone_count, "uint16", 2))
    fields.append(c.atom(f"LOD[{li}].Section[{si}].NumVertices:uint32", "<I"))
    fields.append(c.atom(f"LOD[{li}].Section[{si}].MaxBoneInfluences:int32", "<i"))
    fields.append(c.atom(f"LOD[{li}].Section[{si}].CorrespondClothAssetIndex:int16", "<h"))
    fields.append(c.atom(f"LOD[{li}].Section[{si}].ClothingData.FGuid", "<4I"))
    fields.append(c.atom(f"LOD[{li}].Section[{si}].ClothingData.AssetLodIndex:int32", "<i"))
    if not fields[1].values[0] & 1:
        dup_count_atom, dup_count = c.count(f"LOD[{li}].Section[{si}].DupVertData.Num", maximum=10_000_000)
        fields.append(dup_count_atom); fields.append(c.fixed_array(f"LOD[{li}].Section[{si}].DupVertData:uint32", dup_count, "uint32", 4))
        dup_idx_atom, dup_idx_count = c.count(f"LOD[{li}].Section[{si}].DupVertIndexData.Num", maximum=10_000_000)
        fields.append(dup_idx_atom); fields.append(c.fixed_array(f"LOD[{li}].Section[{si}].DupVertIndexData:uint32[2]", dup_idx_count, "uint32[2]", 8))
    b = c.atom(f"LOD[{li}].Section[{si}].bDisabled:bool32", "<I"); _check_archive_bool(b, "bDisabled"); fields.append(b)
    return Section(fields, inserted, profile.layout, si)


def _sections_have_cloth(sections: list[Section]) -> bool:
    return any(
        part.values[0] > 0
        for section in sections
        for part in section.fields
        if isinstance(part, Atom) and part.name.endswith("ClothMappingData.Num")
    )


def _skin_metadata_fields(animation: int, skeletal: int, legacy_save: bool = False) -> tuple[str, ...]:
    """FSkinWeightDataVertexBuffer::SerializeMetaData order, in 32-bit words."""
    use16 = ("bUse16BitBoneIndex",) if animation >= 4 else ()
    if animation >= 5 or legacy_save:
        return ("bVariableBonesPerVertex", "MaxBoneInfluences", "NumBones", "NumVertices", *use16)
    stride = ("Stride",) if skeletal >= 12 else ()
    return ("bExtraBoneInfluences", *stride, "NumVertices", *use16)


def _weight_stride(values: dict[str, int], modern_stride: int) -> int:
    if "bExtraBoneInfluences" not in values:
        return modern_stride
    influences = 8 if values["bExtraBoneInfluences"] else 4
    return influences * (3 if values.get("bUse16BitBoneIndex") else 2)


def _parse_availability(c: _Cursor, li: int, class_strip_flags: int, *, has_cloth: bool = False,
                        profile: BuildProfile | None = None) -> tuple[list[Atom | TypedArray], dict[str, Any]]:
    fields: list[Atom | TypedArray] = []
    main_type = c.atom(f"LOD[{li}].MainIndex.DataTypeSize:uint8", "<B"); fields.append(main_type)
    main_count = c.atom(f"LOD[{li}].MainIndex.CachedNumIndices:int32", "<i"); fields.append(main_count)
    adjacency_type = adjacency_count = None
    adjacency_stripped = bool(class_strip_flags & 1)
    if not adjacency_stripped:
        adjacency_type = c.atom(f"LOD[{li}].AdjacencyIndex.DataTypeSize:uint8", "<B"); fields.append(adjacency_type)
        adjacency_count = c.atom(f"LOD[{li}].AdjacencyIndex.CachedNumIndices:int32", "<i"); fields.append(adjacency_count)
    static_start = c.pos
    texcoords = c.atom(f"LOD[{li}].StaticMesh.NumTexCoords:int32", "<i"); fields.append(texcoords)
    static_verts = c.atom(f"LOD[{li}].StaticMesh.NumVertices:int32", "<i"); fields.append(static_verts)
    full_uv = c.atom(f"LOD[{li}].StaticMesh.bUseFullPrecisionUVs:bool32", "<I"); fields.append(full_uv)
    high_tangent = c.atom(f"LOD[{li}].StaticMesh.bUseHighPrecisionTangentBasis:bool32", "<I"); fields.append(high_tangent)
    for flag in (full_uv, high_tangent):
        _check_archive_bool(flag, flag.name)
    static_metadata = c.data[static_start:c.pos]
    pos_stride = c.atom(f"LOD[{li}].Position.Stride:int32", "<i"); fields.append(pos_stride)
    pos_verts = c.atom(f"LOD[{li}].Position.NumVertices:int32", "<i"); fields.append(pos_verts)
    color_stride = c.atom(f"LOD[{li}].Color.Stride:int32", "<i"); fields.append(color_stride)
    color_verts = c.atom(f"LOD[{li}].Color.NumVertices:int32", "<i"); fields.append(color_verts)
    animation = profile.animation_object_version if profile else 5
    skin_start = c.pos
    skeletal = profile.skeletal_mesh_version if profile else 12
    for key in _skin_metadata_fields(animation, skeletal, bool(profile and profile.legacy_skin_save)):
        atom = c.atom(f"LOD[{li}].Skin.{key}", "<I")
        if key.startswith("b"):
            _check_archive_bool(atom, atom.name)
        fields.append(atom)
    if animation >= 5:
        fields.append(c.atom(f"LOD[{li}].Skin.Lookup.NumVertices", "<I"))
    skin_metadata = c.data[skin_start:c.pos]
    cloth_mapping = None
    cloth_resource_stride = None
    cloth_resource_count = None
    if has_cloth:
        count_atom, mapping_count = c.count(f"LOD[{li}].ClothIndexMapping.Num", maximum=10_000_000)
        cloth_mapping = c.fixed_array(f"LOD[{li}].ClothIndexMapping:uint64", mapping_count, "uint64", 8)
        stride = c.atom(f"LOD[{li}].ClothVertexBuffer.ResourceData.Stride:uint32", "<I")
        vertices = c.atom(f"LOD[{li}].ClothVertexBuffer.ResourceData.NumVertices:uint32", "<I")
        fields.extend((count_atom, cloth_mapping, stride, vertices))
        cloth_resource_stride = stride.values[0]
        cloth_resource_count = vertices.values[0]
    profile_count_atom, profile_count = c.count(f"LOD[{li}].SkinWeightProfilesData.ProfileNames.Num", maximum=100_000)
    profile_keys = c.fixed_array(f"LOD[{li}].SkinWeightProfilesData.ProfileNames:FName", profile_count,
                                 "FName(index:uint32,number:uint32)", 8)
    fields.extend((profile_count_atom, profile_keys))
    availability = {"main_type": main_type.values[0], "main_count": main_count.values[0],
                    "adjacency_type": None if adjacency_type is None else adjacency_type.values[0],
                    "adjacency_count": None if adjacency_count is None else adjacency_count.values[0],
                    "num_texcoords": texcoords.values[0], "num_static_vertices": static_verts.values[0],
                    "full_uv": full_uv.values[0], "high_tangent": high_tangent.values[0],
                    "position_stride": pos_stride.values[0], "position_vertices": pos_verts.values[0],
                    "color_stride": color_stride.values[0], "color_vertices": color_verts.values[0],
                    "adjacency_stripped": adjacency_stripped,
                    "cloth_availability_count": cloth_mapping.count if cloth_mapping else 0,
                    "cloth_mapping": cloth_mapping.payload if cloth_mapping else None,
                    "profile_names": profile_keys.payload,
                    "profile_count": profile_count,
                    "static_metadata": static_metadata, "skin_metadata": skin_metadata,
                    "cloth_resource_stride": cloth_resource_stride,
                    "cloth_resource_count": cloth_resource_count}
    return fields, availability


@dataclass
class _LegacyIndexBuffer(IndexBuffer):
    old_needs_cpu_access: int

    def encode(self) -> bytes:
        return struct.pack("<I", self.old_needs_cpu_access) + super().encode()


def _read_indices(c: _StreamCursor, label: str, count: int | None, version: int) -> IndexBuffer:
    if version >= 283:
        return c.index_buffer(label, count)
    flag = c.u32(label + ".bOldNeedsCPUAccess")
    if flag not in (0, 1):
        raise StreamFormatError(f"{label} noncanonical legacy CPU flag")
    return _LegacyIndexBuffer(**vars(c.index_buffer(label, count)), old_needs_cpu_access=flag)


def _parse_streamed_data_full(
    data: bytes,
    *,
    main_index_count: int,
    position_count: int,
    adjacency_count: int | None,
    adjacency_stripped: bool,
    has_vertex_colors: bool,
    animation_object_version: int,
    color_strip_flags_width: int,
    has_cloth: bool,
    cloth_payload_variant: str | None,
    cloth_archive_byte: int | None,
    skin_weight_stride: int,
    skeletal_mesh_version: int = 12,
    stream_profile_name_mode: str = "package",
    ue4_version: int = 0x136,
    legacy_skin_save: bool = False,
) -> StreamedLOD:
    """Decode a bounded stream with the UE multi-UV count rule.

    The low-level worker parser intentionally models the supplied one-UV
    fixtures and requires ``TexCoordData.Num == NumVertices``.  Native
    ``FStaticMeshVertexBuffer`` archives one element per UV channel, so the
    real ScanAndrews stream has ``NumVertices * NumTexCoords`` elements while
    retaining the same per-element stride.  Keep this compatibility parser in
    the full codec, where the enclosing static metadata supplies that count.
    All other field order and optional gates remain the worker's audited wire
    order, and the final reassembly check is mandatory.
    """
    c = _StreamCursor(data)
    strip = c.take(2, "FStripDataFlags")
    main = _read_indices(c, "MultiSizeIndexContainer", main_index_count, ue4_version)

    pmeta_at = c.pos
    pstride = c.i32("PositionVertexBuffer.Stride")
    pcount = c.i32("PositionVertexBuffer.NumVertices")
    if pstride != 12 or pcount != position_count:
        raise StreamFormatError(
            f"Position metadata ({pstride},{pcount}) disagrees with schema/count {position_count}"
        )
    pmeta = data[pmeta_at:c.pos]
    positions = c.tarray("PositionVertexBuffer.VertexData", 12)
    if positions.count != position_count:
        raise StreamFormatError("Position resource-array count disagrees with metadata")

    wrapper_width = 2 if ue4_version >= 269 else 0
    static_strip = c.take(wrapper_width, "StaticMeshVertexBuffer.FStripDataFlags")
    smeta_at = c.pos
    num_texcoords = c.i32("StaticMeshVertexBuffer.NumTexCoords")
    num_vertices = c.i32("StaticMeshVertexBuffer.NumVertices")
    full_uv = c.u32("StaticMeshVertexBuffer.bUseFullPrecisionUVs")
    high_tangent = c.u32("StaticMeshVertexBuffer.bUseHighPrecisionTangentBasis")
    if (
        num_vertices != position_count
        or num_texcoords < 1
        or full_uv not in (0, 1)
        or high_tangent not in (0, 1)
    ):
        raise StreamFormatError("invalid StaticMeshVertexBuffer metadata")
    smeta = data[smeta_at:c.pos]
    tangents = c.tarray("StaticMeshVertexBuffer.Tangents", 16 if high_tangent else 8)
    texcoords = c.tarray(
        "StaticMeshVertexBuffer.TexCoordData", 8 if full_uv else 4
    )
    expected_texcoords = position_count * num_texcoords
    if texcoords.count != expected_texcoords:
        raise StreamFormatError(
            "static vertex TexCoordData count disagrees with NumVertices*NumTexCoords"
        )
    if tangents.count != position_count:
        raise StreamFormatError("static tangent resource array disagrees with vertex count")

    skin_strip = c.take(2, "SkinWeightVertexBuffer.FStripDataFlags")
    skin_meta_at = c.pos
    keys = _skin_metadata_fields(animation_object_version, skeletal_mesh_version, legacy_skin_save)
    skin_values = {key: c.u32(f"SkinWeightVertexBuffer.{key}") for key in keys}
    skin_meta = data[skin_meta_at:c.pos]
    if skin_values["NumVertices"] != position_count or any(
        skin_values[key] not in (0, 1) for key in keys if key.startswith("b")
    ):
        raise StreamFormatError("invalid SkinWeightVertexBuffer metadata")
    if skin_weight_stride not in (1, 4):
        raise StreamFormatError("skin weight stream requires an explicit 1-byte or 4-byte stride")
    weights = c.tarray("SkinWeightVertexBuffer.WeightData", _weight_stride(skin_values, skin_weight_stride))
    if "bExtraBoneInfluences" in skin_values and weights.count != position_count:
        raise StreamFormatError("legacy weight vertex count disagrees with metadata")

    lookup_strip = b""
    lookup_count_raw = b""
    lookup = None
    if animation_object_version >= 5 or legacy_skin_save:
        lookup_strip = c.take(2, "SkinWeightVertexBuffer.Lookup.FStripDataFlags")
    if animation_object_version >= 5:
        lookup_at = c.pos
        lookup_count = c.i32("SkinWeightVertexBuffer.Lookup.NumVertices")
        lookup_count_raw = data[lookup_at:c.pos]
        lookup = c.tarray("SkinWeightVertexBuffer.Lookup.Data", 4)
        if lookup_count < 0 or lookup.count != lookup_count:
            raise StreamFormatError("invalid skin lookup array")

    color_strip_flags = b""
    color_metadata = b""
    color = None
    if has_vertex_colors:
        if color_strip_flags_width not in (0, 2):
            raise StreamFormatError("ColorVertexBuffer strip-flag width must be 0 or 2")
        color_strip_flags = c.take(color_strip_flags_width, "ColorVertexBuffer.FStripDataFlags")
        color_metadata_at = c.pos
        color_stride = c.i32("ColorVertexBuffer.Stride")
        color_vertices = c.i32("ColorVertexBuffer.NumVertices")
        if color_stride != 4 or color_vertices < 0:
            raise StreamFormatError("invalid ColorVertexBuffer metadata")
        color_metadata = data[color_metadata_at:c.pos]
        color = c.tarray("ColorVertexBuffer.ColorData", 4)
        if color.count != color_vertices:
            raise StreamFormatError("ColorVertexBuffer resource-array count disagrees with metadata")

    adjacency = None
    if not adjacency_stripped:
        adjacency = _read_indices(c, "AdjacencyMultiSizeIndexContainer", adjacency_count, ue4_version)

    cloth = None
    if has_cloth:
        cloth_strip = c.take(wrapper_width, "ClothVertexBuffer.FStripDataFlags")
        if cloth_payload_variant not in ("resource", "fallback"):
            raise StreamFormatError("active ClothVertexBuffer data requires a resource/fallback mode")
        if cloth_payload_variant == "resource":
            resource = c.tarray("ClothVertexBuffer.ResourceData", 64)
            fallback = None
        else:
            resource = None
            fallback = c.raw_array("ClothVertexBuffer.FallbackData", 64)
        mapping = c.raw_array("ClothIndexMapping", 8)
        cloth = ClothBuffer(cloth_strip, resource, fallback, mapping, strip_flags_width=wrapper_width)

    profile_data = parse_skin_weight_profiles(c, stream_profile_name_mode=stream_profile_name_mode)

    ray_at = c.pos
    ray_count = c.i32("RayTracingData.Num")
    if ray_count < 0:
        raise StreamFormatError("negative ray-tracing data count")
    ray = Buffer("RayTracingData", data[ray_at:c.pos], 1, ray_count, c.take(ray_count, "RayTracingData.Data"))
    trailing = c.take(len(data) - c.pos, "SerializeStreamedData trailing bytes")
    if trailing:
        raise StreamFormatError(f"{len(trailing)} unparsed bytes after RayTracingData")
    result = StreamedLOD(
        strip, main, pmeta, positions, static_strip, smeta, tangents, texcoords,
        skin_strip, skin_meta, weights, lookup_strip, lookup_count_raw, lookup,
        color_strip_flags, color_metadata, color, adjacency, cloth, profile_data, ray, trailing,
    )
    if result.encode() != data:
        raise StreamFormatError("parsed records do not reassemble to the original stream")
    return result


def _parse_streamed_lod_once(stream: bytes, li: int, sections: list[Section], profile: BuildProfile,
                        availability: dict[str, int] | None = None, *,
                        class_strip_flags: int, owner_has_vertex_colors: bool,
                        color_archive_byte: int | None = None,
                        color_payload_enabled: bool | None = None,
                        cloth_payload_variant: str | None = None,
                        cloth_archive_byte: int | None = None) -> StreamedLOD:
    """Parse one outer-bounded inline or .ubulk SerializeStreamedData span."""
    def section_count(suffix: str) -> int:
        total = 0
        for section in sections:
            values = [part.values[0] for part in section.fields
                      if isinstance(part, Atom) and part.name.endswith(suffix)]
            if values:
                total += values[0]
        return total

    main_count = availability["main_count"] if availability else section_count("NumTriangles:uint32") * 3
    position_count = availability["position_vertices"] if availability else section_count("NumVertices:uint32")
    adjacency_count = availability["adjacency_count"] if availability else None
    adjacency_stripped = bool(class_strip_flags & 1)
    # Section names are absolute and section_index is stable within its LOD;
    # use the direct field suffix as the source of this branch predicate.
    cloth_present = _sections_have_cloth(sections)
    effective_variant = _resolve_cloth_variant(
        profile, cloth_payload_variant, cloth_present, availability=availability
    )
    if profile.skin_weight_data_stride not in (1, 4):
        raise WireFormatError(
            "skin_weight_data_stride must select the explicit 1-byte fixture "
            "or 4-byte resource profile"
        )
    color_width = profile.color_strip_flags_width if owner_has_vertex_colors else 0
    color_enabled_hint = _resolve_color_payload_gate(
        color_payload_enabled,
        color_width, stream, _stream_optional_prefix_end(
            stream, position_count=position_count,
            animation_object_version=profile.animation_object_version,
            skeletal_mesh_version=profile.skeletal_mesh_version,
            ue4_version=profile.ue4_version, legacy_skin_save=profile.legacy_skin_save,
            skin_weight_stride=profile.skin_weight_data_stride,
        ),
    ) if owner_has_vertex_colors else False
    prepared, disabled_color_flags, disabled_color_metadata, disabled_cloth_flags = _prepare_optional_stream(
        stream,
        position_count=position_count,
        animation_object_version=profile.animation_object_version,
        skeletal_mesh_version=profile.skeletal_mesh_version,
        ue4_version=profile.ue4_version, legacy_skin_save=profile.legacy_skin_save,
        adjacency_stripped=adjacency_stripped,
        adjacency_count=adjacency_count,
        has_color=owner_has_vertex_colors,
        color_width=color_width,
        color_enabled=color_enabled_hint,
        has_cloth=cloth_present,
        cloth_variant=effective_variant,
        cloth_archive_byte=cloth_archive_byte,
        skin_weight_stride=profile.skin_weight_data_stride,
    )
    parsed = _parse_streamed_data_full(
        prepared,
        main_index_count=main_count,
        position_count=position_count,
        adjacency_count=adjacency_count,
        adjacency_stripped=adjacency_stripped,
        has_vertex_colors=bool(owner_has_vertex_colors and color_enabled_hint and not disabled_color_metadata),
        animation_object_version=profile.animation_object_version,
        skeletal_mesh_version=profile.skeletal_mesh_version,
        stream_profile_name_mode=profile.stream_profile_name_mode,
        ue4_version=profile.ue4_version, legacy_skin_save=profile.legacy_skin_save,
        has_cloth=bool(cloth_present and not disabled_cloth_flags),
        cloth_payload_variant=effective_variant or "resource",
        cloth_archive_byte=cloth_archive_byte,
        skin_weight_stride=profile.skin_weight_data_stride,
        color_strip_flags_width=color_width,
    )
    if disabled_color_metadata or disabled_cloth_flags:
        parsed = _CodecStreamedLOD(
            parsed,
            disabled_color_flags=disabled_color_flags,
            disabled_color_metadata=disabled_color_metadata,
            disabled_cloth_flags=disabled_cloth_flags,
        )
    if availability is not None:
        if parsed.cloth is not None and "cloth_mapping" in availability:
            if parsed.cloth.index_mapping.payload != availability["cloth_mapping"]:
                raise WireFormatError(f"LOD[{li}] cloth index mapping disagrees with availability")
            resource = parsed.cloth.resource_payload
            if resource and (resource.stride, resource.count) != (
                availability["cloth_resource_stride"], availability["cloth_resource_count"]
            ):
                raise WireFormatError(f"LOD[{li}] cloth resource metadata disagrees with availability")
        if "profile_count" in availability:
            profiles = parsed.skin_weight_profiles
            if profiles.count != availability["profile_count"]:
                raise WireFormatError(f"LOD[{li}] profile count disagrees with availability")
            if profile.stream_profile_name_mode == "package":
                keys = b"".join(entry.name_raw for entry in profiles.entries)
                if keys != availability["profile_names"]:
                    raise WireFormatError(f"LOD[{li}] profile keys disagree with availability")
        expected_main_width = availability.get("main_type")
        expected_adj_width = availability.get("adjacency_type")
        if expected_main_width is not None and parsed.main_indices.data_type_size != expected_main_width:
            raise WireFormatError(f"LOD[{li}] main index width disagrees with availability metadata")
        if parsed.adjacency is not None and expected_adj_width is not None and parsed.adjacency.data_type_size != expected_adj_width:
            raise WireFormatError(f"LOD[{li}] adjacency width disagrees with availability metadata")
        if parsed.positions.stride != availability["position_stride"]:
            raise WireFormatError(f"LOD[{li}] position stride disagrees with availability metadata")
        if parsed.color is not None:
            expected_color_count = availability["color_vertices"]
            expected_color_stride = availability["color_stride"]
            if parsed.color.count != expected_color_count:
                raise WireFormatError(f"LOD[{li}] color buffer count disagrees with availability metadata")
            # A zero-vertex ColorVertexBuffer can retain its initialized
            # stream stride (4) while availability serialization clears the
            # runtime stride to 0.  This exception is limited to that exact
            # zero/zero metadata case; populated colors require stride 4.
            zeroed_color_metadata = (
                parsed.color.count == 0 and expected_color_count == 0
                and expected_color_stride == 0 and parsed.color.stride == 4
            )
            if not zeroed_color_metadata and parsed.color.stride != expected_color_stride:
                raise WireFormatError(f"LOD[{li}] color buffer stride disagrees with availability metadata")
    return parsed


def _parse_streamed_lod(
    stream: bytes, li: int, sections: list[Section], profile: BuildProfile,
    availability: dict[str, int] | None = None, *, class_strip_flags: int,
    owner_has_vertex_colors: bool | None,
    color_archive_byte: int | None = None,
    color_payload_enabled: bool | None = None,
    cloth_payload_variant: str | None = None,
    cloth_archive_byte: int | None = None,
) -> StreamedLOD:
    """Derive optional UE gates from one bounded stream.

    The candidate set is deliberately finite: the two audited color wrapper
    widths, the two audited skin-weight resource strides, and the two UE cloth
    payload serializers.  A candidate is accepted only when all availability
    counts/strides validate and the typed object re-encodes to the exact input
    span.  This is structural validation, not a byte-pattern search.
    """
    cloth_present = _sections_have_cloth(sections)
    if owner_has_vertex_colors is None:
        if availability is not None:
            color_stride = availability.get("color_stride")
            color_count = availability.get("color_vertices")
            if color_stride not in (0, 4) or color_count is None or color_count < 0:
                raise WireFormatError(f"LOD[{li}] has noncanonical ColorVertexBuffer availability metadata")
            if color_stride == 0 and color_count != 0:
                raise WireFormatError(f"LOD[{li}] has color count without a ColorVertexBuffer stride")
            owner_candidates = (color_stride == 4,)
        else:
            owner_candidates = (False, True)
    else:
        if not isinstance(owner_has_vertex_colors, bool):
            raise TypeError("owner_has_vertex_colors must be bool or None")
        owner_candidates = (owner_has_vertex_colors,)

    if profile.ue4_version < 269:
        if profile.color_strip_flags_width not in (None, 0):
            raise WireFormatError("pre-269 color wrappers have no strip flags")
        color_width_candidates = (0,)
    elif profile.color_strip_flags_width is None:
        color_width_candidates = (0, 2)
    else:
        color_width_candidates = (profile.color_strip_flags_width,)
    if profile.animation_object_version < 5 and not profile.legacy_skin_save:
        # Legacy weight stride is derived from the two archived influence gates.
        skin_candidates = (1,)
    elif profile.skin_weight_data_stride is None:
        skin_candidates = (1, 4)
    else:
        skin_candidates = (profile.skin_weight_data_stride,)

    requested_variants = tuple(
        value for value in (profile.cloth_payload_variant, cloth_payload_variant)
        if value is not None
    )
    if any(value not in ("resource", "fallback") for value in requested_variants):
        raise WireFormatError("cloth_payload_variant must be 'resource' or 'fallback'")
    if len(set(requested_variants)) > 1:
        raise WireFormatError("conflicting cloth payload variants supplied by profile and caller")
    if requested_variants:
        cloth_candidates = requested_variants[:1]
    elif not cloth_present:
        cloth_candidates = (None,)
    elif availability is not None and availability.get("cloth_resource_stride") == 64:
        cloth_candidates = ("resource",)
    else:
        cloth_candidates = ("resource", "fallback")

    candidates: list[tuple[tuple[int, bool, int, str | None], StreamedLOD]] = []
    errors: list[str] = []
    for owner in owner_candidates:
        widths = color_width_candidates if owner else (0,)
        for color_width in widths:
            if color_width not in (0, 2):
                errors.append(f"color width {color_width} is unsupported")
                continue
            for skin_stride in skin_candidates:
                for cloth_variant in cloth_candidates:
                    candidate_profile = replace(
                        profile, color_strip_flags_width=color_width,
                        cloth_payload_variant=cloth_variant, skin_weight_data_stride=skin_stride,
                    )
                    try:
                        parsed = _parse_streamed_lod_once(
                            stream, li, sections, candidate_profile, availability,
                            class_strip_flags=class_strip_flags,
                            owner_has_vertex_colors=owner,
                            color_archive_byte=color_archive_byte,
                            color_payload_enabled=color_payload_enabled,
                            cloth_payload_variant=cloth_variant,
                            cloth_archive_byte=cloth_archive_byte,
                        )
                    except (WireFormatError, StreamFormatError) as exc:
                        errors.append(str(exc))
                        continue
                    if parsed.encode() != stream:
                        errors.append("candidate did not re-encode to the bounded stream")
                        continue
                    key = (color_width, owner, skin_stride, cloth_variant)
                    candidates.append((key, parsed))

    if not candidates:
        detail = errors[-1] if errors else "no structural candidate"
        raise WireFormatError(f"LOD[{li}] streamed-data gates could not be derived: {detail}")
    # A disabled cloth wrapper makes resource/fallback semantically absent; it
    # must not create a false ambiguity.  Keep the other selected gates in the
    # identity so a zero-length optional record cannot hide a real ambiguity.
    unique: dict[tuple[bool, int, str | None], tuple[tuple[int, bool, int, str | None], StreamedLOD]] = {}
    for key, parsed in candidates:
        effective_owner = bool(
            parsed.color is not None or getattr(parsed, "disabled_color_metadata", b"")
        )
        effective_cloth = None if parsed.cloth is None else parsed.cloth.payload_variant
        semantic_key = (effective_owner, key[2], effective_cloth)
        unique.setdefault(semantic_key, (key, parsed))
    if len(unique) != 1:
        keys = tuple(key for key, _ in candidates)
        raise WireFormatError(f"LOD[{li}] streamed-data gates are structurally ambiguous: {keys}")
    return next(iter(unique.values()))[1]


def _resolve_cloth_variant(
    profile: BuildProfile,
    requested: str | None,
    present: bool,
    *,
    availability: dict[str, int] | None = None,
) -> str | None:
    values = [value for value in (profile.cloth_payload_variant, requested) if value is not None]
    if any(value not in ("resource", "fallback") for value in values):
        raise WireFormatError("cloth_payload_variant must be 'resource' or 'fallback'")
    if len(set(values)) > 1:
        raise WireFormatError("conflicting cloth payload variants supplied by profile and caller")
    if present and values:
        return values[0]
    if present:
        # The real retained-bulk cloth branch archives the resource metadata
        # as stride=64 plus its resource count.  That typed availability
        # record is the deterministic branch selector for darkarts02; it is
        # not inferred by scanning payload bytes.
        if availability is not None and availability.get("cloth_resource_stride") == 64:
            return "resource"
        # The stream wrapper's own strip predicate can disable both payload
        # branches, but an active nonempty branch must never guess a variant.
        return None
    return values[0] if values else None


def _resolve_optional_payload_gate(
    label: str, explicit: bool | None, archive_byte: int | None,
    width: int, data: bytes, flags_at: int, *, signed_archive_byte: bool = False,
) -> bool:
    if explicit is not None:
        if not isinstance(explicit, bool):
            raise TypeError(f"{label} payload gate must be bool or None")
        return explicit
    if width != 2:
        raise WireFormatError(
            f"{label} payload gate is ambiguous without a 2-byte strip wrapper or explicit mode"
        )
    if flags_at + 2 > len(data):
        raise WireFormatError(f"{label} strip flags are truncated")
    flags = data[flags_at:flags_at + 2]
    # FStripDataFlags returns the global strip byte in slot 0; the paired
    # cloth wrapper tests that byte directly before consulting Ar+0x2A.
    if flags[0] & 0x2:
        if archive_byte is None:
            raise WireFormatError(
                f"{label} payload gate requires the verified archive byte when strip bit 0x2 is set"
            )
        if isinstance(archive_byte, bool) or not isinstance(archive_byte, int):
            raise WireFormatError(f"{label} archive byte must be an integer byte")
        if signed_archive_byte:
            if not -128 <= archive_byte <= 0xFF:
                raise WireFormatError(f"{label} archive byte must be a signed int8 or raw uint8")
            signed = archive_byte if archive_byte < 0 else archive_byte - 0x100 if archive_byte >= 0x80 else archive_byte
            return signed < 0
        if not 0 <= archive_byte <= 0xFF:
            raise WireFormatError(f"{label} archive byte must be an unsigned byte")
        return archive_byte != 0
    return True


def _resolve_color_payload_gate(
    explicit: bool | None, width: int, data: bytes, flags_at: int,
) -> bool:
    """Mirror FColorVertexBuffer::Serialize's server-strip predicate.

    Color serialization has no second archive-byte gate: its two archived
    strip bytes are sufficient.  The eight-byte metadata remains serialized
    even when the resource array is stripped.
    """
    if explicit is not None:
        if not isinstance(explicit, bool):
            raise TypeError("ColorVertexBuffer payload gate must be bool or None")
        return explicit
    if width == 0:
        return True
    if width != 2 or flags_at + 2 > len(data):
        raise WireFormatError("ColorVertexBuffer strip flags are truncated or unsupported")
    return not bool(data[flags_at] & 0x2)


def _read_stream_i32(data: bytes, pos: int, label: str) -> tuple[int, int]:
    if pos < 0 or pos + 4 > len(data):
        raise WireFormatError(f"{label} is truncated at stream+0x{pos:X}")
    return struct.unpack_from("<i", data, pos)[0], pos + 4


def _read_stream_u8(data: bytes, pos: int, label: str) -> tuple[int, int]:
    if pos < 0 or pos >= len(data):
        raise WireFormatError(f"{label} is truncated at stream+0x{pos:X}")
    return data[pos], pos + 1


def _stream_skip(data: bytes, pos: int, size: int, label: str) -> int:
    if size < 0 or pos < 0 or pos + size > len(data):
        raise WireFormatError(f"{label} exceeds streamed-data bounds at stream+0x{pos:X}")
    return pos + size


def _stream_skip_resource(data: bytes, pos: int, label: str, expected_stride: int | None = None) -> int:
    stride, pos = _read_stream_i32(data, pos, label + ".Stride")
    count, pos = _read_stream_i32(data, pos, label + ".Num")
    if stride < 0 or count < 0 or (expected_stride is not None and stride != expected_stride):
        raise WireFormatError(f"{label}: invalid stride/count ({stride}, {count})")
    return _stream_skip(data, pos, stride * count, label + ".Data")


def _stream_skip_raw_array(data: bytes, pos: int, element_size: int, label: str) -> int:
    count, pos = _read_stream_i32(data, pos, label + ".Num")
    if count < 0:
        raise WireFormatError(f"{label}: negative count")
    return _stream_skip(data, pos, count * element_size, label + ".Data")


def _stream_optional_prefix_end(
    data: bytes, *, position_count: int, animation_object_version: int,
    skeletal_mesh_version: int = 12,
    ue4_version: int = 0x136, legacy_skin_save: bool = False,
    skin_weight_stride: int,
    has_color: bool = False, color_enabled: bool = False, color_width: int = 0,
) -> int:
    """Return the cursor before adjacency/cloth after fixed stream records."""
    pos = 0
    pos = _stream_skip(data, pos, 2, "LOD.FStripDataFlags")
    if ue4_version < 283:
        pos = _stream_skip(data, pos, 4, "MultiSizeIndexContainer.bOldNeedsCPUAccess")
    width, pos = _read_stream_u8(data, pos, "MultiSizeIndexContainer.DataTypeSize")
    if width not in (2, 4):
        raise WireFormatError("unsupported main index width")
    element_size, pos = _read_stream_i32(data, pos, "MultiSizeIndexContainer.ElementSize")
    count, pos = _read_stream_i32(data, pos, "MultiSizeIndexContainer.Num")
    if element_size != width or count < 0:
        raise WireFormatError("invalid main index metadata")
    pos = _stream_skip(data, pos, count * element_size, "MultiSizeIndexContainer.Indices")
    stride, pos = _read_stream_i32(data, pos, "Position.Metadata.Stride")
    vertices, pos = _read_stream_i32(data, pos, "Position.Metadata.NumVertices")
    if stride != 12 or vertices != position_count:
        raise WireFormatError("position metadata disagrees with section/availability counts")
    pos = _stream_skip_resource(data, pos, "Position.VertexData", 12)
    pos = _stream_skip(data, pos, 2 if ue4_version >= 269 else 0, "StaticMeshVertexBuffer.FStripDataFlags")
    texcoords, pos = _read_stream_i32(data, pos, "StaticMesh.NumTexCoords")
    vertices, pos = _read_stream_i32(data, pos, "StaticMesh.NumVertices")
    full_uv, pos = _read_stream_i32(data, pos, "StaticMesh.bUseFullPrecisionUVs")
    high_tangent, pos = _read_stream_i32(data, pos, "StaticMesh.bUseHighPrecisionTangentBasis")
    if texcoords < 1 or vertices != position_count or full_uv not in (0, 1) or high_tangent not in (0, 1):
        raise WireFormatError("invalid static vertex metadata")
    pos = _stream_skip_resource(data, pos, "StaticMesh.Tangents", 16 if high_tangent else 8)
    texcoord_stride, pos = _read_stream_i32(data, pos, "StaticMesh.Texcoords.Stride")
    texcoord_count, pos = _read_stream_i32(data, pos, "StaticMesh.Texcoords.Num")
    expected_texcoord_stride = 8 if full_uv else 4
    expected_texcoord_count = vertices * texcoords
    if texcoord_stride != expected_texcoord_stride or texcoord_count != expected_texcoord_count:
        raise WireFormatError(
            "StaticMesh.Texcoords metadata disagrees with vertex/precision metadata"
        )
    pos = _stream_skip(
        data, pos, texcoord_stride * texcoord_count, "StaticMesh.Texcoords.Data"
    )
    pos = _stream_skip(data, pos, 2, "SkinWeightVertexBuffer.FStripDataFlags")
    values = {}
    for key in _skin_metadata_fields(animation_object_version, skeletal_mesh_version, legacy_skin_save):
        value, pos = _read_stream_i32(data, pos, "SkinWeightVertexBuffer.Metadata")
        values[key] = value
    if values["NumVertices"] != position_count or any(
        value not in (0, 1) for key, value in values.items() if key.startswith("b")
    ):
        raise WireFormatError("invalid skin-weight metadata")
    pos = _stream_skip_resource(data, pos, "SkinWeightVertexBuffer.WeightData", _weight_stride(values, skin_weight_stride))
    if animation_object_version >= 5 or legacy_skin_save:
        pos = _stream_skip(data, pos, 2, "SkinWeightLookup.FStripDataFlags")
    if animation_object_version >= 5:
        lookup_count, pos = _read_stream_i32(data, pos, "SkinWeightLookup.NumVertices")
        if lookup_count < 0:
            raise WireFormatError("negative skin lookup count")
        pos = _stream_skip_resource(data, pos, "SkinWeightLookup.Data", 4)
    if has_color:
        pos = _stream_skip(data, pos, color_width, "ColorVertexBuffer.FStripDataFlags")
        if color_enabled:
            pos = _stream_skip_resource(data, pos, "ColorVertexBuffer.ColorData", 4)
    return pos


def _prepare_optional_stream(
    data: bytes, *, position_count: int, animation_object_version: int,
    skeletal_mesh_version: int = 12,
    ue4_version: int = 0x136, legacy_skin_save: bool = False,
    skin_weight_stride: int,
    adjacency_stripped: bool, adjacency_count: int | None,
    has_color: bool, color_width: int, color_enabled: bool,
    has_cloth: bool, cloth_variant: str | None, cloth_archive_byte: int | None,
) -> tuple[bytes, bytes, bytes, bytes]:
    """Remove only gate-only wrapper bytes before delegating to the worker API.

    ``FColorVertexBuffer::Serialize`` always archives its 8-byte metadata
    before the resource array.  The resource payload itself is conditional on
    the strip flags, so disabled color streams retain flags plus metadata and
    omit only the resource-array bytes.
    """
    color_start = _stream_optional_prefix_end(
        data, position_count=position_count,
        animation_object_version=animation_object_version,
        skeletal_mesh_version=skeletal_mesh_version,
        ue4_version=ue4_version, legacy_skin_save=legacy_skin_save,
        skin_weight_stride=skin_weight_stride,
    )
    pos = color_start
    chunks = [data[:pos]]
    disabled_color = b""
    disabled_color_metadata = b""
    if has_color:
        if color_width not in (0, 2):
            raise WireFormatError("ColorVertexBuffer strip-flag width must be 0 or 2")
        flags = data[pos:pos + color_width]
        if len(flags) != color_width:
            raise WireFormatError("ColorVertexBuffer strip flags are truncated")
        metadata_start = pos + color_width
        color_stride, color_count = struct.unpack_from("<ii", data, metadata_start) if metadata_start + 8 <= len(data) else (-1, -1)
        if (color_stride, color_count) == (0, 0):
            # FColorVertexBuffer::Serialize saves two zero words and no
            # resource in the defensive null-VertexData branch.
            color_enabled = False
        elif color_stride != 4 or color_count < 0:
            raise WireFormatError("invalid ColorVertexBuffer metadata")
        if color_enabled:
            color_start = pos
            pos = metadata_start + 8
            pos = _stream_skip_resource(data, pos, "ColorVertexBuffer.ColorData", 4)
            chunks.append(data[color_start:pos])
        else:
            disabled_color = flags
            disabled_color_metadata = data[metadata_start:metadata_start + 8]
            pos = metadata_start + 8
    if not adjacency_stripped:
        adj_start = pos
        if ue4_version < 283:
            pos = _stream_skip(data, pos, 4, "Adjacency.bOldNeedsCPUAccess")
        width, pos = _read_stream_u8(data, pos, "Adjacency.DataTypeSize")
        element_size, pos = _read_stream_i32(data, pos, "Adjacency.ElementSize")
        count, pos = _read_stream_i32(data, pos, "Adjacency.Num")
        if width not in (2, 4) or element_size != width or count < 0:
            raise WireFormatError("invalid adjacency metadata")
        if adjacency_count is not None and count != adjacency_count:
            raise WireFormatError("adjacency count disagrees with availability metadata")
        pos = _stream_skip(data, pos, count * element_size, "Adjacency.Indices")
        chunks.append(data[adj_start:pos])
    disabled_cloth = b""
    if has_cloth:
        wrapper_width = 2 if ue4_version >= 269 else 0
        cloth_flags = data[pos:pos + wrapper_width]
        if len(cloth_flags) != wrapper_width:
            raise WireFormatError("ClothVertexBuffer strip flags are truncated")
        cloth_enabled = not wrapper_width or _resolve_optional_payload_gate(
            "ClothVertexBuffer", None, cloth_archive_byte, 2, data, pos,
            signed_archive_byte=True,
        )
        if not cloth_enabled:
            disabled_cloth = cloth_flags
            pos += 2
        else:
            if cloth_variant not in ("resource", "fallback"):
                raise WireFormatError(
                    "active nonempty cloth data requires an explicit resource/fallback wire mode"
                )
            cloth_start = pos
            pos += wrapper_width
            if cloth_variant == "resource":
                pos = _stream_skip_resource(data, pos, "ClothVertexBuffer.ResourceData", 64)
            else:
                pos = _stream_skip_raw_array(data, pos, 64, "ClothVertexBuffer.FallbackData")
            pos = _stream_skip_raw_array(data, pos, 8, "ClothIndexMapping")
            chunks.append(data[cloth_start:pos])
    chunks.append(data[pos:])
    return b"".join(chunks), disabled_color, disabled_color_metadata, disabled_cloth


def _check_archive_bool(atom: Atom, label: str) -> None:
    if len(atom.values) != 1 or atom.values[0] not in (0, 1):
        raise WireFormatError(f"{label} is not canonical uint32 archive bool")


def load_cooked_mesh_files(
    uasset_path: str, ubulk_path: str | None,
    profile: BuildProfile | BuildLayout | str, **parse_options: Any,
) -> CookedMeshAsset:
    from pathlib import Path
    return CookedMeshAsset.parse(
        Path(uasset_path).read_bytes(),
        None if ubulk_path is None else Path(ubulk_path).read_bytes(),
        profile=profile, **parse_options,
    )

