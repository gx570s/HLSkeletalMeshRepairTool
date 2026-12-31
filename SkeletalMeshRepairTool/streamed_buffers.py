"""Cursor-driven decoder for UE4.27 skeletal LOD SerializeStreamedData.

The parser consumes individual archived buffers in their serializer order.  It
does not wrap a complete LOD in a synthetic byte array or infer boundaries by
scanning.  Outer LOD BulkData/inline framing must provide the exact bounded
stream and its availability metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct


class StreamFormatError(ValueError):
    """The bounded stream disagrees with the verified UE archive schema."""


@dataclass
class Buffer:
    name: str
    prefix: bytes
    stride: int
    count: int
    payload: bytes

    def encode(self) -> bytes:
        if not self.prefix or self.stride < 0 or self.count < 0:
            raise StreamFormatError(f"{self.name}: invalid resource-array metadata")
        if len(self.prefix) == 8:
            archived_stride, archived_count = struct.unpack("<ii", self.prefix)
            if (archived_stride, archived_count) != (self.stride, self.count):
                raise StreamFormatError(f"{self.name}: resource-array header disagrees with decoded metadata")
        if len(self.payload) != self.stride * self.count:
            raise StreamFormatError(
                f"{self.name}: payload is {len(self.payload)} bytes, expected "
                f"{self.stride}*{self.count}={self.stride * self.count}"
            )
        return self.prefix + self.payload


@dataclass
class RawArray:
    """A TArray-style count followed by fixed-width raw elements."""

    name: str
    count_raw: bytes
    count: int
    element_size: int
    payload: bytes

    def encode(self) -> bytes:
        if len(self.count_raw) != 4 or self.count < 0 or self.element_size < 0:
            raise StreamFormatError(f"{self.name}: invalid raw-array metadata")
        if struct.unpack("<i", self.count_raw)[0] != self.count:
            raise StreamFormatError(f"{self.name}: count bytes disagree with decoded count")
        if len(self.payload) != self.count * self.element_size:
            raise StreamFormatError(f"{self.name}: raw-array payload/count mismatch")
        return self.count_raw + self.payload


@dataclass
class IndexBuffer:
    name: str
    data_type_size: int
    element_size: int
    count: int
    payload: bytes

    def encode(self) -> bytes:
        if self.data_type_size not in (2, 4) or self.element_size != self.data_type_size:
            raise StreamFormatError(f"{self.name}: unsupported index width")
        if len(self.payload) != self.element_size * self.count:
            raise StreamFormatError(f"{self.name}: index payload/count mismatch")
        return struct.pack("<Bii", self.data_type_size, self.element_size, self.count) + self.payload


@dataclass
class ClothBuffer:
    """The streamed ClothVertexBuffer wrapper and its two verified payload forms."""

    strip_flags: bytes
    resource_payload: Buffer | None
    fallback_payload: RawArray | None
    index_mapping: RawArray
    strip_flags_width: int = 2

    @property
    def payload_variant(self) -> str:
        if self.resource_payload is not None and self.fallback_payload is None:
            return "resource"
        if self.fallback_payload is not None and self.resource_payload is None:
            return "fallback"
        raise StreamFormatError("ClothVertexBuffer must select exactly one payload variant")

    def encode(self) -> bytes:
        if (type(self.strip_flags_width) is not int or self.strip_flags_width not in (0, 2)
                or len(self.strip_flags) != self.strip_flags_width):
            raise StreamFormatError("ClothVertexBuffer: invalid wrapper strip width for profile")
        if self.index_mapping.element_size != 8:
            raise StreamFormatError("ClothIndexMapping: expected 8-byte elements")
        if self.resource_payload is not None:
            if self.fallback_payload is not None or self.resource_payload.stride != 64:
                raise StreamFormatError("ClothVertexBuffer: invalid resource payload")
            payload = self.resource_payload.encode()
        elif self.fallback_payload is not None:
            if self.fallback_payload.element_size != 64:
                raise StreamFormatError("ClothVertexBuffer: invalid fallback payload")
            payload = self.fallback_payload.encode()
        else:
            raise StreamFormatError("ClothVertexBuffer: missing payload variant")
        return self.strip_flags + payload + self.index_mapping.encode()


@dataclass
class ProfileMapEntry:
    """Wire-level 4-byte key/value pair; semantic signedness is unproven."""

    key_raw: bytes
    value_raw: bytes

    def encode(self) -> bytes:
        if len(self.key_raw) != 4 or len(self.value_raw) != 4:
            raise StreamFormatError("SkinWeightProfile map entry must contain two 4-byte values")
        return self.key_raw + self.value_raw


@dataclass
class ProfileMap:
    count_raw: bytes
    entries: tuple[ProfileMapEntry, ...]

    def encode(self) -> bytes:
        if len(self.count_raw) != 4:
            raise StreamFormatError("SkinWeightProfile map count must be 4 bytes")
        count = struct.unpack("<i", self.count_raw)[0]
        if count < 0 or count != len(self.entries):
            raise StreamFormatError("SkinWeightProfile map count/entries mismatch")
        return self.count_raw + b"".join(entry.encode() for entry in self.entries)


@dataclass
class SkinWeightProfileValue:
    """The audited profile value schema, retaining wire-level field labels."""

    value_array_at_0x00: RawArray
    value_array_at_0x10: RawArray
    map_at_0x20: ProfileMap
    scalar_at_0x70: bytes

    def encode(self) -> bytes:
        if self.value_array_at_0x00.element_size != 1 or self.value_array_at_0x10.element_size != 1:
            raise StreamFormatError("SkinWeightProfile byte arrays must have 1-byte elements")
        if len(self.scalar_at_0x70) != 1:
            raise StreamFormatError("SkinWeightProfile scalar at +0x70 must be one byte")
        # The audited serializer order is array +0x00, array +0x10, scalar
        # +0x70, then the map stored at +0x20.
        return (self.value_array_at_0x00.encode() + self.value_array_at_0x10.encode()
                + self.scalar_at_0x70 + self.map_at_0x20.encode())


def _check_name_mode(mode: str) -> None:
    if mode not in ("package", "memory"):
        raise StreamFormatError("stream_profile_name_mode must be 'package' or 'memory'")


def _memory_name_size(count: int) -> int:
    # UE NAME_SIZE includes the terminator. ToString may also append '_' and
    # up to ten digits. Count is in code units, including the terminator.
    if not 2 <= abs(count) <= 1024 + 11:
        raise StreamFormatError(f"invalid profile FName FString count {count}")
    return abs(count) * (2 if count < 0 else 1)


def _memory_name(raw: bytes) -> tuple[str, str, int]:
    if len(raw) < 4:
        raise StreamFormatError("truncated profile FName FString count")
    count = struct.unpack_from("<i", raw)[0]
    size = _memory_name_size(count)
    if len(raw) != 4 + size:
        raise StreamFormatError("profile FName FString length mismatch")
    try:
        text = raw[4:].decode("utf-16-le" if count < 0 else "ascii")
    except UnicodeDecodeError as exc:
        raise StreamFormatError("invalid profile FName FString encoding") from exc
    if not text.endswith("\0") or "\0" in text[:-1]:
        raise StreamFormatError("invalid profile FName FString terminator")
    text = text[:-1]
    # FNameHelper::ParseNumber in Core/Private/UObject/UnrealNames.cpp.
    base, sep, digits = text.rpartition("_")
    if (sep and 0 < len(digits) <= 10 and digits.isascii() and digits.isdigit()
            and (len(digits) == 1 or digits[0] != "0") and int(digits) < 0x7fffffff):
        number = int(digits) + 1
    else:
        base, number = text, 0
    if not base or len(base.encode("utf-16-le")) // 2 >= 1024:
        raise StreamFormatError("invalid profile FName base length")
    return text, base, number


@dataclass
class SkinWeightProfileEntry:
    name_raw: bytes
    value: SkinWeightProfileValue
    name_mode: str = "package"

    @property
    def name_words(self) -> tuple[int, int] | None:
        """Package name index and internal number. Memory keys carry no index."""
        _check_name_mode(self.name_mode)
        if self.name_mode == "memory":
            return None
        if len(self.name_raw) != 8:
            raise StreamFormatError("SkinWeightProfile outer FName must be 8 bytes")
        return struct.unpack("<II", self.name_raw)

    @property
    def name_text(self) -> str | None:
        """Exact FName::ToString text, if archived."""
        _check_name_mode(self.name_mode)
        return _memory_name(self.name_raw)[0] if self.name_mode == "memory" else None

    @property
    def name_identity(self) -> tuple[int | str, int]:
        """Package index or memory base spelling, followed by internal number."""
        words = self.name_words
        if words is not None:
            return words
        _, base, number = _memory_name(self.name_raw)
        return base, number

    def encode(self) -> bytes:
        # Validate again after edits. Never transcode a key implicitly.
        _ = self.name_identity
        return self.name_raw + self.value.encode()


@dataclass
class SkinWeightProfilesData:
    count_raw: bytes
    entries: tuple[SkinWeightProfileEntry, ...]

    @property
    def count(self) -> int:
        if len(self.count_raw) != 4:
            raise StreamFormatError("SkinWeightProfilesData count must be 4 bytes")
        return struct.unpack("<i", self.count_raw)[0]

    def encode(self) -> bytes:
        count = self.count
        if count < 0 or count != len(self.entries):
            raise StreamFormatError("SkinWeightProfilesData count/entries mismatch")
        if any(entry.name_mode != self.entries[0].name_mode for entry in self.entries):
            raise StreamFormatError("mixed profile FName archive modes")
        return self.count_raw + b"".join(entry.encode() for entry in self.entries)


@dataclass
class StreamedLOD:
    strip_flags: bytes
    main_indices: IndexBuffer
    position_metadata: bytes
    positions: Buffer
    static_strip_flags: bytes
    static_metadata: bytes
    tangents: Buffer
    texcoords: Buffer
    skin_strip_flags: bytes
    skin_metadata: bytes
    weights: Buffer
    lookup_strip_flags: bytes
    lookup_count_raw: bytes
    lookup: Buffer | None
    color_strip_flags: bytes
    color_metadata: bytes
    color: Buffer | None
    adjacency: IndexBuffer | None
    cloth: ClothBuffer | None
    skin_weight_profiles: SkinWeightProfilesData
    ray_tracing: Buffer
    trailing: bytes = b""
    # A disabled optional wrapper still archives its two strip bytes.  Keep
    # them here when this low-level parser is used directly; the full codec
    # has the same preservation field on its wrapper subclass.
    disabled_cloth_flags: bytes = b""

    @property
    def profile_map_count_raw(self) -> bytes:
        """Compatibility view for callers that only need the empty-map count."""
        return self.skin_weight_profiles.count_raw

    @property
    def profile_map(self) -> SkinWeightProfilesData:
        return self.skin_weight_profiles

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
            out += self.color_strip_flags
            if len(self.color_metadata) != 8:
                raise StreamFormatError("ColorVertexBuffer metadata must be 8 bytes")
            if struct.unpack("<ii", self.color_metadata) != (self.color.stride, self.color.count):
                raise StreamFormatError(
                    "ColorVertexBuffer metadata disagrees with decoded resource-array metadata"
                )
            out += self.color_metadata
            out += self.color.encode()
        if self.adjacency is not None:
            out += self.adjacency.encode()
        if self.cloth is not None:
            out += self.cloth.encode()
        elif self.disabled_cloth_flags:
            if len(self.disabled_cloth_flags) != 2:
                raise StreamFormatError("ClothVertexBuffer: disabled wrapper flags must be 2 bytes")
            out += self.disabled_cloth_flags
        out += self.skin_weight_profiles.encode()
        out += self.ray_tracing.encode()
        out += self.trailing
        return bytes(out)


class _Cursor:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int, label: str) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise StreamFormatError(f"truncated {label} at stream+0x{self.pos:X}")
        b = self.data[self.pos:self.pos + n]
        self.pos += n
        return b

    def u8(self, label: str) -> int:
        return self.take(1, label)[0]

    def i32(self, label: str) -> int:
        return struct.unpack("<i", self.take(4, label))[0]

    def u32(self, label: str) -> int:
        return struct.unpack("<I", self.take(4, label))[0]

    def tarray(self, label: str, stride: int | None = None) -> Buffer:
        header_at = self.pos
        archived_stride = self.i32(label + ".Stride")
        count = self.i32(label + ".Num")
        if archived_stride < 0 or count < 0:
            raise StreamFormatError(f"negative {label} stride/count")
        if stride is not None and archived_stride != stride:
            raise StreamFormatError(f"{label}: archived stride {archived_stride}, expected {stride}")
        payload = self.take(archived_stride * count, label + ".Data")
        return Buffer(label, self.data[header_at:header_at + 8], archived_stride, count, payload)

    def raw_array(self, label: str, element_size: int) -> RawArray:
        count_at = self.pos
        count_raw = self.take(4, label + ".Num")
        count = struct.unpack("<i", count_raw)[0]
        if count < 0 or element_size < 0:
            raise StreamFormatError(f"{label}: negative count/element size")
        payload = self.take(count * element_size, label + ".Data")
        return RawArray(label, self.data[count_at:count_at + 4], count, element_size, payload)

    def index_buffer(self, label: str, expected_count: int | None) -> IndexBuffer:
        width = self.u8(label + ".DataTypeSize")
        element_size = self.i32(label + ".ElementSize")
        count = self.i32(label + ".Num")
        if width not in (2, 4) or element_size != width or count < 0:
            raise StreamFormatError(f"{label}: invalid archived index metadata ({width}, {element_size}, {count})")
        if expected_count is not None and count != expected_count:
            raise StreamFormatError(f"{label}: count {count} disagrees with availability count {expected_count}")
        payload = self.take(count * element_size, label + ".Indices")
        return IndexBuffer(label, width, element_size, count, payload)


def parse_skin_weight_profiles(
    c: _Cursor, *, stream_profile_name_mode: str = "package",
) -> SkinWeightProfilesData:
    """Read one bounded profile map using the caller's archive contract.

    Package FNames are two uint32 words. A memory archive serializes the
    display spelling as an FString. Both can be exactly eight bytes long.
    """
    _check_name_mode(stream_profile_name_mode)
    count_raw = c.take(4, "SkinWeightProfilesData.Num")
    count = struct.unpack("<i", count_raw)[0]
    if count < 0:
        raise StreamFormatError("negative skin weight profile map count")
    profiles = []
    for i in range(count):
        label = f"SkinWeightProfilesData[{i}]"
        if stream_profile_name_mode == "memory":
            prefix = c.take(4, label + ".FName.Num")
            size = _memory_name_size(struct.unpack("<i", prefix)[0])
            name = prefix + c.take(size, label + ".FName.Data")
            _memory_name(name)
        else:
            name = c.take(8, label + ".FName")
        ids = c.raw_array(label + ".ValueArray0", 1)
        weights = c.raw_array(label + ".ValueArray10", 1)
        scalar = c.take(1, label + ".Scalar70")
        raw = c.take(4, label + ".Map20.Num")
        n = struct.unpack("<i", raw)[0]
        if n < 0:
            raise StreamFormatError(f"{label}.Map20: negative count")
        pairs = tuple(ProfileMapEntry(c.take(4, f"{label}.Map20[{j}].Key"),
                                      c.take(4, f"{label}.Map20[{j}].Value"))
                      for j in range(n))
        value = SkinWeightProfileValue(ids, weights, ProfileMap(raw, pairs), scalar)
        profiles.append(SkinWeightProfileEntry(name, value, stream_profile_name_mode))
    return SkinWeightProfilesData(count_raw, tuple(profiles))


def _parse_streamed_data_once(
    data: bytes,
    *,
    main_index_count: int,
    position_count: int,
    adjacency_count: int | None,
    adjacency_stripped: bool,
    has_vertex_colors: bool,
    animation_object_version: int = 5,
    color_strip_flags_width: int = 0,
    has_cloth: bool = False,
    cloth_payload_variant: str | None = None,
    cloth_archive_byte: int | None = None,
    skin_weight_stride: int | None = None,
    color_count: int | None = None,
    allow_trailing: bool = False,
    stream_profile_name_mode: str = "package",
    counting_memory: bool = False,
) -> StreamedLOD:
    """Parse one exact `SerializeStreamedData` span.

    Counts/strides come from each serialized TArray header; outer availability
    values are supplied independently and cross-checked. Conditional calls
    mirror `SkeletalMeshLODRenderData.cpp`: vertex colors, adjacency, cloth.
    """
    c = _Cursor(data)

    def retained_flags(label: str, width: int = 2) -> bytes:
        flags = c.take(width, label)
        if flags and flags[0] & 2 and not counting_memory:
            raise StreamFormatError(f"{label}: server strip forbids a retained resource")
        return flags

    strip = retained_flags("FStripDataFlags")
    main = c.index_buffer("MultiSizeIndexContainer", main_index_count)

    pmeta_at = c.pos
    pstride = c.i32("PositionVertexBuffer.Stride")
    pcount = c.i32("PositionVertexBuffer.NumVertices")
    if pstride != 12 or pcount != position_count:
        raise StreamFormatError(f"Position metadata ({pstride},{pcount}) disagrees with schema/count {position_count}")
    pmeta = data[pmeta_at:c.pos]
    positions = c.tarray("PositionVertexBuffer.VertexData", 12)
    if positions.count != position_count:
        raise StreamFormatError("Position resource-array count disagrees with metadata")

    static_strip = retained_flags("StaticMeshVertexBuffer.FStripDataFlags")
    smeta_at = c.pos
    ntex = c.i32("StaticMeshVertexBuffer.NumTexCoords")
    nverts = c.i32("StaticMeshVertexBuffer.NumVertices")
    full_uv = c.u32("StaticMeshVertexBuffer.bUseFullPrecisionUVs")
    high_tangent = c.u32("StaticMeshVertexBuffer.bUseHighPrecisionTangentBasis")
    if nverts != position_count or ntex < 1 or full_uv not in (0, 1) or high_tangent not in (0, 1):
        raise StreamFormatError("invalid StaticMeshVertexBuffer metadata")
    smeta = data[smeta_at:c.pos]
    tangents = c.tarray("StaticMeshVertexBuffer.Tangents", 8 if not high_tangent else 16)
    texcoords = c.tarray("StaticMeshVertexBuffer.TexCoordData", (8 if full_uv else 4) * ntex)
    if tangents.count != position_count or texcoords.count != position_count:
        raise StreamFormatError("static vertex resource arrays disagree with vertex count")

    skin_strip = retained_flags("SkinWeightVertexBuffer.FStripDataFlags")
    skin_meta_at = c.pos
    skin_values = [c.u32("SkinWeightVertexBuffer metadata") for _ in range(5)]
    skin_meta = data[skin_meta_at:c.pos]
    variable, max_influences, num_bones, skin_vertices, use16 = skin_values
    if skin_vertices != position_count or variable not in (0, 1) or use16 not in (0, 1):
        raise StreamFormatError("invalid SkinWeightVertexBuffer metadata")
    if skin_weight_stride not in (1, 4):
        raise StreamFormatError(
            "SkinWeightVertexBuffer.WeightData requires an explicit 1-byte fixture "
            "or 4-byte resource stride profile"
        )
    weights = c.tarray("SkinWeightVertexBuffer.WeightData", skin_weight_stride)

    lookup_strip = b""
    lookup_count_raw = b""
    lookup = None
    if animation_object_version >= 5:
        lookup_strip = retained_flags("SkinWeightVertexBuffer.Lookup.FStripDataFlags")
        lookup_at = c.pos
        lookup_count = c.i32("SkinWeightVertexBuffer.Lookup.NumVertices")
        lookup_count_raw = data[lookup_at:c.pos]
        lookup = c.tarray("SkinWeightVertexBuffer.Lookup.Data", 4)
        if lookup_count < 0 or lookup.count != lookup_count:
            raise StreamFormatError("invalid skin lookup array")

    # ColorVertexBuffer is conditional on the owner flag; its version-gated
    # FStripDataFlags transfer precedes its metadata and resource-array data.
    color = None
    color_strip_flags = b""
    color_metadata = b""
    if has_vertex_colors:
        if color_strip_flags_width not in (0, 2):
            raise StreamFormatError("ColorVertexBuffer strip-flag width must be 0 or 2")
        color_strip_flags = retained_flags("ColorVertexBuffer.FStripDataFlags", color_strip_flags_width)
        color_metadata_at = c.pos
        color_stride = c.i32("ColorVertexBuffer.Stride")
        color_vertices = c.i32("ColorVertexBuffer.NumVertices")
        if color_stride != 4 or color_vertices < 0:
            raise StreamFormatError("invalid ColorVertexBuffer metadata")
        color_metadata = data[color_metadata_at:c.pos]
        color = c.tarray("ColorVertexBuffer.ColorData", 4)
        if color.count != color_vertices:
            raise StreamFormatError("ColorVertexBuffer resource-array count disagrees with metadata")
        if color_count is not None and color.count != color_count:
            raise StreamFormatError("ColorVertexBuffer count disagrees with availability metadata")
    adjacency = None
    if not adjacency_stripped:
        adjacency = c.index_buffer("AdjacencyMultiSizeIndexContainer", adjacency_count)
    cloth = None
    disabled_cloth_flags = b""
    if has_cloth:
        cloth_strip = c.take(2, "ClothVertexBuffer.FStripDataFlags")
        if cloth_payload_variant is not None and cloth_payload_variant not in ("resource", "fallback"):
            raise StreamFormatError(f"unsupported ClothVertexBuffer payload variant: {cloth_payload_variant!r}")
        if _cloth_wrapper_enabled(cloth_strip, cloth_archive_byte):
            if cloth_payload_variant is None:
                raise StreamFormatError(
                    "active ClothVertexBuffer data requires an explicit resource/fallback wire mode"
                )
            if cloth_payload_variant == "resource":
                resource = c.tarray("ClothVertexBuffer.ResourceData", 64)
                fallback = None
            else:
                resource = None
                fallback = c.raw_array("ClothVertexBuffer.FallbackData", 64)
            mapping = c.raw_array("ClothIndexMapping", 8)
            cloth = ClothBuffer(cloth_strip, resource, fallback, mapping)
        else:
            disabled_cloth_flags = cloth_strip

    profile_data = parse_skin_weight_profiles(c, stream_profile_name_mode=stream_profile_name_mode)
    ray_at = c.pos
    ray_count = c.i32("RayTracingData.Num")
    if ray_count < 0:
        raise StreamFormatError("negative ray-tracing data count")
    ray = Buffer("RayTracingData", data[ray_at:c.pos], 1, ray_count,
                 c.take(ray_count, "RayTracingData.Data"))
    trailing = c.take(len(data) - c.pos, "SerializeStreamedData trailing bytes")
    if trailing and not allow_trailing:
        raise StreamFormatError(f"{len(trailing)} unparsed bytes remain in streamed-data span")
    result = StreamedLOD(strip, main, pmeta, positions, static_strip, smeta,
                         tangents, texcoords, skin_strip, skin_meta, weights,
                         lookup_strip, lookup_count_raw, lookup, color_strip_flags, color_metadata, color, adjacency,
                         cloth, profile_data, ray, trailing,
                         disabled_cloth_flags=disabled_cloth_flags)
    if result.encode() != data:
        raise StreamFormatError("parsed records do not reassemble to the original stream")
    return result


def parse_streamed_data(
    data: bytes,
    *,
    main_index_count: int,
    position_count: int,
    adjacency_count: int | None,
    adjacency_stripped: bool,
    has_vertex_colors: bool | None = False,
    animation_object_version: int = 5,
    color_strip_flags_width: int | None = 0,
    has_cloth: bool = False,
    cloth_payload_variant: str | None = None,
    cloth_archive_byte: int | None = None,
    skin_weight_stride: int | None = None,
    color_count: int | None = None,
    allow_trailing: bool = False,
    stream_profile_name_mode: str = "package",
    counting_memory: bool = False,
) -> StreamedLOD:
    """Parse a bounded stream, deriving omitted branch gates structurally.

    The candidate set is intentionally limited to the audited UE wire forms.
    Each successful candidate must reproduce the complete input span, so a
    coincidental prefix cannot select a gate.  Availability metadata should be
    supplied by the full mesh codec when it exists; this worker accepts the
    same bounded structural candidates for direct callers. This entry point
    decodes retained resources. Only an explicit counting archive can keep
    static, skin, lookup or color arrays under a server strip flag. Cloth
    has its own explicit signed archive-byte predicate.
    """
    _check_name_mode(stream_profile_name_mode)
    if type(counting_memory) is not bool:
        raise StreamFormatError("counting_memory must be a bool")
    owners = (has_vertex_colors,) if has_vertex_colors is not None else (False, True)
    widths = (color_strip_flags_width,) if color_strip_flags_width is not None else (0, 2)
    skins = (skin_weight_stride,) if skin_weight_stride is not None else (1, 4)
    variants = ((cloth_payload_variant,) if cloth_payload_variant is not None
                else (("resource", "fallback") if has_cloth else (None,)))
    candidates: dict[bytes, StreamedLOD] = {}
    errors: list[str] = []
    for owner in owners:
        for width in widths if owner else (0,):
            for skin in skins:
                for variant in variants:
                    try:
                        parsed = _parse_streamed_data_once(
                            data,
                            main_index_count=main_index_count,
                            position_count=position_count,
                            adjacency_count=adjacency_count,
                            adjacency_stripped=adjacency_stripped,
                            has_vertex_colors=bool(owner),
                            animation_object_version=animation_object_version,
                            color_strip_flags_width=width,
                            has_cloth=has_cloth,
                            cloth_payload_variant=variant,
                            cloth_archive_byte=cloth_archive_byte,
                            skin_weight_stride=skin,
                            color_count=color_count,
                            allow_trailing=allow_trailing,
                            stream_profile_name_mode=stream_profile_name_mode,
                            counting_memory=counting_memory,
                        )
                    except StreamFormatError as exc:
                        errors.append(str(exc))
                        continue
                    if parsed.encode() == data:
                        candidates.setdefault(parsed.encode(), parsed)
    if len(candidates) == 1:
        return next(iter(candidates.values()))
    if not candidates:
        detail = errors[-1] if errors else "no structural candidate"
        raise StreamFormatError(f"stream gates could not be derived: {detail}")
    raise StreamFormatError("stream gates are structurally ambiguous")


def _cloth_wrapper_enabled(strip_flags: bytes, archive_byte: int | None) -> bool:
    """Apply the saved ClothVertexBuffer wrapper predicate exactly.

    The archive byte is a byte on the wire but is consumed as a signed int8
    by the verified branch.  Accept either its raw 0..255 representation or
    an already sign-extended -128..127 value, and never treat a positive
    value such as 1 as reopening the strip-bit gate.
    """
    if len(strip_flags) != 2:
        raise StreamFormatError("ClothVertexBuffer: wrapper strip flags must be 2 bytes")
    if strip_flags[0] & 0x2 == 0:
        return True
    if archive_byte is None:
        raise StreamFormatError(
            "ClothVertexBuffer payload gate is ambiguous without the verified archive byte"
        )
    if isinstance(archive_byte, bool) or not isinstance(archive_byte, int) or not -128 <= archive_byte <= 0xFF:
        raise StreamFormatError("ClothVertexBuffer archive byte must be a signed int8 or raw uint8")
    signed = archive_byte if archive_byte < 0 else archive_byte - 0x100 if archive_byte >= 0x80 else archive_byte
    return signed < 0

