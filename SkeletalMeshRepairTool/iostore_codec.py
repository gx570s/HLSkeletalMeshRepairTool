"""Small, deterministic UE 4.27 IoStore TOC/UCAS codec.

The implementation is intentionally limited to the sequential, unsigned
container layout used by the staged UE 4.27 sources.  Directory-index and
signature regions are retained as bytes; the directory index also has a
bounded read-only decoder, while signatures are rejected on mutation because
a Python signer is not part of this scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import ctypes
import hashlib
import os
from pathlib import Path
import struct
import sys
from typing import Any, Iterable, Mapping, Optional, Sequence, Union
import zlib

import hlmesh_visibility as visibility


APP_DIR = Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
MAGIC = b"-==--==--==--==-"
HEADER_SIZE = 144
CHUNK_ID_SIZE = 12
OFFSET_LENGTH_SIZE = 10
COMPRESSION_BLOCK_SIZE = 12
CHUNK_META_SIZE = 33
METHOD_NAME_LENGTH = 32
FSHA_HASH_SIZE = 20
FLAG_COMPRESSED = 1
FLAG_MEMORY_MAPPED = 2
CONTAINER_COMPRESSED = 1
CONTAINER_ENCRYPTED = 2
CONTAINER_SIGNED = 4
CONTAINER_INDEXED = 8


class IoStoreError(ValueError):
    """Malformed or unsupported IoStore data."""


class IoStoreCompressionError(IoStoreError):
    """A block cannot be decoded or encoded by the available codecs."""


class IoStoreMeshMigrationError(IoStoreError):
    """Mesh discovery or migration could not be completed safely."""


IO_DIRECTORY_INVALID_HANDLE = 0xFFFFFFFF
IO_DIRECTORY_ENTRY_SIZE = 16
IO_FILE_ENTRY_SIZE = 12


@dataclass(frozen=True)
class IoDirectoryIndexEntry:
    """One UE ``FIoDirectoryIndexEntry`` record."""

    name: int
    first_child_entry: int
    next_sibling_entry: int
    first_file_entry: int


@dataclass(frozen=True)
class IoFileIndexEntry:
    """One UE ``FIoFileIndexEntry`` record."""

    name: int
    next_file_entry: int
    user_data: int


@dataclass(frozen=True)
class IoDirectoryFile:
    """A directory-index file path and its TOC entry index."""

    path: str
    toc_entry_index: int


@dataclass(frozen=True)
class IoDirectoryIndex:
    """Decoded UE 4.27 ``FIoDirectoryIndexResource``.

    The reader follows the same root/child/sibling/file links exposed by
    ``FIoDirectoryIndexReader`` in the UE public IoDispatcher API.  Counts,
    string lengths, handles, and linked-list traversal are all bounded before
    any data is indexed.
    """

    mount_point: str
    directory_entries: tuple[IoDirectoryIndexEntry, ...]
    file_entries: tuple[IoFileIndexEntry, ...]
    string_table: tuple[str, ...]

    @classmethod
    def parse(
        cls,
        data: bytes,
        *,
        toc_entry_count: Optional[int] = None,
    ) -> "IoDirectoryIndex":
        cursor = _DirectoryCursor(data)
        mount_point = cursor.fstring("mount point")
        directory_count = cursor.count("directory entry")
        cursor.require_table(directory_count, IO_DIRECTORY_ENTRY_SIZE, "directory entries")
        directories = tuple(
            IoDirectoryIndexEntry(*cursor.unpack("<IIII", "directory entry"))
            for _ in range(directory_count)
        )

        file_count = cursor.count("file entry")
        cursor.require_table(file_count, IO_FILE_ENTRY_SIZE, "file entries")
        files = tuple(
            IoFileIndexEntry(*cursor.unpack("<III", "file entry"))
            for _ in range(file_count)
        )

        string_count = cursor.count("string table entry")
        strings = tuple(cursor.fstring("string table entry") for _ in range(string_count))
        cursor.require_end("directory index")

        def check_handle(value: int, limit: int, label: str) -> None:
            if value != IO_DIRECTORY_INVALID_HANDLE and not 0 <= value < limit:
                raise IoStoreError(
                    f"directory index {label} handle {value} is outside 0..{max(limit - 1, -1)}"
                )

        for index, entry in enumerate(directories):
            check_handle(entry.name, string_count, f"directory {index} name")
            check_handle(entry.first_child_entry, directory_count, f"directory {index} child")
            check_handle(entry.next_sibling_entry, directory_count, f"directory {index} sibling")
            check_handle(entry.first_file_entry, file_count, f"directory {index} file")
        for index, entry in enumerate(files):
            check_handle(entry.name, string_count, f"file {index} name")
            check_handle(entry.next_file_entry, file_count, f"file {index} next")
            if toc_entry_count is not None and not 0 <= entry.user_data < toc_entry_count:
                raise IoStoreError(
                    f"directory index file {index} user-data TOC index {entry.user_data} "
                    f"is outside 0..{max(toc_entry_count - 1, -1)}"
                )
        if file_count and not directory_count:
            raise IoStoreError("directory index has files but no root directory")
        return cls(mount_point, directories, files, strings)

    def files(self) -> tuple[IoDirectoryFile, ...]:
        """Return every reachable indexed file in deterministic traversal order."""
        if not self.directory_entries:
            return ()
        output: list[IoDirectoryFile] = []
        visited_directories: set[int] = set()
        visited_files: set[int] = set()
        pending: list[tuple[int, str]] = [(0, self.mount_point)]
        while pending:
            directory_index, parent_path = pending.pop()
            if directory_index in visited_directories:
                raise IoStoreError(f"directory index cycle or duplicate visit at directory {directory_index}")
            visited_directories.add(directory_index)
            directory = self.directory_entries[directory_index]
            directory_path = parent_path
            if directory.name != IO_DIRECTORY_INVALID_HANDLE:
                directory_path = _join_directory_path(
                    parent_path, self.string_table[directory.name]
                )

            sibling = directory.next_sibling_entry
            if sibling != IO_DIRECTORY_INVALID_HANDLE:
                pending.append((sibling, parent_path))
            child = directory.first_child_entry
            if child != IO_DIRECTORY_INVALID_HANDLE:
                pending.append((child, directory_path))

            file_index = directory.first_file_entry
            while file_index != IO_DIRECTORY_INVALID_HANDLE:
                if file_index in visited_files:
                    raise IoStoreError(f"file index cycle or duplicate visit at file {file_index}")
                visited_files.add(file_index)
                file_entry = self.file_entries[file_index]
                output.append(
                    IoDirectoryFile(
                        _join_file_path(directory_path, self.string_table[file_entry.name]),
                        file_entry.user_data,
                    )
                )
                file_index = file_entry.next_file_entry
        return tuple(output)


class _DirectoryCursor:
    """Small bounded reader for the serialized directory-index resource."""

    def __init__(self, data: bytes):
        self.data = bytes(data)
        self.pos = 0

    def take(self, size: int, label: str) -> bytes:
        if size < 0 or self.pos + size > len(self.data):
            raise IoStoreError(
                f"truncated {label}: need {size} bytes at {self.pos}, "
                f"directory index length is {len(self.data)}"
            )
        result = self.data[self.pos : self.pos + size]
        self.pos += size
        return result

    def unpack(self, format_string: str, label: str) -> tuple[int, ...]:
        size = struct.calcsize(format_string)
        return struct.unpack(format_string, self.take(size, label))

    def count(self, label: str) -> int:
        (count,) = self.unpack("<i", f"{label} count")
        if count < 0:
            raise IoStoreError(f"negative {label} count: {count}")
        return count

    def require_table(self, count: int, item_size: int, label: str) -> None:
        if count > (len(self.data) - self.pos) // item_size:
            raise IoStoreError(f"{label} count exceeds directory-index bounds: {count}")

    def fstring(self, label: str) -> str:
        (serialized_length,) = self.unpack("<i", f"{label} length")
        if serialized_length == 0:
            return ""
        if serialized_length == -(1 << 31):
            raise IoStoreError(f"{label} length is not representable")
        if serialized_length > 0:
            raw = self.take(serialized_length, label)
            if not raw.endswith(b"\0"):
                raise IoStoreError(f"{label} UTF-8 string is missing its terminator")
            raw = raw[:-1]
            try:
                return raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise IoStoreError(f"{label} is not valid UTF-8") from exc
        raw = self.take((-serialized_length) * 2, label)
        if not raw.endswith(b"\0\0"):
            raise IoStoreError(f"{label} UTF-16LE string is missing its terminator")
        raw = raw[:-2]
        try:
            return raw.decode("utf-16-le")
        except UnicodeDecodeError as exc:
            raise IoStoreError(f"{label} is not valid UTF-16LE") from exc

    def require_end(self, label: str) -> None:
        if self.pos != len(self.data):
            raise IoStoreError(
                f"unparsed {label} tail of {len(self.data) - self.pos} bytes remains"
            )


def _join_directory_path(parent: str, name: str) -> str:
    if not name:
        return parent
    if not parent:
        return name
    return parent.rstrip("/\\") + "/" + name.strip("/\\") + "/"


def _join_file_path(parent: str, name: str) -> str:
    if not parent:
        return name
    return parent.rstrip("/\\") + "/" + name.lstrip("/\\")


class _Cursor:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, size: int, label: str) -> bytes:
        if size < 0 or self.pos + size > len(self.data):
            raise IoStoreError(
                f"truncated {label}: need {size} bytes at {self.pos}, "
                f"TOC length is {len(self.data)}"
            )
        result = self.data[self.pos : self.pos + size]
        self.pos += size
        return result


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _get_u40_be(data: bytes) -> int:
    return int.from_bytes(data, "big")


def _put_u40_be(value: int) -> bytes:
    if not 0 <= value < (1 << 40):
        raise IoStoreError(f"packed offset/length is outside 40 bits: {value}")
    return value.to_bytes(5, "big")


def _get_u40_le(data: bytes) -> int:
    return int.from_bytes(data, "little")


def _put_u40_le(value: int) -> bytes:
    if not 0 <= value < (1 << 40):
        raise IoStoreError(f"compression offset is outside 40 bits: {value}")
    return value.to_bytes(5, "little")


def _normalize_method(method: str) -> str:
    value = method.strip().lower()
    if value in ("", "none", "uncompressed"):
        return "none"
    if value in ("zlib", "deflate"):
        return "zlib"
    return value


@dataclass(frozen=True)
class IoStoreHeader:
    magic: bytes = MAGIC
    version: int = 3
    reserved0: int = 0
    reserved1: int = 0
    toc_header_size: int = HEADER_SIZE
    toc_entry_count: int = 0
    toc_compressed_block_entry_count: int = 0
    toc_compressed_block_entry_size: int = COMPRESSION_BLOCK_SIZE
    compression_method_name_count: int = 0
    compression_method_name_length: int = METHOD_NAME_LENGTH
    compression_block_size: int = 65536
    directory_index_size: int = 0
    partition_count: int = 1
    container_id: int = 0xFFFFFFFFFFFFFFFF
    encryption_key_guid: bytes = b"\0" * 16
    container_flags: int = 0
    reserved3: int = 0
    reserved4: int = 0
    reserved5: int = 0
    partition_size: int = 0xFFFFFFFFFFFFFFFF
    reserved6: tuple[int, ...] = (0, 0, 0, 0, 0, 0)

    @classmethod
    def parse(cls, data: bytes) -> "IoStoreHeader":
        if len(data) < HEADER_SIZE:
            raise IoStoreError(f"TOC is shorter than the 144-byte header: {len(data)}")
        fields = struct.unpack_from("<16sBBH9IQ16sBBHIQ6Q", data, 0)
        header = cls(*fields[:20], tuple(fields[20:]))
        if header.magic != MAGIC:
            raise IoStoreError(f"TOC magic mismatch: {header.magic!r}")
        if header.toc_header_size != HEADER_SIZE:
            raise IoStoreError(f"TOC header size is {header.toc_header_size}, expected {HEADER_SIZE}")
        if header.version < 2 or header.version > 3:
            raise IoStoreError(f"unsupported UE 4.27 TOC version: {header.version}")
        if header.toc_compressed_block_entry_size != COMPRESSION_BLOCK_SIZE:
            raise IoStoreError(
                "TOC compressed block entry size is "
                f"{header.toc_compressed_block_entry_size}, expected {COMPRESSION_BLOCK_SIZE}"
            )
        if header.compression_method_name_length != METHOD_NAME_LENGTH:
            raise IoStoreError(
                "unsupported compression method name width: "
                f"{header.compression_method_name_length}"
            )
        if header.compression_block_size <= 0:
            raise IoStoreError("compression block size must be positive")
        if header.partition_count > 1:
            raise IoStoreError(
                "unsupported IoStore partition_count > 1: "
                f"{header.partition_count}"
            )
        if len(header.reserved6) != 6:
            raise IoStoreError("malformed reserved header tail")
        return header

    def encode(self) -> bytes:
        if self.magic != MAGIC:
            raise IoStoreError("cannot encode a TOC with a non-UE magic")
        if self.toc_header_size != HEADER_SIZE:
            raise IoStoreError("TOC header size must be 144")
        if self.compression_method_name_length != METHOD_NAME_LENGTH:
            raise IoStoreError(
                "unsupported compression method name width: "
                f"{self.compression_method_name_length}"
            )
        if self.partition_count > 1:
            raise IoStoreError(
                "unsupported IoStore partition_count > 1: "
                f"{self.partition_count}"
            )
        if len(self.encryption_key_guid) != 16 or len(self.reserved6) != 6:
            raise IoStoreError("invalid GUID or reserved header field width")
        return struct.pack(
            "<16sBBH9IQ16sBBHIQ6Q",
            self.magic,
            self.version,
            self.reserved0,
            self.reserved1,
            self.toc_header_size,
            self.toc_entry_count,
            self.toc_compressed_block_entry_count,
            self.toc_compressed_block_entry_size,
            self.compression_method_name_count,
            self.compression_method_name_length,
            self.compression_block_size,
            self.directory_index_size,
            self.partition_count,
            self.container_id,
            self.encryption_key_guid,
            self.container_flags,
            self.reserved3,
            self.reserved4,
            self.reserved5,
            self.partition_size,
            *self.reserved6,
        )


@dataclass
class ChunkOffsetLength:
    offset: int
    length: int
    raw: Optional[bytes] = None

    @classmethod
    def parse(cls, data: bytes) -> "ChunkOffsetLength":
        if len(data) != OFFSET_LENGTH_SIZE:
            raise IoStoreError("chunk offset/length must be 10 bytes")
        return cls(_get_u40_be(data[:5]), _get_u40_be(data[5:]), data)

    def encode(self) -> bytes:
        return _put_u40_be(self.offset) + _put_u40_be(self.length)


@dataclass
class CompressionBlock:
    offset: int
    compressed_size: int
    uncompressed_size: int
    compression_method_index: int
    raw: Optional[bytes] = None

    @classmethod
    def parse(cls, data: bytes) -> "CompressionBlock":
        if len(data) != COMPRESSION_BLOCK_SIZE:
            raise IoStoreError("compression block entry must be 12 bytes")
        return cls(
            _get_u40_le(data[:5]),
            int.from_bytes(data[5:8], "little"),
            int.from_bytes(data[8:11], "little"),
            data[11],
            data,
        )

    def encode(self) -> bytes:
        if not 0 <= self.compressed_size < (1 << 24):
            raise IoStoreError("compressed block size does not fit 24 bits")
        if not 0 <= self.uncompressed_size < (1 << 24):
            raise IoStoreError("uncompressed block size does not fit 24 bits")
        if not 0 <= self.compression_method_index < 256:
            raise IoStoreError("compression method index does not fit in one byte")
        return (
            _put_u40_le(self.offset)
            + self.compressed_size.to_bytes(3, "little")
            + self.uncompressed_size.to_bytes(3, "little")
            + bytes((self.compression_method_index,))
        )


@dataclass
class ChunkMeta:
    chunk_hash: bytes
    flags: int
    raw: Optional[bytes] = None

    @classmethod
    def parse(cls, data: bytes) -> "ChunkMeta":
        if len(data) != CHUNK_META_SIZE:
            raise IoStoreError("chunk metadata must be 33 bytes")
        return cls(data[:32], data[32], data)

    def encode(self) -> bytes:
        if len(self.chunk_hash) != 32 or not 0 <= self.flags < 256:
            raise IoStoreError("invalid chunk metadata")
        return self.chunk_hash + bytes((self.flags,))


@dataclass
class IoStoreChunk:
    chunk_id: bytes
    offset: int
    length: int
    meta: ChunkMeta
    index: int = 0

    def __post_init__(self) -> None:
        if len(self.chunk_id) != CHUNK_ID_SIZE:
            raise IoStoreError("chunk ID must be 12 bytes")
        if self.offset < 0 or self.length < 0:
            raise IoStoreError("chunk offset and length must be non-negative")


@dataclass(frozen=True)
class IoStoreMeshExport:
    """An automatically resolved skeletal-mesh export in an IoStore chunk."""

    chunk_index: int
    export_index: int
    chunk_id: bytes


class OodleCodec:
    """Oodle LZ codec loaded through the UE 4.27 C ABI.

    The signatures and defaults mirror the authorized UE 4.27
    ``OodleDataCompressionFormat.cpp`` caller and ``oodle2.h`` SDK header:
    ``OodleLZ_Decompress(compBuf, compBufSize, rawBuf, rawLen, ...)`` and
    ``OodleLZ_Compress(compressor, rawBuf, rawLen, compBuf, level, ...)``.
    """

    COMPRESSOR_KRAKEN = 8
    COMPRESSION_LEVEL_NORMAL = 4
    FALLBACK_COMPRESSED_BUFFER_SIZE = 65536

    def __init__(self, library: ctypes.CDLL):
        self.library = library
        try:
            self._decompress = library.OodleLZ_Decompress
        except AttributeError as exc:
            raise IoStoreCompressionError(
                "Oodle library does not export OodleLZ_Decompress"
            ) from exc
        self._decompress.restype = ctypes.c_int64
        self._decompress.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._compress = getattr(library, "OodleLZ_Compress", None)
        if self._compress is not None:
            self._compress.restype = ctypes.c_int64
            self._compress.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_int64,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int64,
            ]
        self._compressed_bound = getattr(
            library, "OodleLZ_GetCompressedBufferSizeNeeded", None
        )
        if self._compressed_bound is not None:
            self._compressed_bound.restype = ctypes.c_int64
            self._compressed_bound.argtypes = [ctypes.c_int, ctypes.c_int64]

    def decompress(self, data: bytes, expected_size: int) -> bytes:
        if expected_size < 0:
            raise IoStoreCompressionError("Oodle raw size must be non-negative")
        source = ctypes.create_string_buffer(data)
        target = ctypes.create_string_buffer(max(1, expected_size))
        result = self._decompress(
            ctypes.addressof(source), len(data),
            ctypes.addressof(target), expected_size,
            1, 1, 0, None, 0, None, None, None, 0, 0,
        )
        if result < 0 or result != expected_size:
            raise IoStoreCompressionError(
                f"Oodle decompression failed: returned {result}, expected {expected_size}"
            )
        return target.raw[:expected_size]

    def compress(
        self,
        data: bytes,
        *,
        compressor: int = COMPRESSOR_KRAKEN,
        level: int = COMPRESSION_LEVEL_NORMAL,
    ) -> bytes:
        """Compress one independent IoStore block with Oodle LZ."""
        if self._compress is None:
            raise IoStoreCompressionError(
                "Oodle library does not export OodleLZ_Compress"
            )
        raw = bytes(data)
        if self._compressed_bound is not None:
            bound = int(self._compressed_bound(compressor, len(raw)))
        else:
            # Oodle 2.x exports this function.  Keep a conservative fallback
            # for compatible DLLs that omit it rather than guessing a small
            # output buffer; the returned size is still bounds-checked.
            bound = max(
                self.FALLBACK_COMPRESSED_BUFFER_SIZE,
                len(raw) * 2 + self.FALLBACK_COMPRESSED_BUFFER_SIZE,
            )
        if bound <= 0:
            raise IoStoreCompressionError(
                f"Oodle returned an invalid compressed-buffer bound: {bound}"
            )
        source = ctypes.create_string_buffer(raw)
        target = ctypes.create_string_buffer(bound)
        result = self._compress(
            compressor,
            ctypes.addressof(source),
            len(raw),
            ctypes.addressof(target),
            level,
            None,
            None,
            None,
            None,
            0,
        )
        if result <= 0 or result > bound:
            raise IoStoreCompressionError(
                f"Oodle compression failed: returned {result}, buffer bound {bound}"
            )
        return target.raw[: int(result)]


def load_oodle(path: Optional[Union[str, Path]] = None) -> OodleCodec:
    """Load an Oodle DLL/shared object or fail with a clear message.

    A supplied directory is searched for ``oo2core_*_win64.dll``.  Without an
    explicit path, the current directory and the application directory are checked
    before the platform loader's normal search names.
    """
    names = (
        "oo2core_9_win64.dll",
        "oo2core_8_win64.dll",
        "oo2core_7_win64.dll",
        "liboo2corelinux64.so",
        "liboo2core.so",
    )
    roots = [Path.cwd(), APP_DIR]
    env_path = os.environ.get("HL_OODLE_DLL")
    if env_path:
        roots.extend(Path(item) for item in env_path.split(os.pathsep) if item)
    candidates: list[str] = []
    if path is not None:
        requested_input = Path(path).expanduser()
        requested = requested_input
        if not requested.is_absolute():
            requested = (Path.cwd() / requested).resolve()
        if requested.is_dir():
            candidates.extend(str(item) for item in sorted(requested.glob("oo2core_*_win64.dll")))
            candidates.extend(str(requested / name) for name in names)
        else:
            candidates.append(str(requested))
            if not requested_input.is_absolute():
                app_candidate = (APP_DIR / requested_input).resolve()
                if app_candidate != requested:
                    candidates.append(str(app_candidate))
    else:
        for root in roots:
            if root.is_file():
                candidates.append(str(root))
            elif root.is_dir():
                candidates.extend(str(item) for item in sorted(root.glob("oo2core_*_win64.dll")))
                candidates.extend(str(root / name) for name in names)
        candidates.extend(names)
    last_error: Optional[Exception] = None
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(candidate)
        if key in seen:
            continue
        seen.add(key)
        try:
            return OodleCodec(ctypes.CDLL(candidate))
        except (OSError, IoStoreCompressionError) as exc:
            last_error = exc
    raise IoStoreCompressionError(
        "Oodle compression is unavailable; provide the UE Oodle library path "
        "or install a compatible oo2core library"
    ) from last_error


def _compress(data: bytes, method: str, *, oodle: Optional[OodleCodec] = None) -> bytes:
    normalized = _normalize_method(method)
    if normalized == "none":
        return data
    if normalized == "zlib":
        return zlib.compress(data, level=9)
    if normalized.startswith("oodle"):
        if oodle is None:
            raise IoStoreCompressionError(
                f"compression method {method!r} requires Oodle for encoding"
            )
        return oodle.compress(data)
    raise IoStoreCompressionError(
        f"cannot encode compression method {method!r}; only None, zlib, and Oodle are available"
    )


def _encode_block(
    data: bytes, method: str, *, oodle: Optional[OodleCodec] = None
) -> tuple[bytes, str]:
    """Encode a block and apply UE's not-smaller-than-raw fallback."""
    encoded = _compress(data, method, oodle=oodle)
    if _normalize_method(method).startswith("oodle") and len(encoded) >= len(data):
        return data, "None"
    return encoded, method


@dataclass
class IoStoreContainer:
    """Parsed TOC plus its UCAS bytes and ordered chunk/block metadata."""

    header: IoStoreHeader
    chunks: list[IoStoreChunk]
    compression_blocks: list[CompressionBlock]
    compression_methods: tuple[str, ...]
    directory_index: bytes
    chunk_block_signatures: bytes
    chunk_block_signature_size: int
    ucas: bytes
    toc_tail: bytes = b""
    ucas_tail: bytes = b""
    oodle: Optional[OodleCodec] = field(default=None, repr=False)
    _raw_utoc: Optional[bytes] = field(default=None, repr=False)
    _original_chunk_bytes: dict[int, bytes] = field(default_factory=dict, repr=False)
    _replacements: dict[int, bytes] = field(default_factory=dict, repr=False)
    _visibility: bytes | None = field(default=None, repr=False)
    _mesh_options: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def parse(
        cls,
        utoc: bytes,
        ucas: bytes,
        *,
        oodle: Optional[OodleCodec] = None,
        companion: bytes | None = None,
        require_companion: bool = False,
        mesh_parse_options: Mapping[str, Any] | None = None,
    ) -> "IoStoreContainer":
        records = visibility.unpack_companion(
            companion, visibility.IOSTORE, utoc, ucas, required=require_companion
        )
        header = IoStoreHeader.parse(utoc[:HEADER_SIZE])
        if header.container_flags & CONTAINER_ENCRYPTED:
            raise IoStoreError(
                "encrypted IoStore containers are unsupported: "
                "decryption is not implemented"
            )
        cursor = _Cursor(utoc[HEADER_SIZE:])
        chunk_ids = [cursor.take(CHUNK_ID_SIZE, "chunk ID") for _ in range(header.toc_entry_count)]
        offset_lengths = [
            ChunkOffsetLength.parse(cursor.take(OFFSET_LENGTH_SIZE, "chunk offset/length"))
            for _ in range(header.toc_entry_count)
        ]
        blocks = [
            CompressionBlock.parse(cursor.take(COMPRESSION_BLOCK_SIZE, "compression block"))
            for _ in range(header.toc_compressed_block_entry_count)
        ]
        methods = ["None"]
        method_length = header.compression_method_name_length
        for _ in range(header.compression_method_name_count):
            raw_name = cursor.take(method_length, "compression method name")
            if b"\0" in raw_name:
                raw_name = raw_name.split(b"\0", 1)[0]
            try:
                methods.append(raw_name.decode("ascii"))
            except UnicodeDecodeError as exc:
                raise IoStoreError("compression method name is not ASCII") from exc

        signed_region = b""
        signature_size = 0
        if header.container_flags & CONTAINER_SIGNED:
            signature_size_bytes = cursor.take(4, "signature size")
            signature_size = int.from_bytes(signature_size_bytes, "little", signed=True)
            if signature_size < 0:
                raise IoStoreError("negative TOC signature size")
            # UE writes one int32 size, two RSA signatures of that size, then
            # one FSHAHash (20 bytes) for each compression block.
            signed_region = signature_size_bytes + cursor.take(signature_size * 2, "TOC signatures")
            signed_region += cursor.take(
                header.toc_compressed_block_entry_count * FSHA_HASH_SIZE,
                "block signatures",
            )

        directory_index = cursor.take(header.directory_index_size, "directory index")
        metas = [
            ChunkMeta.parse(cursor.take(CHUNK_META_SIZE, "chunk metadata"))
            for _ in range(header.toc_entry_count)
        ]
        remaining_toc = len(utoc) - HEADER_SIZE - cursor.pos
        if remaining_toc:
            raise IoStoreError(
                f"unparsed TOC tail of {remaining_toc} bytes remains after chunk metadata"
            )
        toc_tail = b""

        if header.container_flags & CONTAINER_INDEXED and header.directory_index_size == 0:
            # UE permits an indexed container with an empty index; retain it.
            pass
        if len(ucas) == 0 and blocks:
            raise IoStoreError("UCAS is empty but the TOC has compression blocks")
        for block_index, block in enumerate(blocks):
            end = block.offset + block.compressed_size
            if block_index and block.offset < blocks[block_index - 1].offset + blocks[block_index - 1].compressed_size:
                raise IoStoreError(f"compression block {block_index} overlaps its predecessor")
            if end > len(ucas):
                raise IoStoreError(
                    f"compression block {block_index} exceeds UCAS EOF: "
                    f"end {end}, length {len(ucas)}"
                )
            if block.compressed_size == 0 and block.uncompressed_size != 0:
                raise IoStoreError(f"compression block {block_index} has no compressed bytes")
            if block.compression_method_index >= len(methods):
                raise IoStoreError(
                    f"compression block {block_index} references method "
                    f"{block.compression_method_index}, only {len(methods)} methods exist"
                )
        max_ucas_end = max((b.offset + b.compressed_size for b in blocks), default=0)
        ucas_tail = ucas[max_ucas_end:]

        chunks = [
            IoStoreChunk(chunk_ids[i], offset_lengths[i].offset, offset_lengths[i].length, metas[i], i)
            for i in range(header.toc_entry_count)
        ]
        container = cls(
            header=header,
            chunks=chunks,
            compression_blocks=blocks,
            compression_methods=tuple(methods),
            directory_index=directory_index,
            chunk_block_signatures=signed_region,
            chunk_block_signature_size=signature_size,
            ucas=ucas,
            toc_tail=toc_tail,
            ucas_tail=ucas_tail,
            _raw_utoc=utoc,
            oodle=oodle,
        )
        # Decode once for deterministic bounds validation and to make the
        # untouched-chunk preservation contract explicit.
        for chunk in chunks:
            payload = container.read_chunk(chunk.index)
            if len(payload) != chunk.length:
                raise IoStoreError(
                    f"chunk {chunk.index} decoded to {len(payload)} bytes, expected {chunk.length}"
                )
            container._original_chunk_bytes[chunk.index] = payload
        container._mesh_options = cls._mesh_parse_options(mesh_parse_options)
        if records:
            container._validate_visibility(records)
            container._visibility = companion
        return container

    @classmethod
    def from_chunks(
        cls,
        chunks: Sequence[tuple[bytes, bytes]],
        *,
        compression_method: str = "None",
        compression_block_size: int = 65536,
        container_id: int = 0,
        directory_index: bytes = b"",
        container_flags: int = 0,
        oodle: Optional[OodleCodec] = None,
    ) -> "IoStoreContainer":
        if compression_block_size <= 0:
            raise IoStoreError("compression block size must be positive")
        if container_flags & CONTAINER_ENCRYPTED:
            raise IoStoreError(
                "encrypted IoStore containers are unsupported: "
                "decryption is not implemented"
            )
        method = "None" if _normalize_method(compression_method) == "none" else compression_method
        methods = ("None", method)
        if _normalize_method(method) == "none":
            methods = ("None",)
        logical_offset = 0
        entries: list[IoStoreChunk] = []
        payloads: dict[int, bytes] = {}
        for index, (chunk_id, payload) in enumerate(chunks):
            logical_offset = _align(logical_offset, compression_block_size) if index else 0
            meta = ChunkMeta(hashlib.sha1(payload).digest() + b"\0" * 12, 0)
            entries.append(IoStoreChunk(chunk_id, logical_offset, len(payload), meta, index))
            payloads[index] = bytes(payload)
            logical_offset += len(payload)
        header = IoStoreHeader(
            toc_entry_count=len(entries),
            toc_compressed_block_entry_count=0,
            compression_method_name_count=max(0, len(methods) - 1),
            compression_block_size=compression_block_size,
            directory_index_size=len(directory_index),
            partition_count=1 if entries else 0,
            container_id=container_id,
            container_flags=container_flags,
        )
        container = cls(
            header=header,
            chunks=entries,
            compression_blocks=[],
            compression_methods=methods,
            directory_index=bytes(directory_index),
            chunk_block_signatures=b"",
            chunk_block_signature_size=0,
            ucas=b"",
            oodle=oodle,
            _original_chunk_bytes=payloads,
        )
        container._rebuild_from_payloads(payloads)
        container._raw_utoc = None
        return container

    @classmethod
    def read(
        cls,
        utoc_path: Union[str, Path],
        ucas_path: Union[str, Path],
        *,
        oodle: Optional[OodleCodec] = None,
        require_companion: bool = False,
        mesh_parse_options: Mapping[str, Any] | None = None,
    ) -> "IoStoreContainer":
        return cls.parse(
            Path(utoc_path).read_bytes(), Path(ucas_path).read_bytes(), oodle=oodle,
            companion=visibility.read_companion(Path(utoc_path)),
            require_companion=require_companion, mesh_parse_options=mesh_parse_options,
        )

    def _validate_visibility(self, records: list[visibility.Record]) -> None:
        from hlmesh_full_codec import BuildLayout, CookedMeshAsset

        by_export = visibility.group_records(records)
        ids = {c.chunk_id for c in self.chunks}
        if len(ids) != len(self.chunks):
            raise visibility.VisibilityError("ambiguous duplicate chunk ID in visibility container")
        for hit in self.find_mesh_exports():
            key = (hit.chunk_id, hit.export_index)
            payload = self.read_chunk(hit.chunk_index)
            bulk_id = hit.chunk_id[:11] + b"\x03"
            bulk = self.read_chunk(bulk_id) if bulk_id in ids else None
            asset = CookedMeshAsset.parse(payload, bulk, profile=BuildLayout.OLD,
                                          export_index=hit.export_index, **self._mesh_options)
            if asset.encode() != (payload, bulk):
                raise visibility.VisibilityError("visibility source failed exact OLD re-encode")
            if key in by_export:
                visibility.restore(asset, hit.chunk_id, by_export.pop(key))
        if by_export:
            raise visibility.VisibilityError("unmatched visibility chunk or export")

    def parse_directory_index(self) -> IoDirectoryIndex:
        """Decode this container's UE directory index with TOC bounds checks."""
        if not self.directory_index:
            return IoDirectoryIndex("", (), (), ())
        return IoDirectoryIndex.parse(
            self.directory_index,
            toc_entry_count=len(self.chunks),
        )

    def list_filenames(self) -> tuple[IoDirectoryFile, ...]:
        """Return directory-index filenames in UE ``GetFilenames`` order."""
        return self.parse_directory_index().files()

    def _copy_for_migration(self) -> "IoStoreContainer":
        """Copy container state without decoding or reserializing its payloads."""
        return IoStoreContainer(
            header=IoStoreHeader(**self.header.__dict__),
            chunks=[
                IoStoreChunk(
                    chunk.chunk_id,
                    chunk.offset,
                    chunk.length,
                    ChunkMeta(chunk.meta.chunk_hash, chunk.meta.flags, chunk.meta.raw),
                    chunk.index,
                )
                for chunk in self.chunks
            ],
            compression_blocks=[
                CompressionBlock(
                    block.offset,
                    block.compressed_size,
                    block.uncompressed_size,
                    block.compression_method_index,
                    block.raw,
                )
                for block in self.compression_blocks
            ],
            compression_methods=tuple(self.compression_methods),
            directory_index=bytes(self.directory_index),
            chunk_block_signatures=bytes(self.chunk_block_signatures),
            chunk_block_signature_size=self.chunk_block_signature_size,
            ucas=self.ucas,
            toc_tail=self.toc_tail,
            ucas_tail=self.ucas_tail,
            oodle=self.oodle,
            _raw_utoc=self._raw_utoc,
            _original_chunk_bytes=dict(self._original_chunk_bytes),
            _replacements=dict(self._replacements),
        )

    @staticmethod
    def _mesh_parse_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
        if options is None:
            return {}
        if not isinstance(options, Mapping):
            raise TypeError("mesh_parse_options must be a mapping")
        blocked = {"profile", "export_index", "import_names"}
        overlap = blocked.intersection(options)
        if overlap:
            names = ", ".join(sorted(overlap))
            raise TypeError(f"mesh_parse_options cannot override automatic arguments: {names}")
        return dict(options)

    def find_mesh_exports(self) -> tuple[IoStoreMeshExport, ...]:
        """Resolve every USkeletalMesh export in every ExportBundleData chunk.

        Import/class resolution is deliberately performed per export.  An
        unrelated export with an unknown imported class must not hide a later
        registry-resolved skeletal mesh, while an unknown-only container is
        still rejected by ``migrate_meshes`` rather than guessed.
        """
        from hlmesh_codec import WireFormatError, ZenPackage

        candidates: list[IoStoreMeshExport] = []
        diagnostics: list[str] = []
        for chunk in self.chunks:
            if chunk.chunk_id[11] != 2:  # EIoChunkType::ExportBundleData
                continue
            payload = self.read_chunk(chunk.index)
            try:
                package = ZenPackage.parse(payload)
            except (ValueError, WireFormatError) as exc:
                diagnostics.append(f"chunk {chunk.index}: Zen package parse failed: {exc}")
                continue
            for export_index in range(len(package.export_map)):
                try:
                    class_name = package.resolve_export_class_name(export_index)
                except WireFormatError as exc:
                    diagnostics.append(
                        f"chunk {chunk.index} export {export_index}: class resolution failed: {exc}"
                    )
                    continue
                if class_name in ("USkeletalMesh", "SkeletalMesh"):
                    candidates.append(IoStoreMeshExport(chunk.index, export_index, chunk.chunk_id))
        if not candidates:
            detail = "; ".join(diagnostics[:3])
            suffix = f" Diagnostics: {detail}" if detail else ""
            raise IoStoreMeshMigrationError(
                "no parseable USkeletalMesh export was found in ExportBundleData chunks; "
                "automatic ZenPackage/FPackageObjectIndex/script-import resolution "
                "did not identify a mesh."
                + suffix
            )
        return tuple(candidates)

    def migrate_meshes(
        self,
        target: Any,
        *,
        source_layout: Any | None = None,
        mesh_parse_options: Mapping[str, Any] | None = None,
        require_companion: bool = False,
    ) -> "IoStoreContainer":
        """Return a migrated copy with every resolved skeletal mesh converted.

        The source layout is auto-tried when omitted; callers may provide a
        ``BuildLayout`` or full ``BuildProfile`` when the archive has profile
        facts (for example color/cloth gates) not encoded in the chunk ID.
        No export ordinal, import-name map, or byte offset is accepted from
        the caller.  Matching BulkData chunks use the exact first eleven bytes
        of the IoChunkId, which is the package/chunk identity without its
        chunk-type byte.

        Set mesh_parse_options={"external_profile_names": "memory"} for
        native external FString keys. Use the same option when reading a
        bound OLD pair. A false-bearing downgrade must be persisted with
        write() or encode_with_visibility(), keeping all three outputs.
        """
        from hlmesh_full_codec import BuildLayout, BuildProfile, CookedMeshAsset

        options = dict(self._mesh_options)
        options.update(self._mesh_parse_options(mesh_parse_options))
        if isinstance(source_layout, BuildProfile):
            options.setdefault("external_profile_names", source_layout.stream_profile_name_mode)
        target_profile = target if isinstance(target, BuildProfile) else BuildProfile.for_layout(target)
        visibility.validate_profile(target_profile)
        if isinstance(source_layout, BuildProfile):
            visibility.validate_profile(source_layout)
        if require_companion and self._visibility is None:
            raise visibility.VisibilityError("missing required .hlvis visibility companion")
        pending = {}
        if self._visibility is not None:
            old_toc, old_cas, _ = self.encode_with_visibility()
            pending = visibility.group_records(visibility.unpack_companion(
                self._visibility, visibility.IOSTORE, old_toc, old_cas
            ))
        removed: list[visibility.Record] = []
        source_values = (BuildLayout.OLD, BuildLayout.NEW) if source_layout is None else (source_layout,)
        source_profiles = tuple(
            value if isinstance(value, BuildProfile) else BuildProfile.for_layout(value)
            for value in source_values
        )

        candidates = self.find_mesh_exports()
        migrated = self._copy_for_migration()
        migrated._mesh_options = options
        by_chunk: dict[int, list[int]] = {}
        for candidate in candidates:
            by_chunk.setdefault(candidate.chunk_index, []).append(candidate.export_index)

        for chunk_index, export_indices in by_chunk.items():
            export_chunk = migrated.chunks[chunk_index]
            export_payload = migrated.read_chunk(chunk_index)
            bulk_matches = [
                chunk.index
                for chunk in migrated.chunks
                if chunk.chunk_id[11] == 3 and chunk.chunk_id[:11] == export_chunk.chunk_id[:11]
            ]
            if len(bulk_matches) > 1:
                raise IoStoreMeshMigrationError(
                    f"chunk {chunk_index} has multiple matching BulkData companions: {bulk_matches}"
                )
            bulk_index = bulk_matches[0] if bulk_matches else None
            bulk_payload = migrated.read_chunk(bulk_index) if bulk_index is not None else None

            source_profile: Any | None = None
            probe_errors: list[str] = []
            for profile in source_profiles:
                try:
                    probe = CookedMeshAsset.parse(
                        export_payload,
                        bulk_payload,
                        profile=profile,
                        export_index=export_indices[0],
                        **options,
                    )
                    if probe.encode() != (export_payload, bulk_payload):
                        raise IoStoreMeshMigrationError(
                            f"chunk {chunk_index} export {export_indices[0]} failed exact self-encode "
                            f"under source layout {profile.layout.value}"
                        )
                except ValueError as exc:
                    probe_errors.append(f"{profile.layout.value}: {exc}")
                    continue
                source_profile = profile
                break
            if source_profile is None:
                layouts = ", ".join(profile.layout.value for profile in source_profiles)
                raise IoStoreMeshMigrationError(
                    f"detected USkeletalMesh export(s) in chunk {chunk_index}, but no parseable "
                    f"mesh payload was accepted by the supplied codec profiles ({layouts}); "
                    "migration stopped without changes. " + " | ".join(probe_errors)
                )

            for export_index in sorted(export_indices):
                try:
                    asset = CookedMeshAsset.parse(
                        export_payload,
                        bulk_payload,
                        profile=source_profile,
                        export_index=export_index,
                        **options,
                    )
                    key = (export_chunk.chunk_id, export_index)
                    if key in pending:
                        asset = visibility.restore(asset, key[0], pending.pop(key))
                    if target_profile.layout == BuildLayout.OLD:
                        removed.extend(visibility.false_sections(asset, key[0]))
                    export_payload, migrated_bulk = asset.migrate_to(target_profile, capture_visibility=True)
                except Exception as exc:
                    raise IoStoreMeshMigrationError(
                        f"failed to migrate USkeletalMesh export {export_index} in chunk "
                        f"{chunk_index}: {exc}"
                    ) from exc
                if migrated_bulk is not None:
                    if bulk_index is None:
                        raise IoStoreMeshMigrationError(
                            f"USkeletalMesh export {export_index} emitted BulkData but chunk "
                            f"{chunk_index} has no matching companion"
                        )
                    bulk_payload = migrated_bulk

            if export_payload != migrated.read_chunk(chunk_index):
                migrated.replace_chunk(chunk_index, export_payload)
            if bulk_index is not None and bulk_payload != migrated.read_chunk(bulk_index):
                migrated.replace_chunk(bulk_index, bulk_payload)
        if pending:
            raise visibility.VisibilityError("unmatched visibility records after migration")
        if removed:
            # Bind to the completed physical pair, after all chunks and metadata have moved.
            toc, cas = migrated.encode()
            companion = visibility.pack_companion(visibility.IOSTORE, toc, cas, removed)
            migrated = IoStoreContainer.parse(toc, cas, oodle=self.oodle, companion=companion,
                                              mesh_parse_options=options)
        return migrated

    def migrate_to(self, target: Any, **kwargs: Any) -> "IoStoreContainer":
        """Alias for :meth:`migrate_meshes` for parity with mesh assets."""
        return self.migrate_meshes(target, **kwargs)

    def _block_indices_for_chunk(self, chunk: IoStoreChunk) -> range:
        if chunk.length == 0:
            return range(0, 0)
        block_size = self.header.compression_block_size
        first = chunk.offset // block_size
        last = (chunk.offset + chunk.length - 1) // block_size
        if last >= len(self.compression_blocks):
            raise IoStoreError(
                f"chunk {chunk.index} reaches compression block {last}, "
                f"but only {len(self.compression_blocks)} blocks exist"
            )
        return range(first, last + 1)

    def _decode_block(self, block_index: int) -> bytes:
        block = self.compression_blocks[block_index]
        compressed = self.ucas[block.offset : block.offset + block.compressed_size]
        method = self.compression_methods[block.compression_method_index]
        normalized = _normalize_method(method)
        if normalized == "none":
            decoded = compressed
        elif normalized == "zlib":
            try:
                decoded = zlib.decompress(compressed)
            except zlib.error as exc:
                raise IoStoreCompressionError(f"zlib block {block_index} failed: {exc}") from exc
        elif normalized.startswith("oodle"):
            if self.oodle is None:
                raise IoStoreCompressionError(
                    f"compression method {method!r} requires Oodle; "
                    "call load_oodle() and pass the codec to IoStoreContainer.parse"
                )
            decoded = self.oodle.decompress(compressed, block.uncompressed_size)
        else:
            raise IoStoreCompressionError(
                f"compression method {method!r} is unavailable; "
                "call load_oodle() and pass the codec to IoStoreContainer.parse"
            )
        if len(decoded) != block.uncompressed_size:
            raise IoStoreError(
                f"compression block {block_index} decoded to {len(decoded)} bytes, "
                f"expected {block.uncompressed_size}"
            )
        return decoded

    def read_chunk(self, index_or_id: Union[int, bytes]) -> bytes:
        if isinstance(index_or_id, int):
            index = index_or_id
        else:
            matches = [chunk.index for chunk in self.chunks if chunk.chunk_id == index_or_id]
            if not matches:
                raise KeyError(index_or_id)
            index = matches[0]
        if not 0 <= index < len(self.chunks):
            raise IndexError(index)
        if index in self._replacements:
            return self._replacements[index]
        chunk = self.chunks[index]
        output = bytearray()
        for block_index in self._block_indices_for_chunk(chunk):
            output.extend(self._decode_block(block_index))
        first_offset = chunk.offset % self.header.compression_block_size
        return bytes(output[first_offset : first_offset + chunk.length])

    def _try_patch_existing_layout(self, payloads: dict[int, bytes]) -> bool:
        """Patch changed blocks in place when their logical layout is stable."""
        changed = [i for i in payloads if payloads[i] != self._original_chunk_bytes.get(i)]
        if not changed:
            return True
        for index in changed:
            if len(payloads[index]) != self.chunks[index].length:
                return False
        physical = bytearray(self.ucas)
        patched_blocks: dict[int, bytes] = {}
        for index in changed:
            chunk = self.chunks[index]
            block_size = self.header.compression_block_size
            data_pos = 0
            for block_index in self._block_indices_for_chunk(chunk):
                block = self.compression_blocks[block_index]
                plain = bytearray(patched_blocks.get(block_index, self._decode_block(block_index)))
                start = max(chunk.offset, block_index * block_size) - block_index * block_size
                end = min(chunk.offset + chunk.length, (block_index + 1) * block_size) - block_index * block_size
                count = end - start
                if start < 0 or end > len(plain) or count < 0:
                    return False
                plain[start:end] = payloads[index][data_pos : data_pos + count]
                data_pos += count
                patched_blocks[block_index] = bytes(plain)
            if data_pos != chunk.length:
                return False
        new_blocks = [
            CompressionBlock(b.offset, b.compressed_size, b.uncompressed_size, b.compression_method_index)
            for b in self.compression_blocks
        ]
        for block_index, plain in patched_blocks.items():
            block = new_blocks[block_index]
            method = self.compression_methods[block.compression_method_index]
            try:
                encoded, effective_method = _encode_block(
                    plain, method, oodle=self.oodle
                )
            except IoStoreCompressionError:
                # This worker intentionally exposes Oodle loading for reads;
                # encoding through an unverified Oodle ABI fails closed.
                return False
            next_offset = (
                new_blocks[block_index + 1].offset
                if block_index + 1 < len(new_blocks)
                else len(physical)
            )
            if len(encoded) > next_offset - block.offset:
                return False
            physical[block.offset : block.offset + len(encoded)] = encoded
            new_blocks[block_index].compressed_size = len(encoded)
            if _normalize_method(effective_method) == "none":
                new_blocks[block_index].compression_method_index = 0
            new_blocks[block_index].raw = None
        self.ucas = bytes(physical)
        self.compression_blocks = new_blocks
        self._refresh_chunk_compression_flags()
        for index in changed:
            self.chunks[index].meta.chunk_hash = hashlib.sha1(payloads[index]).digest() + b"\0" * 12
        return True

    def replace_chunk(self, index_or_id: Union[int, bytes], payload: bytes) -> None:
        if self._visibility is not None:
            raise visibility.VisibilityError("restore NEW before editing a visibility-bound OLD container")
        if isinstance(index_or_id, bytes):
            index = next(chunk.index for chunk in self.chunks if chunk.chunk_id == index_or_id)
        else:
            index = index_or_id
        if not 0 <= index < len(self.chunks):
            raise IndexError(index)
        if self.header.container_flags & CONTAINER_SIGNED:
            raise IoStoreError("mutating a signed TOC is unsupported without a signing key")
        self._replacements[index] = bytes(payload)
        self._raw_utoc = None

    def _payloads_for_rebuild(self) -> dict[int, bytes]:
        payloads = dict(self._original_chunk_bytes)
        payloads.update(self._replacements)
        return payloads

    def _refresh_chunk_compression_flags(self) -> None:
        """Mirror UE's compressed-chunk metadata after block re-encoding."""
        if not any(_normalize_method(method).startswith("oodle") for method in self.compression_methods):
            return
        for chunk in self.chunks:
            compressed = any(
                _normalize_method(
                    self.compression_methods[
                        self.compression_blocks[index].compression_method_index
                    ]
                )
                != "none"
                for index in self._block_indices_for_chunk(chunk)
            )
            if compressed:
                chunk.meta.flags |= FLAG_COMPRESSED
            else:
                chunk.meta.flags &= ~FLAG_COMPRESSED

    def _rebuild_from_payloads(self, payloads: dict[int, bytes]) -> None:
        """Rebuild payload storage without losing UE's block geometry.

        A changed mesh export normally grows into zero padding before the next
        chunk.  In that case the existing chunk offsets and compression-block
        table remain valid and are the only reliable source for the final
        partial block, physical padding, and per-block method indices.  The
        previous implementation discarded all of that information and padded
        every rebuilt block to ``compression_block_size``; that made a raw
        NEW container impossible to invert to its original OLD bytes.
        """
        block_size = self.header.compression_block_size
        methods = list(self.compression_methods) or ["None"]
        changed = {
            index
            for index, payload in payloads.items()
            if payload != self._original_chunk_bytes.get(index)
        }

        # Preserve the parsed logical and physical layout whenever every new
        # chunk still fits in its existing slot.  The slot after the final
        # chunk is the actual end of the final (possibly partial) block, not a
        # rounded logical size.
        logical_end = max(
            (
                block_index * block_size + block.uncompressed_size
                for block_index, block in enumerate(self.compression_blocks)
            ),
            default=0,
        )
        preserve_layout = bool(self.compression_blocks)
        for index, chunk in enumerate(self.chunks):
            new_length = len(payloads[index])
            next_offset = (
                self.chunks[index + 1].offset
                if index + 1 < len(self.chunks)
                else logical_end
            )
            if chunk.offset < 0 or chunk.offset + new_length > next_offset:
                preserve_layout = False
                break
            if new_length:
                last_block = (chunk.offset + new_length - 1) // block_size
                if last_block >= len(self.compression_blocks):
                    preserve_layout = False
                    break

        if preserve_layout:
            plain_blocks = [bytearray(self._decode_block(i)) for i in range(len(self.compression_blocks))]
            changed_blocks: set[int] = set()
            required_sizes = [len(plain) for plain in plain_blocks]
            for index in changed:
                chunk = self.chunks[index]
                new_length = len(payloads[index])
                if new_length:
                    first_block = chunk.offset // block_size
                    last_block = (chunk.offset + new_length - 1) // block_size
                    for block_index in range(first_block, last_block + 1):
                        block_start = block_index * block_size
                        required_sizes[block_index] = max(
                            required_sizes[block_index],
                            min(block_size, chunk.offset + new_length - block_start),
                        )
                        changed_blocks.add(block_index)
                # A reverse migration can release the tail of a partial block.
                old_length = chunk.length
                if old_length > new_length:
                    first_old = chunk.offset // block_size
                    last_old = (chunk.offset + old_length - 1) // block_size
                    for block_index in range(first_old, last_old + 1):
                        # ``from_chunks`` emits full logical blocks, including
                        # zero padding up to the next chunk.  A reverse
                        # migration must retain that generated full-block
                        # geometry; only an originally partial block may
                        # shrink back to the returned payload boundary.
                        if self.compression_blocks[block_index].uncompressed_size >= block_size:
                            changed_blocks.add(block_index)
                            continue
                        block_start = block_index * block_size
                        required_end = max(
                            (
                                other.offset + len(payloads[other.index])
                                for other in self.chunks
                                if other.offset < block_start + block_size
                                and other.offset + len(payloads[other.index]) > block_start
                            ),
                            default=block_start,
                        )
                        required_sizes[block_index] = min(
                            required_sizes[block_index],
                            max(0, min(block_size, required_end - block_start)),
                        )
                        changed_blocks.add(block_index)
            for block_index, required_size in enumerate(required_sizes):
                if required_size > len(plain_blocks[block_index]):
                    plain_blocks[block_index].extend(b"\0" * (required_size - len(plain_blocks[block_index])))

            def write_logical(start: int, data: bytes) -> None:
                cursor = 0
                end = start + len(data)
                while start < end:
                    block_index = start // block_size
                    block_start = block_index * block_size
                    local_start = start - block_start
                    count = min(end - start, len(plain_blocks[block_index]) - local_start)
                    if count <= 0:
                        raise IoStoreError("chunk payload does not fit its compression blocks")
                    plain_blocks[block_index][local_start : local_start + count] = data[cursor : cursor + count]
                    start += count
                    cursor += count

            for index, chunk in enumerate(self.chunks):
                payload = payloads[index]
                old_length = chunk.length
                if index in changed:
                    write_logical(chunk.offset, payload)
                    if len(payload) < old_length:
                        # IoStore chunk slots are zero-padded.  Clear bytes
                        # released by a reverse migration so they cannot
                        # retain the larger NEW serialization.
                        write_logical(chunk.offset + len(payload), b"\0" * (old_length - len(payload)))
                    chunk.meta.chunk_hash = hashlib.sha1(payload).digest() + b"\0" * 12
                chunk.length = len(payload)

            for block_index in changed_blocks:
                plain_blocks[block_index] = plain_blocks[block_index][: required_sizes[block_index]]

            blocks = [
                CompressionBlock(
                    block.offset,
                    block.compressed_size,
                    block.uncompressed_size,
                    block.compression_method_index,
                    block.raw,
                )
                for block in self.compression_blocks
            ]
            encoded_blocks = [
                self.ucas[block.offset : block.offset + block.compressed_size]
                for block in self.compression_blocks
            ]
            for block_index, plain in enumerate(plain_blocks):
                if block_index not in changed_blocks:
                    continue
                block = blocks[block_index]
                method_index = block.compression_method_index
                if method_index >= len(methods):
                    raise IoStoreError(
                        f"compression block {block_index} references method {method_index}, "
                        f"only {len(methods)} methods exist"
                    )
                encoded, effective_method = _encode_block(
                    bytes(plain), methods[method_index], oodle=self.oodle
                )
                encoded_blocks[block_index] = encoded
                if _normalize_method(effective_method) == "none":
                    block.compression_method_index = 0
                block.compressed_size = len(encoded)
                block.uncompressed_size = len(plain)
                block.raw = None

            if preserve_layout:
                physical = bytearray()
                previous_end = 0
                for block_index, block in enumerate(blocks):
                    old_block = self.compression_blocks[block_index]
                    if block_index == 0:
                        physical.extend(self.ucas[: old_block.offset])
                    else:
                        physical.extend(self.ucas[previous_end : old_block.offset])
                    block.offset = len(physical)
                    physical.extend(encoded_blocks[block_index])
                    previous_end = old_block.offset + old_block.compressed_size
                physical.extend(self.ucas[previous_end:])
                self.ucas = bytes(physical)
                self.compression_blocks = blocks
                self.header = IoStoreHeader(
                    **{
                        **self.header.__dict__,
                        "toc_entry_count": len(self.chunks),
                        "toc_compressed_block_entry_count": len(blocks),
                        "compression_method_name_count": max(0, len(methods) - 1),
                        "directory_index_size": len(self.directory_index),
                        "partition_count": 1 if blocks else 0,
                    }
                )
                self.compression_methods = tuple(methods)
                self._refresh_chunk_compression_flags()
                return

        # Generic fallback for a replacement that cannot fit the existing
        # slots.  It still preserves each original block's method index when
        # possible and keeps the final block partial instead of manufacturing
        # a full block of padding.
        old_chunks = self.chunks
        logical_offset = 0
        for i, chunk in enumerate(old_chunks):
            if i:
                logical_offset = _align(logical_offset, block_size)
            chunk.offset = logical_offset
            chunk.length = len(payloads[i])
            if i in changed:
                chunk.meta.chunk_hash = hashlib.sha1(payloads[i]).digest() + b"\0" * 12
            logical_offset += chunk.length
        logical_size = logical_offset
        logical = bytearray(logical_size)
        for chunk in old_chunks:
            logical[chunk.offset : chunk.offset + chunk.length] = payloads[chunk.index]

        physical = bytearray()
        blocks = []
        alignment = 4096
        block_count = (logical_size + block_size - 1) // block_size if logical_size else 0
        for block_index in range(block_count):
            start = block_index * block_size
            raw_block = bytes(logical[start : min(start + block_size, logical_size)])
            if self.compression_blocks:
                method_index = self.compression_blocks[min(block_index, len(self.compression_blocks) - 1)].compression_method_index
            else:
                method_index = 1 if len(methods) > 1 else 0
            if method_index >= len(methods):
                raise IoStoreError(
                    f"compression block {block_index} references method {method_index}, "
                    f"only {len(methods)} methods exist"
                )
            encoded, effective_method = _encode_block(
                raw_block, methods[method_index], oodle=self.oodle
            )
            if _normalize_method(effective_method) == "none":
                method_index = 0
            new_offset = _align(len(physical), alignment)
            physical.extend(b"\0" * (new_offset - len(physical)))
            physical.extend(encoded)
            blocks.append(CompressionBlock(new_offset, len(encoded), len(raw_block), method_index))
        self.ucas = bytes(physical) + self.ucas_tail
        self.compression_blocks = blocks
        self.header = IoStoreHeader(
            **{
                **self.header.__dict__,
                "toc_entry_count": len(self.chunks),
                "toc_compressed_block_entry_count": len(blocks),
                "compression_method_name_count": max(0, len(methods) - 1),
                "directory_index_size": len(self.directory_index),
                "partition_count": 1 if blocks else 0,
            }
        )
        self.compression_methods = tuple(methods)
        self._refresh_chunk_compression_flags()

    def encode(self) -> tuple[bytes, bytes]:
        if self._visibility is not None:
            raise visibility.VisibilityError("OLD requires .hlvis: use encode_with_visibility() or write()")
        if self.header.container_flags & CONTAINER_ENCRYPTED:
            raise IoStoreError(
                "encrypted IoStore containers are unsupported: "
                "decryption is not implemented"
            )
        if self._raw_utoc is not None and not self._replacements:
            return self._raw_utoc, self.ucas
        if self.header.container_flags & CONTAINER_SIGNED:
            raise IoStoreError("cannot encode a modified signed TOC without recomputing its signatures")
        payloads = self._payloads_for_rebuild()
        if not self._try_patch_existing_layout(payloads):
            self._rebuild_from_payloads(payloads)
        method_names = self.compression_methods[1:]
        header = IoStoreHeader(
            **{
                **self.header.__dict__,
                "compression_method_name_count": len(method_names),
                "compression_method_name_length": METHOD_NAME_LENGTH,
                "directory_index_size": len(self.directory_index),
            }
        )
        toc = bytearray(header.encode())
        toc.extend(b"".join(chunk.chunk_id for chunk in self.chunks))
        toc.extend(b"".join(ChunkOffsetLength(chunk.offset, chunk.length).encode() for chunk in self.chunks))
        toc.extend(b"".join(block.encode() for block in self.compression_blocks))
        for method in method_names:
            raw_name = method.encode("ascii")
            if len(raw_name) >= METHOD_NAME_LENGTH:
                raise IoStoreError("compression method name is too long")
            toc.extend(raw_name + b"\0" * (METHOD_NAME_LENGTH - len(raw_name)))
        toc.extend(self.directory_index)
        toc.extend(b"".join(chunk.meta.encode() for chunk in self.chunks))
        toc.extend(self.toc_tail)
        return bytes(toc), self.ucas

    def encode_with_visibility(self) -> tuple[bytes, bytes, bytes | None]:
        """Return all required files, including the sidecar for protected OLD pairs."""
        if self._visibility is None:
            return (*self.encode(), None)
        if self._raw_utoc is None or self._replacements:
            raise visibility.VisibilityError("modified visibility-bound OLD container")
        visibility.unpack_companion(self._visibility, visibility.IOSTORE, self._raw_utoc, self.ucas)
        return self._raw_utoc, self.ucas, self._visibility

    def write(self, utoc_path: Union[str, Path], ucas_path: Union[str, Path]) -> None:
        from hlmesh_output import commit_files

        toc, cas, companion = self.encode_with_visibility()
        commit_files([(Path(utoc_path), toc), (Path(ucas_path), cas)], companion=companion)


def read_iostore(utoc_path: Union[str, Path], ucas_path: Union[str, Path], *,
                 require_companion: bool = False,
                 mesh_parse_options: Mapping[str, Any] | None = None) -> IoStoreContainer:
    return IoStoreContainer.read(utoc_path, ucas_path, require_companion=require_companion,
                                 mesh_parse_options=mesh_parse_options)


def write_iostore(
    utoc_path: Union[str, Path],
    ucas_path: Union[str, Path],
    container: IoStoreContainer,
) -> None:
    container.write(utoc_path, ucas_path)


__all__ = [
    "CHUNK_META_SIZE",
    "COMPRESSION_BLOCK_SIZE",
    "CONTAINER_COMPRESSED",
    "CONTAINER_ENCRYPTED",
    "CONTAINER_INDEXED",
    "CONTAINER_SIGNED",
    "CompressionBlock",
    "ChunkOffsetLength",
    "ChunkMeta",
    "IO_DIRECTORY_INVALID_HANDLE",
    "IoDirectoryFile",
    "IoDirectoryIndex",
    "IoDirectoryIndexEntry",
    "IoFileIndexEntry",
    "IoStoreChunk",
    "IoStoreCompressionError",
    "IoStoreContainer",
    "IoStoreError",
    "IoStoreMeshExport",
    "IoStoreMeshMigrationError",
    "IoStoreHeader",
    "OodleCodec",
    "load_oodle",
    "read_iostore",
    "write_iostore",
]
