"""UE 4.27 Zen ``FPackageObjectIndex`` ScriptImport identities.

``FPackageObjectIndex::GenerateImportHashFromObjectPath`` in the staged
AsyncLoading2 implementation normalizes a script object path one TCHAR at a
time, hashes the resulting UTF-16LE bytes with CityHash64, and clears the
two type-tag bits.  This module keeps that low-62-bit hash separate from the
wire identity, whose ScriptImport tag is ``1 << 62``.

The registry is deliberately finite.  A package class identity not present in
the registry is an error rather than a guessed class name.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final


MASK64: Final = 0xFFFFFFFFFFFFFFFF
INDEX_MASK: Final = (1 << 62) - 1
SCRIPT_IMPORT_TAG: Final = 1 << 62


class ScriptImportError(ValueError):
    """Base error for invalid or unknown ScriptImport identities."""


class UnknownScriptImportError(ScriptImportError):
    """Raised when a hash is not in the finite known-class registry."""


def _rotate(value: int, shift: int) -> int:
    """Rotate a uint64 right, matching CityHash's ``Rotate`` helper."""

    value &= MASK64
    if shift == 0:
        return value
    return ((value >> shift) | (value << (64 - shift))) & MASK64


def _shift_mix(value: int) -> int:
    value &= MASK64
    return (value ^ (value >> 47)) & MASK64


def _fetch32(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 4], "little")


def _fetch64(data: bytes, offset: int) -> int:
    return int.from_bytes(data[offset : offset + 8], "little")


def _bswap64(value: int) -> int:
    return int.from_bytes((value & MASK64).to_bytes(8, "little"), "big")


def _hash128_to_64(first: int, second: int) -> int:
    multiplier = 0x9DDfea08EB382D69
    first = ((first ^ second) * multiplier) & MASK64
    first ^= first >> 47
    second = ((second ^ first) * multiplier) & MASK64
    second ^= second >> 47
    return (second * multiplier) & MASK64


def _hash_len16(first: int, second: int) -> int:
    return _hash128_to_64(first, second)


def _hash_len16_with_multiplier(first: int, second: int, multiplier: int) -> int:
    """CityHash 1.1's length-specific HashLen16 overload."""

    first = ((first ^ second) * multiplier) & MASK64
    first ^= first >> 47
    second = ((second ^ first) * multiplier) & MASK64
    second ^= second >> 47
    return (second * multiplier) & MASK64


def _hash_len0to16(data: bytes) -> int:
    length = len(data)
    k0 = 0xC3A5C85C97CB3127
    k2 = 0x9AE16A3B2F90404F
    if length >= 8:
        multiplier = (k2 + length * 2) & MASK64
        first = (_fetch64(data, 0) + k2) & MASK64
        second = _fetch64(data, length - 8)
        left = (_rotate(second, 37) * multiplier + first) & MASK64
        right = ((_rotate(first, 25) + second) * multiplier) & MASK64
        return _hash_len16_with_multiplier(left, right, multiplier)
    if length >= 4:
        multiplier = (k2 + length * 2) & MASK64
        first = _fetch32(data, 0)
        return _hash_len16_with_multiplier(
            (length + (first << 3)) & MASK64,
            _fetch32(data, length - 4),
            multiplier,
        )
    if length:
        first = data[0]
        second = data[length >> 1]
        third = data[length - 1]
        y = first + (second << 8)
        z = length + (third << 2)
        return (_shift_mix((y * k2) ^ (z * k0)) * k2) & MASK64
    return k2


def _hash_len17to32(data: bytes) -> int:
    length = len(data)
    k1 = 0xB492B66FBE98F273
    k2 = 0x9AE16A3B2F90404F
    multiplier = (k2 + length * 2) & MASK64
    first = (_fetch64(data, 0) * k1) & MASK64
    second = _fetch64(data, 8)
    third = (_fetch64(data, length - 8) * multiplier) & MASK64
    fourth = (_fetch64(data, length - 16) * k2) & MASK64
    return _hash_len16_with_multiplier(
        (_rotate(first + second, 43) + _rotate(third, 30) + fourth) & MASK64,
        (first + _rotate(second + k2, 18) + third) & MASK64,
        multiplier,
    )


def _hash_len33to64(data: bytes) -> int:
    length = len(data)
    k1 = 0xB492B66FBE98F273
    k2 = 0x9AE16A3B2F90404F
    multiplier = (k2 + length * 2) & MASK64
    first = (_fetch64(data, 0) * k2) & MASK64
    second = _fetch64(data, 8)
    third = _fetch64(data, length - 24)
    fourth = _fetch64(data, length - 32)
    fifth = (_fetch64(data, 16) * k2) & MASK64
    sixth = (_fetch64(data, 24) * 9) & MASK64
    seventh = _fetch64(data, length - 8)
    eighth = (_fetch64(data, length - 16) * multiplier) & MASK64
    left = (_rotate(first + seventh, 43) + (_rotate(second, 30) + third) * 9) & MASK64
    right = ((((first + seventh) & MASK64) ^ fourth) + sixth + 1) & MASK64
    mixed = (_bswap64((left + right) * multiplier) + eighth) & MASK64
    left2 = (_rotate(fifth + sixth, 42) + third) & MASK64
    # CityHash64's HashLen33to64 multiplies the complete y expression by
    # ``mul``.  Keeping that multiplication outside the byte swap is
    # significant for the 33-64 byte branch used by UTF-16 script paths.
    right2 = ((_bswap64((right + mixed) * multiplier) + seventh) * multiplier) & MASK64
    tail = (fifth + sixth + third) & MASK64
    first = (_bswap64((left2 + tail) * multiplier + right2) + second) & MASK64
    second = (_shift_mix((tail + first) * multiplier + fourth + eighth) * multiplier) & MASK64
    return (second + left2) & MASK64


def _weak_hash_len32_with_seeds(data: bytes, offset: int, seed_a: int, seed_b: int) -> tuple[int, int]:
    # Canonical CityHash WeakHashLen32WithSeeds(w, x, y, z, a, b):
    #   a += w;
    #   b = Rotate(b + a + z, 21);
    #   c = a;
    #   a += x;
    #   a += y;
    #   b += Rotate(a, 44);
    #   return (a + z, b + c);
    first = _fetch64(data, offset)
    second = _fetch64(data, offset + 8)
    third = _fetch64(data, offset + 16)
    fourth = _fetch64(data, offset + 24)
    seed_a = (seed_a + first) & MASK64
    seed_b = _rotate(seed_b + seed_a + fourth, 21)
    initial_a = seed_a
    seed_a = (seed_a + second + third) & MASK64
    seed_b = (seed_b + _rotate(seed_a, 44)) & MASK64
    return ((seed_a + fourth) & MASK64, (seed_b + initial_a) & MASK64)


def city_hash64(data: bytes | bytearray | memoryview) -> int:
    """Return the uint64 CityHash64 digest for *data*.

    This is the portable CityHash64 implementation used by UE's
    ``GenerateImportHashFromObjectPath`` call site.  All intermediate values
    are reduced to uint64 so the result is independent of Python's integers.
    """

    data = bytes(data)
    length = len(data)
    k1 = 0xB492B66FBE98F273
    k2 = 0x9AE16A3B2F90404F

    if length <= 16:
        return _hash_len0to16(data)
    if length <= 32:
        return _hash_len17to32(data)
    if length <= 64:
        return _hash_len33to64(data)

    first = _fetch64(data, length - 40)
    second = (_fetch64(data, length - 16) + _fetch64(data, length - 56)) & MASK64
    third = _hash_len16(
        (_fetch64(data, length - 48) + length) & MASK64,
        _fetch64(data, length - 24),
    )
    weak_first = _weak_hash_len32_with_seeds(data, length - 64, length, third)
    weak_second = _weak_hash_len32_with_seeds(data, length - 32, second + k1, first)
    first = (first * k1 + _fetch64(data, 0)) & MASK64

    remaining = (length - 1) & ~63
    offset = 0
    while remaining:
        first = (_rotate(first + second + weak_first[0] + _fetch64(data, offset + 8), 37) * k1) & MASK64
        second = (_rotate(second + weak_first[1] + _fetch64(data, offset + 48), 42) * k1) & MASK64
        first ^= weak_second[1]
        second = (second + weak_first[0] + _fetch64(data, offset + 40)) & MASK64
        third = (_rotate(third + weak_second[0], 33) * k1) & MASK64
        weak_first = _weak_hash_len32_with_seeds(data, offset, weak_first[1] * k1, first + weak_second[0])
        weak_second = _weak_hash_len32_with_seeds(data, offset + 32, third + weak_second[1], second + _fetch64(data, offset + 16))
        first, third = third, first
        offset += 64
        remaining -= 64

    return _hash_len16(
        (_hash_len16(weak_first[0], weak_second[0]) + _shift_mix(second) * k1 + third) & MASK64,
        (_hash_len16(weak_first[1], weak_second[1]) + first) & MASK64,
    )


def _lower_tchar_unit(unit: int) -> int:
    """Lower one UTF-16/TCHAR code unit without changing its width."""

    # UE's TCHAR path is a code-unit loop.  Python's Unicode lower() can
    # expand one character into multiple code points, which is not equivalent
    # for an on-wire UTF-16 buffer.  The ASCII range covers UE script paths;
    # retain all other code units exactly and therefore preserve UTF-16 width.
    if 0x41 <= unit <= 0x5A:
        return unit + 0x20
    return unit


def normalize_script_object_path(path: str) -> str:
    """Apply the AsyncLoading2 per-TCHAR path normalization."""

    if not isinstance(path, str):
        raise TypeError("script object path must be a string")
    raw = path.encode("utf-16-le", "surrogatepass")
    units = [int.from_bytes(raw[index : index + 2], "little") for index in range(0, len(raw), 2)]
    normalized = []
    for unit in units:
        if unit in (ord("."), ord(":")):
            unit = ord("/")
        else:
            unit = _lower_tchar_unit(unit)
        normalized.append(unit.to_bytes(2, "little"))
    return b"".join(normalized).decode("utf-16-le", "surrogatepass")


def generate_import_hash_from_object_path(path: str) -> int:
    """Return UE's cleared 62-bit ScriptImport hash for *path*."""

    normalized = normalize_script_object_path(path)
    digest = city_hash64(normalized.encode("utf-16-le", "surrogatepass"))
    return digest & INDEX_MASK


KNOWN_SCRIPT_CLASS_PATHS: Final[tuple[str, ...]] = (
    "/Script/Engine.SkeletalMesh",
    "/Script/Engine.MorphTarget",
    "/Script/ClothingSystemRuntimeCommon.ClothingAssetCommon",
    "/Script/ChaosCloth.ChaosClothConfig",
    "/Script/ChaosCloth.ChaosClothSharedSimConfig",
)

# Exact tagged identities observed in the supplied cooked fixture ImportMaps.
# These are wire values with the ScriptImport type bit included.
KNOWN_SCRIPT_IMPORT_INDEXES: Final[Mapping[str, int]] = {
    "/Script/Engine.SkeletalMesh": 0x42D93E6ACFCE1861,
    "/Script/Engine.MorphTarget": 0x6DD2E79AF866B66F,
    "/Script/ChaosCloth.ChaosClothConfig": 0x6CDA35CF17B2807D,
    "/Script/ChaosCloth.ChaosClothSharedSimConfig": 0x77AAD44F4F12DF08,
    "/Script/ClothingSystemRuntimeCommon.ClothingAssetCommon": 0x55FECAC32905328F,
}


def script_import_index(path: str) -> int:
    """Return the serialized ScriptImport ``FPackageObjectIndex`` value."""

    return SCRIPT_IMPORT_TAG | generate_import_hash_from_object_path(path)


SCRIPT_IMPORTS_BY_HASH: Final[Mapping[int, str]] = {
    identity & INDEX_MASK: path
    for path, identity in KNOWN_SCRIPT_IMPORT_INDEXES.items()
}

SCRIPT_IMPORTS_BY_INDEX: Final[Mapping[int, str]] = {
    identity: path
    for path, identity in KNOWN_SCRIPT_IMPORT_INDEXES.items()
}


def lookup_script_import(identity: int) -> str:
    """Resolve a known low hash or tagged ScriptImport identity.

    Unknown values fail closed.  Both forms are accepted because ImportMap
    stores the tagged ``FPackageObjectIndex`` while the UE generator returns
    the cleared low-62-bit hash.
    """

    if not isinstance(identity, int) or isinstance(identity, bool) or not 0 <= identity <= MASK64:
        raise ScriptImportError(f"ScriptImport identity is not a uint64: {identity!r}")
    type_tag = identity >> 62
    if type_tag not in (0, 1):
        raise UnknownScriptImportError(
            f"identity 0x{identity:016X} is not a hash or ScriptImport value"
        )
    candidate = identity & INDEX_MASK
    path = SCRIPT_IMPORTS_BY_HASH.get(candidate)
    if path is None:
        raise UnknownScriptImportError(f"unknown ScriptImport identity 0x{identity:016X}")
    return path


def lookup_script_class(identity: int) -> str:
    """Resolve a known identity to its terminal class name."""

    path = lookup_script_import(identity)
    return path.rsplit("/", 1)[-1].rsplit(".", 1)[-1]


__all__ = [
    "INDEX_MASK",
    "KNOWN_SCRIPT_CLASS_PATHS",
    "KNOWN_SCRIPT_IMPORT_INDEXES",
    "MASK64",
    "SCRIPT_IMPORTS_BY_HASH",
    "SCRIPT_IMPORTS_BY_INDEX",
    "SCRIPT_IMPORT_TAG",
    "ScriptImportError",
    "UnknownScriptImportError",
    "city_hash64",
    "generate_import_hash_from_object_path",
    "lookup_script_class",
    "lookup_script_import",
    "normalize_script_object_path",
    "script_import_index",
]
