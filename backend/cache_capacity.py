"""Resolve data cache capacities using the compiler's environment snapshot."""

import ctypes
from pathlib import Path
import platform
import re
import sys
from typing import Mapping


_OVERRIDE = "TRITON_CPU_CACHE_SIZES"
_CPU_SYSFS = Path("/sys/devices/system/cpu")
_INT_MAX = (1 << (ctypes.sizeof(ctypes.c_int) * 8 - 1)) - 1
_UINT64_MAX = (1 << 64) - 1
_ENTRY = re.compile(r"([0-9]+)=([0-9]+):([0-9]+)")
_SIZE = re.compile(r"([0-9]+)([KMGTPE]?)")
_CPU_RANGE = re.compile(r"([0-9]+)(?:-([0-9]+))?")


def _positive_decimal(digits: str, maximum: int) -> int:
    digits = digits.lstrip("0")
    if not digits or len(digits) > len(str(maximum)) or int(digits) > maximum:
        raise ValueError(f"expected a positive integer no greater than {maximum}")
    return int(digits)


def _override_capacity(level: int, value: str) -> tuple[int, int]:
    entries = {}
    for entry in value.split(","):
        match = _ENTRY.fullmatch(entry)
        if match is None:
            raise ValueError(f"invalid {_OVERRIDE} entry {entry!r}; expected level=bytes:sharing_cpu_count")
        try:
            cache_level = _positive_decimal(match[1], _INT_MAX)
            capacity = _positive_decimal(match[2], _UINT64_MAX)
            sharing = _positive_decimal(match[3], _UINT64_MAX)
        except ValueError as error:
            raise ValueError(f"invalid {_OVERRIDE} entry {entry!r}: {error}") from error
        if cache_level in entries:
            raise ValueError(f"duplicate L{cache_level} entry in {_OVERRIDE}")
        entries[cache_level] = (capacity, sharing)
    if level not in entries:
        raise ValueError(f"{_OVERRIDE} has no entry for L{level}")
    return entries[level]


def _current_cpu() -> int:
    try:
        sched_getcpu = ctypes.CDLL(None, use_errno=True).sched_getcpu
    except AttributeError as error:
        raise OSError("sched_getcpu is unavailable") from error
    sched_getcpu.argtypes = ()
    sched_getcpu.restype = ctypes.c_int
    cpu = sched_getcpu()
    if cpu < 0:
        raise OSError(ctypes.get_errno(), "sched_getcpu failed")
    return cpu


def _merge_ranges(ranges):
    merged = []
    for first, last in sorted(ranges):
        if merged and first <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(last, merged[-1][1]))
        else:
            merged.append((first, last))
    return tuple(merged)


def _cpu_ranges(value: str):
    ranges = []
    for part in value.split(","):
        match = _CPU_RANGE.fullmatch(part)
        if match is None:
            raise ValueError(f"invalid shared_cpu_list {value!r}")
        first = int(match[1])
        last = int(match[2]) if match[2] is not None else first
        if last < first:
            raise ValueError(f"invalid shared_cpu_list {value!r}")
        ranges.append((first, last))
    return _merge_ranges(ranges)


def _cache_size(value: str) -> int:
    match = _SIZE.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid cache size {value!r}")
    shift = 10 * " KMGTPE".index(match[2] or " ")
    return _positive_decimal(match[1], _UINT64_MAX >> shift) << shift


def _host_capacity(level: int) -> tuple[int, int]:
    try:
        cpu = _current_cpu()
    except OSError as error:
        raise RuntimeError(f"cannot resolve L{level}: {error}") from error

    instances = set()
    try:
        for index in (_CPU_SYSFS / f"cpu{cpu}" / "cache").iterdir():
            if not re.fullmatch(r"index[0-9]+", index.name):
                continue
            if int((index / "level").read_text().strip()) != level:
                continue
            kind = (index / "type").read_text().strip()
            if kind == "Instruction":
                continue
            if kind not in ("Data", "Unified"):
                raise ValueError(f"unexpected cache type {kind!r} in {index}")
            capacity = _cache_size((index / "size").read_text().strip())
            sharing = _cpu_ranges((index / "shared_cpu_list").read_text().strip())
            instances.add((kind, capacity, sharing))
    except (OSError, ValueError) as error:
        raise RuntimeError(f"cannot resolve L{level} on CPU {cpu}: {error}") from error

    if not instances:
        raise RuntimeError(f"no data or unified L{level} cache on CPU {cpu}")
    capacity = sum(size for _, size, _ in instances)
    ranges = [(cpu, cpu)]
    for _, _, sharing in instances:
        ranges.extend(sharing)
    sharing_count = sum(last - first + 1 for first, last in _merge_ranges(ranges))
    return capacity, sharing_count


def resolve_cache_capacity(
    level: int, *, target_triple: str | None, env_vars: Mapping[str, str]
) -> tuple[int, int]:
    """Return (total bytes, sharing CPU count) for one cache level.

    Call from a compilation stage on a cache miss, passing the stage metadata
    as env_vars. A caller using Linux host discovery on a heterogeneous machine
    must keep the compiling thread and the kernel on the same logical CPU.
    """
    if type(level) is not int or not 1 <= level <= _INT_MAX:
        raise ValueError(f"cache level must be a positive int, got {level!r}")
    if _OVERRIDE in env_vars:
        return _override_capacity(level, env_vars[_OVERRIDE])
    if sys.platform != "linux" or target_triple is None or target_triple.split("-", 1)[0] != platform.machine():
        raise RuntimeError(f"resolving L{level} requires {_OVERRIDE} outside native Linux compilation")
    return _host_capacity(level)
