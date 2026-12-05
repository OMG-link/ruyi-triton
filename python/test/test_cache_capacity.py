from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import pytest
import triton
import triton.language as tl
from triton._C.libtriton import get_cache_invalidating_env_vars
from triton.backends.triton_shared import cache_capacity
from triton.backends.triton_shared.compiler import CPUBackend
from triton.backends.triton_shared.driver import CPUDriver
from triton.runtime._async_compile import AsyncCompileMode
from triton.runtime.jit import MockTensor


OVERRIDE = "TRITON_CPU_CACHE_SIZES"
NATIVE_TARGET = f"{platform.machine()}-unknown-linux-gnu"
CROSS_TARGET = "riscv64-unknown-linux-gnu" if platform.machine() != "riscv64" else "x86_64-unknown-linux-gnu"


def write_cache(root, cpu, index, level, kind, size, sharing):
    directory = root / f"cpu{cpu}" / "cache" / f"index{index}"
    directory.mkdir(parents=True)
    for field, value in zip(("level", "type", "size", "shared_cpu_list"), (level, kind, size, sharing)):
        (directory / field).write_text(f"{value}\n")


@pytest.mark.skipif(sys.platform != "linux", reason="native discovery requires Linux")
def test_current_cpu_topology(tmp_path, monkeypatch):
    write_cache(tmp_path, 0, 8, 1, "Data", "32K", "0")
    write_cache(tmp_path, 0, 1, 1, "Instruction", "64K", "0")
    write_cache(tmp_path, 0, 0, 3, "Unified", "2M", "0-3")
    write_cache(tmp_path, 0, 2, 4, "Unified", "1M", "0-2")
    write_cache(tmp_path, 0, 6, 4, "Unified", "1M", "2,0-1")
    write_cache(tmp_path, 0, 7, 4, "Data", "512K", "0,2-4")
    write_cache(tmp_path, 1, 3, 1, "Data", "64K", "1")
    write_cache(tmp_path, 1, 4, 2, "Unified", "256K", "1")
    monkeypatch.setattr(cache_capacity, "_CPU_SYSFS", tmp_path)
    cpu = 0
    monkeypatch.setattr(cache_capacity, "_current_cpu", lambda: cpu)

    def resolve(level):
        return cache_capacity.resolve_cache_capacity(level, target_triple=NATIVE_TARGET, env_vars={})

    assert resolve(1) == (32 << 10, 1)
    assert resolve(3) == (2 << 20, 4)
    assert resolve(4) == (1536 << 10, 5)
    with pytest.raises(RuntimeError, match="L2.*CPU 0"):
        resolve(2)
    cpu = 1
    assert resolve(1) == (64 << 10, 1)
    assert resolve(2) == (256 << 10, 1)


@pytest.fixture
def forbid_host_probe(tmp_path, monkeypatch):
    write_cache(tmp_path, 0, 3, 2, "Unified", "256K", "0")
    monkeypatch.setattr(cache_capacity, "_CPU_SYSFS", tmp_path)

    def fail(*args):
        pytest.fail("unexpected CPU or sysfs probe")

    with monkeypatch.context() as patch:
        patch.setattr(cache_capacity, "_current_cpu", fail)
        patch.setattr(Path, "iterdir", fail)
        yield


def test_override_and_cross_target(forbid_host_probe):
    resolve = cache_capacity.resolve_cache_capacity
    env = {OVERRIDE: "1=32768:1,9=18446744073709551615:18446744073709551615"}
    assert resolve(9, target_triple=NATIVE_TARGET, env_vars=env) == (2**64 - 1, 2**64 - 1)
    assert resolve(1, target_triple=CROSS_TARGET, env_vars=env) == (32768, 1)
    with pytest.raises(ValueError, match=f"{OVERRIDE}.*L2"):
        resolve(2, target_triple=NATIVE_TARGET, env_vars=env)
    with pytest.raises(RuntimeError, match=f"L1.*{OVERRIDE}"):
        resolve(1, target_triple=CROSS_TARGET, env_vars={})
    with pytest.raises(ValueError, match="positive int"):
        resolve(0, target_triple=NATIVE_TARGET, env_vars={})


def test_non_linux_requires_override(forbid_host_probe, monkeypatch):
    resolve = cache_capacity.resolve_cache_capacity
    with monkeypatch.context() as patch:
        patch.setattr(cache_capacity.sys, "platform", "darwin")
        assert resolve(1, target_triple=NATIVE_TARGET, env_vars={OVERRIDE: "1=32768:1"}) == (32768, 1)
        with pytest.raises(RuntimeError, match=f"L1.*{OVERRIDE}"):
            resolve(1, target_triple=NATIVE_TARGET, env_vars={})


@pytest.mark.parametrize("value", [
    "", "1=32:1,", "1=32:1,2=bad:1", " 1=32:1", "1=32:1\n", "+1=32:1",
    "1=+32:1", "1=32:-1", "1=32K:1", "1=0:1", "0=32:1", "1=32:0",
    "1=32:1,01=64:2", "2147483648=32:1", "1=18446744073709551616:1",
    "1=32:18446744073709551616",
])
def test_invalid_override(value, forbid_host_probe):
    with pytest.raises(ValueError, match=OVERRIDE):
        cache_capacity.resolve_cache_capacity(1, target_triple=NATIVE_TARGET, env_vars={OVERRIDE: value})


@triton.jit
def capacity_kernel(output):
    tl.store(output, 1)


def compile_worker(cache_root, cpu, expect_probe, asynchronous, target_triple, lookup_capacity):
    from triton.compiler import compiler

    triton.runtime.driver.set_active(CPUDriver())
    make_ttir = CPUBackend.make_ttir
    value = get_cache_invalidating_env_vars().get(OVERRIDE)
    raw_value = None if value is None else value.encode("utf-8", "surrogateescape")
    assert raw_value == os.environb.get(OVERRIDE.encode())

    def current_cpu():
        assert expect_probe, "cache reuse or an override should skip host probing"
        return cpu

    def with_capacity(mod, metadata, options):
        metadata["test_capacity"], metadata["test_sharing"] = cache_capacity.resolve_cache_capacity(
            1, target_triple=options.target_triple, env_vars=metadata
        )
        return make_ttir(mod, metadata, options)

    cache_capacity._CPU_SYSFS = cache_root
    cache_capacity._current_cpu = current_cpu
    if lookup_capacity:
        CPUBackend.make_ttir = staticmethod(with_capacity)

    def warmup():
        return capacity_kernel.warmup(MockTensor("float32"), grid=(1,), target_triple=target_triple)

    if asynchronous:
        def reject_worker_snapshot():
            raise AssertionError("worker collected a new environment snapshot")

        compiler.get_cache_invalidating_env_vars = reject_worker_snapshot
        with ThreadPoolExecutor(max_workers=1) as executor, AsyncCompileMode(executor):
            first = warmup().result()
    else:
        first = warmup()

    assert warmup() is first
    if lookup_capacity:
        print(json.dumps([first.hash, first.metadata.test_capacity, first.metadata.test_sharing]))
    else:
        print(json.dumps([first.hash, getattr(first.metadata, OVERRIDE)]))


@pytest.mark.skipif(sys.platform != "linux", reason="CPU compiler integration requires Linux")
def test_compilation_cache_identity(tmp_path):
    cache = tmp_path / "triton-cache"
    sysfs = tmp_path / "sysfs"
    write_cache(sysfs, 0, 3, 1, "Data", "32K", "0")
    write_cache(sysfs, 1, 2, 1, "Data", "96K", "1")

    def compile_in_process(
        override, *, cpu=0, expect_probe=False, asynchronous=False,
        target_triple=NATIVE_TARGET, cache_dir=cache, check=True,
    ):
        env = dict(os.environ, TRITON_CACHE_DIR=str(cache_dir), TRITON_ALWAYS_COMPILE="0")
        if override is None:
            env.pop(OVERRIDE, None)
        else:
            env[OVERRIDE] = override
        result = subprocess.run(
            [sys.executable, __file__, str(sysfs), str(cpu), str(int(expect_probe)), str(int(asynchronous)),
             target_triple, "1"],
            env=env, capture_output=True, text=True, check=False,
        )
        if not check:
            return result
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout.splitlines()[-1])

    discovered = compile_in_process(None, expect_probe=True)
    assert discovered[1:] == [32768, 1]
    assert compile_in_process(None, cpu=1) == discovered
    rediscovered = compile_in_process(None, cpu=1, expect_probe=True, cache_dir=tmp_path / "fresh-cache")
    assert rediscovered == [discovered[0], 98304, 1]

    first = compile_in_process("1=32768:1")
    assert compile_in_process("1=32768:1") == first
    second = compile_in_process("1=65536:4", asynchronous=True)
    assert first[1:] == [32768, 1]
    assert second[1:] == [65536, 4]
    assert len({discovered[0], first[0], second[0]}) == 3

    for value in ("", "ON"):
        invalid = compile_in_process(value, check=False)
        assert invalid.returncode != 0
        assert f"invalid {OVERRIDE} entry {value!r}" in invalid.stderr

    cross = compile_in_process("1=65536:4", target_triple=CROSS_TARGET)
    assert cross[1:] == [65536, 4]
    missing = compile_in_process(None, target_triple=CROSS_TARGET, check=False)
    assert missing.returncode != 0
    assert f"resolving L1 requires {OVERRIDE}" in missing.stderr


@pytest.mark.skipif(sys.platform != "linux", reason="CPU compiler integration requires Linux")
def test_non_utf8_override_is_validated_only_on_lookup(tmp_path):
    def compile_in_process(raw_override, lookup_capacity, cache_dir):
        env = dict(os.environb)
        env.update({
            OVERRIDE.encode(): raw_override,
            b"TRITON_CACHE_DIR": os.fsencode(cache_dir),
            b"TRITON_ALWAYS_COMPILE": b"0",
        })
        return subprocess.run(
            [sys.executable, __file__, str(tmp_path), "0", "0", "0", NATIVE_TARGET, str(int(lookup_capacity))],
            env=env, capture_output=True, text=True, check=False,
        )

    hashes = set()
    for raw_override in (b"\xff", b"\xfe"):
        result = compile_in_process(raw_override, False, tmp_path / "no-lookup")
        assert result.returncode == 0, result.stderr
        kernel_hash, snapshot = json.loads(result.stdout.splitlines()[-1])
        assert snapshot.encode("utf-8", "surrogateescape") == raw_override
        hashes.add(kernel_hash)
    assert len(hashes) == 2

    result = compile_in_process(b"\xff", True, tmp_path / "lookup")
    assert result.returncode != 0
    assert f"ValueError: invalid {OVERRIDE} entry '\\udcff'" in result.stderr


if __name__ == "__main__":
    compile_worker(
        Path(sys.argv[1]), int(sys.argv[2]), bool(int(sys.argv[3])), bool(int(sys.argv[4])),
        sys.argv[5], bool(int(sys.argv[6])),
    )
