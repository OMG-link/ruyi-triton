# Threads per program instance

A Triton program instance corresponds to a GPU thread block, which contains
several warps. On the CPU backend a program instance can run a loop with
several threads that stay on one cluster and share its L2. It builds on
[program instance parallelism](09-Program-Instance-Parallelism.md).

## Usage

```python
@triton.jit
def kernel(x_ptr, out_ptr, sum_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * N
    for i in tl.dev.parallel(0, N, BLOCK):      # num_warps threads
        offs = base + i + tl.arange(0, BLOCK)
        tl.store(out_ptr + offs, tl.load(x_ptr + offs) * 2.0)
    tl.store(sum_ptr + pid,                      # one thread, after the join
             tl.sum(tl.load(out_ptr + base + tl.arange(0, N))))

kernel[(grid,)](x, out, sums, N=4096, BLOCK=128, num_warps=4)
```

* `tl.dev.parallel(start, end, step, schedule="static")` is used like
  `tl.range`. Its iterations are independent, and the code after the loop
  starts when all threads are done (fork/join). `schedule` hands the n
  iterations to the W threads: `"static"` (the default, as OpenMP's
  `schedule(static)`) gives thread `t` one contiguous range, the first
  `n % W` threads one iteration more; `"round-robin"` gives it iterations
  `t, t + W, t + 2W, ...`. It becomes the forall's `cpar.schedule` attribute,
  which `--cpar-distribute-loops` reads. Code outside such loops runs on one
  thread.
* Values defined before the loop (pointers, scalars) are shared by the
  threads. Tensors created in the body belong to the iteration.
* `tl.dev.alloc` sits directly in the kernel body, so its buffers are
  allocated before the loop and shared by the threads of the instance,
  whatever the placement; an `spm` buffer lives in the instance's slot share,
  like a GPU's shared memory. Per-thread scratch is a buffer `num_warps`
  times as large, indexed by the thread that runs the iteration. Thread `t`
  runs iterations `t, t + W, ...`, so that thread is `(i // step) % W` for
  the iteration starting at `start + i`:

  ```python
  W: tl.constexpr = tl.dev.num_threads()
  scratch = tl.dev.alloc((W, BLOCK), tl.float32, placement="local")
  for i in tl.dev.parallel(0, N, BLOCK):
      mine = scratch + ((i // BLOCK) % W) * BLOCK   # this thread's row
      ...
  ```

  `tl.dev.num_threads()` (patch 0017) is the kernel's resolved `num_warps`
  as a `tl.constexpr`, like Gluon's `gl.num_warps()`. A loop
  `for t in tl.dev.parallel(0, tl.dev.num_threads())` gives one iteration
  per thread, `t` being the thread, which is how a kernel splits work the
  way an OpenMP `parallel for schedule(static)` does.
* The body must not assign to a variable defined before the loop: there is
  no value to carry between iterations (compile error). Writes of different
  iterations to the same element race; nothing checks for it.
* Nested `tl.dev.parallel` loops: only the outermost one is distributed,
  inner ones run sequentially in each thread.

## `num_warps`

`num_warps` is the number of threads W of a program instance, used as is
when > 0. When 0 (the default) it is resolved from the kernel source before
the cache key is computed (`CPUBackend.resolve_options`, through the generic
hook of patch 0021): the size of the first domain of the kernel's board
configuration, i.e. one cluster, if the kernel or a JIT function it calls
uses `tl.dev.parallel`, and 1 otherwise. The resolved value is the kernel's
`num_warps` and part of its cache key; a different `num_warps` recompiles.

The runtime gives every program instance exactly W CPUs, and with them W
scratchpad shares (`metadata.cpu_threads` is W), whether or not the kernel
still forks a parallel region after compilation; a one-iteration
`tl.dev.parallel` loop that the compiler folds away keeps its W CPUs. A
kernel without parallel region launched with `num_warps` = W > 1 runs on one
CPU and leaves the other W - 1 of its slot idle: this is how a single thread
gets the scratchpad of several CPUs, e.g. a whole cluster's.

## Pipeline

```
tl.dev.parallel loop
  │ Triton code generator (patch 0015): scf.forall (%iv) = (lb) to (ub) step (s)
  ▼
TTIR ─ triton-shared-opt ─► linalg on tensors, the scf.forall unchanged
  │ buddy-opt --cpar-distribute-loops=num-threads=W   (before bufferization)
  ▼
scf.forall (%t) in (W) {
  scf.for %iv = lb + t*s to ub step s*W { body }
} {cpar.threads}
  │ --one-shot-bufferize: the thread forall is a parallel region, tensors
  │ written inside get private buffers; --buffer-deallocation-pipeline
  │ --cpar-forall-to-parallel
  ▼
cpar.parallel num_threads(W) { ^bb0(%tid, %nt): scf.for ... cpar.yield }
  │ lowering to the LLVM dialect, the region stays nested
  │ --cpar-outline-to-runtime                          (last)
  ▼
llvm.func internal @kernel__cpar0(%ctx, %tid, %nt) { load captures; body }
llvm.call @__cpar_parallel(@kernel__cpar0, %ctx, W)
```

Both the IME and the standard pipeline of `backend/compiler.py` run these
passes. `--cpar-distribute-loops` with W = 1 turns the loop into a plain
`scf.for`, so no region is created.

The detour through a thread forall matters: bufferizing a sequential loop
may legally reuse one buffer for a temporary of all iterations (e.g. when
CSE hoisted the `tensor.empty` out of the loop). Run by several threads,
that buffer would be shared.

`cpar.parallel` is an automatic allocation scope, so stack buffers inside it
are per thread. buddy-mlir also exposes `wrapInParallelRegion`,
`distributeLoop` and `distributeForall` (`CPar/CParTransforms.h`) for passes
that create parallel regions themselves.

## Runtime ABI

```c
void __cpar_parallel(void (*fn)(void *ctx, int64_t tid, int64_t nthreads),
                     void *ctx, int64_t nthreads);
```

It calls `fn(ctx, tid, nthreads)` for every `tid` in `[0, nthreads)` and
returns when all calls are done. Called by the leader of a slot of S CPUs,
it runs the ids `0, S, 2S, ...` itself and posts the region to the other
workers of the slot (helper `m` runs `m, m + S, ...`). Called anywhere else
(single CPU slot, nested region, outside a launch) it runs the ids one after
the other on the calling thread. The kernel always sees `nthreads = W`.

## The warp running an iteration

`tl.dev.warp_id()` (patch 0018), valid only inside a `tl.dev.parallel` loop
(its verifier), returns as int32 the warp in `[0, num_warps)` that runs the
current iteration. A warp runs one iteration at a time and finishes it before
it gets another, so resources indexed by it belong to the iteration while it
runs: a row of per-warp scratch, or the warp's scratchpad share. On the CPU
backend a warp is a CPU of the instance's slot and the value is its position
in the slot, the CPU's offset from the slot's first CPU when the
configuration lists consecutive CPUs. It lowers to the runtime's
`tcrt_warp_id`. Index per-warp resources by it, never by the loop's
iteration variable: how iterations are handed to warps is the backend's
choice.

```python
scratch = tl.dev.alloc((tl.dev.num_threads(), BLOCK), tl.float32, placement="local")
for i in tl.dev.parallel(0, N, BLOCK):
    mine = scratch + tl.dev.warp_id() * BLOCK
```

## Where a kernel runs (deprecated, debugging only)


`tl.dev.current_cpu()` and `tl.dev.os_thread_id()` (patch 0016) are
deprecated and only for debugging `tl.dev.parallel`; they warn when a kernel
using them is compiled and do not belong in real kernels. They return, as
int32, the CPU (`sched_getcpu`) and Linux thread id of the thread executing
the call; inside a `tl.dev.parallel` loop, of the thread running the
iteration. They are `tt.dev.current_cpu` / `tt.dev.os_thread_id`, which write
a dedicated resource so that no pass merges or hoists them, and
triton-shared lowers them to calls of the runtime's `tcrt_current_cpu` /
`tcrt_os_thread_id`.

## Trace

`<TRITON_CPAR_TRACE_FILE>.threads`: one row per call `fn(ctx, tid, nthreads)`,
`instance,region,tid,nthreads,os_tid,cpu,start_ns,end_ns`.

## Constraints

* No synchronization inside a region and no reduction across threads:
  reduce per thread into memory and combine after the loop.
* W is a compile-time value.
* Captured values are passed through a context struct; `llvm.noalias` of
  the kernel arguments does not reach the outlined function (see TODO).

## Tests

`python/examples/test_program_instance_parallel.py`; buddy-mlir lit tests
`tests/Dialect/CPar/` and `tests/Conversion/CPar/`; triton-shared lit test
`test/Conversion/TritonToLinalgExperimental/parallel_forall.mlir`.
