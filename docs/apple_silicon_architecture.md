# Apple Silicon Systems Architecture & Microarchitectural Co-Design in BIG-LL

## 1. Executive Summary

Mainstream combinatorial optimization engines and evolutionary frameworks (e.g., DEAP in Python, GAlib in C++, Jenetics in Java) rely on heap-allocated, pointer-chased abstractions that treat the underlying hardware as an opaque virtual machine. On modern System-on-Chip (SoC) architectures like Apple Silicon, these patterns trigger severe architectural penalties: continuous L1/L2 data cache thrashing, translation lookaside buffer (TLB) misses, OS kernel scheduler thrashing across asymmetric cores, and bus serialization across discrete accelerator boundaries.

This document details the systems engineering principles and microarchitectural co-design implemented in **BIG-LL** (Biologically Inspired Genetic Local Learning) to achieve:
* **CPU Throughput:** **20.84M evals/s** (S&P 500, 4 islands), **20.58M evals/s** (IEEE RTS-96, 4 islands), and **20.18M evals/s** (OneMax $L=256$, 8 heterogeneous islands, $N=4,096$) on Apple M1 (`lowpowermode=0`).
* **Metal GPU Throughput (Shared UMA Buffer):** **1,226.07M evals/s** on packed 64-bit Markowitz portfolio QP ($N = 8,388,608$, 64 MiB buffer); **831.21M evals/s** on OneMax ($L = 256, N = 4,194,304$, 256 MiB buffer); **393.08M full-GA evals/s** in `evolveFinance` ($N=131,072$, 100 gens).
* **Memory Invariant:** **0 bytes of dynamic runtime heap allocations** during active CPU evolutionary loops ($\Delta \text{Heap}(g) = 0$), verified via `CountingAllocator` in `tests/test_zero_allocation.zig` (50 generations, $L=256, N=128$).
* **Native Apple Toolchain & Telemetry:** Dynamic SoC core interrogation via `sysctlbyname("hw.perflevel*")`, POSIX thread QoS hints via `pthread_set_qos_class_self_np`, Xcode Instruments signposts via `<os/signpost.h>` (`com.apple.bigll` / `ComputeEngine`), and Swift Package Manager C-ABI bindings (`bindings/swift`, requiring `zig build` first).
* **Hardware-Software Co-Design:** Engineered specifically for the unified memory and heterogeneous core architecture of Apple Silicon (M1 through M4).

---

## 2. Silicon Microarchitecture: M1 Through M4 Generation Progression

Apple Silicon implements a custom ARM64 microarchitecture that differs fundamentally from traditional desktop x86 and server ARM processors in its execution width, out-of-order window, cache hierarchy, and unified memory substrate.

```
+-------------------------------------------------------------------------+
|                  Apple Silicon Performance Core (P-Core)                |
|                                                                         |
|  +--------------------+   +---------------------+   +----------------+  |
|  | 8-Wide Instruction |-->|  630-670+ ROB       |-->| 4 Integer ALUs |  |
|  | Decode & Dispatch  |   |  Reorder Buffer     |   | 2 Branch Units |  |
|  +--------------------+   +---------------------+   | 4 Vector/FP    |  |
|                                                     +----------------+  |
|  +-------------------------------------------------------------------+  |
|  |              128 KB L1 Data Cache (3-4 Cycle Latency)             |  |
|  +-------------------------------------------------------------------+  |
+-------------------------------------------------------------------------+
                                    |
            Fits entire BIG-LL active island population (64 KB)!
```

### 2.1 Multi-Generational Core Evolution

| Architectural Parameter | M1 (Firestorm / Icestorm) | M2 (Avalanche / Blizzard) | M3 (Everest / Sawtooth) | M4 (ARMv9.2-A Generation) |
| :--- | :--- | :--- | :--- | :--- |
| **ISA Architecture** | ARMv8.5-A | ARMv8.6-A | ARMv8.6-A | ARMv9.2-A (SME/NEON) |
| **P-Core Max Clock** | 3.20 GHz | 3.50 GHz | 4.05 GHz | 4.40 GHz |
| **Decode Width (P / E)**| 8-wide / 4-wide | 8-wide / 4-wide | 8-wide / 4-wide | 8-wide / 4-wide |
| **Reorder Buffer (ROB)**| ~630 entries | ~640 entries | ~670 entries | ~700+ entries |
| **L1 Data Cache / Core**| 128 KB (P) / 64 KB (E) | 128 KB (P) / 64 KB (E) | 128 KB (P) / 64 KB (E) | 128 KB (P) / 64 KB (E) |
| **Shared L2 Cache** | 12 MB (P) / 4 MB (E) | 16 MB (P) / 4 MB (E) | 16 MB (P) / 4 MB (E) | 16 MB (P) / 4 MB (E) |
| **System-Level Cache** | 8 MB to 48 MB (Max) | 8 MB to 48 MB (Max) | 8 MB to 48 MB (Max) | 8 MB to 64 MB (Max) |
| **Peak UMA Bandwidth** | 68.25 to 408 GB/s | 100 to 400 GB/s | 100 to 409.6 GB/s | 120 to 546 GB/s |
| **DRAM Protocol** | LPDDR4X / LPDDR5 | LPDDR5 | LPDDR5X | LPDDR5X |

### 2.2 The 128 KB L1 Data Cache Advantage
Standard x86 desktop processors (Intel Raptor Lake, AMD Zen 4/5) allocate 32 KB to 48 KB of L1 Data Cache per core. Apple Silicon provisions a **128 KB L1 Data Cache** per Performance core.

In BIG-LL, a candidate chromosome of bit length $L = 256$ is represented as a contiguous, bitsliced structure:
```zig
pub fn Chromosome(comptime L: usize) type {
    const num_words = (L + 63) / 64;
    return struct {
        words: [num_words]u64 align(64), // 32 contiguous bytes (for L=256)
        fitness: f64,                    // 8 bytes
        hash: u64,                       // 8 bytes
        // 48 bytes payload, padded to 64 bytes via align(64)
    };
}
```
Because `words` enforces `align(64)`, `@alignOf(Chromosome(256))` is 64 bytes. The compiler pads the struct to exactly 64 bytes (`@sizeOf(Chromosome(256)) == 64`).

For an active evolutionary island population of $N = 1,024$ individuals:
$$\text{Footprint} = 1,024 \times 64\text{ bytes} = 65,536\text{ bytes} = 64\text{ KB}$$

Because $64\text{ KB} \le 128\text{ KB}$, a single active sub-population slab fits within the 128 KB L1 Data Cache. The double-buffered slabs total 128 KB before auxiliary linkage matrices and stack state, so hardware cache-miss rates depend on actual linkage tile and working-set pressure (not yet measured with PMC counters).

### 2.3 64-Byte Cacheline and 128-Byte SLC Boundary Alignment
Apple Silicon CPU cores utilize 64-byte L1/L2 cache lines, while the coherent System-Level Cache (SLC) operates with a 128-byte cache line granularity.

BIG-LL aligns its chromosome bitboards to prevent two critical hardware pathologies:
1. **Split-Line Penalty:** By aligning chromosome structures to 64 bytes, every read or write of a 256-bit candidate solution executes in a single L1 cache line transaction without crossing a physical cache line boundary.
2. **False Sharing Elimination:** When parallel worker threads operate on adjacent candidate slots, packing unpadded data causes cores to invalidate each other's cache lines. BIG-LL structures generational slabs such that thread assignments map to isolated cacheline strides, allowing P-cores and E-cores to update candidate slots concurrently without inter-core cache-coherence stalling.

During genetic recombination, bitwise logic multiplexing operates directly across aligned 64-bit vector registers without memory round-trips:
```text
c1 = (p1 & mask) | (p2 & ~mask)
c2 = (p2 & mask) | (p1 & ~mask)
```

---

## 3. Dynamic SoC Topology Discovery & Heterogeneous Scheduling

Apple Silicon SoCs are heterogeneous asymmetric multi-core processors pairing wide, high-clock Performance cores with narrow, energy-efficient Efficiency cores. 

Rather than assuming hardcoded core configurations (e.g. static 4P+4E M1 assumptions), BIG-LL implements **dynamic runtime microarchitectural discovery**.

```
+-------------------------------------------------------------------------+
|                  Apple Silicon Dynamic SoC Architecture                 |
|                                                                         |
|  +--------------------------------+  +--------------------------------+ |
|  |     P-Core Cluster (L2 Cache)  |  |     E-Core Cluster (L2 Cache)  | |
|  |  [P0]   [P1]   [P2]   [P3]...  |  |  [E0]   [E1]   [E2]   [E3]...  | |
|  |  4.05-4.4 GHz, 8-Wide Decode   |  |  2.4-2.8 GHz, 4-Wide Decode    | |
|  |  Weight: 257 (72% load)        |  |  Weight: 100 (28% load)        | |
|  |  QoS: USER_INTERACTIVE (0x21)  |  |  QoS: UTILITY (0x11)           | |
|  +--------------------------------+  +--------------------------------+ |
|                   \                                /                    |
|                    v                              v                     |
|  +-------------------------------------------------------------------+  |
|  |       Unified System-Level Cache (SLC) - 8MB to 128MB             |  |
|  |       Coherent Snoop Filter & Flat UMA LPDDR5X DRAM Bus           |  |
|  +-------------------------------------------------------------------+  |
+-------------------------------------------------------------------------+
```

### 3.1 Dynamic Topology Interrogation via `sysctlbyname`
At initialization, BIG-LL queries Mach-O kernel sysctl performance level nodes to discover the exact physical core configuration:

```zig
pub const CpuTopology = struct {
    total_physical: usize,
    p_cores: usize,
    e_cores: usize,
    is_heterogeneous: bool,

    pub fn get() CpuTopology {
        if (cached) |topo| return topo;
        var topo = CpuTopology{ .total_physical = 1, .p_cores = 1, .e_cores = 0, .is_heterogeneous = false };

        if (builtin.os.tag.isDarwin()) {
            var p_count: u32 = 0;
            var len: usize = @sizeOf(u32);
            if (sysctlbyname("hw.perflevel0.physicalcpu", &p_count, &len, null, 0) == 0 and p_count > 0) {
                topo.p_cores = p_count;
                var e_count: u32 = 0;
                len = @sizeOf(u32);
                if (sysctlbyname("hw.perflevel1.physicalcpu", &e_count, &len, null, 0) == 0) {
                    topo.e_cores = e_count;
                }
                topo.total_physical = topo.p_cores + topo.e_cores;
                topo.is_heterogeneous = (topo.e_cores > 0 and topo.p_cores > 0);
                cached = topo;
                return topo;
            }
        }
        // Fallback for Linux / non-Darwin POSIX environments
        const cpus = std.Thread.getCpuCount() catch 1;
        topo.total_physical = cpus;
        topo.p_cores = cpus;
        cached = topo;
        return topo;
    }
};
```

This dynamically adapts across:
* **M1 / M2 / M3 Base:** 4P + 4E (or 4P + 6E in M4).
* **M1 / M2 / M3 Pro:** 6P + 4E or 8P + 4E.
* **M1 / M2 / M3 Max:** 8P + 4E or 12P + 4E.
* **M1 / M2 / M3 Ultra:** 16P + 4E or 24P + 8E.

### 3.2 Barrier Starvation Elimination: Proportional Asymmetric Weighting
In an island-model parallel genetic algorithm, worker threads evaluate independent sub-populations and periodically synchronize to exchange elite migrants. 

If a symmetric population of $N = 4,096$ is distributed equally across 8 cores (512 candidates per core):
* A Performance core completes 100 generations in $\approx 39.1\text{ ms}$.
* An Efficiency core requires $\approx 100.5\text{ ms}$ for the identical workload.
* In a symmetric barrier, all Performance cores finish early and idle for $\approx 61.4\text{ ms}$ per epoch waiting for Efficiency cores, collapsing overall throughput to $10.01\text{ M evals/sec}$.

BIG-LL dynamically calculates the empirical throughput ratio between Performance and Efficiency clusters:
$$\text{Ratio} = \frac{\text{Clock}_P}{\text{Clock}_E} \times \frac{\text{IPC}_P}{\text{IPC}_E} \times \eta \approx \frac{3.20\text{ GHz}}{2.06\text{ GHz}} \times \frac{8\text{ decode}}{4\text{ decode}} \times 0.83 \approx 2.57 : 1$$

In `src/core/island.zig`, population is dynamically partitioned proportional to detected hardware capacity:
```zig
const topo = pool.CpuTopology.get();
const p_islands = @min(num_islands, topo.p_cores);
const e_islands = num_islands - p_islands;
const use_heterogeneous = topo.is_heterogeneous and e_islands > 0;

// Scaled weights: P-Core = 257, E-Core = 100
const total_weight = if (use_heterogeneous)
    (p_islands * 257 + e_islands * 100)
else
    num_islands;

for (0..num_islands) |i| {
    var isl_pop = sub_pop;
    if (use_heterogeneous) {
        const weight: usize = if (i < p_islands) 257 else 100;
        isl_pop = (total_pop_size * weight) / total_weight;
        isl_pop = @max(isl_pop, SubEngine.elite_size);
    }
    // Instantiate island with capacity-matched workload
}
```
Under this weighting:
* **P-Cores:** Assigned $\approx 72\%$ of total population.
* **E-Cores:** Assigned $\approx 28\%$ of total population.

Both clusters arrive at the migration barrier with balanced latency, reaching **$20.18\text{ Million evaluations/second}$** on 8 heterogeneous CPU islands ($N=4,096, L=256$, `lowpowermode=0`).

### 3.3 Dynamic Quality of Service (QoS) Thread Pinning
To prevent macOS thread scheduler migrations from moving worker threads across clusters during execution, BIG-LL binds thread affinity at spawn based on the discovered P-core count:

```zig
pub fn setWorkerQoSAffinity(worker_id: usize) void {
    if (builtin.os.tag.isDarwin()) {
        const topo = CpuTopology.get();
        if (worker_id < topo.p_cores) {
            // Bind to Performance Cores: maximum frequency, unrestricted execution
            _ = pthread_set_qos_class_self_np(0x21, 0); // QOS_CLASS_USER_INTERACTIVE
        } else {
            // Bind to Efficiency Cores: power-efficient background compute
            _ = pthread_set_qos_class_self_np(0x11, 0); // QOS_CLASS_UTILITY
        }
    }
}
```

### 3.4 Hardware-Assisted User-Space Spin Loops
Standard multi-threaded barriers invoke `std.Thread.yield()`, which traps into the XNU kernel via `sched_yield(2)` or `swtch_pri`. On ARM64 macOS, this incurs:
1. Kernel transition penalty: $\approx 1.2\text{--}2.8\,\mu\text{s}$ per call.
2. Invalidation of out-of-order execution states and branch prediction buffers.

BIG-LL replaces premature kernel yields with a 128-iteration hardware spin loop using `std.atomic.spinLoopHint()`:
```zig
var spin: u32 = 0;
while (@atomicLoad(u32, &worker.command, .acquire) == 0) {
    if (spin < 128) {
        spin += 1;
        std.atomic.spinLoopHint(); // Emits ARM64 'yield' / 'isb'
    } else {
        std.Thread.yield() catch {};
    }
}
```
The ARM64 `yield` instruction signals the core pipeline to deprioritize thread execution slots without relinquishing execution to the OS kernel or triggering context-switch latency.

---

## 4. Dedicated Metal GPU Compute Engine on Unified Memory (UMA)

Traditional discrete GPU acceleration models (CUDA, ROCm) require transferring candidate populations across peripheral buses (PCIe Gen 4/5):
$$T_{\text{PCIe}} = \alpha_{\text{launch}} + \frac{\text{Bytes transferred}}{\text{Bandwidth}_{\text{PCIe}}} \approx 10\text{ to }80\,\mu\text{s}$$

Because evolutionary operators have low arithmetic intensity ($\mathcal{I} \le \mathcal{O}(1)\text{ FLOP/byte}$), discrete accelerators spend more time in bus staging latency than executing instructions on the GPU ALUs.

```
+-------------------------------------------------------------------------+
|                  Apple Silicon Unified Memory (UMA)                     |
|                                                                         |
|  [ Physical LPDDR5/LPDDR5X DRAM - Up to 819.2 GB/s Unified Fabric ]     |
|       ^                                                  ^              |
|       | Zero-Copy Write                                  | Zero-Copy Read
|       v                                                  v              |
|  +--------------------+                          +-------------------+  |
|  | CPU Cores          |                          | Apple GPU         |  |
|  | (P-Cores / E-Cores)|                          | Up to 40-76 Cores |  |
|  +--------------------+                          +-------------------+  |
|           \                                                /            |
|            +----> [ Coherent System-Level Cache (SLC) ] <--+            |
+-------------------------------------------------------------------------+
```

### 4.1 Zero-Copy Flat Memory Fabric (`MTLResourceStorageModeShared`)
Under Apple Silicon's Unified Memory Architecture:
1. The CPU and GPU share the identical physical LPDDR5/LPDDR5X DRAM dies on-package.
2. By configuring buffers with `MTLResourceStorageModeShared`, pointers allocated via `[device newBufferWithLength:options:]` provide a single virtual memory address accessible by both the CPU host and Metal compute command encoders.
3. **PCIe bus transfer overhead is zero ($T_{\text{PCIe}} = 0$)** because there is no discrete bus. When callers supply buffers from `bigll_metal_get_shared_chrom_buffer` / `bigll_metal_get_shared_fit_buffer` (or use `bigll_metal_evolve_finance`), CPU and GPU access the shared buffer directly with zero copying. Passing an external host pointer triggers one host `memcpy` into `shared_chrom_buf`. Initial shared buffers (8 MiB chromosome / 512 KiB fitness) grow lazily ($2\times$) if a larger batch size is requested.

### 4.2 Struct Stride Execution Without AoS-to-SoA Conversion
Standard GPU libraries require converting an array-of-structs (AoS) to a struct-of-arrays (SoA) before dispatch. BIG-LL eliminates intermediate reformatting by passing the exact struct stride directly into the Metal Shading Language (MSL) kernel:

```metal
kernel void onemax_eval_kernel(
    device const ulong* chromosomes [[buffer(0)]],
    device float* fitnesses [[buffer(1)]],
    constant uint& num_words [[buffer(2)]],
    constant uint& stride_words [[buffer(3)]],
    constant uint& pop_size [[buffer(4)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= pop_size) return;
    uint sum = 0;
    device const ulong* chrom = chromosomes + tid * stride_words;
    #pragma unroll
    for (uint i = 0; i < num_words; ++i) {
        sum += popcount(chrom[i]);
    }
    fitnesses[tid] = (float)sum;
}
```
Here, `stride_words = @sizeOf(Chromosome(L)) / sizeof(u64)`. GPU ALUs stream contiguous 64-bit words directly from the host chromosome array with full memory coalescing.

### 4.3 Current MSL Kernel Execution Model (Thread-Per-Candidate)
`src/metal/metal_bridge.m` currently defines three MSL compute kernels: `onemax_eval_kernel`, `finance_eval_kernel`, and `ga_reproduce_kernel`.
Each GPU thread evaluates or reproduces one candidate independently, dispatched via `dispatchThreads:threadsPerThreadgroup:` with threadgroup size capped at 256.
No threadgroup shared memory or SIMDgroup cross-lane shuffle intrinsics (`simd_shuffle_xor`, `simd_prefix_inclusive_sum`) are used in the current implementation; best-fitness extraction inside `bigll_metal_evolve_finance` performs a sequential CPU scan over `shared_fit_buf` after `waitUntilCompleted`. Moving that reduction onto the GPU with SIMDgroup intrinsics is future work.

### 4.4 Hardware Intrinsics: Single-Cycle Popcount & Fused Multiply-Add
* **OneMax Evaluation:** Apple Silicon GPU ALUs execute MSL `popcount()` as a single-cycle native hardware instruction.
* **Markowitz Quadratic Programming (Finance QP):** The covariance quadratic form $\mathbf{w}^T \boldsymbol{\Sigma} \mathbf{w}$ and return dot product $\mathbf{w}^T \boldsymbol{\mu}$ are evaluated using single-cycle fused multiply-add (`fma()`):
  ```metal
  port_var = fma(w[i], row_dot, port_var);
  ```
  This pipelines symmetric matrix-vector operations across GPU execution cores, reaching **1,226.07 Million evaluations/second** at $N = 8,388,608$ (Apple M1, 8 GPU cores).

### 4.5 Memory Bandwidth vs. Arithmetic Intensity Tradeoff
Evaluating a $16 \times 16$ Markowitz covariance matrix reaches higher throughput (1,226.07M evals/s at $N=8.39\text{M}$) than OneMax (831.21M evals/s at $N=4.19\text{M}$). This is governed by DRAM footprint vs. ALU arithmetic intensity:
1. **DRAM Bandwidth Footprint:**
   - OneMax ($L=256$) passes a 64-byte padded struct per candidate ($8.39\text{ MB}$ per batch of 131,072).
   - Finance QP packs 16 4-bit asset weights into a single 64-bit integer ($8\text{ bytes}$ per individual $\to 1.05\text{ MB}$ per batch of 131,072).
   - Finance QP reads **$8\times$ less data from DRAM** than OneMax over the memory bus.
2. **On-Chip Constant Cache Utilization:**
   - The 16 asset returns ($64\text{ bytes}$) and $16 \times 16$ covariance matrix ($1,024\text{ bytes}$) reside permanently inside the GPU's on-chip constant registers / L1 cache.
   - GPU ALUs operate at peak arithmetic saturation without stalling on memory controllers.

---

## 5. Telemetry, Signposts, and Xcode Instruments Profiling

To enable zero-distortion performance instrumentation on production systems, BIG-LL integrates native macOS Signpost telemetry via `<os/signpost.h>` and `<os/log.h>`:

```c
#import <os/signpost.h>
#import <os/log.h>

static os_log_t s_bigll_log = NULL;

void bigll_signpost_init(void) {
    if (!s_bigll_log) {
        s_bigll_log = os_log_create("com.apple.bigll", "ComputeEngine");
    }
}

void bigll_signpost_interval_begin(const char* name, uint64_t id) {
    if (!s_bigll_log) bigll_signpost_init();
    os_signpost_id_t sid = (os_signpost_id_t)(id != 0 ? id : 1);
    os_signpost_interval_begin(s_bigll_log, sid, "BIG-LL Workload", "%{public}s", name ? name : "task");
}

void bigll_signpost_interval_end(const char* name, uint64_t id) {
    if (!s_bigll_log) return;
    os_signpost_id_t sid = (os_signpost_id_t)(id != 0 ? id : 1);
    os_signpost_interval_end(s_bigll_log, sid, "BIG-LL Workload", "%{public}s", name ? name : "task");
}
```

### 5.1 Xcode Instruments Integration
All Metal compute kernel dispatches, generational loops, and island migrations emit signpost intervals under:
* **Subsystem:** `com.apple.bigll`
* **Category:** `ComputeEngine`
* **Intervals:** `"Metal OneMax Eval"`, `"Metal Finance QP Eval"`, `"Metal Evolve Loop"`

When profiled in Xcode Instruments using the **Points of Interest** template, engineers can inspect:
1. Microsecond-level command buffer commit latencies and GPU pipeline occupancy.
2. Direct visual verification of zero pipeline bubbles between back-to-back generational dispatches.
3. Exact correlation between CPU island migration triggers and GPU compute kernel completions.

---

## 6. Native Swift Package C-ABI Bridge (`bindings/swift`)

To provide native ergonomics for Swift and Apple platform developers without sacrificing bare-metal Zig performance, BIG-LL provides a zero-cost Swift package wrapper.

```
+-------------------------------------------------------------------------+
|                         Swift Application Layer                         |
|      let solver = BigLLSolver(chromosomeBits: 256, populationSize: 128)  |
|                                     |                                   |
|                          Zero-Copy C-ABI FFI                            |
|                                     v                                   |
|  +-------------------------------------------------------------------+  |
|  | C-ABI Interface (CBigLL): big_ll_create, big_ll_step, big_ll_eval  |  |
|  +-------------------------------------------------------------------+  |
|                                     |                                   |
|                          Direct Memory Mapping                          |
|                                     v                                   |
|  +-------------------------------------------------------------------+  |
|  | BIG-LL Core Engine (Zig): Static Population Arena & Metal Shaders |  |
|  +-------------------------------------------------------------------+  |
+-------------------------------------------------------------------------+
```

### 6.1 Package Architecture
The package (`bindings/swift/Package.swift`) defines:
* **`CBigLL`**: C-target exposing the exported C-ABI function headers.
* **`BigLL`**: High-level idiomatic Swift wrapper managing solver instances, closures, and direct pointer mapping.
* **`BigLLExample`**: Executable demonstration target.
* **`BigLLTests`**: XCTest suite validating Swift-to-Zig numerical convergence.

### 6.2 Zero-Copy Closure Dispatch
Swift objective evaluation closures receive direct `[UInt64]` word slices without serialization:
```swift
import BigLL

let solver = BigLLSolver(chromosomeBits: 256, populationSize: 128, seed: 42) { words in
    var ones = 0
    for w in words {
        ones += w.nonzeroBitCount
    }
    return Double(ones)
}

solver.run(generations: 50)
print("Optimal Fitness: \(solver.bestFitness)")
```

---

## 7. Comprehensive Systems Telemetry & Benchmark Verification

All benchmarks freshly measured on Apple M1 (4P + 4E, 8 GPU cores, 8 GB RAM, macOS 26.5.2, Zig `0.16.0-dev.3153+d6f43caad`, `-Doptimize=ReleaseFast`, `lowpowermode=0`, Battery Power 77%).

### 7.1 Dedicated Metal GPU Scale Telemetry (`bench_metal`)

Measured using shared UMA buffers (`getSharedChromBuffer` / `getSharedFitnessBuffer`):

| Workload Domain | Population Size ($N$) | Buffer Footprint | Latency / Batch ($\mu\text{s}$) | Evaluation Throughput | Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Finance QP (16 Assets) | 4,096 | 0.03 MiB | 220.18 | 18,602,697 evals/sec | 18.60 M/s |
| Finance QP (16 Assets) | 16,384 | 0.13 MiB | 253.11 | 64,730,430 evals/sec | 64.73 M/s |
| Finance QP (16 Assets) | 65,536 | 0.50 MiB | 373.02 | 175,689,527 evals/sec | 175.69 M/s |
| Finance QP (16 Assets) | 131,072 | 1.00 MiB | 557.48 | 235,116,918 evals/sec | 235.12 M/s |
| Finance QP (16 Assets) | 262,144 | 2.00 MiB | 972.03 | 269,687,036 evals/sec | 269.69 M/s |
| Finance QP (16 Assets) | 524,288 | 4.00 MiB | 1,508.15 | 347,636,319 evals/sec | 347.64 M/s |
| Finance QP (16 Assets) | 1,048,576 | 8.00 MiB | 1,485.76 | 705,749,804 evals/sec | **705.75 M/s** |
| Finance QP (16 Assets) | 2,097,152 | 16.00 MiB | 1,969.09 | 1,065,034,338 evals/sec | **1,065.03 M/s** |
| Finance QP (16 Assets) | 4,194,304 | 32.00 MiB | 3,601.70 | 1,164,534,525 evals/sec | **1,164.53 M/s** |
| Finance QP (16 Assets) | 8,388,608 | 64.00 MiB | 6,841.89 | 1,226,065,225 evals/sec | **1,226.07 M/s** |
| OneMax ($L=256$) | 4,096 | 0.25 MiB | 233.16 | 17,567,383 evals/sec | 17.57 M/s |
| OneMax ($L=256$) | 16,384 | 1.00 MiB | 247.55 | 66,184,220 evals/sec | 66.18 M/s |
| OneMax ($L=256$) | 65,536 | 4.00 MiB | 371.22 | 176,544,493 evals/sec | 176.54 M/s |
| OneMax ($L=256$) | 262,144 | 16.00 MiB | 983.42 | 266,563,400 evals/sec | 266.56 M/s |
| OneMax ($L=256$) | 1,048,576 | 64.00 MiB | 1,624.61 | 645,431,449 evals/sec | **645.43 M/s** |
| OneMax ($L=256$) | 2,097,152 | 128.00 MiB | 2,683.18 | 781,591,992 evals/sec | **781.59 M/s** |
| OneMax ($L=256$) | 4,194,304 | 256.00 MiB | 5,046.04 | 831,207,869 evals/sec | **831.21 M/s** |

#### High-Dimensional Problem Scaling ($N = 65,536$ candidates per batch)

| Dimension ($L$) | 64-bit Words | Batch Memory | Latency / Batch ($\mu\text{s}$) | Evaluation Throughput | Rate |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $L = 256$ bits | 4 words | 4.00 MiB | 342.92 | 191,111,630 evals/sec | **191.11 M/s** |
| $L = 512$ bits | 8 words | 8.00 MiB | 359.46 | 182,317,921 evals/sec | **182.32 M/s** |
| $L = 1,024$ bits | 16 words | 12.00 MiB | 575.38 | 113,901,040 evals/sec | **113.90 M/s** |
| $L = 2,048$ bits | 32 words | 20.00 MiB | 777.37 | 84,304,771 evals/sec | **84.30 M/s** |
| $L = 4,096$ bits | 64 words | 36.00 MiB | 1,090.89 | 60,075,947 evals/sec | **60.08 M/s** |
| $L = 8,192$ bits | 128 words | 68.00 MiB | 1,974.46 | 33,191,832 evals/sec | **33.19 M/s** |
| $L = 20,480$ bits | 320 words | 164.00 MiB | 4,328.27 | 15,141,399 evals/sec | **15.14 M/s** |

### 7.2 CPU Multi-Core Scaling (`bench_throughput`, `bench_real_domains`)

| Topology | Workload Configuration | Latency / Gen ($\mu\text{s}$) | Evaluation Throughput |
| :--- | :--- | :--- | :--- |
| 1 Performance Core | OneMax ($N=2048, L=256$) | 349.17 | 5.87 M/s |
| 4 Performance Cores (Thread Pool) | OneMax ($N=2048, L=256$) | 330.45 | 6.20 M/s |
| 4 Performance Cores (Islands) | OneMax ($N=2048, L=256$) | 126.31 | 16.21 M/s |
| 4 Performance Cores (Islands) | OneMax ($N=4096, L=256$) | 225.40 | 18.17 M/s |
| 8 Heterogeneous Cores (Asymmetric) | OneMax ($N=4096, L=256$) | 202.98 | **20.18 M/s** |
| 4 Performance Cores (Islands) | S&P 500 Finance ($N=1024$) | 49.14 | **20.84 M/s** |
| 4 Performance Cores (Islands) | IEEE RTS-96 ($N=1024$) | 49.76 | **20.58 M/s** |

### 7.3 Note on External Framework Comparisons

Comparative numbers for DEAP, GAlib, Pagmo, and cuGA have been removed because no reproducible comparative harness exists in this repository. All throughput figures above are produced directly by `zig build bench`, `zig build bench-metal`, and `zig build bench-real`.

---

## 8. Distributed Transport Status (`src/ipc/`)

`src/ipc/distributed.zig` currently provides:
* A 128-byte, 64-byte aligned `FrameHeader` definition (`magic = "BIGN"`, `version = 1`).
* A `TransportType` enum (`shm`, `mpi`, `rdma`, `mesh`).
* A lock-free in-memory `NetworkMailbox` ring buffer for unit testing and interface staging.

`src/ipc/shm.zig` implements anonymous and file-backed shared memory population layouts. Multi-node Thunderbolt PCIe DMA, InfiniBand/RoCE RDMA, `kqueue(2)` polling, and MPI network transports are **not yet implemented**.

---

## 9. Verification, Test Suite & Benchmark Reproduction

The BIG-LL test suite consists of **100/100 passing unit and integration tests** verifying all mathematical invariants, bitboard operations, Metal shaders, dynamic topology interrogation, and C-ABI Swift bindings.

### Full Test Suite Execution
```bash
# Execute all 100 core unit and integration tests
zig build test --summary all
```

### Zero-Allocation Invariant Audit
```bash
# Verifies that exactly 0 bytes are allocated during evolutionary loops
zig build bench-mem
```

### Swift Package Verification
```bash
cd bindings/swift
swift test
swift run BigLLExample
```

### Metal GPU Benchmark Execution
```bash
zig build bench-metal
```

### CPU Multi-Core Benchmark Execution
```bash
zig build bench
```
