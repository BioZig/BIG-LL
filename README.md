# BIG-LL

Bitsliced genetic algorithm and combinatorial optimization engine written in Zig with Apple Silicon Metal GPU acceleration.

BIG-LL evaluates and recombines bitboard chromosomes directly in CPU registers and GPU ALUs without runtime heap allocations, pointer chasing, or heuristic repair operators.

---

## Technical Invariants

### 1. Zero Runtime Heap Allocation
All population slabs, offspring buffers, deduplication tables, linkage correlation matrices, and island migration rings are pre-allocated at initialization. Generational transitions execute via pointer swapping between dual population slabs (`pop_current`, `pop_next`). Runtime heap allocation in evolutionary loops is 0 bytes.

### 2. Cacheline Packing (64-Byte Alignment)
Chromosomes are stored as contiguous 64-bit word arrays aligned to 64 bytes:
```zig
pub fn Chromosome(comptime L: usize) type {
    const words_len = (L + 63) / 64;
    return struct {
        words: [words_len]u64 align(64),
        fitness: f64,
        hash: u64,
    };
}
```
Each chromosome occupies exactly one 64-byte physical cacheline, eliminating false sharing across worker threads. An island population of 1,024 individuals occupies 64 KB, fitting entirely within the 128 KB L1D cache of an Apple Firestorm P-core.

### 3. Asymmetric SoC Scheduling
Worker threads are pinned to CPU core clusters via QoS classes:
* P-cores (Firestorm, 3.2 GHz, 8-wide decode): `QOS_CLASS_USER_INTERACTIVE` (72% population share, 18% per core).
* E-cores (Icestorm, 2.06 GHz, 4-wide decode): `QOS_CLASS_UTILITY` (28% population share, 7% per core).
* Synchronization: Atomic acquire/release flags backed by a 128-iteration hardware spin loop (`std.atomic.spinLoopHint()`) before yielding.

### 4. Apple Silicon Metal GPU Acceleration (Zero-Copy UMA)
Host CPU and 1,024 Apple GPU ALUs operate on shared physical DRAM via `MTLResourceStorageModeShared`. Chromosome struct strides are passed directly to Metal Shading Language kernels, evaluating batches up to 4,194,304 individuals with zero PCIe transfer overhead.

### 5. Linkage Learning & Logic Multiplexing
* **Linkage Tracking**: Pairwise bit co-occurrence is accumulated over elite bitboards into correlation matrices to identify epistatic building blocks.
* **Logic Multiplexing Recombination**: Offspring pairs are generated via bitwise multiplexing across linkage mask `m`:
  ```text
  c1 = (p1 & m) | (p2 & ~m)
  c2 = (p2 & m) | (p1 & ~m)
  ```
* **Two-Tier Deduplication**: Optional duplicate suppression in O(1) time via direct-mapped `L1Dedup` (Murmur3-style 64-bit hash finalizer) or `AdaptiveDedup` (1024-bit Bloom filter + set-associative LRU-aged cache with entropy bypass threshold `0.35`). `IslandEngine` runs sub-islands with `enable_dedup = false`.

---

## Performance Telemetry

Measured on Apple Silicon M1 (8 CPU cores: 4P + 4E; 8 GPU cores, 8 GB Unified Memory, macOS 26.5.2, Zig `0.16.0-dev.3153+d6f43caad`, `-Doptimize=ReleaseFast`, `lowpowermode=0`, Battery Power 77%).

> **Note:** External framework baselines (DEAP, Jenetics, Pagmo2) are excluded from these tables because no comparative harness exists in this repository. Under `lowpowermode=1` on battery, CPU throughput measured ~44–55% lower (e.g., 9.34M vs. 20.18M evals/s on 8 islands) while Metal batch throughput remained high (1,149.00M evals/s Finance 4.19M; 807.01M evals/s OneMax 4.19M).

### OneMax (L=256)

| Target / Runtime | Cores / Hardware | Population (N) | Latency / Gen (us) | Throughput (evals/sec) |
| :--- | :--- | :--- | :--- | :--- |
| **BIG-LL (1 P-Core)** | 1 Firestorm P-Core | 2,048 | 349.17 | **5,865,381** |
| **BIG-LL (4 P-Cores, Thread Pool)** | 4 Firestorm Cores | 2,048 | 330.45 | **6,197,672** |
| **BIG-LL (4 P-Cores, Islands)** | 4 Firestorm Islands | 4,096 | 225.40 | **18,172,004** |
| **BIG-LL (8 Hetero Cores, Asymmetric)** | 4P (72%) + 4E (28%) | 4,096 | 202.98 | **20,179,187** |
| **BIG-LL (Metal GPU UMA)** | Apple M1 GPU (8 Cores) | 65,536 | 371.22 | **176,544,493** |
| **BIG-LL (Metal GPU Shared Buffer)** | Apple M1 GPU (8 Cores) | 1,048,576 | 1,624.61 | **645,431,449** |
| **BIG-LL (Metal GPU Shared Buffer)** | Apple M1 GPU (8 Cores) | 2,097,152 | 2,683.18 | **781,591,992** |
| **BIG-LL (Metal GPU Shared Buffer)** | Apple M1 GPU (8 Cores) | 4,194,304 | 5,046.04 | **831,207,869** |

### Markowitz Portfolio Optimization (16 Assets, Quadratic Form, Metal GPU)

| Target / Runtime | Hardware | Batch Size (N) | Latency / Batch (us) | Throughput (evals/sec) |
| :--- | :--- | :--- | :--- | :--- |
| **BIG-LL (Metal GPU Shared Buffer)** | Apple M1 GPU (8 Cores) | 131,072 | 557.48 | **235,116,918** |
| **BIG-LL (Metal GPU Shared Buffer)** | Apple M1 GPU (8 Cores) | 1,048,576 | 1,485.76 | **705,749,804** |
| **BIG-LL (Metal GPU Shared Buffer)** | Apple M1 GPU (8 Cores) | 2,097,152 | 1,969.09 | **1,065,034,338** |
| **BIG-LL (Metal GPU Shared Buffer)** | Apple M1 GPU (8 Cores) | 4,194,304 | 3,601.70 | **1,164,534,525** |
| **BIG-LL (Metal GPU Shared Buffer)** | Apple M1 GPU (8 Cores) | 8,388,608 | 6,841.89 | **1,226,065,225** |
| **BIG-LL (Metal Full In-GPU GA, 100 gens)** | Apple M1 GPU (8 Cores) | 131,072 | 333.45 / gen | **393,081,370** |

### Memory Footprint & Scaling Telemetry (Kernel Hardware Counters)

Process resident memory measured via macOS Mach-O kernel hardware counters (`/usr/bin/time -l`) on `big_ll solve data/real/finance/sp500_portfolio.bigd --islands 1 --gens 100 --quiet`:

#### CPU Population Scaling (100 generations, $\Delta \text{Heap}(g) = 0$ in `tests/test_zero_allocation.zig`)
| Population ($N$) | Generational Latency | Throughput | Peak Memory Footprint | Max Resident Set (RSS) | Delta vs $N=128$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **128** | 51.91 $\mu$s | 2,465,767 evals/s | **2.42 MiB** (2,540,480 B) | 6.78 MiB (7,110,656 B) | — (Base Floor) |
| **512** | 174.54 $\mu$s | 2,933,432 evals/s | **2.45 MiB** (2,573,248 B) | 6.81 MiB (7,143,424 B) | +32 KiB |
| **1,024** | 212.95 $\mu$s | 4,808,631 evals/s | **2.52 MiB** (2,638,784 B) | 6.88 MiB (7,208,960 B) | +96 KiB |
| **4,096** | 637.22 $\mu$s | 6,427,963 evals/s | **2.91 MiB** (3,048,448 B) | 7.25 MiB (7,602,176 B) | +496 KiB |
| **16,384** | 2,414.88 $\mu$s | 6,784,601 evals/s | **4.39 MiB** (4,604,864 B) | 8.75 MiB (9,175,040 B) | +1.97 MiB |
| **65,536** | 10,897.37 $\mu$s | 6,013,931 evals/s | **10.41 MiB** (10,912,768 B) | 14.75 MiB (15,466,496 B) | **+7.98 MiB** (128.00 B/ind) |

#### Apple Metal GPU Population Scaling (Shared UMA Buffer via `getSharedChromBuffer`)
When callers pass pointers returned by `getSharedChromBuffer` / `getSharedFitnessBuffer`, GPU execution is zero-copy over `MTLResourceStorageModeShared` (no PCIe transfer). External host pointers trigger one in-RAM `memcpy` into the shared buffer. Initial shared buffers (8 MiB chromosome, 512 KiB fitness) grow lazily ($2\times$) if a larger batch is requested.

| Population ($N$) | Workload / $L$ | Batch Buffer Size | Latency / Batch | Evaluation Throughput | PCIe Transfer |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1,048,576** (1M) | Finance QP (64-bit) | **8.00 MiB** | 1,485.76 $\mu$s | **705.75 Million evals/s** | **0** ($T_{\text{PCIe}} = 0$) |
| **2,097,152** (2M) | Finance QP (64-bit) | **16.00 MiB** | 1,969.09 $\mu$s | **1,065.03 Million evals/s** | **0** ($T_{\text{PCIe}} = 0$) |
| **4,194,304** (4.19M) | Finance QP (64-bit) | **32.00 MiB** | 3,601.70 $\mu$s | **1,164.53 Million evals/s** | **0** ($T_{\text{PCIe}} = 0$) |
| **8,388,608** (8.38M) | Finance QP (64-bit) | **64.00 MiB** | 6,841.89 $\mu$s | **1,226.07 Million evals/s** | **0** ($T_{\text{PCIe}} = 0$) |
| **1,048,576** (1M) | OneMax ($L=256$) | **64.00 MiB** | 1,624.61 $\mu$s | **645.43 Million evals/s** | **0** ($T_{\text{PCIe}} = 0$) |
| **4,194,304** (4.19M) | OneMax ($L=256$) | **256.00 MiB** | 5,046.04 $\mu$s | **831.21 Million evals/s** | **0** ($T_{\text{PCIe}} = 0$) |
| **65,536** (64K) | OneMax ($L=1,024$) | **12.00 MiB** | 575.38 $\mu$s | **113.90 Million evals/s** | **0** ($T_{\text{PCIe}} = 0$) |
| **65,536** (64K) | OneMax ($L=20,480$) | **164.00 MiB** | 4,328.27 $\mu$s | **15.14 Million evals/s** | **0** ($T_{\text{PCIe}} = 0$) |

---

## Domain Adapters

Decouples bitsliced chromosome words from problem domains via zero-heap decoders (`bench_real_domains`, $N=1024$, 300 gens):

| Domain | Adapter | Decoder Logic | Benchmark Instance | Throughput (4 Islands) |
| :--- | :--- | :--- | :--- | :--- |
| **Quantitative Finance** | Reflected Gray Code | Continuous weight normalization and covariance quadratic form | S&P 500 Daily Returns (6 Assets) | 20.84M evals/sec |
| **Power Grid** | MINLP Hybrid | Discrete generator status bitfield + Gray-coded continuous MW dispatch | IEEE RTS-96 (24 Units) | 20.58M evals/sec |
| **Bioinformatics** | Boolean Set | Hardware `@ctz` index extraction for multi-locus epistatic interaction | Marchini et al. GWAS | 16.68M evals/sec |
| **Logistics Routing** | Random Key | Fixed-point keys decoded via in-register `argsort` (repair-free permutations) | CVRPLIB A-n33-k5 | 2.25M evals/sec |
| **Airfoil Aerodynamics** | Reflected Gray Code | B-spline surface coordinates under boundary layer thickness constraints | UIUC NACA 0012 / ClarkY / RAE2822 | 10.12M–10.35M evals/sec |
| **5G MIMO Telecom** | Discrete Key | Channel allocation and power control for SINR sum-rate maximization | 3GPP TR 38.901 UMi | 6.36M evals/sec |

---

## Build & Test

### Requirements
* Zig `0.16.0` (or `0.16.0-dev`).
* macOS for Apple Silicon Metal GPU acceleration; Linux x86_64 / ARM64 for CPU engine.

### Commands
```bash
# Build release executable
zig build -Doptimize=ReleaseFast

# Run all 100 unit and integration tests
zig build test --summary all

# Verify 0 B runtime heap allocation invariant
zig build bench-mem

# Run automated reproduction benchmark suite
bash run_all_benchmarks.sh
```

---

## Swift Native Package

Native Swift bindings with C-ABI bridging are available in [`bindings/swift/`](bindings/swift):

```bash
cd bindings/swift
swift test
swift run BigLLExample
```

---

## CLI Usage

```text
Usage: big_ll solve <input-file> [options]

Subcommands:
  solve <file>       Ingest dataset and execute genetic search

Options:
  --pop <n>          Population size per island (default: 1024)
  --gens <n>         Generation count (default: 200)
  --islands <n>      Number of island demes (default: 4)
  --seed <n>         PRNG seed (default: 42)
  --pretty, -p       Render interactive terminal convergence dashboard
  --plot, --svg <p>  Export publication-grade vector SVG report
  --json             Emit machine-readable JSON output with decoded phenotype
  --save-ir <p>      Compile and serialize raw input to zero-copy .bigd format
  --quiet, -q        Suppress generational terminal output
```

### Examples
```bash
# Interactive terminal solve on portfolio optimization:
./zig-out/bin/big_ll solve data/real/finance/sp500_portfolio.bigd --pretty

# Export publication-grade vector SVG report:
./zig-out/bin/big_ll solve data/real/bioinformatics/marchini_gwas.bigd --plot report.svg

# Headless execution with JSON output for pipeline integration:
./zig-out/bin/big_ll solve data/real/logistics/cvrplib_An33k5.bigd --json --quiet

# Compile raw problem instance to zero-copy .bigd cache:
./zig-out/bin/big_ll solve data/raw/logistics/A-n33-k5.vrp --save-ir /tmp/A-n33-k5.bigd
```

---

## Known Limitations & Design Trade-offs

In keeping with rigorous engineering transparency, `BIG-LL` is architected with specific microarchitectural trade-offs:

1. **Fixed-Width Bitboard Representation**: Chromosomes are encoded as fixed-width bitboards ($L$ bits, multiple of 64). Problems requiring variable-length genotypes (e.g., recursive genetic programming trees) must encode solutions using fixed maximum-bound padding or index-mapped adapters.
2. **Metal GPU Backend Specificity**: The UMA GPU engine (up to 1.23 Billion evals/sec on packed 64-bit Finance QP, 831M evals/sec on OneMax $L=256$) uses native Apple Metal Shading Language (MSL) and `MTLResourceStorageModeShared` (`onemax_eval_kernel`, `finance_eval_kernel`, `ga_reproduce_kernel`). On Linux x86_64 and non-Apple ARM64 systems, `BIG-LL` operates via the multi-island CPU engine; native Vulkan/CUDA backends are not implemented.
   * **Distributed Transport Status**: `src/ipc/distributed.zig` provides the 128-byte `FrameHeader`, `TransportType` enum, and in-memory `NetworkMailbox` ring buffer; `src/ipc/shm.zig` provides anonymous/file-backed shared memory layouts. Multi-node RDMA, MPI, and Thunderbolt DMA wire transports are not yet implemented.
3. **Upfront Static Memory Pre-allocation**: To guarantee the zero runtime heap allocation invariant ($\Delta \text{Heap}(g) = 0$ in `GeneticEngine.step()`, enforced via `CountingAllocator` in `tests/test_zero_allocation.zig`), all CPU memory arenas, dual population slabs, deduplication tables, and linkage matrices are allocated during engine initialization. Note: on the Metal path, initial shared buffers (8 MiB chromosome / 512 KiB fitness) grow lazily ($2\times$) if a larger batch size is requested on a subsequent call.
   * **CPU Footprint:** Base process peak footprint (`ReleaseFast`) is ~2.42 MiB (6.78 MiB max RSS). Scaling from $N = 128$ to $N = 65,536$ adds exactly +8,372,288 bytes (+7.98 MiB, 128.00 B/individual across dual 64-byte-aligned population slabs).
   * **GPU Scaling Bounds:** For packed 64-bit Finance QP chromosomes, $N = 8,388,608$ uses a 64 MiB batch buffer; for $L = 256$ (64 B padded structs), $N = 4,194,304$ uses 256 MiB. Scaling extreme dimension and population simultaneously ($N > 4 \times 10^6, L \ge 4096$) requires gigabytes of contiguous memory upfront ($N \cdot \lceil L/64 \rceil \cdot 8$ bytes $\approx 2.1\text{ GB}$ at $L=4096$, and $>10\text{ GB}$ at $L=20,480$), which exceeds 8 GB / 16 GB unified memory budgets.
4. **Epistatic Linkage Quadratic Scaling ($\mathcal{O}(L^2)$)**: Full pairwise bit co-occurrence tracking scales quadratically with chromosome bit-width. While highly efficient for $L \le 4096$ (fitting in cache/UMA), extreme problem dimensionalities ($L > 65,536$) require sparse block tiling or partitioned linkage learning.
5. **Derivative-Free Gradient Invariance**: `BIG-LL` is designed for non-convex, combinatorial, non-differentiable, or rugged fitness landscapes. For purely smooth, convex continuous objectives, second-order gradient-based solvers or automatic differentiation frameworks (such as MLX or JAX) will converge in fewer function evaluations.

---

## Unix Manual Pages

Complete BSD `mdoc(7)` manual pages are installed automatically to `zig-out/share/man/`:

* **`big-ll(1)`**: Command-line interface, subcommands, island topologies, cluster transports.
* **`libbig_ll(3)`**: C-ABI dynamic library prototypes and native Swift integration.
* **`bigd(5)`**: 128-byte (64-byte aligned) binary container specification.
* **`big-ll-arch(7)`**: Apple Silicon microarchitectural guide, UMA zero-copy, 2.57:1 P/E island balancing.

View installed manuals locally:
```bash
man -M "$PWD/zig-out/share/man" big-ll
```

---

## Authors & Attribution

Created by **Sulkysubject37** (BioZig Systems Research Group).

---

## License

[MIT License](LICENSE) — Copyright (c) 2026 Sulkysubject37.
