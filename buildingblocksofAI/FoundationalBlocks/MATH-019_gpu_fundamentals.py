#!/usr/bin/env python3
"""
MATH-019 - GPU Fundamentals: CUDA, Memory Hierarchy, and Device Placement
==========================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

CPU-only EDUCATIONAL SIMULATION of GPU computing for ML: device placement, .to("cuda") semantics, the memory
hierarchy, host<->device transfers, kernel launches, warps, GEMM saturation. Run this file: exit 0, < 120 s, no GPU.

1. Concept Summary (ELI5)
-------------------------
A CPU is like two brilliant chefs who each cook one dish at a time very fast; a GPU is like a giant kitchen with
thousands of simple cooks who each do one tiny step, like stirring. Machine learning is mostly simple math repeated
billions of times, so thousands of slow cooks beat two fast chefs, but only if every cook keeps ingredients on their
tiny table (fast, small memory) instead of walking to a far warehouse (big, slow memory). Moving ingredients from
your desk (CPU RAM) to that kitchen (GPU memory) crosses a narrow bridge that charges a fixed toll plus a fee per
box, so one big truck beats a thousand envelopes. The kitchen foreman also takes a fixed fee for every instruction
he reads aloud, so one big instruction beats a thousand tiny ones. This module simulates the whole kitchen on a
CPU, so you can watch tolls, fees, and misplaced ingredients without owning a GPU.

2. Use Cases
------------
Use case 1 - Preparing a training loop for GPU
You finished prototyping on a laptop CPU and now want the same script to train on a GPU machine. The card's "Device placement"
method is the checklist: detect the best available device, move the model to it, move the input and target tensors to the same
device, and verify consistency with assertions. This module simulates each step. SimulatedAccelerator.to() reproduces
.to("cuda") semantics: a same-device call is a no-op that returns the tensor unchanged, while a cross-device call allocates
on the destination and streams the bytes, appending an entry to a transfer log you can inspect. The happy-path scenario moves
a simulated weight matrix and a batch, asserts that every operand sits on cuda:0, runs the matmul, and copies only the small
result back to the CPU for printing, so you see the minimal set of transfers a correct loop performs. The scenario also logs
the selected device at startup, because the card's failure signal "training runs on CPU when GPU is available" is silent by
nature: nothing crashes, steps are just ten to a hundred times slower. After the demo, the checklist becomes muscle memory:
resolve the device once, move durable state once, move each batch once, assert before computing. The same skeleton works for
Apple's MPS backend by changing only the detection helper, which is why placement code should always flow through one function.

Use case 2 - Diagnosing device-mismatch errors
Every multi-device PyTorch program eventually meets this crash: RuntimeError: Expected all tensors to be on the same device,
but found at least two devices, cuda:0 and cpu! It fires the moment an operation combines tensors that live on different
devices, and the traceback usually points at an innocent-looking line such as logits = model(batch). This module reproduces
the error on demand in simulated form so you can practice reading it calmly. The EdgeCaseScenario places a linear layer's
weights on cuda:0 but forgets to move the bias, lets the simulated add raise a PyTorch-style message, then shows the two
habits that prevent it: assert device consistency at the top of each training step, and move the batch to the model's device
rather than shuffling the model around. The Exercise 3 solution goes further and parses the error message to extract the two
device names programmatically, mirroring what you do mentally when debugging: identify the two devices, find the tensor that
never got moved, move it once. The lesson generalizes: labels, attention masks, class weights, and optimizer state are the
usual forgotten tensors, because the crash only appears at the first operation that mixes them. A device-consistency
assertion placed at the top of the step turns that late, confusing crash into an immediate and actionable one.

Use case 3 - Understanding throughput limits
The GemmThroughputScenario answers a practical question: for which matrix sizes is a GPU actually faster, and when does it
hit its ceiling? The simulation sweeps n from 32 to 8192 for an n-by-n-by-n matrix multiply and computes throughput from an
analytical model with a 19.5 TFLOP/s peak, a five-microsecond launch overhead, and an efficiency term that grows with
parallelism. Three regimes appear. For tiny matrices, around n equal to 32, the launch overhead dwarfs the arithmetic and a
plain CPU core can even win. As n grows, thousands of thread blocks fill the 108 simulated streaming multiprocessors and
throughput climbs. Beyond n of roughly a thousand, the curve flattens near the peak: the chip is saturated, and bigger
matrices buy only marginal gains. The printed table and the throughput figure let you locate the crossover and saturation
points yourself. The card's principle "parallelism, not clock speed, drives GPU speed" becomes visible as a curve rather
than a slogan. The same reasoning explains real observations such as batch size 1 being slow for language-model inference
while batch 32 is nearly free per token: small work cannot occupy thousands of cores. The card's evaluation section names
"performance awareness" as a criterion; reading this curve fluently is that awareness in one picture. Run the same sweep
with real timings and a profiler before buying bigger hardware.

Use case 4 - Sizing host-device transfers and overlapping them
Host-to-device transfers are the toll bridge of GPU computing: every crossing costs a fixed overhead of about 12
microseconds plus the payload divided by link bandwidth, roughly 12 GB/s for PCIe. The TransferCostScenario turns that
formula into a table and a figure. A 4 KiB payload spends almost its entire 12.3 microsecond trip on the fixed toll; the
streaming term only catches up at about 144 KiB, and the toll stays above ten percent until about 1.24 MiB. The practical
rule falls out of the arithmetic: batch your transfers, because one 64 MiB copy costs about the same per byte as sixteen
copies of 4 MiB but skips fifteen fixed tolls. The scenario then simulates the second lever, overlapping compute and
transfer: while the GPU crunches batch i, the host streams batch i+1, so total time drops from about 11.3 ms to about 6.3
ms for eight batches. Real training loops get the same effect from DataLoader workers and prefetching. The counterpoint
is equally practical: moving a 16 MiB model every step instead of once burns about 26.8 milliseconds per ten steps in the
simulation, exactly the needless-transfer pattern the card warns about. Counting transfers in your own loop, as the
EdgeCaseScenario does, is the cheapest performance audit you will ever run.

Use case 5 - Reading the memory hierarchy when optimizing
The MemoryHierarchyScenario prints the pyramid every CUDA programmer memorizes: registers (kilobytes, near-instant,
private to each thread), shared memory and L1 (about 192 KiB per SM, tens of nanoseconds, shared inside a block), L2
cache (tens of MB, a couple hundred nanoseconds), HBM global memory (tens of GB, hundreds of nanoseconds, off-chip), and
host RAM reached only over the PCIe bridge. The scenario derives two working facts from the table. First, the
arithmetic-intensity balance: with 19.5 TFLOP/s against 1.5 TB/s, the simulated GPU must sustain about 12.5
floating-point operations per byte read to stay compute-bound, which is why a naive matrix multiply becomes compute-bound
only around n of 75, and why tiling into shared memory, reusing each loaded element many times, is the canonical
optimization. Second, latency ratios: global memory is hundreds of times slower than registers, so fusion, doing all the
work while data sits in registers, beats round-trips through global memory. The KernelLaunchScenario completes the
picture: 2000 tiny kernels cost about 10.1 ms, mostly launch overhead, while one batched kernel doing identical work
takes about 68 microseconds. The placement puzzle at the end tests whether you can match each clue to a level before the
answer key prints. Keep this pyramid beside any kernel profile: most slow kernels are slow because they live in the
wrong tier.

Use case 6 - Timing GPU work correctly
GPU execution is asynchronous: launching a kernel returns in about half a microsecond, and the device chews through its
queue later. Code that reads a timer immediately after a launch measures enqueueing, not execution. The
KernelLaunchScenario demonstrates the trap with 2000 simulated tiny kernels: the naive host timer reports about 1.0 ms,
while a synchronize call that drains the queue reveals about 10.1 ms, a tenfold underestimate. The card lists "comparing
CUDA timings without synchronization" as a common pitfall for exactly this reason. The fix is a habit: call
torch.cuda.synchronize(), or use CUDA events that timestamp on the device, before stopping any wall-clock timer, and
time regions rather than single launches. The same care applies to benchmark reports: a step time quoted without
synchronization is a lower bound, not a measurement. The scenario also connects the queue to the launch-overhead story:
each launch carries about five microseconds of fixed cost, so a loop of tiny kernels keeps the GPU idle most of the
time, which is why fused kernels, bigger batches, and CUDA graphs, which replay many launches for one overhead, exist.
When you profile, prefer the framework's GPU profiler over hand-rolled timers: it records device-side truth, including
memory traffic per level of the hierarchy, which is usually where the real bottleneck hides.

Use case 7 - Writing device-portable code (CPU, CUDA, MPS)
Real projects run on heterogeneous machines: a CUDA rack server, an Apple Silicon laptop using the MPS backend, and a
CPU-only CI runner. The card asks for a helper that returns the best available device and logs it, and this module
implements detect_best_device(): try torch.cuda.is_available(), then torch.backends.mps.is_available(), then fall back to
cpu. The DevicePlacementScenario prints the real answer for this sandbox, cpu, because no CUDA or MPS device exists
here, next to the simulated cuda:0 used for teaching, so the two layers never blur. Portability also means knowing the
backends' differences, which the card lists as pitfalls: some operations are not implemented on MPS, so a portable
script needs a graceful fallback; cuda:0 versus cuda:1 matters on multi-GPU boxes, so scripts that hardcode one index
break on the second GPU; and device-quiet code that hardcodes cpu can silently ignore an expensive GPU, the failure
signal the evaluation section names. Keep the device decision in exactly one function, log the choice at startup, count
devices with torch.cuda.device_count() when scheduling work, assert consistency in the training step, and rehearse
placement logic on CPU-only machines, which is precisely what this module's simulation demonstrates: the whole
device-placement choreography can be practiced end to end, safely and deterministically, without owning a GPU.

3. Assumptions
--------------
- Python 3.12.x on Linux; numpy 2.x; matplotlib 3.9.x (headless Agg); versions printed at startup.
- CRITICAL ENVIRONMENT FACT: this sandbox has NO CUDA GPU (CPU-only). All GPU behavior below is an EDUCATIONAL
  SIMULATION (numpy arrays plus analytical timing models); simulated times are microseconds from formulas, never
  measurements of real hardware; no real CUDA/MPS call is made anywhere.
- torch, when importable, is used ONLY for CPU tensor device-semantics demos (the .device attribute, same-device .to()
  no-op, cuda/mps availability flags). The import is guarded; without it the module prints "SKIPPED (torch
  unavailable)" and still exits 0, with or without a GPU.
- Hardware constants are approximate order-of-magnitude figures modeled on an A100-class datacenter GPU (2020): 108
  SMs, 19.5 FP32 TFLOP/s, 1.555 TB/s HBM, ~40 MB L2, ~192 KiB shared/L1 and ~256 KiB registers per SM, PCIe ~12
  GB/s, ~5 us launch overhead, ~12 us per-transfer overhead. They teach ratios, not product benchmarks.
- Card interpretations: (a) "compare CPU and GPU timings" becomes the analytical GPU model PLUS one real wall-clock
  CPU matmul (n=1024), labeled machine-dependent; (b) MPS is Apple-only and appears only as an availability check;
  (c) one simulated GPU "cuda:0" ("cuda" aliases it; "cuda:1" raises an informative error); (d) the transfer model
  is symmetric H2D/D2H (approximately true for PCIe); (e) kernel-launch overhead is a single constant.
- Scope limits: no CUDA compilation, no numba/cupy, no network; the only writes are the figures in figures/ next to
  this file. Runtime budget: under 120 s (typically 15-30 s, mostly the torch import).

4. Source Datasets
------------------
All data are synthetic, generated in-code with FIXED SEED 42 (np.random.default_rng(42) for arrays;
random.seed(42) and np.random.seed(42) at import and in main()). License: generated by this module, CC0.
- Weight matrix float32 (256, 128) and batch float32 (32, 256), standard normal: DevicePlacementScenario and
  Exercise1Solution (seed field); Exercise 3: model float32 (64, 32), batch float32 (8, 64), labels int64 (8,).
- Edge-case model: float32 (2048, 2048) = 16 MiB via np.ones (no RNG involved).
- Sweep tables (transfers, GEMM sizes) come from the analytical formulas in SimulatedAccelerator, not data files.

5. Working Code
---------------
- canonical_device(): validates/aliases device names ("cuda" -> "cuda:0"), informative errors.
- MemoryLevel + MEMORY_HIERARCHY: the educational capacity/latency table.
- SimulatedTensor: a numpy array with a device label ("cpu"/"cuda:0").
- SimulatedAccelerator (the SimulatedDevice class): .to() placement semantics with a transfer log, latency model
  time = fixed + bytes/bandwidth, kernel-launch queue with fixed per-launch overhead, add/matmul with
  PyTorch-style mismatch errors, assert_consistent(), synchronize(), GEMM model.
- detect_best_device(): the card's real helper (cuda -> mps -> cpu).
- Seven Scenario classes (placement, threads/blocks/warps, hierarchy + puzzle, transfers + overlap, kernel
  launches + synchronize, GEMM saturation, mismatch / needless transfers / CPU fallback), eli5, solutions, figures.

6. ELI5 Code Walkthrough
------------------------
Open eli5_walkthrough() below: it narrates, for a 5-year-old, a tiny box of 16 numbers crossing the toll bridge,
a 96-marble kernel in warps of 32, and why the foreman's 5 us fee makes one big instruction cheaper than many tiny ones.

7. Visualization
-----------------
Exact figure files saved under figures/ next to this module:
- figures/MATH019_fig1_memory_hierarchy.png : memory hierarchy, capacity vs read latency (log-log), by location.
- figures/MATH019_fig2_transfer_time_vs_batch.png : transfer time vs payload, overhead region and amortization point marked.
- figures/MATH019_fig3_gemm_throughput.png : GEMM throughput vs size, GPU saturation vs CPU, crossover marked.

8. Expected Outcomes
--------------------
Deterministic given seed 42; the only machine-dependent number is the real wall-clock CPU matmul. Environment:
torch importable True (or "SKIPPED (torch unavailable)"); real best device: "cpu".
- Placement: 3 transfers, 180,224 bytes, ~51.02 us; matmul compute ~0.12 us (moving the data ~440x the math);
  same-device .to() identity True.
- CUDA model (n = 1,000,000): block 256 -> grid 3907, 8 warps/block, 31,256 warps, ~289 per SM (vs 64 resident).
- Hierarchy: balance ~12.5 FP32 ops per byte; naive GEMM compute-bound only above n ~ 75; HBM ~450x register
  latency, ~2.25x L2 latency.
- Transfers: 4 KiB -> ~12.34 us (~97% overhead); 1 MiB -> ~99.38 us (~12%); 64 MiB -> ~5,604 us (~0.2%);
  overhead = streaming at 144,000 B; 10% amortization at 1,296,000 B (~1.24 MiB); overlap 1.79x for 8 batches.
- Kernels: 2000 tiny kernels ~10,063 us vs one batched ~68.2 us (~147x); unsynchronized timing ~1,000 us (~10x low).
- GEMM: CPU wins at n=32; GPU first wins at n=64; first >= 90% of 19.5 TFLOP/s at n=1024 (~17.6 TFLOP/s); n=8192
  ~19.3 TFLOP/s (~99%); real CPU matmul n=1024 machine-dependent (order 5-80 ms).
- Edge cases: mismatch names "cuda:0 and cpu"; sloppy loop 20 transfers / 335.5 MB / ~28,202 us vs clean 1
  transfer / 16.8 MB / ~1,410 us (~28.2 s per 10,000 steps); CPU-fallback step ~42,950 us vs ~122 us (~352x).
- Figures: three non-blank PNGs in figures/ with labeled axes and legends.

9. Exercises
------------
Exercise 1 (device-aware batch runner): write a helper that selects the best available device and logs it, place
a simulated weight matrix and a batch there, run a matmul with device-consistency checks, and copy the result back
to the host. Hints: SimulatedAccelerator.to() and assert_consistent(); a same-device .to() must copy nothing.
Exercise 2 (transfer amortization): with transfer_time_us(bytes) = 12 + bytes/12000, tabulate transfer time for
payloads from 4 KiB to 64 MiB and find the smallest payload whose fixed overhead is at most 10% of the total.
Hints: solve fixed/(fixed + bytes/bandwidth) = 0.10 algebraically, then verify; compare with figure 2's marker.
Exercise 3 (fix a device mismatch): a training step raises "Expected all tensors to be on the same device, but
found at least two devices, cuda:0 and cpu!". Diagnose which tensors are misplaced, apply the standard fix, and
re-run. Hints: parse the two device names out of the message; move the small per-step data to the model's device.

10. Exercise Solutions
----------------------
The three exercises are implemented as runnable dataclasses executed by main(): Exercise1Solution (placement
with checks and a transfer audit), Exercise2Solution (transfer-time table plus the analytic amortization point),
Exercise3Solution (catch, diagnose, repair, and re-run a simulated device-mismatch traceback).
"""

# . Purpose: learning module for card
# MATH-019 ("GPU Fundamentals"): CPU-only educational simulation of device
# placement, memory hierarchy, transfer costs, and kernel launches.

from __future__ import annotations

import math
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless backend: must be set BEFORE importing pyplot
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# torch is OPTIONAL: only used for CPU device-semantics demos; without it the module still exits 0.
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
CPU_DEVICE = "cpu"
GPU_DEVICE = "cuda:0"  # the one simulated GPU; "cuda" is an alias for it

random.seed(SEED)  # fixed seeds at import time; main() reseeds as entry point
np.random.seed(SEED)

# --- Small shared helpers (DRY: used everywhere below) ---

def section(title: str) -> None:
    """Print a uniform section banner so the console output stays readable."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")

def fmt_bytes(n: float) -> str:
    """Human-readable byte count, e.g. 144000 -> '140.6 KiB'."""
    value = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024.0 or unit == "GiB":
            return f"{value:,.1f} {unit}" if unit != "B" else f"{int(value):,} B"
        value /= 1024.0
    return f"{value:,.1f} GiB"

def canonical_device(device: str) -> str:
    """Validate a device name and map aliases, mimicking torch.device."""
    if not isinstance(device, str):
        raise TypeError(f"Device must be a string like 'cpu' or 'cuda', got {type(device).__name__}: {device!r}")
    cleaned = device.strip().lower()
    if cleaned == "cpu":
        return CPU_DEVICE
    if cleaned in ("cuda", "cuda:0"):
        return GPU_DEVICE
    raise ValueError(f"Unknown device {device!r}: this simulation supports 'cpu' and 'cuda' (one simulated GPU, 'cuda:0').")

def detect_best_device() -> str:
    """Best REAL device for this process: 'cuda', 'mps' or 'cpu' (card workflow)."""
    if TORCH_AVAILABLE:
        if torch.cuda.is_available():
            return "cuda"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and getattr(mps, "is_available", lambda: False)():
            return "mps"
    return "cpu"

# --- The (educational, approximate) memory hierarchy table ---

@dataclass(frozen=True)
class MemoryLevel:
    """One tier of the GPU memory hierarchy (all numbers approximate)."""
    name: str              # tier name as used in CUDA docs
    scope: str             # who can reach this memory
    capacity: str          # human-readable typical capacity
    capacity_bytes: float  # order-of-magnitude typical capacity
    latency_ns: float      # order-of-magnitude typical read latency
    bandwidth: str         # order-of-magnitude typical bandwidth
    location: str          # 'on-chip', 'on-board' or 'host' (for figure 1)

# Approximate A100-class (2020) order-of-magnitude figures; teaching ratios, not benchmarks.
MEMORY_HIERARCHY: List[MemoryLevel] = [
    MemoryLevel("Registers", "private to each thread",
                "~256 KiB per SM (64K x 32-bit)", 2.6e5, 1.0, "in-instruction (no trip)", "on-chip"),
    MemoryLevel("Shared memory / L1", "shared by threads of one block",
                "~192 KiB per SM", 2.0e5, 30.0, "~128 bytes/clock per SM", "on-chip"),
    MemoryLevel("L2 cache", "shared by all blocks on the chip",
                "~40 MB per GPU", 4.0e7, 200.0, "~5 TB/s", "on-chip"),
    MemoryLevel("HBM / GDDR (global)", "all threads; host reaches it via transfers",
                "40-80 GB", 4.0e10, 450.0, "~1.5 TB/s", "on-board"),
    MemoryLevel("Host RAM over PCIe", "CPU-side; each GPU access is a transfer",
                "64-256 GB", 6.4e10, 1.0e4, "~12 GB/s (the link)", "host"),
]

# --- The simulated device model (SimulatedDevice / SimulatedAccelerator) ---

@dataclass
class SimulatedTensor:
    """A numpy array with a device label ('cpu'/'cuda:0'), like torch.Tensor."""
    data: np.ndarray
    device: str

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise TypeError(f"SimulatedTensor needs a numpy ndarray, got {type(self.data).__name__}")
        if self.device not in (CPU_DEVICE, GPU_DEVICE):
            raise ValueError(f"Invalid device {self.device!r}: use 'cpu' or 'cuda:0' via SimulatedAccelerator.to().")

    @property
    def nbytes(self) -> int:
        """Payload bytes this tensor occupies."""
        return int(self.data.nbytes)

    def describe(self) -> str:
        """One-line description used in printed demos."""
        return f"SimulatedTensor(shape={self.data.shape}, dtype={self.data.dtype}, device='{self.device}', {self.nbytes:,} bytes)"

@dataclass
class KernelRecord:
    """One entry in the simulated kernel-launch queue."""
    name: str
    elements: int
    grid: int              # number of blocks launched
    block: int             # threads per block
    warps_per_block: int   # block threads padded to warps of 32
    compute_us: float      # simulated device-side compute time
    launch_overhead_us: float  # fixed cost paid per launch

@dataclass
class TransferRecord:
    """One host<->device copy recorded by the simulation."""
    source: str
    dest: str
    nbytes: int
    time_us: float
    reason: str  # why the copy happened; used to spot needless transfers

@dataclass
class SimulatedAccelerator:
    """Educational CPU-only model of a CPU + one GPU system (SimulatedDevice).

    Analytical formulas, constants approximate (A100-class): .to() placement semantics with a full
    transfer log, transfer latency = fixed_overhead + bytes / bandwidth, a kernel-launch queue with
    a fixed per-launch overhead, PyTorch-style mismatch errors, and a saturating GEMM timing model.
    All times are simulated microseconds from formulas; no real CUDA is touched.
    """
    sm_count: int = 108                    # streaming multiprocessors
    max_warps_per_sm: int = 64             # resident warps per SM
    kernel_launch_overhead_us: float = 5.0
    host_api_cost_us: float = 0.5          # host-side cost to enqueue a launch
    host_transfer_overhead_us: float = 12.0
    host_link_bandwidth: float = 12.0      # GB/s, effective PCIe gen3 x16
    gpu_memory_bandwidth: float = 1555.0   # GB/s, HBM-class
    peak_tflops: float = 19.5              # FP32 peak
    cpu_peak_gflops: float = 50.0          # one CPU core doing matmul
    cpu_call_overhead_us: float = 0.1      # numpy call overhead (per op)
    kernel_queue: List[KernelRecord] = field(default_factory=list)
    transfer_log: List[TransferRecord] = field(default_factory=list)

    # ---- placement: the .to(device) semantics ----
    def to(self, tensor: SimulatedTensor, device: str, reason: str = "") -> SimulatedTensor:
        """Mimic tensor.to(device): same device -> no copy; else stream bytes (logged)."""
        if not isinstance(tensor, SimulatedTensor):
            raise TypeError(f"Expected a SimulatedTensor, got {type(tensor).__name__}; build one or move it through this accelerator.")
        target = canonical_device(device)
        if tensor.device == target:
            return tensor  # no-op, exactly like torch on the same device
        time_us = self.transfer_time_us(tensor.nbytes)
        self.transfer_log.append(TransferRecord(tensor.device, target, tensor.nbytes, time_us, reason))
        return SimulatedTensor(np.array(tensor.data, copy=True), target)  # the copy stands in for bytes crossing the link

    def transfer_time_us(self, nbytes: float) -> float:
        """Simulated transfer time: fixed toll + payload / link bandwidth."""
        return self.host_transfer_overhead_us + nbytes / (self.host_link_bandwidth * 1e3)

    def transfer_summary(self, label: str = "transfers") -> str:
        """One-line summary of everything that crossed the link so far."""
        count, moved = len(self.transfer_log), sum(r.nbytes for r in self.transfer_log)
        spent = sum(r.time_us for r in self.transfer_log)
        return f"{label}: {count} transfers, {moved:,} bytes, {spent:,.2f} us simulated"

    def transfers_with(self, reason_contains: str) -> List[TransferRecord]:
        """Log entries whose reason matches (needless-transfer audit)."""
        return [r for r in self.transfer_log if reason_contains in r.reason]

    # ---- mismatch detection and consistency ----
    def _same_device_or_raise(self, a: SimulatedTensor, b: SimulatedTensor, op: str) -> None:
        """Raise a PyTorch-style RuntimeError if operands disagree on device."""
        if a.device != b.device:
            raise RuntimeError(
                "Expected all tensors to be on the same device, but found at "
                f"least two devices, {a.device} and {b.device}! (simulated "
                f"'{op}' op) Move one with .to('{a.device}') or .to('{b.device}').")

    def assert_consistent(self, *tensors: SimulatedTensor, context: str) -> None:
        """Card control 'assert device consistency in training steps': fail fast."""
        devices = sorted({t.device for t in tensors})
        if len(devices) > 1:
            raise AssertionError(f"Device-consistency check failed in {context}: tensors span devices {devices}. Move them to one device before computing.")

    # ---- operations (kernels run through the launch queue) ----
    def launch_kernel(self, name: str, elements: int, bytes_touched: int, block: int = 256) -> KernelRecord:
        """Simulate one launch: grid = ceil(elements/block) blocks; warps of 32."""
        if not isinstance(block, int) or not 1 <= block <= 1024:
            raise ValueError(f"Block size must be an int in 1..1024, got {block!r}")
        if elements < 0 or bytes_touched < 0:
            raise ValueError("elements and bytes_touched must be non-negative")
        grid = max(1, math.ceil(elements / block))
        warps = (block + 31) // 32  # a partial warp is padded to 32 threads
        compute_us = bytes_touched / (self.gpu_memory_bandwidth * 1e3)
        record = KernelRecord(name, elements, grid, block, warps, compute_us, self.kernel_launch_overhead_us)
        self.kernel_queue.append(record)
        return record

    def synchronize(self) -> float:
        """Drain the launch queue; returns total device time. Real GPUs are asynchronous: only a
        synchronize (or a CUDA event) observes completion, so timing without it measures enqueue cost only."""
        total = sum(r.launch_overhead_us + r.compute_us for r in self.kernel_queue)
        self.kernel_queue.clear()
        return total

    def add(self, a: SimulatedTensor, b: SimulatedTensor) -> SimulatedTensor:
        """Elementwise a + b (broadcasts like torch); same-device enforced."""
        self._same_device_or_raise(a, b, "add")
        out = a.data + b.data
        self.launch_kernel("elementwise_add", int(out.size), a.nbytes + b.nbytes + int(out.nbytes))
        return SimulatedTensor(out, a.device)

    def matmul(self, a: SimulatedTensor, b: SimulatedTensor) -> SimulatedTensor:
        """2-D matrix product a @ b; same-device and shape enforced."""
        self._same_device_or_raise(a, b, "matmul")
        if a.data.ndim != 2 or b.data.ndim != 2:
            raise ValueError(f"matmul needs 2-D operands, got shapes {a.data.shape} and {b.data.shape}")
        if a.data.shape[1] != b.data.shape[0]:
            raise ValueError(f"Shape mismatch: {a.data.shape} @ {b.data.shape} is invalid (inner dimensions must agree).")
        out = a.data @ b.data
        self.launch_kernel("sgemm", int(out.size), a.nbytes + b.nbytes + int(out.nbytes))
        return SimulatedTensor(out, a.device)

    def gemm_time_us(self, n: int, device: str) -> float:
        """Simulated n x n by n FP32 matmul time. GPU: launch overhead + 2n^3 / (peak * efficiency(n));
        efficiency grows with n because small grids cannot fill 108 SMs. CPU: 2n^3 / core GFLOP/s + call overhead."""
        if n < 1:
            raise ValueError(f"Matrix size must be >= 1, got {n}")
        target, flops = canonical_device(device), 2.0 * n ** 3
        if target == GPU_DEVICE:
            efficiency = (n * n) / (n * n + 256.0 * 256.0)
            return self.kernel_launch_overhead_us + flops / (self.peak_tflops * 1e12 * efficiency) * 1e6
        return self.cpu_call_overhead_us + flops / (self.cpu_peak_gflops * 1e9) * 1e6

# --- Scenarios (happy path + edge cases), one class each ---

class Scenario:
    """Base class for every demo (DRY): a title plus a fresh accelerator."""
    title: str = "Scenario"

    def __init__(self) -> None:
        self.acc: SimulatedAccelerator = SimulatedAccelerator()  # fresh: no queue/log leaks across demos

    def run(self) -> None:
        """Execute the scenario; every subclass overrides this."""
        raise NotImplementedError

class DevicePlacementScenario(Scenario):
    """Happy path: deliberate placement of model, batch, and result."""
    title = "Scenario 1 | Happy path: deliberate device placement"

    def run(self) -> None:
        print(f"Best REAL device for this process: '{detect_best_device()}' (no CUDA GPU, no Apple MPS in this sandbox)")
        if TORCH_AVAILABLE:
            t = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            u = t.to("cpu")
            mps = getattr(torch.backends, "mps", None)
            mps_ok = bool(mps.is_available()) if mps is not None else False
            print(f"torch {torch.__version__}: t.device = {t.device}, t.is_cuda = {t.is_cuda}; same-device .to('cpu') returns the same object: {u is t}")
            print(f"torch.cuda.is_available() = {torch.cuda.is_available()}; torch.backends.mps.is_available() = {mps_ok} (Apple-Silicon only)")
        else:
            print("SKIPPED (torch unavailable): CPU device-semantics demo not run.")
        print("\nNow the SIMULATED layer (educational model, no real GPU):")
        rng = np.random.default_rng(SEED)
        weight = SimulatedTensor(rng.standard_normal((256, 128), dtype=np.float32), CPU_DEVICE)
        batch = SimulatedTensor(rng.standard_normal((32, 256), dtype=np.float32), CPU_DEVICE)
        print(f"  same-device .to('cpu') is a no-op returning the same object: {self.acc.to(weight, 'cpu') is weight}")
        model_g = self.acc.to(weight, "cuda", reason="model weights: once at startup")
        batch_g = self.acc.to(batch, "cuda:0", reason="input batch: once per batch")
        self.acc.assert_consistent(model_g, batch_g, context="forward pass")
        out_g = self.acc.matmul(batch_g, model_g)
        out_cpu = self.acc.to(out_g, "cpu", reason="small result copied to host")
        for rec in self.acc.transfer_log:
            print(f"  transfer {rec.source:>7} -> {rec.dest:<7} {rec.nbytes:>8,} B in {rec.time_us:>8.2f} us  ({rec.reason})")
        print(f"  {self.acc.transfer_summary('placement transfers')}")
        kernel = self.acc.kernel_queue[0]
        spent = sum(r.time_us for r in self.acc.transfer_log)
        print(f"  the matmul itself (device-side compute) took {kernel.compute_us:.3f} us; moving the data cost {spent / kernel.compute_us:.0f}x more")
        print(f"  result: shape {out_cpu.data.shape} on device '{out_cpu.device}' (back on the host, safe to print)")

class CudaExecutionModelScenario(Scenario):
    """The CUDA execution model: threads, blocks, grids, and warps of 32."""
    title = "Scenario 2 | CUDA execution model: threads, blocks, grids, warps"

    def run(self) -> None:
        print("Vocabulary: a THREAD does one tiny job; a BLOCK (<= 1024 threads) shares memory on one SM; the GRID is all")
        print("blocks of one launch; a WARP is 32 threads in lockstep -- the real unit of execution (multiples of 32 avoid waste).\n")
        n = 1_000_000
        print(f"Simulated launch covering n = {n:,} elements:")
        print(f"{'block':>6} {'grid':>7} {'warps/block':>12} {'total warps':>12} {'warps/SM':>9}  note")
        for block in (32, 64, 128, 256, 512, 1024):
            grid = math.ceil(n / block)
            warps = (block + 31) // 32
            total, per_sm = grid * warps, grid * warps / self.acc.sm_count
            note = ("oversubscribed: SMs time-share the warps" if per_sm > self.acc.max_warps_per_sm
                    else "all warps resident at once")
            print(f"{block:>6} {grid:>7,} {warps:>12} {total:>12,} {per_sm:>9.1f}  {note} (tail waste {(grid * block - n) / n * 100:.2f}%)")
        rec = self.acc.launch_kernel("demo_elementwise", n, 12 * n, block=256)
        print(f"\nlaunch_kernel(block=256) -> grid {rec.grid:,} blocks x {rec.warps_per_block} warps/block; compute {rec.compute_us:.2f} us + launch overhead {rec.launch_overhead_us:.1f} us")

class MemoryHierarchyScenario(Scenario):
    """The memory hierarchy table, derived ratios, and a placement puzzle."""
    title = "Scenario 3 | Memory hierarchy and a placement puzzle"

    PUZZLE: Tuple[Tuple[str, str], ...] = (
        ("A few hundred KiB in total, split into tiny private slots of 32-bit words, one set per thread, as fast as the chip's own clock.", "registers"),
        ("About 192 KiB shared by the threads of ONE block; the programmer explicitly loads matrix tiles into it before computing.", "shared memory / L1"),
        ("Tens of MB shared by ALL blocks; every global-memory read passes through it first.", "L2 cache"),
        ("Tens of GB, off-chip but soldered on the GPU board; every thread can reach it at roughly 1.5 TB/s.", "HBM / GDDR global memory"),
        ("Hundreds of GB next to the CPU; the GPU reaches it only by paying a bridge toll of ~12 us plus ~12 GB/s.", "host RAM (over PCIe)"),
    )

    def run(self) -> None:
        print("Approximate, order-of-magnitude figures modeled on an A100-class datacenter GPU (2020); purpose: the RATIOS.\n")
        print(f"{'level':<22} {'capacity':<28} {'latency':>9}  {'scope'}")
        for lvl in MEMORY_HIERARCHY:
            print(f"{lvl.name:<22} {lvl.capacity:<28} {lvl.latency_ns:>7.0f} ns  {lvl.scope}")
        registers, shared, l2, hbm = MEMORY_HIERARCHY[:4]
        balance = (self.acc.peak_tflops * 1e12) / (self.acc.gpu_memory_bandwidth * 1e9)
        print(f"\nFact 1 (arithmetic intensity): the GPU needs {balance:.1f} FP32 ops per byte (19.5 TFLOP/s / 1.555 TB/s) to stay compute-bound;")
        print(f"a naive GEMM does n/6 ops per byte, so it is memory-bound below n ~ {6.0 * balance:.0f} -- why tiling into {shared.name} is canonical.")
        print(f"Fact 2 (latency ratios): HBM is {hbm.latency_ns / registers.latency_ns:.0f}x slower than registers, {hbm.latency_ns / l2.latency_ns:.2f}x slower than L2.")
        print("\nPlacement puzzle (guess before the answer key prints):")
        for i, (clue, _) in enumerate(self.PUZZLE, 1):
            print(f"  clue {i}: {clue}")
        print("\nAnswer key:")
        for i, (_, answer) in enumerate(self.PUZZLE, 1):
            print(f"  clue {i} -> {answer}")

class TransferCostScenario(Scenario):
    """Host<->device transfer costs, batching, and compute/transfer overlap."""
    title = "Scenario 4 | Transfer costs, batching, and overlap"

    def run(self) -> None:
        acc, bw = self.acc, self.acc.host_link_bandwidth * 1e3  # bytes per microsecond
        print(f"Model: transfer_time(bytes) = fixed overhead {acc.host_transfer_overhead_us:.0f} us + bytes / {acc.host_link_bandwidth:.0f} GB/s\n")
        print(f"{'payload':>12} {'bytes':>12} {'time (us)':>12} {'overhead share':>15}")
        for b in (4096, 65536, 262144, 1048576, 8388608, 67108864):
            t = acc.transfer_time_us(b)
            print(f"{fmt_bytes(b):>12} {b:>12,} {t:>12.2f} {acc.host_transfer_overhead_us / t:>15.1%}")
        balance, ten_pct = acc.host_transfer_overhead_us * bw, 9.0 * acc.host_transfer_overhead_us * bw
        print(f"\nOverhead equals the streaming term at {balance:,.0f} bytes ({fmt_bytes(balance)}); the toll stays above 10% of")
        print(f"total time until {ten_pct:,.0f} bytes ({fmt_bytes(ten_pct)}) -- the amortization point.")
        print(f"Rule: batch small payloads into one transfer; a 4 KiB copy pays {acc.transfer_time_us(4096) / (4096 / bw):.0f}x more per byte than pure bandwidth.\n")
        batches, batch_bytes, compute_us = 8, 8 * 1024 * 1024, 700.0
        t_transfer = acc.transfer_time_us(batch_bytes)
        sequential, overlapped = batches * (t_transfer + compute_us), t_transfer + batches * compute_us  # transfers hide under compute
        print(f"Overlap demo: {batches} batches of {fmt_bytes(batch_bytes)}, transfer {t_transfer:.2f} us, compute {compute_us:.0f} us each")
        print(f"  sequential (transfer then compute, no overlap): {sequential:,.2f} us; overlapped (prefetch i+1 during compute of i): {overlapped:,.2f} us")
        print(f"  speedup {sequential / overlapped:.2f}x -- this is what DataLoader prefetching buys in real training loops")

class KernelLaunchScenario(Scenario):
    """Many tiny kernels vs one batched kernel, and synchronize semantics."""
    title = "Scenario 5 | Kernel-launch overhead and synchronize semantics"
    TINY_ELEMENTS = 4096
    N_KERNELS = 2000

    def run(self) -> None:
        acc = self.acc
        tiny_bytes = 3 * self.TINY_ELEMENTS * 4  # read a, read b, write c
        print(f"Simulating {self.N_KERNELS} tiny kernels (an add over {self.TINY_ELEMENTS} floats = {fmt_bytes(tiny_bytes)} each):")
        for _ in range(self.N_KERNELS):
            acc.launch_kernel("elementwise_add_tiny", self.TINY_ELEMENTS, tiny_bytes)
        first = acc.kernel_queue[0]
        print(f"  one tiny kernel: compute {first.compute_us:.4f} us + launch overhead {first.launch_overhead_us:.1f} us -> per-kernel {first.compute_us + first.launch_overhead_us:.3f} us")
        device_total, naive = acc.synchronize(), self.N_KERNELS * acc.host_api_cost_us
        print(f"  total device time after synchronize(): {device_total:,.2f} us")
        print(f"\nFORGETTING TO SYNCHRONIZE: the host returns after each enqueue (~{acc.host_api_cost_us} us of API time), so a host timer read right")
        print(f"after the loop reports only ~{naive:,.1f} us -- a {device_total / naive:.1f}x UNDERESTIMATE. Real GPUs are asynchronous: call")
        print("torch.cuda.synchronize() (or use CUDA events) before stopping any wall-clock timer.\n")
        batched = SimulatedAccelerator()  # same total work, ONE batched kernel
        rec = batched.launch_kernel("elementwise_add_batched", self.N_KERNELS * self.TINY_ELEMENTS, self.N_KERNELS * tiny_bytes)
        batched_total = batched.synchronize()
        print(f"The identical work as ONE batched kernel: {batched_total:.2f} us ({batched_total / rec.compute_us:.0f}x of it is still the single launch overhead)")
        print(f"Speedup from batching: {device_total / batched_total:.0f}x. Fuse or batch tiny launches (fused optimizers, torch.compile, CUDA graphs).")

class GemmThroughputScenario(Scenario):
    """Simulated GEMM throughput vs size: saturation and the CPU crossover."""
    title = "Scenario 6 | GEMM throughput vs matrix size (saturation)"

    def run(self) -> None:
        acc = self.acc
        ns = (32, 64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192)
        print(f"Analytical model (peak {acc.peak_tflops} TFLOP/s, launch overhead {acc.kernel_launch_overhead_us:.0f} us, efficiency grows with n):")
        print(f"{'n':>6} {'GPU time (us)':>14} {'GPU TFLOP/s':>12} {'CPU time (us)':>14} {'CPU TFLOP/s':>12} {'faster':>7}")
        first_win, first_sat = None, None
        for n in ns:
            gpu_us, cpu_us = acc.gemm_time_us(n, "cuda:0"), acc.gemm_time_us(n, "cpu")
            gpu_tf = 2.0 * n ** 3 / (gpu_us * 1e-6) / 1e12
            cpu_tf = 2.0 * n ** 3 / (cpu_us * 1e-6) / 1e12
            winner = "GPU" if gpu_us < cpu_us else "CPU"
            if winner == "GPU" and first_win is None:
                first_win = n
            if gpu_tf >= 0.9 * acc.peak_tflops and first_sat is None:
                first_sat = n
            print(f"{n:>6} {gpu_us:>14,.2f} {gpu_tf:>12.3f} {cpu_us:>14,.2f} {cpu_tf:>12.4f} {winner:>7}")
        print(f"\nCrossover: the GPU first wins at n={first_win} (tiny matrices cannot fill the chip; launch overhead dominates).")
        print(f"Saturation: the GPU first reaches 90% of peak at n={first_sat} and gains little afterwards -- figure 3's plateau.")
        rng = np.random.default_rng(SEED)  # one REAL wall-clock measurement grounds the CPU side
        a = rng.standard_normal((1024, 1024), dtype=np.float32)
        b = rng.standard_normal((1024, 1024), dtype=np.float32)
        _ = a @ b  # warm-up so BLAS setup is not timed
        t0 = time.perf_counter()
        _ = a @ b
        print(f"\nReal CPU measurement (machine-dependent, this sandbox): numpy float32 matmul n=1024 = {(time.perf_counter() - t0) * 1000.0:.1f} ms wall-clock")
        print(f"  the analytical model says the GPU needs ~{acc.gemm_time_us(1024, 'cuda:0'):.0f} us for the same product (the card's 'compare CPU and GPU timings' = real CPU vs labeled GPU model).")

class EdgeCaseScenario(Scenario):
    """Edge cases from the card: mismatch, needless transfers, CPU fallback."""
    title = "Scenario 7 | Edge cases: mismatch, needless transfers, CPU fallback"

    def run(self) -> None:
        print("--- edge case A: tensors on different devices (caught) ---")
        self._device_mismatch_demo()
        print("\n--- edge case B: unnecessary transfers in a training loop ---")
        self._needless_transfer_demo()
        print("\n--- edge case C: silent CPU fallback ---")
        self._cpu_fallback_demo()

    def _device_mismatch_demo(self) -> None:
        """The classic linear-layer bug: weights on the GPU, bias on the CPU."""
        rng, acc = np.random.default_rng(SEED), SimulatedAccelerator()
        x = acc.to(SimulatedTensor(rng.standard_normal((16, 128), dtype=np.float32), CPU_DEVICE), "cuda:0", reason="input batch")
        w = acc.to(SimulatedTensor(rng.standard_normal((128, 64), dtype=np.float32), CPU_DEVICE), "cuda:0", reason="layer weights")
        bias = SimulatedTensor(rng.standard_normal(64, dtype=np.float32), CPU_DEVICE)  # forgotten
        hidden = acc.matmul(x, w)  # both on cuda:0: fine
        print(f"y = x @ W succeeded ({hidden.data.shape} on '{hidden.device}'), but the bias is still on '{bias.device}'")
        try:
            acc.add(hidden, bias)  # cuda:0 + cpu -> RuntimeError, like real PyTorch
        except RuntimeError as err:
            print("caught RuntimeError (simulated, PyTorch-style message):")
            print(f"  {err}")
        fixed_bias = acc.to(bias, "cuda:0", reason="fix: move the forgotten bias")
        out = acc.add(hidden, fixed_bias)
        print(f"after moving the bias to '{fixed_bias.device}': add succeeded, result {out.data.shape} on '{out.device}'")

    def _needless_transfer_demo(self) -> None:
        """Count the cost of round-tripping a 16 MiB model every step."""
        def make_model() -> SimulatedTensor:
            return SimulatedTensor(np.ones((2048, 2048), dtype=np.float32), CPU_DEVICE)
        sloppy, clean = SimulatedAccelerator(), SimulatedAccelerator()
        model = make_model()
        for _ in range(10):  # anti-pattern: round-trip the model every step
            model = sloppy.to(model, "cuda:0", reason="model round-trip (needless)")
            model = sloppy.to(model, "cpu", reason="model round-trip (needless)")
        clean.to(make_model(), "cuda:0", reason="model placed once at startup")
        print("Training loop with 10 steps, 16 MiB model:")
        print(f"  sloppy loop: {sloppy.transfer_summary('model transfers')}")
        print(f"  clean  loop: {clean.transfer_summary('model transfers')}")
        needless = sloppy.transfers_with("needless")
        print(f"  needless: {len(needless)} copies, {fmt_bytes(sum(r.nbytes for r in needless))}, {sum(r.time_us for r in needless):,.2f} us wasted")
        per_hop = sloppy.transfer_time_us(2048 * 2048 * 4)
        print(f"  extrapolated to 10,000 steps: ~{(2 * 10_000 - 1) * per_hop / 1e6:,.1f} s of pure overhead -- move the model ONCE, each batch once.")

    def _cpu_fallback_demo(self) -> None:
        """The card's failure signal: training silently runs on the CPU."""
        gpu_us, cpu_us = self.acc.gemm_time_us(1024, "cuda:0"), self.acc.gemm_time_us(1024, "cpu")
        print(f"One simulated training step (1024-dim matmul): GPU {gpu_us:,.2f} us vs CPU {cpu_us:,.2f} us ({cpu_us / gpu_us:.0f}x slower)")
        print("Symptom: ~350x step times, GPU at 0% utilization. Control: log the device at startup and assert it.")

# --- ELI5 walkthrough ---

def eli5_walkthrough() -> None:
    """Narrate the device model for a 5-year-old (toy data, tiny numbers)."""
    acc = SimulatedAccelerator()
    print("Imagine the CPU is your desk, and the GPU is a giant table across the room with 108 workbenches and thousands of workers.")
    rng = np.random.default_rng(SEED)
    box = SimulatedTensor(rng.standard_normal(16, dtype=np.float32), CPU_DEVICE)
    print(f"\nStep 1: here is a little box of 16 numbers (a 'tensor', {box.nbytes} bytes) sitting on the desk (device '{box.device}').")
    t = acc.transfer_time_us(box.nbytes)
    print(f"Step 2: to use it at the big table we cross a bridge: a fixed toll of {acc.host_transfer_overhead_us:.0f} us plus a fee per byte.")
    print(f"This tiny box pays {t:.3f} us, and the toll is {acc.host_transfer_overhead_us / t:.0%} of it -- the bridge fee, not the cargo, is the cost!")
    box_g = acc.to(box, "cuda:0", reason="eli5: one tiny box (too small!)")
    print(f"\nStep 3: the box now lives on device '{box_g.device}'. The table has tiny shelves at every seat (registers), a shared")
    print("shelf per workgroup (shared memory), a storeroom (L2), and a far warehouse (HBM): closer = faster but smaller.")
    rec = acc.launch_kernel("polish_marbles", elements=96, bytes_touched=96 * 4 * 2, block=32)
    print(f"\nStep 4: 96 marbles need polishing. Workers act in groups of exactly 32 (each group is a 'warp'): {rec.grid} blocks x {rec.block} threads")
    print(f"= {rec.grid * rec.warps_per_block} warps in total. Polishing itself takes {rec.compute_us:.4f} us, but asking the foreman to start")
    print(f"(the launch overhead) costs {rec.launch_overhead_us:.0f} us -- about {rec.launch_overhead_us / rec.compute_us:,.0f}x the work itself!")
    total = acc.synchronize()
    print(f"\nStep 5: we wait for the table to finish (synchronize): {total:.3f} us of device time for one tiny ask. The lesson: give the")
    print("table BIG jobs (batch many marbles into one ask), keep ingredients on close shelves, and cross the bridge rarely, in full trucks.")

# --- Exercise solutions (docstring section 10) ---

@dataclass
class Exercise1Solution:
    """Solution to Exercise 1: a device-aware batch runner with checks.

    Places weight and batch on the selected (simulated) device with explicit reasons, asserts
    consistency, runs the matmul, returns the small result to the host, and prints a transfer audit.
    """
    weight_rows: int = 256
    weight_cols: int = 128
    batch_rows: int = 32
    seed: int = SEED

    def run(self) -> Dict[str, object]:
        """Execute the exercise; returns a summary dict for callers/tests."""
        acc, device = SimulatedAccelerator(), GPU_DEVICE
        print(f"[exercise 1] selected device: '{device}' (simulated); real best device in this sandbox: '{detect_best_device()}'")
        rng = np.random.default_rng(self.seed)
        weight = SimulatedTensor(rng.standard_normal((self.weight_rows, self.weight_cols), dtype=np.float32), CPU_DEVICE)
        batch = SimulatedTensor(rng.standard_normal((self.batch_rows, self.weight_rows), dtype=np.float32), CPU_DEVICE)
        weight_d = acc.to(weight, device, reason="exercise 1: weights, once")
        batch_d = acc.to(batch, device, reason="exercise 1: batch, once per step")
        acc.assert_consistent(weight_d, batch_d, context="exercise 1 forward pass")
        out = acc.matmul(batch_d, weight_d)
        host = acc.to(out, "cpu", reason="exercise 1: small result to host")
        print(f"  {weight.describe()} -> '{weight_d.device}'; {batch.describe()} -> '{batch_d.device}'")
        print(f"  forward OK: output {out.data.shape} on '{out.device}'; host copy {host.data.shape} on '{host.device}'")
        print(f"  {acc.transfer_summary('exercise 1 audit')}")
        return {"output_shape": host.data.shape, "device": weight_d.device,
                "transfers": len(acc.transfer_log), "bytes_moved": sum(r.nbytes for r in acc.transfer_log)}

@dataclass
class Exercise2Solution:
    """Solution to Exercise 2: the transfer-time curve and amortization point.

    Tabulates time, overhead share, and per-MiB cost for a payload sweep, then computes analytically
    the smallest payload whose fixed overhead is at most 10% of total time (the amortization point).
    """
    payloads: Tuple[int, ...] = (4096, 65536, 262144, 1048576, 8388608, 67108864)
    overhead_target: float = 0.10

    def run(self) -> Dict[str, object]:
        """Execute the exercise; returns the amortization point in bytes."""
        acc = SimulatedAccelerator()
        bw = acc.host_link_bandwidth * 1e3  # bytes per microsecond
        asymptote = (1024 * 1024) / bw
        print(f"[exercise 2] asymptotic cost (pure bandwidth): {asymptote:.2f} us per MiB")
        print(f"{'payload':>12} {'time (us)':>12} {'overhead share':>15} {'us per MiB':>12}")
        for b in self.payloads:
            t = acc.transfer_time_us(b)
            print(f"{fmt_bytes(b):>12} {t:>12.2f} {acc.host_transfer_overhead_us / t:>15.1%} {t / (b / (1024 * 1024)):>12.2f}")
        amort = (1.0 / self.overhead_target - 1.0) * acc.host_transfer_overhead_us * bw
        print(f"\nAmortization point: fixed overhead <= {self.overhead_target:.0%} of total at {amort:,.0f} bytes = {fmt_bytes(amort)}")
        print("(algebra: overhead/(overhead + bytes/bw) <= 0.10 -> bytes >= 9 x overhead x bw; matches figure 2's marker).")
        return {"amortization_bytes": int(amort), "us_per_mib_asymptote": asymptote}

@dataclass
class Exercise3Solution:
    """Solution to Exercise 3: diagnose and fix a device-mismatch training step.

    Builds a deliberately broken step (model on the GPU, batch and labels on the host), catches the
    simulated PyTorch-style RuntimeError, parses the two device names out of the message, moves the
    small per-step data to the model's device, and re-runs the step successfully.
    """
    model_rows: int = 64
    model_cols: int = 32
    batch_rows: int = 8
    seed: int = SEED

    @staticmethod
    def _parse_devices(message: str) -> Tuple[str, str]:
        """Extract the two device names from a message like '... two devices, cuda:0 and cpu! ...'."""
        tail = message.split("two devices, ", 1)[1]
        left, right = (part.strip() for part in tail.split("!", 1)[0].split(" and "))
        return left, right

    def run(self) -> Dict[str, object]:
        """Execute the exercise; returns diagnosis and repair summary."""
        acc = SimulatedAccelerator()
        rng = np.random.default_rng(self.seed)
        model = acc.to(SimulatedTensor(rng.standard_normal((self.model_rows, self.model_cols), dtype=np.float32), CPU_DEVICE),
                       "cuda:0", reason="model on the GPU")
        batch = SimulatedTensor(rng.standard_normal((self.batch_rows, self.model_rows), dtype=np.float32), CPU_DEVICE)  # the bug
        labels = SimulatedTensor(rng.integers(0, self.model_cols, size=self.batch_rows), CPU_DEVICE)  # also forgotten
        try:
            acc.matmul(batch, model)
            raise AssertionError("the deliberate mismatch did not fire")
        except RuntimeError as err:
            message = str(err)
            print("[exercise 3] simulated traceback (what a GPU box would print):")
            print('  Traceback (most recent call last):')
            print('    File "train.py", line 31, in <module>')
            print("      logits = model(batch)   # the failing line (simulated)")
            print(f"  RuntimeError: {message}")
        left, right = self._parse_devices(message)
        fix_device = left if left != CPU_DEVICE else right  # the model's device
        print(f"\nDiagnosis: the message names devices '{left}' and '{right}'; the model is on the GPU, the batch and labels were never moved.")
        batch_d = acc.to(batch, fix_device, reason="fix: batch to the model's device")
        labels_d = acc.to(labels, fix_device, reason="fix: labels too")
        print(f"Fix rule: move the small per-step data to the model's device ('{fix_device}'), not the model to the data.")
        acc.assert_consistent(model, batch_d, labels_d, context="repaired train step")
        out = acc.matmul(batch_d, model)
        print(f"Repaired step ran: output {out.data.shape} on '{out.device}' ({acc.transfer_summary('repair cost')}).")
        return {"devices_in_error": (left, right), "fix_device": fix_device, "output_shape": out.data.shape}

# --- Visualization (figures saved to figures/) ---

def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save one figure into figures/ at dpi=120, print and return the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] saved: {path}")
    return path

def plot_memory_hierarchy() -> Path:
    """Figure 1: capacity vs latency for each hierarchy tier (log-log)."""
    palette = {"on-chip": "#1f77b4", "on-board": "#ff7f0e", "host": "#d62728"}
    offsets = {  # hand-tuned so labels do not overlap
        "Registers": ((10, -4), "left"),
        "Shared memory / L1": ((-10, 6), "right"),
        "L2 cache": ((10, 6), "left"),
        "HBM / GDDR (global)": ((-10, 10), "right"),
        "Host RAM over PCIe": ((-12, -18), "right"),
    }
    fig, ax = plt.subplots(figsize=(9.0, 6.0), constrained_layout=True)
    for lvl in MEMORY_HIERARCHY:
        ax.scatter(lvl.capacity_bytes, lvl.latency_ns, s=130, color=palette[lvl.location],
                   zorder=3, edgecolors="black", linewidths=0.6)
        (dx, dy), align = offsets[lvl.name]
        ax.annotate(f"{lvl.name}\n{lvl.capacity}, ~{lvl.latency_ns:g} ns",
                    xy=(lvl.capacity_bytes, lvl.latency_ns), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9, ha=align)
    handles = [Line2D([0], [0], marker="o", linestyle="none", markerfacecolor=c,
                      markeredgecolor="black", markersize=10, label=lbl)
               for lbl, c in (("on-chip (inside the GPU die)", palette["on-chip"]),
                              ("off-chip, on the GPU board (HBM)", palette["on-board"]),
                              ("in the host machine, across PCIe", palette["host"]))]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Location", fontsize=9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Typical capacity (bytes, log scale)")
    ax.set_ylabel("Typical read latency (nanoseconds, log scale)")
    ax.set_title("Approximate GPU memory hierarchy (A100-class, order-of-magnitude)")
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    return save_figure(fig, "MATH019_fig1_memory_hierarchy.png")

def plot_transfer_curve() -> Path:
    """Figure 2: transfer time vs payload, overhead region and amortization."""
    acc = SimulatedAccelerator()
    bw = acc.host_link_bandwidth * 1e3  # bytes per microsecond
    payloads = np.logspace(np.log10(4096), np.log10(5.5e8), 300)
    total = acc.host_transfer_overhead_us + payloads / bw
    stream = payloads / bw
    balance = acc.host_transfer_overhead_us * bw
    ten_pct = 9.0 * acc.host_transfer_overhead_us * bw
    fig, ax = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
    ax.plot(payloads, total, color="#1f77b4", label="total time = fixed overhead + payload / bandwidth")
    ax.plot(payloads, stream, "--", color="#2ca02c", label="streaming term only (payload / bandwidth)")
    ax.axhline(acc.host_transfer_overhead_us, color="#d62728", linestyle=":",
               label=f"fixed overhead ({acc.host_transfer_overhead_us:.0f} us)")
    ax.axvspan(payloads[0], balance, color="#d62728", alpha=0.10,
               label="overhead-dominated region (toll > streaming term)")
    ax.axvline(ten_pct, color="#9467bd", linestyle="--",
               label=f"amortization point ~{fmt_bytes(ten_pct)} (toll = 10%)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Payload size (bytes, log scale)")
    ax.set_ylabel("Simulated transfer time (microseconds, log scale)")
    ax.set_title("Simulated host<->device transfer: small payloads pay the toll, batching amortizes it")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    return save_figure(fig, "MATH019_fig2_transfer_time_vs_batch.png")

def plot_gemm_throughput() -> Path:
    """Figure 3: simulated GEMM throughput vs n, with saturation and CPU."""
    acc = SimulatedAccelerator()
    ns = np.array([32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536,
                   2048, 3072, 4096, 6144, 8192])
    gpu_us = np.array([acc.gemm_time_us(int(n), "cuda:0") for n in ns])
    cpu_us = np.array([acc.gemm_time_us(int(n), "cpu") for n in ns])
    gpu_tf = 2.0 * ns ** 3 / (gpu_us * 1e-6) / 1e12
    cpu_tf = 2.0 * ns ** 3 / (cpu_us * 1e-6) / 1e12
    crossover = int(ns[np.argmax(gpu_us < cpu_us)])  # first n where the GPU wins
    saturated = int(ns[np.argmax(gpu_tf >= 0.9 * acc.peak_tflops)])
    fig, ax = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
    ax.plot(ns, gpu_tf, "o-", color="#1f77b4", label="simulated GPU (analytical model)")
    ax.plot(ns, cpu_tf, "s-", color="#7f7f7f", label="simulated CPU core (analytical model)")
    ax.axhline(acc.peak_tflops, color="#d62728", linestyle=":",
               label=f"simulated GPU peak ({acc.peak_tflops} TFLOP/s)")
    ax.axvline(saturated, color="#2ca02c", linestyle="--", label=f"reaches 90% of peak at n={saturated}")
    ax.scatter([crossover], [gpu_tf[ns == crossover][0]], s=140, marker="*", color="#ff7f0e", zorder=5,
               label=f"GPU overtakes CPU at n={crossover}")
    ax.annotate("overhead-dominated zone:\ntiny kernels waste the device",
                xy=(float(ns[0]), float(gpu_tf[0])), xytext=(0.45, 0.06),
                textcoords="axes fraction", fontsize=9, color="#1f77b4")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Matrix size n (n x n by n FP32 GEMM, log scale)")
    ax.set_ylabel("Simulated throughput (TFLOP/s, log scale)")
    ax.set_title("Simulated GEMM throughput: small matrices cannot fill the GPU")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    ax.grid(True, which="both", linestyle=":", alpha=0.35)
    return save_figure(fig, "MATH019_fig3_gemm_throughput.png")

# --- Driver ---

def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the solutions, the figures."""
    random.seed(SEED)  # entry point: reset seeds so re-runs are identical
    np.random.seed(SEED)

    section(f"MATH-019 | GPU Fundamentals: CUDA, Memory Hierarchy, and Device Placement | seed {SEED}")
    print(f"Python {sys.version.split()[0]} | numpy {np.__version__} | matplotlib {matplotlib.__version__} (Agg) | torch importable: {TORCH_AVAILABLE}")
    print("CRITICAL ENVIRONMENT FACT: this machine has NO CUDA GPU; everything GPU-side below is an EDUCATIONAL SIMULATION.")
    for scenario in (DevicePlacementScenario(), CudaExecutionModelScenario(),
                     MemoryHierarchyScenario(), TransferCostScenario(),
                     KernelLaunchScenario(), GemmThroughputScenario(),
                     EdgeCaseScenario()):
        section(scenario.title)
        scenario.run()
    section("ELI5 code walkthrough (eli5_walkthrough)")
    eli5_walkthrough()
    section("Exercise solutions (docstring section 10)")
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()
    section("Visualization (figures saved under figures/)")
    plot_memory_hierarchy()
    plot_transfer_curve()
    plot_gemm_throughput()
    print("\nMATH-019 finished: all scenarios, walkthrough, exercises, and figures completed successfully (exit 0).")

if __name__ == "__main__":
    main()
