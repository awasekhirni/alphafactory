"""
MATH-036 — Distributed Training and FSDP for Small-Scale LLM Builders
======================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A single-file, CPU-only, dependency-light learning module that turns the
card's ideas (data parallelism, ZeRO/FSDP sharding, communication volume,
activation checkpointing, and the classic distributed failure modes) into
runnable, assert-checked numpy simulations.

1. Concept Summary (ELI5)
-------------------------

Imagine four friends who each own the SAME recipe book (the model) and want
to improve it together. Data parallelism means every friend tastes a
different handful of candies (a different mini-batch of data), writes down
"make this page sweeter" notes (gradients), then everyone shares notes and
averages them (an all-reduce) so every book changes in exactly the same way.
FSDP (Fully Sharded Data Parallel) is for when the book is too big for one
desk: tear it into equal piles (shards), one pile per friend. Whenever a
friend needs to read a page, everyone passes over a copy of their piece
(all-gather), the page is read, and the copies are given back (freed).
Notes are combined pile by pile (reduce-scatter), so each friend only ever
stores and updates their own small pile. The module proves both tricks in
numpy: all-reduced workers stay bit-identical, and sharded training matches
a single-worker baseline to 1e-9, while forgetting the all-reduce or keeping
the master weights in fp16 silently breaks everything.

2. Use Cases
------------

**UC1 — Fitting a model that does not fit on one GPU.**
Suppose your team finishes a 7-billion-parameter model and runs the
state-memory arithmetic that plain mixed-precision Adam training forces on
every GPU: 2 bytes for the fp16 parameter, 2 for its fp16 gradient, 4 for
the fp32 master weight, and 4 each for the Adam m and v moments. That is 16
bytes per parameter, roughly 112 GB per GPU, which overflows an 80 GB H100
before activations are even counted. The MemoryCalculator class in this
module prints that table for 1B and 7B models: plain data parallelism
replicates all 112 GB on every rank, ZeRO-1 shards only the 12 optimizer
bytes (38.5 GB per GPU at eight GPUs), ZeRO-2 also shards the fp16 gradient
(26.25 GB), and ZeRO-3, the strategy FSDP implements, shards everything
(14 GB). Reading the table tells you the smallest world size at which
training fits, which for most small teams is 2, 4, or 8 GPUs, never 512.
The workflow in this module insists on a single-worker baseline first,
because a sharded run that silently drops a shard boundary will still
train, just wrongly. Run one step, record the loss, then verify the sharded
run reproduces the baseline parameters within 1e-9, exactly as the
FSDPTrainer equivalence check below does. Finally, remember that 14 GB of
state still leaves limited room for activations, so the
activation-checkpointing analysis often stacks on top of FSDP.

**UC2 — Cutting wall-clock time for a fixed token budget.**
Data parallelism is the cheapest way to finish a fixed training budget
sooner: replicate the model on N GPUs, feed each replica a different
mini-batch, and the same wall-clock step now consumes N times the tokens.
The catch is communication, and this module quantifies it exactly. Every
step, each rank must all-reduce its fp16 gradients, which on a ring network
moves about 2(N-1)/N times the parameter count in elements per GPU; for a
7B model in fp16 that is 24.5 GB per GPU per step at eight GPUs, climbing
toward 28 GB as N grows. If the interconnect cannot deliver those bytes
faster than the GPUs compute, adding ranks stops helping and
tokens-per-second-per-GPU flattens — one of the failure signals listed on
this card. The CommunicationCalculator prints this table at N = 1, 2, 4,
and 8 so you can compare the bytes against your measured bus bandwidth
before buying hardware. FSDP does not reduce the total bytes — its
all-gather plus reduce-scatter also totals 2 collectives' worth — but it
spreads them into per-layer chunks that overlap with backward compute, and
hybrid sharding (HSDP) roughly halves the volume by replicating within
groups. The practical recipe: benchmark single-GPU tokens per second,
measure the gap at N = 2, and only scale further while throughput per GPU
stays within roughly 80 to 90 percent of the single-GPU number.

**UC3 — Reproducing distributed recipes from open training reports.**
Open training reports are the most honest source of distributed
configurations, and the Olmo3 reproduction in TorchTitan is a compact
example: 512 H100 GPUs running HSDP, which is FSDP2 sharding combined with
data replication, configured with dp_shard = 16 and dp_replicate = 32,
alongside torch.compile, Varlen FlashAttention3, and a stable model-FLOPs
utilization around 47 percent. A small builder cannot copy that setup
directly, but can copy the reasoning. This module's CommunicationCalculator
works through the arithmetic: pure FSDP at 512 ranks moves about 2Psi
elements per GPU per step, while the HSDP split above moves about 1.06Psi,
roughly half the volume — which is exactly why the recipe chose it. When
you scale the idea down to 2 or 4 GPUs, the same calculator shows HSDP's
advantage shrinking toward a factor of one, telling you plain FSDP2 or even
plain DP is the right small-scale choice. Reproduction discipline then
matters more than cleverness: fix the seed, match the loss curve of the
single-GPU baseline within tolerance before trusting any distributed
number, and log throughput and memory per rank as the report does. The
module's exercises rehearse precisely that loop — baseline, distribute,
compare loss, compare bytes. Read the recipe for structure, not for world
size; every knob that matters at 512 GPUs has a cheap analogue at 4.

**UC4 — Choosing a parallelism strategy for a small team.**
The card's decision ladder for a 1-to-8-GPU builder is simple to state, and
this module supplies the numbers for each rung. First try plain data
parallelism: it replicates parameters, gradients, and optimizer states on
every rank, and the MemoryCalculator shows that costs 16 bytes per
parameter, so a 7B model needs about 112 GB of state per GPU — too big for
an 80 GB card, and the exact moment sharding earns its complexity. When
states no longer fit but each individual layer still does, move to FSDP:
shard parameters, gradients, and optimizer states across ranks, all-gather
each layer just long enough to compute, then free it, cutting state memory
to 16 divided by N bytes per parameter per rank. Tensor parallelism splits
a single layer's matrices across devices — the only option when one layer
alone exceeds a GPU — but it inserts communication inside every forward
pass and usually demands custom kernels; pipeline parallelism splits layers
into stages and mainly pays off across slow inter-node links. The card
reserves both for larger models because of exactly that debugging cost.
The working rule for a small builder: DP while it fits, FSDP when it does
not, tensor or pipeline parallelism only when a single layer or stage is
the blocker — and always confirm the choice with the printed tables
rather than intuition.

**UC5 — Debugging a distributed run that diverges from the single-GPU baseline.**
The most valuable habit from this card is verifying distributed training
against a single-worker baseline, because distributed bugs rarely crash —
they silently produce worse models. This module simulates the two
classics. First, forget the gradient all-reduce (or the distributed
sampler that feeds each rank different data): every worker then descends
its own loss surface, and the drift demo measures the max pairwise
parameter distance growing step after step until the ranks are effectively
training different models; with the all-reduce restored, the same run stays
bit-identical across workers at every step. Second, store the Adam master
weights in fp16 instead of fp32: each optimizer update is smaller than
half an ulp of the fp16 parameter, so quantization erases it, the
parameters freeze, and the loss silently stops improving while the
fp32-master baseline keeps learning — a divergence the demo measures
update by update. The card's failure signals map onto these: loss
diverging from baseline, checkpoints that will not reload, throughput flat
as you add ranks. The remedies are equally concrete: per-rank loss and
memory logs, an equivalence check with a tight tolerance such as 1e-9, and
a resharding test whenever world size changes. In real clusters the same
tests run as smoke tests on a handful of steps before any long job.

**UC6 — Saving and reloading sharded checkpoints when world size changes.**
FSDP checkpoints are rank-aware by necessity: no single GPU holds the whole
model, so rank 0 saving only its own state would persist one N-th of the
weights and quietly discard the rest. The correct pattern, which this
module simulates with its shard and all-gather helpers, is for every
simulated worker to save its flat shard plus enough metadata to
reconstruct tensor shapes, and for loading to either gather shards back
into full tensors or reshard them across a different world size. The
exercise path in this module demonstrates both directions: parameters
sharded four ways are gathered to full tensors and asserted equal, element
for element, to the single-worker baseline; the same machinery re-cuts the
flat parameter vector two ways without changing a single value. Real
recipes such as the Olmo3 reproduction rely on exactly this
reshard-on-load logic, because a training run started on 512 GPUs must be
resumable for evaluation on far fewer. Practical habits follow from the
card: test save and load across ranks as part of the smoke test, keep the
shard-to-tensor mapping deterministic by construction (this module derives
it from array sizes alone, no bookkeeping to desynchronize), and treat any
checkpoint that only loads at one world size as a defect rather than an
inconvenience. The degenerate world_size=1 case in this module is the
sanity anchor: sharded code that cannot reproduce a plain run at N=1 has a
bug somewhere in its plumbing.

**UC7 — Squeezing memory with activation checkpointing and gradient accumulation before buying GPUs.**
Before renting more hardware, two software levers from this card usually
free most of the memory a small builder needs, and the module prices both.
Activation checkpointing stores only each transformer block's input during
the forward pass and recomputes the block during backward; the
ActivationMemoryModel uses the standard estimate of about 34 bytes per
token position per hidden unit per layer, so a 32-layer, 4096-hidden model
at sequence length 2048 and micro-batch 4 holds roughly 36.5 GB of
activations without checkpointing but about 3.3 GB with per-layer
checkpointing — a ten-fold cut for the price of one extra forward pass,
roughly a third more step time. Gradient accumulation attacks a different
constraint: it splits a large effective batch into sequential micro-batches
whose gradients are averaged before the optimizer step, so an effective
batch of 32 fits in the memory of a micro-batch of 4; the module verifies
the accumulated gradient equals the full-batch gradient to 1e-12. The two
compose cleanly with FSDP sharding, which is why the card presents them
together: sharding shrinks states, checkpointing shrinks activations,
accumulation grows effective batch. A practical order for a 1-to-8-GPU
builder: fix the micro-batch with checkpointing first, set accumulation to
reach the target effective batch second, and only then consider more GPUs,
measuring peak memory and tokens per second per rank after each lever.

3. Assumptions
--------------

- Python 3.12; numpy 2.x, pandas 2.x, matplotlib 3.9 (Agg backend). scipy
  is available but not needed. Everything runs on one CPU-only process.
- This is an EDUCATIONAL SIMULATION. There is no NCCL, no multi-process
  launch, no torchrun: a "worker"/"rank" is a slot in a Python list, and
  every collective (all-reduce, all-gather, reduce-scatter) is a
  deterministic numpy operation on those slots. Real clusters add
  asynchrony, reordering, and hardware faults that cannot be simulated.
- torch usage is guarded: if torch is not importable the module prints
  "SKIPPED (torch unavailable)" and continues; torch is never required.
- GB means decimal 10^9 bytes everywhere (so 7B params x 16 B = 112 GB,
  matching the commonly quoted ZeRO-paper numbers; in GiB it is ~104.3).
- Communication model: ring collectives. One all-gather or reduce-scatter
  moves (N-1)/N x tensor-elements x dtype-bytes per GPU; an all-reduce is
  reduce-scatter + all-gather, i.e. 2(N-1)/N x elements. The simplified
  "2*Psi per step" figure from the literature is the N -> infinity limit.
  FSDP that frees parameters after each layer and re-gathers them in
  backward pays 3 collectives per step (forward gather, backward regather,
  reduce-scatter); keeping the gathered parameters (PyTorch's
  reshard_after_backward=False) pays 2. Both variants are computed.
- HSDP volume model (idealized, no backward regather): forward all-gather
  within the dp_shard group, plus an all-reduce of the local parameter
  shard within the dp_replicate group. The Olmo3/TorchTitan configuration
  (dp_shard=16, dp_replicate=32 on 512 H100) is evaluated with it.
- Activation memory uses the classic plain-transformer fp16 estimate of
  ~34 bytes per (token position x hidden unit) per layer, in the style of
  the Megatron activation-memory analysis. It is a teaching approximation;
  real models vary with attention implementation and sequence length.
- "Bit-identical" claims hold because the simulated collectives are exact
  numpy copies/means; real NCCL may reorder floating-point additions.
- Numerical equivalence of DP/FSDP to the baseline relies on equal
  per-worker batch sizes: the mean of per-worker mean-gradients is then
  mathematically the full-batch gradient, so runs agree to float64
  rounding (~1e-15, asserted below 1e-9).
- Interpretation of the card: FSDP2/DTensor, torchrun, tensor/pipeline
  parallelism and the TorchTitan recipe are explained and analyzed
  arithmetically, but simulated only structurally (flat per-parameter
  sharding, per-layer all-gather/free/reduce-scatter), because no
  multi-GPU environment exists in this sandbox. The card's Olmo3 numbers
  (dp_shard=16, dp_replicate=32, ~47% MFU on 512 H100s) are quoted from
  the card, not re-measured here.
- All synthetic data uses seed 42 (documented per function). Every printed
  number comes from actual computation in this run.

4. Source Datasets
------------------

- Main regression dataset: SYNTHETIC, generated by this module in
  ``make_dataset()`` with ``np.random.default_rng(42)``. License: CC0
  (generated by this module). Size: 256 training + 128 evaluation samples.
  Schema: X is float64 (n, 6) drawn from Uniform(-2, 2); y is float64
  (n, 1) = sin(1.5*x0) + 0.4*x1^2 + 0.3*x2*x3 + N(0, 0.05) noise.
- Training plan: SYNTHETIC, generated by ``make_training_plan()`` with
  seed 42: 60 steps, each a distinct draw of 32 samples (no replacement
  within a step). Shared by every trainer so equivalence checks are exact.
- Initial parameters: SYNTHETIC, ``make_initial_params()`` with seed 42;
  a 6->7->1 tanh MLP (57 parameters: W1 6x7, b1 7, W2 7x1, b2 1).
- Precision-bug demo dataset: SYNTHETIC, built inside
  ``EdgeCaseScenarios.fp16_master_weight_mixup()`` with seed 42; teacher
  network = initial weights + N(0, 0.03) perturbation, 256 noiseless
  samples. No external or bundled datasets are used anywhere.

5. Working Code
---------------

- ``SimCollectives`` — deterministic stand-ins for all-reduce, all-gather,
  reduce-scatter, flat sharding (remainder-aware), with TypeError /
  ValueError validation of world size and inputs.
- ``NumpyAdam`` — elementwise Adam shared by the baseline, every DP worker
  and every FSDP shard (DRY: one optimizer, three uses).
- ``TinyTwoLayerNet`` — the 2-layer tanh MLP with manual numpy gradients,
  decomposed into per-layer forward/backward helpers so the FSDP trainer
  can gather/free layer by layer.
- ``TrainingBundle`` — dataset + training plan + initial weights, seed 42.
- ``DataParallelTrainer`` — happy path: per-worker mini-batches, simulated
  all-reduce, bit-identical sync assertion, gradient-equivalence check.
  Edge path: ``sync=False`` demonstrates worker drift.
- ``FSDPTrainer`` — per-layer all-gather -> compute -> free -> backward
  regather -> reduce-scatter -> sharded Adam update; reconstructs full
  parameters and is asserted equivalent to the single-worker baseline.
- ``MemoryCalculator`` — 16-bytes-per-parameter breakdown and ZeRO-1/2/3
  per-GPU state memory tables (GB) for 1B/7B models at N = 1, 2, 4, 8,
  plus "largest model that fits X GB".
- ``CommunicationCalculator`` — DP all-reduce vs FSDP (2 vs 3 collectives)
  vs HSDP per-GPU volume tables, per-layer chunk size, Olmo3 config.
- ``ActivationMemoryModel`` — activation memory with/without checkpointing
  at several checkpoint intervals (the classic sqrt-style trade-off).
- ``EdgeCaseScenarios`` — labelled edge cases: uneven shards, world_size=1
  degenerate run, invalid inputs (TypeError/ValueError), drift without
  all-reduce, fp16 master-weight divergence, gradient accumulation check.
- ``Exercise1Solution`` / ``Exercise2Solution`` / ``Exercise3Solution`` —
  the three exercises, implemented and run by ``main()``.
- ``eli5_walkthrough()``, ``torch_availability_report()`` and five
  ``visualize_*`` figure functions.

6. ELI5 Code Walkthrough
------------------------

Run ``python3 MATH-036_distributed_training_fsdp.py`` and read section 8
of the output, produced by ``eli5_walkthrough()``: it narrates the recipe
book (parameters), the candy tasting (mini-batches), the note sharing
(all-reduce), and the torn poster (sharding) on tiny hardcoded numbers.

7. Visualization
----------------

Exact files written to ``figures/`` next to this module:

- ``figures/MATH036_fig1_dataset_and_baseline.png``
- ``figures/MATH036_fig2_memory_per_gpu_zero_stages.png``
- ``figures/MATH036_fig3_comm_volume_dp_vs_fsdp.png``
- ``figures/MATH036_fig4_worker_drift_no_allreduce.png``
- ``figures/MATH036_fig5_fp16_master_weight_divergence.png``

8. Expected Outcomes
--------------------

All numbers below are deterministic (seed 42); the module prints the exact
values each run, and asserts the tolerances.

- Memory (state only, decimal GB): 7B plain DP = 112.00 at any N; ZeRO-1 at
  N=8 = 38.50; ZeRO-2 at N=8 = 26.25; ZeRO-3/FSDP at N=8 = 14.00. 1B: 16.00
  / 5.50 / 3.75 / 2.00. On one 80 GB GPU the largest mixed-precision Adam
  model is 5.0B params (plain DP), rising to 40.0B at ZeRO-3 with N=8.
- Communication (7B, fp16, per GPU per step): DP all-reduce at N=8 =
  24.50 GB; keep-gathered FSDP (2 collectives) identical at 24.50 GB;
  free+regather FSDP (3 collectives) = 36.75 GB; per-layer chunk at N=8
  ~0.38 GB; Olmo3-style HSDP(16,32) at 512 GPUs ~14.82 GB vs ~27.95 GB for
  pure keep-gathered FSDP at 512 (about 53 percent).
- Baseline training: eval MSE falls from O(1) to a small value over 60
  steps (exact values printed; deterministic).
- Data parallelism (N=4): workers remain bit-identical after every step
  (max pairwise distance exactly 0.0); the all-reduced gradient matches
  the full-batch gradient within 1e-12 (typically ~1e-16); final
  parameters match the baseline within 1e-9.
- FSDP (N=4, uneven shards: 42 -> [11,11,10,10], 7 -> [2,2,2,1],
  1 -> [1,0,0,0]): final parameters match the baseline within 1e-9
  (typically < 1e-12); final eval losses agree within 1e-9.
- Degenerate world_size=1: FSDP output is bit-identical (np.array_equal)
  to the DataParallelTrainer world_size=1 baseline.
- Drift edge case: without the all-reduce the max pairwise parameter
  distance is positive after the first step and grows by orders of
  magnitude over 40 steps (order 1e-2..1e0, printed exactly); with the
  all-reduce it stays exactly 0.0.
- fp16 master-weight bug: ~100 percent of optimizer updates are erased by
  fp16 quantization (printed fraction, expected >= 0.99); the parameter
  distance to the fp32-master run grows roughly linearly, and the loss gap
  grows while the buggy run stays frozen.
- Gradient accumulation: accumulated micro-batch gradient equals the
  full-batch gradient within 1e-12.
- Activation memory (defaults: 32 layers, hidden 4096, seq 2048,
  micro-batch 4): ~36.51 GB without checkpointing, ~3.29 GB with
  per-layer checkpointing.
- Invalid inputs (world_size 0 / -1 / 2.5, stage 5, non-array sharding
  input) raise ValueError or TypeError with informative messages.
- Five PNG figures are written under ``figures/`` (names in section 7).

9. Exercises
------------

Exercise 1 (data-parallel sync verification). Run the data-parallel step
at world_size=4 and verify (a) all workers hold bit-identical parameters
after every step and (b) the all-reduced gradient equals the full-batch
gradient. Hint: DataParallelTrainer already performs both checks — find
where, then explain why equal per-worker batch sizes are required for the
gradient identity; try an uneven split and see which error fires first.

Exercise 2 (FSDP sharded equivalence). Train the two-layer model with
FSDPTrainer at world_size=4 and compare final parameters with the
single-worker baseline. Hint: reconstruct the full tensors from shards with
the same helper the trainer uses; use a 1e-9 tolerance and explain why the
match is not bit-exact at N=4 but is bit-exact at N=1.

Exercise 3 (memory and communication tables). Reproduce the per-GPU memory
table for 1B and 7B models at N = 1, 2, 4, 8 for plain DP and ZeRO 1-3,
plus the DP-vs-FSDP communication table, and find the largest model that
fits an 80 GB GPU at each stage. Hint: predict one cell by hand first
(e.g. ZeRO-2, 7B, N=4) and check against MemoryCalculator.

10. Exercise Solutions
----------------------

The three exercises above are implemented as runnable classes in this same
file (per the curriculum convention "solutions in the module"):
``Exercise1Solution``, ``Exercise2Solution`` and ``Exercise3Solution``.
``main()`` executes all three and prints PASS lines for each assertion.
"""

# MATH-036 — Distributed Training and FSDP for Small-Scale LLM Builders
# .
# Purpose: single-file, CPU-only educational simulation of data
# parallelism, ZeRO/FSDP sharding, the 16-bytes-per-parameter memory math,
# communication-volume analysis, and the classic distributed failure modes.

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")  # headless backend, set BEFORE importing pyplot
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
PARAM_ORDER = ("W1", "b1", "W2", "b2")
LAYER_KEYS = (("W1", "b1"), ("W2", "b2"))
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _set_seeds(seed: int = SEED) -> None:
    """Fix every random source so repeated runs print identical numbers."""
    random.seed(seed)
    np.random.seed(seed)


_set_seeds()  # deterministic from the moment the module is imported


def section(title: str) -> None:
    """Print a loud section header so long console output stays navigable."""
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def _validate_world_size(value: int) -> int:
    """Validate a world size (number of simulated workers).

    Raises TypeError for non-integers (bool counts as non-int here on
    purpose: True is almost certainly a bug in caller code) and
    ValueError for integers below 1.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"world_size must be an int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"world_size must be >= 1, got {value}")
    return value


def split_batch_evenly(
    Xb: np.ndarray, yb: np.ndarray, world_size: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split a batch into equal per-worker mini-batches.

    A real DistributedSampler guarantees equally many samples per rank;
    the equality is what makes "mean of per-worker mean-gradients" equal
    the full-batch gradient, so we enforce it instead of silently
    approximating.
    """
    _validate_world_size(world_size)
    if Xb.shape[0] % world_size != 0:
        raise ValueError(
            f"batch of {Xb.shape[0]} samples is not divisible by "
            f"world_size={world_size}; use a DistributedSampler with "
            "drop_last=True (or padding) so every rank sees equally many samples"
        )
    return np.array_split(Xb, world_size), np.array_split(yb, world_size)


def max_pairwise_distance(param_copies: list[dict[str, np.ndarray]]) -> float:
    """Largest L2 distance between any two workers' full parameter vectors."""
    flats = [
        np.concatenate([p[k].reshape(-1) for k in PARAM_ORDER])
        for p in param_copies
    ]
    worst = 0.0
    for i in range(len(flats)):
        for j in range(i + 1, len(flats)):
            worst = max(worst, float(np.linalg.norm(flats[i] - flats[j])))
    return worst


# ---------------------------------------------------------------------------
# Simulated collectives (single process, deterministic)
# ---------------------------------------------------------------------------
class SimCollectives:
    """Deterministic single-process stand-ins for NCCL collectives.

    Each "worker" is an entry in a Python list. Real collectives move bytes
    over a network; these move numpy arrays, but the SEMANTICS that matter
    for correctness (everyone ends with the same averaged tensor; gathered
    tensors are exact concatenations of shards) are preserved, and the
    byte volumes are accounted separately by the trainers.
    """

    @staticmethod
    def shard_sizes(total: int, n: int) -> list[int]:
        """Contiguous flat shard sizes; the first ``total % n`` shards take
        the remainder (np.array_split semantics), e.g. 10 over 3 -> [4,3,3]."""
        _validate_world_size(n)
        if total < 1:
            raise ValueError(f"cannot shard {total} elements")
        return [total // n + (1 if i < total % n else 0) for i in range(n)]

    @staticmethod
    def shard_flat(tensor: np.ndarray, n: int) -> list[np.ndarray]:
        """Shard a tensor's flat view across n workers (FSDP-style flat
        sharding). Returns owned copies; remainder shards may be empty."""
        if not isinstance(tensor, np.ndarray):
            raise TypeError(
                f"expected a numpy array to shard, got {type(tensor).__name__}"
            )
        flat = tensor.reshape(-1)
        SimCollectives.shard_sizes(flat.size, n)  # validates n and size
        return [part.copy() for part in np.array_split(flat, n)]

    @staticmethod
    def all_gather(shards: list[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
        """Concatenate per-worker flat shards back into the full tensor.

        Every worker performs this op and receives the identical result;
        we compute it once, which is exactly what a deterministic
        all-gather guarantees.
        """
        flat = np.concatenate([np.asarray(s).reshape(-1) for s in shards])
        return flat.reshape(shape)

    @staticmethod
    def all_reduce_mean(arrays: list[np.ndarray]) -> np.ndarray:
        """Elementwise mean across workers (what a sum-all-reduce followed
        by a division, or a mean all-reduce, delivers to every rank)."""
        if not arrays:
            raise ValueError("all_reduce_mean needs at least one worker array")
        return np.stack([np.asarray(a) for a in arrays], axis=0).mean(axis=0)

    @staticmethod
    def reduce_scatter_mean(arrays: list[np.ndarray]) -> list[np.ndarray]:
        """Reduce (mean) full-length per-worker arrays, then scatter: worker
        w receives only segment w of the averaged array.

        A ring reduce-scatter fuses the two phases into one pass; the
        numerical result is the same as reduce-then-scatter, which is what
        we compute. Each worker ends holding its own shard of the mean.
        """
        n = len(arrays)
        _validate_world_size(n)
        mean = SimCollectives.all_reduce_mean(arrays).reshape(-1)
        return [part.copy() for part in np.array_split(mean, n)]


# ---------------------------------------------------------------------------
# Optimizer (shared by baseline, DP workers and FSDP shards)
# ---------------------------------------------------------------------------
class NumpyAdam:
    """Minimal elementwise Adam over a dict of arrays.

    One optimizer implementation serves the single-worker baseline, every
    data-parallel worker and every FSDP parameter shard: Adam is purely
    elementwise, so running it on a shard computes exactly the updates the
    full-tensor run computes for those elements.
    """

    def __init__(
        self,
        params: dict[str, np.ndarray],
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        if lr <= 0:
            raise ValueError(f"learning rate must be positive, got {lr}")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        # Optimizer states live next to the parameters they describe: full
        # tensors for DP/baseline, tiny shards for FSDP. That locality is
        # the whole memory story of ZeRO/FSDP.
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        """One Adam update, in place, on the provided parameter dict."""
        self.t += 1
        for k, g in grads.items():
            if params[k].shape != g.shape:
                raise ValueError(
                    f"shape mismatch for {k}: params {params[k].shape} vs grads {g.shape}"
                )
            m = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            v = self.beta2 * self.v[k] + (1.0 - self.beta2) * g * g
            self.m[k] = m
            self.v[k] = v
            m_hat = m / (1.0 - self.beta1**self.t)
            v_hat = v / (1.0 - self.beta2**self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ---------------------------------------------------------------------------
# The tiny two-layer model (manual numpy autodiff, layer-decomposed)
# ---------------------------------------------------------------------------
class TinyTwoLayerNet:
    """A 6-7-1 tanh MLP with hand-written gradients.

    The forward/backward pass is decomposed into per-layer static helpers
    so the FSDP trainer can all-gather one layer, use it, free it, and
    re-gather it in backward — the same choreography real FSDP performs,
    just with two layers instead of dozens of transformer blocks.
    """

    @staticmethod
    def forward_layer1(X: np.ndarray, p: dict[str, np.ndarray]):
        z1 = X @ p["W1"] + p["b1"]
        return z1, np.tanh(z1)

    @staticmethod
    def forward_layer2(h: np.ndarray, p: dict[str, np.ndarray]) -> np.ndarray:
        return h @ p["W2"] + p["b2"]

    @staticmethod
    def forward(X: np.ndarray, p: dict[str, np.ndarray]):
        z1, h = TinyTwoLayerNet.forward_layer1(X, p)
        pred = TinyTwoLayerNet.forward_layer2(h, p)
        return pred, (z1, h)

    @staticmethod
    def mse(pred: np.ndarray, y: np.ndarray) -> float:
        diff = pred - y
        return float(np.mean(diff * diff))

    @staticmethod
    def backward_layer2(
        pred: np.ndarray, y: np.ndarray, h: np.ndarray, p: dict[str, np.ndarray]
    ):
        """Gradients of MSE w.r.t. layer-2 parameters, plus dL/dh."""
        n = y.shape[0]
        g_pred = 2.0 * (pred - y) / n
        grads = {"W2": h.T @ g_pred, "b2": g_pred.sum(axis=0)}
        gh = g_pred @ p["W2"].T
        return grads, gh

    @staticmethod
    def backward_layer1(
        X: np.ndarray, z1: np.ndarray, h: np.ndarray, gh: np.ndarray
    ) -> dict[str, np.ndarray]:
        dz1 = gh * (1.0 - h * h)  # tanh'(z) = 1 - tanh(z)^2, recomputed from h
        return {"W1": X.T @ dz1, "b1": dz1.sum(axis=0)}

    @staticmethod
    def backward(
        pred: np.ndarray,
        cache: tuple[np.ndarray, np.ndarray],
        X: np.ndarray,
        y: np.ndarray,
        p: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        z1, h = cache
        g2, gh = TinyTwoLayerNet.backward_layer2(pred, y, h, p)
        g1 = TinyTwoLayerNet.backward_layer1(X, z1, h, gh)
        return {**g2, **g1}


# ---------------------------------------------------------------------------
# Synthetic data, training plan and initial parameters (seed 42)
# ---------------------------------------------------------------------------
def make_dataset(
    n_train: int = 256,
    n_eval: int = 128,
    d_in: int = 6,
    noise: float = 0.05,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic regression data; see docstring section 4 for the schema."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n_train + n_eval, d_in))
    y = (
        np.sin(1.5 * X[:, 0:1])
        + 0.4 * X[:, 1:2] ** 2
        + 0.3 * X[:, 2:3] * X[:, 3:4]
        + noise * rng.standard_normal((n_train + n_eval, 1))
    )
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def make_initial_params(
    d_in: int = 6, d_hidden: int = 7, d_out: int = 1, seed: int = SEED
) -> dict[str, np.ndarray]:
    """Seed-42 Xavier-style initial weights for the tiny two-layer net.

    d_hidden=7 is deliberate: at world_size=4 the flat parameter counts
    (42, 7, 7, 1) are NOT divisible by 4, so every run exercises the
    uneven-shard remainder logic for free.
    """
    rng = np.random.default_rng(seed)
    return {
        "W1": rng.normal(0.0, 1.0 / np.sqrt(d_in), size=(d_in, d_hidden)),
        "b1": 0.01 * rng.standard_normal(d_hidden),
        "W2": rng.normal(0.0, 1.0 / np.sqrt(d_hidden), size=(d_hidden, d_out)),
        "b2": np.zeros(d_out),
    }


def make_training_plan(
    X: np.ndarray,
    y: np.ndarray,
    steps: int = 60,
    total_batch: int = 32,
    seed: int = SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pre-drawn batches shared by every trainer (world sizes 1/2/4/8 all
    divide 32), so baseline-vs-distributed comparisons use identical data."""
    rng = np.random.default_rng(seed)
    plan = []
    for _ in range(steps):
        idx = rng.choice(X.shape[0], size=total_batch, replace=False)
        plan.append((X[idx], y[idx]))
    return plan


@dataclass
class TrainingBundle:
    """Everything a scenario needs: data, plan, and identical init weights."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_eval: np.ndarray
    y_eval: np.ndarray
    plan: list[tuple[np.ndarray, np.ndarray]]
    init_params: dict[str, np.ndarray]

    @classmethod
    def build(cls, steps: int = 60, seed: int = SEED) -> "TrainingBundle":
        X_train, y_train, X_eval, y_eval = make_dataset(seed=seed)
        return cls(
            X_train=X_train,
            y_train=y_train,
            X_eval=X_eval,
            y_eval=y_eval,
            plan=make_training_plan(X_train, y_train, steps=steps, seed=seed),
            init_params=make_initial_params(seed=seed),
        )


@dataclass
class RunResult:
    """What every trainer returns: histories, communication bytes, params."""

    label: str
    eval_losses: list[float]
    drift: list[float]
    loss_spread: list[float]
    comm_bytes: float
    params: dict[str, np.ndarray]
    comm_breakdown: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Scenario 1: data parallelism with all-reduce
# ---------------------------------------------------------------------------
@dataclass
class DataParallelTrainer:
    """Simulated data-parallel training on N workers.

    Happy path (sync=True): every worker computes gradients on its own
    mini-batch, a simulated all-reduce averages them, and every worker
    applies the identical average — so parameters stay bit-identical, which
    the trainer asserts after every step. It also cross-checks that the
    averaged gradient equals the full-batch gradient (true exactly when
    per-worker batch sizes are equal).

    Edge path (sync=False): the all-reduce is 'forgotten', each worker
    applies its own gradient, and the workers drift apart — the classic
    missing-collective / missing-distributed-sampler bug.
    """

    world_size: int
    lr: float = 0.01
    sync: bool = True
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    label: str = "DP"

    def __post_init__(self) -> None:
        _validate_world_size(self.world_size)
        if self.lr <= 0:
            raise ValueError(f"learning rate must be positive, got {self.lr}")

    def train(
        self,
        plan: list[tuple[np.ndarray, np.ndarray]],
        init_params: dict[str, np.ndarray],
        X_eval: np.ndarray,
        y_eval: np.ndarray,
    ) -> RunResult:
        _set_seeds()
        n = self.world_size
        keys = list(init_params.keys())
        # Full model replica on every worker — that replication is exactly
        # the memory cost data parallelism pays (16 B/param per rank).
        worker_params = [
            {k: init_params[k].copy() for k in keys} for _ in range(n)
        ]
        optimizers = [
            NumpyAdam(worker_params[w], lr=self.lr, beta1=self.beta1,
                      beta2=self.beta2, eps=self.eps)
            for w in range(n)
        ]
        n_params = int(sum(init_params[k].size for k in keys))
        # Ring all-reduce volume: 2(N-1)/N x elements x 2 bytes (fp16 grads).
        ring = 2.0 * (n - 1) / n if n > 1 else 0.0
        eval_losses: list[float] = []
        drift: list[float] = []
        loss_spread: list[float] = []
        comm_bytes = 0.0
        max_grad_gap = 0.0

        for step, (Xb, yb) in enumerate(plan, start=1):
            Xw, yw = split_batch_evenly(Xb, yb, n)
            worker_grads = []
            for w in range(n):
                pred, cache = TinyTwoLayerNet.forward(Xw[w], worker_params[w])
                worker_grads.append(
                    TinyTwoLayerNet.backward(
                        pred, cache, Xw[w], yw[w], worker_params[w]
                    )
                )

            if self.sync:
                averaged = {
                    k: np.stack([worker_grads[w][k] for w in range(n)], axis=0)
                    .mean(axis=0)
                    for k in keys
                }
                # Simulated all-reduce: every worker receives an identical
                # copy of the averaged tensor, as a real collective promises.
                applied = [{k: averaged[k].copy() for k in keys} for _ in range(n)]
                comm_bytes += ring * n_params * 2
                # Correctness cross-check: mean of per-worker mean-gradients
                # must reproduce the full-batch gradient (equal batch sizes).
                pred, cache = TinyTwoLayerNet.forward(Xb, worker_params[0])
                full_grad = TinyTwoLayerNet.backward(
                    pred, cache, Xb, yb, worker_params[0]
                )
                for k in keys:
                    gap = float(np.max(np.abs(averaged[k] - full_grad[k])))
                    max_grad_gap = max(max_grad_gap, gap)
                    if not np.allclose(averaged[k], full_grad[k], rtol=0.0, atol=1e-12):
                        raise AssertionError(
                            f"all-reduced gradient deviates from full-batch "
                            f"gradient at step {step}, key {k}: gap {gap:.3e}"
                        )
            else:
                applied = worker_grads  # the bug: nobody shares gradients

            for w in range(n):
                optimizers[w].step(worker_params[w], applied[w])

            distance = max_pairwise_distance(worker_params)
            if self.sync and distance != 0.0:
                raise AssertionError(
                    f"workers hold different parameters after step {step}: "
                    f"distance {distance:.3e}"
                )
            drift.append(distance)
            losses = [
                TinyTwoLayerNet.mse(
                    TinyTwoLayerNet.forward(X_eval, worker_params[w])[0], y_eval
                )
                for w in range(n)
            ]
            eval_losses.append(losses[0])
            loss_spread.append(max(losses) - min(losses))

        if self.sync:
            print(
                f"[{self.label}] {len(plan)} steps: workers bit-identical after "
                f"every step; max |avg grad - full-batch grad| = {max_grad_gap:.2e}"
            )
        return RunResult(
            label=self.label,
            eval_losses=eval_losses,
            drift=drift,
            loss_spread=loss_spread,
            comm_bytes=comm_bytes,
            params=worker_params[0],
            comm_breakdown={"all_reduce_gb_per_step": ring * n_params * 2 / 1e9},
        )


# ---------------------------------------------------------------------------
# Scenario 2: FSDP — sharded parameters, per-layer all-gather, reduce-scatter
# ---------------------------------------------------------------------------
@dataclass
class FSDPTrainer:
    """Simulated FSDP training: nothing but shards ever lives on a worker.

    Choreography per step (the pattern real FSDP/FSDP2 follows per unit):
    forward: all-gather layer 1 -> compute -> free; all-gather layer 2 ->
    compute -> free. Backward: re-gather layer 2 -> gradients ->
    reduce-scatter layer-2 grads -> free; re-gather layer 1 -> gradients ->
    reduce-scatter -> free. Optimizer states (Adam m, v) are sharded too;
    each worker updates only its own shard. The re-gather in backward is
    why some literature counts FSDP communication as 3 collectives' worth
    (forward gather + backward regather + reduce-scatter) instead of 2.
    """

    world_size: int
    lr: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    label: str = "FSDP"

    def __post_init__(self) -> None:
        _validate_world_size(self.world_size)
        if self.lr <= 0:
            raise ValueError(f"learning rate must be positive, got {self.lr}")

    def _gather_layer(
        self,
        keys: tuple[str, ...],
        shard_params: list[dict[str, np.ndarray]],
        shapes: dict[str, tuple[int, ...]],
    ) -> dict[str, np.ndarray]:
        """Simulated per-layer all-gather: every worker ends up with the
        identical full tensors for this layer only."""
        return {
            k: SimCollectives.all_gather(
                [shard_params[w][k] for w in range(self.world_size)], shapes[k]
            )
            for k in keys
        }

    def _reduce_scatter_dicts(
        self, full_grads: list[dict[str, np.ndarray]]
    ) -> list[dict[str, np.ndarray]]:
        """Averaged gradients, scattered back to per-worker flat shards."""
        n = self.world_size
        out: list[dict[str, np.ndarray]] = [dict() for _ in range(n)]
        for k in full_grads[0].keys():
            flat_mean = (
                np.stack([g[k].reshape(-1) for g in full_grads], axis=0)
                .mean(axis=0)
            )
            parts = np.array_split(flat_mean, n)
            for w in range(n):
                out[w][k] = parts[w].copy()
        return out

    def reconstruct_params(
        self,
        shard_params: list[dict[str, np.ndarray]],
        shapes: dict[str, tuple[int, ...]],
    ) -> dict[str, np.ndarray]:
        """All-gather every tensor: what a rank-aware checkpoint loader does
        when it needs the full model in one place."""
        return {
            k: SimCollectives.all_gather(
                [shard_params[w][k] for w in range(self.world_size)], shapes[k]
            )
            for k in PARAM_ORDER
        }

    def train(
        self,
        plan: list[tuple[np.ndarray, np.ndarray]],
        init_params: dict[str, np.ndarray],
        X_eval: np.ndarray,
        y_eval: np.ndarray,
    ) -> RunResult:
        _set_seeds()
        n = self.world_size
        shapes = {k: init_params[k].shape for k in PARAM_ORDER}
        # Shard every parameter tensor flat across the workers (FSDP-style).
        # Remainders are handled by shard_sizes, so uneven tensors are fine.
        shard_params: list[dict[str, np.ndarray]] = [dict() for _ in range(n)]
        for k in PARAM_ORDER:
            parts = SimCollectives.shard_flat(init_params[k], n)
            for w in range(n):
                shard_params[w][k] = parts[w]
        optimizers = [
            NumpyAdam(shard_params[w], lr=self.lr, beta1=self.beta1,
                      beta2=self.beta2, eps=self.eps)
            for w in range(n)
        ]
        n1 = int(init_params["W1"].size + init_params["b1"].size)
        n2 = int(init_params["W2"].size + init_params["b2"].size)
        # One all-gather / reduce-scatter moves (N-1)/N x elements x 2 bytes
        # per GPU on a ring; per-GPU bytes are what limits step time.
        ring_one = (n - 1) / n if n > 1 else 0.0
        comm = {"forward_all_gather": 0.0, "backward_all_gather": 0.0,
                "reduce_scatter": 0.0}
        eval_losses: list[float] = []

        for step, (Xb, yb) in enumerate(plan, start=1):
            Xw, yw = split_batch_evenly(Xb, yb, n)
            # ---- forward: per-layer all-gather, use, free ----
            p1 = self._gather_layer(LAYER_KEYS[0], shard_params, shapes)
            comm["forward_all_gather"] += ring_one * n1 * 2
            z1s, hs = [], []
            for w in range(n):
                z1, h = TinyTwoLayerNet.forward_layer1(Xw[w], p1)
                z1s.append(z1)
                hs.append(h)
            p1 = None  # 'free' the gathered layer, as FSDP does after use

            p2 = self._gather_layer(LAYER_KEYS[1], shard_params, shapes)
            comm["forward_all_gather"] += ring_one * n2 * 2
            preds = [
                TinyTwoLayerNet.forward_layer2(hs[w], p2) for w in range(n)
            ]
            p2 = None

            # ---- backward: re-gather each layer, compute, reduce-scatter ----
            p2 = self._gather_layer(LAYER_KEYS[1], shard_params, shapes)
            comm["backward_all_gather"] += ring_one * n2 * 2
            g2_full, ghs = [], []
            for w in range(n):
                g2, gh = TinyTwoLayerNet.backward_layer2(
                    preds[w], yw[w], hs[w], p2
                )
                g2_full.append(g2)
                ghs.append(gh)
            p2 = None
            g2_shards = self._reduce_scatter_dicts(g2_full)
            comm["reduce_scatter"] += ring_one * n2 * 2

            p1 = self._gather_layer(LAYER_KEYS[0], shard_params, shapes)
            comm["backward_all_gather"] += ring_one * n1 * 2
            g1_full = [
                TinyTwoLayerNet.backward_layer1(Xw[w], z1s[w], hs[w], ghs[w])
                for w in range(n)
            ]
            p1 = None
            g1_shards = self._reduce_scatter_dicts(g1_full)
            comm["reduce_scatter"] += ring_one * n1 * 2

            # ---- sharded optimizer step (Adam is elementwise, so shard
            #      updates equal the baseline's updates for those elements) --
            for w in range(n):
                grads = {**g1_shards[w], **g2_shards[w]}
                optimizers[w].step(shard_params[w], grads)

            full = self.reconstruct_params(shard_params, shapes)
            eval_losses.append(
                TinyTwoLayerNet.mse(
                    TinyTwoLayerNet.forward(X_eval, full)[0], y_eval
                )
            )

        total_comm = sum(comm.values())
        breakdown = {f"{k}_gb_per_step": v / 1e9 / max(len(plan), 1)
                     for k, v in comm.items()}
        print(
            f"[{self.label}] {len(plan)} steps, world_size={n}; per-GPU comm "
            f"{total_comm / max(len(plan), 1) / 1e9:.2f} GB/step "
            f"(fwd gather {breakdown['forward_all_gather_gb_per_step']:.2f} + "
            f"bwd re-gather {breakdown['backward_all_gather_gb_per_step']:.2f} + "
            f"reduce-scatter {breakdown['reduce_scatter_gb_per_step']:.2f})"
        )
        return RunResult(
            label=self.label,
            eval_losses=eval_losses,
            drift=[],
            loss_spread=[],
            comm_bytes=total_comm,
            params=full,
            comm_breakdown=breakdown,
        )


# ---------------------------------------------------------------------------
# The memory math: ZeRO stages 1/2/3
# ---------------------------------------------------------------------------
@dataclass
class MemoryCalculator:
    """Per-GPU state memory for mixed-precision Adam training.

    The 16-bytes-per-parameter budget (fp16 param 2 + fp16 grad 2 + fp32
    master 4 + fp32 m 4 + fp32 v 4) is what plain data parallelism
    replicates on EVERY rank. ZeRO/FSDP shard progressively:
      stage 1 — shard optimizer states (12 B):  4 + 12/N bytes per param
      stage 2 — also shard the fp16 grad (2 B):  2 + 14/N bytes per param
      stage 3 — also shard parameters (2 B):    16/N bytes per param
    Activations are NOT included (see ActivationMemoryModel). GB = 10^9 B.
    """

    n_params: int

    def __post_init__(self) -> None:
        if isinstance(self.n_params, bool) or not isinstance(self.n_params, int):
            raise TypeError(
                f"n_params must be an int, got {type(self.n_params).__name__}"
            )
        if self.n_params < 1:
            raise ValueError(f"n_params must be >= 1, got {self.n_params}")

    STAGE_NAMES = {
        0: "Plain DP (replicated)",
        1: "ZeRO-1 (shard optimizer)",
        2: "ZeRO-2 (+shard grads)",
        3: "ZeRO-3 / FSDP (+shard params)",
    }

    @staticmethod
    def describe_breakdown() -> str:
        return (
            "fp16 param 2 B + fp16 grad 2 B + fp32 master 4 B "
            "+ fp32 Adam m 4 B + fp32 Adam v 4 B = 16 B per parameter"
        )

    def bytes_per_param(self, stage: int, world_size: int) -> float:
        """State bytes per parameter per GPU at a given ZeRO stage."""
        if stage not in (0, 1, 2, 3):
            raise ValueError(f"stage must be one of 0,1,2,3, got {stage}")
        _validate_world_size(world_size)
        if stage == 0:
            return 16.0
        if stage == 1:
            return 4.0 + 12.0 / world_size
        if stage == 2:
            return 2.0 + 14.0 / world_size
        return 16.0 / world_size

    def per_gpu_gb(self, stage: int, world_size: int) -> float:
        return self.n_params * self.bytes_per_param(stage, world_size) / 1e9

    def largest_model_params(
        self, gpu_gb: float, stage: int, world_size: int
    ) -> float:
        """Largest model (in parameters) whose STATES fit one GPU."""
        return gpu_gb * 1e9 / self.bytes_per_param(stage, world_size)

    def table(self, world_sizes: tuple[int, ...] = (1, 2, 4, 8)) -> pd.DataFrame:
        """Per-GPU state memory (GB) per stage and world size."""
        data = {
            f"N={n}": [
                round(self.per_gpu_gb(stage, n), 2)
                for stage in (0, 1, 2, 3)
            ]
            for n in world_sizes
        }
        df = pd.DataFrame(data, index=[self.STAGE_NAMES[s] for s in (0, 1, 2, 3)])
        df.index.name = f"state memory per GPU (GB), {self.n_params/1e9:g}B params"
        return df


# ---------------------------------------------------------------------------
# The communication math: DP vs FSDP vs HSDP
# ---------------------------------------------------------------------------
@dataclass
class CommunicationCalculator:
    """Per-GPU bytes moved per training step on a ring interconnect.

    - DP: one all-reduce of fp16 gradients = 2(N-1)/N x Psi elements.
    - FSDP keeping gathered params (reshard_after_backward=False): forward
      all-gather + gradient reduce-scatter = the same 2(N-1)/N x Psi.
    - FSDP freeing params after forward (default) and re-gathering in
      backward: 3 collectives = 3(N-1)/N x Psi.
    - HSDP: all-gather within the dp_shard group + all-reduce of the local
      shard within the dp_replicate group (idealized model, see docstring).
    The bytes are IDENTICAL for DP and keep-gathered FSDP — the difference
    is granularity (per-layer, overlap-friendly chunks) not volume.
    """

    n_params: int
    bytes_per_elem: int = 2  # fp16
    n_layers: int = 32

    def __post_init__(self) -> None:
        if self.n_params < 1:
            raise ValueError("n_params must be >= 1")
        if self.bytes_per_elem < 1 or self.n_layers < 1:
            raise ValueError("bytes_per_elem and n_layers must be >= 1")

    def _one_collective_factor(self, world_size: int) -> float:
        """(N-1)/N: the fraction of a tensor one GPU ships on a ring for a
        single all-gather or reduce-scatter."""
        _validate_world_size(world_size)
        return (world_size - 1) / world_size if world_size > 1 else 0.0

    def dp_gb_per_step(self, world_size: int) -> float:
        """All-reduce of fp16 gradients: reduce-scatter + all-gather."""
        f = 2.0 * self._one_collective_factor(world_size)
        return f * self.n_params * self.bytes_per_elem / 1e9

    def fsdp_gb_per_step(self, world_size: int, regather_in_backward: bool = False) -> float:
        """2 collectives (keep-gathered) or 3 (free + re-gather in backward)."""
        f = (3.0 if regather_in_backward else 2.0) * self._one_collective_factor(world_size)
        return f * self.n_params * self.bytes_per_elem / 1e9

    def hsdp_gb_per_step(self, dp_shard: int, dp_replicate: int) -> float:
        """HSDP volume (per GPU, per step, keep-gathered idealization)."""
        _validate_world_size(dp_shard)
        _validate_world_size(dp_replicate)
        gather = (
            (dp_shard - 1) / dp_shard * self.n_params * self.bytes_per_elem
        )
        shard_elems = self.n_params / dp_shard
        grad_reduce = (
            2.0
            * (dp_replicate - 1)
            / dp_replicate
            * shard_elems
            * self.bytes_per_elem
        )
        return (gather + grad_reduce) / 1e9

    def per_layer_chunk_gb(self, world_size: int) -> float:
        """Size of ONE per-layer all-gather — the unit FSDP can overlap with
        compute (prefetch) instead of one monolithic collective."""
        return (
            self._one_collective_factor(world_size)
            * (self.n_params / self.n_layers)
            * self.bytes_per_elem
            / 1e9
        )

    def table(self, world_sizes: tuple[int, ...] = (1, 2, 4, 8)) -> pd.DataFrame:
        """Per-GPU communication (GB/step) for the strategies, 7B-style."""
        rows = []
        for n in world_sizes:
            rows.append(
                {
                    "world_size": n,
                    "DP all-reduce": round(self.dp_gb_per_step(n), 2),
                    "FSDP keep-gathered (2 coll.)": round(
                        self.fsdp_gb_per_step(n), 2
                    ),
                    "FSDP free+regather (3 coll.)": round(
                        self.fsdp_gb_per_step(n, regather_in_backward=True), 2
                    ),
                    "HSDP (N/2, 2)": round(self.hsdp_gb_per_step(n // 2, 2), 2)
                    if n >= 2
                    else None,
                    f"per-layer chunk ({self.n_layers} layers)": round(
                        self.per_layer_chunk_gb(n), 2
                    ),
                }
            )
        df = pd.DataFrame(rows).set_index("world_size")
        df.index.name = f"GB per GPU per step, {self.n_params/1e9:g}B params, fp16"
        return df


# ---------------------------------------------------------------------------
# Activation checkpointing and gradient accumulation
# ---------------------------------------------------------------------------
@dataclass
class ActivationMemoryModel:
    """Rough activation-memory model for a plain fp16 transformer.

    Uses the classic ~34 bytes per (token position x hidden unit) per layer
    estimate (Megatron-style analysis, includes attention intermediates).
    Checkpointing every k-th layer stores only k-boundary inputs
    (2 B each) and recomputes up to k layers' worth of activations,
    trading about one extra forward pass (~33% more step time) for memory.
    """

    seq: int = 2048
    batch: int = 4
    hidden: int = 4096
    layers: int = 32
    bytes_per_elem: int = 2
    bytes_per_token_per_layer: float = 34.0

    def __post_init__(self) -> None:
        for name in ("seq", "batch", "hidden", "layers"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.bytes_per_token_per_layer <= 0:
            raise ValueError("bytes_per_token_per_layer must be positive")

    def peak_gb(self, checkpoint_every_k_layers: int = 0) -> float:
        """Peak activation memory; 0 means no checkpointing."""
        sbh = self.seq * self.batch * self.hidden
        if checkpoint_every_k_layers == 0:
            return (
                self.bytes_per_token_per_layer
                * self.layers
                * sbh
                / 1e9
            )
        k = checkpoint_every_k_layers
        segments = int(np.ceil(self.layers / k))  # stored segment inputs
        recompute_window = k  # activations rebuilt one segment at a time
        stored = 2.0 * self.bytes_per_elem * sbh * segments
        recomputed = self.bytes_per_token_per_layer * sbh * recompute_window
        return (stored + recomputed) / 1e9

    def table(self, ks: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32)) -> pd.DataFrame:
        rows = [
            {
                "checkpoint every k layers": k if k else "off (k=0)",
                "peak activations (GB)": round(self.peak_gb(k), 2),
            }
            for k in ks
        ]
        df = pd.DataFrame(rows).set_index("checkpoint every k layers")
        return df


# ---------------------------------------------------------------------------
# Edge cases and failure modes
# ---------------------------------------------------------------------------
class EdgeCaseScenarios:
    """Clearly labelled edge cases and the classic distributed bugs."""

    @staticmethod
    def uneven_shards_demo(init_params: dict[str, np.ndarray]) -> None:
        """Shards when the parameter count is not divisible by N."""
        print("\n-- Edge case: uneven shards (params not divisible by N) --")
        pages = np.arange(10, dtype=float)
        shards = SimCollectives.shard_flat(pages, 3)
        sizes = [int(s.size) for s in shards]
        gathered = SimCollectives.all_gather(shards, pages.shape)
        print(f"10 elements over 3 workers -> shard sizes {sizes}")
        print(f"all-gather restores the original exactly: {np.array_equal(gathered, pages)}")
        print("This module's own model at world_size=4 (uneven everywhere):")
        for k in PARAM_ORDER:
            n = init_params[k].size
            print(
                f"  {k}: {n} elements -> shard sizes "
                f"{SimCollectives.shard_sizes(int(n), 4)}"
            )

    @staticmethod
    def world_size_one_demo(bundle: TrainingBundle) -> None:
        """Degenerate case: FSDP with world_size=1 must equal plain training."""
        print("\n-- Edge case: world_size=1 (degenerate but must still work) --")
        plan = bundle.plan[:5]
        dp1 = DataParallelTrainer(world_size=1, label="DP ws=1").train(
            plan, bundle.init_params, bundle.X_eval, bundle.y_eval
        )
        fsdp1 = FSDPTrainer(world_size=1, label="FSDP ws=1").train(
            plan, bundle.init_params, bundle.X_eval, bundle.y_eval
        )
        identical = all(
            np.array_equal(dp1.params[k], fsdp1.params[k]) for k in PARAM_ORDER
        )
        print(f"FSDP(ws=1) parameters bit-identical to DP(ws=1): {identical}")
        assert identical, "world_size=1 FSDP must degenerate to plain training"
        print("PASS: sharded code that cannot reproduce N=1 has a plumbing bug.")

    @staticmethod
    def invalid_input_demo() -> None:
        """Input validation: informative TypeError / ValueError."""
        print("\n-- Edge case: invalid inputs raise informative errors --")
        cases = [
            ("shard_flat(arange(10), n=0)",
             lambda: SimCollectives.shard_flat(np.arange(10), 0), ValueError),
            ("shard_flat('not-an-array', n=2)",
             lambda: SimCollectives.shard_flat("not-an-array", 2), TypeError),
            ("shard_flat(empty array, n=2)",
             lambda: SimCollectives.shard_flat(np.array([]), 2), ValueError),
            ("MemoryCalculator(...).per_gpu_gb(stage=5, N=2)",
             lambda: MemoryCalculator(10**9).per_gpu_gb(5, 2), ValueError),
            ("MemoryCalculator(...).per_gpu_gb(stage=1, N=0)",
             lambda: MemoryCalculator(10**9).per_gpu_gb(1, 0), ValueError),
            ("DataParallelTrainer(world_size=0)",
             lambda: DataParallelTrainer(world_size=0), ValueError),
            ("DataParallelTrainer(world_size=2.5)",
             lambda: DataParallelTrainer(world_size=2.5), TypeError),
            ("FSDPTrainer(world_size=-1)",
             lambda: FSDPTrainer(world_size=-1), ValueError),
        ]
        for desc, call, expected in cases:
            try:
                call()
            except expected as err:
                print(f"  OK  {desc} -> {type(err).__name__}: {err}")
            else:
                raise AssertionError(f"missing validation: {desc}")

    @staticmethod
    def drift_without_all_reduce(bundle: TrainingBundle, steps: int = 40) -> dict:
        """The forgotten-all-reduce bug: workers drift apart step by step."""
        print("\n-- Edge case: forgetting the all-reduce (workers drift) --")
        plan = bundle.plan[:steps]
        synced = DataParallelTrainer(
            world_size=4, sync=True, label="DP synced"
        ).train(plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
        broken = DataParallelTrainer(
            world_size=4, sync=False, label="DP unsynced"
        ).train(plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
        print(
            f"after {steps} steps: max pairwise distance with all-reduce = "
            f"{synced.drift[-1]:.1e} (exactly 0.0 every step), without = "
            f"{broken.drift[-1]:.3e}; eval-loss spread across workers = "
            f"{broken.loss_spread[-1]:.3e}"
        )
        assert broken.drift[-1] > 1e-6, "workers should drift without the all-reduce"
        return {
            "steps": steps,
            "drift_sync": synced.drift,
            "drift_nosync": broken.drift,
            "loss_spread_nosync": broken.loss_spread,
        }

    @staticmethod
    def fp16_master_weight_mixup(steps: int = 150, lr: float = 5e-4) -> dict:
        """Silent divergence: keeping Adam MASTER WEIGHTS in fp16.

        Weights around 4.0 have an fp16 ulp of ~3.9e-3, so an Adam step of
        ~lr = 5e-4 is smaller than half an ulp and rounds away EVERY step:
        the parameters freeze while the fp32-master baseline keeps learning.
        """
        print("\n-- Edge case: fp16 master weights (silent divergence) --")
        rng = np.random.default_rng(SEED)
        shapes = {"W1": (6, 7), "b1": (7,), "W2": (7, 1), "b2": (1,)}
        init = {k: rng.normal(4.0, 0.2, size=s) for k, s in shapes.items()}
        teacher = {k: init[k] + rng.normal(0.0, 0.03, size=init[k].shape)
                   for k in PARAM_ORDER}
        X = rng.uniform(-1.0, 1.0, size=(256, 6))
        y = TinyTwoLayerNet.forward(X, teacher)[0]

        correct = {k: v.copy() for k, v in init.items()}
        buggy = {k: v.copy() for k, v in init.items()}
        adam_c = NumpyAdam(correct, lr=lr)
        adam_b = NumpyAdam(buggy, lr=lr)
        distance: list[float] = []
        loss_gap: list[float] = []
        lost = 0
        total = 0

        for _ in range(steps):
            # Correct policy: fp32 master weights (the standard recipe).
            pred, cache = TinyTwoLayerNet.forward(X, correct)
            grads = TinyTwoLayerNet.backward(pred, cache, X, y, correct)
            adam_c.step(correct, grads)
            # Buggy policy: same data, but the master copy is stored fp16.
            pred, cache = TinyTwoLayerNet.forward(X, buggy)
            grads = TinyTwoLayerNet.backward(pred, cache, X, y, buggy)
            before = {k: buggy[k].copy() for k in PARAM_ORDER}
            adam_b.step(buggy, grads)
            for k in PARAM_ORDER:  # THE BUG: quantize the master to fp16
                buggy[k] = buggy[k].astype(np.float16).astype(np.float64)
            for k in PARAM_ORDER:
                lost += int(np.sum(buggy[k] == before[k]))
                total += int(buggy[k].size)
            distance.append(
                float(
                    np.linalg.norm(
                        np.concatenate(
                            [(buggy[k] - correct[k]).reshape(-1) for k in PARAM_ORDER]
                        )
                    )
                )
            )
            lc = TinyTwoLayerNet.mse(TinyTwoLayerNet.forward(X, correct)[0], y)
            lb = TinyTwoLayerNet.mse(TinyTwoLayerNet.forward(X, buggy)[0], y)
            loss_gap.append(abs(lc - lb))

        fraction = lost / total
        print(
            f"after {steps} steps: lost-update fraction = {fraction:.4f} "
            f"(fp16 quantization erases the Adam step); parameter distance to "
            f"the fp32-master run = {distance[-1]:.3e}; eval-loss gap = "
            f"{loss_gap[-1]:.3e}"
        )
        assert fraction > 0.9, "expected nearly all fp16-master updates to be lost"
        assert distance[-1] > 1e-3, "the fp16-master run should visibly diverge"
        return {
            "steps": steps,
            "distance": distance,
            "loss_gap": loss_gap,
            "lost_fraction": fraction,
        }

    @staticmethod
    def gradient_accumulation_check(bundle: TrainingBundle) -> None:
        """Accumulated micro-batch gradients equal the full-batch gradient."""
        print("\n-- Edge case: gradient accumulation equals one big batch --")
        Xb, yb = bundle.plan[0]
        half = Xb.shape[0] // 2
        p = bundle.init_params
        pred, cache = TinyTwoLayerNet.forward(Xb, p)
        full = TinyTwoLayerNet.backward(pred, cache, Xb, yb, p)
        pred1, cache1 = TinyTwoLayerNet.forward(Xb[:half], p)
        g1 = TinyTwoLayerNet.backward(pred1, cache1, Xb[:half], yb[:half], p)
        pred2, cache2 = TinyTwoLayerNet.forward(Xb[half:], p)
        g2 = TinyTwoLayerNet.backward(pred2, cache2, Xb[half:], yb[half:], p)
        # Two equal-size micro-batches: average their mean-loss gradients.
        acc = {k: 0.5 * g1[k] + 0.5 * g2[k] for k in PARAM_ORDER}
        gap = max(float(np.max(np.abs(acc[k] - full[k]))) for k in PARAM_ORDER)
        print(
            f"micro-batches {half}+{half} vs full batch {Xb.shape[0]}: "
            f"max |accumulated - full| = {gap:.2e}"
        )
        assert gap < 1e-12, "gradient accumulation must reproduce the full batch"
        print("PASS: effective batch = micro-batch x accumulation steps.")


# ---------------------------------------------------------------------------
# Exercises, implemented as runnable solution classes
# ---------------------------------------------------------------------------
@dataclass
class Exercise1Solution:
    """Exercise 1: a data-parallel training step with sync verification."""

    world_size: int = 4
    steps: int = 30
    lr: float = 0.01

    def run(self) -> None:
        _set_seeds()
        print("\n-- Exercise 1: DP step with sync verification --")
        bundle = TrainingBundle.build(steps=self.steps)
        baseline = DataParallelTrainer(
            world_size=1, lr=self.lr, label="baseline (ws=1)"
        ).train(bundle.plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
        dp = DataParallelTrainer(
            world_size=self.world_size, lr=self.lr, label=f"DP ws={self.world_size}"
        ).train(bundle.plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
        diff = max(
            float(np.max(np.abs(dp.params[k] - baseline.params[k])))
            for k in PARAM_ORDER
        )
        loss_gap = abs(dp.eval_losses[-1] - baseline.eval_losses[-1])
        print(
            f"final |DP - baseline| max param diff = {diff:.2e}; final eval-loss "
            f"gap = {loss_gap:.2e}; comm volume = {dp.comm_bytes/1e9:.2f} GB total"
        )
        assert diff < 1e-9 and loss_gap < 1e-9
        print("PASS: all-reduce keeps every worker in lock-step with the baseline.")


@dataclass
class Exercise2Solution:
    """Exercise 2: an FSDP sharded step, checked against the baseline."""

    world_size: int = 4
    steps: int = 30
    lr: float = 0.01

    def run(self) -> None:
        _set_seeds()
        print("\n-- Exercise 2: FSDP sharded step vs single-worker baseline --")
        bundle = TrainingBundle.build(steps=self.steps)
        baseline = DataParallelTrainer(
            world_size=1, lr=self.lr, label="baseline (ws=1)"
        ).train(bundle.plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
        fsdp = FSDPTrainer(
            world_size=self.world_size, lr=self.lr, label=f"FSDP ws={self.world_size}"
        ).train(bundle.plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
        diff = max(
            float(np.max(np.abs(fsdp.params[k] - baseline.params[k])))
            for k in PARAM_ORDER
        )
        loss_gap = abs(fsdp.eval_losses[-1] - baseline.eval_losses[-1])
        print(
            f"final |FSDP - baseline| max param diff = {diff:.2e}; final "
            f"eval-loss gap = {loss_gap:.2e}"
        )
        print(
            "shard map at ws=4: "
            + "; ".join(
                f"{k} {bundle.init_params[k].size}->"
                f"{SimCollectives.shard_sizes(int(bundle.init_params[k].size), 4)}"
                for k in PARAM_ORDER
            )
        )
        assert diff < 1e-9 and loss_gap < 1e-9
        print("PASS: sharded training is numerically equivalent to the baseline.")


@dataclass
class Exercise3Solution:
    """Exercise 3: memory + communication tables at several N and sizes."""

    gpu_gb: float = 80.0

    def run(self) -> None:
        _set_seeds()
        print("\n-- Exercise 3: memory and communication tables --")
        for n_params in (1_000_000_000, 7_000_000_000, 70_000_000_000):
            calc = MemoryCalculator(n_params)
            print(f"\nState memory per GPU, {n_params/1e9:g}B parameters (GB):")
            print(calc.table().to_string())
        comm = CommunicationCalculator(7_000_000_000)
        print("\nPer-GPU communication per step, 7B parameters (GB):")
        print(comm.table().to_string())
        print(
            f"Olmo3-style HSDP(dp_shard=16, dp_replicate=32) on 512 GPUs: "
            f"{comm.hsdp_gb_per_step(16, 32):.2f} GB/step vs pure keep-gathered "
            f"FSDP(512) {comm.fsdp_gb_per_step(512):.2f} GB/step"
        )
        print(f"\nLargest model whose STATES fit one {self.gpu_gb:.0f} GB GPU:")
        calc = MemoryCalculator(1)
        for stage, name in MemoryCalculator.STAGE_NAMES.items():
            row = ", ".join(
                f"N={n}: {calc.largest_model_params(self.gpu_gb, stage, n)/1e9:6.1f}B"
                for n in (1, 8)
            )
            print(f"  {name:28s} {row}")
        print("PASS: every table cell above is computed, none are quoted.")


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------
def eli5_walkthrough() -> None:
    """Narrate the core ideas on tiny hardcoded numbers, for a 5-year-old."""
    _set_seeds()
    print("\n-- ELI5: recipe books, candies, and a torn poster --")
    recipe_book = np.array([1.0, -2.0, 0.5, 3.0, -1.5])
    friends = 3
    print(f"\n1) {friends} friends each copy the SAME recipe book: {recipe_book}")
    copies = [recipe_book.copy() for _ in range(friends)]
    print(f"   Everyone's copy is identical: {all(np.array_equal(c, recipe_book) for c in copies)}")

    print("\n2) Each friend tastes DIFFERENT candies and writes improvement notes:")
    notes = [
        np.array([0.20, -0.10, 0.00, 0.40, -0.30]),
        np.array([0.60, 0.30, -0.20, 0.00, 0.10]),
        np.array([0.10, 0.20, 0.30, -0.20, 0.20]),
    ]
    for i, note in enumerate(notes, start=1):
        print(f"   friend {i} notes: {note}")
    shared = np.stack(notes).mean(axis=0)
    print(f"   They share notes and AVERAGE them (that is an all-reduce): {shared}")

    print("\n3) Everyone updates their book with the SAME shared notes:")
    for c in copies:
        c -= 0.1 * shared
    print(f"   books are still identical: {all(np.array_equal(copies[0], c) for c in copies[1:])}")
    print("   That is data parallelism: same model, different data, shared gradients.")

    print("\n4) Now the book is too big for one desk, so they TEAR it into piles:")
    pages = np.arange(10, dtype=float)
    piles = SimCollectives.shard_flat(pages, 3)
    print(f"   10 pages over 3 friends -> pile sizes {[p.size for p in piles]}")
    print("   (the first friend takes the remainder — uneven is fine)")
    rebuilt = SimCollectives.all_gather(piles, pages.shape)
    print(f"   When they need to read it, they pass copies around (all-gather) "
          f"and the book is whole again: {np.array_equal(rebuilt, pages)}")
    print("   After reading, each friend gives the copies back (free).")
    print("   That is FSDP: nobody stores the whole book, only their own pile.")


# ---------------------------------------------------------------------------
# Optional torch check (guarded, never required)
# ---------------------------------------------------------------------------
def torch_availability_report() -> None:
    """Best-effort report on torch; the module itself is pure numpy."""
    try:
        import torch  # noqa: F401  (guarded: optional, heavy import)
    except Exception:
        print("SKIPPED (torch unavailable) — this module is pure numpy and needs no torch.")
        return
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401

        fsdp2 = "FSDP2 fully_shard is importable"
    except Exception:
        fsdp2 = "FSDP2 fully_shard is NOT in this torch version"
    print(
        f"torch {torch.__version__} detected (CPU build). {fsdp2}.\n"
        "This module never launches processes: all collectives are simulated "
        "in numpy on one process."
    )


# ---------------------------------------------------------------------------
# Visualization (5 figures, Agg backend, never plt.show)
# ---------------------------------------------------------------------------
def _save_figure(fig: plt.Figure, path: Path) -> None:
    """Save, close, and verify the file was actually written."""
    fig.savefig(path, dpi=120)
    plt.close(fig)
    if not path.exists() or path.stat().st_size == 0:
        raise RuntimeError(f"figure was not written: {path}")
    print(f"[figure] saved {path}")


def visualize_dataset_and_baseline(
    path: Path, X_train: np.ndarray, y_train: np.ndarray, baseline: RunResult
) -> None:
    """Figure 1: the synthetic input data and the baseline training outcome."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    ax1.scatter(X_train[:, 0], y_train[:, 0], s=10, alpha=0.55, color="tab:blue")
    ax1.set_xlabel("feature x0")
    ax1.set_ylabel("target y")
    ax1.set_title("Synthetic regression data (seed 42)")
    steps = np.arange(1, len(baseline.eval_losses) + 1)
    ax2.plot(steps, baseline.eval_losses, color="tab:green", lw=2)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("eval MSE")
    ax2.set_title(f"Single-worker baseline ({baseline.label})")
    fig.suptitle("Figure 1 — input data and the single-worker baseline run")
    _save_figure(fig, path)


def visualize_memory_by_stage(path: Path) -> None:
    """Figure 2: per-GPU state memory vs ZeRO stage at several world sizes."""
    stages = ["Plain DP", "ZeRO-1", "ZeRO-2", "ZeRO-3/FSDP"]
    world_sizes = [1, 2, 4, 8]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True,
                             constrained_layout=True)
    for ax, n_params in zip(axes, (1_000_000_000, 7_000_000_000)):
        calc = MemoryCalculator(n_params)
        x = np.arange(len(stages))
        width = 0.2
        for i, ws in enumerate(world_sizes):
            values = [calc.per_gpu_gb(s, ws) for s in range(4)]
            bars = ax.bar(x + (i - 1.5) * width, values, width, label=f"N={ws}")
            ax.bar_label(bars, fmt="%.1f", fontsize=6, rotation=90, padding=2)
        ax.set_yscale("log")
        ax.set_xticks(x, stages, fontsize=9)
        ax.set_title(f"{n_params/1e9:g}B parameters")
        ax.axhline(80, ls="--", lw=1, color="crimson")
        ax.text(0.02, 88, "H100 80 GB", color="crimson", fontsize=8)
    axes[0].set_ylabel("state memory per GPU (GB, log scale)")
    axes[0].legend(title="world size", fontsize=8, title_fontsize=8)
    fig.suptitle(
        "Figure 2 — mixed-precision Adam state memory per GPU by ZeRO stage "
        "(16 B/param replicated; sharding divides by N)"
    )
    _save_figure(fig, path)


def visualize_comm_volume(path: Path) -> None:
    """Figure 3: per-GPU communication volume per step, DP vs FSDP vs HSDP."""
    calc = CommunicationCalculator(7_000_000_000)
    Ns = np.array([2, 4, 8, 16, 32])
    dp = [calc.dp_gb_per_step(int(n)) for n in Ns]
    fsdp3 = [calc.fsdp_gb_per_step(int(n), regather_in_backward=True) for n in Ns]
    hsdp = [calc.hsdp_gb_per_step(int(n) // 2, 2) for n in Ns]
    fig, ax = plt.subplots(figsize=(8.6, 5.0), constrained_layout=True)
    ax.plot(Ns, dp, "o-", label="DP all-reduce = FSDP keep-gathered (2 collectives)")
    ax.plot(Ns, fsdp3, "s--", label="FSDP free + backward re-gather (3 collectives)")
    ax.plot(Ns, hsdp, "^:", label="HSDP (dp_shard=N/2, dp_replicate=2)")
    # The Olmo3/TorchTitan configuration as marked points at N=512.
    ax.plot(512, calc.fsdp_gb_per_step(512), "x", color="tab:orange", ms=9)
    ax.plot(512, calc.hsdp_gb_per_step(16, 32), "*", color="tab:green", ms=14)
    ax.annotate(
        f"Olmo3-style HSDP(16,32)\n512 GPUs: {calc.hsdp_gb_per_step(16, 32):.1f} GB",
        xy=(512, calc.hsdp_gb_per_step(16, 32)),
        xytext=(70, 6), textcoords="offset points", fontsize=8,
        arrowprops=dict(arrowstyle="->", lw=0.8),
    )
    ax.annotate(
        f"pure FSDP(512): {calc.fsdp_gb_per_step(512):.1f} GB",
        xy=(512, calc.fsdp_gb_per_step(512)),
        xytext=(70, -22), textcoords="offset points", fontsize=8,
        arrowprops=dict(arrowstyle="->", lw=0.8),
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512])
    ax.set_xlim(1.8, 700)
    ax.set_xlabel("world size N (log scale)")
    ax.set_ylabel("bytes moved per GPU per step (GB)")
    ax.set_title("Figure 3 — communication volume per step (7B params, fp16)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save_figure(fig, path)


def visualize_worker_drift(path: Path, drift: dict) -> None:
    """Figure 4: worker divergence with and without the gradient all-reduce."""
    steps = np.arange(1, drift["steps"] + 1)
    fig, ax = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    ax.plot(steps, drift["drift_nosync"], "o-", ms=3, color="tab:red",
            label="all-reduce forgotten (bug)")
    ax.plot(steps, drift["drift_sync"], "s-", ms=3, color="tab:blue",
            label="all-reduce applied (correct, exactly 0.0)")
    ax.set_xlabel("training step")
    ax.set_ylabel("max pairwise parameter L2 distance")
    ax.set_title("Figure 4 — worker drift when the gradient all-reduce is missing")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.annotate(
        f"final drift: {drift['drift_nosync'][-1]:.2e}",
        xy=(drift["steps"], drift["drift_nosync"][-1]),
        xytext=(-90, 12), textcoords="offset points", fontsize=8,
        arrowprops=dict(arrowstyle="->", lw=0.8),
    )
    _save_figure(fig, path)


def visualize_precision_bug(path: Path, hist: dict) -> None:
    """Figure 5: the fp16 master-weight bug — silent, growing divergence."""
    steps = np.arange(1, hist["steps"] + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    ax1.plot(steps, hist["distance"], color="tab:red", lw=2)
    ax1.set_xlabel("training step")
    ax1.set_ylabel("L2 distance to fp32-master run")
    ax1.set_title("Parameter divergence (silent, monotone)")
    ax2.plot(steps, hist["loss_gap"], color="tab:purple", lw=2)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("|loss(fp16 master) - loss(fp32 master)|")
    ax2.set_title(f"Eval-loss gap (lost updates: {hist['lost_fraction']:.0%})")
    fig.suptitle("Figure 5 — keeping Adam master weights in fp16")
    _save_figure(fig, path)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------
def print_capacity_limits(gpu_gb: float = 80.0) -> None:
    """The 'when is distributed worth it' decision, in computed numbers."""
    print(
        f"\nLargest model whose STATES fit one {gpu_gb:.0f} GB GPU "
        "(mixed-precision Adam):"
    )
    calc = MemoryCalculator(1)
    for stage, name in MemoryCalculator.STAGE_NAMES.items():
        row = ", ".join(
            f"N={n}: {calc.largest_model_params(gpu_gb, stage, n)/1e9:5.1f}B params"
            for n in (1, 8)
        )
        print(f"  {name:28s} {row}")
    print(
        "Card guidance: start single-GPU; add FSDP when the model stops\n"
        "fitting; tensor/pipeline parallelism only when a single layer or\n"
        "stage will not fit."
    )


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, exercises, and figures."""
    _set_seeds()
    print("MATH-036 — Distributed Training and FSDP for Small-Scale LLM Builders")
    print(f"numpy {np.__version__}, pandas {pd.__version__}, "
          f"matplotlib {matplotlib.__version__} (Agg); all seeds = {SEED}")

    section("0. Environment: torch availability (guarded, optional)")
    torch_availability_report()

    section("1. The memory math: 16 bytes per parameter, sharded by ZeRO stage")
    print(f"Plain DP replicates per parameter: {MemoryCalculator.describe_breakdown()}")
    for n_params in (1_000_000_000, 7_000_000_000):
        calc = MemoryCalculator(n_params)
        print(f"\nState memory per GPU, {n_params/1e9:g}B parameters (GB):")
        print(calc.table().to_string())
    print(
        "\nReading it: a 7B model needs 112 GB of state on every DP rank "
        "(no 80 GB GPU),\nbut only 14 GB per rank at ZeRO-3/FSDP with N=8 — "
        "the sharding saving is exactly 16/N."
    )
    print_capacity_limits(80.0)

    section("2. Communication: DP all-reduce vs FSDP per-layer collectives")
    comm = CommunicationCalculator(7_000_000_000)
    print("Per-GPU communication per step, 7B parameters, fp16 (GB):")
    print(comm.table().to_string())
    print(
        f"\nDP and keep-gathered FSDP move the SAME bytes — the difference is "
        f"granularity:\nFSDP issues {comm.n_layers} small all-gathers of "
        f"~{comm.per_layer_chunk_gb(8):.2f} GB (at N=8) that can overlap with "
        f"compute (prefetch),\nwhile DP waits on one big end-of-backward "
        f"collective. Freeing params after each layer's\nforward and "
        f"re-gathering in backward adds a third collective (the 3-column)."
    )
    print(
        f"Olmo3/TorchTitan HSDP(dp_shard=16, dp_replicate=32) on 512 H100s: "
        f"{comm.hsdp_gb_per_step(16, 32):.2f} GB/step vs "
        f"{comm.fsdp_gb_per_step(512):.2f} GB/step pure FSDP(512) — about "
        f"{comm.hsdp_gb_per_step(16, 32)/comm.fsdp_gb_per_step(512)*100:.0f} "
        f"percent, why the recipe chose hybrid sharding."
    )
    print(
        "When FSDP wins: large models, memory-bound (sharding makes them fit).\n"
        "When DP wins: small models that already fit — no gather/free churn, "
        "no latency from many small collectives."
    )

    section("3. Synthetic data and the single-worker baseline")
    bundle = TrainingBundle.build()
    print(
        f"dataset: X_train {bundle.X_train.shape}, y_train {bundle.y_train.shape}, "
        f"X_eval {bundle.X_eval.shape} (seed {SEED}); "
        f"plan: {len(bundle.plan)} steps x 32 samples"
    )
    n_params = int(sum(v.size for v in bundle.init_params.values()))
    print(f"tiny model: 6-7-1 tanh MLP, {n_params} parameters "
          "(42/7/7/1 — uneven at N=4 on purpose)")
    baseline = DataParallelTrainer(
        world_size=1, lr=0.01, label="baseline (single worker)"
    ).train(bundle.plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
    print(
        f"baseline eval MSE: start {baseline.eval_losses[0]:.4f} -> "
        f"end {baseline.eval_losses[-1]:.4f} over {len(bundle.plan)} steps"
    )

    section("4. Data parallelism with all-reduce (N=4)")
    dp = DataParallelTrainer(
        world_size=4, lr=0.01, label="DP ws=4"
    ).train(bundle.plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
    diff = max(
        float(np.max(np.abs(dp.params[k] - baseline.params[k]))) for k in PARAM_ORDER
    )
    print(
        f"final |DP - baseline| max param diff = {diff:.2e} (assert < 1e-9); "
        f"final eval MSE {dp.eval_losses[-1]:.4f} vs baseline "
        f"{baseline.eval_losses[-1]:.4f}; simulated all-reduce volume "
        f"{dp.comm_breakdown['all_reduce_gb_per_step']:.2e} GB/step "
        f"(tiny model, but the formula scales to 7B)"
    )
    assert diff < 1e-9

    section("5. FSDP sharded training (N=4, uneven shards)")
    fsdp = FSDPTrainer(
        world_size=4, lr=0.01, label="FSDP ws=4"
    ).train(bundle.plan, bundle.init_params, bundle.X_eval, bundle.y_eval)
    diff = max(
        float(np.max(np.abs(fsdp.params[k] - baseline.params[k]))) for k in PARAM_ORDER
    )
    loss_gap = abs(fsdp.eval_losses[-1] - baseline.eval_losses[-1])
    print(
        f"final |FSDP - baseline| max param diff = {diff:.2e} (assert < 1e-9); "
        f"final eval-loss gap = {loss_gap:.2e}"
    )
    print(
        "shard map: "
        + "; ".join(
            f"{k} {bundle.init_params[k].size} -> "
            f"{SimCollectives.shard_sizes(int(bundle.init_params[k].size), 4)}"
            for k in PARAM_ORDER
        )
    )
    assert diff < 1e-9 and loss_gap < 1e-9
    print("PASS: FSDP is numerically equivalent to the single-worker baseline.")

    section("6. Edge cases")
    scenarios = EdgeCaseScenarios()
    scenarios.uneven_shards_demo(bundle.init_params)
    scenarios.world_size_one_demo(bundle)
    scenarios.invalid_input_demo()
    drift_hist = scenarios.drift_without_all_reduce(bundle)
    precision_hist = scenarios.fp16_master_weight_mixup()
    scenarios.gradient_accumulation_check(bundle)

    section("7. Activation checkpointing (memory) and gradient accumulation")
    act = ActivationMemoryModel()
    print(
        f"config: {act.layers} layers, hidden {act.hidden}, seq {act.seq}, "
        f"micro-batch {act.batch} (~34 B per token-position per layer)"
    )
    print(act.table().to_string())
    print(
        "\nPer-layer checkpointing cuts ~36.5 GB to ~3.3 GB for the price of "
        "one extra\nforward pass (~33% more step time). Gradient accumulation "
        "then scales the\neffective batch (micro-batch x steps) without "
        "touching memory — the two\ncompose with FSDP, which is why the card "
        "presents all three together."
    )

    section("8. ELI5 walkthrough")
    eli5_walkthrough()

    section("9. Exercise solutions")
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()

    section("10. Figures")
    visualize_dataset_and_baseline(
        FIG_DIR / "MATH036_fig1_dataset_and_baseline.png",
        bundle.X_train,
        bundle.y_train,
        baseline,
    )
    visualize_memory_by_stage(
        FIG_DIR / "MATH036_fig2_memory_per_gpu_zero_stages.png"
    )
    visualize_comm_volume(FIG_DIR / "MATH036_fig3_comm_volume_dp_vs_fsdp.png")
    visualize_worker_drift(
        FIG_DIR / "MATH036_fig4_worker_drift_no_allreduce.png", drift_hist
    )
    visualize_precision_bug(
        FIG_DIR / "MATH036_fig5_fp16_master_weight_divergence.png", precision_hist
    )

    print(
        "\nAll scenarios passed: DP keeps workers bit-identical, FSDP matches "
        "the baseline\nwithin 1e-9, and the memory, communication, drift and "
        "precision math is all\ncomputed, none of it quoted. Figures are in "
        f"{FIG_DIR}"
    )


if __name__ == "__main__":
    main()
