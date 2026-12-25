"""MATH-020 — Mixed Precision: FP16, BF16, and FP32 Concepts
============================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

Self-contained learning module for card MATH-020 of the 37-card AI curriculum.
Run `python3 MATH-020_mixed_precision.py` (CPU only, no CUDA required): it prints a
narrated lab report and saves three figures under `figures/`. Every number in the
output is computed live from the code below.

1. Concept Summary (ELI5)
-------------------------
Floating-point formats are rulers. FP32 is a very long ribbon with super-fine tick
marks, FP16 is a short ribbon with fine marks, and BF16 is a very long ribbon with
coarse marks. Mixed-precision training does most of its work on the 16-bit ribbons
(half the memory, roughly double the speed on chips built for them) but keeps the
most sensitive numbers on the fine FP32 ribbon. Two things go wrong on the short
FP16 ribbon: numbers taller than 65504 fall off the end (overflow, they become
infinity) and numbers smaller than about 6e-8 vanish between the tick marks
(underflow, they become zero). Loss scaling is the fix for the small ones: multiply
everything by a big number (say 65536) before measuring, then divide by the same
number afterwards.

2. Use Cases
------------
(1) Fit bigger batches by halving activation memory. Memory is usually the first wall
a trainer hits, and 16-bit formats cut it in half. An FP32 number occupies four
bytes; FP16 and BF16 occupy two, so every activation tensor, gradient buffer, and
gradient-allreduce message shrinks by exactly fifty percent. A layer holding one
hundred million FP32 activations needs about 400 MB; in BF16 it needs 200 MB, and the
freed space can buy a larger batch, a longer sequence, or a wider model. That is the
card's use case "Reducing memory for larger batches" in its purest form: identical
training math, half the footprint. The standard recipe still keeps FP32 master
weights and FP32 optimizer statistics, so the weights themselves often shrink by only
1.5x; the big win is activations, which dominate memory in vision and transformer
workloads and are exactly the tensors that run in 16 bits. This sandbox has no GPU,
so the module demonstrates the arithmetic rather than allocation counters: the
bit-layout table shows why a 16-bit value is genuinely half as wide, and the
simulated training step shows the FP32 master copy that real trainers keep beside
the 16-bit working set. When you later read a framework memory report, you can map
every line item to one of these roles and predict in advance which knob frees the
most memory for your model.

(2) Speed up training on supported hardware. Speed is the second payoff, and it comes
from two places. Halved operands halve the memory traffic, and deep learning
arithmetic is usually bandwidth-bound, so simply moving 16-bit tensors is already
roughly twice as fast. On top of that, modern accelerators have matrix units (NVIDIA
tensor cores, TPU MXUs) that multiply FP16 or BF16 tiles at multiples of the FP32
rate, so dense layers can speed up further still. The card's workflow is deliberately
cautious: run a small pilot with autocast, measure tokens per second and peak memory,
and only then commit the long run. Autocast is the mechanism that makes this
practical, because it picks a dtype per operation instead of forcing you to hand-cast
every tensor. Device support, however, is uneven, exactly as the card warns: CUDA
GPUs run both 16-bit formats, Apple MPS supports a subset, and plain CPUs are limited
— CPU autocast in PyTorch accepts BF16 but rejects FP16, which this module
demonstrates live when torch is installed. That is also why the module prints its
precision configuration at startup and measures nothing it did not compute: throughput
claims must come from the target device, not from a CPU sandbox. Treat every
speed-oriented number here as a method to reproduce on real hardware, not as a
benchmark result, and keep pilot runs short enough to iterate on dtype choices.

(3) A/B test precision configurations against the FP32 baseline. Comparing precision
configurations is an experiment, and the card spells out the protocol. First train a
baseline entirely in FP32; then run the identical configuration — same seed, same data
order, same schedule — under autocast with a GradScaler for FP16; then try BF16 if the
hardware supports it. The card's evaluation criteria are numerical stability,
throughput gain, and memory reduction, measured as loss-curve similarity to the FP32
baseline, tokens per second, and peak memory. Loss-curve similarity deserves care:
quantization noise legitimately shifts a loss by a fraction of a percent, so a
tolerance of 1e-6 produces false alarms, while a tolerance around 1e-2 for FP16 and
5e-2 for BF16 cleanly separates "identical dynamics" from "real divergence". The
module builds exactly this discipline: the tolerance edge case computes the same loss
from FP16- and BF16-rounded predictions and shows which rtol values pass and which
cry wolf. Log the precision configuration with every run, as the card's controls
demand — dtypes, loss scale, autocast settings — because a loss curve without that
context cannot be compared with anything. Finally, keep comparison runs short: a
five-minute pilot that catches NaN gradients is far cheaper than an overnight run
that dies at hour six, and the workflow generalizes to any dtype pair you adopt later.

(4) Rescue small gradients with loss scaling (GradScaler). FP16 represents numbers
down to about 6.0e-8 (the smallest subnormal), and anything smaller rounds to zero.
Real gradient tensors span many decades of magnitude: a few coordinates near 1e-1 and
a long tail near 1e-8 or below, so the tail silently vanishes in FP16 — exactly the
card's risk "FP16 can underflow without loss scaling". Loss scaling fixes it with one
multiplication: scale the loss by S (the GradScaler default start is 65536) before
backward, so every gradient arrives multiplied by S and lands in the healthy normal
range; after backward, unscale by dividing by S in FP32 so the optimizer sees true
magnitudes. The scaler also checks the gradients for inf or NaN: if it finds any, it
skips the step and halves S, and every 2000 growth-interval steps it doubles S to
track the largest safe value. The module simulates the whole loop in numpy:
choose_scale reproduces the backoff search, and the step simulator shows that with a
dynamic scale every gradient of a log-uniform population is recovered within a
fraction of a percent, while without scaling about a fifth of them flush to zero and
the survivors near the subnormal floor carry near-100 percent error. BF16 needs none
of this machinery — its exponent range matches FP32 — which is one more reason the
card steers beginners toward BF16 wherever the hardware allows it.

(5) Prefer BF16 when the hardware supports it. BF16 and FP32 share the same 8-bit
exponent, so BF16 inherits FP32's enormous range: roughly 3.4e38 at the top and
about 1.2e-38 for the smallest normal, versus FP16's 65504 ceiling and 6.1e-5 floor.
That is the whole trade in one sentence: BF16 spends its 16 bits on seven mantissa
bits plus FP32's exponent, while FP16 spends them on ten mantissa bits plus a tiny
exponent. In training, range beats mantissa. Activations and intermediate sums
routinely exceed 65504 — a 4096-element dot product of unit-scale values already can
— so FP16 overflows to inf unless you scale carefully, whereas BF16 cannot
realistically overflow. The cost is per-operation rounding: BF16's spacing is 2^-7
(about 0.8 percent) against FP16's 2^-10 (about 0.1 percent), but stochastic training
is noise-tolerant, and in practice BF16 loss curves track FP32 baselines closely.
This is why the card's best practice says "Use BF16 on hardware that supports it",
and why BF16 needs no loss scaling: the small-gradient tail that would flush to zero
in FP16 stays comfortably inside BF16's normal range. The module shows both sides
numerically: the spacing figure draws the three formats' gaps side by side, and the
round-trip exercise measures BF16's worst-case error just under 2^-7 across many
decades of magnitude — coarse but refreshingly predictable at every scale.

(6) Keep reductions and accumulations in FP32. Summing many 16-bit numbers is where
naive mixed precision dies quietly. An FP16 accumulator has a spacing of 32 at a
running total near 50,000, so every partial sum snaps to a coarse grid and the errors
pile up; the module measures a 10,000-element sum that is off in the third decimal,
while the same array summed with an FP32 accumulator lands within about 1e-7 of the
exact answer. This is why every production recipe keeps sensitive reductions in FP32:
loss values, gradient bucket allreduces, batch statistics, and norm computations.
PyTorch's autocast already follows this rule — reductions like sum, mean, and norm
stay in FP32 even inside an FP16 region — but you must know why, because the
protection evaporates the moment you call numpy instead. Numpy's own defaults are a
trap: np.sum of a float16 array returns float16, and np.mean of the same array divides
in float16 too, so a careless metric silently loses three decimal digits, which the
module's silent-promotion edge case demonstrates with measured numbers. The
accumulation exercise makes the mechanism visible across array sizes from 100 to
100,000: the FP32-accumulator error stays flat near 1e-7 while every FP16 path grows
with n, at very different rates for sequential and pairwise summation — a cheap and
complete picture of why the accumulator dtype dominates reduction error.

(7) Debug precision failures: inf, NaN, and silent promotions. Mixed-precision bugs
have a signature, and the card names them: a loss that diverges under mixed precision,
and NaN gradients without loss scaling. The module manufactures each failure on
purpose so you can recognize it in the wild. Overflow looks like inf appearing in an
activation tensor the moment a value crosses 65504; the guardrail is to check
np.isinf on unscaled gradients and skip the step. Underflow looks like the opposite:
gradients that quietly become zero and a model that stops learning rare signals;
loss scaling is the fix. The sneakiest failures involve no infinities at all. Numpy
promotes dtypes silently — add a float64 scalar to a float16 array and the whole array
becomes float64, doubling memory — while the mean of a float16 array stays float16
and loses decimal digits. And "mixed precision can hide numerical issues", as the
card warns: quantization noise of half a percent can mask a real bug or mimic one,
which is why comparisons need format-aware tolerances (roughly 1e-2 for FP16 and 5e-2
for BF16 on loss-like quantities) instead of a reflexive 1e-6. The debug protocol the
module demonstrates end to end: reproduce in a small run, log the precision
configuration, compare against an FP32 baseline with proper tolerances, and inspect
raw magnitudes — the gradient histogram figure shows a healthy distribution before
and after scaling, so you can tell at a glance whether the small end vanished.

3. Assumptions
--------------
- Environment (verified): Python 3.12, Linux, CPU-only sandbox with NO CUDA and no
  GPU. Everything about autocast/GradScaler/tensor cores is therefore an educational
  numpy simulation; torch (CPU build) is OPTIONAL, used only for guarded bonus demos
  (dtype round-trips, CPU autocast), and the module exits 0 without it.
- Library versions assumed: numpy 2.x (NEP-50 promotion: python scalars are weak),
  matplotlib 3.9 with the Agg backend (headless).
- bf16 encoding defaults to TRUNCATION (drop fp32's low 16 bits) because the card
  defines bf16 that way; round_to_nearest=True implements the round-to-nearest-even
  rule real hardware uses, compared against torch when available.
- fp16 encoding implements round-to-nearest-even to match numpy/hardware; it is
  validated against numpy's cast on 200,000 random bit patterns (codec_self_check).
- The card's exercise "train a tiny model with and without autocast and compare loss
  curves" is interpreted as a numpy simulation with three modes (FP32 baseline /
  FP16 master weights / FP16 gradients + loss scaling + FP32 master weights), since
  no GPU is available. The card's `torch.cuda.amp.GradScaler` is the legacy API name;
  the module simulates the modern GradScaler logic (scale, unscale, inf check,
  backoff, growth interval).
- "Large array" in the accumulation exercise means up to 100,000 elements; the
  card's 10,000-element comparison is printed in the core run.
- All data is synthetic with seed 42 (documented per dataset in section 4); results
  are deterministic on a fixed numpy version.

4. Source Datasets
------------------
All datasets are synthetic, generated by this module (license: CC0), all seed 42:
- gradient-population: 4,096 signed float32 magnitudes, log-uniform in [1e-9, 1e-2]
  (the wide magnitude spread of real gradient tensors). Generated in
  make_gradient_population(); used by the step demo and Exercise 2.
- gradient-population-fig: 5,000 values from the same generator, used by figure 2
  (histograms before/after loss scaling).
- tiny-regression: X (64 x 16) standard normal, w_true ~ 2.0 + 0.1*N(0,1),
  y = X @ w_true, start point w0 = w_true + 0.1. Generated inside
  TinyTrainingComparison.run() for the three-mode loss-curve table.
- uniform-sum-arrays: n uniform [0,1) values, n in 100..100,000 (same stream, so
  sizes share prefixes). Generated inside AccumulationBenchmark.measure(); used by
  the accumulation section, Exercise 3, and figure 3.
- random-bit-patterns: 200,000 random uint32 patterns viewed as float32 (covers
  normals, subnormals, inf, NaN) for the encoder self-check in codec_self_check().
- tolerance-demo: 2,048 uniform predictions plus Gaussian noise (sigma 0.05) for the
  loss-tolerance edge case in PrecisionEdgeCases.

5. Working Code
---------------
Happy path: FormatSpec/print_format_table (layouts and derived range constants),
BitLevelCodec plus quantize_fp16/quantize_bf16 (pure bit-operation codecs for
fp32/fp16/bf16, validated against numpy's cast), spacing_of/print_spacing_table
(number-line geometry), MixedPrecisionStepSimulator (one mixed-precision step: fp16
gradient path, fp32 master weights, GradScaler-style dynamic scale), 
TinyTrainingComparison (400-step training in three modes), AccumulationBenchmark
(fp16 vs fp32 summation on 10,000 elements). Edge cases and failures live as labelled
methods in PrecisionEdgeCases: fp16 activation overflow (inf detection), fp16
gradient underflow (flush to zero), silent numpy dtype promotion (NEP-50 table and
coarse mean), loss-comparison tolerance discipline (false-alarm rtol demo), and input
validation (TypeError/ValueError on bad constructor arguments). DRY: all bit math
lives in BitLevelCodec; every consumer goes through the same quantize_fp16 /
quantize_bf16 / spacing_of / gradient_recovery_metrics / make_gradient_population
helpers instead of duplicating logic.

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): it measures a handful of toy numbers with the three rulers,
prints what survives and what vanishes, and narrates loss scaling as "multiply
before measuring, divide after".

7. Visualization
----------------
- figures/MATH020_fig1_format_spacing.png — gap between neighboring representable
  numbers (left) and relative gap (right) vs magnitude for all three formats, log-log.
- figures/MATH020_fig2_loss_scaling_flow.png — GradScaler-style loss-scaling flow
  diagram plus gradient-magnitude histograms before/after scaling, with the fp16
  flush/subnormal/normal zones shaded.
- figures/MATH020_fig3_accumulation_error.png — relative summation error vs array
  size (fp16 sequential loop, fp16 np.sum, fp32 accumulator).

8. Expected Outcomes
-------------------
- Format table: fp16 max 65504, min normal 6.10e-5, min subnormal 5.96e-8, epsilon
  9.77e-4; bf16 max ~3.39e38, min normal 1.18e-38, epsilon 7.81e-3; fp32 max
  ~3.40e38, min normal 1.18e-38, epsilon 1.19e-7.
- Codec self-check: 0 of the finite random bit patterns disagree with numpy's
  float16 cast (exact round-to-nearest-even agreement).
- 0.1 stored: fp32 0.10000000149, fp16 0.09997558594, bf16 truncated 0.099609375,
  bf16 rounded 0.10009765625.
- Exercise 1: bf16 round-trip max relative error just under the 2^-7 (~7.8e-3)
  bound and roughly magnitude-independent; fp16 stays under ~9.8e-4 above its min
  normal but degrades to a few percent in subnormals and flushes to zero below ~3e-8.
- Exercise 2 (seed 42, 4,096 grads): without scaling ~20-22% flush to zero and
  survivors near the subnormal floor show near-100% error; with the dynamically
  chosen scale (65536) 0 flush, max relative error well under 1e-3, ~100% within a
  1% tolerance.
- Tiny training run: FP32 baseline loss falls to roughly 20-50% of initial over 400
  steps; FP16 master weights stall (updates below half the fp16 spacing are lost);
  the scaled fp16-gradient mode with fp32 master weights tracks the baseline.
- Accumulation on 10,000 uniform values: fp16 np.sum error on the order of 1e-3,
  fp32 accumulator ~1e-7, naive sequential fp16 loop worst of all.
- Edge cases: 65505 -> inf; 3e-8 -> 5.96e-8 (98% error); 1e-8 -> 0; float16 array +
  float64 scalar -> float64 (NEP-50); loss comparison shifts ~0.5% (fp16) and ~2%
  (bf16), so rtol=1e-6 false-alarms.
- torch section (only if torch imports): CPU autocast with bfloat16 returns bfloat16
  tensors; float16 CPU autocast raises; bf16 round-to-nearest matches torch
  bit-for-bit on sampled values while truncation differs on about half of them.
  Without torch the section prints "SKIPPED".

9. Exercises
------------
- Exercise 1: round-trip fp32 -> bf16 -> fp32 across magnitudes 1e-6..1e6 and report
  the worst relative error per decade. Hint: quantize_bf16 plus rel_error; compare
  against the 2^-7 bound; repeat for fp16 and explain what happens below 6.1e-5.
- Exercise 2: run the simulated mixed-precision step with and without loss scaling on
  a wide-magnitude gradient population and compare recovered gradients. Hint:
  make_gradient_population, fp16_gradient_path, choose_scale,
  gradient_recovery_metrics (tolerance 1%).
- Exercise 3: quantify fp16 summation error vs fp32 accumulation on large arrays.
  Hint: AccumulationBenchmark.measure over sizes 100..100,000, then
  save_fig3_accumulation_error; explain why the accumulator dtype dominates.

10. Exercise Solutions
----------------------
Implemented as runnable classes in this same file (per the curriculum convention):
Exercise1Solution (bf16/fp16 round-trip error table), Exercise2Solution
(loss-scaling gradient recovery comparison), Exercise3Solution (summation error
sweep; also saves figure 3). main() runs all three and prints their verdicts.
"""

# MATH-020 — Mixed Precision: FP16, BF16, and FP32 Concepts
# AI Curriculum Generator, 2025. CPU-only educational simulation: bit-level
# IEEE-754 codecs, loss scaling, accumulation error, three narrated figures.

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless backend: must be set before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:  # torch is OPTIONAL; the module must exit 0 without it
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def set_seeds(seed: int = SEED) -> None:
    """Fix every RNG we touch so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)


set_seeds()


def section(title: str) -> None:
    """Print a loud section header so the output reads like a lab notebook."""
    bar = "=" * 74
    print(f"\n{bar}\n{title}\n{bar}")


@dataclass(frozen=True)
class FormatSpec:
    """IEEE-754 binary format layout plus derived range constants.

    "bias" is the exponent offset; "epsilon" (2^-mantissa_bits) is the gap between
    1.0 and the next representable value, i.e. the format's precision.
    """

    name: str
    exponent_bits: int
    mantissa_bits: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be a str, got {type(self.name).__name__}")
        if not 2 <= self.exponent_bits <= 30:
            raise ValueError(f"exponent_bits must be in [2, 30], got {self.exponent_bits}")
        if not 1 <= self.mantissa_bits <= 30:
            raise ValueError(f"mantissa_bits must be in [1, 30], got {self.mantissa_bits}")
        if self.exponent_bits + self.mantissa_bits + 1 > 32:
            raise ValueError("a binary32-sized format cannot exceed 32 bits total")

    @property
    def bias(self) -> int:
        return 2 ** (self.exponent_bits - 1) - 1

    @property
    def layout(self) -> str:
        return f"1s / {self.exponent_bits}e / {self.mantissa_bits}m"

    @property
    def max_finite(self) -> float:
        # largest exponent field is reserved for inf/nan, so use (2^e - 2)
        return (2.0 - 2.0 ** -self.mantissa_bits) * 2.0 ** (2 ** self.exponent_bits - 2 - self.bias)

    @property
    def min_normal(self) -> float:
        return 2.0 ** (1 - self.bias)

    @property
    def min_subnormal(self) -> float:
        return 2.0 ** (1 - self.bias - self.mantissa_bits)

    @property
    def machine_epsilon(self) -> float:
        return 2.0 ** -self.mantissa_bits


FORMATS: dict[str, FormatSpec] = {
    "fp16": FormatSpec("fp16", 5, 10),
    "bf16": FormatSpec("bf16", 8, 7),
    "fp32": FormatSpec("fp32", 8, 23),
}


def spacing_of(fmt: FormatSpec, x) -> np.ndarray:
    """Gap between |x| and the next representable number in ``fmt``.

    Normals: spacing = 2^(floor(log2|x|) - mantissa_bits).  Subnormals (below
    min_normal) all sit on one fixed grid, so the gap is the min subnormal.
    """
    a = np.maximum(np.abs(np.asarray(x, dtype=np.float64)), fmt.min_subnormal)
    exponent = np.floor(np.log2(a))
    return np.where(a < fmt.min_normal, fmt.min_subnormal, np.exp2(exponent - fmt.mantissa_bits))


def print_format_table() -> None:
    """Section 1: the three rulers side by side."""
    print(f"{'format':<7}{'layout':<14}{'max finite':>13}{'min normal':>13}"
          f"{'min subnormal':>15}{'epsilon':>12}")
    for name, fmt in FORMATS.items():
        print(f"{name:<7}{fmt.layout:<14}{fmt.max_finite:>13.4g}{fmt.min_normal:>13.4g}"
              f"{fmt.min_subnormal:>15.4g}{fmt.machine_epsilon:>12.3e}")
    print("  epsilon = gap between 1.0 and the next representable value = 2^-mantissa_bits")
    print("  bf16 keeps fp32's 8 exponent bits (same huge range) but only 7 of its 23 mantissa")
    print("  bits; fp16 spends 5 more bits on mantissa but caps values at 65504.")


def print_spacing_table() -> None:
    """Section 3: absolute and relative spacing at selected magnitudes."""
    print("Absolute gap to the next representable number (relative gap in brackets):")
    print(f"{'|x|':>9} |" + "".join(f"{name:>22} |" for name in FORMATS))
    for m in (1e-6, 1e-3, 1.0, 1e3, 1e6):
        cells = []
        for _, fmt in FORMATS.items():
            gap = float(spacing_of(fmt, m))
            cells.append(f"{gap:>10.3g} ({gap / m:>7.1%})")
        print(f"{m:>9.0e} |" + "".join(f"{c:>22} |" for c in cells))
    print("  At |x| = 1e-6 fp16 is already subnormal (fixed 6e-8 grid), so neighbours are ~6%")
    print("  apart: tiny gradients lose most of their digits down there.")


class BitLevelCodec:
    """Pure-numpy bit-level encoders/decoders for fp32, fp16 and bf16.

    Values travel as uint32 bit patterns, exactly the way hardware sees them.  fp16
    encoding implements round-to-nearest-even (RNE), the same rule as CPUs and numpy;
    bf16 encoding defaults to truncation (drop fp32's low 16 bits), the definition on
    this card, with round_to_nearest=True for the hardware RNE rule.
    """

    @staticmethod
    def fp32_bits(values) -> np.ndarray:
        """uint32 IEEE-754 binary32 bit patterns of ``values`` (non-numeric input raises)."""
        a = np.atleast_1d(np.asarray(values, dtype=np.float32))
        return np.ascontiguousarray(a).view(np.uint32)

    @staticmethod
    def fp32_from_bits(bits) -> np.ndarray:
        """Decode uint32 binary32 bit patterns back to float32 values."""
        b = np.atleast_1d(np.asarray(bits)).astype(np.uint32)
        return np.ascontiguousarray(b).view(np.float32)

    @staticmethod
    def fp32_to_bf16_bits(values, round_to_nearest: bool = False) -> np.ndarray:
        """Encode fp32 as bf16 patterns (uint32). Truncation keeps fp32's sign+exponent
        and the top 7 mantissa bits — literally ``bits >> 16``; RNE rounds at the cut."""
        b = BitLevelCodec.fp32_bits(values).astype(np.int64)
        if round_to_nearest:
            keep = b >> 16
            rem = b & 0xFFFF
            round_up = (rem > 0x8000) | ((rem == 0x8000) & ((keep & 1) == 1))
            b16 = keep + round_up
        else:
            b16 = b >> 16
        return b16.astype(np.uint32)

    @staticmethod
    def bf16_bits_to_fp32(bits) -> np.ndarray:
        """Decode bf16 patterns to fp32 (the recovered low 16 bits are zero)."""
        b = (np.atleast_1d(np.asarray(bits)).astype(np.uint32) & 0xFFFF) << 16
        return np.ascontiguousarray(b).view(np.float32)

    @staticmethod
    def fp32_to_fp16_bits(values) -> np.ndarray:
        """Encode fp32 as binary16 patterns (uint32, 16 valid bits), full RNE.

        Re-bias the exponent (127 -> 15), keep the top 10 of 23 mantissa bits and
        round at the cut, then handle the three borders: overflow to inf, underflow
        into subnormals (shift the 24-bit significand until only whole 2^-24 units
        survive), and flush to zero.
        """
        b = BitLevelCodec.fp32_bits(values).astype(np.int64)
        sign = (b >> 31) & 1
        exp32 = (b >> 23) & 0xFF
        frac = b & 0x7F_FFFF
        e16 = exp32 - 127 + 15  # exponent re-biased for binary16

        special = exp32 == 0xFF  # inf/nan pass straight through
        zero = (exp32 == 0) | (e16 < -10)  # too small for any subnormal bit
        normal = (~special) & (exp32 != 0) & (e16 >= 1) & (e16 < 31)
        subnrm = (~special) & (exp32 != 0) & (e16 <= 0) & (e16 >= -10)
        # remaining lanes (e16 >= 31) are overflow -> inf, handled inside out_normal

        # normal path: keep 10 mantissa bits, round-to-nearest-even
        mant = frac >> 13
        rem = frac & 0x1FFF
        round_up = (rem > 0x1000) | ((rem == 0x1000) & ((mant & 1) == 1))
        mant = mant + round_up
        carry = mant == 0x400  # 1.1111111111|1 rolls over into the exponent
        e_n = np.where(carry, e16 + 1, e16)
        mant = np.where(carry, 0, mant)
        e_n = np.minimum(e_n, 31)  # 31 << 10 (0x7C00) is the inf pattern
        out_normal = (sign << 15) | np.where(e_n >= 31, 0x7C00, (e_n << 10) | mant)

        # subnormal path: value = sig * 2^(e16-14) units of 2^-24
        sig = frac | (1 << 23)  # implicit leading 1 (exp32 != 0 on this path)
        shift = np.clip(14 - e16, 1, 24)  # 14..24 inside the subnormal window
        mant_s = sig >> shift
        rem_s = sig & ((1 << shift) - 1)
        half = 1 << (shift - 1)
        round_up_s = (rem_s > half) | ((rem_s == half) & ((mant_s & 1) == 1))
        mant_s = mant_s + round_up_s
        carry_s = mant_s == 0x400  # rounds up to the smallest NORMAL fp16
        out_sub = (sign << 15) | np.where(carry_s, 1 << 10, mant_s)

        out = np.where(subnrm, out_sub, out_normal)
        out = np.where(zero, sign << 15, out)
        out = np.where(special, (sign << 15) | np.where(frac != 0, 0x7E00, 0x7C00), out)
        return out.astype(np.uint32)

    @staticmethod
    def fp16_bits_to_fp32(bits) -> np.ndarray:
        """Decode binary16 patterns (uint32) to float32 values."""
        b = np.atleast_1d(np.asarray(bits)).astype(np.int64) & 0xFFFF
        sign = (b >> 15) & 1
        e = (b >> 10) & 0x1F
        mant = b & 0x3FF
        special = e == 31
        subnrm = (e == 0) & (mant != 0)
        is_zero = (e == 0) & (mant == 0)
        # normal: re-bias exponent 15 -> 127 and shift mantissa 10 -> 23 bits
        out = (sign << 31) | ((e - 15 + 127) << 23) | (mant << 13)
        out = np.where(is_zero, sign << 31, out)
        # subnormal: value = mant * 2^-24 (ldexp performs exactly that scaling)
        sub_bits = np.ldexp(mant.astype(np.float64), -24).astype(np.float32).view(np.uint32)
        out = np.where(subnrm, (sign << 31) | sub_bits.astype(np.int64), out)
        val = out.astype(np.uint32).view(np.float32).copy()
        val[special & (mant == 0) & (sign == 0)] = np.inf
        val[special & (mant == 0) & (sign == 1)] = -np.inf
        val[special & (mant != 0)] = np.nan
        return val


def quantize_fp16(values) -> np.ndarray:
    """Snap values onto the fp16 grid (RNE), returned as float32: exactly what an
    fp16 tensor holds when read back. Used by every consumer in this module."""
    return BitLevelCodec.fp16_bits_to_fp32(BitLevelCodec.fp32_to_fp16_bits(values))


def quantize_bf16(values, round_to_nearest: bool = False) -> np.ndarray:
    """Snap values onto the bf16 grid (default: truncation, per the card)."""
    return BitLevelCodec.bf16_bits_to_fp32(BitLevelCodec.fp32_to_bf16_bits(values, round_to_nearest))


def rel_error(approx, ref) -> np.ndarray:
    """Element-wise |approx - ref| / |ref| (ref must be non-zero)."""
    a = np.asarray(approx, dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    return np.abs(a - r) / np.abs(r)


def demo_codec() -> None:
    """Section 2: encode a few values by hand and show their bit patterns."""
    vals = np.array([1.0, -2.75, 0.1, 65504.0, 1e-8], dtype=np.float32)
    f32b = BitLevelCodec.fp32_bits(vals)
    f16b = BitLevelCodec.fp32_to_fp16_bits(vals)
    f16v = BitLevelCodec.fp16_bits_to_fp32(f16b)
    bftv = BitLevelCodec.bf16_bits_to_fp32(BitLevelCodec.fp32_to_bf16_bits(vals))
    bfrv = BitLevelCodec.bf16_bits_to_fp32(BitLevelCodec.fp32_to_bf16_bits(vals, True))
    print(f"{'value':>10} | {'fp32 bits':>10} | {'fp16':>6} | {'fp16 value':>13} | "
          f"{'bf16 trunc':>10} | {'bf16 value':>12}")
    for i in range(vals.size):
        print(f"{float(vals[i]):>10.3g} | 0x{int(f32b[i]):08X} | 0x{int(f16b[i]):04X} | "
              f"{float(f16v[i]):>13.8g} | 0x{int(BitLevelCodec.fp32_to_bf16_bits(vals)[i]):04X} | "
              f"{float(bftv[i]):>12.9g}")
    print(f"  0.1 is not exact in ANY format; bf16 truncation is biased low ({float(bftv[2]):.11g}),")
    print(f"  while hardware round-to-nearest-even gives {float(bfrv[2]):.11g}.")
    print(f"  1e-8 is below fp16's smallest subnormal (5.96e-8): it encodes to "
          f"{float(f16v[4]):.1f} -- a vanished gradient.")


def codec_self_check(n: int = 200_000, seed: int = SEED) -> dict:
    """Validate the bit-level fp16 encoder against numpy's hardware cast on ``n``
    random uint32 patterns (covers normals, subnormals, inf, NaN)."""
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2 ** 32, size=n, dtype=np.uint32).view(np.float32)
    with np.errstate(over="ignore"):  # casting huge patterns to fp16 -> inf
        ref = x.astype(np.float16).astype(np.float32)
    mine = quantize_fp16(x)
    mismatch = np.isfinite(x) & (mine != ref)
    count = int(mismatch.sum())
    print(f"  fp16 encoder vs numpy cast on {n:,} random bit patterns "
          f"({int(np.isfinite(x).sum()):,} finite): mismatches = {count}")
    if count:
        raise AssertionError(f"fp16 encoder disagrees with numpy on {count} of {n} values")
    return {"n": n, "mismatches": count}


def make_gradient_population(n: int = 4096, seed: int = SEED) -> np.ndarray:
    """Signed log-uniform |gradient| population in [1e-9, 1e-2]: a few large
    coordinates and a long small tail, like real gradient tensors."""
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1.0, 1.0], size=n)
    return (sign * 10.0 ** rng.uniform(-9.0, -2.0, size=n)).astype(np.float32)


def gradient_recovery_metrics(true_grads, recovered, tol: float = 0.01) -> dict:
    """How well did a low-precision gradient path preserve the true gradients?"""
    t = np.asarray(true_grads, dtype=np.float64)
    r = np.asarray(recovered, dtype=np.float64)
    if t.shape != r.shape:
        raise ValueError(f"shape mismatch: true {t.shape} vs recovered {r.shape}")
    rel = np.abs(r - t) / np.abs(t)  # true grads are non-zero by construction
    flushed = int(np.sum((r == 0.0) & (t != 0.0)))
    return {"n": int(t.size), "flushed_to_zero": flushed, "flushed_pct": 100.0 * flushed / t.size,
            "max_rel_err": float(rel.max()), "median_rel_err": float(np.median(rel)),
            "within_tol_pct": 100.0 * float(np.mean(rel <= tol))}


def print_recovery_metrics(label: str, m: dict) -> None:
    """One compact line per recovery mode (DRY printing helper)."""
    print(f"  {label:<28} flushed={m['flushed_to_zero']:>4}/{m['n']} ({m['flushed_pct']:>5.1f}%)  "
          f"max_rel_err={m['max_rel_err']:.3e}  median={m['median_rel_err']:.2e}  "
          f"within 1%: {m['within_tol_pct']:.1f}%")


@dataclass
class MixedPrecisionStepSimulator:
    """One simulated mixed-precision training step (the card's core recipe).

    Master weights live in fp32; the gradient path runs through fp16 with an
    optional loss scale S (multiply before "backward", divide after — exactly what
    GradScaler does); the optimizer consumes unscaled fp32 gradients.
    """

    weights: np.ndarray
    learning_rate: float = 1e-3

    def __post_init__(self) -> None:
        try:
            w = np.asarray(self.weights, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"weights must be numeric, got {type(self.weights).__name__}: {exc}") from exc
        if w.ndim != 1:
            raise ValueError(f"weights must be 1-D for this simulation, got shape {w.shape}")
        if not np.all(np.isfinite(w)):
            bad = int(np.sum(~np.isfinite(w)))
            raise ValueError(f"weights contain {bad} non-finite (NaN/inf) value(s); "
                             "mixed-precision simulation requires finite weights")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive and finite, got {self.learning_rate}")
        self.weights = w

    def fp16_gradient_path(self, grads, scale: float = 1.0) -> np.ndarray:
        """Simulate the fp16 half of a step: gradients measured in fp16 after the
        loss was multiplied by ``scale``, then unscaled in fp32 for the optimizer."""
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"scale must be positive and finite, got {scale}")
        g = np.asarray(grads, dtype=np.float32)
        return (quantize_fp16(g * np.float32(scale)) / np.float32(scale)).astype(np.float32)

    def step(self, grads, scale: float = 1.0, master_weights_fp16: bool = False) -> np.ndarray:
        """Take one optimizer step; ``master_weights_fp16=True`` demonstrates the
        classic pitfall of storing the weights themselves in fp16."""
        g = self.fp16_gradient_path(grads, scale)
        new_w = self.weights - np.float32(self.learning_rate) * g
        return quantize_fp16(new_w) if master_weights_fp16 else new_w

    @staticmethod
    def choose_scale(grads, start: float = 2.0 ** 16, minimum: float = 1.0) -> float:
        """GradScaler-style backoff: start high, halve while any scaled gradient
        would overflow fp16 to inf."""
        g = np.asarray(grads, dtype=np.float32)
        if g.size == 0:
            raise ValueError("grads must be non-empty to choose a loss scale")
        if not np.all(np.isfinite(g)):
            raise ValueError("grads contain NaN/inf; a loss scale cannot fix non-finite gradients")
        scale = float(start)
        while scale >= minimum:
            if not np.isinf(quantize_fp16(g * np.float32(scale))).any():
                return scale
            scale /= 2.0
        return minimum


def demo_training_step() -> None:
    """Section 4: one step with a handful of gradients, scaled and unscaled."""
    set_seeds()
    grads = np.array([2.5e-2, 3.3e-4, 1.2e-6, 4.4e-8, 6.7e-9, 1.1e-10], dtype=np.float32)
    sim = MixedPrecisionStepSimulator(weights=np.full(grads.size, 0.5, dtype=np.float32), learning_rate=1e-2)
    scale = MixedPrecisionStepSimulator.choose_scale(grads)
    off = sim.fp16_gradient_path(grads, scale=1.0)
    on = sim.fp16_gradient_path(grads, scale=scale)
    print(f"GradScaler-style dynamic scale chosen: S = {scale:.0f}")
    print(f"{'true grad':>12} | {'fp16 no scaling':>16} | {'fp16 with scaling':>18}")
    for i in range(grads.size):
        print(f"{float(grads[i]):>12.3e} | {float(off[i]):>16.3e} | {float(on[i]):>18.6e}")
    print("  Without scaling the last three gradients are gone or crushed; after scaling and")
    print("  unscaling in fp32 all six come back with ~4 significant digits.")
    print_recovery_metrics("no scaling", gradient_recovery_metrics(grads, off))
    print_recovery_metrics(f"scaling x{scale:.0f}", gradient_recovery_metrics(grads, on))


@dataclass
class TinyTrainingComparison:
    """Least-squares training in three modes, to compare loss curves.

    (a) fp32 baseline; (b) fp16 master weights — the classic pitfall where updates
    smaller than half an fp16 spacing are lost; (c) the card's recipe: fp16 gradient
    path with loss scaling plus fp32 master weights.
    """

    n_samples: int = 64
    n_features: int = 16
    steps: int = 400
    learning_rate: float = 2e-3
    seed: int = SEED

    @staticmethod
    def _loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        """Mean squared error (half), computed in float64 as the reference."""
        r = X @ w - y
        return float(0.5 * np.mean(r * r))

    def run(self) -> dict:
        set_seeds(self.seed)
        rng = np.random.default_rng(self.seed)
        X = rng.standard_normal((self.n_samples, self.n_features))
        w_true = 2.0 + 0.1 * rng.standard_normal(self.n_features)
        y = X @ w_true
        w0 = (w_true + 0.1).astype(np.float32)  # start ~0.1 away per coordinate
        scale = MixedPrecisionStepSimulator.choose_scale((X.T @ (X @ w0 - y)) / self.n_samples)
        modes: dict[str, np.ndarray] = {
            "fp32 baseline": w0.copy(),
            "fp16 master weights": quantize_fp16(w0),
            "fp16 grads + scaling + fp32 master": w0.copy(),
        }
        names = list(modes)
        losses = {k: [self._loss(modes[k], X, y)] for k in names}
        checkpoints = [s for s in (0, 100, 200, 300, 400) if s <= self.steps]
        for step_i in range(1, self.steps + 1):
            for name in names:
                w = modes[name]
                g = (X.T @ (X @ w - y)) / self.n_samples  # exact device gradient
                if name.startswith("fp16 grads"):
                    g = quantize_fp16(g * np.float32(scale)) / np.float32(scale)
                w_new = w - self.learning_rate * g
                # mode (b): the weights themselves live on the fp16 grid
                modes[name] = quantize_fp16(w_new) if "master weights" in name else w_new.astype(np.float32)
                if step_i in checkpoints:
                    losses[name].append(self._loss(modes[name], X, y))
        print(f"data: X {X.shape}, seed {self.seed}, lr {self.learning_rate}, "
              f"steps {self.steps}, dynamic scale {scale:.0f}")
        print(f"{'step':>5} | " + " | ".join(f"{k:>33}" for k in names))
        for idx, step_i in enumerate(checkpoints):
            print(f"{step_i:>5} | " + " | ".join(f"{losses[k][idx]:>33.6g}" for k in names))
        verdict = {k: 100.0 * (losses[k][-1] / losses[k][0] - 1.0) for k in names}
        for k in names:
            print(f"  final vs initial loss, {k}: {verdict[k]:+7.2f}%")
        print("  The baseline converges; fp16 master weights stall because each update (~1e-4)")
        print("  is below half the fp16 spacing at |w|~2 (~4.9e-4); the scaled fp16-gradient mode")
        print("  with fp32 master weights tracks the baseline — the card's recipe works.")
        return {"losses": losses, "pct_change": verdict, "scale": scale}


@dataclass
class AccumulationBenchmark:
    """Sum the same 16-bit data with different accumulators and compare.

    np.sum on a float16 array returns float16 (numpy sums pairwise on the fp16
    grid); dtype=np.float32 upgrades only the accumulator; a sequential fp16 loop
    shows the naive worst case. Reference: float64 sum.
    """

    n: int = 10_000
    seed: int = SEED

    def measure(self, n: int | None = None) -> dict:
        """One array, three sums, relative errors vs the float64 reference."""
        n = self.n if n is None else n
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        rng = np.random.default_rng(self.seed)  # same stream: sizes share prefixes
        vals = rng.uniform(0.0, 1.0, n)
        f16 = vals.astype(np.float16)
        ref = float(np.sum(vals, dtype=np.float64))
        s_tree16 = float(np.sum(f16))  # pairwise, result dtype float16
        s_acc32 = float(np.sum(f16, dtype=np.float32))  # fp32 accumulator
        acc = np.float16(0.0)  # naive sequential loop, every partial in fp16
        for v in f16:
            acc = np.float16(acc + v)
        s_seq16 = float(acc)
        return {"n": n, "ref": ref, "tree16": s_tree16, "acc32": s_acc32, "seq16": s_seq16,
                "rel_err_tree16": abs(s_tree16 - ref) / ref, "rel_err_acc32": abs(s_acc32 - ref) / ref,
                "rel_err_seq16": abs(s_seq16 - ref) / ref}

    def run(self) -> dict:
        """Section 6: the card's 10,000-element comparison."""
        m = self.measure(self.n)
        print(f"sum of {m['n']:,} uniform [0,1) values, float64 reference = {m['ref']:.6f}")
        print(f"  np.sum(float16 array)          = {m['tree16']:.6f}   rel err {m['rel_err_tree16']:.2e}")
        print(f"  np.sum(float16, dtype=float32) = {m['acc32']:.6f}   rel err {m['rel_err_acc32']:.2e}")
        print(f"  sequential fp16 loop           = {m['seq16']:.6f}   rel err {m['rel_err_seq16']:.2e}")
        print("  The inputs are identical 16-bit values; only the ACCUMULATOR differs. This is why")
        print("  autocast keeps reductions (sum/mean/norm) in fp32 and gradient buckets are")
        print("  allreduced in fp32 in every production recipe.")
        return m


class PrecisionEdgeCases:
    """Labelled failure scenarios: overflow, underflow, silent promotion,
    tolerance discipline, and constructor input validation."""

    @staticmethod
    def fp16_activation_overflow() -> None:
        """Manufacture the classic fp16 activation overflow and detect it."""
        print("-- edge case 1: fp16 activation overflow --")
        acts = np.array([6.0e4, 65504.0, 65505.0, 7.0e4], dtype=np.float32)
        with np.errstate(over="ignore"):
            q = acts.astype(np.float16)
            total = np.float16(60000.0) + np.float16(6000.0)
        for a, b in zip(acts, q):
            tag = "   <-- OVERFLOW to inf" if np.isinf(b) else ""
            print(f"  activation {a:>9.1f} -> fp16 {b:>10.6g}{tag}")
        print(f"  fp16 arithmetic: 60000 + 6000 = {total} (max finite is 65504)")
        print("  detection: np.isinf(...).any() = True -> guardrail: skip step / clip / use bf16")

    @staticmethod
    def fp16_gradient_underflow() -> None:
        """Show gradients flushing to zero near and below the subnormal floor."""
        print("-- edge case 2: fp16 gradient underflow --")
        grads = np.array([1e-4, 1e-6, 1e-7, 3e-8, 1e-8, 1e-9], dtype=np.float32)
        for g, b in zip(grads, quantize_fp16(grads)):
            tag = "   <-- FLUSHED TO ZERO" if b == 0 else ""
            print(f"  gradient {g:>9.1e} -> fp16 {b:>11.4e}   rel err {float(rel_error(b, g)):8.2%}{tag}")
        print("  min subnormal 5.96e-8: values below ~3e-8 (half of it) round to zero; values")
        print("  just above it survive with ~100% error — gradients vanish silently.")

    @staticmethod
    def silent_dtype_promotion() -> None:
        """NEP-50 promotion surprises: expressions silently change dtype."""
        print("-- edge case 3: silent dtype promotion (numpy 2.x, NEP-50) --")
        rows = [
            ("float16 array + python float 1.0", lambda: (np.zeros(4, np.float16) + 1.0).dtype),
            ("float16 array + np.float32(1.0)", lambda: (np.zeros(4, np.float16) + np.float32(1.0)).dtype),
            ("float16 array + np.float64(1.0)", lambda: (np.zeros(4, np.float16) + np.float64(1.0)).dtype),
            ("np.float16(1) + np.float32(2)", lambda: (np.float16(1) + np.float32(2)).dtype),
            ("np.sum(float16 array)", lambda: np.sum(np.zeros(4, np.float16)).dtype),
            ("np.mean(float16 array)", lambda: np.mean(np.zeros(4, np.float16)).dtype),
        ]
        for label, fn in rows:
            print(f"  {label:<38} -> dtype {fn()}")
        arr = np.random.default_rng(SEED).uniform(0.0, 1.0, 4096).astype(np.float16)
        m16 = float(np.mean(arr))
        m32 = float(np.mean(arr, dtype=np.float32))
        m64 = float(np.mean(arr.astype(np.float64)))
        e16, e32 = float(rel_error(m16, m64)), float(rel_error(m32, m64))
        print(f"  mean of 4096 fp16 values: as-is {m16:.8f} (err {e16:.1e}) | "
              f"dtype=float32 {m32:.8f} (err {e32:.1e}) | float64 ref {m64:.8f}")
        print("  A python float is 'weak' (keeps fp16), an np.float64 scalar is 'strong' (promotes")
        print("  the whole array); reductions stay in the input dtype unless you override it.")

    @staticmethod
    def loss_tolerance_discipline() -> None:
        """Compare one loss computed from different-precision predictions."""
        print("-- edge case 4: comparing losses across precisions --")
        rng = np.random.default_rng(SEED)
        pred = rng.uniform(0.0, 1.0, 2048)
        target = pred + rng.normal(0.0, 0.05, 2048)
        loss64 = float(np.mean((target - pred) ** 2))
        loss_f16 = float(np.mean((target - quantize_fp16(pred)) ** 2))
        loss_bf16 = float(np.mean((target - quantize_bf16(pred)) ** 2))
        print(f"  loss from fp64 predictions : {loss64:.8f}")
        print(f"  loss from fp16 predictions: {loss_f16:.8f}  shift {float(rel_error(loss_f16, loss64)):7.3%}")
        print(f"  loss from bf16 predictions: {loss_bf16:.8f}  shift {float(rel_error(loss_bf16, loss64)):7.3%}")
        for rtol in (1e-6, 1e-2, 5e-2):
            print(f"  isclose(fp16 loss, ref, rtol={rtol:g}) = {np.isclose(loss_f16, loss64, rtol=rtol)} | "
                  f"isclose(bf16 loss, ref, rtol={rtol:g}) = {np.isclose(loss_bf16, loss64, rtol=rtol)}")
        print("  Discipline: pick the tolerance from the format's epsilon (fp16 ~1e-2, bf16 ~5e-2")
        print("  for loss-like quantities); rtol=1e-6 false-alarms on harmless quantization noise.")

    @staticmethod
    def input_validation() -> None:
        """Bad constructor arguments must raise informative errors."""
        print("-- edge case 5: input validation --")
        bad_calls = [
            ("non-numeric weights", lambda: MixedPrecisionStepSimulator(weights=np.array(["a", "b"]))),
            ("NaN in weights", lambda: MixedPrecisionStepSimulator(
                weights=np.array([1.0, np.nan, 2.0], np.float32))),
            ("learning_rate = 0", lambda: MixedPrecisionStepSimulator(
                weights=np.ones(3, np.float32), learning_rate=0.0)),
            ("FormatSpec exponent_bits = 1", lambda: FormatSpec("odd", 1, 10)),
            ("empty grads for choose_scale", lambda: MixedPrecisionStepSimulator.choose_scale(
                np.array([], np.float32))),
        ]
        for label, fn in bad_calls:
            try:
                fn()
                print(f"  {label:<34} -> NO ERROR RAISED (unexpected!)")
            except (TypeError, ValueError) as exc:
                print(f"  {label:<34} -> {type(exc).__name__}: {str(exc)[:74]}")

    @classmethod
    def run_all(cls) -> None:
        """Run every edge case in order."""
        cls.fp16_activation_overflow()
        cls.fp16_gradient_underflow()
        cls.silent_dtype_promotion()
        cls.loss_tolerance_discipline()
        cls.input_validation()


def torch_cpu_demo() -> None:
    """Bonus demos with real torch (CPU): dtype round-trips and autocast. Everything
    is wrapped so the module still exits 0 without torch or a feature."""
    if not TORCH_AVAILABLE:
        print("SKIPPED (torch unavailable)")
        return
    try:
        torch.manual_seed(SEED)
        print(f"torch {torch.__version__}; CUDA available: {torch.cuda.is_available()} (CPU-only sandbox)")
        vals = make_gradient_population(2048, seed=SEED)
        nonzero = vals[np.abs(vals) > 1e-6]  # avoid divide-by-zero in rel err
        t = torch.from_numpy(np.ascontiguousarray(nonzero))
        for dt, label in ((torch.float16, "float16"), (torch.bfloat16, "bfloat16")):
            rt = t.to(dt).to(torch.float32).numpy()
            print(f"  torch {label} round-trip of {nonzero.size} wide-magnitude grads: "
                  f"max rel err {float(rel_error(rt, nonzero).max()):.3e}")
        mine_rne = quantize_bf16(nonzero, round_to_nearest=True)
        mine_trunc = quantize_bf16(nonzero)
        ref = t.to(torch.bfloat16).to(torch.float32).numpy()
        print(f"  our bf16 RNE vs torch bf16: {int(np.sum(mine_rne == ref))}/{ref.size} identical")
        print(f"  our bf16 truncation vs torch: {int(np.sum(mine_trunc == ref))}/{ref.size} identical"
              " (truncation is biased; hardware rounds)")
        a = torch.randn(8, 8)
        b = torch.randn(8, 8)
        try:
            with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
                c = a @ b
            print(f"  CPU autocast bfloat16 matmul -> dtype {c.dtype} (supported)")
        except Exception as exc:
            print(f"  CPU autocast bfloat16 unavailable: {type(exc).__name__}: {str(exc)[:70]}")
        try:
            with torch.autocast(device_type="cpu", dtype=torch.float16):
                c = a @ b
            print(f"  CPU autocast float16 matmul -> dtype {c.dtype}")
        except Exception as exc:
            print(f"  CPU autocast float16 not supported ({str(exc)[:60]}...) -> the card's 'CPU")
            print("  support is limited': use bf16 on CPU, fp16 needs a GPU.")
        print("  GradScaler is a no-op without CUDA (enabled=False there); the numpy simulation")
        print("  in section 4 is the full demonstration of its logic.")
    except Exception as exc:  # never let an optional demo break the module
        print(f"torch demo skipped after an error: {type(exc).__name__}: {str(exc)[:100]}")


def eli5_walkthrough() -> None:
    """Narrate the three rulers with toy numbers, for a total beginner."""
    set_seeds()
    print("Imagine measuring ribbons with three rulers:")
    print("  fp32 = a VERY long ribbon with super-fine marks")
    print("  fp16 = a SHORT ribbon with fine marks   (biggest mark: 65504)")
    print("  bf16 = a VERY long ribbon with coarse marks")
    print("\nStep 1: the number 1.0 has its own tick mark on all three rulers.")
    print(f"  fp32 reads {float(np.float32(1.0)):.8f} | fp16 reads {float(quantize_fp16(1.0)[0]):.8f} | "
          f"bf16 reads {float(quantize_bf16(1.0)[0]):.8f}")
    print("\nStep 2: what each ruler says the number 0.1 is:")
    print(f"  fp32 reads {float(np.float32(0.1)):.11f}")
    print(f"  fp16 reads {float(quantize_fp16(0.1)[0]):.11f}")
    print(f"  bf16 reads {float(quantize_bf16(0.1)[0]):.11f} (coarse marks -> bigger wobble)")
    print("\nStep 3: add a tiny bit (0.0001) to 1.0:")
    print(f"  fp32: 1.0 + 0.0001 = {float(np.float32(1.0) + np.float32(0.0001)):.8f} (the fine ruler notices)")
    tiny_sum = quantize_fp16(np.float32(1.0) + np.float32(0.0001))[0]
    print(f"  fp16: 1.0 + 0.0001 = {float(tiny_sum):.8f} (marks too far apart: nothing changed!)")
    print("\nStep 4: a very long ribbon measurement, 70000:")
    with np.errstate(over="ignore"):
        big = float(np.float32(70000.0).astype(np.float16))
    print(f"  fp16 says {big} — the ribbon ENDS at 65504, so the number 'fell off' (infinity).")
    print("\nStep 5: a very tiny gradient, 0.00000001:")
    print(f"  fp16 says {float(quantize_fp16(1e-8)[0]):.1f} — too small to see between the marks (zero!).")
    print("\nStep 6: the loss-scaling trick for tiny gradients:")
    tiny, scale = 1e-8, 65536.0
    measured = float(quantize_fp16(tiny * scale)[0])
    print(f"  multiply before measuring: {tiny:.1e} x {scale:.0f} = {tiny * scale:.3e}")
    print(f"  fp16 now sees it: {measured:.6e} (alive!)")
    print(f"  divide back after: {measured / scale:.6e} — the tiny gradient recovered in fp32.")
    print("\nMoral: cheap 16-bit rulers are fine for most of training, but keep a fine fp32 ruler")
    print("for the weights and the sums, and scale tiny things up before measuring them.")


@dataclass
class Exercise1Solution:
    """Exercise 1: fp32 -> bf16 -> fp32 round-trip error across magnitudes."""

    decades: range = range(-6, 7)  # 1e-6 .. 1e6
    samples_per_decade: int = 256
    seed: int = SEED

    def run(self) -> dict:
        """Measure per-decade median/max relative error for bf16 and fp16."""
        set_seeds(self.seed)
        rng = np.random.default_rng(self.seed)
        print(f"round-trip fp32 -> 16-bit -> fp32, {self.samples_per_decade} samples/decade, seed {self.seed}")
        print(f"{'magnitude':>10} | {'bf16 median':>11} | {'bf16 max':>9} | "
              f"{'fp16 median':>11} | {'fp16 max':>9} | {'fp16 zeroed':>11}")
        worst = {"bf16": 0.0, "fp16": 0.0, "fp16_normal": 0.0}
        for k in self.decades:
            vals = (rng.uniform(1.0, 2.0, self.samples_per_decade) * 10.0 ** k).astype(np.float32)
            e_bf = rel_error(quantize_bf16(vals), vals)
            e_fp = rel_error(quantize_fp16(vals), vals)
            zeroed = int(np.sum(quantize_fp16(vals) == 0))
            if 10.0 ** k >= FORMATS["fp16"].min_normal:
                worst["fp16_normal"] = max(worst["fp16_normal"], float(e_fp.max()))
            worst["bf16"] = max(worst["bf16"], float(e_bf.max()))
            worst["fp16"] = max(worst["fp16"], float(e_fp.max()))
            print(f"{'1e' + str(k):>10} | {float(np.median(e_bf)):>11.2e} | {float(e_bf.max()):>9.2e} | "
                  f"{float(np.median(e_fp)):>11.2e} | {float(e_fp.max()):>9.2e} | {zeroed:>11}")
        print(f"  bf16 worst relative error {worst['bf16']:.3e} — just under the 2^-7 = "
              f"{2.0 ** -7:.3e} bound (one spacing), and roughly the same at EVERY magnitude:")
        print("  that magnitude-independence is the defining property of floating point.")
        print(f"  fp16 worst error in its NORMAL range: {worst['fp16_normal']:.3e} "
              f"(bound 2^-10 = {2.0 ** -10:.3e}); in subnormals it degrades badly, and below")
        print("  ~3e-8 the round-trip returns exact zeros (vanished gradients).")
        return worst


@dataclass
class Exercise2Solution:
    """Exercise 2: mixed-precision step with vs without loss scaling."""

    n_grads: int = 4096
    seed: int = SEED

    def run(self) -> dict:
        """Compare gradient recovery with and without a dynamic loss scale."""
        set_seeds(self.seed)
        grads = make_gradient_population(self.n_grads, seed=self.seed)
        sim = MixedPrecisionStepSimulator(weights=np.full(8, 0.5, dtype=np.float32))
        scale = MixedPrecisionStepSimulator.choose_scale(grads)
        print(f"population: {self.n_grads} signed gradients, log-uniform [1e-9, 1e-2], seed {self.seed}")
        print(f"dynamic scale from GradScaler-style backoff: S = {scale:.0f}")
        off = sim.fp16_gradient_path(grads, scale=1.0)
        on = sim.fp16_gradient_path(grads, scale=scale)
        print_recovery_metrics("no loss scaling", gradient_recovery_metrics(grads, off))
        print_recovery_metrics(f"loss scaling x{scale:.0f}", gradient_recovery_metrics(grads, on))
        print("  Verdict: without scaling the small tail flushes to zero (100% error) and subnormal")
        print("  survivors are crushed; with scaling every gradient round-trips through fp16 and")
        print("  comes back within a fraction of a percent after the fp32 unscale — exactly why")
        print("  GradScaler multiplies before backward.")
        return {"scale": scale, "off": gradient_recovery_metrics(grads, off),
                "on": gradient_recovery_metrics(grads, on)}


@dataclass
class Exercise3Solution:
    """Exercise 3: fp16 summation error vs fp32 accumulation on large arrays."""

    sizes: tuple = (100, 215, 464, 1000, 2154, 4641, 10000, 21544, 46415, 100000)
    seed: int = SEED

    def run(self) -> dict:
        """Sweep array sizes, print the error table, and save figure 3."""
        set_seeds(self.seed)
        bench = AccumulationBenchmark(seed=self.seed)
        errs: dict[str, list[float]] = {"seq16": [], "tree16": [], "acc32": []}
        print(f"{'n':>7} | {'fp16 loop':>10} | {'fp16 np.sum':>11} | {'fp32 accum':>10}")
        for n in self.sizes:
            m = bench.measure(n)
            errs["seq16"].append(m["rel_err_seq16"])
            errs["tree16"].append(m["rel_err_tree16"])
            errs["acc32"].append(m["rel_err_acc32"])
            print(f"{n:>7} | {m['rel_err_seq16']:>10.2e} | {m['rel_err_tree16']:>11.2e} | "
                  f"{m['rel_err_acc32']:>10.2e}")
        print("  The fp32 accumulator stays near 1e-7 at every size; both fp16 paths grow with n")
        print("  (the sequential loop worst, pairwise np.sum much better but still ~4 orders of")
        print("  magnitude worse than fp32). Accumulate reductions in fp32.")
        save_fig3_accumulation_error(self.sizes, errs)
        return errs


def save_fig1_format_spacing() -> Path:
    """Figure 1: how far apart neighbouring numbers are, per format."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "MATH020_fig1_format_spacing.png"
    colors = {"fp16": "#1f77b4", "bf16": "#ff7f0e", "fp32": "#2ca02c"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)
    for name, fmt in FORMATS.items():
        xs = np.logspace(np.log10(fmt.min_subnormal), np.log10(fmt.max_finite * 0.999), 400)
        ax1.loglog(xs, spacing_of(fmt, xs), color=colors[name], label=name)
    fp16_max = FORMATS["fp16"].max_finite
    ax1.axvline(fp16_max, color="#d62728", ls="--", lw=1.2)
    ax1.text(fp16_max * 2.2, 1e-12, " fp16 stops here\n (65504)", rotation=90, va="bottom",
             ha="left", fontsize=9, color="#d62728")
    ax1.set(xlabel="value magnitude |x|", ylabel="gap to next representable number",
            title="Absolute spacing: fp16 is a short ruler,\nbf16 a long coarse one")
    ax1.legend(loc="upper left", title="format")
    for name, fmt in FORMATS.items():
        xs = np.logspace(np.log10(max(fmt.min_subnormal, 1e-8)), 6.0, 400)
        ax2.loglog(xs, spacing_of(fmt, xs) / xs, color=colors[name], label=name)
        ax2.axhline(fmt.machine_epsilon, color=colors[name], ls=":", lw=1.0)
    ax2.axvline(FORMATS["fp16"].min_normal, color="#7f7f7f", ls="--", lw=1.0)
    ax2.text(FORMATS["fp16"].min_normal * 1.2, 2e-6,
             "left of here fp16 is subnormal:\nrelative gaps explode", fontsize=9)
    ax2.set(xlabel="value magnitude |x|", ylabel="relative gap (spacing / |x|)",
            title="Relative precision: flat at 2^-mantissa_bits\nfor normals (dotted lines mark epsilon)")
    ax2.legend(loc="upper right", title="format")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] saved: {path}")
    return path


def _flow_box(ax, x: float, y: float, text: str) -> None:
    """Draw one rounded box of the loss-scaling flow diagram."""
    ax.text(x, y, text, ha="center", va="center", fontsize=8.6,
            bbox=dict(boxstyle="round,pad=0.42", fc="#eef4fb", ec="#3b6ea5", lw=1.1))


def save_fig2_loss_scaling_flow() -> Path:
    """Figure 2: loss-scaling flow diagram + gradient histograms before/after."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "MATH020_fig2_loss_scaling_flow.png"
    pop = make_gradient_population(5000, seed=SEED)
    scale = MixedPrecisionStepSimulator.choose_scale(pop)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)
    # panel 1: the GradScaler recipe as a flow diagram
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Loss-scaling training step (GradScaler recipe)", fontsize=11)
    boxes = [
        (0.17, 0.82, "1. forward + loss\nin fp16 (autocast)"),
        (0.50, 0.82, f"2. loss x S\n(S starts at {scale:.0f})"),
        (0.83, 0.82, "3. backward in fp16\nsmall grads survive"),
        (0.83, 0.30, "4. unscale grads / S\nin fp32"),
        (0.50, 0.30, "5. optimizer step\nfp32 master weights"),
        (0.17, 0.30, "6. inf/NaN in grads?\nshrink S, skip step"),
    ]
    for x, y, text in boxes:
        _flow_box(ax, x, y, text)
    arrow = dict(arrowstyle="->", color="#3b6ea5", lw=1.4)
    ax.annotate("", xy=(0.34, 0.82), xytext=(0.27, 0.82), arrowprops=arrow)
    ax.annotate("", xy=(0.67, 0.82), xytext=(0.60, 0.82), arrowprops=arrow)
    ax.annotate("", xy=(0.83, 0.41), xytext=(0.83, 0.71), arrowprops=arrow)
    ax.annotate("", xy=(0.66, 0.30), xytext=(0.73, 0.30), arrowprops=arrow)
    ax.annotate("", xy=(0.33, 0.30), xytext=(0.40, 0.30), arrowprops=arrow)
    ax.annotate("", xy=(0.44, 0.71), xytext=(0.20, 0.41),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3, ls="--",
                                connectionstyle="arc3,rad=-0.25"))
    ax.text(0.06, 0.56, "backoff: S/2 and retry;\ndouble S every 2000 good steps",
            fontsize=8, color="#d62728", ha="left")
    # panels 2 and 3: histograms with fp16 zone shading
    fp16 = FORMATS["fp16"]
    t0, t1 = fp16.min_subnormal, fp16.min_normal
    for ax, data, title in (
        (axes[1], np.abs(pop), "gradient magnitudes: NO loss scaling"),
        (axes[2], np.abs(pop) * scale, f"after loss scaling x{scale:.0f}"),
    ):
        lo, hi = float(data.min()) / 2.0, float(data.max()) * 2.0
        ax.hist(data, bins=np.logspace(np.log10(lo), np.log10(hi), 46),
                color="#4c72b0", edgecolor="white", lw=0.3)
        ax.set_xscale("log")
        for a, b, color in ((lo, t0, "#d62728"), (t0, t1, "#ff9f43"), (t1, hi, "#2ca02c")):
            if max(a, lo) < min(b, hi):
                ax.axvspan(max(a, lo), min(b, hi), color=color, alpha=0.16)
        flushed = 100.0 * float(np.mean(quantize_fp16(np.sign(pop) * data) == 0))
        ax.set_ylim(0, ax.get_ylim()[1] * 1.38)
        ax.set_title(f"{title}\n{flushed:.1f}% of gradients flush to zero in fp16", fontsize=10.5)
        ax.set(xlabel="|gradient| (log scale)", ylabel="count")
        ax.legend(handles=[Patch(fc="#d62728", alpha=0.25, label="flushes to 0 (< 6e-8)"),
                           Patch(fc="#ff9f43", alpha=0.25, label="subnormal: coarse"),
                           Patch(fc="#2ca02c", alpha=0.25, label="normal fp16: healthy")],
                  loc="upper left", fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] saved: {path}")
    return path


def save_fig3_accumulation_error(sizes, errs) -> Path:
    """Figure 3: relative summation error vs array size for three accumulators."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "MATH020_fig3_accumulation_error.png"
    fig, ax = plt.subplots(figsize=(8.4, 5.4), constrained_layout=True)
    x = np.asarray(sizes, dtype=float)
    # guard exact zeros so the log-log axes never receive log(0)
    ax.loglog(x, np.maximum(errs["seq16"], 1e-17), "o-", color="#d62728", label="fp16 sequential loop")
    ax.loglog(x, np.maximum(errs["tree16"], 1e-17), "s-", color="#1f77b4", label="fp16 np.sum (pairwise)")
    ax.loglog(x, np.maximum(errs["acc32"], 1e-17), "^-", color="#2ca02c",
              label="fp32 accumulator (np.sum dtype=float32)")
    ax.axhline(2.0 ** -11, ls=":", color="#1f77b4", lw=1.1)
    ax.text(x[0], 2.0 ** -11 * 0.45, "1/2 ULP(fp16) at 1.0", fontsize=8, color="#1f77b4")
    ax.axhline(2.0 ** -24, ls=":", color="#2ca02c", lw=1.1)
    ax.text(x[0], 2.0 ** -24 * 0.45, "1/2 ULP(fp32) at 1.0", fontsize=8, color="#2ca02c")
    ax.set(xlabel="array size n", ylabel="relative error vs float64 reference",
           title="Summing 16-bit data: the accumulator dtype dominates the error")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="center left")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] saved: {path}")
    return path


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercises, and the figures."""
    set_seeds()
    torch_note = f"{torch.__version__} (CPU)" if TORCH_AVAILABLE else "not installed"
    print(f"MATH-020 mixed precision | numpy {np.__version__} | matplotlib {matplotlib.__version__} | "
          f"torch {torch_note} | seed {SEED}")
    print("precision configuration logged (card best practice): device=CPU, no CUDA")

    section("1. THE THREE RULERS: IEEE-754 LAYOUTS AT A GLANCE")
    print_format_table()

    section("2. BIT-LEVEL CODEC: ENCODE AND DECODE BY HAND")
    demo_codec()
    codec_self_check()

    section("3. NUMBER-LINE GEOMETRY: SPACING AND RELATIVE PRECISION")
    print_spacing_table()

    section("4. ONE MIXED-PRECISION STEP, WITH AND WITHOUT LOSS SCALING")
    demo_training_step()

    section("5. TINY TRAINING RUN: THREE RECIPES COMPARED (LOSS CURVES)")
    TinyTrainingComparison().run()

    section("6. ACCUMULATION: FP16 VS FP32 ON 10,000 ELEMENTS")
    AccumulationBenchmark().run()

    section("7. EDGE CASES: OVERFLOW, UNDERFLOW, PROMOTION, TOLERANCE, VALIDATION")
    PrecisionEdgeCases.run_all()

    section("8. OPTIONAL: REAL TORCH ON CPU (GUARDED)")
    torch_cpu_demo()

    section("9. ELI5 WALKTHROUGH")
    eli5_walkthrough()

    section("10. EXERCISE SOLUTIONS")
    print("Exercise 1: bf16/fp16 round-trip error across magnitudes")
    Exercise1Solution().run()
    print("\nExercise 2: loss scaling vs no scaling on a gradient population")
    Exercise2Solution().run()
    print("\nExercise 3: fp16 vs fp32 summation on large arrays (saves figure 3)")
    Exercise3Solution().run()

    section("11. FIGURES")
    save_fig1_format_spacing()
    save_fig2_loss_scaling_flow()
    fig3 = FIGURES_DIR / "MATH020_fig3_accumulation_error.png"
    if fig3.exists():
        print(f"[figure] saved earlier by Exercise 3: {fig3}")
    print("\nAll sections complete. Compare mixed-precision loss curves against the fp32 baseline")
    print("with format-aware tolerances before committing to a long run.")


if __name__ == "__main__":
    main()
