"""
MATH-026 - FP8 and Low-Precision Training: E4M3, E5M2, and Delayed Scaling
==========================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

Self-contained learning module for card MATH-026 of a 37-card AI curriculum.
It EMULATES FP8 arithmetic bit-exactly on a CPU: OCP E4M3 and E5M2 encoders
and decoders (subnormals, round-to-nearest-even, saturation vs raw overflow),
per-tensor and per-block scaling, delayed scaling with a history window and
a growth factor, and a simulated mixed-FP8 training run compared with FP32.

1. Concept Summary (ELI5)
-------------------------
FP8 stores each number in one byte - eight on/off switches - instead of the
four bytes FP32 uses, so a chip can move and multiply several times more
numbers per second. There are two 8-bit rulers: E4M3 is a short ruler with
fine marks (up to about 448), and E5M2 is a long ruler with coarse marks (up
to about 57,344). A giraffe does not fit on the short ruler, so before
measuring we shrink every number by the same factor (scaling), measure, then
stretch the answer back afterwards. Delayed scaling means using yesterday's
shrink factor because measuring the animal first is too slow - usually fine,
but a sudden growth spurt (activation spike) squashes numbers off the end of
the ruler for one step. This module builds both rulers bit by bit, shrinks
giraffes with and without delay, and trains a tiny model both ways to see
what the low-precision way actually costs.

2. Use Cases
------------
Seven use cases, each tied to this card's content (formats, scaling methods,
the BF16/FP8 comparison workflow, and the failure modes).

2.1 Halve the memory bill for weights and activations
An FP8 value occupies exactly one byte, so moving weights and activations
from BF16 (two bytes) to FP8 halves their storage, and from FP32 (four
bytes) to a quarter. The saving compounds across a training run: a
70-billion-parameter model needs roughly 140 GB for BF16 weights but
roughly 70 GB in E4M3, which frees memory budget for longer sequences,
bigger batches, or deeper activation checkpoints, and gradient tensors kept
in E5M2 shrink the backward pass by the same factor. Bandwidth drops with
storage, and on modern accelerators memory traffic - not raw FLOPS - is
often the binding constraint, so the step gets faster even where tensor
cores sit idle. The optimizer still keeps FP32 master weights (the exact
recipe this module simulates), so end-to-end savings are smaller than the
4x headline, but every matmul, activation buffer, and all-reduce moves
fewer bytes. This module shows the trade concretely: quantize() round-trips
a tensor through one byte per element, per-tensor scaling keeps relative
error at a few percent, and the clipping demo prints what happens to the
same tensor cast without scaling. Teams can replay exactly this emulation
tensor by tensor to check that the accuracy given up is acceptable before
committing the hardware, which is far cheaper than discovering range
problems mid-run.

2.2 Buy throughput on FP8 tensor cores
Modern accelerators run FP8 matrix multiplications in dedicated hardware:
NVIDIA H100/B200 and AMD MI300 expose FP8 tensor cores with roughly twice
the BF16 FLOPS at similar power. The speedup only materializes if operands
are already in E4M3 or E5M2 when the matmul is issued, which puts scaling
on the critical path: a naive implementation computes an absolute-maximum
reduction over every tensor before every matmul, and those reductions can
eat the speedup they were meant to unlock. Delayed scaling is the standard
fix, and this module implements it faithfully: a windowed history of recent
amax values chooses the scale for the next step, so no reduction sits on
the hot path, and a growth factor of 1.25 reserves headroom so the stale
factor does not overflow the instant a tensor drifts upward. The
DelayedScaler class also shows the cost of that amortization - one stale
step around a sudden activation spike clips values a fresh scale would
have covered, and the demo prints the exact step where it happens and the
step where the window recovers. Transformer Engine users get this
behavior through configuration flags; here you can watch the dynamics,
count overflow events, and decide whether the latency saved is worth an
occasionally clipped step. The emulation measures numerics, not wall-clock
time, but it makes the preconditions for that wall-clock gain measurable
on any laptop.

2.3 Choose E4M3 vs E5M2 per tensor role
The two dominant FP8 formats split the work by tensor role. E4M3 spends
its bits 1/4/3 (sign/exponent/mantissa): values up to about 448 with
relative rounding error up to half an ulp of 2^-4, roughly 6.25 percent.
E5M2 trades one mantissa bit for a fifth exponent bit (1/5/2): range widens
to about 57,344 but worst-case relative error doubles to 2^-3, roughly
12.5 percent. Weights and forward activations are usually well conditioned
- their magnitudes live within a few binades - so the finer E4M3 grid
preserves more signal per byte. Gradients are heavy-tailed: a few entries
are orders of magnitude larger than the rest and the tail moves between
steps, so the wider E5M2 range is worth the coarser grid, and SGD averages
rounding noise across steps anyway. This module quantifies the split
instead of asserting it: Exercise 1 prints a round-trip table with the
relative error of both formats across magnitudes from 2^-9 up to 57,344,
and figure 2 shows E4M3's error tightening in the normal range while
collapsing below 2^-6 - its subnormal region - where E5M2 still has six
binades of normal range left. The simulated training run uses E4M3
operands forward and E5M2 gradients backward, the same role split
production recipes use, and the loss-parity report tells you whether the
split is paying off.

2.4 Read a frontier-lab precision policy without the folklore
A frontier pre-training recipe is never simply 'FP8 everywhere'; it is an
explicit list of which tensor lives in which format. The typical policy
this module mirrors: FP32 master weights in the optimizer, E4M3 weights
and activations inside the GEMMs, E5M2 gradients on the way back, and
layer norms, softmaxes, reductions, and optimizer math kept in FP32 or
BF16. Each exclusion has a numerical reason you can reproduce here:
reductions sum many small terms and lose low-order bits (why db1/db2 stay
in higher precision in FP8Trainer), nonlinearities amplify rounding at
their knees (why tanh runs on dequantized values), and master weights must
not accumulate hundreds of steps of 8-bit rounding (why only the matmul
operands are ever cast). The per-block demo adds the next policy lever:
when one tensor carries outliers, a single scale factor starves everything
else, so scale per block instead. Watching FP8Trainer print per-step
losses, gradient norms, and scale factors next to an FP32 baseline is a
miniature of the dashboards production teams watch - loss-curve parity,
gradient-norm stability, and scale-factor logs are exactly the card's
evaluation criteria. After running this module, a policy line like 'E4M3
GEMMs, E5M2 grads, FP32 master' reads as a list of concrete numerical
arguments rather than folklore, and you can defend or amend each line
with a number.

2.5 Diagnose FP8 training instability from its signatures
When an FP8 run fails, it fails loudly: NaN gradients, a loss curve that
peels away from the baseline, or scale factors saturating every step -
precisely the card's failure signals. This module reproduces each failure
mode in isolation so the signature becomes recognizable. An amax of exactly
zero turns the textbook scale fp8_max/amax into a division by zero - the
hazard demo raises it, then shows the guarded identity-scale fallback that
keeps zeros as zeros. A delayed scale too small for the current tensor
clips: the stale-scale demo prints the fraction of entries pushed past
the representable edge and the RMSE it causes. A delayed scale too large
flushes ordinary values into subnormals or zero - the underflow demo
quantizes a milli-scale tensor under a stale giant scale and reports the
fraction of exact zeros. E4M3's missing infinity means raw overflow lands
on NaN (code 0x7F), not inf - which is why encoders saturate - while E5M2
overflows to a real infinity; the validator shows both conventions side
by side. In production the debugging order is: find the layer whose amax
exceeds its covered range, widen its history window or growth factor, or
demote that one matmul to BF16. The vocabulary - covered range, stale
scale, growth headroom - and the numbers transfer unchanged from this
module's console output to a GPU training log.

2.6 Emulate the numerics on CPU before booking GPU time
FP8 recipes are usually designed on machines that cannot execute them
natively, so bit-exact emulation is a working tool, not just a teaching
aid. This module encodes and decodes both OCP formats in pure numpy: every
rounding decision - subnormals, ties-to-even on the even mantissa code,
saturation versus raw overflow - is visible in a few dozen lines and
testable against hand-computed bit patterns such as 1.0 = 0x38 in E4M3 and
3.375 rounding to 3.5. That makes it suitable for unit tests and CI: a
kernel or scale-policy change can be validated on a laptop before it
consumes GPU hours, and the same tables travel to whatever hardware the
lab books next. The simulated training step mirrors the production data
flow - FP32 master weights, scaled casts into E4M3/E5M2, higher-precision
accumulation, dequantized gradients - so scale-factor policies can be
tuned offline against the FP32 baseline the card requires. The optional
torch probe demonstrates the guarded-integration pattern used in real
codebases: import behind try/except, probe whether the platform actually
exposes usable FP8 dtypes, and degrade gracefully to 'SKIPPED' instead of
crashing. Emulation cannot answer throughput questions, and it models
tensor-core accumulation as float32 dot products of exactly representable
FP8 operands - faithful for the value sets FP8 permits. What it settles
is whether a recipe's numerics are sound before the expensive hardware
arrives.

2.7 Survive outlier channels with per-block scaling
Large-model activations are famous for outlier channels: a tiny fraction
of entries whose magnitudes run tens or hundreds of times the rest. A
single per-tensor scale factor is chosen by that outlier, so every other
value lands in the bottom few codes of the format and the tensor's
information is effectively destroyed - the card lists 'a single scale
factor for wide-dynamic-range tensors' as a common pitfall. Per-block
scaling contains the damage: cut the tensor into small blocks (here 256
elements), give each block its own scale from its own amax, and an outlier
wastes only its own block's range. The clipping demo makes this a number:
it prints per-tensor and per-block RMSE on an outlier-heavy tensor side by
side with the unscaled cast, so containment is measured rather than
asserted. The same idea, hardened into hardware formats that share one
8-bit exponent scale per block, is the microscaling family (MXFP8 and
relatives, 'MXFP' in the card) that vendors are standardizing; per-block
scaling here is its direct ancestor. The demo also shows why per-block is
not free: it computes and stores far more scale factors, and they must
travel with the tensor through the matmul so each block can be unscaled
with its own factor - which is why per-tensor delayed scaling remains the
default in many training stacks while block scaling handles the genuinely
pathological tensors.

3. Assumptions
--------------
- Python 3.12, numpy 2.1.3, matplotlib 3.9.2 (Agg backend). No network, and
  the sandbox is CPU-only: no CUDA, no native FP8 hardware.
- ALL FP8 arithmetic is EMULATED bit-exactly in numpy integer/float ops via
  encoders/decoders for the OCP E4M3 and E5M2 layouts, with subnormals and
  round-to-nearest-even ties-to-even-mantissa rounding for BOTH formats.
- An emulated matmul casts both operands onto their FP8 grid, dequantizes,
  and accumulates in float32 - the accumulation precision real FP8 tensor
  cores use. A product of two 8-bit grid values is exact in float32, so
  only the operand casts approximate the hardware, and those are exact by
  construction (every representable value is produced).
- torch (CPU) is OPTIONAL and GUARDED: if the import fails the probe prints
  "SKIPPED (torch unavailable)". CPU torch exposes no usable FP8 arithmetic
  in any case, so the numpy emulation stays authoritative; torch is never
  required by any scenario.
- The card asks for a "BF16 versus FP8" comparison, but CPU numpy has no
  BF16 dtype, so the high-precision baseline is FP32 (same comparison role;
  stated interpretation, not a silent substitution).
- The card suggests a 200-step comparison; we run 300 steps (a superset that
  includes step 200).
- Delayed-scaling parameters: window 16 steps, growth factor 1.25 headroom
  (task-note values).
- E4M3 has NO infinity encoding (OCP convention): raw overflow lands on the
  NaN code 0x7F, while production-style casts saturate to +/-448. E5M2 has
  +/-inf (0x7C/0xFC) and NaN codes. Both behaviors are implemented and
  demonstrated.
- Fixed seed 42 at import, in main(), and in every entry point; every
  printed number is deterministic across reruns.
- Tiny model: 8-16-1 tanh MLP, MSE loss, plain SGD, batch 32, lr 0.06,
  300 steps (see FP8Trainer). Runtime is well under 120 seconds.

4. Source Datasets
------------------
All data is synthetic, generated by this module with seed 42, license
"generated by this module, CC0". No network access, no external files.

- activation_samples (QuantizationErrorAnalyzer.sample): 200,000 signed
  float64 values, magnitudes log-uniform over [2^-9, 2^8]; schema: 1-D
  array. Used for the per-format error histograms.
- outlier_activations (make_outlier_activations): 4,096 float64 values from
  N(0, 350^2); amax about 1300, far beyond the E4M3 max of 448. Used for
  the clipping demo and figure 3.
- amax_series (make_amax_series): 64 float steps, amax about 1.0 with a
  single spike to 8.0 at step 40. Used for the delayed-scaling spike demo
  and figure 4.
- tiny_regression (make_tiny_dataset): X (256, 8) float64 standard normal;
  y (256, 1) float64 from a tanh-MLP teacher (hidden 16) plus Gaussian
  noise sigma 0.05. Student init from FP8Trainer.init_params (same seed).
  Used for the training comparison and figure 5.

5. Working Code
---------------
- FP8Format / decode_fp8_codes / encode_fp8 / quantize: the bit-exact OCP
  E4M3 + E5M2 codec - subnormals, round-to-nearest-even, saturation, and
  the raw overflow conventions (happy path and edge cases).
- fresh_scale / fp8_matmul: per-tensor scaling helper and the emulated FP8
  GEMM (fp32 accumulate).
- HandExampleValidator: the codec against hand-computed bit patterns.
- QuantizationErrorAnalyzer: per-format error statistics (figures 1-2).
- ScalingLab: per-tensor vs per-block scaling, the clipping demo, the
  amax = 0 division hazard, and stale-scale overflow / underflow edge
  cases (figure 3).
- DelayedScaler: windowed amax history, growth-factor headroom, overflow
  counting (figure 4, Exercise 2).
- FP8Trainer: fp32 baseline vs fp8 per-tensor vs fp8 delayed training
  (figure 5, Exercise 3).
- Exercise1Solution / Exercise2Solution / Exercise3Solution.

6. ELI5 Code Walkthrough
------------------------
`eli5_walkthrough()` measures toy numbers with both rulers (1.6, 3.375),
shrinks a 1000-tall giraffe so it fits the short E4M3 ruler, stretches the
reading back, and finally applies a stale yesterday-scale to a 0.001-tall
giraffe to show underflow - every step narrated in plain language.

7. Visualization
----------------
Exact files written by this module (dpi=120, Agg backend):

figures/MATH026_fig1_format_grids.png
figures/MATH026_fig2_quant_error.png
figures/MATH026_fig3_scaling_clipping.png
figures/MATH026_fig4_delayed_scaling.png
figures/MATH026_fig5_training_comparison.png

fig1: representable-value grids (full range + zoom). fig2: relative-error
histograms and error-vs-magnitude. fig3: outlier activations vs the
unscaled range plus RMSE bars. fig4: amax vs stale covered range plus the
scale factor over time. fig5: training loss and gradient-norm curves for
the three modes.

8. Expected Outcomes
--------------------
Deterministic under seed 42 (identical on rerun); ranges below are the
expected ballparks, and the console prints the exact values.

- Scenario 1 (codec): every hand-computed row matches bit-exactly - 1.0 ->
  0x38 (E4M3) / 0x3C (E5M2), 1.6 -> 1.625 / 1.5, the RNE tie 3.375 -> 3.5
  in E4M3, 448 -> 0x7E, 57344 -> 0x7B and saturates to 448 in E4M3. Raw
  casts: 500 -> NaN (0x7F) in E4M3 (no infinity encoding) while 460 still
  rounds to 448 (threshold 464); 70000 -> inf (0x7C) in E5M2 while 60000
  still rounds to 57344 (threshold 61440).
- Scenario 2 (errors, 200k log-uniform magnitudes in [2^-9, 2^8]): E4M3
  median relative error about 2.5%, E5M2 about 4.3% (roughly 2x); within
  the normal range p95 stays under the half-ulp bounds 6.25% / 12.5%
  (E4M3 about 4.7%, E5M2 about 9.4%); E4M3's overall p95 is about 13%
  because of its subnormal region below 2^-6.
- Scenario 3 (scaling): about 20% of the N(0, 350) activations exceed 448;
  the unscaled saturating cast loses about 98 RMSE while per-tensor scaling
  loses about 9 (roughly 11x better) and per-block about the same; the raw
  cast turns about 18% of values into NaN. amax = 0 raises ZeroDivisionError
  on the naive path and round-trips to exact zeros when guarded. A stale
  scale from history max 0.5 clips about half of a N(0,1) tensor; a stale
  scale from history max 1000 flushes a 0.001 tensor entirely (100%) to zero.
- Scenario 4 (delayed scaling): exactly one overflow step (the spike at
  step 40); recovery at step 41 (covered 10.0 = 1.25 x 8.0); the window
  forgets the spike at step 57 and coverage drops back to about 1.3.
- Scenario 5 (training, 300 steps): all three modes descend from an initial
  loss of about 0.93-0.95 to 0.028-0.030; FP8 final-loss parity vs FP32 is
  about 1.00 (per-tensor) and 1.08 (delayed), printed exactly.
- Exercises: the round-trip table shows E4M3 about 2x tighter inside the
  shared normal range, E5M2 winning in E4M3's subnormal region and above
  448 where E4M3 clips.
- All five figures are written under figures/ and are non-blank.

9. Exercises
------------
Exercise 1 - Round-trip table: extend Exercise1Solution's magnitude list
with values of your own (try 0.01, 6.02, 1e5) and compute, per format, the
round-trip value and relative error. Hint: quantize(v, fmt) at scale 1;
watch the E4M3 subnormal boundary at 2^-6 = 0.015625 and the clip at 448.

Exercise 2 - Delayed scaling vs spikes: change the window (8, 16, 32) and
growth factor (1.0, 1.25, 2.0) and count overflow steps for the same spike
series. Hint: DelayedScaler(window=..., growth_factor=...) with
make_amax_series(); growth 1.0 removes the headroom entirely.

Exercise 3 - FP8 vs FP32 training: run FP8Trainer for all three modes with
steps=200 and steps=400 and report final-loss parity. Hint: compare the
loss curves and gradient-norm curves; then raise lr to 0.1 and see which
mode degrades first.

10. Exercise Solutions
----------------------
Exercise1Solution, Exercise2Solution, and Exercise3Solution implement the
three exercises as runnable dataclasses (call .run()). Exercise2Solution is
also the Scenario 4 demo and saves figure 4; Exercise3Solution is Scenario
5 and saves figure 5. All three reuse the shared codec, DelayedScaler, and
FP8Trainer, so the exercise code cannot drift from the core logic.
"""

# ---------------------------------------------------------------------------
# AI Curriculum Generator, 2025 - card MATH-026 of a 37-card AI curriculum.
# Educational simulation of FP8 training: bit-exact E4M3/E5M2 codecs in numpy,
# per-tensor / per-block scaling, delayed scaling, and a mixed-precision
# training comparison against an FP32 baseline. CPU-only, deterministic.
# ---------------------------------------------------------------------------

from __future__ import annotations

import random
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless backend: set BEFORE importing pyplot
import matplotlib.pyplot as plt

SEED = 42
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FIG1 = "MATH026_fig1_format_grids.png"
FIG2 = "MATH026_fig2_quant_error.png"
FIG3 = "MATH026_fig3_scaling_clipping.png"
FIG4 = "MATH026_fig4_delayed_scaling.png"
FIG5 = "MATH026_fig5_training_comparison.png"


def _reseed() -> None:
    """Fixed seeds at import AND in every entry point (module contract)."""
    random.seed(SEED)
    np.random.seed(SEED)


_reseed()


def section(title: str) -> None:
    """Print a clear console section header."""
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# ---------------------------------------------------------------------------
# FP8 formats and the bit-exact codec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FP8Format:
    """Descriptor for an IEEE-754-style 8-bit floating-point format.

    E4M3 (1 sign / 4 exponent / 3 mantissa bits, bias 7) has NO infinity
    encoding: exponent 1111 with mantissa 111 is the only NaN code, so a
    raw overflow lands on NaN. E5M2 (1/5/2, bias 15) follows the classic
    layout with +/-inf codes (0x7C/0xFC) and NaN codes, like a tiny FP16.
    """

    name: str
    exp_bits: int
    mant_bits: int
    bias: int
    has_inf: bool

    def __post_init__(self) -> None:
        if self.exp_bits + self.mant_bits != 7:
            raise ValueError(
                f"{self.name}: exponent + mantissa bits must equal 7, got "
                f"{self.exp_bits} + {self.mant_bits}"
            )

    @property
    def max_mag_code(self) -> int:
        """Largest finite magnitude code (low 7 bits, sign stripped)."""
        if self.has_inf:
            return ((1 << self.exp_bits) - 2) << self.mant_bits | (1 << self.mant_bits) - 1
        return ((1 << self.exp_bits) - 1) << self.mant_bits | (1 << self.mant_bits) - 2

    @property
    def nan_code(self) -> int:
        """The positive NaN code (mantissa all ones at the top exponent)."""
        return 0x7F

    @property
    def inf_code(self) -> Optional[int]:
        """+inf code, or None for E4M3 (the format has no infinity)."""
        if not self.has_inf:
            return None
        return ((1 << self.exp_bits) - 1) << self.mant_bits

    @property
    def max_finite(self) -> float:
        """Largest finite magnitude: 448 for E4M3, 57344 for E5M2."""
        return float(decode_fp8_codes(np.array([self.max_mag_code]), self)[0])

    @property
    def min_normal(self) -> float:
        """Smallest normal magnitude (exponent field 1, mantissa 0)."""
        return 2.0 ** (1 - self.bias)

    @property
    def min_subnormal(self) -> float:
        """Smallest subnormal magnitude (exponent field 0, mantissa 1)."""
        return 2.0 ** (1 - self.bias - self.mant_bits)

    @property
    def top_spacing(self) -> float:
        """Ulp spacing of the top finite binade (sets the overflow bound)."""
        emax = (1 << self.exp_bits) - (2 if self.has_inf else 1) - self.bias
        return 2.0 ** emax / (1 << self.mant_bits)

    @property
    def overflow_threshold(self) -> float:
        """Midpoint above which a raw cast overflows: 464 / 61440."""
        return self.max_finite + 0.5 * self.top_spacing


E4M3 = FP8Format("E4M3", exp_bits=4, mant_bits=3, bias=7, has_inf=False)
E5M2 = FP8Format("E5M2", exp_bits=5, mant_bits=2, bias=15, has_inf=True)


def decode_fp8_codes(codes, fmt: FP8Format) -> np.ndarray:
    """Decode FP8 bit patterns into float64 values (vectorized).

    A subnormal (exponent field 0, mantissa > 0) has no implicit leading 1;
    its value is mantissa * 2^(1-bias-mant_bits), i.e. a multiple of the
    smallest subnormal.
    """
    c = np.asarray(codes, dtype=np.int64)
    sign = np.where((c & 0x80) != 0, -1.0, 1.0)
    mag = c & 0x7F
    e = mag >> fmt.mant_bits
    m = mag & ((1 << fmt.mant_bits) - 1)
    emax = (1 << fmt.exp_bits) - 1
    out = np.zeros(c.shape, dtype=np.float64)
    sub = e == 0
    out[sub] = m[sub] * fmt.min_subnormal
    if fmt.has_inf:
        inf_mask = (e == emax) & (m == 0) & ~sub
        nan_mask = (e == emax) & (m != 0) & ~sub
    else:
        # E4M3: exponent 1111 is finite except the all-ones mantissa (NaN).
        inf_mask = np.zeros(c.shape, dtype=bool)
        nan_mask = (e == emax) & (m == (1 << fmt.mant_bits) - 1)
    out[inf_mask] = np.inf
    out[nan_mask] = np.nan
    normal = ~sub & ~inf_mask & ~nan_mask
    out[normal] = (1.0 + m[normal] / (1 << fmt.mant_bits)) * 2.0 ** (e[normal] - fmt.bias)
    return sign * out


_TABLE_CACHE: dict = {}


def _mag_table(fmt: FP8Format) -> tuple[np.ndarray, np.ndarray]:
    """All finite magnitudes (including 0) and their codes, ascending.

    Cached per format; the shared search target of the encoder (DRY: one
    rounding routine serves both formats and every caller).
    """
    if fmt.name not in _TABLE_CACHE:
        codes = np.arange(0x80, dtype=np.int64)
        vals = decode_fp8_codes(codes, fmt)
        keep = np.isfinite(vals)
        _TABLE_CACHE[fmt.name] = (vals[keep], codes[keep])
    return _TABLE_CACHE[fmt.name]


def finite_magnitudes(fmt: FP8Format) -> np.ndarray:
    """Positive finite magnitudes of a format, ascending (for plotting)."""
    vals, _ = _mag_table(fmt)
    return vals[vals > 0.0]


def encode_fp8(x, fmt: FP8Format, saturate: bool = True):
    """Round-to-nearest-even cast onto the FP8 grid; returns uint8 codes.

    saturate=True clips magnitudes above the format maximum to +/-max_finite
    (what production casts do). saturate=False follows the raw IEEE overflow
    convention instead: E5M2 -> +/-inf, E4M3 -> NaN because that format has
    no infinity encoding. NaN inputs map to the NaN code in both formats.
    """
    arr = np.asarray(x)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.number):
        raise TypeError(f"encode_fp8 expects a numeric array, got {arr.dtype!r}")
    vals = np.atleast_1d(arr.astype(np.float64))
    sign = np.where(vals < 0.0, 0x80, 0)
    mag = np.abs(vals)
    tv, tc = _mag_table(fmt)
    idx = np.searchsorted(tv, mag)
    hi = np.clip(idx, 0, len(tv) - 1)
    lo = np.clip(idx - 1, 0, len(tv) - 1)
    d_lo = mag - tv[lo]
    d_hi = tv[hi] - mag
    # Nearest wins; exact binary ties go to the code with even mantissa LSB
    # (the mantissa occupies the low bits, so code parity == mantissa parity).
    take_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((tc[hi] & 1) == 0))
    codes = np.where(take_hi, tc[hi], tc[lo])
    over = mag > fmt.overflow_threshold
    raw_code = fmt.inf_code if fmt.has_inf else fmt.nan_code
    codes = np.where(over, fmt.max_mag_code if saturate else raw_code, codes)
    codes = np.where(np.isnan(vals), fmt.nan_code, codes)
    if fmt.has_inf:
        codes = np.where(np.isposinf(vals), fmt.inf_code, codes)
        codes = np.where(np.isneginf(vals), fmt.inf_code | 0x80, codes)
    else:
        codes = np.where(np.isinf(vals), fmt.nan_code, codes)
    codes = (codes | sign).astype(np.uint8)
    if np.isscalar(x) or arr.ndim == 0:
        return codes[0]
    return codes.reshape(arr.shape)


def quantize(x, fmt: FP8Format, scale: float = 1.0, saturate: bool = True) -> np.ndarray:
    """Scaled FP8 round-trip in value space: x -> grid -> x-space again."""
    if scale <= 0.0:
        raise ValueError(f"scale must be positive, got {scale}")
    codes = encode_fp8(np.asarray(x, dtype=np.float64) * scale, fmt, saturate)
    return decode_fp8_codes(codes, fmt) / scale


def fresh_scale(x, fmt: FP8Format) -> float:
    """Per-tensor scale from the CURRENT amax (the non-delayed policy).

    amax = 0 is the classic division hazard, so the guard falls back to an
    identity scale instead of producing inf (and then inf * 0 = NaN).
    """
    amax = float(np.max(np.abs(np.asarray(x, dtype=np.float64)))) if np.size(x) else 0.0
    return 1.0 if amax <= 0.0 else fmt.max_finite / amax


# ---------------------------------------------------------------------------
# Scenario 1: the codec against hand-computed examples
# ---------------------------------------------------------------------------

HAND_EXAMPLES: tuple = (
    # (value, E4M3 code, E4M3 round-trip, E5M2 code, E5M2 round-trip)
    (1.0, 0x38, 1.0, 0x3C, 1.0),
    (-2.0, 0xC0, -2.0, 0xC0, -2.0),
    (1.6, 0x3D, 1.625, 0x3E, 1.5),
    (3.375, 0x46, 3.5, 0x43, 3.5),          # RNE tie -> even mantissa 110
    (0.001953125, 0x01, 0.001953125, 0x18, 0.001953125),  # E4M3 min subnormal
    (448.0, 0x7E, 448.0, 0x5F, 448.0),
    (57344.0, 0x7E, 448.0, 0x7B, 57344.0),  # E4M3 saturates, E5M2 exact
)


class HandExampleValidator:
    """Happy path + edge case: the codec vs hand-computed bit patterns."""

    def run(self) -> None:
        """Print the comparison table; raise if any bit disagrees."""
        print("Round-trip table (saturating cast):")
        print(f"{'value':>12} | {'E4M3':>4} {'decoded':>12} | {'E5M2':>4} {'decoded':>12}")
        ok = True
        for value, c4, r4, c5, r5 in HAND_EXAMPLES:
            e4 = int(encode_fp8(np.array([value]), E4M3)[0])
            d4 = float(decode_fp8_codes(np.array([e4], dtype=np.uint8), E4M3)[0])
            e5 = int(encode_fp8(np.array([value]), E5M2)[0])
            d5 = float(decode_fp8_codes(np.array([e5], dtype=np.uint8), E5M2)[0])
            good = e4 == c4 and e5 == c5 and np.isclose(d4, r4) and np.isclose(d5, r5)
            ok = ok and good
            print(f"{value:12.6g} | 0x{e4:02X} {d4:12.6g} | 0x{e5:02X} {d5:12.6g}"
                  f"   {'PASS' if good else 'FAIL'}")
        print("\nRaw overflow conventions (saturate=False):")
        checks = (
            (500.0, E4M3, 0x7F, "E4M3 has NO infinity: 500 -> NaN code 0x7F"),
            (-500.0, E4M3, 0xFF, "negative overflow -> NaN with sign bit"),
            (70000.0, E5M2, 0x7C, "E5M2 overflow -> +inf code 0x7C"),
            (-70000.0, E5M2, 0xFC, "E5M2 negative overflow -> -inf"),
            (460.0, E4M3, 0x7E, "460 < threshold 464 -> still rounds to 448"),
            (60000.0, E5M2, 0x7B, "60000 < threshold 61440 -> rounds to 57344"),
        )
        for value, fmt, expect, why in checks:
            got = int(encode_fp8(value, fmt, saturate=False))
            good = got == expect
            ok = ok and good
            print(f"  {value:9.6g} in {fmt.name}: code 0x{got:02X} "
                  f"{'PASS' if good else 'FAIL'} - {why}")
        if not ok:
            raise AssertionError("codec disagrees with the hand-computed examples")
        print("All hand-computed examples match (bit-exact codec).")


# ---------------------------------------------------------------------------
# Scenario 2: quantization error distribution per format
# ---------------------------------------------------------------------------


@dataclass
class QuantizationErrorAnalyzer:
    """Relative-error statistics per format over log-uniform magnitudes."""

    n_samples: int = 200_000
    seed: int = SEED

    def sample(self) -> np.ndarray:
        """Signed values with magnitudes log-uniform on [2^-9, 2^8]."""
        rng = np.random.default_rng(self.seed)
        mags = 2.0 ** rng.uniform(-9.0, 8.0, self.n_samples)
        signs = np.where(rng.random(self.n_samples) < 0.5, -1.0, 1.0)
        return signs * mags

    def run(self) -> dict:
        """Print per-format stats and save figures 1 and 2."""
        _reseed()
        x = self.sample()
        stats = {}
        for fmt in (E4M3, E5M2):
            q = quantize(x, fmt)
            rel = np.abs(q - x) / np.abs(x)
            normal = np.abs(x) >= fmt.min_normal
            entry = {
                "rel": rel,
                "median": float(np.median(rel)),
                "p95": float(np.percentile(rel, 95)),
                "median_normal": float(np.median(rel[normal])),
                "p95_normal": float(np.percentile(rel[normal], 95)),
            }
            stats[fmt.name] = entry
            print(f"{fmt.name}: median rel err {100*entry['median']:5.2f}%  "
                  f"p95 {100*entry['p95']:5.2f}%   |  normal range only "
                  f"(|x| >= {fmt.min_normal:.5g}): median "
                  f"{100*entry['median_normal']:5.2f}%  "
                  f"p95 {100*entry['p95_normal']:5.2f}%")
        _figure_grids()
        _figure_errors(x, stats)
        return stats


# ---------------------------------------------------------------------------
# Scenario 3: why FP8 needs scaling (clipping, amax=0, per-block)
# ---------------------------------------------------------------------------


def make_outlier_activations(n: int = 4096, sigma: float = 350.0, seed: int = SEED):
    """Activation tensor whose amax (about 1300) is far beyond 448."""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, sigma, n)


@dataclass
class ScalingLab:
    """Per-tensor / per-block scaling plus the edge cases that motivate them.

    Happy path: scaled round-trips. Edge cases (clearly labelled methods):
    amax = 0 division hazard, a stale scale too small (overflow), and a
    stale scale too large (underflow to zero).
    """

    fmt: FP8Format = E4M3

    def per_tensor_scale(self, x) -> tuple[np.ndarray, float]:
        """One scale for the whole tensor: fp8_max / amax (guarded at 0)."""
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            raise ValueError("per_tensor_scale needs a non-empty tensor")
        scale = fresh_scale(x, self.fmt)
        return quantize(x, self.fmt, scale), scale

    def per_block_scale(self, x, block: int = 256) -> tuple[np.ndarray, np.ndarray]:
        """One scale per block of 256 elements: contains outlier damage."""
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            raise ValueError("per_block_scale needs a non-empty tensor")
        if block < 1:
            raise ValueError(f"block must be >= 1, got {block}")
        flat = x.ravel()
        starts = np.arange(int(np.ceil(flat.size / block))) * block
        amax = np.maximum.reduceat(np.abs(flat), starts)
        scales = np.where(amax > 0, self.fmt.max_finite / np.maximum(amax, 1e-300), 1.0)
        rep = np.repeat(scales, block)[: flat.size]
        out = decode_fp8_codes(encode_fp8(flat * rep, self.fmt), self.fmt) / rep
        return out.reshape(x.shape), scales

    def run(self) -> None:
        """Run the clipping demo plus the three labelled edge cases."""
        _reseed()
        self.demo_clipping()
        self.demo_amax_zero_hazard()
        self.demo_stale_scale_too_small()
        self.demo_stale_scale_too_large()

    def demo_clipping(self) -> None:
        """Why unscaled FP8 loses data: values beyond 448 clip (or NaN raw)."""
        x = make_outlier_activations()
        amax = float(np.max(np.abs(x)))
        direct = quantize(x, self.fmt, 1.0)
        raw = quantize(x, self.fmt, 1.0, saturate=False)
        tensor, scale = self.per_tensor_scale(x)
        block, scales = self.per_block_scale(x, block=256)
        rmse = {
            "direct": float(np.sqrt(np.mean((direct - x) ** 2))),
            "tensor": float(np.sqrt(np.mean((tensor - x) ** 2))),
            "block": float(np.sqrt(np.mean((block - x) ** 2))),
        }
        frac_clip = float(np.mean(np.abs(x) > self.fmt.max_finite))
        n_nan = int(np.sum(np.isnan(raw)))
        print(f"tensor: n={x.size}, amax={amax:.1f} (E4M3 max is 448)")
        print(f"direct saturating cast: {100*frac_clip:.1f}% of values clipped;"
              f" RMSE {rmse['direct']:.1f}")
        print(f"raw cast (saturate=False): {n_nan} NaNs "
              f"({100*n_nan/x.size:.1f}% - E4M3 has no inf, hence NaN)")
        print(f"per-tensor scale {scale:.3f}: RMSE {rmse['tensor']:.2f} "
              f"({rmse['direct']/rmse['tensor']:.0f}x better)")
        print(f"per-block scale ({scales.size} blocks of 256): "
              f"RMSE {rmse['block']:.2f}")
        _figure_clipping(x, rmse, amax)

    def demo_amax_zero_hazard(self) -> None:
        """Edge case: amax = 0 turns fp8_max / amax into a division by zero."""
        x = np.zeros(8)
        try:
            _ = self.fmt.max_finite / float(np.max(np.abs(x)))
        except ZeroDivisionError:
            print("amax = 0 tensor: naive scale fp8_max/amax -> ZeroDivisionError"
                  " (hazard caught)")
        scale = fresh_scale(x, self.fmt)
        out = quantize(x, self.fmt, scale)
        print(f"guarded path: scale={scale:.1f} -> round-trip max |err| "
              f"{float(np.max(np.abs(out - x))):.3g} (zeros stay zeros)")

    def demo_stale_scale_too_small(self) -> None:
        """Edge case: a delayed scale built from a calm history overflows."""
        scaler = DelayedScaler(self.fmt, window=16, growth_factor=1.25)
        for _ in range(16):
            scaler.record(np.full(4, 0.5))     # history says amax ~ 0.5
        x = np.random.default_rng(SEED).normal(0.0, 1.0, 512)
        out = scaler.quantize(x)              # stale scale -> too small now
        covered = scaler.covered_max
        clipped = float(np.mean(np.abs(x) > covered))
        rmse = float(np.sqrt(np.mean((out - x) ** 2)))
        print(f"history max 0.5 -> covered {covered:.3f}, but amax is "
              f"{float(np.max(np.abs(x))):.3f}: {100*clipped:.1f}% of values "
              f"clipped, RMSE {rmse:.3f}")

    def demo_stale_scale_too_large(self) -> None:
        """Edge case: a stale huge scale flushes small values to zero."""
        scaler = DelayedScaler(self.fmt, window=16, growth_factor=1.25)
        for _ in range(16):
            scaler.record(np.full(4, 1000.0))  # history says amax ~ 1000
        x = np.full(512, 0.001)
        out = scaler.quantize(x)
        zeros = float(np.mean(out == 0.0))
        print(f"history max 1000 -> covered {scaler.covered_max:.0f}, scale "
              f"{scaler.current_scale:.3f}; values 0.001 land below the "
              f"smallest subnormal ({self.fmt.min_subnormal:.5g}): "
              f"{100*zeros:.0f}% flushed to zero")


# ---------------------------------------------------------------------------
# Delayed scaling
# ---------------------------------------------------------------------------


@dataclass
class DelayedScaler:
    """Transformer-Engine-style delayed-scaling factor manager.

    Keeps a windowed history of recent amax values. The scale used at step
    t comes from the max amax of steps < t (stale by one step - that is the
    'delayed' part, and it removes the amax reduction from the hot path),
    multiplied by a growth factor > 1 that reserves headroom. Because the
    factor is stale, a sudden spike can overflow for exactly one step; the
    history then adapts, and decays again once the window slides past.
    """

    fmt: FP8Format
    window: int = 16
    growth_factor: float = 1.25
    history: deque = field(default_factory=deque)
    overflow_events: int = 0

    def __post_init__(self) -> None:
        if int(self.window) < 1:
            raise ValueError(f"window must be >= 1, got {self.window}")
        if self.growth_factor <= 1.0:
            raise ValueError("growth_factor must exceed 1.0 to leave headroom")

    @property
    def current_scale(self) -> float:
        """fp8_max / (growth x history max); identity while history is empty."""
        if not self.history:
            return 1.0
        hmax = max(self.history)
        return 1.0 if hmax <= 0.0 else self.fmt.max_finite / (self.growth_factor * hmax)

    @property
    def covered_max(self) -> float:
        """Largest magnitude representable under the current scale."""
        return self.fmt.max_finite / self.current_scale

    def quantize(self, x) -> np.ndarray:
        """Cast with the CURRENT (stale) scale; history is untouched."""
        return quantize(x, self.fmt, self.current_scale)

    def record(self, x) -> float:
        """Append this tensor's amax to the history (evict beyond window)."""
        amax = float(np.max(np.abs(np.asarray(x, dtype=np.float64))))
        self.history.append(amax)
        while len(self.history) > self.window:
            self.history.popleft()
        return amax

    def step(self, x) -> tuple[np.ndarray, float]:
        """One delayed step: quantize with the stale scale, then record.

        Flags an overflow when the tensor's amax exceeded what the stale
        scale could cover (a spike outside the history window).
        """
        covered = self.covered_max
        out = self.quantize(x)
        amax = self.record(x)
        if amax > covered:
            self.overflow_events += 1
        return out, self.current_scale


def make_amax_series(n_steps: int = 64, spike_at: int = 40, spike: float = 8.0,
                     seed: int = SEED) -> np.ndarray:
    """Per-step amax series: calm ~1.0 with one sudden spike (edge case:
    a spike that no history window can anticipate)."""
    rng = np.random.default_rng(seed)
    series = 1.0 + 0.05 * rng.standard_normal(n_steps)
    series[spike_at] = spike
    return np.clip(series, 0.2, None)


# ---------------------------------------------------------------------------
# Scenario 5: simulated mixed-FP8 training vs an FP32 baseline
# ---------------------------------------------------------------------------


def make_tiny_dataset(n: int = 256, d: int = 8, h: int = 16, noise: float = 0.05,
                      seed: int = SEED):
    """Synthetic regression set from a tanh-MLP teacher (seed 42).

    Schema: X (n, d) float64 standard normal; y (n, 1) float64 teacher
    output plus Gaussian noise sigma 0.05. Generated by this module, CC0.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    W1 = rng.uniform(-0.7, 0.7, (d, h))
    b1 = rng.uniform(-0.5, 0.5, h)
    W2 = rng.uniform(-0.7, 0.7, (h, 1))
    b2 = rng.uniform(-0.5, 0.5, 1)
    y = np.tanh(X @ W1 + b1) @ W2 + b2 + noise * rng.standard_normal((n, 1))
    return X, y, {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def fp8_matmul(A, B, fmt_a: FP8Format, fmt_b: FP8Format,
               scaler_a: Optional[DelayedScaler] = None,
               scaler_b: Optional[DelayedScaler] = None) -> np.ndarray:
    """Emulated FP8 GEMM: per-tensor scale -> FP8 grid -> fp32 accumulate.

    Real FP8 tensor cores also accumulate in higher precision, and a product
    of two 8-bit grid values is exact in float32, so only the operand casts
    approximate the hardware - and each cast is exact by construction.
    Scalars: result = (A_q / s_a) @ (B_q / s_b) with one scale per tensor.
    """
    sa = scaler_a.current_scale if scaler_a is not None else fresh_scale(A, fmt_a)
    sb = scaler_b.current_scale if scaler_b is not None else fresh_scale(B, fmt_b)
    qa = decode_fp8_codes(encode_fp8(np.asarray(A, dtype=np.float64) * sa, fmt_a), fmt_a) / sa
    qb = decode_fp8_codes(encode_fp8(np.asarray(B, dtype=np.float64) * sb, fmt_b), fmt_b) / sb
    return qa.astype(np.float32) @ qb.astype(np.float32)


@dataclass
class FP8Trainer:
    """Mixed-precision training simulator on a tiny tanh MLP (MSE, SGD).

    The FP8 modes follow the production data flow: FP32 master weights,
    casting ONLY the matmul operands (E4M3 forward, E5M2 gradients) with
    per-tensor scaling - fresh amax for 'fp8-tensor', a delayed history
    window for 'fp8-delayed' - fp32 accumulation, dequantized gradients,
    and an FP32 master-weight update. Biases, tanh, and the loss stay in
    higher precision (reductions are the classic low-precision failure
    point, per the card's best practices).
    """

    mode: str = "fp8-tensor"
    steps: int = 300
    lr: float = 0.06
    batch: int = 32
    window: int = 16
    growth: float = 1.25
    seed: int = SEED
    VALID_MODES: tuple = ("fp32", "fp8-tensor", "fp8-delayed")

    def __post_init__(self) -> None:
        if self.mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got {self.mode!r}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")

    @staticmethod
    def init_params(seed: int = SEED, d: int = 8, h: int = 16) -> dict:
        """Student initialization (identical across modes for a fair race)."""
        rng = np.random.default_rng(seed)
        return {
            "W1": rng.uniform(-0.5, 0.5, (d, h)).astype(np.float32),
            "b1": np.zeros(h, dtype=np.float32),
            "W2": rng.uniform(-0.5, 0.5, (h, 1)).astype(np.float32),
            "b2": np.zeros(1, dtype=np.float32),
        }

    def train(self) -> dict:
        """Run the training loop; return losses, grad norms, final params."""
        _reseed()
        X, y, _ = make_tiny_dataset()
        if self.mode == "fp32":
            X, y = X.astype(np.float32), y.astype(np.float32)
        params = {k: v.copy() for k, v in self.init_params().items()}
        scalers = None
        if self.mode == "fp8-delayed":
            scalers = {"X": DelayedScaler(E4M3, self.window, self.growth),
                       "a": DelayedScaler(E4M3, self.window, self.growth),
                       "g": DelayedScaler(E5M2, self.window, self.growth),
                       "gh": DelayedScaler(E5M2, self.window, self.growth)}
        rng = np.random.default_rng(self.seed + 1)
        n = X.shape[0]
        losses, gnorms = [], []
        for _ in range(self.steps):
            idx = rng.choice(n, size=self.batch, replace=False)
            Xb, yb = X[idx], y[idx]
            out, a = self._forward(params, Xb, scalers)
            resid = out - yb
            losses.append(float(np.mean(resid ** 2)))
            g_out = (2.0 / self.batch) * resid
            grads, gh = self._backward(params, Xb, a, g_out, scalers)
            gnorms.append(float(np.sqrt(sum(
                float(np.sum(v.astype(np.float64) ** 2)) for v in grads.values()))))
            for k in params:  # FP32 master-weight update (SGD)
                params[k] = (params[k] - self.lr * grads[k]).astype(np.float32)
            if scalers is not None:  # history catches up AFTER the whole step
                for key, tensor in (("X", Xb), ("a", a), ("g", g_out), ("gh", gh)):
                    scalers[key].record(tensor)
        return {"losses": np.asarray(losses), "grad_norms": np.asarray(gnorms),
                "final_loss": losses[-1], "params": params, "mode": self.mode}

    def _forward(self, params, Xb, scalers):
        W1, b1, W2, b2 = (params[k] for k in ("W1", "b1", "W2", "b2"))
        if self.mode == "fp32":
            a = np.tanh(Xb @ W1 + b1)
            return a @ W2 + b2, a
        s = scalers or {}
        h_pre = fp8_matmul(Xb, W1, E4M3, E4M3, scaler_a=s.get("X")) + b1
        a = np.tanh(h_pre)  # nonlinearity in higher precision
        out = fp8_matmul(a, W2, E4M3, E4M3, scaler_a=s.get("a")) + b2
        return out, a

    def _backward(self, params, Xb, a, g_out, scalers):
        W2 = params["W2"]
        if self.mode == "fp32":
            dW2 = a.T @ g_out
            gh = (g_out @ W2.T) * (1.0 - a ** 2)
            dW1 = Xb.T @ gh
        else:
            s = scalers or {}
            dW2 = fp8_matmul(a.T, g_out, E4M3, E5M2,
                             scaler_a=s.get("a"), scaler_b=s.get("g"))
            ga = fp8_matmul(g_out, W2.T, E5M2, E4M3, scaler_a=s.get("g"))
            gh = ga * (1.0 - a ** 2)  # elementwise chain rule, higher precision
            dW1 = fp8_matmul(Xb.T, gh, E4M3, E5M2,
                             scaler_a=s.get("X"), scaler_b=s.get("gh"))
        return ({"W1": dW1, "b1": gh.sum(axis=0), "W2": dW2,
                 "b2": g_out.sum(axis=0)}, gh)


# ---------------------------------------------------------------------------
# Exercise solutions (runnable dataclasses; 2 and 3 double as scenarios)
# ---------------------------------------------------------------------------


@dataclass
class Exercise1Solution:
    """Solution to Exercise 1: encode/decode round-trip table per format."""

    magnitudes: tuple = (0.0021, 0.0158, 0.121, 0.437, 1.57, 3.375, 19.7,
                         63.4, 251.0, 449.7, 1000.0, 57344.0)

    def run(self) -> None:
        """Print round-trip value and relative error for both formats."""
        _reseed()
        print(f"{'value':>10} | {'E4M3':>6} {'round-trip':>12} {'err%':>7} |"
              f" {'E5M2':>6} {'round-trip':>12} {'err%':>7}")
        for v in self.magnitudes:
            row = []
            for fmt in (E4M3, E5M2):
                code = int(encode_fp8(np.array([v]), fmt)[0])
                q = float(decode_fp8_codes(np.array([code], dtype=np.uint8), fmt)[0])
                row.append((code, q, 100.0 * abs(q - v) / v))
            (c4, q4, e4), (c5, q5, e5) = row
            print(f"{v:10.6g} | 0x{c4:02X} {q4:12.6g} {e4:7.2f} |"
                  f" 0x{c5:02X} {q5:12.6g} {e5:7.2f}")
        print("Reading: E4M3 is about 2x tighter inside the shared normal range,")
        print("but collapses below 2^-6 (its subnormals) and clips above 448;")
        print("E5M2 keeps coarse-but-sane error across the whole span to 57344.")


@dataclass
class Exercise2Solution:
    """Solution to Exercise 2: delayed scaling with a history deque + spike."""

    window: int = 16
    growth: float = 1.25
    spike_at: int = 40

    def run(self) -> None:
        """Feed the spike series and report overflow, recovery, and decay."""
        _reseed()
        series = make_amax_series(spike_at=self.spike_at)
        scaler = DelayedScaler(E4M3, window=self.window, growth_factor=self.growth)
        unit = np.array([1.0, 0.37, -0.11, 0.03])  # fixed shape, amax = series[t]
        covered, scales, overs = [], [], []
        for amax_t in series:
            x = amax_t * unit
            covered_t = scaler.covered_max    # from history of PREVIOUS steps
            out = scaler.quantize(x)          # stale-scale cast (the 'delayed')
            overs.append(bool(amax_t > covered_t))
            covered.append(covered_t)
            scales.append(scaler.current_scale)
            scaler.record(x)                  # history catches up AFTER the cast
        covered, overs = np.array(covered), np.array(overs)
        over_steps = np.flatnonzero(overs)
        print(f"window={self.window}, growth={self.growth}: covered_max is always "
              f"{self.growth}x the windowed history max (headroom)")
        print(f"overflow steps: {[int(s) for s in over_steps]} - the spike at step "
              f"{self.spike_at} exceeded the stale covered range")
        t = self.spike_at
        print(f"  step {t}: amax {series[t]:.2f} vs covered {covered[t]:.2f} -> "
              f"largest value clipped to {np.max(unit) * covered[t]:.2f}")
        print(f"  step {t+1}: history now includes the spike -> covered "
              f"{covered[t+1]:.2f} (recovered)")
        decay = next(s for s in range(t + 1, len(series)) if covered[s] < 2.0)
        print(f"  step {decay}: the window forgot the spike -> covered back to "
              f"{covered[decay]:.2f}")
        print("step |   amax | covered |    scale")
        for s in (38, 39, 40, 41, 42, 55, 56, 57):
            print(f"{s:4d} | {series[s]:6.2f} | {covered[s]:7.2f} | {scales[s]:8.2f}")
        _figure_delayed(np.arange(len(series)), series, covered,
                        np.array(scales), over_steps)


@dataclass
class Exercise3Solution:
    """Solution to Exercise 3: the simulated FP8 vs FP32 training race."""

    steps: int = 300

    def run(self) -> None:
        """Train all three modes on identical data/init; report parity."""
        _reseed()
        results = {}
        for mode in ("fp32", "fp8-tensor", "fp8-delayed"):
            res = FP8Trainer(mode=mode, steps=self.steps).train()
            results[mode] = res
            print(f"{mode:12s}: start loss {res['losses'][0]:.4f} -> final "
                  f"{res['final_loss']:.5f}   mean grad norm "
                  f"{float(np.mean(res['grad_norms'])):.4f}")
        base = results["fp32"]["final_loss"]
        for mode in ("fp8-tensor", "fp8-delayed"):
            ratio = results[mode]["final_loss"] / base
            print(f"parity {mode} vs fp32: {ratio:.3f} (1.0 = identical final loss)")
        _figure_training(results)


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------


def eli5_walkthrough() -> None:
    """Narrate the formats, scaling, and delayed scaling with toy numbers."""
    section("ELI5 CODE WALKTHROUGH - FP8 for a five-year-old")
    print("Two rulers. E4M3: short with fine marks. E5M2: long with coarse marks.")
    for v in (1.6, 3.375):
        q4 = float(quantize(np.array([v]), E4M3)[0])
        q5 = float(quantize(np.array([v]), E5M2)[0])
        print(f"  measure {v}: E4M3 says {q4:.4f}, E5M2 says {q5:.4f}")
    print("Now a giraffe: 1000 does not fit on the short ruler (max 448).")
    direct = float(quantize(np.array([1000.0]), E4M3)[0])
    print(f"  unscaled: the ruler reads {direct:.1f} - the giraffe was squashed!")
    scale = E4M3.max_finite / 1000.0
    back = float(quantize(np.array([1000.0 * scale]), E4M3)[0]) / scale
    print(f"  scaled by {scale:.3f} first, measured, stretched back: {back:.1f}"
          " - much better!")
    print("Delayed scaling: use YESTERDAY's shrink factor because measuring the")
    print("animal first is too slow. Yesterday the giraffe was 1000 tall; today")
    print("it is 0.001 tall:")
    scaler = DelayedScaler(E4M3, window=16, growth_factor=1.25)
    for _ in range(16):
        scaler.record(np.full(4, 1000.0))
    out = scaler.quantize(np.array([0.001]))
    print(f"  stale scale {scaler.current_scale:.3f} makes 0.001 read as "
          f"{float(out[0]):.6g} - it vanished (underflow)!")
    print("Moral: scaling fixes range, delayed scaling fixes speed, and both")
    print("together need a growth-factor cushion plus a history window - or a")
    print("sudden spike bites for exactly one step.")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _save(fig, name: str) -> Path:
    """Save at dpi=120, close, and print the path (module contract)."""
    path = FIG_DIR / name
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] {path}")
    return path


def _figure_grids() -> None:
    """Figure 1: full dynamic-range rug plus a zoomed grid comparison."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    for y, fmt in ((1, E4M3), (0, E5M2)):
        v = finite_magnitudes(fmt)
        ax1.vlines(np.log10(v), y - 0.3, y + 0.3)
        vz = v[(v >= 0.5) & (v <= 2.0)]
        ax2.vlines(vz, y - 0.3, y + 0.3, label=f"{fmt.name}: {len(vz)} values in [0.5, 2]")
    ax1.set_yticks([0, 1], ["E5M2", "E4M3"])
    ax1.set_xlim(-5.4, 5.0)
    ax1.set_xlabel("log10 of representable positive value")
    ax1.set_title("(a) Full dynamic range: E5M2 reaches further, E4M3 is denser")
    ax2.set_yticks([0, 1], ["E5M2", "E4M3"])
    ax2.set_xlim(0.48, 2.02)
    ax2.set_xticks(np.arange(0.5, 2.01, 0.25))
    ax2.set_xlabel("value")
    ax2.set_title("(b) Zoom on [0.5, 2]: E4M3 spacing is half as wide")
    ax2.legend(loc="upper right")
    _save(fig, FIG1)


def _figure_errors(x: np.ndarray, stats: dict) -> None:
    """Figure 2: relative-error histograms and error-vs-magnitude curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    bins = np.linspace(0, 50, 51)
    binades = np.arange(-9, 8)  # floor(log2) of samples spans -9..7
    for fmt, color in ((E4M3, "tab:blue"), (E5M2, "tab:orange")):
        rel = stats[fmt.name]["rel"] * 100.0
        ax1.hist(rel, bins=bins, density=True, histtype="step", color=color,
                 label=fmt.name)
        lz = np.floor(np.log2(np.abs(x)))
        med = [float(np.median(rel[lz == b])) for b in binades]
        ax2.plot(2.0 ** binades, med, "o-", color=color, label=fmt.name)
    ax1.axvline(6.25, ls="--", lw=1, color="tab:blue")   # E4M3 half-ulp bound
    ax1.axvline(12.5, ls="--", lw=1, color="tab:orange")  # E5M2 half-ulp bound
    ax1.set_yscale("log")
    ax1.set_xlabel("relative quantization error (%)")
    ax1.set_ylabel("density")
    ax1.set_title("(a) Error distribution (dashed: half-ulp bounds 6.25%/12.5%)")
    ax1.legend(loc="upper right")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.axvline(E4M3.min_normal, ls=":", color="gray")
    ax2.set_xlabel("magnitude (log scale); dotted line: E4M3 min normal 2^-6")
    ax2.set_ylabel("median relative error (%)")
    ax2.set_title("(b) Median error vs magnitude (E4M3 subnormal region at left)")
    ax2.legend(loc="upper right")
    _save(fig, FIG2)


def _figure_clipping(x: np.ndarray, rmse: dict, amax: float) -> None:
    """Figure 3: outlier activations vs the unscaled range + RMSE bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    ax1.hist(x, bins=60)
    ax1.axvline(E4M3.max_finite, color="red", ls="--",
                label="E4M3 max = 448 (unscaled ceiling)")
    ax1.axvline(amax, color="green", ls=":",
                label=f"amax = {amax:.0f} (scale maps this onto 448)")
    ax1.set_xlabel("activation value")
    ax1.set_ylabel("count")
    ax1.set_title("(a) Outlier-heavy activations vs the E4M3 range")
    ax1.legend(loc="upper left")
    names = ["no scaling\n(saturating cast)", "per-tensor\nscaling",
             "per-block\nscaling"]
    vals = [rmse["direct"], rmse["tensor"], rmse["block"]]
    ax2.bar(names, vals, color=["tab:red", "tab:blue", "tab:green"])
    ax2.set_yscale("log")
    ax2.set_ylabel("RMSE after round-trip")
    ax2.set_title("(b) Scaling restores most of the lost accuracy")
    for i, v in enumerate(vals):
        ax2.text(i, v * 1.2, f"{v:.1f}", ha="center")
    _save(fig, FIG3)


def _figure_delayed(steps: np.ndarray, series: np.ndarray, covered: np.ndarray,
                    scales: np.ndarray, over_idx: np.ndarray) -> None:
    """Figure 4: amax vs stale covered range, and the scale factor."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True,
                                   constrained_layout=True)
    ax1.plot(steps, series, "o-", ms=3, label="tensor amax at step t")
    ax1.plot(steps, covered, label="covered by stale scale (1.25 x window max)")
    if len(over_idx):
        ax1.plot(over_idx, series[over_idx], "rx", ms=12, mew=2,
                 label="overflow (clipped for one step)")
    ax1.set_ylabel("magnitude")
    ax1.set_title("(a) Delayed scaling vs a sudden spike at step 40")
    ax1.legend(loc="upper left")
    ax2.plot(steps, scales, "s-", ms=3, color="tab:green",
             label="scale = 448 / covered")
    ax2.set_xlabel("training step")
    ax2.set_ylabel("scale factor")
    ax2.set_title("(b) The scale adapts one step late, then decays when the"
                  " window forgets")
    ax2.legend(loc="upper right")
    _save(fig, FIG4)


def _figure_training(results: dict) -> None:
    """Figure 5: loss curves and gradient-norm curves for the three modes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for mode, res in results.items():
        steps = np.arange(len(res["losses"]))
        ax1.plot(steps, res["losses"], label=f"{mode} (final {res['final_loss']:.4f})")
        ax2.plot(steps, res["grad_norms"], label=mode)
    ax1.set_yscale("log")
    ax1.set_xlabel("step")
    ax1.set_ylabel("minibatch MSE loss")
    ax1.set_title("(a) Loss curves: FP8 modes vs FP32 baseline")
    ax1.legend(loc="upper right")
    ax2.set_yscale("log")
    ax2.set_xlabel("step")
    ax2.set_ylabel("gradient L2 norm")
    ax2.set_title("(b) Gradient-norm stability")
    ax2.legend(loc="upper right")
    _save(fig, FIG5)


# ---------------------------------------------------------------------------
# Optional torch probe (guarded; never required)
# ---------------------------------------------------------------------------


def probe_torch_fp8() -> str:
    """Optional, guarded torch check: can this CPU actually do FP8 math?

    torch is NEVER required by this module. If the import fails we report
    "SKIPPED (torch unavailable)" and the numpy emulation stands alone.
    """
    try:
        import torch
    except Exception:
        return "SKIPPED (torch unavailable)"
    try:
        if not hasattr(torch, "float8_e4m3fn"):
            return f"torch {torch.__version__} present, no float8_e4m3fn dtype"
        t = torch.tensor([1.0, 2.0]).to(torch.float8_e4m3fn)
        try:
            _ = t * 2  # arithmetic IN fp8: not implemented on CPU tensors
            return (f"torch {torch.__version__}: fp8 arithmetic works on CPU "
                    "(unexpected) - emulation still authoritative")
        except Exception as exc:
            return (f"torch {torch.__version__}: float8_e4m3fn dtype exists but "
                    f"CPU fp8 arithmetic is unavailable ({type(exc).__name__}); "
                    "numpy emulation is authoritative")
    except Exception as exc:
        return f"torch probe failed ({type(exc).__name__}) - SKIPPED"


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> None:
    """Run all scenarios, the ELI5 walkthrough, and the exercise solutions."""
    _reseed()
    section("SCENARIO 0 - Environment (CPU-only sandbox, emulated FP8)")
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}, "
          f"matplotlib {matplotlib.__version__}")
    print("no CUDA, no native FP8 hardware: all FP8 arithmetic is emulated "
          "bit-exactly in numpy")
    print(f"torch probe: {probe_torch_fp8()}")

    section("SCENARIO 1 - Bit-level codec vs hand-computed examples")
    HandExampleValidator().run()

    section("SCENARIO 2 - Quantization error distribution per format")
    QuantizationErrorAnalyzer().run()

    section("SCENARIO 3 - Why FP8 needs scaling (clipping, amax=0, blocks)")
    ScalingLab().run()

    section("SCENARIO 4 - Delayed scaling: window, growth factor, spike")
    Exercise2Solution().run()

    section("SCENARIO 5 - Simulated mixed-FP8 training vs FP32 baseline")
    Exercise3Solution().run()

    section("EXERCISE 1 - Round-trip error table (E4M3 vs E5M2)")
    Exercise1Solution().run()

    eli5_walkthrough()
    print(f"\nDone. Figures saved under {FIG_DIR}")


if __name__ == "__main__":
    main()
