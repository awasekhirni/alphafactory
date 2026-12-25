#!/usr/bin/env python3
"""MATH-012 - Numerical Stability: Floating Point, Underflow, Overflow, and Log-Sum-Exp
=====================================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

Learning module for card MATH-012 of a 37-card AI curriculum (level: foundational;
category: prerequisites). Audience: students, beginning practitioners, software
engineers. Prerequisite cards: MATH-002 (Linear Algebra), MATH-008 (Probability).

Run:  python3 MATH-012_numerical_stability_logsumexp.py
      Exits 0 in well under a minute on a CPU-only machine and saves 3 figures
      under ./figures/ next to this file.

-------------------------------------------------------------------------------------
1. Concept Summary (ELI5)
-------------------------------------------------------------------------------------
Computers cannot store most real numbers exactly; they keep a short mantissa (the
digits) and an exponent (how big the number is), like writing 6.02 x 10^23 instead
of writing out all the digits. Because the digits run out, numbers that are too
tiny snap to 0 (underflow) and numbers that are too huge become "infinity"
(overflow). This matters in AI because softmax and cross-entropy first turn
logits (raw model scores) into exponentials, and exp(1000) is far beyond the
largest float64 number, about 1.8 x 10^308. The fix is a magic move called
log-sum-exp: before exponentiating, subtract the biggest logit m so every
exponential lands between 0 and 1, sum those safe numbers, take the log, and add
m back at the end. The answer is mathematically unchanged, but nothing ever
explodes.

-------------------------------------------------------------------------------------
2. Use Cases
-------------------------------------------------------------------------------------
Seven use cases, each tied to the card's use_cases, methods, principles,
limitations, and workflow. Each is ~200-250 words.

2.1 Stable cross-entropy loss in language-model training
---------------------------------------------------------
Cross-entropy is the loss at the heart of language-model training, and it is the
single most common place where naive exponentiation destroys a run. The loss
needs log p(target), where p is the softmax over vocabulary logits; models
routinely emit logits with magnitudes in the hundreds, especially early in
training or under mixed precision. A naive pipeline computes exp(logit) for every
vocabulary entry, normalizes, and takes a log. For a logit of 1000, exp(1000) is
about 10^434, far beyond the largest float64 (about 1.8 x 10^308), so the
exponential overflows to inf; the normalization then evaluates inf/inf, which is
NaN, and one NaN poisons the loss and every gradient step that follows. The
stable route computes log-softmax directly as logits - logsumexp(logits): the
trick subtracts the max m first so every exponential lands in [0, 1], then adds m
back after the logarithm. Cross-entropy for the target class collapses to
logsumexp(logits) - logit_target, which never exponentiates a raw logit. This
module implements that identity in StablePrimitives.cross_entropy, and
Exercise2Solution checks it against an independent float64 reference: agreement
to roughly 1e-12 on moderate logits, and finite, correct values on extreme
logits where the naive path returns inf or NaN. In production training loops,
reach for framework primitives such as torch.nn.functional.cross_entropy,
which apply exactly this trick internally.

2.2 Softmax sampling in text generation
----------------------------------------
Text generation turns raw logits into a probability distribution and samples
the next token from it, so softmax sits on the hot path of every decoding loop.
With temperature scaling the logits are divided by a temperature before softmax,
and with top-p (nucleus) sampling the log-probabilities are compared against a
threshold; both operations are safe only when the exponentials underneath are
computed stably. Large language models frequently produce very peaked logits:
after several tokens of a confident continuation, one logit can sit hundreds of
units above the rest. Naively exponentiating such a vector overflows to inf (or
underflows every non-maximum entry to zero), and inf/inf yields NaN, which
crashes sampling with an opaque error. The stable softmax exp(log_softmax(x))
keeps every exponential in [0, 1] before the final normalization, so it returns
a valid distribution for any logit scale. Keeping log-probabilities around
instead of probabilities also matters: tiny probabilities such as 1e-320
underflow to zero when you multiply them, but their logarithms (-737 or so) are
perfectly ordinary float64 numbers. Exercise3Solution demonstrates the closely
related shift-invariance property: adding or subtracting any constant c from
all logits leaves the sampled distribution bit-for-bit unchanged, which is why
the max-subtraction inside log-sum-exp is mathematically free.

2.3 Diagnosing NaN losses caused by overflow
--------------------------------------------
When a training run suddenly reports NaN loss, overflow inside an unstabilized
exponential is one of the first suspects, and this module teaches the diagnostic
workflow. The failure chain is short: exp of a large logit becomes inf, a
normalization divides inf by inf (or zero by zero), and NaN propagates silently
through the loss, the gradients, and finally every weight in the model. The
card's failure signals are exactly these: NaN in the loss, softmax returning
inf, or softmax returning all zeros. To localize the problem, wrap suspicious
operations with np.errstate(over='raise'), or scan tensors with np.isinf and
np.isnan to find the first offending value; reproducing the failure with a
two-element logit vector such as [1000, 1001] usually isolates it in minutes.
EdgeCaseZoo recreates each failure mode in isolation so you can watch the
explosion happen on toy data instead of a 70-billion-parameter model. Good
defenses catch the problem at the boundary: the validate_logits helper in this
module rejects NaN, +inf, and all-(-inf) inputs with a ValueError that names the
offending index, converting a silent corruption into an immediate, readable
error. A unit test with extreme logits (the card's recommended control) keeps
the bug from returning once fixed. The same checks generalize to rewards,
advantages, and attention scores wherever exponentials appear.

2.4 Log-space arithmetic for sequence models and marginalization
-----------------------------------------------------------------
Many probabilistic computations multiply thousands of small numbers together,
and repeated multiplication underflows long before the math says zero. A hidden
Markov model scoring a 10,000-step sequence multiplies one transition
probability per step; even a healthy 0.9^10000 is about 10^-458, far below the
smallest float64, so the score silently becomes 0.0 and all downstream
comparisons are meaningless. The standard cure is to work with logarithms,
where products become safe additions. But algorithms also need to sum
alternatives: the marginal likelihood of a mixture, the score of a beam-search
candidate, or a forward-pass message that marginalizes over hidden states all
require log(e^a + e^b + ...). Computing that naively exponentiates first and
re-introduces the overflow you were avoiding; log-sum-exp evaluates it as
max + log(sum(exp(x - max))) so every exponential stays in [0, 1]. The pairwise
version, np.logaddexp, chains this identity across many terms, and this module
uses np.logaddexp.reduce as an independent reference implementation against
which the hand-rolled log-sum-exp is verified. Anyone implementing Viterbi
decoding, particle filters, beam search, or mixture-density networks should
internalize this pattern: stay in log space end to end and call log-sum-exp
whenever a sum of exponentials appears. The same machinery later reappears in
reinforcement learning as the softmax policy and in energy-based models as the
partition function, so the investment pays off across the curriculum.

2.5 Mixed-precision training with float16
-----------------------------------------
Training in float16 (or bfloat16) halves memory and roughly doubles throughput
on modern accelerators, but float16 buys speed with a dramatically narrower
dynamic range. Its IEEE 754 format stores only 5 exponent bits and 10 mantissa
bits, so the largest finite value is 65504, the smallest normal is about
6.1e-5, and below about 6e-8 even subnormals disappear and values flush to
zero. OverflowUnderflowLab demonstrates both cliffs on live data: adding 1 to
65504 is silently absorbed by rounding, adding one unit-in-the-last-place (32)
already yields inf, and casting 2e-8 to float16 yields 0.0 (6e-8 itself barely
survives as the last subnormal). Deep networks hit both ends: activations and
logits can exceed 65504 without stabilization, while small gradients routinely
underflow toward zero and stop learning. The card's named pitfall is subtler:
storing log-probabilities in float16 for loss computation. A log-probability of
-70000 (a model that is confidently wrong) is representable in float64 but
becomes -inf in float16, and the cross-entropy built from it silently turns into
+inf; even moderate log-probabilities near -49 carry a rounding error of about
0.016 per term because float16 spacing there is 0.03125. EdgeCaseZoo quantifies
both effects. The practical rules this module encodes: keep losses and
log-probabilities in float32 or float64, and leave mixed-precision trade-offs to
the dedicated card MATH-020. When float16 is required for speed, frameworks
apply loss scaling so gradients survive the narrow range between underflow and
overflow.

2.6 Long reductions, metrics, and gradient accumulation
-------------------------------------------------------
Numerical noise is not only an exponential problem: any long chain of additions
drifts, because each partial sum is rounded to the current precision. Summing a
million float32 values in a Python loop rounds a running total a million times,
and the error grows roughly with the square root of the element count times
machine epsilon times the running sum. ReductionErrorLab measures this directly
on a seeded array of one million uniform float32 values: the naive loop-based
sum misses the float64 reference by an error tens of thousands of times larger
than numpy's built-in sum, which uses pairwise summation. Pairwise summation
splits the array into blocks, sums each block, and combines partial results, so
rounding errors grow only logarithmically in the array length. This matters
wherever analytics meet float32 storage: reward averaging in reinforcement
learning, streaming metric dashboards that accumulate per-batch losses, or
gradient accumulation over many micro-batches. The practical guidance from the
card's limitations section is threefold: prefer library reductions (np.sum,
torch.sum) over hand-written loops, accumulate in a wider dtype (float64) when
the reduction is long, and treat a hand-rolled loop accumulator as a red flag
in code review. The module's figure 3 plots how the naive error climbs with
array length while the pairwise error stays nearly flat.

2.7 Regression tests and CI guards for numerical code
------------------------------------------------------
Numerical stability regressions are silent: the code still runs, still prints
numbers, and is quietly wrong by orders of magnitude. The card's evaluation
criteria - no NaN or inf, and agreement with a high-precision computation -
translate naturally into automated tests. Every scenario in this module returns
a ScenarioResult with a pass flag and a measured detail line, so the labs
double as a test suite: a continuous-integration job can fail the build the
moment naive softmax produces NaN or the stable path drifts from its float64
reference. Three properties make excellent cheap invariants. First,
extreme-logit tests: feed [1000, 1001] and demand a finite answer. Second,
reference agreement: compare against np.logaddexp.reduce, which uses a
genuinely different algorithm (pairwise logaddexp accumulation) than the
max-shift trick, so a shared bug is unlikely. Third, shift invariance:
softmax(x + c) must equal softmax(x) for any c, a property so cheap to check
that it belongs in every numerical library's test file. This module asserts
all three, plus boundary rejection: empty vectors, all-(-inf) rows, NaN inputs,
and +inf logits must raise informative errors rather than propagate garbage.
Teams that adopt these guards catch overflow before it reaches a multi-day
training run, which is the cheapest debugging there is. The optional torch
cross-check additionally verifies the hand-rolled log-softmax against
torch.nn.functional.log_softmax whenever torch is installed.

-------------------------------------------------------------------------------------
3. Assumptions
-------------------------------------------------------------------------------------
- Python 3.12.16 on Linux, CPU-only, no network access at run time.
- Libraries: numpy 2.1.3 and matplotlib 3.9.2 (Agg backend, headless). torch is
  OPTIONAL, imported inside a guarded try/except - without it the module prints
  "SKIPPED (torch unavailable)" and still exits 0.
- All data is synthetic, generated in-code with fixed seed 42 (np.random.seed(42)
  at import and in main(); per-dataset streams use np.random.default_rng(42)).
  All logarithms are natural (base e). Results are deterministic; repeated runs
  print identical values.
- APIs operate on 1-D vectors of logits; batches are handled row by row; integer
  inputs are cast to float64 internally.
- Interpretations of ambiguous card fields (stated, not guessed silently):
  * float16 "underflow ~6e-8" means the smallest positive SUBNORMAL is
    5.96e-8 = 2^-24: values below it (e.g. 2e-8) flush to zero, while 6e-8
    itself survives as the last subnormal; the smallest NORMAL float16 is
    6.10e-5 = 2^-14. Both limits are printed and checked.
  * Exercise "subtracting a constant leaves softmax unchanged" is demonstrated
    as full shift invariance: softmax(x + c) for negative AND positive c,
    including shifts (+/-700, +1000) where naive softmax breaks.
  * "Cumulative errors in long reductions" is demonstrated as a naive float32
    Python-loop accumulation over 1,000,000 seeded uniforms vs numpy's pairwise
    np.sum, both against a float64 reference.
  * The card's references ("Numerical Recipes; PyTorch log_softmax
    documentation") are background reading; nothing is fetched at run time.

-------------------------------------------------------------------------------------
4. Source Datasets
-------------------------------------------------------------------------------------
All datasets are synthetic, generated by this module (license: CC0), seeded with
42 via np.random.default_rng(42). Generation code: the make_* factory functions
below (also used as dataclass default factories in the exercise solutions).
- moderate_logits: (64,) float64, N(0, 3.0) - make_moderate_logits().
- extreme_logits: (5,) float64 literals [1000, 1001, 999.5, 1002, 998] -
  make_extreme_logits() (crafted, not random, to overflow float64).
- vocab_logits: (1024,) float64, N(0, 2.0) with index 0 set to 40.0 (one dominant
  class, like a confident model) - make_vocab_logits().
- batch_logits + targets: (8, 10) float64 N(0, 3.0) and (8,) int64 in [0, 10) -
  make_batch_logits().
- reduction_data: (1_000_000,) float32, uniform(0, 1) - make_reduction_data().
- Toy literals inside scenarios: [1000.0, 1001.0], [0.0, -800.0],
  [0.0, -70000.0], [0.0, 1.0, 2.5] with an offsets sweep 0..1500 (figure 2).

-------------------------------------------------------------------------------------
5. Working Code
-------------------------------------------------------------------------------------
- NumericalStabilityLab: base class; validate_logits() (TypeError/ValueError with
  informative messages: empty, NaN, +inf, all-(-inf), wrong shape/type),
  record()/expect_raises() check bookkeeping (DRY).
- FloatingPointAnatomy: IEEE 754 bit-level decomposition (mantissa/exponent),
  machine epsilon, spacing near 1.0, dtype report (happy path: normal floats).
- OverflowUnderflowLab: np.exp overflow in float64/float32, underflow to 0.0,
  the exact exp underflow cutoff, float16 cliffs (65504, ~6e-8).
- StablePrimitives: logsumexp_naive vs logsumexp_stable (max-shift) vs
  logsumexp_reference (np.logaddexp.reduce), log_softmax, softmax_naive,
  softmax_stable, cross_entropy, cross_entropy_batch.
- EdgeCaseZoo: the card's pitfalls (raw exp -> NaN, float16 log-probs, small
  log-prob underflow) and rejected inputs (empty, NaN, +inf, all-(-inf), list,
  2-D, bad targets).
- ReductionErrorLab: 1e6-element float32 reduction, naive loop vs pairwise sum,
  error growth curves for figure 3.
- Exercise1Solution / Exercise2Solution / Exercise3Solution: the card's three
  exercises as documented runnable dataclasses; Exercise3 also covers the card
  principle "adding a constant to all logits does not change the softmax".

-------------------------------------------------------------------------------------
6. ELI5 Code Walkthrough
-------------------------------------------------------------------------------------
eli5_walkthrough() narrates the whole idea with toy numbers in plain language:
watch exp(3), exp(5) (fine), watch exp(1000) explode to inf, apply the
"subtract the tallest tower first" move, recover softmax and log-sum-exp by
hand, and watch exp(-1000) vanish to zero. Run the module to read it top to
bottom; every printed number is actually computed.

-------------------------------------------------------------------------------------
7. Visualization
-------------------------------------------------------------------------------------
Saved under ./figures/ (relative to this file), dpi=120, every axis, title and
legend labelled:
- figures/MATH012_fig1_float_precision_landscape.png (machine epsilon per dtype
  + dynamic range in decades per dtype)
- figures/MATH012_fig2_naive_vs_stable_logsumexp.png (naive log-sum-exp
  overflows past the exp limit while stable survives; stable vs naive softmax
  of [1000, 1001])
- figures/MATH012_fig3_reduction_error_growth.png (cumulative float32
  reduction error: naive loop vs numpy pairwise)

-------------------------------------------------------------------------------------
8. Expected Outcomes
-------------------------------------------------------------------------------------
- Anatomy: 0.1 + 0.2 - 0.3 = 5.55e-17 (not 0); adjacent float64 spacing near 1.0
  = 2.22e-16 = machine epsilon; 6.5 decomposes to (-1)^0 x 1.625 x 2^2;
  mantissa bits 10/23/52 and exponent bits 5/8/11 for float16/32/64.
- Overflow/underflow: np.exp(709.0) ~ 8.2e307 finite, np.exp(710.0) = inf,
  np.exp(-1000.0) = 0.0; exp starts returning exactly 0.0 near x ~ -745 (the
  module scans and prints the exact cutoff); exp overflow thresholds ln(max)
  = 709.78 (float64), 88.72 (float32), 11.09 (float16); float16: 65504 + 1 =
  65504 (absorbed), 65504 + 32 = inf, float16(2e-8) = 0.0 while float16(6e-8)
  survives as the last subnormal 5.96e-8.
- Stable primitives: on moderate logits naive, stable and the np.logaddexp.reduce
  reference agree to < 1e-9; on [1000, 1001, 999.5, 1002, 998]: naive logsumexp
  = inf, stable = reference ~ 1002.4723; naive softmax = all NaN; stable softmax
  sums to 1 within 1e-12; stable cross-entropy for target=1 ~ 1.4723.
- Edge cases: float16 turns the -70000 log-prob into -inf (CE inf vs the correct
  70000) and adds ~0.008 mean rounding error to 1024-class log-probs;
  softmax-then-log gives -inf where log_softmax keeps -800.0; empty, NaN, +inf,
  all-(-inf), list, 2-D and bad-target inputs raise TypeError or ValueError with
  informative messages.
- Reductions: on the seeded 1,000,000 float32 uniforms the naive loop error
  exceeds the numpy pairwise error, typically by 3-5 orders of magnitude (exact
  values are deterministic for seed 42 and printed).
- Shift invariance (Exercise 3): max|softmax(x+c) - softmax(x)| < 1e-11 for c in
  {-700, -5, 0, 3.5, 100, 700, 1000} (typically ~1e-16 or exactly 0);
  logsumexp(x+c) - logsumexp(x) = c within 1e-9; naive softmax(x - 1000) is all
  NaN while the stable path returns the original probabilities.
- Exercises: all three solutions PASS their checks (tolerances 1e-9/1e-11).
- torch (optional): if installed, our logsumexp and log_softmax match
  torch.logsumexp and torch.nn.functional.log_softmax within ~1e-12 in float64;
  otherwise "SKIPPED (torch unavailable)" is printed and the module still exits 0.

-------------------------------------------------------------------------------------
9. Exercises
-------------------------------------------------------------------------------------
1. Implement log-sum-exp yourself and compare it against the naive
   log(sum(exp(x))) on extreme logits. Hint: np.exp overflows float64 above
   ~709.78; use np.errstate(over='ignore') to watch it happen, and use
   np.logaddexp.reduce as an independent reference. On which inputs do the two
   agree, and where does the naive version break?
2. Compute cross-entropy stably via log_softmax. Hint: derive the identity
   CE = logsumexp(logits) - logit_target from -log(softmax); test it on a
   moderate batch AND on logits like [1000, 1001] where the naive
   -log(sum(exp)) route returns NaN.
3. Show that subtracting (or adding) a constant from all logits leaves softmax
   unchanged. Hint: check softmax(x + c) and logsumexp(x + c) for several c,
   including +700 and -700; then explain why naive softmax(x - 1000) returns
   NaN while the stable version still works.

-------------------------------------------------------------------------------------
10. Exercise Solutions
-------------------------------------------------------------------------------------
Implemented as runnable, documented dataclasses in this same file (per the
curriculum's single-file request): Exercise1Solution (naive vs stable log-sum-exp
with a float64 reference), Exercise2Solution (stable cross-entropy via
log_softmax on a moderate batch and on extreme logits), and Exercise3Solution
(softmax shift-invariance, including shifts that break the naive path). main()
runs all three and folds their checks into the final pass/fail summary.
"""

# ---------------------------------------------------------------------------
# AI Curriculum Generator, 2025.
# Module purpose: self-contained learning module for curriculum card MATH-012,
# "Numerical Stability: Floating Point, Underflow, Overflow, and Log-Sum-Exp".
# Deterministic (seed 42), CPU-only, no network access needed.
# ---------------------------------------------------------------------------

from __future__ import annotations

import math
import random
import struct
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before importing pyplot
import matplotlib.pyplot as plt

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Fixed seeds at import time (re-applied inside main(), the entry point).
random.seed(SEED)
np.random.seed(SEED)


def section(title: str) -> None:
    """Print one clearly delimited section header for the console report."""
    print("\n" + "=" * 76 + "\n" + title + "\n" + "=" * 76)


# ---------------------------------------------------------------------------
# Synthetic data factories (docstring section 4)
# ---------------------------------------------------------------------------


def make_moderate_logits(n: int = 64, sigma: float = 3.0) -> np.ndarray:
    """Everyday-scale Gaussian logits; seed 42 via default_rng."""
    return np.random.default_rng(SEED).normal(0.0, sigma, size=n)


def make_extreme_logits() -> np.ndarray:
    """Designed (non-random) logits that overflow float64 when exponentiated."""
    return np.array([1000.0, 1001.0, 999.5, 1002.0, 998.0])


def make_vocab_logits(vocab_size: int = 1024) -> np.ndarray:
    """Logits over a toy vocabulary with one dominant class (index 0 = 40.0)."""
    rng = np.random.default_rng(SEED)
    logits = rng.normal(0.0, 2.0, size=vocab_size)
    logits[0] = 40.0
    return logits


def make_batch_logits(rows: int = 8, classes: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Moderate batch of logits plus random integer targets; seed 42."""
    rng = np.random.default_rng(SEED)
    return rng.normal(0.0, 3.0, size=(rows, classes)), rng.integers(0, classes, size=rows).astype(np.int64)


def make_reduction_data(n: int = 1_000_000) -> np.ndarray:
    """float32 uniform values for the long-reduction experiment; seed 42."""
    return np.random.default_rng(SEED).uniform(0.0, 1.0, size=n).astype(np.float32)


@dataclass
class ScenarioResult:
    """Outcome of one check: a name, a pass flag, and a measured detail line."""

    name: str
    passed: bool
    detail: str


def decompose_float64(x: float) -> dict[str, int | float]:
    """Split a float64 into its IEEE 754 bit fields (educational bit view)."""
    bits = struct.unpack(">Q", struct.pack(">d", float(x)))[0]
    exponent_field = (bits >> 52) & 0x7FF
    fraction = (bits & ((1 << 52) - 1)) / float(1 << 52)
    return {
        "sign": (bits >> 63) & 1,
        "exponent_field": exponent_field,
        "unbiased_exponent": exponent_field - 1023,
        "mantissa_fraction": fraction,
        "significand": 1.0 + fraction,
    }


# ---------------------------------------------------------------------------
# Base lab: shared validation and check recording (DRY)
# ---------------------------------------------------------------------------


class NumericalStabilityLab:
    """Base class for every scenario lab.

    Gives all labs the same input validation (one implementation, reused
    everywhere) and the same pass/fail recording so main() can print a single
    summary at the end.
    """

    def __init__(self) -> None:
        self.results: list[ScenarioResult] = []

    def record(self, name: str, passed: bool, detail: str) -> ScenarioResult:
        """Store one check outcome, print it, and return it."""
        result = ScenarioResult(name=name, passed=bool(passed), detail=detail)
        self.results.append(result)
        print(f"    [{'PASS' if result.passed else 'FAIL'}] {name} ({detail})")
        return result

    def expect_raises(self, label: str, func: Callable[[], object], exc: type[Exception]) -> ScenarioResult:
        """PASS iff func() raises exactly `exc` (an informative rejection)."""
        try:
            func()
        except exc as err:
            return self.record(label, True, f"{exc.__name__}: {err}")
        except Exception as err:  # wrong exception type surfaced, not swallowed
            return self.record(label, False, f"raised {type(err).__name__} instead of {exc.__name__}: {err}")
        return self.record(label, False, f"no {exc.__name__} raised; bad input accepted silently")

    @staticmethod
    def validate_logits(x: object, name: str = "logits") -> np.ndarray:
        """Validate a 1-D real vector of logits; return it as float64.

        Raises TypeError for non-array or non-real inputs and ValueError for
        empty vectors, NaN entries, +inf entries, and all-(-inf) vectors (in
        the last case log-sum-exp is -inf and softmax is 0/0, so we refuse).
        """
        if not isinstance(x, np.ndarray):
            raise TypeError(f"{name} must be a numpy.ndarray, got {type(x).__name__}; wrap it with np.asarray(...) first")
        if x.dtype.kind not in "fiu":  # float / int / uint only
            raise TypeError(f"{name} must hold real numbers (float or int), got dtype {x.dtype}")
        if x.ndim != 1:
            raise ValueError(f"{name} must be a 1-D vector, got ndim={x.ndim}; reshape or loop over rows")
        if x.size == 0:
            raise ValueError(f"{name} must be non-empty; an empty vector has no maximum, no softmax, no loss")
        v = x.astype(np.float64, copy=True)
        nan_mask = np.isnan(v)
        if nan_mask.any():
            first = int(np.flatnonzero(nan_mask)[0])
            raise ValueError(f"{name} contains {int(nan_mask.sum())} NaN value(s), first at index {first}; NaN poisons every later operation")
        if np.isposinf(v).any():
            first = int(np.flatnonzero(np.isposinf(v))[0])
            raise ValueError(f"{name} contains +inf at index {first}; exp(+inf) overflows immediately - clip or investigate the model")
        if np.isneginf(v).all():
            raise ValueError(f"{name} is entirely -inf; log-sum-exp is -inf and softmax is 0/0 (undefined), so refuse instead of guessing")
        return v


# ---------------------------------------------------------------------------
# Scenario 1: floating-point anatomy
# ---------------------------------------------------------------------------


class FloatingPointAnatomy(NumericalStabilityLab):
    """How a float is stored (mantissa/exponent) and why digits run out."""

    def run(self) -> list[ScenarioResult]:
        """Decompose sample floats, show the 0.1+0.2 gap, print dtype reports."""
        print("  IEEE 754 anatomy of a float64 (sign / exponent / mantissa):")
        for value in (6.5, 0.1):
            p = decompose_float64(value)
            print(f"    {value} = (-1)^{p['sign']} x {p['significand']:.17g} x 2^{p['unbiased_exponent']}"
                  f"   [exponent field {p['exponent_field']}, mantissa fraction {p['mantissa_fraction']:.17g}]")
        gap = 0.1 + 0.2 - 0.3
        print(f"  0.1 + 0.2 - 0.3 = {gap:.3e}  (not zero: only 52 mantissa bits)")
        self.record("0.1 + 0.2 != 0.3 under finite precision", gap != 0.0, f"gap = {gap:.3e}")
        spacing = float(np.nextafter(1.0, 2.0) - 1.0)
        eps64 = float(np.finfo(np.float64).eps)
        print(f"  spacing between adjacent float64 numbers near 1.0: {spacing:.3e}")
        self.record("spacing near 1.0 equals machine epsilon", math.isclose(spacing, eps64, rel_tol=1e-12),
                    f"spacing = {spacing:.3e}, eps = {eps64:.3e}")
        # dtype report; mantissa bits from eps = 2^-m, exponent bits are IEEE constants
        specs = [("float16", 5), ("float32", 8), ("float64", 11)]
        print(f"    {'dtype':<9}{'eps':>12}{'max':>15}{'smallest_normal':>18}{'smallest_subnormal':>21}")
        mantissa_bits = []
        for dt, _ in specs:
            info = np.finfo(dt)
            m = int(round(-math.log2(float(info.eps))))
            mantissa_bits.append(m)
            print(f"    {info.dtype.name:<9}{float(info.eps):>12.3e}{float(info.max):>15.3e}"
                  f"{float(info.smallest_normal):>18.3e}{float(info.smallest_subnormal):>21.3e}")
        self.record("mantissa bits are 10/23/52 for float16/32/64", mantissa_bits == [10, 23, 52],
                    f"exponent bits {[e for _, e in specs]}")
        return self.results


# ---------------------------------------------------------------------------
# Scenario 2: overflow and underflow, per dtype
# ---------------------------------------------------------------------------


class OverflowUnderflowLab(NumericalStabilityLab):
    """Watch exp overflow to inf and underflow to 0.0, in float64 and float16."""

    def run(self) -> list[ScenarioResult]:
        """Demonstrate the overflow/underflow cliffs named on the card."""
        print("  float64: largest finite value ~1.798e308, so ln(max) ~ 709.78")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            e709, e710, e_neg = (float(np.exp(np.float64(v))) for v in (709.0, 710.0, -1000.0))
        print(f"    exp(709)   = {e709:.6e}  (finite)")
        print(f"    exp(710)   = {e710}  (OVERFLOW to inf)")
        print(f"    exp(-1000) = {e_neg}  (UNDERFLOW to zero)")
        self.record("float64 exp overflows to inf at 710", math.isinf(e710), "exp(710) = inf")
        self.record("float64 exp underflows to 0.0 at -1000", e_neg == 0.0, "exp(-1000) = 0.0")
        with np.errstate(under="ignore"):  # scan for the exact underflow cutoff
            xs = np.arange(-744.0, -747.0, -0.001)
            zeros = xs[np.exp(xs) == 0.0]
        cutoff = float(zeros[0]) if zeros.size else float("nan")
        print(f"    exp(x) starts returning exactly 0.0 around x = {cutoff:.3f}")
        self.record("exp underflow cutoff is near -745", math.isfinite(cutoff) and -746.5 < cutoff < -744.0,
                    f"cutoff = {cutoff:.3f}")
        for name, dt in (("float32", np.float32), ("float16", np.float16)):
            print(f"    ln(largest {name}) = {math.log(float(np.finfo(dt).max)):.3f} -> {name} exp overflows above this")
        with np.errstate(over="ignore"):
            e32 = np.exp(np.array([89.0], dtype=np.float32))
        print(f"    np.exp(float32(89)) = {e32[0]}  (float32 exp already overflows)")
        self.record("float32 exp overflows at 89", math.isinf(float(e32[0])), "exp_f32(89) = inf")
        print("  float16 cliffs (5 exponent bits, 10 mantissa bits):")
        info16 = np.finfo(np.float16)
        print(f"    largest float16 = {info16.max:.0f}, smallest normal = {info16.smallest_normal:.3e},"
              f" smallest subnormal = {info16.smallest_subnormal:.3e}")
        with np.errstate(over="ignore", under="ignore"):
            absorbed = np.float16(65504.0) + np.float16(1.0)
            tipped = np.float16(65504.0) + np.float16(32.0)
            last_sub = np.float16(6e-8)   # 6e-8 is just above the subnormal floor
            tiny = np.float16(2e-8)       # 2e-8 is below half of it -> rounds to 0
            half_sub = np.float16(info16.smallest_subnormal / 2.0)
        print(f"    float16: 65504 + 1  = {absorbed}  (small update absorbed by rounding)")
        print(f"    float16: 65504 + 32 = {tipped}  (one unit-in-the-last-place tips over)")
        print(f"    float16(6e-8) = {last_sub}  (barely survives as the last subnormal)")
        print(f"    float16(2e-8) = {tiny}  (below the ~6e-8 floor it flushes to zero)")
        print(f"    float16(smallest_subnormal / 2) = {half_sub}")
        self.record("float16 65504 + 32 overflows to inf", math.isinf(float(tipped)), f"65504+32 = {tipped}")
        self.record("float16 65504 + 1 is silently absorbed", float(absorbed) == 65504.0, f"65504+1 = {absorbed}")
        self.record("float16 below ~6e-8 underflows to 0.0", float(tiny) == 0.0 and float(last_sub) > 0.0,
                    f"float16(2e-8) = 0.0, float16(6e-8) = {float(last_sub):.3e} survives")
        self.record("half of the smallest subnormal rounds to 0.0", float(half_sub) == 0.0,
                    f"float16(subnormal/2) = {half_sub}")
        return self.results


# ---------------------------------------------------------------------------
# Scenario 3: the stable math kit (happy path)
# ---------------------------------------------------------------------------


class StablePrimitives(NumericalStabilityLab):
    """log-sum-exp, log-softmax, softmax and cross-entropy, naive vs stable.

    A logit is a raw, unnormalized model score; softmax turns logits into
    probabilities; log-softmax is its logarithm, computed without ever
    exponentiating a raw logit.
    """

    @staticmethod
    def logsumexp_naive(x: np.ndarray) -> float:
        """log(sum(exp(x))) with NO stabilization - overflows on large logits."""
        v = NumericalStabilityLab.validate_logits(x)
        with np.errstate(over="ignore", invalid="ignore"):
            return float(np.log(np.sum(np.exp(v))))

    @staticmethod
    def logsumexp_stable(x: np.ndarray) -> float:
        """Max-shift log-sum-exp: m + log(sum(exp(x - m))); always finite.

        Subtracting the max m keeps every exponential in [0, 1], so nothing
        overflows; entries at -inf contribute exp(-inf) = 0 harmlessly.
        """
        v = NumericalStabilityLab.validate_logits(x)
        m = float(np.max(v))
        return float(m + np.log(np.sum(np.exp(v - m))))

    @staticmethod
    def logsumexp_reference(x: np.ndarray) -> float:
        """Independent float64 reference: pairwise logaddexp accumulation.

        A genuinely different algorithm from the max-shift, so agreement
        between the two is strong evidence both are correct.
        """
        return float(np.logaddexp.reduce(NumericalStabilityLab.validate_logits(x)))

    @classmethod
    def log_softmax(cls, x: np.ndarray) -> np.ndarray:
        """log(softmax(x)) = x - logsumexp(x), stable for any logit scale."""
        v = NumericalStabilityLab.validate_logits(x)
        return v - cls.logsumexp_stable(v)

    @classmethod
    def softmax_naive(cls, x: np.ndarray) -> np.ndarray:
        """exp(x) / sum(exp(x)) with NO shift - NaN for large logits."""
        v = NumericalStabilityLab.validate_logits(x)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            e = np.exp(v)
            return e / np.sum(e)

    @classmethod
    def softmax_stable(cls, x: np.ndarray) -> np.ndarray:
        """Stable softmax: exp(x - logsumexp(x)); never exponentiates raw logits."""
        return np.exp(cls.log_softmax(x))

    @staticmethod
    def _validate_target(target: object, n: int) -> int:
        """Validate an integer class index target; return it as a plain int."""
        if isinstance(target, bool) or not isinstance(target, (int, np.integer)):
            raise TypeError(f"target must be an integer class index, got {type(target).__name__}")
        t = int(target)
        if not 0 <= t < n:
            raise ValueError(f"target index {t} is out of range for {n} classes")
        return t

    @classmethod
    def cross_entropy(cls, logits: np.ndarray, target: int) -> float:
        """Stable cross-entropy: CE = logsumexp(logits) - logit_target.

        Equal to -log_softmax(logits)[target]; it never exponentiates a raw
        logit, so it stays finite at any logit scale.
        """
        v = cls.validate_logits(logits)
        t = cls._validate_target(target, v.size)
        return float(cls.logsumexp_stable(v) - v[t])

    @classmethod
    def cross_entropy_batch(cls, logits_2d: np.ndarray, targets: object) -> float:
        """Mean cross-entropy over a batch given integer targets."""
        if not isinstance(logits_2d, np.ndarray):
            raise TypeError(f"batch logits must be a numpy.ndarray, got {type(logits_2d).__name__}")
        if logits_2d.ndim != 2:
            raise ValueError(f"batch logits must be 2-D (rows, classes), got ndim={logits_2d.ndim}")
        tgt = np.asarray(targets)
        if tgt.shape != (logits_2d.shape[0],):
            raise ValueError(f"targets shape {tgt.shape} does not match {logits_2d.shape[0]} batch rows")
        return float(np.mean([cls.cross_entropy(row, int(t)) for row, t in zip(logits_2d, tgt)]))

    def run_demo(self) -> list[ScenarioResult]:
        """Happy path: moderate logits (everything agrees) and extreme logits."""
        print("  moderate logits (64 Gaussian values, sigma=3, seed 42):")
        moderate = make_moderate_logits(64, 3.0)
        n, s, r = (self.logsumexp_naive(moderate), self.logsumexp_stable(moderate),
                   self.logsumexp_reference(moderate))
        print(f"    logsumexp: naive={n:.12f}  stable={s:.12f}  reference={r:.12f}")
        self.record("moderate logits: naive and stable match the reference",
                    max(abs(n - r), abs(s - r)) < 1e-9, f"max gap {max(abs(n - r), abs(s - r)):.2e}")
        print("  extreme logits [1000, 1001, 999.5, 1002, 998]:")
        extreme = make_extreme_logits()
        n2, s2, r2 = (self.logsumexp_naive(extreme), self.logsumexp_stable(extreme),
                      self.logsumexp_reference(extreme))
        print(f"    logsumexp: naive={n2}  stable={s2:.12f}  reference={r2:.12f}")
        self.record("extreme logits: naive logsumexp overflows", math.isinf(n2), "naive = inf")
        self.record("extreme logits: stable matches the reference", abs(s2 - r2) < 1e-9,
                    f"gap {abs(s2 - r2):.2e}")
        p_naive, p_stable = self.softmax_naive(extreme), self.softmax_stable(extreme)
        print(f"    naive softmax  = {p_naive}")
        print(f"    stable softmax = {np.array2string(p_stable, precision=6)}")
        self.record("naive softmax returns NaN (inf/inf)", bool(np.isnan(p_naive).all()), "0/0 -> NaN")
        self.record("stable softmax sums to 1", abs(float(np.sum(p_stable)) - 1.0) < 1e-12,
                    f"sum = {float(np.sum(p_stable)):.15f}")
        ce = self.cross_entropy(extreme, 1)
        ce_ref = r2 - float(extreme[1])
        print(f"    stable cross-entropy(target=1) = {ce:.12f} (reference {ce_ref:.12f})")
        self.record("stable CE equals logsumexp - logit_target", abs(ce - ce_ref) < 1e-9,
                    f"gap {abs(ce - ce_ref):.2e}")
        return self.results


# ---------------------------------------------------------------------------
# Scenario 4: the card's pitfalls and rejected inputs
# ---------------------------------------------------------------------------


class EdgeCaseZoo(NumericalStabilityLab):
    """Each failure mode named on the card, recreated on toy data."""

    def raw_exponentiation(self) -> ScenarioResult:
        """Pitfall 1: exponentiating raw logits without stabilization."""
        print("  pitfall: exponentiating raw logits without stabilization")
        with np.errstate(over="ignore"):
            exploded = np.exp(make_extreme_logits())
        print(f"    np.exp([1000, 1001, 999.5, 1002, 998]) = {exploded}")
        return self.record("raw exp of logits is all inf", bool(np.isinf(exploded).all()), "exp(1000) = inf")

    def float16_logprob_damage(self) -> ScenarioResult:
        """Pitfall 2: using float16 for log-probabilities in loss computation."""
        print("  pitfall: float16 for log-probabilities")
        lp64 = StablePrimitives.log_softmax(np.array([0.0, -70000.0]))
        with np.errstate(over="ignore"):
            lp16 = lp64.astype(np.float16)
        ce64, ce16 = -float(lp64[1]), -float(lp16[1])
        print(f"    float64 log-probs {lp64} stored as float16 -> {lp16}")
        print(f"    cross-entropy from float64 log-probs: {ce64:.1f}; from float16: {ce16}")
        lp = StablePrimitives.log_softmax(make_vocab_logits(1024))
        with np.errstate(over="ignore"):
            lp16v = lp.astype(np.float16)
        mean_err = float(np.mean(np.abs(lp16v.astype(np.float64) - lp)))
        print(f"    1024-class log-probs: mean abs error after a float16 round-trip = {mean_err:.4f}")
        return self.record("float16 log-probs: -70000 becomes -inf and ordinary values lose ~0.008",
                           math.isinf(ce16) and math.isfinite(ce64) and mean_err > 1e-4,
                           f"CE16 = {ce16}, CE64 = {ce64:.1f}, mean rounding error = {mean_err:.4f}")

    def small_logprob_underflow(self) -> ScenarioResult:
        """Pitfall 3: small negative log-probabilities underflow to zero."""
        print("  pitfall: computing softmax first, taking log second")
        v = np.array([0.0, -800.0])
        p = StablePrimitives.softmax_stable(v)  # exp(-800) underflows even in float64
        lp = StablePrimitives.log_softmax(v)
        with np.errstate(divide="ignore"):
            log_after = float(np.log(p[1]))
        print(f"    softmax first:   p = {p} -> log(p[1]) = {log_after}")
        print(f"    log-softmax:     lp = {lp}  (the -800 survives)")
        return self.record("log(softmax) underflows to -inf; log_softmax keeps -800",
                           math.isinf(log_after) and lp[1] == -800.0,
                           f"log(p) = {log_after}, log_softmax = {lp[1]:.1f}")

    def rejected_inputs(self) -> list[ScenarioResult]:
        """Inputs that must raise informative errors instead of poisoning results."""
        print("  boundary inputs -> informative exceptions:")
        cases: list[tuple[str, Callable[[], object], type[Exception]]] = [
            ("empty vector rejected", lambda: StablePrimitives.logsumexp_stable(np.array([])), ValueError),
            ("NaN input rejected", lambda: StablePrimitives.logsumexp_stable(np.array([0.0, np.nan, 5.0])), ValueError),
            ("+inf logit rejected", lambda: StablePrimitives.logsumexp_stable(np.array([0.0, np.inf])), ValueError),
            ("all-(-inf) row rejected", lambda: StablePrimitives.logsumexp_stable(np.array([-np.inf, -np.inf])), ValueError),
            ("python list rejected (use np.asarray)", lambda: StablePrimitives.logsumexp_stable([1.0, 2.0]), TypeError),
            ("2-D input rejected by the 1-D API", lambda: StablePrimitives.logsumexp_stable(np.zeros((2, 2))), ValueError),
            ("string target rejected", lambda: StablePrimitives.cross_entropy(np.zeros(3), "1"), TypeError),
            ("out-of-range target rejected", lambda: StablePrimitives.cross_entropy(np.zeros(3), 7), ValueError),
            ("batch row of all -inf rejected", lambda: StablePrimitives.cross_entropy_batch(
                np.array([[0.0, 1.0], [-np.inf, -np.inf]]), np.array([0, 1])), ValueError),
        ]
        return [self.expect_raises(label, fn, exc) for label, fn, exc in cases]

    def run_all(self) -> list[ScenarioResult]:
        """Run every pitfall and rejected-input case in order."""
        return [self.raw_exponentiation(), self.float16_logprob_damage(),
                self.small_logprob_underflow(), *self.rejected_inputs()]


# ---------------------------------------------------------------------------
# Scenario 5: cumulative error in long reductions
# ---------------------------------------------------------------------------


class ReductionErrorLab(NumericalStabilityLab):
    """Card limitation: 'cumulative errors in long reductions can still cause issues'."""

    def __init__(self, n_elements: int = 1_000_000) -> None:
        super().__init__()
        self.n_elements = n_elements
        self.data = make_reduction_data(n_elements)

    def run(self) -> list[ScenarioResult]:
        """Naive Python-loop sum vs numpy pairwise sum, vs a float64 reference."""
        ref = float(np.sum(self.data, dtype=np.float64))
        naive = float(sum(self.data))  # builtin sum: float32 running total in a loop
        pairwise = float(np.sum(self.data))  # numpy uses pairwise summation
        naive_err, pair_err = abs(naive - ref), abs(pairwise - ref)
        print(f"    {self.n_elements:,} float32 values, uniform(0,1), seed 42")
        print(f"    float64 reference sum = {ref:.6f}")
        print(f"    naive Python loop sum  = {naive:.6f}   abs error = {naive_err:.6f}")
        print(f"    numpy pairwise sum     = {pairwise:.6f}   abs error = {pair_err:.6e}")
        print(f"    error ratio (naive / pairwise) = {naive_err / max(pair_err, 1e-30):.0f}x")
        self.record("naive loop error exceeds numpy pairwise error", naive_err > pair_err,
                    f"naive = {naive_err:.4g}, pairwise = {pair_err:.4g}")
        return self.results

    def error_growth(self, sizes: Sequence[int]) -> tuple[list[int], list[float], list[float]]:
        """Absolute error vs prefix length (for figure 3)."""
        naive_errs: list[float] = []
        pair_errs: list[float] = []
        for n in sizes:
            head = self.data[:n]
            ref = float(np.sum(head, dtype=np.float64))
            naive_errs.append(abs(float(sum(head)) - ref))
            pair_errs.append(abs(float(np.sum(head)) - ref))
        return list(sizes), naive_errs, pair_errs


# ---------------------------------------------------------------------------
# Exercise solutions (docstring sections 9 and 10)
# ---------------------------------------------------------------------------


@dataclass
class Exercise1Solution:
    """Exercise 1: implement log-sum-exp and compare against naive computation.

    Runs both paths on (a) moderate Gaussian logits, where naive still works,
    and (b) designed extreme logits, where it overflows, and verifies the
    stable path against an independent float64 reference.
    """

    moderate: np.ndarray = field(default_factory=lambda: make_moderate_logits(64, 3.0))
    extreme: np.ndarray = field(default_factory=make_extreme_logits)
    tol: float = 1e-9

    def run(self) -> list[ScenarioResult]:
        """Compare naive vs stable log-sum-exp and record the outcome."""
        lab = NumericalStabilityLab()
        print("    (a) moderate logits:")
        n = StablePrimitives.logsumexp_naive(self.moderate)
        s = StablePrimitives.logsumexp_stable(self.moderate)
        r = StablePrimitives.logsumexp_reference(self.moderate)
        print(f"        naive={n:.12f}  stable={s:.12f}  reference={r:.12f}")
        lab.record("Ex1 moderate: naive agrees with the reference", abs(n - r) < self.tol, f"gap {abs(n - r):.2e}")
        lab.record("Ex1 moderate: stable agrees with the reference", abs(s - r) < self.tol, f"gap {abs(s - r):.2e}")
        print("    (b) extreme logits [1000, 1001, 999.5, 1002, 998]:")
        n2 = StablePrimitives.logsumexp_naive(self.extreme)
        s2 = StablePrimitives.logsumexp_stable(self.extreme)
        r2 = StablePrimitives.logsumexp_reference(self.extreme)
        print(f"        naive={n2}  stable={s2:.12f}  reference={r2:.12f}")
        lab.record("Ex1 extreme: naive overflows to inf", math.isinf(n2), f"naive = {n2}")
        lab.record("Ex1 extreme: stable matches the reference", abs(s2 - r2) < self.tol,
                   f"gap {abs(s2 - r2):.2e}")
        return lab.results


@dataclass
class Exercise2Solution:
    """Exercise 2: compute cross-entropy stably via log_softmax.

    The stable identity is CE = logsumexp(logits) - logit_target. Verified on a
    moderate batch (naive -log(softmax) still works there, so the two must
    agree) and on extreme logits where the naive path returns NaN.

    Both default factories call make_batch_logits(), which rebuilds the SAME
    seeded stream, so `batch` and `targets` are always a consistent pair.
    """

    batch: np.ndarray = field(default_factory=lambda: make_batch_logits()[0])
    targets: np.ndarray = field(default_factory=lambda: make_batch_logits()[1])
    extreme: np.ndarray = field(default_factory=make_extreme_logits)
    extreme_target: int = 1
    tol: float = 1e-9

    def run(self) -> list[ScenarioResult]:
        """Compare naive and stable cross-entropy on moderate and extreme logits."""
        lab = NumericalStabilityLab()
        print("    (a) moderate batch (8 rows x 10 classes, seed 42):")
        naive_losses, stable_losses = [], []
        for row, target in zip(self.batch, self.targets):
            p = StablePrimitives.softmax_naive(row)
            naive_losses.append(-math.log(float(p[int(target)])))
            stable_losses.append(StablePrimitives.cross_entropy(row, int(target)))
        gap = max(abs(a - b) for a, b in zip(naive_losses, stable_losses))
        print(f"        naive mean CE  = {sum(naive_losses) / len(naive_losses):.9f}")
        print(f"        stable mean CE = {sum(stable_losses) / len(stable_losses):.9f}")
        lab.record("Ex2 moderate batch: naive == stable per row", gap < self.tol, f"max gap {gap:.2e}")
        print(f"    (b) extreme logits, target class {self.extreme_target}:")
        p = StablePrimitives.softmax_naive(self.extreme)
        ce_naive = -math.log(float(p[self.extreme_target]))  # log(NaN) is NaN
        ce_stable = StablePrimitives.cross_entropy(self.extreme, self.extreme_target)
        ce_ref = StablePrimitives.logsumexp_reference(self.extreme) - float(self.extreme[self.extreme_target])
        print(f"        naive CE = {ce_naive}  stable CE = {ce_stable:.12f}  reference = {ce_ref:.12f}")
        lab.record("Ex2 extreme: naive CE is NaN", math.isnan(ce_naive), f"naive = {ce_naive}")
        lab.record("Ex2 extreme: stable CE matches the reference", abs(ce_stable - ce_ref) < self.tol,
                   f"gap {abs(ce_stable - ce_ref):.2e}")
        mean_batch = StablePrimitives.cross_entropy_batch(self.batch, self.targets)
        mean_rows = sum(stable_losses) / len(stable_losses)
        lab.record("Ex2 batch mean CE equals the mean of the row losses",
                   abs(mean_batch - mean_rows) < self.tol,
                   f"batch = {mean_batch:.9f}, rows = {mean_rows:.9f}")
        return lab.results


@dataclass
class Exercise3Solution:
    """Exercise 3 + card principle: shifting all logits by a constant c leaves
    softmax unchanged and shifts log-sum-exp by exactly c.

    Checks softmax(x + c) == softmax(x) and logsumexp(x + c) == logsumexp(x) + c
    over a range of shifts, then shows the naive path collapsing at shift
    -1000 while the stable path is untouched.
    """

    logits: np.ndarray = field(default_factory=lambda: make_moderate_logits(16, 2.0))
    shifts: tuple[float, ...] = (-700.0, -5.0, 0.0, 3.5, 100.0, 700.0, 1000.0)
    tol: float = 1e-11

    def run(self) -> list[ScenarioResult]:
        """Demonstrate shift invariance numerically and record the checks."""
        lab = NumericalStabilityLab()
        base_p = StablePrimitives.softmax_stable(self.logits)
        base_lse = StablePrimitives.logsumexp_stable(self.logits)
        print(f"    16 seeded logits; shifts tested: {self.shifts}")
        worst_p, worst_lse = 0.0, 0.0
        for c in self.shifts:
            p = StablePrimitives.softmax_stable(self.logits + c)
            lse = StablePrimitives.logsumexp_stable(self.logits + c)
            diff_p = float(np.max(np.abs(p - base_p)))
            worst_p = max(worst_p, diff_p)
            worst_lse = max(worst_lse, abs((lse - base_lse) - c))
            print(f"        c={c:+8.1f}: max|delta softmax|={diff_p:.2e}, "
                  f"logsumexp shift error={abs((lse - base_lse) - c):.2e}")
        lab.record("Ex3 softmax unchanged for every shift", worst_p < self.tol, f"worst {worst_p:.2e}")
        lab.record("Ex3 logsumexp shifts by exactly c", worst_lse < 1e-9, f"worst {worst_lse:.2e}")
        naive = StablePrimitives.softmax_naive(self.logits - 1000.0)
        stable = StablePrimitives.softmax_stable(self.logits - 1000.0)
        back_diff = float(np.max(np.abs(stable - base_p)))
        print(f"    naive softmax(x - 1000) = {naive}  (all exponentials underflow)")
        lab.record("Ex3 naive softmax is all NaN at shift -1000; stable path returns the originals",
                   bool(np.isnan(naive).all()) and back_diff < self.tol,
                   f"stable(x-1000) vs softmax(x) max diff = {back_diff:.2e}")
        return lab.results


# ---------------------------------------------------------------------------
# ELI5 walkthrough (docstring section 6)
# ---------------------------------------------------------------------------


def eli5_walkthrough() -> None:
    """Narrate underflow, overflow and the log-sum-exp trick with toy numbers.

    Every printed number is actually computed; the narration speaks as if to
    a curious kid: watch numbers explode, watch them vanish, then learn the
    "subtract the tallest tower first" move.
    """
    print("  Step 1 - small numbers are easy:")
    toys = np.array([3.0, 5.0])
    print(f"    logits {toys} -> exp gives {np.exp(toys)}; small, no problem")
    print("  Step 2 - big numbers explode:")
    monsters = np.array([1000.0, 1001.0])
    with np.errstate(over="ignore"):
        exploded = np.exp(monsters)
    print(f"    logits {monsters} -> exp gives {exploded}; that is 'infinity',")
    print("    the calculator giving up (overflow)")
    print("  Step 3 - the fix: subtract the biggest logit first:")
    shifted = monsters - 1001.0
    safe = np.exp(shifted)
    print(f"    {monsters} - 1001 = {shifted} -> exp gives {safe}")
    print("    both safely between 0 and 1 (this is the log-sum-exp trick)")
    print("  Step 4 - turn the safe numbers into an answer:")
    total = float(np.sum(safe))
    print(f"    shares of the sum {total:.6f}: {safe / total} (that is softmax!)")
    print(f"    log of the sum = {math.log(total):.6f}; add the 1001 back:")
    print(f"    {1001.0 + math.log(total):.6f} (that is log-sum-exp, finite despite exp(1000)=inf)")
    print("  Step 5 - very small numbers vanish:")
    with np.errstate(under="ignore"):
        vanished = np.exp(np.array([-1000.0]))
    print(f"    exp(-1000) = {vanished[0]}; the calculator rounds it to zero (underflow)")
    print("    so we keep LOGS of tiny things instead of the tiny things themselves")


# ---------------------------------------------------------------------------
# Visualization (docstring section 7)
# ---------------------------------------------------------------------------


def _finish_figure(fig: plt.Figure, path: Path) -> Path:
    """Shared save helper (DRY): mkdir, save at dpi=120, print the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"    saved: {path}")
    return path


def make_fig1_float_precision_landscape() -> Path:
    """Figure 1: machine epsilon and dynamic range for float16/32/64."""
    names, eps_values, spans, maxima, minima = [], [], [], [], []
    for dt in (np.float16, np.float32, np.float64):
        info = np.finfo(dt)
        names.append(info.dtype.name)
        eps_values.append(float(info.eps))
        maxima.append(float(info.max))
        minima.append(float(info.smallest_subnormal))
        spans.append(math.log10(float(info.max)) - math.log10(float(info.smallest_subnormal)))
    colors = ["#d95f02", "#7570b3", "#1b9e77"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    ax1.bar(names, eps_values, color=colors, edgecolor="black", linewidth=0.6)
    ax1.set_yscale("log")
    ax1.set_ylim(1e-17, 3e-1)  # headroom above the tallest bar for the label
    ax1.set_title("Relative precision: machine epsilon by dtype")
    ax1.set_xlabel("dtype")
    ax1.set_ylabel("machine epsilon (log scale)")
    for i, (eps, m_bits) in enumerate(zip(eps_values, [10, 23, 52])):
        ax1.annotate(f"eps={eps:.1e} (mantissa {m_bits} bits)", (i, eps), ha="center", va="bottom", fontsize=8)
    ax2.bar(names, spans, color=colors, edgecolor="black", linewidth=0.6)
    ax2.set_ylim(0, max(spans) * 1.45)  # headroom for the annotations
    ax2.set_title("Dynamic range: decades between smallest subnormal and max")
    ax2.set_xlabel("dtype")
    ax2.set_ylabel("dynamic range (decades, log10)")
    for i, (span, hi, lo) in enumerate(zip(spans, maxima, minima)):
        ax2.annotate(f"{span:.0f} decades\nmax {hi:.2e}\nmin sub {lo:.1e}", (i, span),
                     ha="center", va="bottom", fontsize=8)
    return _finish_figure(fig, FIGURES_DIR / "MATH012_fig1_float_precision_landscape.png")


def make_fig2_naive_vs_stable() -> Path:
    """Figure 2: naive log-sum-exp overflows; stable survives; softmax bars."""
    base = np.array([0.0, 1.0, 2.5])
    offsets = np.linspace(0.0, 1500.0, 751)
    naive_vals = np.full(offsets.shape, np.nan)
    stable_vals = np.empty_like(offsets)
    with np.errstate(over="ignore", invalid="ignore"):
        for i, t in enumerate(offsets):
            x = base + t
            naive_vals[i] = np.log(np.sum(np.exp(x)))
            stable_vals[i] = StablePrimitives.logsumexp_stable(x)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    finite = np.isfinite(naive_vals)
    ax1.plot(offsets, stable_vals, color="#1b9e77", linewidth=2, label="stable logsumexp (max-shift)")
    ax1.plot(offsets[finite], naive_vals[finite], color="#d95f02", linewidth=2,
             label="naive log(sum(exp(x)))")
    break_t = 709.782712893384 - float(base.max())  # offset where exp first overflows
    ax1.axvline(break_t, color="black", linestyle="--", linewidth=1)
    ax1.annotate("naive path overflows\n(exp(709.78) = inf)", xy=(break_t, 300),
                 xytext=(break_t + 130, 300), fontsize=8, arrowprops=dict(arrowstyle="->"))
    ax1.set_xlabel("logit offset t added to base [0, 1, 2.5]")
    ax1.set_ylabel("logsumexp([0, 1, 2.5] + t)")
    ax1.set_title("Log-sum-exp of shifted logits")
    ax1.legend(loc="upper left", fontsize=8)
    probs = StablePrimitives.softmax_stable(np.array([1000.0, 1001.0]))
    positions = np.arange(2)
    ax2.bar(positions - 0.18, probs, width=0.36, color="#1b9e77", edgecolor="black",
            linewidth=0.6, label="stable softmax")
    ax2.bar(positions + 0.18, [0.0, 0.0], width=0.36, color="#d95f02", edgecolor="black",
            linewidth=0.6, label="naive softmax (NaN)")
    ax2.set_xticks(positions, ["class 0\nlogit 1000", "class 1\nlogit 1001"])
    ax2.set_ylabel("probability")
    ax2.set_ylim(0, 1.0)
    ax2.set_title("softmax([1000, 1001])")
    ax2.legend(loc="upper left", fontsize=8)
    for i, p in enumerate(probs):
        ax2.annotate(f"{p:.4f}", (i - 0.18, p), ha="center", va="bottom", fontsize=9)
    ax2.annotate("exp(1000) = inf\ninf/inf = NaN", (0.18, 0.06), ha="center", fontsize=8, color="#d95f02")
    return _finish_figure(fig, FIGURES_DIR / "MATH012_fig2_naive_vs_stable_logsumexp.png")


def make_fig3_reduction_error(sizes: Sequence[int], naive_errs: Sequence[float],
                               pair_errs: Sequence[float]) -> Path:
    """Figure 3: cumulative float32 reduction error, naive loop vs pairwise."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8), constrained_layout=True)
    floor = 1e-10  # keep exact zeros plottable on a log axis
    ax.plot(sizes, np.maximum(naive_errs, floor), "o-", color="#d95f02", linewidth=2,
            label="naive Python loop (float32 running sum)")
    ax.plot(sizes, np.maximum(pair_errs, floor), "s-", color="#1b9e77", linewidth=2,
            label="numpy pairwise np.sum (float32)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of float32 elements summed (uniform(0,1), seed 42)")
    ax.set_ylabel("absolute error vs float64 reference")
    ax.set_title("Cumulative round-off error in long reductions")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)
    return _finish_figure(fig, FIGURES_DIR / "MATH012_fig3_reduction_error_growth.png")


# ---------------------------------------------------------------------------
# Optional torch cross-check (guarded)
# ---------------------------------------------------------------------------


def torch_cross_check() -> None:
    """Compare our primitives with torch; skip cleanly when torch is absent."""
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("  SKIPPED (torch unavailable)")
        return
    print(f"  torch {torch.__version__} found: comparing primitives")
    for label, logits in (("moderate", make_moderate_logits(64, 3.0)), ("extreme", make_extreme_logits())):
        t = torch.tensor(logits, dtype=torch.float64)
        with torch.no_grad():
            t_lse = float(torch.logsumexp(t, dim=-1))
            t_lsm = F.log_softmax(t, dim=-1).numpy()
        ours_lse = StablePrimitives.logsumexp_stable(logits)
        ours_lsm = StablePrimitives.log_softmax(logits)
        print(f"    {label}: |lse_ours - lse_torch| = {abs(ours_lse - t_lse):.2e}, "
              f"max|log_softmax diff| = {float(np.max(np.abs(ours_lsm - t_lsm))):.2e}")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercises and the figures."""
    random.seed(SEED)  # re-apply fixed seeds at the entry point
    np.random.seed(SEED)
    section("MATH-012 - Numerical Stability: Floating Point, Underflow, Overflow, Log-Sum-Exp")
    print(f"  fixed seed {SEED} (per-dataset streams: np.random.default_rng(42))")
    results: list[ScenarioResult] = []
    section("1. Floating-point anatomy: mantissa, exponent, finite precision")
    results += FloatingPointAnatomy().run()
    section("2. Overflow to inf and underflow to zero")
    results += OverflowUnderflowLab().run()
    section("3. Stable primitives: log-sum-exp, log-softmax, cross-entropy")
    results += StablePrimitives().run_demo()
    section("4. Edge cases from the card (pitfalls and rejected inputs)")
    results += EdgeCaseZoo().run_all()
    section("5. Cumulative error in long reductions (1,000,000 float32 values)")
    reduction_lab = ReductionErrorLab(1_000_000)
    results += reduction_lab.run()
    section("6. ELI5 walkthrough")
    eli5_walkthrough()
    section("7. Exercise solutions (incl. softmax shift invariance)")
    print("  Exercise 1 - naive vs stable log-sum-exp on extreme logits:")
    results += Exercise1Solution().run()
    print("  Exercise 2 - stable cross-entropy via log_softmax:")
    results += Exercise2Solution().run()
    print("  Exercise 3 - softmax shift invariance (adding a constant changes nothing):")
    results += Exercise3Solution().run()
    section("8. Optional torch cross-check")
    torch_cross_check()
    section("9. Figures")
    sizes, naive_errs, pair_errs = reduction_lab.error_growth((100, 1_000, 10_000, 100_000, 1_000_000))
    make_fig1_float_precision_landscape()
    make_fig2_naive_vs_stable()
    make_fig3_reduction_error(sizes, naive_errs, pair_errs)
    section("Summary")
    passed = sum(1 for r in results if r.passed)
    print(f"  checks passed: {passed}/{len(results)}")
    for r in results:
        if not r.passed:
            print(f"    FAILED: {r.name} - {r.detail}")
    if passed != len(results):
        sys.exit(1)
    print("  ALL CHECKS PASSED: no NaN/inf from the stable paths,")
    print("  agreement with the float64 reference on every scenario")


if __name__ == "__main__":
    main()
