"""MATH-023 - Softmax and Sigmoid Functions
===========================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained learning module for card MATH-023 of a 37-card AI
curriculum.  Run `python3 MATH-023_softmax_sigmoid.py` to print a full tour
(definitions, derivatives, numerical stability, temperature, language-model
heads) and write four PNG figures into `figures/`.  Synthetic data seed: 42.

1. Concept Summary (ELI5)
-------------------------
The sigmoid is a dimmer switch: turn the knob to any real position and it
reports a brightness strictly between 0 (off) and 1 (on), tracing a lazy
S-shaped curve.  The softmax is a cake-sharing rule: hand it a list of
wish-scores (called logits) and it gives out slices of exactly one whole
cake, so every friend gets a positive slice and all slices together are the
entire cake.  Temperature is a knob you turn before sharing: a cold setting
(T < 1) gives almost the whole cake to the friend with the highest score,
and a hot setting (T > 1) hands out nearly equal slices.  A clever trick --
subtract the biggest score before exponentiating -- keeps the arithmetic
from exploding, and it never changes the slice sizes.

2. Use Cases
------------
Use case 1 -- Computing next-token distributions.  Every language model ends
its forward pass with one raw score per vocabulary entry.  Those scores are
called logits, and softmax is the standard function that turns them into a
probability distribution over the next token: strictly positive entries that
sum to exactly one.  This module builds a miniature version of that pipeline
on an eight-word toy vocabulary whose logits come from a fixed seed, so every
number is reproducible.  Generation then samples from that distribution,
and temperature is the knob that shapes it before sampling: dividing logits
by T below 1 sharpens the distribution toward the top-scoring token, while T
above 1 flattens it toward uniform randomness.  The same knob explains why
low-temperature text is focused and repetitive while high-temperature text
is surprising and occasionally incoherent.  The module also shows the failure
that production systems must guard against: real models emit logits well
above 709, and exponentiating anything larger than that overflows a 64-bit
float into NaN, silently corrupting a generation loop.  The max-subtraction
trick keeps the identical probabilities while staying finite.  Training uses
the same function from the other side, because the cross-entropy loss
compares the predicted next-token distribution with the token that actually
came next, and it is evaluated through log-softmax so log-probabilities stay
exact even when probabilities underflow to zero.  Chat assistants, code
completion engines, and translation systems all pass their output scores
through this one function on every token they emit.

Use case 2 -- Binary classification heads.  Spam filtering, fraud detection,
and medical yes/no screens all end in a single logit that must become a
probability.  The sigmoid is the standard bridge: it squashes any real number
into the open interval (0, 1), so the output can be read as "how likely is
the positive class".  A threshold, usually 0.5, turns the probability into
a decision, and moving that threshold trades false positives against false
negatives, which matters enormously when classes are imbalanced.  This
module verifies the three properties that make the sigmoid safe for that
job: the S-curve is monotone, the outputs never touch 0 or 1, and the curve
is symmetric in the sense that sigma(-x) = 1 - sigma(x).  It also prints the
derivative sigma'(x) = sigma(x)(1 - sigma(x)), which peaks at exactly 0.25
at x = 0 and shrinks toward zero as |x| grows; the peak means a borderline
example sends a healthy learning signal, while a confidently classified one
sends almost none.  The card's pitfall deserves emphasis: a raw sigmoid
output is not calibrated certainty.  A poorly trained model can happily
print 0.999 while being wrong ten percent of the time, so treat the number
as a model score until calibration has been verified.  Finally, the module
demonstrates numerically that the sigmoid is exactly the two-class softmax,
so binary and multi-class heads are the same machinery at different widths.

Use case 3 -- Gating mechanisms in recurrent and attention models.  An LSTM
or GRU remembers information by multiplying it with valves: a forget gate
decides how much old memory to keep, an input gate decides how much new
information to write, and an output gate decides how much to reveal.  Those
gates are sigmoids, and the shape is not accidental.  Because the sigmoid
maps into (0, 1), multiplying a state vector by a gate scales every
coordinate by a factor between "block everything" and "pass everything",
which is precisely what a valve must do.  The gate values are
differentiable, and the module shows the exact slope that flows back through
them: sigma'(x) = sigma(x)(1 - sigma(x)).  A gate sitting deep in its
saturated region, near 0 or near 1, has a slope near zero, so the gradient
that updates it nearly vanishes; practitioners therefore initialize gate
biases so gates start half-open, and the module prints the derivative at
x = 0, 5, 10, 20 and 30 to make the decay to 1e-14 concrete.  The same
sigmoid-valve pattern appears inside attention blocks, where scores are
squashed into (0, 1) before being combined with value vectors, and in modern
gated linear units.  When you debug a recurrent or attention model that
stopped learning, checking the fraction of saturated gates is a standard
first move, and this module supplies the numbers that explain why: a
saturated gate contributes essentially no error signal, so the weights
feeding it stop moving.

Use case 4 -- Numerically stable log-softmax and cross-entropy.  The naive
softmax formula exp(x)/sum(exp(x)) is mathematically correct and
computationally dangerous.  A 64-bit float overflows above roughly
exp(709), so logits like 1000 turn the numerator into infinity, the
denominator into infinity, and the division into NaN.  Very negative logits
are just as bad: every exponential underflows to zero, the sum becomes zero,
and zero divided by zero is again NaN.  The repair is the max-subtraction
trick shown in this module: subtract the largest logit before
exponentiating, which never changes the result (softmax is shift-invariant)
but bounds every exponent at zero, so overflow and underflow both disappear.
For losses one more step is taken: rather than computing log(softmax(x)),
which first destroys precision and then takes a logarithm, stable code
computes log-softmax directly as x minus the log-sum-exp of x.  The module
verifies that the two agree to about 1e-15 in the safe range, and that only
the direct form survives extreme logits.  This matters because
cross-entropy is evaluated on log-probabilities: the loss for the correct
class is minus its log-probability, and a pipeline that takes log after
softmax can emit -inf and kill a training run.  The card's evaluation
criteria are exactly these: no NaN or infinity under extreme logits,
probabilities that still sum to one, and log-softmax that matches the log of
softmax wherever both are defined.  Testing output layers with deliberately
extreme inputs, as this module does, is the cheapest insurance a training
pipeline can buy.

Use case 5 -- Temperature-controlled generation.  Temperature is the single
most user-visible number in a generative text system.  Before softmax, the
logits are divided by T, which rescales the distribution without touching
the ranking: the module checks that the argmax token is identical for every
temperature, from 0.01 to 1000.  As T approaches zero the distribution
collapses onto that argmax, which is greedy decoding: deterministic,
focused, and prone to repetition.  As T grows the distribution flattens
toward uniform, which in the limit assigns 1/K to each of K tokens and
produces babble.  Between those limits, T below 1 sharpens and T above 1
flattens, which is why a creative-writing setting might use 0.9 while a
factual question-answering setting might use 0.2.  The module prints full
distributions for seven temperatures, computes the entropy of each, and
samples 300 tokens at three settings so the effect on actual outputs is
visible rather than abstract.  Two cautions from the card travel with the
knob.  First, softmax can be overconfident: if the logits already span a
wide range, even a high temperature may not diversify outputs much, and
calibration should be checked before blaming the knob.  Second, settings
must be documented and pinned for reproducibility: sampling adds randomness
on top of the distribution, and the module shows how fixing the random seed
(42 throughout) makes sampled output exactly repeatable, which is what fair
model comparisons and regression tests require.

Use case 6 -- Gradient health diagnostics.  Training speed is governed by
how much gradient survives each layer, and both functions here have exact,
cheap derivative formulas that make diagnosis possible.  For the sigmoid,
sigma'(x) = sigma(x)(1 - sigma(x)): the module prints this curve and shows
its peak of 0.25 at x = 0, its value of about 0.0066 at x = 5, and its
collapse to roughly 4.5e-5, 2.1e-9 and 9.4e-14 at x = 10, 20 and 30.  A
neuron driven far from zero is called saturated, and a saturated neuron is
nearly frozen: the error signal reaching its weights is scaled by that tiny
factor, which is the classic vanishing-gradient problem.  For softmax the
Jacobian is diag(p) - p p^T, which the module verifies against a
finite-difference Jacobian to within 1e-6.  The formula has a striking
consequence: when the distribution is confident and approaches one-hot, the
Jacobian approaches the zero matrix, because diag(p) and p p^T nearly
cancel.  A model that is already confidently wrong therefore receives
almost no corrective gradient from its own confidence.  The module makes
this concrete with a peaked softmax whose Jacobian has Frobenius norm around
1e-5, four orders of magnitude below that of a uniform distribution.
Monitoring saturation statistics of activations and output distributions
during training is a standard health check, and this module supplies the
numbers and identities needed to reason about them, including the fact that
every row and column of the softmax Jacobian sums to zero.

Use case 7 -- Choosing the head: multi-label sigmoids vs multi-class
softmax.  The two functions answer different questions, and picking the
wrong one is a common architecture bug.  Sigmoid answers K independent
yes/no questions: for each class, is this item a member?  Softmax answers
exactly-one questions: which single class is this item?  An image can carry
the tags "beach", "sunset", and "people" simultaneously, so a multi-label
tagger puts a sigmoid on each logit and thresholds each output separately.
A handwritten digit is exactly one of ten classes, so a classifier puts
softmax over all ten logits and gets a distribution that sums to one.  The
module demonstrates why per-class sigmoids cannot substitute for softmax in
the multi-class setting: applied elementwise to logits [2.0, 0.5, 1.5, 3.0]
they produce values summing to about 3.27, which is not a probability
distribution, and the gap only grows with the number of classes.
Conversely, softmax would be wrong for tags, because forcing the
probabilities of "beach" and "sunset" to compete is exactly the dependency
you do not want.  The loss follows the head: binary cross-entropy per
sigmoid versus cross-entropy on log-softmax.  The card's principle that the
sigmoid is the two-class softmax ties the story together: for two classes
the two constructions coincide numerically, which the module verifies to
about 1e-16, and above two classes they genuinely diverge.  Choosing the
head deliberately, and testing the sum-to-one property as this module does,
catches the bug early.

3. Assumptions
--------------
- Runtime: Python 3.12.16 on a CPU-only Linux sandbox, headless, no network
  access at run time.
- Libraries: numpy 2.1.3 and matplotlib 3.9.2 ONLY (Agg backend), per the
  module brief.  pandas, scipy, scikit-learn and torch are NOT imported.
- The card lists PyTorch under tools; this module implements the identical
  mathematics in pure NumPy so it runs anywhere (torch.softmax and
  torch.log_softmax behave like the stable variants built here).
- All data is synthetic and generated inside this file with seed 42; see
  section 4.  Nothing is downloaded and no external dataset is used.
- Temperature limits: T = 0 and T = infinity are degenerate for division, so
  the limits are demonstrated with T = 0.01 and T = 1000 plus a logarithmic
  sweep in figure 2.  T <= 0 raises ValueError by design.
- Numerics: float64 throughout; exp overflows above about 709, which the
  module demonstrates explicitly instead of hiding.
- Every printed number comes from actual computation at run time; the
  expected values in section 8 are hand-derived from the formulas with the
  stated tolerances, and the module asserts them with PASS/FAIL checks.
- Scope: one logit vector per call, no batching, no autodiff; derivatives
  and Jacobians are verified with central finite differences instead.
- The card's mention of attention masks is covered conceptually in use case
  3 (sigmoid gating); no attention block is implemented in this card.

4. Source Datasets
------------------
All datasets are synthetic, generated by this module, license "generated by
this module, CC0".  The fixed seed is 42: `random.seed(42)` and
`np.random.seed(42)` run at import and in every entry point; the vocabulary
logits use a local `np.random.default_rng(42)` so they are independent of
global draw order.
- DS1 "sigmoid evaluation grid": 401 float64 points, linspace(-10, 10),
  shape (401,).  Deterministic, no RNG.  Code: SigmoidScenario.grid.
- DS2 "toy vocabulary logits": 8 float64 logits drawn from N(0, 3^2) with
  default_rng(42), shape (8,), over the tokens in TOY_VOCAB.  Code:
  toy_vocab_logits().
- DS3 "extreme logit sets": handcrafted constants (1000, 1001, 1002),
  (-1000, -999, -998) and (800, -800, 0), shape (3,) each.  Code:
  SoftmaxStabilityScenario class attributes.
- DS4 "temperature sweep grid": 120 float64 points, geomspace(0.05, 200),
  shape (120,).  Code: Exercise1Solution.run (figure 2).
- DS5 "shift sweep grid": 101 float64 offsets, arange(0, 1001, 10), shape
  (101,).  Code: Exercise2Solution.run (figure 3).
- DS6 "next-token samples": 300 integer token indices per temperature,
  drawn with the pinned global seed 42 after normalization.  Code:
  NextTokenSamplingScenario.run.

5. Working Code
---------------
- ActivationOps: the shared (DRY) numeric core -- sigmoid, naive_sigmoid,
  sigmoid_derivative, log_sigmoid, naive_softmax, stable_softmax,
  softmax_with_temperature, log_softmax, softmax_jacobian, numeric_jacobian,
  entropy -- each with input validation that raises TypeError/ValueError
  with informative messages.
- Scenario (base) + eight scenario classes: happy paths SigmoidScenario,
  SoftmaxScenario, NextTokenSamplingScenario, SigmoidSoftmaxEquivalence;
  edge cases SigmoidSaturationScenario (vanishing gradients),
  SoftmaxStabilityScenario (overflow/underflow NaN vs stable),
  TemperatureExtremesScenario (argmax/uniform limits, one-hot peaked
  softmax), InputValidationScenario (malformed inputs).
- Exercise1Solution / Exercise2Solution / Exercise3Solution implement the
  three exercises and produce all four figures.
- eli5_walkthrough(): plain-language narration with toy numbers.
- main(): runs everything, prints section banners, counts PASS/FAIL checks,
  and summarizes.

6. ELI5 Code Walkthrough
------------------------
The eli5_walkthrough() function narrates the module with toy numbers: the
sigmoid as a dimmer switch (brightness strictly between 0 and 1), the
softmax as sharing one whole cake by wish-scores (every slice positive,
slices summing to exactly one cake), temperature as a knob turned before
sharing (cold gives the cake to the loudest wish, hot makes the slices
equal), and the max-subtraction trick as "always compare to the biggest
wish" so the arithmetic never explodes.

7. Visualization
----------------
Saved into `figures/` (resolved next to this file), dpi=120:
- figures/MATH023_fig1_sigmoid_and_derivative.png -- the sigmoid S-curve
  with its (0, 1) asymptotes, and the derivative with its 0.25 peak and
  finite-difference verification markers.
- figures/MATH023_fig2_softmax_temperatures.png -- next-token probabilities
  of the seeded toy vocabulary at three temperatures, and the top-token
  probability as T sweeps from 0.05 to 200 with the 1/K uniform asymptote.
- figures/MATH023_fig3_stable_vs_naive_softmax.png -- top-class probability
  as the logit offset c grows to 1000 (naive dies above exp(709), stable
  stays constant by shift invariance), and the extreme-logit bar comparison.
- figures/MATH023_fig4_sigmoid_equals_two_class_softmax.png -- sigmoid(z)
  overlaid with softmax([z, 0])[0] markers, and the bar chart showing
  per-class sigmoids on four logits summing to about 3.27 while softmax
  sums to exactly 1.

8. Expected Outcomes
--------------------
All values are printed when the module runs; tolerances are the ones the
module asserts.
- ELI5 walkthrough: sigma(-4) = 0.018, sigma(0) = 0.500, sigma(4) = 0.982;
  softmax([2, 1, 0]) = [0.6652, 0.2447, 0.0900] summing to 1.0; at T = 0.25
  the top slice is about 0.98, at T = 8 the largest slice drops to about
  0.38; naive softmax of [1000, 1001, 1002] prints nan while the stable
  version prints [0.0900, 0.2447, 0.6652].
- Scenario 1 (sigmoid): sigma(0) = 0.5 exactly; sigma(5) = 0.99331; monotone
  curve strictly inside (0, 1); symmetry sigma(-x) = 1 - sigma(x) to
  < 1e-12; analytic derivative matches finite differences to < 1e-8; the
  derivative peaks at exactly 0.25 at x = 0.
- Scenario 2 (softmax): softmax([1, 2, 3]) = [0.09003, 0.24473, 0.66524],
  sum = 1 to < 1e-12; adding -3.2, +5.7 or +1000 to all logits changes
  nothing (< 1e-12); the ranking is identical for T = 0.1, 1, 10; per-class
  sigmoids on the same logits sum to about 2.57; the Jacobian diag(p) - p p^T
  matches finite differences to < 1e-6 and every row sums to 0.
- Edge case A (saturation): sigma'(0) = 0.25; sigma'(5) = 0.0066 (about 2.7%
  of the peak); sigma'(10) = 4.5e-5; sigma'(20) = 2.1e-9; sigma'(30) =
  9.4e-14 -- the gradient has vanished.
- Edge case B (stability): naive softmax returns NaN on all three extreme
  sets; stable softmax returns [0.09003, 0.24473, 0.66524] for the large
  positive set and [1.0, 0.0, 0.0] for (800, -800, 0), always summing to 1;
  log-softmax equals log(softmax) to < 1e-12 in the safe range while
  log(naive softmax) is NaN on extreme logits; log_sigmoid(-800) = -800.0
  exactly while naive log(sigmoid(-800)) = -inf.
- Edge case C (temperature): on [1, 2, 3], T = 0.01 gives max probability
  > 0.999999 (argmax limit); T = 1000 gives max probability about 0.3337
  (within 0.001 of 1/3); entropy rises monotonically with T; softmax of
  [0, 0, 12] puts about 0.999988 on the third class and its Jacobian has
  Frobenius norm about 1.9e-5, i.e. the gradient is dead.
- Scenario 3 (next-token): 300 samples at T = 0.5, 1.0, 3.0 are exactly
  reproducible under seed 42; the argmax token is identical for every
  temperature; entropies satisfy H(0.5) < H(1.0) < H(3.0).
- Scenario 4 (equivalence): max |softmax([z, 0])[0] - sigmoid(z)| is about
  1e-16 (< 1e-12) over z in [-6, 6]; softmax([z1, z2])[0] equals
  sigmoid(z1 - z2) for the tested pairs; per-class sigmoids on 4 logits sum
  to about 3.27.
- Edge case D (validation): a string instead of logits raises TypeError;
  2-D input, empty input, non-finite logits, zero and negative temperature
  raise ValueError; a string temperature raises TypeError.
- Exercises: the four figure files of section 7 exist and are non-blank; the
  summary reports 0 failed checks.

9. Exercises
------------
Exercise 1 -- Curves and knobs.  Plot the sigmoid and its derivative on a
grid from -10 to 10, then plot the softmax of a fixed 8-token logit vector
at several temperatures (for example 0.5, 1.0, 3.0) and the top-token
probability as a function of T.  Hints: use numpy.linspace for the grid; the
derivative peaks at exactly 0.25 at x = 0; for the temperature sweep try a
logarithmic T axis and mark the 1/K uniform asymptote.
Exercise 2 -- Stable versus naive softmax.  Implement both the naive formula
exp(x)/sum(exp(x)) and the max-subtraction version, compare them on logits
around 1000 in magnitude, and compare log(softmax(x)) with a direct
log-softmax.  Hints: numpy overflows above exp(709); use numpy.errstate to
keep the demo tidy; check that the stable version still sums to one and
that shift invariance explains why the trick is legal.
Exercise 3 -- Sigmoid equals two-class softmax.  Verify numerically that
softmax([z, 0])[0] equals sigmoid(z) on a dense grid, and that
softmax([z1, z2])[0] equals sigmoid(z1 - z2).  Hints: compare with a tight
tolerance such as 1e-12; then show that per-class sigmoids on four logits do
not sum to one, which is why multi-class heads feed logits to softmax
rather than to sigmoids.

10. Exercise Solutions
----------------------
Implemented as runnable classes in this same file, per the module brief:
Exercise1Solution (generates figures 1 and 2), Exercise2Solution (figure 3
plus the printed extreme-logit and log-softmax comparisons), and
Exercise3Solution (figure 4 plus the printed equivalence checks).  Running
the module executes all three in order; each can also be instantiated and
run on its own.
"""

# ---------------------------------------------------------------------------
# AI Curriculum Generator, 2025.
# Card MATH-023 "Softmax and Sigmoid Functions": definitions, derivatives,
# numerical stability (max-subtraction, log-sum-exp), temperature scaling,
# and the roles of both functions in classification heads and language
# modeling.  CPU-only, deterministic, numpy + matplotlib only.
# ---------------------------------------------------------------------------

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless rendering; must be set before importing pyplot

import matplotlib.pyplot as plt

# Fixed seed for every random draw in this module (documented in section 4).
MODULE_SEED = 42
# Figures live next to this file, in a dedicated subdirectory.
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
# Toy "vocabulary" for the miniature language-model head.
TOY_VOCAB: Tuple[str, ...] = ("the", "cat", "sat", "on", "mat", "dog", "ran", "a")
# Every figure this module is allowed to write (section 7 of the docstring).
FIGURE_FILES: Tuple[str, ...] = (
    "MATH023_fig1_sigmoid_and_derivative.png",
    "MATH023_fig2_softmax_temperatures.png",
    "MATH023_fig3_stable_vs_naive_softmax.png",
    "MATH023_fig4_sigmoid_equals_two_class_softmax.png",
)


def set_seeds(seed: int = MODULE_SEED) -> None:
    """Pin every RNG the module touches; called at import and in each entry
    point so runs are exactly reproducible."""
    random.seed(seed)
    np.random.seed(seed)


set_seeds()


def section(title: str) -> None:
    """Print a visible section header so console output stays navigable."""
    bar = "=" * 72
    print(f"\n{bar}\n{title}\n{bar}")


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save a matplotlib figure into figures/ at dpi=120, close it, and print
    the saved path.  Keeps figure handling in exactly one place (DRY)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")
    return path


def toy_vocab_logits(seed: int = MODULE_SEED) -> np.ndarray:
    """Logits for the 8-token toy vocabulary, drawn once from N(0, 3^2) with
    the module seed.  A local Generator keeps them independent of the global
    draw order, so the "model head" is identical in every run and every
    figure that uses it."""
    rng = np.random.default_rng(seed)
    return rng.normal(loc=0.0, scale=3.0, size=len(TOY_VOCAB))


class ActivationOps:
    """Shared (DRY) numeric core for the whole module.

    Every scenario and exercise solution calls these static methods instead
    of re-implementing the formulas, so each function has exactly one
    definition to verify and debug.  Jargon is defined where it is first
    used: logits are the unnormalized scores a model produces, and a
    probability distribution is a list of non-negative numbers summing to 1.
    """

    @staticmethod
    def _as_1d_float(logits: Sequence[float] | np.ndarray, name: str = "logits") -> np.ndarray:
        """Validate input and convert it to a finite, non-empty 1-D float
        array.

        Raises TypeError for non-numeric input and ValueError for empty,
        higher-dimensional, or non-finite input -- failures should be loud,
        not silent NaNs.
        """
        if logits is None or isinstance(logits, (str, bytes, dict)):
            raise TypeError(
                f"{name} must be a 1-D sequence of numbers, got {type(logits).__name__}"
            )
        try:
            arr = np.asarray(logits, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must contain only numbers: {exc}") from exc
        if arr.ndim != 1:
            raise ValueError(f"{name} must be a 1-D vector, got shape {arr.shape}")
        if arr.size == 0:
            raise ValueError(f"{name} must not be empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must be finite (no NaN or inf)")
        return arr

    @staticmethod
    def sigmoid(x: float | np.ndarray) -> np.ndarray:
        """Logistic sigmoid, sigma(x) = 1 / (1 + exp(-x)), mapping any real
        number into the open interval (0, 1).

        Built from exp(-|x|), which is always in (0, 1] and can never
        overflow, so the function is safe for extreme inputs; the two
        branches agree with the textbook formula wherever it is computable.
        """
        arr = np.asarray(x, dtype=float)
        e = np.exp(-np.abs(arr))  # never overflows
        return np.where(arr >= 0, 1.0 / (1.0 + e), e / (1.0 + e))

    @staticmethod
    def naive_sigmoid(x: float | np.ndarray) -> np.ndarray:
        """Textbook formula 1 / (1 + exp(-x)) with overflow ignored.  Kept
        only to demonstrate that extreme negative inputs underflow to
        exactly 0.0, which then makes log(0) = -inf."""
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))

    @staticmethod
    def sigmoid_derivative(x: float | np.ndarray) -> np.ndarray:
        """sigma'(x) = sigma(x) (1 - sigma(x)); peaks at exactly 0.25 at
        x = 0 and vanishes for large |x| (saturation)."""
        s = ActivationOps.sigmoid(x)
        return s * (1.0 - s)

    @staticmethod
    def log_sigmoid(x: float | np.ndarray) -> np.ndarray:
        """Numerically stable log(sigma(x)).

        For x >= 0: -log1p(exp(-x)); for x < 0: x - log1p(exp(x)).  Both
        branches only exponentiate non-positive numbers, so nothing
        overflows even for |x| in the thousands.
        """
        arr = np.asarray(x, dtype=float)
        e = np.exp(-np.abs(arr))  # in (0, 1]
        return np.where(arr >= 0, -np.log1p(e), arr - np.log1p(e))

    @staticmethod
    def naive_softmax(logits: Sequence[float] | np.ndarray) -> np.ndarray:
        """Textbook softmax exp(x) / sum(exp(x)).

        Overflows to NaN once any logit exceeds about 709 (float64), and
        underflows to 0/0 = NaN when all logits are very negative.  Warnings
        are suppressed on purpose: the NaNs themselves are the lesson.
        """
        arr = ActivationOps._as_1d_float(logits)
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.exp(arr)
            return e / e.sum()

    @staticmethod
    def stable_softmax(logits: Sequence[float] | np.ndarray) -> np.ndarray:
        """Shift-invariant (stable) softmax.

        Subtracting the maximum logit first bounds every exponent at zero,
        so nothing overflows; because softmax is invariant to adding a
        constant, the result is identical to the naive formula wherever the
        naive one is computable.
        """
        arr = ActivationOps._as_1d_float(logits)
        shifted = arr - arr.max()
        e = np.exp(shifted)
        return e / e.sum()

    @staticmethod
    def softmax_with_temperature(
        logits: Sequence[float] | np.ndarray, temperature: float
    ) -> np.ndarray:
        """softmax(logits / T), the next-token sampling knob.

        T < 1 sharpens the distribution toward the top token, T > 1 flattens
        it toward uniform, and the token ranking never changes.  T <= 0 is
        rejected: division by zero is degenerate, and the T -> 0 limit is
        the argmax, not a probability computation.
        """
        arr = ActivationOps._as_1d_float(logits)
        if temperature is None or isinstance(temperature, (str, bytes, dict, bool)):
            raise TypeError(
                "temperature must be a positive real number, got "
                f"{type(temperature).__name__}"
            )
        if not isinstance(temperature, (int, float, np.integer, np.floating)):
            raise TypeError(
                "temperature must be a positive real number, got "
                f"{type(temperature).__name__}"
            )
        t = float(temperature)
        if not np.isfinite(t) or t <= 0.0:
            raise ValueError(
                "temperature must be positive and finite "
                "(T -> 0 approaches argmax, T -> inf approaches uniform)"
            )
        return ActivationOps.stable_softmax(arr / t)

    @staticmethod
    def log_softmax(logits: Sequence[float] | np.ndarray) -> np.ndarray:
        """Stable log-softmax: x - logsumexp(x), computed as
        x - max(x) - log(sum(exp(x - max(x)))).

        This is what cross-entropy losses should consume: taking log after
        softmax loses precision (or yields -inf) for tiny probabilities.
        """
        arr = ActivationOps._as_1d_float(logits)
        shifted = arr - arr.max()
        return shifted - np.log(np.exp(shifted).sum())

    @staticmethod
    def softmax_jacobian(probs: Sequence[float] | np.ndarray) -> np.ndarray:
        """Jacobian of softmax: J = diag(p) - p p^T, i.e.
        d p_i / d x_j = p_i (delta_ij - p_j).  Every row and column sums to
        zero because the probabilities are constrained to sum to one."""
        p = np.asarray(probs, dtype=float)
        return np.diag(p) - np.outer(p, p)

    @staticmethod
    def numeric_jacobian(
        func: Callable[[np.ndarray], np.ndarray], x: np.ndarray, eps: float = 1e-6
    ) -> np.ndarray:
        """Central finite-difference Jacobian of a vector-valued function,
        used to verify the analytic softmax Jacobian without an autodiff
        engine."""
        base = np.asarray(x, dtype=float)
        n = base.size
        jac = np.zeros((n, n))
        for j in range(n):
            up, dn = base.copy(), base.copy()
            up[j] += eps
            dn[j] -= eps
            jac[:, j] = (np.asarray(func(up)) - np.asarray(func(dn))) / (2.0 * eps)
        return jac

    @staticmethod
    def entropy(probs: Sequence[float] | np.ndarray) -> float:
        """Shannon entropy in nats, -sum p log p: 0 for a one-hot
        distribution, log(K) for uniform over K outcomes.  Measures how flat
        a distribution is, so it quantifies temperature effects."""
        p = np.asarray(probs, dtype=float)
        pos = p[p > 0]
        return float(-np.sum(pos * np.log(pos)))


@dataclass
class Scenario:
    """Base class for every runnable scenario.

    Owns the banner, the PASS/FAIL bookkeeping used by the final summary,
    and the run() contract every subclass fulfils.
    """

    title: str
    checks_run: int = field(default=0, init=False, repr=False)
    failures: List[str] = field(default_factory=list, init=False, repr=False)

    def banner(self) -> None:
        """Print this scenario's section header."""
        section(self.title)

    def check(self, label: str, condition: bool) -> bool:
        """Record one PASS/FAIL check; failures are collected for summary."""
        self.checks_run += 1
        if condition:
            print(f"  [PASS] {label}")
            return True
        self.failures.append(label)
        print(f"  [FAIL] {label}")
        return False

    def run(self) -> None:
        """Execute the scenario; subclasses override this."""
        raise NotImplementedError


@dataclass
class SigmoidScenario(Scenario):
    """Happy path: the sigmoid S-curve, its (0, 1) range, symmetry, and the
    derivative identity sigma'(x) = sigma(x)(1 - sigma(x)) verified against
    central finite differences."""

    grid: np.ndarray = field(default_factory=lambda: np.linspace(-10.0, 10.0, 401))

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        sig = ops.sigmoid(self.grid)
        deriv = ops.sigmoid_derivative(self.grid)
        print("      x     sigma(x)    sigma'(x)   numeric sigma'")
        for x in (-10, -5, -2, -1, 0, 1, 2, 5, 10):
            s = float(ops.sigmoid(x))
            d = float(ops.sigmoid_derivative(x))
            n = float((ops.sigmoid(x + 1e-6) - ops.sigmoid(x - 1e-6)) / 2e-6)
            print(f"  {x:+4d}   {s:9.6f}   {d:10.3e}   {n:10.3e}")
        self.check(
            "outputs stay strictly inside (0, 1) on the whole grid",
            bool((sig > 0).all() and (sig < 1).all()),
        )
        self.check("curve is monotone increasing (the S-curve)", bool(np.all(np.diff(sig) > 0)))
        self.check(
            "symmetry sigma(-x) = 1 - sigma(x) (max dev < 1e-12)",
            float(np.max(np.abs(sig + ops.sigmoid(-self.grid) - 1.0))) < 1e-12,
        )
        num_deriv = (ops.sigmoid(self.grid + 1e-6) - ops.sigmoid(self.grid - 1e-6)) / 2e-6
        self.check(
            "sigma'(x) = sigma(x)(1 - sigma(x)) matches finite differences (< 1e-8)",
            float(np.max(np.abs(deriv - num_deriv))) < 1e-8,
        )
        self.check(
            "derivative peaks at exactly 0.25 at x = 0",
            abs(float(deriv[200]) - 0.25) < 1e-12,
        )


@dataclass
class SoftmaxScenario(Scenario):
    """Happy path: softmax positivity and normalization, shift invariance,
    ranking stability under temperature, the Jacobian diag(p) - p p^T, and
    why per-class sigmoids are the wrong head for multi-class logits."""

    logits: Tuple[float, ...] = (1.0, 2.0, 3.0)

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        z = np.asarray(self.logits, dtype=float)
        p = ops.stable_softmax(z)
        print(f"  logits  = {z.tolist()}")
        print(f"  softmax = [{', '.join(f'{v:.5f}' for v in p)}]")
        print(f"  sum     = {p.sum():.15f}")
        self.check("all probabilities strictly positive", bool((p > 0).all()))
        self.check("probabilities sum to 1 (|sum - 1| < 1e-12)", abs(p.sum() - 1.0) < 1e-12)
        for c in (-3.2, 5.7, 1000.0):
            q = ops.stable_softmax(z + c)
            self.check(
                f"shift invariance: adding {c:+.1f} to every logit changes nothing (< 1e-12)",
                float(np.max(np.abs(q - p))) < 1e-12,
            )
        rank = np.argsort(z)
        ranks_stable = all(
            np.array_equal(np.argsort(ops.softmax_with_temperature(z, t)), rank)
            for t in (0.1, 1.0, 10.0)
        )
        self.check("token ranking identical for T = 0.1, 1 and 10", ranks_stable)
        sig = ops.sigmoid(z)
        print(
            f"  per-class sigmoid on the same logits = "
            f"[{', '.join(f'{v:.4f}' for v in sig)}], sum = {sig.sum():.4f}"
        )
        self.check(
            "per-class sigmoids do NOT sum to 1 (why logits feed softmax, not sigmoid)",
            abs(sig.sum() - 1.0) > 0.1,
        )
        jac = ops.softmax_jacobian(p)
        num_jac = ops.numeric_jacobian(lambda v: ops.stable_softmax(v), z)
        print(f"  Jacobian max deviation vs finite differences = {np.max(np.abs(jac - num_jac)):.2e}")
        self.check(
            "softmax Jacobian diag(p) - p p^T matches finite differences (< 1e-6)",
            float(np.max(np.abs(jac - num_jac))) < 1e-6,
        )
        self.check(
            "every Jacobian row sums to 0 (gradients respect the sum constraint)",
            float(np.max(np.abs(jac.sum(axis=1)))) < 1e-12,
        )


@dataclass
class SigmoidSaturationScenario(Scenario):
    """Edge case: a saturated sigmoid (|x| large) has derivative near zero,
    so the neuron's weights receive almost no learning signal -- the classic
    vanishing-gradient failure mode."""

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        print("      x      sigma(x)      sigma'(x)  fraction of peak (0.25)")
        for x in (0, 2, 5, 10, 20, 30, -30):
            d = float(ops.sigmoid_derivative(x))
            print(
                f"  {x:+4d}   {float(ops.sigmoid(x)):11.9f}   {d:10.3e}   {d / 0.25:12.3e}"
            )
        self.check(
            "derivative at x = 0 is the peak 0.25",
            abs(float(ops.sigmoid_derivative(0.0)) - 0.25) < 1e-12,
        )
        self.check(
            "derivative at |x| = 5 is already below 3% of its peak",
            float(ops.sigmoid_derivative(5.0)) < 0.03 * 0.25,
        )
        self.check(
            "derivative at x = 30 is ~1e-13: the gradient has vanished",
            float(ops.sigmoid_derivative(30.0)) < 1e-12,
        )
        print("  -> a saturated neuron multiplies its incoming gradient by ~1e-13;")
        print("     stacking many such layers is the classic vanishing-gradient failure.")


@dataclass
class SoftmaxStabilityScenario(Scenario):
    """Edge case: naive softmax overflows (large positive logits) or
    underflows to 0/0 (large negative logits) into NaN; the max-subtraction
    version survives.  Also contrasts log(softmax) and log(sigmoid) with the
    stable direct forms."""

    LARGE_LOGITS = (1000.0, 1001.0, 1002.0)
    SMALL_LOGITS = (-1000.0, -999.0, -998.0)
    MIXED_LOGITS = (800.0, -800.0, 0.0)

    @staticmethod
    def _fmt(vec: np.ndarray) -> str:
        """Format a probability vector, printing NaN honestly instead of
        crashing on it."""
        return ", ".join("nan" if np.isnan(v) else f"{v:.4f}" for v in vec)

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        sets = [
            ("large positive", self.LARGE_LOGITS),
            ("large negative", self.SMALL_LOGITS),
            ("mixed extremes", self.MIXED_LOGITS),
        ]
        for name, zs in sets:
            arr = np.asarray(zs, dtype=float)
            naive = ops.naive_softmax(arr)
            stable = ops.stable_softmax(arr)
            print(f"  {name} logits {list(zs)}")
            print(f"    naive  -> [{self._fmt(naive)}]   (sum = {naive.sum():.1f})")
            print(f"    stable -> [{self._fmt(stable)}]   (sum = {stable.sum():.15f})")
            self.check(f"naive softmax on {name} logits produces NaN", bool(np.isnan(naive).any()))
            self.check(
                f"stable softmax on {name} logits is finite and normalized",
                bool(np.isfinite(stable).all()) and abs(stable.sum() - 1.0) < 1e-12,
            )
        safe = np.array([1.0, 2.0, 3.0])
        self.check(
            "log-softmax equals log(softmax) in the safe range (< 1e-12)",
            float(np.max(np.abs(np.log(ops.stable_softmax(safe)) - ops.log_softmax(safe)))) < 1e-12,
        )
        big = np.asarray(self.LARGE_LOGITS, dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            broken = np.log(ops.naive_softmax(big))
        print(f"  log(naive softmax([1000, 1001, 1002])) = {broken.tolist()}  <-- NaN")
        print(
            f"  log_softmax([1000, 1001, 1002])        = "
            f"[{', '.join(f'{v:.4f}' for v in ops.log_softmax(big))}]  <-- finite"
        )
        self.check(
            "only the direct log-softmax survives extreme logits",
            bool(np.isfinite(ops.log_softmax(big)).all()) and bool(np.isnan(broken).all()),
        )
        with np.errstate(over="ignore", divide="ignore"):
            naive_logsig = float(np.log(ops.naive_sigmoid(-800.0)))
        stable_logsig = float(ops.log_sigmoid(-800.0))
        print(f"  naive  log(sigmoid(-800)) = {naive_logsig}  <-- -inf (underflow, then log(0))")
        print(f"  stable log_sigmoid(-800)  = {stable_logsig:.1f}  <-- exact")
        self.check(
            "stable log_sigmoid(-800) equals -800 while the naive path gives -inf",
            abs(stable_logsig + 800.0) < 1e-9 and np.isneginf(naive_logsig),
        )


@dataclass
class TemperatureExtremesScenario(Scenario):
    """Edge case: temperature limits.  T -> 0 collapses softmax onto the
    argmax (one-hot), T -> infinity flattens it to uniform; a very peaked
    softmax is effectively one-hot and its Jacobian is nearly zero, so the
    gradient dies."""

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        z = np.array([1.0, 2.0, 3.0])
        print("  softmax([1, 2, 3]) after dividing the logits by T:")
        print("       T      p(cls 1)   p(cls 2)   p(cls 3)   entropy (nats)")
        for t in (0.01, 0.5, 1.0, 2.0, 5.0, 100.0, 1000.0):
            p = ops.softmax_with_temperature(z, t)
            print(
                f"  {t:7.2f}   {p[0]:9.6f}  {p[1]:9.6f}  {p[2]:9.6f}   {ops.entropy(p):10.6f}"
            )
        p_cold = ops.softmax_with_temperature(z, 0.01)
        p_hot = ops.softmax_with_temperature(z, 1000.0)
        self.check(
            "T -> 0 (here 0.01) approaches one-hot argmax (max p > 0.999999)",
            float(p_cold.max()) > 0.999999,
        )
        self.check(
            "T -> inf (here 1000) approaches uniform (max p within 0.001 of 1/3)",
            abs(float(p_hot.max()) - 1.0 / 3.0) < 1e-3,
        )
        ts = (0.01, 0.5, 1.0, 2.0, 5.0, 100.0, 1000.0)
        ents = [float(ops.entropy(ops.softmax_with_temperature(z, t))) for t in ts]
        self.check(
            "entropy increases monotonically with temperature",
            all(e2 > e1 for e1, e2 in zip(ents, ents[1:])),
        )
        peaked = ops.stable_softmax(np.array([0.0, 0.0, 12.0]))
        print(
            f"  very peaked logits [0, 0, 12] -> "
            f"[{', '.join(f'{v:.7f}' for v in peaked)}]  (near one-hot)"
        )
        jac_norm = float(np.linalg.norm(ops.softmax_jacobian(peaked)))
        print(f"  Jacobian Frobenius norm of the peaked distribution = {jac_norm:.3e}"
              " (uniform 3-class would be ~0.47)")
        self.check(
            "peaked softmax is effectively one-hot (top p > 1 - 2e-5)",
            float(peaked.max()) > 1.0 - 2e-5,
        )
        self.check(
            "one-hot output kills the gradient (Jacobian norm < 1e-4)",
            jac_norm < 1e-4,
        )


@dataclass
class NextTokenSamplingScenario(Scenario):
    """Happy path: a miniature language-model head.  Toy-vocabulary logits
    are normalized with temperature-softmax and sampled with a pinned seed,
    so the whole next-token pipeline is exactly reproducible."""

    sample_size: int = 300

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        logits = toy_vocab_logits()
        print("  toy vocabulary and its seeded logits from the model head:")
        for tok, z in zip(TOY_VOCAB, logits):
            print(f"    {tok:>4s}  {z:+.4f}")
        top = int(np.argmax(logits))
        for t in (0.5, 1.0, 3.0):
            p = ops.softmax_with_temperature(logits, t)
            np.random.seed(MODULE_SEED)  # pinned per loop: sampling is reproducible
            draws = np.random.choice(len(TOY_VOCAB), size=self.sample_size, p=p)
            counts = np.bincount(draws, minlength=len(TOY_VOCAB))
            distinct = int((counts > 0).sum())
            print(
                f"  T = {t:.1f}: top token '{TOY_VOCAB[top]}' (p = {p[top]:.3f}), "
                f"entropy = {ops.entropy(p):.3f} nats, "
                f"distinct tokens drawn = {distinct}/{len(TOY_VOCAB)}"
            )
        self.check(
            "argmax token is the same for every temperature (ranking is preserved)",
            all(
                int(np.argmax(ops.softmax_with_temperature(logits, t))) == top
                for t in (0.5, 1.0, 3.0, 50.0)
            ),
        )
        self.check(
            "probabilities sum to 1 at every temperature",
            all(
                abs(ops.softmax_with_temperature(logits, t).sum() - 1.0) < 1e-12
                for t in (0.5, 1.0, 3.0)
            ),
        )
        print(f"  (all sampling uses pinned seed {MODULE_SEED}; re-running reproduces"
              " the counts exactly)")


@dataclass
class SigmoidSoftmaxEquivalence(Scenario):
    """Happy path + theory: the sigmoid is exactly the two-class softmax
    (softmax([z1, z2])[0] = sigmoid(z1 - z2)), and per-class sigmoids are not
    a distribution once there are more than two classes."""

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        grid = np.linspace(-6.0, 6.0, 25)
        # one softmax call per row keeps the 1-D vector contract of stable_softmax
        two_class = np.array([float(ops.stable_softmax(np.array([z, 0.0]))[0]) for z in grid])
        diff = float(np.max(np.abs(two_class - ops.sigmoid(grid))))
        print(f"  max |softmax([z, 0])[0] - sigmoid(z)| over z in [-6, 6] = {diff:.2e}")
        self.check("sigmoid equals the 2-class softmax numerically (< 1e-12)", diff < 1e-12)
        for z1, z2 in ((3.0, 1.0), (-2.0, 0.5), (7.0, -7.0)):
            lhs = float(ops.stable_softmax(np.array([z1, z2]))[0])
            rhs = float(ops.sigmoid(z1 - z2))
            self.check(
                f"softmax([{z1:g}, {z2:g}])[0] = sigmoid({z1:g} - {z2:g})"
                f" ({lhs:.6f} vs {rhs:.6f})",
                abs(lhs - rhs) < 1e-12,
            )
        four = np.array([2.0, 0.5, 1.5, 3.0])
        sig_sum = float(ops.sigmoid(four).sum())
        print(f"  per-class sigmoid on 4 logits sums to {sig_sum:.4f}"
              " (softmax would give exactly 1)")
        self.check("per-class sigmoids are not a distribution for K > 2",
                   abs(sig_sum - 1.0) > 1.0)


@dataclass
class InputValidationScenario(Scenario):
    """Edge case: malformed inputs must raise clear TypeError/ValueError
    messages instead of silently producing garbage numbers."""

    def run(self) -> None:
        cases: List[Tuple[str, object, type]] = [
            ("a string instead of logits",
             lambda: ActivationOps.stable_softmax("not-a-list"), TypeError),
            ("2-D input where a vector is required",
             lambda: ActivationOps.stable_softmax([[1.0, 2.0], [3.0, 4.0]]), ValueError),
            ("an empty logit vector",
             lambda: ActivationOps.stable_softmax([]), ValueError),
            ("non-finite logits (inf)",
             lambda: ActivationOps.stable_softmax([1.0, np.inf, 2.0]), ValueError),
            ("zero temperature (degenerate division)",
             lambda: ActivationOps.softmax_with_temperature([1.0, 2.0], 0.0), ValueError),
            ("negative temperature",
             lambda: ActivationOps.softmax_with_temperature([1.0, 2.0], -1.0), ValueError),
            ("a string temperature",
             lambda: ActivationOps.softmax_with_temperature([1.0, 2.0], "hot"), TypeError),
        ]
        for label, call, expected in cases:
            try:
                call()
            except expected as exc:
                print(f"  [PASS] {label} -> {type(exc).__name__}: {exc}")
                self.checks_run += 1
            except Exception as exc:  # a different exception is itself a failure
                self.check(f"{label} raised {type(exc).__name__}"
                           f" (wanted {expected.__name__})", False)
            else:
                self.check(f"{label} did not raise (wanted {expected.__name__})", False)


def eli5_walkthrough() -> None:
    """Narrate sigmoid and softmax with toy numbers, as if to a 5-year-old.

    A dimmer switch explains the sigmoid, sharing one cake explains the
    softmax, a temperature knob explains sharpening and flattening, and
    "always compare to the biggest wish" explains the max-subtraction
    stability trick.
    """
    set_seeds()
    ops = ActivationOps
    section("ELI5 Walkthrough: dimmer switches, cake, and a temperature knob")
    print("The sigmoid is a dimmer switch: any knob position becomes a brightness")
    print("strictly between 0 (off) and 1 (on).")
    for x in (-4.0, -1.0, 0.0, 1.0, 4.0):
        print(f"  knob at {x:+.0f} -> brightness {float(ops.sigmoid(x)):.3f}")
    print("The middle is steep (0 maps to 0.5) but the ends are flat: the switch")
    print("'saturates', and pushing harder barely changes the light.")
    print()
    print("The softmax shares one whole cake between friends according to their")
    print("wish-scores (logits): every slice is positive and all slices together")
    print("are exactly one cake.")
    wishes = np.array([2.0, 1.0, 0.0])
    slices_ = ops.stable_softmax(wishes)
    for w, s in zip(wishes, slices_):
        print(f"  wish {w:+.0f} -> slice {s:.4f}")
    print(f"  the slices add up to {slices_.sum():.1f} cake - always exactly one.")
    print()
    print("Temperature is a knob we turn BEFORE sharing the cake. Cold (T < 1)")
    print("gives almost the whole cake to the biggest wish; hot (T > 1) makes the")
    print("slices almost equal.")
    for t in (0.25, 1.0, 8.0):
        p = ops.softmax_with_temperature(wishes, t)
        print(f"  T = {t:>4.2f}: slices [{', '.join(f'{v:.3f}' for v in p)}]")
    print()
    print("Huge wishes can make the arithmetic explode, because exp(1000) is too")
    print("big for a computer. The fix: subtract the biggest wish first, so the")
    print("largest exponent becomes exp(0) = 1 and nothing explodes. Sharing is")
    print("unchanged, because only the differences between wishes matter.")
    big = np.array([1000.0, 1001.0, 1002.0])
    with np.errstate(over="ignore", invalid="ignore"):
        broken = ops.naive_softmax(big)
    print(f"  naive sharing of [1000, 1001, 1002] -> {broken.tolist()}  (ouch: not a number)")
    print(f"  stable sharing of the same wishes    -> "
          f"[{', '.join(f'{v:.3f}' for v in ops.stable_softmax(big))}]  (a real cake!)")


@dataclass
class Exercise1Solution(Scenario):
    """Solution to Exercise 1: plot the sigmoid with its derivative and the
    softmax of a fixed logit vector at several temperatures (figures 1-2)."""

    temperatures: Tuple[float, ...] = (0.5, 1.0, 3.0)

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        # ---- figure 1: the sigmoid and its derivative -------------------
        grid = np.linspace(-10.0, 10.0, 401)
        sig = ops.sigmoid(grid)
        deriv = ops.sigmoid_derivative(grid)
        num_deriv = (ops.sigmoid(grid + 1e-6) - ops.sigmoid(grid - 1e-6)) / 2e-6
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        axes[0].plot(grid, sig, color="tab:blue", lw=2, label="sigma(x)")
        axes[0].axhline(0.0, color="gray", lw=0.8, ls=":", label="limits 0 and 1")
        axes[0].axhline(1.0, color="gray", lw=0.8, ls=":")
        axes[0].axhline(0.5, color="gray", lw=0.8, ls="--")
        axes[0].set_xlabel("input x")
        axes[0].set_ylabel("sigma(x)")
        axes[0].set_title("Sigmoid: S-curve squashing reals into (0, 1)")
        axes[0].legend(fontsize=8)
        axes[1].plot(grid, deriv, color="tab:red", lw=2,
                     label="sigma'(x) = sigma(x)(1 - sigma(x))")
        axes[1].plot(grid[::20], num_deriv[::20], "o", ms=4, color="k",
                     label="finite-difference check")
        axes[1].axhline(0.25, color="gray", lw=0.8, ls="--", label="peak 0.25 at x = 0")
        axes[1].set_xlabel("input x")
        axes[1].set_ylabel("slope sigma'(x)")
        axes[1].set_title("Sigmoid derivative: 0.25 at 0, ~0 when saturated")
        axes[1].legend(fontsize=8)
        save_figure(fig, FIGURE_FILES[0])
        print("  figure 1 shows the S-curve and the derivative that vanishes for |x| large")
        # ---- figure 2: softmax at several temperatures ------------------
        logits = toy_vocab_logits()
        k = len(TOY_VOCAB)
        xs = np.arange(k)
        n_t = len(self.temperatures)
        width = 0.8 / n_t
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
        for i, t in enumerate(self.temperatures):
            p = ops.softmax_with_temperature(logits, t)
            centers = xs - 0.4 + width * (i + 0.5)
            axes[0].bar(centers, p, width=width, label=f"T = {t:g}")
        axes[0].set_xticks(xs)
        axes[0].set_xticklabels(TOY_VOCAB, rotation=30)
        axes[0].set_xlabel("toy vocabulary token")
        axes[0].set_ylabel("next-token probability")
        axes[0].set_title("Next-token softmax at three temperatures")
        axes[0].legend(fontsize=8)
        sweep = np.geomspace(0.05, 200.0, 120)
        maxp = [float(ops.softmax_with_temperature(logits, t).max()) for t in sweep]
        axes[1].semilogx(sweep, maxp, color="tab:purple", lw=2, label="top-token probability")
        axes[1].axhline(1.0 / k, color="tab:green", ls="--",
                        label=f"uniform limit 1/K = {1.0 / k:.3f}")
        axes[1].axhline(1.0, color="tab:red", ls=":", label="argmax limit (T -> 0)")
        axes[1].set_xlabel("temperature T (log scale)")
        axes[1].set_ylabel("probability of the top token")
        axes[1].set_title("Sharpness knob: T < 1 sharper, T > 1 flatter")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].legend(fontsize=8, loc="center right")
        save_figure(fig, FIGURE_FILES[1])
        print("  figure 2 shows low T concentrating mass and high T flattening toward 1/8")


@dataclass
class Exercise2Solution(Scenario):
    """Solution to Exercise 2: stable vs naive softmax on extreme logits,
    plus the log-softmax stability check (figure 3)."""

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        # Sweep logits [c, c+1, c+2]: the naive formula dies above exp(709)
        # while the stable one is constant by shift invariance.
        cs = np.arange(0.0, 1001.0, 10.0)
        naive_top = np.array(
            [float(ops.naive_softmax(np.array([c, c + 1.0, c + 2.0]))[2]) for c in cs]
        )
        stable_top = np.array(
            [float(ops.stable_softmax(np.array([c, c + 1.0, c + 2.0]))[2]) for c in cs]
        )
        n_broken = int(np.isnan(naive_top).sum())
        print("  sweep: logits [c, c+1, c+2] for c = 0 .. 1000 in steps of 10")
        print(f"  naive top-class probability : NaN for {n_broken}/{cs.size} sweep points")
        print(f"  stable top-class probability: constant {stable_top[0]:.5f} (shift invariance)")
        self.check("naive softmax breaks on large logits (NaN appears)", n_broken > 0)
        self.check(
            "stable softmax is finite and constant across the whole sweep",
            bool(np.isfinite(stable_top).all())
            and float(np.max(stable_top) - np.min(stable_top)) < 1e-12,
        )
        extreme = np.array([1000.0, 1001.0, 1002.0])
        naive = ops.naive_softmax(extreme)
        stable = ops.stable_softmax(extreme)
        self.check(
            "stable softmax still normalizes on extreme logits",
            abs(stable.sum() - 1.0) < 1e-12,
        )
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
        axes[0].plot(cs, stable_top, color="tab:blue", lw=2,
                     label="stable softmax (max-subtraction)")
        axes[0].plot(cs, naive_top, color="tab:red", lw=2, ls="--", label="naive softmax")
        axes[0].axvline(709.0, color="gray", ls=":", lw=1)
        axes[0].annotate("exp(709) overflows float64", xy=(709.0, 0.5),
                         xytext=(480.0, 0.35), fontsize=8,
                         arrowprops=dict(arrowstyle="->", lw=0.8))
        axes[0].set_xlabel("logit offset c in [c, c+1, c+2]")
        axes[0].set_ylabel("probability of the top class")
        axes[0].set_title("Naive softmax dies above exp(709); stable never does")
        axes[0].set_ylim(0.0, 1.0)
        axes[0].legend(fontsize=8)
        idx = np.arange(3)
        axes[1].bar(idx - 0.2, np.nan_to_num(stable), width=0.4,
                    color="tab:blue", label="stable softmax")
        axes[1].bar(idx + 0.2, np.nan_to_num(naive), width=0.4,
                    color="tab:red", label="naive softmax (NaN)")
        for j in idx:
            if np.isnan(naive[j]):
                axes[1].text(j + 0.2, 0.03, "NaN", ha="center", color="tab:red",
                             fontsize=9, rotation=90)
        axes[1].set_xticks(idx)
        axes[1].set_xticklabels(["1000", "1001", "1002"])
        axes[1].set_xlabel("logit value")
        axes[1].set_ylabel("probability")
        axes[1].set_title("Logits near 1000: stable survives, naive returns NaN")
        axes[1].legend(fontsize=8)
        save_figure(fig, FIGURE_FILES[2])
        print("  figure 3 shows the overflow cliff and the stable distribution beside it")


@dataclass
class Exercise3Solution(Scenario):
    """Solution to Exercise 3: verify numerically that the sigmoid is the
    two-class softmax, and that per-class sigmoids do not form a
    distribution for more classes (figure 4)."""

    def run(self) -> None:
        set_seeds()
        ops = ActivationOps
        dense = np.linspace(-8.0, 8.0, 321)
        # one softmax call per row keeps the 1-D vector contract of stable_softmax
        two_class = np.array([float(ops.stable_softmax(np.array([z, 0.0]))[0]) for z in dense])
        diff = float(np.max(np.abs(two_class - ops.sigmoid(dense))))
        self.check("sigmoid(z) == softmax([z, 0])[0] on a dense grid (< 1e-12)",
                   diff < 1e-12)
        print(f"  max |softmax([z, 0])[0] - sigmoid(z)| for z in [-8, 8] = {diff:.2e}")
        four = np.array([2.0, 0.5, 1.5, 3.0])
        sig = ops.sigmoid(four)
        p = ops.stable_softmax(four)
        print(f"  4-class logits {four.tolist()}")
        print(f"    per-class sigmoid: [{', '.join(f'{v:.4f}' for v in sig)}]"
              f"  sum = {sig.sum():.4f}  (NOT a distribution)")
        print(f"    softmax:           [{', '.join(f'{v:.4f}' for v in p)}]"
              f"  sum = {p.sum():.4f}")
        self.check("per-class sigmoid outputs sum to ~3.27, not 1",
                   abs(sig.sum() - 1.0) > 1.0)
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
        axes[0].plot(dense, ops.sigmoid(dense), color="tab:blue", lw=2, label="sigmoid(z)")
        axes[0].plot(dense[::16], two_class[::16], "o", ms=5, color="tab:orange",
                     label="softmax([z, 0])[0]")
        axes[0].set_xlabel("logit z")
        axes[0].set_ylabel("probability of class 1")
        axes[0].set_title("Sigmoid IS the two-class softmax (equal to ~1e-16)")
        axes[0].legend(fontsize=8)
        idx = np.arange(4)
        axes[1].bar(idx - 0.2, sig, width=0.4, color="tab:red",
                    label=f"per-class sigmoid (sums to {sig.sum():.2f})")
        axes[1].bar(idx + 0.2, p, width=0.4, color="tab:blue",
                    label="softmax (sums to 1.00)")
        axes[1].axhline(1.0, color="gray", ls="--", lw=1)
        axes[1].set_xticks(idx)
        axes[1].set_xticklabels(["logit 2.0", "logit 0.5", "logit 1.5", "logit 3.0"],
                                fontsize=8)
        axes[1].set_xlabel("class (4 toy classes)")
        axes[1].set_ylabel("output value")
        axes[1].set_title("Why logits feed softmax, not sigmoid, for multi-class")
        axes[1].legend(fontsize=8)
        save_figure(fig, FIGURE_FILES[3])
        print("  figure 4 overlays the identical curves and the sum-to-one contrast")


def main() -> None:
    """Driver: run the ELI5 walkthrough, all scenarios, all exercise
    solutions, save the four figures, and print a PASS/FAIL summary."""
    set_seeds()
    section("MATH-023: Softmax and Sigmoid Functions")
    print("  A single-file tour: definitions, derivatives, numerical stability,")
    print("  temperature, and the language-model connection. Seed = 42 everywhere.")
    eli5_walkthrough()
    scenarios: List[Scenario] = [
        SigmoidScenario("Scenario 1 - Sigmoid: the S-curve and its derivative"),
        SoftmaxScenario("Scenario 2 - Softmax: normalization, shift invariance, Jacobian"),
        SigmoidSaturationScenario("Edge case A - Sigmoid saturation and vanishing gradients"),
        SoftmaxStabilityScenario("Edge case B - Naive softmax overflow/underflow vs stable"),
        TemperatureExtremesScenario("Edge case C - Temperature limits and peaked one-hot softmax"),
        NextTokenSamplingScenario("Scenario 3 - Next-token sampling with temperature"),
        SigmoidSoftmaxEquivalence("Scenario 4 - Sigmoid is the two-class softmax"),
        InputValidationScenario("Edge case D - Malformed inputs raise clear errors"),
    ]
    exercises: List[Scenario] = [
        Exercise1Solution("Exercise 1 solution - curves and temperatures (figures 1-2)"),
        Exercise2Solution("Exercise 2 solution - stable vs naive softmax (figure 3)"),
        Exercise3Solution("Exercise 3 solution - sigmoid equals 2-class softmax (figure 4)"),
    ]
    for sc in scenarios:
        sc.banner()
        sc.run()
    for ex in exercises:
        ex.banner()
        ex.run()
    everything = scenarios + exercises
    section("Summary")
    total = sum(sc.checks_run for sc in everything)
    failed = sum(len(sc.failures) for sc in everything)
    print(f"  checks run: {total}, failed: {failed}")
    if failed:
        print("  FAILED checks:")
        for sc in everything:
            for f in sc.failures:
                print(f"    - [{sc.title}] {f}")
    else:
        print("  all checks passed")
    print("  figures written:")
    for name in FIGURE_FILES:
        print(f"    figures/{name}")


if __name__ == "__main__":
    main()
