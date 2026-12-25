"""MATH-006 - Probability: Random Variables, Distributions, Expectation, and Variance
===================================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


Self-contained learning module for card MATH-006 of the 37-card AI curriculum. The card
JSON (scripts/cards/MATH-006.json) is the source of truth for scope: random variables,
probability distributions (Bernoulli, categorical, Gaussian), expectation, variance,
standard deviation, sampling, the law of large numbers, independence, and categorical
sampling as the basis of temperature/top-k/top-p decoding.
Run:  python3 MATH-006_probability_distributions.py

1. Concept Summary (ELI5)
-------------------------
Imagine a jar with 10 candies: 1 red, 2 green, and 7 blue. Before you look, the color you
will draw is a random variable: you cannot know it in advance, but you can know the
chances - 1/10 red, 2/10 green, 7/10 blue - and those chances are never negative and
always add up to exactly 1 (the whole jar). That list of chances is a probability
distribution, and sampling means closing your eyes and picking a candy according to it.
If you drew many, many times and counted, the shares of each color would settle toward
the true mix - that is the law of large numbers - and the average value you would score
per draw in the long run is the expectation, with the variance measuring how spread out
the values are around it. A language model keeps exactly such a jar for the next word,
one slot per vocabulary token, and sampling from that jar is how it writes text.

2. Use Cases
------------
Use case 1: Understanding next-token distributions.
When a language model predicts the next token it does not commit to a single word: it outputs a
categorical distribution, one probability for every token in the vocabulary. Reading that
distribution is the first skill this card builds. Probabilities are nonnegative and sum to one,
so the vector is a complete budget of belief: the argmax token is the top guess, and the
remaining mass describes the alternatives the model considered. This module builds exactly
such a vector from six synthetic logits (seed 42), prints it next to the vocabulary, checks
that it sums to one, and reports the most likely token. The same inspection routine applies
to real models: dump the softmax output for a context and compare token ranks. The module
also computes the expectation and variance of the token-index random variable -
pedagogically, to show that any distribution inherits the same summary tools; practically,
because aggregate statistics over token ids appear in analysis code. Understanding that the
model's belief is a full distribution rather than a single answer is the prerequisite for
interpreting cross-entropy and perplexity in later cards: both scores compare a target token
against the probability the model assigned to it, so the numbers only make sense once you
can read the distribution itself. Every debugging session about why the model produced a
weird token starts by looking at this vector, its argmax, and its tail.

Use case 2: Implementing sampling in generation.
Generation means turning a probability vector into a sequence of concrete choices, and the
card's method shows how little machinery that needs. The from-scratch sampler follows four
steps: normalize the probability vector; compute the cumulative distribution, a staircase of
running totals; draw one uniform random number between 0 and 1; return the first index
whose cumulative probability exceeds that draw. A draw of 0.62 against the staircase 0.1,
0.3, 1.0 lands on the third step, so index 2 comes back. This module implements those
steps once in a shared function and reuses it everywhere: the next-token scenario, the
decoding demo, the exercises, and the ELI5 candy jar. It then verifies the implementation
against np.random.choice, because two samplers targeting the same distribution should
agree: ten thousand draws from both produce empirical frequencies that match each other and
the true probabilities within the card's ±0.02 tolerance. The same skeleton scales to real
generation loops - after each sampled token is appended to the context, the model
recomputes the distribution and the sampler runs again - and it is the piece you rewrite
for greedy decoding (take the argmax instead of sampling), beam search, or a different
random number generator. Because the sampler consumes a plain probability vector, it is
also the natural unit to test: fixed seeds make every draw reproducible, and the frequency
check catches silent bugs such as a forgotten normalization that would quietly skew every
generation.

Use case 3: Computing expected loss.
Training and evaluation scores are expectations in disguise. The expected loss on a data
distribution is the probability-weighted average of per-example losses, and the number
reported after an epoch is a Monte Carlo estimate of it: the empirical average over a
finite sample. This module makes that connection concrete by computing the expectation of
a categorical random variable analytically - sum each outcome value times its probability
- and then estimating the same quantity by drawing ten thousand samples and averaging. The
law of large numbers guarantees the estimate converges, and the module prints both numbers
side by side with a tolerance, so you can see how a finite sample sizes up against the
analytic value. The same reasoning explains why larger batches give steadier gradient
updates: the variance of a sample average shrinks like one over the sample size, so
averaging over more examples trades compute for a tighter estimate of the expected loss.
Once this is familiar, cross-entropy in a later card stops being a formula to memorize: it
is the expected negative log probability the model assigned to the correct token, and
perplexity is a monotone transform of it. Misreading sample noise as signal - trusting a
loss difference smaller than the sampling tolerance - is the classic mistake that the
card's rule about reporting sample sizes next to empirical frequencies exists to prevent.

Use case 4: Temperature, top-k, and top-p decoding.
The generation knobs you meet in every LLM demo are reweightings of the same categorical
distribution, and sampling is what makes them work. Temperature divides the logits by a
scalar before the softmax: a temperature of 0.5 sharpens the distribution toward the argmax
token (in this module's example the top token rises from about 0.377 to about 0.501), while
a temperature of 2.0 flattens it (the top token falls to about 0.280). Top-k keeps only the
k most probable tokens and zeroes the rest; top-p (nucleus) keeps the smallest set of most
probable tokens whose cumulative probability reaches p, then renormalizes. Every one of
these transforms ends with a valid probability vector, so the identical from-scratch
categorical sampler draws the token - that is what the card means by sampling being the
basis of temperature, top-k, and top-p decoding. The knobs matter because text quality
depends on the shape of the tail: low temperature repeats safe phrasings, high temperature
invites rare tokens and errors, and the truncation families trade diversity for
reliability. The module's decoding scenario prints the reshaped distributions next to the
sampled token so the effect of each knob is visible as a change in probabilities rather
than an unexplained parameter value. Tuning these settings is far easier once you can
predict the distribution they will produce before sampling from it.

Use case 5: Matching distributions to phenomena.
Choosing the right distribution for a random quantity is a modeling decision, and the card
names the three workhorses. Bernoulli(p) covers binary events: whether one classifier
prediction is correct, whether one email is spam, whether a user clicks. Its expectation is
p and its variance is p(1-p), maximized at p = 0.5 - a fact the module verifies empirically
with ten thousand draws. The categorical distribution covers multi-class outcomes with more
than two options: which token comes next, which of six tokens the model samples, which
label an image gets. The Gaussian covers continuous noise: sensor readings, measurement
error, weight initialization values. The module's gallery scenario defines each of the
three, computes expectation and variance analytically, then estimates both from samples -
a sanity-check loop you can reuse whenever you fit a distribution to data: propose,
compute moments, compare with empirical moments. The same loop in reverse diagnoses
misfits: a binary accuracy experiment analyzed with a Gaussian variance, or a bounded
score treated as unbounded, produces nonsense tolerances. The rule of thumb this card
teaches is to count the outcomes first. Two outcomes means Bernoulli, finitely many means
categorical, unbounded continuous measurements usually mean Gaussian. Vocabulary size is
exactly why language models need the categorical: with tens of thousands of possible next
tokens, the binary and Gaussian tools simply do not fit.

Use case 6: Verifying stochastic code with the law of large numbers.
Any code that samples is code that can be wrong in ways a single run never reveals, and the
card's workflow turns the law of large numbers into a test: define the probability vector,
draw many samples, compute empirical frequencies, compare with the true probabilities.
With ten thousand draws and the card's example vector (0.1, 0.2, 0.7), empirical
frequencies land within about ±0.01 of the truth, so the module uses a ±0.02 tolerance: a
correct sampler produces frequencies inside that band, while one that ignores the
distribution - always returning the argmax, or sampling indices uniformly - fails
immediately. This is exactly how the module verifies its own from-scratch sampler against
np.random.choice: two independent ten-thousand draw runs whose frequency vectors agree with
each other and with the target within tolerance. The same pattern scales outward:
verifying a data loader's shuffling, a simulation's noise model, an augmentation pipeline,
or an evaluation sampler all reduce to comparing empirical statistics with their intended
distributions at a stated sample size. Two rules make the check honest. First, report the
sample size next to every empirical frequency: ±0.02 at ten thousand draws is a claim about
that n, not a universal bound. Second, fix the seed so the verification is reproducible.
The module prints PASS/FAIL lines for each check, so the transcript doubles as a test log
you can paste into a review or a notebook.

Use case 7: Reporting uncertainty honestly.
The card's pitfalls all become reporting errors if they reach a results table, so the
module walks each one as an edge case. Variance is in squared units: a die's variance is
35/12, about 2.917 square-pips, while the standard deviation, about 1.708 pips, is the
number you quote as the typical spread - reporting 2.917 as a spread overstates it by
about 71 percent. Small samples make the confusion worse, because a five-roll variance
estimate of a die can be almost anything; the estimate only stabilizes as draws accumulate.
Seed hygiene has two sides: within one experiment a fixed seed gives reproducibility, but
two "independent" experiments that reuse the same seed are clones - the module shows two
seed-42 arms agreeing on every single draw, while a seed-1337 arm agrees on about 54
percent of draws, exactly the sum of squared probabilities, which is what true independence
predicts. Float32 storage rounds probabilities by about 1e-8: the exact sum of the stored
values for (0.1, 0.2, 0.7) is 0.9999999925, and a softmax cast to float32 sums to
1.0000000093, uncomfortably close to NumPy's 1.49e-8 rejection threshold for probability
vectors. The fix is explicit renormalization in float64 before sampling. The habit to
keep: state units, sample sizes, seeds, and precision next to any empirical number you
report.

3. Assumptions
--------------
- Runtime (verified for this sandbox): Python 3.12.16, Linux, CPU-only, no network at run
time; numpy 2.1.3, matplotlib 3.9.2 (Agg); live versions printed at start. Nothing beyond
numpy, matplotlib and the standard library is used.
- The module writes ONLY into ./figures/ next to this file; consecutive runs produce
identical output and leave no other files behind.
- Fixed seeds: 42 (primary, matching the card's seed-42 next-token note) and 1337 for the
second arm of the seed-reuse demo; set at import and re-set in main().
- Interpretation (card lists NumPy AND PyTorch as tools): the sampling steps are
implemented with NumPy only; the algorithm is library-agnostic (any object with .random()
works) and np.random.choice is the verification reference.
- Interpretation: token indices 0..k-1 double as the numeric outcome values when
demonstrating expectation/variance for next-token prediction (E[token id] is a teaching
device; real token ids are arbitrary symbols).
- Interpretation: temperature, top-k and top-p are implemented minimally (softmax with
temperature, top-k mask, nucleus cutoff) because the card names categorical sampling as
their basis; full decoding loops are out of scope.
- Stochastic tolerances: empirical frequencies within ±0.02 of the true probabilities at
n = 10,000 (the card exercise tolerance); sample means within ±0.02 unless a scenario
prints a wider band; variances within the section 8 tolerances.

4. Source Datasets
------------------
All datasets are synthetic, generated by this module with fixed seeds, licensed CC0
(generated by this module). Nothing is downloaded; every figure derives from them.

Dataset A "next-token example" (the card note's seed-42 example): origin numpy
default_rng(42).normal(size=6) gives 6 logits, softmax at temperature 1.0 gives the
probability vector; generation code next_token_logits() / next_token_probabilities() below;
size 6 tokens; schema: vocab = NEXT_TOKEN_VOCAB (tuple[str, 6]); logits float64[6] =
[0.3047, -1.0400, 0.7505, 0.9406, -1.9510, -1.3022]; probabilities float64[6] = [0.1994,
0.0520, 0.3113, 0.3765, 0.0209, 0.0400] (sums to 1 within 1e-16; argmax index 3 = "table").

Dataset B "card probability vector": the (0.1, 0.2, 0.7) vector from the card's workflow
example; module constant CARD_PROBS; size 3 outcomes; schema float[3].

Dataset C "candy jar" (ELI5): counts (1, 2, 7), normalized to (0.1, 0.2, 0.7) - the same
distribution as Dataset B, used by eli5_walkthrough(); size 3 outcomes.

Dataset D "Gaussian noise": default_rng(42).normal(0.0, 1.0, 10_000); used by
DistributionGalleryScenario and save_fig3; size 10,000 floats.

5. Working Code
---------------
- normalize_probabilities / cumulative_distribution / first_index_exceeding /
categorical_sample_many / categorical_sample_scratch: the card's method "Categorical
sampling" from scratch (normalize -> cumulative -> uniform draw -> first index whose
cumulative probability exceeds the draw), implemented once, reused everywhere (DRY).
- softmax_with_temperature / top_k_filter / top_p_filter: the decoding transforms that
reshape a distribution before sampling.
- CategoricalDistribution (dataclass): validated distribution object with expectation(),
variance(), std_dev(), sampling, empirical_frequencies(), describe(); raises
TypeError/ValueError with informative messages.
- RandomVariableScenario: a die as a random variable; linearity of expectation; variance
adds only under independence; Var[2X] = 4*Var[X].
- NextTokenScenario: the card workflow - define a next-token distribution, sample 10,000
times, compare empirical frequencies with the truth, verify against np.random.choice.
- DistributionGalleryScenario: Bernoulli, categorical, Gaussian; analytic moments vs
empirical estimates.
- DecodingScenario: temperature / top-k / top-p reshaping plus sampling.
- EdgeCaseScenarios: five labelled edge cases from the card (unnormalized vector; variance
vs standard deviation; one seed reused across "independent" experiments; float32 rounding;
invalid inputs).
- eli5_walkthrough, four figure functions, Exercise1-3Solution (below).

6. ELI5 Code Walkthrough
------------------------
Run eli5_walkthrough() (main() calls it). It narrates the card's ideas with a candy jar
(1 red, 2 green, 7 blue): probabilities as shares of the jar, the cumulative staircase, one
narrated uniform draw, 100 and then 10,000 grabs (the law of large numbers), the average
score per grab (expectation = 1.6), and the spread (variance 0.44 square-points, standard
deviation 0.66 points), closing with how a language model samples the next token.

7. Visualization
----------------
Saved into ./figures/ at dpi=120; exact file names:
- figures/MATH006_fig1_next_token_distribution.png
- figures/MATH006_fig2_lln_convergence.png
- figures/MATH006_fig3_distribution_gallery.png
- figures/MATH006_fig4_decoding_transformations.png

8. Expected Outcomes
--------------------
Scenario 1 (die, 10,000 rolls, seed 42): E[X] = 3.5000, Var[X] = 2.9167 (= 35/12), sd[X]
= 1.7078; empirical mean ±0.10, variance ±0.15. E[X+Y] = 7.0000 exactly (linearity holds
regardless of dependence); independent dice Var[X+Y] = 5.8333 ± 0.25; same roll doubled
Var[2X] = 11.6667 ± 0.40 = 4*Var[X], not 2*Var[X] - variance is not linear.
Scenario 2 (next-token, seed 42): probabilities (0.1994, 0.0520, 0.3113, 0.3765, 0.0209,
0.0400); most likely token "table" (p = 0.3765); E[token id] = 2.0875, Var = 1.6615, sd =
1.2890. Empirical frequencies within ±0.02 of the truth for the scratch sampler and for
np.random.choice; the two agree within ±0.02.
Scenario 3 (gallery, 10,000 draws, seed 42): Bernoulli(0.3) E = 0.3000, Var = 0.2100,
empirical mean and variance within ±0.01; categorical (0.1, 0.2, 0.7) E = 1.6000, Var =
0.4400; Gaussian(0, 1) mean within ±0.02 of 0, variance within ±0.03 of 1.
Scenario 4 (decoding): T = 0.5 raises P("table") from 0.3765 to about 0.5006; T = 2.0
lowers it to about 0.2801; top-k with k = 2 keeps "chair" and "table" renormalized to
about (0.4526, 0.5474); top-p with p = 0.8 keeps "mat", "chair", "table" renormalized to
about (0.2247, 0.3509, 0.4244). The sampler itself never changes - only the vector does.
Edge cases: raw counts (1, 2, 7) raise ValueError; normalize=True gives exactly (0.1, 0.2,
0.7). Die: Var = 2.9167 vs sd = 1.7078 (a 71 percent overstatement if confused). Same seed
twice: agreement 1.0000 (clones, not independent); seeds 42 vs 1337: agreement about 0.54
(the sum of squared probabilities) and the joint table deviates from the product of
marginals by at most 0.04. float32: exact sum of the stored (0.1, 0.2, 0.7) values
0.9999999925494194; the seed-42 softmax cast to float32 sums to 1.0000000093132257;
renormalizing in float64 restores 1.0. Invalid inputs raise TypeError/ValueError.
ELI5: 10,000 grabs give shares within ±0.02 of (0.1, 0.2, 0.7); the average score is about
1.6 points; variance about 0.44 square-points; standard deviation about 0.66 points.
Exercise 1: E[X] = 1.6000, Var[X] = 0.4400 (both variance formulas agree), sd = 0.6633;
Monte Carlo mean and variance within ±0.02. Exercise 2: all three |empirical - true|
checks PASS at ±0.02; index 2 count about 7,000 of 10,000. Exercise 3: the traced draw
follows the four card steps; the degenerate vector (1.0,) always yields 0; scratch vs
np.random.choice frequencies agree within ±0.02 on all three PASS checks.

9. Exercises
------------
Exercise 1 (card: "Compute expectation and variance for a small categorical
distribution"): compute E[X], Var[X] and sd[X] analytically for outcomes (0, 1, 2) with
probabilities (0.1, 0.2, 0.7). Hint: E[X] = sum(x * p); compute Var[X] both ways -
sum((x - E[X])^2 * p) and E[X^2] - E[X]^2 - and check the two formulas agree.
Exercise 2 (card: "Sample 10,000 draws and compare empirical frequencies to
probabilities"): sample 10,000 draws, compute empirical frequencies, and compare with the
true probabilities. Hint: expect about 7,000 draws of index 2; use np.bincount for the
counts; check every |empirical - true| <= 0.02 and report the sample size next to the
frequencies.
Exercise 3 (card: "Implement categorical sampling from scratch"): implement the four steps
yourself and verify against np.random.choice. Hint: normalize -> cumulative distribution ->
uniform draw -> first index whose cumulative probability exceeds the draw; test the
degenerate vector (1.0,) and compare empirical frequencies (not draw-by-draw) with
np.random.choice, which uses a different internal algorithm.

10. Exercise Solutions
----------------------
Implemented in this same file as runnable dataclasses (per the task request); main()
executes all three:
- Exercise1Solution - analytic E/Var/sd (both variance formulas) plus a Monte Carlo
cross-check under the law of large numbers.
- Exercise2Solution - 10,000 draws, frequency table, ±0.02 PASS/FAIL checks, sample size
reported.
- Exercise3Solution - step-by-step trace of the from-scratch sampler, the degenerate case,
and statistical verification against np.random.choice.
"""

# ---------------------------------------------------------------------------
# MATH-006 | Probability: Random Variables, Distributions, Expectation, Variance
# Author: AI Curriculum Generator (2025)
# Purpose: self-contained learning module for curriculum card MATH-006; runs
#          standalone, saves its figures to ./figures/, exits 0.
# ---------------------------------------------------------------------------

from __future__ import annotations

import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless backend: must be set BEFORE importing pyplot
import matplotlib.pyplot as plt

SEED = 42  # primary fixed seed (the card's next-token example uses seed 42)
SECOND_SEED = 1337  # different seed for the independent arm of the seed demo

random.seed(SEED)  # fixed seeds at import time (guide rule)
np.random.seed(SEED)

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

NEXT_TOKEN_VOCAB: tuple[str, ...] = ("mat", "rug", "chair", "table", "moon", "banana")
CARD_PROBS: tuple[float, ...] = (0.1, 0.2, 0.7)  # the card's example vector
SUM_TOLERANCE = 1e-6  # how far |sum(p) - 1| may be for "already normalized"
FREQUENCY_TOLERANCE = 0.02  # card exercise tolerance at ~10,000 draws


def section(title: str) -> None:
    """Print a clearly delimited section header for the console transcript."""
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def report_check(label: str, deviation: float, tolerance: float) -> bool:
    """Print a PASS/FAIL line for a deviation-vs-tolerance check (used for every
    stochastic verification, so the transcript doubles as a test log)."""
    ok = abs(deviation) <= tolerance
    print(f"  {label}: {abs(deviation):.4f} <= {tolerance}  [{'PASS' if ok else 'FAIL'}]")
    return ok


def _as_float_tuple(values: object, name: str) -> tuple[float, ...]:
    """Validate that ``values`` is a sequence of finite real numbers.

    Shared validator (DRY) for every probability/logit/outcome entry point.
    Raises TypeError for non-sequences (including str, bytes, dict) and non-numeric
    elements; ValueError for NaN or infinity elements.
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, (Sequence, np.ndarray)):
        raise TypeError(f"{name} must be a sequence of real numbers, got {type(values).__name__}")
    checked: list[float] = []
    for position, item in enumerate(values):
        # bool is a subclass of int; treat it as a likely mistake, not as 0/1.
        if isinstance(item, bool) or not isinstance(item, (int, float, np.integer, np.floating)):
            raise TypeError(f"{name}[{position}] must be a real number, got {type(item).__name__}")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{position}] must be finite (no NaN/inf), got {number!r}")
        checked.append(number)
    return tuple(checked)


def normalize_probabilities(values: Sequence[float] | np.ndarray) -> tuple[float, ...]:
    """Card step 1 of 'Categorical sampling': divide nonnegative weights by their
    total so the result sums to 1 (idempotent for normalized vectors).

    Raises ValueError for empty input, negative entries, or a non-positive total.
    """
    items = _as_float_tuple(values, "probabilities")
    if not items:
        raise ValueError("probabilities must contain at least one entry, got 0")
    if any(p < 0.0 for p in items):
        bad = next(i for i, p in enumerate(items) if p < 0.0)
        raise ValueError(f"probabilities must be nonnegative; entry {bad} is {items[bad]}")
    total = math.fsum(items)  # exact summation: avoids accumulation drift
    if total <= 0.0:
        raise ValueError(f"probabilities must sum to a positive total, got {total}")
    return tuple(p / total for p in items)


def cumulative_distribution(probabilities: Sequence[float]) -> tuple[float, ...]:
    """Card step 2: running totals ('staircase') of an already-normalized vector.

    The last step is clamped to exactly 1.0 because floating-point summation can
    leave it at 0.999... , which would let valid draws fall off the end.
    """
    items = _as_float_tuple(probabilities, "probabilities")
    if not items:
        raise ValueError("probabilities must contain at least one entry, got 0")
    staircase, running = [], 0.0
    for p in items:
        running += p
        staircase.append(running)
    staircase[-1] = 1.0
    return tuple(staircase)


def first_index_exceeding(cumulative: Sequence[float], draw: float) -> int:
    """Card step 4: the first index whose cumulative probability exceeds ``draw``.

    A uniform draw u in [0, 1) lands on staircase step i exactly when
    cumulative[i-1] <= u < cumulative[i], i.e. step i is the FIRST total strictly
    greater than u. Falls back to the last index if rounding leaves the final step
    below 1.0 and u lands above it (the float32 edge case).
    """
    for index, step in enumerate(cumulative):
        if step > draw:
            return index
    return len(cumulative) - 1


def categorical_sample_many(
    probabilities: Sequence[float] | np.ndarray, rng: object, n_draws: int
) -> list[int]:
    """The card's method 'Categorical sampling', from scratch, for many draws.

    Every draw follows the card's four steps: normalize the vector, compute the
    cumulative distribution, draw one uniform random number, return the first index
    whose cumulative probability exceeds the draw. ``rng`` is any object exposing
    ``.random() -> float`` in [0, 1) - the stdlib random.Random and NumPy's
    default_rng both qualify - so one implementation serves the whole module (DRY).
    """
    n = int(n_draws)
    if n < 0:
        raise ValueError(f"n_draws must be >= 0, got {n_draws}")
    normalized = normalize_probabilities(probabilities)  # step 1 (idempotent)
    staircase = cumulative_distribution(normalized)  # step 2
    return [first_index_exceeding(staircase, float(rng.random())) for _ in range(n)]


def categorical_sample_scratch(probabilities: Sequence[float] | np.ndarray, rng: object) -> int:
    """One draw with the card's from-scratch method (thin wrapper, DRY)."""
    return categorical_sample_many(probabilities, rng, 1)[0]


def softmax_with_temperature(
    logits: Sequence[float] | np.ndarray, temperature: float
) -> np.ndarray:
    """Softmax over ``logits`` with a generation 'temperature' T > 0.

    The logits are rescaled to logits / T before the softmax: T < 1 sharpens the
    distribution toward the argmax, T > 1 flattens it. This is the shaping knob that
    categorical sampling then draws from (temperature decoding).
    """
    items = _as_float_tuple(logits, "logits")
    if not items:
        raise ValueError("logits must contain at least one entry, got 0")
    t = float(temperature)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"temperature must be a positive finite number, got {temperature!r}")
    scaled = np.asarray(items, dtype=np.float64) / t
    scaled = scaled - scaled.max()  # subtract the max BEFORE exp: prevents overflow
    weights = np.exp(scaled)
    return weights / weights.sum()


def top_k_filter(probabilities: Sequence[float] | np.ndarray, k: int) -> np.ndarray:
    """Top-k truncation: keep the k most probable entries, renormalize the rest
    (top-k decoding); the result is again a valid distribution."""
    probs = _as_float_tuple(probabilities, "probabilities")
    if not probs:
        raise ValueError("probabilities must contain at least one entry, got 0")
    if any(p < 0.0 for p in probs):
        raise ValueError("probabilities must be nonnegative before top-k truncation")
    if not 1 <= int(k) <= len(probs):
        raise ValueError(f"k must satisfy 1 <= k <= {len(probs)}, got {k}")
    order = np.argsort(probs)[::-1]  # descending probability
    truncated = np.zeros(len(probs), dtype=np.float64)
    truncated[order[: int(k)]] = np.asarray(probs, dtype=np.float64)[order[: int(k)]]
    return truncated / truncated.sum()  # renormalize explicitly (card rule)


def top_p_filter(probabilities: Sequence[float] | np.ndarray, p: float) -> np.ndarray:
    """Nucleus (top-p) truncation: keep the smallest set of most-probable entries
    whose cumulative probability reaches ``p`` (0 < p <= 1), then renormalize."""
    if not (0.0 < float(p) <= 1.0):
        raise ValueError(f"p must satisfy 0 < p <= 1, got {p}")
    normalized = np.asarray(normalize_probabilities(probabilities), dtype=np.float64)
    order = np.argsort(normalized)[::-1]
    running = np.cumsum(normalized[order])
    # smallest prefix of the sorted list whose cumulative mass reaches p
    cut = min(int(np.searchsorted(running, float(p), side="left")) + 1, len(normalized))
    truncated = np.zeros(len(normalized), dtype=np.float64)
    truncated[order[:cut]] = normalized[order[:cut]]
    return truncated / truncated.sum()


def next_token_logits() -> np.ndarray:
    """Dataset A: six synthetic next-token logits, default_rng(42).normal(6)."""
    return np.random.default_rng(SEED).normal(size=len(NEXT_TOKEN_VOCAB))


def next_token_probabilities(temperature: float = 1.0) -> np.ndarray:
    """Dataset A as a categorical distribution (softmax of the seed-42 logits)."""
    return softmax_with_temperature(next_token_logits(), temperature)


@dataclass
class CategoricalDistribution:
    """A probability distribution over a finite set of labelled outcomes.

    The card's core object: a random variable X taking the value ``outcomes[i]``
    (displayed as ``labels[i]``) with probability ``probabilities[i]``. Construction
    enforces the card's two axioms - probabilities are nonnegative and sum to one
    within ``sum_tolerance``. Pass ``normalize=True`` to divide a raw weight vector by
    its total explicitly (the card's best practice, and the repair for an
    unnormalized vector). ``outcomes`` are the numeric values used by
    expectation/variance; they default to the indices 0..k-1 (token ids).
    """

    labels: tuple[str, ...]
    probabilities: tuple[float, ...]
    outcomes: tuple[float, ...] | None = None
    normalize: bool = field(default=False, repr=False)
    sum_tolerance: float = field(default=SUM_TOLERANCE, repr=False)

    def __post_init__(self) -> None:
        """Validate and store labels, probabilities and outcome values."""
        if isinstance(self.labels, (str, bytes)) or not isinstance(self.labels, (Sequence, np.ndarray)):
            raise TypeError(f"labels must be a sequence of names, got {type(self.labels).__name__}")
        labels = tuple(str(label) for label in self.labels)
        probs = _as_float_tuple(self.probabilities, "probabilities")
        if not probs:
            raise ValueError("probabilities must contain at least one entry, got 0")
        if len(labels) != len(probs):
            raise ValueError(f"labels ({len(labels)}) and probabilities ({len(probs)}) need equal length")
        if any(q < 0.0 for q in probs):
            bad = next(i for i, q in enumerate(probs) if q < 0.0)
            raise ValueError(f"probabilities must be nonnegative; entry {bad} is {probs[bad]}")
        total = math.fsum(probs)
        if self.normalize:
            probs = tuple(q / total for q in probs)  # explicit normalization (card rule)
        elif abs(total - 1.0) > self.sum_tolerance:
            raise ValueError(f"probabilities must sum to 1 within {self.sum_tolerance}; got {total!r}."
                             " Pass normalize=True to divide by the total explicitly.")
        if self.outcomes is None:
            outs = tuple(float(i) for i in range(len(probs)))  # token-id style outcomes
        else:
            outs = _as_float_tuple(self.outcomes, "outcomes")
            if len(outs) != len(probs):
                raise ValueError(f"outcomes ({len(outs)}) and probabilities ({len(probs)}) need equal length")
        self.labels, self.probabilities, self.outcomes = labels, probs, outs

    def expectation(self) -> float:
        """E[X]: the probability-weighted average of the outcome values."""
        return math.fsum(x * p for x, p in zip(self.outcomes, self.probabilities))

    def variance(self) -> float:
        """Var[X] = E[(X - E[X])^2]: the expected squared deviation from the mean."""
        mean = self.expectation()
        return math.fsum((x - mean) ** 2 * p for x, p in zip(self.outcomes, self.probabilities))

    def std_dev(self) -> float:
        """Standard deviation sqrt(Var[X]): the spread in the outcome's own units."""
        return math.sqrt(self.variance())

    def sample(self, rng: object, n_draws: int) -> list[int]:
        """Draw n_draws outcome positions with the card's from-scratch sampler."""
        return categorical_sample_many(self.probabilities, rng, int(n_draws))

    def sample_values(self, rng: object, n_draws: int) -> list[float]:
        """Draw n_draws VALUES of the random variable (outcome values, not ids)."""
        return [self.outcomes[i] for i in self.sample(rng, int(n_draws))]

    def empirical_frequencies(self, rng: object, n_draws: int) -> np.ndarray:
        """Sample and return the empirical frequency of each outcome position."""
        draws = self.sample(rng, int(n_draws))
        return np.bincount(draws, minlength=len(self.probabilities)) / float(n_draws)

    def describe(self, title: str = "categorical distribution") -> str:
        """Multi-line summary: outcome table plus expectation/variance/std."""
        lines = [f"{title}: {len(self.probabilities)} outcomes"]
        for label, p, x in zip(self.labels, self.probabilities, self.outcomes):
            lines.append(f"  P({label}) = {p:.4f}   (outcome value x = {x:g})")
        lines += [f"  E[X]   = {self.expectation():.4f}", f"  Var[X] = {self.variance():.4f}",
                  f"  sd[X]  = {self.std_dev():.4f}"]
        return "\n".join(lines)


@dataclass
class RandomVariableScenario:
    """Happy path 1: a die roll as a random variable; linearity of expectation;
    independence is what lets variances add (and dependence breaks it)."""

    seed: int = SEED
    n_rolls: int = 10_000

    def run(self) -> None:
        """Print analytic vs empirical moments for one die, two dice, 2X."""
        section("Scenario 1 | Random variables: expectation, variance, linearity")
        die = CategoricalDistribution(labels=tuple(f"{i} pips" for i in range(1, 7)),
                                      probabilities=tuple(1.0 / 6.0 for _ in range(6)),
                                      outcomes=tuple(float(i) for i in range(1, 7)))
        print(die.describe("fair die (uniform categorical over 1..6)"))
        rng = np.random.default_rng(self.seed)
        rolls = np.asarray(die.sample_values(rng, self.n_rolls))
        print(f"\nempirical over {self.n_rolls:,} rolls (seed {self.seed}):")
        print(f"  mean     {rolls.mean():.4f}  vs E[X] = {die.expectation():.4f}   (tolerance 0.10)")
        print(f"  variance {rolls.var():.4f}  vs Var[X] = {die.variance():.4f} = 35/12 (tolerance 0.15)")
        # Successive draws from ONE well-seeded generator are independent, so two
        # dice can come from the same stream (unlike the seed-reuse edge case).
        rolls_x = np.asarray(die.sample_values(rng, self.n_rolls))
        rolls_y = np.asarray(die.sample_values(rng, self.n_rolls))
        both, doubled = rolls_x + rolls_y, 2.0 * rolls_x
        print("\nlinearity of expectation (holds regardless of dependence):")
        print(f"  E[X] + E[Y] = {die.expectation() + die.expectation():.4f} = E[X+Y] exactly")
        print(f"  empirical mean of X+Y: {both.mean():.4f} (tolerance 0.10)")
        print("\nvariance is NOT linear - independence is what lets it add:")
        print(f"  independent dice: Var[X+Y] = Var[X] + Var[Y] = {2 * die.variance():.4f}")
        print(f"  empirical Var[X+Y]: {both.var():.4f} (tolerance 0.25)")
        print(f"  same roll doubled: Var[2X] = 4*Var[X] = {4 * die.variance():.4f}")
        print(f"  empirical Var[2X]: {doubled.var():.4f} (tolerance 0.40)")
        print(f"  2*Var[X] would be {2 * die.variance():.4f} - variance does not scale like that")


@dataclass
class NextTokenScenario:
    """Happy path 2 (the card workflow): define a next-token distribution, sample
    10,000 times, compare empirical frequencies with the true probabilities, and
    verify the scratch sampler against np.random.choice."""

    seed: int = SEED
    n_draws: int = 10_000

    def run(self) -> None:
        """Print the distribution, the frequency table, and the checks."""
        section("Scenario 2 | Next-token prediction as a categorical distribution")
        dist = CategoricalDistribution(labels=NEXT_TOKEN_VOCAB,
                                       probabilities=next_token_probabilities())
        print("context: 'the cat sat on the ___'  (synthetic example, seed 42)")
        print(dist.describe("next-token distribution (softmax of seed-42 logits)"))
        best = int(np.argmax(dist.probabilities))
        print(f"\nmost likely token: '{dist.labels[best]}' with p = {dist.probabilities[best]:.4f}")
        print(f"E[token id] = {dist.expectation():.4f}, Var[token id] = {dist.variance():.4f}")
        print("  (token ids as outcome values is a teaching device - see section 3)")
        # Card workflow: sample many -> empirical frequencies -> compare to truth.
        ours = dist.empirical_frequencies(np.random.default_rng(self.seed), self.n_draws)
        reference_draws = np.random.default_rng(self.seed + 1).choice(
            len(dist.probabilities), size=self.n_draws, p=dist.probabilities)
        reference = np.bincount(reference_draws, minlength=len(dist.probabilities)) / float(
            self.n_draws)
        print(f"\nfrequencies over {self.n_draws:,} draws (tolerance ±{FREQUENCY_TOLERANCE}):")
        print(f"  {'token':<8}{'true':>8}{'scratch':>10}{'np.choice':>11}")
        for i, label in enumerate(dist.labels):
            print(f"  {label:<8}{dist.probabilities[i]:>8.4f}{ours[i]:>10.4f}{reference[i]:>11.4f}")
        true = np.asarray(dist.probabilities)
        report_check("max |scratch - true|", float(np.max(np.abs(ours - true))), FREQUENCY_TOLERANCE)
        report_check("max |np.choice - true|", float(np.max(np.abs(reference - true))), FREQUENCY_TOLERANCE)
        report_check("max |scratch - np.choice|", float(np.max(np.abs(ours - reference))), FREQUENCY_TOLERANCE)


@dataclass
class DistributionGalleryScenario:
    """Happy path 3: the card's three named distributions - Bernoulli (binary
    events), categorical (multi-class outcomes, e.g. next token), Gaussian
    (continuous noise) - analytic moments vs empirical estimates."""

    seed: int = SEED
    n_draws: int = 10_000

    def run(self) -> None:
        """Print each distribution with its analytic and empirical moments."""
        section("Scenario 3 | Bernoulli, categorical, Gaussian")
        rng = np.random.default_rng(self.seed)
        bernoulli = CategoricalDistribution(labels=("wrong", "right"),
                                            probabilities=(0.7, 0.3), outcomes=(0.0, 1.0))
        print(bernoulli.describe("Bernoulli(0.3): binary event, e.g. 'one prediction is right'"))
        print("  analytic check: E = p = 0.3, Var = p(1-p) = 0.21")
        values = np.asarray(bernoulli.sample_values(rng, self.n_draws))
        print(f"  empirical mean {values.mean():.4f} (±0.01), variance {values.var():.4f} (±0.01)"
              f" over {self.n_draws:,} draws")
        categorical = CategoricalDistribution(labels=("index 0", "index 1", "index 2"),
                                              probabilities=CARD_PROBS)
        print(categorical.describe("categorical (0.1, 0.2, 0.7): the card's example"))
        noise = rng.normal(loc=0.0, scale=1.0, size=self.n_draws)
        print(f"Gaussian(0, 1): continuous noise, {self.n_draws:,} draws (seed {self.seed}):")
        print("  analytic E = 0, Var = 1, sd = 1")
        print(f"  empirical mean {noise.mean():.4f} (±0.02), variance {noise.var():.4f} (±0.03)")
        print("  note: Var = sd = 1 here is a coincidence of sigma = 1, not an identity")
        print("  (the variance-vs-standard-deviation edge case below shows why it matters)")


@dataclass
class DecodingScenario:
    """Happy path 4: sampling as the basis of temperature, top-k and top-p
    decoding. Each knob only reshapes the categorical distribution; the same
    from-scratch sampler then draws the token."""

    seed: int = SEED

    def run(self) -> None:
        """Print the reshaped distributions and the sampled token per knob."""
        section("Scenario 4 | Temperature / top-k / top-p: reshape, then sample")
        logits = next_token_logits()
        rng = np.random.default_rng(self.seed)
        print("temperature divides the logits before the softmax:")
        for temperature in (0.5, 1.0, 2.0):
            probabilities = softmax_with_temperature(logits, temperature)
            best = int(np.argmax(probabilities))
            token = categorical_sample_scratch(probabilities, rng)
            print(f"  T={temperature:>3}: P('{NEXT_TOKEN_VOCAB[best]}') ="
                  f" {probabilities[best]:.4f} -> sampled '{NEXT_TOKEN_VOCAB[token]}'")
        base = softmax_with_temperature(logits, 1.0)
        print("\ntruncation families (mask, renormalize, then sample):")
        for name, probs in (("top-k (k=2)", top_k_filter(base, 2)),
                            ("top-p (p=0.8)", top_p_filter(base, 0.8))):
            kept = [NEXT_TOKEN_VOCAB[i] for i, q in enumerate(probs) if q > 0]
            token = categorical_sample_scratch(probs, rng)
            print(f"  {name}: keeps {kept} -> sampled '{NEXT_TOKEN_VOCAB[token]}'")
        print("\nthe sampler never changed - only the probability vector did")


@dataclass
class EdgeCaseScenarios:
    """The card's pitfalls and risks as labelled edge cases: each method shows
    the failure mode and the fix. run_all() executes them in order."""

    seed: int = SEED
    n_draws: int = 4_000

    def run_all(self) -> None:
        """Run every edge case with clear sub-headers."""
        section("Edge cases | the card's pitfalls, reproduced and repaired")
        self.unnormalized_probability_vector()
        self.variance_vs_standard_deviation()
        self.same_seed_across_independent_experiments()
        self.float32_probability_rounding()
        self.invalid_inputs()

    def unnormalized_probability_vector(self) -> None:
        """Card pitfall: forgetting to normalize a probability vector."""
        print("\n[edge 1] forgetting to normalize a probability vector")
        counts = (1.0, 2.0, 7.0)  # raw counts, NOT probabilities
        try:
            CategoricalDistribution(labels=("a", "b", "c"), probabilities=counts)
        except ValueError as exc:
            print(f"  raw counts (1, 2, 7) correctly rejected: {exc}")
        repaired = CategoricalDistribution(labels=("a", "b", "c"), probabilities=counts,
                                           normalize=True)
        print(f"  normalize=True divides by the total 10 ->"
              f" {tuple(round(p, 4) for p in repaired.probabilities)}")
        gap = max(abs(a - b) for a, b in zip(repaired.probabilities, CARD_PROBS))
        print(f"  matches the card vector (0.1, 0.2, 0.7) to within {gap:.2e}")

    def variance_vs_standard_deviation(self) -> None:
        """Card pitfall: confusing variance with standard deviation."""
        print("\n[edge 2] confusing variance with standard deviation")
        die = CategoricalDistribution(labels=tuple(f"{i} pips" for i in range(1, 7)),
                                      probabilities=tuple(1.0 / 6.0 for _ in range(6)),
                                      outcomes=tuple(float(i) for i in range(1, 7)))
        variance, std = die.variance(), die.std_dev()
        print(f"  fair die: Var[X] = {variance:.4f} square-pips, sd[X] = {std:.4f} pips")
        print("  reporting Var as 'the typical spread' overstates it by")
        print(f"  100 * (Var/sd - 1) = {100 * (variance / std - 1):.0f}%")
        print(f"  sanity relation: sd = sqrt(Var) -> {std:.4f} == {math.sqrt(variance):.4f}")

    def same_seed_across_independent_experiments(self) -> None:
        """Card pitfall: reusing the same seed across 'independent' experiments."""
        print("\n[edge 3] reusing one seed across 'independent' experiments")
        arm_a = categorical_sample_many(CARD_PROBS, np.random.default_rng(self.seed), self.n_draws)
        arm_b = categorical_sample_many(CARD_PROBS, np.random.default_rng(self.seed), self.n_draws)
        arm_c = categorical_sample_many(CARD_PROBS, np.random.default_rng(SECOND_SEED),
                                        self.n_draws)
        agree_same = sum(a == b for a, b in zip(arm_a, arm_b)) / self.n_draws
        agree_diff = sum(a == b for a, b in zip(arm_a, arm_c)) / self.n_draws
        expected_agree = math.fsum(p * p for p in CARD_PROBS)
        print(f"  seed {self.seed} vs seed {self.seed} (same): agreement {agree_same:.4f}"
              " -> clones, NOT independent")
        print(f"  seed {self.seed} vs seed {SECOND_SEED}: agreement {agree_diff:.4f}"
              f" (independence predicts sum p^2 = {expected_agree:.4f}, tolerance 0.02)")
        joint = np.zeros((len(CARD_PROBS), len(CARD_PROBS)))
        for a, c in zip(arm_a, arm_c):
            joint[a, c] += 1.0
        joint /= self.n_draws
        report_check("joint table max |P(i,j) - p_i*p_j|",
                     float(np.abs(joint - np.outer(CARD_PROBS, CARD_PROBS)).max()), 0.04)
        print("  within ONE generator, successive draws are independent; two generators")
        print("  sharing a seed are the same experiment twice - give each arm its own seed")

    def float32_probability_rounding(self) -> None:
        """Card risk: float32 introduces small numerical errors in probabilities."""
        print("\n[edge 4] float32 rounding of probabilities (card risk)")
        as_f32 = np.array(CARD_PROBS, dtype=np.float32)
        for intended, stored in zip(CARD_PROBS, as_f32):
            print(f"  float32({intended}) stored as {float(stored)!r}"
                  f" (error {float(stored) - intended:+.2e})")
        print(f"  exact sum of the stored values: {math.fsum(float(v) for v in as_f32)!r}")
        print(f"  float32 accumulation prints {float(as_f32.sum()):.1f} - rounding hides the error")
        cast = np.asarray(next_token_probabilities(), dtype=np.float32)
        print(f"  the seed-42 softmax cast to float32 exactly sums to"
              f" {math.fsum(float(v) for v in cast)!r}")
        print("  NumPy's choice rejects sums off by more than ~1.49e-8, so this only just passes")
        fixed = normalize_probabilities([float(v) for v in cast])
        print(f"  renormalized in float64: exact sum {math.fsum(fixed)!r}")
        print("  a low-precision staircase can end below 1.0, so the sampler keeps a guard:")
        guard = first_index_exceeding((0.2, 0.5, 0.99999994), 0.99999997)
        print(f"  constructed example: staircase (0.2, 0.5, 0.99999994),"
              f" draw 0.99999997 -> {guard}")

    def invalid_inputs(self) -> None:
        """Guide edge cases: wrong types, empty input, extreme values."""
        print("\n[edge 5] invalid inputs raise informative errors")
        cases = (
            ("probabilities as a string", lambda: CategoricalDistribution(("a", "b"), "0.5,0.5")),
            ("non-numeric entry", lambda: CategoricalDistribution(("a", "b"), (0.5, "half"))),
            ("empty probability vector", lambda: CategoricalDistribution((), ())),
            ("negative probability", lambda: CategoricalDistribution(("a", "b"), (0.5, -0.1))),
            ("NaN probability", lambda: CategoricalDistribution(("a", "b"), (float("nan"), 1.0))),
            ("probabilities summing to 0.6", lambda: CategoricalDistribution(("a", "b"), (0.3, 0.3))),
            ("labels/probabilities length mismatch", lambda: CategoricalDistribution(
                ("a", "b", "c"), (0.5, 0.5))),
            ("all-zero weights", lambda: normalize_probabilities((0.0, 0.0))),
            ("temperature of 0", lambda: softmax_with_temperature((1.0, 2.0), 0.0)),
            ("top-k with k=0", lambda: top_k_filter((0.2, 0.8), 0)),
        )
        for description, bad_call in cases:
            try:
                bad_call()
                print(f"  {description}: NO ERROR RAISED (unexpected)")
            except (TypeError, ValueError) as exc:
                print(f"  {description} -> {type(exc).__name__}: {exc}")


def eli5_walkthrough() -> None:
    """Candy-jar narration of the card for a 5-year-old: chances, the staircase,
    one narrated draw, the law of large numbers, expectation, and variance -
    ending with how a language model writes text."""
    section("ELI5 walkthrough | the candy jar")
    rng = np.random.default_rng(SEED)
    print("Imagine a jar with 10 candies: 1 red, 2 green, 7 blue.")
    probabilities = normalize_probabilities((1, 2, 7))
    print(f"The chance of each color is its share of the jar: red {probabilities[0]},"
          f" green {probabilities[1]}, blue {probabilities[2]}")
    print("Chances are never negative, and they add up to exactly 1 - the whole jar.")
    stairs = cumulative_distribution(probabilities)
    print(f"Build a staircase of running totals: {tuple(round(s, 4) for s in stairs)}")
    draw = float(rng.random())
    pick = first_index_exceeding(stairs, draw)
    colors = ("red", "green", "blue")
    print(f"Close your eyes and grab a number between 0 and 1: {draw:.4f}")
    print(f"It lands on staircase step {pick}, so the candy is {colors[pick]}")
    print("Do that many times and count the colors:")
    counts = np.bincount(categorical_sample_many(probabilities, rng, 100), minlength=3)
    print(f"  after   100 grabs: {tuple(int(c) for c in counts)} (expected about (10, 20, 70))")
    frequencies = np.bincount(categorical_sample_many(probabilities, rng, 10_000),
                              minlength=3) / 10_000
    print(f"  after 10,000 grabs: shares {tuple(round(float(f), 3) for f in frequencies)}"
          f" vs true {tuple(round(p, 3) for p in probabilities)}")
    print("The more you grab, the closer the shares get to the true mix -")
    print("that is the law of large numbers.")
    jar = CategoricalDistribution(labels=colors, probabilities=probabilities,
                                  outcomes=(0.0, 1.0, 2.0))
    print("Give each color points - red 0, green 1, blue 2 - and ask: what do I score on average?")
    print(f"  average score if you drew forever (expectation): {jar.expectation():.1f} points")
    values = np.asarray(jar.sample_values(rng, 10_000))
    print(f"  average score over 10,000 real grabs: {values.mean():.2f}"
          f" (close to {jar.expectation():.1f})")
    print(f"How wobbly the scores are around that average (variance):"
          f" {jar.variance():.2f} square-points")
    print(f"In the same units as the points (standard deviation): {jar.std_dev():.2f} points")
    print("A language model keeps a jar exactly like this for the next word - one slot per")
    print("vocabulary token - and sampling a token from that jar is how it writes text.")


def _save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save ``fig`` into figures/ at dpi=120, close it, and print the path."""
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {path}")
    return path


def _finish_axes(ax: plt.Axes, xlabel: str, ylabel: str, title: str,
                 ncols: int, fontsize: float = 8.0) -> None:
    """Label axes and place the legend OUTSIDE the plot area (above the axes)."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=ncols,
              frameon=False, fontsize=fontsize)


def save_fig1_next_token_distribution() -> Path:
    """Figure 1 (input + outcome): the seed-42 next-token distribution, true
    probabilities vs empirical frequencies (10,000 draws)."""
    probabilities = next_token_probabilities()
    draws = categorical_sample_many(probabilities, np.random.default_rng(SEED), 10_000)
    empirical = np.bincount(draws, minlength=len(probabilities)) / 10_000
    x = np.arange(len(NEXT_TOKEN_VOCAB))
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    ax.bar(x - 0.21, probabilities, width=0.42, color="#4C72B0", label="true probability")
    ax.bar(x + 0.21, empirical, width=0.42, color="#DD8452",
           label="empirical frequency (10,000 draws)")
    ax.set_xticks(x)
    ax.set_xticklabels(NEXT_TOKEN_VOCAB)
    ax.set_ylim(0.0, 0.45)
    _finish_axes(ax, "candidate next token (context: 'the cat sat on the ___')", "probability",
                 "Next-token categorical distribution: true vs empirical (seed 42)", 2, 9)
    return _save_figure(fig, "MATH006_fig1_next_token_distribution.png")


def save_fig2_lln_convergence() -> Path:
    """Figure 2 (processing/outcome): the law of large numbers - the running mean
    of outcome values converges to the expectation E[X] = 1.6."""
    n = 10_000
    draws = np.asarray(categorical_sample_many(CARD_PROBS, np.random.default_rng(SEED), n),
                       dtype=float)
    running_mean = np.cumsum(draws) / np.arange(1, n + 1)
    expectation = math.fsum(x * p for x, p in zip((0.0, 1.0, 2.0), CARD_PROBS))
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    ax.plot(np.arange(1, n + 1), running_mean, color="#4C72B0", lw=1.2,
            label="running empirical mean")
    ax.axhline(expectation, color="#C44E52", ls="--", lw=1.5,
               label=f"true expectation E[X] = {expectation:g}")
    ax.axhspan(expectation - FREQUENCY_TOLERANCE, expectation + FREQUENCY_TOLERANCE,
               color="#55A868", alpha=0.15, label=f"±{FREQUENCY_TOLERANCE} tolerance band")
    ax.set_xscale("log")
    _finish_axes(ax, "number of draws (log scale)",
                 "running mean of outcome value (outcomes 0, 1, 2)",
                 "Law of large numbers: the sample average converges to E[X]", 3, 8.5)
    return _save_figure(fig, "MATH006_fig2_lln_convergence.png")


def save_fig3_distribution_gallery() -> Path:
    """Figure 3 (example inputs): the card's three distributions - Bernoulli pmf,
    categorical pmf, and the Gaussian pdf with a sampled histogram."""
    rng = np.random.default_rng(SEED)
    n = 10_000
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4), constrained_layout=True)
    panels = (  # (title, xtick labels, true pmf) for the two discrete panels
        ("Bernoulli(0.3): binary events", ("0 = wrong", "1 = right"), (0.7, 0.3)),
        ("Categorical (0.1, 0.2, 0.7)", ("index 0", "index 1", "index 2"), CARD_PROBS),
    )
    for ax, (title, tick_labels, true_pmf) in zip(axes[:2], panels):
        draws = categorical_sample_many(true_pmf, rng, n)
        empirical = np.bincount(draws, minlength=len(true_pmf)) / n
        positions = np.arange(len(true_pmf))
        ax.bar(positions - 0.18, true_pmf, width=0.34, color="#4C72B0", label="pmf (true)")
        ax.bar(positions + 0.18, empirical, width=0.34, color="#DD8452", label="empirical")
        ax.set_xticks(positions)
        ax.set_xticklabels(tick_labels, fontsize=8)
        _finish_axes(ax, "outcome", "probability", title, 2, 7.5)
    ax = axes[2]
    ax.hist(rng.normal(loc=0.0, scale=1.0, size=n), bins=40, density=True,
            color="#4C72B0", alpha=0.6, label="sample histogram")
    grid = np.linspace(-4.0, 4.0, 200)
    ax.plot(grid, np.exp(-(grid**2) / 2.0) / math.sqrt(2.0 * math.pi),
            color="#C44E52", lw=1.8, label="pdf (analytic)")
    _finish_axes(ax, "continuous noise value", "density",
                 "Gaussian(0, 1): continuous noise", 2, 7.5)
    return _save_figure(fig, "MATH006_fig3_distribution_gallery.png")


def save_fig4_decoding_transformations() -> Path:
    """Figure 4 (processing): temperature and top-k/top-p reshape the same
    next-token distribution before the identical categorical sampling step."""
    logits = next_token_logits()
    base = softmax_with_temperature(logits, 1.0)
    x = np.arange(len(NEXT_TOKEN_VOCAB))
    width = 0.26
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), constrained_layout=True)
    ax = axes[0]
    for offset, temperature, color in ((-width, 0.5, "#4C72B0"), (0.0, 1.0, "#55A868"),
                                       (width, 2.0, "#DD8452")):
        ax.bar(x + offset, softmax_with_temperature(logits, temperature), width=width,
               color=color, label=f"T = {temperature}")
    ax.set_xticks(x)
    ax.set_xticklabels(NEXT_TOKEN_VOCAB, fontsize=8)
    _finish_axes(ax, "candidate next token", "probability",
                 "temperature rescales the distribution", 3)
    ax = axes[1]
    variants = (("T = 1 (base)", base, "#4C72B0"), ("top-k, k = 2", top_k_filter(base, 2),
               "#55A868"), ("top-p, p = 0.8", top_p_filter(base, 0.8), "#DD8452"))
    for offset, (name, probs, color) in zip((-width, 0.0, width), variants):
        ax.bar(x + offset, probs, width=width, color=color, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(NEXT_TOKEN_VOCAB, fontsize=8)
    _finish_axes(ax, "candidate next token", "probability",
                 "top-k / top-p truncate, then renormalize", 3)
    return _save_figure(fig, "MATH006_fig4_decoding_transformations.png")


@dataclass
class Exercise1Solution:
    """Card exercise 1: compute expectation and variance of a small categorical
    distribution analytically (both variance formulas), then cross-check with a
    Monte Carlo estimate under the law of large numbers."""

    probabilities: tuple[float, ...] = CARD_PROBS
    outcomes: tuple[float, ...] = (0.0, 1.0, 2.0)
    seed: int = SEED
    n_draws: int = 10_000

    def run(self) -> dict[str, float]:
        """Print the analytic moments and the Monte Carlo cross-check."""
        section("Exercise 1 | analytic expectation and variance")
        dist = CategoricalDistribution(labels=tuple(f"x = {x:g}" for x in self.outcomes),
                                       probabilities=self.probabilities, outcomes=self.outcomes)
        print(dist.describe("exercise distribution"))
        mean = dist.expectation()
        direct = math.fsum((x - mean) ** 2 * p for x, p in zip(self.outcomes, self.probabilities))
        shortcut = math.fsum(x * x * p for x, p in zip(self.outcomes, self.probabilities)) - mean**2
        print(f"  E[X]   = sum(x*p)                    = {mean:.4f}")
        print(f"  Var[X] = sum((x - E[X])^2 * p)       = {direct:.4f}")
        print(f"  Var[X] = E[X^2] - E[X]^2 (shortcut)  = {shortcut:.4f}  (formulas agree)")
        values = np.asarray(dist.sample_values(np.random.default_rng(self.seed), self.n_draws))
        print(f"  Monte Carlo over {self.n_draws:,} draws (seed {self.seed}):"
              f" mean {values.mean():.4f} (±0.02), variance {values.var():.4f} (±0.02)")
        return {"expectation": mean, "variance": direct, "std_dev": math.sqrt(direct)}


@dataclass
class Exercise2Solution:
    """Card exercise 2: sample 10,000 draws from (0.1, 0.2, 0.7), compute empirical
    frequencies, and compare with the true probabilities (±0.02)."""

    probabilities: tuple[float, ...] = CARD_PROBS
    n_draws: int = 10_000
    tolerance: float = FREQUENCY_TOLERANCE
    seed: int = SEED

    def run(self) -> dict[str, float]:
        """Print the frequency table and the PASS/FAIL checks."""
        section("Exercise 2 | empirical vs true frequencies over 10,000 draws")
        draws = categorical_sample_many(self.probabilities, np.random.default_rng(self.seed),
                                        self.n_draws)
        empirical = np.bincount(draws, minlength=len(self.probabilities)) / float(self.n_draws)
        print(f"  {'index':<6}{'true p':>8}{'empirical':>11}{'expected count':>16}")
        for i, p in enumerate(self.probabilities):
            print(f"  {i:<6}{p:>8.4f}{empirical[i]:>11.4f}{p * self.n_draws:>16.0f}")
        for i, p in enumerate(self.probabilities):
            report_check(f"index {i}: |empirical - true|", float(empirical[i] - p), self.tolerance)
        print(f"  the card's example: expected count of index 2 is about"
              f" {0.7 * self.n_draws:.0f}; observed {empirical[2] * self.n_draws:.0f}")
        print(f"  sample size reported next to the frequencies (card rule): n = {self.n_draws:,}")
        return {f"index_{i}": float(empirical[i]) for i in range(len(self.probabilities))}


@dataclass
class Exercise3Solution:
    """Card exercise 3: implement categorical sampling from scratch (the four
    card steps), trace one draw, test the degenerate vector, and verify the
    sampler against np.random.choice."""

    probabilities: tuple[float, ...] = CARD_PROBS
    n_draws: int = 10_000
    tolerance: float = FREQUENCY_TOLERANCE
    seed: int = SEED

    def run(self) -> None:
        """Print the step trace and the verification table."""
        section("Exercise 3 | categorical sampling from scratch, verified vs NumPy")
        print("the four card steps, traced for one draw:")
        normalized = normalize_probabilities(self.probabilities)
        print(f"  step 1 normalize: {self.probabilities} ->"
              f" {tuple(round(p, 4) for p in normalized)}")
        staircase = cumulative_distribution(normalized)
        print(f"  step 2 cumulative distribution: {tuple(round(s, 4) for s in staircase)}")
        draw = float(np.random.default_rng(self.seed).random())
        print(f"  step 3 uniform draw: u = {draw:.6f}")
        index = first_index_exceeding(staircase, draw)
        print(f"  step 4 first cumulative value exceeding u is step {index} -> index {index}")
        recheck = categorical_sample_scratch(self.probabilities, np.random.default_rng(self.seed))
        print(f"  categorical_sample_scratch re-check with the same seed: {recheck}")
        always = categorical_sample_many((1.0,), np.random.default_rng(self.seed), 5)
        print(f"  degenerate vector (1.0,): every draw is {tuple(always)}")
        ours = np.bincount(categorical_sample_many(self.probabilities,
                           np.random.default_rng(self.seed), self.n_draws),
                           minlength=len(self.probabilities)) / float(self.n_draws)
        theirs = np.bincount(np.random.default_rng(self.seed + 1).choice(
            len(self.probabilities), size=self.n_draws, p=list(self.probabilities)),
            minlength=len(self.probabilities)) / float(self.n_draws)
        print(f"\nverification over {self.n_draws:,} draws (frequency comparison):")
        print(f"  {'index':<6}{'true':>8}{'scratch':>10}{'np.choice':>11}")
        for i, p in enumerate(self.probabilities):
            print(f"  {i:<6}{p:>8.4f}{ours[i]:>10.4f}{theirs[i]:>11.4f}")
        true = np.asarray(self.probabilities)
        report_check("max |scratch - true|", float(np.max(np.abs(ours - true))), self.tolerance)
        report_check("max |np.choice - true|", float(np.max(np.abs(theirs - true))), self.tolerance)
        report_check("max |scratch - np.choice|", float(np.max(np.abs(ours - theirs))), self.tolerance)
        print("  (draw-by-draw equality is not expected: NumPy's internal algorithm differs)")


def main() -> None:
    """Driver: run all scenarios, the edge cases, the ELI5 walkthrough, the
    exercise solutions, and save every figure."""
    random.seed(SEED)  # re-seed at the entry point (guide rule)
    np.random.seed(SEED)
    section("MATH-006 | Probability: Random Variables, Distributions, Expectation, Variance")
    print(f"runtime: Python {sys.version.split()[0]}, numpy {np.__version__},"
          f" matplotlib {matplotlib.__version__} (Agg)")
    print(f"figures directory: {FIGURES_DIR}")
    RandomVariableScenario().run()
    NextTokenScenario().run()
    DistributionGalleryScenario().run()
    DecodingScenario().run()
    EdgeCaseScenarios().run_all()
    eli5_walkthrough()
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()
    section("Figures")
    save_fig1_next_token_distribution()
    save_fig2_lln_convergence()
    save_fig3_distribution_gallery()
    save_fig4_decoding_transformations()
    section("MATH-006 module finished")


if __name__ == "__main__":
    main()
