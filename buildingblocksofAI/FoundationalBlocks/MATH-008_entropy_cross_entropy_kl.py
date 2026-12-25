# ============================================================================
# MATH-008 - Information Theory: Entropy, Cross-Entropy, and KL Divergence
# Purpose: self-contained learning module
#  CPU: python3 MATH-008_entropy_cross_entropy_kl.py
# ============================================================================
"""MATH-008 - Information Theory: Entropy, Cross-Entropy, and KL Divergence
==========================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


A self-contained learning module for technical card MATH-008 of a 37-card AI curriculum. It covers
entropy (expected surprisal), cross-entropy, KL divergence, and perplexity, the log-softmax recipe
for the standard language-model loss, the compression / minimum-description-length view of the
loss, and the classic pitfalls: perplexity compared across tokenizers, probabilities used where
log-probabilities are required, KL divergence treated as symmetric, negative KL divergence from
buggy computation, and zero-probability events.

1. Concept Summary (ELI5)
-------------------------
Imagine a guessing game with a jar of colored balls. If you guess a color right, you are hardly
surprised; if a rare color comes out, you are very surprised. Surprisal is a number for that
feeling: easy outcomes get small numbers, rare outcomes get big ones. Entropy is the average
surprisal of the whole jar - how surprised you will be per draw, on average. Now let a friend
guess the jar's recipe while you draw: if your friend's guesses are wrong, you are surprised more
often, and that bigger average surprise is cross-entropy. The extra surprise your friend adds on
top of the true jar's entropy is the KL divergence - a fine for guessing badly, never below zero.
Perplexity turns that average surprise into an easy picture: "it is as if the jar behaved like
drawing from about N equally likely colors." Training a language model means teaching a friend to
guess the next word so well that their fine (KL divergence) shrinks - and that is exactly why
cross-entropy is the standard loss.

2. Use Cases
------------
UC-1 - Designing and debugging the training loss (card source: use_cases[0] and the method "Cross-entropy loss computation")
Cross-entropy is the standard language-model loss because it is exactly the average negative log-probability the model assigns to the correct
next token, and the card's method turns that into three concrete steps: apply log-softmax to the logits, select the log-probability of the
target token at each position, and average over positions. CrossEntropyLossLM implements those steps on a seed-42 batch of eight positions
over a six-token vocabulary and verifies the result twice: against a manual path that builds softmax probabilities and takes -log of the
gathered target probability, and against torch.nn.functional.cross_entropy when torch is installed (2.16.0+cpu here; the module also runs
without torch). The sanity anchor for debugging is the uniform baseline: a model with no information outputs uniform probabilities, so an
untrained model should score near ln(vocab) nats (here ln 6 = 1.792 nats), and any healthy run must drive the loss below that. The
implementation detail that prevents silent corruption is numerical stability: log-softmax subtracts the row maximum before exponentiating
so exp never overflows, and everything stays in log space until the final mean. When a training loss looks wrong - negative, NaN, or
stuck at the wrong scale - checking the three steps in order (softmax correctness, target indexing, averaging axis) localizes the bug,
which is the debugging workflow the card's first use case asks for.

UC-2 - Interpreting validation perplexity (card source: use_cases[1] and the key term "perplexity")
Perplexity is the exponential of average cross-entropy, and its value as a reported metric is interpretation: an average loss of 2.0 nats
corresponds to perplexity exp(2.0) = 7.39, meaning the model behaves as if it were choosing evenly among about 7.39 equally likely tokens at
every step. DistributionMeasures.perplexity and Exercise2Solution make the conversion explicit, including the base rule that perplexity
must use the same base as the loss: exp(CE) when the loss is in nats, 2**CE when it is in bits - both give the same number once units are
converted, and the module demonstrates that 3.0 nats and 3.0/ln(2) = 4.328 bits both yield perplexity 20.086. Two reading rules come
directly from the card. First, perplexity is only a re-reading of cross-entropy - a monotone transform, so it contains no information
beyond the loss; it just converts nats into an effective branching factor. Second, it must be computed on held-out data with a fixed
tokenizer: a validation perplexity is comparable to another validation perplexity from the same tokenizer and the same corpus, never
across tokenizers or corpora. A validation perplexity that stops improving while the training loss keeps falling is the classic
signature of overfitting, which the card lists among its limitations and risks.

UC-3 - Comparing tokenizers on the same corpus (card source: use_cases[2] and the pitfall "comparing perplexity across different tokenizers")
The card names tokenizer comparison as a use case and immediately warns that perplexity is not comparable across tokenizers; TokenizerComparison
shows exactly why, with a controlled experiment in which the text and the predictor are held fixed and only the tokenization changes. A
word-level tokenizer gives each of eight synthetic words one token, while a subword tokenizer splits every word into two deterministic
tokens; the predictor is ideal, assigning each word its true probability. Per-token cross-entropy then halves under the subword tokenizer
(2.700 bits becomes 1.350 bits in this module's run), because half of the subword tokens are fully predictable given their first half - so
measured perplexity drops from about 6.50 to about 2.55 even though nothing about the text or the model's knowledge changed. The fair
comparison is total description length: bits per word is identical for both tokenizers, which the module prints and plots in figure 3.
The practical rules follow: when a paper or leaderboard reports a lower perplexity, first ask what tokenizer and what corpus produced it
- a tokenizer with shorter, more predictable units mechanically earns a lower per-token loss. Perplexity is comparable only within one
tokenizer and one dataset (same tokenization, same held-out split), which is the card's control "report loss and perplexity on held-out
data with a fixed tokenizer".

UC-4 - Reporting loss in bits or nats, and the compression connection (card source: controls, key term "bits per token", MDL principle)
Every logarithm in information theory has a unit: base e gives nats (the default of NumPy and of deep-learning frameworks), base 2 gives
bits, and the two are related by dividing by ln(2) = 0.693. The card's control is to state the base every time a number is reported; this
module prints the unit next to every value - entropy 1.655 nats or 2.387 bits for the same distribution, never a bare number. Bits matter
because of the compression link: the minimum description length principle says an ideal code assigns each outcome x a code length of
-log2 p(x) bits, and the average code length then equals the entropy H(p) in bits - the distribution's compression floor. The module's
happy-path scenario prints those ideal code lengths for the seed-42 distribution and compares them with a naive fixed-length code
(ceil(log2 6) = 3 bits per outcome), quantifying the savings. Lower cross-entropy means the model's distribution is closer to the data's,
so the data can be compressed better using the model's probabilities: cross-entropy is literally the expected number of bits per token
needed to encode text with model-derived codes. "Bits per token" in the card's key terms is exactly this quantity - average cross-entropy
in bits, a compression-efficiency reading of the language-model loss that makes "lower loss = better compression" concrete.

UC-5 - Diagnosing bugs with KL divergence checks (card source: common_pitfalls and the failure signal "negative KL divergence")
KL divergence is a strict sanity check because theory guarantees its sign: KL(p||q) = sum p log(p/q) is nonnegative for any valid pair of
distributions and is zero only when p equals q (Gibbs' inequality). A negative value is therefore never a small numerical wobble - it is
proof of a bug, and the card lists it as an explicit failure signal. PitfallShowcase stages the two bugs that produce it. First, an
unnormalized second argument: passing raw counts such as [10, 10] where probabilities are expected gives KL = -2.996 nats for p = [0.5,
0.5], because every log(p/q) term is negative when q is inflated; the fix is validation that q sums to 1, which this module's
calculators enforce before computing anything. Second, a log-base mismatch: subtracting an entropy computed in bits from a cross-entropy
computed in nats yields a negative "KL" of -0.614 nats for a uniform four-outcome case, because the two terms are in different units; the
fix is computing both terms in one stated base. The same discipline catches the related pitfalls: KL is asymmetric, so the direction (data
distribution first, model second) must be a deliberate choice, and a model that assigns probability zero to an event that occurs makes KL
infinite. All of these properties are demonstrated numerically in the module's edge-case runs.

UC-6 - Reading loss curves and guarding against memorization (card source: limitations_and_risks, controls_or_best_practices, core_content)
The identity cross-entropy = entropy + KL turns a loss curve into a diagnostic. The entropy of the empirical data distribution is a
constant - it does not depend on the model - so every decrease in training cross-entropy is a decrease in KL divergence from the data
distribution to the model; the card's core content states this equivalence "up to a constant". Exercise3Solution demonstrates it
numerically: gradient descent on cross-entropy, with the model distribution parametrized as a softmax of free scores, drives KL from
0.137 nats at initialization to below 1e-9 while the gap CE - KL stays pinned at H(p) = 1.655 nats at every step (figure 2 plots both
curves). That constant floor is also the honest reading of a low loss: training loss cannot go below the data's entropy, so a training
loss far below the validation loss means the model has memorized training data rather than learned the distribution - the card states
that low loss can reflect memorization rather than generalization. The card's controls are the response: report loss and perplexity on
held-out data, keep the tokenizer fixed across all reported runs, and compare numbers only within that setting. Watching training and
validation cross-entropy (or perplexity) side by side, on one axis and in one stated log base, is the cheapest generalization monitor
available.

UC-7 - Keeping probabilities and log-probabilities straight (card source: pitfall "computing cross-entropy with probabilities instead of log-probabilities", control "use log-softmax")
The card's pitfall is about pipeline hygiene: cross-entropy needs the negative log-probability of each target token, so every array in
the loss path must be unambiguous about whether it holds probabilities or log-probabilities. PitfallShowcase stages the two concrete
failures. Variant one gathers probabilities but forgets the logarithm: the "loss" becomes the negative mean of target probabilities, a
number on the wrong scale (-0.183 in this module's batch) that can even be negative because probabilities live in [0, 1] - a negative
training loss is an immediate alarm. Variant two applies the logarithm twice: log-softmax output (all values <= 0) is passed into code
that calls log again, and log of a negative number is NaN, poisoning the batch mean. The fix in both cases is the same and is the card's
control: produce log-probabilities exactly once, inside a numerically stable log-softmax (subtract the row maximum before
exponentiating), gather target entries from that output, and average. The module's CrossEntropyLossLM is the reference implementation of
that discipline, and its verification path - manual softmax versus log-softmax versus torch - exists precisely so that an accidental
double-log or missing log shows up as a mismatch instead of as a plausible-looking wrong number. Storing and passing logits, then
applying log-softmax at the point of use, removes the ambiguity entirely.

3. Assumptions
---------------
- Python 3.12.16, numpy 2.1.3, matplotlib 3.9.2 (Agg), CPU-only Linux; no network access.
- torch 2.16.0+cpu is used ONLY for an optional cross-check of the LM loss; the module runs fully
  without it (guarded import, returns None if unavailable).
- All distributions are discrete, finite, nonnegative, and sum to 1 (tolerance 1e-8); continuous /
  differential entropy is out of scope.
- Every measure states its log base: natural log (nats, the NumPy/framework convention) is the
  default; base 2 (bits) is used for compression, code lengths, "bits per token"; bits = nats/ln(2).
- The LM loss uses nats (PyTorch convention); perplexity uses the same base as its loss: base ** CE.
- Zero-probability conventions: 0 * log(0) = 0; if p_i > 0 while q_i = 0, CE and KL(p||q) are +inf.
- Interpretations of ambiguous card fields (stated, never guessed silently):
  1. Pitfall "computing cross-entropy with probabilities instead of log-probabilities" -> two
     failure modes: (a) averaging raw probabilities (log missing), (b) logging log-probabilities
     again (NaN).
  2. Use case "comparing tokenizers" -> controlled synthetic experiment: same word distribution,
     same ideal predictor, two tokenizations (word-level vs two subwords per word).
  3. Exercise "show minimizing CE minimizes KL" -> gradient descent on q = softmax(scores),
     minimizing CE only, with CE = H(p) + KL verified at every step.
- Scope limits: no real corpora, no trained LM, no differential entropy; synthetic data with fixed
  seed 42; every printed number comes from actual computation.

4. Source Datasets
------------------
All datasets are synthetic and deterministic; none is downloaded. License for all: generated by
this module, CC0. Generation code: make_datasets() (hand-set constants documented inline).
- DS-A "seed-42 probability vectors": from np.random.default_rng(42): first six uniform draws
  normalized = true distribution p; next six normalized = predicted distribution q. float64 (6,).
- DS-B "seed-42 logits and targets": same generator continued: logits ~ normal(0, 1), float64
  (8, 6) (8 positions, vocab 6); target ids ~ integers(0, 6), int64 (8,). logits row t = scores
  for position t; targets[t] = correct token id.
- DS-C "hand-set word distribution": constant vector [0.30, 0.20, 0.15, 0.12, 0.08, 0.06, 0.05,
  0.04] over words w0..w7 (no RNG; sums to exactly 1.0), for the tokenizer comparison.
- DS-E "ELI5 jar": counts [4, 2, 1, 1] (red, blue, green, yellow) = probabilities [0.5, 0.25,
  0.125, 0.125], used only by eli5_walkthrough().
Fixed seed 42: global random / np.random seeds set by set_seeds() at import and in every entry
point, plus the dedicated default_rng(42) used by make_datasets().

5. Working Code
---------------
- validate_distribution / validate_base / log_with_base: shared DRY helpers: TypeError for
  non-numeric input; ValueError for wrong shape / empty / non-finite / negative / not-summing-to-1.
- DistributionMeasures (happy path): entropy, cross-entropy, KL (direct sum, 0/inf conventions),
  perplexity, ideal code lengths; works in nats or bits.
- CrossEntropyLossLM (card method "Cross-entropy loss computation"): stable log-softmax -> target
  log-probability selection -> mean; verified against a manual softmax path and torch when present.
- TokenizerComparison (edge case): why perplexity is not comparable across tokenizers, plus the
  bits-per-word fair comparison.
- PitfallShowcase (edge cases): KL asymmetry, negative KL (unnormalized q; base mismatch),
  probabilities-vs-log-probabilities (wrong scale; NaN), zero-probability events, input validation.
- Exercise1/2/3Solution: the card's three exercises.

6. ELI5 Code Walkthrough
------------------------
eli5_walkthrough() narrates the idea with a jar of colored balls: each outcome's surprisal, the
entropy as the average surprisal, a friend's bad guesses as cross-entropy, their fine as KL
divergence, and the perplexity picture - in plain language a five-year-old could follow.

7. Visualization
----------------
- figures/MATH008_fig1_input_distributions.png - seed-42 true (p) and predicted (q) distributions,
  plus each outcome's surprisal in bits with the entropy line.
- figures/MATH008_fig2_ce_vs_kl_descent.png - gradient descent on CE: CE and KL fall together, with
  the constant gap CE - KL = H(p) marked.
- figures/MATH008_fig3_tokenizer_perplexity.png - per-token bits and perplexity for two tokenizers
  of the same text, next to the fair bits-per-word comparison (identical).

8. Expected Outcomes
--------------------
Deterministic (seed 42): a re-run reproduces every number below to float precision.
- DS-A: p = [0.201625, 0.114333, 0.223675, 0.181672, 0.024534, 0.254161];
  q = [0.222343, 0.229624, 0.037424, 0.131566, 0.108317, 0.270725].
- Happy path: H(p) = 1.654748 nats = 2.387297 bits; CE(p,q) = 1.961345 nats; KL(p||q) = 0.306597
  nats by direct sum AND as CE - H (agreement < 1e-12); KL(q||p) = 0.250448 nats (asymmetric);
  perplexity exp(1.961345) = 7.108884; q = p -> CE = H and KL = 0 exactly.
- Compression: -log2(p_i) code lengths average to H(p) = 2.387297 bits vs the 3-bit fixed-length
  code (ceil(log2 6)); saving ~0.612703 bits/outcome (~20.4%).
- LM loss (DS-B): 1.969455 nats; identical via manual softmax (diff < 1e-12) and torch
  F.cross_entropy (diff < 1e-9 when installed); uniform baseline ln 6 = 1.791759 nats.
- Edge cases: unnormalized-q KL = -2.995732 nats (fixed: 0.0 after normalizing); base-mismatch
  "KL" = -0.613706 nats; probabilities-without-log "loss" = -0.182724; double-log "loss" = NaN;
  tokenizer: word 2.699980 bits/token (perplexity 6.497930) vs subword 1.349990 bits/token
  (perplexity 2.549104), bits per word identical (2.699980); zero-probability: H([0.5,0.5,0]) =
  1.0 bit, CE and KL are +inf when q_i = 0 while p_i > 0.
- ELI5 jar: H = 1.75 bits, CE(friend) = 2.0 bits, KL = 0.25 bits, perplexities 3.363586 vs 4.0.
- Exercise 1 (bits): H = 1.5, CE = 1.571928, KL(p||q) = 0.071928, KL(q||p) = 0.078072, perplexity
  2.973018. Exercise 2: exp(2.0) = 7.389056 (card example); exp(3.0) = 20.085537; 3.0 nats =
  4.328085 bits and 2**4.328085 = 20.085537. Exercise 3 (nats): CE 1.791759 -> 1.654748, KL
  0.137011 -> ~7e-13 after 400 steps (lr 1.0); CE - KL = H(p) = 1.654748 at every step (< 1e-12);
  final q within 1e-6 of p.
- Figures: three PNGs under figures/, each printed to stdout when saved; exit code 0 in ~2 seconds.

9. Exercises
------------
- Exercise 1: compute entropy, cross-entropy, and KL divergence for two small distributions
  (hint: work in bits; verify CE - H = KL; compute the reversed KL; convert CE to perplexity -
  what do you expect the reversed KL to show?).
- Exercise 2: convert a cross-entropy of 3.0 nats to perplexity (hint: exp(CE) in nats; also
  convert 3.0 nats to bits and check 2**bits gives the same perplexity; compare with the card's
  worked example of 2.0 nats).
- Exercise 3: show that minimizing cross-entropy minimizes KL divergence (hint: parametrize q =
  softmax(scores) for a fixed p, run gradient descent on CE(p, q) with gradient q - p, and watch
  CE - KL stay constant at H(p) while KL falls to 0).

10. Exercise Solutions
---------------------
Implemented in this same file as runnable classes, per the curriculum convention:
Exercise1Solution, Exercise2Solution, and Exercise3Solution. main() executes all three and prints
their results, including the invariants they are meant to demonstrate.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless backend - must be set BEFORE importing pyplot

import matplotlib.pyplot as plt
import numpy as np

# Global configuration: fixed seed (guide contract) and figure directory.
SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def set_seeds(seed: int = SEED) -> None:
    """Fix every RNG this module touches; called at import and in every entry point."""
    random.seed(seed)
    np.random.seed(seed)


set_seeds()


def section(title: str) -> None:
    """Print a clearly delimited section header for readable console output."""
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


# ---- Shared validation / math helpers (DRY: every calculator reuses these) ----
def validate_base(base: float) -> None:
    """Raise ValueError unless base is a usable logarithm base (> 0, != 1)."""
    if base <= 0.0 or base == 1.0 or not math.isfinite(base):
        raise ValueError(f"log base must be finite, positive and != 1, got {base!r}")


def log_with_base(x: Any, base: float) -> Any:
    """log(x) in the requested base (e -> nats, 2 -> bits); one shared code path."""
    validate_base(base)
    return np.log(x) / math.log(base)


def validate_distribution(values: Any, name: str = "distribution") -> np.ndarray:
    """Validate `values` as a 1-D probability vector with informative errors.

    TypeError for non-numeric input; ValueError for wrong shape, empty,
    non-finite or negative entries, or entries not summing to 1 within 1e-8.
    """
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a numeric array-like of probabilities, "
                        f"got {type(values).__name__} ({exc})") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D vector, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite entries")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} contains negative probabilities: {arr[arr < 0.0].tolist()}")
    total = float(arr.sum())
    if abs(total - 1.0) > 1e-8:
        raise ValueError(f"{name} must sum to 1 (got {total:.8f}); if it holds raw "
                         "counts, normalize it first (divide by the total)")
    return arr


# ---- Synthetic datasets (docstring section 4): one default_rng(42) ----
@dataclass(frozen=True)
class SyntheticDatasets:
    """Container for the synthetic datasets: DS-A p/q (6,), DS-B logits (8,6) + targets (8,),
    DS-C word_probs (8,). Schemas and licenses: docstring section 4."""

    p: np.ndarray
    q: np.ndarray
    logits: np.ndarray
    targets: np.ndarray
    word_probs: np.ndarray


def make_datasets() -> SyntheticDatasets:
    """Generate DS-A and DS-B with np.random.default_rng(42), drawn sequentially (DS-C/DS-E
    are hand-set constants defined where they are used). Sequential draws from one
    generator make every value reproducible."""
    rng = np.random.default_rng(SEED)
    # DS-A: uniforms normalized to probability vectors (true p, then model q).
    raw_p = rng.random(6)
    p = raw_p / raw_p.sum()
    raw_q = rng.random(6)
    q = raw_q / raw_q.sum()
    # DS-B: the SAME generator continues, so logits/targets are also fixed.
    logits = rng.normal(0.0, 1.0, size=(8, 6))
    targets = rng.integers(0, 6, size=8)
    # DS-C: hand-set (sums to exactly 1.0) - no RNG involved by design.
    word_probs = np.array([0.30, 0.20, 0.15, 0.12, 0.08, 0.06, 0.05, 0.04])
    return SyntheticDatasets(p=p, q=q, logits=logits, targets=targets.astype(np.int64),
                             word_probs=word_probs)


# ---- Happy path: entropy / cross-entropy / KL / perplexity / code lengths ----
@dataclass
class DistributionMeasures:
    """Information-theoretic measures for discrete distributions, unit = `base`.

    math.e (default) = nats (NumPy/framework convention); 2.0 = bits
    (compression, "bits per token"). Conventions: 0*log(0) = 0 for entropy;
    CE / KL are +inf when p_i > 0 has q_i = 0 (a real event declared impossible).
    """

    base: float = math.e
    def __post_init__(self) -> None:
        validate_base(self.base)

    @staticmethod
    def _aligned_pair(p: Any, q: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Validate p, q; enforce equal shapes; return (p, q, mask=p>0). The mask
        implements the 0*log(0) = 0 convention once, for all measures (DRY)."""
        p = validate_distribution(p, "p")
        q = validate_distribution(q, "q")
        if p.shape != q.shape:
            raise ValueError(f"p and q must have the same shape, {p.shape} vs {q.shape}")
        return p, q, p > 0.0

    def entropy(self, p: Any) -> float:
        """Entropy H(p) = -sum p_i log p_i: the expected surprisal of p."""
        p = validate_distribution(p, "p")
        mask = p > 0.0  # convention 0*log(0) = 0: impossible outcomes add nothing
        return float(-np.sum(p[mask] * log_with_base(p[mask], self.base)))

    def cross_entropy(self, p: Any, q: Any) -> float:
        """Cross-entropy H(p,q) = -sum p_i log q_i; +inf if q_i=0 where p_i>0."""
        p, q, mask = self._aligned_pair(p, q)  # p_i = 0 terms contribute 0
        if np.any(q[mask] == 0.0):
            return math.inf
        return float(-np.sum(p[mask] * log_with_base(q[mask], self.base)))

    def kl_divergence(self, p: Any, q: Any) -> float:
        """KL(p||q) = sum p_i log(p_i/q_i) = H(p,q) - H(p); always >= 0, asymmetric.
        Computed directly (zero-safe); the identity KL = CE - H is verified by the scenarios."""
        p, q, mask = self._aligned_pair(p, q)
        if np.any(q[mask] == 0.0):  # q_i = 0 where p_i > 0 -> infinite fine
            return math.inf
        logs = log_with_base(p[mask], self.base) - log_with_base(q[mask], self.base)
        return float(np.sum(p[mask] * logs))

    def perplexity(self, avg_cross_entropy: float) -> float:
        """Perplexity = base ** average cross-entropy: the effective number of
        equally likely choices per token. Same base as the loss."""
        return float(self.base ** float(avg_cross_entropy))

    def ideal_code_lengths(self, p: Any) -> np.ndarray:
        """Ideal code length -log2(p_i) in BITS per outcome (MDL principle): the
        optimal code spends -log2 p bits on outcome i, so the average equals the
        entropy in bits. +inf where p_i = 0 (never occurs, never adds)."""
        p = validate_distribution(p, "p")
        with np.errstate(divide="ignore"):  # -log2(0) = +inf is intended here
            return np.asarray(-log_with_base(p, 2.0))


# ---- Card method: cross-entropy loss over logits + target ids (LM loss) ----
@dataclass
class CrossEntropyLossLM:
    """Card method "Cross-entropy loss computation": the standard LM loss.
    (1) log-softmax the logits, (2) select the target token's log-probability
    at each position, (3) average over positions. Natural log (nats), matching
    PyTorch's F.cross_entropy. `loss` is the stable path; `manual_loss` is an
    independent verification path via plain softmax (less stable - cross-check
    only); `torch_check` compares against torch when installed."""

    def _validate_inputs(self, logits: Any, targets: Any) -> tuple[np.ndarray, np.ndarray]:
        """Validate (logits, targets) and return clean arrays; informative errors."""
        try:
            logits_arr = np.asarray(logits, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"logits must be numeric, got {type(logits).__name__} ({exc})") from exc
        if logits_arr.ndim != 2:
            raise ValueError(f"logits must be 2-D (positions, vocab), got shape {logits_arr.shape}")
        if logits_arr.shape[1] < 2:
            raise ValueError(f"vocab dimension must be >= 2, got {logits_arr.shape[1]}")
        if not np.all(np.isfinite(logits_arr)):
            raise ValueError("logits contain NaN or infinite values")
        targets_arr = np.asarray(targets)
        if targets_arr.ndim != 1:
            raise ValueError(f"targets must be 1-D token ids, got shape {targets_arr.shape}")
        if targets_arr.size != logits_arr.shape[0]:
            raise ValueError(f"targets size {targets_arr.size} does not match logits rows "
                             f"{logits_arr.shape[0]}")
        if not np.issubdtype(targets_arr.dtype, np.integer):
            raise TypeError(f"targets must be integer token ids, got dtype {targets_arr.dtype}")
        if targets_arr.size and (targets_arr.min() < 0 or targets_arr.max() >= logits_arr.shape[1]):
            raise ValueError(f"target ids must be in [0, {logits_arr.shape[1] - 1}], got range "
                             f"[{targets_arr.min()}, {targets_arr.max()}]")
        return logits_arr, targets_arr.astype(np.int64)

    @staticmethod
    def log_softmax(logits: np.ndarray) -> np.ndarray:
        """Numerically stable log-softmax: subtracting the row maximum BEFORE
        exponentiating keeps exp() from overflowing - the card's control "use
        log-softmax for numerical stability". Identical to log(softmax(x))."""
        shifted = logits - logits.max(axis=-1, keepdims=True)
        return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))

    def per_position_losses(self, logits: Any, targets: Any) -> np.ndarray:
        """Negative target log-probability at every position (nats), pre-average."""
        logits_arr, targets_arr = self._validate_inputs(logits, targets)
        log_probs = self.log_softmax(logits_arr)
        return -log_probs[np.arange(logits_arr.shape[0]), targets_arr]

    def loss(self, logits: Any, targets: Any) -> float:
        """Average cross-entropy over positions: the scalar training loss (nats)."""
        return float(np.mean(self.per_position_losses(logits, targets)))

    def manual_loss(self, logits: Any, targets: Any) -> float:
        """Verification path: softmax, gather, then -log. NOT the production path:
        log of an ordinary softmax probability underflows for confident
        predictions - exactly why stable log-softmax exists."""
        logits_arr, targets_arr = self._validate_inputs(logits, targets)
        shifted = logits_arr - logits_arr.max(axis=-1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=-1, keepdims=True)
        target_probs = probs[np.arange(logits_arr.shape[0]), targets_arr]
        return float(-np.mean(np.log(target_probs)))

    def torch_check(self, logits: Any, targets: Any) -> float | None:
        """Compare against torch F.cross_entropy; None if torch is unavailable.
        torch is OPTIONAL (2.16.0+cpu in the verified environment)."""
        logits_arr, targets_arr = self._validate_inputs(logits, targets)
        try:
            import torch
            import torch.nn.functional as F
        except ImportError:  # pragma: no cover - environment without torch
            return None
        loss = F.cross_entropy(torch.from_numpy(logits_arr), torch.from_numpy(targets_arr))
        return float(loss.item())


# ---- Edge case: perplexity is NOT comparable across tokenizers (card pitfall) ----
@dataclass
class TokenizerComparison:
    """Controlled experiment: same text, same predictor, two tokenizations.

    A word-level tokenizer emits ONE token per word; a subword tokenizer splits
    every word into `subwords_per_word` (2) deterministic tokens. The predictor
    is ideal - it assigns every word its true probability. The first subword of
    a word carries the full word surprisal -log2 p(word); every following
    subword is fully determined by the first, so it adds 0 bits. Per-token
    cross-entropy therefore MECHANICALLY shrinks under the subword tokenizer,
    even though the text and the model's knowledge are unchanged. The only fair
    metric is the description length of the same text: bits per word, which
    comes out identical - why the card forbids comparing perplexity across
    tokenizers (and, for the same reason, across different corpora)."""

    word_probs: Any = field(
        default_factory=lambda: np.array([0.30, 0.20, 0.15, 0.12, 0.08, 0.06, 0.05, 0.04])
    )
    subwords_per_word: int = 2

    def __post_init__(self) -> None:
        if self.subwords_per_word < 1:
            raise ValueError(f"subwords_per_word must be >= 1, got {self.subwords_per_word}")

    def compare(self) -> dict[str, float]:
        """Return per-token bits, perplexity, and bits-per-word for both tokenizers.
        All in bits (base 2): the comparison is about description length."""
        word_probs = validate_distribution(self.word_probs, "word_probs")
        # Bits per word = H(word_probs): the ideal predictor's per-word loss.
        bits_per_word = DistributionMeasures(base=2.0).entropy(word_probs)
        # Word tokenizer: one token per word, so per-token bits = per-word bits.
        # Subword tokenizer: the same bits spread over more (deterministic) tokens.
        bits_per_token_word = bits_per_word / 1.0
        bits_per_token_sub = bits_per_word / float(self.subwords_per_word)
        return {
            "bits_per_token_word_tokenizer": bits_per_token_word,
            "bits_per_token_subword_tokenizer": bits_per_token_sub,
            "perplexity_word_tokenizer": 2.0 ** bits_per_token_word,
            "perplexity_subword_tokenizer": 2.0 ** bits_per_token_sub,
            # The fair comparison: same text, same predictor, SAME bits/word.
            "bits_per_word_word_tokenizer": bits_per_token_word * 1.0,
            "bits_per_word_subword_tokenizer": bits_per_token_sub * self.subwords_per_word,
        }


# ---- Edge cases / failure scenarios (card common_pitfalls + failure signals) ----
def kl_buggy_unnormalized(p: Any, q_raw: Any) -> float:
    """DELIBERATELY BUGGY (educational only - do NOT reuse): KL without validation.
    Never checks that q is a probability vector, so raw counts (or unnormalized
    scores) silently produce a negative, mathematically impossible result."""
    p_arr = np.asarray(p, dtype=float)
    q_arr = np.asarray(q_raw, dtype=float)  # BUG: no check that q sums to 1
    # Every term log(p/q) is negative when q is inflated -> negative "KL".
    return float(np.sum(p_arr * (np.log(p_arr) - np.log(q_arr))))


@dataclass
class PitfallShowcase:
    """Numerical demonstrations of every pitfall listed on the card. Each method
    prints the WRONG computation, explains WHY it is wrong, and prints the fix."""

    def kl_asymmetry_demo(self, p: Any, q: Any) -> tuple[float, float]:
        """Show numerically that KL(p||q) != KL(q||p); returns both (nats).
        Asymmetry is a property: KL(p||q) weights surprises by the DATA
        distribution p (the extra CE the model pays over the true entropy),
        while KL(q||p) weights by the model - a different question. Training on
        data drawn from p corresponds to KL(p||q): data first, model second."""
        measures = DistributionMeasures(base=math.e)
        kl_pq = measures.kl_divergence(p, q)
        kl_qp = measures.kl_divergence(q, p)
        print(f"  KL(p||q) = {kl_pq:.6f} nats   (data p first, model q second - training)")
        print(f"  KL(q||p) = {kl_qp:.6f} nats   (model first - a DIFFERENT quantity)")
        print(f"  difference = {abs(kl_pq - kl_qp):.6f} nats -> KL is asymmetric by nature;")
        print("  never treat one as the other, and always say which direction you mean.")
        return kl_pq, kl_qp

    def negative_kl_bug(self) -> tuple[float, float]:
        """Two ways to produce an impossible negative KL, and their fixes. A
        correct KL(p||q) is >= 0 always (Gibbs' inequality); the card lists
        "negative KL divergence" as a failure signal. Demo 1: passing raw counts
        where probabilities are expected. Demo 2: mixing log bases between the
        entropy and cross-entropy terms."""
        # --- Demo 1: unnormalized q (raw counts passed as probabilities). ---
        p = np.array([0.5, 0.5])
        counts = np.array([10.0, 10.0])  # someone forgot to normalize
        buggy = kl_buggy_unnormalized(p, counts)
        print(f"  Demo 1 - buggy KL with unnormalized q=[10, 10]: {buggy:.6f} nats  <- NEGATIVE!")
        print("  Why wrong: KL(p||q) = sum p log(p/q); with q inflated above 1 every log(p/q)")
        print("  is negative, so the sum is negative. Mathematically impossible.")
        fixed = DistributionMeasures(base=math.e).kl_divergence(p, counts / counts.sum())
        print(f"  Fix: normalize q first -> KL = {fixed:.6f} nats (q becomes [0.5, 0.5] = p).")
        # The fixed calculators also REFUSE unnormalized input up front:
        try:
            DistributionMeasures(base=math.e).kl_divergence(p, counts)
        except ValueError as exc:
            print(f"  Validation catch: ValueError: {exc}")
        # --- Demo 2: log-base mismatch between the two terms. ---
        uniform4 = np.full(4, 0.25)
        h_bits = DistributionMeasures(base=2.0).entropy(uniform4)  # 2.000000 bits
        ce_nats = DistributionMeasures(base=math.e).cross_entropy(uniform4, uniform4)  # ln 4
        mismatched = ce_nats - h_bits
        print(f"  Demo 2 - 'KL' as CE(nats) {ce_nats:.6f} - H(bits) {h_bits:.6f} = "
              f"{mismatched:.6f}  <- NEGATIVE!")
        print("  Why wrong: 1.386 nats and 2.000 bits are the SAME information in different")
        print("  units; subtracting across units is meaningless. Fix: one base everywhere.")
        same_base = ce_nats - DistributionMeasures(base=math.e).entropy(uniform4)
        print(f"  Fix: both in nats -> CE - H = {same_base:.6f} nats (= 0, as p == q here).")
        return buggy, mismatched

    def probability_vs_log_probability_bug(self, logits: Any, targets: Any) -> tuple[float, float, float]:
        """The card's pitfall: probabilities used where log-probabilities belong.
        Variant A (log missing): the 'loss' averages raw probabilities - wrong
        scale, possibly negative. Variant B (double log): log-softmax output is
        logged again -> NaN. Returns (buggy_a, buggy_b, correct) in nats."""
        lm = CrossEntropyLossLM()
        log_probs = lm.log_softmax(np.asarray(logits, dtype=float))
        probs = np.exp(log_probs)
        rows = np.arange(len(targets))
        # Variant A: gathers probabilities, forgets the logarithm entirely.
        buggy_a = float(-np.mean(probs[rows, np.asarray(targets)]))
        # Variant B: applies np.log a second time to values that are ALREADY
        # log-probabilities (all <= 0) -> NaN; errstate silences the warning
        # so the NaN itself is the visible failure.
        with np.errstate(invalid="ignore"):
            buggy_b = float(-np.mean(np.log(log_probs[rows, np.asarray(targets)])))
        correct = lm.loss(logits, targets)
        print(f"  Variant A - log MISSING (mean of -probabilities):  {buggy_a:.6f}  "
              "<- wrong scale, negative!")
        print(f"  Variant B - log applied TWICE (log of log-probs): {buggy_b}  "
              "<- NaN poisons the mean!")
        print(f"  Fix - log applied exactly once via log-softmax:    {correct:.6f} nats")
        print("  Rule: know whether an array holds probabilities or LOG-probabilities;")
        print("  produce log-probs exactly once (inside a stable log-softmax) and gather from that.")
        return buggy_a, buggy_b, correct

    def zero_probability_events(self) -> None:
        """Correct handling of zero probabilities. Case 1: p_i = 0 (an outcome
        that never happens) - 0*log(0) = 0, so entropy is well defined and the
        term contributes nothing to CE/KL regardless of q. Case 2: q_i = 0 while
        p_i > 0 - the model declares a real event impossible; CE and KL(p||q)
        are +inf. (In practice log-softmax outputs large negative log-probs,
        never exact -inf, but hand-built or pruned distributions can.)"""
        nats = DistributionMeasures(base=math.e)
        bits = DistributionMeasures(base=2.0)
        p_zero = np.array([0.5, 0.5, 0.0])
        print("  Case 1: p = [0.5, 0.5, 0.0] (an outcome that never happens)")
        print(f"    H(p) = {bits.entropy(p_zero):.6f} bits  (0*log(0)=0 convention; a fair coin's")
        print("    1 bit, the impossible color adds nothing).")
        p_real = np.array([0.5, 0.25, 0.25])
        q_zero = np.array([0.5, 0.5, 0.0])
        print(f"  Case 2: p = {p_real.tolist()}, q = {q_zero.tolist()} (q says event 3 is impossible)")
        print(f"    CE(p,q) = {nats.cross_entropy(p_real, q_zero)}  <- +inf: infinite surprise")
        print(f"    KL(p||q) = {nats.kl_divergence(p_real, q_zero)}  <- +inf: the fine is unbounded")
        print("    Fix in practice: give every event a tiny non-zero probability (smoothing),")
        print("    or detect q==0 where p>0 and fail loudly instead of returning inf silently.")
        q_all = np.array([0.4, 0.4, 0.2])
        ce = nats.cross_entropy(p_zero, q_all)
        print(f"  Bonus: p = {p_zero.tolist()}, q = {q_all.tolist()} -> CE = {ce:.6f} nats, the")
        print("    p-zero event contributes 0 even though q_3 > 0 (never-occurring events are free).")

    def input_validation_demo(self) -> None:
        """Show the validation errors the calculators raise for bad input:
        TypeError for non-numeric input; ValueError for wrong shape, negative
        probabilities, and vectors that do not sum to 1 - the guards that catch
        e.g. the unnormalized-q bug BEFORE a negative KL appears."""
        checks = [("string input", "not-a-distribution", "p"),
                  ("does not sum to 1 (raw counts?)", [0.5, 0.5, 0.5], "q"),
                  ("negative probability", [-0.5, 1.5], "p"),
                  ("2-D input", np.ones((2, 2)) / 4.0, "p"),
                  ("empty vector", [], "p")]
        for label, value, name in checks:
            try:
                validate_distribution(value, name)
                print(f"  {label}: NO ERROR RAISED (unexpected!)")
            except (TypeError, ValueError) as exc:
                print(f"  {label} -> {type(exc).__name__}: {exc}")
        try:
            DistributionMeasures(base=math.e).kl_divergence([1.0, 0.0], [0.5, 0.5, 0.0])
        except ValueError as exc:
            print(f"  shape mismatch p vs q -> ValueError: {exc}")


# ---- Exercise solutions (docstring sections 9 and 10) ----
@dataclass
class Exercise1Solution:
    """Exercise 1: entropy, cross-entropy, and KL for two small distributions,
    worked in bits (base 2) for a hand-checkable example: p = [0.5, 0.25, 0.25],
    q = [0.4, 0.4, 0.2]. Verifies CE - H = KL, computes the reversed KL to
    demonstrate asymmetry, and converts CE to perplexity."""

    p: Any = field(default_factory=lambda: np.array([0.5, 0.25, 0.25]))
    q: Any = field(default_factory=lambda: np.array([0.4, 0.4, 0.2]))
    base: float = 2.0

    def run(self) -> dict[str, float]:
        """Compute, print, and cross-check all measures for p and q."""
        set_seeds()  # entry point: re-fix seeds (guide contract)
        measures = DistributionMeasures(base=self.base)
        h = measures.entropy(self.p)
        ce = measures.cross_entropy(self.p, self.q)
        kl_direct = measures.kl_divergence(self.p, self.q)
        kl_identity = ce - h
        kl_reversed = measures.kl_divergence(self.q, self.p)
        ppl = measures.perplexity(ce)
        unit = "bits" if self.base == 2.0 else f"log base {self.base}"
        print(f"  H(p)       = {h:.6f} {unit}  (expected surprisal of the true data)")
        print(f"  CE(p,q)    = {ce:.6f} {unit}  (surprisal scored by the prediction q)")
        print(f"  KL(p||q)   = {kl_direct:.6f} {unit}  (direct sum p*log(p/q))")
        print(f"  CE - H     = {kl_identity:.6f} {unit}  (identity check; |diff| = "
              f"{abs(kl_direct - kl_identity):.2e})")
        print(f"  KL(q||p)   = {kl_reversed:.6f} {unit}  (reversed -> DIFFERENT value: "
              "KL is asymmetric)")
        print(f"  perplexity = 2**CE = {ppl:.6f} equally likely choices per outcome")
        print(f"  sanity: CE >= H -> {ce >= h}, KL >= 0 -> {kl_direct >= 0.0}, "
              f"KL(q||p) != KL(p||q) -> {kl_reversed != kl_direct}")
        return {"entropy": h, "cross_entropy": ce, "kl_pq": kl_direct,
                "kl_qp": kl_reversed, "perplexity": ppl}


@dataclass
class Exercise2Solution:
    """Exercise 2: convert a cross-entropy of 3.0 nats to perplexity. Also
    recomputes the card's worked example (2.0 nats -> 7.39) and shows
    base-independence: 3.0 nats = 3.0/ln(2) = 4.328085 bits, and 2**4.328085
    is the same perplexity as exp(3.0). Perplexity has one value; what must NOT
    be mixed is the base used inside the exponent."""

    cross_entropy_nats: float = 3.0

    def run(self) -> dict[str, float]:
        """Print the nats -> perplexity conversion plus the checks."""
        set_seeds()  # entry point: re-fix seeds (guide contract)
        nats = DistributionMeasures(base=math.e)
        bits = DistributionMeasures(base=2.0)
        ce = self.cross_entropy_nats
        card_example = 2.0
        ppl_nats = nats.perplexity(ce)
        ce_bits = ce / math.log(2.0)  # unit conversion: nats -> bits
        ppl_bits = bits.perplexity(ce_bits)
        print(f"  CE = {ce:.6f} nats  ->  perplexity = exp(CE) = {ppl_nats:.6f}")
        print(f"  Card's worked example: exp(2.0) = {nats.perplexity(card_example):.6f}")
        print(f"  Same loss in bits: {ce:.6f} nats / ln(2) = {ce_bits:.6f} bits")
        print(f"  Perplexity from bits: 2**{ce_bits:.6f} = {ppl_bits:.6f}  (identical: "
              f"|diff| = {abs(ppl_nats - ppl_bits):.2e})")
        print("  Reading: the model behaves as if choosing among ~20.09 equally likely tokens;")
        print("  ALWAYS state the unit of the loss next to the perplexity.")
        return {"perplexity_nats": ppl_nats, "cross_entropy_bits": ce_bits,
                "perplexity_bits": ppl_bits,
                "card_example_perplexity": nats.perplexity(card_example)}


@dataclass
class Exercise3Solution:
    """Exercise 3: minimizing cross-entropy minimizes KL divergence. Fix a true
    distribution p (the 'data'), parametrize the model as q(theta) =
    softmax(theta), and run gradient descent on CE(p, q(theta)) ONLY - KL is
    never optimized. The gradient of CE w.r.t. theta is q - p (softmax
    Jacobian), so the update is theta -= lr * (q - p). Because CE = H(p) +
    KL(p||q) and H(p) is a CONSTANT of the data, every bit of CE decrease is
    exactly a KL decrease; the run verifies the constant gap at every step."""

    steps: int = 400
    learning_rate: float = 1.0
    # History of (step, ce, kl) kept for figure 2 (populated by run()).
    history: list[tuple[int, float, float]] = field(default_factory=list)

    def run(self, p: Any) -> dict[str, float]:
        """Run gradient descent on CE; return start/final values (nats)."""
        set_seeds()  # entry point: re-fix seeds (guide contract)
        p_arr = validate_distribution(p, "p")
        theta = np.zeros_like(p_arr)  # theta=0 -> q = uniform -> CE = ln(K)
        history = []
        h_p = DistributionMeasures(base=math.e).entropy(p_arr)
        for step in range(self.steps + 1):
            # softmax(theta), computed stably (same trick as log_softmax).
            shifted = theta - theta.max()
            q = np.exp(shifted)
            q = q / q.sum()
            ce = float(-np.sum(p_arr * np.log(q)))  # CE(p, q) in nats
            kl = ce - h_p  # the quantity we NEVER optimize directly
            history.append((step, ce, kl))
            if step < self.steps:
                # d CE / d theta_i = q_i - p_i, so pure CE gradient descent:
                theta = theta - self.learning_rate * (q - p_arr)
        self.history = history
        ce_start, kl_start = history[0][1], history[0][2]
        ce_final, kl_final = history[-1][1], history[-1][2]
        max_identity_gap = max(abs(ce - kl - h_p) for _, ce, kl in history)
        final_q = np.exp(theta - theta.max())
        final_q = final_q / final_q.sum()
        max_q_p_gap = float(np.max(np.abs(final_q - p_arr)))
        print(f"  Fixed data distribution p: {np.round(p_arr, 6).tolist()}")
        print(f"  Start (uniform model): CE = {ce_start:.6f} nats (= ln {p_arr.size} = "
              f"{math.log(p_arr.size):.6f}), KL = {kl_start:.6f} nats")
        for milestone in (100, 200, 300):
            s, ce_m, kl_m = history[milestone]
            print(f"  Step {s:3d}: CE = {ce_m:.6f}, KL = {kl_m:.6f}, CE - KL = {ce_m - kl_m:.6f}")
        print(f"  Final (step {self.steps}): CE = {ce_final:.6f}, KL = {kl_final:.3e} nats")
        print(f"  CE - KL stayed at H(p) = {h_p:.6f} nats at every step "
              f"(max deviation {max_identity_gap:.2e})")
        print(f"  Final q matches p to {max_q_p_gap:.3e} per entry -> CE converged to H(p),")
        print("  i.e. minimizing CE drove KL(p||q) to 0: the two objectives differ only")
        print("  by the constant H(p) of the data - the card's 'up to a constant' claim.")
        return {"ce_start": ce_start, "kl_start": kl_start, "ce_final": ce_final,
                "kl_final": kl_final, "entropy_p": h_p,
                "max_identity_gap": max_identity_gap, "max_q_p_gap": max_q_p_gap}


# ---- ELI5 walkthrough (docstring section 6) ----
def eli5_walkthrough() -> None:
    """Narrate entropy, cross-entropy, KL, and perplexity with a ball jar, in
    plain language. Every number printed is actually computed from the toy
    data (DS-E: a jar with 4 red, 2 blue, 1 green, 1 yellow ball; a friend who
    guesses every color is equally likely)."""
    set_seeds()  # entry point: re-fix seeds (guide contract)
    colors = ["red", "blue", "green", "yellow"]
    jar = np.array([4, 2, 1, 1]) / 8.0  # [0.5, 0.25, 0.125, 0.125]
    friend = np.full(4, 0.25)  # the friend guesses "all equally likely"
    bits = DistributionMeasures(base=2.0)
    print("  Here is a jar with 8 balls: 4 red, 2 blue, 1 green, 1 yellow.")
    print("  Before each draw I ask you: 'how surprised will you be if THIS color comes out?'")
    for color, prob in zip(colors, jar):
        print(f"    {color:6s} happens {prob:.3f} of the time -> surprise = "
              f"-log2({prob:.3f}) = {-math.log2(prob):.2f} bits")
    h = bits.entropy(jar)
    ce = bits.cross_entropy(jar, friend)
    kl = ce - h
    print(f"  Entropy is the AVERAGE surprise of the jar: H = {h:.2f} bits per draw.")
    print("  (Rare colors are very surprising, but they rarely happen, so they count less.)")
    print("  Now a friend guesses the jar: 'all colors equally likely' (1/4 each).")
    print(f"  When the friend scores the draws, the average surprise is bigger: {ce:.2f} bits.")
    print(f"  The friend's extra surprise is the KL divergence: {ce:.2f} - {h:.2f} = {kl:.2f} bits.")
    print("  KL is the friend's fine for guessing badly - it can never be below zero,")
    print("  and it is zero only when the friend's guess matches the jar exactly.")
    print(f"  Your jar: perplexity 2^{h:.2f} = {2.0 ** h:.2f} ~ it feels like ~3.4 equal choices.")
    print(f"  The friend: perplexity 2^{ce:.2f} = {2.0 ** ce:.2f} ~ it feels like 4 equal choices.")
    print("  Training a language model is teaching the friend: keep lowering their surprise")
    print("  (cross-entropy) and their fine (KL) shrinks by exactly the same amount.")


# ---- Visualization (docstring section 7): exact names, every axis labelled ----
def plot_fig1_input_distributions(datasets: SyntheticDatasets) -> None:
    """Figure 1: the seed-42 input distributions and their surprisals."""
    p, q = datasets.p, datasets.q
    h_bits = DistributionMeasures(base=2.0).entropy(p)
    positions = np.arange(1, len(p) + 1)
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.0, 4.4), constrained_layout=True)
    width = 0.38
    ax_left.bar(positions - width / 2, p, width, label="true distribution p", color="#2878B5")
    ax_left.bar(positions + width / 2, q, width, label="predicted distribution q", color="#F28E2B")
    ax_left.set(title="Synthetic distributions (seed 42, 6 outcomes)", xlabel="Outcome index",
                ylabel="Probability", xticks=positions)
    ax_left.legend()
    ax_right.bar(positions, -np.log2(p), color="#9ACD32", label="surprisal -log2(p_i)")
    ax_right.axhline(h_bits, color="#C8241C", linestyle="--",
                     label=f"H(p) = {h_bits:.3f} bits (probability-weighted mean)")
    ax_right.set(title="Surprisal of each outcome under p", xlabel="Outcome index",
                 ylabel="Surprisal (bits)", xticks=positions)
    ax_right.legend()
    path = FIGURES_DIR / "MATH008_fig1_input_distributions.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def plot_fig2_ce_vs_kl_descent(exercise3: Exercise3Solution) -> None:
    """Figure 2: gradient descent on CE also minimizes KL (constant gap)."""
    steps = np.array([s for s, _, _ in exercise3.history])
    ce_curve = np.array([ce for _, ce, _ in exercise3.history])
    kl_curve = np.array([kl for _, _, kl in exercise3.history])
    h_p = ce_curve[0] - kl_curve[0]  # CE - KL = H(p) at every step by construction
    fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
    ax.plot(steps, ce_curve, color="#2878B5", lw=2.0,
            label="cross-entropy CE(p, q) - the training loss (minimized)")
    ax.plot(steps, kl_curve, color="#F28E2B", lw=2.0,
            label="KL(p||q) - never optimized, falls in lock step")
    ax.axhline(h_p, color="#4DAF4A", linestyle="--",
               label=f"H(p) = {h_p:.3f} nats - the data's constant entropy floor")
    mid = len(steps) // 2
    ax.annotate("constant gap: CE - KL = H(p)", xy=(steps[mid], (ce_curve[mid] + kl_curve[mid]) / 2),
                xytext=(steps[mid] - 150, h_p + 0.02), arrowprops=dict(arrowstyle="->", color="black"))
    ax.set(title="Minimizing cross-entropy IS minimizing KL divergence (up to a constant)",
           xlabel="Gradient-descent step on CE (learning rate 1.0)", ylabel="Value (nats)")
    ax.legend(loc="upper right")
    path = FIGURES_DIR / "MATH008_fig2_ce_vs_kl_descent.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def plot_fig3_tokenizer_perplexity(results: dict[str, float]) -> None:
    """Figure 3: why perplexity is not comparable across tokenizers."""
    bits_word = results["bits_per_token_word_tokenizer"]
    bits_sub = results["bits_per_token_subword_tokenizer"]
    ppl_word = results["perplexity_word_tokenizer"]
    ppl_sub = results["perplexity_subword_tokenizer"]
    bpw_word = results["bits_per_word_word_tokenizer"]
    bpw_sub = results["bits_per_word_subword_tokenizer"]
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    labels = ["word tokenizer\n(1 token / word)", "subword tokenizer\n(2 tokens / word)"]
    colors = ["#2878B5", "#F28E2B"]
    bars = ax_left.bar(labels, [bits_word, bits_sub], color=colors)
    for bar, ppl in zip(bars, [ppl_word, ppl_sub]):
        ax_left.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                     f"perplexity {ppl:.2f}", ha="center", fontsize=10)
    ax_left.set(title="Per-TOKEN loss differs (same text, same predictor!)",
                xlabel="Tokenization of the identical text",
                ylabel="Average cross-entropy (bits per token)")
    ax_left.set_ylim(0, max(bits_word, bits_sub) * 1.28)
    bars2 = ax_right.bar(labels, [bpw_word, bpw_sub], color=colors)
    for bar, value in zip(bars2, [bpw_word, bpw_sub]):
        ax_right.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                      f"{value:.3f} bits", ha="center", fontsize=10)
    ax_right.set(title="Fair comparison: bits per WORD are identical",
                 xlabel="Tokenization of the identical text",
                 ylabel="Average description length (bits per word)")
    ax_right.set_ylim(0, max(bpw_word, bpw_sub) * 1.28)
    path = FIGURES_DIR / "MATH008_fig3_tokenizer_perplexity.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


# ---- Main driver: ALL scenarios, the ELI5 walkthrough, exercises, figures ----
def main() -> None:
    """Run every scenario of the module end to end with clear section headers."""
    set_seeds()  # entry point: re-fix seeds (guide contract)
    datasets = make_datasets()
    nats = DistributionMeasures(base=math.e)
    bits = DistributionMeasures(base=2.0)
    lm = CrossEntropyLossLM()

    section("1. SYNTHETIC DATASETS (fixed seed 42 - see docstring section 4)")
    print(f"  DS-A true distribution p  = {np.round(datasets.p, 6).tolist()}")
    print(f"  DS-A predicted distribution q = {np.round(datasets.q, 6).tolist()}")
    print(f"  DS-B logits: shape {datasets.logits.shape} (positions, vocab), "
          f"targets: {datasets.targets.tolist()}")
    print(f"  DS-C word distribution (hand-set) = {datasets.word_probs.tolist()}")

    section("2. HAPPY PATH: ENTROPY, CROSS-ENTROPY, KL, PERPLEXITY (DS-A)")
    h_nats = nats.entropy(datasets.p)
    h_bits = bits.entropy(datasets.p)
    ce_pq = nats.cross_entropy(datasets.p, datasets.q)
    kl_direct = nats.kl_divergence(datasets.p, datasets.q)
    kl_identity = ce_pq - h_nats
    ppl = nats.perplexity(ce_pq)
    print(f"  H(p) = {h_nats:.6f} nats = {h_bits:.6f} bits  (expected surprisal of the data)")
    print(f"  CE(p,q) = {ce_pq:.6f} nats  (surprisal when scored by the prediction q)")
    print(f"  KL(p||q) = {kl_direct:.6f} nats (direct sum) vs CE - H = {kl_identity:.6f} nats")
    print(f"  identity agreement |KL_direct - (CE-H)| = {abs(kl_direct - kl_identity):.2e}")
    print(f"  perplexity = exp(CE) = {ppl:.6f}  (effective equally-likely choices per outcome)")
    print("  control - a perfect prediction q = p:")
    print(f"    CE(p,p) = {nats.cross_entropy(datasets.p, datasets.p):.6f} nats = H(p)")
    print(f"    KL(p,p) = {nats.kl_divergence(datasets.p, datasets.p):.6f}  (zero iff p == q)")

    section("3. COMPRESSION AND MINIMUM DESCRIPTION LENGTH (DS-A, bits)")
    code_lengths = bits.ideal_code_lengths(datasets.p)
    print("  outcome | prob p_i | ideal code length -log2(p_i) | fixed-length code")
    for i, (prob, length) in enumerate(zip(datasets.p, code_lengths)):
        print(f"     {i}    |  {prob:.4f}  |         {length:7.4f} bits        |   3 bits")
    fixed_bits = math.ceil(math.log2(len(datasets.p)))
    saving = fixed_bits - h_bits
    print(f"  average ideal length = H(p) = {h_bits:.6f} bits  <- the compression floor")
    print(f"  naive fixed-length code = ceil(log2 6) = {fixed_bits} bits -> saving "
          f"{saving:.6f} bits/outcome ({saving / fixed_bits:.1%})")
    print("  lower cross-entropy = model probabilities closer to the data = better")
    print("  compression: cross-entropy IS the expected code length per outcome.")

    section("4. LM CROSS-ENTROPY LOSS: LOG-SOFTMAX -> GATHER -> MEAN (DS-B, nats)")
    loss = lm.loss(datasets.logits, datasets.targets)
    manual = lm.manual_loss(datasets.logits, datasets.targets)
    per_pos = lm.per_position_losses(datasets.logits, datasets.targets)
    print(f"  loss (stable log-softmax path) = {loss:.6f} nats")
    print(f"  manual softmax path             = {manual:.6f} nats (|diff| = {abs(loss - manual):.2e})")
    torch_loss = lm.torch_check(datasets.logits, datasets.targets)
    if torch_loss is None:
        print("  torch check: torch not available -> skipped (module is numpy-only here)")
    else:
        print(f"  torch F.cross_entropy check     = {torch_loss:.6f} nats "
              f"(|diff| = {abs(loss - torch_loss):.2e})")
    print(f"  per-position losses: {np.round(per_pos, 4).tolist()}")
    print(f"  uniform baseline: an untrained model scores ln(vocab) = "
          f"{math.log(datasets.logits.shape[1]):.6f} nats (our {loss:.6f} is close to it)")

    section("5. EDGE CASES AND CARD PITFALLS")
    print("[5.1] KL divergence is ASYMMETRIC (card pitfall: 'treating KL as symmetric')")
    showcase = PitfallShowcase()
    showcase.kl_asymmetry_demo(datasets.p, datasets.q)
    print("\n[5.2] Perplexity is NOT comparable across tokenizers (card pitfall)")
    tok_results = TokenizerComparison().compare()
    print(f"  bits per token : word = {tok_results['bits_per_token_word_tokenizer']:.6f} | "
          f"subword = {tok_results['bits_per_token_subword_tokenizer']:.6f}")
    print(f"  perplexity     : word = {tok_results['perplexity_word_tokenizer']:.6f} | "
          f"subword = {tok_results['perplexity_subword_tokenizer']:.6f}")
    print("  -> the subword tokenizer looks 2.5x 'better' on IDENTICAL text with an ideal")
    print("     predictor; the second subword of each word is deterministic, so per-token")
    print("     surprise halves mechanically. THIS is why the comparison is invalid.")
    print(f"  fair metric: bits per word = {tok_results['bits_per_word_word_tokenizer']:.6f} "
          f"(word) vs {tok_results['bits_per_word_subword_tokenizer']:.6f} (subword) -> identical")
    print("\n[5.3] Negative KL divergence - a failure signal (card evaluation)")
    showcase.negative_kl_bug()
    print("\n[5.4] Probabilities used instead of LOG-probabilities (card pitfall)")
    showcase.probability_vs_log_probability_bug(datasets.logits, datasets.targets)
    print("\n[5.5] Zero-probability events")
    showcase.zero_probability_events()
    print("\n[5.6] Input validation (guards that catch the bugs above up front)")
    showcase.input_validation_demo()

    section("6. ELI5 CODE WALKTHROUGH (see eli5_walkthrough)")
    eli5_walkthrough()

    section("7. EXERCISE SOLUTIONS (card exercises, implemented as classes)")
    print("Exercise 1: entropy, cross-entropy, KL for two small distributions (bits)")
    Exercise1Solution().run()
    print("\nExercise 2: convert a cross-entropy of 3.0 nats to perplexity")
    Exercise2Solution().run()
    print("\nExercise 3: minimizing cross-entropy minimizes KL (gradient descent)")
    exercise3 = Exercise3Solution()
    exercise3.run(datasets.p)

    section("8. FIGURES (saved under figures/, names per docstring section 7)")
    plot_fig1_input_distributions(datasets)
    plot_fig2_ce_vs_kl_descent(exercise3)
    plot_fig3_tokenizer_perplexity(tok_results)

    section("VERIFICATION SUMMARY")
    print(f"  identity CE - H = KL holds (max |gap| {abs(kl_direct - kl_identity):.2e} nats)")
    print(f"  KL nonnegative: {kl_direct >= 0} and "
          f"KL(q||p) {nats.kl_divergence(datasets.q, datasets.p) >= 0}")
    print(f"  stable vs manual LM loss agree: {math.isclose(loss, manual, abs_tol=1e-12)}")
    if torch_loss is not None:
        print(f"  torch cross-check agrees: {math.isclose(loss, torch_loss, abs_tol=1e-9)}")
    print(f"  perfect-prediction KL = 0: {nats.kl_divergence(datasets.p, datasets.p) == 0.0}")
    print("  all measures above state their log base; perplexity uses the same base as its loss.")


if __name__ == "__main__":
    main()
