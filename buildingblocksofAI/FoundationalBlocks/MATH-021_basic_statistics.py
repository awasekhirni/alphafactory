"""MATH-021 -- Basic Statistics: Mean, Variance, Sampling, and Hypothesis Testing.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


Run standalone:  python3 MATH-021_basic_statistics.py  

1. Concept Summary (ELI5)
--------------------------
Statistics turns "I ran some tests" into "here is what is probably true".
Imagine a candy machine: the mean is what you get by melting every candy
together and sharing equally, the median is the middle candy when they are
lined up by weight, and the variance says how different the candies are from
one another. You cannot eat the whole factory, so you grab a handful (a
sample) and use it to guess the machine; the standard error says how much
that guess wobbles if you kept grabbing new handfuls, and the central limit
theorem promises the wobble shrinks like 1/sqrt(n) and becomes bell-shaped.
A confidence interval is an honest "probably between here and here" range
around your guess. A hypothesis test is a tiny courtroom: the null
hypothesis says "nothing special happened", and the p-value asks "if that
were true, how surprising is my data?"

2. Use Cases
------------
Use case 1 -- Reporting evaluation results with uncertainty.
You train a classifier for support-ticket triage and reach 72% accuracy on a 200-example validation
set. A bare number hides as much as it reveals: is the true accuracy 75%, or 65%? This module's
AccuracyConfidenceInterval workflow implements exactly this reporting step. You feed in per-example
correctness indicators (1 for a correct prediction, 0 for a wrong one) and get the point estimate,
the standard error sqrt(p(1-p)/n) -- about 0.032 at p = 0.72, n = 200 -- and a 95% confidence
interval of roughly [0.66, 0.78]. Presenting the interval alongside the mean is the honest default
the card demands: anyone reading the report sees at a glance how much noise remains. The class also
runs a coverage simulation: draw 1,000 fresh synthetic datasets from a known true accuracy and
count how often the computed interval contains it; the result hugs 95%, which is the whole meaning
of "confidence" here. In an ML report this means one sentence instead of a bare claim: "accuracy
0.72, 95% CI [0.66, 0.78], n = 200". Reviewers, teammates and future-you immediately know whether
a later 0.74 result is a real improvement or sampling noise. The same pattern extends to loss
values, latency percentiles, and any other per-example metric you aggregate into one number.

Use case 2 -- Comparing two models on the same test set.
Two model variants are evaluated on exactly the same 200 test examples: a paired design, because
every example contributes one score to each model. The PairedComparison scenario follows the
card's method: compute per-example differences, the mean difference, its standard error and a
confidence interval, then test whether the mean difference is zero. Pairing matters because
per-example scores are correlated -- both models find the easy examples easy -- so the differences
vary far less than the raw scores, and a paired t-test (scipy's ttest_rel, implemented manually
here as a one-sample test on the differences) has more power than treating the two accuracy
vectors as unrelated. Run both ways and the module prints the two p-values side by side: the
unpaired Welch test usually loses the signal because it ignores the correlation -- a concrete
demonstration of the "wrong test for paired data" pitfall. The output includes the effect
direction, the 95% CI for the difference, the sample size and the p-value: everything a reader
needs to check the claim. This is the routine to reach for whenever you retrain a model and ask
"did the new checkpoint actually get better, or did I get lucky with this test set?". The same
recipe compares two prompts, two retrieval strategies, or one architecture under two seeds.

Use case 3 -- Deciding whether a difference is meaningful.
A p-value of 0.003 tells you a difference is unlikely under the null hypothesis; it does not tell
you the difference is worth acting on. This module separates the two questions the way the card's
"statistical significance does not imply practical significance" risk requires. The two-sample
exercise reports both the test verdict at alpha = 0.05 and the effect size with its confidence
interval: variant B wins by several accuracy points, and the interval shows how small the true
gain might still be. Whether five points matters depends on context -- for a fraud detector it
might save millions, for a movie recommender nobody may notice. The module prints a structured
conclusion naming the estimate, the interval, the p-value and an explicit practical note, modeling
the reporting style the card asks for: claims with uncertainty, not verdicts. The interpretation
helper also states the correct reading of a p-value -- P(data at least this extreme | H0), the
probability of the data given the hypothesis, never P(H0 | data) -- the most common
misinterpretation in applied ML. Sample size drives the other half of the decision: with
n = 100,000 per group a 0.1-point difference can be "significant" and useless; with n = 12 a
5-point difference can be invisible. The edge-case demonstrations quantify both directions so you
can recognize them in your own experiment logs.

Use case 4 -- Reporting benchmark runtimes honestly.
Benchmark numbers are usually reported as "the model runs in 21 ms" -- one mean, no spread. The
DescriptiveAnalyzer gives the full picture for a runtime sample: mean, median, mode, and standard
deviation under both conventions. The ddof flag is the classic bug source this card warns about:
np.var defaults to ddof=0 (population convention, divide by N), which is only right when your
data IS the whole population; when your 60 runs are a sample meant to estimate the spread of all
possible runs, ddof=1 (divide by N-1) is the unbiased estimator, and at n = 60 the difference is
about 1.7%, while at n = 5 it is a full 25%. The analyzer prints both, names them, and
cross-checks the manual formulas against numpy so the two conventions can never silently
masquerade as each other. The runtime distribution is right-skewed (occasional slow runs), so the
module also shows the median sitting below the mean -- one 200 ms outlier drags a 20 ms average
upward -- the exact "outliers dominating the mean" trap. The one-sample t-test exercise then asks
a sharper question than "what is the mean": does the sample contradict a vendor claim of 20 ms?
The answer arrives as a t-statistic, a p-value and a confidence interval rather than a yes/no,
and the conclusion keeps the sample size attached to every number.

Use case 5 -- Designing evaluation subsamples.
Running a full evaluation can be expensive, so teams estimate quality from subsamples. SamplingLab
makes the two sampling modes concrete: with replacement (a drawn example returns to the pool and
can be drawn again -- the assumption behind the bootstrap and most iid theory) and without
replacement (each example used at most once, like dealing cards). The lab draws both ways from the
same population using numpy's np.random.choice replace flag, and shows the hard constraint that
without-replacement samples cannot exceed the population size -- attempting it raises an
informative ValueError by design, not a crash. The lab then builds the sampling distribution of
the mean: thousands of small samples, each reduced to its mean, revealing how much sample means
wander. That spread is the standard error, sigma/sqrt(n), and the empirical version matches the
formula within a few percent. The same machinery answers a practical question: if you can only
afford to score 100 of 10,000 examples, how tight will your accuracy estimate be, and how much
better is 400? The answer -- error shrinks with the square root of n, so 4x the data buys only 2x
the precision -- is the card's "standard error shrinks as sample size grows" principle made
visible, and it explains why evaluation budgets hit diminishing returns so quickly.

Use case 6 -- Guarding against multiple comparisons.
Hyperparameter search runs dozens of comparisons on the same validation data: 20 configurations,
20 accuracy differences against a baseline, and the best one gets reported. Some of those "wins"
are pure luck. The EdgeCaseShowcase runs the hazard experimentally: 300 independent tests where the
null hypothesis is literally true (both groups drawn from the same distribution), and around 5% --
about 15 tests -- still land below p = 0.05 by chance. Report enough comparisons and a false
discovery is guaranteed. The demonstration then applies the Bonferroni correction, dividing alpha
by the number of tests, and the false-positive count collapses to near zero at the price of losing
some true effects -- the honest trade-off the card's "correct for multiple comparisons" best
practice demands. The printed protocol is concrete: decide comparisons in advance, report all of
them, correct when making many claims. In ML workflows the trap wears several costumes -- picking
the best of K checkpoints on the test set, re-running with new seeds until p < 0.05, scanning many
metrics for one that improved. The module ties each costume back to the same arithmetic, so the
next time a 40-configuration sweep reports a 2-point win, your first question is how many
comparisons that winner was chosen from.

Use case 7 -- Avoiding test-set snooping.
You explore a dataset, notice that accuracy looks great for short inputs, and only then run the
"official" test -- on the same data you explored. The dataset has leaked into every decision, and
your p-value no longer means what it claims. The EdgeCaseShowcase simulates the winner's-curse
mechanism cleanly: 20 model variants, all with a true accuracy of 0.75, are each scored on the same
small evaluation set of 60 examples; the apparent best variant scores several points higher there,
but re-evaluated on 2,000 fresh examples it falls back toward 0.75. The pick itself manufactured
the gap, which is why the card's workflow ends with reporting rather than re-testing on the same
numbers. The recommended protocol is printed alongside: split exploration from confirmation, fix
the hypothesis before touching the confirmation set, run each confirmatory test once, and budget
comparisons in advance. The same discipline applies to seed selection -- tuning on the test set
"just to check" is exploration, whatever it is called. This is the quiet failure mode the card
lists as a limitation, and the simulation gives it a number: a several-point phantom improvement
that evaporates on untouched data -- exactly the inflation a reviewer cannot see in your final
table.

3. Assumptions
--------------
- Interpreter: CPython 3.12.16 on Linux, CPU-only, no network; matplotlib uses the headless "Agg"
  backend. Library versions verified for this curriculum: numpy 2.1.3, scipy 1.14.1, matplotlib
  3.9.2; no other third-party libraries.
- Data: 100% synthetic, generated in-file with numpy Generators seeded 42 (section 4); the global
  random/numpy.random seeds are also set to 42 at import and re-set in every entry point, so runs
  are fully reproducible.
- Scope: univariate statistics for one or two samples. t-tests assume independent observations
  and (small n) roughly normal sample means via the CLT; two-sample tests default to Welch (no
  equal-variance claim).
- Card interpretations, made explicit: (a) the card's method is a paired comparison and its
  pitfalls name the paired/unpaired mix-up, so BOTH tests run on the same data; (b) the card's
  workflow example (accuracy 0.72, n = 200, SE = sqrt(0.72*0.28/200)) is reproduced in scenario 2;
  (c) mode is exact for repeated values, a histogram-peak estimate for continuous data (always
  labelled); (d) scipy only cross-checks -- every statistic comes from manual formulas first.

4. Source Datasets
------------------
All datasets are synthetic, generated by this module, license CC0, each from its own
default_rng(seed=42), so values are identical on every run.

- benchmark runtimes: generate_benchmark_runtimes(n=60) -- lognormal (median 20 ms, sigma 0.35)
  1-D float64 per-request runtimes in ms; scenario 1 and figure 1.
- variant scores: generate_paired_variant_scores(n=200) -- two 0/1 per-example correctness arrays
  for A (p = 0.72) and B (repairs 18% of A's errors) on the SAME examples; scenarios 2 and 5,
  exercise 2, figure 4.
- service times: generate_service_times(5000) -- exponential(scale=1 s), strongly skewed for the
  CLT demo; scenario 3 and figures 2-3.
- CLT streams: Exercise3Solution draws reps x n exponentials (seed 42), n in (1, 2, 10, 30, 100).
- null-test p-values: EdgeCaseShowcase.multiple_comparisons, 300 tests on pure-noise groups
  (seed 43).
- exercise-1 runtimes: 40 lognormal(log 20, 0.30) draws (seed 42) inside Exercise1Solution.run(),
  a separate sample from scenario 1's 60 runs.

5. Working Code
---------------
- Helpers (DRY): as_float_array (TypeError/ValueError on empty, string, NaN/inf, or 2-D input),
  section, reset_seed, _must_close (manual-vs-library agreement), _mode_estimate, _save.
- DescriptiveAnalyzer + StatsSummary: mean, median, mode, variance and std under BOTH ddof=0
  (population) and ddof=1 (sample), manual formulas cross-checked against numpy.
- AccuracyConfidenceInterval: the card's workflow -- accuracy, standard error sqrt(p(1-p)/n),
  normal-approximation CI, coverage simulation.
- SamplingLab: with/without replacement (np.random.choice replace flag, guard rail when n exceeds
  the population), sampling distribution of the mean, empirical vs theoretical SE.
- TTestSuite + TestResult: one-sample, two-sample (Welch/pooled) and paired t-tests, manual
  formulas cross-checked against scipy (ttest_1samp / ttest_ind / ttest_rel) to < 1e-9.
- PairedComparison: the card's paired method end to end, contrasted with the unpaired test.
- EdgeCaseShowcase: small-sample instability, population-vs-sample variance, outliers vs median,
  multiple comparisons + Bonferroni, test-set snooping, validation failures.
- Exercise1/2/3Solution (Exercise3 doubles as CLT scenario 4), four figure functions,
  eli5_walkthrough.

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): five candy-bar weights, plain-language narration of mean, median, mode,
both variance conventions, a handful-sampling demonstration of the standard error, and the
courtroom reading of a hypothesis test. Every printed number is computed live from the toy data.

7. Visualization
----------------
Saved under figures/ (next to this file) at dpi = 120:
- MATH021_fig1_input_datasets.png -- input datasets (skewed runtimes with mean/median marked;
  skewed service times).
- MATH021_fig2_clt_sample_means.png -- the skewed population and sampling distributions of the
  mean for n = 2, 10, 50 with normal overlays.
- MATH021_fig3_standard_error_ci.png -- empirical vs theoretical standard error (log-log) and
  the 95% CI half-width vs n.
- MATH021_fig4_ttests_multiple_comparisons.png -- p-values of 300 true-null tests, and the
  paired t statistic vs its null distribution.

8. Expected Outcomes
--------------------
All datasets are seed-42 fixed, so printed values are deterministic run-to-run; entries state
what each output must show plus a band for simulated quantities.

- Scenario 1: mean 21.2316 > median 20.8745 (right skew); the two variances differ by exactly
  n/(n-1) = 1.0169; mode is a histogram-peak estimate near the median.
- Scenario 2: accuracy 0.7300, SE 0.0314, 95% CI [0.6685, 0.7915]; the card's example
  sqrt(0.72*0.28/200) = 0.0317; coverage simulation 0.942 (band 0.92-0.97 over 1000 reps).
- Scenario 3: both empirical SEs within ~5% of sigma/sqrt(10); without-replacement SE slightly
  smaller (finite-population correction); n = 5001 without replacement raises ValueError.
- Scenario 4 / Exercise 3 (CLT): mean-of-means ~1.0 at every n; empirical SE matches 1/sqrt(n)
  within ~5%; skewness falls from ~2 (n = 1) toward ~0.2 (n = 100); SE(n=1)/SE(n=100) ~ 10.
- Scenario 5: the paired p-value is far smaller than the unpaired Welch p-value on the same
  scores; manual values match scipy to < 1e-9 (enforced by _must_close).
- Scenario 6: ddof=0 vs ddof=1 differ by 25% at n = 5; the 220 ms outlier moves the mean
  20.0 -> 59.6 while the median stays 20.0; about 5% of 300 true-null tests (band 5-25) reach
  p < 0.05 and almost none survive Bonferroni; the best-of-20 variant looks several points above
  the true 0.75 on 60 dev examples but lands within ~2 points of 0.75 on 2000 fresh ones.
- Exercises: Ex1's mean (20.8460 ms) and verdict are fixed by the seed (printed); Ex2 shows a
  +0.0350 accuracy gain with the paired test rejecting H0 at alpha = 0.05 (CI [+0.0093,
  +0.0607]) while the unpaired p stays large; Ex3 as scenario 4.
- Figures: four PNG files under figures/, each non-blank.

9. Exercises
------------
Exercise 1 (descriptive statistics + one-sample t-test). A vendor claims the model averages
20 ms per request. Generate 40 runtimes (lognormal, seed 42) as in Exercise1Solution, summarise
them, and test H0: mean = 20 ms at alpha = 0.05. Hints: DescriptiveAnalyzer.summary() and
TTestSuite.one_sample; state which ddof you report and why; check whether the CI contains 20 ms;
note the t-test needs the MEAN (not raw runtimes) roughly normal -- at n = 40 with mild skew the
CLT handles that.

Exercise 2 (compare two model variants). Variant B was evaluated on the same 200 examples as
variant A. Test whether their accuracies differ and conclude at alpha = 0.05. Hints:
generate_paired_variant_scores; run BOTH TTestSuite.two_sample (Welch) and TTestSuite.paired;
decide which is appropriate and explain why the p-values differ; report the gain with its CI
plus one sentence on practical significance.

Exercise 3 (CLT with increasing sample sizes). Show that sample means of a strongly skewed
(exponential) population approach a normal distribution and that their spread shrinks like
1/sqrt(n). Hints: Exercise3Solution; for each n compare the empirical SE to 1/sqrt(n), watch
stats.skew fall toward 0, and predict how much larger n must be to halve the error (4x).

10. Exercise Solutions
----------------------
Implemented as runnable dataclass classes in this same file (per user request):
Exercise1Solution (descriptive stats + one-sample t-test on benchmark runtimes), Exercise2Solution
(two-sample and paired comparison of two variants' accuracies, conclusion at alpha = 0.05),
Exercise3Solution (CLT with increasing sample sizes). Each .run() prints a full worked solution;
main() executes all of them.
"""

# =============================================================================
# Module: MATH-021_basic_statistics.py
# Author: AI Curriculum Generator
# Year: 2025
# Purpose: Learning module for card MATH-021 -- descriptive statistics
#          (mean/median/mode, variance and std with ddof=0 vs ddof=1),
#          sampling with and without replacement, the sampling distribution
#          of the mean, the central limit theorem, standard error, confidence
#          intervals, and one-sample / two-sample / paired t-tests implemented
#          manually and cross-checked against scipy.stats.
# =============================================================================
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend: must be set BEFORE importing pyplot
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from scipy import stats

# Fixed configuration: one seed to rule every random draw in this module.
SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Seeds fixed at import time as well; every entry point re-seeds via reset_seed.
random.seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Shared helpers (DRY: one implementation, reused by every scenario)
# ---------------------------------------------------------------------------
def section(title: str) -> None:
    """Print a visible header so long console output stays navigable."""
    print("\n" + "=" * 76 + f"\n{title}\n" + "=" * 76)


def reset_seed() -> None:
    """Re-seed both global RNGs so every entry point is reproducible."""
    random.seed(SEED)
    np.random.seed(SEED)


def as_float_array(data: Any, name: str = "data") -> np.ndarray:
    """Validate input and return a 1-D float array.

    Raises TypeError for non-numeric input (strings) and ValueError for
    empty input, wrong dimensionality, or NaN/inf values -- statistics on
    garbage must fail loudly, never silently.
    """
    if isinstance(data, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of numbers, got {type(data).__name__}")
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return arr


def _must_close(a: float, b: float, what: str, tol: float = 1e-9) -> None:
    """Fail loudly if a manual formula disagrees with a library result."""
    if not np.isclose(a, b, rtol=tol, atol=tol):
        raise AssertionError(f"{what}: manual = {a!r}, library = {b!r}")


def _mode_estimate(x: np.ndarray, bins: int) -> tuple[float, str]:
    """Most frequent value; for all-unique (continuous) data, a histogram peak."""
    values, counts = np.unique(x, return_counts=True)
    if counts.max() > 1:
        best = values[counts == counts.max()]
        return float(best.min()), "exact: most frequent value"
    hist_counts, edges = np.histogram(x, bins=bins)
    k = int(np.argmax(hist_counts))
    return float((edges[k] + edges[k + 1]) / 2.0), f"estimate: densest of {bins} histogram bins"


def _save(fig: Figure, filename: str) -> Path:
    """Save a figure under figures/ at dpi 120 and print the saved path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  [figure] saved: {path}")
    return path


# ---------------------------------------------------------------------------
# Synthetic dataset generators (seed 42, documented in docstring section 4)
# ---------------------------------------------------------------------------
def generate_benchmark_runtimes(n: int = 60, seed: int = SEED) -> np.ndarray:
    """Per-request inference runtimes in ms: lognormal, right-skewed like
    real latency (most requests fast, a few very slow)."""
    rng = np.random.default_rng(seed)
    return rng.lognormal(mean=np.log(20.0), sigma=0.35, size=n)


def generate_service_times(pop_size: int = 5000, seed: int = SEED) -> np.ndarray:
    """A finite, strongly skewed population: exponential(scale=1 s) times."""
    rng = np.random.default_rng(seed)
    return rng.exponential(scale=1.0, size=pop_size)


def generate_paired_variant_scores(n_examples: int = 200, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Per-example 0/1 correctness for variants A and B on the SAME examples.

    A answers correctly with probability 0.72 (the card's example number); B
    is identical except it independently repairs 18% of A's errors and never
    breaks A's correct answers -- mildly better, strongly correlated with A:
    a paired design, exactly the card's method.
    """
    rng = np.random.default_rng(seed)
    a = rng.binomial(1, 0.72, size=n_examples).astype(float)
    repairs = rng.binomial(1, 0.18, size=n_examples)
    b = np.where(a == 1.0, 1.0, repairs.astype(float))
    return a, b


# ------------- Scenario 1: descriptive statistics -------------
@dataclass
class StatsSummary:
    """Every descriptive statistic for one sample in one bundle.

    var_population (ddof=0, divide by N) is right only when the data IS the whole
    population; var_sample (ddof=1, divide by N-1) is the unbiased estimator when the
    data is a SAMPLE standing in for a larger population. Both are kept side by side
    because mixing them up is a classic bug.
    """
    name: str
    n: int
    mean: float
    median: float
    mode: float
    mode_note: str
    var_population: float
    var_sample: float
    std_population: float
    std_sample: float

    def as_report(self) -> str:
        """One printable block carrying every number plus its convention."""
        return (
            f"  sample '{self.name}' (n = {self.n})\n"
            f"  mean = {self.mean:.4f}   median = {self.median:.4f}   mode ~ {self.mode:.4f} ({self.mode_note})\n"
            f"  variance ddof=0 (population) = {self.var_population:.4f}   std = {self.std_population:.4f}\n"
            f"  variance ddof=1 (sample)     = {self.var_sample:.4f}   std = {self.std_sample:.4f}\n"
            f"  sample/population variance ratio = n/(n-1) = {self.n / (self.n - 1):.4f} (tends to 1 as n grows)"
        )


@dataclass
class DescriptiveAnalyzer:
    """Happy-path scenario: descriptive statistics for ML benchmark data; every
    statistic is computed manually from its definition (formulas stay visible) and
    cross-checked against numpy, raising immediately on any mismatch."""
    data: np.ndarray
    name: str = "sample"

    def __post_init__(self) -> None:
        self.data = as_float_array(self.data, self.name)

    def summary(self, mode_bins: int = 15) -> StatsSummary:
        """Compute the full StatsSummary from manual formulas."""
        x = self.data
        n = x.size
        if n < 2:
            raise ValueError("descriptive statistics need at least 2 values (n-1 would be 0)")
        mean = float(x.sum() / n)
        ordered = np.sort(x)
        median = float(ordered[n // 2]) if n % 2 else float((ordered[n // 2 - 1] + ordered[n // 2]) / 2.0)
        ssd = float(((x - mean) ** 2).sum())  # sum of squared deviations
        var_population, var_sample = ssd / n, ssd / (n - 1)
        mode, mode_note = _mode_estimate(x, mode_bins)
        _must_close(mean, float(np.mean(x)), "manual mean vs numpy", 1e-12)
        _must_close(median, float(np.median(x)), "manual median vs numpy", 1e-12)
        _must_close(var_population, float(np.var(x, ddof=0)), "manual ddof=0 variance vs numpy", 1e-12)
        _must_close(var_sample, float(np.var(x, ddof=1)), "manual ddof=1 variance vs numpy", 1e-12)
        return StatsSummary(self.name, n, mean, median, mode, mode_note, var_population,
                            var_sample, float(np.sqrt(var_population)), float(np.sqrt(var_sample)))


# --------- Scenario 2: confidence interval for accuracy (card workflow) ---------
@dataclass
class AccuracyConfidenceInterval:
    """The card's workflow: a confidence interval for accuracy on an eval set.
    Inputs are per-example correctness indicators (1 = correct, 0 = wrong); the
    standard error uses sqrt(p(1-p)/n), exactly the card's example."""
    correctness: np.ndarray
    confidence: float = 0.95

    def __post_init__(self) -> None:
        arr = as_float_array(self.correctness, "correctness")
        if not np.all(np.isin(arr, (0.0, 1.0))):
            raise ValueError("correctness indicators must be exactly 0 or 1")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be strictly between 0 and 1")
        self.correctness = arr

    @property
    def n(self) -> int:
        """Number of evaluation examples."""
        return int(self.correctness.size)

    @property
    def accuracy(self) -> float:
        """Point estimate: share of correct predictions."""
        return float(self.correctness.mean())

    @property
    def standard_error(self) -> float:
        """SE of the accuracy estimate: sqrt(p(1-p)/n)."""
        return float(np.sqrt(self.accuracy * (1.0 - self.accuracy) / self.n))

    def interval(self) -> tuple[float, float]:
        """Normal-approximation confidence interval, clipped to [0, 1]."""
        z = float(stats.norm.ppf(0.5 + self.confidence / 2.0))
        half = z * self.standard_error
        return max(0.0, self.accuracy - half), min(1.0, self.accuracy + half)

    @staticmethod
    def coverage_simulation(true_p: float = 0.72, n: int = 200, reps: int = 1000,
                            confidence: float = 0.95, seed: int = SEED) -> float:
        """Simulate the card's metric 'confidence interval coverage': the
        fraction of simulated CIs that contain the known true accuracy."""
        rng = np.random.default_rng(seed)
        z = float(stats.norm.ppf(0.5 + confidence / 2.0))
        p_hat = rng.binomial(n, true_p, size=reps) / n
        se = np.sqrt(p_hat * (1.0 - p_hat) / n)
        return float(np.mean(np.abs(p_hat - true_p) <= z * se))


# ---- Scenario 3: sampling modes and the sampling distribution of the mean ----
@dataclass
class SamplingLab:
    """Sampling with and without replacement + the sampling distribution of the
    mean. With replacement a drawn value returns to the pool (bootstrap-style,
    the assumption behind iid theory); without replacement each value is used at
    most once (dealing cards). np.random.choice's replace flag switches modes."""
    population: np.ndarray
    seed: int = SEED

    def __post_init__(self) -> None:
        self.population = as_float_array(self.population, "population")
        if self.population.size < 2:
            raise ValueError("a population of at least 2 values is needed to study sampling")

    def draw(self, n: int, reps: int = 1, replace: bool = True) -> np.ndarray:
        """Draw `reps` samples of size `n`; returns shape (reps, n)."""
        if n < 1:
            raise ValueError(f"sample size n must be >= 1, got {n}")
        if not replace and n > self.population.size:
            raise ValueError(f"sampling WITHOUT replacement cannot draw n = {n} from a population of "
                             f"{self.population.size}; use replace=True or n <= {self.population.size}")
        rng = np.random.default_rng(self.seed)
        if replace:  # a whole batch of iid rows in one call
            return rng.choice(self.population, size=(reps, n), replace=True)
        # numpy forbids batch without-replacement draws when reps*n exceeds the
        # population, so draw each row separately: each row is one sample.
        return np.array([rng.choice(self.population, size=n, replace=False) for _ in range(reps)])

    def sample_means(self, n: int, reps: int = 2000, replace: bool = True) -> np.ndarray:
        """The sampling distribution of the mean: one mean per sample."""
        return self.draw(n, reps=reps, replace=replace).mean(axis=1)

    @staticmethod
    def empirical_standard_error(means: np.ndarray) -> float:
        """The standard deviation of sample means IS the standard error."""
        return float(np.std(as_float_array(means, "means"), ddof=1))

    @staticmethod
    def theoretical_standard_error(sigma: float, n: int) -> float:
        """Textbook standard error of the mean: sigma / sqrt(n)."""
        return float(sigma / np.sqrt(n))


# --------------- Hypothesis testing (scenario 5, exercises 1-2) ---------------
@dataclass
class TestResult:
    """A t-test outcome with everything honest reporting needs. p_value is
    P(data at least this extreme | H0 true) -- the probability of the DATA under
    the null hypothesis, never the probability that H0 is true."""
    method: str
    estimate: float
    ci_low: float
    ci_high: float
    statistic: float
    df: float
    p_value: float
    n: int
    alpha: float = 0.05

    def reject_h0(self) -> bool:
        """Decision at the pre-registered alpha level."""
        return self.p_value < self.alpha

    def interpret(self) -> str:
        """Verdict at alpha plus the correct reading of the p-value."""
        verdict = "REJECT H0" if self.reject_h0() else "FAIL TO REJECT H0"
        return (f"  {self.method}: estimate = {self.estimate:+.4f}, "
                f"{100 * (1 - self.alpha):.0f}% CI [{self.ci_low:+.4f}, {self.ci_high:+.4f}], "
                f"t = {self.statistic:.3f}, df = {self.df:.1f}, p = {self.p_value:.4f} -> {verdict}\n"
                f"  p reads as P(data at least this extreme | H0 true) = {self.p_value:.4f}; "
                "it is NOT the probability that H0 is true.")


class TTestSuite:
    """Manual t-tests, each cross-checked against scipy.stats. A t-statistic is a
    mean difference measured in standard-error units: t = (estimate - hypothesised
    value) / SE. Manual formulas keep the mechanics visible; scipy guarantees the
    numbers; any mismatch to < 1e-9 raises immediately."""

    @staticmethod
    def one_sample(x: Any, mu0: float = 0.0, alpha: float = 0.05,
                   label: str = "one-sample t-test") -> TestResult:
        """Test H0: mean(x) = mu0 (two-sided), from manual formulas."""
        x = as_float_array(x, "x")
        n = x.size
        if n < 2:
            raise ValueError("a t-test needs at least 2 observations")
        mean = float(x.mean())
        se = float(np.std(x, ddof=1)) / np.sqrt(n)  # sample sd -> standard error
        if se == 0.0:
            raise ValueError("zero variance input: every value is identical, t is undefined")
        t_stat, df = (mean - mu0) / se, float(n - 1)
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df))
        crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        sp = stats.ttest_1samp(x, mu0)
        _must_close(t_stat, float(sp.statistic), "one-sample t statistic vs scipy")
        _must_close(p_value, float(sp.pvalue), "one-sample p-value vs scipy")
        return TestResult(label, mean, mean - crit * se, mean + crit * se, t_stat, df, p_value, n, alpha)

    @staticmethod
    def two_sample(a: Any, b: Any, equal_var: bool = False, alpha: float = 0.05,
                   label: str = "two-sample t-test") -> TestResult:
        """Test H0: mean(a) = mean(b); Welch by default, pooled if equal_var."""
        a, b = as_float_array(a, "a"), as_float_array(b, "b")
        n1, n2 = a.size, b.size
        if n1 < 2 or n2 < 2:
            raise ValueError("a two-sample t-test needs at least 2 observations per group")
        m1, m2 = float(a.mean()), float(b.mean())
        v1, v2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
        if equal_var:
            sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)  # one pooled spread
            se, df, method = np.sqrt(sp2 * (1.0 / n1 + 1.0 / n2)), float(n1 + n2 - 2), "pooled"
        else:
            se, method = np.sqrt(v1 / n1 + v2 / n2), "Welch"  # no equal-variance assumption
            df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        if se == 0.0:
            raise ValueError("zero variance input: t is undefined")
        diff = m1 - m2
        t_stat = diff / se
        p_value = float(2.0 * stats.t.sf(abs(t_stat), df))
        crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
        sp = stats.ttest_ind(a, b, equal_var=equal_var)
        _must_close(t_stat, float(sp.statistic), f"{method} t statistic vs scipy")
        _must_close(p_value, float(sp.pvalue), f"{method} p-value vs scipy")
        return TestResult(f"{label} ({method}, diff = A - B)", diff, diff - crit * se,
                          diff + crit * se, t_stat, df, p_value, n1 + n2, alpha)

    @staticmethod
    def paired(x: Any, y: Any, alpha: float = 0.05, label: str = "paired t-test") -> TestResult:
        """Test H0: mean(y - x) = 0 for paired samples (same units twice); a
        positive estimate means y tends larger. Implemented as a one-sample test
        on the differences and cross-checked with ttest_rel(y, x)."""
        x, y = as_float_array(x, "x"), as_float_array(y, "y")
        if x.shape != y.shape:
            raise ValueError(f"paired samples need equal lengths, got {x.size} and {y.size}")
        result = TTestSuite.one_sample(y - x, mu0=0.0, alpha=alpha, label=f"{label} (diff = Y - X)")
        sp = stats.ttest_rel(y, x)
        _must_close(result.statistic, float(sp.statistic), "paired t statistic vs scipy")
        _must_close(result.p_value, float(sp.pvalue), "paired p-value vs scipy")
        return result


@dataclass
class PairedComparison:
    """The card's method 'Paired comparison', end to end: evaluate both models on
    the same examples, compute per-example differences, the mean and SE of the
    differences, then test the mean difference against zero. The unpaired test
    also runs, to expose the 'wrong test for paired data' pitfall."""
    scores_a: np.ndarray
    scores_b: np.ndarray
    alpha: float = 0.05

    def __post_init__(self) -> None:
        a, b = as_float_array(self.scores_a, "scores_a"), as_float_array(self.scores_b, "scores_b")
        if a.shape != b.shape:
            raise ValueError(f"paired scores need equal lengths, got {a.size} and {b.size}")
        self.scores_a, self.scores_b = a, b

    def run(self) -> tuple[TestResult, TestResult]:
        """Return (paired, unpaired) results for a side-by-side report."""
        paired = TTestSuite.paired(self.scores_a, self.scores_b, self.alpha,
                                   label="paired comparison (card method)")
        unpaired = TTestSuite.two_sample(self.scores_a, self.scores_b, alpha=self.alpha,
                                         label="unpaired view of the same data")
        return paired, unpaired


# ---------- Scenario 6: edge cases and classic statistical traps ----------
@dataclass
class EdgeCaseShowcase:
    """The card's traps demonstrated with data instead of warnings: tiny samples,
    ddof confusion, outliers, many comparisons, test-set snooping, hard validation."""

    seed: int = SEED

    def small_sample_instability(self) -> None:
        """Means of tiny samples swing wildly; the swing is sigma/sqrt(n)."""
        rng = np.random.default_rng(self.seed)
        mu, sigma = 10.0, 2.0
        for n in (2, 50):
            means = rng.normal(mu, sigma, size=(500, n)).mean(axis=1)
            print(f"  n = {n:>2}: sample means range {means.min():6.2f} .. {means.max():6.2f} "
                  f"(sd {means.std(ddof=1):.2f}; theory sigma/sqrt(n) = {sigma / np.sqrt(n):.2f})")
        print("  A mean from 2 numbers is nearly meaningless alone -- report n with an interval.")

    def population_vs_sample_variance(self) -> None:
        """numpy's default ddof=0 vs the sample estimator ddof=1."""
        x = np.array([3.0, 7.0, 8.0, 11.0, 21.0])
        print(f"  data = {x.tolist()}")
        print(f"  np.var(x)         = {np.var(x):7.3f}   (ddof=0, divides by n     -- population convention)")
        print(f"  np.var(x, ddof=1) = {np.var(x, ddof=1):7.3f}   (divides by n - 1 -- sample convention)")
        print(f"  At n = 5 they differ by {100 * (x.size / (x.size - 1) - 1):.0f}%; at n = 60 only "
              f"{100 * (60 / 59 - 1):.1f}%. Use ddof=1 when data estimates a larger population.")

    def outlier_robustness(self) -> None:
        """One extreme value hijacks the mean; the median barely moves."""
        base = np.array([18.0, 19.0, 20.0, 21.0, 22.0])
        polluted = base.copy()
        polluted[-1] = 220.0  # one absurdly slow request
        print(f"  runtimes {base.tolist()} -> mean {base.mean():.1f} ms, median {np.median(base):.1f} ms")
        print(f"  one 220 ms outlier     -> mean {polluted.mean():.1f} ms, median {np.median(polluted):.1f} ms")
        print("  The mean is dragged upward; the median is unmoved -- report both for skewed data.")

    def multiple_comparisons(self, n_tests: int = 300, alpha: float = 0.05) -> tuple[int, np.ndarray]:
        """Run many tests where H0 is TRUE: about 5% 'succeed' by chance."""
        rng = np.random.default_rng(self.seed + 1)
        p_values = np.array([stats.ttest_ind(rng.normal(0.0, 1.0, 20), rng.normal(0.0, 1.0, 20),
                                              equal_var=False).pvalue for _ in range(n_tests)])
        lucky, bonferroni = int((p_values < alpha).sum()), int((p_values < alpha / n_tests).sum())
        print(f"  {n_tests} tests of a TRUE null: {lucky} reach p < {alpha} by pure chance "
              f"(expect ~{n_tests * alpha:.0f})")
        print(f"  Bonferroni correction (alpha/{n_tests} = {alpha / n_tests:.5f}): {bonferroni} pass "
              "-- false positives vanish at the cost of power.")
        print("  Lesson: decide comparisons in advance, report all of them, correct when claiming many.")
        return lucky, p_values

    def test_set_snooping(self) -> None:
        """Picking the best variant on the data you also test on manufactures wins."""
        rng = np.random.default_rng(self.seed + 2)
        true_p, n_dev, n_fresh, n_variants = 0.75, 60, 2000, 20
        dev = rng.binomial(n_dev, true_p, size=n_variants) / n_dev
        best = int(np.argmax(dev))
        fresh = rng.binomial(n_fresh, true_p) / n_fresh
        print(f"  {n_variants} variants, all truly {true_p:.2f} accurate, each scored on the SAME "
              f"{n_dev} examples")
        print(f"  best-on-dev variant: dev accuracy {dev[best]:.3f} (winner's curse: "
              f"{dev[best] - true_p:+.3f} inflated); on {n_fresh} FRESH examples: {fresh:.3f} "
              "-- the gap evaporates")
        print("  Lesson: explore and confirm on different data; fix the hypothesis before the final test.")

    def validation_failures(self) -> None:
        """Bad inputs must raise, never silently corrupt a statistic."""
        cases = (([], "empty list"), ("not numbers", "a string"), ([1.0, float("nan"), 2.0], "NaN inside"),
                 ([[1.0, 2.0]], "2-D input"), ([1.0, 2.0, float("inf")], "infinity inside"))
        for bad, name in cases:
            try:
                as_float_array(bad, name)
                raise RuntimeError(f"{name} should have been rejected")
            except (TypeError, ValueError) as exc:
                print(f"  {name:<15} -> {type(exc).__name__}: {exc}")


# ------------------- ELI5 walkthrough (docstring section 6) -------------------
def eli5_walkthrough() -> None:
    """Narrated toy walkthrough: candy bars, handfuls, and a courtroom."""
    reset_seed()
    section("ELI5 walkthrough: candy bars, handfuls, and a courtroom")
    weights = np.array([3.0, 7.0, 7.0, 9.0, 24.0])
    print("Five candy bars came out of the machine. Their weights:", weights.tolist())
    mean = weights.sum() / weights.size
    print(f"1. MEAN: melt all five together and share equally -> {weights.sum():.0f} / 5 = {mean:.1f}")
    ordered = np.sort(weights)
    print(f"2. MEDIAN: line them up by weight, take the middle one -> {ordered[len(ordered) // 2]:.1f}")
    print("   The suspicious 24 g bar dragged the mean up; the median stayed calm --")
    print("   outliers bite the mean, not the median.")
    values, counts = np.unique(weights, return_counts=True)
    print(f"3. MODE: the weight that shows up most often -> {values[counts.argmax()]:.0f} g "
          f"(appears {counts.max()} times)")
    ssd = float(((weights - mean) ** 2).sum())
    print(f"4. VARIANCE: how far candies sit from the average candy; squared distances add up to {ssd:.1f}")
    print(f"   dividing by n = 5 gives {ssd / 5:.1f} (population); by n - 1 = 4 gives {ssd / 4:.1f} "
          "(sample: leave room for being wrong)")
    print("5. SAMPLING: we cannot eat the whole factory, so we weigh handfuls.")
    rng = np.random.default_rng(SEED)
    handfuls = rng.choice(weights, size=(6, 2), replace=True)
    print(f"   six handfuls of 2 bars, their means: {[f'{m:.1f}' for m in handfuls.mean(axis=1)]}")
    print("   See the wobble? That wobble is the STANDARD ERROR. Bigger handfuls wobble less.")
    print("6. HYPOTHESIS TEST: a courtroom. H0 says 'the new machine is no different'; H1 says 'it is'.")
    print("   The p-value is NOT 'the chance H0 is true'; it answers: if H0 were true,")
    print("   how surprising would my data be? Very surprising -> doubt H0, not the data.")


# ------------------ Exercise solutions (docstring sections 9-10) ------------------
@dataclass
class Exercise1Solution:
    """Exercise 1 -- descriptive statistics + one-sample t-test on runtimes.

    Statement: a vendor claims the model averages 20 ms per request; you measure
    40 runtimes (synthetic, lognormal, seed 42). Summarise the sample and test
    H0: mean = 20 ms at alpha = 0.05.
    """
    seed: int = SEED
    claim_ms: float = 20.0
    alpha: float = 0.05

    def run(self) -> tuple[StatsSummary, TestResult]:
        """Worked solution: describe the sample, then test the vendor's claim."""
        rng = np.random.default_rng(self.seed)
        runtimes = rng.lognormal(mean=np.log(20.0), sigma=0.30, size=40)
        summary = DescriptiveAnalyzer(runtimes, name="exercise-1 runtimes (ms)").summary()
        print(summary.as_report())
        result = TTestSuite.one_sample(runtimes, mu0=self.claim_ms, alpha=self.alpha,
                                       label=f"exercise 1, H0: mean runtime = {self.claim_ms:.0f} ms")
        print(result.interpret())
        verdict = "contradicts" if result.reject_h0() else "is compatible with"
        print(f"  Conclusion: the sample {verdict} the {self.claim_ms:.0f} ms claim at "
              f"alpha = {self.alpha}; the CI shows the plausible range of the true mean.")
        return summary, result


@dataclass
class Exercise2Solution:
    """Exercise 2 -- compare two model variants' accuracies, conclude at alpha.

    Statement: variants A and B were scored on the same 200 evaluation examples.
    Test whether their accuracies differ and state a conclusion at alpha = 0.05,
    reporting effect size, CI and both the unpaired and the paired test.
    """
    n_examples: int = 200
    alpha: float = 0.05

    def run(self) -> dict[str, Any]:
        """Worked solution: run both tests, pick the right one, conclude."""
        a, b = generate_paired_variant_scores(n_examples=self.n_examples)
        unpaired = TTestSuite.two_sample(a, b, alpha=self.alpha, label="exercise 2, unpaired view")
        paired = TTestSuite.paired(a, b, alpha=self.alpha, label="exercise 2, paired view")
        gain = float(b.mean() - a.mean())
        print(f"  variant A accuracy = {a.mean():.4f}, variant B accuracy = {b.mean():.4f}, "
              f"estimated gain = {gain:+.4f} on n = {self.n_examples} shared examples")
        print(unpaired.interpret())
        print(paired.interpret())
        print("  The right test is the PAIRED one: both variants were scored on the SAME examples,")
        print("  so per-example scores are correlated; the unpaired Welch test throws that away.")
        if paired.reject_h0():
            print(f"  Conclusion at alpha = {self.alpha}: reject H0 -- B's gain ({gain:+.4f}, "
                  f"CI [{paired.ci_low:+.4f}, {paired.ci_high:+.4f}]) is unlikely to be sampling noise.")
        else:
            print(f"  Conclusion at alpha = {self.alpha}: cannot reject H0 -- the observed gain "
                  f"({gain:+.4f}) is within sampling noise.")
        print("  Practical significance is separate: whether a gain of this size is worth deploying")
        print("  is a product decision, not a p-value.")
        return {"gain": gain, "paired": paired, "unpaired": unpaired}


@dataclass
class Exercise3Solution:
    """Exercise 3 -- CLT demonstration with increasing sample sizes.

    Statement: draw sample means from a strongly skewed (exponential) population
    for n in (1, 2, 10, 30, 100) and show (a) means approach a normal shape and
    (b) their spread shrinks like 1/sqrt(n).
    """
    seed: int = SEED
    sizes: tuple[int, ...] = (1, 2, 10, 30, 100)
    reps: int = 4000

    def run(self) -> list[tuple[int, float, float, float]]:
        """Worked solution: a table of means, SEs and skewness per size."""
        rng = np.random.default_rng(self.seed)
        print("  population: exponential, mean = sd = 1.0, skewness = 2 (strongly non-normal)")
        print("       n   mean-of-means   SE empirical   SE theory   skewness of means")
        rows: list[tuple[int, float, float, float]] = []
        for n in self.sizes:
            means = rng.exponential(1.0, size=(self.reps, n)).mean(axis=1)
            se_emp, se_theory = float(np.std(means, ddof=1)), 1.0 / np.sqrt(n)  # exponential sd = 1.0
            rows.append((n, float(means.mean()), se_emp, se_theory))
            print(f"  {n:>6d}   {means.mean():>13.4f}   {se_emp:>12.4f}   {se_theory:>10.4f}   "
                  f"{stats.skew(means):>9.3f}")
        ratio = rows[0][2] / rows[-1][2] if rows[-1][2] > 0 else float("nan")
        print(f"  SE shrinks like 1/sqrt(n): SE(n=1)/SE(n={rows[-1][0]}) = {ratio:.2f} "
              f"(theory: sqrt({rows[-1][0]}) = {np.sqrt(rows[-1][0]):.2f})")
        print("  Skewness collapses from ~2 toward 0 -- the sampling distribution of the mean")
        print("  becomes normal even though the population is nothing like normal. That is the CLT;")
        print("  to HALVE the standard error you need 4x the sample size.")
        return rows


# --------------------- Visualization (docstring section 7) ---------------------
def make_fig1() -> Path:
    """Figure 1: the two synthetic input datasets used throughout."""
    runtimes = generate_benchmark_runtimes(n=60)
    service = generate_service_times(pop_size=20000)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), constrained_layout=True)
    ax = axes[0]
    ax.hist(runtimes, bins=15, color="#4C72B0", edgecolor="white")
    ax.axvline(float(runtimes.mean()), color="#C44E52", lw=2, label=f"mean = {runtimes.mean():.1f} ms")
    ax.axvline(float(np.median(runtimes)), color="#55A868", lw=2, ls="--",
               label=f"median = {np.median(runtimes):.1f} ms")
    ax.set_xlabel("inference runtime (ms)")
    ax.set_ylabel("number of requests")
    ax.set_title("Benchmark runtimes (n = 60): right-skewed, mean > median")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    ax.hist(service, bins=40, color="#8172B2", edgecolor="white")
    ax.axvline(float(service.mean()), color="#C44E52", lw=2, label=f"mean = {service.mean():.2f} s")
    ax.axvline(float(np.median(service)), color="#55A868", lw=2, ls="--",
               label=f"median = {np.median(service):.2f} s")
    ax.set_xlabel("service time (s)")
    ax.set_ylabel("number of requests")
    ax.set_title("Service-time population (n = 20000): strongly skewed")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, "MATH021_fig1_input_datasets.png")


def make_fig2() -> Path:
    """Figure 2: the central limit theorem -- sample means turn bell-shaped."""
    population = generate_service_times(pop_size=20000)
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.6), constrained_layout=True)
    axes[0, 0].hist(population, bins=50, color="#8172B2", edgecolor="white")
    axes[0, 0].set_title(f"Population: exponential service times (skewness {stats.skew(population):.2f})")
    axes[0, 0].set_xlabel("service time (s)")
    axes[0, 0].set_ylabel("frequency")
    for ax, n in zip((axes[0, 1], axes[1, 0], axes[1, 1]), (2, 10, 50)):
        means = rng.exponential(1.0, size=(4000, n)).mean(axis=1)
        ax.hist(means, bins=40, density=True, color="#4C72B0", edgecolor="white", label="sample means")
        grid = np.linspace(float(means.min()), float(means.max()), 300)
        ax.plot(grid, stats.norm.pdf(grid, means.mean(), means.std()), color="#C44E52", lw=2,
                label="normal, same mean and SE")
        ax.set_title(f"Means of n = {n} samples (skewness {stats.skew(means):.2f})")
        ax.set_xlabel("sample mean of service time (s)")
        ax.set_ylabel("density")
        ax.legend(loc="upper right", fontsize=8)
    return _save(fig, "MATH021_fig2_clt_sample_means.png")


def make_fig3() -> Path:
    """Figure 3: standard error, theory vs simulation, and CI width vs n."""
    population = generate_service_times(pop_size=5000)
    sigma = float(np.std(population, ddof=0))
    lab = SamplingLab(population)
    sizes = (2, 5, 10, 20, 50, 100, 200)
    empirical = [SamplingLab.empirical_standard_error(lab.sample_means(n, reps=3000)) for n in sizes]
    theory = [sigma / np.sqrt(n) for n in sizes]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), constrained_layout=True)
    ax = axes[0]
    ax.plot(sizes, theory, "-", color="#C44E52", lw=2, label=r"theory $\sigma/\sqrt{n}$")
    ax.plot(sizes, empirical, "o", color="#4C72B0", ms=6, label="empirical SE of 3000 sample means")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("standard error of the mean (s)")
    ax.set_title("Standard error shrinks like 1/sqrt(n)")
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    half = [float(stats.t.ppf(0.975, n - 1)) * sigma / np.sqrt(n) for n in sizes]
    ax.plot(sizes, half, "o-", color="#55A868", lw=2, label="95% CI half-width")
    ax.set_xlabel("sample size n")
    ax.set_ylabel("95% CI half-width (s)")
    ax.set_title("Intervals narrow like 1/sqrt(n): 4x the data, 2x the precision")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, "MATH021_fig3_standard_error_ci.png")


def make_fig4(p_values: np.ndarray, t_observed: float, df: float, alpha: float = 0.05) -> Path:
    """Figure 4: the multiple-comparison hazard and one real t-test decision."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), constrained_layout=True)
    ax = axes[0]
    ax.hist(p_values, bins=30, color="#4C72B0", edgecolor="white")
    ax.axvline(alpha, color="#C44E52", lw=2, label=f"alpha = {alpha}")
    lucky = int((p_values < alpha).sum())
    ax.set_xlabel("p-value of a test where H0 is true")
    ax.set_ylabel("number of tests")
    ax.set_title(f"{len(p_values)} true-null tests: {lucky} land below alpha by chance")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    grid = np.linspace(-6.0, 6.0, 500)
    crit = float(stats.t.ppf(1.0 - alpha / 2.0, df))
    ax.plot(grid, stats.t.pdf(grid, df), color="#4C72B0", lw=2,
            label=f"t distribution under H0 (df = {df:.0f})")
    ax.fill_between(grid, stats.t.pdf(grid, df), where=np.abs(grid) >= crit,
                    color="#C44E52", alpha=0.4, label="rejection region")
    ax.axvline(t_observed, color="#55A868", lw=2, label=f"observed t = {t_observed:.2f}")
    ax.set_xlabel("t statistic")
    ax.set_ylabel("probability density")
    ax.set_title("Paired t-test, variant B vs A: observed statistic vs H0")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, "MATH021_fig4_ttests_multiple_comparisons.png")


# ------------------------------ Driver ------------------------------
def main() -> None:
    """Run all scenarios, the ELI5 walkthrough, the exercises and all figures."""
    reset_seed()
    section("MATH-021: Basic Statistics -- Mean, Variance, Sampling, Hypothesis Testing")
    print("All data is synthetic (seed 42); every printed number comes from real computation below.")

    section("Scenario 1: descriptive statistics for benchmark runtimes")
    runtimes = generate_benchmark_runtimes(n=60)
    print(DescriptiveAnalyzer(runtimes, name="inference runtimes (ms)").summary().as_report())
    print("  Which variance? ddof=0 treats the 60 runs as the whole population; ddof=1 estimates the")
    print("  spread of ALL possible runs from this sample -- the honest choice for benchmarks.")

    section("Scenario 2: confidence interval for accuracy (card workflow)")
    scores_a, scores_b = generate_paired_variant_scores(n_examples=200)
    ci = AccuracyConfidenceInterval(scores_a)
    low, high = ci.interval()
    print(f"  variant A per-example accuracy (n = {ci.n}): {ci.accuracy:.4f}")
    print(f"  standard error = sqrt(p(1-p)/n) = sqrt({ci.accuracy:.3f} * {1 - ci.accuracy:.3f} / {ci.n}) "
          f"= {ci.standard_error:.4f}")
    print(f"  95% CI = [{low:.4f}, {high:.4f}]   (card's example: sqrt(0.72 * 0.28 / 200) "
          f"= {np.sqrt(0.72 * 0.28 / 200):.4f})")
    print(f"  coverage simulation: {AccuracyConfidenceInterval.coverage_simulation():.3f} of 95% CIs "
          "contain the true accuracy (expect ~0.95 +/- 0.02 over 1000 reps)")

    section("Scenario 3: sampling with and without replacement + standard error")
    population = generate_service_times(pop_size=5000)
    lab = SamplingLab(population)
    sigma = float(np.std(population, ddof=0))
    print(f"  population: n = {population.size}, mean = {population.mean():.4f}, "
          f"sd = {sigma:.4f} (skewed service times)")
    with_rep = lab.sample_means(n=10, reps=2000, replace=True)
    without_rep = lab.sample_means(n=10, reps=2000, replace=False)
    print(f"  2000 samples of n = 10 WITH replacement   : mean of means {with_rep.mean():.4f}, "
          f"SE {SamplingLab.empirical_standard_error(with_rep):.4f}")
    print(f"  2000 samples of n = 10 WITHOUT replacement: mean of means {without_rep.mean():.4f}, "
          f"SE {SamplingLab.empirical_standard_error(without_rep):.4f}")
    print(f"  theory: SE = sigma/sqrt(n) = "
          f"{SamplingLab.theoretical_standard_error(sigma, 10):.4f}; without-replacement SE is "
          "slightly smaller (finite-population correction)")
    try:
        lab.draw(n=5001, reps=1, replace=False)
    except ValueError as exc:
        print(f"  guard rail (expected): {exc}")

    section("Scenario 4: central limit theorem on a skewed population")
    Exercise3Solution().run()

    section("Scenario 5: hypothesis testing -- manual formulas vs scipy")
    paired_res, unpaired_res = PairedComparison(scores_a, scores_b).run()
    print(paired_res.interpret())
    print(unpaired_res.interpret())
    print("  Every statistic above was computed from manual formulas and cross-checked against scipy")
    print("  (ttest_rel / ttest_ind) to < 1e-9; any mismatch raises immediately. Pairing matters:")
    print("  the paired test works on per-example differences, whose spread is smaller because both")
    print("  models agree on which examples are easy -- so it has more power.")

    section("Scenario 6: edge cases and classic statistical traps")
    edge = EdgeCaseShowcase()
    edge.small_sample_instability()
    edge.population_vs_sample_variance()
    edge.outlier_robustness()
    lucky_tests, p_values = edge.multiple_comparisons()
    edge.test_set_snooping()
    edge.validation_failures()

    eli5_walkthrough()

    section("Exercise 1 solution: descriptive stats + one-sample t-test on runtimes")
    Exercise1Solution().run()
    section("Exercise 2 solution: two model variants, conclusion at alpha = 0.05")
    Exercise2Solution().run()
    section("Exercise 3 solution: CLT with increasing sample sizes")
    print("  (Same class as scenario 4; identical numbers because seed 42 makes it deterministic.)")
    Exercise3Solution().run()

    section("Figures")
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4(p_values, paired_res.statistic, paired_res.df)
    print("\nAll scenarios, exercises and figures completed successfully.")


if __name__ == "__main__":
    main()
