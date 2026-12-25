"""MATH-025 — Bias-Variance Tradeoff and Generalization.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained learning module for card MATH-025 of the 37-card AI curriculum.
Run it with:  python3 MATH-025_bias_variance.py

1. Concept Summary (ELI5)
   Imagine throwing darts at a balloon hidden under a blanket. "Bias" is when all
   your darts land consistently off to the left — your aim itself is wrong.
   "Variance" is when your darts land all over the place — your aim changes with
   every throw. The blanket is "noise": even perfect aim cannot score every time,
   because you cannot see the target exactly. A machine-learning model is your
   aim: a model that is too simple is badly biased (it misses the pattern in the
   same way no matter which data it sees), a model that is too flexible is
   twitchy (it changes wildly with each new sample of data), and
   generalization — performing well on data never seen before — comes from
   balancing the two.

2. Use Cases
   Use case 1 — Choosing model capacity with a validation sweep.
   Suppose you must decide how large a model deserves to be trained. This module turns that
   question into a measurement you can repeat: fix a dataset, sweep the capacity knob, and
   watch what the errors do. In the code the knob is a polynomial degree from 1 to 12, but
   the protocol is identical for choosing tree depth, network width, or the parameter count
   of a small language model. For every degree the ExperimentRunner draws 30 independent
   training sets, fits the polynomial, and records the average training error and the average
   validation error. Training error always falls as capacity grows, because extra
   flexibility can only help a model match the points it was fitted on; validation error
   instead traces a U shape. It drops while the model is still too rigid to capture the sine
   wave, bottoms out where systematic error (bias) and sample sensitivity (variance) balance,
   then climbs as the model begins memorizing noise. The degree at the bottom of the U is the
   capacity to deploy. Two cautions travel with this protocol. Never rank candidates by
   training error alone, because it rewards every increase in size and cannot distinguish
   learning from memorization. And remember that the winning degree inherits selection
   noise: with a small validation set the apparent minimum can sit a degree or two from the
   true optimum, so confirm the winner on fresh data before committing to it.

   Use case 2 — Reading learning curves to diagnose fit.
   A learning curve plots error against the amount of training experience and is the fastest
   diagnostic tool a practitioner owns. This module builds the curve by retraining a fixed
   model on training sets of growing size and printing the training error and the validation
   error at each size. The shape of the pair tells you what is wrong. When both curves stay
   high and close together, the model is underfitting: it is too simple to capture the
   underlying sine wave, and extra data will not help, because the error comes from bias,
   not from sample sensitivity. When the training error sits near zero while validation
   error floats far above it, the model is overfitting: the gap, called the generalization
   gap, measures how much performance was borrowed from memorizing the particular sample.
   Watching that gap shrink as data grows tells you the model is variance-limited and that
   collecting more data is a direct cure. The card's diagnostic recipe applies step by
   step: plot both curves, decide whether the problem is bias or variance, act by adjusting
   capacity or regularization, then re-evaluate after the change. The same reading skill
   transfers to curves plotted against training epochs, where a validation loss that
   stalls early, or rises while training loss keeps falling, is the classic overfitting
   signature this module teaches you to recognize on sight.

   Use case 3 — Tuning regularization strength.
   Regularization is the deliberate purchase of bias with variance as the currency. A ridge
   penalty shrinks polynomial coefficients toward zero, taming the wild oscillations a
   degree-12 polynomial uses to pass near every noisy point; the shrunk model flexes less,
   so it reacts less violently to which particular sample it happened to see. The module's
   regularization scenario makes the trade visible in a table: as the penalty strength
   lambda rises, the variance column falls steeply while the bias-squared column creeps
   up, and validation error first improves and then degrades once the model is too stiff
   to follow the sine wave. The lambda at the bottom of that curve is the one you deploy.
   This is the cheapest capacity control available: it needs no new data and no
   architectural change, only a hyperparameter that says how much to distrust flexible
   fits. The same family includes weight decay in neural networks, pruning in trees, and
   early stopping, which halts training at the point where validation loss stops improving.
   All of them express the card's principle that regularization reduces variance at the
   cost of some bias. Practically, you sweep lambda exactly as the module does, on a
   validation split and never on the test set, because every value you try leaks
   information about the set it is scored on. The printed table shows why the card's
   exercise — add regularization to an overfitting model and watch the validation curve —
   almost always works the first time you try it.

   Use case 4 — Planning scaling experiments.
   The card's language-model example is worth internalizing as a planning tool: a
   25M-parameter model trained on children's stories learns grammar but not world
   knowledge, because the data, not the capacity, is the binding constraint. The
   bias-variance frame converts that sentence into an experiment plan. If learning curves
   show training and validation error pinned together and high, you are bias-limited, and
   the fix is capacity: a bigger model, richer features, or weaker regularization. If they
   show a wide gap, you are variance-limited, and the fix is data or regularization, not
   parameters. Scaling model and data together is the usual path because each unlocks the
   other: a larger model lowers bias but immediately becomes data-hungry, while more data
   suppresses variance and lets the next size of model pay off. The module's experiments
   are the miniature version of this planning loop. The complexity sweep is a scaling curve
   in capacity, the learning curve is a scaling curve in data, and together they tell you
   which resource to buy next. The same discipline governs compute budgets: before renting
   a large training run, verify on a small model that the curves say capacity is actually
   the bottleneck. One honest caveat from the card travels with the plan: modern deep
   networks complicate the classical picture with double descent, where error can fall
   again past the interpolation threshold, so treat the U shape as a strong default
   expectation rather than an iron law.

   Use case 5 — Keeping the test set untouched.
   The test set exists to answer exactly one question, once: how well does the final model
   perform on unseen data? Every other use quietly corrupts it. This module demonstrates
   the corruption as a controlled experiment. Models of degree 1 to 12 are trained on a
   training split and scored on a validation split and on a small test split. The honest
   protocol selects the degree with the best validation error and only then reads the test
   error once. The contaminated protocol selects whichever degree happened to score best on
   the test set itself, and then reports that same test score as the performance estimate.
   Averaged over many independent repetitions, the contaminated report is systematically
   optimistic: the minimum over a dozen noisy test scores is biased low, and the selected
   model is often one that overfits the accidents of the small test sample. The module
   prints the size of that optimism and shows the reported number sitting below the true
   error of the very same model. The lesson generalizes far beyond polynomials. Every time
   a leaderboard is queried repeatedly, every time a test set informs a modeling decision,
   the same optimistic bias seeps in, and reported progress becomes fiction. The defense
   is procedural discipline: lock the test set away during development, make every
   selection decision on validation data, allow yourself a single final evaluation, and
   report the generalization gap next to the score so readers can judge variance, not just
   central performance.

   Use case 6 — Judging how much to trust one validation number.
   A single train/validation split is one draw from a distribution, and treating its
   numbers as exact truth is a quiet but common mistake. This module shows how misleading
   one draw can be. An overfitting degree-12 model is retrained on 200 different random
   splits, and the generalization gap — the distance between validation and training
   error — is recorded each time. The distribution of those gaps is wide: most splits
   expose the overfitting clearly, but a noticeable fraction of unlucky splits produce a
   small gap that would look healthy to a reader who saw only that one experiment. The
   companion experiment shows the same instability in model selection: when the validation
   set holds only ten points, repeatedly drawing fresh validation sets selects wildly
   different degrees, while a two-hundred-point validation set concentrates its choices
   near the optimum. The practical conclusions are cheap to adopt. Report validation
   results together with an uncertainty, either by repeating splits or by cross-validation,
   rather than quoting a single number. Prefer validation sets large enough that the
   difference between your top two candidates exceeds the noise in the validation estimate
   itself. And when a comparison is decided by a margin smaller than the observed
   split-to-split variation, call it a tie and gather more data instead of declaring a
   winner. The module prints percentiles and selection frequencies precisely so you can
   see how much a validation score can wobble before you decide to trust it.

   Use case 7 — Deciding between more data and a bigger model.
   Every team with a fixed budget eventually asks the same question: should we spend it on
   more data or on a bigger model? The bias-variance decomposition turns this into a
   readable diagnosis. If training and validation errors are both high and nearly equal,
   the model is bias-limited: more data changes almost nothing, while capacity, richer
   features, or weaker regularization would. If training error is low and validation error
   towers above it, the model is variance-limited: more data directly shrinks the gap, and
   regularization can substitute for some of it. The module's learning curves make the
   decision visual: plot both errors against training-set size and see which resource
   actually moves them. The curve shape even supports forecasting: when validation error
   falls steadily as data doubles, you can extrapolate roughly how much data is needed to
   reach a target error before paying to collect it. This is also the antidote to the
   card's first pitfall, increasing model size without adding data or regularization, which
   buys bias reduction you cannot cash because variance takes the winnings back. The same
   logic, applied repeatedly, produces the scaling recipes behind modern language models,
   where parameter count and token count are grown together because either alone stalls.
   The exercise solutions in this file train the reading skill on synthetic data where the
   true answer is known, so you can check your diagnosis against ground truth before
   making the call on real projects.

3. Assumptions
   - Python 3.12.16 on CPU-only Linux; numpy 2.1.3 and matplotlib 3.9.2 (Agg backend,
     headless). No network access and no other libraries are used.
   - All data are synthetic and seeded: y = sin(2*pi*x) + N(0, 0.3^2), x uniform on
     [0, 1], drawn with np.random.default_rng(42); every scenario is deterministic
     given the fixed call order in main().
   - Interpretation of the card: it lists PyTorch under tools; this module implements
     the same workflow (train a small and a larger model on a fixed dataset, compare
     generalization gaps, adjust capacity and regularization) with numpy least-squares
     polynomials, because the guide requires a fast, deterministic, CPU-only
     educational simulation; every conclusion transfers unchanged to gradient-trained
     models.
   - Interpretation of "loss curves over training": least-squares fits have no epoch
     axis, so curves are plotted against training-set size and model capacity. The
     card's epoch-wise reading rules (both losses high = underfit; train low while
     validation rises = overfit) apply identically.
   - Scope: the identity shown is the classical squared-loss regression decomposition.
     The card's limitations (double descent, deep networks) are acknowledged but not
     simulated.
   - Protocol constants (task spec): 30 resampled training sets per complexity level;
     validation sets of 200 points unless an edge case varies them deliberately; the
     test set is touched once in the honest protocol.

4. Source Datasets
   - Name: noisy_sine_1d. Origin: synthetic, generated by this module (code:
     ExperimentRunner.true_function and ExperimentRunner.sample_xy) with the fixed
     seed 42. License: generated by this module, CC0.
   - Size: drawn on demand — 25-point training resamples, 200-point validation sets,
     4000-point truth/test sets, a 300-point decomposition grid, plus the smaller
     split sizes used by the edge-case experiments.
   - Schema: x is float64 uniform on [0, 1]; y is float64 = sin(2*pi*x) plus Gaussian
     noise with standard deviation 0.3.

5. Working Code
   - ExperimentRunner (dataclass): the single engine reused by every scenario and
     exercise. It generates the noisy-sine datasets, fits polynomials with
     np.linalg.lstsq on a scaled Vandermonde matrix (or a ridge variant that shrinks
     every coefficient except the intercept), computes MSEs, and produces the
     bias-variance decomposition by refitting on many resampled training sets.
   - Happy-path scenarios: ComplexitySweepScenario (train vs validation error per
     degree — the U curve), DecompositionScenario (bias^2, variance, noise and their
     sum vs the empirically measured expected test error), LearningCurveScenario
     (error vs training-set size for an underfitting and an overfitting model),
     RegularizationScenario (ridge penalty sweep at fixed high capacity).
   - Edge cases (EdgeCaseScenarios): input validation raising TypeError/ValueError
     with informative messages; zero training error as a memorization red flag;
     evaluating variance from a single split (misleading); a validation set that is
     too small (noisy model selection); test-set contamination (selecting on the test
     set yields an optimistic report).
   - Exercise solutions: Exercise1Solution, Exercise2Solution, Exercise3Solution.

6. ELI5 Code Walkthrough
   Run the file and read the first block, or call eli5_walkthrough() directly: it
   fits a stiff straight line and a wiggly degree-11 line to 12 foggy measurements,
   prints their miss-distances on fresh data, and shows how much the wiggly line's
   predictions wander across five different 12-point samples compared with the
   straight line's.

7. Visualization (all saved at dpi=120 into figures/ next to this file)
   - figures/MATH025_fig1_noisy_sine_and_fits.png
   - figures/MATH025_fig2_complexity_sweep.png
   - figures/MATH025_fig3_bias_variance_decomposition.png
   - figures/MATH025_fig4_learning_curves.png
   - figures/MATH025_fig5_regularization_effect.png
   - figures/MATH025_fig6_test_set_contamination.png

8. Expected Outcomes (printed at runtime; stochastic numbers carry tolerances)
   - ELI5 walkthrough: the straight line's fresh-data miss-distance stays near its
     training miss-distance (both roughly 0.2-0.6); the wiggly line's training
     miss-distance is ~0 but its fresh-data miss-distance is much larger (typically
     0.3-3 for one 12-point sample); across five refits the wiggly predictions at
     x = 0.25, 0.5, 0.75 move far more than the straight line's (usually 10x+).
   - Complexity sweep: training MSE decreases monotonically with degree (about
     0.2-0.3 at degree 1 to below 0.01 at degree 12); validation MSE is U-shaped
     with its minimum at degree 3-6, within roughly 0.10-0.17 of the noise floor
     0.09; the standard deviation of validation error across resamples grows with
     degree.
   - Decomposition: noise is exactly 0.09; bias^2 at degrees 1 and 2 is about
     0.19-0.21 (nearly identical — the sine is odd around x = 0.5, so the even
     quadratic term adds nothing); at degrees 3-6 bias^2 drops below about 0.02;
     at degree 12 variance dominates (roughly 0.1-2.0). The identity check agrees
     within about 25 percent relative for degrees 1-8, more loosely at 9-12.
   - Learning curves: degree 2 plateaus with train and val both near 0.25-0.40 and
     a gap below 0.09 at every size (underfitting, bias-limited); degree 12 keeps
     training MSE near zero, starts with a large validation error at n = 12 and
     closes the gap as n grows, crossing below the noise floor inside the swept
     range n = 12..190 (overfitting, variance-limited).
   - Regularization: raising the ridge lambda from 0 to the best value cuts
     variance by well over half and improves validation MSE; pushing lambda to 10
     makes bias^2 dominant (the model shrinks toward a constant).
   - Edge cases: degree 24 on 25 points reaches training MSE below 1e-10 with a far
     higher validation MSE (memorization red flag); the 200-split gap distribution
     has a median well above zero yet a non-trivial minority of splits shows a
     deceptively small gap (see printed percentiles); a 10-point validation set
     selects scattered degrees while a 200-point set concentrates near the optimum;
     selecting on the 40-point test set reports an optimistically biased error
     (typically a few percent to a few tens of percent) with an upward-drifting
     selected degree.
   - Exercises print the same quantities computed the same way (fresh seeded
     runners), so their numbers reproduce the scenario values by construction.

9. Exercises (hints only — full solutions are the classes in section 10)
   - Exercise 1: compute the bias-variance decomposition across the polynomial
     sweep and print the three components per degree, their sum, and the empirical
     expected test error; find where bias^2 and variance cross. Hint: one call to
     ExperimentRunner.sweep_complexity returns every number you need.
   - Exercise 2: draw learning curves for an underfitting and an overfitting model
     and diagnose each from the train/validation gap; at which size does the
     overfit model's gap fall below the noise floor? Hint:
     ExperimentRunner.learning_curve.
   - Exercise 3: demonstrate test-set contamination — select the model on the test
     set instead of the validation set and compare the reported error with the
     selected model's true error. Hint: EdgeCaseScenarios has a reusable method
     for the whole protocol.
   - Bonus (from the card): re-run Exercise 1 with ridge_lambda = 0.1 and watch
     bias^2 rise while variance falls — the see-saw in one number change.

10. Exercise Solutions
    - Exercise1Solution: decomposition table per degree plus the identity check
      (accepts an optional ridge_lambda for the bonus exercise).
    - Exercise2Solution: learning-curve tables for degrees 2 and 12 with a printed
      diagnosis per size and a final verdict per model.
    - Exercise3Solution: runs the contamination protocol and interprets the
      optimism, the honest report, and the selected degrees.
"""

# MATH-025 — Bias-Variance Tradeoff and Generalization
# 
# Purpose: a runnable, self-contained lesson on bias, variance, irreducible noise,
# the complexity sweep, learning curves, regularization, and test-set discipline,
# for students and beginning practitioners (card MATH-025).

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless backend: must be set before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

SEED = 42
DEGREES: tuple[int, ...] = tuple(range(1, 13))
LEARNING_SIZES: tuple[int, ...] = (12, 15, 20, 30, 45, 65, 90, 130, 190)
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
SAVED_FIGURES: list[Path] = []


def set_seeds(seed: int = SEED) -> None:
    """Seed both random sources so every entry point is reproducible."""
    random.seed(seed)
    np.random.seed(seed)


set_seeds()  # fixed seed at import time, per the module contract


def section(title: str) -> None:
    """Print a prominent section header so console output stays readable."""
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def fmt(value: float, width: int = 10) -> str:
    """Format a float with 4 significant digits, right-aligned for tables."""
    return f"{value:>{width}.4g}"


def save_figure(fig: Figure, filename: str) -> Path:
    """Save a figure into figures/ at dpi=120, close it, and report the path."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    SAVED_FIGURES.append(path)
    print(f"[figure] saved: {path}")
    return path


def line_figure(series: Iterable[tuple], xlabel: str, ylabel: str, title: str, filename: str,
                ylog: bool = False, xlog: bool = False, hline: tuple[float, str] | None = None,
                vline: float | None = None, annotate: str | None = None,
                figsize: tuple[float, float] = (9.0, 4.8)) -> Path:
    """Shared line-plot builder for every figure (DRY).

    Each entry of series is (x, y, style, color, label); styles are matplotlib
    format strings such as "o-", "s--" or ":".
    """
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    for xs, ys, style, color, label in series:
        ax.plot(xs, ys, style, color=color, lw=1.8, label=label)
    if hline is not None:
        ax.axhline(hline[0], color="0.3", ls="--", lw=1.4, label=hline[1])
    if vline is not None:
        ax.axvline(vline, color="0.4", ls=":", lw=1.5)
    if annotate is not None:
        ax.annotate(annotate, xy=(0.0, 0.0), xycoords="axes fraction",
                    xytext=(0.97, 0.55), textcoords="axes fraction",
                    ha="right", fontsize=9)
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3, which="both")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right")
    return save_figure(fig, filename)


def diagnose_split(train_mse: float, val_mse: float, noise: float) -> str:
    """Heuristic fit diagnosis from a (train, val) error pair.

    Why these rules: an underfit model cannot get near the noise floor even on
    the data it was fitted on, while an overfit model fits train nearly
    perfectly but keeps a wide gap to validation.
    """
    gap = val_mse - train_mse
    if train_mse > 2.0 * noise:
        return "underfitting (both errors far above the noise floor)"
    if gap > noise:
        return "overfitting (train near zero, wide generalization gap)"
    return "balanced (near the noise floor with a small gap)"


@dataclass
class ExperimentRunner:
    """The single data-generating and model-fitting engine of the module.

    Every scenario and exercise reuses this class (DRY): it draws noisy-sine
    datasets, fits polynomials by least squares on a scaled Vandermonde matrix
    (with an optional ridge penalty), and computes errors. The "Vandermonde"
    matrix has one column per power: 1, t, t^2, ..., t^degree.
    """

    seed: int = SEED
    sigma: float = 0.3          # standard deviation of the irreducible noise
    n_train: int = 25           # points per resampled training set
    n_val: int = 200           # points per fresh validation set
    n_test: int = 4000         # points for the big "truth" evaluation set
    n_grid: int = 300           # dense grid used for the decomposition
    n_resamples: int = 30      # resampled training sets per complexity level
    x_min: float = 0.0
    x_max: float = 1.0
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate constants once, then create the seeded generator."""
        if self.sigma < 0:
            raise ValueError(f"sigma must be >= 0, got {self.sigma}")
        if self.n_train < 2:
            raise ValueError(f"n_train must be >= 2, got {self.n_train}")
        if self.x_min >= self.x_max:
            raise ValueError(f"x_min must be below x_max, got {self.x_min} >= {self.x_max}")
        self.rng = np.random.default_rng(self.seed)

    # ---------- data generation ----------

    @staticmethod
    def true_function(x: np.ndarray) -> np.ndarray:
        """The hidden rule of this module: one full sine period on [0, 1]."""
        return np.sin(2.0 * np.pi * np.asarray(x, dtype=float))

    def sample_xy(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw n points with x uniform on [x_min, x_max] and y = f(x) + noise."""
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise TypeError(f"n must be an int, got {type(n).__name__}: {n!r}")
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        x = self.rng.uniform(self.x_min, self.x_max, int(n))
        return x, self.true_function(x) + self.rng.normal(0.0, self.sigma, int(n))

    # ---------- fitting and prediction ----------

    def _scale(self, x: np.ndarray) -> np.ndarray:
        """Map [x_min, x_max] onto [-1, 1] so high powers stay well-conditioned."""
        return 2.0 * (x - self.x_min) / (self.x_max - self.x_min) - 1.0

    def _design(self, x: np.ndarray, degree: int) -> np.ndarray:
        """Vandermonde design matrix with columns 1, t, ..., t^degree."""
        return np.vander(self._scale(x), degree + 1, increasing=True)

    @staticmethod
    def _as_1d(name: str, arr: Iterable[float] | np.ndarray) -> np.ndarray:
        """Coerce input to a finite 1-D float array or raise with a clear message."""
        a = np.asarray(arr, dtype=float)
        if a.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got {a.ndim} dimensions")
        if a.size == 0:
            raise ValueError(f"{name} must be non-empty")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name} contains NaN or infinite values")
        return a

    def fit_poly(self, x: np.ndarray, y: np.ndarray, degree: int,
                 ridge_lambda: float = 0.0) -> np.ndarray:
        """Fit a polynomial of the given degree; returns ascending coefficients.

        ridge_lambda = 0 gives ordinary least squares (minimum-norm solution
        when the system is underdetermined, e.g. degree >= number of points).
        ridge_lambda > 0 adds an L2 penalty on every coefficient EXCEPT the
        intercept — shrinking the constant term would bias the model away from
        the data's mean level for no benefit.
        """
        if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
            raise TypeError(f"degree must be an int, got {type(degree).__name__}: {degree!r}")
        if degree < 0:
            raise ValueError(f"degree must be >= 0, got {degree}")
        if isinstance(ridge_lambda, bool) or not isinstance(ridge_lambda, (int, float, np.floating)):
            raise TypeError(f"ridge_lambda must be a float, got {type(ridge_lambda).__name__}")
        if ridge_lambda < 0:
            raise ValueError(f"ridge_lambda must be >= 0, got {ridge_lambda}")
        x_arr, y_arr = self._as_1d("x", x), self._as_1d("y", y)
        if x_arr.shape != y_arr.shape:
            raise ValueError(f"x and y must have the same length, got {x_arr.size} and {y_arr.size}")
        design = self._design(x_arr, int(degree))
        if ridge_lambda <= 0.0:
            return np.linalg.lstsq(design, y_arr, rcond=None)[0]
        k = int(degree) + 1
        penalty = np.eye(k)
        penalty[0, 0] = 0.0  # never penalize the intercept (see docstring)
        a_mat = design.T @ design + float(ridge_lambda) * penalty
        b_vec = design.T @ y_arr
        try:
            return np.linalg.solve(a_mat, b_vec)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(a_mat, b_vec, rcond=None)[0]  # degenerate: min-norm

    def predict(self, coef: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Evaluate the fitted polynomial (ascending coefficients) at x."""
        c = np.asarray(coef, dtype=float)
        if c.ndim != 1 or c.size < 1:
            raise ValueError("coef must be a non-empty 1-D coefficient vector")
        return self._design(self._as_1d("x", x), c.size - 1) @ c

    @staticmethod
    def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Mean squared error — the average squared miss-distance."""
        return float(np.mean((np.asarray(y_true, dtype=float) - y_pred) ** 2))

    def fit_errors(self, degree: int, x_train: np.ndarray, y_train: np.ndarray,
                   x_eval: np.ndarray, y_eval: np.ndarray,
                   ridge_lambda: float = 0.0) -> tuple[float, float]:
        """Fit on one training split and return (train_mse, eval_mse)."""
        coef = self.fit_poly(x_train, y_train, degree, ridge_lambda)
        return (self.mse(y_train, self.predict(coef, x_train)),
                self.mse(y_eval, self.predict(coef, x_eval)))

    # ---------- bias-variance machinery (reused everywhere) ----------

    def resample_fits(self, degree: int, n_resamples: int | None = None,
                      n_train: int | None = None,
                      ridge_lambda: float = 0.0) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Fit the model on many independent resampled training sets.

        Each element is (x, y, coef) so callers can also measure training
        error without regenerating the data.
        """
        m = self.n_resamples if n_resamples is None else int(n_resamples)
        n = self.n_train if n_train is None else int(n_train)
        return [(x, y, self.fit_poly(x, y, degree, ridge_lambda))
                for x, y in (self.sample_xy(n) for _ in range(m))]

    def decompose(self, degree: int, ridge_lambda: float = 0.0,
                  n_resamples: int | None = None) -> dict[str, float]:
        """Estimate every term of E[(y - f_hat(x))^2] = bias^2 + variance + noise.

        bias^2: how far the AVERAGE of many refits sits from the true curve
        (systematic error). variance: how much individual refits wander around
        that average (sample sensitivity). noise: sigma^2 by construction and
        irreducible. "empirical" is the expected test MSE measured directly on
        a large noisy holdout; it should land near the three-term sum.
        """
        fits = self.resample_fits(degree, n_resamples, ridge_lambda=ridge_lambda)
        grid = np.linspace(self.x_min, self.x_max, self.n_grid)
        preds = np.vstack([self.predict(c, grid) for _, _, c in fits])  # (M, G)
        f_bar, f_true = preds.mean(axis=0), self.true_function(grid)
        bias_sq = float(np.mean((f_bar - f_true) ** 2))
        variance = float(np.mean(preds.var(axis=0, ddof=1)))
        noise = float(self.sigma ** 2)
        x_te, y_te = self.sample_xy(self.n_test)
        test_errs = [self.mse(y_te, self.predict(c, x_te)) for _, _, c in fits]
        train_errs = [self.mse(y, self.predict(c, x)) for x, y, c in fits]
        val_errs = []
        for _, _, c in fits:
            xv, yv = self.sample_xy(self.n_val)
            val_errs.append(self.mse(yv, self.predict(c, xv)))
        return {"degree": float(degree), "ridge_lambda": float(ridge_lambda),
                "train_mse": float(np.mean(train_errs)), "val_mse": float(np.mean(val_errs)),
                "val_std": float(np.std(val_errs, ddof=1)), "bias_sq": bias_sq,
                "variance": variance, "noise": noise, "total": bias_sq + variance + noise,
                "empirical": float(np.mean(test_errs))}

    def sweep_complexity(self, degrees: Iterable[int] = DEGREES, ridge_lambda: float = 0.0,
                         n_resamples: int | None = None) -> list[dict[str, float]]:
        """Run decompose() for every degree — the model-complexity sweep."""
        return [self.decompose(int(d), ridge_lambda=ridge_lambda, n_resamples=n_resamples)
                for d in degrees]

    def ridge_sweep(self, degree: int, lambdas: Iterable[float],
                    n_resamples: int | None = None) -> list[dict[str, float]]:
        """Run decompose() for every ridge penalty at fixed capacity."""
        return [self.decompose(degree, ridge_lambda=float(lam), n_resamples=n_resamples)
                for lam in lambdas]

    def learning_curve(self, degree: int, sizes: Iterable[int] = LEARNING_SIZES,
                       n_resamples: int | None = None) -> list[dict[str, float]]:
        """Average train/val error for growing training-set sizes (one model)."""
        m = self.n_resamples if n_resamples is None else int(n_resamples)
        rows: list[dict[str, float]] = []
        for n in sizes:
            if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) <= 0:
                raise ValueError(f"sizes must be positive ints, got {n!r}")
            train_errs, val_errs = [], []
            for _ in range(m):
                x, y = self.sample_xy(int(n))
                coef = self.fit_poly(x, y, degree)
                train_errs.append(self.mse(y, self.predict(coef, x)))
                xv, yv = self.sample_xy(self.n_val)
                val_errs.append(self.mse(yv, self.predict(coef, xv)))
            rows.append({"size": float(n), "train_mse": float(np.mean(train_errs)),
                         "val_mse": float(np.mean(val_errs))})
        return rows


@dataclass
class Scenario:
    """Base for all scenarios: each gets its own seeded runner so every part of
    the lesson is deterministic and order-independent."""

    runner: ExperimentRunner = field(default_factory=lambda: ExperimentRunner(seed=SEED))


@dataclass
class ComplexitySweepScenario(Scenario):
    """Happy path: train error falls with capacity, validation error is U-shaped."""

    degrees: tuple[int, ...] = DEGREES

    def run(self) -> list[dict[str, float]]:
        set_seeds()
        rows = self.runner.sweep_complexity(self.degrees)
        print(f"{'degree':>6} | {'train MSE':>10} | {'val MSE ± std (30 resamples)':>28} | {'gap':>8}")
        for r in rows:
            gap = r["val_mse"] - r["train_mse"]
            print(f"{int(r['degree']):>6} | {fmt(r['train_mse'])} | "
                  f"{r['val_mse']:>14.4g} ± {r['val_std']:<11.3g} | {gap:>8.4f}")
        best, last = min(rows, key=lambda r: r["val_mse"]), rows[-1]
        print(f"\ntraining MSE falls monotonically ({rows[0]['train_mse']:.4g} at degree 1 to "
              f"{last['train_mse']:.3g} at degree {int(last['degree'])}); it can only reward capacity.")
        print(f"validation MSE is U-shaped: minimum {best['val_mse']:.4g} at degree "
              f"{int(best['degree'])}, rising again to {last['val_mse']:.4g} at degree "
              f"{int(last['degree'])} as the model starts memorizing noise.")
        print(f"noise floor is sigma^2 = {self.runner.sigma ** 2:.3f}; the best degree sits close "
              "to it, which is the signature of well-balanced capacity.")
        degs = [int(r["degree"]) for r in rows]
        line_figure(
            [(degs, [r["train_mse"] for r in rows], "o-", "#1f77b4",
              "training MSE (mean of 30 resamples)"),
             (degs, [r["val_mse"] for r in rows], "s-", "#d62728",
              "validation MSE (mean of 30 resamples)")],
            xlabel="polynomial degree (model capacity)",
            ylabel="mean squared error (log scale)",
            title="Complexity sweep: training error falls, validation error is U-shaped",
            filename="MATH025_fig2_complexity_sweep.png", ylog=True,
            vline=float(best["degree"]),
            annotate=f"best degree = {int(best['degree'])}, val MSE = {best['val_mse']:.3f}")
        return rows


@dataclass
class DecompositionScenario(Scenario):
    """Happy path: estimate bias^2, variance and noise per degree; check the identity."""

    degrees: tuple[int, ...] = DEGREES

    def run(self) -> list[dict[str, float]]:
        set_seeds()
        rows = self.runner.sweep_complexity(self.degrees)
        print("Expected test error identity (squared loss, regression):")
        print("  E[(y - f_hat(x))^2] = bias^2 + variance + noise")
        print("  bias^2   = (E_over_samples[f_hat(x)] - f(x))^2, averaged over x  (systematic error)")
        print("  variance = E_over_samples[(f_hat(x) - E[f_hat(x)])^2]            (sample sensitivity)")
        print(f"  noise    = sigma^2 = {self.runner.sigma ** 2:.4f} by construction (irreducible)\n")
        print(f"{'degree':>6} | {'bias^2':>10} | {'variance':>10} | {'noise':>7} | "
              f"{'b^2+v+n':>10} | {'empirical':>10} | {'rel diff':>8}")
        rel = [abs(r["empirical"] - r["total"]) / r["total"] for r in rows]
        for r, d in zip(rows, rel):
            print(f"{int(r['degree']):>6} | {fmt(r['bias_sq'])} | {fmt(r['variance'])} | "
                  f"{r['noise']:>7.3f} | {fmt(r['total'])} | {fmt(r['empirical'])} | {d:>8.3f}")
        low = [d for r, d in zip(rows, rel) if r["degree"] <= 8]
        print(f"\nidentity check: max relative gap between the empirical expected test MSE and\n"
              f"bias^2+variance+noise over degrees 1-8 is {max(low):.3f} (30 resamples give\n"
              "Monte-Carlo wobble; degrees 9-12, where resample variance is huge, are looser).")
        print("note: degree 1 and degree 2 show nearly the same bias^2 because the sine is odd\n"
              "around x = 0.5, so the even quadratic term contributes nothing on [0, 1].")
        degs = [int(r["degree"]) for r in rows]
        line_figure(
            [(degs, [r["bias_sq"] for r in rows], "o-", "#1f77b4", "bias^2 (systematic error)"),
             (degs, [r["variance"] for r in rows], "s-", "#d62728", "variance (sample sensitivity)"),
             (degs, [r["total"] for r in rows], "^--", "black", "bias^2 + variance + noise"),
             (degs, [r["empirical"] for r in rows], "d:", "#9467bd", "empirical expected test MSE")],
            xlabel="polynomial degree (model capacity)",
            ylabel="mean squared error (log scale)",
            title="Bias-variance decomposition across the complexity sweep",
            filename="MATH025_fig3_bias_variance_decomposition.png", ylog=True,
            hline=(rows[0]["noise"], f"irreducible noise = sigma^2 = {rows[0]['noise']:.3f}"))
        return rows


@dataclass
class LearningCurveScenario(Scenario):
    """Happy path: error vs training-set size; the gap diagnoses over vs underfit."""

    sizes: tuple[int, ...] = LEARNING_SIZES
    degrees: tuple[int, ...] = (2, 12)

    def run(self) -> dict[int, list[dict[str, float]]]:
        set_seeds()
        noise = self.runner.sigma ** 2
        out: dict[int, list[dict[str, float]]] = {}
        panels: list[tuple[int, list[dict[str, float]]]] = []
        for degree in self.degrees:
            rows = self.runner.learning_curve(degree, self.sizes)
            out[degree] = rows
            panels.append((degree, rows))
            print(f"\nlearning curve for degree {degree}:")
            print(f"{'n':>5} | {'train MSE':>10} | {'val MSE':>10} | {'gap':>8} | diagnosis")
            for r in rows:
                gap = r["val_mse"] - r["train_mse"]
                print(f"{int(r['size']):>5} | {fmt(r['train_mse'])} | {fmt(r['val_mse'])} | "
                      f"{gap:>8.4f} | {diagnose_split(r['train_mse'], r['val_mse'], noise)}")
            first_ok = next((int(r["size"]) for r in rows if r["val_mse"] - r["train_mse"] < noise), None)
            if degree <= 3:
                print(f"verdict: degree {degree} UNDERFITS — train and val converge to "
                      f"{rows[-1]['val_mse']:.3f}, far above the noise floor {noise:.3f}; the gap\n"
                      "never widens because the error is bias, and extra data cannot fix bias.")
            else:
                where = f"at n >= {first_ok}" if first_ok is not None else "never in the swept range"
                print(f"verdict: degree {degree} OVERFITS at small n — training error collapses toward\n"
                      f"zero while validation error towers above it; the gap closes with data ({where}).")
        fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), constrained_layout=True)
        for ax, (degree, rows) in zip(axes, panels):
            sizes = [int(r["size"]) for r in rows]
            ax.plot(sizes, [r["train_mse"] for r in rows], "o-", color="#1f77b4", label="training MSE")
            ax.plot(sizes, [r["val_mse"] for r in rows], "s-", color="#d62728", label="validation MSE")
            ax.axhline(noise, color="0.3", ls="--", lw=1.2, label=f"noise floor = {noise:.2f}")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel("training-set size n (log scale)")
            ax.set_ylabel("mean squared error (log scale)")
            ax.set_title(f"degree {degree}")
            ax.grid(alpha=0.3, which="both")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper right")
        fig.suptitle("Learning curves: small gap at high error = underfitting; wide gap = overfitting")
        save_figure(fig, "MATH025_fig4_learning_curves.png")
        return out


@dataclass
class RegularizationScenario(Scenario):
    """Happy path: a ridge penalty trades bias for variance at fixed capacity."""

    degree: int = 12
    lambdas: tuple[float, ...] = (0.0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0)

    def run(self) -> list[dict[str, float]]:
        set_seeds()
        rows = self.runner.ridge_sweep(self.degree, self.lambdas)
        print(f"ridge penalty sweep for a fixed degree-{self.degree} polynomial (30 resamples each):")
        print(f"{'lambda':>9} | {'bias^2':>10} | {'variance':>10} | {'b^2+v':>10} | {'val MSE':>10}")
        for r in rows:
            print(f"{r['ridge_lambda']:>9.4g} | {fmt(r['bias_sq'])} | {fmt(r['variance'])} | "
                  f"{fmt(r['bias_sq'] + r['variance'])} | {fmt(r['val_mse'])}")
        best, base = min(rows, key=lambda r: r["val_mse"]), rows[0]
        var_drop = 100.0 * (1.0 - best["variance"] / base["variance"]) if base["variance"] > 0 else 0.0
        print(f"\nraising lambda from {base['ridge_lambda']:g} to {best['ridge_lambda']:g} cuts "
              f"variance by {var_drop:.0f}% ({base['variance']:.4g} -> {best['variance']:.4g}) "
              f"while bias^2 rises from {base['bias_sq']:.4g} to {best['bias_sq']:.4g}; validation "
              f"MSE improves from {base['val_mse']:.4g} to {best['val_mse']:.4g}. That is the "
              "see-saw: regularization buys bias with variance as the currency.")
        print("push lambda too far (10.0) and bias^2 dominates — the polynomial is shrunk toward a\n"
              "nearly constant fit and can no longer follow the sine wave.")
        pos = [r for r in rows if r["ridge_lambda"] > 0]
        lams = [r["ridge_lambda"] for r in pos]
        line_figure(
            [(lams, [r["bias_sq"] for r in pos], "o-", "#1f77b4", "bias^2 (systematic error)"),
             (lams, [r["variance"] for r in pos], "s-", "#d62728", "variance (sample sensitivity)"),
             (lams, [r["val_mse"] for r in pos], "^-", "black", "validation MSE")],
            xlabel="ridge penalty lambda (log scale)", ylabel="mean squared error (log scale)",
            title=f"Regularization at degree {self.degree}: variance falls, bias rises",
            filename="MATH025_fig5_regularization_effect.png", ylog=True, xlog=True,
            hline=(base["val_mse"], f"unregularized val MSE = {base['val_mse']:.3f}"),
            vline=best["ridge_lambda"])
        return rows


@dataclass
class EdgeCaseScenarios(Scenario):
    """Failure modes and traps around the tradeoff, each as a labelled method."""

    def input_validation_demo(self) -> None:
        """Show that malformed inputs raise TypeError/ValueError with clear messages."""
        x, y = self.runner.sample_xy(10)
        x_nan = x.copy()
        x_nan[0] = np.nan
        cases: tuple[tuple[str, Callable[[], object]], ...] = (
            ("degree = 2.5 (wrong type)", lambda: self.runner.fit_poly(x, y, 2.5)),
            ("degree = -1 (nonsense value)", lambda: self.runner.fit_poly(x, y, -1)),
            ("ridge_lambda = -0.1 (negative)", lambda: self.runner.fit_poly(x, y, 3, ridge_lambda=-0.1)),
            ("x and y of different lengths", lambda: self.runner.fit_poly(x[:4], y, 3)),
            ("NaN inside x", lambda: self.runner.fit_poly(x_nan, y, 3)),
            ("sample size n = 0", lambda: self.runner.sample_xy(0)),
        )
        for name, fn in cases:
            try:
                fn()
                print(f"  {name}: no error raised (unexpected!)")
            except (TypeError, ValueError) as exc:
                print(f"  {name}: caught {type(exc).__name__}: {exc}")

    def zero_training_error(self, n_train: int = 25, n_val: int = 400) -> dict[int, tuple[float, float]]:
        """Edge case: zero training error is a memorization red flag, not success."""
        x, y = self.runner.sample_xy(n_train)
        xv, yv = self.runner.sample_xy(n_val)
        rows: dict[int, tuple[float, float]] = {}
        for degree in (4, n_train - 1):
            tr, va = self.runner.fit_errors(degree, x, y, xv, yv)
            rows[degree] = (tr, va)
            flag = "   <-- fits every training point exactly" if tr < 1e-10 else ""
            print(f"  degree {degree:>2}: train MSE = {tr:.3g}, val MSE = {va:.4g}{flag}")
        tr24, va24 = rows[n_train - 1]
        print(f"  RED FLAG: the degree-{n_train - 1} fit reaches train MSE = {tr24:.3g} (essentially\n"
              f"  zero — it interpolates every point, noise included) yet scores val MSE = {va24:.4g},\n"
              f"  far above the noise floor {self.runner.sigma ** 2:.3f}. Zero training error means\n"
              "  memorization; it is never evidence of learning.")
        return rows

    def single_split_variance(self, degree: int = 12, n_train: int = 25, n_val: int = 60,
                               n_splits: int = 200) -> dict[str, float]:
        """Edge case: judging variance from ONE train/val split is misleading.

        One split yields ONE gap value; the distribution over many splits shows
        how much that number wobbles. A truly overfitting model can look fine
        on a lucky split.
        """
        gaps = []
        for _ in range(n_splits):
            x, y = self.runner.sample_xy(n_train)
            xv, yv = self.runner.sample_xy(n_val)
            tr, va = self.runner.fit_errors(degree, x, y, xv, yv)
            gaps.append(va - tr)
        arr = np.asarray(gaps)
        ref = self.runner.decompose(degree)  # resampled-average gap: the honest expectation
        expected_gap = ref["val_mse"] - ref["train_mse"]
        pct = np.percentile(arr, [5, 25, 50, 75, 95])
        n_deceptive = int(np.sum(arr < 0.05))
        print(f"  gap = val MSE - train MSE for a degree-{degree} model over {n_splits} random splits:")
        print(f"    mean = {arr.mean():.4f}, std = {arr.std(ddof=1):.4f}, "
              "p5/p25/p50/p75/p95 = " + " / ".join(f"{p:.3f}" for p in pct))
        print(f"    resampled-average gap (30 refits): {expected_gap:.4f}; splits with a deceptively\n"
              f"    small gap (< 0.05): {n_deceptive}/{n_splits} ({100.0 * n_deceptive / n_splits:.0f}%)\n"
              "    would look healthy to a reader of that one split")
        return {"mean_gap": float(arr.mean()), "std_gap": float(arr.std(ddof=1)),
                "deceptive_fraction": n_deceptive / n_splits, "expected_gap": float(expected_gap)}

    def small_validation_selection(self, degrees: Iterable[int] = DEGREES, n_train: int = 40,
                                   small_n: int = 10, large_n: int = 200,
                                   n_draws: int = 30) -> dict[str, float]:
        """Edge case: a validation set that is too small selects models noisily."""
        degs = [int(d) for d in degrees]
        ref_rows = self.runner.sweep_complexity(degs)
        ref_best = min(ref_rows, key=lambda r: r["val_mse"])
        ref_val = {int(r["degree"]): r["val_mse"] for r in ref_rows}
        small_picks, large_picks = [], []
        for _ in range(n_draws):
            xtr, ytr = self.runner.sample_xy(n_train)
            xs, ys = self.runner.sample_xy(small_n)
            xl, yl = self.runner.sample_xy(large_n)
            err_s, err_l = {}, {}
            for d in degs:
                coef = self.runner.fit_poly(xtr, ytr, d)
                err_s[d] = self.runner.mse(ys, self.runner.predict(coef, xs))
                err_l[d] = self.runner.mse(yl, self.runner.predict(coef, xl))
            small_picks.append(min(err_s, key=err_s.get))
            large_picks.append(min(err_l, key=err_l.get))
        c_small, c_large = Counter(small_picks), Counter(large_picks)
        print(f"  reference sweep (30 resamples/degree): best degree = {int(ref_best['degree'])} "
              f"with expected val MSE {ref_best['val_mse']:.4g}")
        print(f"  selections over {n_draws} independent draws:")
        print(f"  {'degree':>6} | {'expected val MSE':>16} | {'picks, val n=10':>14} | {'picks, val n=200':>15}")
        for d in degs:
            print(f"{d:>6} | {ref_val[d]:>16.4g} | {c_small.get(d, 0):>14} | {c_large.get(d, 0):>15}")
        within_s = sum(1 for d in small_picks if abs(d - int(ref_best["degree"])) <= 1)
        within_l = sum(1 for d in large_picks if abs(d - int(ref_best["degree"])) <= 1)
        print(f"  small validation set (n=10): {len(c_small)} distinct degrees picked, "
              f"{100.0 * within_s / n_draws:.0f}% of draws within ±1 of the optimum")
        print(f"  large validation set (n=200): {len(c_large)} distinct degrees picked, "
              f"{100.0 * within_l / n_draws:.0f}% of draws within ±1 of the optimum")
        print("  a validation set must be large enough that candidate differences exceed its own noise.")
        return {"distinct_small": float(len(c_small)), "distinct_large": float(len(c_large)),
                "within_small": within_s / n_draws, "within_large": within_l / n_draws}

    def test_set_contamination(self, degrees: Iterable[int] = DEGREES, n_repeats: int = 40,
                               n_train: int = 40, n_val: int = 30, n_test: int = 40,
                               save_figure_flag: bool = True) -> dict[str, float]:
        """Edge case: selecting the model on the test set yields an optimistic report.

        Protocol A (honest): pick the degree with the best VALIDATION error, then
        read the test error once. Protocol B (contaminated): pick the degree with
        the best TEST error and report that same test score. Each chosen model's
        "true" error is measured on a fresh 4000-point set.
        """
        degs = [int(d) for d in degrees]
        rec: dict[str, list[float]] = {k: [] for k in ("reported_honest", "true_honest",
                                                      "reported_bad", "true_bad", "deg_val", "deg_test")}
        for _ in range(n_repeats):
            xtr, ytr = self.runner.sample_xy(n_train)
            xv, yv = self.runner.sample_xy(n_val)
            xte, yte = self.runner.sample_xy(n_test)
            xbig, ybig = self.runner.sample_xy(4000)
            val_err, test_err, true_err = [], [], []
            for d in degs:
                coef = self.runner.fit_poly(xtr, ytr, d)
                val_err.append(self.runner.mse(yv, self.runner.predict(coef, xv)))
                test_err.append(self.runner.mse(yte, self.runner.predict(coef, xte)))
                true_err.append(self.runner.mse(ybig, self.runner.predict(coef, xbig)))
            i_val, i_test = int(np.argmin(val_err)), int(np.argmin(test_err))
            rec["reported_honest"].append(test_err[i_val])
            rec["true_honest"].append(true_err[i_val])
            rec["reported_bad"].append(test_err[i_test])
            rec["true_bad"].append(true_err[i_test])
            rec["deg_val"].append(float(degs[i_val]))
            rec["deg_test"].append(float(degs[i_test]))
        mean = {k: float(np.mean(v)) for k, v in rec.items()}
        sem = {k: float(np.std(v, ddof=1) / np.sqrt(n_repeats)) for k, v in rec.items()}
        result = {"reported_honest": mean["reported_honest"], "true_honest": mean["true_honest"],
                  "reported_contaminated": mean["reported_bad"], "true_contaminated": mean["true_bad"],
                  "optimism": mean["reported_bad"] - mean["true_bad"],
                  "mean_degree_val": mean["deg_val"], "mean_degree_test": mean["deg_test"],
                  "n_repeats": float(n_repeats)}
        print(f"  {n_repeats} independent repetitions, {len(degs)} candidate degrees, "
              f"test set of {n_test} points:")
        print("  protocol A (honest): select on validation, then read the test score once")
        print(f"    reported test MSE = {mean['reported_honest']:.4f}, true error of that model = "
              f"{mean['true_honest']:.4f}")
        print("  protocol B (contaminated): select the best scorer ON the test set, report that score")
        print(f"    reported test MSE = {mean['reported_bad']:.4f}, but the model's true error = "
              f"{mean['true_bad']:.4f}")
        pct_opt = 100.0 * result["optimism"] / mean["true_bad"] if mean["true_bad"] > 0 else 0.0
        print(f"  optimism of protocol B = {result['optimism']:+.4f} MSE ({pct_opt:.0f}% of the true "
              "error): the report looks better than reality.")
        print(f"  mean selected degree: honest {mean['deg_val']:.1f} vs contaminated "
              f"{mean['deg_test']:.1f} — chasing test-set noise drifts toward higher capacity.")
        if save_figure_flag:
            fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
            labels = ["select on val,\nreport test once", "select on val,\ntrue error",
                      "select on test,\nreport test", "select on test,\ntrue error"]
            means = [mean["reported_honest"], mean["true_honest"],
                     mean["reported_bad"], mean["true_bad"]]
            sems = [sem["reported_honest"], sem["true_honest"],
                    sem["reported_bad"], sem["true_bad"]]
            colors = ["#1f77b4", "#7fb3d5", "#d62728", "#e6a0a0"]
            xpos = np.arange(4)
            ax.bar(xpos, means, yerr=sems, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
            ax.set_xticks(xpos, labels, fontsize=9)
            ax.set_ylabel("mean squared error")
            ax.set_title("Test-set contamination: selecting on the test set paints an optimistic picture")
            ax.annotate(f"optimism = {result['optimism']:+.4f} MSE", xy=(3, mean["true_bad"]),
                        xytext=(0.03, 0.9), textcoords="axes fraction", fontsize=10,
                        arrowprops=dict(arrowstyle="->", lw=1.0))
            ax.grid(alpha=0.3, axis="y")
            save_figure(fig, "MATH025_fig6_test_set_contamination.png")
        return result


@dataclass
class Exercise1Solution:
    """Solution: bias-variance decomposition across the whole polynomial sweep."""

    runner: ExperimentRunner = field(default_factory=lambda: ExperimentRunner(seed=SEED))
    degrees: tuple[int, ...] = DEGREES
    ridge_lambda: float = 0.0  # set 0.1 for the bonus see-saw observation

    def run(self) -> list[dict[str, float]]:
        """Print the three components per degree and verify the identity."""
        set_seeds()
        rows = self.runner.sweep_complexity(self.degrees, ridge_lambda=self.ridge_lambda)
        label = "unregularized" if self.ridge_lambda == 0 else f"ridge_lambda = {self.ridge_lambda:g}"
        print(f"  decomposition per degree ({label}, 30 resamples each):")
        print(f"  {'degree':>6} | {'bias^2':>10} | {'variance':>10} | {'noise':>7} | "
              f"{'sum':>10} | {'empirical':>10}")
        for r in rows:
            print(f"  {int(r['degree']):>6} | {fmt(r['bias_sq'])} | {fmt(r['variance'])} | "
                  f"{r['noise']:>7.3f} | {fmt(r['total'])} | {fmt(r['empirical'])}")
        low = [r for r in rows if r["degree"] <= 8]
        worst = max(abs(r["empirical"] - r["total"]) / r["total"] for r in low)
        print(f"  identity check (degrees 1-8): worst |empirical - sum| / sum = {worst:.3f}; the three\n"
              "  components add up to the measured expected test error within Monte-Carlo error.")
        cross = next((r for r in rows if r["variance"] >= r["bias_sq"]), None)
        if cross is not None:
            print(f"  bias^2 and variance cross near degree {int(cross['degree'])} "
                  f"(bias^2 = {cross['bias_sq']:.4g}, variance = {cross['variance']:.4g}) — the see-saw.")
        return rows


@dataclass
class Exercise2Solution:
    """Solution: learning curves for an underfitting and an overfitting model."""

    runner: ExperimentRunner = field(default_factory=lambda: ExperimentRunner(seed=SEED))
    sizes: tuple[int, ...] = LEARNING_SIZES
    degrees: tuple[int, ...] = (2, 12)

    def run(self) -> dict[int, list[dict[str, float]]]:
        """Print train/val tables and a diagnosis for each model."""
        set_seeds()
        noise = self.runner.sigma ** 2
        out: dict[int, list[dict[str, float]]] = {}
        for degree in self.degrees:
            rows = self.runner.learning_curve(degree, self.sizes)
            out[degree] = rows
            print(f"\n  learning curve for degree {degree}:")
            print(f"  {'n':>5} | {'train MSE':>10} | {'val MSE':>10} | {'gap':>8} | diagnosis")
            for r in rows:
                gap = r["val_mse"] - r["train_mse"]
                print(f"  {int(r['size']):>5} | {fmt(r['train_mse'])} | {fmt(r['val_mse'])} | "
                      f"{gap:>8.4f} | {diagnose_split(r['train_mse'], r['val_mse'], noise)}")
            if degree == self.degrees[0]:
                print(f"  -> degree {degree} is BIAS-LIMITED (underfitting): both errors plateau near\n"
                      f"     {rows[-1]['val_mse']:.3f}, far above the noise floor {noise:.3f}; more data\n"
                      "     barely moves either curve — the fix is capacity, not samples.")
            else:
                first_ok = next((int(r["size"]) for r in rows
                                 if r["val_mse"] - r["train_mse"] < noise), None)
                where = f"at n >= {first_ok}" if first_ok is not None else "never in this range"
                print(f"  -> degree {degree} is VARIANCE-LIMITED (overfitting): training error sits near\n"
                      f"     zero while validation error starts high; the gap closes with data ({where}).")
        return out


@dataclass
class Exercise3Solution:
    """Solution: demonstrate test-set contamination and quantify the optimism."""

    def run(self) -> dict[str, float]:
        """Run the contaminated-vs-honest selection protocol and interpret it."""
        set_seeds()
        res = EdgeCaseScenarios().test_set_contamination(save_figure_flag=False)
        print("\n  interpretation:")
        print(f"    honest report (test touched once): {res['reported_honest']:.4f} vs true error "
              f"{res['true_honest']:.4f} — an unbiased estimate.")
        print(f"    contaminated report: {res['reported_contaminated']:.4f} vs true error "
              f"{res['true_contaminated']:.4f} — optimistic by {res['optimism']:.4f} MSE, because\n"
              "    the same data chose the model and graded it; the minimum of a dozen noisy test\n"
              "    scores is biased low. Select on validation, and open the test set exactly once.")
        return res


def eli5_walkthrough() -> None:
    """Tell the bias-variance story in playground words on a 12-point toy dataset."""
    set_seeds()
    toy = ExperimentRunner(seed=SEED, n_train=12)
    x, y = toy.sample_xy(12)
    print("1. The world hides a wavy rule (a sine wave), but we only see it through fog:")
    print("   every measurement is the true wave plus a random nudge. We get 12 foggy points.")
    print("2. Guess A — a straight line. Too stiff to follow a wave: it misses the bump and the")
    print("   dip in the SAME way no matter which points we happen to measure. That is BIAS.")
    print("3. Guess B — a super-wiggly line of degree 11. It threads through every single dot,")
    print("   fog included. Change the dots and the wiggles move somewhere else entirely. That")
    print("   twitchiness is VARIANCE.")
    coef_line, coef_wiggle = toy.fit_poly(x, y, 1), toy.fit_poly(x, y, 11)
    xh, yh = toy.sample_xy(400)
    for name, coef in (("straight line (degree 1)", coef_line), ("wiggly line (degree 11)", coef_wiggle)):
        tr, te = toy.mse(y, toy.predict(coef, x)), toy.mse(yh, toy.predict(coef, xh))
        print(f"   {name}: miss-distance on the 12 dots = {tr:.3f}, on 400 fresh points = {te:.3f}")
    print("4. Even a perfect guess keeps some miss-distance, because the fog itself is random: that\n"
          f"   floor is the NOISE = {toy.sigma:.2f} squared = {toy.sigma ** 2:.3f}. Nobody can guess fog.")
    probe = np.array([0.25, 0.50, 0.75])
    line_preds, wiggle_preds = [], []
    for _ in range(5):
        xs, ys = toy.sample_xy(12)
        line_preds.append(toy.predict(toy.fit_poly(xs, ys, 1), probe))
        wiggle_preds.append(toy.predict(toy.fit_poly(xs, ys, 11), probe))
    print("5. Refit both guesses on five different 12-point samples and watch where they land at")
    print(f"   x = 0.25, 0.50, 0.75: straight lines move by {np.std(line_preds, axis=0).mean():.4f} on")
    print(f"   average, wiggly lines by {np.std(wiggle_preds, axis=0).mean():.4f}. Wiggly = moody = variance.")
    print("6. Moral: a good guess is wavy enough to follow the rope, yet calm enough to ignore the")
    print("   fog. Balancing the two is the bias-variance tradeoff, and the miss-distance that")
    print("   survives on brand-new data is what we call generalization.")


def make_figure_data_and_fits() -> Path:
    """Figure 1: the dataset, the true wave, and fits of three capacities."""
    set_seeds()
    runner = ExperimentRunner(seed=SEED)
    x, y = runner.sample_xy(runner.n_train)
    grid = np.linspace(runner.x_min, runner.x_max, 500)
    series = [(x, y, "o", "0.35", "noisy training sample (n = 25)"),
              (grid, runner.true_function(grid), "k--", "black", "true function f(x) = sin(2*pi*x)")]
    for degree, color in ((1, "#1f77b4"), (4, "#2ca02c"), (12, "#d62728")):
        series.append((grid, runner.predict(runner.fit_poly(x, y, degree), grid), "-",
                       color, f"polynomial fit, degree {degree}"))
    return line_figure(series, xlabel="x (input feature)", ylabel="y (noisy target)",
                       title="One dataset, three capacities: too rigid, about right, memorizing",
                       filename="MATH025_fig1_noisy_sine_and_fits.png", figsize=(9.5, 4.8))


def main() -> None:
    """Driver: run every scenario, the ELI5 walkthrough, and all solutions."""
    set_seeds()
    section("MATH-025 — Bias-Variance Tradeoff and Generalization")
    print(f"figures are written to: {FIGURES_DIR}")
    print("core identity: expected test error = bias^2 + variance + irreducible noise")
    section("Part 0 — ELI5 walkthrough (darts, fog, and wobbly lines)")
    eli5_walkthrough()
    section("Part 1 — The dataset and three fits (figure 1)")
    make_figure_data_and_fits()
    print("degree 1 is too rigid (bias), degree 4 about right, degree 12 memorizes (variance).")
    section("Part 2 — Complexity sweep: the U-shaped validation curve (figure 2)")
    ComplexitySweepScenario().run()
    section("Part 3 — Bias-variance decomposition per degree (figure 3)")
    DecompositionScenario().run()
    section("Part 4 — Learning curves: underfit vs overfit (figure 4)")
    LearningCurveScenario().run()
    section("Part 5 — Regularization: buying bias with variance (figure 5)")
    RegularizationScenario().run()
    section("Part 6 — Edge cases and failure modes")
    print("edge case 0 — input validation (wrong types / bad values raise informative errors)")
    EdgeCaseScenarios().input_validation_demo()
    section("Edge case 1 — zero training error is a red flag (memorization)")
    EdgeCaseScenarios().zero_training_error()
    section("Edge case 2 — evaluating variance from a single split is misleading")
    EdgeCaseScenarios().single_split_variance()
    section("Edge case 3 — a validation set that is too small selects noisily")
    EdgeCaseScenarios().small_validation_selection()
    section("Edge case 4 — using the test set for model selection (optimistic bias, figure 6)")
    EdgeCaseScenarios().test_set_contamination()
    section("Part 7 — Exercise solutions")
    section("Exercise 1 — bias-variance decomposition on the polynomial sweep")
    Exercise1Solution().run()
    section("Exercise 2 — learning curves for under/overfitting models")
    Exercise2Solution().run()
    section("Exercise 3 — test-set contamination: select on test vs on validation")
    Exercise3Solution().run()
    section("Summary — three rules to remember")
    print("1. Training error always rewards more capacity; only validation/test error measures")
    print("   generalization (performance on data the model never saw).")
    print("2. Expected test error = bias^2 + variance + noise; capacity moves you along the")
    print("   bias-variance see-saw, while regularization and more data push variance down.")
    print("3. Touch the test set exactly once, after every selection decision is final.")
    print(f"\nfigures written ({len(SAVED_FIGURES)}):")
    for p in SAVED_FIGURES:
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
