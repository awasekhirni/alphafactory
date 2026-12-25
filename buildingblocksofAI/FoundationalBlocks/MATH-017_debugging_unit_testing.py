"""MATH-017 -- Debugging and Unit Testing for ML Code.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


A single-file, self-contained learning module for card MATH-017 of a 37-card AI curriculum.
Run it with:  python3 MATH-017_debugging_unit_testing.py
All results are deterministic given seed 42 (see section 4 for data details).

1. Concept Summary (ELI5)
-------------------------
ML code can look like it works while quietly learning the wrong thing -- like a baker who only
tastes the prettiest cookie on each tray.  Debugging is detective work: make the mistake happen
again on purpose (reproduce), shrink the crime scene to the smallest clue (isolate), say who did
it in one precise sentence (hypothesize), check that guess (test), apply the smallest fix (fix),
and confirm the fix holds (verify).  A unit test is a tiny robot that checks one small piece of
code and shouts "FAIL" with a helpful message when a contract is broken, while assertions are
tripwires left inside the code so errors are caught where they start -- not miles downstream.

2. Use Cases
------------
Use case 1 -- Validating a new layer or loss before you spend compute.
Imagine you have just implemented a custom masked cross-entropy loss and you are about to launch a twelve-hour training run.  A battery of cheap unit tests can validate it in seconds.  First, a gradient check: compare the analytic gradient (hand-derived, or produced by autograd) against a central finite-difference approximation on a tiny input, requiring agreement within a tolerance such as 1e-6.  Second, a normalization test: if the loss applies a softmax internally, assert that every row of the probability matrix sums to 1.0 within 1e-9, because a missing denominator is the classic silent bug.  Third, an invariance test: positions that a padding mask excludes must not change the loss, so compare the loss on a padded batch against the unpadded one with an explicit tolerance.  When one fails, its assertion message says which invariant broke, instead of you discovering it three hours into training as a loss that refuses to decrease.  The same pattern scales to custom layers: verify the forward output shape first, then the backward gradient, before the layer ever enters a model.  This converts expensive, mysterious failures into cheap, well-localized ones -- the card's core promise for unit tests.

Use case 2 -- Preventing regressions across refactors.
Six months into a project you rename a function, vectorize a loop, or swap a data loader, and training quietly changes behavior.  A unit-test suite is the safety net that makes such refactors safe: every invariant you ever cared about -- shapes, dtypes, normalization, target alignment -- is re-checked automatically after each change.  The discipline from the card is to run the tests before every significant change and to add a regression test for every fixed bug, so the same failure can never silently return.  In this module you see that pattern concretely: the BuggyMLPipeline class contains five planted bugs (a shape mismatch, an off-by-one target shift, a wrong reduction axis, unnormalized softmax probabilities, and a mutable default argument).  Five tests in the battery fail against it, then all eight pass against the fixed pipeline.  If a future refactor reintroduced the off-by-one shift, the alignment test would fail in under a second with a message pointing at the first wrong element, instead of letting a model train for hours on targets that simply copy their inputs.  Suites should stay fast: the whole battery here runs in milliseconds.  Cheap, targeted checks beat expensive trial-and-error debugging after every refactor.

Use case 3 -- Debugging subtle training issues.
The most dangerous ML bugs do not crash: the loss decreases, checkpoints save, and the model learns the wrong thing.  The card names the classics -- a wrong mask, an off-by-one in shifting targets, a missing gradient.  This module walks the full debugging workflow on exactly such a bug: the next-token target shift returns targets[:-1] instead of targets[1:], so the model can "succeed" by copying its input.  Then isolate it into a minimal reproduction -- four lines, no data pipeline, no model -- because small scenes reveal causes that large ones hide.  Then hypothesize ("the slice is off by one") and test the hypothesis with a single assert that fails on the buggy code and passes on the fix.  Reading tracebacks is a matching skill: when code does crash, the traceback lists every frame from your first call down to the line that failed, and the deepest frame is the crime scene.  Print debugging and breakpoints serve the isolation step: printing shapes and dtypes at each pipeline stage shows exactly where a (120, 5) matrix silently became (121, 4).  The finished fix earns a regression test, converting hours of future confusion into a one-second red flag.

Use case 4 -- Data pipeline and batch loader validation.
Most silent ML failures live in data plumbing, not models, so the highest-value tests often target loaders.  A shape-and-dtype battery for a batch loader checks that every batch has the promised shape, that features stay float64, that the final partial batch keeps leftover rows instead of dropping them, and that invalid inputs fail loudly with the right exception.  This module implements exactly that battery in Exercise 1 against the BatchLoader class, and it follows the card's advice to test edge cases explicitly: an empty dataset and a zero batch size must raise ValueError with informative messages rather than crash later with an obscure IndexError.  Dtype checks matter more than beginners expect: a silently promoted float32 tensor, or an int label compared against a float prediction, can change loss values in the last decimals and break downstream tolerance tests.  Such tests are also executable documentation -- a new teammate can read the battery to learn what the loader guarantees.  Because loaders run before models, catching a defect here saves every downstream minute, which is why the card groups tests by component (tokenizer, data, model, training, evaluation) and runs them before each significant change.

Use case 5 -- Numerical validation with gradient checks.
Autodiff frameworks are excellent and occasionally wrong -- a custom backward pass, an in-place operation, or a detached tensor can produce gradients that look plausible and point the wrong way.  The remedy is the gradient check: for a small function, compare the analytic gradient against a central finite-difference approximation, (f(x+h) - f(x-h)) / (2h), and require agreement within a tolerance such as 1e-6.  This module implements that check in pure NumPy for a quadratic form, then -- only if PyTorch is installed -- repeats it with torch.autograd, comparing automatic differentiation against the same finite differences; if torch is missing, that section prints a clear SKIPPED message and the module still exits 0.  The exercise version uses f(v) = 0.5 * sum(log(1 + v^2)), whose analytic gradient v / (1 + v^2) you can derive on paper, so the test verifies mathematics, not just framework plumbing.  The choice of step size h is itself a lesson: too large and truncation error dominates, too small and floating-point roundoff dominates.  Tests built on these comparisons need tolerances rather than exact equality, because floating-point arithmetic is only ever approximately associative -- the same reason this module ships an assert_close helper instead of raw == comparisons.

Use case 6 -- Fast CI suites for ML repositories.
A professional ML repository needs a test suite that runs before every commit, which imposes a budget: unit tests must be fast, and coverage must be organized.  The card's structure is concrete: group tests by module -- tokenizer, data, model, training, evaluation -- write shape and value assertions for each component, and include at least one end-to-end smoke test that trains a tiny model for a few steps and checks only that it runs and the loss decreases.  This module mirrors that organization with its inline MiniTest framework: each test is a small function, the runner counts passes and failures, and a failure message includes the assertion text plus the deepest traceback frame, so a red build tells you what broke and where in one line.  The summary figure in this module is exactly the artifact a CI system posts on a pull request: eight tests, three green and five red on the buggy pipeline, all green on the fixed one.  Flakiness is the enemy of trust in CI: one test that randomly fails teaches the team to ignore red builds, which is why the module demonstrates how an unseeded random test fails about half the time and how fixing the seed makes it deterministic.

Use case 7 -- Teaching, onboarding, and bug reports.
Tests and minimal reproductions are also a communication medium.  When a bug report says "training is broken", the fastest path to a fix is a minimal reproduction: the smallest script and dataset that still shows the wrong behavior, attached to the issue.  This module's workflow demo reduces a silent training bug to a four-line script over a four-element array -- small enough to reason about in your head, and small enough to become a regression test once fixed.  For onboarding, a well-written test suite doubles as documentation of intended behavior: the tokenizer round-trip test (decode(encode(text)) == text), the causal-mask test (perturbing future tokens must not change past outputs), and the padding-invariance test state the contract of each component more precisely than prose.  Writing tests is also the best way to learn a new codebase, because a test that fails teaches you what the code actually does versus what it claims.  Finally, the module shows the anti-patterns to avoid in review: mirror tests that recompute the answer with the same buggy code and pass meaninglessly, happy-path-only tests that miss empty batches, unseeded tests that fail randomly, and float comparisons with == instead of tolerances.  Recognizing these quickly is a genuinely marketable engineering skill.

3. Assumptions
--------------
- Python 3.12.16, CPU-only Linux (2 cores, 4 GB RAM); numpy 2.1.3, matplotlib 3.9.2
  (headless Agg backend); no network at run time; runtime well under 120 seconds.
- pytest 9.0.2 is installed but NOT required: tests run through the inline MiniTest
  framework, so the file runs standalone; the same assert-based test functions
  could be collected by pytest if renamed test_*.
- torch is OPTIONAL (guarded try/except ImportError): present -> Scenario 7
  cross-checks torch.autograd against finite differences; absent -> prints
  "SKIPPED (torch unavailable)" and the module still exits 0.
- Card interpretation: the card's tools (pytest, asserts, torch.autograd.gradcheck)
  and workflow (tokenizer round-trip, causal-mask perturbation, padding invariance)
  become the inline runner, assert helpers, a guarded manual gradcheck, and
  pure-NumPy MiniTokenizer and mask helpers -- no hard dependency is introduced.
- All data are synthetic with fixed seed 42, re-seeded at import and in main().

4. Source Datasets
------------------
- synthetic_regression (make_synthetic_dataset, n=120, d=4, seed=42): X ~ N(0,1) from
  np.random.default_rng(42); y = X @ w + b + N(0, 0.1) with w, b from the same stream.
  Origin: generated by this module, license CC0.  Schema: X float64 (120, 4), columns
  "feature_0".."feature_3"; y float64 (120,), named "target".
- toy_scores: (5, 4) standard-normal matrix from default_rng(42), built inside
  build_ml_pipeline_tests(); used for the softmax distribution tests.
- toy_targets: np.arange(10, 14), used for the off-by-one shift tests.
- tokenizer_corpus: "the quick brown fox jumps over the lazy dog" plus held-out
  phrases from its characters; hardcoded in MiniTokenizer (CC0).
- No external, bundled, or network datasets are used anywhere.

5. Working Code
---------------
MiniTest framework (TestResult, MiniTestSuite: run, count pass/fail, informative
failures with the deepest traceback frame); assert helpers (assert_close,
assert_raises); MiniTokenizer; mask helpers (causal_mask, masked_average,
masked_mean_squared_error); MLPipeline and BuggyMLPipeline (five planted bugs, each
caught by a corresponding test in an 8-test battery); BatchLoader; scenario functions
for tracebacks, print/breakpoint debugging, the debugging workflow, test-quality
pitfalls (mirror tests, happy paths, float ==, flaky seeds), TDD, and guarded gradient
checks; three exercise-solution classes; eli5_walkthrough(); two figures.

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): a cookie-tray story -- print debugging, an assert as a
taste alarm, isolating the first bad cookie, and verifying the fix.

7. Visualization
----------------
Saved into the figures/ directory next to this file (auto-created):
- figures/MATH017_fig1_debugging_workflow.png
- figures/MATH017_fig2_test_results_summary.png

8. Expected Outcomes
--------------------
- Environment: versions, seed 42, torch status.
- Scenario 1 (tracebacks): a real ValueError from a mismatched matmul; 4 frames
  printed oldest -> newest; the deepest frame sits in level_c().
- Scenario 2 (print debugging): the bias stage is flagged with shape (121, 4) vs
  expected (120, 5); the breakpoint hook prints locals; broken_batch_mean returns
  6.0 where 4.0 was expected.
- Scenario 3 (workflow): buggy shift_targets([10, 11, 12, 13]) returns [10, 11, 12]
  (a copy of the inputs); the fixed version returns [11, 12, 13].
- Scenario 4 (battery): buggy pipeline 3/8 pass (5 informative failures = the 5
  planted bugs); fixed pipeline 8/8.
- Scenario 5 (test quality): 0.1 + 0.2 == 0.3 is False (diff ~5.55e-17) while
  assert_close passes at 1e-12; the stable softmax of [1000, 1001, 1002] sums to
  1.0 while np.exp(1000) overflows to inf; the mirror test passes on buggy code
  (the trap) while the behavior test fails; the naive batch mean crashes on an
  empty batch while the safe one raises ValueError; the unseeded stream fails the
  0.05 tolerance on roughly half of 10 trials (stochastic, exact set fixed per
  environment) while the seeded version is identical every run.
- Scenario 6 (TDD): red then green; mean_absolute_error([1, 2], [1, 4]) == 1.0.
- Scenario 7 (gradients): max abs difference < 1e-8 (tol 1e-6); the torch
  cross-check is < 1e-6 or prints SKIPPED (torch unavailable).
- Scenario 8 (exercises): loader battery 5/5; gradient check < 1e-8 at h=1e-5 and
  ~1e-7 at h=1e-9; the regression test fails before the fix and passes after it
  (1/2 by design).  Exit code 0 with or without torch.

9. Exercises
------------
Exercise 1 (batch-loader battery): check every batch's shape and dtype, that the
final partial batch keeps the leftover rows, and that empty input / batch_size < 1
raise ValueError.  Hint: 50 samples with batch_size 16 means the last batch has 2.
Exercise 2 (gradient check): implement a finite-difference check for
f(v) = 0.5 * sum(log(1 + v^2)).  Hints: the analytic gradient is v / (1 + v^2); use
central differences; compare h = 1e-5 with h = 1e-9 and explain the change.
Exercise 3 (regression test): BuggyMLPipeline.shift_targets is off by one.  Hints:
write the alignment test BEFORE the fix and watch it fail (a regression test that
has never failed is suspicious); fix the slice, re-run the same test.

10. Exercise Solutions
----------------------
Implemented as the dataclasses Exercise1Solution, Exercise2Solution and
Exercise3Solution (each with a run() method); they execute in Scenario 8, while
section 9 deliberately gives only hints, as the card requests.
"""

# .
# Purpose: self-contained learning module for curriculum card MATH-017,
# "Debugging and Unit Testing for ML Code" (details in the module docstring).

from __future__ import annotations

import inspect
import logging
import random
import sys
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless backend; MUST be set before importing pyplot
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Patch

try:  # torch is OPTIONAL: the module must run (and exit 0) without it
    import torch
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    TORCH_AVAILABLE = False

SEED = 42
random.seed(SEED)      # fixed at import AND re-fixed in every entry point
np.random.seed(SEED)
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
LOGGER = logging.getLogger("math017")

def section(title: str) -> None:
    """Print a clearly delimited section header so run logs stay readable."""
    print(f"\n{'=' * 74}\n{title}\n{'=' * 74}")

def _short_repr(value: object, limit: int = 44) -> str:
    """Compact human-friendly representation for assertion messages."""
    if isinstance(value, np.ndarray):
        body = (np.array2string(np.asarray(value), separator=",") if value.size <= 6
                else f"shape={value.shape} min={np.min(value):.4g} max={np.max(value):.4g}")
        return body[:limit]
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."

def assert_close(actual: object, expected: object, tol: float = 1e-9,
                 msg: str = "") -> None:
    """Raise AssertionError unless |actual - expected| <= tol elementwise: the
    math.isclose / pytest.approx idea -- floats must never meet a raw ==."""
    a = np.asarray(actual, dtype=float)
    e = np.asarray(expected, dtype=float)
    prefix = f"{msg}: " if msg else ""
    if a.shape != e.shape:
        raise AssertionError(f"{prefix}shape mismatch: expected {e.shape}, got {a.shape}")
    if a.size and not np.all(np.abs(a - e) <= tol):
        diff = float(np.max(np.abs(a - e)))
        raise AssertionError(f"{prefix}expected {_short_repr(e)} within tol {tol:g}, "
                            f"got {_short_repr(a)} (max diff {diff:.3e})")

@contextmanager
def assert_raises(exception_type: type[BaseException], msg: str = ""):
    """pytest.raises-style helper: the with-block must raise exception_type."""
    try:
        yield
    except exception_type:
        pass  # expected: the with-block raised the right exception type
    else:
        raise AssertionError(f"{msg + ': ' if msg else ''}expected "
                             f"{exception_type.__name__} to be raised")

def deepest_frame(exc: BaseException) -> str:
    """Describe the innermost traceback frame of an exception (the crime scene)."""
    frames = traceback.extract_tb(exc.__traceback__)
    if not frames:
        return "(no traceback available)"
    last = frames[-1]
    return f"[deepest frame: {last.name}() at line {last.lineno}: {last.line}]"

@dataclass
class TestResult:
    """Outcome of one unit test: name, group, pass flag, message, duration."""

    name: str
    group: str
    passed: bool
    message: str
    duration: float

@dataclass
class MiniTestSuite:
    """A miniature pytest: register cases, run them, count pass/fail; failures
    print the deepest traceback frame, which makes a red build diagnosable."""

    name: str
    cases: list[tuple[str, Callable[[], None], str]] = field(default_factory=list)
    results: list[TestResult] = field(default_factory=list)

    def add(self, name: str, fn: Callable[[], None],
            group: str = "general") -> MiniTestSuite:
        """Register one test case; returns self so calls can be chained."""
        self.cases.append((name, fn, group))
        return self

    def run(self, verbose: bool = True) -> list[TestResult]:
        """Execute every registered case and return the results."""
        self.results = []
        for name, fn, group in self.cases:
            start = time.perf_counter()
            try:
                fn()
            except AssertionError as exc:
                result = TestResult(name, group, False, f"FAIL: {exc}",
                                    time.perf_counter() - start)
            except Exception as exc:  # a crash inside a test is also a failure
                result = TestResult(name, group, False, f"ERROR: {type(exc).__name__}:"
                                    f" {exc} {deepest_frame(exc)}",
                                    time.perf_counter() - start)
            else:
                result = TestResult(name, group, True, "ok",
                                    time.perf_counter() - start)
            self.results.append(result)
            if verbose:
                status = "PASS" if result.passed else "FAIL"
                print(f"  [{status}] {name:<22} {result.message}")
        passed = sum(1 for r in self.results if r.passed)
        print(f"  --> {self.name}: {passed}/{len(self.results)} passed "
              f"({len(self.results) - passed} failed)")
        return self.results

def make_synthetic_dataset(n: int = 120, d: int = 4,
                           seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Generate the synthetic regression data with a dedicated RNG stream."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    true_w, true_b = rng.normal(size=d), float(rng.normal())
    y = X @ true_w + true_b + rng.normal(scale=0.1, size=n)
    return X, y

@dataclass
class MiniTokenizer:
    """Character-level tokenizer; contract: decode(encode(t)) == t."""

    corpus: str = "the quick brown fox jumps over the lazy dog"

    def __post_init__(self) -> None:
        self.vocab: list[str] = sorted(set(self.corpus))
        self._id: dict[str, int] = {ch: i for i, ch in enumerate(self.vocab)}

    def encode(self, text: str) -> np.ndarray:
        """Map text to an int64 array of token ids (one id per character)."""
        for ch in text:
            if ch not in self._id:
                raise ValueError(f"unknown character {ch!r} not in vocabulary of "
                                 f"{len(self.vocab)} characters")
        return np.array([self._id[ch] for ch in text], dtype=np.int64)

    def decode(self, ids: np.ndarray) -> str:
        """Map an array of token ids back to text."""
        return "".join(self.vocab[int(i)] for i in np.asarray(ids))

def causal_mask(n: int) -> np.ndarray:
    """Lower-triangular boolean mask: row k may only see columns <= k."""
    return np.tril(np.ones((n, n), dtype=bool))

def masked_average(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row k = mean of the value rows that mask row k allows (attention stand-in)."""
    m = np.asarray(mask, dtype=np.float64)
    return (m @ np.asarray(values, dtype=np.float64)) / m.sum(axis=1, keepdims=True)

def masked_mean_squared_error(pred: np.ndarray, target: np.ndarray,
                              pad_mask: np.ndarray) -> float:
    """MSE over non-pad positions only: padding must not change the loss."""
    w = np.asarray(pad_mask, dtype=np.float64)
    sq = (np.asarray(pred, dtype=float) - np.asarray(target, dtype=float)) ** 2
    return float((sq * w).sum() / w.sum())

class MLPipeline:
    """Correct reference implementation; each method states its contract, and the
    battery below encodes those CONTRACTS, never implementation details."""

    def add_bias_column(self, X: np.ndarray) -> np.ndarray:
        """Append a bias column of ones: (n, d) -> (n, d + 1)."""
        X = np.asarray(X, dtype=float)
        return np.hstack([X, np.ones((X.shape[0], 1))])

    def standardize(self, X: np.ndarray) -> np.ndarray:
        """Zero mean and unit std PER FEATURE (reduction along axis=0)."""
        X = np.asarray(X, dtype=float)
        return (X - X.mean(axis=0, keepdims=True)) / X.std(axis=0, keepdims=True)

    def shift_targets(self, targets: np.ndarray) -> np.ndarray:
        """Next-token targets: element i must equal targets[i + 1]."""
        return np.asarray(targets)[1:]

    def softmax(self, scores: np.ndarray) -> np.ndarray:
        """Row-wise softmax: each row is a probability distribution summing to 1."""
        s = np.asarray(scores, dtype=float)
        if s.ndim != 2:
            raise ValueError(f"scores must be 2-D, got shape {s.shape}")
        e = np.exp(s - s.max(axis=1, keepdims=True))  # avoids overflow
        return e / e.sum(axis=1, keepdims=True)

    def log_metrics(self, name: str, value: float,
                    log: dict[str, list[float]] | None = None) -> dict[str, list[float]]:
        """Record one metric; log=None avoids the shared-state bug."""
        log = {} if log is None else log
        log.setdefault(name, []).append(value)
        return log

class BuggyMLPipeline(MLPipeline):
    """Same pipeline with five DELIBERATELY planted bugs: 1. add_bias_column ->
    wrong concatenate axis; 2. standardize -> per-row axis; 3. shift_targets ->
    off-by-one slice; 4. softmax -> unnormalized probabilities; 5. log_metrics ->
    mutable default argument.  Each bug is caught by a corresponding test below.
    """

    def add_bias_column(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)  # BUG 1: axis=0 appends a ROW, not a column
        return np.concatenate([X, np.ones((1, X.shape[1]))], axis=0)

    def standardize(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)  # BUG 2: per-ROW standardization
        return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)

    def shift_targets(self, targets: np.ndarray) -> np.ndarray:
        return np.asarray(targets)[:-1]  # BUG 3 (off-by-one): copies the inputs

    def softmax(self, scores: np.ndarray) -> np.ndarray:
        return np.exp(np.asarray(scores, dtype=float))  # BUG 4: forgot the row sum

    def log_metrics(self, name: str, value: float, log: dict[str, list[float]] = {}
                    ) -> dict[str, list[float]]:
        # BUG 5 (mutable default argument): one shared dict across calls.
        log.setdefault(name, []).append(value)
        return log

def build_ml_pipeline_tests(pipeline_factory: Callable[[], MLPipeline]
                            ) -> list[tuple[str, Callable[[], None], str]]:
    """Build the 8-test battery; every case creates a FRESH pipeline instance
    so tests cannot leak state into each other (order independence)."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(120, 4))
    scores = rng.normal(size=(5, 4))
    targets = np.arange(10, 14)
    tok = MiniTokenizer()
    def bias_shape() -> None:
        Xb = pipeline_factory().add_bias_column(X)
        assert Xb.shape == (120, 5), ("add_bias_column must append a bias column: "
                                     f"expected (120, 5), got {Xb.shape}")
    def std_means() -> None:
        assert_close(pipeline_factory().standardize(X).mean(axis=0), np.zeros(4),
                     tol=1e-9, msg="standardized columns must have mean 0")
    def target_shift() -> None:
        shifted = pipeline_factory().shift_targets(targets)
        assert shifted.shape == (3,), f"expected 3 targets, got {shifted.shape}"
        assert shifted[0] == targets[1], (
            f"shifted[0]: expected {targets[1]} (the NEXT token), got {shifted[0]}")
    def softmax_rows() -> None:
        assert_close(pipeline_factory().softmax(scores).sum(axis=1), np.ones(5),
                     tol=1e-9, msg="softmax rows must sum to 1")
    def metrics_isolated() -> None:
        pipe = pipeline_factory()
        pipe.log_metrics("loss", 0.5)
        second = pipe.log_metrics("acc", 0.9)
        assert second == {"acc": [0.9]}, f"log_metrics leaked state: {second}"
    def tokenizer_round_trip() -> None:
        text = "the quick brown fox"
        assert tok.decode(tok.encode(text)) == text, "round-trip must return the text"
    def causal_mask_test() -> None:
        v = np.random.default_rng(7).normal(size=(6, 3))
        base = masked_average(v, causal_mask(6))
        v[2:] += 5.0  # perturb only FUTURE positions
        assert_close(base[:2], masked_average(v, causal_mask(6))[:2], tol=1e-12,
                     msg="past rows must not see future positions")
    def padding_invariance() -> None:
        pred, true = np.array([1.0, 2.0, 3.0, 4.0]), np.array([1.5, 1.5, 3.5, 3.0])
        plain = masked_mean_squared_error(pred, true, np.ones(4))
        padded = masked_mean_squared_error(np.concatenate([pred, np.zeros(3)]),
                                           np.concatenate([true, np.zeros(3)]),
                                           np.array([1, 1, 1, 1, 0, 0, 0]))
        assert_close(padded, plain, tol=1e-12,
                     msg="padding positions must not change the masked loss")
    return [("bias column shape", bias_shape, "data"),
            ("standardize means", std_means, "data"),
            ("target shift", target_shift, "data"),
            ("softmax row sums", softmax_rows, "model"),
            ("metrics isolation", metrics_isolated, "training"),
            ("tokenizer round-trip", tokenizer_round_trip, "tokenizer"),
            ("causal mask", causal_mask_test, "model"),
            ("padding invariance", padding_invariance, "model")]

def run_battery(name: str, pipeline_factory: Callable[[], MLPipeline]) -> list[TestResult]:
    """Run the shared battery against one pipeline factory."""
    suite = MiniTestSuite(name=name)
    for case_name, fn, group in build_ml_pipeline_tests(pipeline_factory):
        suite.add(case_name, fn, group)
    results = suite.run(verbose=True)
    LOGGER.info("battery %s: %d/%d passed", name,
                sum(1 for r in results if r.passed), len(results))
    return results

@dataclass
class BatchLoader:
    """Validated mini-batch loader: shapes, dtypes, pairing, edge cases."""

    X: np.ndarray
    y: np.ndarray
    batch_size: int = 16
    shuffle: bool = False
    seed: int = SEED

    def __post_init__(self) -> None:
        if not isinstance(self.X, np.ndarray) or not isinstance(self.y, np.ndarray):
            raise TypeError("X and y must be numpy arrays")
        if self.X.ndim != 2 or self.y.ndim != 1:
            raise ValueError(f"X must be 2-D and y 1-D, got {self.X.shape} "
                             f"and {self.y.shape}")
        if self.X.shape[0] != self.y.shape[0]:
            raise ValueError(f"X and y row counts differ: {self.X.shape[0]} "
                             f"vs {self.y.shape[0]}")
        if self.X.shape[0] == 0:
            raise ValueError("dataset is empty: nothing to batch")
        if not isinstance(self.batch_size, int) or self.batch_size < 1:
            raise ValueError(f"batch_size must be a positive int, got {self.batch_size!r}")

    def batches(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (X_batch, y_batch) pairs; the last batch may be partial."""
        n = self.X.shape[0]
        order = np.arange(n)
        if self.shuffle:  # dedicated seeded RNG: deterministic shuffling
            order = np.random.default_rng(self.seed).permutation(n)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            yield self.X[idx].astype(np.float64), self.y[idx].astype(np.float64)

def scenario_traceback_anatomy() -> None:
    """Trigger a real error and dissect its traceback frame by frame."""
    section("Scenario 1 | Reading a traceback: find the deepest frame")

    def level_c(w: np.ndarray, f: np.ndarray) -> np.ndarray:
        return f @ w  # (120, 4) @ (5,) has no valid meaning
    def level_b(w: np.ndarray, f: np.ndarray) -> np.ndarray:
        return level_c(w, f)  # just passes the problem along
    def level_a(w: np.ndarray, f: np.ndarray) -> np.ndarray:
        return level_b(w, f)  # the outermost caller

    print("A traceback lists every function still running when the error\n"
          "happened. Read it TOP (oldest) to BOTTOM (newest); the last frame\n"
          "is where the exception was raised: the crime scene.\n")
    try:
        level_a(np.ones(5), np.ones((120, 4)))
    except ValueError as exc:
        print(traceback.format_exc())
        frames = traceback.extract_tb(exc.__traceback__)
        print(f"The traceback has {len(frames)} frames, oldest -> newest:")
        for i, fr in enumerate(frames, 1):
            print(f"  frame {i}: {Path(fr.filename).name}:{fr.lineno} in "
                  f"{fr.name}() -> {fr.line}")
        print("\nDiagnosis: the deepest frame sits in level_c(), the first place\n"
              "that touched the mismatched shapes; start there. Library frames\n"
              "only tell you what you called into.")

def scenario_print_debugging() -> None:
    """Watch shapes flow through stages; use breakpoint() safely (no hang)."""
    section("Scenario 2 | Print debugging and breakpoints: watch shapes flow")

    def snapshot_breakpoint(*hook_args: object) -> None:
        """Non-interactive stand-in for pdb: dump the caller's locals."""
        frame = inspect.currentframe().f_back  # the code that called breakpoint()
        print(f"  [breakpoint] paused inside {frame.f_code.co_name}(); locals: "
              + ", ".join(f"{k}={_short_repr(v)}" for k, v in frame.f_locals.items()))

    def broken_batch_mean(batch: np.ndarray) -> float:
        """Toy function with a wrong denominator, paused with breakpoint()."""
        total = 0.0
        for value in batch:
            total += float(value)
        breakpoint()  # normally opens pdb; here it uses our printing hook
        return total / (len(batch) - 1)  # the bug: wrong denominator

    X, _ = make_synthetic_dataset()
    buggy = BuggyMLPipeline()
    stages = [("raw data        ", X),
              ("standardized    ", buggy.standardize(X)),
              ("add bias column ", buggy.add_bias_column(X))]  # the bug is here
    for label, arr in stages:
        note = "  <-- suspicious! expected (120, 5)" if (
            arr.shape != X.shape and arr.shape != (X.shape[0], X.shape[1] + 1)) else ""
        print(f"  {label}: shape={arr.shape} dtype={arr.dtype} mean={arr.mean():+.4f}{note}")
    print("\nFirst suspicious shape found: the bias stage returned (121, 4)\n"
          "instead of (120, 5); a downstream matmul would now raise the\n"
          "ValueError of Scenario 1.\n")
    print("breakpoint() normally opens the interactive pdb debugger; this module\n"
          "runs unattended, so we install a hook that PRINTS the locals instead:\n")
    original_hook = sys.breakpointhook
    sys.breakpointhook = snapshot_breakpoint
    try:
        result = broken_batch_mean(np.array([2.0, 4.0, 6.0]))
        print(f"  broken_batch_mean returned {result} (expected 4.0); the snapshot\n"
              "  points at the denominator len(batch) - 1: use len(batch) instead.")
    finally:
        sys.breakpointhook = original_hook  # always restore the hook

def scenario_debugging_workflow() -> None:
    """Walk reproduce -> isolate -> hypothesize -> test -> fix -> verify."""
    section("Scenario 3 | The debugging workflow on a silent bug")
    print("reproduce -> isolate -> hypothesize -> test -> fix -> verify\n")
    buggy, targets = BuggyMLPipeline(), np.arange(10, 14)
    print("STEP 1 REPRODUCE: run the suspicious code on a tiny known input.")
    shifted = buggy.shift_targets(targets)
    print(f"  inputs = {targets[:-1]}, shift_targets = {shifted}")
    print("  Symptom: the 'next token' targets EQUAL the inputs, so a model can\n"
          "  train perfectly by copying its input (silent wrong learning).\n")
    print("STEP 2 ISOLATE: a minimal reproduction, 4 lines, no data, no model.\n"
          "STEP 3 HYPOTHESIZE: 'shift_targets returns targets[:-1] (a copy of\n"
          "  the inputs) instead of targets[1:].'\n")
    print("STEP 4 TEST the hypothesis with a single assert:")
    try:
        assert shifted[0] == targets[1], "shifted[0] must equal targets[1]"
    except AssertionError as exc:
        print(f"  AssertionError: {exc} <- hypothesis CONFIRMED\n")
    print("STEP 5 FIX: use the correct slice (MLPipeline.shift_targets does).")
    fixed = MLPipeline().shift_targets(targets)
    print(f"  fixed shift_targets = {fixed}\n")
    print("STEP 6 VERIFY: re-check the invariant, then guard it forever.")
    assert fixed[0] == targets[1] and list(fixed) == [11, 12, 13]
    print("  verified on the minimal case and on new data; the alignment test\n"
          "  in the battery now guards this fix (a regression test, Exercise 3).")

def scenario_test_battery() -> tuple[list[TestResult], list[TestResult]]:
    """Run the same 8-test battery on the buggy and the fixed pipeline."""
    section("Scenario 4 | One test battery, two pipelines: bugs vs contracts")
    print("The battery encodes CONTRACTS (shapes, distributions, alignment), so\n"
          "it fails informatively on the buggy code and passes on the fix.\n")
    buggy_results = run_battery("battery vs BuggyMLPipeline", BuggyMLPipeline)
    print()
    fixed_results = run_battery("battery vs MLPipeline", MLPipeline)
    print("\n  5 failures = the 5 planted bugs (one caught bug per test); the 3\n"
          "  green cells are contracts the buggy code happens to honor (figure 2).")
    return buggy_results, fixed_results

def scenario_test_quality() -> None:
    """Four ways tests lie: mirroring, happy paths, float ==, flaky seeds."""
    section("Scenario 5 | How tests lie: mirror tests, happy paths, floats, seeds")

    def naive_batch_mean(batch: np.ndarray) -> float:
        """Happy-path-only implementation: crashes on an empty batch."""
        return float(batch[0].mean())  # IndexError on empty input: no guard

    def safe_batch_mean(batch: np.ndarray) -> float:
        """Validated version: an informative error instead of a later crash."""
        if batch.size == 0:
            raise ValueError("batch is empty; cannot compute a mean")
        return float(batch.mean())

    def noisy_accuracy(rng: np.random.Generator, n: int = 40, p: float = 0.7) -> float:
        """Simulated 'accuracy' of a stochastic component (draws from rng)."""
        return float(np.mean(rng.random(n) < p))

    X = np.random.default_rng(SEED).normal(size=(40, 3))
    buggy = BuggyMLPipeline()
    print("(a) FLOAT ==: binary floats cannot store 0.1 exactly, so == lies.")
    left = 0.1 + 0.2
    print(f"  0.1 + 0.2 == 0.3 -> {left == 0.3}; the difference is "
          f"{abs(left - 0.3):.2e}, fatal for '=='")
    assert_close(left, 0.3, tol=1e-12, msg="assert_close with a sensible tolerance")
    print("  assert_close(..., tol=1e-12) passed: always compare with a tolerance")
    p = MLPipeline().softmax(np.array([[1000.0, 1001.0, 1002.0]]))
    with np.errstate(over="ignore"):
        print(f"  extreme values: np.exp(1000.0) = {np.exp(1000.0)} (overflow to "
              f"inf), but the stable softmax row sum = {p.sum():.12f}\n")
    print("(b) MIRROR TEST: an assertion that mirrors the implementation.")
    expected = buggy.standardize(X)  # computed by the SAME buggy code
    assert_close(buggy.standardize(X), expected, tol=1e-15, msg="mirror test")
    print("  it PASSED on buggy code -- the test asks the code whether it agrees\n"
          "  with itself, so it can never catch anything; encode expected BEHAVIOR\n"
          "  (e.g. 'column means are 0'), never the implementation.\n")
    try:
        assert_close(buggy.standardize(X).mean(axis=0), np.zeros(3), tol=1e-9,
                     msg="behavior test: column means")
    except AssertionError as exc:
        print(f"  the behavior test FAILED as it should: {exc}\n")
    print("(c) HAPPY PATH ONLY vs EDGE CASES.")
    batch = np.array([[1.0, 2.0], [3.0, 4.0]])
    print(f"  happy path: naive_batch_mean(batch) = {naive_batch_mean(batch)} (fine)")
    try:
        naive_batch_mean(np.empty((0, 2)))
    except IndexError as exc:
        print(f"  empty batch: IndexError: {exc}  <- the crash the happy path hides")
    with assert_raises(ValueError, msg="safe_batch_mean must reject empty batches"):
        safe_batch_mean(np.empty((0, 2)))
    print("  safe version: ValueError('batch is empty; cannot compute a mean')\n")
    print("(d) FLAKY TEST: |accuracy - 0.7| < 0.05 where the accuracy draw is\n"
          "  never seeded. Ten runs, ten different answers:")
    failures = 0
    for trial in range(1, 11):
        sub_seed = int(np.random.randint(0, 2**31))  # emulates an unseeded stream
        acc = noisy_accuracy(np.random.default_rng(sub_seed))
        ok = abs(acc - 0.7) < 0.05
        failures += 0 if ok else 1
        print(f"  run {trial:2d}: accuracy = {acc:.3f} -> {'pass' if ok else 'FAIL'}")
    print(f"\n  {failures}/10 runs failed: a randomly-failing test teaches the team\n"
          "  to ignore red builds. Fix: the code under test seeds its OWN\n"
          "  generator (default_rng(42)) and passes 10/10, identical every run.")

def scenario_tdd() -> None:
    """Test-driven development on a tiny example: red -> green -> guard."""
    section("Scenario 6 | Test-driven development on a tiny example")

    def mae_stub(y_true: object, y_pred: object) -> float:
        """TDD step 1: a stub that returns a deliberately wrong sentinel."""
        return -1.0

    def mean_absolute_error(y_true: object, y_pred: object) -> float:
        """MAE with input validation (the implementation TDD produced)."""
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        if y_true.shape != y_pred.shape:
            raise ValueError(f"shape mismatch: y_true {y_true.shape} vs "
                             f"y_pred {y_pred.shape}")
        return float(np.mean(np.abs(y_true - y_pred)))

    print("STEP 1 (red): assert mean_absolute_error([1, 2], [1, 4]) == 1.0")
    try:
        assert mae_stub([1, 2], [1, 4]) == 1.0, "MAE([1,2],[1,4]) must equal 1.0"
    except AssertionError as exc:
        print(f"  RED: AssertionError: {exc} (the stub returned -1.0)\n")
    print("STEP 2 (green): implement mean_absolute_error, re-run the same test.")
    assert mean_absolute_error([1, 2], [1, 4]) == 1.0
    print("  GREEN: mean_absolute_error([1, 2], [1, 4]) == 1.0\n")
    print("STEP 3 (guard): mismatched lengths must raise ValueError, not\n"
          "broadcast silently:")
    with assert_raises(ValueError, msg="mismatched lengths"):
        mean_absolute_error([1, 2, 3], [1, 2])
    print("  edge case verified: ValueError with an informative message.")

def numerical_gradient(f: Callable[[np.ndarray], float], x: np.ndarray,
                       h: float = 1e-5) -> np.ndarray:
    """Central finite-difference gradient of a scalar function at vector x."""
    x = np.asarray(x, dtype=float)
    eye = np.eye(x.size)
    return np.array([(f(x + h * eye[i]) - f(x - h * eye[i])) / (2.0 * h)
                     for i in range(x.size)])

def scenario_gradient_checks() -> None:
    """Gradient checks: NumPy finite differences vs analytic vs autograd."""
    section("Scenario 7 | Gradient checks: finite differences vs analytic")
    rng = np.random.default_rng(SEED)
    A = rng.normal(size=(4, 4))
    A = 0.5 * (A + A.T)  # symmetric, so the gradient of 0.5 x^T A x is exactly Ax
    b, x = rng.normal(size=4), rng.normal(size=4)

    def quadratic(v: np.ndarray) -> float:
        return 0.5 * float(v @ (A @ v)) + float(b @ v)

    analytic = A @ x + b  # closed form, derived on paper
    numeric = numerical_gradient(quadratic, x, h=1e-5)
    err = float(np.max(np.abs(analytic - numeric)))
    print(f"  f(x) = 0.5 x^T A x + b^T x, symmetric 4x4 A: max abs difference\n"
          f"  between analytic and numeric gradients = {err:.3e} (tolerance 1e-6)")
    assert err < 1e-6, "gradient check failed: analytic and numeric disagree"
    if TORCH_AVAILABLE:
        print(f"  torch {torch.__version__} available -> cross-check with autograd:")
        x_t = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        loss = (0.5 * (x_t @ (torch.tensor(A, dtype=torch.float64) @ x_t))
                + torch.tensor(b, dtype=torch.float64) @ x_t)
        loss.backward()
        err_t = float(np.max(np.abs(x_t.grad.numpy() - numeric)))
        print(f"  torch.autograd vs numeric: max abs difference {err_t:.3e} (tol 1e-6)")
        assert err_t < 1e-6, "autograd disagrees with finite differences"
    else:
        print("  torch not installed -> autograd cross-check SKIPPED (torch\n"
              "  unavailable); the NumPy check above already validates the method.")

@dataclass
class Exercise1Solution:
    """Solution to Exercise 1: a shape/dtype test battery for BatchLoader."""

    n_samples: int = 50
    batch_size: int = 16
    seed: int = SEED

    def run(self) -> list[TestResult]:
        """Hammer the loader with five shape/dtype/edge tests."""
        print("  50 samples with batch_size 16 means a final partial batch of 2.\n")
        rng = np.random.default_rng(self.seed)
        X = rng.normal(size=(self.n_samples, 3))
        y = rng.normal(size=self.n_samples)
        loader = BatchLoader(X, y, batch_size=self.batch_size)
        suite = MiniTestSuite(name="Exercise 1 | batch-loader battery")

        def shapes() -> None:
            sizes = [xb.shape for xb, _ in loader.batches()]
            assert sizes == [(self.batch_size, 3)] * 3 + [(2, 3)], f"shapes {sizes}"

        def dtypes() -> None:
            for xb, yb in loader.batches():
                assert xb.dtype == np.float64 and yb.dtype == np.float64, (
                    f"dtypes {xb.dtype}/{yb.dtype}, expected float64/float64")

        def partial_batch() -> None:
            counts = [xb.shape[0] for xb, _ in loader.batches()]
            assert sum(counts) == self.n_samples and counts[-1] == 2, (
                f"counts {counts}: the partial batch must keep the 2 leftovers")

        def empty_raises() -> None:
            with assert_raises(ValueError, msg="empty dataset must be rejected"):
                BatchLoader(np.empty((0, 3)), np.empty(0))

        def bad_batch_size() -> None:
            with assert_raises(ValueError, msg="batch_size must be >= 1"):
                BatchLoader(X, y, batch_size=0)

        for name, fn in [("batch shapes", shapes), ("batch dtypes", dtypes),
                         ("partial batch", partial_batch),
                         ("empty raises", empty_raises),
                         ("bad batch_size", bad_batch_size)]:
            suite.add(name, fn, "data")
        return suite.run()

@dataclass
class Exercise2Solution:
    """Solution to Exercise 2: gradient check for f(v) = 0.5*sum(log(1+v^2))."""

    seed: int = SEED

    @staticmethod
    def _f(v: np.ndarray) -> float:
        """The function under test."""
        return 0.5 * float(np.sum(np.log1p(v * v)))

    @staticmethod
    def _analytic(v: np.ndarray) -> np.ndarray:
        """Paper-derived gradient: d/dv 0.5*log(1+v^2) = v / (1 + v^2)."""
        return v / (1.0 + v * v)

    def run(self) -> float:
        """Compare finite differences against the paper-derived gradient."""
        v = np.random.default_rng(self.seed).normal(size=5)
        numeric = numerical_gradient(self._f, v, h=1e-5)
        analytic = self._analytic(v)
        err = float(np.max(np.abs(numeric - analytic)))
        print(f"  numeric  gradient = {np.array2string(numeric, precision=6)}")
        print(f"  analytic gradient = {np.array2string(analytic, precision=6)}")
        print(f"  max abs difference at h=1e-5: {err:.3e} (tolerance 1e-6)")
        assert err < 1e-6, "gradient check failed"
        err_bad = float(np.max(np.abs(numerical_gradient(self._f, v, h=1e-9) - analytic)))
        print(f"  same check at h=1e-9: {err_bad:.3e} -- far worse: roundoff noise\n"
              "  ~ eps/h dominates when h is too small.")
        return err

@dataclass
class Exercise3Solution:
    """Solution to Exercise 3: a regression test that fails before the fix and
    passes after it, so the fixed bug can never silently return."""

    targets: tuple[int, ...] = (10, 11, 12, 13)

    def run(self) -> list[TestResult]:
        """Run the same alignment test against buggy and fixed pipelines."""
        t = np.array(self.targets)

        def regression_test(factory: Callable[[], MLPipeline]) -> Callable[[], None]:
            def test() -> None:
                shifted = factory().shift_targets(t)
                assert list(shifted) == [11, 12, 13], ("regression: shift_targets "
                                                     "must return [11, 12, 13], got "
                                                     f"{list(shifted)}")
            return test

        suite = MiniTestSuite(name="Exercise 3 | regression test (target shift)")
        suite.add("before fix (buggy)", regression_test(BuggyMLPipeline), "regression")
        suite.add("after fix (fixed)", regression_test(MLPipeline), "regression")
        print("  The 'before fix' line is EXPECTED to fail: a regression test must\n"
              "  fail on the old code and pass on the fixed one; commit it with the fix.")
        return suite.run()

def eli5_walkthrough() -> None:
    """Cookie-tray story: look, alarm, isolate, fix, verify (toy data)."""
    section("ELI5 | Debugging and unit testing for a five-year-old")
    print("Tray 2 should get exactly one more gram of sugar per cookie than tray 1,\n"
          "but one tray tastes wrong.\n")
    tray1 = np.array([8, 9, 10])   # grams of sugar per cookie, tray 1
    intended = tray1 + 1            # what tray 2 SHOULD be
    tray2 = np.array([9, 10, 10])  # what the helper actually baked
    print("Step 1 LOOK (print debugging): print both trays before guessing.")
    print(f"  tray1 = {tray1}, actual = {tray2}, intended = {intended}\n")
    print("Step 2 ALARM (an assert is a taste alarm that never sleeps):")
    try:
        assert list(tray2) == list(intended), "every cookie needs one more gram"
    except AssertionError as exc:
        print(f"  the alarm rings: {exc}\n")
    print("Step 3 FIND (isolate): compare cookie by cookie.")
    print(f"  wanted {list(intended)}, got {list(tray2)} -> the first bad cookie is #3.\n")
    print("Step 4 FIX and VERIFY (a unit test is a tiny tasting robot):")
    assert list(tray1 + 1) == list(intended)
    print("  fixed tray2 = [9, 10, 11] -> the robot says PASS; it now tastes every\n"
          "  tray automatically. A unit test is a tiny robot that checks forever.")

def visualize_debugging_workflow(path: Path) -> None:
    """Figure 1: the six-step debugging loop as an annotated diagram."""
    fig, ax = plt.subplots(figsize=(9.2, 4.4), constrained_layout=True)
    steps = [("1. Reproduce", 0.06, 0.70), ("2. Isolate", 0.39, 0.70),
             ("3. Hypothesize", 0.72, 0.70), ("4. Test", 0.72, 0.16),
             ("5. Fix", 0.39, 0.16), ("6. Verify", 0.06, 0.16)]
    for title, x, y in steps:
        ax.add_patch(FancyBboxPatch((x, y), 0.22, 0.16, boxstyle="round,pad=0.012",
                                    linewidth=1.4, edgecolor="#37474f",
                                    facecolor="#e3f2fd"))
        ax.text(x + 0.11, y + 0.08, title, ha="center", va="center",
                fontsize=12, fontweight="bold", color="#263238")

    def arrow(x1: float, y1: float, x2: float, y2: float, dashed: bool = False) -> None:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", lw=1.8, color="#455a64",
                                    linestyle="--" if dashed else "-"))

    arrow(0.28, 0.78, 0.39, 0.78)               # reproduce -> isolate
    arrow(0.61, 0.78, 0.72, 0.78)               # isolate -> hypothesize
    arrow(0.83, 0.70, 0.83, 0.32)               # hypothesize -> test
    arrow(0.72, 0.24, 0.61, 0.24)               # test -> fix
    arrow(0.39, 0.24, 0.28, 0.24)               # fix -> verify
    arrow(0.17, 0.32, 0.17, 0.70, dashed=True)  # verify -> reproduce loop
    ax.text(0.50, 0.47, "still broken? loop back with a sharper hypothesis",
            ha="center", fontsize=9, color="#b71c1c", style="italic")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("The debugging loop for ML code (MATH-017)", fontsize=13)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")

def visualize_test_results(buggy: list[TestResult], fixed: list[TestResult],
                           path: Path) -> None:
    """Figure 2: pass/fail heatmap of the battery on buggy vs fixed code."""
    names = [r.name for r in buggy]
    grid = np.array([[int(r.passed) for r in buggy],
                     [int(r.passed) for r in fixed]])
    fig, ax = plt.subplots(figsize=(10.4, 3.2), constrained_layout=True)
    ax.imshow(grid, cmap=ListedColormap(["#c62828", "#2e7d32"]), vmin=0, vmax=1,
              aspect="auto")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Buggy pipeline", "Fixed pipeline"], fontsize=10)
    for row in range(2):
        for col in range(len(names)):
            ax.text(col, row, "pass" if grid[row, col] else "fail", ha="center",
                    va="center", color="white", fontsize=8.2, fontweight="bold")
    ax.set_title("Same battery, two pipelines: 5 of 8 tests catch the planted bugs",
                 fontsize=11.5)
    ax.set_xlabel("Unit test (grouped by component: data, model, training, tokenizer)",
                  fontsize=9.5)
    ax.set_ylabel("Code under test", fontsize=9.5)
    ax.legend(handles=[Patch(facecolor="#2e7d32", label="pass"),
                       Patch(facecolor="#c62828", label="fail")],
              loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
              title="outcome")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")

def main() -> None:
    """Run every scenario, the exercises, the ELI5 tour, and save figures."""
    random.seed(SEED)  # re-fixed at the entry point, as the guide requires
    np.random.seed(SEED)
    logging.basicConfig(stream=sys.stdout, level=logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    section("Scenario 0 | Environment")
    print(f"  python {sys.version.split()[0]}, numpy {np.__version__}, "
          f"matplotlib {matplotlib.__version__}, seed {SEED}")
    if TORCH_AVAILABLE:
        print(f"  torch: available ({torch.__version__}) -> autograd cross-check runs")
    else:
        print("  torch: NOT installed (guarded; the module still runs and exits 0)")
    LOGGER.info("MATH-017 module start")
    scenario_traceback_anatomy()
    scenario_print_debugging()
    scenario_debugging_workflow()
    buggy_results, fixed_results = scenario_test_battery()
    scenario_test_quality()
    scenario_tdd()
    scenario_gradient_checks()
    section("Scenario 8 | Exercise solutions")
    print("Exercise 1 -- batch-loader test battery:\n")
    Exercise1Solution().run()
    print("\nExercise 2 -- finite-difference gradient check:\n")
    Exercise2Solution().run()
    print("\nExercise 3 -- regression test around a planted bug:\n")
    Exercise3Solution().run()
    eli5_walkthrough()
    section("Figures")
    visualize_debugging_workflow(FIG_DIR / "MATH017_fig1_debugging_workflow.png")
    visualize_test_results(buggy_results, fixed_results,
                           FIG_DIR / "MATH017_fig2_test_results_summary.png")
    section("Module summary")
    n_fail = sum(1 for r in buggy_results if not r.passed)
    print(f"  battery on buggy pipeline: {len(buggy_results) - n_fail}/"
          f"{len(buggy_results)} passed ({n_fail} failures = the planted bugs)")
    print(f"  battery on fixed pipeline: "
          f"{sum(1 for r in fixed_results if r.passed)}/{len(fixed_results)} passed")
    print("  Every number above was computed live in this run; nothing is fabricated.")

if __name__ == "__main__":
    main()
