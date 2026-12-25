"""
MATH-022 - Linear and Logistic Regression from Scratch
=======================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

Self-contained learning module (single file, CPU-only, no network): linear and
logistic regression implemented in pure NumPy, cross-checked against
scikit-learn, and mirrored in PyTorch, exactly as the card prescribes
("Implement logistic regression in NumPy and PyTorch and compare").

1. Concept Summary (ELI5)
-------------------------
Linear regression is drawing the best straight line through dots on a chart,
like laying a ruler so it passes through the middle of a cloud of points.
Logistic regression asks a yes/no question instead: it draws the same kind of
line, then squashes the line's answer through a sigmoid (an S-shaped curve)
so the answer becomes a chance between 0 and 1. To find the best line you can
either use a one-shot math formula (the closed form, or normal equation) or
nudge the line a little at a time, always downhill on the error - that is
gradient descent. This module builds both models from raw NumPy, checks them
against scikit-learn, and runs the same training loop in PyTorch, because
these two tiny models are the smallest neural networks.

2. Use Cases
------------
2.1 Learning gradient descent and loss design by building the engine
    Every neural network, from a two-parameter line to a language model, is trained by
    the same three-beat loop: measure how wrong you are, compute the direction that
    reduces the wrongness, and take a small step. This module makes that loop the
    whole lesson. You implement mean squared error for linear regression and binary
    cross-entropy for logistic regression, then hand-code their gradients - dw =
    2/n X^T (Xw - y) and dw = X^T (p - y)/n - so the calculus stops being a formula
    and becomes code you own. Watching the loss curve fall epoch by epoch, and
    seeing a learning rate that is ten times too large make the same curve explode,
    builds an intuition that no textbook plot can. The module also shows the two
    loop structures of real optimizers: full-batch descent, where every update sees
    all the data, and mini-batch descent, where forgetting to shuffle a label-sorted
    dataset visibly wrecks convergence. Because the models are tiny, you can hold
    the entire computation - data, forward pass, loss, gradient, update - in your
    head, which is exactly the mental model you need before opening a deep-learning
    framework. Once the loop is familiar here, the jump to PyTorch's optimizer.step()
    is a change of syntax, not of understanding; the exercise solution runs the
    identical training loop with autograd and matches the NumPy weights to many
    decimal places.

2.2 A disciplined first baseline for classification tasks
    Before any ensemble, gradient-boosted tree, or neural network earns a spot in
    production, a disciplined team asks a cheaper question first: how far does a
    linear model get? Logistic regression trains in milliseconds on CPU, has almost
    nothing to tune, exposes readable coefficients, and outputs usable probabilities
    - so it remains the standard first baseline for binary classification in credit
    scoring, churn prediction, medical triage, and click-through estimation. This
    module builds that baseline twice, once in pure NumPy and once with
    scikit-learn, then proves the two agree to several decimal places, which teaches
    what the baseline is actually doing and lets you trust it. Running the
    comparison also teaches baseline hygiene: fit on standardized training
    features, evaluate on a held-out split, and report a confusion matrix rather
    than a single accuracy number, because the imbalance demonstration in the edge
    cases shows how a 95% accuracy score can hide a model that never finds a single
    positive case. When the logistic baseline lands within a point of your
    complicated model, the honest conclusion is usually that the features, not the
    architecture, are the bottleneck; if a linear model already explains most of
    the variance, any further gain must justify its added complexity. The module's
    metric section - MSE and R^2 for regression, accuracy and the confusion matrix
    for classification - supplies the exact vocabulary for these conversations.

2.3 Teaching and auditing probability calibration
    A probability you can act on is worth more than a label. A hospital that triages
    the riskiest 5% of patients, a fraud system that flags only when expected loss
    exceeds handling cost, and an email filter that ranks by spam likelihood all
    consume probabilities, not classes. This module treats the sigmoid output as a
    probability and examines when that reading is trustworthy. It prints predicted
    probabilities next to true labels so you can see what 0.93 versus 0.51 confidence
    actually looks like, and it draws the decision boundary - the set of inputs
    where the predicted probability equals 0.5 - as a straight line, because a
    linear score passed through a sigmoid always yields a linear boundary. The
    perfect-separation edge case carries the deeper calibration lesson: when
    training data can be separated with zero errors, cross-entropy keeps rewarding
    more extreme confidence, the weights grow without bound, and the raw numbers
    stop behaving like honest probabilities - which is exactly why practitioners
    add regularization and calibrate after training, for example with Platt scaling
    or isotonic regression, and why they inspect reliability curves instead of
    trusting the loss. The practical takeaway is that the 0.5 threshold is a
    choice, movable to match the cost of false positives against false negatives;
    the imbalance demonstration shows one situation where moving it, or
    reweighting the data, is the entire job.

2.4 Gradient checking: the habit that catches silent bugs
    Any time you differentiate by hand - in this module, in an interview, or while
    implementing a paper - a sign error, a forgotten factor of two, or a transposed
    matrix will not announce itself; the loss will simply plateau or explode.
    Numerical gradient checking is the cheap, universal audit: perturb one parameter
    by a small epsilon on each side, recompute the loss both ways, and compare the
    central-difference slope against your analytic gradient. If the two agree to
    about six decimal places for epsilon = 1e-5, your derivation and your code are
    almost certainly consistent, because two completely different computation paths
    produced the same number. The module implements this check for the
    logistic-regression gradients and makes it Exercise 1, so the habit is trained
    rather than described. The same technique is how practitioners debug
    backpropagation in frameworks: compare autograd's gradients against finite
    differences on a tiny network before scaling up. Note the method's own limits,
    which the exercise discusses: epsilon too small and floating-point cancellation
    noise dominates, epsilon too large and truncation error dominates; the check
    validates your code at a point, not your mathematics in general, so test at
    several random parameter settings before trusting it. Once checking gradients
    feels as natural as unit-testing a function, you have acquired one of the small
    professional habits separating people who can train models from people who can
    fix them when training goes wrong.

2.5 Diagnosing feature-scale problems before blaming the optimizer
    When gradient descent behaves badly - losses that explode, training that crawls,
    learning rates that work on one dataset and destroy another - the first suspect
    is feature scale, not the algorithm. Because the gradient of the squared loss
    is proportional to the feature values themselves, a column measured in thousands
    (revenue in dollars) contributes gradients thousands of times larger than a
    column measured in ones (years of education), and no single learning rate can
    serve both. This module stages the failure deliberately: two features whose
    scales differ by a factor of one hundred are fit with the same learning rate;
    the scaled model glides to the noise floor while the unscaled model's loss
    blows past 1e12 within a handful of epochs, and even a carefully shrunken
    learning rate only converts the explosion into a crawl, leaving the loss far
    above the optimum after thousands of epochs. Standardization - subtract each
    feature's mean, divide by its standard deviation - makes the columns comparable
    and restores fast, stable convergence; the module also converts the
    standardized coefficients back to raw units, since "dollars per year" is what
    the business actually wants to hear. Figure 2 captures all of it, and the same
    reasoning explains why scikit-learn pipelines so often pair a StandardScaler
    with a linear estimator before any learning rate is chosen, and why optimizers
    with per-parameter step sizes (Adam and friends) partially hide, but never
    remove, the underlying conditioning problem.

2.6 Numerical stability: why serious losses live in log space
    Sigmoid(z) is mathematically bounded between 0 and 1, but in floating point it
    saturates: past z of about 37 the value rounds to exactly 1.0, and binary
    cross-entropy computed as -log(1 - p) then evaluates log(0), producing infinity
    from a perfectly finite input. This module hits that wall on purpose. It
    computes the same loss two ways - the naive way with clipped probabilities,
    and the log-space way built from softplus, log(1 + e^z), evaluated with
    logaddexp - on logits of 40 and 200, and shows the clipped version silently
    misreporting the loss while the log-space version stays exact. The lesson
    generalizes far beyond this model: every serious library implements its losses
    in log space precisely for this reason, which is why PyTorch's classifier loss
    is BCEWithLogitsLoss rather than something that first computes a probability,
    and why the card's best practices recommend log-sigmoid formulations.
    Stability is also why you should keep models in logits internally and apply the
    sigmoid only at the reporting edge, and why cross-entropy without clipping is
    listed among the card's common pitfalls. The demonstrated failure is
    deterministic and cheap to reproduce, which makes it a good teaching artifact:
    you can watch the naive loss print inf while the stable formula prints a small
    number for identical inputs, and no hand-waving about computers and big numbers
    is required.

2.7 A gentle on-ramp to PyTorch and deep learning
    Linear and logistic regression are not just prerequisites for deep learning;
    they are deep learning's smallest working examples. A single torch.nn.Linear
    layer with no activation is exactly this module's linear regression, and the
    same layer followed by a sigmoid is exactly its logistic regression - so
    reimplementing both in PyTorch is the gentlest possible tour of the framework:
    tensors, a loss function, an optimizer object, and a training loop. Exercise 2
    does precisely that, initializing the layer at zero and running gradient descent
    with the same learning rate and epoch count as the NumPy version, then
    comparing parameters; the two agree to many decimal places because they perform
    identical mathematics, one with hand-derived gradients and one with autograd.
    That equivalence is the point: autograd is not magic, it is the chain rule
    applied automatically, and having derived the gradient by hand at least once,
    you can read what backward() computes instead of just trusting it. From here
    the deep-learning path is incremental - replace the single layer with a stack,
    the binary loss with multi-class cross-entropy, the in-memory tensors with
    mini-batch loaders - while the loop structure, the learning-rate sensitivities,
    the scaling caveats, and the debugging instincts (check the loss, check the
    gradient, check the data) all carry over unchanged. The module keeps both
    implementations side by side precisely so the bridge stays visible.

3. Assumptions
--------------
- Python 3.12.16, Linux, CPU-only (no CUDA), 2 cores, 4 GB RAM. Verified library
  versions: numpy 2.1.3, scikit-learn 1.5.2, matplotlib 3.9.2, torch 2.16.0+cpu.
- PyTorch is used ONLY for the card-mandated NumPy-vs-PyTorch comparison and the
  module skips that exercise with a note if torch is not importable.
- scikit-learn is used as the trusted reference for cross-checking, although the
  card's tool list mentions only NumPy and PyTorch; interpretation: the card's
  evaluation criteria (gradient correctness, held-out accuracy) are best
  demonstrated against a battle-tested library.
- No network at runtime; all datasets are synthetic, generated in-code with seed
  42 (section 4). Full-batch gradient descent is the default (the card's dw
  formula is the full-batch gradient); mini-batch appears once to demonstrate
  the card's shuffling pitfall.
- The card lists regularization as a principle; implementing L2 from scratch is
  out of scope. Instead sklearn's default L2 is disabled (penalty=None) for fair
  comparison, and the imbalance remedy demo shows class_weight="balanced".
- The normal equation w = (X^T X)^(-1) X^T y is computed via np.linalg.pinv
  (SVD), which is numerically safe and returns the minimum-norm solution when
  X^T X is singular; the collinear edge case explains when that matters.
- Every stochastic element (data generation, shuffling) is seeded with 42, so
  repeated runs print identical numbers; section 8 gives expected ranges.
- Runtime target: well under 120 seconds on the stated hardware.

4. Source Datasets
------------------
All datasets are synthetic, generated by this module at runtime (license:
generated by this module, CC0), each with seed 42 passed to
numpy.random.default_rng. Generation code: the make_* functions near the top of
the code section.
- make_linear_data(200): 1 float feature x ~ Uniform(0,10); y = 5 + 3x + noise(3).
  SCENARIO 1 (split 160 train / 40 validation).
- make_linear_data_multi(150): 3 features ~ Uniform(-3,3);
  y = 6 + 2.5x1 - 1.5x2 + 0.7x3 + noise(2). Exercise 3.
- make_blobs_data(300): 2 features; class 0 ~ N([-1.6,-1.6], 1.9), class 1 ~
  N([1.6,1.6], 1.9) (overlapping on purpose so the unregularized optimum is
  finite). SCENARIO 2 and Exercises 1-2.
- make_scaling_data(240): x1 ~ N(0,1), x2 ~ N(0,100); y = 4 + 1.5x1 + 0.02x2 +
  noise(1). SCENARIO 3 and Exercise 3 (feature-scale failure).
- make_separable_data(200): perfectly separable clusters at (-3,-3) and (3,3),
  std 0.8. Perfect-separation edge case.
- make_imbalanced_data(400): 380 rows class 0 vs 20 rows class 1, overlapping
  Gaussians. Class-imbalance edge case.
- A curved 1-feature set (y = 2 + 1.5x - 0.08x^2 + noise(1), x in [0,10]) is
  generated inline in EdgeCaseShowcase.extrapolation with seed 42.

5. Working Code
---------------
- LinearRegressionScratch: closed form via pinv (rank-deficiency detection) AND
  gradient descent on MSE; informative TypeError/ValueError for wrong shapes,
  non-numeric or non-finite inputs.
- LogisticRegressionScratch: stable sigmoid, log-space BCE, gradient descent
  (full-batch or shuffled mini-batch), predict_proba / predict(threshold=0.5).
- Standardizer: z-score scaling plus the inverse mapping used to convert
  standardized coefficients back to raw units.
- gradient_check_logistic: central-difference audit of the analytic gradients.
- LinearScenario, LogisticScenario, ScalingScenario: happy paths, each
  cross-checked against scikit-learn; scratch metrics (MSE, R^2, accuracy,
  confusion matrix) verified against sklearn.metrics.
- EdgeCaseShowcase: perfect separation (weights diverge), collinear features
  (singular X^T X, pinv minimum-norm solution), extrapolation far outside the
  training range, class imbalance skewing accuracy, non-numeric targets / wrong
  shapes (informative errors), and the numerical-stability comparison.
- Exercise1Solution, Exercise2Solution, Exercise3Solution: runnable solutions.

6. ELI5 Code Walkthrough
------------------------
Run eli5_walkthrough() (also run by main()): it fits a line to five toy points
by narrating four gradient nudges, then jumps to the closed-form answer, and
feeds scores through the sigmoid to read off chances, explaining the 0.5
"flip a coin" line.

7. Visualization
----------------
Exact files saved under figures/ (relative to this module):
- figures/MATH022_fig1_linear_data_and_fit.png
- figures/MATH022_fig2_loss_curves.png
- figures/MATH022_fig3_logistic_decision_boundary.png
- figures/MATH022_fig4_perfect_separation.png

8. Expected Outcomes
--------------------
Deterministic (seed 42); the run prints the actual values.
- SCENARIO 1 (linear): closed form vs sklearn agree on slope/intercept to
  < 1e-6; gradient descent (lr 0.1, 120 epochs, standardized features) matches
  the closed form to < 1e-4 after de-standardizing; validation MSE ~ 6-14
  (noise variance 9), R^2 ~ 0.85-0.95; scratch MSE/R^2 identical to
  sklearn.metrics.
- SCENARIO 2 (logistic): scratch vs sklearn (penalty=None) weights agree to
  < 1e-3; validation accuracy ~ 0.85-0.95 and identical for both; identical
  confusion matrices; train/validation loss both fall monotonically; the
  unshuffled mini-batch run ends with a clearly higher training loss than the
  shuffled one (values printed).
- SCENARIO 3 (scaling): with lr 0.05 the scaled fit converges near the
  closed-form noise floor (train MSE ~ 1.0); the unscaled fit diverges
  (loss > 1e12) within the first few epochs; with lr 1e-5 the unscaled fit
  stays several times above the optimum after 2000 epochs.
- EDGE CASES: perfect separation -> loss below 0.1 while the weight norm keeps
  growing (no finite optimum); collinear features -> rank deficiency detected,
  pinv matches sklearn predictions to < 1e-6, an alternative exact solution
  predicts differently on data that breaks the collinearity; extrapolation ->
  error at x=100 exceeds 10x the training residual; imbalance -> accuracy near
  the 0.95 majority baseline while balanced accuracy stays far lower; all 7
  invalid-input demos raise the expected error types.
- EXERCISES: gradient check max |analytic - numeric| < 1e-6; PyTorch
  (zero-init, float64, same lr/epochs) matches NumPy weights to < 1e-6 and
  validation accuracy exactly; closed form vs gradient descent on 3 features
  agree to < 1e-4; the scaled fit reaches within 2% of the optimal training MSE
  in a few dozen epochs while the unscaled fit does not reach it in 3000.

9. Exercises
------------
Exercise 1 - Implement logistic regression in NumPy and verify the gradients.
    Hint: write sigmoid, log-space BCE, and dw = X^T (p - y)/n by hand; audit
    them with central differences (eps 1e-5, expect ~1e-6 agreement) at a
    random parameter point, not only at the optimum; then match the fitted
    model's validation accuracy against sklearn with penalty=None.
Exercise 2 - Implement the same model in PyTorch. Hint: a zero-initialized
    torch.nn.Linear(2, 1) in float64 trained with SGD(lr 1.0) on
    BCEWithLogitsLoss performs the same updates as the NumPy loop; compare
    weights, loss-curve checkpoints, and validation accuracy.
Exercise 3 - Compare closed-form and gradient-descent solutions for linear
    regression. Hint: fit both on 3-feature synthetic data and convert the
    standardized gradient-descent coefficients back to raw units first; then
    count epochs needed to come within 2% of the closed-form training MSE
    with scaled vs unscaled features.

10. Exercise Solutions
----------------------
Implemented as dataclasses in this same file (per the curriculum request) and
run by main(): Exercise1Solution (gradient audit + sklearn cross-check),
Exercise2Solution (PyTorch mirror of the NumPy logistic model),
Exercise3Solution (closed form vs gradient descent plus the scaling cost).
"""

# ---------------------------------------------------------------------------
# MATH-022 - Linear and Logistic Regression from Scratch
# . Part of a 37-card AI curriculum.
# Single-file module: both models from scratch, cross-checked against
# scikit-learn, logistic model mirrored in PyTorch (card MATH-022).
# ---------------------------------------------------------------------------
from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless backend: must be selected before pyplot
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

# scikit-learn is used ONLY as the trusted reference to cross-check the
# from-scratch models (interpretation documented in section 3).
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.metrics import (accuracy_score as sk_accuracy_score,
                             balanced_accuracy_score as sk_balanced_accuracy,
                             confusion_matrix as sk_confusion_matrix,
                             mean_squared_error as sk_mean_squared_error,
                             r2_score as sk_r2_score)

try:  # PyTorch powers only the card-mandated NumPy-vs-PyTorch comparison.
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

SEED = 42
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
FIG1_NAME = "MATH022_fig1_linear_data_and_fit.png"
FIG2_NAME = "MATH022_fig2_loss_curves.png"
FIG3_NAME = "MATH022_fig3_logistic_decision_boundary.png"
FIG4_NAME = "MATH022_fig4_perfect_separation.png"
_CHECKS: list[tuple[str, bool]] = []


def set_global_seed(seed: int = SEED) -> None:
    """Fix every RNG this module touches so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)


set_global_seed()


def section(title: str) -> None:
    """Print a prominent section header."""
    bar = "=" * 74
    print(f"\n{bar}\n{title}\n{bar}")


def check(name: str, ok: bool, detail: str = "") -> None:
    """Print a PASS/FAIL line and record it for the end-of-run summary."""
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    _CHECKS.append((name, ok))


def save_fig(fig: Figure, filename: str) -> None:
    """Save a figure into figures/ at dpi=120, close it, print the path."""
    path = FIG_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Figure saved: {path}")


# ---------------------------------------------------------------------------
# Math utilities (log-space loss is stable by construction; see use case 2.6)
# ---------------------------------------------------------------------------

def sigmoid_stable(z: np.ndarray) -> np.ndarray:
    """Sigmoid 1/(1+e^-z) that never overflows: for z < 0 use e^z/(1+e^z)."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_from_logits(z: np.ndarray, y: np.ndarray) -> float:
    """Log-space BCE = mean(softplus(z) - y*z); never logs a probability."""
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def bce_naive(p: np.ndarray, y: np.ndarray, eps: float = 1e-15) -> float:
    """Textbook BCE from probabilities, clipped to [eps, 1-eps] (teaching only)."""
    p, y = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps), np.asarray(y, dtype=float)
    with np.errstate(divide="ignore"):
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def numerical_gradient(f, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Central-difference gradient of scalar f at vector x."""
    x = np.asarray(x, dtype=float)
    grad = np.zeros_like(x)
    for i in range(x.size):
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        grad[i] = (f(xp) - f(xm)) / (2.0 * eps)
    return grad


def gradient_check_logistic(X: np.ndarray, y: np.ndarray, w: np.ndarray,
                            b: float, eps: float = 1e-5) -> dict:
    """Audit analytic logistic gradients (dw = X^T(p-y)/n, db = mean(p-y))."""
    Xa, ya = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    p = sigmoid_stable(Xa @ w + b)
    analytic = np.concatenate([Xa.T @ (p - ya) / Xa.shape[0], [float(np.mean(p - ya))]])

    def loss_at(v: np.ndarray) -> float:
        return bce_from_logits(Xa @ v[:-1] + v[-1], ya)

    numeric = numerical_gradient(loss_at, np.concatenate([w, [b]]), eps)
    return {"analytic": analytic, "numeric": numeric,
            "max_diff": float(np.max(np.abs(analytic - numeric)))}


# ---------------------------------------------------------------------------
# Scratch metrics (each verified against sklearn.metrics in the scenarios)
# ---------------------------------------------------------------------------

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    y_t, y_p = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean((y_t - y_p) ** 2))


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of determination 1 - SS_res/SS_tot."""
    y_t, y_p = np.asarray(y_true, float), np.asarray(y_pred, float)
    ss_res = float(np.sum((y_t - y_p) ** 2))
    ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
    return 1.0 - ss_res / ss_tot


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of exactly matching labels."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """2x2 confusion matrix [[TN, FP], [FN, TP]] as integers."""
    t, p = np.asarray(y_true) == 1, np.asarray(y_pred) == 1
    return np.array([[int(np.sum(~t & ~p)), int(np.sum(~t & p))],
                     [int(np.sum(t & ~p)), int(np.sum(t & p))]])


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean of per-class recalls; robust to class imbalance."""
    cm = confusion(y_true, y_pred)
    tpr = cm[1, 1] / max(cm[1, 1] + cm[1, 0], 1)
    tnr = cm[0, 0] / max(cm[0, 0] + cm[0, 1], 1)
    return float((tpr + tnr) / 2.0)


def format_confusion(cm: np.ndarray) -> str:
    """Pretty-print a 2x2 confusion matrix."""
    return (f"                 predicted 0  predicted 1\n"
            f"    actual 0    {cm[0, 0]:>11d}  {cm[0, 1]:>11d}\n"
            f"    actual 1    {cm[1, 0]:>11d}  {cm[1, 1]:>11d}")


# ---------------------------------------------------------------------------
# Synthetic datasets (seed 42; license: generated by this module, CC0)
# ---------------------------------------------------------------------------

def make_linear_data(n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """One feature: y = 5 + 3x + noise(3), x ~ Uniform(0, 10)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, size=(n, 1))
    return x, 5.0 + 3.0 * x[:, 0] + rng.normal(0.0, 3.0, n)


def make_linear_data_multi(n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Three features: y = 6 + 2.5x1 - 1.5x2 + 0.7x3 + noise(2)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-3.0, 3.0, size=(n, 3))
    return X, 6.0 + 2.5 * X[:, 0] - 1.5 * X[:, 1] + 0.7 * X[:, 2] + rng.normal(0.0, 2.0, n)


def make_blobs_data(n_total: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Two overlapping Gaussian blobs, class-block ordered (0s then 1s)."""
    rng = np.random.default_rng(seed)
    n0, n1 = n_total // 2, n_total - n_total // 2
    X = np.vstack([rng.normal([-1.6, -1.6], 1.9, size=(n0, 2)),
                   rng.normal([1.6, 1.6], 1.9, size=(n1, 2))])
    return X, np.concatenate([np.zeros(n0), np.ones(n1)])


def make_scaling_data(n: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Wildly different scales: x1 ~ N(0,1), x2 ~ N(0,100), y = 4+1.5x1+0.02x2+noise(1)."""
    rng = np.random.default_rng(seed)
    X = np.hstack([rng.normal(0.0, 1.0, size=(n, 1)), rng.normal(0.0, 100.0, size=(n, 1))])
    return X, 4.0 + 1.5 * X[:, 0] + 0.02 * X[:, 1] + rng.normal(0.0, 1.0, n)


def make_separable_data(n_total: int, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Perfectly separable clusters at (-3,-3) and (3,3), std 0.8."""
    rng = np.random.default_rng(seed)
    n0, n1 = n_total // 2, n_total - n_total // 2
    X = np.vstack([rng.normal([-3.0, -3.0], 0.8, size=(n0, 2)),
                   rng.normal([3.0, 3.0], 0.8, size=(n1, 2))])
    return X, np.concatenate([np.zeros(n0), np.ones(n1)])


def make_imbalanced_data(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """380 rows of class 0 vs 20 rows of class 1, heavily overlapping."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0.0, 2.0, size=(380, 2)), rng.normal(1.4, 2.0, size=(20, 2))])
    return X, np.concatenate([np.zeros(380), np.ones(20)])


def split_half(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 50/50 train/validation split of class-blocked data."""
    tr, va = [], []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        tr.append(idx[:len(idx) // 2])
        va.append(idx[len(idx) // 2:])
    tr, va = np.concatenate(tr), np.concatenate(va)
    return X[tr], y[tr], X[va], y[va]


# ---------------------------------------------------------------------------
# Standardizer and shared gradient-descent configuration
# ---------------------------------------------------------------------------

class Standardizer:
    """Column-wise z-score scaling (x - mean)/std; constant columns get scale 1."""

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "Standardizer":
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Standardizer needs a 2-D array, got shape {arr.shape}")
        std = arr.std(axis=0)
        self.mean_, self.scale_ = arr.mean(axis=0), np.where(std == 0.0, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Standardizer is not fitted yet; call fit() first")
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != self.mean_.shape[0]:
            raise ValueError(f"expected shape (n, {self.mean_.shape[0]}), got {arr.shape}")
        return (arr - self.mean_) / self.scale_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform in one call."""
        return self.fit(X).transform(X)


@dataclass
class GDConfig:
    """Gradient-descent hyperparameters.

    batch_size None = full-batch descent (the card's dw = 2/n X^T(Xw - y));
    shuffle matters only for mini-batches (the card's shuffling pitfall).
    """

    learning_rate: float = 0.1
    epochs: int = 100
    batch_size: int | None = None
    shuffle: bool = True
    seed: int = SEED


# ---------------------------------------------------------------------------
# Base model: shared validation with informative errors (DRY)
# ---------------------------------------------------------------------------

class _BaseScratchModel:
    """Shared input validation and parameter storage for both models."""

    def __init__(self) -> None:
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0
        self.n_features_in_: int | None = None
        self.loss_history_: list[float] = []
        self.diverged_: bool = False

    @staticmethod
    def _coerce_X(X) -> np.ndarray:
        """Validate features: 2-D, numeric, finite; return float64."""
        arr = np.asarray(X)
        if arr.ndim == 1:
            raise ValueError(f"X must be 2-D (n_samples, n_features), got 1-D shape "
                             f"{arr.shape}; wrap single-feature data with X.reshape(-1, 1)")
        if arr.ndim != 2:
            raise ValueError(f"X must be 2-D (n_samples, n_features), got {arr.ndim}-D shape {arr.shape}")
        if not (np.issubdtype(arr.dtype, np.number) or arr.dtype == np.bool_):
            raise TypeError(f"X must contain numbers, got dtype {arr.dtype!r}; "
                            f"convert with np.asarray(X, dtype=float)")
        arr = arr.astype(np.float64, copy=False)
        if arr.shape[0] == 0:
            raise ValueError("X has 0 rows; need at least one sample to fit")
        if arr.size and not np.all(np.isfinite(arr)):
            raise ValueError("X contains NaN or infinite values; clean or impute first")
        return arr

    @staticmethod
    def _validate_y(y, n_samples: int, binary: bool = False) -> np.ndarray:
        """Validate targets: 1-D, numeric, finite, matching length (0/1 if binary)."""
        arr = np.asarray(y)
        if arr.dtype == np.bool_:
            arr = arr.astype(np.float64)
        if arr.ndim != 1:
            raise ValueError(f"y must be 1-D (n_samples,), got shape {arr.shape}")
        if not np.issubdtype(arr.dtype, np.number):
            raise TypeError(f"y must contain numbers, got dtype {arr.dtype!r} "
                            f"(strings cannot be regression targets)")
        arr = arr.astype(np.float64, copy=False)
        if arr.shape[0] != n_samples:
            raise ValueError(f"X and y disagree: X has {n_samples} rows, y has {arr.shape[0]}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("y contains NaN or infinite values")
        if binary and not np.all(np.isin(np.unique(arr), (0.0, 1.0))):
            raise ValueError(f"logistic regression needs binary labels 0/1, got "
                             f"{sorted(np.unique(arr).tolist())[:6]}")
        return arr


# ---------------------------------------------------------------------------
# Linear regression from scratch
# ---------------------------------------------------------------------------

class LinearRegressionScratch(_BaseScratchModel):
    """Linear regression y ~ X @ w + b, fitted two ways.

    Closed form (normal equation) w = (X^T X)^(-1) X^T y computed via
    np.linalg.pinv: SVD-based, safe when X^T X is singular (collinearity),
    where it returns the minimum-norm least-squares solution. Gradient descent
    on MSE with dw = 2/n X^T(Xw + b - y), db = 2/n sum(Xw + b - y).
    """

    def fit_closed_form(self, X, y) -> "LinearRegressionScratch":
        """Solve the normal equation in one shot via pinv."""
        Xa = self._coerce_X(X)
        ya = self._validate_y(y, Xa.shape[0])
        Xb = np.hstack([Xa, np.ones((Xa.shape[0], 1))])  # bias column of ones
        self.rank_deficient_ = bool(np.linalg.matrix_rank(Xb) < Xb.shape[1])
        w_ext = np.linalg.pinv(Xb) @ ya
        self.weights, self.bias = w_ext[:-1], float(w_ext[-1])
        self.n_features_in_, self.loss_history_ = Xa.shape[1], []
        return self

    def fit_gradient_descent(self, X, y, config: GDConfig | None = None) -> "LinearRegressionScratch":
        """Fit by full-batch or mini-batch gradient descent on the MSE loss."""
        cfg = config or GDConfig()
        Xa = self._coerce_X(X)
        ya = self._validate_y(y, Xa.shape[0])
        n, d = Xa.shape
        rng, w, b = np.random.default_rng(cfg.seed), np.zeros(d), 0.0
        batch, self.loss_history_, self.diverged_ = cfg.batch_size or n, [], False
        for epoch in range(cfg.epochs):
            order = rng.permutation(n) if cfg.shuffle else np.arange(n)
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                Xb, yb, m = Xa[idx], ya[idx], len(idx)
                err = Xb @ w + b - yb
                w = w - cfg.learning_rate * (2.0 / m) * (Xb.T @ err)
                b = b - cfg.learning_rate * (2.0 / m) * float(err.sum())
            epoch_loss = mse(ya, Xa @ w + b)
            self.loss_history_.append(epoch_loss)
            if not np.isfinite(epoch_loss) or epoch_loss > 1e12:
                self.diverged_ = True
                print(f"  [note] gradient descent diverged at epoch {epoch} (loss {epoch_loss:.3e});"
                      f" learning rate too large for this feature scale")
                break
        self.weights, self.bias, self.n_features_in_ = w, float(b), d
        return self

    def predict(self, X) -> np.ndarray:
        """Predict y for new data."""
        if self.weights is None:
            raise RuntimeError("LinearRegressionScratch is not fitted yet; call "
                               "fit_closed_form() or fit_gradient_descent() first")
        Xa = self._coerce_X(X)
        if Xa.shape[1] != self.weights.shape[0]:
            raise ValueError(f"model was fitted with {self.weights.shape[0]} feature(s) "
                             f"per row, got {Xa.shape[1]}")
        return Xa @ self.weights + self.bias


# ---------------------------------------------------------------------------
# Logistic regression from scratch
# ---------------------------------------------------------------------------

class LogisticRegressionScratch(_BaseScratchModel):
    """Logistic regression: p = sigmoid(X @ w + b) trained on log-space BCE.

    Gradient dw = X^T(p - y)/n, db = mean(p - y). predict() thresholds the
    predicted probability at 0.5; the decision boundary is where p = 0.5
    (equivalently where the raw score z = 0).
    """

    def decision_function(self, X) -> np.ndarray:
        """Raw linear scores z = X @ w + b, before the sigmoid."""
        if self.weights is None:
            raise RuntimeError("LogisticRegressionScratch is not fitted yet; call fit() first")
        Xa = self._coerce_X(X)
        if Xa.shape[1] != self.weights.shape[0]:
            raise ValueError(f"model was fitted with {self.weights.shape[0]} feature(s) "
                             f"per row, got {Xa.shape[1]}")
        return Xa @ self.weights + self.bias

    def predict_proba(self, X) -> np.ndarray:
        """Predicted probability of class 1."""
        return sigmoid_stable(self.decision_function(X))

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        """Class labels: 1 when the predicted probability >= threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)

    def fit(self, X, y, config: GDConfig | None = None, X_val=None, y_val=None):
        """Train by gradient descent; optionally track validation loss."""
        cfg = config or GDConfig()
        Xa = self._coerce_X(X)
        ya = self._validate_y(y, Xa.shape[0], binary=True)
        n, d = Xa.shape
        rng, w, b = np.random.default_rng(cfg.seed), np.zeros(d), 0.0
        batch = cfg.batch_size or n
        self.loss_history_, self.weight_norm_history_ = [], []
        self.val_loss_history_: list[float] | None = [] if X_val is not None else None
        self.diverged_ = False
        for epoch in range(cfg.epochs):
            order = rng.permutation(n) if cfg.shuffle else np.arange(n)
            for start in range(0, n, batch):
                idx = order[start:start + batch]
                Xb, yb, m = Xa[idx], ya[idx], len(idx)
                err = (sigmoid_stable(Xb @ w + b) - yb) / m
                w = w - cfg.learning_rate * (Xb.T @ err)
                b = b - cfg.learning_rate * float(err.sum())
            self.loss_history_.append(bce_from_logits(Xa @ w + b, ya))
            self.weight_norm_history_.append(float(np.linalg.norm(w)))
            if X_val is not None:
                zva = self._coerce_X(X_val) @ w + b
                self.val_loss_history_.append(
                    bce_from_logits(zva, self._validate_y(y_val, zva.shape[0], binary=True)))
            if not np.isfinite(self.loss_history_[-1]) or self.loss_history_[-1] > 1e12:
                self.diverged_ = True
                print(f"  [note] gradient descent diverged at epoch {epoch}")
                break
        self.weights, self.bias, self.n_features_in_ = w, float(b), d
        return self


# ---------------------------------------------------------------------------
# SCENARIO 1 - linear regression happy path
# ---------------------------------------------------------------------------

@dataclass
class LinearScenario:
    """Closed form vs gradient descent vs scikit-learn on synthetic data."""

    n_train: int = 160
    n_val: int = 40
    seed: int = SEED

    def run(self) -> dict:
        set_global_seed(self.seed)
        section("SCENARIO 1 - LINEAR REGRESSION: closed form vs gradient descent vs sklearn")
        X, y = make_linear_data(self.n_train + self.n_val, self.seed)
        X_tr, y_tr = X[:self.n_train], y[:self.n_train]
        X_va, y_va = X[self.n_train:], y[self.n_train:]
        closed = LinearRegressionScratch().fit_closed_form(X_tr, y_tr)
        skl = SkLinearRegression().fit(X_tr, y_tr)
        d_slope = abs(float(closed.weights[0]) - float(skl.coef_[0]))
        d_int = abs(closed.bias - float(skl.intercept_))
        check("closed form matches sklearn slope (< 1e-6)", d_slope < 1e-6, f"|diff| = {d_slope:.2e}")
        check("closed form matches sklearn intercept (< 1e-6)", d_int < 1e-6, f"|diff| = {d_int:.2e}")
        # Gradient descent on standardized features, then map back to raw units.
        std = Standardizer().fit(X_tr)
        gd = LinearRegressionScratch().fit_gradient_descent(
            std.transform(X_tr), y_tr, GDConfig(learning_rate=0.1, epochs=120))
        w_raw = float(gd.weights[0]) / float(std.scale_[0])
        b_raw = gd.bias - float(gd.weights[0]) * float(std.mean_[0]) / float(std.scale_[0])
        check("GD matches closed-form slope (< 1e-4)", abs(w_raw - float(closed.weights[0])) < 1e-4,
              f"GD slope = {w_raw:.6f}")
        check("GD matches closed-form intercept (< 1e-4)", abs(b_raw - closed.bias) < 1e-4,
              f"GD intercept = {b_raw:.6f}")
        pred_va = closed.predict(X_va)
        val_mse, val_r2 = mse(y_va, pred_va), r2(y_va, pred_va)
        check("scratch MSE equals sklearn MSE", abs(val_mse - sk_mean_squared_error(y_va, pred_va)) < 1e-9)
        check("scratch R^2 equals sklearn R^2", abs(val_r2 - sk_r2_score(y_va, pred_va)) < 1e-9)
        print(f"  closed form:       slope = {float(closed.weights[0]):.6f}, intercept = {closed.bias:.6f}")
        print(f"  gradient descent:  slope = {w_raw:.6f}, intercept = {b_raw:.6f}")
        print(f"  scikit-learn:      slope = {float(skl.coef_[0]):.6f}, intercept = {float(skl.intercept_):.6f}")
        print(f"  validation MSE = {val_mse:.4f}   validation R^2 = {val_r2:.4f}")
        print(f"  interpretation: each extra unit of x raises the prediction by "
              f"{float(closed.weights[0]):.3f} (true slope is 3.0)")
        fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
        ax.scatter(X_tr[:, 0], y_tr, s=20, alpha=0.7, color="tab:blue", label="training data")
        xs = np.linspace(0.0, 10.0, 50)
        ax.plot(xs, closed.predict(xs.reshape(-1, 1)), color="tab:red", lw=2,
                label="closed form (normal equation)")
        ax.plot(xs, skl.predict(xs.reshape(-1, 1)), color="black", ls="--", lw=1.5, label="scikit-learn")
        ax.plot(xs, w_raw * xs + b_raw, color="tab:green", ls=":", lw=2.5, label="gradient descent")
        ax.set_xlabel("feature x")
        ax.set_ylabel("target y")
        ax.set_title("MATH-022: three linear fits, one answer (curves overlap)")
        ax.legend()
        save_fig(fig, FIG1_NAME)
        return {"loss": gd.loss_history_, "optimal_train_loss": mse(y_tr, closed.predict(X_tr))}


# ---------------------------------------------------------------------------
# SCENARIO 2 - logistic regression happy path
# ---------------------------------------------------------------------------

@dataclass
class LogisticScenario:
    """From-scratch logistic regression vs sklearn on a 2-class dataset."""

    n_total: int = 300
    seed: int = SEED

    def run(self) -> dict:
        set_global_seed(self.seed)
        section("SCENARIO 2 - LOGISTIC REGRESSION: from scratch vs sklearn")
        X, y = make_blobs_data(self.n_total, self.seed)
        X_tr, y_tr, X_va, y_va = split_half(X, y)
        std = Standardizer().fit(X_tr)
        Z_tr, Z_va = std.transform(X_tr), std.transform(X_va)
        model = LogisticRegressionScratch().fit(
            Z_tr, y_tr, GDConfig(learning_rate=1.0, epochs=800), X_val=Z_va, y_val=y_va)
        # penalty=None disables sklearn's default L2 so the comparison is fair.
        skl = SkLogisticRegression(penalty=None, max_iter=5000, tol=1e-10).fit(Z_tr, y_tr)
        w_diff = float(np.max(np.abs(model.weights - skl.coef_[0])))
        b_diff = abs(model.bias - float(skl.intercept_[0]))
        check("scratch vs sklearn weights agree (< 1e-3)", w_diff < 1e-3, f"max |diff| = {w_diff:.2e}")
        check("scratch vs sklearn bias agrees (< 1e-3)", b_diff < 1e-3, f"|diff| = {b_diff:.2e}")
        pred_scr = model.predict(Z_va)
        acc_scr, acc_skl = accuracy(y_va, pred_scr), sk_accuracy_score(y_va, skl.predict(Z_va))
        cm = confusion(y_va, pred_scr)
        check("scratch vs sklearn validation accuracy match", acc_scr == acc_skl,
              f"scratch = {acc_scr:.4f}, sklearn = {acc_skl:.4f}")
        check("scratch confusion matrix equals sklearn's",
              np.array_equal(cm, sk_confusion_matrix(y_va, skl.predict(Z_va))))
        check("scratch accuracy metric equals sklearn's", acc_scr == sk_accuracy_score(y_va, pred_scr))
        print(f"  validation accuracy = {acc_scr:.4f}")
        print("  confusion matrix (validation):\n" + format_confusion(cm))
        print("  predicted probability vs class label (threshold 0.5):")
        z_va, p_va = model.decision_function(Z_va), model.predict_proba(Z_va)
        for i in range(6):
            print(f"    score z = {z_va[i]:+7.3f} -> p(class 1) = {p_va[i]:.4f} "
                  f"-> label {int(p_va[i] >= 0.5)}   (true label {int(y_va[i])})")
        # Coefficients back in original units: odds multiply by e^w per unit.
        w_raw = model.weights / std.scale_
        b_raw = model.bias - float(np.sum(model.weights * std.mean_ / std.scale_))
        print("  coefficients in original units (odds ratio e^w per unit):")
        for j, wj in enumerate(w_raw):
            print(f"    feature {j + 1}: w = {wj:+.3f} -> odds x {float(np.exp(wj)):.3f}")
        print(f"    intercept = {b_raw:+.3f} (log-odds of class 1 at x = 0)")
        # The card's shuffling pitfall, demonstrated on class-blocked mini-batches.
        shuf = LogisticRegressionScratch().fit(
            Z_tr, y_tr, GDConfig(learning_rate=0.2, epochs=80, batch_size=32, shuffle=True))
        nos = LogisticRegressionScratch().fit(
            Z_tr, y_tr, GDConfig(learning_rate=0.2, epochs=80, batch_size=32, shuffle=False))
        print(f"  mini-batch pitfall (batch_size=32, lr=0.2, class-blocked data): "
              f"shuffled final train loss = {shuf.loss_history_[-1]:.5f}, "
              f"unshuffled = {nos.loss_history_[-1]:.5f}")
        print("  (unshuffled batches are single-class here, so each update pushes one way)")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
        mask = y == 0
        ax1.scatter(X[mask, 0], X[mask, 1], s=18, alpha=0.7, color="tab:blue", label="class 0")
        ax1.scatter(X[~mask, 0], X[~mask, 1], s=18, alpha=0.7, color="tab:orange",
                    marker="s", label="class 1")
        xg = np.linspace(X[:, 0].min() - 1, X[:, 0].max() + 1, 50)
        ax1.plot(xg, -(b_raw + w_raw[0] * xg) / w_raw[1], color="black", lw=2,
                 label="decision boundary (p = 0.5)")
        ax1.set_xlabel("feature 1")
        ax1.set_ylabel("feature 2")
        ax1.set_title("Logistic decision boundary in original units")
        ax1.legend()
        order = np.argsort(z_va)
        ax2.scatter(np.arange(len(order)), p_va[order], s=20,
                    c=np.where(y_va[order] == 1, "tab:orange", "tab:blue"))
        ax2.axhline(0.5, color="black", ls="--", lw=1.5, label="threshold 0.5")
        ax2.set_xlabel("validation samples (sorted by score)")
        ax2.set_ylabel("predicted probability of class 1")
        ax2.set_title("Predicted probability vs class label")
        ax2.legend()
        save_fig(fig, FIG3_NAME)
        return {"train_loss": model.loss_history_, "val_loss": model.val_loss_history_}


# ---------------------------------------------------------------------------
# SCENARIO 3 - why we standardize features before fitting
# ---------------------------------------------------------------------------

@dataclass
class ScalingScenario:
    """Same data, same learning rate: scaled converges, unscaled explodes."""

    n: int = 240
    seed: int = SEED

    def run(self) -> dict:
        set_global_seed(self.seed)
        section("SCENARIO 3 - FEATURE STANDARDIZATION: the difference it makes")
        X, y = make_scaling_data(self.n, self.seed)
        X_tr, y_tr = X[:200], y[:200]
        optimum = LinearRegressionScratch().fit_closed_form(X_tr, y_tr)
        opt_mse = mse(y_tr, optimum.predict(X_tr))
        std = Standardizer().fit(X_tr)
        scaled = LinearRegressionScratch().fit_gradient_descent(
            std.transform(X_tr), y_tr, GDConfig(learning_rate=0.05, epochs=400))
        unscaled = LinearRegressionScratch().fit_gradient_descent(
            X_tr, y_tr, GDConfig(learning_rate=0.05, epochs=400))
        tiny = LinearRegressionScratch().fit_gradient_descent(
            X_tr, y_tr, GDConfig(learning_rate=1e-5, epochs=2000))
        print(f"  feature scales: std(x1) = {X_tr[:, 0].std():.2f}, "
              f"std(x2) = {X_tr[:, 1].std():.2f} (a factor of ~100 apart)")
        print(f"  closed-form optimal training MSE (noise floor) = {opt_mse:.4f}")
        print(f"  same learning rate 0.05 for both fits:")
        print(f"    standardized: converged, final train MSE = {scaled.loss_history_[-1]:.4f}")
        print(f"    raw features: diverged after {len(unscaled.loss_history_)} epochs")
        print(f"  tiny learning rate 1e-5 'fixes' the explosion but not the problem:")
        print(f"    raw features after 2000 epochs: train MSE = {tiny.loss_history_[-1]:.4f} "
              f"({tiny.loss_history_[-1] / opt_mse:.1f}x the optimum)")
        check("unscaled GD diverged with the shared learning rate", unscaled.diverged_)
        check("scaled GD converged near the noise floor (< 2x optimum)",
              scaled.loss_history_[-1] < 2.0 * opt_mse, f"final = {scaled.loss_history_[-1]:.4f}")
        return {"scaled": scaled.loss_history_, "tiny": tiny.loss_history_, "optimum": opt_mse}


def save_loss_curves_figure(linear: dict, logistic: dict, scaling: dict) -> None:
    """Figure 2: loss curves for linear, logistic and the scaling failure."""
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.2), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.ravel()
    ax1.plot(linear["loss"], color="tab:blue", label="gradient descent")
    ax1.axhline(linear["optimal_train_loss"], color="tab:red", ls="--", label="closed-form optimum")
    ax1.set_yscale("log")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("training MSE")
    ax1.set_title("Linear: GD reaches the closed-form optimum")
    ax1.legend()
    ax2.plot(logistic["train_loss"], color="tab:blue", label="training loss")
    ax2.plot(logistic["val_loss"], color="tab:orange", label="validation loss")
    ax2.set_yscale("log")
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("binary cross-entropy")
    ax2.set_title("Logistic: train vs validation loss")
    ax2.legend()
    ax3.plot(scaling["scaled"], color="tab:blue", label="standardized features")
    ax3.plot(scaling["tiny"], color="tab:red", label="raw features (same lr)")
    ax3.set_yscale("log")
    ax3.set_xlabel("epoch")
    ax3.set_ylabel("training MSE")
    ax3.set_title("Same learning rate: converge vs crawl/explode")
    ax3.legend()
    ax4.plot(scaling["scaled"], color="tab:blue", label="standardized (lr 0.05)")
    ax4.plot(scaling["tiny"], color="tab:red", label="raw features (lr shrunk to 1e-5)")
    ax4.axhline(scaling["optimum"], color="black", ls="--", lw=1, label="closed-form optimum")
    ax4.set_yscale("log")
    ax4.set_xlabel("epoch")
    ax4.set_ylabel("training MSE")
    ax4.set_title("A tiny learning rate only turns explosion into a crawl")
    ax4.legend()
    save_fig(fig, FIG2_NAME)


# ---------------------------------------------------------------------------
# SCENARIO 4 - edge cases and failure modes from the card
# ---------------------------------------------------------------------------

class EdgeCaseShowcase:
    """Each method demonstrates one failure mode called out by the card."""

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed

    def perfect_separation(self) -> None:
        """Logistic weights diverge when the classes are perfectly separable."""
        set_global_seed(self.seed)
        section("EDGE CASE 4a - PERFECT SEPARATION: logistic weights diverge")
        X, y = make_separable_data(200, self.seed)
        std = Standardizer().fit(X)
        model = LogisticRegressionScratch().fit(
            std.transform(X), y, GDConfig(learning_rate=0.5, epochs=3000))
        print("  epoch | weight norm ||w|| | training loss (BCE)")
        for e in (0, 999, 1999, 2999):
            print(f"  {e:5d} | {model.weight_norm_history_[e]:17.4f} | "
                  f"{model.loss_history_[e]:.6f}")
        print("  cross-entropy has NO finite minimizer on separable data: every epoch")
        print("  buys more confidence, so the weights keep growing. This is why sklearn's")
        print("  LogisticRegression applies L2 regularization by default.")
        check("loss fell below 0.1 while the weight norm kept growing",
              model.loss_history_[-1] < 0.1
              and model.weight_norm_history_[-1] > model.weight_norm_history_[-1000],
              f"final loss = {model.loss_history_[-1]:.2e}, "
              f"final ||w|| = {model.weight_norm_history_[-1]:.3f}")
        # Numerical stability: the same loss computed three ways.
        z, y_obs = np.array([40.0, 200.0]), np.array([0.0, 1.0])
        p = sigmoid_stable(z)
        print(f"\n  numerical stability at extreme logits (z = [40, 200], y = [0, 1]):")
        print(f"    sigmoid(z) in float64   = {p.tolist()} (saturated to exactly 1.0)")
        print(f"    naive -log(1 - p)      = {bce_naive(p, y_obs, eps=0.0)}")
        print(f"    clipped at 1e-15       = {bce_naive(p, y_obs):.4f} (finite but badly wrong)")
        print(f"    log-space softplus     = {bce_from_logits(z, y_obs):.4f} (exact)")
        print("    conclusion: compute losses from logits, never from saturated p")
        # Figure 4: the weight norm and loss over epochs.
        fig, ax = plt.subplots(figsize=(7.5, 5.0), constrained_layout=True)
        epochs = np.arange(len(model.weight_norm_history_))
        l1, = ax.plot(epochs, model.weight_norm_history_, color="tab:blue", label="weight norm ||w||")
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.set_ylabel("weight norm ||w||")
        axb = ax.twinx()
        l2, = axb.plot(epochs, model.loss_history_, color="tab:orange", label="training loss (BCE)")
        axb.set_yscale("log")
        axb.set_ylabel("training loss (binary cross-entropy)")
        ax.set_title("Perfect separation: no finite optimum, weights grow forever")
        ax.legend(handles=[l1, l2], loc="center right")
        save_fig(fig, FIG4_NAME)

    def collinear_features(self) -> None:
        """Singular X^T X: pinv handles it, but not all solutions agree later."""
        set_global_seed(self.seed)
        section("EDGE CASE 4b - COLLINEAR FEATURES: singular X^T X")
        rng = np.random.default_rng(self.seed)
        x1, x2 = rng.uniform(-2.0, 2.0, 80), rng.uniform(-2.0, 2.0, 80)
        X = np.column_stack([x1, x2, x1 + x2])  # third column is an exact combination
        y = 2.0 * x1 - 1.0 * x2 + 1.5 + rng.normal(0.0, 0.3, 80)
        model = LinearRegressionScratch().fit_closed_form(X, y)
        Xb = np.hstack([X, np.ones((80, 1))])
        print(f"  rank([X, 1]) = {np.linalg.matrix_rank(Xb)} of {Xb.shape[1]} columns, "
              f"cond(X^T X) = {float(np.linalg.cond(Xb.T @ Xb)):.2e} "
              f"(float64 'singular' is above ~1e16)")
        print(f"  rank deficiency detected by the model: {model.rank_deficient_}")
        print("  X^T X is singular, so (X^T X)^(-1) does not exist; np.linalg.pinv")
        print("  returns the minimum-norm least-squares solution via the SVD.")
        skl = SkLinearRegression().fit(X, y)
        check("pinv solution matches sklearn predictions (< 1e-6)",
              float(np.max(np.abs(model.predict(X) - skl.predict(X)))) < 1e-6,
              f"max |diff| = {float(np.max(np.abs(model.predict(X) - skl.predict(X)))):.2e}")
        check("pinv coefficients match sklearn (< 1e-5)",
              float(np.max(np.abs(model.weights - skl.coef_))) < 1e-5,
              f"max |diff| = {float(np.max(np.abs(model.weights - skl.coef_))):.2e}")
        # Infinitely many parameter vectors fit this data equally well; show one.
        w_ext = np.concatenate([model.weights, [model.bias]])
        w_alt = w_ext + 5.0 * np.array([1.0, 1.0, -1.0, 0.0])  # Xb @ direction == 0
        train_gap = float(np.max(np.abs(Xb @ w_ext - Xb @ w_alt)))
        check("alternative exact solution agrees on training data (< 1e-8)",
              train_gap < 1e-8, f"max |diff| = {train_gap:.2e}")
        breaking = np.array([[1.0, 2.0, 5.0]])  # x3 != x1 + x2 breaks the pattern
        p1 = float(breaking @ w_ext[:3] + w_ext[3])
        p2 = float(breaking @ w_alt[:3] + w_alt[3])
        print(f"  a second exact solution fits training data identically but predicts "
              f"{p2:.3f} instead of {p1:.3f} on the new row [1, 2, 5]")
        print(f"  pinv picked the SMALLER-norm solution: ||w|| = "
              f"{float(np.linalg.norm(w_ext[:3])):.3f} vs "
              f"{float(np.linalg.norm(w_alt[:3])):.3f}: collinearity hides risk")

    def extrapolation(self) -> None:
        """Far outside the training range, a linear fit silently extrapolates."""
        set_global_seed(self.seed)
        section("EDGE CASE 4c - EXTRAPOLATING FAR OUTSIDE THE TRAINING RANGE")
        rng = np.random.default_rng(self.seed)
        x = rng.uniform(0.0, 10.0, size=(120, 1))
        true = 2.0 + 1.5 * x[:, 0] - 0.08 * x[:, 0] ** 2  # gently curved truth
        y = true + rng.normal(0.0, 1.0, 120)
        model = LinearRegressionScratch().fit_closed_form(x, y)
        train_pred = model.predict(x)
        train_rmse = float(np.sqrt(np.mean((train_pred - y) ** 2)))
        print(f"  trained on x in [0, 10] where the curve is only gently bent:")
        print(f"  training R^2 = {r2(y, train_pred):.4f} (looks great), "
              f"training RMSE = {train_rmse:.3f}")
        print("      x | linear prediction | true value | error")
        for xv in (15.0, 50.0, 100.0):
            pred = float(model.predict(np.array([[xv]]))[0])
            truth = 2.0 + 1.5 * xv - 0.08 * xv * xv
            print(f"  {xv:6.1f} | {pred:17.2f} | {truth:10.2f} | {abs(pred - truth):7.2f}")
        err100 = abs(float(model.predict(np.array([[100.0]]))[0]) - (2.0 + 150.0 - 800.0))
        check("error at x=100 exceeds 10x the training residual", err100 > 10 * train_rmse,
              f"{err100:.1f} vs {10 * train_rmse:.2f}")
        print("  the model extrapolates without complaint; the ASSUMPTION of")
        print("  linearity is what breaks, and only you can notice it.")

    def class_imbalance(self) -> None:
        """95/5 imbalance makes accuracy look great while the model is trivial."""
        set_global_seed(self.seed)
        section("EDGE CASE 4d - CLASS IMBALANCE: accuracy lies")
        X, y = make_imbalanced_data(self.seed)
        Z = Standardizer().fit_transform(X)
        model = LogisticRegressionScratch().fit(Z, y, GDConfig(learning_rate=1.0, epochs=600))
        pred = model.predict(Z)
        acc, bacc = accuracy(y, pred), balanced_accuracy(y, pred)
        baseline = accuracy(y, np.zeros_like(y))
        print("  data: 380 rows of class 0 vs 20 rows of class 1 (heavily overlapping)")
        print("  confusion matrix:\n" + format_confusion(confusion(y, pred)))
        print(f"  accuracy          = {acc:.4f}   <- looks like a good model")
        print(f"  balanced accuracy = {bacc:.4f}   <- tells the real story")
        print(f"  'always class 0' baseline accuracy = {baseline:.4f}")
        print("  the model scores almost exactly like the trivial baseline, so")
        print("  accuracy alone cannot tell competence from coin-flipping here.")
        fixed = SkLogisticRegression(class_weight="balanced").fit(Z, y)
        print(f"  remedy: sklearn class_weight='balanced' -> balanced accuracy "
              f"{sk_balanced_accuracy(y, fixed.predict(Z)):.4f} "
              f"(accuracy {sk_accuracy_score(y, fixed.predict(Z)):.4f})")
        print("  other remedies: move the 0.5 threshold, use PR curves, resample.")
        check("majority baseline accuracy is exactly 0.95", abs(baseline - 0.95) < 1e-12)

    def invalid_inputs(self) -> None:
        """Wrong shapes and non-numeric data raise informative errors."""
        set_global_seed(self.seed)
        section("EDGE CASE 4e - NON-NUMERIC TARGETS AND WRONG SHAPES")
        lin, log = LinearRegressionScratch(), LogisticRegressionScratch()
        cases = [
            ("1-D X passed to linear fit", ValueError,
             lambda: lin.fit_closed_form(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))),
            ("string targets", TypeError,
             lambda: lin.fit_closed_form([[1.0, 2.0], [3.0, 4.0]], ["low", "high"])),
            ("NaN inside X", ValueError,
             lambda: lin.fit_closed_form([[1.0, 2.0], [3.0, np.nan]], [1.0, 2.0])),
            ("X and y length mismatch", ValueError,
             lambda: lin.fit_closed_form([[1.0, 2.0], [3.0, 4.0]], [1.0, 2.0, 3.0])),
            ("non-binary labels for logistic", ValueError,
             lambda: log.fit([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], [0, 1, 2])),
            ("3-D X", ValueError,
             lambda: lin.fit_closed_form(np.zeros((2, 2, 2)), [1.0, 2.0])),
            ("predict before fit", RuntimeError, lambda: lin.predict([[1.0, 2.0]])),
        ]
        all_ok = True
        for name, expected, call in cases:
            try:
                call()
                print(f"  {name}: NO ERROR RAISED (unexpected)")
                all_ok = False
            except expected as exc:
                print(f"  {name}: raised {type(exc).__name__}: {str(exc).splitlines()[0]}")
            except Exception as exc:
                print(f"  {name}: raised WRONG type {type(exc).__name__}: {exc}")
                all_ok = False
        check("all 7 invalid-input demos raised the expected error type", all_ok)


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------

def eli5_walkthrough() -> None:
    """Narrate both models on toy numbers, as if to a 5-year-old."""
    set_global_seed()
    section("ELI5 WALKTHROUGH - a line for numbers, a chance for yes/no")
    print("PART A - drawing the best straight line through dots (linear regression)")
    print("  Imagine sticky dots on a wall. We want one straight stick through the")
    print("  middle of them. 'Best' means missing every dot as little as possible,")
    print("  on average, squared (big misses hurt a lot).")
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([2.9, 4.7, 6.6, 9.2, 10.8])
    w, b, n = 0.0, 0.0, x.size
    for step in range(1, 5):
        pred = w * x + b
        print(f"  step {step}: slope = {w:6.3f}, intercept = {b:6.3f} -> "
              f"average squared miss = {float(np.mean((pred - y) ** 2)):8.3f}")
        print("          nudge the stick downhill (that nudge IS the gradient)")
        dw = 2.0 / n * float(x @ (pred - y))
        db = 2.0 / n * float(np.sum(pred - y))
        w, b = w - 0.02 * dw, b - 0.02 * db
    print(f"  after 4 nudges the average squared miss is "
          f"{float(np.mean((w * x + b - y) ** 2)):.3f}; keep nudging and it keeps")
    print("  shrinking. That is all training is: many tiny nudges.")
    exact = LinearRegressionScratch().fit_closed_form(x.reshape(-1, 1), y)
    print(f"  the one-shot formula (the normal equation) skips the nudging:")
    print(f"      slope = {float(exact.weights[0]):.3f}, intercept = {exact.bias:.3f}")
    print("  gradient descent arrives at the same stick; the formula jumps there.\n")
    print("PART B - turning a score into a chance (logistic regression)")
    print("  a sigmoid squashes any number into a chance between 0 and 1:")
    print("  chance = 1 / (1 + e^(-z))")
    for z in (-4.0, -1.0, 0.0, 1.0, 4.0):
        p = float(sigmoid_stable(np.array([z]))[0])
        print(f"  score z = {z:5.1f}  ->  chance = {p:.4f}  ->  we say "
              f"{'YES' if p >= 0.5 else 'NO'}")
    print("  the line makes the score, the sigmoid makes the chance, and 0.5 is the")
    print("  'flip a coin' line. That coin line is the decision boundary in figure 3.")


# ---------------------------------------------------------------------------
# Exercise solutions (section 10)
# ---------------------------------------------------------------------------

@dataclass
class Exercise1Solution:
    """Logistic regression in NumPy: verify the gradients, match sklearn.

    Part (a) audits dw = X^T (p - y)/n, db = mean(p - y) with central
    differences at a random parameter point. Part (b) trains the model and
    matches its held-out accuracy against sklearn with penalty=None.
    """

    n_total: int = 120
    seed: int = SEED

    def run(self) -> None:
        set_global_seed(self.seed)
        section("EXERCISE 1 SOLUTION - verify logistic gradients + sklearn match")
        X, y = make_blobs_data(self.n_total, self.seed)
        X_tr, y_tr, X_va, y_va = split_half(X, y)
        std = Standardizer().fit(X_tr)
        Z_tr, Z_va = std.transform(X_tr), std.transform(X_va)
        rng = np.random.default_rng(self.seed)
        gc = gradient_check_logistic(Z_tr, y_tr, rng.normal(0.0, 1.0, size=Z_tr.shape[1]),
                                     float(rng.normal(0.0, 1.0)))
        print("  parameter | analytic gradient | numeric (central diff)")
        names = [f"w[{j}]" for j in range(Z_tr.shape[1])] + ["b"]
        for name, a, num in zip(names, gc["analytic"], gc["numeric"]):
            print(f"  {name:>9} | {a:+17.8f} | {num:+17.8f}")
        check("gradient check agrees (< 1e-6)", gc["max_diff"] < 1e-6,
              f"max |diff| = {gc['max_diff']:.2e}")
        # Small training set -> thin band of points near the boundary -> small
        # Hessian eigenvalue -> slow GD tail (rate 1 - lr*lambda_min per epoch),
        # so we train 4000 epochs and check agreement to two decimals.
        model = LogisticRegressionScratch().fit(Z_tr, y_tr, GDConfig(learning_rate=1.0, epochs=4000))
        skl = SkLogisticRegression(penalty=None, max_iter=5000, tol=1e-10).fit(Z_tr, y_tr)
        acc_scr, acc_skl = accuracy(y_va, model.predict(Z_va)), sk_accuracy_score(y_va, skl.predict(Z_va))
        w_gap = float(np.max(np.abs(model.weights - skl.coef_[0])))
        check("scratch vs sklearn weights agree (< 0.02)", w_gap < 0.02, f"max |diff| = {w_gap:.2e}")
        check("scratch vs sklearn validation accuracy match", acc_scr == acc_skl,
              f"scratch = {acc_scr:.4f}, sklearn = {acc_skl:.4f}")


@dataclass
class Exercise2Solution:
    """The same logistic model in PyTorch, compared with the NumPy one.

    A zero-initialized torch.nn.Linear(2, 1) in float64, trained by SGD on
    BCEWithLogitsLoss with the same learning rate and epochs, performs the
    identical updates as the NumPy loop - one via autograd, one by hand.
    """

    n_total: int = 240
    epochs: int = 800
    learning_rate: float = 1.0
    seed: int = SEED

    def run(self) -> None:
        set_global_seed(self.seed)
        section("EXERCISE 2 SOLUTION - NumPy vs PyTorch logistic regression")
        if not TORCH_AVAILABLE:
            print("  torch is not importable in this environment; skipping (see section 3).")
            return
        X, y = make_blobs_data(self.n_total, self.seed)
        X_tr, y_tr, X_va, y_va = split_half(X, y)
        std = Standardizer().fit(X_tr)
        Z_tr, Z_va = std.transform(X_tr), std.transform(X_va)
        np_model = LogisticRegressionScratch().fit(
            Z_tr, y_tr, GDConfig(learning_rate=self.learning_rate, epochs=self.epochs))
        torch.manual_seed(self.seed)
        torch.set_num_threads(1)  # deterministic and fastest for tiny data
        layer = torch.nn.Linear(Z_tr.shape[1], 1, dtype=torch.float64)
        torch.nn.init.zeros_(layer.weight)  # same starting point as NumPy
        torch.nn.init.zeros_(layer.bias)
        opt = torch.optim.SGD(layer.parameters(), lr=self.learning_rate)
        loss_fn = torch.nn.BCEWithLogitsLoss()  # log-space, like bce_from_logits
        X_t = torch.as_tensor(Z_tr, dtype=torch.float64)
        y_t = torch.as_tensor(y_tr, dtype=torch.float64).reshape(-1, 1)
        X_v = torch.as_tensor(Z_va, dtype=torch.float64)
        history: list[float] = []
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = loss_fn(layer(X_t), y_t)
            loss.backward()
            opt.step()
            with torch.no_grad():  # record post-update loss, like the NumPy loop
                history.append(float(loss_fn(layer(X_t), y_t).item()))
        w_t = layer.weight.detach().numpy().ravel()
        b_t = float(layer.bias.item())
        acc_t = accuracy(y_va, (torch.sigmoid(layer(X_v)).detach().numpy().ravel() >= 0.5).astype(int))
        print("  epoch | NumPy BCE | PyTorch BCE")
        for e in (99, 399, self.epochs - 1):
            print(f"  {e:5d} | {np_model.loss_history_[e]:9.6f} | {history[e]:9.6f}")
        print(f"  final weights: NumPy {np_model.weights.tolist()} vs PyTorch {w_t.tolist()}")
        acc_np = accuracy(y_va, np_model.predict(Z_va))
        w_diff = float(np.max(np.abs(np_model.weights - w_t)))
        check("PyTorch weights match NumPy (< 1e-6)", w_diff < 1e-6, f"max |diff| = {w_diff:.2e}")
        check("PyTorch bias matches NumPy (< 1e-6)", abs(np_model.bias - b_t) < 1e-6,
              f"|diff| = {abs(np_model.bias - b_t):.2e}")
        check("final losses match (< 1e-6)",
              abs(np_model.loss_history_[-1] - history[-1]) < 1e-6,
              f"|diff| = {abs(np_model.loss_history_[-1] - history[-1]):.2e}")
        check("validation accuracy matches", acc_t == acc_np,
              f"NumPy = {acc_np:.4f}, PyTorch = {acc_t:.4f}")
        print("  autograd is the chain rule applied automatically: same math,")
        print("  same loop, no hand-derived gradient needed.")


@dataclass
class Exercise3Solution:
    """Closed form vs gradient descent for linear regression + scaling cost.

    Part (a) fits both on 3-feature synthetic data and converts the
    standardized gradient-descent coefficients back to raw units before
    comparing. Part (b) counts epochs needed to come within 2% of the
    closed-form training MSE, scaled vs unscaled.
    """

    n: int = 150
    seed: int = SEED

    def run(self) -> None:
        set_global_seed(self.seed)
        section("EXERCISE 3 SOLUTION - closed form vs gradient descent")
        X, y = make_linear_data_multi(self.n, self.seed)
        closed = LinearRegressionScratch().fit_closed_form(X, y)
        std = Standardizer().fit(X)
        gd = LinearRegressionScratch().fit_gradient_descent(
            std.transform(X), y, GDConfig(learning_rate=0.5, epochs=200))
        w_raw = gd.weights / std.scale_
        b_raw = gd.bias - float(np.sum(gd.weights * std.mean_ / std.scale_))
        print("  parameter |   closed form | gradient descent (de-standardized)")
        for j in range(X.shape[1]):
            print(f"      w[{j}]   | {float(closed.weights[j]):13.6f} | {float(w_raw[j]):13.6f}")
        print(f"      b      | {closed.bias:13.6f} | {b_raw:13.6f}")
        d_w, d_b = float(np.max(np.abs(closed.weights - w_raw))), abs(closed.bias - b_raw)
        check("parameters agree to < 1e-4", max(d_w, d_b) < 1e-4,
              f"max |dw| = {d_w:.2e}, |db| = {d_b:.2e}")
        pred_diff = float(np.max(np.abs(closed.predict(X) - (X @ w_raw + b_raw))))
        check("predictions agree to < 1e-6", pred_diff < 1e-6, f"max |diff| = {pred_diff:.2e}")
        print("\n  epochs needed to reach within 2% of the optimal training MSE:")
        X2, y2 = make_scaling_data(200, self.seed)
        optimum = LinearRegressionScratch().fit_closed_form(X2, y2)
        target = mse(y2, optimum.predict(X2)) * 1.02
        scaled = LinearRegressionScratch().fit_gradient_descent(
            Standardizer().fit_transform(X2), y2, GDConfig(learning_rate=0.05, epochs=400))
        unscaled = LinearRegressionScratch().fit_gradient_descent(
            X2, y2, GDConfig(learning_rate=1e-5, epochs=3000))

        def epochs_to_target(history: list[float]) -> int | None:
            return next((i + 1 for i, loss in enumerate(history) if loss <= target), None)

        e_scaled, e_unscaled = epochs_to_target(scaled.loss_history_), epochs_to_target(unscaled.loss_history_)
        print(f"    standardized features: {e_scaled} epochs (final MSE "
              f"{scaled.loss_history_[-1]:.4f})")
        if e_unscaled is None:
            print(f"    raw features: NOT reached in 3000 epochs (final MSE "
                  f"{unscaled.loss_history_[-1]:.4f} vs target {target:.4f})")
        else:
            print(f"    raw features: {e_unscaled} epochs (final MSE "
                  f"{unscaled.loss_history_[-1]:.4f})")
        check("scaled fit reached the target; unscaled did not (within 3000 epochs)",
              e_scaled is not None and e_unscaled is None)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    """Run every scenario, the ELI5 walkthrough and all exercise solutions."""
    set_global_seed()
    section("MATH-022 - LINEAR AND LOGISTIC REGRESSION FROM SCRATCH")
    print(f"  environment: numpy {np.__version__}, torch "
          f"{torch.__version__ if TORCH_AVAILABLE else 'not importable'}; seed = {SEED}")
    linear = LinearScenario().run()
    logistic = LogisticScenario().run()
    scaling = ScalingScenario().run()
    save_loss_curves_figure(linear, logistic, scaling)
    edge = EdgeCaseShowcase()
    edge.perfect_separation()
    edge.collinear_features()
    edge.extrapolation()
    edge.class_imbalance()
    edge.invalid_inputs()
    eli5_walkthrough()
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()
    section("SUMMARY")
    passed = sum(1 for _, ok in _CHECKS if ok)
    print(f"  {passed}/{len(_CHECKS)} automated checks passed.")
    if passed != len(_CHECKS):
        for name, ok in _CHECKS:
            if not ok:
                print(f"  FAILED: {name}")
        sys.exit(1)
    print("  all scenarios and exercises completed; figures are in figures/.")
    print("  run the module again: every number is identical (seed 42).")


if __name__ == "__main__":
    main()
