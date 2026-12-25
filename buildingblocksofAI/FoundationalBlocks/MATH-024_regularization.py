"""MATH-024 | Regularization: L1, L2, and Dropout Intuition
===========================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained learning module (numpy + matplotlib only) for card MATH-024 of a
37-card AI curriculum. It builds ONE from-scratch trainer, reuses it everywhere,
and demonstrates L1/L2 penalties, dropout with inverted scaling, weight decay
equivalence, early stopping, and the train-vs-validation generalization gap.

Run standalone:  python3 MATH-024_regularization.py   (exit 0, < 120 s, CPU only)

1. Concept Summary (ELI5)
-------------------------
Imagine you are studying for a quiz by memorizing last year's answer sheet: you
would ace last year's quiz and fail the new one. That is overfitting - a model
that fits its training data perfectly but guesses badly on new data.
Regularization is a set of study rules that stop the memorization. L2
regularization gently turns every "dial" (weight) down a little, so no single
pattern is followed too aggressively. L1 regularization switches some dials all
the way off, so the model keeps only the truly useful patterns. Dropout makes
the model practice with random helpers sent home each round, so it cannot rely
on any single teammate and must learn several ways to answer. Early stopping
simply says: quit studying the moment practice quizzes stop improving. All four
rules trade a little training perfection for much better guessing on new data.

2. Use Cases
------------
Seven use cases, each tied to this card's content (about 200-250 words each).

Use case 1 - Preventing overfitting on small datasets.
Small datasets are the classic setting where overfitting appears. With only a few
dozen examples, a flexible network can memorize every training point, noise
included, and still fail on new data. Regularization is the standard
countermeasure because it constrains the model's effective capacity instead of
demanding more data. The working loop is always the same: train a baseline with
no penalty, record training and validation error, and check whether the
validation curve diverges from the training curve. Adding an L2 penalty (a term
lambda * sum(w^2) in the loss) shrinks every weight toward zero, which smooths
the fitted function and usually narrows the train-versus-validation gap. Adding
an L1 penalty (lambda * sum(|w|)) instead pushes unhelpful weights all the way
to zero, which regularizes and simultaneously performs feature selection.
Dropout attacks the same problem from another angle by randomly zeroing
activations during training, so no single connection can be trusted blindly.
This module demonstrates the full workflow on a synthetic regression with 30
heavily correlated features and only 50 training samples, exactly the regime
where an unregularized network reaches near-zero training error while
validation error stays high. The printed metric table and the loss-curve figure
show the generalization gap closing as each technique is switched on. The same
loop - watch both curves, then tune the penalty strength on validation data -
is what you would repeat on any real small dataset before shipping a model.

Use case 2 - Stabilizing fine-tuning.
Fine-tuning a pretrained model on a small domain dataset is the most common
place where regularization quietly saves the run. The pretrained weights already
encode useful structure, and a high learning rate on a small target set can
drag them far away from their good initialization, a failure mode often called
catastrophic drift. Weight decay counters this by pulling every weight back
toward zero on every optimizer step, so the model adapts to the new data
without forgetting what it knew. In code this is one line: the optimizer is
constructed with a weight_decay argument (as in torch.optim.AdamW, named in the
card) instead of editing the loss by hand. This module shows the underlying
arithmetic - for plain gradient descent, an L2 term in the loss and
multiplicative weight decay are literally the same update - so the two options
stop being magic words. A modest dropout rate (for example 0.1 on the
fine-tuning head, mirroring the nn.Dropout(p=0.1) used in transformer blocks)
adds further protection by preventing co-adapted features. Early stopping on
validation loss is the final safety net: training halts when the fine-tuned
model stops improving, before it starts memorizing the small target set. The
card's best practice applies directly: monitor both losses, tune the strength
on validation data, and always report the regularization settings together with
the results, because a fine-tuned model is unreproducible without them.

Use case 3 - Improving generalization of small models.
Small models are not automatically safe from overfitting. Even a one-hidden-
layer network, like the one trained from scratch in this module, can chase
noise when features are correlated and labels are noisy. The card states the
scaling rule explicitly: small models on large data need less regularization,
while large models on small data need more. For a small model, L2 is usually
the first tool because it shrinks weights smoothly and keeps every feature
contributing a little, which preserves the simple function shape you chose
the small model for. L1 is the tool when you suspect most features are
useless, because it switches irrelevant inputs off entirely and leaves a
compact model behind. Dropout is less common in tiny models but useful when
the model must be robust to missing or noisy inputs, since it trains the
network to answer correctly with random parts of itself disabled. The module's
lambda sweep demonstrates the trade-off numerically: as the penalty grows,
training error rises first while validation error keeps improving, then both
rise together once the model can no longer even fit the training set. Reading
that U-shaped validation curve - and picking the lambda at its minimum - is
the practical skill this card trains. The from-scratch trainer exists
precisely so you can watch this trade-off number by number instead of
trusting a library default.

Use case 4 - Feature selection via L1 sparsity.
L1 regularization doubles as an automatic feature selector. Because the
penalty is proportional to the absolute value of each weight, gradient descent
with an L1 term pushes small weights to exactly zero instead of merely making
them small, so features that do not help prediction get switched off. On the
sparse synthetic problem in this module - 30 candidate features of which only 3
truly matter - the L1 fit leaves most first-layer weights at zero, and
counting the surviving features recovers roughly the true support. That is
attractive whenever interpretability matters: a sparse model can be read as a
shortlist of the inputs that actually drive the outcome, for example in credit
scoring or medical risk screening. The histograms produced by Exercise 1 make
the mechanism visible: under L1 the weight distribution piles up in a sharp
spike at zero, while under L2 the same model keeps a narrow but continuous
bell of small weights. Two cautions from the card apply. First, when features
are highly correlated, L1 tends to pick one of them arbitrarily and zero the
others, so the shortlist is not unique. Second, L1 is not always compatible
with adaptive optimizers, whose per-parameter scaling distorts the penalty;
software such as AdamW therefore implements L2-style weight decay instead.
Always validate the selected features on held-out data before trusting them
as an explanation.

Use case 5 - Dropout for redundant representations.
Dropout regularizes by removing, at random, some of the information flowing
through the network during each training step. A layer output that would
normally pass every activation forward instead has each activation zeroed
with probability p, and the survivors are scaled by 1/(1-p) so the expected
magnitude stays constant - the inverted-dropout trick this module implements
by hand. The network therefore cannot build one fragile path that depends on a
specific neuron; it learns redundant representations, several of which can
each answer correctly on their own. The card's principle says this approximates
training an ensemble of thinner subnetworks that share weights, which is why
a single dropout network often generalizes like an ensemble. In practice
rates between 0.1 and 0.5 are typical, with the classic nn.Dropout(p=0.1)
inside transformer blocks at the low end. The cost is slower convergence,
because every step sees a randomly crippled network - a limitation the card
names explicitly. The discipline that makes dropout safe is mode switching:
dropout is active only in training mode, and evaluation or generation runs in
eval mode with all activations restored and no rescaling needed, thanks to the
inverted scaling done during training. The module's exercise demonstrates both
sides - deterministic, stable predictions in eval mode, and visibly wrong,
jittering predictions when dropout is accidentally left on at inference, which
is one of the card's named failure signals.

Use case 6 - Diagnosing and tuning with validation curves.
You cannot tune regularization by staring at training loss; the whole point is
the gap between training and validation error, so the curves are the tool.
The card lists the generalization gap and stability as its evaluation
criteria, and this module prints both for every configuration. The diagnostic
loop is: fit, plot training and validation error against epochs, and classify
the result. Both errors high means underfitting; training error low while
validation error is much higher means overfitting; both low and close means
the capacity and the data are matched. A lambda sweep turns that diagnosis
into a decision: refit across a grid of penalty strengths and watch validation
error trace a U shape. Tiny lambda changes almost nothing; the sweet spot sits
near the bottom of the U; huge lambda crushes the weights and even training
error explodes upward, the underfitting regime this module reproduces on
purpose. The sweep figure marks the best lambda with a vertical line so the
choice is visible at a glance. Two rules keep the tuning honest: choose lambda
on validation data, never on the test set, and re-check stability across
seeds, because a lucky seed can fake a good gap. Finally, report the chosen
settings with the results - the card's control - so others can reproduce the
curve, not just the number.

Use case 7 - Early stopping and disciplined evaluation workflow.
Early stopping is regularization that costs no math at all: you simply stop
training when validation loss stops improving. A patience parameter defines
how many epochs without improvement to tolerate before halting, and the serious
implementation also restores the best weights seen so far, which this module's
trainer does. It works because model capacity grows implicitly with training
time - the longer gradient descent runs, the more the network can specialize
into the training set's noise. Stopping early freezes the model at the point
of best generalization, which the module demonstrates with a long
unregularized run whose validation loss first falls, then rises as
memorization sets in. It combines cleanly with the other techniques: early
stopping decides when, penalties and dropout decide how much. In production
training loops, checkpoints written at the best validation epoch give you
early stopping for free. The same workflow guards the evaluation itself.
Switch the model to eval mode before any measurement so dropout is disabled
and predictions are deterministic; run the scoring twice as a cheap
self-check, as the module's exercise does. The card's failure signal -
dropout still active during evaluation - is exactly the bug this habit
catches. And when publishing results, report the stopping epoch, the
patience, and all penalty strengths next to the metrics, because a number
without its regularization story does not generalize.

3. Assumptions
--------------
- Environment: Python 3.12, numpy 2.x, matplotlib 3.9 (Agg backend), CPU-only,
  no network access at run time; total runtime ~7 s on the reference machine.
- Reproducibility: seed 42 fixed at import and in main(); every model owns two
  numpy Generator streams (weights: seed, dropout masks: seed + 1), so each
  fit is reproducible regardless of call order; reruns print identical numbers.
- Interpretations of the card (stated, not silent):
  1. The card names PyTorch/AdamW as tools; per the from-scratch requirement
     this module implements the same SEMANTICS in numpy and mirrors the
     train()/eval() mode API. AdamW's decoupled decay, and the caution that L1
     is not always compatible with adaptive optimizers, are discussed in
     printed notes only.
  2. Penalties apply to the weight matrices W1 and W2 only; biases are free.
  3. "Same fitted model" in the histogram demo means same architecture, data
     and optimization protocol - only the penalty type differs.
  4. "Huge lambda" is lambda = 50 with lr = 0.01 on standardized targets: the
     per-step shrink factor 1 - 2*lr*lambda is exactly 0, the weights collapse
     to 0 and train MSE -> 1.0 (variance of the standardized target): the
     model degenerates to predicting the mean - underfitting, not overfitting.
  5. L1 zeros come from plain subgradient descent (np.sign); both exact-zero
     and near-zero (|w| < 1e-3) counts are reported.
  6. scikit-learn is unused: a central finite-difference gradient check
     establishes correctness instead of a library cross-check.
- Data format: 2-D float64 matrices (n_samples, n_features), 1-D targets,
  standardized with train-split statistics.

4. Source Datasets
------------------
Both datasets are synthetic, generated by this module, license CC0, fixed seed
42. Generation code: make_overfit_regression() / make_sparse_regression() in
the "Synthetic datasets" section of this file.
- overfit-regression: 100 samples (50 train / 50 validation), 30 features:
  features 0-3 informative, features 4-29 noisy clones (0.8 * informative +
  0.6 * noise, correlation ~0.8) - the regime where an unregularized network
  overfits. Target: linear map of the 4 informative features + Gaussian noise
  (sd 3.0). Schema: X_train (50, 30), y_train (50,), X_val (50, 30), y_val (50,).
- sparse-regression: 120 samples (80 train / 40 validation), 30 independent
  Gaussian features; only features 0-2 are informative (true coefficients
  4.0, -3.0, 2.5) plus noise (sd 0.8) - the classic L1 feature-selection
  problem. Schema: X_train (80, 30), y_train (80,), X_val (40, 30), y_val (40,).
  X and y are standardized with TRAIN-split statistics (no validation
  leakage), which makes "predicting the mean" equal to MSE ~ 1.0.

5. Working Code
---------------
- RegConfig: validated settings container (l1/l2 lambda, input and hidden
  dropout with optional column restriction, early-stop patience, seeds).
- RegularizedMLP: the ONE from-scratch numpy trainer reused by every scenario
  and exercise (DRY). One hidden ReLU layer + linear output; L1/L2 penalty in
  the loss AND its gradient; inverted dropout on the input and/or hidden
  layer; train()/eval() modes; patience-based early stopping with best-weight
  restore; divergence guard; strict input validation.
- make_overfit_regression / make_sparse_regression: seed-42 dataset builders.
- ScenarioOverfitBaseline (happy path): baseline overfit -> add L2 -> add
  dropout, gap table, figures 1-2.
- ScenarioPenaltyMath: loss decomposition, finite-difference gradient check,
  L2-in-loss vs multiplicative weight-decay equivalence.
- ScenarioEdgeCases (failure modes): huge-lambda underfit, L1-vs-L2 confusion
  table, dropout on a single feature vs all layers, invalid inputs raising
  ValueError/TypeError/RuntimeError on purpose.
- ScenarioEarlyStopping: patience-based halt + best-weight restore, figure 6.
- Exercise1/2/3Solution: the section-9 exercises fully implemented (figures
  3, 4, 5); eli5_walkthrough / main: narrated demo and driver.

6. ELI5 Code Walkthrough
------------------------
eli5_walkthrough() (main() calls it) narrates on a 14-point toy dataset, in
plain words: what overfitting is, how the L2 rule shrinks every weight dial,
how the L1 rule parks useless dials at zero, what dropout does during
practice vs game day, and why early stopping quits in time - printing the
real computed errors and dial sizes at each step.

7. Visualization
----------------
Saved next to this file in ./figures/ at dpi=120:
- MATH024_fig1_dataset_overview.png       the correlated 30-feature dataset
- MATH024_fig2_overfit_vs_regularized.png train/val curves: none vs L2 vs dropout
- MATH024_fig3_weight_histograms.png      weight histograms: none vs L1 vs L2
- MATH024_fig4_dropout_eval_modes.png     eval mode (deterministic) vs dropout left ON
- MATH024_fig5_lambda_sweep.png           train/val MSE across the lambda grid
- MATH024_fig6_early_stopping.png         early stopping on a long unregularized run

8. Expected Outcomes
--------------------
Reference run (seed 42, deterministic; tolerances cover only cross-platform
float variation).
- Scenario 1: no-reg train MSE ~0.000 (memorizes the 50 points), val MSE
  ~0.52, gap ~0.52, val R2 even negative; weight norm 5.9. L2 (lambda 0.03):
  train ~0.02, val ~0.37, weight norm 1.8. Dropout (p 0.4/0.4): train ~0.11,
  val ~0.19, gap ~0.08 - the best generalization of the three.
- Scenario 2: gradient check max |diff| ~1e-11 (PASS, threshold 1e-5);
  L2-vs-weight-decay one-step max |diff| ~1e-17 (machine precision).
- Scenario 3: lambda=50 -> weight norm 0.0000 and train MSE 1.000 (predicting
  the mean: underfitting); L1 vs L2 at equal lambda: ~327 vs ~10 near-zero
  weights; single-feature dropout leaves the gap ~0.54 while network-wide
  dropout shrinks it to ~0.08; invalid settings/inputs raise clear errors.
- Scenario 4: early stopping halts at epoch 163 of 2500 (best epoch 13);
  restored weights give val MSE ~0.37 vs ~0.52 for the full run.
- Exercise 1: near-zero weights ~323 of 496 under L1 vs ~10 under L2;
  features kept (first-layer row L1 > 0.1) collapse under L1 while L2 keeps
  nearly all 30 - feature selection.
- Exercise 2: eval-mode predict() twice -> bit-identical (True), train-mode
  twice -> False; E[dropout output] matches eval output to ~2% over 400
  passes (inverted scaling); dropout left ON degrades val MSE (~0.30 vs ~0.19).
- Exercise 3: val MSE traces a U over lambda in [1e-4, 10]; best lambda = 1
  (val MSE ~0.17); at lambda = 10 train MSE ~1.00 (underfit end).

9. Exercises
------------
Exercise 1 (L1 vs L2 weight histograms): on the sparse dataset, fit the same
network three times - no penalty, L1, L2 - with identical settings, then
compare the three weight histograms. Hint: use RegularizedMLP.weight_vector()
with a shared bin range; count weights with |w| < 1e-3 and features whose
first-layer row has L1 norm below 0.1.
Exercise 2 (dropout train/eval behaviour): train with dropout, then score
the validation set twice in eval mode and twice with the mode accidentally
left on train. Hint: np.array_equal tells you whether two prediction arrays
are bit-identical; compute val MSE both ways and compare.
Exercise 3 (lambda sweep): sweep l2_lambda over 10**linspace(-4, 1, 11),
record train/val MSE, plot both against lambda on a log axis, and pick the
best. Hint: watch the far right of the sweep - high train error there means
underfitting from too much regularization, not overfitting.

10. Exercise Solutions
----------------------
Implemented in this same file (per request) as documented dataclasses with a
run() method: Exercise1Solution (figure 3), Exercise2Solution (figure 4),
Exercise3Solution (figure 5). main() runs all three after the scenarios and
prints their results.
"""

# ---------------------------------------------------------------------------
# MATH-024 | Regularization: L1, L2, and Dropout Intuition
# 
# Purpose: self-contained learning module; numpy + matplotlib only.
#          Runs standalone: python3 MATH-024_regularization.py
#          Saves all figures to ./figures/ next to this file.
# ---------------------------------------------------------------------------

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless backend: must be set before importing pyplot
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    """Print a clear section header for the console report."""
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save a figure into ./figures at dpi=120 and close it."""
    path = FIG_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  [figure saved] {path}")
    return path


# ---------------------------------------------------------------------------
# Synthetic datasets (seed 42, generated by this module, CC0)
# ---------------------------------------------------------------------------

@dataclass
class Dataset:
    """A train/validation split with provenance metadata."""

    name: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    seed: int
    note: str

    def describe(self) -> None:
        """Print the dataset schema so the reader knows what is being fitted."""
        print(f"  dataset : {self.name}")
        print(f"  shapes  : X_train {self.X_train.shape}, y_train {self.y_train.shape}, "
              f"X_val {self.X_val.shape}, y_val {self.y_val.shape}")
        print(f"  seed    : {self.seed} | {self.note}")


def _standardize_split(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Standardize X and y with TRAIN statistics only (no validation leakage).

    Standardization makes gradient descent stable and puts "predicting the
    mean" at MSE ~ 1.0, which the underfitting demos rely on.
    """
    mu_x, sd_x = X_train.mean(axis=0), X_train.std(axis=0)
    sd_x = np.where(sd_x < 1e-12, 1.0, sd_x)  # guard against constant columns
    mu_y, sd_y = float(y_train.mean()), float(y_train.std())
    if sd_y < 1e-12:
        raise ValueError("constant target; refusing to standardize")
    return (
        (X_train - mu_x) / sd_x,
        (y_train - mu_y) / sd_y,
        (X_val - mu_x) / sd_x,
        (y_val - mu_y) / sd_y,
    )


def make_overfit_regression(seed: int = SEED) -> Dataset:
    """Many-correlated-features regression where an unregularized model overfits.

    100 samples, 30 features: features 0-3 informative, features 4-29 noisy
    clones of the informative ones (correlation ~0.8). 50/50 train/val split.
    """
    rng = np.random.default_rng(seed)
    n, d, n_inf = 100, 30, 4
    X = rng.normal(size=(n, d))
    for j in range(n_inf, d):  # clones make the feature block heavily correlated
        X[:, j] = 0.8 * X[:, j % n_inf] + 0.6 * rng.normal(size=n)
    w_true = np.array([3.0, -2.5, 2.0, -1.5])
    y = X[:, :n_inf] @ w_true + 3.0 * rng.normal(size=n)
    n_train = 50
    Xtr, ytr, Xva, yva = _standardize_split(
        X[:n_train], y[:n_train], X[n_train:], y[n_train:]
    )
    return Dataset(
        name="overfit-regression (30 correlated features, 50/50 split)",
        X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, seed=seed,
        note="synthetic, generated by this module (CC0); 4 informative features, 26 clones",
    )


def make_sparse_regression(seed: int = SEED) -> Dataset:
    """Sparse regression: only 3 of 30 independent features truly matter.

    120 samples, 80/40 train/val split. The classic setting for L1 sparsity.
    """
    rng = np.random.default_rng(seed)
    n, d = 120, 30
    X = rng.normal(size=(n, d))
    w_true = np.zeros(d)
    w_true[:3] = [4.0, -3.0, 2.5]
    y = X @ w_true + 0.8 * rng.normal(size=n)
    n_train = 80
    Xtr, ytr, Xva, yva = _standardize_split(
        X[:n_train], y[:n_train], X[n_train:], y[n_train:]
    )
    return Dataset(
        name="sparse-regression (30 features, only 3 informative, 80/40 split)",
        X_train=Xtr, y_train=ytr, X_val=Xva, y_val=yva, seed=seed,
        note="synthetic, generated by this module (CC0); true coefficients 4.0, -3.0, 2.5",
    )


# ---------------------------------------------------------------------------
# The one from-scratch trainer (numpy), reused by every scenario and exercise
# ---------------------------------------------------------------------------

@dataclass
class RegConfig:
    """Validated settings for RegularizedMLP (all defaults = no regularization).

    l1_lambda / l2_lambda: penalty strengths added to the loss as
        l1_lambda * sum(|w|) and l2_lambda * sum(w^2) over weight matrices.
    input_dropout_p / hidden_dropout_p: dropout rates for the input features
        and the hidden layer; inverted dropout (scale by 1/(1-p)) is applied
        during training so evaluation needs no rescaling.
    input_dropout_columns: restrict input dropout to specific feature columns
        (None = all columns); used by the single-feature-dropout edge case.
    early_stop_patience: stop when validation MSE has not improved for this
        many epochs (0 disables); the best weights are then restored.
    seed: weight-init seed; the dropout mask stream uses seed + 1 so both
        streams are reproducible independently.
    """

    hidden: int = 32
    lr: float = 0.05
    epochs: int = 800
    l1_lambda: float = 0.0
    l2_lambda: float = 0.0
    input_dropout_p: float = 0.0
    hidden_dropout_p: float = 0.0
    input_dropout_columns: tuple[int, ...] | None = None
    early_stop_patience: int = 0
    seed: int = SEED

    def __post_init__(self) -> None:
        """Reject nonsense settings early with informative errors."""
        for name in ("lr", "l1_lambda", "l2_lambda", "input_dropout_p", "hidden_dropout_p"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number, got {type(value).__name__}")
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
        if self.lr <= 0:
            raise ValueError(f"learning rate must be positive, got lr={self.lr}")
        if self.epochs < 1 or isinstance(self.epochs, bool) or not isinstance(self.epochs, int):
            raise ValueError(f"epochs must be a positive integer, got {self.epochs}")
        if self.l1_lambda < 0 or self.l2_lambda < 0:
            raise ValueError("penalty strengths must be non-negative")
        for name in ("input_dropout_p", "hidden_dropout_p"):
            if not 0 <= getattr(self, name) < 1:
                raise ValueError(
                    f"{name} must be in [0, 1); p=1 would zero every activation "
                    f"and the 1/(1-p) scaling would divide by zero"
                )
        if self.early_stop_patience < 0:
            raise ValueError("early_stop_patience must be non-negative")
        if self.input_dropout_columns is not None:
            for c in self.input_dropout_columns:
                if isinstance(c, bool) or not isinstance(c, int):
                    raise TypeError(f"dropout columns must be integers, got {c!r}")


class RegularizedMLP:
    """A tiny numpy regression network with L1, L2, dropout and early stopping.

    Architecture: input -> hidden (ReLU) -> linear output. Training is
    full-batch gradient descent; the L1/L2 penalties are added to the loss AND
    their gradients (l1 * sign(w), 2 * l2 * w) to the update. Dropout follows
    the inverted scheme: during training, kept activations are scaled by
    1/(1-p) so the expected forward pass equals the eval-mode pass, and eval
    mode applies no dropout at all. The train()/eval() API mirrors the
    PyTorch semantics named in the card.
    """

    def __init__(self, n_features: int, config: RegConfig) -> None:
        """Build weight matrices; nothing is fitted yet."""
        if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 1:
            raise ValueError(f"n_features must be a positive integer, got {n_features!r}")
        if config.input_dropout_columns is not None:
            for c in config.input_dropout_columns:
                if not 0 <= c < n_features:
                    raise ValueError(
                        f"dropout column {c} out of range for {n_features} features"
                    )
        self.cfg = config
        self.n_features = int(n_features)
        rng = np.random.default_rng(config.seed)
        # Small gaussian init keeps early gradients stable on standardized inputs.
        self.W1 = rng.normal(0.0, 1.0 / np.sqrt(n_features), (n_features, config.hidden))
        self.b1 = np.zeros(config.hidden)
        self.W2 = rng.normal(0.0, 1.0 / np.sqrt(config.hidden), (config.hidden, 1))
        self.b2 = np.zeros(1)
        self._drop_rng = np.random.default_rng(config.seed + 1)  # separate stream
        self.train_mode = True
        self.fitted = False
        self.diverged_ = False
        self.stopped_early_ = False
        self.best_epoch_ = 0
        self.best_val_mse_ = float("inf")
        self.history: dict[str, list[float]] = {"train_mse": [], "val_mse": []}

    # ---- mode switching (the PyTorch-style API the card refers to) ----

    def train(self) -> None:
        """Enable dropout (training mode)."""
        self.train_mode = True

    def eval(self) -> None:
        """Disable dropout (evaluation mode): deterministic forward passes."""
        self.train_mode = False

    # ---- input validation ----

    def _check_matrix(self, X: object, name: str) -> np.ndarray:
        try:
            A = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be numeric array-like data ({exc})") from exc
        if A.ndim != 2:
            raise ValueError(f"{name} must be 2-D (n_samples, n_features), got ndim={A.ndim}")
        if A.shape[1] != self.n_features:
            raise ValueError(f"{name} has {A.shape[1]} features, expected {self.n_features}")
        if not np.isfinite(A).all():
            raise ValueError(f"{name} contains NaN or infinite values")
        return A

    def _check_targets(self, y: object, n_expected: int, name: str) -> np.ndarray:
        try:
            v = np.asarray(y, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be numeric array-like data ({exc})") from exc
        if v.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got ndim={v.ndim}")
        if v.shape[0] != n_expected:
            raise ValueError(f"{name} has length {v.shape[0]}, expected {n_expected}")
        if not np.isfinite(v).all():
            raise ValueError(f"{name} contains NaN or infinite values")
        return v

    # ---- forward / backward with inverted dropout ----

    def _input_dropout_mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Inverted dropout mask for the input layer (columns configurable)."""
        n, d = shape
        p = self.cfg.input_dropout_p
        cols = range(d) if self.cfg.input_dropout_columns is None else self.cfg.input_dropout_columns
        mask = np.ones((n, d))
        for c in cols:
            keep = (self._drop_rng.random(n) >= p).astype(float)
            mask[:, c] = keep / (1.0 - p)  # survivors scaled so E[mask] = 1
        return mask

    def _hidden_dropout_mask(self, shape: tuple[int, int]) -> np.ndarray:
        """Inverted dropout mask for the hidden layer."""
        p = self.cfg.hidden_dropout_p
        keep = (self._drop_rng.random(shape) >= p).astype(float)
        return keep / (1.0 - p)

    def _forward(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """One forward pass; dropout applies only in training mode."""
        imask = np.ones(X.shape)
        if self.train_mode and self.cfg.input_dropout_p > 0.0:
            imask = self._input_dropout_mask(X.shape)
        Xuse = X * imask
        Z1 = Xuse @ self.W1 + self.b1
        H = np.maximum(Z1, 0.0)  # ReLU
        hmask = np.ones(H.shape)
        if self.train_mode and self.cfg.hidden_dropout_p > 0.0:
            hmask = self._hidden_dropout_mask(H.shape)
        Huse = H * hmask
        yhat = (Huse @ self.W2 + self.b2).ravel()
        return {"Xuse": Xuse, "Z1": Z1, "H": H, "Huse": Huse, "hmask": hmask, "yhat": yhat}

    def _backward(
        self, cache: dict[str, np.ndarray], y: np.ndarray, include_penalty: bool = True
    ) -> dict[str, np.ndarray]:
        """Gradients of the total loss; penalties hit weights only (not biases).

        include_penalty=False returns the pure data gradient, which the
        weight-decay equivalence demo needs.
        """
        n = y.shape[0]
        dy = (2.0 / n) * (cache["yhat"] - y)  # d(MSE)/d(prediction)
        dW2 = cache["Huse"].T @ dy[:, None]
        db2 = np.array([dy.sum()])
        dH = (dy[:, None] @ self.W2.T) * cache["hmask"]  # route through dropout mask
        dZ = dH * (cache["Z1"] > 0.0)  # ReLU gate
        dW1 = cache["Xuse"].T @ dZ
        db1 = dZ.sum(axis=0)
        if include_penalty:
            dW1 = dW1 + self.cfg.l1_lambda * np.sign(self.W1) + 2.0 * self.cfg.l2_lambda * self.W1
            dW2 = dW2 + self.cfg.l1_lambda * np.sign(self.W2) + 2.0 * self.cfg.l2_lambda * self.W2
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    # ---- public API ----

    def penalty_values(self) -> dict[str, float]:
        """Current L1 and L2 penalty contributions to the loss."""
        l1 = self.cfg.l1_lambda * (np.abs(self.W1).sum() + np.abs(self.W2).sum())
        l2 = self.cfg.l2_lambda * ((self.W1 ** 2).sum() + (self.W2 ** 2).sum())
        return {"l1_penalty": float(l1), "l2_penalty": float(l2)}

    def total_loss(self, X: object, y: object) -> float:
        """Data MSE + penalties, computed deterministically (dropout off)."""
        Xc = self._check_matrix(X, "X")
        yc = self._check_targets(y, Xc.shape[0], "y")
        prev = self.train_mode
        self.train_mode = False
        cache = self._forward(Xc)
        mse = float(np.mean((cache["yhat"] - yc) ** 2))
        self.train_mode = prev
        pen = self.penalty_values()
        return mse + pen["l1_penalty"] + pen["l2_penalty"]

    def fit(
        self, X_train: object, y_train: object,
        X_val: object | None = None, y_val: object | None = None,
    ) -> "RegularizedMLP":
        """Full-batch gradient descent; optionally early-stop on validation MSE."""
        Xtr = self._check_matrix(X_train, "X_train")
        ytr = self._check_targets(y_train, Xtr.shape[0], "y_train")
        if (X_val is None) != (y_val is None):
            raise ValueError("X_val and y_val must be provided together")
        has_val = X_val is not None
        if has_val:
            Xva = self._check_matrix(X_val, "X_val")
            yva = self._check_targets(y_val, Xva.shape[0], "y_val")
        elif self.cfg.early_stop_patience > 0:
            raise ValueError("early stopping needs validation data: pass X_val and y_val")
        self.history = {"train_mse": [], "val_mse": []}
        best_val, best_epoch, best_snapshot = float("inf"), 0, None
        for epoch in range(1, self.cfg.epochs + 1):
            self.train_mode = True  # dropout active only during the update
            grads = self._backward(self._forward(Xtr), ytr)
            self.W1 -= self.cfg.lr * grads["W1"]
            self.b1 -= self.cfg.lr * grads["b1"]
            self.W2 -= self.cfg.lr * grads["W2"]
            self.b2 -= self.cfg.lr * grads["b2"]
            if not (np.isfinite(self.W1).all() and np.isfinite(self.W2).all()):
                self.diverged_ = True  # e.g. learning rate far too large
                break
            self.train_mode = False  # deterministic scoring for the curves
            self.history["train_mse"].append(
                float(np.mean((self._forward(Xtr)["yhat"] - ytr) ** 2))
            )
            if has_val:
                va = float(np.mean((self._forward(Xva)["yhat"] - yva) ** 2))
                self.history["val_mse"].append(va)
                if va < best_val - 1e-12:
                    best_val, best_epoch = va, epoch
                    best_snapshot = (self.W1.copy(), self.b1.copy(),
                                     self.W2.copy(), self.b2.copy())
                elif self.cfg.early_stop_patience > 0 and (
                    epoch - best_epoch >= self.cfg.early_stop_patience
                ):
                    self.stopped_early_ = True
                    break
        if best_snapshot is not None and self.cfg.early_stop_patience > 0 and not self.diverged_:
            # Early stopping restores the best-seen weights, like a good trainer should.
            self.W1, self.b1, self.W2, self.b2 = best_snapshot
        self.best_val_mse_ = float(best_val)
        self.best_epoch_ = best_epoch
        self.fitted = True
        return self

    def predict(self, X: object) -> np.ndarray:
        """Predictions under the CURRENT mode (eval mode -> deterministic)."""
        if not self.fitted:
            raise RuntimeError("call fit() before predict()")
        return self._forward(self._check_matrix(X, "X"))["yhat"]

    def evaluate(self, X: object, y: object) -> dict[str, float]:
        """MSE / RMSE / R^2 of the current mode's predictions."""
        Xc = self._check_matrix(X, "X")
        yc = self._check_targets(y, Xc.shape[0], "y")
        yhat = self.predict(Xc)
        mse = float(np.mean((yhat - yc) ** 2))
        var = float(np.var(yc))
        return {"mse": mse, "rmse": float(np.sqrt(mse)),
                "r2": 1.0 - mse / var if var > 0 else 0.0}

    def weight_vector(self) -> np.ndarray:
        """All weights flattened (W1 then W2) - for the L1-vs-L2 histograms."""
        return np.concatenate([self.W1.ravel(), self.W2.ravel()])

    def feature_input_norms(self) -> np.ndarray:
        """L1 norm of each feature's incoming weights (feature importance)."""
        return np.abs(self.W1).sum(axis=1)


def finite_difference_gradient_check(
    model: RegularizedMLP, X: np.ndarray, y: np.ndarray,
    n_checks: int = 25, h: float = 1e-6,
) -> float:
    """Max |analytic - central finite-difference| gradient over random weights."""
    model.eval()
    grads = model._backward(model._forward(X), y)
    rng = np.random.default_rng(SEED)
    max_diff = 0.0
    for _ in range(n_checks):
        name = ("W1", "W2")[int(rng.integers(0, 2))]
        W = getattr(model, name)
        i = int(rng.integers(0, W.shape[0]))
        j = int(rng.integers(0, W.shape[1]))
        original = W[i, j]
        W[i, j] = original + h
        loss_plus = model.total_loss(X, y)
        W[i, j] = original - h
        loss_minus = model.total_loss(X, y)
        W[i, j] = original
        numeric = (loss_plus - loss_minus) / (2.0 * h)
        max_diff = max(max_diff, abs(numeric - grads[name][i, j]))
    return float(max_diff)


# ---------------------------------------------------------------------------
# Scenario 1 (happy path): baseline overfit -> add L2 -> add dropout
# ---------------------------------------------------------------------------

class ScenarioOverfitBaseline:
    """The card's workflow: train a baseline, add L2 weight decay, add dropout,
    and monitor the training and validation curves throughout."""

    def run(self) -> dict[str, dict[str, float]]:
        """Fit all three configurations and report train/val metrics + figures."""
        section("Scenario 1: overfitting baseline, then L2, then dropout")
        data = make_overfit_regression()
        data.describe()
        print("  gap = val MSE - train MSE; capacity is constrained, data is not changed.\n")
        settings = [
            ("no_reg", "No regularization",
             RegConfig(hidden=32, lr=0.05, epochs=1500)),
            ("l2", "L2 penalty (lambda=0.03)",
             RegConfig(hidden=32, lr=0.05, epochs=1500, l2_lambda=0.03)),
            ("dropout", "Dropout (p=0.4 input, p=0.4 hidden)",
             RegConfig(hidden=32, lr=0.05, epochs=2500,
                       input_dropout_p=0.4, hidden_dropout_p=0.4)),
        ]
        models: dict[str, RegularizedMLP] = {}
        results: dict[str, dict[str, float]] = {}
        print(f"  {'configuration':<36}{'train MSE':>10}{'val MSE':>10}{'gap':>9}{'val R2':>9}")
        for key, label, cfg in settings:
            model = RegularizedMLP(data.X_train.shape[1], cfg)
            model.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            model.eval()  # discipline: always switch mode before scoring
            tr = model.evaluate(data.X_train, data.y_train)
            va = model.evaluate(data.X_val, data.y_val)
            results[key] = {"train_mse": tr["mse"], "val_mse": va["mse"],
                            "gap": va["mse"] - tr["mse"], "val_r2": va["r2"]}
            models[key] = model
            print(f"  {label:<36}{tr['mse']:>10.3f}{va['mse']:>10.3f}"
                  f"{va['mse'] - tr['mse']:>9.3f}{va['r2']:>9.3f}")
        norm0 = float(np.linalg.norm(models["no_reg"].weight_vector()))
        norm2 = float(np.linalg.norm(models["l2"].weight_vector()))
        print(f"\n  weight norms: no-reg {norm0:.2f} -> L2 {norm2:.2f} "
              f"(L2 shrinks every weight toward zero)")
        print(f"  generalization gap: no-reg {results['no_reg']['gap']:.3f} -> "
              f"L2 {results['l2']['gap']:.3f} -> dropout {results['dropout']['gap']:.3f}")
        print("  -> same network, same data; only the regularization changed. The gap is")
        print("     the overfitting signal: regularization constrains capacity to close it.")
        self._figure_dataset(data)
        self._figure_curves(models, settings)
        return results

    def _figure_dataset(self, data: Dataset) -> None:
        """Figure 1: what the input data looks like (example input)."""
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        axes[0].scatter(data.X_train[:, 0], data.y_train, s=20, alpha=0.8, label="train")
        axes[0].scatter(data.X_val[:, 0], data.y_val, s=20, alpha=0.8,
                        marker="^", label="validation")
        axes[0].set_xlabel("feature 0 (informative, standardized)")
        axes[0].set_ylabel("target (standardized)")
        axes[0].set_title("Target vs one informative feature")
        axes[0].legend(loc="upper left")
        X_all = np.vstack([data.X_train, data.X_val])
        im = axes[1].imshow(np.corrcoef(X_all, rowvar=False),
                            cmap="coolwarm", vmin=-1.0, vmax=1.0)
        axes[1].set_xlabel("feature index")
        axes[1].set_ylabel("feature index")
        axes[1].set_title("Feature correlation (26 of 30 features are clones)")
        fig.colorbar(im, ax=axes[1], shrink=0.85, label="Pearson r")
        save_figure(fig, "MATH024_fig1_dataset_overview.png")

    def _figure_curves(
        self, models: dict[str, RegularizedMLP],
        settings: list[tuple[str, str, RegConfig]],
    ) -> None:
        """Figure 2: train/val loss curves for the three configurations."""
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
        for ax, (key, label, _cfg) in zip(axes, settings):
            hist = models[key].history
            ax.plot(hist["train_mse"], lw=1.6, label="train MSE")
            ax.plot(hist["val_mse"], lw=1.6, label="val MSE")
            ax.set_xlabel("epoch")
            ax.set_ylabel("mean squared error")
            ax.set_ylim(bottom=0.0)
            ax.set_title(f"{label}\nfinal train {hist['train_mse'][-1]:.3f} / "
                         f"val {hist['val_mse'][-1]:.3f}")
            ax.legend(loc="upper right")
        save_figure(fig, "MATH024_fig2_overfit_vs_regularized.png")


# ---------------------------------------------------------------------------
# Scenario 2: the penalty in the loss and its gradient; weight decay
# ---------------------------------------------------------------------------

class ScenarioPenaltyMath:
    """How the L1/L2 terms enter the loss and the gradient, verified numerically,
    plus the L2-vs-weight-decay equivalence the card refers to via AdamW."""

    def run(self) -> dict[str, float]:
        """Decompose the loss, gradient-check, and show the decay equivalence."""
        section("Scenario 2: penalty arithmetic in the loss and gradient")
        data = make_sparse_regression()
        model = RegularizedMLP(
            data.X_train.shape[1],
            RegConfig(hidden=8, lr=0.05, epochs=400, l1_lambda=0.005, l2_lambda=0.005),
        ).fit(data.X_train, data.y_train)
        model.eval()
        pen = model.penalty_values()
        mse = model.evaluate(data.X_train, data.y_train)["mse"]
        print("  loss = data_mse + l1_lambda*sum|w| + l2_lambda*sum(w^2)  (weights only)")
        print(f"  data MSE         : {mse:.6f}")
        print(f"  L1 penalty value : {pen['l1_penalty']:.6f}")
        print(f"  L2 penalty value : {pen['l2_penalty']:.6f}")
        print(f"  total loss       : {mse + pen['l1_penalty'] + pen['l2_penalty']:.6f}")
        print("  gradient gets l1*sign(w) and 2*l2*w added to the data gradient.")

        diff = finite_difference_gradient_check(model, data.X_val[:20], data.y_val[:20])
        verdict = "PASS" if diff < 1e-5 else "FAIL"
        print(f"\n  finite-difference vs analytic gradient: max |diff| = {diff:.2e} "
              f"({verdict}, threshold 1e-5)")

        # L2 in the loss vs multiplicative weight decay: identical for plain GD.
        decay_model = RegularizedMLP(
            data.X_train.shape[1],
            RegConfig(hidden=4, lr=0.05, epochs=60, l2_lambda=0.05),
        ).fit(data.X_train, data.y_train)
        decay_model.eval()
        cache = decay_model._forward(data.X_val[:20])
        g_data = decay_model._backward(cache, data.y_val[:20],
                                       include_penalty=False)["W1"]
        g_full = decay_model._backward(cache, data.y_val[:20],
                                       include_penalty=True)["W1"]
        lr, lam = decay_model.cfg.lr, decay_model.cfg.l2_lambda
        step_penalty = decay_model.W1 - lr * g_full
        step_decay = (1.0 - 2.0 * lr * lam) * decay_model.W1 - lr * g_data
        eq_diff = float(np.max(np.abs(step_penalty - step_decay)))
        print("\n  one SGD step on W1, two ways of writing it:")
        print("    penalty-in-loss form : w <- w - lr*(g + 2*lambda*w)")
        print("    weight-decay form    : w <- (1 - 2*lr*lambda)*w - lr*g")
        print(f"    max |difference| = {eq_diff:.2e}; per-step shrink factor "
              f"(1 - 2*lr*lambda) = {1.0 - 2.0 * lr * lam:.4f}")
        print("  note: optimizers such as AdamW apply decay DECOUPLED from the")
        print("        gradient; with adaptive optimizers the two forms are no longer")
        print("        identical (one reason the card warns about L1 + adaptive optimizers).")
        return {"gradient_check": diff, "decay_equivalence": eq_diff}


# ---------------------------------------------------------------------------
# Scenario 3: edge cases and failure modes
# ---------------------------------------------------------------------------

class ScenarioEdgeCases:
    """Labelled failure modes: huge lambda, L1-vs-L2 confusion, single-feature
    dropout vs network-wide dropout, and invalid inputs (errors raised on purpose)."""

    def run(self) -> None:
        """Run all four edge-case demonstrations in order."""
        section("Scenario 3: edge cases and failure modes")
        self._huge_lambda_underfits()
        self._l1_vs_l2_confusion()
        self._single_feature_vs_all_layers()
        self._invalid_inputs()
        print("\n  (The dropout-left-ON-at-evaluation failure is demonstrated with a")
        print("   figure in Exercise 2: MATH024_fig4_dropout_eval_modes.png)")

    def _huge_lambda_underfits(self) -> None:
        print("\n  [edge 3a] lambda so large that everything underfits")
        data = make_overfit_regression()
        rows = [
            ("lambda=0.03 (sensible)", RegConfig(hidden=32, lr=0.05, epochs=1200, l2_lambda=0.03)),
            ("lambda=50 (huge)", RegConfig(hidden=32, lr=0.01, epochs=300, l2_lambda=50.0)),
        ]
        for label, cfg in rows:
            m = RegularizedMLP(data.X_train.shape[1], cfg)
            m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            m.eval()
            tr = m.evaluate(data.X_train, data.y_train)["mse"]
            va = m.evaluate(data.X_val, data.y_val)["mse"]
            norm = float(np.linalg.norm(m.weight_vector()))
            print(f"    {label:<24} train MSE {tr:.3f} | val MSE {va:.3f} | "
                  f"weight norm {norm:.4f}")
        print("    -> the huge lambda crushes every weight to ~0 (shrink factor")
        print("       1 - 2*lr*lambda = 0), so the model predicts the mean:")
        print("       train MSE ~ 1.0 = variance of the standardized target.")
        print("       That is underfitting - training error explodes, the opposite failure.")

    def _l1_vs_l2_confusion(self) -> None:
        print("\n  [edge 3b] confusing L1 and L2: what each penalty does to weights")
        data = make_sparse_regression()
        setups = [
            ("none", RegConfig(hidden=16, lr=0.05, epochs=700)),
            ("L1 (lambda=0.03)", RegConfig(hidden=16, lr=0.05, epochs=700, l1_lambda=0.03)),
            ("L2 (lambda=0.03)", RegConfig(hidden=16, lr=0.05, epochs=700, l2_lambda=0.03)),
        ]
        print(f"    {'penalty':<18}{'|w|<1e-3':>10}{'mean|w|':>10}{'feat kept':>11}{'val MSE':>10}")
        for label, cfg in setups:
            m = RegularizedMLP(data.X_train.shape[1], cfg)
            m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            m.eval()
            w = m.weight_vector()
            near = int((np.abs(w) < 1e-3).sum())
            mean_abs = float(np.abs(w).mean())
            kept = int((m.feature_input_norms() > 0.1).sum())
            va = m.evaluate(data.X_val, data.y_val)["mse"]
            print(f"    {label:<18}{near:>10}{mean_abs:>10.4f}{kept:>11}{va:>10.3f}")
        print("    -> L1 zeroes weights out (sparsity / feature selection); L2 shrinks")
        print("       all weights smoothly but rarely produces exact zeros. Swapping")
        print("       them by mistake changes the whole behaviour of the fitted model.")

    def _single_feature_vs_all_layers(self) -> None:
        print("\n  [edge 3c] dropout on a single feature vs on all layers")
        data = make_overfit_regression()
        setups = [
            ("no dropout", RegConfig(hidden=32, lr=0.05, epochs=2000)),
            ("dropout on feature 0 only (p=0.5)",
             RegConfig(hidden=32, lr=0.05, epochs=2000,
                       input_dropout_p=0.5, input_dropout_columns=(0,))),
            ("dropout on all inputs + hidden (p=0.4)",
             RegConfig(hidden=32, lr=0.05, epochs=2500,
                       input_dropout_p=0.4, hidden_dropout_p=0.4)),
        ]
        for label, cfg in setups:
            m = RegularizedMLP(data.X_train.shape[1], cfg)
            m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            m.eval()
            tr = m.evaluate(data.X_train, data.y_train)["mse"]
            va = m.evaluate(data.X_val, data.y_val)["mse"]
            print(f"    {label:<40} train {tr:.3f} | val {va:.3f} | gap {va - tr:.3f}")
        print("    -> dropping one feature leaves 29 others free to overfit with;")
        print("       only network-wide dropout meaningfully constrains capacity.")

    def _invalid_inputs(self) -> None:
        print("\n  [edge 3d] invalid settings and inputs are rejected with clear errors")
        attempts = [
            ("dropout probability p=1.0", lambda: RegConfig(input_dropout_p=1.0)),
            ("negative L2 lambda", lambda: RegConfig(l2_lambda=-0.5)),
            ("learning rate lr=0", lambda: RegConfig(lr=0.0)),
        ]
        for label, factory in attempts:
            try:
                factory()
                print(f"    {label:<28} NOT rejected (BUG)")
            except (TypeError, ValueError) as exc:
                print(f"    {label:<28} {type(exc).__name__}: {str(exc)[:58]}")
        model = RegularizedMLP(3, RegConfig(hidden=4))
        bad_calls = [
            ("X_train with 2 features (model has 3)",
             lambda: model.fit(np.zeros((5, 2)), np.zeros(5))),
            ("y_train with wrong length",
             lambda: model.fit(np.zeros((5, 3)), np.zeros(4))),
            ("predict() before fit()",
             lambda: model.predict(np.zeros((2, 3)))),
        ]
        for label, call in bad_calls:
            try:
                call()
                print(f"    {label:<38} NOT rejected (BUG)")
            except (TypeError, ValueError, RuntimeError) as exc:
                print(f"    {label:<38} {type(exc).__name__}: {str(exc)[:48]}")


# ---------------------------------------------------------------------------
# Scenario 4: early stopping
# ---------------------------------------------------------------------------

class ScenarioEarlyStopping:
    """Early stopping halts training when validation loss stops improving and
    restores the best weights - regularization by controlling training length."""

    def run(self) -> dict[str, float]:
        """Compare a long unregularized run with a patience-based early stop."""
        section("Scenario 4: early stopping as regularization")
        data = make_overfit_regression()
        cfg = RegConfig(hidden=32, lr=0.05, epochs=2500)
        full = RegularizedMLP(data.X_train.shape[1], cfg)
        full.fit(data.X_train, data.y_train, data.X_val, data.y_val)
        full.eval()
        stopped = RegularizedMLP(
            data.X_train.shape[1],
            RegConfig(hidden=32, lr=0.05, epochs=2500, early_stop_patience=150),
        )
        stopped.fit(data.X_train, data.y_train, data.X_val, data.y_val)
        stopped.eval()
        val_full = full.evaluate(data.X_val, data.y_val)["mse"]
        val_stop = stopped.evaluate(data.X_val, data.y_val)["mse"]
        ran = len(stopped.history["val_mse"])
        if stopped.stopped_early_:
            print(f"  patience=150 -> halted at epoch {ran} of 2500 "
                  f"(best epoch {stopped.best_epoch_})")
        else:
            print(f"  patience=150 -> validation still improved after 2500 epochs; "
                  f"best epoch {stopped.best_epoch_}")
        print(f"  full 2500-epoch run      : val MSE {val_full:.3f} "
              f"(late epochs memorize the training set)")
        print(f"  early-stopped best weights: val MSE {val_stop:.3f} "
              f"(saved by early stopping: {val_full - val_stop:+.3f})")
        print("  -> training length is itself a form of capacity: stopping in time is")
        print("     regularization that costs no math at all.")
        self._figure(full, stopped)
        return {"full_val_mse": val_full, "early_stop_val_mse": val_stop,
                "best_epoch": float(stopped.best_epoch_)}

    def _figure(self, full: RegularizedMLP, stopped: RegularizedMLP) -> None:
        """Figure 6: train/val curves with the early-stop epoch marked."""
        fig, ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
        ax.plot(full.history["train_mse"], lw=1.6, label="train MSE")
        ax.plot(full.history["val_mse"], lw=1.6, label="val MSE")
        ax.axvline(stopped.best_epoch_, color="tab:red", ls="--",
                   label=f"early-stop best epoch {stopped.best_epoch_}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("mean squared error")
        ax.set_title("Early stopping halts training when validation loss stops improving")
        ax.legend(loc="center right")
        save_figure(fig, "MATH024_fig6_early_stopping.png")


# ---------------------------------------------------------------------------
# Exercise solutions (exercises from section 9, implemented as classes)
# ---------------------------------------------------------------------------

@dataclass
class Exercise1Solution:
    """Exercise 1: L1 vs L2 weight histograms on a synthetic sparse problem.

    Fits the same architecture on the same data three times - no penalty, L1,
    L2 - and compares the weight distributions (figure 3).
    """

    l1_lambda: float = 0.03
    l2_lambda: float = 0.03
    epochs: int = 800
    hidden: int = 16

    def run(self) -> dict[str, dict[str, float]]:
        """Fit all three variants, print the sparsity table, save the histogram figure."""
        section("Exercise solution 1: L1 vs L2 weight histograms (sparse problem)")
        data = make_sparse_regression()
        data.describe()
        setups = {
            "none": RegConfig(hidden=self.hidden, lr=0.05, epochs=self.epochs),
            "L1": RegConfig(hidden=self.hidden, lr=0.05, epochs=self.epochs,
                            l1_lambda=self.l1_lambda),
            "L2": RegConfig(hidden=self.hidden, lr=0.05, epochs=self.epochs,
                            l2_lambda=self.l2_lambda),
        }
        results: dict[str, dict[str, float]] = {}
        weights: dict[str, np.ndarray] = {}
        for key, cfg in setups.items():
            m = RegularizedMLP(data.X_train.shape[1], cfg)
            m.fit(data.X_train, data.y_train, data.X_val, data.y_val)
            m.eval()
            w = m.weight_vector()
            tr = m.evaluate(data.X_train, data.y_train)["mse"]
            va = m.evaluate(data.X_val, data.y_val)["mse"]
            near = int((np.abs(w) < 1e-3).sum())
            kept = int((m.feature_input_norms() > 0.1).sum())
            results[key] = {"train_mse": tr, "val_mse": va, "near_zero": near,
                            "features_kept": kept, "total_weights": int(w.size)}
            weights[key] = w
            print(f"  {key:>4} penalty: train {tr:.3f} | val {va:.3f} | "
                  f"|w|<1e-3: {near}/{w.size} | features kept: {kept}/30")
        print("  -> L1 piles many weights at ~0 (spike at zero in the histogram);")
        print("     L2 keeps a narrow bell of small but non-zero weights:")
        print("     shrinkage, not sparsity. On this problem L1 also recovers")
        print("     (approximately) the 3 truly informative features.")
        self._figure(weights, results)
        return results

    def _figure(self, weights: dict[str, np.ndarray],
                results: dict[str, dict[str, float]]) -> None:
        """Figure 3: shared-bin weight histograms for none / L1 / L2."""
        lo = min(w.min() for w in weights.values())
        hi = max(w.max() for w in weights.values())
        bins = np.linspace(lo, hi, 41)
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
        colors = {"none": "tab:gray", "L1": "tab:orange", "L2": "tab:blue"}
        for ax, key in zip(axes, ("none", "L1", "L2")):
            ax.hist(weights[key], bins=bins, color=colors[key], edgecolor="white")
            ax.axvline(0.0, color="black", lw=1.0)
            ax.set_xlabel("weight value")
            ax.set_ylabel("count")
            ax.set_title(f"{key} penalty\nnear-zero weights: "
                         f"{results[key]['near_zero']}/{results[key]['total_weights']}")
        save_figure(fig, "MATH024_fig3_weight_histograms.png")


@dataclass
class Exercise2Solution:
    """Exercise 2: dropout train/eval behaviour - evaluation must be deterministic.

    Verifies the inverted-dropout scaling (expected dropout output equals the
    eval-mode output), the determinism of eval mode, and the classic bug of
    leaving dropout ON at evaluation (figure 4).
    """

    input_dropout_p: float = 0.4
    hidden_dropout_p: float = 0.4
    epochs: int = 2500
    passes: int = 400

    def run(self) -> dict[str, float]:
        """Train with dropout, then score in both modes and compare."""
        section("Exercise solution 2: dropout train-mode vs eval-mode behaviour")
        data = make_overfit_regression()
        model = RegularizedMLP(
            data.X_train.shape[1],
            RegConfig(hidden=32, lr=0.05, epochs=self.epochs,
                      input_dropout_p=self.input_dropout_p,
                      hidden_dropout_p=self.hidden_dropout_p),
        )
        model.fit(data.X_train, data.y_train, data.X_val, data.y_val)

        # (1) inverted dropout: E[masked forward] == clean forward, so inference
        # needs no rescaling. Hidden-only dropout keeps the check exact (the
        # output layer is linear in the masked activations).
        probe = RegularizedMLP(data.X_train.shape[1],
                               RegConfig(hidden=32, hidden_dropout_p=0.5))
        probe.W1, probe.b1 = model.W1, model.b1  # borrow the trained weights
        probe.W2, probe.b2 = model.W2, model.b2
        probe.eval()
        clean = probe._forward(data.X_val)["yhat"]
        probe.train()
        acc = np.zeros_like(clean)
        for _ in range(self.passes):
            acc += probe._forward(data.X_val)["yhat"]
        rel = float(np.mean(np.abs(acc / self.passes - clean))
                    / (np.mean(np.abs(clean)) + 1e-12))
        print(f"  inverted-dropout check over {self.passes} passes: "
              f"mean|E[dropout output] - eval output| / mean|output| = {rel:.4f}")
        print("  -> survivors are scaled by 1/(1-p) during training, so the expected")
        print("     forward pass equals the eval pass; inference needs no change.")

        # (2) eval mode: deterministic scoring.
        model.eval()
        p1 = model.predict(data.X_val)
        p2 = model.predict(data.X_val)
        eval_mse = float(np.mean((p1 - data.y_val) ** 2))
        deterministic = bool(np.array_equal(p1, p2))
        print(f"\n  eval mode  : predict() twice identical = {deterministic} "
              f"| val MSE {eval_mse:.3f}")

        # (3) the classic bug: dropout left ON at evaluation.
        model.train()
        q1 = model.predict(data.X_val)
        q2 = model.predict(data.X_val)
        wrong_mse = float(np.mean((q1 - data.y_val) ** 2))
        print(f"  train mode : predict() twice identical = "
              f"{bool(np.array_equal(q1, q2))} (stochastic!)")
        print(f"               first prediction call 1 vs 2: {q1[0]:.4f} vs {q2[0]:.4f}")
        print(f"               val MSE with dropout left ON: {wrong_mse:.3f} "
              f"vs eval mode {eval_mse:.3f}")
        print("  -> forgetting eval() keeps random zeroed activations at inference:")
        print("     the card's failure signal 'dropout active during evaluation'.")
        self._figure(data, p1, q1, q2, eval_mse, wrong_mse)
        return {"eval_mse": eval_mse, "dropout_on_mse": wrong_mse,
                "deterministic_eval": float(deterministic), "scaling_gap": rel}

    def _figure(self, data: Dataset, p_eval: np.ndarray, q1: np.ndarray,
                q2: np.ndarray, eval_mse: float, wrong_mse: float) -> None:
        """Figure 4: deterministic eval predictions vs jittering dropout-on ones."""
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
        lims = [-3.0, 3.0]
        axes[0].scatter(data.y_val, p_eval, s=20, color="tab:blue")
        axes[0].plot(lims, lims, color="gray", lw=1, ls="--", label="perfect prediction")
        axes[0].set_xlabel("true target")
        axes[0].set_ylabel("predicted target")
        axes[0].set_title(f"eval mode (dropout OFF)\ndeterministic, val MSE {eval_mse:.3f}")
        axes[0].legend(loc="upper left")
        axes[1].scatter(data.y_val, q1, s=20, color="tab:red", label="call 1")
        axes[1].scatter(data.y_val, q2, s=20, color="tab:green", marker="^", label="call 2")
        axes[1].plot(lims, lims, color="gray", lw=1, ls="--")
        axes[1].set_xlabel("true target")
        axes[1].set_ylabel("predicted target")
        axes[1].set_title(f"dropout left ON at eval\nrandom per call, val MSE {wrong_mse:.3f}")
        axes[1].legend(loc="upper left")
        save_figure(fig, "MATH024_fig4_dropout_eval_modes.png")


@dataclass
class Exercise3Solution:
    """Exercise 3: lambda sweep with train/val curves and the best-lambda pick.

    Sweeps the L2 strength over a log grid, plots both error curves against
    lambda, marks the validation optimum and the underfitting end (figure 5).
    """

    min_exp: float = -4.0
    max_exp: float = 1.0
    n_points: int = 11
    epochs: int = 800
    lr: float = 0.03
    hidden: int = 32

    def run(self) -> dict[str, float]:
        """Fit the whole grid, print the table, choose the best lambda."""
        section("Exercise solution 3: lambda sweep and best-lambda pick")
        data = make_overfit_regression()
        grid = [float(v) for v in np.logspace(self.min_exp, self.max_exp, self.n_points)]
        train_mse: list[float] = []
        val_mse: list[float] = []
        baseline = RegularizedMLP(
            data.X_train.shape[1],
            RegConfig(hidden=self.hidden, lr=self.lr, epochs=self.epochs),
        ).fit(data.X_train, data.y_train, data.X_val, data.y_val)
        baseline.eval()
        base_tr = baseline.evaluate(data.X_train, data.y_train)["mse"]
        base_va = baseline.evaluate(data.X_val, data.y_val)["mse"]
        print(f"  lambda=0 (no penalty)    train MSE {base_tr:.3f}  val MSE {base_va:.3f}")
        for lam in grid:
            m = RegularizedMLP(
                data.X_train.shape[1],
                RegConfig(hidden=self.hidden, lr=self.lr, epochs=self.epochs,
                          l2_lambda=lam),
            ).fit(data.X_train, data.y_train, data.X_val, data.y_val)
            m.eval()
            tr = m.evaluate(data.X_train, data.y_train)["mse"]
            va = m.evaluate(data.X_val, data.y_val)["mse"]
            train_mse.append(tr)
            val_mse.append(va)
            print(f"  lambda={lam:<9.4g} train MSE {tr:.3f}  val MSE {va:.3f}")
        best_i = int(np.argmin(val_mse))
        best_lam = grid[best_i]
        print(f"\n  best lambda by validation MSE: {best_lam:.4g} "
              f"(val MSE {val_mse[best_i]:.3f})")
        print(f"  at the huge lambda={grid[-1]:g}: train MSE {train_mse[-1]:.3f} - the model")
        print("  cannot even fit the training set any more: the underfitting end of")
        print("  the sweep. Validation MSE is U-shaped; tune lambda at its minimum.")
        self._figure(grid, train_mse, val_mse, best_lam)
        return {"best_lambda": best_lam, "best_val_mse": val_mse[best_i],
                "baseline_val_mse": base_va}

    def _figure(self, grid: list[float], train_mse: list[float],
                val_mse: list[float], best_lam: float) -> None:
        """Figure 5: train/val MSE vs lambda on a log axis, best lambda marked."""
        fig, ax = plt.subplots(figsize=(8.5, 4.6), constrained_layout=True)
        ax.plot(grid, train_mse, "o-", label="train MSE")
        ax.plot(grid, val_mse, "s-", label="val MSE")
        ax.axhline(1.0, color="gray", ls=":", lw=1.2, label="mean-predictor level (MSE 1.0)")
        ax.axvline(best_lam, color="tab:red", ls="--", label=f"best lambda = {best_lam:g}")
        ax.set_xscale("log")
        ax.set_xlabel("L2 lambda (log scale)")
        ax.set_ylabel("mean squared error")
        ax.set_ylim(0.0, max(val_mse + train_mse) * 1.25)
        ax.set_title("Lambda sweep: sweet spot in the middle, underfitting at huge lambda")
        ax.legend(loc="upper center")
        save_figure(fig, "MATH024_fig5_lambda_sweep.png")


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------

def eli5_walkthrough() -> None:
    """Narrate regularization on a toy dataset as if speaking to a 5-year-old."""
    section("ELI5 walkthrough: regularization in plain words")
    print("  Imagine you learn to guess how many candies a jar holds by looking at")
    print("  yesterday's jars. If you just memorize yesterday's answers, you ace")
    print("  yesterday and fail tomorrow. That memorizing is OVERFITTING.")
    print("  Regularization = rules that stop you from memorizing too hard.\n")
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(14, 1))
    y = 2.0 * X[:, 0] + 0.4 * rng.normal(size=14)
    X = (X - X.mean()) / X.std()
    y = (y - y.mean()) / y.std()

    print("  First we fit a tiny network with NO rules (no penalty):")
    plain = RegularizedMLP(1, RegConfig(hidden=8, lr=0.05, epochs=400)).fit(X, y)
    plain.eval()
    w0 = plain.weight_vector()
    print(f"    training error (MSE)   : {plain.evaluate(X, y)['mse']:.4f}")
    print(f"    biggest weight dial    : {np.abs(w0).max():.3f}")
    print(f"    average dial size      : {np.abs(w0).mean():.3f}\n")

    print("  Rule 1 - L2: every dial gets turned down a little each step.")
    l2_model = RegularizedMLP(
        1, RegConfig(hidden=8, lr=0.05, epochs=400, l2_lambda=0.05)).fit(X, y)
    l2_model.eval()
    w2 = l2_model.weight_vector()
    print(f"    training error (MSE)   : {l2_model.evaluate(X, y)['mse']:.4f}")
    print(f"    average dial size     : {np.abs(w2).mean():.3f} (smaller - smooth shrinkage)\n")

    print("  Rule 2 - L1: dials that barely help get switched fully OFF.")
    l1_model = RegularizedMLP(
        1, RegConfig(hidden=8, lr=0.05, epochs=400, l1_lambda=0.05)).fit(X, y)
    l1_model.eval()
    w1 = l1_model.weight_vector()
    parked = int((np.abs(w1) < 1e-3).sum())
    print(f"    training error (MSE)   : {l1_model.evaluate(X, y)['mse']:.4f}")
    print(f"    dials parked at ~0     : {parked} of {w1.size} (useless dials switched off)\n")

    print("  Rule 3 - dropout: during practice, random helpers are sent home, so")
    print("  the model must cope with whoever shows up. On game day (eval mode)")
    print("  everyone returns and predictions become steady - thanks to the")
    print("  1/(1-p) scaling used during practice, nothing needs to change.\n")
    print("  Rule 4 - early stopping: quit studying the moment practice quizzes")
    print("  stop improving, before you start memorizing the answer sheet.\n")
    print("  That is all regularization is: rules that trade a little training")
    print("  perfection for much better guessing on new data.")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    """Run every scenario, the ELI5 walkthrough and all exercise solutions."""
    random.seed(SEED)
    np.random.seed(SEED)
    section("MATH-024 | Regularization: L1, L2, and Dropout Intuition")
    print("  A from-scratch numpy tour of L1, L2, dropout, weight decay and early stopping.")
    print(f"  Random seed: {SEED} (fixed at import and here, so reruns are identical).")
    print(f"  Figures are saved to: {FIG_DIR}")
    ScenarioOverfitBaseline().run()
    ScenarioPenaltyMath().run()
    ScenarioEdgeCases().run()
    ScenarioEarlyStopping().run()
    eli5_walkthrough()
    section("Exercise solutions")
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()
    section("Done")
    print("  All scenarios and exercises completed; every figure is in ./figures/.")
    print("  Re-run any time: with seed 42 the printed numbers are reproducible.")


if __name__ == "__main__":
    main()
