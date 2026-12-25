"""MATH-010 — Optimization Basics: Gradient Descent, Learning Rates, and Local Minima.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained, runnable learning module for card MATH-010 of the 37-card AI
curriculum. Run it with `python3 MATH-010_gradient_descent.py`; it prints every
scenario, saves 8 figures under figures/, and never needs the network.

1. Concept Summary (ELI5)

Imagine you are standing on a foggy hill and want to reach the bottom of the
valley, but you can only feel the ground directly under your boots. Gradient
descent is the rule you follow: feel which way is steepest uphill (that is the
gradient), then take one small step in the opposite, downhill direction; then
feel again and step again. The learning rate is how big your steps are — tiny
steps take forever, giant steps can jump you clean over the valley onto a
higher hillside, or make you bounce between the two walls forever. Sometimes
the ground itself is tricky: a horse-saddle shape feels like a low point along
one direction but a high point along another, so you can get stuck on it or
slide off sideways and never come back. This module plays every one of these
games with real numbers, printing each step, so you can watch the whole story
happen instead of just hearing about it.

2. Use Cases

2.1 Reading training dynamics from loss and gradient-norm logs
Every time a neural network trains, an optimizer walks the loss landscape one
step at a time, and this module lets you watch that walk happen number by
number. Gradient descent repeats one move: measure the slope of the loss (the
gradient), then step the parameters the opposite way, w := w - lr * grad. The
scenarios here print the loss, the gradient norm, and the parameter position
at every step for a small quadratic objective, so you can see the mechanics
that usually stay hidden inside a training loop. Watching these traces teaches
the signature of healthy training: the loss falls smoothly, the gradient norm
shrinks toward zero, and the parameters settle where the slope is flat. The
same traces expose unhealthy dynamics early: a loss that bounces up and down
means the step size is fighting the curvature, a loss that barely moves means
the steps are too timid, and a gradient norm that grows instead of shrinking
warns that updates are diverging. The card recommends logging loss and
gradient norm at every step, and this module does exactly that, keeping full
histories that feed the plots and printed tables. Once you can read these
signals on a one-parameter objective, you can read them on real runs, where a
TensorBoard or CSV log shows the same curves with the same meanings.

2.2 Choosing a learning rate for a small model
The learning rate is the single most consequential optimizer setting, and this
module turns that statement into numbers you can compare directly. The
learning-rate scenario walks the same quadratic, f(w) = (w - 3)^2, from the
same start under five rates and reports how each run ends. A tiny rate like
0.001 shrinks the distance to the minimum by only 0.2% per step, so after 400
steps the parameter is still far from the target — training that behaves like
this wastes compute quietly. A rate of 0.1 contracts the error by 20% per step
and converges in roughly 76 steps, the comfortable middle. Push up to 0.95 and
the parameter overshoots the minimum on every step, oscillating while it
slowly homes in; at exactly 1.0 it bounces forever between two symmetric
points and never settles; at 1.1 the error grows 20% per step until the
divergence detector stops the run and reports it instead of crashing. The
card's best practice — compare a few learning rates on a small run before
committing — is exactly the workflow this scenario automates. For any new
model, run this cheap sweep first: pick the largest rate that decreases the
loss monotonically, then step down one notch for safety, and remember the
card's note that warmup and decay schedules matter for larger models.

2.3 Diagnosing divergence or slow convergence
Training runs fail in recognizable ways, and this module builds a small triage
kit around the card's failure signals: loss that oscillates or explodes, loss
that plateaus at a high value, and gradient norms that grow without bound. The
divergence detector inside the trainer watches every update; when the loss
exceeds a large threshold or becomes non-finite, it stops the run, records
the step where things broke, and reports the configuration instead of letting
the process crash. That matters in practice because a diverged run that keeps
writing checkpoints can otherwise leave NaN weights behind. The scenarios also
demonstrate slow convergence, the quieter failure: with lr = 0.001 the loss
creeps down 0.2% at a time, which looks like progress on a plot until you
notice the y-axis scale. When you meet these patterns in real work, the
decision tree is short: if the loss explodes, divide the learning rate by ten
and check for data-label mismatches; if it plateaus high, suspect a saddle, a
plateau in the landscape, or a learning rate too small to escape; if the
gradient norm climbs, suspect instability rather than progress. The printed
gradient-norm histories here give you the muscle memory to apply that
checklist with confidence on real jobs.

2.4 Choosing a batch size: gradient quality versus throughput
Batch size is a bet on how much gradient quality you need per step, and the
batch-mode scenario makes the trade explicit on a 200-row noisy linear
regression. Full-batch gradient descent computes the exact gradient from all
200 rows every step: the loss curve is smooth and monotone, but each step costs
a full pass over the data. Stochastic gradient descent samples one row per
step: updates are dirt cheap, but an individual gradient can point almost
anywhere, so the loss path jitters and only trends downward. Mini-batch
descent samples 32 rows: the gradient estimate is steady enough for smooth
progress while each step stays cheap. The companion variance experiment
samples hundreds of mini-batches at a fixed parameter setting and measures the
spread of their gradients against the exact full gradient: the error shrinks
like one over the square root of the batch size, so 64 rows cut the error
eight-fold relative to a single row. The mean of the sampled gradients matches
the full gradient, which is the card's principle that mini-batch gradients
are unbiased estimates of full gradients. In practice this explains the
standard recipe: batches of 32 to 256 rows, chosen to saturate the hardware,
with the learning rate tuned to the noise level that batch size produces.

2.5 Accelerating and stabilizing training with momentum
Momentum is the classic fix for a landscape that punishes plain gradient
descent, and the momentum scenario shows why on an ill-conditioned quadratic —
a valley whose walls are forty times steeper than its floor. Plain descent
with a small learning rate crawls along the valley floor because the shallow
direction yields only a weak gradient; raising the rate enough to move
quickly along the floor makes the update ricochet across the steep walls in a
visible zigzag. Momentum accumulates a velocity, v := beta * v - lr * grad, so
consecutive gradients that agree build speed while the sign-flipping gradients
from the walls cancel each other out. With the same learning rate, the
momentum run drives the loss to a ten-thousandth of its starting value in
roughly seven times fewer steps than plain descent, and its path is visibly
smoother. The exercise solution sweeps the momentum coefficient through 0.0,
0.5, 0.9 and 0.97 and shows that more momentum is not always better: too
close to 1.0 the accumulated velocity overshoots and the dominant mode slows
again. Typical values in practice are 0.9 for shallow problems and 0.99 when
gradients are very noisy, because averaging many past mini-batch gradients
also damps the noise of individual small batches.

2.6 Recognizing saddle points, plateaus, and local minima
When a training loss stalls, the instinct is to blame a local minimum, but the
card states the deeper truth for high dimensions: saddle points are the more
common obstacle. This module makes that claim tangible with a seeded experiment
that samples random symmetric matrices, whose origin is a stationary point of
an associated quadratic. For a single dimension the point is a minimum about
half the time, but the measured fraction collapses toward zero as the
dimension grows, so in the high-dimensional parameter spaces of neural
networks a stalled run is far more likely to be parked at, or crawling past, a
saddle than trapped in a basin. The landscape scenario visualizes the textbook
saddle f(x, y) = x^2 - y^2: a descent started exactly on its ridge line slides
into the origin and stops, flagged "converged" at a point that is not a
minimum at all, while a start with any sideways offset escapes along the
downward direction and diverges, because the surface is unbounded below. A
one-dimensional double well then shows a genuine local minimum that is not
the global one, and a quartic objective demonstrates a plateau, where the
gradient itself shrinks toward zero and progress crawls even though the minimum
is still far away. Recognizing which of the three you face tells you whether
to re-initialize, add momentum, or simply wait.

2.7 Debugging data-order and gradient-estimation bugs
Two of the card's common pitfalls are quiet bugs that never raise an exception,
and both get a live demonstration here. First, forgetting to shuffle the
training data between epochs: the edge-case scenario sorts the 200-row dataset
by its input value and runs mini-batch descent with shuffling off, so every
epoch slices the data in the same pathological order, each batch drawn from a
narrow slice of the input range. The printed per-epoch losses show the cost: after one epoch the
unshuffled run sits clearly behind its shuffled control, because early
batches are narrow, biased slices of the input range; over many full
epochs the damage fades on this convex problem, which is exactly why this
bug is easy to miss in testing.
Second, treating a mini-batch gradient as the exact gradient: the variance
experiment measures hundreds of batch gradients at one fixed parameter
setting and shows both the spread, which shrinks only with the square root of
the batch size, and the small residual between the average of the estimates
and the exact full gradient. A related safeguard built into this trainer is
the convergence test, which always consults the exact full gradient even when
updates come from small batches, precisely because a lucky single sample can
look momentarily flat. The practical takeaway for real pipelines: verify that
your DataLoader actually shuffles, and when debugging an update rule,
reproduce it on a quadratic whose true minimum you can compute in your head.

3. Assumptions

- Python 3.12.16, numpy 2.1.3, matplotlib 3.9.2 (Agg backend, headless, no
  plt.show); everything else is the standard library. CPU-only, 2 cores, no
  network access at run time; the module finishes in well under 60 seconds.
- All randomness comes from numpy Generators seeded with 42; random.seed(42)
  and np.random.seed(42) are also set at import and inside main(). Every
  printed number in this file is deterministic under seed 42; the tolerances
  quoted in section 8 describe what other seeds would produce.
- Parameters are 1-D float64 numpy arrays; the dataset X has shape (n, 1) and
  y has shape (n,). Gradients are analytic (no autodiff) so every step is
  inspectable; objectives are at most 2-D so they can be drawn.
- Interpretation of the card's tool note ("NumPy, PyTorch"): the update rule
  is implemented directly in NumPy; torch.optim.SGD implements the same rule,
  and importing torch is deliberately avoided to keep the module standalone.
- batch_size semantics: None means full batch, 1 means stochastic, anything
  else means mini-batch of that size. Analytic objectives ignore batch_size.
- Interpretation of "momentum": the classic heavy-ball form
  v := momentum * v - lr * grad; w := w + v, with momentum in [0, 1).
- Convergence is declared when the norm of the EXACT full gradient drops
  below tol, even for mini-batch runs (a mini-batch gradient is a noisy
  estimate and can look flat by luck — one of the card's pitfalls).
- Divergence policy: if the loss leaves [-1e12, 1e12] or becomes non-finite,
  the run stops with diverged=True; histories are clipped to stay plottable
  and the module reports the event instead of raising.
- The card's claim that saddle points outnumber local minima in high
  dimensions is illustrated with a seeded random symmetric-matrix experiment;
  the statement itself is quoted from the card, not re-derived here.

4. Source Datasets

- noisy_linear_200 (synthetic, generated by this module, CC0): 200 rows,
  x ~ Uniform(-3, 3), y = 5 + 2x + Normal(0, 0.8). Generated by
  make_noisy_linear_data(n=200, seed=42) using np.random.default_rng(42).
  Schema: X float64 (200, 1), y float64 (200,). A sorted-by-x variant (same
  rows, reordered) is derived inside the shuffle experiments.
- Analytic teaching objectives (functions, not datasets): f(w) = (w - 3)^2
  (card's worked example, minimum at w = 3, curvature L = 2);
  f(x, y) = 0.5 * (x^2 + 40 y^2) (ill-conditioned valley, condition number
  40); f(x, y) = x^2 - y^2 (saddle at the origin, unbounded below);
  f(w) = (w^2 - 4)^2 + 0.3w (double well with unequal minima); f(w) = w^2
  and f(w) = w^4 (plateau comparison pair).
- Saddle-versus-minima experiment: ephemeral random symmetric matrices,
  dimensions 1..8, 2000 trials each, default_rng(42); nothing is saved.
- No external or bundled datasets are used; no network is touched.

5. Working Code

- GradientDescentTrainer: ONE reusable optimizer dataclass (learning rate,
  momentum, batch mode, shuffling, max steps, tolerance, divergence detector)
  with informative TypeError/ValueError validation; shared by every scenario
  and exercise (DRY). GDResult carries parameters, full histories and status.
- Analytic objective functions: quadratic, valley, saddle, double well,
  w^2 / w^4 pair, and MSE linear regression (loss + gradient each).
- Happy path: LearningRateScenario (five regimes on one quadratic),
  BatchModeScenario (batch vs mini-batch vs stochastic on noisy_linear_200),
  MomentumScenario (same learning rate, with and without heavy ball),
  NonconvexLandscapeScenario (saddle stuck/escape, double well, plateau,
  random-matrix saddle statistics).
- Edge cases: EdgeCaseDemo — invalid learning rates (zero, negative, wrong
  type), empty dataset, mismatched X/y lengths, the unshuffled-data pitfall,
  and mini-batch gradient variance versus the exact gradient.
- Exercise solutions: Exercise1Solution, Exercise2Solution, Exercise3Solution
  (see sections 9-10), each runnable on its own.
- eli5_walkthrough(): the raw update loop narrated in plain language.

6. ELI5 Code Walkthrough

Run the file and read the first printed block, or call eli5_walkthrough()
directly from a REPL. It hikes down f(w) = (w - 3)^2 from w = 0 with
learning rate 0.1, printing the slope underfoot, the size of each move, and
the new position for all 8 steps, ending near w = 2.50, still walking
toward 3 — with plain-language comments about tiny steps, huge steps, and
saddle-shaped ground.

7. Visualization

All figures are saved by fig.savefig(path, dpi=120) under figures/ next to
this file, and every path is printed when saved:
- figures/MATH010_fig1_learning_rate_trajectories.png
- figures/MATH010_fig2_batch_mode_comparison.png
- figures/MATH010_fig3_minibatch_gradient_variance.png
- figures/MATH010_fig4_momentum_valley.png
- figures/MATH010_fig5_nonconvex_landscape.png
- figures/MATH010_fig6_exercise1_lr_sweep.png
- figures/MATH010_fig7_exercise2_batch_comparison.png
- figures/MATH010_fig8_exercise3_momentum_speed.png

8. Expected Outcomes

Deterministic under seed 42 (re-running reproduces every number; tolerances
below cover other seeds).
- ELI5: after 8 steps w ~ 2.50 (theory: 3 - 3 * 0.8^8), still short of 3.
- Learning-rate scenario, f(w) = (w-3)^2 from w0 = -7 (error shrinks by
  |1 - 2*lr| per step): lr=0.001 gives up after 400 steps with |w-3| ~ 4.5
  (loss ~ 20); lr=0.1 converges in ~76 steps; lr=0.95 converges in ~160 steps
  while overshooting each step; lr=1.0 never settles (w cycles -7 <-> 13,
  loss pinned at 100, exactly on the 2/L boundary); lr=1.1 diverges and is
  reported at about step 64 with the loss clipped at 1e12 — no crash.
- Batch modes on noisy_linear_200 (OLS floor ~ 0.63): full batch ends within
  ~1e-3 of the floor after 12 epochs; mini-batch(32) lands within ~0.15 and
  keeps a visibly noisier path; stochastic hovers within ~0.2 of the floor
  with the largest tail noise of the three.
- Momentum on the 40x valley from (8, 1), threshold 1e-4 * f(w0): plain
  lr=0.01 needs 435 steps, plain lr=0.048 (near the 2/40 stability edge)
  89 steps with a zigzag path, momentum lr=0.01 beta=0.9 59 steps with a
  smooth path — about 7x fewer steps than plain GD at the same learning
  rate.
- Nonconvex: the on-ridge saddle run "converges" in ~133 steps at the
  origin, which is a saddle, not a minimum; the off-ridge run escapes along
  -y and is flagged diverged around step ~177; double-well runs settle near
  +2.0 (loss ~ +0.6, local) and -2.0 (loss ~ -0.6, global); the w^2 run
  converges in ~145 steps while w^4 is still at |w| ~ 0.08 after 400 steps;
  the random-matrix experiment shows a local-minimum fraction of ~0.50 at
  d=1 collapsing toward 0 as d grows to 8.
- Edge cases: zero/negative/None/str learning rates raise ValueError or
  TypeError with the messages shown; empty X and mismatched X/y raise
  ValueError; the unshuffled run's first epoch is clearly worse (epoch-end
  loss ~3.1 vs ~2.3) but both then settle near the floor, since each epoch
  still sees every row once (exact numbers printed); gradient-estimate rms error
  shrinks like 1/sqrt(B) (rms(4)/rms(1) ~ 0.5, rms(16)/rms(1) ~ 0.25) while
  the mean of the estimates stays on the exact gradient.
- Exercises: exercise 1 converges in ~160 steps at lr=0.05, ~19 at 0.3 and
  ~19 at 0.7 (with sign-flipping oscillation), never at 1.0, and stays far
  away at 0.0005; exercise 2 puts batch ~1e-3 above the OLS floor,
  mini-batch(32) ~0.18, stochastic ~0.30, and the unshuffled mini-batch
  ~0.14 — near its shuffled twin, since full epochs wash out row order on
  a convex objective; exercise 3 needs 435 / 213 / 59 / 205 steps for beta
  = 0.0 / 0.5 / 0.9 / 0.97 — fastest at 0.9, slower again at 0.97.

9. Exercises

- Exercise 1: implement gradient descent for f(w) = (w - 3)^2 and plot loss
  trajectories for learning rates 0.0005, 0.05, 0.3, 0.7 and 1.0. Hint: the
  update is w := w - lr * 2 (w - 3), so the error is multiplied by
  |1 - 2*lr| each step — predict the step counts before running, then check.
- Exercise 2: compare batch, mini-batch(32) and stochastic updates on the
  200-row noisy linear dataset for 10 equal epochs, then repeat the
  mini-batch run with shuffling disabled on x-sorted data. Hint: log the
  full-data loss every update and compare finals against the closed-form
  OLS floor computed by ols_optimum().
- Exercise 3: add momentum (beta in 0.0, 0.5, 0.9, 0.97) on the valley
  f(x, y) = 0.5 (x^2 + 40 y^2) at a fixed lr and count steps until the loss
  drops below 1e-4 of its start. Hint: heavy ball is v := beta*v - lr*grad;
  watch what happens as beta approaches 1.

10. Exercise Solutions

Implemented as runnable classes in this same file (per the curriculum
convention) and executed by main(): Exercise1Solution (learning-rate sweep
with figure MATH010_fig6), Exercise2Solution (batch-mode comparison with
figure MATH010_fig7, including the unshuffled variant), Exercise3Solution
(momentum sweep with figure MATH010_fig8). Hints only are given in section 9;
the classes below are the worked answers.
"""

# ---------------------------------------------------------------------------
# MATH-010 learning module — AI curriculum (37 cards)
# .
# Purpose: runnable companion to card MATH-010 (gradient descent, learning
#          rates, local minima and saddle points). Standalone, CPU-only,
#          all randomness seeded with 42.
# ---------------------------------------------------------------------------

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator

import matplotlib

matplotlib.use("Agg")  # headless backend must be selected before pyplot

import matplotlib.pyplot as plt
import numpy as np

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

FIG1 = "MATH010_fig1_learning_rate_trajectories.png"
FIG2 = "MATH010_fig2_batch_mode_comparison.png"
FIG3 = "MATH010_fig3_minibatch_gradient_variance.png"
FIG4 = "MATH010_fig4_momentum_valley.png"
FIG5 = "MATH010_fig5_nonconvex_landscape.png"
FIG6 = "MATH010_fig6_exercise1_lr_sweep.png"
FIG7 = "MATH010_fig7_exercise2_batch_comparison.png"
FIG8 = "MATH010_fig8_exercise3_momentum_speed.png"

VALLEY_KAPPA = 40.0  # condition number of the ill-conditioned valley objective

random.seed(SEED)
np.random.seed(SEED)

# Signature shared by every objective below: (parameters, batch X, batch y).
# Analytic objectives ignore X and y; the regression objective requires them.
LossFn = Callable[[np.ndarray, "np.ndarray | None", "np.ndarray | None"], float]
GradFn = Callable[[np.ndarray, "np.ndarray | None", "np.ndarray | None"], np.ndarray]


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------

def section(title: str) -> None:
    """Print a loud section header so long console output stays navigable."""
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def _sanitize(value: float, cap: float) -> float:
    """Keep recorded history finite and plottable.

    Diverging runs can produce inf/nan; the `diverged` flag on the result is
    the authoritative signal, the clipped value just keeps matplotlib happy.
    """
    if not np.isfinite(value):
        return cap if value > 0 or value != value else -cap
    return float(min(max(value, -cap), cap))


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save one figure into figures/ at dpi=120, print the path, and close it."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    print(f"[figure] saved: {path}")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Analytic objectives (loss + gradient pairs). All accept (w, X, y).
# ---------------------------------------------------------------------------

def quadratic_loss(w: np.ndarray, X: np.ndarray | None = None,
                   y: np.ndarray | None = None) -> float:
    """Card's worked example f(w) = (w - 3)^2; minimum at w = 3, curvature 2."""
    return float((w[0] - 3.0) ** 2)


def quadratic_grad(w: np.ndarray, X: np.ndarray | None = None,
                   y: np.ndarray | None = None) -> np.ndarray:
    """Gradient of (w - 3)^2 is 2 (w - 3)."""
    return np.array([2.0 * (w[0] - 3.0)])


def valley_loss(w: np.ndarray, X: np.ndarray | None = None,
                y: np.ndarray | None = None) -> float:
    """Ill-conditioned valley 0.5 (x^2 + 40 y^2): steep walls, flat floor."""
    return 0.5 * (w[0] ** 2 + VALLEY_KAPPA * w[1] ** 2)


def valley_grad(w: np.ndarray, X: np.ndarray | None = None,
                y: np.ndarray | None = None) -> np.ndarray:
    """Gradient of the valley objective."""
    return np.array([w[0], VALLEY_KAPPA * w[1]])


def saddle_loss(w: np.ndarray, X: np.ndarray | None = None,
                y: np.ndarray | None = None) -> float:
    """Saddle surface f(x, y) = x^2 - y^2: min along x, max along y."""
    return float(w[0] ** 2 - w[1] ** 2)


def saddle_grad(w: np.ndarray, X: np.ndarray | None = None,
                y: np.ndarray | None = None) -> np.ndarray:
    """Gradient of x^2 - y^2 is (2x, -2y); zero at the origin."""
    return np.array([2.0 * w[0], -2.0 * w[1]])


def double_well_loss(w: np.ndarray, X: np.ndarray | None = None,
                     y: np.ndarray | None = None) -> float:
    """Nonconvex double well (w^2 - 4)^2 + 0.3w: two minima of unequal depth."""
    return float((w[0] ** 2 - 4.0) ** 2 + 0.3 * w[0])


def double_well_grad(w: np.ndarray, X: np.ndarray | None = None,
                     y: np.ndarray | None = None) -> np.ndarray:
    """Gradient 4w (w^2 - 4) + 0.3; three stationary points, two are minima."""
    return np.array([4.0 * w[0] * (w[0] ** 2 - 4.0) + 0.3])


def square_loss(w: np.ndarray, X: np.ndarray | None = None,
                y: np.ndarray | None = None) -> float:
    """Simple bowl w^2 for the plateau comparison."""
    return float(w[0] ** 2)


def square_grad(w: np.ndarray, X: np.ndarray | None = None,
                y: np.ndarray | None = None) -> np.ndarray:
    """Gradient of w^2 is 2w."""
    return np.array([2.0 * w[0]])


def quartic_loss(w: np.ndarray, X: np.ndarray | None = None,
                 y: np.ndarray | None = None) -> float:
    """Flat quartic w^4: its gradient 4w^3 vanishes near 0, a plateau."""
    return float(w[0] ** 4)


def quartic_grad(w: np.ndarray, X: np.ndarray | None = None,
                 y: np.ndarray | None = None) -> np.ndarray:
    """Gradient of w^4 is 4w^3 — tiny near the minimum, hence the crawl."""
    return np.array([4.0 * w[0] ** 3])


def mse_loss(w: np.ndarray, X: np.ndarray | None,
             y: np.ndarray | None) -> float:
    """Mean squared error of the linear model prediction w0 + w1 * x."""
    if X is None or y is None:
        raise ValueError("the MSE objective needs data: pass X (n, 1) and y (n,)")
    r = (w[0] + w[1] * X[:, 0]) - y
    return float(np.mean(r ** 2))


def mse_grad(w: np.ndarray, X: np.ndarray | None,
             y: np.ndarray | None) -> np.ndarray:
    """Exact gradient of the MSE: 2 mean(r) and 2 mean(r * x)."""
    if X is None or y is None:
        raise ValueError("the MSE objective needs data: pass X (n, 1) and y (n,)")
    r = (w[0] + w[1] * X[:, 0]) - y
    return np.array([2.0 * np.mean(r), 2.0 * np.mean(r * X[:, 0])])


def make_noisy_linear_data(n: int = 200, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Generate the synthetic noisy linear dataset (seeded, CC0).

    x ~ Uniform(-3, 3), y = 5 + 2x + Normal(0, 0.8^2). Returns X (n, 1) and
    y (n,) as float64 arrays.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, size=n)
    noise = rng.normal(0.0, 0.8, size=n)
    y = 5.0 + 2.0 * x + noise
    return x[:, None], y


def ols_optimum(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Closed-form least-squares solution and its training MSE (the floor)."""
    A = np.column_stack([np.ones(len(X)), X[:, 0]])
    w_star, *_ = np.linalg.lstsq(A, y, rcond=None)
    floor = float(np.mean((A @ w_star - y) ** 2))
    return w_star, floor


# ---------------------------------------------------------------------------
# The reusable optimizer (one dataclass, shared by every scenario below)
# ---------------------------------------------------------------------------

@dataclass
class GDResult:
    """Everything one gradient-descent run observed, plus its status flags."""

    params: np.ndarray            # final parameters
    param_history: np.ndarray     # (steps + 1, dim), includes the start point
    loss_history: np.ndarray      # (steps + 1,) full-data loss per step
    grad_norm_history: np.ndarray  # (steps + 1,) norm of the EXACT full gradient
    steps_run: int
    epochs_elapsed: float
    converged: bool
    diverged: bool
    mode: str
    lr: float
    momentum: float

    @property
    def final_loss(self) -> float:
        """Loss recorded after the last update."""
        return float(self.loss_history[-1])

    def steps_to_loss_below(self, threshold: float) -> int | None:
        """Number of updates until the loss first dropped below `threshold`."""
        below = np.nonzero(self.loss_history < threshold)[0]
        return int(below[0]) if below.size else None

    def summary(self, label: str) -> str:
        """One-line status report used by every scenario's printout."""
        if self.diverged:
            status = "DIVERGED"
        elif self.converged:
            status = "converged"
        else:
            status = "max_steps"
        return (f"{label:<34} {self.mode:<15} lr={self.lr:g} mom={self.momentum:g} "
                f"steps={self.steps_run:<5d} epochs={self.epochs_elapsed:7.1f} "
                f"{status:<9} loss={self.final_loss:12.6g} "
                f"|grad|={self.grad_norm_history[-1]:10.3g} "
                f"w={np.round(self.params, 4).tolist()}")


@dataclass
class GradientDescentTrainer:
    """One reusable gradient-descent optimizer, shared DRY-ly by all scenarios.

    Update rule (heavy-ball momentum, beta = 0 gives plain GD):
        v <- beta * v - lr * gradient
        w <- w + v
    Batch modes: batch_size=None is full batch, 1 is stochastic, k > 1 is a
    mini-batch of k rows. Convergence is tested against the EXACT full
    gradient even for mini-batch runs, because a small-batch gradient is a
    noisy estimate that can look flat by luck. Divergence (|loss| beyond
    `divergence_threshold` or non-finite values) stops the run and is
    reported through GDResult.diverged — it never raises.
    """

    lr: float
    momentum: float = 0.0
    batch_size: int | None = None
    shuffle: bool = True
    max_steps: int = 200
    tol: float = 0.0                 # stop when the full gradient norm < tol
    divergence_threshold: float = 1e12
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate configuration eagerly with informative errors (fail fast)."""
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(
                f"learning rate must be a number, got {type(self.lr).__name__}: {self.lr!r}")
        if self.lr <= 0:
            raise ValueError(
                "learning rate must be > 0: zero never moves the parameters and "
                f"a negative value climbs uphill; got {self.lr}")
        if isinstance(self.momentum, bool) or not isinstance(self.momentum, (int, float)):
            raise TypeError(
                f"momentum must be a number, got {type(self.momentum).__name__}: {self.momentum!r}")
        if not 0.0 <= float(self.momentum) < 1.0:
            raise ValueError(f"momentum must be in [0, 1); got {self.momentum}")
        if self.batch_size is not None:
            if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
                raise TypeError(
                    f"batch_size must be an int or None, got {type(self.batch_size).__name__}")
            if self.batch_size < 1:
                raise ValueError(
                    f"batch_size must be >= 1 (1 means stochastic); got {self.batch_size}")
        if isinstance(self.max_steps, bool) or not isinstance(self.max_steps, int):
            raise TypeError(f"max_steps must be an int; got {type(self.max_steps).__name__}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1; got {self.max_steps}")
        if not isinstance(self.shuffle, bool):
            raise TypeError(f"shuffle must be a bool; got {type(self.shuffle).__name__}")
        if self.tol < 0:
            raise ValueError(f"tol must be >= 0; got {self.tol}")
        if self.divergence_threshold <= 0:
            raise ValueError("divergence_threshold must be positive")

    @property
    def mode(self) -> str:
        """Human-readable batch mode name."""
        if self.batch_size is None:
            return "batch (full)"
        return "stochastic" if self.batch_size == 1 else f"mini-batch({self.batch_size})"

    def _batches(self, n: int, rng: np.random.Generator) -> Iterator[np.ndarray | None]:
        """Yield index arrays forever; one pass over the data = one epoch.

        None means "use the whole dataset" (full batch, or an analytic
        objective that ignores data entirely). Shuffling happens per epoch —
        forgetting it is one of the card's pitfalls, demonstrated separately.
        """
        if self.batch_size is None or n == 0:
            while True:
                yield None
        bs = min(self.batch_size, n)
        while True:  # epochs
            order = rng.permutation(n) if self.shuffle else np.arange(n)
            for start in range(0, n, bs):
                yield order[start:start + bs]

    def run(self, loss_fn: LossFn, grad_fn: GradFn, w0: np.ndarray,
            X: np.ndarray | None = None, y: np.ndarray | None = None) -> GDResult:
        """Run gradient descent and return a GDResult with full histories."""
        w = np.atleast_1d(np.asarray(w0, dtype=float))
        if w.ndim != 1 or w.size == 0:
            raise ValueError(f"w0 must be a non-empty 1-D parameter vector; got shape {w.shape}")
        if not np.all(np.isfinite(w)):
            raise ValueError("w0 must contain only finite values")
        if X is not None:
            X = np.asarray(X, dtype=float)
            if X.ndim == 1:  # accept a flat feature vector for convenience
                X = X[:, None]
            if X.ndim != 2:
                raise ValueError(f"X must be 1-D or 2-D; got shape {X.shape}")
            if len(X) == 0:
                raise ValueError(
                    "training data is empty: gradient descent needs at least one "
                    "row (pass X=None for a purely analytic objective)")
            if y is None:
                raise ValueError("X was provided but y is missing: data objectives need both")
            y = np.asarray(y, dtype=float).ravel()
            if len(y) != len(X):
                raise ValueError(
                    f"X and y lengths must match: X has {len(X)} rows, y has {len(y)} targets")

        n = len(X) if X is not None else 0
        rng = np.random.default_rng(self.seed)  # own Generator: run-order independent
        batches = self._batches(n, rng)
        thr = self.divergence_threshold
        v = np.zeros_like(w)
        steps, epochs = 0, 0.0
        diverged = converged = False

        with np.errstate(over="ignore", invalid="ignore"):  # divergence is data, not a crash
            params = [w.copy()]
            losses = [float(loss_fn(w, X, y))]
            gnorms = [float(np.linalg.norm(grad_fn(w, X, y)))]
            for _ in range(self.max_steps):
                idx = next(batches)
                if idx is None:
                    Xb, yb = X, y
                    epochs += 1.0
                else:
                    Xb, yb = X[idx], y[idx]
                    epochs += len(idx) / n
                grad = np.asarray(grad_fn(w, Xb, yb), dtype=float)
                if self.momentum:
                    v = self.momentum * v - self.lr * grad
                    w = w + v
                else:
                    w = w - self.lr * grad
                loss = float(loss_fn(w, X, y))
                gnorm = float(np.linalg.norm(np.asarray(grad_fn(w, X, y), dtype=float)))
                steps += 1
                params.append(np.nan_to_num(w, nan=0.0, posinf=thr, neginf=-thr))
                losses.append(_sanitize(loss, thr))
                gnorms.append(_sanitize(gnorm, thr))
                if ((not np.isfinite(loss)) or abs(loss) > thr
                        or (not np.isfinite(gnorm)) or gnorm > thr
                        or not np.all(np.isfinite(w))):
                    diverged = True
                    break
                if gnorm < self.tol:
                    converged = True
                    break

        return GDResult(
            params=np.asarray(w, dtype=float),
            param_history=np.asarray(params),
            loss_history=np.asarray(losses),
            grad_norm_history=np.asarray(gnorms),
            steps_run=steps,
            epochs_elapsed=epochs,
            converged=converged,
            diverged=diverged,
            mode=self.mode,
            lr=float(self.lr),
            momentum=float(self.momentum),
        )


# ---------------------------------------------------------------------------
# Shared plotting helpers (DRY: used by several scenarios and exercises)
# ---------------------------------------------------------------------------

def plot_loss_curves(ax: plt.Axes, results: dict[str, GDResult],
                     threshold: float | None = None, floor: float | None = None,
                     logy: bool = True, logx: bool = False) -> None:
    """Plot full-data loss histories for several runs on one axis."""
    for label, res in results.items():
        tag = " (diverged)" if res.diverged else ""
        xs = np.arange(1, len(res.loss_history) + 1)  # start at 1 for log axes
        ax.plot(xs, res.loss_history, lw=1.3, label=f"{label}{tag}")
    if logy:
        ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    if threshold is not None:
        ax.axhline(threshold, color="k", ls=":", lw=1.2, label=f"threshold {threshold:.3g}")
    if floor is not None:
        ax.axhline(floor, color="0.35", ls="--", lw=1.2, label=f"OLS floor {floor:.3f}")
    ax.set_xlabel("update index")
    ax.set_ylabel("full-data loss")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="upper right")


def plot_lr_trajectories(results: dict[str, GDResult], filename: str) -> None:
    """Figure 1: iterates on the parabola (left) and loss per step (right)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    ws = np.linspace(-8, 14, 400)
    ax1.plot(ws, (ws - 3.0) ** 2, color="0.55", lw=1.5, label="f(w) = (w - 3)^2")
    for label, res in results.items():
        traj = res.param_history[:, 0]
        inside = np.abs(traj - 3.0) < 11.5  # keep a diverging run from wrecking the axis
        if not inside.any():
            continue
        me = max(1, int(inside.sum()) // 12)
        ax1.plot(traj[inside], (traj[inside] - 3.0) ** 2, "-o", lw=1.1, ms=2.5,
                 markevery=me, label=label + (" (diverged)" if res.diverged else ""))
    ax1.axvline(3.0, color="k", ls=":", lw=1.1)
    ax1.set_xlabel("parameter w")
    ax1.set_ylabel("loss f(w)")
    ax1.set_title("parameter iterates on the parabola")
    ax1.legend(fontsize=7.5, loc="upper center")
    ax1.grid(alpha=0.3)
    plot_loss_curves(ax2, results, logy=True)
    ax2.set_title("loss trajectories per learning rate")
    save_figure(fig, filename)


def plot_batch_modes(results: dict[str, GDResult], updates_per_epoch: dict[str, int],
                     X: np.ndarray, y: np.ndarray, w_star: np.ndarray,
                     floor_mse: float, filename: str) -> None:
    """Figure 2: the dataset, loss per update, and loss per epoch per mode."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    ax1.scatter(X[:, 0], y, s=9, alpha=0.5, color="tab:blue", label="training rows")
    xg = np.linspace(-3, 3, 50)
    ax1.plot(xg, 5 + 2 * xg, color="k", lw=1.5, label="true line 5 + 2x")
    ax1.plot(xg, w_star[0] + w_star[1] * xg, color="tab:red", ls="--", lw=1.5,
             label=f"OLS fit (MSE floor {floor_mse:.3f})")
    ax1.set_xlabel("feature x")
    ax1.set_ylabel("target y")
    ax1.set_title("noisy_linear_200 (seed 42)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)
    plot_loss_curves(ax2, results, floor=floor_mse, logy=True, logx=True)
    ax2.set_title("loss per update (log-log)")
    for label, res in results.items():
        u = updates_per_epoch[label]
        n_epochs = (len(res.loss_history) - 1) // u
        per_epoch = [float(np.mean(res.loss_history[k * u + 1:(k + 1) * u + 1]))
                     for k in range(n_epochs)]
        ax3.plot(np.arange(1, n_epochs + 1), per_epoch, marker="o", ms=3, lw=1.2, label=label)
    ax3.set_yscale("log")
    ax3.axhline(floor_mse, color="0.35", ls="--", lw=1.2, label=f"OLS floor {floor_mse:.3f}")
    ax3.set_xlabel("epoch (full pass over the data)")
    ax3.set_ylabel("mean loss within epoch")
    ax3.set_title("same epochs, different update counts")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=8)
    save_figure(fig, filename)


def plot_minibatch_variance(stats: dict[int, tuple[np.ndarray, float]],
                             est_by_b: dict[int, np.ndarray], g_full: np.ndarray,
                             n: int, filename: str) -> None:
    """Figure 3: rms gradient-estimate error vs batch size, plus raw estimates."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    bs_all = sorted(b for b in stats if b < n)  # the full batch has zero error by construction
    rms = [stats[b][1] for b in bs_all]
    ref = [stats[bs_all[0]][1] / math.sqrt(b) for b in bs_all]
    ax1.plot(bs_all, rms, "o-", lw=1.4, label="measured rms error")
    ax1.plot(bs_all, ref, "k--", lw=1.2, label="rms(1) / sqrt(B) reference")
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xlabel("mini-batch size B")
    ax1.set_ylabel("rms error of gradient estimate")
    ax1.set_title("mini-batch noise shrinks like 1/sqrt(B)")
    ax1.grid(alpha=0.3, which="both")
    ax1.legend(fontsize=8)
    for pos, b in enumerate((1, 16, 64)):
        ests = est_by_b[b][:, 0]
        xs = pos + (np.arange(len(ests)) / len(ests) - 0.5) * 0.45
        ax2.scatter(xs, ests, s=7, alpha=0.45, label=f"B={b}")
    ax2.axhline(g_full[0], color="k", lw=1.4, label="exact full gradient")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["B=1", "B=16", "B=64"])
    ax2.set_xlabel("mini-batch size B (intercept component)")
    ax2.set_ylabel("estimated gradient at w = (0, 0)")
    ax2.set_title("individual estimates vs the exact gradient")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    save_figure(fig, filename)


def plot_momentum_valley(results: dict[str, GDResult], threshold: float,
                         filename: str) -> None:
    """Figure 4: paths inside the ill-conditioned valley and loss curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    xs = np.linspace(-2, 9, 300)
    ys = np.linspace(-1.5, 1.5, 240)
    XX, YY = np.meshgrid(xs, ys)
    ZZ = 0.5 * (XX ** 2 + VALLEY_KAPPA * YY ** 2)
    cf = ax1.contourf(XX, YY, ZZ, levels=np.logspace(-3, 1.72, 16), cmap="viridis")
    fig.colorbar(cf, ax=ax1, label="loss f(x, y)")
    for label, res in results.items():
        ax1.plot(res.param_history[:, 0], res.param_history[:, 1], lw=1.6, label=label)
    ax1.plot(0, 0, "r*", ms=13, label="minimum (0, 0)")
    ax1.set_xlabel("x (shallow direction)")
    ax1.set_ylabel("y (steep direction)")
    ax1.set_title(f"paths in the valley 0.5(x^2 + {VALLEY_KAPPA:g} y^2)")
    ax1.legend(fontsize=7.5)
    plot_loss_curves(ax2, results, threshold=threshold, logy=True)
    ax2.set_title("loss per update (log scale)")
    save_figure(fig, filename)


def plot_nonconvex_landscape(saddle: dict[str, GDResult], wells: dict[str, GDResult],
                             filename: str) -> None:
    """Figure 5: the saddle surface with stuck/escaping paths, and the double well."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    g = np.linspace(-1.4, 1.4, 240)
    XX, YY = np.meshgrid(g, g)
    ZZ = XX ** 2 - YY ** 2
    cf = ax1.contourf(XX, YY, ZZ, levels=np.linspace(-2, 2, 17), cmap="coolwarm")
    fig.colorbar(cf, ax=ax1, label="loss f(x, y)")
    for label, res in saddle.items():
        px, py = res.param_history[:, 0], res.param_history[:, 1]
        inside = (np.abs(px) <= 1.4) & (np.abs(py) <= 1.4)  # clip the escaping run
        ax1.plot(px[inside], py[inside], lw=1.8, label=label)
    ax1.plot(0, 0, "k*", ms=13, label="saddle at origin")
    ax1.set_xlabel("x (minimum direction)")
    ax1.set_ylabel("y (maximum direction)")
    ax1.set_title("saddle point of f(x, y) = x^2 - y^2")
    ax1.legend(fontsize=7.5)
    ws = np.linspace(-3, 3, 400)
    ax2.plot(ws, (ws ** 2 - 4.0) ** 2 + 0.3 * ws, color="0.55", lw=1.5,
             label="f(w) = (w^2 - 4)^2 + 0.3w")
    for label, res in wells.items():
        traj = res.param_history[:, 0]
        me = max(1, len(traj) // 12)
        ax2.plot(traj, (traj ** 2 - 4.0) ** 2 + 0.3 * traj, "-o", ms=2.5, lw=1.1,
                 markevery=me, label=label)
        wf = res.params[0]
        ax2.plot(wf, (wf ** 2 - 4.0) ** 2 + 0.3 * wf, "k*", ms=11)
    ax2.set_xlabel("parameter w")
    ax2.set_ylabel("loss f(w)")
    ax2.set_title("double well: the basin you land in depends on the start")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    save_figure(fig, filename)


def plot_exercise1_lr_sweep(results: dict[str, GDResult], filename: str) -> None:
    """Figure 6 (exercise 1): parameter w per step and loss per step."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    for label, res in results.items():
        xs = np.arange(len(res.loss_history))
        ax1.plot(xs, res.param_history[:, 0], lw=1.2, label=label)
    ax1.axhline(3.0, color="k", ls=":", lw=1.2, label="minimum w* = 3")
    ax1.set_ylim(-10, 20)  # readable window: covers the -7..13 oscillation
    ax1.set_xlabel("update index")
    ax1.set_ylabel("parameter w")
    ax1.set_title("w per step for five learning rates")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    plot_loss_curves(ax2, results, logy=True)
    ax2.set_title("loss per step (log scale)")
    save_figure(fig, filename)


def plot_exercise2_comparison(results: dict[str, GDResult], floor_mse: float,
                               filename: str) -> None:
    """Figure 7 (exercise 2): loss per update and final-loss bars per mode."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    plot_loss_curves(ax1, results, floor=floor_mse, logy=True, logx=True)
    ax1.set_title("loss per update (log-log)")
    labels = list(results.keys())
    finals = [results[k].final_loss for k in labels]
    bars = ax2.bar(range(len(labels)), finals,
                   color=["tab:blue", "tab:orange", "tab:green", "tab:red"])
    ax2.axhline(floor_mse, color="k", ls="--", lw=1.3, label=f"OLS floor {floor_mse:.3f}")
    ax2.bar_label(bars, fmt="%.3f", fontsize=8)
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels([k.replace("mini-batch(32)", "mini-32") for k in labels],
                        fontsize=8, rotation=12)
    ax2.set_ylabel("final full-data MSE after 10 epochs")
    ax2.set_title("final loss per update mode")
    ax2.grid(alpha=0.3, axis="y")
    ax2.legend(fontsize=8)
    save_figure(fig, filename)


def plot_exercise3_momentum_speed(results: dict[str, GDResult], threshold: float,
                                  max_steps: int, filename: str) -> None:
    """Figure 8 (exercise 3): steps-to-threshold bars and loss curves per beta."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    labels = list(results.keys())
    steps = []
    for k in labels:
        st = results[k].steps_to_loss_below(threshold)
        steps.append(st if st is not None else max_steps)
    bars = ax1.bar(range(len(labels)), steps, color="tab:purple")
    ax1.bar_label(bars, fmt="%d", fontsize=9)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel(f"updates until loss < {threshold:.3g}")
    ax1.set_title("steps to threshold vs momentum coefficient")
    ax1.grid(alpha=0.3, axis="y")
    if any(s == max_steps for s in steps):
        ax1.annotate("not reached within budget", xy=(0.02, 0.92), xycoords="axes fraction",
                     fontsize=8)
    plot_loss_curves(ax2, results, threshold=threshold, logy=True)
    ax2.set_title("loss per update for each beta (log scale)")
    save_figure(fig, filename)


# ---------------------------------------------------------------------------
# Scenario 1 (happy path): learning-rate effects on the card's quadratic
# ---------------------------------------------------------------------------

@dataclass
class LearningRateScenario:
    """Run one quadratic under five learning rates; every regime becomes visible.

    Too small crawls, the middle converges, near the edge oscillates, on the
    edge cycles forever, past it diverges (detected and reported, no crash).
    """

    lrs: tuple[float, ...] = (0.001, 0.1, 0.95, 1.0, 1.1)
    w0: float = -7.0
    max_steps: int = 400
    tol: float = 1e-6

    def run(self) -> dict[str, GDResult]:
        section("Scenario 1 — learning-rate effects on f(w) = (w - 3)^2")
        print(f"update rule w := w - lr * 2 (w - 3), start w0 = {self.w0}, "
              f"true minimum w* = 3, curvature L = 2 (stable range 0 < lr < 1)")
        results: dict[str, GDResult] = {}
        for lr in self.lrs:
            trainer = GradientDescentTrainer(lr=lr, max_steps=self.max_steps, tol=self.tol)
            res = trainer.run(quadratic_loss, quadratic_grad, np.array([self.w0]))
            label = f"lr={lr:g}"
            results[label] = res
            print(res.summary(label))
            contraction = abs(1.0 - 2.0 * lr)  # error multiplier per step (theory)
            if res.diverged:
                print(f"      -> diverged: error GROWS by x{contraction:.2f} per step "
                      f"(|1 - 2*lr| > 1); detected and reported, no crash")
            elif res.converged:
                print(f"      -> converged: error shrinks by x{contraction:.2f} per step")
            else:
                reason = ("lr sits on the stability boundary and w cycles "
                          "between two points forever" if contraction >= 1.0
                          else "the step is too small, so progress is too slow")
                print(f"      -> stopped at the step budget: error changes by "
                      f"x{contraction:.2f} per step ({reason})")
        print("\ntheory check: each update multiplies the error (w - 3) by |1 - 2*lr|:")
        for lr in self.lrs:
            print(f"   lr={lr:<7g} |1 - 2*lr| = {abs(1.0 - 2.0 * lr):.3f}")
        plot_lr_trajectories(results, FIG1)
        return results


# ---------------------------------------------------------------------------
# Scenario 2: batch vs mini-batch vs stochastic on the noisy linear dataset
# ---------------------------------------------------------------------------

@dataclass
class BatchModeScenario:
    """Compare the three batch modes for the same number of EPOCHS.

    Fair comparison unit is the epoch (one pass over the data), not the
    update: full batch makes 1 update per epoch, mini-batch(32) makes 7,
    stochastic makes 200 on this 200-row dataset.
    """

    epochs: int = 12
    batch_size: int = 32
    lr_full: float = 0.2
    lr_mini: float = 0.1
    lr_sgd: float = 0.02

    def run(self) -> dict[str, GDResult]:
        section("Scenario 2 — batch vs mini-batch vs stochastic on noisy_linear_200")
        X, y = make_noisy_linear_data()
        w_star, floor_mse = ols_optimum(X, y)
        n = len(X)
        print(f"data: X {X.shape}, y {y.shape}; true line y = 5 + 2x + noise(0.8)")
        print(f"closed-form OLS optimum w* = {np.round(w_star, 4).tolist()} "
              f"with training-MSE floor {floor_mse:.4f} (noise level 0.8^2 = 0.64)")
        configs = [
            ("batch (full)", None, self.lr_full),
            (f"mini-batch({self.batch_size})", self.batch_size, self.lr_mini),
            ("stochastic", 1, self.lr_sgd),
        ]
        results: dict[str, GDResult] = {}
        updates: dict[str, int] = {}
        for label, bs, lr in configs:
            per_epoch = 1 if bs is None else math.ceil(n / bs)
            trainer = GradientDescentTrainer(lr=lr, batch_size=bs, shuffle=True,
                                            max_steps=self.epochs * per_epoch, tol=1e-8)
            res = trainer.run(mse_loss, mse_grad, np.zeros(2), X=X, y=y)
            results[label] = res
            updates[label] = per_epoch
            print(res.summary(label))
            print(f"      -> {per_epoch} update(s) per epoch; gap to OLS floor: "
                  f"{res.final_loss - floor_mse:+.4f}")
        print("\npath noise (std over the tail of each loss history):")
        for label, res in results.items():
            # cap the window for short runs: full batch has only 13 records
            window = min(50, max(2, len(res.loss_history) // 2))
            tail = res.loss_history[-window:]
            print(f"   {label:<18} final={res.final_loss:8.4f}  "
                  f"tail-noise={float(np.std(tail)):.4f}")
        print("   -> mini-batch and stochastic gradients are noisy ESTIMATES of the "
              "full gradient: same destination, jumpier ride")
        plot_batch_modes(results, updates, X, y, w_star, floor_mse, FIG2)
        return results


# ---------------------------------------------------------------------------
# Scenario 3: momentum on an ill-conditioned valley
# ---------------------------------------------------------------------------

@dataclass
class MomentumScenario:
    """Same objective, three optimizers: small-lr plain, edge-lr plain, momentum.

    The valley 0.5 (x^2 + 40 y^2) punishes plain GD: lr must stay below
    2 / 40 = 0.05 for stability, but small lr crawls along x. Momentum at the
    SAME small lr accumulates velocity along the valley and is ~5x faster.
    """

    lr_slow: float = 0.01
    lr_fast: float = 0.048
    beta: float = 0.9
    w0: tuple[float, float] = (8.0, 1.0)
    max_steps: int = 700
    loss_fraction: float = 1e-4

    def run(self) -> dict[str, GDResult]:
        section("Scenario 3 — momentum vs plain gradient descent in a steep valley")
        w0 = np.array(self.w0)
        f0 = valley_loss(w0)
        threshold = f0 * self.loss_fraction
        print(f"objective 0.5 (x^2 + {VALLEY_KAPPA:g} y^2): walls are "
              f"{VALLEY_KAPPA:g}x steeper than the floor; start {self.w0}, "
              f"f(w0) = {f0:g}")
        print(f"plain GD needs lr < 2 / {VALLEY_KAPPA:g} = {2 / VALLEY_KAPPA:g} for "
              f"stability; target: loss < {self.loss_fraction:g} * f(w0) = {threshold:.4g}")
        configs = [
            (f"plain lr={self.lr_slow:g}", dict(lr=self.lr_slow)),
            (f"plain lr={self.lr_fast:g} (near edge)", dict(lr=self.lr_fast)),
            (f"momentum lr={self.lr_slow:g} beta={self.beta:g}",
             dict(lr=self.lr_slow, momentum=self.beta)),
        ]
        results: dict[str, GDResult] = {}
        for label, kwargs in configs:
            trainer = GradientDescentTrainer(max_steps=self.max_steps, tol=0.0, **kwargs)
            res = trainer.run(valley_loss, valley_grad, w0)
            results[label] = res
            st = res.steps_to_loss_below(threshold)
            print(res.summary(label))
            print(f"      -> updates until loss < {threshold:.4g}: "
                  f"{st if st is not None else f'not reached in {self.max_steps}'}")
        plain = results[f"plain lr={self.lr_slow:g}"].steps_to_loss_below(threshold)
        mom = results[f"momentum lr={self.lr_slow:g} beta={self.beta:g}"].steps_to_loss_below(threshold)
        if plain is not None and mom is not None:
            print(f"\n   -> at the SAME learning rate momentum needed {mom} updates "
                  f"vs {plain} for plain GD: {plain / mom:.1f}x fewer steps")
        print("   -> the edge-lr plain run zigzags across the steep walls; the "
              "momentum path is smooth (see the contour figure)")
        plot_momentum_valley(results, threshold, FIG4)
        return results


# ---------------------------------------------------------------------------
# Scenario 4: nonconvex landscapes — saddles, local minima, plateaus
# ---------------------------------------------------------------------------

@dataclass
class NonconvexLandscapeScenario:
    """Show a saddle trap and escape, a local (non-global) minimum, a plateau,
    and the seeded random-matrix evidence that saddles dominate in high dims."""

    saddle_lr: float = 0.05
    saddle_max_steps: int = 400
    dims: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)
    trials: int = 2000

    def run(self) -> None:
        section("Scenario 4 — nonconvex landscapes: saddles, local minima, plateaus")
        saddle: dict[str, GDResult] = {}
        stuck = GradientDescentTrainer(lr=self.saddle_lr, max_steps=self.saddle_max_steps,
                                       tol=1e-6).run(saddle_loss, saddle_grad,
                                                     np.array([0.6, 0.0]))
        print(stuck.summary("start on ridge (0.6, 0.0)"))
        print("      -> flagged converged, but the origin is a SADDLE: minimum along "
              "x, maximum along y; a tiny gradient does not imply a minimum")
        escape = GradientDescentTrainer(lr=self.saddle_lr, max_steps=self.saddle_max_steps,
                                        tol=1e-6).run(saddle_loss, saddle_grad,
                                                      np.array([0.6, 0.05]))
        print(escape.summary("start off ridge (0.6, 0.05)"))
        print("      -> escaped along -y and the loss ran toward -infinity "
              "(x^2 - y^2 is unbounded below); divergence detected, no crash")
        saddle["stuck run (0.6, 0.0)"] = stuck
        saddle["escape run (0.6, 0.05)"] = escape

        wells: dict[str, GDResult] = {}
        for label, start in [("start w0=+1.5", np.array([1.5])),
                             ("start w0=-1.5", np.array([-1.5]))]:
            res = GradientDescentTrainer(lr=0.05, max_steps=200, tol=1e-6).run(
                double_well_loss, double_well_grad, start)
            wells[label] = res
            print(res.summary(label))
        print("      -> the +1.5 start parks at the LOCAL minimum (w ~ +2.0, loss ~ "
              "+0.6); the -1.5 start finds the GLOBAL one (w ~ -2.0, loss ~ -0.6)")

        print("\nplateau comparison from w0 = 2 with lr = 0.05 (tol 1e-6):")
        for name, lf, gf in [("f(w) = w^2  (bowl, no plateau)", square_loss, square_grad),
                             ("f(w) = w^4  (plateau near 0)", quartic_loss, quartic_grad)]:
            res = GradientDescentTrainer(lr=0.05, max_steps=400, tol=1e-6).run(lf, gf,
                                                                               np.array([2.0]))
            print(res.summary(name))
        print("      -> w^2 converges quickly; w^4 still crawls after 400 steps "
              "because its gradient 4 w^3 vanishes near 0: a plateau")

        self.saddle_vs_local_minima_experiment()
        plot_nonconvex_landscape(saddle, wells, FIG5)

    def saddle_vs_local_minima_experiment(self) -> None:
        """Sample random stationary points; count how many are local minima.

        A symmetric matrix A defines f(z) = z' A z / 2 whose origin is a
        stationary point; it is a local minimum iff all eigenvalues of A are
        positive. The card's claim: in high dimensions, saddle points are the
        more common obstacle than local minima.
        """
        print(f"\nrandom stationary points: local-minimum fraction "
              f"({self.trials} trials per dimension, seed {SEED})")
        rng = np.random.default_rng(SEED)
        for d in self.dims:
            pd = 0
            for _ in range(self.trials):
                R = rng.standard_normal((d, d))
                A = 0.5 * (R + R.T)
                if np.min(np.linalg.eigvalsh(A)) > 0.0:
                    pd += 1
            print(f"   d={d}: {pd}/{self.trials} local minima "
                  f"(fraction {pd / self.trials:.4f})")
        print("   -> the fraction collapses as dimension grows: a random stationary "
              "point in high dimensions is almost surely a saddle (the card's point)")


# ---------------------------------------------------------------------------
# Edge cases and card pitfalls
# ---------------------------------------------------------------------------

@dataclass
class EdgeCaseDemo:
    """Invalid inputs, empty data, the unshuffled-data pitfall, and gradient
    variance — every one reported clearly instead of failing silently."""

    batch_size: int = 16
    epochs: int = 8
    lr: float = 0.05
    variance_batch_sizes: tuple[int, ...] = (1, 4, 16, 64, 200)
    variance_draws: int = 400

    def run(self) -> None:
        section("Edge cases — invalid inputs, empty data, shuffling, gradient noise")
        self.invalid_learning_rates()
        self.empty_dataset()
        self.mismatched_lengths()
        self.no_shuffle_effect()
        self.minibatch_gradient_variance()

    def invalid_learning_rates(self) -> None:
        """Zero / negative / non-numeric learning rates raise immediately."""
        print("\ninvalid learning rates (constructed on purpose, errors caught):")
        for bad in (0, -0.5, "big", None):
            try:
                GradientDescentTrainer(lr=bad)
            except (TypeError, ValueError) as exc:
                print(f"   lr={bad!r:>8} -> {type(exc).__name__}: {exc}")
            else:  # pragma: no cover - should never happen
                print(f"   lr={bad!r} was accepted, which would be a bug")

    def empty_dataset(self) -> None:
        """An empty dataset is rejected with an informative message."""
        print("\nempty dataset:")
        try:
            GradientDescentTrainer(lr=0.1).run(mse_loss, mse_grad, np.zeros(2),
                                               X=np.empty((0, 1)), y=np.empty(0))
        except ValueError as exc:
            print(f"   -> ValueError: {exc}")

    def mismatched_lengths(self) -> None:
        """X and y must have the same number of rows."""
        print("\nmismatched X / y lengths:")
        X, y = make_noisy_linear_data()
        try:
            GradientDescentTrainer(lr=0.1).run(mse_loss, mse_grad, np.zeros(2),
                                               X=X, y=y[:-1])
        except ValueError as exc:
            print(f"   -> ValueError: {exc}")

    def no_shuffle_effect(self) -> None:
        """Card pitfall: forgetting to shuffle between epochs.

        Sorting the rows by x makes every fixed batch a narrow slice of the
        input range, so each update direction is a biased snapshot; the
        shuffled control run sees representative batches every epoch.
        """
        print(f"\nthe unshuffled-data pitfall (mini-batch {self.batch_size}, "
              f"lr {self.lr}, {self.epochs} epochs, rows sorted by x):")
        X, y = make_noisy_linear_data()
        order = np.argsort(X[:, 0])
        X, y = X[order], y[order]  # worst case for fixed-order batching
        n = len(X)
        per_epoch = math.ceil(n / self.batch_size)
        results: dict[bool, GDResult] = {}
        for shuffle in (True, False):
            trainer = GradientDescentTrainer(lr=self.lr, batch_size=self.batch_size,
                                            shuffle=shuffle,
                                            max_steps=self.epochs * per_epoch,
                                            tol=1e-9)
            res = trainer.run(mse_loss, mse_grad, np.zeros(2), X=X, y=y)
            results[shuffle] = res
            epoch_ends = [float(res.loss_history[k * per_epoch])
                          for k in range(1, self.epochs + 1)]
            print(f"   shuffle={str(shuffle):<5} epoch-end losses: "
                  f"{[round(v, 3) for v in epoch_ends]}")
        shuffled, unshuffled = results[True], results[False]
        print(f"   -> after epoch 1: shuffled {shuffled.loss_history[per_epoch]:.4f} "
              f"vs unshuffled {unshuffled.loss_history[per_epoch]:.4f}; after "
              f"{self.epochs} epochs: {shuffled.final_loss:.4f} vs "
              f"{unshuffled.final_loss:.4f}")
        print("   -> early unshuffled batches are narrow x-slices, so the first "
              "epochs run behind the shuffled control; each epoch still sees "
              "every row once, so both reach the floor on this small convex "
              "problem — the pitfall bites hardest early, across few epochs, "
              "and on nonconvex objectives (the card's 'forgetting to shuffle' "
              "pitfall)")

    def minibatch_gradient_variance(self) -> None:
        """Card pitfall: treating a mini-batch gradient as the exact gradient.

        At one fixed parameter setting, sample hundreds of batches per size,
        compare each estimate with the exact full gradient, and show the
        spread shrinking only like 1 / sqrt(B) while the mean stays unbiased.
        """
        print(f"\nmini-batch gradient variance at w = (0, 0) "
              f"({self.variance_draws} draws per size, seed {SEED}):")
        X, y = make_noisy_linear_data()
        n = len(X)
        w_probe = np.zeros(2)
        g_full = mse_grad(w_probe, X, y)
        print(f"   exact full-batch gradient = {np.round(g_full, 4).tolist()}")
        rng = np.random.default_rng(SEED)
        stats: dict[int, tuple[np.ndarray, float]] = {}
        est_by_b: dict[int, np.ndarray] = {}
        for B in self.variance_batch_sizes:
            if B >= n:  # the whole dataset at once IS the exact gradient
                ests = np.tile(g_full, (self.variance_draws, 1))
            else:
                draws = []
                for _ in range(self.variance_draws):
                    idx = rng.integers(0, n, B)  # ONE index set for both X and y
                    draws.append(mse_grad(w_probe, X[idx], y[idx]))
                ests = np.stack(draws)
            mean_est = ests.mean(axis=0)
            rms = float(np.sqrt(np.mean((ests - g_full) ** 2)))
            stats[B] = (mean_est, rms)
            est_by_b[B] = ests
            print(f"   B={B:<4d} mean={np.round(mean_est, 4).tolist()} "
                  f"|mean-exact|={np.linalg.norm(mean_est - g_full):.4f} rms={rms:.4f}")
        rms1 = stats[1][1]
        print("   rms(B) / rms(1) vs the 1/sqrt(B) prediction:")
        for B in self.variance_batch_sizes:
            if B < n:
                print(f"   B={B:<4d} measured {stats[B][1] / rms1:.3f}   "
                      f"predicted {1 / math.sqrt(B):.3f}")
        print("   -> the mean of the estimates matches the exact gradient "
              "(unbiased), but a mini-batch gradient is an ESTIMATE: its noise "
              "only shrinks with sqrt(B), never to zero")
        plot_minibatch_variance(stats, est_by_b, g_full, n, FIG3)


# ---------------------------------------------------------------------------
# Exercise solutions (section 10 of the docstring)
# ---------------------------------------------------------------------------

@dataclass
class Exercise1Solution:
    """Answer to exercise 1: GD trajectories on a quadratic for several rates.

    Uses a different rate set than scenario 1 so the two figures complement
    each other: 0.0005 (too small), 0.05 and 0.3 (well behaved), 0.7
    (oscillating but converging), 1.0 (on the stability boundary, never ends).
    """

    lrs: tuple[float, ...] = (0.0005, 0.05, 0.3, 0.7, 1.0)
    w0: float = -7.0
    max_steps: int = 600
    tol: float = 1e-6

    def run(self) -> dict[str, GDResult]:
        section("Exercise 1 — learning-rate sweep on f(w) = (w - 3)^2 (solution)")
        print("predicted steps to |grad| < 1e-6: rate |1-2*lr| shrinks 10 to 5e-7, "
              "so steps = ceil(ln(5e-8) / ln(rate))")
        results: dict[str, GDResult] = {}
        for lr in self.lrs:
            trainer = GradientDescentTrainer(lr=lr, max_steps=self.max_steps, tol=self.tol)
            res = trainer.run(quadratic_loss, quadratic_grad, np.array([self.w0]))
            label = f"lr={lr:g}"
            results[label] = res
            rate = abs(1.0 - 2.0 * lr)
            predicted = math.ceil(math.log(5e-8) / math.log(rate)) if rate < 1 else None
            print(res.summary(label))
            if res.diverged:
                print("      -> diverged (rate > 1)")
            elif res.converged:
                print(f"      -> theory predicted {predicted} steps "
                      f"(rate {rate:.3f}); actual {res.steps_run}")
            else:
                reason = ("lr=1.0 sits exactly on the stability boundary and "
                          "cycles forever" if rate >= 1.0
                          else "the rate is too close to 1 to finish in budget")
                print(f"      -> not converged within {self.max_steps} steps "
                      f"(rate {rate:.3f}; {reason})")
        plot_exercise1_lr_sweep(results, FIG6)
        return results


@dataclass
class Exercise2Solution:
    """Answer to exercise 2: batch vs mini-batch vs stochastic updates, plus
    the unshuffled mini-batch variant, for 10 equal epochs on the dataset."""

    epochs: int = 10
    batch_size: int = 32
    lr_full: float = 0.2
    lr_mini: float = 0.1
    lr_sgd: float = 0.02

    def run(self) -> dict[str, GDResult]:
        section("Exercise 2 — batch vs mini-batch vs stochastic (solution)")
        X, y = make_noisy_linear_data()
        _, floor_mse = ols_optimum(X, y)
        n = len(X)
        order = np.argsort(X[:, 0])
        Xu, yu = X[order], y[order]  # sorted rows for the unshuffled variant
        per_epoch = math.ceil(n / self.batch_size)
        print(f"OLS floor {floor_mse:.4f}; every mode gets {self.epochs} epochs "
              f"(= {self.epochs} / {self.epochs * per_epoch} / "
              f"{self.epochs * n} updates)")
        specs = [
            ("batch (full)", dict(lr=self.lr_full, batch_size=None,
                                  max_steps=self.epochs), X, y),
            (f"mini-batch({self.batch_size})",
             dict(lr=self.lr_mini, batch_size=self.batch_size,
                  max_steps=self.epochs * per_epoch, shuffle=True), X, y),
            ("stochastic", dict(lr=self.lr_sgd, batch_size=1,
                               max_steps=self.epochs * n, shuffle=True), X, y),
            ("mini-batch-unshuffled",
             dict(lr=self.lr_mini, batch_size=self.batch_size,
                  max_steps=self.epochs * per_epoch, shuffle=False), Xu, yu),
        ]
        results: dict[str, GDResult] = {}
        for label, kwargs, Xd, yd in specs:
            trainer = GradientDescentTrainer(**kwargs)
            res = trainer.run(mse_loss, mse_grad, np.zeros(2), X=Xd, y=yd)
            results[label] = res
            print(res.summary(label))
            print(f"      -> gap to OLS floor: {res.final_loss - floor_mse:+.4f}")
        print("\n   -> batch sits on the OLS floor; mini-batch and stochastic end "
              "above it (gradient noise); the unshuffled twin lands close to "
              "the shuffled one — on a convex objective, full epochs wash out "
              "row order (the early-epoch cost of not shuffling shows in the "
              "edge-case demo)")
        plot_exercise2_comparison(results, floor_mse, FIG7)
        return results


@dataclass
class Exercise3Solution:
    """Answer to exercise 3: momentum vs no-momentum convergence speed.

    Sweeps beta over 0.0, 0.5, 0.9, 0.97 at a fixed lr on the steep valley and
    counts updates until the loss drops below 1e-4 of its starting value.
    """

    betas: tuple[float, ...] = (0.0, 0.5, 0.9, 0.97)
    lr: float = 0.01
    w0: tuple[float, float] = (8.0, 1.0)
    max_steps: int = 700
    loss_fraction: float = 1e-4

    def run(self) -> dict[str, GDResult]:
        section("Exercise 3 — momentum vs no-momentum convergence speed (solution)")
        w0 = np.array(self.w0)
        threshold = valley_loss(w0) * self.loss_fraction
        print(f"valley objective, fixed lr={self.lr}, start {self.w0}; target "
              f"loss < {threshold:.4g} (seeded, deterministic)")
        results: dict[str, GDResult] = {}
        for beta in self.betas:
            trainer = GradientDescentTrainer(lr=self.lr, momentum=beta,
                                            max_steps=self.max_steps, tol=0.0)
            res = trainer.run(valley_loss, valley_grad, w0)
            label = f"beta={beta:g}"
            results[label] = res
            st = res.steps_to_loss_below(threshold)
            print(res.summary(label))
            print(f"      -> updates to threshold: "
                  f"{st if st is not None else f'not reached in {self.max_steps}'}")
        print("\n   -> momentum helps only up to a point: beta=0.9 is fastest "
              "here, while beta=0.97 carries so much inertia that the dominant "
              "mode slows again (velocity overshoots and takes longer to settle)")
        plot_exercise3_momentum_speed(results, threshold, self.max_steps, FIG8)
        return results


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------

def eli5_walkthrough() -> None:
    """Narrate the raw update loop as if explaining it to a 5-year-old.

    The loop below is deliberately written out by hand (no trainer class) so
    the update rule is completely visible on 6 lines.
    """
    section("ELI5 walkthrough — hiking down a foggy hill with tiny steps")
    print("Imagine the loss is the height of a foggy hill and w is where you stand.")
    print("You cannot see the bottom; you can only feel the slope under your boots.")
    print("Rule: step the OPPOSITE way from the uphill slope, a little at a time.")
    w = 0.0
    lr = 0.1
    print(f"\nwe start at w = {w:.1f}; the true bottom of this hill is at w = 3")
    for step in range(1, 9):
        slope = 2.0 * (w - 3.0)      # the gradient of f(w) = (w - 3)^2
        move = lr * slope
        w_new = w - move             # walk AGAINST the slope
        print(f"step {step}: slope {slope:+7.3f} | move -lr*slope {-move:+7.3f} "
              f"| w: {w:6.3f} -> {w_new:6.3f}")
        w = w_new
    print(f"\nafter 8 steps we are at w = {w:.3f} and every step got closer to 3")
    print("if lr were tiny we would still be near the start; if lr were huge we")
    print("would jump over the valley and land higher up, or bounce across forever.")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    """Run every scenario, edge case, exercise solution, and save all figures."""
    random.seed(SEED)
    np.random.seed(SEED)
    print("MATH-010 — Optimization Basics: Gradient Descent, Learning Rates, "
          "and Local Minima")
    print(f"numpy {np.__version__}, matplotlib {matplotlib.__version__}; "
          f"all randomness seeded with {SEED}")
    print(f"figures are saved under: {FIGURES_DIR}")
    eli5_walkthrough()
    LearningRateScenario().run()
    BatchModeScenario().run()
    MomentumScenario().run()
    NonconvexLandscapeScenario().run()
    EdgeCaseDemo().run()
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()
    print("\nAll scenarios, edge cases and exercise solutions completed; "
          "figures are in the folder above.")


if __name__ == "__main__":
    main()
