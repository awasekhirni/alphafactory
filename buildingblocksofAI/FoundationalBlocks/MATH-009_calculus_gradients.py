"""MATH-009 -- Calculus: Derivatives, Chain Rule, Partial Derivatives, and Gradients.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

Self-contained learning module for card MATH-009 of the 37-card AI curriculum. Run
`python3 MATH-009_calculus_gradients.py` (a few seconds, CPU only): it prints a guided
tour of derivatives, the chain rule, partial derivatives, gradients and directional
derivatives, runs every scenario and exercise solution, and saves three figures.

1. Concept Summary (ELI5)
-------------------------
Imagine standing on a smooth hill. The derivative tells you how steep the ground is
right under your feet: a big number means steep, zero means flat. If your position has
two knobs (east and north), a partial derivative asks "how steep is it if I turn ONLY
the east knob?", holding the other still. Collect one slope per knob and you get the
gradient: an arrow pointing in the direction of steepest uphill, with length equal to
that steepest slope. The chain rule handles hills inside hills: when turning one knob
also moves another knob, multiply the two little slopes to get the total slope.
Training a network is sliding downhill, so you step AGAINST the gradient arrow.

2. Use Cases
-----------
Use case 1 -- Debugging gradient flow in a small model.
When a small model refuses to train, the first suspect is gradient flow: do derivatives actually reach every parameter? This module rehearses the exact failure the card warns about: when you differentiate sin(x^2) and drop the inner derivative, you silently lose the factor 2x, and every gradient downstream of that mistake is wrong by the same factor. The chain-rule scenario prints the correct value, the mistaken value, and the missing factor side by side, so the bug becomes visible instead of mysterious. The two-layer MLP exercise then walks a full backward pass by hand: the error signal starts at the output, and each layer multiplies the incoming signal by its own local derivative before passing it further back. A parameter whose gradient stays at zero is telling you something concrete: a saturated tanh (its local derivative 1 - tanh(z)^2 collapses toward zero for large inputs), or a path in your code that is simply disconnected. Comparing your hand-derived gradient against a central finite-difference gradient, as the shared helper in this module does, localizes the broken layer in seconds. Printing the function value along the trajectory, the way the sign-scenario table does, turns "training is stuck" into a measurable statement you can act on.

Use case 2 -- Deriving custom loss functions by hand.
Every custom loss starts on paper, not in code: write the loss as a composition of simple pieces, differentiate from the outside inward with the chain rule, and only then translate the result into array operations. The card's worked function f(x, y) = x^2*y + sin(x) trains exactly this muscle: the partial derivative with respect to x needs the product rule on x^2*y plus the chain rule on sin(x), while the partial with respect to y is simply x^2 because sin(x) is frozen while y moves. Real losses have the same shape: a mean, a logarithm, an exponential, and your model's output all nested inside each other. The workflow scenario shows the paper answer (2xy + cos(x), x^2) next to a numerical answer computed from the function itself, and requires that they agree, which is the cheapest regression test a loss implementation can have. The module also demonstrates a deliberately wrong gradient that drops the cos(x) term, and shows the numerical check failing loudly, which is precisely the failure signal the card lists. When you derive by hand, write the chain rule explicitly, one factor per line, exactly as the card's best practices demand; most silent training bugs are a missing factor that a single finite-difference check would have caught.

Use case 3 -- Understanding optimizer behavior (why minus the gradient).
Optimizers are understandable only through calculus: plain gradient descent repeats p <- p - eta * grad, and the minus sign is the whole story. Gradients point in the direction of steepest ascent, so to minimize a loss you must step against them. The gradient-sign scenario demonstrates both directions: stepping along +grad makes the function value rise at every step, stepping along -grad makes it fall, and flipping the sign by mistake quietly turns your optimizer into a loss maximizer. That is why the card lists "ignoring the sign of the gradient" as a pitfall. Step size and gradient magnitude interact: the scenario uses a small fixed step so the decrease is monotone, and the same walk with a much larger step can overshoot, which is the intuition behind learning-rate tuning. The step-size sweep gives the numeric twin of that lesson: the error of a finite difference first falls like h^2 and then rises again as round-off takes over. Gradient norms, printed per step, tell you whether the optimizer is stalling (tiny norms), progressing (healthy norms), or about to explode (norms growing every step) -- a diagnostic this module's tables make concrete. Understanding exactly what the optimizer consumes makes its knobs stop being folklore.

Use case 4 -- Verifying analytic gradients numerically (the gradcheck habit).
Any gradient you derive, by hand or in code, is a claim, and finite differences are the independent witness. The shared base class in this module implements the check once: perturb each coordinate by a small h, evaluate the function at both shifted points, and divide the difference by 2h; every scenario and every exercise reuses that single implementation. This mirrors torch.autograd.gradcheck, the tool the card recommends for custom functions, and it works identically with or without PyTorch installed. The second exercise solution verifies the gradient of f(x, y) = x^2*y + sin(x) at six seed-fixed points and reports a maximum relative error far below the 1e-6 tolerance. It then swaps in a plausible but wrong gradient that omits cos(x), and the same check flags it immediately, which is the card's failure signal "analytic and numerical gradients disagree" happening live. The relative-error formula divides by 1 + |analytic| + |numeric| so that tiny gradients are not held to an unfair absolute standard. Before blaming the optimizer, the data, or the initialization, spend one minute letting arithmetic confirm that your gradient is what you believe it is, and keep the check in a unit test so it guards the code forever after every change.

Use case 5 -- Choosing finite-difference step sizes.
The card lists "numerical gradients are sensitive to step size" as a limitation, and the step-size scenario quantifies it. Central differences approximate a derivative by the slope of a short chord; the chord is straight but the function curves, so a big h leaves truncation error that shrinks like h^2. A tiny h creates the opposite problem: f(x + h) and f(x - h) become nearly identical numbers, and their difference drowns in floating-point round-off that grows like machine epsilon divided by h. Between the two regimes sits a sweet spot. The scenario sweeps h from 1e-1 down to 1e-10, tabulates the absolute error against the analytic gradient of f(x, y) = x^2*y + sin(x), and reports the best h, which lands near 1e-5 to 1e-6 in double precision. The companion figure plots the two regimes as crossing straight lines on a log-log chart, the characteristic V shape, with forward differences added for contrast since they converge at half the slope. Use central differences, never assume smaller is automatically better, and expect the optimal h to shift when your function's values are much larger or smaller than one. When a gradcheck fails at one step size, retry at another before rewriting your derivation from scratch.

Use case 6 -- Reading gradients as directions: steepest ascent.
The gradient is not just a tuple of partial derivatives; geometrically it is an arrow, and both its length and its direction carry meaning. The directional derivative D_u f = grad f . u (for a unit direction u) tells you the slope of the function when you walk in any direction you choose, not just along the coordinate axes. The scenario computes D_u at (x, y) = (1.0, 2.0) for several directions: east, north, the diagonal, the gradient's own direction, its negative, and a direction perpendicular to it. Along the gradient the value equals the gradient's length (the largest possible slope); along the negative gradient it is equally large but negative; perpendicular to the gradient it is essentially zero, which is exactly the tangent direction of a level curve. A sweep over 720 directions confirms numerically that no direction beats the gradient, matching the card's principle that gradients point in the direction of steepest ascent. The third figure draws the full picture: a contour map with unit arrows showing each point's steepest-ascent direction, a gradient-descent path walking against the arrows, and the directional derivative as a cosine wave over direction angle. Reading optimizers and momentum through this geometric lens is what turns "steepest descent" from a name into a picture.

Use case 7 -- Backpropagation as the chain rule on computation graphs.
The card's central claim is that backpropagation is the chain rule applied to computation graphs, and the MLP exercise makes that concrete on a network small enough to hold in your head. A two-layer network is a composition: affine, then tanh, then affine again. The derivative of the output with respect to a first-layer weight multiplies three local derivatives: the output layer, the tanh (whose local derivative is 1 - tanh(z)^2), and the first affine layer -- the card's "product of derivatives" principle. The exercise computes all nineteen parameter gradients by hand as explicit array products, flattens them into one vector, and hands the same network to the shared finite-difference helper; the maximum relative error comes out far below 1e-6. That agreement is the whole magic trick revealed: automatic differentiation is not guessing, it is bookkeeping for exactly these products. Knowing this pays off in practice: when autograd reports a non-differentiable operation, you can see which local derivative is missing; when you write a custom torch.autograd.Function, you know what gradcheck is comparing against; when gradients vanish or explode, you know which product of derivatives is to blame. The card's advice to write the chain rule out explicitly during derivation is the pen-and-paper version of the same discipline this exercise performs in code.

3. Assumptions
--------------
- Python 3.12.16, Linux, CPU-only, no network at run time; imports are stdlib,
  numpy 2.1.3 and matplotlib 3.9.2 (Agg backend) only -- scipy/pandas/sklearn
  are not needed for this topic and are not imported.
- torch is OPTIONAL (interpretation of the card's PyTorch workflow): the import
  is guarded with try/except ImportError. Without torch the module prints
  "SKIPPED (torch unavailable)" for the autograd check and still exits 0;
  central finite differences are the primary verification reference either way.
- Derivatives are hand-derived formulas written as code (no symbolic algebra
  system); every claim is verified numerically, the card's own evaluation
  method ("numerical gradient check").
- All data are synthetic, generated in-module with seed 42 (section 4); no
  external datasets, URLs, licenses or metrics are fabricated. Deterministic:
  seeds fixed at import and re-seeded in main(); only figures/ is written.

4. Source Datasets
------------------
All datasets are synthetic, generated by this module, released as CC0; nothing is
downloaded. The module-level seed is 42, re-seeded inside main() so every run is
identical.
- Toy scalar field (workflow, scenarios, figures): f(x, y) = x^2*y + sin(x) from
  the card itself, evaluated on deterministic linspace grids (not random).
- Exercise 1 network: input x (shape (4,)) and flat parameters theta (shape
  (19,): W1 3x4 + b1 (3,) + W2 (1,3) + b2 (1,)), drawn as 0.5 * standard_normal
  (weights) and 0.1 * standard_normal (biases) from np.random.RandomState(42);
  generated in Exercise1Solution.build().
- Exercise 2 verification points: 6 points, shape (6, 2), uniform in [-2, 2]^2
  from np.random.RandomState(42); Exercise2Solution.run().
- Exercise 3 quadratic form: A (3, 3), v0 (3,) and u (3,), standard normal from
  np.random.RandomState(42); Exercise3Solution.run().

5. Working Code
---------------
- ScalarField (base class, the DRY core): input validation (TypeError for
  non-numeric input, ValueError for wrong shape / NaN / inf / non-positive
  step h), central-difference numerical_gradient,
  numerical_directional_derivative, and gradient_error (gradcheck-style
  relative error), all reused by every scenario and exercise.
- ToyScalarField: f(x, y) = x^2*y + sin(x), gradient (2xy + cos x, x^2).
  QuadraticFormField: Q(v) = v^T A v, gradient (A + A^T) v. MLPScalarField:
  two-layer MLP output over its 19 flattened parameters, analytic_gradient
  implemented as hand-written backpropagation.
- WorkflowScenario: the card's workflow -- analytic gradient, central finite
  differences, guarded PyTorch autograd cross-check at (1.0, 2.0).
- Edge cases (card pitfalls): demo_chain_rule (dropped inner derivative),
  demo_partial_vs_total, GradientSignScenario (gradient sign),
  StepSizeScenario (step-size sensitivity), demo_directional_derivative
  (steepest ascent), demo_input_validation (types, shapes, NaN, bad h).
- Exercise1Solution / Exercise2Solution / Exercise3Solution,
  eli5_walkthrough(), three figure functions, main().

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): a plain-language tour with tiny numbers -- the slope
under your feet on f(x) = x^2, the two knobs of f(x, y), the gradient arrow,
six downhill steps, and hills inside hills (the chain rule).

7. Visualization
-----------------
- figures/MATH009_fig1_derivative_slope.png -- f(x) = x^2 with tangent lines at
  three points, next to the derivative function f'(x) = 2x.
- figures/MATH009_fig2_step_size_error.png -- absolute finite-difference error
  vs step size h (log-log) with truncation and round-off reference lines,
  central vs forward differences.
- figures/MATH009_fig3_gradient_field_and_descent.png -- contour map of f(x, y)
  with unit steepest-ascent arrows and a gradient-descent path, plus the
  directional derivative at (1, 2) as a function of direction.

8. Expected Outcomes
---------------------
Deterministic (fixed seeds); the values below are what a correct run prints.
- Workflow at (x, y) = (1.0, 2.0): analytic gradient (4.5403023059, 1.0000000000);
  central differences (h = 1e-5) agree to relative error < 1e-8 (typically
  ~1e-11) -> PASS at tolerance 1e-6. With torch the autograd line matches to
  < 1e-7; without it the run prints "SKIPPED (torch unavailable)" and exits 0.
- Chain rule: at x = 2.0 the correct derivative of sin(x^2) is -2.614574, the
  dropped-inner version -0.653644 (off by the factor 2x = 4); at x = 0.5 they
  coincide by luck (2x = 1). exp(sin(x^2)) matches numerics to < 1e-7.
- Partial vs total at x = 1.5 (y = x^2): partial 2.25, chain term 4.50, total
  6.75; both match their central-difference checks to ~1e-10.
- Gradient sign from (1.0, 2.0), 5 steps of 0.05: f rises from 2.841471 along
  +grad, falls along -grad; both monotone -> True / True.
- Step size: central error falls like h^2 to ~1e-11 near h = 1e-5, then rises
  to ~1e-6 at h = 1e-10 (round-off); best sampled h is 1e-5 or 1e-6.
- Directional derivatives at (1.0, 2.0): |grad| = 4.6491; along +grad
  D = 4.6491 (the maximum), along -grad D = -4.6491, perpendicular D ~ 0
  (< 1e-6); the steepest of 720 directions is the gradient's own angle.
- Exercise 1: hand backprop matches finite differences over all 19 parameters,
  max relative error < 1e-8 -> PASS at tolerance 1e-6.
- Exercise 2: the correct claim passes at all 6 points (< 1e-8); the control
  claim without cos(x) fails with error >= 1e-2.
- Exercise 3: analytic u^T (A + A^T) v0 matches the central difference along u
  to < 1e-9, and the gradient direction is steeper than u.
- All three figure files are written under figures/ and are non-blank.

9. Exercises
------------
Exercise 1: differentiate the output of the two-layer MLP
o = W2 tanh(W1 x + b1) + b2 with respect to every weight and bias. Hints: start
from do/do = 1; the local derivative of tanh at z is 1 - tanh(z)^2; a weight's
gradient is (upstream signal) times (that weight's input); check against
MLPScalarField.numerical_gradient.
Exercise 2: verify the claimed gradient (2xy + cos x, x^2) of
f(x, y) = x^2*y + sin(x) at points of your own choosing. Hints: central
differences (f(p + h e_i) - f(p - h e_i)) / (2h); try several step sizes (1e-3,
1e-5, 1e-7); try a deliberately wrong claim to watch the check fail.
Exercise 3: compute the directional derivative of Q(v) = v^T A v at v0 along a
direction u. Hints: product rule gives grad Q = (A + A^T) v; normalize u first;
D_u Q = grad Q . u; verify with a central difference along u.

10. Exercise Solutions
----------------------
Implemented as runnable classes in this same file (per the user request):
Exercise1Solution (MLP gradients verified gradcheck-style, seed 42),
Exercise2Solution (gradient verification plus a failing control claim),
Exercise3Solution (directional derivative of a quadratic form). Run them via
main(), or directly: Exercise1Solution().run(), and so on.
"""

# MATH-009 learning module -- Calculus: derivatives, chain rule, partials, gradients.
# . Part of the 37-card AI curriculum
# (card MATH-009). Runs standalone, CPU-only, exits 0, writes three figures.

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless: save files, never open a window

import matplotlib.pyplot as plt

try:  # torch is OPTIONAL: the module must run identically without it
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42  # the single seed for every synthetic dataset in this module
random.seed(SEED)
np.random.seed(SEED)


# --- shared helpers (DRY: defined once, used everywhere) ------------------- #
def section(title: str) -> None:
    """Print a loud section header so long console output stays readable."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def save_figure(fig: plt.Figure, filename: str) -> None:
    """Save a figure into figures/ at 120 dpi, close it, and print the path."""
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {path}")


def central_diff_1d(func: Callable[[float], float], x: float, h: float = 1e-5) -> float:
    """Central finite difference of a 1-variable function at x.

    "Central" = look h ahead AND h behind, then divide by 2h; the symmetric look
    cancels the linear part of the error, leaving O(h^2) truncation error.
    """
    return (func(x + h) - func(x - h)) / (2.0 * h)


def relative_error(analytic: np.ndarray, numeric: np.ndarray) -> float:
    """Largest elementwise relative error, gradcheck style (safe near zero).

    The denominator 1 + |a| + |n| keeps the measure fair when the true
    gradient entry is tiny or exactly zero.
    """
    a = np.asarray(analytic, dtype=float)
    n = np.asarray(numeric, dtype=float)
    return float(np.max(np.abs(a - n) / (1.0 + np.abs(a) + np.abs(n))))


# --- core: scalar fields with hand-derived and numerical gradients ---------- #
class ScalarField:
    """Base class for every function this module differentiates.

    A "scalar field" eats a vector (like (x, y)) and returns ONE number.
    Subclasses implement `value` and `analytic_gradient`; everything numeric
    lives here ONCE (DRY): central-difference gradient, directional
    derivative, and gradcheck-style relative error.
    """

    dim: int = 1  # number of input variables; subclasses override

    def value(self, point: np.ndarray) -> float:
        """Evaluate the function at `point`. Implemented by subclasses."""
        raise NotImplementedError("subclasses must implement value()")

    def analytic_gradient(self, point: np.ndarray) -> np.ndarray:
        """Hand-derived gradient at `point`. Implemented by subclasses."""
        raise NotImplementedError("subclasses must implement analytic_gradient()")

    def _as_point(self, point: object) -> np.ndarray:
        """Validate input: numeric, 1-D, right length, finite -> float64."""
        try:
            arr = np.asarray(point, dtype=float)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"{type(self).__name__}: point must be numeric, got {point!r}"
            ) from exc
        if arr.ndim != 1 or arr.shape[0] != self.dim:
            raise ValueError(
                f"{type(self).__name__}: expected a 1-D point of length "
                f"{self.dim}, got shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"{type(self).__name__}: point has NaN/inf entries: {arr}"
            )
        return arr

    def numerical_gradient(self, point: np.ndarray, h: float = 1e-5) -> np.ndarray:
        """Central-difference gradient: nudge ONE coordinate at a time."""
        p = self._as_point(point)
        try:
            step = float(h)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"h must be a number, got {h!r}") from exc
        if not math.isfinite(step) or step <= 0.0:
            raise ValueError(f"h must be positive and finite, got {h!r}")
        grad = np.zeros(self.dim)
        for i in range(self.dim):
            up, dn = p.copy(), p.copy()
            up[i] += step
            dn[i] -= step
            grad[i] = (self.value(up) - self.value(dn)) / (2.0 * step)
        return grad

    def numerical_directional_derivative(
        self, point: np.ndarray, direction: np.ndarray, h: float = 1e-6
    ) -> float:
        """Central difference ALONG an arbitrary direction (not just an axis).

        The direction is normalized first: directional derivatives are defined
        for unit directions, so the answer does not depend on the length of
        the caller's direction vector.
        """
        p = self._as_point(point)
        u = np.asarray(direction, dtype=float)
        if u.shape != p.shape:
            raise ValueError(f"direction must have shape {p.shape}, got {u.shape}")
        norm = float(np.linalg.norm(u))
        if norm == 0.0:
            raise ValueError("direction must be a nonzero vector")
        u = u / norm
        return (self.value(p + h * u) - self.value(p - h * u)) / (2.0 * h)

    def gradient_error(self, point: np.ndarray, h: float = 1e-5) -> float:
        """Relative error between hand-derived and numeric gradient."""
        return relative_error(
            self.analytic_gradient(point), self.numerical_gradient(point, h)
        )


@dataclass
class ToyScalarField(ScalarField):
    """The card's worked example: f(x, y) = x^2*y + sin(x).

    Hand-derived gradient (the card states it too):
        df/dx = 2*x*y + cos(x)   -- product rule on x^2*y, chain rule on sin(x)
        df/dy = x^2             -- sin(x) is a constant while y moves
    """

    dim: int = 2

    def value(self, point: np.ndarray) -> float:
        x, y = self._as_point(point)
        return float(x * x * y + math.sin(x))

    def analytic_gradient(self, point: np.ndarray) -> np.ndarray:
        x, y = self._as_point(point)
        return np.array([2.0 * x * y + math.cos(x), x * x])


@dataclass
class QuadraticFormField(ScalarField):
    """Q(v) = v^T A v for a fixed square matrix A (used by Exercise 3).

    The product rule gives grad Q(v) = (A + A^T) v, which collapses to 2*A*v
    when A is symmetric. A is kept asymmetric on purpose so the (A + A^T)
    form is actually exercised.
    """

    A: np.ndarray = None  # square matrix, set by the caller

    def __post_init__(self) -> None:
        arr = np.asarray(self.A, dtype=float)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise ValueError(f"A must be a square matrix, got shape {arr.shape}")
        self.A = arr
        self.dim = arr.shape[0]

    def value(self, point: np.ndarray) -> float:
        v = self._as_point(point)
        return float(v @ self.A @ v)

    def analytic_gradient(self, point: np.ndarray) -> np.ndarray:
        v = self._as_point(point)
        return (self.A + self.A.T) @ v


@dataclass
class MLPScalarField(ScalarField):
    """Scalar output of a two-layer MLP with a FIXED input x (shape (4,)).

    The "point" of this field is the FLAT parameter vector theta (19 numbers),
    not the network input. Architecture: z1 = W1 @ x + b1 (3,), a1 = tanh(z1),
    o = W2 @ a1 + b2 (scalar), with W1 (3,4), b1 (3,), W2 (1,3), b2 (1,).
    `analytic_gradient` is backpropagation by hand: walk the computation graph
    backwards from o, multiplying local derivatives.
    """

    x: np.ndarray  # fixed network input

    def __post_init__(self) -> None:
        arr = np.asarray(self.x, dtype=float)
        if arr.shape != (4,):
            raise ValueError(f"x must have shape (4,), got {arr.shape}")
        self.x = arr
        self.dim = 19  # 12 (W1) + 3 (b1) + 3 (W2) + 1 (b2)

    def unpack(self, theta: np.ndarray) -> tuple[np.ndarray, ...]:
        """Split the flat parameter vector into W1, b1, W2, b2."""
        t = self._as_point(theta)
        return (t[0:12].reshape(3, 4), t[12:15], t[15:18].reshape(1, 3), t[18:19])

    def value(self, theta: np.ndarray) -> float:
        """Run the network forward: the scalar output as a function of theta."""
        W1, b1, W2, b2 = self.unpack(theta)
        a1 = np.tanh(W1 @ self.x + b1)
        return float(W2 @ a1 + b2)

    def analytic_gradient(self, theta: np.ndarray) -> np.ndarray:
        """Hand backprop: d(output)/d(theta) for all 19 parameters."""
        W1, b1, W2, b2 = self.unpack(theta)
        a1 = np.tanh(W1 @ self.x + b1)
        # walk backwards through the graph, multiplying local derivatives:
        g_out = 1.0                   # d o / d o
        gW2 = g_out * a1              # (3,)   d o / d W2[0, :]
        gb2 = g_out                   #        d o / d b2
        ga1 = g_out * W2[0]           # (3,)   d o / d a1
        gz1 = ga1 * (1.0 - a1**2)     # (3,)   tanh'(z) = 1 - tanh(z)^2
        gW1 = np.outer(gz1, self.x)   # (3,4)  d o / d W1
        gb1 = gz1                     # (3,)   d o / d b1
        return np.concatenate([gW1.ravel(), gb1, gW2, [gb2]])


# --- scenarios: the card's workflow and its pitfalls ----------------------- #
@dataclass
class WorkflowScenario:
    """The card's workflow: gradient of f(x, y) = x^2*y + sin(x), three ways.

    1. analytically: hand-derived (2xy + cos x, x^2);
    2. numerically: central finite differences;
    3. PyTorch autograd, IF torch is installed (guarded; the module must exit
       0 without it and clearly say the check was skipped).
    """

    field: ToyScalarField
    point: np.ndarray
    tolerance: float = 1e-6

    def run(self) -> None:
        """Print all three gradients (or two, without torch) and compare."""
        p = self.field._as_point(self.point)
        analytic = self.field.analytic_gradient(p)
        numeric = self.field.numerical_gradient(p, h=1e-5)
        print(f"f(x, y) = x^2*y + sin(x) at (x, y) = ({p[0]}, {p[1]})")
        print(f"analytic grad  = ({analytic[0]:.10f}, {analytic[1]:.10f})")
        print(f"numeric  grad  = ({numeric[0]:.10f}, {numeric[1]:.10f})  h = 1e-5")
        err = relative_error(analytic, numeric)
        verdict = "PASS" if err < self.tolerance else "FAIL"
        print(f"relative error = {err:.2e} -> {verdict} (tolerance {self.tolerance:.0e})")
        if TORCH_AVAILABLE:
            try:
                xt = torch.tensor(float(p[0]), requires_grad=True)
                yt = torch.tensor(float(p[1]), requires_grad=True)
                out = xt**2 * yt + torch.sin(xt)
                out.backward()
                auto = np.array([xt.grad.item(), yt.grad.item()])
                print(f"torch autograd = ({auto[0]:.10f}, {auto[1]:.10f}) "
                      f"rel_err vs analytic = {relative_error(analytic, auto):.2e}")
            except Exception as exc:  # an optional check must never crash us
                print(f"torch comparison errored ({exc}); finite differences stand")
        else:
            print("SKIPPED (torch unavailable): PyTorch autograd cross-check not run;")
            print("the central-difference gradient above remains the reference.")


def demo_chain_rule() -> None:
    """Edge case (card pitfall 1): dropping the inner derivative.

    f(x) = sin(x^2) is inner g(x) = x^2 wrapped in outer sin, so the chain
    rule gives f'(x) = cos(x^2) * 2x: OUTER derivative times INNER derivative.
    The classic mistake keeps only the outer cos(x^2).
    """
    print("f(x) = sin(x^2): outer(u) = sin(u), inner g(x) = x^2")
    print("correct f'(x) = cos(x^2) * 2x     wrong f'(x) = cos(x^2)")
    print(f"{'x':>6} {'correct':>12} {'wrong':>12} {'ratio correct/wrong':>21}")
    for x in (0.5, 1.0, 1.5, 2.0):
        correct = math.cos(x * x) * 2.0 * x
        wrong = math.cos(x * x)  # inner derivative silently dropped
        print(f"{x:6.1f} {correct:12.6f} {wrong:12.6f} {correct / wrong:21.4f}")
    print("note: at x = 0.5 the two agree by luck (2x = 1) -- silent bugs happen")

    def f_deep(t: float) -> float:  # exp(sin(x^2)): one more nested layer
        return math.exp(math.sin(t * t))

    print("deeper composition exp(sin(x^2)) -- f' = exp(sin(x^2)) * cos(x^2) * 2x")
    for x in (0.7, 1.3, 1.9):
        analytic = math.exp(math.sin(x * x)) * math.cos(x * x) * 2.0 * x
        numeric = central_diff_1d(f_deep, x, h=1e-6)
        rel = abs(analytic - numeric) / abs(analytic)
        print(f"  x = {x}: analytic {analytic:.8f}  numeric {numeric:.8f}  "
              f"rel_err {rel:.2e}")


def demo_partial_vs_total() -> None:
    """Edge case (card pitfall 2): partial vs total derivative confusion.

    Take f(x, y) = x*y with y NOT free: y = x^2 follows x.
        partial df/dx (y frozen)     = y              = x^2
        total   df/dx (y follows x)  = y + x * dy/dx  = x^2 + 2x^2 = 3x^2
    """
    x0 = 1.5
    y0 = x0 * x0  # = 2.25
    partial_x = y0                 # df/dx holding y constant
    chain_term = x0 * 2.0 * x0     # df/dy * dy/dx = x * 2x
    total = partial_x + chain_term
    numeric_partial = central_diff_1d(lambda t: t * y0, x0)   # freeze y
    numeric_total = central_diff_1d(lambda t: t**3, x0)        # f(x, x^2) = x^3
    print(f"f(x, y) = x*y with y = x^2, evaluated at x = {x0} (so y = {y0})")
    print(f"partial df/dx (y frozen)     : {partial_x:8.4f}  "
          f"numeric {numeric_partial:8.4f}")
    print(f"chain term df/dy * dy/dx    : {chain_term:8.4f}")
    print(f"total    df/dx (y follows x): {total:8.4f}  numeric {numeric_total:8.4f}")
    print("confusing the two silently drops the chain term (3x smaller here)")


@dataclass
class GradientSignScenario:
    """Edge case (card pitfall 3): ignoring the sign of the gradient.

    The gradient points UPHILL, so minimising must step AGAINST it
    (p - eta * grad); stepping along +eta * grad climbs. Both directions are
    run below so the effect of the sign is visible in the function values.
    """

    field: ScalarField
    start: np.ndarray
    step_size: float = 0.05
    n_steps: int = 5

    def _walk(self, sign: float) -> list[float]:
        """Take n gradient steps with the given sign; return f after each."""
        p = np.asarray(self.start, dtype=float).copy()
        values = [self.field.value(p)]
        for _ in range(self.n_steps):
            p = p + sign * self.step_size * self.field.analytic_gradient(p)
            values.append(self.field.value(p))
        return values

    def run(self) -> None:
        """Print both trajectories and check each is monotone as predicted."""
        up = self._walk(+1.0)
        down = self._walk(-1.0)
        print(f"start ({self.start[0]}, {self.start[1]}), {self.n_steps} steps of "
              f"+/- {self.step_size} * gradient")
        print(f"{'step':>5} {'f after +grad':>15} {'f after -grad':>15}")
        for i, (a, b) in enumerate(zip(up, down)):
            print(f"{i:5d} {a:15.6f} {b:15.6f}")
        print("ascent rose every step :", all(b > a for a, b in zip(up, up[1:])))
        print("descent fell every step:", all(b < a for a, b in zip(down, down[1:])))
        print("so if you are MINIMISING, the +grad column is the bug: sign matters")


@dataclass
class StepSizeScenario:
    """Edge case (card risk): step-size sensitivity of numerical gradients.

    Central differences carry two competing errors: truncation ~ h^2 (the
    chord ignores curvature) and round-off ~ eps/h (f(x+h) - f(x-h) cancels
    catastrophically). Sweeping h = 1e-1 .. 1e-10 exposes the V shape.
    """

    field: ScalarField
    point: np.ndarray

    def run(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Tabulate error vs h; return the data for the figure."""
        p = self.field._as_point(self.point)
        analytic = self.field.analytic_gradient(p)
        hs = np.logspace(-1, -10, 10)  # 1e-1 ... 1e-10
        err_c, err_f, err_y = [], [], []
        print(f"{'h':>10} {'|central-true| dx':>19} {'|forward-true| dx':>19}")
        for h in hs:
            central = self.field.numerical_gradient(p, h=float(h))
            err_c.append(abs(central[0] - analytic[0]))
            err_y.append(abs(central[1] - analytic[1]))
            up = p.copy()
            up[0] += h
            forward = (self.field.value(up) - self.field.value(p)) / h
            err_f.append(abs(forward - analytic[0]))
            print(f"{h:10.0e} {err_c[-1]:19.3e} {err_f[-1]:19.3e}")
        err_c, err_f, err_y = np.array(err_c), np.array(err_f), np.array(err_y)
        best_h = float(hs[int(np.argmin(err_c))])
        print(f"best h for the x-partial (central): {best_h:.0e} "
              f"(error {err_c.min():.2e}); smaller is NOT always better")
        return hs, err_c, err_f, err_y, best_h


def demo_directional_derivative(field: ToyScalarField, point: np.ndarray) -> None:
    """Directional derivatives at a point: the gradient beats every direction."""
    p = field._as_point(point)
    g = field.analytic_gradient(p)
    gnorm = float(np.linalg.norm(g))
    print(f"grad f({p[0]}, {p[1]}) = ({g[0]:.6f}, {g[1]:.6f}), |grad| = {gnorm:.6f}")
    directions = {
        "east (1, 0)": np.array([1.0, 0.0]),
        "north (0, 1)": np.array([0.0, 1.0]),
        "diagonal (1, 1)": np.array([1.0, 1.0]),
        "along +grad": g,
        "along -grad": -g,
        "perpendicular to grad": np.array([-g[1], g[0]]),
    }
    print(f"{'direction':>24} {'analytic g.u':>14} {'numeric':>12}")
    for label, u in directions.items():
        u_unit = u / np.linalg.norm(u)
        analytic = float(g @ u_unit)
        numeric = field.numerical_directional_derivative(p, u_unit, h=1e-6)
        print(f"{label:>24} {analytic:14.6f} {numeric:12.6f}")
    angles = np.linspace(0.0, 2.0 * np.pi, 721)  # exhaustive sweep
    slopes = np.cos(angles) * g[0] + np.sin(angles) * g[1]
    best = int(np.argmax(slopes))
    grad_angle = float(np.degrees(np.arctan2(g[1], g[0])))
    print(f"steepest of 720 directions: angle {np.degrees(angles[best]):.2f} deg "
          f"(gradient angle {grad_angle:.2f} deg), slope {slopes[best]:.6f} "
          f"= |grad| within {abs(slopes[best] - gnorm):.2e}")


def demo_input_validation(field: ScalarField) -> None:
    """Failure scenarios: wrong types, wrong shapes, NaN, invalid step h."""
    cases: list[tuple[str, type, Callable[[], float]]] = [
        ("string input", TypeError, lambda: field.value("not numbers")),
        ("wrong length", ValueError, lambda: field.value([1.0, 2.0, 3.0])),
        ("NaN in point", ValueError, lambda: field.value([np.nan, 1.0])),
        ("h = 0", ValueError, lambda: field.numerical_gradient([1.0, 2.0], h=0.0)),
        ("negative h", ValueError, lambda: field.numerical_gradient([1.0, 2.0], h=-1e-5)),
    ]
    for label, expected, call in cases:
        try:
            call()
            print(f"  {label:14s} -> NO ERROR RAISED (this would be a bug)")
        except expected:
            print(f"  {label:14s} -> raised {expected.__name__} as designed")


# --- ELI5 walkthrough ------------------------------------------------------- #
def eli5_walkthrough() -> None:
    """A 5-year-old tour: slopes, two knobs, an uphill arrow, nested hills."""
    print("Step 1: one knob, one slope.")
    print("Think of a slide: f(x) = x*x tells your height at place x.")
    x0, dx = 2.0, 0.001
    rise = (x0 + dx) ** 2 - x0 * x0
    print(f"  standing at x = {x0}, height = {x0 * x0}; step to x = {x0 + dx}, "
          f"height = {(x0 + dx) ** 2}")
    print(f"  rise {rise:.6f} over run {dx} -> slope {rise / dx:.3f}")
    print("  calculus says it instantly: f'(x) = 2*x = 4.0. Same number!")
    print("Step 2: two knobs, one arrow.")
    print("Now the hill has two knobs: x (go east) and y (go north).")
    print("Turn ONLY x a tiny bit: that slope is the partial derivative df/dx.")
    print("Turn ONLY y: that slope is df/dy. Put both slopes into an arrow:")
    field = ToyScalarField()
    p = np.array([1.0, 2.0])
    g = field.analytic_gradient(p)
    print(f"  at (1, 2) the arrow is ({g[0]:.4f}, {g[1]:.4f}) -- that is the GRADIENT.")
    print("Step 3: the arrow points uphill, so walk the OTHER way to go down.")
    walk = p.copy()
    for i in range(6):
        walk = walk - 0.05 * field.analytic_gradient(walk)
        print(f"  after step {i + 1}: position ({walk[0]:.3f}, {walk[1]:.3f}), "
              f"height {field.value(walk):.4f}")
    print("See? Stepping against the arrow makes the height smaller every time.")
    print("Step 4: hills inside hills (the chain rule).")
    print("If height = sin(x*x), moving x also moves the inner hill,")
    print("so you MULTIPLY the little slopes: cos(x*x) * 2*x.")


# --- exercise solutions (the card's exercises, implemented as classes) ----- #
@dataclass
class Exercise1Solution:
    """Solution to Exercise 1: gradients of a two-layer MLP output.

    The hand backprop inside MLPScalarField is verified gradcheck-style
    against central finite differences over all 19 parameters, seed 42.
    """

    seed: int = SEED
    h: float = 1e-5
    tolerance: float = 1e-6

    def build(self) -> tuple[np.ndarray, np.ndarray]:
        """Sample the network input and flat parameters with the fixed seed."""
        rng = np.random.RandomState(self.seed)
        x = rng.standard_normal(4)                        # input, shape (4,)
        theta = np.concatenate([                          # 19 parameters
            (0.5 * rng.standard_normal((3, 4))).ravel(),  # W1 (3,4)
            0.1 * rng.standard_normal(3),                 # b1 (3,)
            0.5 * rng.standard_normal(3),                 # W2 (1,3) row
            [0.1 * rng.standard_normal()],                # b2 (1,)
        ])
        return x, theta

    def run(self) -> None:
        """Build the network, compare hand backprop with finite differences."""
        x, theta = self.build()
        net = MLPScalarField(x=x)
        analytic = net.analytic_gradient(theta)
        numeric = net.numerical_gradient(theta, h=self.h)
        err = relative_error(analytic, numeric)
        print(f"input x = {np.round(x, 4)}")
        print(f"MLP output o(x, theta) = {net.value(theta):.6f}")
        print(f"hand backprop vs central differences (h = {self.h:.0e}), sample:")
        print(f"{'parameter':>12} {'analytic':>14} {'numeric':>14} {'rel err':>10}")
        for label, i in (("W1[0,0]", 0), ("b1[0]", 12), ("W2[0,1]", 16), ("b2[0]", 18)):
            row_err = abs(analytic[i] - numeric[i]) / (1.0 + abs(analytic[i]))
            print(f"{label:>12} {analytic[i]:14.8f} {numeric[i]:14.8f} {row_err:10.2e}")
        verdict = "PASS" if err < self.tolerance else "FAIL"
        print(f"max relative error over all 19 parameters: {err:.2e} -> {verdict} "
              f"(tolerance {self.tolerance:.0e})")


@dataclass
class Exercise2Solution:
    """Solution to Exercise 2: verify a claimed gradient with finite differences.

    Claim (correct): grad f = (2xy + cos x, x^2) for f = x^2*y + sin(x). A
    plausible-but-wrong control claim (2xy, x^2), missing cos(x), is also
    checked to show the verification FAILS when it should.
    """

    seed: int = SEED
    n_points: int = 6
    h: float = 1e-5
    tolerance: float = 1e-6

    def run(self) -> None:
        """Check the claim at seed-fixed points, then run the wrong control."""
        field = ToyScalarField()
        rng = np.random.RandomState(self.seed)
        points = rng.uniform(-2.0, 2.0, (self.n_points, 2))
        print(f"claim: grad f = (2xy + cos x, x^2); tested at {self.n_points} "
              f"seed-{self.seed} points in [-2, 2]^2")
        worst = 0.0
        for p in points:
            analytic = field.analytic_gradient(p)
            numeric = field.numerical_gradient(p, self.h)
            err = relative_error(analytic, numeric)
            worst = max(worst, err)
            print(f"  point ({p[0]:6.3f},{p[1]:6.3f})  analytic "
                  f"({analytic[0]:9.5f},{analytic[1]:8.5f})  numeric "
                  f"({numeric[0]:9.5f},{numeric[1]:8.5f})  rel_err {err:.2e}")
        verdict = "PASS" if worst < self.tolerance else "FAIL"
        print(f"max relative error (correct claim) = {worst:.2e} -> {verdict} "
              f"(tolerance {self.tolerance:.0e})")
        wrong_worst = 0.0
        for p in points:
            wrong = np.array([2.0 * p[0] * p[1], p[0] * p[0]])  # cos(x) dropped
            wrong_worst = max(
                wrong_worst,
                relative_error(wrong, field.numerical_gradient(p, self.h)),
            )
        if wrong_worst >= self.tolerance:
            print(f"control claim WITHOUT cos x: max rel err = {wrong_worst:.2e} "
                  "-> FAILS as expected (the card's disagreement failure signal)")
        else:
            print(f"control claim WITHOUT cos x: max rel err = {wrong_worst:.2e} "
                  "-> unexpectedly passed (check the test!)")


@dataclass
class Exercise3Solution:
    """Solution to Exercise 3: directional derivative of a quadratic form.

    Q(v) = v^T A v  =>  grad Q(v) = (A + A^T) v  =>  D_u Q = u^T (A + A^T) v
    for a UNIT direction u, verified against a central difference along u.
    """

    seed: int = SEED
    h: float = 1e-6

    def run(self) -> None:
        """Build a random quadratic form and verify its directional slopes."""
        rng = np.random.RandomState(self.seed)
        A = rng.standard_normal((3, 3))   # asymmetric on purpose
        v0 = rng.standard_normal(3)
        u_raw = rng.standard_normal(3)
        u = u_raw / np.linalg.norm(u_raw)
        q = QuadraticFormField(A=A)
        g = q.analytic_gradient(v0)
        analytic_d = float(u @ g)
        numeric_d = q.numerical_directional_derivative(v0, u, h=self.h)
        rel = abs(analytic_d - numeric_d) / (1.0 + abs(analytic_d))
        print(f"A =\n{np.round(A, 4)}")
        print(f"v0 = {np.round(v0, 4)},  unit u = {np.round(u, 4)}")
        print(f"grad Q(v0) = (A + A^T) v0 = {np.round(g, 6)}")
        print(f"D_u Q analytic  = u^T (A + A^T) v0 = {analytic_d:.8f}")
        print(f"D_u Q numeric (central diff along u) = {numeric_d:.8f}, "
              f"relative error = {rel:.2e}")
        print(f"gradient check on Q itself: max rel err = {q.gradient_error(v0, 1e-5):.2e}")
        g_unit = g / np.linalg.norm(g)
        d_along_grad = q.numerical_directional_derivative(v0, g_unit, self.h)
        print(f"D along grad/|grad| = {d_along_grad:.6f} vs D along u = "
              f"{numeric_d:.6f} -> the gradient direction is steepest")


# --- visualization (Agg backend; every axis labelled; never plt.show) ----- #
def make_fig1() -> None:
    """Figure 1: the derivative is the slope of the tangent line."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    xs = np.linspace(-2.0, 2.0, 400)
    pts = [-1.5, 0.5, 2.0]
    colors = ["tab:red", "tab:green", "tab:purple"]
    ax1.plot(xs, xs**2, color="tab:blue", lw=2, label="f(x) = x^2")
    for x0, c in zip(pts, colors):
        slope = 2.0 * x0
        ax1.plot(xs, x0 * x0 + slope * (xs - x0), "--", color=c, lw=1.4,
                 label=f"tangent at x={x0} (slope {slope:.0f})")
        ax1.plot([x0], [x0 * x0], "o", color=c, ms=6)
    ax1.set(xlabel="x", ylabel="f(x)", title="f and its tangent lines")
    ax2.plot(xs, 2.0 * xs, color="tab:blue", lw=2, label="f'(x) = 2x")
    for x0, c in zip(pts, colors):
        ax2.plot([x0], [2.0 * x0], "o", color=c, ms=6)
    ax2.set(xlabel="x", ylabel="f'(x)", title="the slope at every x")
    fig.legend(loc="outside lower center", ncol=5, fontsize=8, frameon=False)
    save_figure(fig, "MATH009_fig1_derivative_slope.png")


def make_fig2(hs: np.ndarray, err_c: np.ndarray, err_f: np.ndarray,
              err_y: np.ndarray, best_h: float) -> None:
    """Figure 2: step-size sensitivity of finite differences (the V shape)."""
    fig, ax = plt.subplots(figsize=(7.6, 5.0), constrained_layout=True)
    ax.loglog(hs, err_c, "o-", color="tab:blue", label="central diff, df/dx")
    ax.loglog(hs, err_y, "s-", color="tab:green", label="central diff, df/dy")
    ax.loglog(hs, err_f, "^--", color="tab:orange", label="forward diff, df/dx")
    ax.loglog(hs, err_c[0] * (hs / hs[0]) ** 2, ":", color="gray",
              label="truncation error ~ h^2")
    ax.loglog(hs, err_c[-1] * (hs[-1] / hs), "-.", color="gray",
              label="round-off error ~ eps/h")
    ax.axvline(best_h, color="tab:red", ls="--", lw=1.2, label=f"best h = {best_h:.0e}")
    ax.set(xlabel="step size h", ylabel="absolute error |numeric - analytic|",
           title="Finite-difference step-size sensitivity at (1.0, 2.0)")
    fig.legend(loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    save_figure(fig, "MATH009_fig2_step_size_error.png")


def make_fig3(field: ToyScalarField) -> None:
    """Figure 3: gradient field with descent path; directional derivative."""
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    X, Y = np.meshgrid(np.linspace(-2.0, 2.0, 21), np.linspace(-1.0, 3.0, 21))
    Z = X**2 * Y + np.sin(X)
    cf = axa.contourf(X, Y, Z, levels=30, cmap="viridis")
    fig.colorbar(cf, ax=axa, label="f(x, y) = x^2*y + sin(x)")
    GX, GY = 2.0 * X * Y + np.cos(X), X**2
    M = np.hypot(GX, GY)  # unit steepest-ascent arrows at every grid point
    axa.quiver(X, Y, GX / M, GY / M, color="white", scale=28, width=0.003, alpha=0.9)
    p = np.array([1.5, 2.5])
    path = [p.copy()]
    for _ in range(12):  # walk DOWNHILL, against the arrows
        p = p - 0.08 * field.analytic_gradient(p)
        path.append(p.copy())
    path = np.asarray(path)
    axa.plot(path[:, 0], path[:, 1], "o-", color="crimson", ms=4, lw=1.6,
             label="gradient descent path")
    axa.plot(path[0, 0], path[0, 1], "*", color="orange", ms=15, label="start")
    axa.set(xlabel="x", ylabel="y", title="contours + unit steepest-ascent arrows")
    axa.legend(loc="upper left", fontsize=8, framealpha=0.9)

    p0 = np.array([1.0, 2.0])
    g = field.analytic_gradient(p0)
    theta = np.radians(np.linspace(0.0, 360.0, 721))
    D = g[0] * np.cos(theta) + g[1] * np.sin(theta)
    axb.plot(np.degrees(theta), D, color="tab:blue", lw=2,
             label="D_u f(1, 2) at angle u")
    axb.axhline(0.0, color="gray", lw=0.8)
    i_max, i_min = int(np.argmax(D)), int(np.argmin(D))
    deg = np.degrees(theta)
    axb.plot(deg[i_max], D[i_max], "^", color="tab:red", ms=10,
             label=f"steepest ascent: {D[i_max]:.3f}")
    axb.plot(deg[i_min], D[i_min], "v", color="tab:blue", ms=10,
             label=f"steepest descent: {D[i_min]:.3f}")
    axb.set(xlabel="direction angle (degrees)", ylabel="directional derivative D_u f",
           title="slope at (1, 2) depends on direction", xlim=(0.0, 360.0))
    fig.legend(loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    save_figure(fig, "MATH009_fig3_gradient_field_and_descent.png")


# --- driver ----------------------------------------------------------------- #
def main() -> None:
    """Run every scenario, the ELI5 tour, all exercises, and all figures."""
    random.seed(SEED)  # re-seed every entry point so runs are identical
    np.random.seed(SEED)
    field = ToyScalarField()
    point = np.array([1.0, 2.0])  # the card's example point

    section("MATH-009 -- Derivatives, Chain Rule, Partials, Gradients")
    print(f"torch available: {TORCH_AVAILABLE} (the autograd cross-check is optional)")

    section("0) Input validation (failure scenarios)")
    demo_input_validation(field)

    section("1) Workflow: gradient of f(x, y) = x^2*y + sin(x), three ways")
    WorkflowScenario(field=field, point=point).run()

    section("2) Chain rule: correct vs dropped inner derivative")
    demo_chain_rule()

    section("3) Partial vs total derivative")
    demo_partial_vs_total()

    section("4) Gradient sign: ascent vs descent")
    GradientSignScenario(field=field, start=point).run()

    section("5) Directional derivative and steepest ascent")
    demo_directional_derivative(field, point)

    section("6) Step-size sensitivity of finite differences")
    hs, err_c, err_f, err_y, best_h = StepSizeScenario(field=field, point=point).run()

    section("7) ELI5 walkthrough")
    eli5_walkthrough()

    section("8) Exercise solutions")
    print("-- 1: gradients of a two-layer MLP output --")
    Exercise1Solution().run()
    print("-- 2: verify a claimed gradient with finite differences --")
    Exercise2Solution().run()
    print("-- 3: directional derivative of a quadratic form --")
    Exercise3Solution().run()

    section("9) Figures")
    make_fig1()
    make_fig2(hs, err_c, err_f, err_y, best_h)
    make_fig3(field)

    print(f"\nAll scenarios and exercises finished; figures are in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
