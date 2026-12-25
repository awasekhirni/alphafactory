"""MATH-011 - Vector Calculus: Jacobians, Hessians, and Taylor Approximations.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained learning module for card MATH-011 of a 37-card AI curriculum.
Run:  python3 MATH-011_jacobians_hessians_taylor.py   (exit 0, ~10 seconds)

1. Concept Summary (ELI5)
   Imagine standing on a smooth hill and guessing how high the ground is one
   step away. The slope under your feet (the gradient) gives a first,
   straight-line guess. How that slope changes as you walk (the curvature,
   measured by the Hessian) tells you whether the straight guess is too low or
   too high, like knowing the hill bends upward. When a machine outputs
   several numbers at once, the Jacobian is simply the table of slopes: one
   row per output, one column per input. A Taylor approximation is the
   cheat-sheet you write at your feet: the first-order sheet uses only the
   slope, the second-order sheet also uses the curvature, so it stays
   accurate much farther from where you stand. Newton's method walks downhill
   by dividing each slope by the curvature it measures, which is why it can
   cross a parabola-shaped valley in a single step.

2. Use Cases
   Seven use cases, each tied to this card's content (vector calculus for
   optimization: Jacobians, Hessians, Taylor expansions, curvature, Newton).

   Use case 1 - Verifying hand-derived derivatives with finite differences:
   Whenever you derive a gradient, Jacobian, or Hessian on paper for a new
   loss or activation function, one wrong partial derivative can silently
   corrupt training. The finite-difference helpers in this module
   (numerical_gradient, numerical_jacobian, numerical_hessian) provide an
   independent second opinion: they probe the function at nearby points and
   compare against your formula, which is exactly the control the card
   recommends for small cases. The module demonstrates the full pattern on
   the softmax Jacobian and on the Hessian of a quadratic form, and both
   agree with the numerical estimates to around 1e-8 or better. A practical
   habit is to wrap this in a unit test: generate a few seeded random inputs,
   call the analytic derivative and the numerical one, and assert the maximum
   absolute difference stays below a tolerance such as 1e-6. Central
   differences are the right default because their leading error term
   cancels, leaving an error of order h^2; the module also shows why second
   derivatives need a wider four-point stencil and a step size near 1e-4.
   Teams run exactly this check before adding a new objective to a shared
   library, because a derivative bug caught at review time costs minutes,
   while the same bug in a production training run costs days of confusing
   loss curves. When the two disagree, trust the numerical estimate,
   re-derive the suspicious entry, and exploit Hessian symmetry as a free
   bug detector.

   Use case 2 - Understanding why optimizers zigzag (curvature):
   Training a model is walking downhill on a loss surface, and the surface's
   shape explains how walkers behave. On a round bowl, plain gradient descent
   heads straight to the bottom; in a narrow, steep valley it ricochets
   between the walls, because the gradient is dominated by the steep
   direction while progress is needed along the flat one. This module's Newton
   scenario makes that visible: a quadratic with eigenvalues 6.27 and 0.73
   (condition number about 8.6) makes gradient descent oscillate for 25
   steps, while Newton's method, which divides each direction's slope by the
   curvature it measures, lands on the optimum in a single step. The same
   mathematics explains the classic learning-rate bound 2/lambda_max: a step
   size safe for the steepest direction is painfully slow for the flattest
   one. Momentum, gradient clipping, preconditioning, and whitening are all
   engineering answers to the same curvature problem. When a loss curve
   dives, bounces, and then crawls, you are seeing the Hessian's anisotropy
   through the optimizer's behavior. Reading those symptoms in terms of
   eigenvalues turns frustrating hyperparameter tuning into a diagnosable
   geometry problem, which is why the card lists optimizer behavior as a
   primary use case for this material.

   Use case 3 - Reading loss landscapes and classifying critical points:
   The Hessian evaluated at a critical point classifies it: if all
   eigenvalues are positive the point is a local minimum, if all are
   negative it is a maximum, and if the signs mix it is a saddle point. That
   classification is the mental model practitioners use when a loss
   plateaus: the optimizer may be circling a saddle, not a true minimum, and
   second-order information is the direct way to tell. The module's contour
   figure shows an anisotropic quadratic whose long narrow valley mimics the
   valleys real networks train in, and the same eigen-analysis generalizes to
   functions with thousands of dimensions, where pictures are impossible but
   eigenvalues are still computable. A long-standing line of research links
   sharp minima (large positive Hessian eigenvalues) to worse generalization
   and flat minima to better generalization; whatever the final verdict of
   that debate, the vocabulary it uses is exactly the curvature measured
   here. Inspecting the top eigenvalues of a Hessian estimated near a
   solution, often through Hessian-vector products rather than the full
   matrix, tells you which parameter directions are fragile and which are
   safe to perturb. That informs noise injection, pruning decisions, and how
   aggressively you can quantize or compress weights: averaging along a flat
   direction costs little accuracy, while perturbing a sharp direction is
   expensive.

   Use case 4 - Building second-order approximations for analysis:
   Many classic results in machine learning are literally Taylor expansions
   with the words changed. The Laplace approximation fits a Gaussian around a
   maximum-likelihood estimate by taking the covariance to be the inverse
   Hessian of the negative log-likelihood; influence functions ask how a
   minimum would move if one training point were upweighted, and the answer
   is a Hessian-vector product; trust-region and Levenberg-Marquardt
   optimizers decide each step by minimizing a local quadratic model. The
   module's Taylor scenario trains the exact workflow these methods need:
   pick a point, compute the gradient and Hessian there, write the first- and
   second-order approximations, then measure how far they miss at increasing
   distances. The same structure gives error bars: the second-order term
   0.5 * d^T H d tells you how quickly the loss rises if you move by d from
   a fitted optimum, which is the quadratic cost of being slightly wrong.
   It also gives a stopping rule: near a true minimum the gradient is small
   and the first-order term is negligible, so any further improvement must
   come from higher-order terms you are choosing to ignore. Practitioners who
   can write the quadratic model fluently can read papers on influence
   functions, natural gradient methods, and uncertainty estimation without a
   translation layer.

   Use case 5 - Second-order fitting on small problems (Newton's method):
   When the parameter count is modest - logistic regression on tabular data,
   calibration curves, small mixture models, state estimation in robotics -
   Newton's method and its relatives are practical and fast. Each Newton step
   solves H d = -g, so the cost per step is building and factoring an n-by-n
   matrix, which is fine for n in the hundreds and prohibitive for n in the
   millions. The reward is quadratic convergence: near the optimum the number
   of correct digits roughly doubles per iteration, and on a quadratic model
   the method is exact after one step, as the module demonstrates.
   Iteratively reweighted least squares (IRLS), the classic way to fit
   logistic regression, is Newton's method in disguise, with a closed-form
   weighted Hessian. The module also shows the two practical caveats. First,
   the Hessian must be positive definite for the step to point downhill,
   which fails at saddle points and flat regions; adding damping (as in
   Levenberg-Marquardt) or backtracking on the step length, as the module's
   damped quartic example does, repairs this. Second, far from the optimum
   the quadratic model is a poor guide, echoing the module's Taylor lesson
   that approximations are local. Used inside these guardrails, Newton
   remains the reference point that quasi-Newton methods (BFGS, L-BFGS)
   approximate when the true Hessian is too expensive.

   Use case 6 - Diagnosing noisy derivative estimates:
   Many modern objectives are not smooth blackboard functions: they come
   from simulator rollouts, A/B tests with sampled traffic, reinforcement-
   learning returns, or stochastic mini-batches. Every derivative estimated
   on a noisy function inherits that noise, and the module quantifies a rule
   of thumb every practitioner should know: second differences divide by
   h^2, so a numerical Hessian amplifies noise about 2000 times more than a
   numerical gradient at the module's step sizes. The printed table shows
   gradient errors staying usable while Hessian errors become useless at the
   same noise level, and the follow-up experiment shows the two standard
   repairs: widen the step (trading truncation error against noise, with an
   optimum near h = 1e-4 for clean functions) or average repeats. The
   U-shaped error curve the module plots is the shape of every finite-
   difference decision: too small a step drowns in roundoff and noise, too
   large a step misrepresents the function. When a Hessian-based analysis
   misbehaves, check the noise budget before suspecting the math. A sensible
   preference order emerges from this: closed-form derivatives first,
   automatic differentiation second, central differences third, and
   numerical second derivatives only when nothing else is available and the
   function can be queried many times.

   Use case 7 - Budgeting curvature for large models:
   The arithmetic of Hessians decides what is possible at scale. A model with
   n parameters has an n-by-n Hessian, so storing it in float64 costs 8*n^2
   bytes: the module computes this for n = 10^4 (about 800 MB), n = 10^6
   (about 8 TB) and n = 10^9 (about 8 exabytes), which is why the card states
   that direct Hessian computation is infeasible for large models. The same
   arithmetic prices the workarounds. A diagonal approximation stores n
   numbers and underlies Adagrad, RMSProp, and Adam, which track a
   per-parameter running average of squared gradients as a curvature
   surrogate. A rank-r factor stores about 2*n*r numbers; with r = 100 and
   n = 10^9 the module computes roughly 1.6 TB, heavy but no longer absurd.
   Hessian-vector products, available from automatic differentiation at the
   cost of about one extra backward pass per vector, let you probe curvature
   through power iteration without ever forming the matrix - this is how
   large-scale eigenvalue and trace estimates of loss-surface curvature are
   actually computed. Knowing these prices turns optimizer debates into
   concrete budget questions. When a paper claims a curvature-aware method,
   the first question to ask is which approximation it pays for: diagonal,
   low-rank, block-diagonal, or implicit through vector products.

3. Assumptions
   - Environment (verified by the curriculum guide): Python 3.12.16,
     numpy 2.1.3, matplotlib 3.9.2, CPU-only, no network at run time.
   - Interpretation: the card lists "PyTorch autograd optional" as a tool;
     this module deliberately uses numpy finite differences instead, because
     numpy is sufficient to verify every derivative here and keeps the module
     dependency-light. No torch import.
   - Interpretation: all 1-D functions (x^2, sin, exp) are wrapped as
     length-1 numpy arrays so ONE vector interface (R^n -> R) serves every
     scenario, exercise and figure.
   - Angles are radians; all arithmetic is float64.
   - Determinism: random.seed(42) and np.random.seed(42) at import and in
     main(); the noise experiment uses np.random.default_rng(42) freshly per
     noise level, so repeated runs print identical numbers.
   - The Hessian-infeasibility discussion is memory arithmetic only; no huge
     matrix is ever allocated.
   - Scope: hand-computable small dense problems (n <= a few thousand).
     Large-model methods (diagonal Adam-style curvature, low-rank factors,
     Hessian-vector products) are stated and priced, not implemented, per the
     card's "state, mention diagonal/low-rank approximations" guidance.
   - The module writes only the four figure files in figures/ and nothing
     else anywhere.

4. Source Datasets
   No external datasets are used; everything is analytic or synthetic.
   - Analytic test functions defined in code: f(x) = x^2 (the card's own
     example), sin, exp, exp(x)*cos(y), quadratic forms 0.5 x^T Q x + c^T x,
     and softmax. Origin: standard calculus examples named on the card;
     license: generated by this module, CC0.
   - Seeded random inputs (np.random.seed(42)): z in R^4 drawn from N(0, I)
     for the softmax exercise; a 3x3 matrix A from N(0, 1) for the
     quadratic-form exercise.
   - Seeded Gaussian noise (np.random.default_rng(42)): N(0, sigma^2) with
     sigma from 1e-10 to 1e-4 added to function values in the noise demo.
   - Schema: float64 numpy arrays; vectors are 1-D of length n in {1, 2, 3, 4}.
   - Generation code: make_*() factory functions,
     EdgeCaseDemonstrations.demonstrate_noisy_second_derivatives(),
     Exercise1Solution.run(), Exercise2Solution.run().

5. Working Code
   - FunctionUnderTest (dataclass): one scalar function plus its analytic
     gradient and Hessian; the shared Taylor engine (taylor_first_order /
     taylor_second_order) reused by every scenario and exercise (DRY core).
   - Factories: make_square (card example x^2), make_sin, make_exp,
     make_exp_cos, make_quadratic.
   - TaylorApproximationScenario (happy path): the card's four-step workflow
     - pick a smooth function and a point, verify the analytic gradient and
     Hessian against finite differences, evaluate the first/second-order
     approximation at nearby points, compare against the true value - on the
     card's f(x) = x^2 and on a 2-D nonlinear function with doubling offsets.
   - EdgeCaseDemonstrations: the card's pitfalls and risks as separate
     labelled methods - Jacobian-vs-Hessian confusion, Taylor far from the
     expansion point, Hessian symmetry (a deliberately buggy Hessian is
     caught), noisy numerical second derivatives, the finite-difference
     step-size trade-off, full-Hessian memory infeasibility, and input
     validation raising TypeError/ValueError with informative messages.
   - NewtonMethodScenario: curvature in optimization - gradient descent vs
     Newton on an anisotropic quadratic, plus damped Newton on a quartic.
   - Exercise1Solution, Exercise2Solution, Exercise3Solution (section 10).
   - eli5_walkthrough(), four plot functions, save_figure, main().

6. ELI5 Code Walkthrough
   Run eli5_walkthrough() (main() calls it): it stands on the card's hill
   f(x) = x^2 at a = 2, measures the slope and the curvature with a tiny
   ruler (finite differences), then guesses the height at x = 2.3, 3 and 4
   with a straight line (first order) and a parabola (second order), printing
   every guess next to the truth, and connects the numbers to the card's
   formula f(a) + 2a(x-a) + (x-a)^2.

7. Visualization
   Saved into figures/ next to this module (dpi=120, axes/legends labelled):
   - figures/MATH011_fig1_taylor_orders_sin.png
     true sin curve vs its 0th/1st/2nd-order Taylor models at a = 0.7.
   - figures/MATH011_fig2_taylor_error_growth.png
     absolute Taylor error vs offset size (log-log), fitted slopes ~2 and ~3.
   - figures/MATH011_fig3_curvature_newton_contours.png
     anisotropic quadratic contours; gradient-descent zigzag vs Newton's
     single step.
   - figures/MATH011_fig4_hessian_noise_stepsize.png
     left: noise amplification of numerical second derivatives; right: the
     step-size U-curve (roundoff vs truncation).

8. Expected Outcomes
   Deterministic module (seed 42): re-running prints identical numbers.
   - Happy path f(x) = x^2 at a = 2, x = 2.3: first-order Taylor 5.2 (error
     0.09); second-order Taylor 5.29 (error 0.0 - a quadratic is its own
     second-order Taylor, which IS the card's formula
     f(a) + 2a(x-a) + (x-a)^2). Finite-difference checks of the analytic
     gradient/Hessian agree to < 1e-7.
   - 2-D nonlinear f = exp(x)cos(y) at a = [0.3, 0.4] with offsets d, 2d,
     4d: first-order error roughly quadruples when the offset doubles
     (~4.0, tolerance +-0.3); second-order error multiplies by ~8.0
     (tolerance +-0.8).
   - Jacobian vs Hessian demo: both matrices are 2x2 but the Jacobian of the
     demo vector function is NOT symmetric while the Hessian is; the Hessian
     equals the Jacobian of the gradient (checked numerically to < 1e-9).
   - Far-from-a Taylor (sin at a = 0.7): log-log error slopes ~2.0 (first
     order) and ~3.0 (second order) for offsets <= 0.1 (tolerance +-0.05);
     at offset 2.0 both errors are O(0.1-1), i.e. the approximation fails.
   - Symmetry: central-difference Hessian of a smooth function satisfies
     max|H - H^T| < 1e-10; the deliberately buggy student Hessian is caught
     with asymmetry 2.0 and its wrong entry differs from the numerical
     Hessian by 2.0.
   - Noise: with h_grad = 1e-5 and h_hess = 1e-4 the Hessian error is about
     2000x the gradient error at the same sigma; at sigma = 1e-6 widening
     the Hessian step from 1e-4 to 1e-2 cuts the error by ~4 orders of
     magnitude. Step-size demo: numerical Hessian error is U-shaped in h
     with its minimum near h ~ 1e-4.
   - Newton: on the quadratic, 1 step reaches ||grad|| < 1e-12 while gradient
     descent (lr = 0.3) still has ||grad|| ~ 0.4-0.5 after 25 steps; damped
     Newton on the quartic reaches ||grad|| < 1e-10 in a handful of
     iterations (typically 4-8; exact count printed).
   - Memory: full Hessian at n = 10^6 parameters ~ 8 TB, at n = 10^9 ~ 8 EB;
     diagonal 8 MB / 8 GB; rank-100 factor at n = 10^9 ~ 1.6 TB (all computed
     by the module, not asserted by hand).
   - Exercises: softmax Jacobian vs finite differences < 1e-7 (typically
     ~1e-10), rows sum to 0, eigenvalues >= 0; quadratic-form Hessian A + A^T
     vs finite differences < 1e-6 (typically ~1e-8, the stencil is exact for
     quadratics up to roundoff); exp Taylor at offset 0.1: first-order error
     ~5.2e-3 vs second-order ~1.7e-4 (~30x better).

9. Exercises (hints only - full solutions are the classes in section 10)
   - Exercise 1: compute the Jacobian of the softmax p = softmax(z).
     Hint: write d p_i / d z_j = p_i * (delta_ij - p_j), i.e.
     J = diag(p) - p p^T; then sanity-check that every row sums to 0 and that
     J is symmetric and positive semidefinite.
   - Exercise 2: compute the Hessian of the quadratic form f(x) = x^T A x
     for a NOT necessarily symmetric A. Hint: differentiate once to get
     (A + A^T) x, then once more; notice only the symmetric part of A
     survives.
   - Exercise 3: compare first- and second-order Taylor approximations of a
     nonlinear function (exp or sin) at a point you choose. Hint: the errors
     behave like |x-a|^2 * |f''(a)| / 2 and |x-a|^3 * |f'''(a)| / 6, so look
     at how each error changes when you double the offset.

10. Exercise Solutions
    Implemented as runnable dataclasses in this same file (per the
    curriculum request) and executed by main():
    - Exercise1Solution: softmax Jacobian diag(p) - p p^T, verified against
      the shared numerical_jacobian helper; row sums, symmetry and
      eigenvalues printed as additional sanity checks.
    - Exercise2Solution: Hessian of x^T A x equals A + A^T (= 2A when A is
      symmetric), verified numerically with a seeded non-symmetric A.
    - Exercise3Solution: first- vs second-order Taylor for f(x) = exp(x) at
      a = 0, tabulated at offsets 0.1, 0.5, 1, 2 with the improvement factor.
"""

# .
# Purpose: learning module for card MATH-011 (Jacobians, Hessians, Taylor
# approximations) of a 37-card AI curriculum. numpy only, CPU-only, seed 42.

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless backend, must be set before importing pyplot
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def section(title: str) -> None:
    """Print a banner so the console report is easy to scan."""
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def validate_point(x: object, name: str = "x") -> np.ndarray:
    """Validate a candidate point and return it as a 1-D float64 array.

    Raises TypeError for non-array input and ValueError for empty,
    non-1-D or non-finite input - every scenario and helper funnels user
    input through here (DRY).
    """
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        raise TypeError(
            f"{name} must be a 1-D vector, got a scalar {type(x).__name__}; "
            "wrap it as [value] to use the vector interface"
        )
    if not isinstance(x, (np.ndarray, list, tuple)):
        raise TypeError(
            f"{name} must be a list, tuple or numpy array, got {type(x).__name__}"
        )
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values (no NaN/inf)")
    return arr


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable softmax: subtract the max before exponentiating."""
    z = validate_point(z, "z")
    shifted = np.exp(z - z.max())
    return shifted / shifted.sum()


def numerical_gradient(func: Callable[[np.ndarray], float], x: np.ndarray,
                       h: float = 1e-5) -> np.ndarray:
    """Central-difference gradient of a scalar function (error ~ h^2)."""
    x = validate_point(x, "x")
    grad = np.zeros(x.size)
    for j in range(x.size):
        e = np.zeros(x.size)
        e[j] = h
        grad[j] = (func(x + e) - func(x - e)) / (2.0 * h)
    return grad


def numerical_jacobian(func: Callable[[np.ndarray], np.ndarray], x: np.ndarray,
                       h: float = 1e-5) -> np.ndarray:
    """Central-difference Jacobian of a vector-valued function.

    Rows correspond to OUTPUTS, columns to INPUTS - the convention the card
    stresses. Shape is (m, n) for a function R^n -> R^m.
    """
    x = validate_point(x, "x")
    f0 = np.asarray(func(x), dtype=float)
    if f0.ndim != 1 or f0.size == 0:
        raise ValueError(
            f"func(x) must return a non-empty 1-D vector, got shape {f0.shape}"
        )
    jac = np.zeros((f0.size, x.size))
    for j in range(x.size):
        e = np.zeros(x.size)
        e[j] = h
        jac[:, j] = (np.asarray(func(x + e), dtype=float)
                     - np.asarray(func(x - e), dtype=float)) / (2.0 * h)
    return jac


def numerical_hessian(func: Callable[[np.ndarray], float], x: np.ndarray,
                      h: float = 1e-4) -> np.ndarray:
    """Central-difference Hessian of a scalar function via a 4-point stencil.

    H[i, j] = [f(+hi+hj) - f(+hi-hj) - f(-hi+hj) + f(-hi-hj)] / (4 h^2).
    Dividing by h^2 is exactly why noise is amplified ~2000x more than in a
    gradient at typical step sizes (see the noise demo).
    """
    x = validate_point(x, "x")
    n = x.size
    hess = np.zeros((n, n))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = h
        for j in range(n):
            ej = np.zeros(n)
            ej[j] = h
            hess[i, j] = (func(x + ei + ej) - func(x + ei - ej)
                          - func(x - ei + ej) + func(x - ei - ej)) / (4.0 * h * h)
    return hess


def max_abs_diff(a: object, b: object) -> float:
    """Maximum absolute entrywise difference between two arrays/scalars."""
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def human_bytes(num_bytes: float) -> str:
    """Format a byte count in friendly SI units (1 KB = 1000 B)."""
    units = ["B", "KB", "MB", "GB", "TB", "PB", "EB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1000.0 or unit == units[-1]:
            return f"{value:.4g} {unit}"
        value /= 1000.0
    return f"{value:.4g} EB"


@dataclass
class FunctionUnderTest:
    """A scalar function with its analytic gradient and Hessian - the DRY core.

    Every scenario, figure and exercise reuses this one class to evaluate the
    function and to build zeroth/first/second-order Taylor approximations,
    so the Taylor formula exists in exactly one place.
    """

    name: str
    func: Callable[[np.ndarray], float]
    grad: Callable[[np.ndarray], np.ndarray]
    hess: Callable[[np.ndarray], np.ndarray]
    formula: str = ""

    def value(self, x: np.ndarray) -> float:
        """Evaluate the function at a validated point."""
        return float(self.func(validate_point(x, "x")))

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Analytic gradient as a 1-D array with one entry per input."""
        g = np.asarray(self.grad(validate_point(x, "x")), dtype=float)
        return g

    def hessian(self, x: np.ndarray) -> np.ndarray:
        """Analytic Hessian as an (n, n) matrix of second partials."""
        return np.asarray(self.hess(validate_point(x, "x")), dtype=float)

    def taylor_first_order(self, a: np.ndarray, x: np.ndarray) -> float:
        """First-order Taylor around a, evaluated at x: f(a) + grad(a)^T (x-a)."""
        a = validate_point(a, "a")
        x = validate_point(x, "x")
        return self.value(a) + float(self.gradient(a) @ (x - a))

    def taylor_second_order(self, a: np.ndarray, x: np.ndarray) -> float:
        """Second-order Taylor around a: adds 0.5 (x-a)^T H(a) (x-a)."""
        a = validate_point(a, "a")
        x = validate_point(x, "x")
        d = x - a
        return (self.value(a) + float(self.gradient(a) @ d)
                + 0.5 * float(d @ (self.hessian(a) @ d)))


def make_square() -> FunctionUnderTest:
    """The card's own example f(x) = x^2, wrapped in the vector interface."""
    return FunctionUnderTest(
        name="f(x) = x^2",
        func=lambda z: float(z[0] ** 2),
        grad=lambda z: np.array([2.0 * z[0]]),
        hess=lambda z: np.array([[2.0]]),
        formula="Taylor at a: f(a) + 2a(x-a) + (x-a)^2",
    )


def make_sin() -> FunctionUnderTest:
    """sin(x) - a nonlinear 1-D function whose curvature changes sign."""
    return FunctionUnderTest(
        name="f(x) = sin(x)",
        func=lambda z: float(np.sin(z[0])),
        grad=lambda z: np.array([np.cos(z[0])]),
        hess=lambda z: np.array([[-np.sin(z[0])]]),
    )


def make_exp() -> FunctionUnderTest:
    """exp(x) - all derivatives equal, so Taylor error terms are clean."""
    return FunctionUnderTest(
        name="f(x) = exp(x)",
        func=lambda z: float(np.exp(z[0])),
        grad=lambda z: np.array([np.exp(z[0])]),
        hess=lambda z: np.array([[np.exp(z[0])]]),
        formula="e^a + e^a (x-a) + e^a (x-a)^2/2",
    )


def make_exp_cos() -> FunctionUnderTest:
    """A smooth 2-D function with a non-constant gradient AND Hessian."""
    return FunctionUnderTest(
        name="f(x, y) = exp(x) * cos(y)",
        func=lambda z: float(np.exp(z[0]) * np.cos(z[1])),
        grad=lambda z: np.array([np.exp(z[0]) * np.cos(z[1]),
                                 -np.exp(z[0]) * np.sin(z[1])]),
        hess=lambda z: np.array([
            [np.exp(z[0]) * np.cos(z[1]), -np.exp(z[0]) * np.sin(z[1])],
            [-np.exp(z[0]) * np.sin(z[1]), -np.exp(z[0]) * np.cos(z[1])],
        ]),
        formula="Hessian = e^x [[cos y, -sin y], [-sin y, -cos y]]",
    )


def make_quadratic(Q: np.ndarray, c: np.ndarray) -> FunctionUnderTest:
    """Quadratic bowl f(x) = 0.5 x^T Q x + c^T x: grad = Qx + c, Hessian = Q.

    The Hessian is CONSTANT - this is the function class second-order Taylor
    reproduces exactly, and the class Newton's method solves in one step.
    """
    Q = np.asarray(Q, dtype=float)
    c = np.asarray(c, dtype=float)
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError(f"Q must be a square matrix, got shape {Q.shape}")
    if c.shape != (Q.shape[0],):
        raise ValueError(f"c must have shape ({Q.shape[0]},), got {c.shape}")
    return FunctionUnderTest(
        name="f(x) = 0.5 x^T Q x + c^T x",
        func=lambda x: float(0.5 * x @ Q @ x + c @ x),
        grad=lambda x: Q @ x + c,
        hess=lambda x: Q.copy(),
        formula="gradient = Qx + c, Hessian = Q (constant)",
    )


@dataclass
class TaylorApproximationScenario:
    """Happy path: the card's Taylor workflow end to end.

    Steps (card "Taylor approximation" method): choose an expansion point,
    compute gradient and Hessian (analytically, then VERIFIED by finite
    differences per the card's control), write first/second-order
    approximations, evaluate at nearby points and compare to the truth.
    """

    function: FunctionUnderTest
    expansion_point: np.ndarray
    offsets: list[np.ndarray] = field(default_factory=list)

    def run(self) -> dict:
        """Print the derivative table and the approximation error table."""
        ft = self.function
        a = validate_point(self.expansion_point, "expansion_point")
        n = a.size
        g_a = np.asarray(ft.gradient(a), dtype=float)
        H_a = np.asarray(ft.hessian(a), dtype=float)
        if g_a.shape != (n,):
            raise ValueError(f"gradient at the expansion point must have shape ({n},), got {g_a.shape}")
        if H_a.shape != (n, n):
            raise ValueError(f"Hessian at the expansion point must have shape ({n}, {n}), got {H_a.shape}")
        f_a = ft.value(a)
        # Card control: verify the analytic derivatives before trusting them.
        g_num = numerical_gradient(ft.func, a, h=1e-5)
        H_num = numerical_hessian(ft.func, a, h=1e-4)
        print(f"Function: {ft.name}")
        if ft.formula:
            print(f"  formula reminder: {ft.formula}")
        print(f"  expansion point a = {a.tolist()}, f(a) = {f_a:.6f}")
        print(f"  gradient at a = {np.round(g_a, 6).tolist()}")
        print(f"  Hessian at a =\n{np.round(H_a, 6)}")
        print(f"  finite-difference check: max|grad - grad_fd| = {max_abs_diff(g_a, g_num):.3e}, "
              f"max|Hess - Hess_fd| = {max_abs_diff(H_a, H_num):.3e} (both should be tiny)")
        results: dict = {"offset_norm": [], "first_order_error": [], "second_order_error": []}
        print("\n  offset x-a            |x-a|     f(x)      T1(x)     T2(x)     |f-T1|     |f-T2|")
        for raw in self.offsets:
            d = validate_point(raw, "offset")
            if d.size != n:
                raise ValueError(f"offset must have length {n} to match the expansion point, got {d.size}")
            x = a + d
            f_true = ft.value(x)
            t1 = ft.taylor_first_order(a, x)
            t2 = ft.taylor_second_order(a, x)
            e1 = abs(f_true - t1)
            e2 = abs(f_true - t2)
            results["offset_norm"].append(float(np.linalg.norm(d)))
            results["first_order_error"].append(e1)
            results["second_order_error"].append(e2)
            print(f"  {np.round(d, 4).tolist()}  {np.linalg.norm(d):8.4f}  {f_true:9.5f}  {t1:9.5f}  "
                  f"{t2:9.5f}  {e1:9.3e}  {e2:9.3e}")
        return results


@dataclass
class EdgeCaseDemonstrations:
    """The card's pitfalls, risks and controls as separate labelled demos."""

    gradient_step: float = 1e-5
    hessian_step: float = 1e-4
    noise_repeats: int = 20
    rng_seed: int = SEED

    def demonstrate_jacobian_vs_hessian_confusion(self) -> None:
        """Pitfall: a Jacobian and a Hessian can share a shape yet be unrelated."""
        x = np.array([1.5, -0.5])
        # Vector-valued side: g: R^2 -> R^2 (two outputs -> Jacobian).
        g = lambda z: np.array([z[0] ** 2 + z[1], z[0] * z[1]])
        J_analytic = np.array([[2.0 * x[0], 1.0], [x[1], x[0]]])
        J = numerical_jacobian(g, x)
        # Scalar side: f(x) = x^2 + x0*x1 = 0.5 x^T Q x with Q = [[2, 1], [1, 0]].
        quad = make_quadratic(np.array([[2.0, 1.0], [1.0, 0.0]]), np.zeros(2))
        grad_f = quad.gradient(x)
        H_f = numerical_hessian(quad.func, x)
        H_via_jacobian = numerical_jacobian(quad.grad, x)
        print(f"  at x = {x.tolist()}:")
        print("  vector function g(x) = [x0^2 + x1, x0*x1]  (R^2 -> R^2):")
        print(f"    Jacobian (rows = outputs, columns = inputs) =\n{J_analytic}")
        print(f"    finite-difference check: max diff {max_abs_diff(J_analytic, J):.2e}; "
              f"J is NOT symmetric (first derivatives, no symmetry principle)")
        print("  scalar function f(x) = x0^2 + x0*x1  (R^2 -> R):")
        print(f"    gradient = {grad_f.tolist()}   Hessian =\n{np.round(H_f, 6)}")
        print("    the gradient of a scalar f is the single row of the Jacobian when g has one output")
        print(f"    Hessian = Jacobian of the gradient: max|H - J(grad f)| = "
              f"{max_abs_diff(H_f, H_via_jacobian):.2e}")
        print("  same 2x2 shape, different objects: J holds first derivatives, H holds second;")
        print("  H must be symmetric (Schwarz theorem), a general Jacobian need not be.")

    def demonstrate_taylor_far_from_expansion_point(self) -> dict:
        """Pitfall: Taylor approximations are LOCAL; error grows with distance."""
        ft = make_sin()
        a = np.array([0.7])
        deltas = np.logspace(-3, np.log10(2.0), 40)
        e1: list[float] = []
        e2: list[float] = []
        for d in deltas:
            x = np.array([a[0] + d])
            e1.append(abs(ft.value(x) - ft.taylor_first_order(a, x)))
            e2.append(abs(ft.value(x) - ft.taylor_second_order(a, x)))
        small = deltas <= 0.1  # fit slopes where higher-order terms are negligible
        slope1 = float(np.polyfit(np.log10(deltas[small]), np.log10(e1[small] if isinstance(e1, np.ndarray) else np.array(e1)[small]), 1)[0])
        slope2 = float(np.polyfit(np.log10(deltas[small]), np.log10(np.array(e2)[small]), 1)[0])
        print("  sin(x) expanded at a = 0.7:")
        print("  offset |x-a|     |f - T1|       |f - T2|")
        for d in (0.01, 0.1, 0.5, 1.0, 2.0):
            x = np.array([a[0] + d])
            err1 = abs(ft.value(x) - ft.taylor_first_order(a, x))
            err2 = abs(ft.value(x) - ft.taylor_second_order(a, x))
            print(f"  {d:8.2f}  {err1:11.3e}  {err2:13.3e}")
        print(f"  fitted error slopes for |x-a| <= 0.1: first order {slope1:.2f} (theory 2), "
              f"second order {slope2:.2f} (theory 3)")
        print("  second order is far better nearby yet still useless 2 radians away:")
        print("  always state the expansion point and the order (card best practice).")
        return {"deltas": deltas.tolist(), "first_order_error": e1,
                "second_order_error": e2, "slope1": slope1, "slope2": slope2}

    def demonstrate_hessian_symmetry(self) -> None:
        """Pitfall: ignoring Hessian symmetry wastes a free bug detector."""
        ft = make_exp_cos()
        x = np.array([0.3, 0.4])
        H_num = numerical_hessian(ft.func, x, h=self.hessian_step)
        print(f"  central-difference Hessian of exp(x)cos(y) at {x.tolist()}:")
        print(f"  max|H_num - H_num^T| = {max_abs_diff(H_num, H_num.T):.2e}  "
              "(Schwarz theorem: ~0 for any twice-differentiable f)")
        # A classic student error on f(x, y) = x^2 y + y^2 x: differentiate the
        # mixed partial along the wrong axis. Symmetry exposes it instantly.
        x0, y0 = 1.0, 2.0
        f = lambda z: float(z[0] ** 2 * z[1] + z[1] ** 2 * z[0])
        H_true = np.array([[2.0 * y0, 2.0 * x0 + 2.0 * y0],
                           [2.0 * x0 + 2.0 * y0, 2.0 * x0]])
        H_buggy = np.array([[2.0 * y0, 2.0 * x0 + 2.0 * y0],
                             [2.0 * y0, 2.0 * x0]])  # wrong H[1, 0]
        H_num2 = numerical_hessian(f, np.array([x0, y0]), h=self.hessian_step)
        print(f"  f(x, y) = x^2 y + y^2 x at ({x0:.0f}, {y0:.0f}):")
        print(f"    buggy student Hessian:\n{H_buggy}")
        print(f"    numerical Hessian:\n{np.round(H_num2, 6)}")
        print(f"    buggy max|H - H^T| = {max_abs_diff(H_buggy, H_buggy.T):.2e}  <-- symmetry check FAILS")
        print(f"    entry [1, 0]: buggy {H_buggy[1, 0]:.0f} vs numerical {H_num2[1, 0]:.4f} "
              f"(true value {H_true[1, 0]:.0f})")
        print("  lesson: a non-symmetric 'Hessian' is always a mistake; verify with finite differences.")

    def demonstrate_noisy_second_derivatives(self) -> dict:
        """Risk: numerical second derivatives divide by h^2 and amplify noise."""
        ft = make_exp_cos()
        x = np.array([0.3, -0.4])
        g_true = ft.gradient(x)
        H_true = ft.hessian(x)
        sigmas = np.logspace(-10, -4, 13)
        grad_errors: list[float] = []
        hess_errors: list[float] = []
        print("  noise sigma   gradient error   Hessian error   amplification")
        for sigma in sigmas:
            # Fresh deterministic RNG per sigma; each repeat advances it, so
            # repeats are independent but the whole table is reproducible.
            rng = np.random.default_rng(self.rng_seed)

            def noisy(z: np.ndarray, s: float = float(sigma), r: np.random.Generator = rng) -> float:
                return ft.func(z) + s * r.standard_normal()

            g_err = [max_abs_diff(numerical_gradient(noisy, x, h=self.gradient_step), g_true)
                     for _ in range(self.noise_repeats)]
            H_err = [max_abs_diff(numerical_hessian(noisy, x, h=self.hessian_step), H_true)
                     for _ in range(self.noise_repeats)]
            ge, he = float(np.mean(g_err)), float(np.mean(H_err))
            grad_errors.append(ge)
            hess_errors.append(he)
            print(f"  {sigma:10.0e}  {ge:15.3e}  {he:13.3e}  {he / max(ge, 1e-300):12.0f}x")
        print(f"  amplification is roughly 2*h_grad / h_hess^2 = "
              f"{2.0 * self.gradient_step / self.hessian_step ** 2:.0f}x (h^2 in the denominator)")
        # Standard repair: widen the second-derivative step so sigma/h^2 shrinks.
        rng = np.random.default_rng(self.rng_seed)
        sigma_fix = 1e-6

        def noisy_fix(z: np.ndarray, s: float = sigma_fix, r: np.random.Generator = rng) -> float:
            return ft.func(z) + s * r.standard_normal()

        err_small = max_abs_diff(numerical_hessian(noisy_fix, x, h=1e-4), H_true)
        err_wide = max_abs_diff(numerical_hessian(noisy_fix, x, h=1e-2), H_true)
        print(f"  at sigma = {sigma_fix:.0e}: Hessian error with h=1e-4 is {err_small:.2e}, "
              f"with h=1e-2 only {err_wide:.2e}")
        print("  widening h trades truncation against noise - the U-curve below quantifies it.")
        return {"sigmas": sigmas.tolist(), "grad_errors": grad_errors,
                "hess_errors": hess_errors}

    def demonstrate_step_size_tradeoff(self) -> dict:
        """Control: the finite-difference step for Hessians has an optimum."""
        ft = make_exp_cos()
        x = np.array([0.3, -0.4])
        H_true = ft.hessian(x)
        hs = np.logspace(-7, -0.5, 25)
        errors = [max_abs_diff(numerical_hessian(ft.func, x, h=h), H_true) for h in hs]
        best = int(np.argmin(errors))
        print(f"  h swept from 1e-7 to 0.3: smallest Hessian error {errors[best]:.2e} at h = {hs[best]:.1e}")
        print(f"  error at h=1e-7 (roundoff eps/h^2 dominates): {errors[0]:.2e}")
        print(f"  error at h=0.3   (truncation h^2 dominates):   {errors[-1]:.2e}")
        print("  rule of thumb: for a second derivative the best h is near eps^(1/4) ~ 1e-4,")
        print("  NOT the 1e-8 that intuition from first derivatives suggests.")
        return {"step_sizes": hs.tolist(), "errors": errors}

    def demonstrate_hessian_infeasibility(self) -> None:
        """Risk: a full Hessian costs 8n^2 bytes - arithmetic, not opinions."""
        print("  parameters n | full Hessian | diagonal | rank-100 factor")
        for n in (10_000, 1_000_000, 1_000_000_000):
            full = 8 * n * n
            diagonal = 8 * n
            low_rank = 2 * 100 * n * 8
            print(f"  {n:>12,} | {human_bytes(full):>12} | {human_bytes(diagonal):>8} | {human_bytes(low_rank):>14}")
        print("  n = 1e9 is real LLM scale; nobody can hold 8 exabytes, which is why large")
        print("  models use diagonal curvature (Adam-style), low-rank factors, or Hessian-vector")
        print("  products computed without ever forming the matrix (each product ~ one backward pass).")

    def demonstrate_input_validation(self) -> None:
        """Control: bad input raises informative TypeError/ValueError, never chaos."""
        cases = [
            ("string input", lambda: validate_point("not a vector")),
            ("scalar instead of vector", lambda: validate_point(3.0)),
            ("2-D input", lambda: validate_point(np.zeros((2, 2)))),
            ("empty input", lambda: validate_point([])),
            ("non-finite input", lambda: validate_point([1.0, float("nan")])),
            ("scalar-returning func given to numerical_jacobian",
             lambda: numerical_jacobian(lambda z: float(z[0]), np.zeros(2))),
        ]
        for label, thunk in cases:
            try:
                thunk()
                print(f"  {label}: NO error raised (unexpected!)")
            except (TypeError, ValueError) as exc:
                print(f"  {label} -> {type(exc).__name__}: {exc}")


@dataclass
class NewtonMethodScenario:
    """Curvature in optimization: gradient descent vs Newton's method.

    Newton's step solves H d = -g, i.e. it divides each gradient component by
    the curvature along that direction. On a quadratic this reaches the
    optimum in ONE step (a quadratic is its own second-order Taylor model);
    on a damped quartic it takes a few iterations. The per-step price is
    building and factoring an n x n Hessian - see the infeasibility demo.
    """

    Q: np.ndarray = field(default_factory=lambda: np.array([[6.0, 1.2], [1.2, 1.0]]))
    c: np.ndarray = field(default_factory=lambda: np.array([-2.0, 1.0]))
    gd_lr: float = 0.3
    gd_steps: int = 25
    quartic_lr: float = 0.05
    newton_max_iter: int = 50
    tol: float = 1e-10

    def _validate_inputs(self) -> None:
        """Reject non-square, non-symmetric or indefinite Q early and loudly."""
        Q = np.asarray(self.Q, dtype=float)
        c = np.asarray(self.c, dtype=float)
        if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
            raise ValueError(f"Q must be a square matrix, got shape {Q.shape}")
        if c.shape != (Q.shape[0],):
            raise ValueError(f"c must have shape ({Q.shape[0]},), got {c.shape}")
        if not np.allclose(Q, Q.T):
            raise ValueError("Q must be symmetric so the Hessian Q is well defined")
        if np.linalg.eigvalsh(Q).min() <= 0:
            raise ValueError("Q must be positive definite so the bowl has a minimum")
        self.Q, self.c = Q, c

    def _quartic_f(self, x: np.ndarray) -> float:
        """f(x) = 0.5 x^T Q x + c^T x + 0.25 (x^T x)^2 (strictly convex)."""
        return float(0.5 * x @ self.Q @ x + self.c @ x + 0.25 * (x @ x) ** 2)

    def _quartic_grad(self, x: np.ndarray) -> np.ndarray:
        return self.Q @ x + self.c + (x @ x) * x

    def _quartic_hess(self, x: np.ndarray) -> np.ndarray:
        n = x.size
        return self.Q + 2.0 * np.outer(x, x) + (x @ x) * np.eye(n)

    def _newton_quartic(self, x0: np.ndarray) -> tuple[int, list[np.ndarray], list[float]]:
        """Damped Newton on the quartic; returns (steps used, path, grad norms)."""
        x = validate_point(x0, "x0").copy()
        path = [x.copy()]
        gnorms = [float(np.linalg.norm(self._quartic_grad(x)))]
        for it in range(self.newton_max_iter):
            g = self._quartic_grad(x)
            if np.linalg.norm(g) < self.tol:
                return it, path, gnorms
            d = np.linalg.solve(self._quartic_hess(x), g)
            t = 1.0
            # WHY backtracking: a full Newton step can overshoot where the local
            # quadratic model is optimistic (the Taylor lesson, applied).
            while t > 1e-4 and self._quartic_f(x - t * d) > self._quartic_f(x):
                t *= 0.5
            x = x - t * d
            path.append(x.copy())
            gnorms.append(float(np.linalg.norm(self._quartic_grad(x))))
        return self.newton_max_iter, path, gnorms

    def _quartic_gd_final_norm(self, x0: np.ndarray) -> float:
        """Gradient descent on the quartic with the same step budget."""
        x = x0.copy()
        for _ in range(self.gd_steps):
            x = x - self.quartic_lr * self._quartic_grad(x)
        return float(np.linalg.norm(self._quartic_grad(x)))

    def run(self) -> dict:
        """Print the GD-vs-Newton comparison; return paths for the figure."""
        self._validate_inputs()
        Q, c = self.Q, self.c
        eig = np.linalg.eigvalsh(Q)
        cond = eig[-1] / eig[0]
        x0 = np.array([2.5, -2.0])
        x_star = np.linalg.solve(Q, -c)
        print(f"Quadratic bowl: f(x) = 0.5 x^T Q x + c^T x with Q = {Q.tolist()}, c = {c.tolist()}")
        print(f"  eigenvalues of Q (curvatures along its eigendirections): {np.round(eig, 4).tolist()}")
        print(f"  condition number {cond:.2f}: the valley is ~{cond:.1f}x steeper across than along")
        g0 = Q @ x0 + c
        x = x0.copy()
        gd_path = [x.copy()]
        for _ in range(self.gd_steps):
            x = x - self.gd_lr * (Q @ x + c)
            gd_path.append(x.copy())
        print(f"  gradient descent (lr={self.gd_lr}) after {self.gd_steps} steps: "
              f"||grad|| = {np.linalg.norm(Q @ x + c):.4f} (started at {np.linalg.norm(g0):.4f})")
        x_newton = x0 - np.linalg.solve(Q, g0)
        g_newton = Q @ x_newton + c
        print(f"  Newton from the same start: 1 step, ||grad|| = {np.linalg.norm(g_newton):.2e} "
              "(a quadratic is its own second-order Taylor model)")
        print(f"  distance between Newton's point and the true optimum: "
              f"{np.linalg.norm(x_newton - x_star):.2e}")
        q0 = np.array([1.5, -1.0])
        iters, _path, gnorms = self._newton_quartic(q0)
        gq0 = float(np.linalg.norm(self._quartic_grad(q0)))
        gq_gd = self._quartic_gd_final_norm(q0)
        print(f"\n  damped Newton on f(x) + 0.25*||x||^4 from {q0.tolist()}: {iters} iterations "
              f"to ||grad|| < {self.tol:g}")
        print(f"    ||grad|| sequence: {[f'{v:.2e}' for v in gnorms]}")
        print(f"    gradient descent (lr={self.quartic_lr}) with the same {self.gd_steps}-step budget: "
              f"||grad|| = {gq_gd:.2e} (started at {gq0:.2e})")
        print("  cost per Newton step: build and factor an n x n Hessian - see the memory table above.")
        return {"Q": Q, "c": c, "gd_path": np.array(gd_path), "x0": x0, "x_star": x_star}


def eli5_walkthrough() -> None:
    """Narrate the card's f(x) = x^2 example in words a 5-year-old can follow."""
    print("Imagine a smooth hill whose height at position x is f(x) = x^2.")
    a = 2.0
    h = 1e-4
    print(f"We stand at a = {a:.0f}, where the hill's height is f(a) = {a * a:.1f}.")
    slope = ((a + h) ** 2 - (a - h) ** 2) / (2 * h)
    print("1. Slope: take two tiny steps left and right and compare heights.")
    print(f"   measured slope = {slope:.4f} (the exact answer is 2a = {2 * a:.4f}).")
    curvature = ((a + h) ** 2 - 2 * a * a + (a - h) ** 2) / (h * h)
    print("2. Curvature: measure the slope twice and see how it changes - "
          f"{curvature:.4f} (exact: 2).")
    print("3. Guess heights with a straight line (slope only) and a parabola (slope + curvature):")
    for x in (2.3, 3.0, 4.0):
        straight = a * a + slope * (x - a)
        parabola = straight + 0.5 * curvature * (x - a) ** 2
        print(f"   at x = {x:.1f}: straight guess {straight:7.3f}, curvy guess {parabola:7.3f}, "
              f"truth {x * x:7.3f}")
    print("4. The curvy guess is always right here because this hill IS a parabola; that is the")
    print(f"   card's formula f(a) + 2a(x-a) + (x-a)^2 = {a * a:.1f} + {2 * a:.1f}(x-{a:.0f}) + (x-{a:.0f})^2.")
    print("5. On a wigglier hill the curvy guess would also drift - approximations are only LOCAL.")


@dataclass
class Exercise1Solution:
    """Exercise 1: the Jacobian of the softmax is J = diag(p) - p p^T.

    For p = softmax(z), differentiating p_i = exp(z_i)/sum_k exp(z_k) gives
    d p_i / d z_j = p_i * (delta_ij - p_j). Properties worth internalising:
    every row sums to zero (a logit rise only REDISTRIBUTES probability), J
    is symmetric, and J is positive semidefinite (softmax never curves
    downward). Verified against the shared numerical_jacobian helper.
    """

    dim: int = 4
    seed: int = SEED

    def run(self) -> np.ndarray:
        """Print the analytic Jacobian, the numerical check and the properties."""
        np.random.seed(self.seed)  # same z on every run
        z = np.random.randn(self.dim)
        p = softmax(z)
        J_analytic = np.diag(p) - np.outer(p, p)
        J_numeric = numerical_jacobian(softmax, z, h=1e-5)
        diff = max_abs_diff(J_analytic, J_numeric)
        row_sum = float(np.max(np.abs(J_analytic @ np.ones(self.dim))))
        eigvals = np.linalg.eigvalsh(J_analytic)
        print(f"  z = {np.round(z, 4).tolist()}")
        print(f"  p = softmax(z) = {np.round(p, 4).tolist()}")
        print(f"  J = diag(p) - p p^T =\n{np.round(J_analytic, 6)}")
        print(f"  max |J_analytic - J_numeric| = {diff:.3e} (tolerance 1e-7)")
        print(f"  max |J @ 1| = {row_sum:.3e} (rows sum to zero: probabilities only redistribute)")
        print(f"  eigenvalues of J = {np.round(eigvals, 6).tolist()} (all >= 0: J is PSD)")
        print(f"  gradient check: {'PASS' if diff < 1e-7 else 'FAIL'}")
        return J_analytic


@dataclass
class Exercise2Solution:
    """Exercise 2: the Hessian of f(x) = x^T A x is A + A^T.

    Only the symmetric part of A survives: x^T A x = x^T ((A + A^T)/2) x, so
    if A is symmetric the Hessian is exactly 2A. The four-point stencil is
    exact for a quadratic (all third-and-higher derivatives vanish), so the
    numerical check leaves only floating-point roundoff.
    """

    dim: int = 3
    seed: int = SEED

    def run(self) -> np.ndarray:
        """Verify H = A + A^T numerically with a seeded non-symmetric A."""
        np.random.seed(self.seed)
        A = np.random.randn(self.dim, self.dim)  # deliberately NOT symmetric
        x = np.array([0.7, -0.2, 0.4])

        def f(v: np.ndarray) -> float:
            return float(v @ A @ v)

        H_analytic = A + A.T
        H_numeric = numerical_hessian(f, x, h=1e-4)
        diff = max_abs_diff(H_analytic, H_numeric)
        print(f"  A (non-symmetric) =\n{np.round(A, 4)}")
        print(f"  H = A + A^T =\n{np.round(H_analytic, 4)}")
        print(f"  max |H_analytic - H_numeric| at x = {x.tolist()}: {diff:.3e} (tolerance 1e-6)")
        print(f"  symmetry of the numerical estimate: max |H_num - H_num^T| = "
              f"{max_abs_diff(H_numeric, H_numeric.T):.2e}")
        print(f"  the skew part of A (norm {np.linalg.norm(A - A.T) / 2:.4f}) cancels in f, "
              "so H is symmetric even though A is not")
        print(f"  gradient check: {'PASS' if diff < 1e-6 else 'FAIL'}")
        return H_analytic


@dataclass
class Exercise3Solution:
    """Exercise 3: first- vs second-order Taylor for f(x) = exp(x) at a = 0.

    T1(x) = 1 + x misses e^x by about x^2/2; T2(x) = 1 + x + x^2/2 misses by
    about x^3/6. Second order wins overwhelmingly nearby and barely helps
    far away - approximation quality is local.
    """

    offsets: tuple[float, ...] = (0.1, 0.5, 1.0, 2.0)

    def run(self) -> list[float]:
        """Tabulate both approximations and the improvement factor per offset."""
        ft = make_exp()
        a = np.array([0.0])
        improvements: list[float] = []
        print("  offset   f(x)=e^x     T1(x)      T2(x)     |f-T1|      |f-T2|   T1err/T2err")
        for d in self.offsets:
            x = a + np.array([d])
            f_true = ft.value(x)
            t1 = ft.taylor_first_order(a, x)
            t2 = ft.taylor_second_order(a, x)
            e1 = abs(f_true - t1)
            e2 = abs(f_true - t2)
            improvements.append(e1 / e2)
            print(f"  {d:5.2f}  {f_true:9.5f}  {t1:9.5f}  {t2:9.5f}  {e1:9.3e}  {e2:9.3e}  {e1 / e2:10.1f}")
        print("  second order is ~30x better at offset 0.1 but under 2x at offset 2.0:")
        print("  accuracy is LOCAL - state the expansion point and the order.")
        return improvements


def save_figure(fig: matplotlib.figure.Figure, path: Path) -> None:
    """Save at the guide's standard dpi=120, close, and report the path."""
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved figure: {path}")


def plot_taylor_orders_sin(figure_path: Path) -> None:
    """Figure 1: the true sin curve vs its 0th/1st/2nd-order Taylor models."""
    ft = make_sin()
    a = np.array([0.7])
    xs = np.linspace(-1.6, 3.0, 240)
    t1 = [ft.taylor_first_order(a, np.array([x])) for x in xs]
    t2 = [ft.taylor_second_order(a, np.array([x])) for x in xs]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.plot(xs, np.sin(xs), color="tab:blue", lw=2.5, label="true f(x) = sin(x)")
    ax.axhline(ft.value(a), color="tab:gray", ls="--", lw=1.5, label="0th order: constant f(a)")
    ax.plot(xs, t1, color="tab:green", ls="--", lw=2, label="1st order: tangent line")
    ax.plot(xs, t2, color="tab:red", ls="--", lw=2, label="2nd order: parabola with curvature")
    ax.axvline(a[0], color="k", ls=":", lw=1.2, label="expansion point a = 0.7")
    ax.set_xlabel("x (radians)")
    ax.set_ylabel("f(x)")
    ax.set_title("Taylor approximations of sin(x) around a = 0.7: curvature buys accuracy")
    ax.legend(loc="upper left", fontsize=9)
    save_figure(fig, figure_path)


def plot_taylor_error_growth(figure_path: Path, data: dict) -> None:
    """Figure 2: absolute Taylor error vs offset (log-log) for sin at a = 0.7."""
    deltas = np.asarray(data["deltas"])
    e1 = np.asarray(data["first_order_error"])
    e2 = np.asarray(data["second_order_error"])
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.loglog(deltas, e1, "o-", ms=4, color="tab:green",
              label=f"first-order error (fitted slope {data['slope1']:.2f})")
    ax.loglog(deltas, e2, "s-", ms=4, color="tab:red",
              label=f"second-order error (fitted slope {data['slope2']:.2f})")
    ax.loglog(deltas, e1[0] * (deltas / deltas[0]) ** 2, ls=":", color="tab:green",
              alpha=0.6, label="theory |x-a|^2")
    ax.loglog(deltas, e2[0] * (deltas / deltas[0]) ** 3, ls=":", color="tab:red",
              alpha=0.6, label="theory |x-a|^3")
    ax.set_xlabel("offset |x - a| (radians)")
    ax.set_ylabel("absolute error |f(x) - Taylor(x)|")
    ax.set_title("Taylor error grows with distance from the expansion point (sin, a = 0.7)")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(which="both", alpha=0.3)
    save_figure(fig, figure_path)


def plot_curvature_newton(figure_path: Path, res: dict) -> None:
    """Figure 3: anisotropic quadratic contours, GD zigzag vs Newton's step."""
    Q, c = res["Q"], res["c"]
    xs = np.linspace(-3.0, 3.0, 240)
    X, Y = np.meshgrid(xs, xs)
    Z = 0.5 * (Q[0, 0] * X ** 2 + 2 * Q[0, 1] * X * Y + Q[1, 1] * Y ** 2) + c[0] * X + c[1] * Y
    fig, ax = plt.subplots(figsize=(7.2, 6), constrained_layout=True)
    levels = np.linspace(np.min(Z), np.min(Z) + 30.0, 15)
    cf = ax.contour(X, Y, Z, levels=levels, cmap="viridis")
    fig.colorbar(cf, ax=ax, label="f(x) = 0.5 x^T Q x + c^T x")
    gp = res["gd_path"]
    ax.plot(gp[:, 0], gp[:, 1], "o-", ms=3, lw=1.2, color="tab:red",
            label="gradient descent (25 steps, lr=0.3)")
    x0, x_star = res["x0"], res["x_star"]
    ax.annotate("", xy=tuple(x_star), xytext=tuple(x0),
                arrowprops=dict(arrowstyle="-|>", color="tab:blue", lw=2.4))
    ax.plot([], [], color="tab:blue", lw=2.4, label="Newton's method (1 step)")
    ax.plot(x0[0], x0[1], "k^", ms=9, label="start x0")
    ax.plot(x_star[0], x_star[1], "*", ms=17, color="gold", mec="k",
            label="optimum (Newton lands here)")
    ax.set_xlabel("x0")
    ax.set_ylabel("x1")
    ax.set_title("Curvature and optimizers: GD zigzags in a narrow valley, Newton divides by curvature")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.95)
    save_figure(fig, figure_path)


def plot_hessian_noise_stepsize(figure_path: Path, noise: dict, steps: dict) -> None:
    """Figure 4: noise amplification + the finite-difference step-size U-curve."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    ax1.loglog(noise["sigmas"], noise["grad_errors"], "o-", ms=4, color="tab:green",
               label="gradient error (h=1e-5)")
    ax1.loglog(noise["sigmas"], noise["hess_errors"], "s-", ms=4, color="tab:red",
               label="Hessian error (h=1e-4)")
    ax1.set_xlabel("noise level sigma added to f")
    ax1.set_ylabel("mean max-abs error (20 repeats)")
    ax1.set_title("Second derivatives amplify noise (~2000x here)")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(which="both", alpha=0.3)
    hs = np.asarray(steps["step_sizes"])
    errs = np.asarray(steps["errors"])
    best = int(np.argmin(errs))
    ax2.loglog(hs, errs, "d-", ms=4, color="tab:purple", label="numerical Hessian error")
    ax2.axvline(hs[best], color="k", ls="--", lw=1.2, label=f"best h ~ {hs[best]:.0e}")
    ax2.set_xlabel("finite-difference step h")
    ax2.set_ylabel("max |H_numeric - H_exact|")
    ax2.set_title("The h trade-off: roundoff (small h) vs truncation (large h)")
    ax2.legend(loc="upper center", fontsize=9)
    ax2.grid(which="both", alpha=0.3)
    save_figure(fig, figure_path)


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercises and all figures."""
    random.seed(SEED)
    np.random.seed(SEED)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    section("SCENARIO 1 (happy path): the card's Taylor workflow on f(x) = x^2")
    square = TaylorApproximationScenario(
        function=make_square(),
        expansion_point=np.array([2.0]),
        offsets=[np.array([0.3]), np.array([-0.25]), np.array([1.0])],
    )
    square.run()
    print("  Card formula f(a) + 2a(x-a) + (x-a)^2 with a=2, x=2.3: 4 + 4*0.3 + 0.09 = 5.29")
    print("  -> the second-order Taylor of a quadratic is exact: (x-a)^2 IS the curvature term.")

    section("SCENARIO 1b (happy path): 2-D nonlinear function, offset doubling")
    expcos = TaylorApproximationScenario(
        function=make_exp_cos(),
        expansion_point=np.array([0.3, 0.4]),
        offsets=[np.array([0.05, -0.03]), np.array([0.10, -0.06]), np.array([0.20, -0.12])],
    )
    res = expcos.run()
    e1 = res["first_order_error"]
    e2 = res["second_order_error"]
    print(f"  first-order error ratios when the offset doubles: "
          f"{[f'{e1[i + 1] / e1[i]:.2f}' for i in range(2)]} (theory 4.0)")
    print(f"  second-order error ratios when the offset doubles: "
          f"{[f'{e2[i + 1] / e2[i]:.2f}' for i in range(2)]} (theory 8.0)")

    section("SCENARIO 2 (edge cases): the card's pitfalls, risks and controls")
    edge = EdgeCaseDemonstrations()
    print("\n-- Pitfall: confusing the Jacobian with the Hessian --")
    edge.demonstrate_jacobian_vs_hessian_confusion()
    print("\n-- Pitfall: using a Taylor approximation far from the expansion point --")
    far = edge.demonstrate_taylor_far_from_expansion_point()
    print("\n-- Pitfall: ignoring the symmetry of the Hessian --")
    edge.demonstrate_hessian_symmetry()
    print("\n-- Risk: numerical second derivatives amplify noise --")
    noise = edge.demonstrate_noisy_second_derivatives()
    print("\n-- Control: choosing the finite-difference step size --")
    step_sizes = edge.demonstrate_step_size_tradeoff()
    print("\n-- Risk: full Hessians do not scale to large models --")
    edge.demonstrate_hessian_infeasibility()
    print("\n-- Control: input validation raises informative errors --")
    edge.demonstrate_input_validation()

    section("SCENARIO 3: curvature in action - Newton's method vs gradient descent")
    newton_res = NewtonMethodScenario().run()

    section("SCENARIO 4: ELI5 walkthrough")
    eli5_walkthrough()

    section("SCENARIO 5: exercise solutions")
    print("\nExercise 1 - Jacobian of the softmax:")
    Exercise1Solution().run()
    print("\nExercise 2 - Hessian of the quadratic form x^T A x:")
    Exercise2Solution().run()
    print("\nExercise 3 - first- vs second-order Taylor for exp(x):")
    Exercise3Solution().run()

    section("FIGURES")
    plot_taylor_orders_sin(FIGURES_DIR / "MATH011_fig1_taylor_orders_sin.png")
    plot_taylor_error_growth(FIGURES_DIR / "MATH011_fig2_taylor_error_growth.png", far)
    plot_curvature_newton(FIGURES_DIR / "MATH011_fig3_curvature_newton_contours.png", newton_res)
    plot_hessian_noise_stepsize(FIGURES_DIR / "MATH011_fig4_hessian_noise_stepsize.png",
                                noise, step_sizes)
    print("\nAll scenarios completed. Module MATH-011 finished successfully.")


if __name__ == "__main__":
    main()
