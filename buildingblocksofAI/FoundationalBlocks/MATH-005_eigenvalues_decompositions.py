"""MATH-005 -- Eigenvalues, Eigenvectors, and Matrix Decompositions.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


A self-contained learning module for card MATH-005 of a 37-card AI curriculum.
Run:  python3 MATH-005_eigenvalues_decompositions.py   (exit 0, ~3 s, seed 42)
It prints a full teaching transcript and saves four figures under figures/.

1. Concept Summary (ELI5)
=========================
Imagine a magic rubber sheet that stretches and squishes everything drawn on it.  Most
arrows drawn on the sheet come out tilted, but a few special arrows keep pointing exactly
their own way and are only stretched or shrunk: those arrows are the eigenvectors, and
their stretch factors are the eigenvalues.  The singular value decomposition (SVD)
describes the whole sheet with three simple moves -- turn, stretch along perpendicular
axes, turn again -- and those stretch amounts are the singular values.  If the sheet
squashes some direction almost flat, the condition number (largest stretch divided by
smallest stretch) becomes huge, warning us that tiny input mistakes can blow up into
giant output mistakes.

2. Use Cases
============
Seven use cases, each grounded in this card's content (its use cases, methods,
workflow, pitfalls, controls, and evaluation criteria).

### Use case 1 -- Analyzing representation geometry in embeddings
Word embeddings, sentence encoders, and recommender item vectors are all stored as
matrices: one row per token, sentence, or item, and one column per dimension.  The SVD
of such a matrix describes the true shape of that representation space.  Each singular
value measures how far the map stretches vectors along one perpendicular direction, so
a spectrum with three dominant values and a long tiny tail means the vectors really
live on an approximate three-dimensional subspace of an apparent fifty- or
three-hundred-dimensional space.  The associated singular vectors give interpretable
axes: in word embedding studies the top directions often track frequency or a dominant
semantic contrast, and practitioners check whether fine-tuning collapsed the vectors
onto a few directions (anisotropy).  The companion eigen-view uses the representation
covariance matrix, which is symmetric; the card's principle guarantees real,
non-negative eigenvalues (it is positive semi-definite) and orthogonal eigenvectors, so
each direction gets a clean share of total variance.  Comparing the covariance spectrum
before and after training shows whether the model concentrated variance on fewer axes
or spread it out.  The skills trained in this module are exactly the ones this analysis
needs: run np.linalg.svd, confirm U's columns are orthonormal, read the spectrum,
decide how many directions matter, and verify the reconstruction error of a truncated
approximation before drawing conclusions from its factors.

### Use case 2 -- Dimensionality reduction for visualization
PCA is the standard way to turn a many-column dataset into a 2-D scatter plot, and it
is nothing but the SVD of the centered data matrix.  Center the columns, call U, S,
Vt = np.linalg.svd(X, full_matrices=False), and the first two rows of Vt are the two
directions along which the data varies most; the projected coordinates (the scores)
are the first two columns of U scaled by the first two singular values.  The
explained-variance ratio of component i is S[i] squared over the sum of all squared
singular values, which equals the i-th eigenvalue of the covariance matrix divided by
the total variance.  This module verifies that equivalence numerically: S^2/(n-1)
reproduces the covariance eigenvalues, and each principal component matches a
covariance eigenvector up to sign.  Doing PCA through the SVD is also the numerically
preferred route, because forming the covariance matrix explicitly squares the
condition number, while the SVD of the centered data does not.  A habit from the
card's workflow: inspect the spectrum before trusting a 2-D picture.  If the first two
directions carry most of the energy, the plot is a faithful summary; if the spectrum
decays slowly, two axes hide most of the variation and the picture can mislead.  The
reconstruction-error check quantifies exactly how much the 2-D projection discards.

### Use case 3 -- Checking numerical stability of matrix operations
Whenever a pipeline inverts a matrix, solves a linear system, or fits a model by least
squares, the condition number decides how many digits of the answer can be trusted.
cond(A) is the ratio of the largest to the smallest singular value, and it bounds the
worst-case amplification of relative error: for A x = b, the relative change in x is
at most cond(A) times the relative change in b (similarly for perturbations of A
itself).  A matrix with cond near 1 loses almost no precision; a near-singular matrix
with cond in the billions can turn a rounding error into a completely wrong answer.
The card's best practice is direct: report condition numbers when inverting matrices.
In ML this matters whenever features are nearly collinear (two columns almost
proportional), which makes the design matrix ill-conditioned and the fitted
coefficients unstable.  This module builds a matrix with condition number 1e10 and
shows a perturbation of relative size 1e-8 in the right-hand side moving the solution
by a factor of exactly 100 in relative terms -- precisely the bound cond times 1e-8.
The defenses demonstrated: compute the singular values and look at their ratio; prefer
np.linalg.solve or the SVD-based pseudo-inverse over explicit inversion; treat a huge
condition number as a warning about the data, not a numerical nuisance to silence.

### Use case 4 -- Low-rank approximation for compression and denoising
The card's featured method, low-rank approximation, replaces an m-by-n matrix with the
best rank-k approximation built from its top k singular values and vectors: A_k =
U[:, :k] @ diag(S[:k]) @ Vt[:k, :].  The Eckart-Young theorem guarantees that no other
rank-k matrix is closer in Frobenius norm (the square root of the sum of squared
entries), which is why truncated SVD is the default tool whenever a matrix must be
compressed.  Storage drops from m*n numbers to k*(m + n + 1), which for a 1000x1000
matrix of numerical rank 20 is a million entries reduced to about forty thousand.  The
same operation denoises: a clean signal usually concentrates its energy in a few
directions, while independent noise spreads evenly across all of them, so truncation
keeps the signal and discards most of the noise floor.  The module demonstrates both
effects on a synthetic matrix that is exactly rank 3 plus small Gaussian noise: the
error of A_k collapses once k reaches the true rank, and the discarded singular values
are tiny.  The card's control step is included as a hard rule: verify the
reconstruction error after truncation rather than assuming the truncation was safe.
The same verification catches the card's failure signal: a large reconstruction error
at full rank means the decomposition itself is broken (wrong shapes, wrong ordering,
corrupted data) and the run should stop before conclusions are drawn from the factors.

### Use case 5 -- Inspecting covariance spectra before modeling
The card's implementation workflow is a compact routine every data scientist should
run from memory: generate (or load) a small data matrix, compute its covariance,
apply np.linalg.svd to the covariance, and inspect the singular values together with
the reconstruction error.  The covariance matrix is symmetric and positive
semi-definite, so the card's theory applies cleanly: all eigenvalues are real and
non-negative, eigenvectors are orthogonal, and each eigenvalue is the variance of the
data along the corresponding eigenvector direction.  Reading that spectrum answers
practical questions before any model is fit.  A few large eigenvalues mean the
features are mostly redundant mixtures of a few underlying factors, so dimensionality
reduction or regularization is safe and effective.  Eigenvalues close to zero expose
exact or near-exact linear dependencies between columns -- the collinearity that
destabilizes linear regression -- and their count tells you how many directions to
drop.  Reconstruction error of the covariance at rank k summarizes how much correlation
structure the top k directions carry, a principled way to choose k.  Because the
covariance is symmetric, np.linalg.eigh is the appropriate call: faster than the
general eig routine, and it cannot return complex values.  The module runs this exact
workflow on a seeded 60-by-6 dataset whose columns are mixtures of three hidden
factors, so the expected answer (three dominant directions) is known in advance.

### Use case 6 -- QR decomposition inside solvers and orthogonalization
QR factorization writes A = Q R with the columns of Q orthonormal (perpendicular and
unit length) and R upper triangular, and it is the workhorse hiding inside many
numerical routines.  The least-squares problem min ||A x - b|| that linear regression
solves becomes trivial once A = Q R: because Q preserves lengths and angles, the
solution follows by back-substitution through the triangular system R x = Q^T b.
This route avoids the normal equations A^T A x = A^T b, whose condition number is the
square of cond(A) -- the difference between losing two digits and losing sixteen.
The same factorization is the stable engine behind Gram-Schmidt orthogonalization
(turning a list of possibly skewed vectors into a perpendicular basis), behind the
first step of many eigenvalue algorithms, and inside np.linalg.lstsq.  When a design
matrix has nearly collinear columns, QR still produces an orthogonal basis without
the catastrophic cancellation that direct methods suffer.  The module's QR scenario
verifies every factor property numerically: Q^T Q equals the identity to machine
precision, the below-diagonal part of R is exactly zero, A is reconstructed exactly
from the two factors, and the QR-based least-squares solution matches
np.linalg.lstsq to rounding.  These are the card's evaluation criteria -- decomposition
accuracy and numerical stability -- applied to the factorization that makes linear
solvers trustworthy.  The habit generalizes: any matrix claiming to be orthogonal
should be audited through its Gram matrix before it is believed.

### Use case 7 -- Stability checks in training and evaluation
The card closes its core content by noting that condition numbers matter for numerical
stability in training and evaluation, and that is a daily concern in ML code.
Ill-conditioned matrices slow optimizers: a quadratic loss whose Hessian has
eigenvalues at very different scales has narrow curved valleys, and a step size that
is safe along one eigenvector direction overshoots along another, which is why
second-order methods precondition by the inverse square root of the Hessian spectrum.
Before training, checking the condition number of the feature matrix or its covariance
tells you whether such problems are expected and whether centering, scaling, or
dropping near-collinear columns is needed.  During evaluation, near-collinear features
make coefficient estimates and importance scores swing wildly under resampling, because
the solve producing them is ill-conditioned; a reported condition number is the honest
way to qualify such results.  The SVD also offers the remedy: truncating or damping the
smallest singular values is exactly what the pseudo-inverse and ridge regularization
do, trading a little bias for a large reduction in variance and sensitivity.  This
module trains the reflexes: compute the singular values, look at their ratio, prefer
SVD-based solves for borderline systems, and always verify the reconstruction error
of any truncated factorization.  The near-singular demo shows what is at stake: with
condition number around 1e10, relative perturbations of size 1e-8 moved the solution
by two orders of magnitude.

3. Assumptions
==============
- Python 3.12.16 on Linux, CPU-only (no CUDA/GPU), 2 cores, 4 GB RAM.
- numpy 2.1.3 and matplotlib 3.9.2 (Agg backend, headless); no other third-party
  library.  scipy is optional per the card and NOT used: eig, eigh, svd, qr, cond,
  lstsq, matrix_rank, cov all exist in numpy, so the module stays numpy-only.
  scikit-learn is not needed because PCA is demonstrated directly from the SVD,
  following the card's tool list ("NumPy; SciPy optional").
- Seed 42, set at import and re-set inside every dataset builder: identical
  matrices across runs, independent of the order in which builders are called.
- Data: small in-memory float64 arrays (2x2 up to 60x6); no file or network
  access; output goes to stdout and figures/.
- Scope limits: small dense matrices only; no sparse or iterative large-scale
  solvers (e.g. Lanczos), no randomized SVD, no GPU.
- Interpretations of the card (stated, not guessed silently):
  (a) "by hand" in Exercise 1 = the closed-form paper route implemented step by
      step: eigenvalues of A^T A from the 2x2 quadratic, sigma = sqrt(lambda),
      the eigenvector formula [b, lambda - a] for a symmetric 2x2, then
      u_i = A v_i / sigma_i, compared against np.linalg.svd at the end;
  (b) "near-singular" = full numerical rank but a smallest singular value of
      order 1e-10 times the largest (cond ~ 1e10 or worse);
  (c) the workflow's "small random matrix" = a 60x6 samples-by-features matrix
      whose 6 columns are seeded linear mixtures of 3 hidden factors plus
      0.1-scaled noise, so the covariance spectrum is informative (a pure iid
      Gaussian matrix would give a nearly flat, boring spectrum);
  (d) "reconstruction error" = relative Frobenius norm ||A - A_k||_F / ||A||_F
      unless stated otherwise.

4. Source Datasets
==================
All data are synthetic, generated inside this file with numpy's global RNG seeded
with 42 (np.random.seed(42)); nothing is downloaded.  License for all: generated by
this module, CC0.
- DS1 random_data_matrix -- 60 rows (samples) x 6 columns (features), float64:
  3 hidden standard-normal factors mixed by a fixed loader matrix plus 0.1-scaled
  Gaussian noise; used by the covariance / PCA workflow scenario.  Code:
  build_random_data_matrix().
- DS2 low_rank_matrix -- 50 x 10, float64: exact rank-3 product L (50x3) @ R (3x10)
  of standard-normal factors plus 0.05-scaled noise, so the true rank is known to
  be 3; used by the low-rank scenario and figures 2 and 3.  Code:
  build_low_rank_matrix().
- Fixed handcrafted matrices (no randomness, inline where used): symmetric demo
  [[2, 1], [1, 2]]; rotation [[0, -1], [1, 0]]; defective shear [[1, 1], [0, 1]];
  exercise-1 matrix [[3, 0], [4, 5], [0, 0]]; pitfall matrices [[4, 3], [3, -4]]
  and [[1, 2], [0, 3]].
- Seeded matrices: 4x4 standard normal (Exercise 2, build_exercise2_matrix());
  4x4 near-singular rank-3 plus 1e-10 noise (Exercise 3,
  build_exercise3_matrix()); 5x3 standard normal for the SVD/QR happy paths
  (build_rectangular_demo_matrix()); 4x4 well-conditioned and 4x4 cond=1e10
  matrices for the conditioning scenario (build_well_conditioned_matrix(),
  build_near_singular_matrix()).

5. Working Code
===============
Classes (all documented, all driven by main()):
- MatrixScenario (base): validated input plus a shared PASS/FAIL check that
  delegates to the module-level check(); the numeric helpers (relative_error,
  orthogonality_defect, truncated_svd, condition_number_manual, validate_matrix)
  live at module level and are reused everywhere (DRY).
- SymmetricEigenScenario (happy path): eigendecomposition of a symmetric matrix;
  verifies A v = lambda v, orthogonality of eigenvectors, trace/determinant
  identities.
- SVDScenario (happy path): SVD of a rectangular 5x3 matrix; verifies orthonormal
  factors, sorted non-negative singular values, exact full-rank reconstruction,
  sigma^2 = eig(A^T A), and A v_i = sigma_i u_i.
- LowRankScenario: the card's workflow (data -> covariance -> svd -> spectrum +
  reconstruction error), the PCA connection, low-rank approximation with the
  Eckart-Young identity check.
- QRScenario (happy path): QR factors, their properties, and a QR-based
  least-squares solve compared with np.linalg.lstsq.
- ConditioningScenario: manual vs numpy condition numbers and the
  perturbation-amplification experiment on a cond = 1e10 matrix.
- EdgeCaseScenario (labelled edge cases): eigenvalues are not singular values;
  eigenvectors of non-symmetric matrices are NOT orthogonal; some matrices have
  complex eigenvalues (and eigh misused on them silently answers a different
  question); defective matrices have no eigenbasis; wrong type / wrong shape /
  empty / NaN / infinite inputs raise TypeError or ValueError with informative
  messages.
- Exercise1Solution, Exercise2Solution, Exercise3Solution: the card's three
  exercises, runnable and self-verifying (see section 10).

6. ELI5 Code Walkthrough
========================
See eli5_walkthrough() below: it takes one 2x2 rubber-sheet matrix, shows which
arrows keep their direction (eigenvectors), what their stretch factors are
(eigenvalues), how singular values describe the longest and shortest stretch, and
why a huge condition number means noise explodes.  Every number it mentions is
computed and printed, never merely asserted.

7. Visualization
================
Saved under figures/ (dpi=120), paths printed on run:
- figures/MATH005_fig1_eigenvector_geometry.png -- input: the unit circle with
  the two eigenvector arrows; output: the ellipse A maps it to, stretched by the
  eigenvalues 3 and 1 along those same directions.
- figures/MATH005_fig2_singular_spectrum.png -- singular value spectrum of DS2
  (bars) and the cumulative fraction of squared singular values versus k,
  showing the known rank-3 structure.
- figures/MATH005_fig3_reconstruction_error.png -- relative Frobenius error of
  A_k versus rank k for DS2 (log scale) and for the 4x4 exercise matrix (bars,
  strictly decreasing per Eckart-Young).
- figures/MATH005_fig4_orthogonality_heatmaps.png -- Gram-matrix heatmaps: SVD
  factor U (orthonormal), eigenvectors of a symmetric matrix (orthogonal),
  eigenvectors of a non-symmetric matrix (NOT orthogonal).

8. Expected Outcomes
====================
All deterministic under seed 42; two runs print identical transcripts (values below
are from an actual run; PASS tolerances shown in the transcript).
- SymmetricEigenScenario: eigenvalues print as exactly 1.0 and 3.0; residual
  ||A v - lambda v|| = 0.0; orthogonality defect 2.2e-16; trace and determinant
  identities hold to 4.4e-16.
- SVDScenario (5x3, seed 42): singular values [2.782368, 2.302811, 0.891032];
  U defect 1.0e-15; V defect 2.5e-16; full-rank reconstruction 5.5e-16;
  |sigma^2 - eig(A^T A)| = 8.9e-16; max ||A v_i - sigma_i u_i|| = 9.4e-16.
- LowRankScenario: covariance spectrum [1.696, 1.0948, 0.5569, 0.011, 0.010,
  0.006]; top-3 variance share 0.9920; covariance reconstruction error 0.2661 at
  k=2 and 0.0076 at k=3; S^2/(n-1) matches eig(C) to 1.1e-15; |cos| between
  principal components and covariance eigenvectors = 1.000000; DS2 errors
  0.7087, 0.3688, 0.0260, 0.0227, 0.0199 for k=1..5; Eckart-Young gap 7.1e-15.
- QRScenario: Q defect 1.0e-15; below-diagonal R exactly 0.0; ||A - QR||/||A|| =
  2.0e-16; QR least squares vs np.linalg.lstsq gap 1.9e-16.
- ConditioningScenario: well-conditioned cond 2.3689; near-singular matrix
  singular values [1.0, 0.1, 0.01, 1.00e-10]; cond 9.999999e+09; the 1e-8
  worst-direction perturbation moves the solution by a relative 100.0000,
  matching the bound cond * 1e-8 = 100.0000.
- EdgeCaseScenario: eigenvalues vs singular values {3, 1}/{3, 1} (symmetric PD --
  the trap), {5, -5}/{5, 5} (indefinite), {3, 1}/{3.6503, 0.8219}
  (non-symmetric); sigma^2 = eig(A^T A) to 1.8e-15; non-symmetric eigenvector Gram
  off-diagonal 0.7071 (NOT orthogonal) while ||N v - lambda v|| = 0.0; rotation
  eigenvalues [0.+1.j, 0.-1.j] and eigh misused on it returns [-1, 1]; defective
  shear has eigenvalues [1, 1] but eigenvector rank 1 (no eigendecomposition)
  while its SVD exists with sigma [1.618034, 0.618034]; all six invalid inputs
  rejected with TypeError/ValueError.
- Exercise 1: hand route gives eigenvalues of A^T A = 45.000000, 5.000000 and
  sigma 6.708204, 2.236068 (= 3*sqrt(5), sqrt(5)); numpy agrees to 8.9e-16
  (vectors to 4.4e-16 in 1 - |cos|); U defect 5.6e-16; reconstruction 2.3e-16.
- Exercise 2: singular values [3.079589, 1.925523, 0.919988, 0.341649]; relative
  errors 0.574439 (k=1), 0.260848 (k=2), 0.090809 (k=3), 5.9e-16 (k=4);
  Eckart-Young gap 2.2e-15; strictly decreasing.
- Exercise 3: singular values [6.128154, 1.742010, 1.650067, 4.689895e-11]; cond
  1.306672e+11 (np.linalg.cond agrees exactly); numerical rank 4; a 1e-8
  worst-direction perturbation of b changes the solution by a relative 1.307e+03.
- Figures: the four PNG files from section 7 are (re)written under figures/ on
  every run.  Runtime: about 3 seconds, CPU-only.

9. Exercises
============
Attempt these before reading the solution classes; hints only.
1. Compute the SVD of the 3x2 matrix [[3, 0], [4, 5], [0, 0]] by hand and with
   NumPy.  Hints: form A^T A and solve its 2x2 quadratic lambda^2 - tr*lambda +
   det = 0; sigma_i = sqrt(lambda_i); an eigenvector of [[a, b], [b, c]] for
   eigenvalue lambda is proportional to [b, lambda - a]; then u_i = A v_i /
   sigma_i.  With NumPy use np.linalg.svd(A, full_matrices=False) and verify
   that the columns of U are orthonormal and the full-rank reconstruction is
   exact.
2. Compare the reconstruction error for k = 1, 2, 3 on a 4x4 matrix (seed-42
   standard normal).  Hints: A_k = U[:, :k] @ diag(S[:k]) @ Vt[:k, :]; measure
   the relative Frobenius error; expect it to strictly decrease with k, and
   verify ||A - A_k||_F^2 equals the sum of squared singular values beyond k
   (the Eckart-Young identity).
3. Estimate the condition number of a near-singular matrix.  Hints: build a
   rank-3 4x4 product and add 1e-10-scaled noise; compute cond = sigma_max /
   sigma_min and cross-check with np.linalg.cond; then perturb the right-hand
   side by a relative 1e-8 in the direction of the last left singular vector
   and watch the solution move by roughly cond * 1e-8.

10. Exercise Solutions
======================
The three solutions are implemented as runnable dataclasses in this same file
(per the curriculum's request): Exercise1Solution, Exercise2Solution and
Exercise3Solution.  Each prints its full working, verifies the card's criteria
(orthonormal factors, reconstruction error, condition number) with PASS/FAIL
checks, and is executed by main().
"""

# .
# Purpose: self-contained teaching module for curriculum card MATH-005
# (eigenvalues, eigenvectors, SVD, QR, low-rank approximation, condition
# number).  numpy-only by design; every number printed is computed live.

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless backend, must be set before importing pyplot

import matplotlib.pyplot as plt

SEED: int = 42
FIGURES_DIR: Path = Path(__file__).resolve().parent / "figures"

# Fixed seeds at import time (and again in main) so every run is identical.
random.seed(SEED)
np.random.seed(SEED)

# Every check() printing "[FAIL]" appends a line here; the final summary
# must show zero failures.
FAILED_CHECKS: list[str] = []


def section(title: str) -> None:
    """Print a delimited header so the console transcript is scannable."""
    bar = "=" * 74
    print(f"\n{bar}\n{title}\n{bar}")


def check(label: str, value: float, tolerance: float) -> bool:
    """Print a PASS/FAIL line comparing *value* against *tolerance*."""
    ok = bool(value <= tolerance)
    if not ok:
        FAILED_CHECKS.append(f"{label} ({value:.3e} > {tolerance:.1e})")
    status = "PASS" if ok else "FAIL"
    print(f"    [{status}] {label}: {value:.3e}  (tolerance {tolerance:.1e})")
    return ok


def validate_matrix(values: object, name: str = "matrix") -> np.ndarray:
    """Return *values* as a finite 2-D float64 array, or raise.

    WHY: a wrong input should stop here with a clear message instead of
    deep inside LAPACK with a cryptic one.

    Raises:
        TypeError: if *values* is not numeric (string, dict, nested text).
        ValueError: if it is not 2-D, is empty, or contains NaN/inf.
    """
    if isinstance(values, (str, bytes, bool, dict)):
        raise TypeError(f"{name}: expected a numeric 2-D array, got {type(values).__name__}")
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name}: cannot interpret input as numeric ({exc})") from exc
    if arr.ndim != 2:
        raise ValueError(f"{name}: expected a 2-D matrix, got ndim={arr.ndim}")
    if arr.size == 0:
        raise ValueError(f"{name}: matrix must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: matrix contains NaN or infinite entries")
    return arr


def relative_error(exact: np.ndarray, approx: np.ndarray) -> float:
    """Relative Frobenius error ||exact - approx||_F / ||exact||_F.

    The Frobenius norm is the square root of the sum of squared entries;
    dividing by the norm of the target makes errors comparable.
    """
    denom = float(np.linalg.norm(exact))
    if denom == 0.0:
        return float(np.linalg.norm(exact - approx))
    return float(np.linalg.norm(exact - approx) / denom)


def orthogonality_defect(matrix: np.ndarray) -> float:
    """max |M^T M - I|: exactly 0 when the columns are orthonormal.

    'Orthogonal' means pairwise perpendicular; 'orthonormal' adds unit
    length.  The Gram matrix M^T M collects all pairwise dot products.
    """
    gram = matrix.T @ matrix
    return float(np.max(np.abs(gram - np.eye(gram.shape[0]))))


def truncated_svd(matrix: np.ndarray, k: int) -> np.ndarray:
    """Rank-k approximation U[:, :k] @ diag(S[:k]) @ Vt[:k, :], best possible.

    This is the card's example line, kept in ONE place and reused by the
    low-rank scenario, the exercises and the figures (DRY).  By the
    Eckart-Young theorem no rank-k matrix is closer in Frobenius norm.
    """
    U, S, Vt = np.linalg.svd(matrix, full_matrices=False)
    return U[:, :k] @ np.diag(S[:k]) @ Vt[:k, :]


def condition_number_manual(matrix: np.ndarray) -> float:
    """cond_2(A) = sigma_max / sigma_min (the card's definition)."""
    S = np.linalg.svd(matrix, compute_uv=False)
    return float(S[0] / S[-1])


def show_matrix(name: str, arr: np.ndarray) -> None:
    """Print a small matrix as an indented, readable block."""
    print(f"  {name} ({arr.shape[0]}x{arr.shape[1]}):")
    print(np.array2string(np.asarray(arr), precision=4, prefix="    "))


def descending_eigenvalues(matrix: np.ndarray) -> np.ndarray:
    """Eigenvalues sorted largest-first; kept real when imaginary part is 0."""
    w = np.linalg.eigvals(matrix)
    if np.max(np.abs(w.imag)) < 1e-12:
        w = w.real
    return np.sort(w)[::-1]


def build_random_data_matrix() -> np.ndarray:
    """DS1: 60 samples x 6 features; columns mix 3 hidden factors (seed 42).

    WHY mixtures: the card's workflow inspects the covariance spectrum, and a
    pure iid Gaussian matrix would give a nearly flat, boring spectrum; three
    hidden factors make the 'few dominant directions' structure visible.
    """
    np.random.seed(SEED)
    base = np.random.randn(60, 3)
    loaders = np.array([[1.0, 0.9, 0.1, 0.0, 0.2, 0.1],
                        [0.2, 0.1, 0.8, 0.2, 0.0, 0.1],
                        [0.0, 0.1, 0.2, 0.9, 0.7, 0.1]])
    return base @ loaders + 0.1 * np.random.randn(60, 6)


def build_low_rank_matrix() -> np.ndarray:
    """DS2: 50x10 matrix of true rank 3 plus 0.05-scaled noise (seed 42)."""
    np.random.seed(SEED)
    left = np.random.randn(50, 3)
    right = np.random.randn(3, 10)
    return left @ right + 0.05 * np.random.randn(50, 10)


def build_rectangular_demo_matrix() -> np.ndarray:
    """5x3 standard-normal matrix for the SVD and QR happy paths (seed 42)."""
    np.random.seed(SEED)
    return np.random.randn(5, 3)


def build_well_conditioned_matrix() -> np.ndarray:
    """4x4 matrix with a modest condition number (seed 42)."""
    np.random.seed(SEED)
    return np.eye(4) + 0.25 * np.random.randn(4, 4)


def build_near_singular_matrix() -> np.ndarray:
    """4x4 matrix with condition number 1e10 by construction (seed 42).

    Built as U0 @ diag(1, 0.1, 0.01, 1e-10) @ V0^T from seeded random
    orthogonal factors, so sigma_max / sigma_min is exactly 1e10.
    """
    np.random.seed(SEED)
    U0, _ = np.linalg.qr(np.random.randn(4, 4))
    V0, _ = np.linalg.qr(np.random.randn(4, 4))
    return U0 @ np.diag([1.0, 0.1, 0.01, 1.0e-10]) @ V0.T


def build_exercise2_matrix() -> np.ndarray:
    """4x4 standard-normal matrix for the truncation exercise (seed 42)."""
    np.random.seed(SEED)
    return np.random.randn(4, 4)


def build_exercise3_matrix() -> np.ndarray:
    """4x4 near-singular matrix: exact rank 3 plus 1e-10 noise (seed 42)."""
    np.random.seed(SEED)
    G = np.random.randn(4, 3)
    H = np.random.randn(3, 4)
    return G @ H + 1.0e-10 * np.random.randn(4, 4)


@dataclass
class MatrixScenario:
    """Base for scenarios: validated input plus the shared PASS/FAIL check.

    DRY: check bookkeeping lives once in the module-level check(), so
    tolerances and message formats stay consistent everywhere.
    """

    matrix: np.ndarray

    def __post_init__(self) -> None:
        self.matrix = validate_matrix(self.matrix)

    def check(self, label: str, value: float, tolerance: float) -> bool:
        """Delegate to the module-level check (shared with standalone demos)."""
        return check(label, value, tolerance)


@dataclass
class SymmetricEigenScenario(MatrixScenario):
    """Happy path: eigendecomposition of a symmetric matrix.

    Shows the card principle 'symmetric matrices have real eigenvalues and
    orthogonal eigenvectors' on S = [[2, 1], [1, 2]]; verifies A v = lambda v.
    """

    matrix: np.ndarray = field(default_factory=lambda: np.array([[2.0, 1.0], [1.0, 2.0]]))

    def run(self) -> dict[str, float]:
        """Run the demonstration and return the headline numbers."""
        A = self.matrix
        show_matrix("symmetric matrix S", A)
        # eigh is the right tool for symmetric input: it exploits the
        # symmetry, runs faster, and guarantees real ascending eigenvalues.
        eigenvalues, eigenvectors = np.linalg.eigh(A)
        for lam, vec in zip(eigenvalues, eigenvectors.T):
            print(f"    lambda = {lam: .6f}   eigenvector = {np.array2string(vec, precision=4)}")
        residual = max(
            float(np.linalg.norm(A @ eigenvectors[:, i] - eigenvalues[i] * eigenvectors[:, i]))
            for i in range(A.shape[0]))
        self.check("max residual ||A v - lambda v||", residual, 1e-12)
        defect = orthogonality_defect(eigenvectors)
        self.check("eigenvector orthogonality max|Q^T Q - I|", defect, 1e-12)
        print(f"  all eigenvalues real (symmetric guarantee): {bool(np.all(np.isreal(eigenvalues)))}")
        self.check("trace identity |tr(S) - sum(lambda)|",
                   abs(float(np.trace(A)) - float(np.sum(eigenvalues))), 1e-10)
        self.check("determinant identity |det(S) - prod(lambda)|",
                   abs(float(np.linalg.det(A)) - float(np.prod(eigenvalues))), 1e-10)
        return {"residual": residual, "orthogonality_defect": defect}


@dataclass
class SVDScenario(MatrixScenario):
    """Happy path: SVD of a rectangular 5x3 matrix in economy mode.

    Verifies the card's properties: U and V orthogonal factors, singular
    values non-negative and sorted, exact full-rank reconstruction,
    sigma^2 = eig(A^T A), and A v_i = sigma_i u_i for every pair.
    """

    matrix: np.ndarray = field(default_factory=build_rectangular_demo_matrix)

    def run(self) -> dict[str, float]:
        """Run all SVD checks and return the headline numbers."""
        A = self.matrix
        show_matrix("rectangular matrix A", A)
        U, S, Vt = np.linalg.svd(A, full_matrices=False)  # economy mode
        print(f"  singular values: {np.array2string(S, precision=6)}")
        sorted_ok = bool(np.all(S >= 0)) and bool(np.all(np.diff(S) <= 0))
        print(f"  all sigma >= 0 and sorted descending: {sorted_ok}")
        u_defect = orthogonality_defect(U)
        v_defect = orthogonality_defect(Vt.T)
        self.check("U column orthonormality max|U^T U - I|", u_defect, 1e-12)
        self.check("V column orthonormality max|V^T V - I|", v_defect, 1e-12)
        recon = relative_error(A, U @ np.diag(S) @ Vt)
        self.check("full-rank reconstruction relative error", recon, 1e-12)
        # The bridge singular value -> eigenvalue: sigma_i^2 = eig(A^T A).
        gram_eigs = np.linalg.eigvalsh(A.T @ A)[::-1]  # eigvalsh is ascending
        self.check("max |sigma^2 - eig(A^T A)|",
                   float(np.max(np.abs(S ** 2 - gram_eigs))), 1e-10)
        worst = max(float(np.linalg.norm(A @ Vt[i] - S[i] * U[:, i]))
                    for i in range(len(S)))
        self.check("max ||A v_i - sigma_i u_i||", worst, 1e-12)
        print("  reading: economy mode gives U as 5x3, so U^T U = I_3 while")
        print("  U @ U^T is a 5x5 projection -- orthonormal COLUMNS, not a")
        print("  square orthogonal matrix.")
        return {"u_defect": u_defect, "reconstruction": recon}


@dataclass
class LowRankScenario(MatrixScenario):
    """The card's workflow: data -> covariance -> SVD -> spectrum and error.

    Part A follows the card's four steps on the covariance matrix, part B
    connects the SVD of centered data to PCA, part C runs low-rank
    approximation on a matrix of known rank 3 and checks Eckart-Young.
    """

    matrix: np.ndarray = field(default_factory=build_random_data_matrix)

    def run(self) -> dict[str, float]:
        """Run the workflow and return summary numbers."""
        X = self.matrix
        # ---- Part A: the card's steps 1-4 on the covariance ----
        C = np.cov(X, rowvar=False)
        show_matrix("covariance C = cov(X)", C)
        spectrum = np.linalg.svd(C, compute_uv=False)  # PSD: sigma = eigenvalue
        print(f"  singular values of C (= eigenvalues, C is PSD): "
              f"{np.array2string(spectrum, precision=4)}")
        top3 = float(np.sum(spectrum[:3]) / np.sum(spectrum))
        print(f"  variance share of the top 3 directions: {top3:.4f}")
        print(f"  covariance reconstruction error at k=2: "
              f"{relative_error(C, truncated_svd(C, 2)):.4f}")
        print(f"  covariance reconstruction error at k=3: "
              f"{relative_error(C, truncated_svd(C, 3)):.4f}")
        # ---- Part B: the PCA connection ----
        Xc = X - X.mean(axis=0)  # PCA starts by centering every feature
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        eigen_C = np.linalg.eigvalsh(C)[::-1]
        self.check("max |S^2/(n-1) - eig(C)| (PCA = covariance eigenvalues)",
                   float(np.max(np.abs(S ** 2 / (X.shape[0] - 1) - eigen_C))), 1e-10)
        _, Q = np.linalg.eigh(C)
        Q_desc = Q[:, ::-1]  # eigh is ascending; flip to descending order
        for i in range(3):
            cos = float(np.max(np.abs(Vt[i] @ Q_desc)))
            print(f"  principal component {i + 1} vs covariance eigenvector "
                  f"{i + 1}: |cos| = {cos:.6f}")
        # ---- Part C: low-rank approximation of the known-rank matrix ----
        M = build_low_rank_matrix()
        S_M = np.linalg.svd(M, compute_uv=False)
        print(f"  DS2 singular values: {np.array2string(S_M, precision=3)}")
        print("  k   rel. error   sqrt(sum discarded sigma^2)")
        norm_M = float(np.linalg.norm(M))
        ey_worst = 0.0
        for k in range(1, 6):
            err = relative_error(M, truncated_svd(M, k))
            tail = float(np.sqrt(np.sum(S_M[k:] ** 2)))
            print(f"  {k}   {err:8.4f}     {tail:8.4f}")
            ey_worst = max(ey_worst, abs(err * norm_M - tail))
        self.check("Eckart-Young ||A-A_k||_F == sqrt(sum_{i>k} sigma_i^2)",
                   ey_worst, 1e-8)
        return {"top3_variance_share": top3}


@dataclass
class QRScenario(MatrixScenario):
    """Happy path: QR decomposition and its role in linear solving.

    A = Q R with orthonormal Q and upper-triangular R.  Verifies the factors
    and solves least squares through them; this avoids the normal equations
    A^T A x = A^T b, whose condition number is the square of cond(A).
    """

    matrix: np.ndarray = field(default_factory=build_rectangular_demo_matrix)

    def run(self) -> dict[str, float]:
        """Verify the QR factors and the QR-based least-squares solve."""
        A = self.matrix
        show_matrix("matrix A", A)
        Q, R = np.linalg.qr(A)  # reduced mode by default: Q 5x3, R 3x3
        self.check("Q orthogonality max|Q^T Q - I|", orthogonality_defect(Q), 1e-12)
        below = float(np.max(np.abs(np.tril(R, -1))))
        print(f"  largest below-diagonal entry of R: {below:.3e} (upper triangular)")
        recon = relative_error(A, Q @ R)
        self.check("||A - Q R|| / ||A||", recon, 1e-12)
        np.random.seed(SEED)  # deterministic right-hand side
        b = np.random.randn(A.shape[0])
        # With Q orthonormal, min ||A x - b|| reduces to R x = Q^T b.
        x_qr = np.linalg.solve(R, Q.T @ b)
        x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
        self.check("QR solve vs np.linalg.lstsq, max |dx|",
                   float(np.max(np.abs(x_qr - x_lstsq))), 1e-10)
        print("  note: the normal equations would square the condition number;")
        print("  QR keeps it, which is why solvers prefer this route.")
        return {"reconstruction": recon}


@dataclass
class ConditioningScenario:
    """Condition numbers: how much a solve amplifies input noise.

    Part (a) a well-conditioned matrix, part (b) a matrix with cond = 1e10
    by construction, part (c) the perturbation experiment showing the
    amplification bound cond * ||delta b|| / ||b|| in action.
    """

    def run(self) -> dict[str, float]:
        """Run the three conditioning demonstrations."""
        A_good = build_well_conditioned_matrix()
        good_manual = condition_number_manual(A_good)
        good_np = float(np.linalg.cond(A_good))
        print(f"  well-conditioned matrix: cond = sigma_max/sigma_min = {good_manual:.4f}")
        print(f"  np.linalg.cond agrees: {good_np:.4f}")
        A_bad = build_near_singular_matrix()
        S = np.linalg.svd(A_bad, compute_uv=False)
        print(f"  near-singular matrix singular values: "
              f"[{S[0]:.4f}, {S[1]:.4f}, {S[2]:.4f}, {S[3]:.2e}]")
        bad_manual = condition_number_manual(A_bad)
        bad_np = float(np.linalg.cond(A_bad))
        print(f"  cond = {bad_manual:.6e} (target 1e10 by construction)")
        check("manual vs np.linalg.cond, relative gap",
              abs(bad_manual - bad_np) / bad_np, 1e-12)
        # ---- perturbation experiment on the near-singular matrix ----
        U, _, _ = np.linalg.svd(A_bad)
        b = U[:, 0].copy()              # best-case right-hand-side direction
        x = np.linalg.solve(A_bad, b)
        b_pert = b + 1.0e-8 * U[:, -1]   # add a worst-case (smallest-sigma) part
        x_pert = np.linalg.solve(A_bad, b_pert)
        rel_in = float(np.linalg.norm(b_pert - b) / np.linalg.norm(b))
        rel_out = float(np.linalg.norm(x_pert - x) / np.linalg.norm(x))
        bound = bad_manual * rel_in
        print(f"  perturb b by relative {rel_in:.1e} in the worst direction:")
        print(f"  relative change of the solution x: {rel_out:.4f} "
              f"(bound cond * {rel_in:.1e} = {bound:.4f})")
        check("bound holds up to floating-point noise (rel_out - bound)",
              rel_out - bound, 1e-2)
        print("  lesson: with cond ~ 1e10, an input perturbation of 1e-8 can")
        print("  move the solution by a factor of ~100.  Report cond before")
        print("  inverting; prefer solves or the SVD over explicit inverses.")
        return {"cond_good": good_manual, "cond_bad": bad_manual, "rel_out": rel_out}


@dataclass
class EdgeCaseScenario:
    """Labelled edge cases and pitfalls from the card.

    Each case_* method demonstrates ONE pitfall or limitation and prints the
    computed evidence, so nothing is claimed without being shown.  Extreme
    values (near-singular, cond ~ 1e10) live in ConditioningScenario and
    Exercise3Solution.
    """

    def case_eigenvalues_are_not_singular_values(self) -> None:
        """Pitfall: confusing eigenvalues with singular values."""
        print("  -- eigenvalues vs singular values, three matrices --")
        examples = [
            ("symmetric positive definite [[2,1],[1,2]]",
             np.array([[2.0, 1.0], [1.0, 2.0]])),
            ("symmetric indefinite [[4,3],[3,-4]]",
             np.array([[4.0, 3.0], [3.0, -4.0]])),
            ("non-symmetric [[1,2],[0,3]]",
             np.array([[1.0, 2.0], [0.0, 3.0]])),
        ]
        for name, M in examples:
            eig = descending_eigenvalues(M)
            sv = np.linalg.svd(M, compute_uv=False)
            print(f"    {name}")
            print(f"      eigenvalues (desc): {np.array2string(eig, precision=4)}")
            print(f"      singular values   : {np.array2string(sv, precision=4)}")
        print("  reading: the two lists coincide only for the FIRST matrix")
        print("  (symmetric positive definite) -- exactly why they get confused.")
        print("  Singular values are never negative, eigenvalues can be (+/-5")
        print("  above), and for non-symmetric matrices they differ entirely.")
        M = examples[2][1]
        tail_eigs = np.linalg.eigvalsh(M.T @ M)[::-1]
        sv = np.linalg.svd(M, compute_uv=False)
        gap = float(np.max(np.abs(tail_eigs - sv ** 2)))
        print(f"  the only universal link, sigma^2 = eig(A^T A): max gap {gap:.2e}")

    def case_eigenvectors_not_orthogonal(self) -> None:
        """Pitfall: assuming eigenvectors are always orthogonal."""
        M = np.array([[1.0, 2.0], [0.0, 3.0]])
        show_matrix("non-symmetric matrix N", M)
        w, V = np.linalg.eig(M)
        for i in range(2):
            print(f"    eigenpair {i + 1}: lambda = {w[i]:.4f}, v = "
                  f"{np.array2string(V[:, i], precision=4)}")
        residual = max(float(np.linalg.norm(M @ V[:, i] - w[i] * V[:, i]))
                       for i in range(2))
        print(f"    they are genuine eigenvectors: max ||N v - lambda v|| = {residual:.2e}")
        G = V.T @ V
        show_matrix("eigenvector Gram matrix V^T V (identity = orthogonal)", G)
        off = float(np.max(np.abs(G - np.eye(2))))
        print(f"    max |V^T V - I| = {off:.4f}  ->  NOT orthogonal "
              f"(off-diagonal cos = {G[0, 1]:.4f})")
        print("    orthogonality of eigenvectors is guaranteed only for")
        print("    SYMMETRIC matrices; do not assume it in general.")

    def case_complex_eigenvalues(self) -> None:
        """Limitation: some matrices have no real eigendecomposition."""
        R = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotates the plane 90 degrees
        show_matrix("90-degree rotation matrix R", R)
        w = np.linalg.eigvals(R)
        print(f"  eigenvalues: {np.array2string(w, precision=4)} (purely imaginary)")
        print("  no arrow keeps its direction under a 90-degree rotation, so")
        print("  real eigenvectors do not exist; np.linalg.eig returns complex")
        print("  ones.  Eigendecomposition is not defined for every matrix.")
        # What happens when eigh (symmetric-only) is misused on R:
        w_wrong = np.linalg.eigh(R)[0]
        symmetrized = np.tril(R) + np.tril(R, -1).T  # matrix eigh really saw
        w_sym = np.linalg.eigvalsh(symmetrized)
        print(f"  np.linalg.eigh(R) silently returns {np.array2string(w_wrong, precision=4)}")
        print("  -- the eigenvalues of the WRONG matrix built from R's lower")
        print(f"  triangle: {np.array2string(w_sym, precision=4)}.  Lesson:")
        print("  use eigh only for symmetric input; eig or svd for general input.")

    def case_defective_matrix(self) -> None:
        """Limitation: not every square matrix has a full set of eigenvectors."""
        D = np.array([[1.0, 1.0], [0.0, 1.0]])  # a shear
        show_matrix("defective matrix D (a shear)", D)
        w, V = np.linalg.eig(D)
        print(f"  eigenvalues: {np.array2string(w, precision=8)} "
              f"(algebraic multiplicity 2)")
        rank = int(np.linalg.matrix_rank(V))
        print(f"  independent eigenvectors (rank of eigenvector matrix): {rank}")
        print("  rank < 2 means D cannot be written V diag(lambda) V^-1:")
        print("  the eigendecomposition does NOT exist for this matrix.")
        sv = np.linalg.svd(D, compute_uv=False)
        print(f"  its SVD still exists: singular values = {np.array2string(sv, precision=6)}")
        print("  (SVD exists for every matrix; that robustness is why ML leans")
        print("  on it, as the card notes.)")

    def case_invalid_inputs(self) -> None:
        """Guard rails: wrong type / shape / non-finite inputs fail fast."""
        bad_inputs = [
            ("a string", "not a matrix"),
            ("nested text", [["a", "b"], ["c", "d"]]),
            ("1-D vector", np.array([1.0, 2.0])),
            ("empty matrix", np.zeros((0, 0))),
            ("NaN entry", np.array([[1.0, np.nan], [0.0, 1.0]])),
            ("infinite entry", np.array([[1.0, np.inf], [0.0, 1.0]])),
        ]
        for label, value in bad_inputs:
            try:
                validate_matrix(value)
            except (TypeError, ValueError) as exc:
                print(f"  rejected {label}: {type(exc).__name__}: {exc}")
            else:  # pragma: no cover - the guard above must always fire
                raise AssertionError(f"{label} should have been rejected")


@dataclass
class Exercise1Solution(MatrixScenario):
    """Exercise 1: SVD of a 3x2 matrix, computed by hand and with NumPy.

    'By hand' is the closed-form paper route (see section 3): eigenvalues
    of A^T A from the 2x2 quadratic, sigma = sqrt(lambda), eigenvectors of
    the symmetric 2x2 from [b, lambda - a], then u_i = A v_i / sigma_i.
    Card verifications: U columns orthonormal, exact full-rank reconstruction.
    """

    matrix: np.ndarray = field(
        default_factory=lambda: np.array([[3.0, 0.0], [4.0, 5.0], [0.0, 0.0]]))

    def run(self) -> dict[str, float]:
        """Compute both routes, compare them, run the card's checks."""
        A = self.matrix
        show_matrix("A (3x2)", A)
        ATA = A.T @ A
        show_matrix("A^T A (2x2, symmetric)", ATA)
        a, b, c = float(ATA[0, 0]), float(ATA[0, 1]), float(ATA[1, 1])
        disc = np.sqrt((a + c) ** 2 - 4.0 * (a * c - b * b))
        lam_hi, lam_lo = 0.5 * ((a + c) + disc), 0.5 * ((a + c) - disc)
        print(f"  hand: eigenvalues of A^T A = {lam_hi:.6f}, {lam_lo:.6f}")
        sigma = np.array([np.sqrt(lam_hi), np.sqrt(lam_lo)])
        print(f"  hand: singular values = {sigma[0]:.6f} (= 3*sqrt(5)), "
              f"{sigma[1]:.6f} (= sqrt(5))")
        v1 = np.array([b, lam_hi - a])
        v1 = v1 / np.linalg.norm(v1)
        v2 = np.array([b, lam_lo - a])
        v2 = v2 / np.linalg.norm(v2)
        u1 = A @ v1 / sigma[0]
        u2 = A @ v2 / sigma[1]
        print(f"  hand: v1 = {np.array2string(v1, precision=4)},  v2 = "
              f"{np.array2string(v2, precision=4)}")
        print(f"  hand: u1 = {np.array2string(u1, precision=4)},  u2 = "
              f"{np.array2string(u2, precision=4)}")
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        print(f"  numpy: singular values = {np.array2string(S, precision=6)}")
        self.check("hand vs numpy singular values, max gap",
                   float(np.max(np.abs(sigma - S))), 1e-12)
        # LAPACK may flip the sign of individual columns, so compare
        # alignments (|cos|) instead of raw differences.
        U_hand = np.column_stack([u1, u2])
        V_hand = np.column_stack([v1, v2])
        align_u = float(np.min(np.abs(np.diag(U.T @ U_hand))))
        align_v = float(np.min(np.abs(np.diag(Vt @ V_hand))))
        self.check("hand vs numpy U vectors, 1 - |cos|", 1.0 - align_u, 1e-12)
        self.check("hand vs numpy V vectors, 1 - |cos|", 1.0 - align_v, 1e-12)
        self.check("U columns orthonormal, max|U^T U - I|",
                   orthogonality_defect(U), 1e-12)
        self.check("full-rank reconstruction relative error",
                   relative_error(A, U @ np.diag(S) @ Vt), 1e-12)
        return {"sigma1": float(S[0]), "sigma2": float(S[1])}


@dataclass
class Exercise2Solution(MatrixScenario):
    """Exercise 2: reconstruction error for k = 1, 2, 3 on a 4x4 matrix.

    Truncating the SVD to k terms gives the best rank-k approximation
    (Eckart-Young); the error must decrease as k grows, and at k = 4
    (full rank) the reconstruction is exact.
    """

    matrix: np.ndarray = field(default_factory=build_exercise2_matrix)

    def errors(self) -> list[float]:
        """Relative Frobenius errors of the rank-k approximations, k=1..4."""
        return [relative_error(self.matrix, truncated_svd(self.matrix, k))
                for k in (1, 2, 3, 4)]

    def run(self) -> dict[str, float]:
        """Print the error table and verify Eckart-Young and monotonicity."""
        A = self.matrix
        show_matrix("A (4x4, seed 42)", A)
        S = np.linalg.svd(A, compute_uv=False)
        print(f"  singular values: {np.array2string(S, precision=6)}")
        print("  the card asks for k = 1, 2, 3; k = 4 is the full-rank limit")
        print("  k   relative error   Eckart-Young tail sqrt(sum_{i>k} sigma^2)")
        norm_A = float(np.linalg.norm(A))
        ey_worst = 0.0
        errors = self.errors()
        for k, err in zip(range(1, 5), errors):
            tail = float(np.sqrt(np.sum(S[k:] ** 2)))
            print(f"  {k}        {err:.6f}                {tail:.6f}")
            ey_worst = max(ey_worst, abs(err * norm_A - tail))
        self.check("Eckart-Young identity max gap", ey_worst, 1e-10)
        decreasing = all(errors[i] > errors[i + 1] for i in range(3))
        print(f"  errors strictly decreasing in k: {decreasing}")
        self.check("full-rank (k=4) reconstruction error", errors[3], 1e-12)
        return {"error_k1": errors[0], "error_k2": errors[1], "error_k3": errors[2]}


@dataclass
class Exercise3Solution(MatrixScenario):
    """Exercise 3: condition number of a near-singular matrix.

    A 4x4 matrix of exact rank 3 plus 1e-10-scaled noise: the fourth
    singular value is tiny but nonzero, so the matrix is invertible in
    theory yet hopeless in practice -- the classic near-singular case.
    """

    matrix: np.ndarray = field(default_factory=build_exercise3_matrix)

    def run(self) -> dict[str, float]:
        """Estimate the condition number and show why it matters."""
        A = self.matrix
        show_matrix("A (4x4 near-singular)", A)
        S = np.linalg.svd(A, compute_uv=False)
        print("  singular values:")
        for i, s in enumerate(S, start=1):
            print(f"    sigma_{i} = {s:.6e}")
        manual = condition_number_manual(A)
        via_numpy = float(np.linalg.cond(A))
        print(f"  condition number sigma_max / sigma_min = {manual:.6e}")
        print(f"  np.linalg.cond(A)                       = {via_numpy:.6e}")
        self.check("manual vs np.linalg.cond, relative gap",
                   abs(manual - via_numpy) / via_numpy, 1e-9)
        print(f"  numerical rank (np.linalg.matrix_rank): {np.linalg.matrix_rank(A)}")
        print("  -> full rank on paper, near-singular in practice: the case")
        print("  the card warns about when inverting matrices.")
        # Why it matters: a 1e-8 relative perturbation of b along the
        # weakest direction moves the solution by about cond * 1e-8.
        U, _, _ = np.linalg.svd(A)
        b = U[:, 0].copy()
        x = np.linalg.solve(A, b)
        b_pert = b + 1.0e-8 * U[:, -1]
        x_pert = np.linalg.solve(A, b_pert)
        rel_in = float(np.linalg.norm(b_pert - b) / np.linalg.norm(b))
        rel_out = float(np.linalg.norm(x_pert - x) / np.linalg.norm(x))
        print(f"  perturbing b by relative {rel_in:.1e} (worst direction):")
        print(f"  relative change of the solution: {rel_out:.3e} "
              f"(bound cond * {rel_in:.1e} = {manual * rel_in:.3e})")
        return {"cond": manual, "rel_out": rel_out}


def eli5_walkthrough() -> None:
    """Narrate eigen-ideas with one 2x2 'rubber sheet' matrix, step by step.

    Every number mentioned is computed here and printed; nothing is
    asserted without being shown.
    """
    section("ELI5 walkthrough: the rubber sheet that stretches arrows")
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    show_matrix("the machine A (a rubber sheet)", A)
    print("  A takes an arrow and gives back a new arrow. Where do arrows go?")
    arrows = [("arrow [1, 0]", np.array([1.0, 0.0])),
              ("arrow [0, 1]", np.array([0.0, 1.0])),
              ("arrow [1, 1]", np.array([1.0, 1.0])),
              ("arrow [1, -1]", np.array([1.0, -1.0]))]
    for name, v in arrows:
        out = A @ v
        angle_in = float(np.degrees(np.arctan2(v[1], v[0])))
        angle_out = float(np.degrees(np.arctan2(out[1], out[0])))
        turn = "no turn" if abs(angle_out - angle_in) < 1e-9 else "turned"
        print(f"  {name:14s} -> [{out[0]:.0f}, {out[1]:.0f}]"
              f"  (angle {angle_in:.0f} -> {angle_out:.0f} degrees, {turn})")
    print("  Most arrows come out tilted. But the two diagonal arrows keep")
    print("  pointing exactly their own way: they only got stretched.")
    print("  Arrows like those are called EIGENVECTORS, and their stretch")
    print("  factors are the EIGENVALUES.")
    w, _ = np.linalg.eigh(A)
    print(f"  numpy says the eigenvalues are {w[0]:.0f} and {w[1]:.0f}: the")
    print("  arrow [1, -1] keeps its length (factor 1) and the arrow [1, 1]")
    print("  comes out 3 times longer (factor 3).")
    print("  New question: what is the LONGEST and the SHORTEST any unit")
    print("  arrow can get after the sheet touches it?  Those two extremes")
    print("  are the SINGULAR VALUES.")
    S = np.linalg.svd(A, compute_uv=False)
    print(f"  numpy says the singular values are {S[0]:.0f} and {S[1]:.0f}.")
    print("  (For this symmetric sheet they equal the eigenvalues -- that is")
    print("  exactly why people confuse the two ideas; for general sheets")
    print("  they differ, and singular values are never negative.)")
    cond = float(S[0] / S[1])
    print(f"  The CONDITION NUMBER is longest / shortest = {cond:.0f}. Friendly!")
    print("  If it were huge (say 1e10), some direction would be squashed")
    print("  almost flat, and a whisper of noise in the input would become")
    print("  a shout in the output.  That is why we always check it first.")


def save_figure(fig: plt.Figure, filename: str) -> Path:
    """Save *fig* into figures/ at dpi=120, close it, and print the path."""
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")
    return path


def figure_eigenvector_geometry() -> Path:
    """Fig 1: input unit circle + eigenvectors, and their images under A."""
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    _, Q = np.linalg.eigh(A)  # ascending eigenvalues [1, 3]
    v_small, v_big = Q[:, 0], Q[:, 1]  # v_big belongs to eigenvalue 3
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    curve_in = np.stack([np.cos(theta), np.sin(theta)])
    curve_out = A @ curve_in
    panels = [  # (title, curve, curve label, arrows, axis limit)
        ("Input: the unit circle and the eigenvector directions", curve_in,
         "all unit arrows (unit circle)",
         [(v_big, "tab:red", "eigenvector v1 (lambda = 3)"),
          (v_small, "tab:green", "eigenvector v2 (lambda = 1)")], 1.4),
        ("Output: A stretches the eigenvector axes by 3 and by 1", curve_out,
         "image of the unit circle (an ellipse)",
         [(A @ v_big, "tab:red", "A v1: stretched by 3"),
          (A @ v_small, "tab:green", "A v2: unchanged (factor 1)")], 3.6),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 5.1), constrained_layout=True)
    for ax, (title, curve, curve_label, arrows, lim) in zip(axes, panels):
        ax.plot(curve[0], curve[1], color="tab:blue", lw=2, label=curve_label)
        for vec, color, label in arrows:
            ax.quiver(0.0, 0.0, vec[0], vec[1], angles="xy", scale_units="xy",
                      scale=1, color=color, width=0.012, label=label)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="upper right", fontsize=8)
    return save_figure(fig, "MATH005_fig1_eigenvector_geometry.png")


def figure_singular_spectrum() -> Path:
    """Fig 2: singular value spectrum and cumulative energy of DS2."""
    M = build_low_rank_matrix()
    S = np.linalg.svd(M, compute_uv=False)
    k = np.arange(1, len(S) + 1)
    cumulative = np.cumsum(S ** 2) / np.sum(S ** 2)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.bar(k, S, color="tab:blue", label="singular values")
    ax.axvline(3.5, color="tab:red", ls="--", label="true rank boundary (3)")
    ax.set_xlabel("singular value index k")
    ax.set_ylabel("sigma_k")
    ax.set_title("Spectrum of the rank-3-plus-noise matrix (DS2)")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    ax.plot(k, cumulative, color="tab:blue", marker="o", label="cumulative energy")
    ax.axhline(0.99, color="gray", ls=":", label="99 percent of energy")
    ax.set_xlabel("number of kept singular values k")
    ax.set_ylabel("fraction of the sum of squared sigma")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Three directions hold almost all the energy")
    ax.legend(loc="lower right", fontsize=8)
    return save_figure(fig, "MATH005_fig2_singular_spectrum.png")


def figure_reconstruction_error() -> Path:
    """Fig 3: reconstruction error vs rank for DS2 and the 4x4 exercise."""
    M = build_low_rank_matrix()
    ks = np.arange(1, min(M.shape) + 1)
    errors = [relative_error(M, truncated_svd(M, kk)) for kk in ks]
    ex_errors = Exercise2Solution().errors()
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), constrained_layout=True)
    ax = axes[0]
    ax.semilogy(ks, errors, color="tab:blue", marker="o",
                label="relative error of A_k")
    ax.axvline(3, color="tab:red", ls="--", label="true rank (3)")
    ax.set_xlabel("rank k kept in A_k")
    ax.set_ylabel("relative Frobenius error")
    ax.set_title("DS2: error collapses once k reaches the true rank")
    ax.legend(loc="upper right", fontsize=8)
    ax = axes[1]
    bars = ax.bar([1, 2, 3, 4], ex_errors, color="tab:blue", label="relative error")
    for rect, err in zip(bars, ex_errors):
        ax.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height(),
                f"{err:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xlabel("rank k kept in A_k")
    ax.set_ylabel("relative Frobenius error")
    ax.set_ylim(0.0, max(ex_errors) * 1.25)
    ax.set_title("4x4 exercise matrix: error strictly decreases in k")
    ax.legend(loc="upper right", fontsize=8)
    return save_figure(fig, "MATH005_fig3_reconstruction_error.png")


def figure_orthogonality_heatmaps() -> Path:
    """Fig 4: Gram-matrix heatmaps -- where orthogonality holds and fails."""
    U, _, _ = np.linalg.svd(build_rectangular_demo_matrix(), full_matrices=False)
    _, Q_sym = np.linalg.eigh(np.array([[2.0, 1.0], [1.0, 2.0]]))
    _, V_nonsym = np.linalg.eig(np.array([[1.0, 2.0], [0.0, 3.0]]))
    panels = [
        (U.T @ U, "SVD factor U (5x3):\ncolumns always orthonormal"),
        (Q_sym.T @ Q_sym, "Eigenvectors of a symmetric A:\nalways orthogonal"),
        (V_nonsym.T @ V_nonsym,
         "Eigenvectors of a non-symmetric A:\nNOT orthogonal"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), constrained_layout=True)
    for ax, (gram, title) in zip(axes, panels):
        im = ax.imshow(gram, vmin=0.0, vmax=1.3, cmap="viridis")
        n = gram.shape[0]
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{gram[i, j]:.2f}", ha="center", va="center",
                        color="white" if gram[i, j] < 0.65 else "black", fontsize=9)
        ax.set_xticks(range(n), labels=[str(i + 1) for i in range(n)])
        ax.set_yticks(range(n), labels=[str(i + 1) for i in range(n)])
        ax.set_xlabel("vector index j")
        ax.set_ylabel("vector index i")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.85, label="dot product")
    return save_figure(fig, "MATH005_fig4_orthogonality_heatmaps.png")


def main() -> None:
    """Run all scenarios, the ELI5 walkthrough, the exercises, the figures."""
    # Fixed seeds at the entry point as well as at import (guide rule).
    random.seed(SEED)
    np.random.seed(SEED)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    section("Scenario 1 -- eigendecomposition of a symmetric matrix (happy path)")
    SymmetricEigenScenario().run()
    section("Scenario 2 -- SVD of a rectangular matrix (happy path)")
    SVDScenario().run()
    section("Scenario 3 -- card workflow: covariance, spectrum, PCA, low-rank")
    LowRankScenario().run()
    section("Scenario 4 -- QR decomposition and least squares (happy path)")
    QRScenario().run()
    section("Scenario 5 -- condition numbers and sensitivity")
    ConditioningScenario().run()
    section("Scenario 6 -- edge cases and common pitfalls")
    edge = EdgeCaseScenario()
    edge.case_eigenvalues_are_not_singular_values()
    edge.case_eigenvectors_not_orthogonal()
    edge.case_complex_eigenvalues()
    edge.case_defective_matrix()
    edge.case_invalid_inputs()
    eli5_walkthrough()
    section("Exercise solutions")
    print("  Exercise 1: SVD of a 3x2 matrix, by hand and with NumPy")
    Exercise1Solution().run()
    print("\n  Exercise 2: reconstruction error for k = 1, 2, 3 on a 4x4 matrix")
    Exercise2Solution().run()
    print("\n  Exercise 3: condition number of a near-singular matrix")
    Exercise3Solution().run()
    section("Figures")
    figure_eigenvector_geometry()
    figure_singular_spectrum()
    figure_reconstruction_error()
    figure_orthogonality_heatmaps()

    if FAILED_CHECKS:
        print(f"\n{len(FAILED_CHECKS)} internal check(s) FAILED:")
        for item in FAILED_CHECKS:
            print(f"  - {item}")
    else:
        print("\nAll internal checks passed.")
    print("MATH-005 module finished successfully.")


if __name__ == "__main__":
    main()
