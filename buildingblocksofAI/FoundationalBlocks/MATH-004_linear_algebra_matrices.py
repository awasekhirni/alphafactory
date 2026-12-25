"""MATH-004 - Linear Algebra: Vectors, Matrices, and Matrix Multiplication
=========================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


A self-contained learning module for technical card MATH-004 of a 37-card AI curriculum.
It covers the linear algebra that underpins transformers: vectors, matrices, the dot product,
matrix multiplication (dot products of rows and columns AND linear combinations of columns),
the transpose, the shape rule (m, k) @ (k, n) -> (m, n), and scaled dot-product attention.

1. Concept Summary (ELI5)
-------------------------
A vector is a short row of numbers, like the contents of a small shopping list. A matrix is
a grid made of many such rows. The dot product compares two equal-length rows slot by slot:
multiply the matching numbers, then add everything up, and you get one single "agreement
score". Matrix multiplication repeats that trick across a whole grid: every row of the first
matrix scores every column of the second matrix, and all those scores together form the
product matrix. A transpose simply turns the grid on its side, so rows become columns.
Attention inside a transformer is nothing more than this: each word's query vector takes a
dot product with every word's key vector, the scores are turned into percentages that sum
to one, and each word then receives a blend of value vectors - all with the matrix
operations practiced in this module.

2. Use Cases
------------
UC-1 - Understanding attention score computation (card source: use_cases[0] plus the six workflow steps)
Attention scores are matrix products, which makes linear algebra the direct route to understanding what a
transformer attention head actually computes. The card's workflow gives the exact recipe: define Q and K,
multiply Q by K transpose, scale by 1/sqrt(d_k), apply a causal mask, apply softmax row-wise, then multiply
by V. AttentionScenario executes all six steps on a four-token, eight-dimensional example generated with
seed 42, printing the shape of every intermediate: two (4, 8) matrices Q and K become a (4, 4) score
matrix Q @ K.T, and the final multiply by V returns a matrix with exactly the shape of V. Reading entry
S[i, j] as the dot product of query i with key j makes the whole block transparent: a large score means
token i strongly requests information from token j. The causal mask blocks future positions, softmax turns
each row into percentages summing to 1.0, and the multiply by V reveals the output as a weighted average
of value vectors. Figure 3 renders every intermediate as a heatmap, so the triangular mask and the
sharpened weight rows can be inspected at a glance. A practitioner who has traced this pipeline on a tiny
example can read the original transformer paper or any reference implementation and know exactly which
array is which, instead of treating the score block as an opaque library call.

UC-2 - Debugging shape mismatches in transformer code (card source: use_cases[1] plus the shape check method)
Shape errors are the most frequent crash in transformer code, and the card's shape compatibility check is
the debugging tool: write down both shapes, compare the inner dimensions, compute the output shape. The
rule is strict: A (m, k) @ B (k, n) yields (m, n); when the two inner numbers disagree, no result exists
at all. matmul_output_shape implements the check and raises a ValueError that names both shapes and the
failing dimensions, and matmul_checked runs it before every multiplication in this module.
EdgeCaseScenario stages the classic failures: stacking a (2, 3) array on a (2, 3) array, where the inner
dimensions 3 and 2 disagree; writing elementwise * where @ was intended, which either crashes or silently
returns a wrong array; and transposing in the wrong order, which quietly swaps the roles of queries and
keys. The batch and head pitfall is the sneakiest: k.T on a 3-D (batch, n, d) array reverses all axes
instead of the last two, so the correct call is swapaxes(k, -1, -2). A debugging session then becomes
short: reproduce the crash on a tiny array, write the shapes in a comment, locate the mismatch, and fix
the order or the transpose. Asserting shapes in code, as the card's best practices require, turns these
late-night mysteries into one-line diagnostics.

UC-3 - Verifying projections and output heads (card source: use_cases[2] plus core_content)
Every learned projection in a transformer - the Q, K, and V projections, the output projection after
attention, the feed-forward expansion, and the language-model head - is a matrix multiplication of an
input by a weight matrix, so shape bookkeeping is how you verify them. If X is a stack of n_tokens rows
with d_model features and W is (d_model, d_head), then X @ W must be (n_tokens, d_head): the inner
dimensions must agree, and the output keeps the rows of X and the columns of W. MatrixOpsScenario
exercises exactly this bookkeeping through matmul_checked, which prints and enforces the (m, k) @ (k, n)
-> (m, n) derivation before multiplying. The column view adds the semantics: column j of X @ W is a
weighted mixture of the columns of X, so each output feature is a learned linear combination of input
features - that is the literal meaning of a projection. The same rule verifies output heads: mapping
token states to vocabulary logits requires (n_tokens, d_model) @ (d_model, vocab_size) -> (n_tokens,
vocab_size). Practitioners catch transposed weight matrices - the classic (d_out, d_in) versus (d_in,
d_out) trap - at assertion time instead of after an expensive failed run.

UC-4 - Hand-checking tiny examples before scaling up (card source: best practices and evaluation)
The card's best practices are explicit: verify manually on small examples before scaling. Hand
computation is the only method that needs no tools beyond paper and pencil, and the card's workflow -
compute a small attention score matrix by hand - is built around it. Exercise1Solution walks through a
2x2 case with single-digit entries: Q @ K.T expands into four tiny dot products, 2*1 + 0*2 = 2 and so
on, and each entry is then divided by sqrt(d_k) = sqrt(2). The same numbers are recomputed with NumPy
and compared with np.allclose, so hand arithmetic and library code confirm each other. The habit catches
real bugs: a forgotten 1/sqrt(d_k) scaling, a mask applied after the softmax instead of before it, or a
transposed operand all produce plausible-looking numbers that disagree with the by-hand result. That is
exactly the evaluation the card prescribes - manual computation for tiny matrices plus numerical
comparison against a reference implementation. Every scenario in this module follows the same pattern:
compute small, print intermediates, compare against a second computation path. When the code later runs
on a GPU over thousands of tokens, the tiny verified example remains the anchor: any refactor that
shifts the 2x2 output by one digit is exposed immediately.

UC-5 - Reviewing code for the card's classic pitfalls (card source: common_pitfalls and controls)
Code review catches the three pitfalls the card lists before they reach production. First, elementwise
versus matrix multiplication: in NumPy, A * B multiplies entries pairwise while A @ B performs the matrix
product, and on square matrices both run without error - so the wrong operator is a silent bug, not a
crash. Second, misordered transposes: Q @ K.T and K @ Q.T are different matrices (each is the transpose
of the other), so swapping them quietly reassigns which token asks and which one answers. Third,
forgotten batch and head dimensions: expressions verified on 2-D matrices stop being valid on (batch,
heads, n, d) tensors, and .T on a 3-D array reverses every axis instead of only the last two.
EdgeCaseScenario stages all three failures deliberately, prints the wrong and the right results side by
side, and shows the corrected expressions - swapaxes(-1, -2) and explicit shape comments. The card's
controls map directly onto a reviewer's checklist: shape comments on complex expressions, assertions on
matrix shapes, and small verified examples. The same questions apply to a real pull request: is that *
supposed to be @, is the transpose on the correct operand, and does the expression still hold once a
batch dimension is prepended? Adopting the checklist eliminates whole categories of shape incidents.

UC-6 - Building a NumPy reference implementation before PyTorch (card source: exercise 3 and evaluation)
The card's third exercise says to implement scaled dot-product attention in NumPy before PyTorch, and
that order is deliberate: a twenty-line NumPy version, with no autograd and no framework noise, is the
clearest possible statement of the algorithm. scaled_dot_product_attention in this module is that
reference: it validates shapes and types, computes scores as q @ swapaxes(k, -1, -2), scales by
1/sqrt(d_k), applies the causal mask, softmaxes row-wise, and multiplies by v. Exercise3Solution narrates
each step and then cross-checks its narrated pipeline against the reference with np.allclose - the
numerical comparison against a reference implementation that the card's evaluation section demands. The
same reference accepts 4-D (batch, heads, n, d) inputs, and the exercise verifies that the batched
result matches looping the 2-D path over each batch and head - precisely the check that exposes
forgotten head dimensions. This ordering is standard practice for learning and for serious engineering
alike: write the small reference, pin it down with tiny verified cases, and only then port it to a
framework; if the PyTorch port disagrees with the NumPy reference, the bug is in the port, not in the
mathematics. No torch import is needed - the card positions this module as the step before PyTorch, so
the dependency stays minimal.

UC-7 - Interpreting attention weights as linear combinations (card source: learning objectives 1-2)
Matrix multiplication has two readings, and both illuminate attention. The row-by-column reading says
entry S[i, j] is a dot product - how strongly query i matches key j. The linear-combination reading says
the attention output for token i is a weighted sum of the value vectors, with weights given by row i of
the softmaxed scores; the output matrix is that combination written for all tokens at once.
MatrixOpsScenario demonstrates both views on small integer matrices and verifies they produce identical
arrays, and the AttentionScenario output is read through the same lens: each output row is a mixture of
V's rows, with weights that sum to one. This dual reading is what makes attention heatmaps interpretable:
figure 3 shows the masked score matrix, the softmaxed weights whose rows sum to 1.0, and the resulting
output, so an analyst can trace exactly which tokens contributed to each output vector. It also explains
common observations: a row dominated by one weight means that token copies almost a single value vector,
while near-uniform rows mean diffuse mixing. The card's learning objectives ask precisely for this -
explain matrix multiplication as linear combinations of columns, and interpret attention scores through
matrix operations. Reading transformer internals this way turns attention into arithmetic you can check
by hand.

3. Assumptions
--------------
- Python 3.12.16, Linux, CPU-only (2 cores), no network access at run time.
- Libraries: numpy 2.1.3 and matplotlib 3.9.2 (Agg backend, headless); nothing else is
  imported. torch is deliberately NOT used: the card's exercise 3 asks for scaled dot-product
  attention "in NumPy before PyTorch", so this module is that pre-PyTorch reference step;
  every operation is elementary array math, so a framework adds weight, not capability.
- Data format: float64 NumPy arrays for dataset B; small int64 arrays for the hand-worked
  examples (integer arithmetic is exact, so hand-vs-NumPy checks compare equal).
- Determinism: random.seed(42) and np.random.seed(42) run at import and at the start of
  every entry point (main, scenarios, exercises, the ELI5 walkthrough); dataset B
  additionally uses np.random.default_rng(42). Re-running reproduces every number exactly,
  so the only tolerance in section 8 is exact equality or np.allclose.
- Scope limits: real-valued dense matrices; 2-D arrays everywhere except
  scaled_dot_product_attention, which also accepts extra leading (batch, head) axes; no
  complex numbers, no sparse matrices, no autograd, no GPU.
- Interpretations of ambiguous card fields (stated, never silently guessed): (a) the card
  lists 3 use cases but the guide requires 7, so each card use case became one block and
  four more were derived from the card's methods, workflow, pitfalls and evaluation;
  (b) "attention score matrix" in exercise 1 means (Q @ K.T) / sqrt(d_k), i.e. workflow
  steps 2-3 (the unscaled product is printed too); (c) the causal mask is the
  lower-triangular allow-mask: query i may attend to key j iff j <= i; (d) softmax is
  stabilized by subtracting the row maximum, and masked positions are set to -inf so they
  receive exactly zero weight; (e) the card's "A * B" pitfall is read as NumPy elementwise
  * versus @; (f) "attention output shape equals V shape" is verified with an explicit
  shape-equality assertion in every attention code path.

4. Source Datasets
------------------
Dataset A - "hand-example matrices" (paper-and-pencil cases): origin hard-coded in this
module (the HAND_* constants below, chosen so every product entry is single-digit
arithmetic; synthetic, no external source); license "generated by this module, CC0"; all
int64: HAND_A (3, 4), HAND_B (4, 2), HAND_D (4, 2), HAND_E (2, 1), HAND_Q2 (2, 2), HAND_K2
(2, 2), HAND_Q4 (2, 4), HAND_K4 (2, 4), HAND_EW_A (2, 3), HAND_EW_B (2, 3), HAND_S1 (2, 2),
HAND_S2 (2, 2); generation code location: the HAND-EXAMPLE DATA block in this file (the
ELI5 walkthrough defines its own toy arrays inline).
Dataset B - "seeded attention set" (module-generated tensors): origin synthetic, generated
by this module with np.random.default_rng(42) (seed 42; standard normal values); license
"generated by this module, CC0"; all float64: q, k, v each (4, 8) - 4 tokens x 8 features -
and q_batch, k_batch, v_batch each (2, 2, 4, 8) - 2 batches x 2 heads x 4 tokens x 8
features; generation code location: make_attention_set() in this file. No scikit-learn or
network datasets are used.

5. Working Code
---------------
Shared helpers (the DRY core reused by every scenario and exercise): to_numeric_array (type
validation, TypeError with an informative message), matmul_output_shape (the card's shape
compatibility check; ValueError naming both shapes), matmul_checked (validated 2-D
multiplication), matmul_by_rowcol and matmul_by_columns (the two views of matrix
multiplication), causal_mask, stable_softmax_rows, scaled_dot_product_attention (the card's
six-step workflow as one function; accepts extra leading batch/head dimensions),
make_attention_set (dataset B, seed 42).
Scenario classes (happy path): MatrixOpsScenario - vectors, dot product, transpose, a matrix
as a linear map, the (m, k) @ (k, n) -> (m, n) rule, matrix multiplication as row-column dot
products AND as linear combinations of columns, associativity and distributivity checks;
AttentionScenario - the six workflow steps on dataset B, with shape prints, row-sum checks
and a reference cross-check.
Edge cases (EdgeCaseScenario, one clearly labelled method per pitfall): elementwise * vs
matmul @ (including the square-matrix silent-bug case); transposed operands in the wrong
order; forgotten batch/head dimensions (.T reverses ALL axes on 3-D arrays); shape
incompatibility raising an informative ValueError; wrong input types raising TypeError.

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): it narrates vectors, dot products, transposes, matrix multiplication,
and a tiny two-word attention example in plain language, with every printed number computed
from the toy arrays at run time.

7. Visualization
-----------------
Saved under figures/ (resolved next to this file), all at dpi=120, every axis, title and
colorbar/legend labelled:
- figures/MATH004_fig1_input_matrices.png - dataset B inputs Q, K, V as annotated heatmaps
  (token x feature).
- figures/MATH004_fig2_matmul_views.png - A, B, C = A @ B heatmaps plus a bar chart proving
  the two views of matrix multiplication agree.
- figures/MATH004_fig3_attention_pipeline.png - the attention pipeline: raw scores,
  scaled+causal-masked scores, softmax weights, and the output.

8. Expected Outcomes
--------------------
All results are deterministic (seed 42); re-running prints the same numbers.
Scenario 1 (MatrixOpsScenario, dataset A, exact integers): x . y with x=[1, 2, 3], y=[4, 5,
6] = 32; A (3, 4) transposes to (4, 3) and (A.T).T == A; A @ [1, 0, 2, 1] = [2, 4, 5] with
shape (3,); shape rule A (3, 4) @ B (4, 2) -> (3, 2) with C = [[3, 4], [2, 4], [5, 1]]; the
row-column and column-combination views reproduce C exactly (max abs diff 0.0);
associativity (A @ B) @ E == A @ (B @ E) and distributivity A @ (B + D) == A @ B + A @ D
both True.
Scenario 2 (AttentionScenario, dataset B, seed 42): Q, K, V all (4, 8); Q @ K.T -> (4, 4);
1/sqrt(8) = 0.353553; the causal mask keeps 10 of 16 cells (row 0 = [1.138286, -inf, -inf,
-inf]); softmax rows sum to 1.0 (max deviation 1.11e-16); output shape (4, 8) equals the
shape of V; the narrated pipeline matches scaled_dot_product_attention.
Scenario 3 (EdgeCaseScenario): A (2, 3) * B (2, 3) elementwise = [[7, 16, 27], [40, 55, 72]]
while A @ B raises ValueError; square case S1 * S2 = [[0, 2], [3, 0]] but S1 @ S2 = [[2, 1],
[4, 3]]; Q @ K.T = [[3, 5], [1, 3]] but K @ Q.T = [[3, 1], [5, 3]] (max abs diff 4;
(Q @ K.T).T equals K @ Q.T); k3 (2, 3, 4) has k3.T of shape (4, 3, 2), q3 @ k3.T raises
ValueError, q3 @ swapaxes(k3, -1, -2) -> (2, 3, 3); matmul_checked raises ValueError naming
both shapes; to_numeric_array raises TypeError for string input.
eli5_walkthrough (toy arrays): dot([2, 1], [1, 3]) = 5; [[1, 2], [3, 4]] @ [[2, 0], [1, 1]]
= [[4, 2], [10, 4]]; toy attention weights [[1, 0], [0.5, 0.5]] and output [[10, 0], [5, 10]].
Exercise 1: S = (Q @ K.T)/sqrt(2) = [[1.414214, 0.0], [2.121320, 0.707107]]; hand matches
NumPy. Exercise 2: the transpose-edge numbers above. Exercise 3: the narrated pipeline
equals the reference; batched (2, 2, 4, 8) input -> (2, 2, 4, 8) output; every (batch,
head) slice matches the 2-D path. Figures: three non-blank PNG files under figures/.

9. Exercises
------------
Exercise 1 (from the card): compute a 2x2 attention score matrix by hand and with NumPy.
Hint: expand each entry as one dot product of a Q row with a K row, then divide every entry
by sqrt(d_k); small integer matrices keep the arithmetic single-digit.
Exercise 2 (from the card): verify that Q @ K.T and K @ Q.T differ. Hint: pick Q and K of
shape (2, 4) with distinct rows, compute both products, compare them entry by entry, and
check what (Q @ K.T).T equals; think about what the difference means once softmax reads rows.
Exercise 3 (from the card): implement scaled dot-product attention in NumPy before PyTorch.
Hint: follow the six workflow steps; use swapaxes(-1, -2) rather than .T once you add a
batch or head dimension, keep the softmax numerically stable, and cross-check against a
second implementation on a tiny example.

10. Exercise Solutions
----------------------
Implemented as dataclasses in this same file (per the module guide):
- Exercise1Solution - the 2x2 hand computation plus the NumPy cross-check.
- Exercise2Solution - Q @ K.T vs K @ Q.T comparison and transpose relation.
- Exercise3Solution - the narrated attention pipeline, the reference cross-check, and a 4-D
  (batch, heads, tokens, features) demonstration.
Each has a run() method; main() executes all three.
"""

# .
# Purpose: MATH-004 learning module - the linear algebra behind transformers (vectors,
# matrices, dot products, matrix multiplication, transpose, shape compatibility, scaled
# dot-product attention). CPU-only, deterministic, no network.

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set BEFORE importing pyplot
import matplotlib.pyplot as plt  # noqa: E402  (import order is forced by Agg)

# Fixed seeds at import (guide: seeds at import AND in every entry point).
SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)

# HAND-EXAMPLE DATA (DATASET A) - small integer arrays, see docstring section 4.
HAND_A = np.array([[1, 2, 0, 1], [0, 1, 2, 0], [2, 0, 1, 1]])  # (3, 4)
HAND_B = np.array([[1, 0], [0, 2], [1, 1], [2, 0]])  # (4, 2)
HAND_D = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])  # (4, 2), distributivity
HAND_E = np.array([[1], [2]])  # (2, 1), associativity
HAND_Q2 = np.array([[2, 0], [1, 1]])  # exercise 1 (2, 2), d_k = 2
HAND_K2 = np.array([[1, 2], [0, 1]])  # exercise 1 (2, 2)
HAND_Q4 = np.array([[1, 0, 2, 1], [0, 1, 1, 0]])  # exercise 2 (2, 4)
HAND_K4 = np.array([[2, 1, 0, 1], [1, 1, 2, 0]])  # exercise 2 (2, 4)
HAND_EW_A = np.array([[1, 2, 3], [4, 5, 6]])  # elementwise pitfall (2, 3)
HAND_EW_B = np.array([[7, 8, 9], [10, 11, 12]])  # elementwise pitfall (2, 3)
HAND_S1 = np.array([[1, 2], [3, 4]])  # square pair (2, 2)
HAND_S2 = np.array([[0, 1], [1, 0]])  # square pair (2, 2)


# ------------------------- shared helpers (DRY core) ------------------------


def section(title: str) -> None:
    """Print a clear section header so long module output stays readable."""
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def step(message: str) -> None:
    """Print one narrated sub-step inside a scenario."""
    print(f"\n  - {message}")


def reseed() -> None:
    """Reset both RNGs to seed 42 (guide: seeds in every entry point)."""
    random.seed(SEED)
    np.random.seed(SEED)


def to_numeric_array(obj: object, name: str) -> np.ndarray:
    """Convert obj to a numeric NumPy array or raise TypeError.

    WHY: Python happily builds arrays of strings; a linear-algebra helper must
    fail fast with a clear message instead of crashing later in a ufunc.
    """
    if isinstance(obj, np.ndarray):
        arr = obj
    elif isinstance(obj, (list, tuple)):
        arr = np.asarray(obj)
    else:
        raise TypeError(f"{name} must be a NumPy array, list, or tuple of numbers, got {type(obj).__name__}")
    if arr.dtype.kind not in "fiu":  # f=float, i=int, u=unsigned int
        raise TypeError(f"{name} must hold real numbers (floats or ints), got dtype {arr.dtype}")
    return arr


def matmul_output_shape(
    shape_a: tuple[int, ...], shape_b: tuple[int, ...], name_a: str = "A", name_b: str = "B"
) -> tuple[int, int]:
    """The card's shape compatibility check for 2-D multiplication: write down both
    shapes, compare the inner dimensions, compute the output shape. Raises
    ValueError naming both shapes when the inner dimensions disagree."""
    if len(shape_a) != 2 or len(shape_b) != 2:
        raise ValueError(
            f"{name_a} and {name_b} must be 2-D here: got {name_a}.shape={shape_a}, "
            f"{name_b}.shape={shape_b}. For arrays with batch or head dimensions use "
            "scaled_dot_product_attention, which transposes only the last two axes "
            "via swapaxes(-1, -2)."
        )
    m, inner_a = shape_a
    inner_b, n = shape_b
    if inner_a != inner_b:
        raise ValueError(
            f"inner dimensions do not match: {name_a} {shape_a} @ {name_b} {shape_b} needs "
            f"{name_a}.shape[1] == {name_b}.shape[0] ({inner_a} != {inner_b}). "
            "Rule: (m, k) @ (k, n) -> (m, n)."
        )
    return m, n


def matmul_checked(a: object, b: object, name_a: str = "A", name_b: str = "B") -> np.ndarray:
    """Validated 2-D matrix multiplication: types, then shapes, then @.

    WHY validation first: NumPy's own error is terse; this helper names both
    shapes and the rule, which is what a beginner needs to fix the line.
    """
    arr_a = to_numeric_array(a, name_a)
    arr_b = to_numeric_array(b, name_b)
    matmul_output_shape(arr_a.shape, arr_b.shape, name_a, name_b)
    return arr_a @ arr_b  # shapes validated above, so @ cannot fail


def matmul_by_rowcol(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """View 1 of A @ B: every entry C[i, j] = dot(A[i, :], B[:, j])."""
    return np.array(
        [[float(np.dot(a[i, :], b[:, j])) for j in range(b.shape[1])] for i in range(a.shape[0])]
    )


def matmul_by_columns(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """View 2 of A @ B: column j of C = sum_k b[k, j] * a[:, k], a linear
    combination of the columns of A."""
    out = np.zeros((a.shape[0], b.shape[1]), dtype=float)
    for j in range(b.shape[1]):
        for kk in range(a.shape[1]):
            out[:, j] += b[kk, j] * a[:, kk]
    return out


def causal_mask(n_rows: int, n_cols: int) -> np.ndarray:
    """Boolean allow-mask: True where query i may attend to key j (j <= i); the
    upper triangle (future positions) is blocked - the card's causal mask."""
    if n_rows < 1 or n_cols < 1:
        raise ValueError(f"mask needs positive sizes, got n_rows={n_rows}, n_cols={n_cols}")
    return np.arange(n_cols)[None, :] <= np.arange(n_rows)[:, None]


def stable_softmax_rows(x: np.ndarray) -> np.ndarray:
    """Row-wise softmax along the last axis, numerically stable.

    WHY subtract the row maximum: exp overflows for large scores; after the
    shift the largest exponent is exp(0) = 1. Entries set to -inf (masked
    positions) become exp(-inf) = 0, i.e. exactly zero weight. A row that is
    entirely -inf would produce NaN; the causal mask never creates one because
    row i always keeps key 0.
    """
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


@dataclass(frozen=True)
class AttentionSet:
    """Dataset B: seeded attention tensors (docstring section 4). q, k, v are
    (4, 8) - 4 tokens x 8 features; the *_batch variants are (2, 2, 4, 8) -
    (batch, head, token, feature) - for the batch/head demos."""

    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    q_batch: np.ndarray
    k_batch: np.ndarray
    v_batch: np.ndarray

    @property
    def d_k(self) -> int:
        """Feature dimension d_k shared by Q and K (card notation)."""
        return int(self.q.shape[1])


def make_attention_set(seed: int = SEED) -> AttentionSet:
    """Generate dataset B: standard-normal attention tensors, seed 42."""
    rng = np.random.default_rng(seed)
    return AttentionSet(
        q=rng.standard_normal((4, 8)), k=rng.standard_normal((4, 8)), v=rng.standard_normal((4, 8)),
        q_batch=rng.standard_normal((2, 2, 4, 8)), k_batch=rng.standard_normal((2, 2, 4, 8)),
        v_batch=rng.standard_normal((2, 2, 4, 8)),
    )


def scaled_dot_product_attention(
    q: object, k: object, v: object, causal: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """The card's six-step attention workflow as one reference function.

    Steps: scores = q @ swapaxes(k, -1, -2); scale by 1/sqrt(d_k); apply the
    causal mask; softmax row-wise; multiply by v. Accepts 2-D (n, d) inputs and
    any inputs with extra leading (batch, head) dimensions, e.g. 4-D (batch,
    heads, n, d) - swapaxes(-1, -2) transposes only the matrix axes, unlike .T
    which would reverse every axis. Returns (output, weights): output has shape
    (..., n_q, d_v) - for self-attention exactly the shape of v - and weights
    the softmaxed attention matrix of shape (..., n_q, n_k), rows summing to 1.
    """
    q = to_numeric_array(q, "q")
    k = to_numeric_array(k, "k")
    v = to_numeric_array(v, "v")
    for name, arr in (("q", q), ("k", k), ("v", v)):
        if arr.ndim < 2:
            raise ValueError(f"{name} must have at least 2 dimensions (rows, features), got ndim={arr.ndim}")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError(
            f"inner dimensions do not match: q has feature dim {q.shape[-1]} but k has "
            f"{k.shape[-1]}; rule: (m, k) @ (k, n)"
        )
    if k.shape[-2] != v.shape[-2]:
        raise ValueError(
            f"k and v must describe the same tokens: k has {k.shape[-2]} keys but v has "
            f"{v.shape[-2]} value rows"
        )
    n_q, n_k = q.shape[-2], k.shape[-2]
    if causal and n_q != n_k:
        raise ValueError(f"causal=True assumes self-attention (n_queries == n_keys); got {n_q} != {n_k}")
    d_k = q.shape[-1]
    # Steps 2-3: score matrix, scaled by 1/sqrt(d_k).
    scores = q @ np.swapaxes(k, -1, -2) / math.sqrt(d_k)
    if causal:
        keep = causal_mask(n_q, n_k)
        scores = np.where(keep, scores, -np.inf)
    # Steps 5-6: row-wise softmax, then multiply by V.
    weights = stable_softmax_rows(scores)
    return weights @ v, weights


# ------------------------------ scenarios ------------------------------------


@dataclass
class Scenario:
    """Base class for all runnable scenarios (shared describe() helper)."""

    name: str

    @staticmethod
    def describe(label: str, arr: np.ndarray) -> None:
        """Print name, shape and dtype of an array (shape-bookkeeping habit)."""
        print(f"  {label}: shape={arr.shape}, dtype={arr.dtype}")

    def run(self) -> None:
        """Run the scenario; every subclass implements this."""
        raise NotImplementedError("each scenario must implement run()")


@dataclass
class MatrixOpsScenario(Scenario):
    """Happy path: vectors, dot product, transpose, the shape rule, and the two
    readings of matrix multiplication, plus the card's theory checks."""

    a: np.ndarray = field(default_factory=lambda: HAND_A.copy())
    b: np.ndarray = field(default_factory=lambda: HAND_B.copy())
    d_extra: np.ndarray = field(default_factory=lambda: HAND_D.copy())
    e_extra: np.ndarray = field(default_factory=lambda: HAND_E.copy())

    def run(self) -> None:
        """Execute the happy-path matrix-operations walkthrough."""
        reseed()
        step("a vector is a 1-D array; the dot product multiplies matching slots and adds them")
        x, y = np.array([1, 2, 3]), np.array([4, 5, 6])
        dot_manual = int(np.sum(x * y))
        print(f"  x = {x.tolist()}, y = {y.tolist()}")
        print(f"  x . y = {x[0]}*{y[0]} + {x[1]}*{y[1]} + {x[2]}*{y[2]} = {dot_manual}")
        print(f"  np.dot(x, y) = {np.dot(x, y)} (same number: {np.dot(x, y) == dot_manual})")
        step("the transpose swaps rows and columns (shape (m, n) -> (n, m))")
        self.describe("A", self.a)
        self.describe("A.T", self.a.T)
        print(f"  (A.T).T equals A: {np.array_equal(self.a.T.T, self.a)}")
        step("a matrix acts as a linear map: it turns length-4 vectors into length-3 vectors")
        x4 = np.array([1, 0, 2, 1])
        mapped = self.a @ x4
        print(f"  A @ {x4.tolist()} = {mapped.tolist()}  (shape {mapped.shape})")
        step("shape compatibility check: (m, k) @ (k, n) -> (m, n)")
        out_shape = matmul_output_shape(self.a.shape, self.b.shape, "A", "B")
        print(f"  A {self.a.shape} @ B {self.b.shape} -> {out_shape}")
        product = matmul_checked(self.a, self.b, "A", "B")
        # Card best practice: use assertions on matrix shapes.
        assert product.shape == out_shape, "product shape must match the rule"
        self.describe("C = A @ B", product)
        print(f"  C =\n{product}")
        step("view 1: C[i, j] = dot(A[i, :], B[:, j]) - rows dot columns")
        view1 = matmul_by_rowcol(self.a, self.b)
        row0 = ", ".join(str(int(v)) for v in self.a[0, :])
        col1 = ", ".join(str(int(v)) for v in self.b[:, 1])
        print(f"  worked example: C[0, 1] = A[0, :] . B[:, 1] = [{row0}] . [{col1}] = {view1[0, 1]:.0f}")
        step("view 2: column j of C is a linear combination of A's columns")
        view2 = matmul_by_columns(self.a, self.b)
        terms = " + ".join(f"{int(self.b[kk, 0])}*A[:, {kk}]" for kk in range(self.a.shape[1]))
        print(f"  worked example: C[:, 0] = {terms} = {view2[:, 0].tolist()}")
        print(f"  max abs diff view1 vs NumPy: {np.max(np.abs(view1 - product)):.1e}")
        print(f"  max abs diff view2 vs NumPy: {np.max(np.abs(view2 - product)):.1e}")
        print(f"  max abs diff view1 vs view2: {np.max(np.abs(view1 - view2)):.1e}")
        step("theory checks: associativity and distributivity (card principles)")
        print(f"  associativity (A @ B) @ E == A @ (B @ E): "
              f"{np.array_equal((self.a @ self.b) @ self.e_extra, self.a @ (self.b @ self.e_extra))}")
        print(f"  distributivity A @ (B + D) == A @ B + A @ D: "
              f"{np.array_equal(self.a @ (self.b + self.d_extra), self.a @ self.b + self.a @ self.d_extra)}")


@dataclass
class AttentionScenario(Scenario):
    """Happy path: the card's six-step attention workflow on dataset B."""

    def run(self) -> None:
        """Execute the six workflow steps with shape prints and cross-check."""
        reseed()
        data = make_attention_set()
        q, k, v = data.q, data.k, data.v
        step("step 1: define Q and K (and V) as small matrices (seed 42)")
        for label, arr in (("Q", q), ("K", k), ("V", v)):
            self.describe(label, arr)
        d_k = q.shape[1]
        step("step 2: multiply Q by K transpose -> the score matrix")
        raw = matmul_checked(q, k.T, "Q", "K.T")
        self.describe("S_raw = Q @ K.T", raw)
        print(f"  entry S[i, j] = dot(Q[i, :], K[j, :]); e.g. S[0, 0] = {raw[0, 0]:.4f}")
        step("step 3: scale by 1/sqrt(d_k)")
        print(f"  d_k = {d_k}, 1/sqrt(d_k) = {1 / math.sqrt(d_k):.6f}")
        scaled = raw / math.sqrt(d_k)
        step("step 4: apply the causal mask (query i may only see j <= i)")
        keep = causal_mask(q.shape[0], k.shape[0])
        masked = np.where(keep, scaled, -np.inf)
        print(f"  kept cells: {int(keep.sum())} of {keep.size}; row 0 = {masked[0].tolist()}")
        step("step 5: apply softmax row-wise (each row sums to 1)")
        weights = stable_softmax_rows(masked)
        row_sums = weights.sum(axis=1)
        print(f"  row sums: {np.round(row_sums, 12).tolist()} (max deviation from 1: {np.abs(row_sums - 1).max():.2e})")
        step("step 6: multiply by V to obtain the attention output")
        output = weights @ v
        self.describe("output", output)
        assert output.shape == v.shape, "attention output shape equals V shape"
        print(f"  output shape equals V shape: {output.shape == v.shape}")
        print(f"  each query attends most to key position: {weights.argmax(axis=1).tolist()}")
        step("cross-check against the reference implementation (card evaluation practice)")
        ref_out, ref_w = scaled_dot_product_attention(q, k, v, causal=True)
        print(f"  matches reference output: {np.allclose(output, ref_out)}; weights: {np.allclose(weights, ref_w)}")


@dataclass
class EdgeCaseScenario(Scenario):
    """Edge cases: the card's pitfalls, staged deliberately. One clearly
    labelled method per failure mode; each shows the failing expression, the
    informative error, and the corrected call."""

    def run(self) -> None:
        """Run every edge case in turn."""
        reseed()
        self.edge_elementwise_vs_matmul()
        self.edge_transpose_order()
        self.edge_batch_head_dimensions()
        self.edge_shape_incompatibility()
        self.edge_wrong_types()

    def edge_elementwise_vs_matmul(self) -> None:
        """Pitfall 1: A * B (elementwise) is NOT A @ B (matrix product)."""
        print("\n  Edge 1 - A * B (elementwise) vs A @ B (matmul):")
        a, b = HAND_EW_A, HAND_EW_B  # both (2, 3)
        print(f"  A (2, 3) * B (2, 3) elementwise works and gives:\n{a * b}")
        try:
            a @ b  # noqa: B018  (deliberate failing call)
        except ValueError as err:
            print(f"  A @ B raises ValueError: {str(err).splitlines()[0]}")
        s1, s2 = HAND_S1, HAND_S2  # square: both operators run, differ
        print(f"  square case: S1 * S2 =\n{s1 * s2}")
        print(f"  but S1 @ S2 =\n{s1 @ s2}")
        print(f"  equal: {np.array_equal(s1 * s2, s1 @ s2)} (silently wrong answer - the worst kind)")

    def edge_transpose_order(self) -> None:
        """Pitfall 2: Q @ K.T and K @ Q.T are different matrices."""
        print("\n  Edge 2 - transposed operands in the wrong order:")
        left = HAND_Q4 @ HAND_K4.T
        right = HAND_K4 @ HAND_Q4.T
        print(f"  Q (2, 4) @ K.T =\n{left}")
        print(f"  K (2, 4) @ Q.T =\n{right}")
        print(f"  identical: {np.array_equal(left, right)}; max abs difference: {np.max(np.abs(left - right)):.0f}")
        print(f"  but (Q @ K.T).T equals K @ Q.T: {np.allclose(left.T, right)} (they are transposes of each other)")

    def edge_batch_head_dimensions(self) -> None:
        """Pitfall 3: .T on a 3-D (batch, n, d) array reverses ALL axes."""
        print("\n  Edge 3 - forgetting batch/head dimensions:")
        q3 = np.arange(24).reshape(2, 3, 4)
        k3 = np.arange(24).reshape(2, 3, 4) + 10
        print(f"  q3 shape {q3.shape}; k3.T shape {k3.T.shape} (ALL axes reversed - NOT the swap we want)")
        try:
            q3 @ k3.T  # noqa: B018  (deliberate failing call)
        except ValueError as err:
            print(f"  q3 @ k3.T raises ValueError: {str(err).splitlines()[0]}")
        fixed = q3 @ np.swapaxes(k3, -1, -2)
        print(f"  q3 @ swapaxes(k3, -1, -2) shape {fixed.shape} (per batch: (3, 4) @ (4, 3) -> (3, 3))")
        per_batch = all(np.allclose(fixed[b], q3[b] @ k3[b].T) for b in range(2))
        print(f"  matches looping over the batch axis: {per_batch}")

    def edge_shape_incompatibility(self) -> None:
        """Shape rule enforced with an informative ValueError."""
        print("\n  Edge 4 - shape incompatibility with a clear error message:")
        try:
            matmul_checked(HAND_EW_A, HAND_EW_B, "A", "B")
        except ValueError as err:
            print(f"  matmul_checked(A, B) raises ValueError: {err}")

    def edge_wrong_types(self) -> None:
        """Type validation: strings are not matrices."""
        print("\n  Edge 5 - wrong input types:")
        try:
            to_numeric_array([["a", "b"], ["c", "d"]], "M")
        except TypeError as err:
            print(f"  to_numeric_array with strings raises TypeError: {err}")
        try:
            to_numeric_array("not a matrix", "M")
        except TypeError as err:
            print(f"  to_numeric_array with a plain string raises TypeError: {err}")


# --------------------------- exercise solutions -----------------------------


@dataclass
class Exercise1Solution:
    """Exercise 1: a 2x2 attention score matrix by hand and with NumPy.
    "Attention score matrix" follows workflow steps 2-3: S = (Q @ K.T) / sqrt(d_k).
    The operands are tiny integers so every entry is single-digit arithmetic,
    checkable with paper and pencil."""

    q: np.ndarray = field(default_factory=lambda: HAND_Q2.copy())
    k: np.ndarray = field(default_factory=lambda: HAND_K2.copy())

    def run(self) -> None:
        """Expand each entry by hand, then cross-check with NumPy."""
        reseed()
        q, k = self.q, self.k
        d_k = q.shape[1]
        print(f"  Q =\n{q}\n  K =\n{k}   (both {q.shape}, so d_k = {d_k})")
        hand = np.zeros((2, 2), dtype=float)
        print("  by hand - every entry is one dot product of a Q row with a K row:")
        for i in range(2):
            for j in range(2):
                terms = f"{q[i, 0]}*{k[j, 0]} + {q[i, 1]}*{k[j, 1]}"
                hand[i, j] = q[i, 0] * k[j, 0] + q[i, 1] * k[j, 1]
                print(f"    S[{i}, {j}] = Q[{i}] . K[{j}] = {terms} = {hand[i, j]:.0f}")
        scale = 1 / math.sqrt(d_k)
        hand_scaled = hand * scale
        print(f"  scale by 1/sqrt({d_k}) = {scale:.6f}:")
        for i in range(2):
            print(f"    row {i}: {[round(float(v), 6) for v in hand_scaled[i]]}")
        numpy_scaled = (q @ k.T) / math.sqrt(d_k)
        print(f"  NumPy (Q @ K.T) / sqrt(d_k) =\n{np.round(numpy_scaled, 6)}")
        print(f"  hand matches NumPy: {np.allclose(hand_scaled, numpy_scaled)} "
              f"(max abs diff {np.max(np.abs(hand_scaled - numpy_scaled)):.1e})")


@dataclass
class Exercise2Solution:
    """Exercise 2: verify that Q @ K.T and K @ Q.T differ."""

    q: np.ndarray = field(default_factory=lambda: HAND_Q4.copy())
    k: np.ndarray = field(default_factory=lambda: HAND_K4.copy())

    def run(self) -> None:
        """Compute both products, compare them, and show the transpose tie."""
        reseed()
        q, k = self.q, self.k
        print(f"  Q {q.shape} =\n{q}\n  K {k.shape} =\n{k}")
        left = q @ k.T
        right = k @ q.T
        print(f"  Q @ K.T =\n{left}\n  K @ Q.T =\n{right}")
        print(f"  identical: {np.array_equal(left, right)}; max abs difference: {np.max(np.abs(left - right)):.0f}")
        print(f"  (Q @ K.T).T equals K @ Q.T: {np.allclose(left.T, right)}")
        print("  swapping the order transposes the score matrix, so softmax rows would mix")
        print("  different keys into each query - a silent bug in attention code.")


@dataclass
class Exercise3Solution:
    """Exercise 3: scaled dot-product attention in NumPy before PyTorch.
    The narrated steps use the same shared helpers as the reference function
    scaled_dot_product_attention, then cross-check against it (the card's
    evaluation asks for a numerical comparison against a reference)."""

    def run(self) -> None:
        """Narrate the pipeline, cross-check the reference, then go 4-D."""
        reseed()
        data = make_attention_set()
        q, k, v = data.q, data.k, data.v
        d_k = q.shape[1]
        print(f"  Q {q.shape}, K {k.shape}, V {v.shape}; d_k = {d_k}")
        raw = q @ k.T
        print(f"  1) Q @ K.T -> {raw.shape}")
        scaled = raw / math.sqrt(d_k)
        print(f"  2) scaled by 1/sqrt({d_k}) = {1 / math.sqrt(d_k):.6f}")
        masked = np.where(causal_mask(q.shape[0], k.shape[0]), scaled, -np.inf)
        print("  3) causal mask applied (-inf blocks future positions)")
        weights = stable_softmax_rows(masked)
        print(f"  4) row-wise softmax; row sums {np.round(weights.sum(axis=1), 12).tolist()}")
        output = weights @ v
        print(f"  5) weights @ V -> {output.shape} (output shape equals V shape: {output.shape == v.shape})")
        ref_out, _ = scaled_dot_product_attention(q, k, v, causal=True)
        print(f"  matches reference implementation: {np.allclose(output, ref_out)}")
        print(f"  attention output (rounded):\n{np.round(output, 3)}")
        qb, kb, vb = data.q_batch, data.k_batch, data.v_batch
        out_b, _ = scaled_dot_product_attention(qb, kb, vb, causal=True)
        print(f"  batched input (batch, heads, tokens, features) {qb.shape} -> output {out_b.shape}")
        per_slice = all(
            np.allclose(out_b[b, h], scaled_dot_product_attention(qb[b, h], kb[b, h], vb[b, h], causal=True)[0])
            for b in range(qb.shape[0])
            for h in range(qb.shape[1])
        )
        print(f"  batched result equals looping the 2-D path over every (batch, head): {per_slice}")


# ----------------------------- ELI5 walkthrough -----------------------------


def eli5_walkthrough() -> None:
    """Narrate the module's core ideas with toy numbers, for a 5-year-old.
    Every printed number is computed here from the toy arrays below."""
    reseed()
    print("Hi! Today we play with rows of numbers. A row of numbers is called a vector.")
    a, b = np.array([2, 1]), np.array([1, 3])
    print(f"Here is vector a = {a.tolist()}. Here is vector b = {b.tolist()}.")
    print("A dot product is an agreement score: multiply matching slots, then add.")
    dot = int(a[0] * b[0] + a[1] * b[1])
    print(f"{a[0]}*{b[0]} + {a[1]}*{b[1]} = {dot}. A bigger score means the two rows agree more.")
    print("A matrix is a page full of such rows, like a grid on graph paper.")
    m1, m2 = np.array([[1, 2], [3, 4]]), np.array([[2, 0], [1, 1]])
    print(f"Page 1 is\n{m1}\nand page 2 is\n{m2}")
    print("The transpose turns the page on its side: rows become columns.")
    print(f"Page 2 turned on its side is\n{m2.T}")
    print("Matrix multiplication: every row of page 1 scores every column of page 2.")
    print(f"Top-left: [1, 2] . [2, 1] = 1*2 + 2*1 = {1 * 2 + 2 * 1}; top-right: [1, 2] . [0, 1] = {1 * 0 + 2 * 1}.")
    print(f"The whole product page is\n{m1 @ m2}")
    print("Now attention! Two words in a sentence. Each word asks a question (a query),")
    print("each word wears a name tag (a key), and each word holds a toy (a value).")
    # Both name tags are identical, so word 2's two raw scores are equal and the
    # softmax splits its attention exactly in half - easy numbers to check.
    q = np.array([[1.0, 0.0], [1.0, 1.0]])
    k = np.array([[1.0, 1.0], [1.0, 1.0]])
    v = np.array([[10.0, 0.0], [0.0, 20.0]])
    scores = q @ k.T / math.sqrt(2)
    print(f"Scores say how much each question matches each name tag:\n{np.round(scores, 4)}")
    print("But word 1 must not peek at word 2 (that word comes later!): we block it.")
    masked = np.where(causal_mask(2, 2), scores, -np.inf)
    print(f"The blocked spot is minus infinity:\n{masked}")
    weights = stable_softmax_rows(masked)
    print(f"Softmax turns each row into percentages that add up to 1:\n{weights}")
    print("Word 1 takes 100 percent of word 1; word 2 takes half of each word.")
    out = weights @ v
    print(f"Each word now takes a mix of toys:\n{out}")
    print("Word 1 keeps its own toy [10, 0]. Word 2 mixes half of [10, 0] and half of [0, 20].")
    print("That is attention: score, block the future, turn into percentages, mix. Done!")


# ------------------------------ visualization -------------------------------

_CMAP = plt.cm.viridis.copy()
_CMAP.set_bad(color="0.83")  # grey for masked cells


def _draw_matrix(
    ax: plt.Axes, data: np.ndarray, title: str, xlabel: str, ylabel: str,
    mask: np.ndarray | None = None, fmt: str = "{:.2f}",
) -> plt.cm.ScalarMappable:
    """Draw one annotated heatmap panel; shared by every figure. mask marks
    cells to hide (True = blocked); they render grey with an "x" so the causal
    triangle stays visible."""
    drawn = np.ma.array(data, mask=mask) if mask is not None else np.ma.masked_invalid(data)
    im = ax.imshow(drawn, cmap=_CMAP, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(data.shape[1]))
    ax.set_yticks(range(data.shape[0]))
    vmin, vmax = im.get_clim()
    for (i, j), val in np.ndenumerate(data):
        blocked = mask is not None and bool(mask[i, j])
        text = "x" if blocked else fmt.format(val)
        # Viridis runs dark purple -> yellow: dark cells get white text.
        color = "black" if blocked or val > vmin + 0.55 * (vmax - vmin) else "white"
        ax.text(j, i, text, ha="center", va="center", fontsize=8, color=color)
    return im


def plot_input_matrices(path: Path) -> None:
    """Figure 1: the seeded input matrices Q, K, V (dataset B)."""
    data = make_attention_set()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    panels = (("Q: queries", data.q), ("K: keys", data.k), ("V: values", data.v))
    for ax, (label, arr) in zip(axes, panels):
        im = _draw_matrix(ax, arr, f"{label}: token x feature", "feature dimension (column index)",
                          "token position (row index)", fmt="{:.1f}")
        fig.colorbar(im, ax=ax, shrink=0.85, label="matrix value")
    fig.suptitle("Dataset B: attention input matrices Q, K, V (seed 42, shapes (4, 8))")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")


def plot_matmul_views(path: Path) -> None:
    """Figure 2: A @ B as row-column dot products vs column combinations."""
    a, b = HAND_A, HAND_B
    product = matmul_checked(a, b)
    view1 = matmul_by_rowcol(a, b)      # view 1: entry (i, j) = dot(a[i, :], b[:, j])
    view2 = matmul_by_columns(a, b)     # view 2: column j = sum_k b[k, j] * a[:, k]
    max_diff = float(np.max(np.abs(view1 - view2)))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    im = _draw_matrix(axes[0, 0], a, "A (3 x 4)", "column index", "row index", fmt="{:.0f}")
    fig.colorbar(im, ax=axes[0, 0], shrink=0.85, label="matrix value")
    im = _draw_matrix(axes[0, 1], b, "B (4 x 2)", "column index", "row index", fmt="{:.0f}")
    fig.colorbar(im, ax=axes[0, 1], shrink=0.85, label="matrix value")
    im = _draw_matrix(axes[1, 0], product, "C = A @ B (3 x 2)", "column index", "row index", fmt="{:.0f}")
    fig.colorbar(im, ax=axes[1, 0], shrink=0.85, label="matrix value")
    ax = axes[1, 1]
    rows = np.arange(product.shape[0])
    width = 0.35
    ax.bar(rows - width / 2, view1[:, 0], width, label="view 1: dot(A[i, :], B[:, 0])", color="tab:blue")
    ax.bar(rows + width / 2, view2[:, 0], width, label="view 2: sum_k A[:, k] * B[k, 0]", color="tab:orange")
    ax.set_xticks(rows)
    ax.set_xlabel("row index i of column 0 of C")
    ax.set_ylabel("entry value")
    ax.set_title(f"Two views of C[:, 0] agree (max abs diff {max_diff:.1e})")
    ax.legend()
    fig.suptitle("Matrix multiplication: row-column dot products vs linear combinations of columns")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")


def plot_attention_pipeline(path: Path) -> None:
    """Figure 3: the attention pipeline steps as heatmaps (card workflow)."""
    data = make_attention_set()
    q, k, v = data.q, data.k, data.v
    d_k = q.shape[1]
    raw = q @ k.T                                   # workflow step 2
    scaled = raw / math.sqrt(d_k)                   # step 3
    keep = causal_mask(q.shape[0], k.shape[0])      # step 4
    masked = np.where(keep, scaled, -np.inf)
    weights = stable_softmax_rows(masked)           # step 5
    output = weights @ v                            # step 6
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), constrained_layout=True)
    im = _draw_matrix(axes[0, 0], raw, "step 2: raw scores Q @ K.T (4 x 4)", "key position j",
                      "query position i", fmt="{:.1f}")
    fig.colorbar(im, ax=axes[0, 0], shrink=0.85, label="score")
    im = _draw_matrix(axes[0, 1], scaled, "steps 3-4: scaled by 1/sqrt(8), causal mask (x = blocked)",
                      "key position j", "query position i", mask=~keep, fmt="{:.1f}")
    fig.colorbar(im, ax=axes[0, 1], shrink=0.85, label="scaled score")
    im = _draw_matrix(axes[1, 0], weights, "step 5: attention weights (rows sum to 1)",
                      "key position j", "query position i", mask=~keep, fmt="{:.2f}")
    fig.colorbar(im, ax=axes[1, 0], shrink=0.85, label="weight")
    im = _draw_matrix(axes[1, 1], output, "step 6: attention output weights @ V (4 x 8)",
                      "value feature (column index)", "query position i", fmt="{:.1f}")
    fig.colorbar(im, ax=axes[1, 1], shrink=0.85, label="output value")
    fig.suptitle("Scaled dot-product attention pipeline (seed 42, d_k = 8, causal)")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")


def save_all_figures() -> None:
    """Generate and save every figure listed in docstring section 7."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_input_matrices(FIGURES_DIR / "MATH004_fig1_input_matrices.png")
    plot_matmul_views(FIGURES_DIR / "MATH004_fig2_matmul_views.png")
    plot_attention_pipeline(FIGURES_DIR / "MATH004_fig3_attention_pipeline.png")


# --------------------------------- driver -----------------------------------


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercises and figures."""
    reseed()
    section("MATH-004: Linear Algebra - Vectors, Matrices, and Matrix Multiplication")
    print("Self-contained learning module for card MATH-004 (foundational, prerequisites).")
    print("Seed 42 everywhere; every printed number is deterministic.")
    section("Scenario 1 (happy path): vectors, dot product, transpose, matmul, shapes")
    MatrixOpsScenario(name="matrix-ops").run()
    section("Scenario 2 (happy path): scaled dot-product attention (card workflow)")
    AttentionScenario(name="attention").run()
    section("Scenario 3 (edge cases): the card's classic pitfalls")
    EdgeCaseScenario(name="edge-cases").run()
    section("ELI5 walkthrough (for a 5-year-old)")
    eli5_walkthrough()
    section("Exercise 1 solution: 2x2 attention scores by hand and with NumPy")
    Exercise1Solution().run()
    section("Exercise 2 solution: Q @ K.T vs K @ Q.T")
    Exercise2Solution().run()
    section("Exercise 3 solution: scaled dot-product attention in NumPy")
    Exercise3Solution().run()
    section("Figures")
    save_all_figures()
    section("Summary")
    print("All scenarios, exercises and figures completed successfully.")


if __name__ == "__main__":
    main()
