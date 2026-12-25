"""MATH-002 - NumPy Arrays, Broadcasting, and Vectorized Operations
====================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


Runnable textbook chapter for curriculum card MATH-002 (foundational,
prerequisites) of a 37-card AI curriculum: a narrated tour of array creation,
broadcasting, axis-aware reductions, views versus copies, dtype choice, and
vectorization; live demonstrations of the card's four pitfalls, each caught by
assertions; the card's three exercises implemented as runnable classes; and
three figures. Run standalone:

    python3 MATH-002_numpy_broadcasting_vectorization.py

Every number printed or plotted comes from real computation on seeded
synthetic data.

1. Concept Summary (ELI5)
-------------------------
Think of a NumPy array as an egg carton: it has a shape (say two rows of six
eggs), and every egg in one carton holds the same kind of thing - that common
type is the dtype. An elementwise operation is a machine that taps every egg in
two cartons at once, matching egg to egg, so you never handle them one by one.
Broadcasting is the friendly trick when one carton is smaller: if it has only
one row, the machine copies that row across every row of the bigger carton
until the shapes line up. A reduction is counting along one direction of the
carton, like how many eggs sit in each row. A view is giving the same carton a
second name - eat the egg called "breakfast" and the egg called "snack" is gone
too, because they are the same egg - while a copy pours the eggs into a fresh
carton so the two can change independently.

2. Use Cases
------------
Use case 1 - Preprocessing tokenized corpora.
Before a neural network sees text, the text has been turned into integer token ids, and
NumPy is where those ids are cleaned up and batched. A preprocessing function receives
ragged Python lists of ids and must produce one rectangular array: it loads the ids with
an explicit dtype (np.array(ids, dtype=np.int32)), pads every sequence in the batch to a
shared length, and builds a boolean padding mask with the broadcasting comparison
ids != pad_id. The mask has shape (batch, seq_len) and later tells the model which
positions carry real tokens. This module demonstrates that pipeline on synthetic ids
generated with seed 42 in the SyntheticTokenData class, including the per-sequence token
counts that axis-aware reductions produce, such as mask.sum(axis=1). Choosing int32
instead of the default int64 halves the memory of an id matrix; the ArrayCreationScenario
class prints the exact byte counts in three dtypes. The card's workflow then asks for
statistics before anything touches a framework: count real tokens per sequence, find the
largest id per sequence, check the mean over unmasked positions. Finally, the card's
control "verify shapes at each step" is enforced by the assert_shape helper, so a
pipeline that accidentally drops the batch dimension fails loudly at the first bad
step instead of corrupting data downstream.

Use case 2 - Computing evaluation statistics.
Every evaluation loop in machine learning is a stack of reductions over labeled batches.
Per-sample losses arrive as a (batch,) float array; the mean loss is losses.mean(), and
the card's example computes perplexity as np.exp(losses.mean()). Per-class accuracy
needs axis awareness: take argmax of predictions along the class axis, compare against
labels with the broadcast expression predictions == labels to get a (batch,) boolean
array, and average it for accuracy. This module's ReductionsScenario walks those
patterns on the synthetic token batch: sum, mean, and max each collapse exactly one
axis; keepdims=True keeps the reduced axis alive with size one so an (8, 16) array
becomes (8, 1) instead of (8,), which is what broadcasting-friendly code usually
wants. The card's pitfall "misaligning axes in reductions" is demonstrated with a real
failure: a developer who wants the average token id per sequence but reduces over axis
0 receives per-position statistics of shape (16,) instead of the expected (8,), and the
assert_shape helper rejects it with a message naming both shapes. The lesson generalizes
across every metric: after each reduction, print and assert the output shape, because
a reduction over the wrong axis rarely crashes - it silently answers a different
question, and the wrong number flows into your results table.

Use case 3 - Prototyping attention math before PyTorch.
The attention equation in transformers is plain array math: scores = queries @
keys.transpose(0, 2, 1), then a masked softmax, exactly the card's workflow example.
Prototyping in NumPy is attractive because every intermediate has a visible shape and
value, print debugging is cheap, and no GPU or autograd engine is involved. This module
implements the core of that pipeline: Exercise1Solution computes a numerically stable
masked softmax over logits shaped (batch, seq, vocab), subtracting each row's maximum
before exponentiating so large logits cannot overflow to inf, and multiplying by a
(batch, seq, 1) mask so padded positions come out zero. Exercise2Solution then verifies
the trickiest case in attention code: adding a (8, 1, 16) per-query bias to a (1, 8, 16)
per-key bias yields (8, 8, 16), the pattern behind every query-key score matrix.
BroadcastingScenario also runs the card's causal-masking line, scores + mask * -1e9, on
a small batch. The same rules transfer line-for-line to PyTorch, which follows NumPy
broadcasting semantics, so a verified prototype usually only needs its array-creation
calls rewritten. That is why the card lists this prototyping loop as a primary use
case: you cannot afford to debug tensor shapes inside a training loop, but you can
afford it at the kitchen table.

Use case 4 - Masking and loss computation.
Masking is where broadcasting stops being a convenience and becomes the entire
implementation. A padding mask of shape (batch, seq_len) cannot be combined with logits
(batch, seq_len, vocab) until the shapes are aligned from the right: mask[..., None]
gives (batch, seq_len, 1), and multiplication then stretches that single mask value
across every vocab entry at once. The card's example masked = scores + mask * -1e9
shows the additive form used before a softmax: masked positions get a huge negative
bias, so after exponentiation they contribute zero probability. This module implements
both patterns and adds the numerical detail the card implies: subtract the row maximum
before exponentiating, send fully masked rows to exact zeros, and assert every unmasked
row sums to one within a small tolerance while every masked row is identically zero.
The same pattern generalizes to causal masks in decoder-only models, where np.tril
builds the lower-triangular boolean matrix that BroadcastingScenario broadcasts over
(batch, seq, seq) scores. Loss computation reuses the machinery: a per-token loss
tensor reduced with the right axis, the mask excluding padded positions from the
average. Getting masking wrong inside a framework is expensive to debug; getting it
right in NumPy costs seconds, which is why the card names masking and loss
computation as essential applications.

Use case 5 - Writing memory-aware data pipelines.
Data loading moves gigabytes per hour, so the card's learning objective about views
versus copies has direct cost and correctness consequences. Slicing and transposing
return views: a minibatch slice of a large float32 matrix allocates nothing, and
np.shares_memory confirms the slice and the original are one buffer. ViewCopyScenario
demonstrates the double edge of that behavior. Views make batching nearly free, but a helper that normalizes what it believes is its own private slice
silently mutates the caller's data; SilentFailureScenario reproduces exactly that bug -
an in-place subtraction through a slice changes the original matrix - and repairs it
with an explicit .copy(). Fancy indexing and boolean selection, by contrast, always
allocate fresh memory, so filtering a huge array can double peak memory where a view
would not. Dtype choice multiplies these decisions: the same (8, 16) matrix costs 1024
bytes as float64 but 512 bytes as float32, and np.broadcast_to stretches a (8, 1, 16)
bias to an effective (8, 8, 16) without materializing the 1024-element result, which
Exercise2Solution verifies through shared-memory checks. A memory-aware pipeline
therefore states, for every line, whether it shares or owns its buffer; the printed
np.shares_memory calls are the habit the card wants readers to carry into every
project.

Use case 6 - Replacing hot loops with vectorized kernels.
The card calls vectorization "the single largest performance lever in numerical code",
and Exercise3Solution measures that claim honestly instead of asserting it. A
per-element transform - subtract the mean, divide by the standard deviation - is
computed twice on the same seeded data: once with nested Python for-loops that visit
every element individually, and once with a single whole-array NumPy expression. The
module times both with time.perf_counter at two problem sizes, verifies the two
results agree element-for-element with a maximum absolute difference of exactly 0.0,
and prints the measured speedup, about 30-70x in the reference runs on this CPU-only
sandbox. The mechanism matters more than the raw number: a Python loop pays
interpreter overhead - bytecode dispatch, object boxing, bounds checks - on each
element, while a vectorized expression hands the inner loop to compiled code that
walks the memory buffer contiguously, which is the card's principle that memory layout
affects performance. The card's evaluation criteria, a comparison against a naive loop
and a timing comparison, are satisfied by the TimingResult records and the third
figure, which plots both timings on a log scale with the measured speedups. The takeaway rule for reviewing code: any for-loop
that touches array elements inside a hot path is a defect worth challenging.

Use case 7 - Shape-safe development and debugging.
Most numerical bugs in beginner ML code are shape bugs, and the card's controls read
like a debugging protocol: print shapes at each step, assert expected output shapes,
prefer vectorized operations, choose dtypes deliberately. This module turns those
controls into executable code. The broadcast_shape helper reimplements NumPy's
alignment rule - pad the shorter shape with leading ones, require every dimension to
match or equal one - so a developer can predict the result shape before running an
operation, and its ValueError messages name the dimension that clashed. The
assert_shape helper converts silent wrong-shape broadcasting into loud failures:
SilentFailureScenario shows a (8, 1) column and a (1, 8) row that were meant to be
averaged elementwise but quietly produce an (8, 8) outer sum, and the assertion
catches it immediately; the same guard catches a reduction over the wrong axis.
Assertions cost microseconds and stay in the code while it is being developed; the
module prints each caught failure so readers see what a production crash would look
like. The workflow that emerges - create arrays with explicit shapes, print and
assert after every transformation, and treat any surprise shape as a bug in upstream
logic - is the transferable skill this card evaluates, and it applies unchanged to
PyTorch, JAX, and every other tensor library.

3. Assumptions
--------------
- Verified runtime: Python 3.12.16, numpy 2.1.3, matplotlib 3.9.2 (Agg backend), Linux,
CPU-only (no CUDA), 2 cores, 4 GB RAM, no network at run time; only numpy, matplotlib,
and the standard library are used.
- Seeding: random.seed(42) and np.random.seed(42) are fixed at import (seed_everything)
and again in main(); each data-producing class also builds its own
np.random.default_rng(42), so results never depend on call order.
- Data format: token ids are int32 in [1, 999] with pad id 1000; masks are boolean with
True = real token / keep; logits are float32.
- Scope limits: CPU-only NumPy, no PyTorch, no I/O except three figures under figures/.
- Interpretations of ambiguous card fields (stated, never guessed silently):
  * the card lists 3 use cases but the guide requires 7, so use cases 1-3 are the
    card's own and 4-7 elaborate its core content, workflow, pitfalls, and controls;
  * "masked softmax" runs over a (batch, seq, vocab) float32 logit tensor with a
    boolean padding mask (True = keep); masked rows come out exactly zero;
  * "verify broadcasting for (8, 1, 16) and (1, 8, 16)" means predict the shape with
    the manual rule, add the arrays, assert (8, 8, 16), verify elements against
    c[i, j, k] = a[i, 0, k] + b[0, j, k], and show np.broadcast_to allocates nothing;
  * "compare loop versus vectorized speed" uses a per-element standardization at
    128x128 and 512x512; timings vary per machine and are printed as measured;
  * in the (8, 1, 16) and (1, 8, 16) pair the first 8 is the batch count, the second
    the head/query count, and 16 the shared width.

4. Source Datasets
------------------
All datasets are synthetic, generated in-code with seed 42; none is downloaded. License
for every dataset: generated by this module, CC0. No scikit-learn bundled dataset
matches the card's token-id/logit domain, so none is used.
* Dataset 1, synthetic token batch: np.random.default_rng(42) in
  SyntheticTokenData.__post_init__; token_ids (8, 16) int32 (512 bytes) plus mask
  (8, 16) bool; ids in [1, 999] with pad id 1000 in masked tails; mask[i, j] is
  True exactly where j < the real length, lengths from rng.integers(4, 17).
* Dataset 2, synthetic logits (exercise 1): np.random.default_rng(42) in
  Exercise1Solution.generate_logits; logits (8, 16, 64) float32 from Normal(0, 1);
  mask True for the first rng.integers(6, 17) positions of each sequence.
* Dataset 3, broadcasting operands (exercise 2): np.random.default_rng(42) in
  Exercise2Solution.run; a (8, 1, 16) and b (1, 8, 16), int64 in [0, 10).
* Dataset 4, timing matrices (exercise 3): np.random.default_rng(42) in
  Exercise3Solution.run; (128, 128) and (512, 512) float64, uniform in [0, 1).

5. Working Code
---------------
Key terms (card): an ndarray is NumPy's multidimensional array with a fixed shape and
dtype; broadcasting is the rule set aligning shapes so elementwise operations need no
loops; a view is an array sharing memory with another; an axis is one dimension.
Happy-path scenario classes (run through main()):
* ArrayCreationScenario - creation with explicit shapes/dtypes, dtype memory
  cost and precision;
* ReductionsScenario - axis-aware sum/mean/max, keepdims, per-sequence statistics,
  and the wrong-axis failure caught live;
* BroadcastingScenario - the card's four-step alignment recipe, per-feature
  standardization, masks by broadcast comparison, and the attention example
  queries @ keys.transpose(0, 2, 1) with additive masking;
* ViewCopyScenario - views vs copies, shared-memory mutation, fancy/boolean indexing
  as copies, reshape/transpose as views.
Edge-case / failure handling (clearly labelled):
* SilentFailureScenario - all four card pitfalls shown failing then fixed: in-place
  mutation through a view, reduction over the wrong axis, needless float64, and
  silent (8, 1) + (1, 8) -> (8, 8) wrong-shape broadcasting (each caught);
* broadcast_shape raises ValueError for incompatible shapes; require_float_array and
  masked_softmax raise TypeError/ValueError for wrong types, dtypes, ranks, masks.

6. ELI5 Code Walkthrough
------------------------
eli5_walkthrough() narrates the five core ideas - array as egg carton, elementwise
machine, broadcasting stretch, axis reduction, view as a second name for the same
carton - on tiny 2x3 toy arrays with plain print statements; main() calls it between
the scenario tour and the exercise solutions.

7. Visualization
----------------
Saved into figures/ next to this file at dpi=120 (names are exact):
* figures/MATH002_fig1_token_batch_input.png - the synthetic token batch: a token-id
  heatmap with padded positions greyed out, plus real-token counts per sequence;
* figures/MATH002_fig2_broadcasting_alignment.png - (8, 1, 16) + (1, 8, 16): both
  operands' stretched content and the summed (8, 8, 16) result;
* figures/MATH002_fig3_loop_vs_vectorized.png - loop vs vectorized timings at two
  problem sizes on a logarithmic time axis, with measured speedups.

8. Expected Outcomes
--------------------
Values below come from an actual run in the reference sandbox (Python 3.12.16, numpy
2.1.3, 2 CPU cores); seeded values are deterministic, timings are machine-dependent.
* Dataset: token_ids (8, 16) int32, mask (8, 16) bool, real lengths [5, 14, 12, 9, 9,
  15, 5, 13], pad id 1000 only at masked tails, smallest real id 64.
* Scenario 1: (8, 16) costs 1024 bytes as float64, 512 as float32, 256 as float16;
  summing 1000 x 0.1 gives 100.00001525878906 in float32 (1.53e-05) vs
  100.00000000000001 in float64 (1.42e-14).
* Scenario 2: largest real id per sequence [975, 888, 970, 967, 940, 898, 797, 855];
  mean id over real tokens 562.6707; wrong-axis mean caught (expected (8,), got (16,)).
* Scenario 3: (8, 16) + (16,) and (8, 1) + (1, 16) both give (8, 16); standardized
  columns end at max |mean| 1.11e-16 and max |std - 1| 2.22e-16; attention scores
  (2, 4, 4) with masked entries below -1e8.
* Scenario 4: slice, reshape, and transpose share memory; fancy and boolean indexing
  and .copy() do not; view[0] = 999.0 changes base[0, 0] to 999.0.
* Scenario 5: in-place -= through a slice mutates the caller's matrix (.copy() fixes
  it); wrong-axis mean gives (5,) not (8,); 256x256 costs 524288 bytes as float64
  versus 262144 as float32 (round-trip drift 2.31e-07); (8, 1) + (1, 8) silently
  gives (8, 8) and is caught; NumPy rejects (8, 16) + (16, 8).
* ELI5: carton [[1, 2, 3], [4, 5, 6]]; +10 -> [[11, 12, 13], [14, 15, 16]]; + row
  [100, 200, 300] -> [[101, 202, 303], [104, 205, 306]]; sums [5, 7, 9] per column
  and [6, 15] per row; the view shows 99 in the original, the copy leaves it.
* Exercise 1: probs (8, 16, 64) float32, 87 real positions; max |row sum - 1| =
  1.19e-07; masked rows exactly zero; bad inputs raise TypeError/ValueError.
* Exercise 2: predicted and actual shape (8, 8, 16); all 64 slices verified; a.nbytes
  1024 versus the broadcast_to view's 8192 with shared memory.
* Exercise 3: max |diff| exactly 0.0; measured speedups about 70x (128x128) and
  30-43x (512x512) in the reference runs - timings vary per machine.
* Figures: all three files exist under figures/ and are non-blank.

9. Exercises
------------
Exercise 1 - masked softmax: given logits (8, 16, 64) and a boolean padding mask
  (8, 16), compute the softmax over the vocab axis so unmasked rows sum to 1 and
  masked rows are all zero. Hints: subtract each row's maximum before np.exp; use
  mask[..., None] to broadcast over the vocab; decide what a fully masked row should
  produce; assert the sums.
Exercise 2 - broadcasting verification: predict, without executing the addition
  first, the result shape of (8, 1, 16) + (1, 8, 16); then verify the shape and a
  few elements by hand. Hints: align from the right, pad leading ones, stretch
  size-one dimensions; try np.broadcast_to and check np.shares_memory.
Exercise 3 - loop vs vectorized: implement the same per-element transform with nested
  Python loops and one vectorized expression, time both with time.perf_counter, and
  verify the outputs agree. Hints: same seeded input for both; average the
  vectorized timing over repeats; report speedup and max abs difference.

10. Exercise Solutions
----------------------
The three exercises are implemented as runnable classes in this file (the curriculum
asks for solutions to ship inside the module): Exercise1Solution (masked softmax,
self-verifying), Exercise2Solution (broadcasting verification for (8, 1, 16) and
(1, 8, 16), elementwise and memory-checked), and Exercise3Solution (loop vs vectorized
timing with a correctness check). main() runs all three and prints their verification
results; section 8 lists the expected outputs.
"""

# ---------------------------------------------------------------------------
# Author:  AI Curriculum Generator, 2025.
# Purpose: Learning module for curriculum card MATH-002 (NumPy arrays,
#          broadcasting, vectorized operations). Single file, CPU-only, no
#          network, deterministic (seed 42), figures saved under figures/.
# ---------------------------------------------------------------------------

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless backend: must be selected before importing pyplot
import matplotlib.pyplot as plt

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIG1_NAME = "MATH002_fig1_token_batch_input.png"
FIG2_NAME = "MATH002_fig2_broadcasting_alignment.png"
FIG3_NAME = "MATH002_fig3_loop_vs_vectorized.png"

def seed_everything(seed: int = SEED) -> None:
    """Fix Python's and NumPy's global RNG state; called at import and in main."""
    random.seed(seed)
    np.random.seed(seed)

seed_everything()

def section(title: str) -> None:
    """Print a prominent section header used by every part of the tour."""
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)

def printkv(key: str, value: object) -> None:
    """Print one '  key: value' narration line (the module's shared format)."""
    print(f"  {key:<47} {value}")

def broadcast_shape(shape_a: tuple[int, ...], shape_b: tuple[int, ...]) -> tuple[int, ...]:
    """Predict the shape NumPy produces for an elementwise combination.

    The card's "Broadcasting alignment" recipe: pad the shorter shape with
    leading ones; every dimension pair must match or contain a 1; the result
    takes each pair's maximum. ValueError names the offending dimension.
    """
    rank = max(len(shape_a), len(shape_b))
    padded_a = (1,) * (rank - len(shape_a)) + tuple(shape_a)
    padded_b = (1,) * (rank - len(shape_b)) + tuple(shape_b)
    result: list[int] = []
    for dim, (da, db) in enumerate(zip(padded_a, padded_b)):
        if da == db or da == 1 or db == 1:
            result.append(max(da, db))
        else:
            raise ValueError(
                f"operands could not be broadcast together with shapes {shape_a} "
                f"and {shape_b}: dimension {dim} has sizes {da} and {db}, which "
                "neither match nor equal 1"
            )
    return tuple(result)

def assert_shape(actual: tuple[int, ...], expected: tuple[int, ...], context: str) -> None:
    """Raise an informative AssertionError when two shapes differ (card control)."""
    if tuple(actual) != tuple(expected):
        raise AssertionError(
            f"shape check failed in {context}: expected {tuple(expected)}, got {tuple(actual)}"
        )

def require_float_array(name: str, arr: object, ndim: int | None = None) -> np.ndarray:
    """Validate that ``arr`` is a floating ndarray of optional rank ``ndim``.

    Raises TypeError for non-arrays or non-float dtypes, ValueError for rank.
    """
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(arr).__name__}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(f"{name} must have a floating dtype, got {arr.dtype}")
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {arr.shape}")
    return arr

def _figures_dir() -> Path:
    """Return (and create if needed) the figures directory next to this file."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR

@dataclass
class SyntheticTokenData:
    """Synthetic token-id batch (card workflow step 1: load token ids).

    token_ids (batch, seq_len) int32, ids in [1, vocab_size-1], pad id
    vocab_size in masked tails; mask (batch, seq_len) bool, True = real token,
    built with a broadcasting comparison. Seed 42, license CC0.
    """
    batch_size: int = 8
    seq_len: int = 16
    vocab_size: int = 1000
    seed: int = SEED
    lengths: np.ndarray = field(init=False)
    token_ids: np.ndarray = field(init=False)
    mask: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        # Real length per sequence (4..seq_len, fixed by the seed): shorter
        # sequences exercise the padding path every real corpus has.
        self.lengths = rng.integers(4, self.seq_len + 1, size=self.batch_size)
        raw = rng.integers(1, self.vocab_size, size=(self.batch_size, self.seq_len))
        positions = np.arange(self.seq_len)[None, :]  # (1, seq_len) broadcast target
        self.mask = positions < self.lengths[:, None]  # (batch, seq_len) bool
        # pad id = vocab_size cannot collide with real ids [1, vocab_size-1]
        self.token_ids = np.where(self.mask, raw, self.vocab_size).astype(np.int32)

    def describe(self) -> None:
        """Print the dataset schema and its axis-aware summary statistics."""
        printkv("token_ids shape / dtype", f"{self.token_ids.shape} / {self.token_ids.dtype}")
        printkv("real lengths per sequence (mask.sum(axis=1))", self.mask.sum(axis=1).tolist())
        printkv("pad id (appears only at masked tails)", self.vocab_size)
        printkv("smallest real token id", int(self.token_ids[self.mask].min()))
        printkv("mask == (token_ids != pad_id)",
                bool(np.array_equal(self.token_ids != self.vocab_size, self.mask)))

@dataclass
class ArrayCreationScenario:
    """Happy path: ndarray creation with explicit shapes and dtypes (objective 1).

    Everyday constructors, .shape/.dtype/.nbytes introspection, and the dtype
    principle: float64 doubles memory versus float32, so choose deliberately.
    """
    def run(self) -> None:
        """Print the constructors, the memory table, and the precision check."""
        printkv("np.array(list, dtype=int32)", f"shape {np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32).shape}")
        printkv("np.arange(0, 12, 3, dtype=int64)", f"values {np.arange(0, 12, 3, dtype=np.int64).tolist()}")
        print("  -- dtype choice trades memory for precision (card principle) --")
        for dtype in (np.float16, np.float32, np.float64):
            sample = np.zeros((8, 16), dtype=dtype)
            printkv(f"zeros((8, 16)) as {np.dtype(dtype).name}", f"{sample.nbytes} bytes ({sample.itemsize} per element)")
        # 0.1 has no exact binary form, so repeated addition drifts; float64 less.
        sum32 = float(np.full(1000, 0.1, dtype=np.float32).sum(dtype=np.float32))
        sum64 = float(np.full(1000, 0.1, dtype=np.float64).sum(dtype=np.float64))
        printkv("1000 x 0.1 summed in float32", f"{sum32!r} (error {abs(sum32 - 100.0):.3e})")
        printkv("1000 x 0.1 summed in float64", f"{sum64!r} (error {abs(sum64 - 100.0):.3e})")

@dataclass
class ReductionsScenario:
    """Happy path + edge: axis-aware reductions (card method 2).

    Collapses a chosen axis with sum / mean / max, shows keepdims, and - as a
    live failure - the "misaligning axes" pitfall, caught by assert_shape.
    """
    def run(self, data: SyntheticTokenData) -> None:
        """Print axis-aware statistics of the token batch and one caught bug."""
        counts = data.mask.sum(axis=1)
        assert_shape(tuple(counts.shape), (data.batch_size,), "mask.sum(axis=1)")
        printkv("mask.sum(axis=1): real tokens per sequence", f"{counts.tolist()} (shape {counts.shape})")
        # A broadcast comparison + where keep the pad id out of the maximum, so
        # the answer reflects real tokens only.
        real_max = np.where(data.mask, data.token_ids, 0).max(axis=1)
        assert_shape(tuple(real_max.shape), (data.batch_size,), "real token max per sequence")
        printkv("largest REAL id per sequence", real_max.tolist())
        printkv("mean id over all real tokens", f"{float(data.token_ids[data.mask].mean()):.4f}")
        # keepdims keeps the reduced axis alive with size one - the shape that
        # later broadcasting-friendly code (e.g. row centering) expects.
        keep = data.token_ids.astype(np.float64).mean(axis=1, keepdims=True)
        printkv("mean(axis=1, keepdims=True) shape", tuple(keep.shape))
        print("  -- edge: reduction over the WRONG axis is caught, not silent --")
        wrong = data.token_ids.mean(axis=0)  # per-position mean, not per sequence
        try:
            assert_shape(tuple(wrong.shape), (data.batch_size,), "per-sequence mean (intended)")
        except AssertionError as exc:
            print(f"  [caught] {exc}")
        right = data.token_ids.mean(axis=1)
        assert_shape(tuple(right.shape), (data.batch_size,), "per-sequence mean (intended)")
        printkv("fixed with axis=1: per-sequence means", right.round(2).tolist())

@dataclass
class BroadcastingScenario:
    """Happy path: the card's four-step broadcasting alignment recipe.

    Steps: write down both shapes; pad the shorter with leading ones; confirm
    every dimension matches or is one; apply the elementwise operation.
    """
    def run(self, data: SyntheticTokenData) -> None:
        """Run the four-step recipe on real operand pairs and the card example."""
        print("  -- pair 1: per-position bias (16,) added to every row of (8, 16) --")
        bias = np.linspace(0.0, 1.5, data.seq_len)
        predicted = broadcast_shape(tuple(data.token_ids.shape), tuple(bias.shape))
        printkv("steps 1-3: (8, 16) + (16,)", "pad -> (8, 16) + (1, 16); 16==16 ok, 8 vs 1 stretches")
        shifted = data.token_ids.astype(np.float64) + bias  # step 4
        assert_shape(predicted, (8, 16), "predicted shape for pair 1")
        assert_shape(tuple(shifted.shape), (8, 16), "actual result shape for pair 1")
        printkv("step 4: result shape", f"{tuple(shifted.shape)} == predicted {predicted}")
        print("  -- pair 2: row scale (8, 1) + column bias (1, 16), both stretch --")
        row_scale = np.arange(1.0, 9.0).reshape(8, 1)
        col_bias = np.linspace(-0.5, 0.5, 16).reshape(1, 16)
        outer_sum = row_scale + col_bias
        assert_shape(tuple(outer_sum.shape), (8, 16), "(8, 1) + (1, 16)")
        printkv("(8, 1) + (1, 16) ->", tuple(outer_sum.shape))
        printkv("row_scale[3, 0] + col_bias[0, 5] == outer_sum[3, 5]", bool(row_scale[3, 0] + col_bias[0, 5] == outer_sum[3, 5]))
        print("  -- pair 3: per-feature standardization, the everyday pipeline --")
        rng = np.random.default_rng(SEED)
        feats = rng.normal(size=(8, 16))  # (rows, features)
        mu, sigma = feats.mean(axis=0), feats.std(axis=0)  # (16,) each
        assert_shape(tuple(broadcast_shape(tuple(feats.shape), tuple(mu.shape))), (8, 16), "z-score alignment")
        z = (feats - mu) / sigma  # the (16,) stats broadcast across all rows
        printkv("max |column mean| after standardization", f"{np.abs(z.mean(axis=0)).max():.2e}")
        printkv("max |column std - 1| after standardization", f"{np.abs(z.std(axis=0) - 1.0).max():.2e}")
        print("  -- card workflow example: attention scores and additive masking --")
        queries, keys = rng.normal(size=(2, 4, 6)), rng.normal(size=(2, 4, 6))
        scores = queries @ keys.transpose(0, 2, 1)  # batched matmul -> (2, 4, 4)
        assert_shape(tuple(scores.shape), (2, 4, 4), "card example scores")
        causal = np.tril(np.ones((4, 4), dtype=bool))[None]  # (1, 4, 4) mask
        masked = scores + np.where(causal, 0.0, -1e9)  # the card's pattern
        assert_shape(tuple(masked.shape), (2, 4, 4), "masked scores")
        printkv("queries @ keys.transpose(0, 2, 1) shape", tuple(scores.shape))
        printkv("masked off-triangle entries are ~ -1e9", bool(np.all(masked[~np.broadcast_to(causal, masked.shape)] <= -1e8)))

@dataclass
class ViewCopyScenario:
    """Happy path: views vs copies (objective 4; card risk "views can mutate").

    Shows which operations share memory with their source (slicing, reshape,
    transpose) and which allocate fresh memory (fancy/boolean indexing,
    .copy()), plus the shared-memory mutation that makes views dangerous.
    """
    def run(self) -> None:
        """Print the shared-memory facts for each operation family."""
        # .copy() makes base own its buffer, so the .base check below is unambiguous.
        base = np.arange(12, dtype=np.float32).reshape(3, 4).copy()
        print("  -- basic slicing, reshape, and transpose return VIEWS --")
        view = base[0]  # first row, no data copied
        printkv("np.shares_memory(base, base[0])", bool(np.shares_memory(base, view)))
        printkv("base[0].base is base", view.base is base)
        view[0] = 999.0  # writes straight into the shared buffer
        printkv("after view[0] = 999.0, base[0, 0] reads", float(base[0, 0]))
        printkv("np.shares_memory(base, base.reshape(4, 3))", bool(np.shares_memory(base, base.reshape(4, 3))))
        printkv("np.shares_memory(base, base.T)", bool(np.shares_memory(base, base.T)))
        print("  -- fancy and boolean indexing return COPIES --")
        fancy = base[[0, 2]]  # index arrays select rows -> new memory
        fancy[0, 0] = -5.0
        printkv("np.shares_memory(base, base[[0, 2]])", bool(np.shares_memory(base, fancy)))
        printkv("after fancy[0, 0] = -5.0, base[0, 0] still reads", float(base[0, 0]))
        printkv("np.shares_memory(base, base[base > 5])", bool(np.shares_memory(base, base[base > 5.0])))
        print("  -- explicit .copy() is the escape hatch --")
        independent = base[0].copy()
        independent[0] = -1.0
        printkv("np.shares_memory(base, base[0].copy())", bool(np.shares_memory(base, independent)))
        printkv("after copy[0] = -1.0, base[0, 0] still reads", float(base[0, 0]))
        print("  rule of thumb: slice/reshape/transpose to look, .copy() to own.")

@dataclass
class SilentFailureScenario:
    """Edge cases: each of the card's four pitfalls, shown failing then fixed.

    (1) mutation through a view, (2) reduction over the wrong axis, (3)
    needless float64 defaults, (4) silent (8, 1) + (1, 8) -> (8, 8). Every
    failure is caught by a guard and printed, so the run exits cleanly.
    """
    @staticmethod
    def _naive_center_bug(x: np.ndarray) -> np.ndarray:
        """Center the first three columns - or so the author believed: the slice
        is a VIEW, so the in-place -= writes through it into the caller's array.
        """
        block = x[:, :3]
        block -= block.mean(axis=0)
        return block

    @staticmethod
    def _safe_center(x: np.ndarray) -> np.ndarray:
        """Same computation, but the explicit .copy() breaks the aliasing."""
        block = x[:, :3].copy()
        block -= block.mean(axis=0)
        return block

    def run(self) -> None:
        """Trigger each pitfall, catch it, print the fix."""
        print("  -- pitfall 1: assuming an operation copies when it returns a view --")
        matrix = np.linspace(0.0, 1.0, 16).reshape(4, 4)
        pristine = matrix.copy()
        out = self._naive_center_bug(matrix)
        printkv("caller's matrix changed by the 'harmless' helper", not bool(np.array_equal(pristine, matrix)))
        printkv("np.shares_memory(matrix, returned block)", bool(np.shares_memory(matrix, out)))
        matrix = pristine.copy()
        out_fixed = self._safe_center(matrix)
        printkv("fixed with .copy(): caller's matrix unchanged", bool(np.array_equal(matrix, pristine)))
        printkv("fixed: result still centered (max |mean|)", f"{np.abs(out_fixed.mean(axis=0)).max():.2e}")
        print("  -- pitfall 2: misaligned axes in reductions --")
        rng = np.random.default_rng(SEED)
        per_sample = rng.normal(size=(8, 5))  # 8 samples x 5 classes
        buggy = per_sample.mean(axis=0)  # answers a different question
        try:
            assert_shape(tuple(buggy.shape), (8,), "mean score per sample (intended)")
        except AssertionError as exc:
            print(f"  [caught] {exc}")
        intended = per_sample.mean(axis=1)
        assert_shape(tuple(intended.shape), (8,), "mean score per sample (intended)")
        printkv("fixed with axis=1: shape", tuple(intended.shape))
        print("  -- pitfall 3: float64 by default where float32 suffices --")
        f64 = rng.normal(size=(256, 256))  # NumPy's default dtype is float64
        f32 = f64.astype(np.float32)
        printkv("float64 matrix nbytes", f"{f64.nbytes} bytes (dtype {f64.dtype})")
        printkv("float32 matrix nbytes", f"{f32.nbytes} bytes (dtype {f32.dtype})")
        printkv("max |value change| after round trip", f"{np.abs(f64 - f32.astype(np.float64)).max():.3e}")
        print("  float32 keeps ~7 significant digits: the card says choose dtypes deliberately.")
        print("  -- pitfall 4: silent wrong-shape broadcasting --")
        column = np.arange(1.0, 9.0).reshape(8, 1)  # intended 8-vector
        row = np.arange(2.0, 18.0, 2.0).reshape(1, 8)  # intended 8-vector
        try:
            averaged = (column + row) / 2.0  # no error, wrong shape!
            assert_shape(tuple(averaged.shape), (8,), "elementwise average of two 8-vectors")
        except AssertionError as exc:
            print(f"  [caught] {exc}")
        fixed = (column.reshape(-1) + row.reshape(-1)) / 2.0
        assert_shape(tuple(fixed.shape), (8,), "elementwise average of two 8-vectors")
        printkv("fixed with reshape(-1): shape", tuple(fixed.shape))
        try:
            np.zeros((8, 16)) + np.zeros((16, 8))
        except ValueError as exc:
            print(f"  [caught by NumPy] {exc}")

def eli5_walkthrough() -> None:
    """Narrate the five core ideas on tiny toy arrays (docstring section 6)."""
    carton = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32)
    print("An array is an egg carton with 2 rows of 3 eggs.")
    print(f"  carton = {carton.tolist()}  shape {carton.shape}, every egg is a {carton.dtype}")
    print("A machine taps every egg at once (elementwise), no hands needed:")
    print(f"  carton + 10 = {(carton + 10).tolist()}")
    print("Broadcasting: one row of 3 eggs stretches to every row of the carton,")
    row = np.array([100, 200, 300], dtype=np.int32)
    print(f"  row = {row.tolist()}  shape {row.shape} -> stretches to (2, 3)")
    print(f"  carton + row = {(carton + row).tolist()}")
    print("Reduction: count along ONE direction of the carton.")
    print(f"  sum(axis=0) = {carton.sum(axis=0).tolist()}  (one number per column)")
    print(f"  sum(axis=1) = {carton.sum(axis=1).tolist()}  (one number per row)")
    print("View: two names for the same carton - eat the egg called first_row[0]")
    print("and the carton loses that egg too - same egg, two labels.")
    first_row = carton[0]  # a view, not a copy
    first_row[0] = 99
    print(f"  first_row[0] = 99 -> carton[0, 0] is now {carton[0, 0]}")
    print("Copy: pour the eggs into a new carton; now they can change alone.")
    fresh = carton[0].copy()
    fresh[0] = -7
    print(f"  fresh[0] = -7 -> carton[0, 0] stays {carton[0, 0]}")
    print("Vectorized: the machine did all of this without one single for-loop.")

@dataclass
class Exercise1Solution:
    """Solution to exercise 1: masked softmax over a batch of logits.

    Logits (batch, seq, vocab) float32, boolean mask (batch, seq), True =
    keep: softmax over the vocab axis so unmasked rows sum to 1 and masked
    rows are exactly zero. Stability: subtract each row's maximum before
    exponentiating (exp(1000) overflows to inf).
    """
    batch_size: int = 8
    seq_len: int = 16
    vocab_size: int = 64
    seed: int = SEED

    def generate_logits(self) -> tuple[np.ndarray, np.ndarray]:
        """Build the synthetic logits and padding mask (section 4, dataset 2)."""
        rng = np.random.default_rng(self.seed)
        lengths = rng.integers(6, self.seq_len + 1, size=self.batch_size)
        logits = rng.normal(0.0, 1.0, size=(self.batch_size, self.seq_len, self.vocab_size))
        mask = np.arange(self.seq_len)[None, :] < lengths[:, None]
        return logits.astype(np.float32), mask

    @staticmethod
    def masked_softmax(logits: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """Return the softmax over the last axis with masked rows zeroed.

        Raises TypeError for non-array/non-float logits or a non-boolean
        mask, and ValueError for a mask that does not match (batch, seq).
        """
        require_float_array("logits", logits, ndim=3)
        if not isinstance(mask, np.ndarray):
            raise TypeError(f"mask must be a numpy.ndarray, got {type(mask).__name__}")
        if mask.dtype != np.bool_:
            raise TypeError(f"mask must be boolean, got dtype {mask.dtype}")
        if logits.shape[:2] != mask.shape:
            raise ValueError(f"mask shape {mask.shape} does not match logits batch dims {logits.shape[:2]}")
        shifted = logits - logits.max(axis=-1, keepdims=True)  # stability trick
        exps = np.exp(shifted) * mask[..., None]  # (B, T, 1) stretches over vocab
        denom = exps.sum(axis=-1, keepdims=True)
        safe = np.where(denom > 0.0, denom, 1.0)  # fully masked rows: 0 / 1 = 0
        return exps / safe

    def run(self) -> None:
        """Generate data, compute, and verify every property of the result."""
        logits, mask = self.generate_logits()
        printkv("logits shape / dtype", f"{logits.shape} / {logits.dtype}")
        printkv("mask shape (True = keep)", f"{mask.shape} ({int(mask.sum())} real positions)")
        probs = self.masked_softmax(logits, mask)
        assert_shape(tuple(probs.shape), tuple(logits.shape), "masked softmax output")
        real_sums = probs.sum(axis=-1)[mask]
        printkv("max |row sum - 1| over real positions", f"{float(np.abs(real_sums - 1.0).max()):.2e}")
        printkv("masked rows exactly zero", not bool(probs[~mask].any()))
        print("  -- input validation (TypeError / ValueError demos) --")
        bad_calls = (
            ("a Python list instead of an ndarray", lambda: self.masked_softmax(logits.tolist(), mask)),
            ("integer logits", lambda: self.masked_softmax(logits.astype(np.int32), mask)),
            ("non-boolean mask", lambda: self.masked_softmax(logits, mask.astype(np.int8))),
            ("mask with the wrong shape", lambda: self.masked_softmax(logits, mask[:4])),
        )
        for description, bad_call in bad_calls:
            try:
                bad_call()
                raise RuntimeError(f"validation gap: {description} was accepted")
            except (TypeError, ValueError) as exc:
                printkv(f"rejected: {description}", f"{type(exc).__name__}: {exc}")

@dataclass
class Exercise2Solution:
    """Solution to exercise 2: verify broadcasting for (8, 1, 16) and (1, 8, 16).

    Predicts the shape with the manual rule, adds, asserts (8, 8, 16),
    verifies elements against c[i, j, k] = a[i, 0, k] + b[0, j, k], and shows
    np.broadcast_to stretches without allocating (a view, no copy).
    """
    batch: int = 8   # first operand's leading dimension
    heads: int = 8   # second operand's middle dimension
    width: int = 16  # shared trailing dimension
    seed: int = SEED

    def run(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Verify the broadcast rule end to end; return (a, b, c) for plotting."""
        rng = np.random.default_rng(self.seed)
        a = rng.integers(0, 10, size=(self.batch, 1, self.width))
        b = rng.integers(0, 10, size=(1, self.heads, self.width))
        printkv("a shape", tuple(a.shape))
        printkv("b shape", tuple(b.shape))
        predicted = broadcast_shape(tuple(a.shape), tuple(b.shape))
        assert_shape(predicted, (8, 8, 16), "predicted broadcast shape")
        printkv("steps 1-3: pad leading ones, stretch size-1 dims ->", predicted)
        c = a + b  # step 4: apply the elementwise operation
        assert_shape(tuple(c.shape), (8, 8, 16), "actual a + b result")
        printkv("step 4: a + b shape", tuple(c.shape))
        # Elementwise verification loop: fine in *verification* code, never in
        # a hot path - that distinction is the point of exercise 3.
        for i in range(self.batch):
            for j in range(self.heads):
                if not np.array_equal(c[i, j], a[i, 0] + b[0, j]):
                    raise AssertionError(f"element rule failed at i={i}, j={j}")
        printkv("slices matching c[i, j] == a[i, 0, :] + b[0, j, :]", self.batch * self.heads)
        a_stretched = np.broadcast_to(a, c.shape)
        b_stretched = np.broadcast_to(b, c.shape)
        printkv("a.nbytes vs broadcast_to(a).nbytes", f"{a.nbytes} vs {a_stretched.nbytes}")
        printkv("np.shares_memory(a_stretched, a)", bool(np.shares_memory(a_stretched, a)))
        printkv("a_stretched + b_stretched == c", bool(np.array_equal(a_stretched + b_stretched, c)))
        try:
            broadcast_shape((8, 16), (16, 8))
        except ValueError as exc:
            printkv("(8, 16) + (16, 8) rejected", f"ValueError: {exc}")
        return a, b, c

@dataclass
class TimingResult:
    """One loop-vs-vectorized measurement (card evaluation: timing comparison)."""
    rows: int
    cols: int
    loop_seconds: float
    vector_seconds: float
    max_abs_diff: float

    @property
    def elements(self) -> int:
        """Total element count of the problem."""
        return self.rows * self.cols

    @property
    def speedup(self) -> float:
        """How many times faster the vectorized form ran (loop / vectorized)."""
        return self.loop_seconds / self.vector_seconds

@dataclass
class Exercise3Solution:
    """Solution to exercise 3: Python loop vs vectorized operation (card pitfall 4).

    The same per-element standardization is computed by nested Python loops
    and one whole-array expression on identical seeded data, then timed with
    time.perf_counter. Timings vary per machine; the max-abs-diff check is exact.
    """
    sizes: tuple[tuple[int, int], ...] = ((128, 128), (512, 512))
    seed: int = SEED
    vectorized_repeats: int = 10  # vectorized runs are fast: average repeats

    @staticmethod
    def _transform_loop(x: np.ndarray) -> np.ndarray:
        """Same math as the vectorized form, but visiting every element in Python."""
        mu, sigma = float(x.mean()), float(x.std())
        out = np.empty_like(x)
        for i in range(x.shape[0]):
            for j in range(x.shape[1]):
                out[i, j] = (x[i, j] - mu) / sigma
        return out

    @staticmethod
    def _transform_vectorized(x: np.ndarray) -> np.ndarray:
        """One whole-array expression; the loop runs inside compiled NumPy code."""
        return (x - x.mean()) / x.std()

    def run(self) -> list[TimingResult]:
        """Time both implementations at each size and verify they agree."""
        results: list[TimingResult] = []
        for rows, cols in self.sizes:
            rng = np.random.default_rng(self.seed)
            x = rng.random((rows, cols))
            start = time.perf_counter()
            looped = self._transform_loop(x)
            loop_seconds = time.perf_counter() - start
            start = time.perf_counter()
            for _ in range(self.vectorized_repeats):
                vectorized = self._transform_vectorized(x)
            vector_seconds = (time.perf_counter() - start) / self.vectorized_repeats
            max_abs_diff = float(np.abs(looped - vectorized).max())
            assert_shape(tuple(looped.shape), (rows, cols), "loop result")
            assert_shape(tuple(vectorized.shape), (rows, cols), "vectorized result")
            results.append(TimingResult(rows, cols, loop_seconds, vector_seconds, max_abs_diff))
            r = results[-1]
            printkv("timing", f"{r.rows}x{r.cols} ({r.elements:,} elements): "
                    f"loop {r.loop_seconds:.4f} s, vectorized {r.vector_seconds:.6f} s, "
                    f"speedup {r.speedup:.0f}x, max |diff| {r.max_abs_diff:.1e}")
        fastest, slowest = min(r.speedup for r in results), max(r.speedup for r in results)
        printkv("measured speedup range across sizes",
                f"{fastest:.0f}x .. {slowest:.0f}x (machine-dependent; max |diff| stays 0.0)")
        return results

def plot_token_batch(data: SyntheticTokenData, filename: str = FIG1_NAME) -> Path:
    """Save figure 1: input dataset - token-id heatmap + per-sequence counts."""
    out_path = _figures_dir() / filename
    fig, (ax_ids, ax_counts) = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    # set_bad paints padded positions light grey: the region the mask excludes.
    masked_ids = np.ma.masked_array(data.token_ids, mask=~data.mask)
    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("0.85")
    im = ax_ids.imshow(masked_ids, cmap=cmap, aspect="auto", interpolation="nearest")
    ax_ids.set_title("Synthetic token ids per position (grey = padding)")
    ax_ids.set_xlabel("position in sequence j (0-15)")
    ax_ids.set_ylabel("sequence in batch i (0-7)")
    ax_ids.set_xticks(range(data.seq_len))
    ax_ids.set_yticks(range(data.batch_size))
    fig.colorbar(im, ax=ax_ids, label="token id")
    counts = data.mask.sum(axis=1)
    bars = ax_counts.bar(np.arange(data.batch_size), counts, color="C0", label="real tokens")
    mean_len = float(counts.mean())
    ax_counts.axhline(mean_len, color="C3", linestyle="--", label=f"batch mean = {mean_len:.1f}")
    for bar, count in zip(bars, counts):
        ax_counts.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
                       str(int(count)), ha="center", fontsize=9)
    ax_counts.set_title("Real (unpadded) tokens per sequence")
    ax_counts.set_xlabel("sequence in batch i (0-7)")
    ax_counts.set_ylabel("token count")
    ax_counts.set_xticks(range(data.batch_size))
    ax_counts.set_ylim(0, data.seq_len + 2)
    ax_counts.legend()
    fig.savefig(out_path, dpi=120)
    print(f"  saved figure: {out_path}")
    plt.close(fig)
    return out_path

def plot_broadcasting(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                      filename: str = FIG2_NAME) -> Path:
    """Save figure 2: how (8, 1, 16) and (1, 8, 16) stretch into (8, 8, 16)."""
    out_path = _figures_dir() / filename
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.4), constrained_layout=True)
    panels = (
        (a[:, 0, :], "A: shape (8, 1, 16)\nslice A[:, 0, :] is (8, 16)", "batch index i"),
        (b[0, :, :], "B: shape (1, 8, 16)\nslice B[0, :, :] is (8, 16)", "head index j"),
        (c[0, :, :], "C = A + B: shape (8, 8, 16)\nslice C[0, :, :] is (8, 16)", "head index j"),
    )
    for ax, (arr, title, ylabel) in zip(axes, panels):
        im = ax.imshow(arr, cmap="Blues", aspect="auto", interpolation="nearest")
        ax.set_xlabel("shared width index k (0-15)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, label="integer value")
    fig.suptitle("Broadcasting alignment: (8, 1, 16) + (1, 8, 16) -> (8, 8, 16) "
                 "- size-1 axes stretch, all others must match")
    fig.savefig(out_path, dpi=120)
    print(f"  saved figure: {out_path}")
    plt.close(fig)
    return out_path

def plot_timing(results: list[TimingResult], filename: str = FIG3_NAME) -> Path:
    """Save figure 3: loop vs vectorized wall-clock times on a log axis."""
    out_path = _figures_dir() / filename
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    x, width = np.arange(len(results)), 0.38
    ax.bar(x - width / 2, [r.loop_seconds for r in results], width,
           color="C3", label="nested Python loops")
    ax.bar(x + width / 2, [r.vector_seconds for r in results], width,
           color="C0", label="vectorized NumPy")
    ax.set_yscale("log")
    for i, r in enumerate(results):
        ax.annotate(f"{r.loop_seconds:.3f} s", (x[i] - width / 2, r.loop_seconds),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        ax.annotate(f"{r.vector_seconds:.4f} s", (x[i] + width / 2, r.vector_seconds),
                    xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        ax.annotate(f"{r.speedup:.0f}x faster", (x[i], max(r.loop_seconds, r.vector_seconds)),
                    xytext=(0, 20), textcoords="offset points", ha="center",
                    fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r.rows} x {r.cols}\n({r.elements:,} elements)" for r in results])
    ax.set_xlabel("problem size (rows x columns)")
    ax.set_ylabel("wall-clock time per run (seconds, log scale)")
    ax.set_title("Python loop vs vectorized NumPy: per-element standardization (seed 42)")
    ax.set_ylim(min(r.vector_seconds for r in results) / 10,
                max(r.loop_seconds for r in results) * 3)
    ax.legend()
    fig.savefig(out_path, dpi=120)
    print(f"  saved figure: {out_path}")
    plt.close(fig)
    return out_path

def main() -> None:
    """Run every scenario, the ELI5 walkthrough, all exercises, and the figures."""
    seed_everything()
    section("MATH-002 - NumPy Arrays, Broadcasting, and Vectorized Operations")
    section("Dataset: synthetic token batch (seed 42)")
    data = SyntheticTokenData()
    data.describe()
    section("Scenario 1: array creation, dtypes, and memory")
    ArrayCreationScenario().run()
    section("Scenario 2: axis-aware reductions (and a caught wrong-axis bug)")
    ReductionsScenario().run(data)
    section("Scenario 3: broadcasting alignment in four steps")
    BroadcastingScenario().run(data)
    section("Scenario 4: views vs copies (shared memory)")
    ViewCopyScenario().run()
    section("Scenario 5: the card's four pitfalls, each shown failing and caught")
    SilentFailureScenario().run()
    section("ELI5 walkthrough (egg cartons)")
    eli5_walkthrough()
    section("Exercise 1 solution: masked softmax over a logit batch")
    Exercise1Solution().run()
    section("Exercise 2 solution: broadcasting (8, 1, 16) + (1, 8, 16)")
    a, b, c = Exercise2Solution().run()
    section("Exercise 3 solution: Python loop vs vectorized timing")
    timing_results = Exercise3Solution().run()
    section("Visualization: saving figures")
    plot_token_batch(data)
    plot_broadcasting(a, b, c)
    plot_timing(timing_results)
    print("\nModule MATH-002 finished cleanly: 5 scenarios, ELI5 walkthrough, "
          "3 exercise solutions, 3 figures - every check passed.")

if __name__ == "__main__":
    main()
