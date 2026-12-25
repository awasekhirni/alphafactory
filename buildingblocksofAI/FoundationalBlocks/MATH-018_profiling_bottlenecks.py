"""
MATH-018 - Profiling Python Code for Bottlenecks
================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained learning module for card MATH-018 ("Profiling Python Code
for Bottlenecks") of a 37-card AI curriculum. Run it with:

    python3 MATH-018_profiling_bottlenecks.py

It prints a guided, fully measured tour: wall-clock timing -> cProfile and
pstats -> line-level attribution -> an O(n^2) hot spot found, fixed and
re-profiled -> loop-vs-vectorized scaling -> tokens-per-second throughput ->
memory profiling -> the classic profiling pitfalls. Three figures are saved
under figures/ next to this file.

1. Concept Summary (ELI5)
-------------------------
Your program is a line of kids doing chores, and the whole line finishes only
when the slowest kid finishes. Profiling is a stopwatch for each kid: it tells
you exactly who is holding everyone up. This module shows how to hold the
stopwatch (time.perf_counter), how to get a report card for every helper in
the program (cProfile and pstats), and how to see who is hogging the toy box
(memory, with sys.getsizeof and tracemalloc). Once you know the slowest kid,
you help only that kid — helping a fast kid never speeds up the line. Measure
before you fix, and measure again after.

2. Use Cases
------------

Use case 1 — Diagnosing a slow training run
Training jobs slow down quietly: a script that used to finish in an hour now
takes four, and eyeballing the code finds nothing obviously wrong.
Coarse-to-fine profiling is the diagnostic. First, put time.perf_counter
calls at the boundaries of the major phases — data loading, forward pass,
backward pass, optimizer step — and print how long each phase took, which is
exactly what the module's TimingHarness automates with warm-up and best-of-N
repeats. Suppose the numbers reveal the model step takes 8 percent of each
iteration while data loading takes 91: the loop is data-starved, not
compute-starved, and no amount of model tuning will help. Second, drill into
the losing phase with cProfile: wrap a few steps in cProfile.Profile(),
build pstats.Stats from it, sort by cumulative time, and read the top rows.
Typically one helper dominates the table — a per-item string cleanup, a
membership test against a growing list, a JSON parse per row — and that row
is the hot spot. Third, fix it, re-profile, and confirm the phase share
dropped. The module runs this whole cycle on a small records pipeline with a
planted quadratic-time dedupe step, and the printed before/after tables show
how one row of a pstats table can explain hours of slowness. Amdahl's law
then sets expectations: making a 90 percent phase ten times faster speeds the
whole job up about 5.3x, while making an 8 percent phase infinitely fast
yields barely 1.09x.

Use case 2 — Optimizing the data-loading path
The classic production incident: the GPU sits at 30 percent utilization
because the CPU-side data loader cannot feed it fast enough. Phase timing
shows the symptom — per-step wall time is dominated by the fetch phase, not
the model phase — and profiling the loader shows the cause. cProfile usually
points at one hot helper: a tokenizer that walks a Python loop over every
character, a de-duplication step that tests membership against a growing
list instead of a set, or a counting step that re-scans the whole batch for
every word. Those are exactly the patterns fixed in this module: list
membership costs O(n) per test while set membership costs O(1), and a
per-element Python loop often becomes a list comprehension or a vectorized
NumPy expression. After the fix, re-measure end to end and report throughput
in tokens per second so the improvement shows up in the training log, not
only in a profiler table. The module's TokenThroughputScenario times the
data phase and the model phase of a miniature NumPy training loop, computes
tokens per second, and then profiles the combined loop to reveal the
tokenization helpers dominating the table — the same data-starved shape as
the production incident, at a scale that runs in milliseconds. The card's
structural remedy, overlapping data loading with compute, comes after the
hot helper itself is fast enough.

Use case 3 — Choosing between implementations with microbenchmarks
Before replacing a readable loop with a clever vectorized expression, measure
whether the rewrite actually pays. Microbenchmarking answers with a protocol
rather than an opinion: generate identical inputs from a fixed seed, warm up
once so imports and caches settle, run each variant several times, and
compare the best or median wall time per call. The module's
LoopVsVectorizedScenario applies that protocol to summing squares over 1,000
to 100,000 values, a pure-Python loop against NumPy's dot product. Both are
O(n) — the exponent does not change — but the measured constant factor is
often tens to hundreds of times at the larger sizes, and the printed table
plus the log-log figure make the widening gap visible. The same harness pattern
settles any implementation question: list versus set for membership, dict
versus list-of-pairs for lookups, comprehension versus map, chunked
processing versus one big array. Two cautions the module demonstrates live:
single-shot timings are noisy, with 10 to 40 percent run-to-run spread on a
busy two-core sandbox, which is why warm-up plus best-of-N is the default;
and regime matters — below roughly a thousand elements the fixed cost of
building a NumPy array can make the "fast" variant lose, so benchmark at the
sizes your workload actually uses. Numbers, not hunches, pick the
implementation.

Use case 4 — Reporting throughput in tokens per second
Throughput metrics make performance discussable. The card's training metric,
tokens per second, is computed as batch_size times sequence_length times steps
divided by elapsed wall time, and it condenses model size, batch shape, and
hardware into one number you can put in a log line. The module's
TokenThroughputScenario builds a miniature NumPy training loop — a
whitespace tokenizer, an integer encoder, and three small matrix multiplies
standing in for forward and backward passes — and reports tokens per second
for a five-step run. Because the sandbox is CPU-only, the absolute numbers
are not comparable to GPU training, but the bookkeeping is identical: count
the tokens you actually processed, divide by elapsed seconds measured with
time.perf_counter, warm up before measuring, and quote a median over
repeated runs rather than one lucky sample. The same discipline reports
generation speed for language models, rows per second for an ETL job, or
samples per second for a data loader. One subtlety the module demonstrates:
distinguish wall-clock time, which includes sleep and I/O wait, from
time.process_time, which counts only CPU burn. A loader thread blocked on
disk shows large wall time and near-zero CPU time; treating those numbers
interchangeably leads to optimizing the wrong component. When comparing
configurations — batch size, sequence length, dtype — change one knob at a
time and record the environment next to the number.

Use case 5 — Hunting memory blowups
Memory problems announce themselves as crashes (MemoryError, OOM-killed
processes) or as mysterious slowdowns when the system starts swapping. The
first question is always: which object is big? sys.getsizeof answers it
partially — it returns the shallow byte size of one object, so a list
reports its pointer table but not the objects inside it, a caveat the module
prints next to every row of its size table. tracemalloc answers it more
thoroughly: start it, run the suspicious code, and read current and peak
traced bytes, which attribute allocations as they happen and capture the
growth pattern rather than one snapshot. The module uses both tools. The
size table compares lists, tuples, dicts, sets, strings and NumPy arrays of
similar logical length, showing why a NumPy float64 array of 100,000 values
needs about 800 KB while an equivalent Python list of boxed floats traces to
roughly four times more. Exercise 3 contrasts two allocation patterns that
compute the same result — storing every intermediate frame versus reusing
one preallocated buffer — and tracemalloc reports a peak-memory gap of
roughly the number of live frames, the difference between a pipeline that
fits and one that dies. The fixes that follow are standard: preallocate,
reuse buffers, choose compact dtypes, process in chunks, and drop
references you no longer need.

Use case 6 — Comparing hardware or configuration options
Comparing hardware or configuration options only produces a decision if the
measurement protocol is held fixed. The card lists this as a core use case,
and the ground rules are: same data from the same seed, same warm-up state,
same number of steps, same machine, and the metric that matters end to end —
for training, tokens per second, not the microsecond cost of one helper
function. The module prints its environment header (Python and NumPy
versions, CPU count) for exactly this reason: a number without its
environment is an anecdote. The failure modes are easy to hit. Comparing a
cold-start run against a warm one mixes import time and cache effects into
the result — the card calls this "comparing timings across different
warm-up states". Comparing single runs lets scheduler noise pick the winner.
And measuring a component instead of the pipeline optimizes the wrong
target, which the EdgeCaseScenarios class demonstrates by speeding up a
sub-one-percent function and showing the total barely moves. The right
protocol looks like the module's TimingHarness: warm up, take several
samples, report the best or median with the run-to-run spread printed beside
it, and change exactly one knob at a time. When someone later asks why the
batch size was halved, the answer should be a dated table of
tokens-per-second measurements with variance, not a memory of how fast the
terminal felt that afternoon.

Use case 7 — Avoiding the traps that make measurements lie
Every tool in this module can lie when used casually, and the edge-case
demonstrations exist so you can recognize the symptoms in your own output.
cProfile instruments every Python function call, so code dominated by
millions of tiny calls can run an order of magnitude slower under the
profiler than in production — profile to find structure, then time without
the profiler to get honest numbers. Reusing one cProfile.Profile object
across measurements without resetting it accumulates statistics: call counts
double and the second table quietly mixes two runs, a trap the module
stages deliberately and then corrects with a fresh Profile per measurement.
Timing exactly once conflates warm-up with steady state — the first call may
pay import, allocation and cache costs — so warm up, take N samples, and
report the best or median with the spread printed beside it. Wall-clock time
counts sleep and disk waits; time.process_time counts only CPU; choosing
the wrong one mislabels an I/O-bound loader as cheap. Microbenchmarks at
the wrong size crown the wrong implementation. And optimizing a function
that owns two percent of the runtime cannot move the total, which is
Amdahl's law restated as an afternoon saved. The module ends each staged
trap with the measured numbers and the lesson they support, because a
pitfall you have watched misbehave once is far easier to avoid forever.

3. Assumptions
--------------
- Python 3.12 on Linux, CPU-only sandbox (2 cores, 4 GB RAM). No CUDA GPU is
  present, so the card's GPU tools (torch.profiler, kernel timelines) are
  covered conceptually only; CPU phase timing is the prerequisite skill.
- numpy 2.1.x and matplotlib 3.9.x (Agg, headless); nothing outside the
  standard library plus numpy/matplotlib is imported.
- The third-party line_profiler package is NOT installed, so line-level
  attribution is shown with per-statement perf_counter instrumentation.
- All timings are machine-dependent: measured values are printed and only
  robust relationships are asserted (after < before, set beats list at the
  largest size, buffer reuse beats storing every frame).
- Card interpretation: the training-loop workflow is implemented as a NumPy
  mini loop (tokenize -> encode -> matmul) that runs in milliseconds on CPU,
  so the saved time goes into the profiling cycle itself.

4. Source Datasets
------------------
All data is synthetic, generated in-code by this module, license CC0; there
is no network access at run time and no external dataset is used.
- Pipeline records (HotspotPipelineScenario.generate_records): 3000 rows of
  PipelineRecord(user_id: str, category: str, value: float), ~20% duplicated
  user ids, 12 categories, values ~ Normal(0, 1); numpy default_rng(42).
- Mini-training corpus (TokenThroughputScenario.build_corpus): 160 sentences
  of 64 words from a 512-word vocabulary ("w000".."w511"); default_rng(42).
- Exercise 1 corpus (Exercise1Solution.build_corpus): 600 sentences of 6-12
  words from a 120-word bank; numpy default_rng(42).
- Exercise 2 containers (Exercise2Solution.run): n unique ints via
  random.Random(42).sample(range(10*n), n), n in {100, 1000, 10000, 100000}.
set_seed() (random.seed(42), np.random.seed(42)) runs at import and in
main() and eli5_walkthrough(); generators take explicit seeds.

5. Working Code
---------------
Happy path:
- TimingResult / TimingHarness: wall-clock timing with time.perf_counter,
  warm-up, best-of-N, spread reporting (Part 1).
- FunctionStat / ProfileTable / CProfileRunner: programmatic cProfile +
  pstats, sorted by cumulative time, including the native print_stats
  output once (Part 2).
- HotspotPipelineScenario: records pipeline with a planted O(n^2) hot spot
  (list-membership dedupe); profile -> line-level reasoning -> fix with a
  set -> re-profile -> measured speedup, plus input validation (Part 3,
  figure 1).
- LoopVsVectorizedScenario: pure-Python loop vs NumPy dot across sizes
  (Part 4, figure 2).
- TokenThroughputScenario: phase timing + tokens per second for a mini
  NumPy training loop, then cProfile of the whole loop (Part 5).
- MemoryProfilingScenario: sys.getsizeof size table + tracemalloc peaks for
  a Python list of boxed floats vs a NumPy array (Part 6).
Edge cases (EdgeCaseScenarios): timing once vs best-of-N; optimizing the
wrong (non-bottleneck) function; stale cProfile state between runs;
wall-clock vs CPU time; profiler overhead distortion; input validation
errors (TypeError / ValueError with informative messages).

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough() near the bottom of the file: it puts a stopwatch on
two toy chores, reads a tiny profiler report card, points at the biggest
row, helps only that kid, and re-times — narrated in plain language.

7. Visualization
----------------
Saved into figures/ next to this file (dpi=120, Agg backend):
- figures/MATH018_fig1_before_after_hotspot.png — cumulative time per top
  function, before vs after fixing the O(n^2) hot spot (grouped bars).
- figures/MATH018_fig2_loop_vs_vectorized_scaling.png — best time per call
  vs input size, pure-Python loop vs NumPy dot (log-log axes).
- figures/MATH018_fig3_list_vs_set_membership.png — membership-test time vs
  container size, list vs set (log-log axes).

8. Expected Outcomes
--------------------
Printed per part; timings are machine-dependent, relationships are robust:
- Part 1: single-shot samples vary (expect 10-40% spread); the first shot is
  usually slowest (warm-up); time.sleep(0.05) shows wall ~50 ms vs CPU ~0 ms.
- Part 2: the native pstats table prints; dedupe_slow dominates; the stale
  Profile demo shows call counts going 1 -> 2 when state is not reset; the
  chatty 50k-call function is several times slower under cProfile (expect
  roughly 3-20x distortion).
- Part 3: dedupe_slow owns ~85-95% of own-function cumulative time; the
  membership line takes ~90% of the instrumented loop; after the set fix the
  pipeline speeds up roughly 5-20x (measured, printed); the wrong-target
  demo moves the total by only ~1% (within noise); validation raises
  TypeError/ValueError with clear messages.
- Part 4: both variants scale linearly; at n=100,000 NumPy wins by tens to
  hundreds of times (800x measured on the build machine).
- Part 5: the data phase dominates the mini loop (data-starved); tokens per
  second on the order of 1e6 to 1e7 on this CPU (±20% between runs).
- Part 6: a list of 100k boxed floats traces ~3-4 MB peak vs ~0.8 MB for
  the NumPy array (expect a ~3-5x ratio).
- Exercises: Ex1 hotspot = count_frequencies_slow (~80%+ of own time),
  speedup roughly 20-80x, identical word counts (True printed); Ex2 set
  membership stays near 1e-7 s while list membership grows toward ~1e-3 s
  at n=100,000 (ratio ~10^3-10^4); Ex3 storing 40 frames of 256x256 float32
  traces ~10 MB peak vs well under 1 MB for buffer reuse (expect ~15-25x).
Exit code 0; total runtime typically under 30 s (hard cap 150 s).

9. Exercises
------------
Exercise 1 — Profile and fix a word-frequency pipeline.
  Task: run cProfile on the Exercise 1 corpus pipeline, identify the hot spot
  from the pstats table, replace it with a single-pass dict counter, and
  report before/after wall times plus a correctness check.
  Hints: sort by "cumulative"; words.count(w) is O(n) per call and there are
  ~120 unique words, so the total is O(unique x n); verify both versions
  return identical counts before trusting any speedup.

Exercise 2 — Microbenchmark data-structure choices.
  Task: measure "target in container" for list vs set at sizes 10^2..10^5,
  report best-of-N per size, and read the scaling curve.
  Hints: fix the seed so the target is reproducible; warm up before timing;
  expect list time to grow roughly linearly with n while set time stays flat.

Exercise 3 — Compare allocation patterns with tracemalloc.
  Task: measure peak traced memory for (a) storing all 40 intermediate
  256x256 float32 frames versus (b) accumulating into one preallocated
  buffer with a reusable scratch array.
  Hints: tracemalloc.start()/stop() around each pattern; read
  get_traced_memory()[1] for the peak; both patterns must agree numerically
  (np.allclose) while their peaks differ by roughly the frame count.

10. Exercise Solutions
----------------------
Implemented in this same file as runnable dataclass classes, per the guide:
Exercise1Solution, Exercise2Solution, Exercise3Solution. main() executes
all three and saves figure 3 from the Exercise 2 measurements.
"""

# .
# Purpose: learning module for card MATH-018 "Profiling Python Code for
# Bottlenecks" of the 37-card AI curriculum: wall-clock timing, cProfile +
# pstats, line-level attribution, memory profiling (sys.getsizeof,
# tracemalloc), tokens-per-second throughput, and the classic profiling
# pitfalls — each demonstrated with live measurements.

from __future__ import annotations

import cProfile
import os
import pstats
import random
import statistics
import sys
import time
import tracemalloc
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set BEFORE importing pyplot

import matplotlib.pyplot as plt
import numpy as np

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
MODULE_TAG = Path(__file__).stem  # matches the location column of own functions

def set_seed(seed: int = SEED) -> None:
    """Fix every random source the module uses so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)

set_seed()

def section(title: str) -> None:
    """Print a loud section header so long console output stays navigable."""
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)

@dataclass
class TimingResult:
    """Wall-clock samples of one callable, taken after a warm-up run.

    "best" (the minimum) is the cleanest signal for tiny workloads because
    scheduler noise only ever adds time; the median is the safer summary for
    long, noisy ones. spread_pct is the noise gauge.
    """

    label: str
    samples: list[float]
    warmup: int = 0

    @property
    def best(self) -> float:
        return min(self.samples)

    @property
    def median(self) -> float:
        return statistics.median(self.samples)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.samples)

    @property
    def spread_pct(self) -> float:
        if not self.samples or self.median == 0:
            return 0.0
        return 100.0 * (max(self.samples) - min(self.samples)) / abs(self.median)

class TimingHarness:
    """Best-of-N wall-clock timer built on time.perf_counter.

    perf_counter is the right stopwatch for elapsed time: monotonic and the
    highest-resolution clock Python exposes, unaffected by system clock
    adjustments. The card's best practices (warm up first, use multiple
    runs, report medians) are baked in as defaults.
    """

    def measure(self, label: str, func: Callable[[], object], *,
                repeats: int = 5, warmup: int = 1, quiet: bool = False) -> TimingResult:
        if warmup:
            for _ in range(warmup):
                func()  # pay imports/allocator/caches outside the measurement
        samples: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            func()
            samples.append(time.perf_counter() - t0)
        result = TimingResult(label, samples, warmup)
        if not quiet:
            print(f"  {label:<46} best {result.best * 1000:9.3f} ms | "
                  f"median {result.median * 1000:9.3f} ms | "
                  f"spread {result.spread_pct:6.1f}%")
        return result

@dataclass
class FunctionStat:
    """One row of a pstats table.

    tottime = time in the function itself, excluding sub-calls; cumtime =
    time including all sub-calls. Sorting by cumtime answers "which function
    owns the pipeline", which is the bottleneck question.
    """

    ncalls: int
    tottime: float
    cumtime: float
    name: str
    location: str

    @property
    def display(self) -> str:
        return self.name if len(self.name) <= 34 else self.name[:31] + "..."

@dataclass
class ProfileTable:
    """A parsed pstats table: the data code can reason over, not just read."""

    label: str
    total_time: float
    rows: list[FunctionStat]

    def print(self, limit: int = 6) -> None:
        print(f"\n  pstats table for: {self.label} "
              f"(total {self.total_time:.4f}s, sorted by cumulative)")
        print(f"  {'ncalls':>8}  {'tottime':>9}  {'cumtime':>9}  function")
        for row in self.rows[:limit]:
            print(f"  {row.ncalls:>8}  {row.tottime:>9.5f}  {row.cumtime:>9.5f}  "
                  f"{row.display}  [{row.location}]")

class CProfileRunner:
    """Programmatic cProfile + pstats front-end (no shell, no -m cProfile).

    A FRESH cProfile.Profile is created per measurement so state never leaks
    between runs — the exact bug staged in EdgeCaseScenarios.stale_profile_state.
    """

    def run(self, label: str, func: Callable[[], object], *, top: int = 6,
            use_pstats_printer: bool = False) -> ProfileTable:
        profile = cProfile.Profile()
        profile.enable()
        func()
        profile.disable()
        stats = pstats.Stats(profile)
        if use_pstats_printer:
            # The canonical tool output, identical in spirit to
            # `python -m cProfile -s cumtime script.py`; shown once for
            # authenticity, then parsed into ProfileTable rows below.
            stats.sort_stats("cumulative").print_stats(top)
        table = self._to_table(label, stats)
        table.print(top)
        return table

    @staticmethod
    def _to_table(label: str, stats: pstats.Stats) -> ProfileTable:
        # stats.stats maps (file, line, name) -> (primitive_calls, calls,
        # tottime, cumtime, callers); we keep total calls for display.
        rows = [
            FunctionStat(int(nc), float(tt), float(ct), name, f"{Path(fn).name}:{ln}")
            for (fn, ln, name), (_cc, nc, tt, ct, _callers) in stats.stats.items()
        ]
        rows.sort(key=lambda r: r.cumtime, reverse=True)
        return ProfileTable(label, float(stats.total_tt), rows)

    @staticmethod
    def own_function_share(table: ProfileTable, module_tag: str,
                           skip_wrappers: tuple[str, ...] = ("run", "main")
                           ) -> tuple[FunctionStat, float]:
        """Hottest own-module function and its share of total time.

        Entry-point wrappers are skipped: their cumtime equals the whole run
        and would always win, hiding the real hot spot.
        """
        own = [r for r in table.rows
               if module_tag in r.location and r.name not in skip_wrappers]
        hottest = max(own, key=lambda r: r.cumtime)
        share = hottest.cumtime / table.total_time if table.total_time else 0.0
        return hottest, share

@dataclass
class PipelineRecord:
    user_id: str
    category: str
    value: float

class HotspotPipelineScenario:
    """Motivating example: a 3-phase pipeline with a planted O(n^2) hot spot.

    normalize and aggregate are honest O(n) steps. dedupe_slow tests
    membership against a growing LIST, so each of n records scans up to n
    earlier ids — the quadratic hot spot. dedupe_fast swaps the list for a
    set (O(1) average membership) and is the fix.
    """

    CATEGORIES = ("alpha", "beta", "gamma", "delta", "eps", "zeta",
                  "eta", "theta", "iota", "kappa", "lam", "mu")

    def __init__(self, n_records: int = 3000, seed: int = SEED) -> None:
        self.n_records = n_records
        self.seed = seed
        self.records = self.generate_records(n_records, seed)

    @classmethod
    def generate_records(cls, n: int, seed: int) -> list[PipelineRecord]:
        """Synthetic records with ~20% duplicate ids so dedupe matters."""
        rng = np.random.default_rng(seed)
        n_distinct = max(1, int(0.8 * n))  # drawing from 0.8n ids => duplicates
        ids = [f"u{int(v):06d}" for v in rng.integers(0, 1_000_000, n_distinct)]
        chosen = rng.integers(0, n_distinct, size=n)
        cats = rng.integers(0, len(cls.CATEGORIES), size=n)
        vals = rng.standard_normal(n)
        return [PipelineRecord(ids[c], cls.CATEGORIES[k], float(v))
                for c, k, v in zip(chosen, cats, vals)]

    @staticmethod
    def validate_records(records: object) -> None:
        """Fail fast with informative errors instead of silent wrong numbers."""
        if not isinstance(records, list):
            raise TypeError(f"records must be a list, got {type(records).__name__}")
        if not records:
            raise ValueError("records must not be empty — profile a real workload")
        for i, r in enumerate(records[:5]):  # cheap spot check is enough
            if not isinstance(r, PipelineRecord):
                raise TypeError(f"record {i} must be PipelineRecord, "
                                f"got {type(r).__name__}")

    @staticmethod
    def normalize(records: list[PipelineRecord]) -> list[PipelineRecord]:
        """O(n): round values, lowercase categories (an honest medium step)."""
        return [PipelineRecord(r.user_id, r.category.lower(), round(r.value, 3))
                for r in records]

    @staticmethod
    def dedupe_slow(records: list[PipelineRecord]) -> list[PipelineRecord]:
        """O(n^2): membership in a growing LIST scans every earlier id."""
        seen: list[str] = []
        out: list[PipelineRecord] = []
        for r in records:
            if r.user_id not in seen:  # hot line: O(len(seen)) per record
                seen.append(r.user_id)
                out.append(r)
        return out

    @staticmethod
    def dedupe_fast(records: list[PipelineRecord]) -> list[PipelineRecord]:
        """O(n): a set hashes ids, so membership is O(1) on average."""
        seen: set[str] = set()
        out: list[PipelineRecord] = []
        for r in records:
            if r.user_id not in seen:
                seen.add(r.user_id)
                out.append(r)
        return out

    @staticmethod
    def aggregate(records: list[PipelineRecord]) -> dict[str, float]:
        """O(n): per-category value totals (a deliberately small step)."""
        totals: dict[str, float] = {}
        for r in records:
            totals[r.category] = totals.get(r.category, 0.0) + r.value
        return totals

    @staticmethod
    def aggregate_fast(records: list[PipelineRecord]) -> dict[str, float]:
        """Micro-optimized aggregate (defaultdict) for the wrong-target demo."""
        totals: defaultdict[str, float] = defaultdict(float)
        for r in records:
            totals[r.category] += r.value
        return dict(totals)

    def run(self, dedupe_fn: Callable[[list[PipelineRecord]],
                                      list[PipelineRecord]] | None = None) -> dict:
        """Run the full pipeline with a pluggable dedupe step."""
        dedupe_fn = dedupe_fn or self.dedupe_slow
        self.validate_records(self.records)
        clean = dedupe_fn(self.normalize(self.records))
        return {"n_input": len(self.records), "n_unique": len(clean),
                "totals": self.aggregate(clean)}

    def line_level_reasoning(self, records: list[PipelineRecord] | None = None,
                             max_n: int = 1500) -> None:
        """Poor-man's line profiler: attribute loop time to its two statements.

        line_profiler is not installed here, so we time the two statements of
        dedupe_slow directly. Caveat shown live: the instrumentation itself
        adds two perf_counter calls per iteration, so absolute times inflate —
        the SHARES are the signal, exactly the caveat real line profilers carry.
        """
        records = (records or self.records)[:max_n]
        seen: list[str] = []
        t_check = 0.0
        t_append = 0.0
        for r in records:
            t0 = time.perf_counter()
            present = r.user_id in seen  # statement 1: the membership scan
            t1 = time.perf_counter()
            if not present:              # statement 2: bookkeeping appends
                seen.append(r.user_id)
            t2 = time.perf_counter()
            t_check += t1 - t0
            t_append += t2 - t1
        total = t_check + t_append
        share = 100.0 * t_check / total if total else 0.0
        print(f"  line-level attribution over {len(records)} records "
              f"(instrumented; trust the shares, not the absolute times):")
        print(f"    'user_id in seen' membership scan: {t_check:.4f}s "
              f"({share:.1f}% of the loop)")
        print(f"    'append' bookkeeping            : {t_append:.4f}s "
              f"({100.0 - share:.1f}% of the loop)")

    def demonstrate(self) -> dict:
        """The full profile -> reason -> fix -> re-profile cycle, measured."""
        runner = CProfileRunner()
        harness = TimingHarness()
        print(f"  Pipeline: {self.n_records} records, "
              f"{len({r.user_id for r in self.records})} distinct user ids.")

        def run_before() -> dict:
            return self.run(self.dedupe_slow)

        def run_after() -> dict:
            return self.run(self.dedupe_fast)

        print("\n  STEP 1 — profile the ORIGINAL pipeline (cProfile):")
        before_table = runner.run("pipeline with dedupe_slow", run_before)
        hotspot, share = CProfileRunner.own_function_share(
            before_table, MODULE_TAG, skip_wrappers=("run", "run_before"))
        print(f"  => hot spot: {hotspot.name} owns {100 * share:.1f}% of total "
              f"cumulative time ({hotspot.cumtime:.4f}s) — the target.")
        assert hotspot.name == "dedupe_slow", "the planted hot spot must dominate"

        print("\n  STEP 2 — wall time of the original (warm-up + best of 3):")
        before = harness.measure("pipeline BEFORE (list dedupe)", run_before,
                                 repeats=3)

        print("\n  STEP 3 — line-level reasoning inside the hot spot:")
        self.line_level_reasoning()

        print("\n  STEP 4 — apply the fix (set membership) and re-profile:")
        after_table = runner.run("pipeline with dedupe_fast", run_after)
        after = harness.measure("pipeline AFTER (set dedupe)", run_after,
                                repeats=5)

        speedup = before.best / after.best
        print(f"\n  STEP 5 — verdict: {before.best:.4f}s -> {after.best:.4f}s "
              f"=> measured speedup {speedup:.1f}x")
        amdahl = 1.0 / max(1e-9, 1.0 - share)  # bound if the hot phase became free
        print(f"  Amdahl upper bound for this fix: {amdahl:.1f}x; measured "
              f"{speedup:.1f}x — same ballpark, the fix delivered.")
        assert after.best < before.best and speedup > 2.0
        return {"before": before_table, "after": after_table,
                "before_s": before.best, "after_s": after.best,
                "speedup": speedup}

class LoopVsVectorizedScenario:
    """Size-by-size microbenchmark: pure-Python loop vs NumPy dot product."""

    SIZES = (1_000, 3_000, 10_000, 30_000, 100_000)

    @staticmethod
    def loop_sum_squares(values: list[float]) -> float:
        """Textbook per-element loop: O(n) work, one Python pass per element."""
        total = 0.0
        for x in values:
            total += x * x
        return total

    @staticmethod
    def numpy_sum_squares(arr: np.ndarray) -> float:
        """Same math as one vectorized C call: O(n) work, no Python loop."""
        return float(np.dot(arr, arr))

    def run(self) -> list[tuple[int, float, float, float]]:
        harness = TimingHarness()
        rows: list[tuple[int, float, float, float]] = []
        print(f"  {'size n':>9} | {'loop best (ms)':>14} | {'numpy best (ms)':>14} | "
              f"{'numpy speedup':>13}")
        for n in self.SIZES:
            rng = np.random.default_rng(SEED)  # same values for both variants
            arr = rng.standard_normal(n)
            values = arr.tolist()  # plain floats, so the loop is measured fairly
            loop = harness.measure(f"loop n={n}",
                                  lambda v=values: self.loop_sum_squares(v),
                                  repeats=3, quiet=True)
            vec = harness.measure(f"numpy n={n}",
                                  lambda a=arr: self.numpy_sum_squares(a),
                                  repeats=5, quiet=True)
            ratio = loop.best / vec.best
            rows.append((n, loop.best, vec.best, ratio))
            print(f"  {n:>9} | {loop.best * 1000:>14.3f} | {vec.best * 1000:>14.3f} | "
                  f"{ratio:>12.1f}x")
        assert rows[-1][1] > rows[-1][2], "NumPy must win at the largest size"
        print(f"\n  Both variants are O(n) — check the log-log slope in figure 2;")
        print(f"  vectorization buys the CONSTANT factor: {rows[-1][3]:.0f}x at "
              f"n={self.SIZES[-1]} here (tens to hundreds of x depending on CPU).")
        print("  The exponent change (O(n^2) -> O(n)) was the pipeline fix in Part 3;")
        print("  two different wins — read the slope AND the gap.")
        return rows

class TokenThroughputScenario:
    """Card workflow: measure tokens per second for a miniature training loop.

    A NumPy stand-in model (three small matmuls) keeps this CPU-only and
    millisecond-scale; the bookkeeping around it is exactly what you would
    wrap around a real training loop.
    """

    def __init__(self, *, batch_size: int = 32, seq_len: int = 64, steps: int = 5,
                 vocab_size: int = 512, seed: int = SEED) -> None:
        self.batch_size, self.seq_len, self.steps = batch_size, seq_len, steps
        self.vocab = [f"w{i:03d}" for i in range(vocab_size)]
        self.vocab_index = {w: i for i, w in enumerate(self.vocab)}
        self.sentences = self.build_corpus(batch_size * steps, seq_len,
                                           vocab_size, seed)
        self.w1 = np.random.default_rng(seed).standard_normal((seq_len, 64)) * 0.1
        self.w2 = np.random.default_rng(seed + 1).standard_normal(64) * 0.1

    @staticmethod
    def build_corpus(n_sentences: int, seq_len: int, vocab_size: int,
                     seed: int) -> list[str]:
        rng = np.random.default_rng(seed)
        words = [f"w{int(v):03d}" for v in
                 rng.integers(0, vocab_size, n_sentences * seq_len)]
        return [" ".join(words[i * seq_len:(i + 1) * seq_len])
                for i in range(n_sentences)]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Whitespace tokenizer — the kind of helper that hides hot spots."""
        return text.split()

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """Tokenize + map to integer ids: the 'data loading' phase."""
        batch: list[list[int]] = []
        for text in texts:
            batch.append([self.vocab_index[w] for w in self.tokenize(text)])
        return batch

    def model_step(self, batch_ids: list[list[int]]) -> float:
        """Forward + fake backward: three matmuls on crude id features."""
        x = np.zeros((len(batch_ids), self.seq_len))
        for i, ids in enumerate(batch_ids):
            x[i, :] = ids  # ids as features — a stand-in for real embeddings
        hidden = np.maximum(x @ self.w1, 0.0)  # "forward"
        loss = float((hidden @ self.w2).sum())
        grad_h = hidden * 0.5                 # "backward" (fake gradients)
        _ = x.T @ grad_h                      # weight-grad shaped matmul
        return loss

    def measure_phases(self) -> tuple[float, float]:
        """Coarse phase timing at section boundaries (the card's step 1)."""
        data_s = 0.0
        model_s = 0.0
        bs = self.batch_size
        for step in range(self.steps):
            texts = self.sentences[step * bs:(step + 1) * bs]
            t0 = time.perf_counter()
            batch_ids = self.encode_batch(texts)
            t1 = time.perf_counter()
            self.model_step(batch_ids)
            t2 = time.perf_counter()
            data_s += t1 - t0
            model_s += t2 - t1
        return data_s, model_s

    def _loop(self) -> None:
        """The whole training loop, uninstrumented (used for cProfile)."""
        bs = self.batch_size
        for step in range(self.steps):
            texts = self.sentences[step * bs:(step + 1) * bs]
            self.model_step(self.encode_batch(texts))

    def demonstrate(self) -> None:
        data_s, model_s = self.measure_phases()
        tokens = self.batch_size * self.seq_len * self.steps
        total = data_s + model_s
        tps = tokens / total if total else float("inf")
        print(f"  phase timing over {self.steps} steps "
              f"(batch {self.batch_size} x seq_len {self.seq_len}):")
        print(f"    data phase (tokenize + encode): {data_s * 1000:8.2f} ms "
              f"({100 * data_s / total:5.1f}%)")
        print(f"    model phase (3 matmuls)       : {model_s * 1000:8.2f} ms "
              f"({100 * model_s / total:5.1f}%)")
        print(f"  tokens/second = {tokens:,} tokens / {total:.4f}s = {tps:,.0f}")
        print("  (order of magnitude 1e6-1e7 on this CPU; treat ±20% as noise)")
        if data_s > model_s:
            print("  => data-starved: the loader, not the model, limits throughput —")
            print("     exactly the CPU-loader situation the card warns about.")
        table = CProfileRunner().run("mini training loop (5 steps)", self._loop,
                                     top=5)
        hottest, share = CProfileRunner.own_function_share(
            table, MODULE_TAG, skip_wrappers=("run", "main", "_loop", "demonstrate"))
        print(f"  => hottest own function under cProfile: {hottest.name} "
              f"({100 * share:.1f}% of total) — compare with the phase split above.")

@dataclass
class SizeRow:
    label: str
    nbytes: int
    note: str

class MemoryProfilingScenario:
    """Memory profiling basics: sys.getsizeof (shallow) + tracemalloc (peak)."""

    N_VALUES = 100_000

    @staticmethod
    def object_size_table() -> list[SizeRow]:
        rows = [
            SizeRow("empty list []", sys.getsizeof([]), "pointer table only"),
            SizeRow("list of 1000 ints", sys.getsizeof(list(range(1000))),
                    "SHALLOW: hides the ~750 non-cached int objects"),
            SizeRow("np.zeros(1000, float64)", sys.getsizeof(np.zeros(1000)),
                    "COMPLETE: raw float64 buffer, nothing hidden"),
            SizeRow("tuple of 1000 ints", sys.getsizeof(tuple(range(1000))),
                    "shallow (ints extra)"),
            SizeRow("str of 100 chars", sys.getsizeof("x" * 100), "complete"),
            SizeRow("dict of 100 pairs", sys.getsizeof({i: i for i in range(100)}),
                    "hash table only (keys/values extra)"),
            SizeRow("set of 100 ints", sys.getsizeof(set(range(100))),
                    "hash table only (ints extra)"),
        ]
        print(f"  {'object':<26} {'getsizeof':>10}  note")
        for r in rows:
            print(f"  {r.label:<26} {r.nbytes:>10}  {r.note}")
        print("  getsizeof is SHALLOW for containers: the list row above hides its")
        print("  elements. tracemalloc (below) sees the whole allocation story.")
        return rows

    @staticmethod
    def trace_peak(func: Callable[[], object], label: str) -> tuple[int, int]:
        """Run func under tracemalloc; return (current, peak) traced bytes.

        tracemalloc.stop() in a finally clause guarantees tracing state is
        reset between patterns — the memory analogue of a fresh Profile.
        """
        tracemalloc.start()
        try:
            func()
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        print(f"  {label:<44} current {current / 1e6:7.2f} MB | "
              f"peak {peak / 1e6:7.2f} MB")
        return current, peak

    def demonstrate(self) -> None:
        print("\n  tracemalloc: same 100,000 values, two containers:")

        def build_list() -> list[float]:
            out: list[float] = []
            for i in range(self.N_VALUES):
                out.append(float(i))
            return out

        def build_array() -> np.ndarray:
            return np.arange(self.N_VALUES, dtype=np.float64)

        _, peak_list = self.trace_peak(build_list, "A: list of boxed floats (append)")
        _, peak_arr = self.trace_peak(build_array, "B: np.float64 array")
        ratio = peak_list / peak_arr if peak_arr else float("inf")
        print(f"  => peak ratio list/array = {ratio:.1f}x (expect ~3-5x: every Python")
        print("     float is a ~24-byte heap object plus an 8-byte pointer, while")
        print("     float64 stores 8 raw bytes per value back to back).")
        assert peak_list > peak_arr

class EdgeCaseScenarios:
    """The card's pitfalls and limitations, staged with real measurements."""

    def __init__(self, seed: int = SEED) -> None:
        self.seed = seed

    def timing_once_noise(self) -> None:
        """Pitfall: timing exactly once (card: 'timings vary wildly')."""
        print("\n  Pitfall — timing exactly once. Eight single shots of the SAME")
        print("  workload (fast pipeline, n=2000):")
        pipeline = HotspotPipelineScenario(2000, self.seed)

        def workload() -> dict:
            return pipeline.run(HotspotPipelineScenario.dedupe_fast)

        shots: list[float] = []
        for k in range(8):
            t0 = time.perf_counter()
            workload()
            shots.append(time.perf_counter() - t0)
            print(f"    run {k + 1}: {shots[k] * 1000:8.3f} ms")
        rest = shots[1:]
        print(f"  first shot {shots[0] * 1000:.2f} ms vs median of the rest "
              f"{statistics.median(rest) * 1000:.2f} ms — the first call pays")
        print(f"  warm-up (imports, allocator, caches). Spread across shots: "
              f"{100 * (max(shots) - min(shots)) / statistics.median(shots):.1f}% "
              f"of the median.")
        best = TimingHarness().measure("same workload, warm-up + best of 5",
                                        workload, repeats=5)
        print(f"  => best-of-5 {best.best * 1000:.2f} ms is the honest steady-state")
        print("     number; warm up, take N samples, report best/median.")

    def wall_vs_cpu_time(self) -> None:
        """Pitfall: wall-clock time counts waits, CPU time does not."""
        print("\n  Pitfall — confusing wall time with CPU time:")
        wall0, cpu0 = time.perf_counter(), time.process_time()
        time.sleep(0.05)  # waiting burns no CPU
        wall1, cpu1 = time.perf_counter(), time.process_time()
        print(f"    time.sleep(0.05): wall {(wall1 - wall0) * 1000:6.1f} ms | "
              f"cpu {(cpu1 - cpu0) * 1000:6.1f} ms   (waiting is free for the CPU)")
        wall0, cpu0 = time.perf_counter(), time.process_time()
        total = 0.0
        for i in range(2_000_000):  # a busy loop pays in both clocks
            total += i
        wall1, cpu1 = time.perf_counter(), time.process_time()
        print(f"    busy loop:        wall {(wall1 - wall0) * 1000:6.1f} ms | "
              f"cpu {(cpu1 - cpu0) * 1000:6.1f} ms   (compute pays in both)")
        print("    => an I/O-bound loader shows big wall / small CPU: fix the WAIT")
        print("       (caching, prefetch, overlap), not the arithmetic.")

    def stale_profile_state(self) -> None:
        """Pitfall: reusing one cProfile.Profile without resetting it."""
        print("\n  Pitfall — forgetting to reset profiler state between runs:")
        pipeline = HotspotPipelineScenario(1500, self.seed)

        def workload() -> dict:
            return pipeline.run(HotspotPipelineScenario.dedupe_fast)

        def run_calls(profile: cProfile.Profile) -> int:
            stats = pstats.Stats(profile)
            return sum(int(v[1]) for k, v in stats.stats.items() if "run" == k[2])

        shared = cProfile.Profile()
        shared.enable()
        workload()
        shared.disable()
        first = run_calls(shared)
        # The classic mistake: measure something else with the SAME Profile...
        shared.enable()
        workload()
        shared.disable()  # ...without creating a fresh one in between
        second = run_calls(shared)
        print(f"    after run #1 the profiler credits 'run' with {first} call")
        print(f"    after re-using the same Profile: {second} calls — both runs are")
        print("    MERGED; any per-run share computed from this table is wrong.")
        fresh = cProfile.Profile()  # the fix: fresh state per measurement
        fresh.enable()
        workload()
        fresh.disable()
        print(f"    fresh Profile for the next measurement: {run_calls(fresh)} call — "
              f"correct. (CProfileRunner does this for every run.)")

    def profiler_overhead(self) -> None:
        """Pitfall: comparing timings taken UNDER the profiler with production."""
        print("\n  Pitfall — profiler overhead distortion:")
        data = np.random.default_rng(self.seed).random(50_000).tolist()

        def chatty_sum(values: list[float]) -> float:
            def add(a: float, b: float) -> float:
                return a + b
            total = 0.0
            for v in values:  # one Python call per element: 50,000 calls
                total = add(total, v)
            return total

        bare = TimingHarness().measure("chatty_sum, bare perf_counter",
                                       lambda: chatty_sum(data), repeats=3)
        profile = cProfile.Profile()
        profile.enable()
        chatty_sum(data)
        profile.disable()
        under = pstats.Stats(profile).total_tt
        factor = under / bare.best if bare.best else float("inf")
        print(f"    under cProfile: {under * 1000:.1f} ms -> distortion {factor:.1f}x")
        print("    => cProfile pays ~1 microsecond per instrumented call, so code")
        print("       made of millions of tiny calls is hit hardest. Profile to FIND")
        print("       the hot spot; re-time WITHOUT the profiler to report numbers.")

    def wrong_target_optimization(self) -> None:
        """Pitfall: optimizing a function that is not the bottleneck (Amdahl)."""
        print("\n  Pitfall — optimizing the wrong component:")
        records = HotspotPipelineScenario(1200, self.seed).records

        def total_with(agg_fn: Callable[[list[PipelineRecord]], dict]) -> dict:
            stage = HotspotPipelineScenario.dedupe_slow(
                HotspotPipelineScenario.normalize(records))
            return agg_fn(stage)

        harness = TimingHarness()
        slow_total = harness.measure("total with original aggregate",
                                      lambda: total_with(
                                          HotspotPipelineScenario.aggregate),
                                      repeats=3)
        fast_total = harness.measure("total with 'optimized' aggregate",
                                      lambda: total_with(
                                          HotspotPipelineScenario.aggregate_fast),
                                      repeats=3)
        stage = HotspotPipelineScenario.dedupe_slow(
            HotspotPipelineScenario.normalize(records))
        agg_old = harness.measure("aggregate alone (dict.get)",
                                  lambda: HotspotPipelineScenario.aggregate(stage),
                                  repeats=5)
        agg_new = harness.measure("aggregate alone (defaultdict)",
                                  lambda: HotspotPipelineScenario.aggregate_fast(stage),
                                  repeats=5)
        local = agg_old.best / agg_new.best if agg_new.best else float("inf")
        f = agg_old.best / slow_total.best  # share owned by the optimized part
        amdahl = 1.0 / ((1.0 - f) + f / local) if local > 0 else float("inf")
        measured = slow_total.best / fast_total.best
        print(f"  aggregate owns {100 * f:.1f}% of the total; local speedup of the")
        print(f"  rewrite: {local:.2f}x. Amdahl predicts total speedup "
              f"{amdahl:.3f}x; measured {measured:.3f}x.")
        print("  => the total barely moves (inside run-to-run noise). The")
        print("     profiler's table from Part 3 said dedupe_slow owns ~90% — the")
        print("     same effort spent there bought ~10x. Measure BEFORE optimizing.")

    def input_validation(self) -> None:
        print("\n  Input validation (informative errors beat silent wrong numbers):")
        cases = [("records = 'data.csv'", "data.csv"),
                 ("records = []", []),
                 ("records = [('u1', 'alpha', 0.5)]", [("u1", "alpha", 0.5)])]
        for label, bad in cases:
            try:
                HotspotPipelineScenario.validate_records(bad)
            except (TypeError, ValueError) as exc:
                print(f"    {label:<40} -> {type(exc).__name__}: {exc}")

def eli5_walkthrough() -> None:
    """Plain-language tour: stopwatch, report card, find the slow kid, help them."""
    set_seed()
    section("ELI5 Walkthrough — the stopwatch and the report card")
    print("Imagine three chores in a line: fold socks, stack plates, carry toys.")
    print("The line only moves as fast as the slowest kid. First, a stopwatch")
    print("(time.perf_counter) on each chore:\n")

    def fold_socks() -> int:  # the fast kid
        return sum(range(100_000))

    def carry_toys_slow() -> float:  # the slow kid: one toy per trip
        total = 0.0
        for i in range(2_000_000):
            total += i
        return total

    def carry_toys_fast() -> float:  # after helping the slow kid
        return float(sum(range(2_000_000)))

    harness = TimingHarness()
    harness.measure("fold_socks (sum of 100k)", fold_socks, repeats=3)
    slow = harness.measure("carry toys, one per trip (loop)", carry_toys_slow,
                           repeats=3)

    print("\nNow the report card (cProfile) for the whole morning:")
    CProfileRunner().run("morning chores",
                         lambda: (fold_socks(), carry_toys_slow()), top=5)
    print("The biggest row IS the slow kid: carry_toys_slow. So we help only")
    print("that kid — carry all the toys in one trip (the built-in sum):\n")
    fast = harness.measure("carry toys, one big trip (sum)", carry_toys_fast,
                           repeats=3)
    print(f"The slow kid went from {slow.best * 1000:.1f} ms to "
          f"{fast.best * 1000:.1f} ms ({slow.best / fast.best:.0f}x faster).")
    print("Measure -> find the biggest row -> help that one -> measure again.")
    print("That is the whole game; everything else is just bigger chores.")

def _save(fig: plt.Figure, path: Path) -> None:
    """Save a figure (dpi=120) and report the path; never call plt.show()."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  Saved figure: {path}")

def save_before_after_figure(result: dict, path: Path) -> None:
    """Figure 1: cumulative time per top function, before vs after the fix."""
    before: ProfileTable = result["before"]
    after: ProfileTable = result["after"]
    order: list[str] = []  # union of each table's top rows, before first
    for table in (before, after):
        for row in table.rows[:5]:
            if row.display not in order:
                order.append(row.display)
    before_map = {r.display: r.cumtime for r in before.rows}
    after_map = {r.display: r.cumtime for r in after.rows}
    y = np.arange(len(order))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9.5, 6), constrained_layout=True)
    b1 = ax.barh(y - h / 2, [before_map.get(n, 0.0) for n in order], h,
                 color="#c0504d",
                 label=f"before, list dedupe ({result['before_s'] * 1000:.0f} ms)")
    b2 = ax.barh(y + h / 2, [after_map.get(n, 0.0) for n in order], h,
                 color="#4f81bd",
                 label=f"after, set dedupe ({result['after_s'] * 1000:.0f} ms)")
    ax.set_yticks(y, labels=order)
    ax.invert_yaxis()  # read top-down, biggest before-row first
    ax.set_xlabel("cumulative time under cProfile (s)")
    ax.set_ylabel("function (top rows of each pstats table)")
    ax.set_title("Hot spot before vs after the set-membership fix "
                 f"(measured speedup {result['speedup']:.1f}x)")
    ax.grid(axis="x", alpha=0.3)
    fig.legend(handles=[b1, b2], loc="outside lower center", ncol=2)
    _save(fig, path)

def save_scaling_figure(series: list[tuple[str, list[float], list[float], str]],
                        title: str, path: Path, annotation: str = "") -> None:
    """Shared log-log time-vs-size plot (figures 2 and 3).

    Each series entry is (label, sizes, times, color). Log-log axes turn
    polynomial scaling into straight lines, so the SLOPE shows the exponent
    and the GAP shows the constant factor.
    """
    fig, ax = plt.subplots(figsize=(8.5, 6), constrained_layout=True)
    for label, sizes, times, color in series:
        ax.plot(sizes, times, marker="o", linewidth=2, color=color, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("input size n (elements, log scale)")
    ax.set_ylabel("best wall time per call (s, log scale)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    if annotation:
        ax.text(0.03, 0.95, annotation, transform=ax.transAxes, va="top",
                fontsize=9, bbox=dict(facecolor="white", alpha=0.75))
    fig.legend(loc="outside lower center", ncol=2)
    _save(fig, path)

@dataclass
class Exercise1Solution:
    """Exercise 1: profile a word-frequency pipeline, identify and fix the hot spot."""

    n_sentences: int = 600
    seed: int = SEED

    def build_corpus(self) -> list[str]:
        rng = np.random.default_rng(self.seed)
        bank = [f"word{i:03d}" for i in range(120)]
        out: list[str] = []
        for k in rng.integers(6, 13, size=self.n_sentences):
            idx = rng.integers(0, len(bank), size=int(k))
            out.append(" ".join(bank[i] for i in idx))
        return out

    @staticmethod
    def tokenize(texts: list[str]) -> list[str]:
        words: list[str] = []
        for text in texts:
            words.extend(text.split())
        return words

    @staticmethod
    def count_frequencies_slow(words: list[str]) -> dict[str, int]:
        """Planted hot spot: words.count(w) rescans the whole list per word."""
        return {w: words.count(w) for w in sorted(set(words))}

    @staticmethod
    def count_frequencies_fast(words: list[str]) -> dict[str, int]:
        """Single pass: one dict lookup and increment per token."""
        counts: dict[str, int] = {}
        for w in words:
            counts[w] = counts.get(w, 0) + 1
        return counts

    def run(self) -> None:
        set_seed()
        corpus = self.build_corpus()
        words = self.tokenize(corpus)
        print(f"  corpus: {len(corpus)} sentences, {len(words)} tokens, "
              f"{len(set(words))} unique words")
        runner = CProfileRunner()
        harness = TimingHarness()

        def slow_pipeline() -> dict[str, int]:
            return self.count_frequencies_slow(self.tokenize(corpus))

        before_table = runner.run("exercise 1 pipeline BEFORE", slow_pipeline,
                                  top=5)
        hotspot, share = CProfileRunner.own_function_share(
            before_table, MODULE_TAG, skip_wrappers=("run", "main", "slow_pipeline"))
        print(f"  => hot spot read from the table: {hotspot.name} "
              f"({100 * share:.1f}% of total cumulative time)")
        assert hotspot.name == "count_frequencies_slow"
        before = harness.measure("BEFORE: count via list.count",
                                 lambda: self.count_frequencies_slow(words),
                                 repeats=3)
        after = harness.measure("AFTER: single-pass dict counter",
                                lambda: self.count_frequencies_fast(words),
                                repeats=5)
        speedup = before.best / after.best
        same = self.count_frequencies_slow(words) == \
            self.count_frequencies_fast(words)
        print(f"  => {before.best * 1000:.2f} ms -> {after.best * 1000:.2f} ms "
              f"(speedup {speedup:.0f}x); outputs identical: {same}")
        assert same, "an optimization must not change results"
        assert speedup > 3.0

@dataclass
class Exercise2Solution:
    """Exercise 2: microbenchmark list vs set membership at 10^2..10^5."""

    sizes: tuple[int, ...] = (100, 1_000, 10_000, 100_000)
    seed: int = SEED

    def run(self) -> list[tuple[int, float, float, float]]:
        set_seed()
        rng = random.Random(self.seed)
        harness = TimingHarness()
        rows: list[tuple[int, float, float, float]] = []
        print(f"  {'size n':>9} | {'list best (ms)':>14} | {'set best (ms)':>14} | "
              f"{'set speedup':>11}")
        for n in self.sizes:
            values = rng.sample(range(10 * n), n)  # n unique ints, reproducible
            target = values[n // 2]                # a present, fixed target
            as_list, as_set = list(values), set(values)
            t_list = harness.measure(f"list membership n={n}",
                                     lambda: target in as_list, quiet=True)
            t_set = harness.measure(f"set membership n={n}",
                                    lambda: target in as_set, quiet=True)
            ratio = t_list.best / t_set.best if t_set.best else float("inf")
            rows.append((n, t_list.best, t_set.best, ratio))
            print(f"  {n:>9} | {t_list.best * 1000:>14.5f} | "
                  f"{t_set.best * 1000:>14.5f} | {ratio:>10.0f}x")
        print("\n  list membership grows ~linearly with n (an O(n) scan); set")
        print("  membership stays flat (an O(1) average hash lookup). At the")
        print(f"  largest size the measured gap is {rows[-1][3]:.0f}x — this is the")
        print("  same fix applied to the pipeline's dedupe in Part 3.")
        assert rows[-1][1] > rows[-1][2], "set must beat list at the largest size"
        return rows

@dataclass
class Exercise3Solution:
    """Exercise 3: tracemalloc on two allocation patterns, equal results."""

    n_frames: int = 40
    frame_shape: tuple[int, int] = (256, 256)
    seed: int = SEED

    def store_all_frames(self) -> np.ndarray:
        """Pattern A: keep every intermediate frame alive, sum at the end."""
        rng = np.random.default_rng(self.seed)
        frames = [rng.standard_normal(self.frame_shape, dtype=np.float32)
                  for _ in range(self.n_frames)]
        return np.sum(frames, axis=0)

    def reuse_one_buffer(self) -> np.ndarray:
        """Pattern B: one accumulator plus one reused scratch buffer."""
        rng = np.random.default_rng(self.seed)
        acc = np.zeros(self.frame_shape, dtype=np.float32)
        scratch = np.empty(self.frame_shape, dtype=np.float32)
        for _ in range(self.n_frames):
            rng.standard_normal(dtype=np.float32, out=scratch)  # fills scratch
            acc += scratch
        return acc

    def run(self) -> None:
        set_seed()
        agree = bool(np.allclose(self.store_all_frames(),
                                 self.reuse_one_buffer(), atol=1e-3))
        print(f"  both patterns compute the same result: {agree}")
        _, peak_a = MemoryProfilingScenario.trace_peak(
            self.store_all_frames, f"A: store all {self.n_frames} frames")
        _, peak_b = MemoryProfilingScenario.trace_peak(
            self.reuse_one_buffer, "B: reuse one buffer + scratch")
        ratio = peak_a / peak_b if peak_b else float("inf")
        print(f"  => peak ratio {ratio:.0f}x ({peak_a / 1e6:.1f} MB vs "
              f"{peak_b / 1e6:.2f} MB; expect roughly n_frames/2 ~ 15-25x).")
        print("  Same numbers, a fraction of the memory: preallocate and reuse")
        print("  buffers instead of retaining every intermediate.")
        assert agree and ratio > 5.0

def main() -> None:
    set_seed()
    section("MATH-018 — Profiling Python Code for Bottlenecks")
    print(f"  Python {sys.version.split()[0]} | numpy {np.__version__} | "
          f"matplotlib {matplotlib.__version__} | CPU cores: {os.cpu_count()}")
    print("  Every timing below is measured live on this machine; absolute")
    print("  values vary between runs, the relationships do not. Seed: 42.")

    section("Part 1 — Wall-clock timing with time.perf_counter")
    harness = TimingHarness()
    demo_values = np.random.default_rng(SEED).random(200_000).tolist()
    print("  Anatomy of one measurement (warm-up, then 5 timed samples):")
    res = harness.measure("loop-sum of squares over 200k floats",
                          lambda: LoopVsVectorizedScenario.loop_sum_squares(
                              demo_values),
                          repeats=5)
    print(f"  samples (s): {[round(s, 6) for s in res.samples]}")
    print("  best = min (least scheduler noise) — the number to compare;")
    print("  median = robust summary; spread% = the noise gauge.")

    edges = EdgeCaseScenarios()
    edges.timing_once_noise()
    edges.wall_vs_cpu_time()

    section("Part 2 — cProfile + pstats: the per-function report card")
    print("  Programmatic profiling: cProfile.Profile() around the work, then")
    print("  pstats.Stats(profile) sorted by cumulative time. First the native")
    print("  pstats output (what `python -m cProfile -s cumtime` prints):\n")
    demo_pipe = HotspotPipelineScenario(1000, SEED)

    def demo_workload() -> dict:
        return demo_pipe.run(HotspotPipelineScenario.dedupe_slow)

    CProfileRunner().run("demo pipeline (n=1000)", demo_workload, top=6,
                         use_pstats_printer=True)
    print("  Same data parsed into ProfileTable rows (what code reasons over):")
    print("  dedupe_slow dominates — that is the row to attack.")
    edges.stale_profile_state()
    edges.profiler_overhead()

    section("Part 3 — Profile, reason, fix, re-profile: a planted O(n^2) hot spot")
    scenario = HotspotPipelineScenario(3000, SEED)
    result = scenario.demonstrate()
    save_before_after_figure(
        result, FIGURES_DIR / "MATH018_fig1_before_after_hotspot.png")
    print("\n  Related trap — optimizing the WRONG function (measured):")
    edges.wrong_target_optimization()
    edges.input_validation()

    section("Part 4 — Loop vs vectorized NumPy across sizes")
    rows = LoopVsVectorizedScenario().run()
    save_scaling_figure(
        [("pure-Python loop (O(n) in Python bytecode)",
          [r[0] for r in rows], [r[1] for r in rows], "#c0504d"),
         ("NumPy dot product (O(n) in one C call)",
          [r[0] for r in rows], [r[2] for r in rows], "#4f81bd")],
        "Sum of squares: pure-Python loop vs NumPy (best-of-N per size)",
        FIGURES_DIR / "MATH018_fig2_loop_vs_vectorized_scaling.png",
        annotation="log-log: a straight line = O(n)\nparallel lines = same exponent, different constant")

    section("Part 5 — Throughput: tokens per second for a mini training loop")
    TokenThroughputScenario().demonstrate()

    section("Part 6 — Memory profiling: sys.getsizeof and tracemalloc")
    memory = MemoryProfilingScenario()
    memory.object_size_table()
    memory.demonstrate()

    eli5_walkthrough()

    section("Part 7 — Exercise solutions (runnable classes)")
    print("Exercise 1 — profile and fix a word-frequency pipeline:")
    Exercise1Solution().run()
    print("\nExercise 2 — microbenchmark list vs set membership:")
    mrows = Exercise2Solution().run()
    save_scaling_figure(
        [("list membership (O(n) scan)",
          [r[0] for r in mrows], [r[1] for r in mrows], "#c0504d"),
         ("set membership (O(1) hash lookup)",
          [r[0] for r in mrows], [r[2] for r in mrows], "#4f81bd")],
        "Membership test: list vs set (best of 5 per size)",
        FIGURES_DIR / "MATH018_fig3_list_vs_set_membership.png",
        annotation="flat line = O(1)\nrising straight line = O(n)")
    print("\nExercise 3 — tracemalloc on two allocation patterns:")
    Exercise3Solution().run()

    section("Recap — the workflow this module drilled")
    print("  1. Time phases with perf_counter (warm-up + best-of-N).")
    print("  2. cProfile the slow phase; read the table sorted by cumulative.")
    print("  3. Attribute to a line, fix the hot spot, verify results unchanged.")
    print("  4. Re-time WITHOUT the profiler; report the measured speedup.")
    print("  5. Report throughput (tokens/sec) and memory, not just microseconds.")
    print(f"\n  Figures saved under: {FIGURES_DIR}")

if __name__ == "__main__":
    main()
