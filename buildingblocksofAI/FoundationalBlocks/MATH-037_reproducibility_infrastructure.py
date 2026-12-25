"""
MATH-037: Reproducibility and Training Infrastructure for Small-Scale LLM Builders
===================================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 



    python3 MATH-037_reproducibility_infrastructure.py

it executes every scenario, the ELI5 walkthrough, the three exercise
solutions, and saves three figures. Every artifact it writes except the PNG
figures goes into a throwaway tempfile.TemporaryDirectory() sandbox, so a
rerun leaves the tree clean.

1. Concept Summary (ELI5)
------------------------
Reproducibility means: same code + same data + same config, then same results.
Imagine baking cookies with grandma: if you write down the recipe exactly (the
code and config), the flour brand and batch (the data version), and the oven
model (the hardware), anyone can bake the same cookies on another day. A
random seed is like agreeing on a starting page in a giant book of "random"
numbers: everyone who opens the book on page 42 reads off the same "random"
digits, and reading further without going back to page 42 gives different
digits. A checkpoint is like freezing half-mixed dough with a sticky note
that says exactly where you stopped, which page of the number book you were
on, and which recipe you were following. This module uses a tiny numpy
"language model" training loop to show how to write all of that down, so a
small-scale builder can prove a run, repeat it, resume it, and trust
comparisons between runs. That goal - matching within tolerance on comparable
hardware and software - is practical reproducibility; the rarely achievable
bitwise-across-platforms kind is only promised inside one process, which is
exactly what this module demonstrates and labels honestly.

2. Use Cases
------------
The card lists three headline use cases; this section expands them to seven,
each tied to the card's workflows, pitfalls, and evaluation criteria.

Use case 1 - Comparing two training runs with confidence.
When you tune a learning rate or swap an activation, you need to know whether
the new loss curve is genuinely better or just different because of luck. The
ExperimentRegistry in this module gives every run an identity: it serializes
the full configuration with sorted keys, hashes that canonical string with
SHA-256, and uses the first twelve hex characters as an experiment ID. Two
runs that truly share a configuration therefore share an ID, so a fair
comparison is a table lookup rather than a guess. The registry is
append-only: each line in the JSONL log records the config hash, a simulated
git-style commit hash, the data version, the tokenizer hash, and the final
metrics. Before you compare losses you consult the registry, and it warns you
when the two runs differ in any recorded field, including library versions.
The module demonstrates the failure mode it guards against: a single changed
field, such as learning rate 0.05 versus 0.06, produces a completely
different hash, while re-creating the same dictionary with keys inserted in
a different order produces the identical hash. That distinction - real
changes alter identity, cosmetic changes do not - is what makes cross-run
comparison trustworthy. In practice you keep this registry next to your
checkpoints so every number in a results table can be traced back to the
exact configuration that produced it, which is the first step toward
practical reproducibility.

Use case 2 - Sharing checkpoints that can be traced to their source run.
A checkpoint without provenance is a bag of numbers: nobody knows which code,
data, tokenizer, or hyperparameters produced it, so nobody can safely
fine-tune or evaluate it. The CheckpointManager in this module writes a JSON
checkpoint that contains the model weights, the optimizer state, the
data-loader position, and the RNG stream position, alongside a RunMetadata
record with the git-style commit hash, config hash, data version, tokenizer
hash, device, and seed. The checkpoint's identity is the SHA-256 digest of
its canonical serialized content, which makes it content-addressed: anyone
can recompute the digest and confirm the file was not corrupted or silently
edited. The module demonstrates a round trip in a temporary directory: a state
is saved, loaded, and verified, and the restored parameters are asserted
bit-for-bit equal to the originals. It then mutates a single weight by one
part in a billion - far smaller than any training update - and shows the
recomputed digest no longer matches, raising a CheckpointIntegrityError.
When you share a checkpoint with a colleague or upload it to a hub, you share
the digest as well, so the recipient can verify what they received. The
provenance record also answers the question every evaluator asks: which
tokenizer and which data split did this model see? Without those fields a
checkpoint cannot be traced to its run, which the card lists as a failure
signal.

Use case 3 - Debugging loss differences across hardware or library versions.
Your training loss was 0.412 on your laptop and 0.437 on the cluster, and you
need to know why before trusting either number. This module teaches the
checklist style of debugging such gaps. First, it demonstrates that bit-exact
equality is only promised inside one process on one machine: the same seeded
numpy loop reproduces bit-for-bit locally, but the card is explicit that even
identical seeds do not promise bitwise equality across PyTorch releases or
between CPU and GPU. Second, the LockfileValidator shows how library drift is
caught: a requirements list with loose ranges such as numpy>=1.26 is rejected,
an exactly pinned list passes, and a drift check compares locked versions
against the versions actually installed in an environment and reports every
mismatch. Third, the float-summation demonstration shows that even summing
the same numbers in a different order changes the last few digits, so
gradient reductions can differ across devices without any bug being present.
The practical workflow is therefore to compare runs within a tolerance
instead of demanding equality, to record library versions in the run
metadata, and to treat an unexplained loss gap as a metadata question first:
which field differs? The module prints a metadata-completeness check so a
missing tokenizer hash or data version is flagged before debugging time is
wasted on numerics.

Use case 4 - Interrupting and resuming long training runs.
A real training run can be hours long, and a preemption at step 30,000 should
not mean restarting from zero. The ResumeScenario in this module interrupts a
sixty-step run at step twenty-five and resumes it from a checkpoint, then
compares the stitched trajectory with an uninterrupted run. The checkpoint
that makes this work contains more than weights: it stores the optimizer
velocity, the data-loader epoch and offset, the shuffled index order, and the
exact state of the random bit generator. Because every stochastic decision is
captured, the resumed run is not approximately close to the uninterrupted
one - it is bit-for-bit identical, and the module asserts that equality. The
demonstration then shows what happens when the checkpoint is incomplete:
saving only the model weights, the classic pitfall named in the card, leaves
the loader and RNG state behind, and the resumed trajectory visibly diverges
from the uninterrupted reference. This is the concrete reason the card says
saving weights alone does not make a run resumable. In practice you test
resume behavior on a short run before launching the long one, exactly as the
evaluation criteria suggest: resume loss within tolerance is the acceptance
test, and a diverging resumed curve is the failure signal that your state
capture is incomplete. Distributed training adds rank-specific state that
must be gathered the same way, which is why the card lists it among its
limitations.

Use case 5 - Environment pinning for team onboarding and CI.
A teammate clones your repository, installs dependencies, and gets a loss
curve that does not match yours. The usual cause is not mystery but version
drift: loose ranges like pandas~=2.2 resolve to different builds on different
days. The LockfileValidator in this module encodes the discipline that
prevents this. It parses each requirement string, classifies it as exactly
pinned (numpy==2.1.3), loosely constrained (numpy>=1.26, ~=, or wildcard
forms), or malformed, and validates that a whole file passes only when every
line is an exact pin. Malformed lines raise ValueError with a message naming
the bad line, and non-string entries raise TypeError, so schema errors
surface at validation time rather than at install time. The drift checker
then compares the locked versions against the versions actually present in
an environment - the module reads its own real installed versions via
importlib.metadata and also tests a simulated drifted environment - and
reports every package whose installed version fails to match its pin. Wiring
this check into CI turns environment reproducibility from a hope into a
gate: a pull request that loosens a pin or introduces an unpinned dependency
fails validation before anyone trains with it. The lockfile strictness figure
in this module visualizes the same spectrum from unpinned to fully pinned,
and the module asserts the pass/fail verdict of each style rather than just
describing it.

Use case 6 - Detecting duplicate experiments before wasting compute.
Small teams rerun the same experiment far more often than they admit: two
people tune the same hyperparameter, or a script is relaunched with an
unchanged config after a cluster reboot. Because the ExperimentRegistry
derives its experiment ID from a hash of the canonical configuration, a rerun
with identical settings produces the identical ID, and the registry flags it
as a duplicate instead of silently appending a new entry. The module
demonstrates this live: it registers a seeded training run, registers a
second run with the same configuration, and shows the registry return the
existing record rather than a new one; it then changes one field, the learning
rate, and shows a new ID appear. The same mechanism gives you cheap
bookkeeping for sweeps - each point in the sweep is one hash - and protects
the integrity of a results table, because two rows can never accidentally
claim different outcomes for the same configuration. The content-addressing
idea carries over to checkpoints: two runs that produce identical states
produce identical digests, so the registry can deduplicate storage as well as
entries. The append-only JSONL log is deliberately boring: plain text, one
record per line, sorted keys, no wall-clock timestamps inside the hashed
fields, so the log itself is stable when replayed. Boring infrastructure is
what makes comparisons defensible.

Use case 7 - Seeding data loading for multi-worker training.
DataLoader workers that share one random seed produce a subtle bug: every
worker generates the same augmentations, the same shuffles, and effectively
the same data, which quietly shrinks your effective epoch. The
FailureModesScenario in this module simulates four workers and shows the
naive pattern first - each worker seeds a generator with the same base seed
and the first batches come out identical across workers, which the module
demonstrates and flags. The correct pattern gives each worker its own stream
derived from the base seed and the worker rank, for example a generator
seeded from [base_seed, worker_id], so workers are independent of each other
while the whole ensemble is still a pure function of the base seed. That last
property is what makes restarts and resumes faithful: after a crash, the same
base seed and worker offsets regenerate the same data without any coordinator
state. The module asserts both properties - distinct streams across workers,
identical streams on replay - because a seeding scheme that is deterministic
but collapsed is still wrong. The same per-stream discipline appears in the
main trainer, which keeps separate generator streams for weight initialization
and for shuffling, so changing one does not silently perturb the other.
Anyone moving from a single-process loop to multi-worker or distributed
loading should re-run this scenario first, and remember that distributed runs
add rank-specific state that must be gathered before a checkpoint is complete.

3. Assumptions
--------------
- Runtime: Python 3.12, Linux, CPU-only, offline. numpy, pandas, matplotlib,
  and scipy are installed; their versions are read at runtime via
  importlib.metadata and printed (only numpy and matplotlib are actually
  used for the math and the figures). torch is OPTIONAL: it is imported
  inside a try/except and the torch scenario prints "SKIPPED (torch
  unavailable)" when it is missing; no other section uses it.
- The card names safetensors, W&B/TensorBoard, TorchTitan, Olmo3, HSDP and
  Varlen FlashAttention3. This offline CPU sandbox cannot run them, so the
  module implements EDUCATIONAL SIMULATIONS in pure Python: JSON checkpoints
  instead of safetensors, an append-only JSONL registry instead of W&B, and a
  sha256-based simulated git commit hash instead of shelling out to git. The
  semantics being taught (content addressing, provenance, complete state
  capture) are preserved; the tools are stand-ins and are labelled as such.
- Bitwise vs practical reproducibility: bit-exact equality is demonstrated
  only within one process on one machine, the only place it is promised.
  The card's statement that PyTorch does not promise bitwise reproducibility
  across releases, platforms, or CPU vs GPU is repeated in the torch probe.
- MFU (Model FLOPs Utilization, a card key term) is measured as achieved
  FLOP/s divided by an ASSUMED 3.0 TFLOP/s peak for a laptop-class CPU -
  a teaching constant, not a measurement. The measured FLOP/s comes from
  actually timing the loop (rough 6 * params * samples analogue of the 6ND
  rule). Timing and MFU are volatile fields, deliberately excluded from
  every hash.
- Interpretation of the card's workflow "interrupt, resume, and compare the
  resumed loss trajectory within tolerance": the module asserts exact
  equality, because a complete state capture in one process makes the
  resumed run bit-identical - a strictly stronger result than the tolerance
  the card asks for. The weights-only pitfall run shows the divergence the
  card warns about.
- All synthetic data uses seed 42 (documented per dataset in section 4).
  No network access; no writes outside figures/ and TemporaryDirectory().

4. Source Datasets
------------------
- Synthetic regression dataset (the "training corpus" of the tiny model):
  origin: generated by this module in make_synthetic_dataset() (no download);
  license: generated by this module, CC0;
  seed: 42 via np.random.default_rng(42);
  size: 256 samples x 8 features;
  schema: X is a float64 array of shape (256, 8) with entries drawn from
  N(0, 1); a hidden weight vector w of length 8 drawn from N(0, 1.5^2);
  targets y = X @ w + 0.1 * N(0, 1) noise, float64 of shape (256,). The data
  stream depends only on the seed, so data_version is a sha256 of
  {n_samples, n_features, seed}.
- Synthetic tokenizer vocabulary: 64 string tokens "tok000".."tok063" built
  by synthetic_tokenizer(); license: generated by this module, CC0. Its
  sha256 is the tokenizer_hash carried in run metadata (a real project
  would hash the tokenizer model file; the card requires the field).
- Simulated requirement lists (unpinned / loose / mixed lockfiles): string
  constants defined in this file. The pinned lockfile is built from the REAL
  installed versions read via importlib.metadata, so the pin-drift check
  against this machine's environment is genuine, never fabricated.
- Every number this module prints comes from computation in this process.

5. Working Code
---------------
Definitions on first use: run metadata is the structured record of config,
code version, data version, hardware, and seeds for a run; checkpoint
provenance is the metadata linking a checkpoint to the run, tokenizer, data,
and configuration that produced it.
Happy path:
- TrainingConfig, TrainState, TrainResult, SeededDataLoader, TinyNumpyTrainer:
  a seeded numpy MLP training loop with separate RNG streams for weight
  initialization and for shuffling; two runs with the same config are
  bit-identical (asserted), a different seed is a different experiment.
- ConfigHashRegistryScenario: stable JSON (sorted keys), sha256 config
  hashes, experiment IDs, and an append-only JSONL ExperimentRegistry that
  returns the existing id for duplicate configs and rejects records missing
  provenance fields.
- CheckpointScenario: CheckpointManager saves/loads complete state (weights,
  optimizer velocity, loader position, RNG state) plus RunMetadata, content
  addressed by sha256; an identical rerun yields the identical digest, a
  tampered weight is rejected.
- ResumeScenario: interrupt at step 25 of 60, resume from the checkpoint, and
  verify the stitched trajectory is bit-identical to the uninterrupted run;
  the weights-only resume diverges (the card's pitfall).
- LockfileScenario: classify_requirement / validate_lockfile /
  check_pin_drift - loose ranges fail, exact pins pass, drifted installed
  versions are reported; malformed input raises TypeError/ValueError.
Edge cases (FailureModesScenario): the state-advance trap (seed once, call
the shared RNG twice); time-based seeds vs fixed seeds; float summation
non-associativity (left-to-right vs pairwise vs exact vs sorted order); dict
iteration-order instability cured by sorted-key serialization; per-worker
seeding (collapsed vs offset streams); TrainingConfig validation edges.
TorchDeterminismScenario: guarded torch probe.

6. ELI5 Code Walkthrough
------------------------
Run eli5_walkthrough() (or just run the module): it narrates seeds as
"pages in a book of random numbers", hashes as "fingerprints of a recipe",
and checkpoints as "frozen dough with a sticky note", computing each tiny
example live so every printed number is real.

7. Visualization
----------------
Saved into figures/ next to this file (dpi=120):
- figures/MATH037_fig1_seeded_vs_unseeded_divergence.png
- figures/MATH037_fig2_tamper_detection.png
- figures/MATH037_fig3_lockfile_strictness.png

8. Expected Outcomes
--------------------
Everything except wall-clock timing is deterministic for the fixed seeds
(42 and derived streams), so values re-print exactly on this machine.
- Scenario 1: two TrainingConfig() runs give max |lossA - lossB| = 0.0
  exactly and equal weight arrays (asserted); a model_seed=43 run differs
  (max gap > 0). Parameter count 161; the initial loss is O(10) because the
  synthetic targets have variance ~20, and the final loss is lower.
  Measured TFLOP/s and MFU are volatile and machine-dependent (tiny model,
  so MFU is far below 1% of the assumed peak).
- Scenario 2: after np.random.seed(42), two GlobalRngTrainer calls differ
  (max loss gap > 0, asserted); two time-based seeds differ and their runs
  are not bit-identical (printed, expected False); the toy float sum
  [1e16, 1.0, 1.0, -1e16] gives left-to-right 0.0 but exact fsum 2.0
  (asserted), while the 100k mixed-magnitude sums differ from fsum only in
  the last digits (small absolute differences ~1e-9..1e-5 are printed);
  raw json.dumps of two differently-ordered dicts differs but config_hash
  does not (asserted); naive per-worker seeding yields 4 identical batches
  (asserted) and [base_seed, worker_id] streams yield 4 distinct,
  replayable ones (asserted); the listed config edge values raise
  TypeError/ValueError.
- Scenario 3: identical configs hash identically regardless of key
  insertion order (asserted); an lr change of 0.01 changes the hash
  (asserted); the registry returns the existing id for a duplicate config
  and rejects a record missing data_version/tokenizer_hash with ValueError;
  the on-disk JSONL holds exactly 2 records; the metadata completeness check
  returns no missing fields for the full record and both missing fields for
  the stripped one.
- Scenario 4: the checkpoint round trip is bit-identical (asserted); an
  identical rerun produces the same sha256 digest (asserted); a seed-43 run
  produces a different one; a +1e-9 weight edit makes verification raise
  CheckpointIntegrityError; saving with incomplete metadata raises
  ValueError.
- Scenario 5: the stitched 60-step trajectory is bit-identical to the
  uninterrupted run (max gap prints 0.0, asserted); the weights-only resume
  diverges (gap > 0, asserted).
- Scenario 6: unpinned, loose, and mixed lockfiles all FAIL validation; the
  pinned list built from this machine's real versions PASSES; no drift
  against the real environment (asserted); exactly one drift (numpy) against
  the simulated bumped environment (asserted); the listed malformed inputs
  raise TypeError/ValueError.
- Torch probe: bit-equal tensors after re-seeding (asserted), or the line
  "SKIPPED (torch unavailable)".
- Exercises 1-3: each ends with its final assertion passing; the printed
  True/False values match the "expected" text next to them.
- Figures: the three files from section 7 exist under figures/ and are
  non-blank.

9. Exercises
------------
Exercise 1 - Make the training run bit-reproducible.
    GlobalRngTrainer draws its weight initialization from the shared global
    numpy RNG, so two calls return different losses even though the module
    seeded everything at import. Fix it so that two calls with the same seed
    return bit-identical losses and weights, WITHOUT reseeding the global
    RNG between calls and without changing the training math. Hint: build a
    private np.random.default_rng inside each call (a seed stream can be a
    list like [seed, 0]) and compare with np.array_equal, not approximation.
Exercise 2 - Build the config-hash registry with tamper detection.
    Register two runs with identical configs and confirm the registry
    returns the existing experiment id instead of appending a new record;
    then edit one stored config after the fact (change lr by 0.01) and prove
    the edit is detectable. Hint: store the config hash inside the record
    and recompute it with the same sorted-key canonicalization on readback.
Exercise 3 - Checkpoint round-trip with content-addressed verification.
    Save a complete training state, load it with a fresh manager, assert the
    restored weights are bit-identical and the stored digest verifies; then
    tamper with a single weight by 1e-9 and show verification fails. Hint:
    hash the canonical payload (state plus metadata), not the file wrapper,
    and remember that the loader position and RNG state belong in the
    payload for the checkpoint to be resumable.

10. Exercise Solutions
---------------------
The solutions are implemented in this same file as runnable classes, per the
curriculum convention: Exercise1Solution (private generator per call),
Exercise2Solution (append-only registry plus stored-hash tamper detection),
and Exercise3Solution (content-addressed checkpoint round-trip). Each one
runs inside main() and ends with the assertions described in section 8.
"""

# .
# MATH-037 is the final card of a 37-card AI curriculum; this single file is
# the complete deliverable for that card (structure per MODULE_GUIDE.md).

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import math
import random
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set BEFORE importing pyplot

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

try:  # torch is OPTIONAL; only the guarded probe below ever touches it
    import torch  # type: ignore[import-untyped]

    _TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on the environment
    torch = None  # type: ignore[assignment]
    _TORCH_AVAILABLE = False

# Fixed seeds at import (MODULE_GUIDE: also re-seeded in every entry point).
MODULE_SEED = 42
random.seed(MODULE_SEED)
np.random.seed(MODULE_SEED)

# Only the PNG figures persist; everything else lives in temp-dir sandboxes.
FIG_DIR = Path(__file__).resolve().parent / "figures"

# Simulated "repository" hashed into the fake git commit (never runs git).
CODE_MANIFEST: dict[str, str] = {
    "train_loop.py": "v1 seeded numpy trainer",
    "model.py": "v1 MLP with one tanh hidden layer",
    "data.py": "v1 synthetic dataset generator",
}


# ---------------------------------------------------------------------------
# Small shared helpers (DRY: used by scenarios, exercises, and figures)
# ---------------------------------------------------------------------------


def section(title: str) -> None:
    """Print a clear section header so long console output stays readable."""
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")


def reset_global_seeds(seed: int = MODULE_SEED) -> None:
    """Re-seed the global stdlib and numpy RNGs.

    Called at import and at the start of every entry point (scenarios,
    exercises, figures) so each section is independently reproducible and
    the order of sections cannot leak state into one another.
    """
    random.seed(seed)
    np.random.seed(seed)


def stable_json(obj: Any) -> str:
    """Deterministic JSON text: sorted keys, compact separators, exact floats.

    Sorted keys remove dict-iteration-order instability; repr-based float
    formatting round-trips float64 exactly, so the same content always
    serializes to the same bytes and back. This is the canonical form that
    every hash in the module is computed over.
    """

    def _default(value: Any) -> Any:
        if is_dataclass(value) and not isinstance(value, type):
            return asdict(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, (set, tuple)):
            return sorted(value) if isinstance(value, set) else list(value)
        raise TypeError(f"stable_json: unsupported type {type(value).__name__}")

    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=_default
    )


def sha256_hex(text: str) -> str:
    """Hex SHA-256 of a UTF-8 string.

    sha256 (not Python's builtin hash()) because the builtin is salted per
    interpreter process and would break cross-run comparisons.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_hash(config: Mapping[str, Any]) -> str:
    """Identity of a configuration: sha256 over its canonical JSON form."""
    if not isinstance(config, Mapping):
        raise TypeError(f"config must be a mapping, got {type(config).__name__}")
    return sha256_hex(stable_json(config))


def library_versions() -> dict[str, str]:
    """Real installed versions of the pinned set, read via importlib.metadata."""
    versions: dict[str, str] = {}
    for name in ("numpy", "pandas", "matplotlib", "scipy"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:  # pragma: no cover
            versions[name] = "not-installed"
    return versions


def simulate_git_commit(files: Mapping[str, str]) -> str:
    """Simulate a git commit hash: sha256 over a deterministic code manifest.

    Educational simulation only - the module never shells out to git and
    never touches the real repository.
    """
    return sha256_hex(stable_json({"files": dict(files)}))[:40]


def synthetic_tokenizer() -> list[str]:
    """A fake 64-token vocabulary standing in for a real tokenizer file."""
    return [f"tok{i:03d}" for i in range(64)]


TOKENIZER_HASH = sha256_hex(stable_json({"vocab": synthetic_tokenizer()}))


def make_synthetic_dataset(
    n_samples: int, n_features: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic regression corpus; a pure function of (n_samples, n_features, seed).

    X ~ N(0,1) of shape (n_samples, n_features); hidden weights w ~
    N(0, 1.5^2); targets y = X @ w + 0.1 * N(0,1). Generated by this module
    (CC0). Documented seed: 42 in every entry point.
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features))
    true_w = rng.standard_normal(n_features) * 1.5
    y = X @ true_w + 0.1 * rng.standard_normal(n_samples)
    return X, y


def data_version_of(config: TrainingConfig | Mapping[str, Any]) -> str:
    """Stable data version identifier: hash of the dataset-defining fields."""
    if isinstance(config, TrainingConfig):
        spec = {
            "n_samples": config.n_samples,
            "n_features": config.n_features,
            "seed": config.data_seed,
        }
    else:
        spec = {
            "n_samples": config["n_samples"],
            "n_features": config["n_features"],
            "seed": config["data_seed"],
        }
    return "synthetic-v1-" + sha256_hex(stable_json(spec))[:12]


REQUIRED_METADATA_FIELDS = (
    "git_commit",
    "config_hash",
    "data_version",
    "tokenizer_hash",
    "device",
    "driver",
    "seed",
    "checkpoint_step",
)


def validate_run_metadata(meta: Mapping[str, Any]) -> list[str]:
    """Return required run-metadata fields (card schema) that are missing/empty.

    The card's failure signals are 'checkpoint cannot be traced to a run'
    and 'missing data or tokenizer version'; this check surfaces them.
    """
    if not isinstance(meta, Mapping):
        raise TypeError(f"meta must be a mapping, got {type(meta).__name__}")
    return [field for field in REQUIRED_METADATA_FIELDS if meta.get(field) in (None, "")]


def model_flops_utilization(measured_tflops: float, peak_tflops: float = 3.0) -> float:
    """MFU: achieved FLOP/s divided by peak hardware FLOP/s (card key term).

    The default 3.0 TFLOP/s peak is an ASSUMED laptop-class CPU reference
    constant for teaching, not a measurement.
    """
    if peak_tflops <= 0:
        raise ValueError(f"peak_tflops must be positive, got {peak_tflops}")
    if measured_tflops < 0:
        raise ValueError(f"measured_tflops cannot be negative, got {measured_tflops}")
    return measured_tflops / peak_tflops


def _bump_patch(version: str) -> str:
    """Bump the last numeric component of a version string (for the drift demo)."""

    parts = version.split(".")
    try:
        parts[-1] = str(int(parts[-1]) + 1)
        return ".".join(parts)
    except ValueError:  # non-numeric tail (e.g. an rc suffix)
        return version + ".1"


# ---------------------------------------------------------------------------
# Training core: config, state, seeded loader, seeded trainer, broken trainer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrainingConfig:
    """Every knob of the tiny training run; the config IS the experiment identity.

    frozen=True plus full validation means a config is a small immutable
    value that can be hashed, logged, and compared safely.
    """

    data_seed: int = 42
    model_seed: int = 42
    steps: int = 60
    lr: float = 0.05
    momentum: float = 0.9
    hidden: int = 16
    n_samples: int = 256
    n_features: int = 8
    batch_size: int = 32

    def __post_init__(self) -> None:
        """Validate types and ranges with informative TypeError/ValueError."""
        int_fields = (
            "data_seed",
            "model_seed",
            "steps",
            "hidden",
            "n_samples",
            "n_features",
            "batch_size",
        )
        for field_name in int_fields:
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(
                    f"{field_name} must be an int, got {type(value).__name__}"
                )
        for field_name in ("lr", "momentum"):
            value = getattr(self, field_name)
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(
                    f"{field_name} must be a number, got {type(value).__name__}"
                )
        if not 1 <= self.steps <= 10000:
            raise ValueError(f"steps must be in 1..10000, got {self.steps}")
        if not 0.0 < self.lr <= 1.0:
            raise ValueError(f"lr must be in (0, 1], got {self.lr}")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {self.momentum}")
        if self.hidden < 1:
            raise ValueError(f"hidden must be >= 1, got {self.hidden}")
        if self.n_features < 1:
            raise ValueError(f"n_features must be >= 1, got {self.n_features}")
        if self.n_samples < 16:
            raise ValueError(f"n_samples must be >= 16, got {self.n_samples}")
        if not 1 <= self.batch_size <= self.n_samples:
            raise ValueError(
                f"batch_size must be in 1..{self.n_samples}, got {self.batch_size}"
            )
        if self.data_seed < 0 or self.model_seed < 0:
            raise ValueError("seeds must be non-negative")


@dataclass
class TrainState:
    """Complete training state - what a checkpoint must hold to be resumable.

    weights: parameter dict of the MLP; velocity: SGD-with-momentum state;
    loader: JSON-safe snapshot of the data-loader position (epoch, offset,
    current shuffle order, RNG state).
    """

    step: int
    weights: dict[str, Any]
    velocity: dict[str, Any]
    loader: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict (arrays become nested lists; floats stay floats)."""

        def enc(value: Any) -> Any:
            return value.tolist() if isinstance(value, np.ndarray) else value

        return {
            "step": int(self.step),
            "weights": {k: enc(v) for k, v in self.weights.items()},
            "velocity": {k: enc(v) for k, v in self.velocity.items()},
            "loader": self.loader,
        }


@dataclass
class TrainResult:
    """What one trainer.run() call produced."""

    losses: np.ndarray  # losses of the steps run in THIS call
    state: dict[str, Any]  # JSON-safe complete state at the end of the call
    steps_done: int


class SeededDataLoader:
    """Deterministic minibatch loader with a private RNG stream and position.

    The loader owns exactly the three pieces of state a checkpoint must
    capture for a resume to be faithful: the current shuffled order, the
    offset inside it, and the RNG position (so the NEXT shuffle matches the
    original run). A partial final batch is dropped at the epoch boundary.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, batch_size: int, seed: Any) -> None:
        if batch_size < 1 or batch_size > len(X):
            raise ValueError(f"batch_size must be in 1..{len(X)}, got {batch_size}")
        self._X = X
        self._y = y
        self.batch_size = int(batch_size)
        self._rng = np.random.default_rng(seed)
        self._order: Optional[np.ndarray] = None
        self._offset = 0
        self._epoch = 0

    def next_batch(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the next minibatch, reshuffling at epoch boundaries."""
        if self._order is None or self._offset + self.batch_size > self._order.size:
            self._order = self._rng.permutation(self._X.shape[0])
            self._offset = 0
            self._epoch += 1
        idx = self._order[self._offset : self._offset + self.batch_size]
        self._offset += self.batch_size
        return self._X[idx], self._y[idx]

    def snapshot(self) -> dict[str, Any]:
        """JSON-safe capture of epoch, offset, current order, and RNG state."""
        rng_state = self._rng.bit_generator.state
        return {
            "epoch": int(self._epoch),
            "offset": int(self._offset),
            "order": None if self._order is None else [int(i) for i in self._order],
            "rng_state": {
                "bit_generator": rng_state["bit_generator"],
                "state": {
                    "state": int(rng_state["state"]["state"]),
                    "inc": int(rng_state["state"]["inc"]),
                },
                "has_uint32": int(rng_state["has_uint32"]),
                "uinteger": int(rng_state["uinteger"]),
            },
        }

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        """Restore a snapshot() taken earlier (used when resuming a run)."""
        self._epoch = int(snapshot["epoch"])
        self._offset = int(snapshot["offset"])
        self._order = (
            None
            if snapshot["order"] is None
            else np.asarray(snapshot["order"], dtype=np.int64)
        )
        self._rng = np.random.default_rng(0)
        self._rng.bit_generator.state = dict(snapshot["rng_state"])


class TinyNumpyTrainer:
    """A tiny seeded numpy MLP trainer - the reproducible 'training loop'.

    RNG discipline (the heart of this card): two independent streams derived
    from the config, [model_seed, 0] for weight initialization and
    [model_seed, 1] for loader shuffling. Every stochastic decision is a pure
    function of TrainingConfig, so run() is bit-reproducible for a fixed
    config, and changing one stream never perturbs the other.
    """

    def __init__(self, config: TrainingConfig) -> None:
        self.cfg = config
        self.X, self.y = make_synthetic_dataset(
            config.n_samples, config.n_features, config.data_seed
        )

    def _init_weights(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Draw initial weights from the dedicated initialization stream."""
        rng = np.random.default_rng([self.cfg.model_seed, 0])
        h, d = self.cfg.hidden, self.cfg.n_features
        weights = {
            "w1": rng.normal(0.0, 0.5, size=(d, h)),
            "b1": np.zeros(h),
            "w2": rng.normal(0.0, 0.5, size=(h,)),
            "b2": 0.0,
        }
        velocity = {
            k: (np.zeros_like(v) if isinstance(v, np.ndarray) else 0.0)
            for k, v in weights.items()
        }
        return weights, velocity

    def _step(
        self,
        weights: dict[str, Any],
        velocity: dict[str, Any],
        xb: np.ndarray,
        yb: np.ndarray,
    ) -> tuple[dict[str, Any], dict[str, Any], float]:
        """One forward/backward pass plus an SGD-with-momentum update."""
        n = xb.shape[0]
        z1 = xb @ weights["w1"] + weights["b1"]
        a1 = np.tanh(z1)
        pred = a1 @ weights["w2"] + weights["b2"]
        err = pred - yb
        loss = float(np.mean(err**2))
        g_pred = (2.0 / n) * err
        grads = {
            "w2": a1.T @ g_pred,
            "b2": float(np.mean(g_pred)),
        }
        g_a1 = np.outer(g_pred, weights["w2"])
        g_z1 = g_a1 * (1.0 - a1 * a1)
        grads["w1"] = xb.T @ g_z1
        grads["b1"] = g_z1.mean(axis=0)
        new_weights: dict[str, Any] = {}
        new_velocity: dict[str, Any] = {}
        for key in ("w1", "b1", "w2", "b2"):
            vel = self.cfg.momentum * velocity[key] - self.cfg.lr * grads[key]
            new_velocity[key] = vel
            new_weights[key] = weights[key] + vel
        return new_weights, new_velocity, loss

    def run(
        self,
        resume: Optional[dict[str, Any]] = None,
        stop_after: Optional[int] = None,
        drop_loader_state: bool = False,
    ) -> TrainResult:
        """Train (or continue) the MLP; deterministic for a fixed config.

        resume: a state dict from a previous run (as stored in a checkpoint).
        stop_after: stop once this many TOTAL steps are done (interrupts).
        drop_loader_state: simulate the 'weights-only checkpoint' pitfall by
            ignoring the loader/RNG snapshot (teaching demo for Scenario 5).
        """
        cfg = self.cfg
        if resume is None:
            weights, velocity = self._init_weights()
            step = 0
        else:
            if not isinstance(resume, dict) or "weights" not in resume or "step" not in resume:
                raise ValueError(
                    "resume state must be a dict with 'weights' and 'step' "
                    "(see TrainState.to_dict())"
                )
            weights = {
                k: (np.asarray(v) if isinstance(v, list) else float(v))
                for k, v in resume["weights"].items()
            }
            velocity = {
                k: (np.asarray(v) if isinstance(v, list) else float(v))
                for k, v in resume["velocity"].items()
            }
            step = int(resume["step"])
        loader = SeededDataLoader(self.X, self.y, cfg.batch_size, seed=[cfg.model_seed, 1])
        if resume is not None and not drop_loader_state and resume.get("loader"):
            loader.restore(resume["loader"])
        end = cfg.steps if stop_after is None else min(int(stop_after), cfg.steps)
        if end < step:
            raise ValueError(f"stop_after={stop_after} is behind the resumed step {step}")
        losses: list[float] = []
        while step < end:
            xb, yb = loader.next_batch()
            weights, velocity, loss = self._step(weights, velocity, xb, yb)
            step += 1
            losses.append(loss)
        state = TrainState(
            step=step, weights=weights, velocity=velocity, loader=loader.snapshot()
        )
        return TrainResult(
            losses=np.asarray(losses, dtype=np.float64),
            state=state.to_dict(),
            steps_done=len(losses),
        )


class GlobalRngTrainer:
    """INTENTIONALLY BROKEN trainer (teaching artifact for the state-advance trap).

    It draws its weight initialization from the SHARED global numpy RNG
    (np.random), so seeding once and calling run_once() twice yields two
    different models. This is exactly the 'seeded once at import' bug the
    card warns about; Exercise 1 fixes it. The training math itself is
    shared (DRY) with the fixed version through full_batch_train().
    """

    def __init__(self, config: TrainingConfig) -> None:
        self.cfg = config
        self.X, self.y = make_synthetic_dataset(
            config.n_samples, config.n_features, config.data_seed
        )

    def run_once(self) -> tuple[np.ndarray, dict[str, Any]]:
        """Run the loop once, initializing from the shared global RNG (the bug)."""
        h, d = self.cfg.hidden, self.cfg.n_features
        weights = {
            "w1": np.random.normal(0.0, 0.5, size=(d, h)),
            "b1": np.zeros(h),
            "w2": np.random.normal(0.0, 0.5, size=(h,)),
            "b2": 0.0,
        }
        velocity = {
            k: (np.zeros_like(v) if isinstance(v, np.ndarray) else 0.0)
            for k, v in weights.items()
        }
        return self.full_batch_train(
            self.X, self.y, weights, velocity, self.cfg.steps, self.cfg.lr, self.cfg.momentum
        )

    @staticmethod
    def full_batch_train(
        X: np.ndarray,
        y: np.ndarray,
        weights: dict[str, Any],
        velocity: dict[str, Any],
        steps: int,
        lr: float,
        momentum: float,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Full-batch SGD with momentum; deterministic given the initial weights."""
        losses: list[float] = []
        for _ in range(steps):
            n = X.shape[0]
            z1 = X @ weights["w1"] + weights["b1"]
            a1 = np.tanh(z1)
            pred = a1 @ weights["w2"] + weights["b2"]
            err = pred - y
            losses.append(float(np.mean(err**2)))
            g_pred = (2.0 / n) * err
            grads = {"w2": a1.T @ g_pred, "b2": float(np.mean(g_pred))}
            g_a1 = np.outer(g_pred, weights["w2"])
            g_z1 = g_a1 * (1.0 - a1 * a1)
            grads["w1"] = X.T @ g_z1
            grads["b1"] = g_z1.mean(axis=0)
            for key in ("w1", "b1", "w2", "b2"):
                velocity[key] = momentum * velocity[key] - lr * grads[key]
                weights[key] = weights[key] + velocity[key]
        return np.asarray(losses, dtype=np.float64), weights


def _run_metrics(config: TrainingConfig) -> dict[str, Any]:
    """Deterministic summary metrics of a config's training run (for the registry)."""
    result = TinyNumpyTrainer(config).run()
    return {
        "final_loss": float(result.losses[-1]),
        "best_loss": float(np.min(result.losses)),
        "steps": int(config.steps),
    }


def _make_run_metadata(config: TrainingConfig, checkpoint_step: int) -> RunMetadata:
    """Assemble the card's run-metadata schema for a config (shared by scenarios)."""
    digest = config_hash(asdict(config))
    return RunMetadata(
        experiment_id="run_" + digest[:12],
        git_commit=simulate_git_commit(CODE_MANIFEST),
        config_hash=digest,
        data_version=data_version_of(config),
        tokenizer_hash=TOKENIZER_HASH,
        device="cpu",
        driver="simulated-driver-1.0",
        seed=config.model_seed,
        checkpoint_step=checkpoint_step,
        library_versions=library_versions(),
    )


# ---------------------------------------------------------------------------
# Run metadata, experiment registry, checkpoints
# ---------------------------------------------------------------------------


@dataclass
class RunMetadata:
    """The card's run-metadata schema: everything needed to reconstruct a run.

    Volatile fields (wall-clock timestamps, measured throughput) are
    deliberately absent so metadata can be hashed and compared across runs.
    """

    experiment_id: str
    git_commit: str
    config_hash: str
    data_version: str
    tokenizer_hash: str
    device: str
    driver: str
    seed: int
    checkpoint_step: int
    library_versions: dict[str, str]
    parallelism: str = "single-process"

    def to_dict(self) -> dict[str, Any]:
        """Plain dict form (used for JSON storage and hashing)."""
        return asdict(self)


@dataclass
class RunRecord:
    """One line of the experiment registry: a run's identity plus its metrics."""

    experiment_id: str
    config: dict[str, Any]
    config_hash: str
    git_commit: str
    data_version: str
    tokenizer_hash: str
    seed: int
    metrics: dict[str, Any]
    checkpoint_sha256: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Plain dict form written to the JSONL log."""
        return asdict(self)


class ExperimentRegistry:
    """Append-only JSONL experiment log keyed by SHA-256 config hashes.

    Records are never edited in place; tampering is detected later by
    recomputing the config hash of the stored config (Exercise 2).
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []

    def register(self, record: RunRecord) -> tuple[str, bool]:
        """Append a run; return (experiment_id, is_duplicate).

        Duplicate detection is the point: a rerun with an identical config
        hash returns the EXISTING id instead of creating a new experiment.
        Raises ValueError when provenance fields are missing - the card's
        'missing data or tokenizer version' failure signal.
        """
        payload = record.to_dict()
        missing = [
            field
            for field in ("git_commit", "config_hash", "data_version", "tokenizer_hash")
            if not payload.get(field)
        ]
        if missing:
            raise ValueError(
                f"run record is missing provenance fields: {', '.join(missing)}"
            )
        for existing in self._records:
            if existing["config_hash"] == record.config_hash:
                print(
                    f"  registry: config hash {record.config_hash[:12]}... already "
                    f"registered -> returning existing id {existing['experiment_id']}"
                )
                return existing["experiment_id"], True
        self._records.append(payload)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(stable_json(payload) + "\n")
        return record.experiment_id, False

    def read_back(self) -> list[dict[str, Any]]:
        """Parse the JSONL file from disk (proves the log persisted)."""
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]


class CheckpointIntegrityError(Exception):
    """Raised when a checkpoint's recomputed digest differs from the stored one."""


@dataclass
class CheckpointRecord:
    """Where a checkpoint was written and the content digest it received."""


    filename: str
    sha256: str
    step: int
    experiment_id: str


class CheckpointManager:
    """Content-addressed JSON checkpoints (educational stand-in for safetensors).

    The digest is the sha256 of the canonical payload {state, meta}. Two
    runs with identical content therefore produce identical digests - the
    content IS the address - and any post-hoc edit, however small, breaks
    verification.
    """

    FORMAT = "math037-checkpoint-v1"

    def __init__(self, directory: Path) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, state: dict[str, Any], meta: Mapping[str, Any]) -> CheckpointRecord:
        """Serialize complete training state plus metadata and record its digest."""
        if not isinstance(state, dict) or "step" not in state or "weights" not in state:
            raise ValueError(
                "checkpoint state must be a dict containing 'step' and 'weights' "
                "(see TrainState.to_dict())"
            )
        if not isinstance(meta, Mapping):
            raise TypeError(f"meta must be a mapping, got {type(meta).__name__}")
        missing = validate_run_metadata(meta)
        if missing:
            raise ValueError(
                f"checkpoint metadata is missing provenance fields: {', '.join(missing)}"
            )
        payload = {"state": state, "meta": dict(meta)}
        digest = sha256_hex(stable_json(payload))
        experiment_id = str(meta.get("experiment_id", "run"))
        filename = f"{experiment_id}_step{int(state['step']):06d}.json"
        document = {"format": self.FORMAT, "sha256": digest, "payload": payload}
        (self.dir / filename).write_text(
            json.dumps(document, sort_keys=True, indent=2), encoding="utf-8"
        )
        return CheckpointRecord(
            filename=filename, sha256=digest, step=int(state["step"]), experiment_id=experiment_id
        )

    def load(self, filename: str) -> dict[str, Any]:
        """Read a checkpoint file and verify its digest before returning it."""
        document = json.loads((self.dir / filename).read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.get("format") != self.FORMAT:
            raise CheckpointIntegrityError(f"{filename}: not a {self.FORMAT} checkpoint")
        self.verify_document(document, filename)
        return document

    def verify_document(self, document: Mapping[str, Any], filename: str = "<memory>") -> bool:
        """Recompute the payload digest and compare it with the stored digest."""
        recomputed = sha256_hex(stable_json(document["payload"]))
        if recomputed != document.get("sha256"):
            raise CheckpointIntegrityError(
                f"{filename}: content digest mismatch (stored "
                f"{str(document.get('sha256'))[:12]}... != recomputed "
                f"{recomputed[:12]}...); the checkpoint was edited or corrupted"
            )
        return True


# ---------------------------------------------------------------------------
# Lockfile validation and pin-drift checking
# ---------------------------------------------------------------------------

_REQUIREMENT_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)\s*(.*)$")
_CONSTRAINT_RE = re.compile(r"^(==|!=|>=|<=|~=|>|<)\s*(.+)$")
_VERSION_CHARS_RE = re.compile(r"[A-Za-z0-9.*+!-]+")
_EXACT_VERSION_RE = re.compile(r"\d+(\.\d+)*")


def classify_requirement(requirement: str) -> str:
    """Classify one requirement string as 'exact', 'loose', or 'unpinned'.

    'exact' means an == pin on a plain dotted version (numpy==2.1.3).
    'loose' covers ranges, compat operators, and wildcards (>=, ~=, ==2.*).
    'unpinned' is a bare package name. Anything unparsable raises ValueError;
    non-strings raise TypeError.
    """
    if not isinstance(requirement, str):
        raise TypeError(
            f"requirement must be a str, got {type(requirement).__name__}"
        )
    text = requirement.strip()
    if not text:
        raise ValueError("requirement string is empty")
    match = _REQUIREMENT_RE.match(text)
    if match is None:
        raise ValueError(f"malformed requirement (no package name): {requirement!r}")
    rest = match.group(2).strip()
    if rest == "":
        return "unpinned"
    constraints: list[tuple[str, str]] = []
    for part in (p.strip() for p in rest.split(",")):
        constraint = _CONSTRAINT_RE.match(part)
        if constraint is None:
            raise ValueError(
                f"malformed requirement constraint: {requirement!r} "
                "(expected e.g. 'numpy==1.26.0')"
            )
        version = constraint.group(2).strip()
        if _VERSION_CHARS_RE.fullmatch(version) is None:
            raise ValueError(f"malformed version in requirement: {requirement!r}")
        constraints.append((constraint.group(1), version))
    if all(op == "==" and _EXACT_VERSION_RE.fullmatch(v) for op, v in constraints):
        return "exact"
    return "loose"


@dataclass
class LockfileReport:
    """Outcome of validating a whole requirements list."""

    lines: list[str]
    kinds: list[str]
    problems: list[str]
    passed: bool

    @property
    def fraction_exact(self) -> float:
        """Share of requirements that are exact pins (1.0 means fully pinned)."""
        return sum(1 for kind in self.kinds if kind == "exact") / len(self.kinds)


def validate_lockfile(lines: Sequence[str]) -> LockfileReport:
    """Validate a requirements list; it passes only when every line is exact."""
    if isinstance(lines, str):
        raise TypeError("expected a list of requirement strings, got a single str")
    if not isinstance(lines, (list, tuple)):
        raise TypeError(f"expected a list of requirement strings, got {type(lines).__name__}")
    if len(lines) == 0:
        raise ValueError("lockfile contains no requirements")
    kinds: list[str] = []
    problems: list[str] = []
    for index, line in enumerate(lines):
        if not isinstance(line, str):
            raise TypeError(
                f"requirement on line {index + 1} is {type(line).__name__}, expected str"
            )
        kind = classify_requirement(line)
        kinds.append(kind)
        if kind != "exact":
            problems.append(f"line {index + 1}: '{line}' is {kind} (not an exact pin)")
    return LockfileReport(lines=list(lines), kinds=kinds, problems=problems, passed=not problems)


@dataclass
class PinDrift:
    """One package whose installed version fails to match its pin."""


    package: str
    locked: str
    installed: str


def check_pin_drift(pinned_lines: Sequence[str], installed: Mapping[str, str]) -> list[PinDrift]:
    """Compare exact pins against an environment's installed versions."""
    if not isinstance(installed, Mapping):
        raise TypeError(f"installed must be a mapping, got {type(installed).__name__}")
    drifts: list[PinDrift] = []
    for line in pinned_lines:
        name, op, version = line.partition("==")
        if not op:
            continue  # only exact pins define a comparable version
        actual = installed.get(name.strip())
        if actual != version.strip():
            drifts.append(
                PinDrift(package=name.strip(), locked=version.strip(), installed=str(actual))
            )
    return drifts


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


class Scenario:
    """Base class for runnable scenarios (DRY: shared naming contract)."""

    name: str = "scenario"

    def run(self) -> None:
        raise NotImplementedError("subclasses must implement run()")


class BitwiseReproScenario(Scenario):
    """Happy path: same code + same data + same config -> bit-identical results."""

    name = "Scenario 1 (happy path): bit-reproducible seeded training"

    def run(self) -> None:
        reset_global_seeds()
        section(self.name)
        config = TrainingConfig()
        trainer = TinyNumpyTrainer(config)
        started = time.perf_counter()
        result_a = trainer.run()
        elapsed = time.perf_counter() - started
        result_b = TinyNumpyTrainer(config).run()
        gap = float(np.max(np.abs(result_a.losses - result_b.losses)))
        same_weights = all(
            np.array_equal(
                np.asarray(result_a.state["weights"][key]),
                np.asarray(result_b.state["weights"][key]),
            )
            for key in result_a.state["weights"]
        )
        n_params = (
            config.n_features * config.hidden + config.hidden + config.hidden + 1
        )
        print(
            f"MLP {config.n_features}->{config.hidden}->1, parameters: {n_params}, "
            f"steps: {config.steps}, batch: {config.batch_size}"
        )
        print(f"run A: first loss {result_a.losses[0]:.6f}, final loss {result_a.losses[-1]:.6f}")
        print(f"run B: first loss {result_b.losses[0]:.6f}, final loss {result_b.losses[-1]:.6f}")
        print(f"max |lossA - lossB| = {gap!r} (bit-identical requires exactly 0.0)")
        assert gap == 0.0 and same_weights, "same config must give bit-identical runs"
        result_c = TinyNumpyTrainer(replace(config, model_seed=43)).run()
        gap_c = float(np.max(np.abs(result_a.losses - result_c.losses)))
        print(
            f"model_seed 43 run: max |lossA - lossC| = {gap_c:.6f} "
            "(> 0: a different seed is a different experiment)"
        )
        assert gap_c > 0.0
        flops = 6 * n_params * config.steps * config.batch_size
        tflops = flops / elapsed / 1e12
        mfu = model_flops_utilization(tflops, peak_tflops=3.0)
        print(f"measured ~{tflops:.3e} TFLOP/s over {elapsed:.3f}s -> MFU {mfu:.3e}")
        print(
            "(MFU uses an ASSUMED 3.0 TFLOP/s laptop-class CPU peak; timing is "
            "volatile and deliberately excluded from every hash)"
        )


class FailureModesScenario(Scenario):
    """Edge cases: the five classic ways reproducibility silently breaks."""

    name = "Scenario 2 (edge cases): five ways reproducibility breaks"

    def run(self) -> None:
        reset_global_seeds()
        section(self.name)
        self.state_advance_trap()
        self.time_based_seeds()
        self.float_summation_order()
        self.dict_iteration_order()
        self.worker_seeding()
        self.config_validation_edges()

    def state_advance_trap(self) -> None:
        """Seeding once at import, then reusing the RNG: state advance."""
        print("\n-- Edge case: seeding once, then reusing the global RNG --")
        config = TrainingConfig(steps=30)
        trainer = GlobalRngTrainer(config)
        np.random.seed(MODULE_SEED)  # seeded ONCE (the wrong way) ...
        losses_a, _ = trainer.run_once()
        losses_b, _ = trainer.run_once()  # ... but the trainer is called twice
        gap = float(np.max(np.abs(losses_a - losses_b)))
        print(f"   call 1 final loss {losses_a[-1]:.6f}, call 2 final loss {losses_b[-1]:.6f}")
        print(f"   max gap between the two calls: {gap:.6f}")
        assert gap > 0.0, "two calls sharing the advanced global stream must diverge"
        print("   WRONG WAY: the second call read further in the number book, so the")
        print("   init changed. Seeding at import is NOT seeding before each operation.")
        fresh = np.random.default_rng(MODULE_SEED)
        print(f"   fresh generator, first draws : {fresh.integers(0, 1000, 3).tolist()}")
        print(f"   same generator now (advanced): {fresh.integers(0, 1000, 3).tolist()}")
        right_a = np.random.default_rng(MODULE_SEED).integers(0, 1000, 3).tolist()
        right_b = np.random.default_rng(MODULE_SEED).integers(0, 1000, 3).tolist()
        print(f"   RIGHT WAY: a new generator per operation -> {right_a} == {right_b}")
        assert right_a == right_b

    def time_based_seeds(self) -> None:
        """datetime/time seeds look convenient and break run-to-run replay."""
        print("\n-- Edge case: time-based seeds break replay --")
        seed_a = int(time.time_ns()) % (2**32)
        seed_b = int(time.time_ns()) % (2**32)
        if seed_b == seed_a:  # coarse-clock guard; effectively never triggers
            seed_b = (seed_b + 1) % (2**32)
        assert seed_a != seed_b
        print(f"   time-derived seeds: {seed_a} vs {seed_b} (new values every run)")
        config = TrainingConfig(steps=30)
        run_a = TinyNumpyTrainer(replace(config, model_seed=seed_a)).run()
        run_b = TinyNumpyTrainer(replace(config, model_seed=seed_b)).run()
        print(
            f"   runs from those seeds are bit-identical: "
            f"{bool(np.array_equal(run_a.losses, run_b.losses))} (expected False)"
        )
        fixed_a = TinyNumpyTrainer(config).run()
        fixed_b = TinyNumpyTrainer(config).run()
        assert np.array_equal(fixed_a.losses, fixed_b.losses)
        print("   fixed seed 42 twice: bit-identical (expected, asserted)")

    def float_summation_order(self) -> None:
        """Floating-point addition is not associative; order changes digits."""
        print("\n-- Edge case: float summation order --")
        toy = [1e16, 1.0, 1.0, -1e16]
        naive = 0.0
        for value in toy:
            naive += value
        pairwise = float(np.sum(np.asarray(toy, dtype=np.float64)))
        exact = math.fsum(toy)
        print(f"   values {toy}")
        print(f"   left-to-right : {naive!r}")
        print(f"   np.sum        : {pairwise!r}")
        print(f"   math.fsum     : {exact!r}  (the exact answer)")
        assert naive == 0.0 and exact == 2.0
        rng = np.random.default_rng(MODULE_SEED)
        scales = 10.0 ** rng.integers(-6, 4, size=100_000)
        values = rng.standard_normal(100_000) * scales
        s_builtin = sum(values.tolist())
        s_numpy = float(np.sum(values))
        s_sorted = sum(sorted(values.tolist()))
        s_exact = math.fsum(values.tolist())
        print(f"   100k mixed-magnitude values (1e-6..1e3 scales):")
        print(f"     sum()        = {s_builtin!r}")
        print(f"     np.sum()     = {s_numpy!r}")
        print(f"     sorted order = {s_sorted!r}")
        print(f"     math.fsum()  = {s_exact!r}")
        print(
            f"     abs diffs vs exact: builtin {abs(s_builtin - s_exact):.3e}, "
            f"numpy {abs(s_numpy - s_exact):.3e}, sorted {abs(s_sorted - s_exact):.3e}"
        )
        print("   lesson: cross-device gradient reductions can differ in the last")
        print("   digits without any bug - compare within tolerance, not bitwise.")

    def dict_iteration_order(self) -> None:
        """Key insertion order changes raw serialization but not canonical JSON."""
        print("\n-- Edge case: dict iteration order --")
        d1 = {"lr": 0.05, "steps": 60, "seed": 42, "hidden": 16}
        d2 = {"seed": 42, "hidden": 16, "steps": 60, "lr": 0.05}
        raw1, raw2 = json.dumps(d1), json.dumps(d2)
        print(f"   raw json.dumps differs : {raw1 != raw2} ({raw1} vs {raw2})")
        assert raw1 != raw2 and sha256_hex(raw1) != sha256_hex(raw2)
        print(f"   config_hash (sorted) equal: {config_hash(d1) == config_hash(d2)}")
        assert config_hash(d1) == config_hash(d2)
        print("   note: sha256 is used instead of Python's builtin hash() because")
        print("   the builtin is salted per interpreter process.")

    def worker_seeding(self) -> None:
        """Per-worker offset discipline for multi-worker data loading."""
        print("\n-- Edge case: per-worker seeding (simulated DataLoader workers) --")
        base_seed, n, take = MODULE_SEED, 256, 32

        def first_indices(seed_source: Any) -> np.ndarray:
            """First batch of indices a worker would draw from this stream."""
            return np.random.default_rng(seed_source).permutation(n)[:take]

        naive = [first_indices(base_seed) for _ in range(4)]
        tags_naive = [sha256_hex(stable_json(batch.tolist()))[:8] for batch in naive]
        print(f"   naive (all workers re-seed {base_seed}): batch tags {tags_naive}")
        assert all(np.array_equal(naive[0], batch) for batch in naive[1:])
        print("   -> 4 identical batches: the effective epoch collapsed (bad)")
        correct = [first_indices([base_seed, worker]) for worker in range(4)]
        tags = [sha256_hex(stable_json(batch.tolist()))[:8] for batch in correct]
        replay = [
            sha256_hex(stable_json(first_indices([base_seed, worker]).tolist()))[:8]
            for worker in range(4)
        ]
        print(f"   correct ([base_seed, worker_id]): batch tags {tags}")
        assert len(set(tags)) == 4, "worker streams must be distinct"
        assert tags == replay, "worker streams must replay identically"
        print("   -> 4 distinct streams that replay identically after a restart")

    def config_validation_edges(self) -> None:
        """Wrong types and extreme values raise informative errors."""
        print("\n-- Edge case: config validation (wrong types, extreme values) --")
        checks = (
            ("TrainingConfig(steps=0)", lambda: TrainingConfig(steps=0), ValueError),
            ("TrainingConfig(lr=5.0)", lambda: TrainingConfig(lr=5.0), ValueError),
            ("TrainingConfig(steps='60')", lambda: TrainingConfig(steps="60"), TypeError),
            (
                "TrainingConfig(batch_size=99999)",
                lambda: TrainingConfig(batch_size=99999),
                ValueError,
            ),
        )
        for label, call, expected in checks:
            try:
                call()
                raise AssertionError(f"{label} did not raise {expected.__name__}")
            except expected as err:
                print(f"   {label} -> {expected.__name__}: {err}")


class ConfigHashRegistryScenario(Scenario):
    """Workflow: hash-based config tracking and the append-only registry."""

    name = "Scenario 3: config-hash experiment registry"

    def run(self) -> None:
        reset_global_seeds()
        section(self.name)
        config = TrainingConfig()
        base = asdict(config)
        reordered = {key: base[key] for key in reversed(list(base.keys()))}
        h_base = config_hash(base)
        h_reordered = config_hash(reordered)
        h_changed = config_hash(asdict(replace(config, lr=0.06)))
        print(f"config hash (insertion order A) : {h_base[:16]}...")
        print(f"config hash (insertion order B) : {h_reordered[:16]}... (equal: {h_base == h_reordered})")
        assert h_base == h_reordered
        print(f"config hash (lr 0.05 -> 0.06)   : {h_changed[:16]}... (equal: {h_changed == h_base})")
        assert h_changed != h_base
        try:
            config_hash([("lr", 0.05)])
            raise AssertionError("config_hash accepted a non-mapping")
        except TypeError as err:
            print(f"input validation: config_hash rejected a non-mapping: {err}")
        run_id = "run_" + h_base[:12]
        metrics = _run_metrics(config)
        print(f"experiment id: {run_id}; metrics: {metrics}")
        commit = simulate_git_commit(CODE_MANIFEST)
        with tempfile.TemporaryDirectory(prefix="math037_registry_") as tmp:
            registry = ExperimentRegistry(Path(tmp) / "registry.jsonl")
            record = RunRecord(
                experiment_id=run_id,
                config=base,
                config_hash=h_base,
                git_commit=commit,
                data_version=data_version_of(config),
                tokenizer_hash=TOKENIZER_HASH,
                seed=config.model_seed,
                metrics=metrics,
            )
            rid, dup = registry.register(record)
            print(f"first registration -> {rid}, duplicate: {dup}")
            assert (rid, dup) == (run_id, False)
            record_again = RunRecord(
                experiment_id=run_id,
                config=base,
                config_hash=h_base,
                git_commit=commit,
                data_version=data_version_of(config),
                tokenizer_hash=TOKENIZER_HASH,
                seed=config.model_seed,
                metrics=_run_metrics(config),  # deterministic rerun, same values
            )
            rid2, dup2 = registry.register(record_again)
            print(f"identical rerun registered -> duplicate: {dup2} (same experiment id)")
            assert dup2 is True and rid2 == run_id
            changed = replace(config, lr=0.06)
            record_changed = RunRecord(
                experiment_id="run_" + h_changed[:12],
                config=asdict(changed),
                config_hash=h_changed,
                git_commit=commit,
                data_version=data_version_of(changed),
                tokenizer_hash=TOKENIZER_HASH,
                seed=changed.model_seed,
                metrics=_run_metrics(changed),
            )
            rid3, dup3 = registry.register(record_changed)
            print(f"one-field change (lr) registered -> {rid3}, duplicate: {dup3}")
            assert rid3 != run_id and dup3 is False
            incomplete = RunRecord(
                experiment_id="run_incomplete",
                config=base,
                config_hash=h_base,
                git_commit=commit,
                data_version="",
                tokenizer_hash="",
                seed=config.model_seed,
                metrics=metrics,
            )
            try:
                registry.register(incomplete)
                raise AssertionError("registry accepted a record without provenance")
            except ValueError as err:
                print(f"incomplete record rejected: {err}")
            records = registry.read_back()
            print(f"append-only JSONL on disk: {len(records)} records (2 kept, 1 rejected)")
            assert len(records) == 2
        meta = _make_run_metadata(config, checkpoint_step=0)
        missing = validate_run_metadata(meta.to_dict())
        print(f"metadata completeness (full record): missing fields = {missing}")
        assert missing == []
        stripped = {
            key: value
            for key, value in meta.to_dict().items()
            if key not in ("tokenizer_hash", "data_version")
        }
        missing2 = validate_run_metadata(stripped)
        print(f"metadata without data/tokenizer versions: missing = {missing2}")
        assert set(missing2) == {"tokenizer_hash", "data_version"}


class CheckpointScenario(Scenario):
    """Workflow: checkpoint save/load round-trip, content addressing, tamper."""

    name = "Scenario 4: content-addressed checkpoints"

    def run(self) -> None:
        reset_global_seeds()
        section(self.name)
        config = TrainingConfig(steps=20)
        meta = _make_run_metadata(config, checkpoint_step=20)
        result = TinyNumpyTrainer(config).run()
        with tempfile.TemporaryDirectory(prefix="math037_ckpt_") as tmp:
            manager_a = CheckpointManager(Path(tmp) / "a")
            record = manager_a.save(result.state, meta.to_dict())
            print(f"saved {record.filename}")
            print(f"content digest: {record.sha256[:16]}... (sha256 of state + metadata)")
            loaded = manager_a.load(record.filename)  # verifies the digest
            equal = all(
                np.array_equal(
                    np.asarray(result.state["weights"][key]),
                    np.asarray(loaded["payload"]["state"]["weights"][key]),
                )
                for key in result.state["weights"]
            )
            print(f"round-trip weights bit-identical: {equal}")
            assert equal
            assert int(loaded["payload"]["state"]["step"]) == 20
            result_again = TinyNumpyTrainer(config).run()
            manager_b = CheckpointManager(Path(tmp) / "b")
            record_again = manager_b.save(result_again.state, meta.to_dict())
            print(
                f"identical rerun digest: {record_again.sha256[:16]}... "
                f"(equal: {record_again.sha256 == record.sha256})"
            )
            assert record_again.sha256 == record.sha256
            changed = replace(config, model_seed=43)
            result_43 = TinyNumpyTrainer(changed).run()
            meta_43 = _make_run_metadata(changed, checkpoint_step=20)
            record_43 = manager_b.save(result_43.state, meta_43.to_dict())
            print(
                f"seed-43 run digest:    {record_43.sha256[:16]}... "
                f"(equal: {record_43.sha256 == record.sha256})"
            )
            assert record_43.sha256 != record.sha256
            document = manager_a.load(record.filename)
            before = document["payload"]["state"]["weights"]["w1"][0][0]
            document["payload"]["state"]["weights"]["w1"][0][0] = before + 1e-9
            after = document["payload"]["state"]["weights"]["w1"][0][0]
            print(f"tamper: w1[0][0] {before!r} -> {after!r} (a one-in-a-billion edit)")
            try:
                manager_a.verify_document(document, record.filename)
                raise AssertionError("verification accepted a tampered checkpoint")
            except CheckpointIntegrityError as err:
                print(f"tamper detected: {err}")
            try:
                manager_a.save({"weights": {}}, meta.to_dict())
                raise AssertionError("save accepted a state without 'step'")
            except ValueError as err:
                print(f"input validation: malformed state rejected: {err}")
            try:
                manager_a.save(result.state, {"experiment_id": "run_incomplete"})
                raise AssertionError("save accepted metadata without provenance")
            except ValueError as err:
                print(f"input validation: metadata without provenance rejected: {err}")
            print(
                "provenance fields carried by the checkpoint: "
                + ", ".join(sorted(meta.to_dict()))
            )


class ResumeScenario(Scenario):
    """Card workflow: interrupt a run, resume from the latest checkpoint, compare."""

    name = "Scenario 5: interrupt, resume, and compare trajectories"

    def run(self) -> None:
        reset_global_seeds()
        section(self.name)
        config = TrainingConfig(steps=60)
        uninterrupted = TinyNumpyTrainer(config).run()
        part = TinyNumpyTrainer(config).run(stop_after=25)
        meta = _make_run_metadata(config, checkpoint_step=25)
        with tempfile.TemporaryDirectory(prefix="math037_resume_") as tmp:
            manager = CheckpointManager(Path(tmp))
            record = manager.save(part.state, meta.to_dict())
            print(f"interrupted at step 25/60; checkpoint {record.filename}")
            print(f"checkpoint digest {record.sha256[:16]}...")
            loaded = manager.load(record.filename)
            resumed = TinyNumpyTrainer(config).run(resume=loaded["payload"]["state"])
            stitched = np.concatenate([part.losses, resumed.losses])
            gap = float(np.max(np.abs(stitched - uninterrupted.losses)))
            print(f"resumed steps 26-60 from the FULL-STATE checkpoint")
            print(f"max |stitched - uninterrupted| = {gap!r} (0.0 means bit-identical)")
            assert gap == 0.0, "complete state capture must resume bit-identically"
            assert np.array_equal(
                np.asarray(resumed.state["weights"]["w1"]),
                np.asarray(uninterrupted.state["weights"]["w1"]),
            )
            weights_only = TinyNumpyTrainer(
                config
            ).run(resume=loaded["payload"]["state"], drop_loader_state=True)
            stitched_bad = np.concatenate([part.losses, weights_only.losses])
            bad_gap = float(np.max(np.abs(stitched_bad - uninterrupted.losses)))
            print(
                f"weights-ONLY resume (loader + RNG state dropped): max gap = "
                f"{bad_gap:.6f} (> 0 means the trajectory diverged)"
            )
            assert bad_gap > 0.0
            print(
                "lesson: 'resumable' means weights + optimizer + RNG + loader "
                "position, not weights alone (the card's pitfall)"
            )


class LockfileScenario(Scenario):
    """Environment pinning: strictness validation and pin-drift detection."""

    name = "Scenario 6: lockfile strictness and pin drift"

    def run(self) -> None:
        reset_global_seeds()
        section(self.name)
        unpinned = ["numpy", "pandas", "matplotlib", "scipy"]
        loose = ["numpy>=1.26", "pandas~=2.2", "matplotlib>3.5", "scipy==1.14.*"]
        mixed = ["numpy==2.1.3", "pandas>=2.0", "matplotlib==3.9.2", "scipy~=1.14"]
        installed = library_versions()
        pinned = [
            f"{name}=={version}"
            for name, version in installed.items()
            if version != "not-installed"
        ]
        groups = (
            ("unpinned", unpinned),
            ("loose ranges", loose),
            ("mixed", mixed),
            ("pinned (this machine)", pinned),
        )
        for label, lines in groups:
            report = validate_lockfile(lines)
            print(
                f"{label:24s} -> {'PASS' if report.passed else 'FAIL'} "
                f"({report.fraction_exact:.0%} exact pins)"
            )
            for problem in report.problems:
                print(f"    {problem}")
        assert not validate_lockfile(unpinned).passed
        assert not validate_lockfile(loose).passed
        assert not validate_lockfile(mixed).passed
        assert validate_lockfile(pinned).passed
        real_drift = check_pin_drift(pinned, installed)
        print(
            "pin drift against this machine's real versions: "
            + (
                ", ".join(f"{d.package} {d.locked} != {d.installed}" for d in real_drift)
                or "none"
            )
        )
        assert real_drift == []
        simulated = dict(installed)
        simulated["numpy"] = _bump_patch(installed["numpy"])
        drift = check_pin_drift(pinned, simulated)
        for item in drift:
            print(f"simulated drift: {item.package} locked {item.locked}, installed {item.installed}")
        assert len(drift) == 1 and drift[0].package == "numpy"
        checks = (
            ("classify_requirement(42)", lambda: classify_requirement(42), TypeError),
            ("classify_requirement('')", lambda: classify_requirement(""), ValueError),
            ("classify_requirement('==1.0')", lambda: classify_requirement("==1.0"), ValueError),
            (
                "classify_requirement('numpy => 1.0')",
                lambda: classify_requirement("numpy => 1.0"),
                ValueError,
            ),
            ("validate_lockfile([])", lambda: validate_lockfile([]), ValueError),
            (
                "validate_lockfile('numpy==1.0')",
                lambda: validate_lockfile("numpy==1.0"),
                TypeError,
            ),
        )
        for label, call, expected in checks:
            try:
                call()
                raise AssertionError(f"{label} did not raise {expected.__name__}")
            except expected as err:
                print(f"input validation: {label} -> {expected.__name__}: {err}")
        print(
            "comma ranges are valid pip syntax and classify as loose, not malformed:"
        )
        print(
            f"    classify_requirement('numpy>=1.26,<2.0') = "
            f"{classify_requirement('numpy>=1.26,<2.0')!r}"
        )


class TorchDeterminismScenario(Scenario):
    """Guarded torch probe: same-process seeding works; cross-version is not promised."""

    name = "Scenario 7 (guarded): torch determinism probe"

    def run(self) -> None:
        reset_global_seeds()
        section(self.name)
        if not _TORCH_AVAILABLE:
            print("SKIPPED (torch unavailable)")
            return
        torch.manual_seed(MODULE_SEED)
        a = torch.randn(4, 4)
        torch.manual_seed(MODULE_SEED)
        b = torch.randn(4, 4)
        assert torch.equal(a, b)
        print("torch.manual_seed(42) twice -> identical tensors (asserted, same process)")
        print(
            "caveat per the card: PyTorch does NOT promise bitwise reproducibility "
            "across releases, platforms, or CPU vs GPU, even with identical seeds"
        )


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------


def eli5_walkthrough() -> None:
    """Narrate reproducibility for a five-year-old, computing every number live."""
    reset_global_seeds()
    section("ELI5 walkthrough: reproducibility for five-year-olds")
    print("1. Imagine baking cookies. If you write down the recipe EXACTLY - the")
    print("   steps (code), the flour brand (data version), and the oven settings")
    print("   (hardware) - anyone can bake the same cookies on another day.")
    print("2. A seed is like agreeing on a starting page in a giant book of random")
    print("   numbers. Same page, same 'random' numbers:")
    page_a = np.random.default_rng(42).integers(0, 10, size=5).tolist()
    page_b = np.random.default_rng(42).integers(0, 10, size=5).tolist()
    print(f"   page 42 twice -> {page_a} and {page_b} -> the same!")
    book = np.random.default_rng(42)
    first = book.integers(0, 10, size=5).tolist()
    second = book.integers(0, 10, size=5).tolist()
    print(f"   reading the book twice WITHOUT going back to page 42 -> {first} then")
    print(f"   {second} -> different! That is the state-advance trap: go back to the")
    print("   page (re-seed) before every magic trick, not once at the start.")
    print("3. A hash is a fingerprint of the recipe. Same recipe, same fingerprint;")
    print("   one typo, a totally different fingerprint:")
    recipe = {"flour": "brandA", "sugar_g": 200, "oven_c": 180}
    print(f"   fingerprint of our recipe: {sha256_hex(stable_json(recipe))[:8]}...")
    recipe["sugar_g"] = 201
    print(f"   after changing one spoon of sugar: {sha256_hex(stable_json(recipe))[:8]}...")
    print("4. A checkpoint is frozen dough with a sticky note saying exactly where")
    print("   you stopped. We save it, read it back, and check the fingerprint:")
    with tempfile.TemporaryDirectory(prefix="math037_eli5_") as tmp:
        dough = {"step": 3, "weights": [1.0, 2.0, 3.0]}
        fingerprint = sha256_hex(stable_json(dough))
        path = Path(tmp) / "dough.json"
        path.write_text(
            json.dumps({"sha256": fingerprint, "payload": dough}, sort_keys=True),
            encoding="utf-8",
        )
        back = json.loads(path.read_text(encoding="utf-8"))
        verified = sha256_hex(stable_json(back["payload"])) == back["sha256"]
        print(f"   fingerprint matches after the round trip: {verified}")
        print(f"   the dough inside the note is exactly what we put in: "
              f"{back['payload']['weights'] == dough['weights']}")
    print("5. Write down the recipe, the page number, the flour brand, and the oven,")
    print("   and anyone can bake the SAME cookies on another day. That is practical")
    print("   reproducibility - and it is how trustworthy training runs are shared.")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _diagram_box(
    ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, face: str
) -> None:
    """Draw one rounded box with centered text (for the flow-diagram panel)."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08",
            linewidth=1.0, edgecolor="#333333", facecolor=face,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)


def _arrow(ax: plt.Axes, x1: float, y1: float, x2: float, y2: float) -> None:
    """Draw a plain arrow between two diagram points."""
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->", linewidth=1.2, color="#333333"),
    )


def _strip_axes(ax: plt.Axes) -> None:
    """Hide ticks and spines but keep xlabel/ylabel visible (diagram panels)."""
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


def figure_seeded_vs_unseeded(fig_dir: Path) -> Path:
    """Figure 1: the dataset, seeded-vs-shared-RNG loss curves, and their gaps."""
    reset_global_seeds()
    config = TrainingConfig()
    trainer = TinyNumpyTrainer(config)
    seeded_a = trainer.run()
    seeded_b = TinyNumpyTrainer(config).run()
    seeded_43 = TinyNumpyTrainer(replace(config, model_seed=43)).run()
    np.random.seed(MODULE_SEED)
    shared = GlobalRngTrainer(config)
    shared_a, _ = shared.run_once()
    shared_b, _ = shared.run_once()
    steps_full = np.arange(1, seeded_a.losses.size + 1)
    steps_short = np.arange(1, shared_a.size + 1)
    gap_43 = np.abs(seeded_a.losses - seeded_43.losses)
    fig, (ax_in, ax_loss, ax_gap) = plt.subplots(
        1, 3, figsize=(12.5, 4.0), constrained_layout=True
    )
    ax_in.scatter(trainer.X[:, 0], trainer.y, s=10, alpha=0.5, color="#1f77b4", label="feature 0")
    ax_in.scatter(trainer.X[:, 1], trainer.y, s=10, alpha=0.5, color="#ff7f0e", label="feature 1")
    ax_in.set_xlabel("feature value")
    ax_in.set_ylabel("target y")
    ax_in.set_title("Synthetic dataset (seed 42, n=256, d=8)")
    ax_in.legend(loc="upper right", fontsize=7)
    ax_in.grid(True, alpha=0.3)
    ax_loss.plot(steps_full, seeded_a.losses, color="#1f77b4", linewidth=2.0, label="seed 42, run A")
    ax_loss.plot(
        steps_full, seeded_b.losses, color="#ff7f0e", linewidth=2.0, linestyle="--",
        label="seed 42, run B (bit-identical)",
    )
    ax_loss.plot(steps_full, seeded_43.losses, color="#2ca02c", linewidth=1.4, label="seed 43")
    ax_loss.plot(steps_short, shared_a, color="#d62728", linewidth=1.4, label="shared global RNG, call 1")
    ax_loss.plot(steps_short, shared_b, color="#9467bd", linewidth=1.4, linestyle=":", label="shared global RNG, call 2")
    ax_loss.set_xlabel("training step")
    ax_loss.set_ylabel("training loss (MSE)")
    ax_loss.set_title("Loss trajectories")
    ax_loss.legend(loc="upper right", fontsize=7)
    ax_loss.grid(True, alpha=0.3)
    gap_ab = np.abs(seeded_a.losses - seeded_b.losses)
    gap_shared = np.abs(shared_a - shared_b)
    ax_gap.plot(steps_full, gap_ab, color="#1f77b4", label=f"|run A - run B| max={gap_ab.max():.2e}")
    ax_gap.plot(steps_short, gap_shared, color="#d62728", label=f"|shared 1 - shared 2| max={gap_shared.max():.2e}")
    ax_gap.plot(steps_full, gap_43, color="#2ca02c", label=f"|seed 42 - seed 43| max={gap_43.max():.2e}")
    ax_gap.set_xlabel("training step")
    ax_gap.set_ylabel("absolute loss difference")
    ax_gap.set_title("Only the seeded pair is exactly zero")
    ax_gap.legend(loc="upper right", fontsize=7)
    ax_gap.grid(True, alpha=0.3)
    path = fig_dir / "MATH037_fig1_seeded_vs_unseeded_divergence.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


def figure_tamper_detection(fig_dir: Path) -> Path:
    """Figure 2: content-addressed checkpoints and hash-based tamper detection."""
    reset_global_seeds()
    config = TrainingConfig(steps=20)
    meta = _make_run_metadata(config, checkpoint_step=20)
    state = TinyNumpyTrainer(config).run().state
    payload = {"state": state, "meta": meta.to_dict()}
    digest = sha256_hex(stable_json(payload))
    payload_rekeyed = {"meta": payload["meta"], "state": payload["state"]}
    digest_rekeyed = sha256_hex(stable_json(payload_rekeyed))
    rerun_state = TinyNumpyTrainer(config).run().state
    digest_rerun = sha256_hex(stable_json({"state": rerun_state, "meta": meta.to_dict()}))
    tampered = copy.deepcopy(payload)
    original_value = tampered["state"]["weights"]["w1"][0][0]
    tampered["state"]["weights"]["w1"][0][0] = original_value + 1e-9
    digest_tampered = sha256_hex(stable_json(tampered))
    changed = replace(config, model_seed=43)
    other_state = TinyNumpyTrainer(changed).run().state
    other_meta = _make_run_metadata(changed, checkpoint_step=20)
    digest_other = sha256_hex(stable_json({"state": other_state, "meta": other_meta.to_dict()}))

    def hex_diff(first: str, second: str, width: int = 16) -> int:
        """Count differing characters among the first `width` hex digits."""
        return sum(1 for x, y in zip(first[:width], second[:width]) if x != y)

    categories = ["reordered keys", "identical rerun", "tampered +1e-9", "different seed"]
    digests = [digest_rekeyed, digest_rerun, digest_tampered, digest_other]
    diffs = [hex_diff(value, digest) for value in digests]
    fig = plt.figure(figsize=(11.5, 4.6), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0])
    ax1 = fig.add_subplot(grid[0, 0])
    ax2 = fig.add_subplot(grid[0, 1])
    _strip_axes(ax1)
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    _diagram_box(ax1, 0.2, 6.6, 3.1, 2.5, "checkpoint payload\nweights, optimizer,\nRNG state, loader\nposition, metadata", "#cfe3f7")
    _arrow(ax1, 3.35, 7.85, 3.85, 7.85)
    _diagram_box(ax1, 3.9, 6.6, 2.2, 2.5, "sha256 over\ncanonical JSON\n(sorted keys)", "#ececec")
    _arrow(ax1, 6.15, 7.85, 6.65, 7.85)
    _diagram_box(ax1, 6.7, 6.6, 3.1, 2.5, f"content digest\n{digest[:14]}...", "#d8f3d8")
    ax1.text(5.0, 5.8, "stored digest == recomputed -> INTACT (address verifies)", ha="center", fontsize=8.5, color="#1a7a1a", fontweight="bold")
    _diagram_box(ax1, 0.2, 2.2, 3.1, 2.5, "tampered payload\n(one weight +1e-9)", "#cfe3f7")
    _arrow(ax1, 3.35, 3.45, 3.85, 3.45)
    _diagram_box(ax1, 3.9, 2.2, 2.2, 2.5, "sha256 over\ncanonical JSON\n(sorted keys)", "#ececec")
    _arrow(ax1, 6.15, 3.45, 6.65, 3.45)
    _diagram_box(ax1, 6.7, 2.2, 3.1, 2.5, f"content digest\n{digest_tampered[:14]}...", "#f6d5d5")
    ax1.text(5.0, 1.4, "stored digest != recomputed -> MISMATCH (CheckpointIntegrityError)", ha="center", fontsize=8.5, color="#a01818", fontweight="bold")
    ax1.set_title("Content-addressed checkpoint verification")
    ax1.set_xlabel("pipeline: canonical serialization -> hash -> compare with stored digest")
    ax1.set_ylabel("verification path (top intact, bottom tampered)")
    colors = ["#2ca02c" if value == 0 else "#d62728" for value in diffs]
    bars = ax2.bar(categories, diffs, color=colors, edgecolor="#333333", linewidth=0.6)
    for bar, value in zip(bars, diffs):
        verdict = "MATCH" if value == 0 else "MISMATCH"
        ax2.text(
            bar.get_x() + bar.get_width() / 2, value + 0.25, verdict,
            ha="center", fontsize=8, fontweight="bold",
            color="#1a7a1a" if value == 0 else "#a01818",
        )
    ax2.set_ylim(0, max(diffs) + 2.5)
    ax2.set_ylabel("differing hex characters (first 16)")
    ax2.set_title("Digest comparison vs the original checkpoint")
    plt.setp(ax2.get_xticklabels(), rotation=15, ha="right", fontsize=8)
    ax2.grid(True, axis="y", alpha=0.3)
    path = fig_dir / "MATH037_fig2_tamper_detection.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


def figure_lockfile_strictness(fig_dir: Path) -> Path:
    """Figure 3: the pinning-strictness spectrum and a pin-drift check."""
    reset_global_seeds()
    unpinned = ["numpy", "pandas", "matplotlib", "scipy"]
    loose = ["numpy>=1.26", "pandas~=2.2", "matplotlib>3.5", "scipy==1.14.*"]
    mixed = ["numpy==2.1.3", "pandas>=2.0", "matplotlib==3.9.2", "scipy~=1.14"]
    installed = library_versions()
    pinned = [
        f"{name}=={version}"
        for name, version in installed.items()
        if version != "not-installed"
    ]
    groups = (
        ("unpinned", unpinned),
        ("loose ranges", loose),
        ("mixed", mixed),
        ("fully pinned", pinned),
    )
    labels: list[str] = []
    fractions: list[float] = []
    for label, lines in groups:
        report = validate_lockfile(lines)
        labels.append(label)
        fractions.append(report.fraction_exact)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    colors = ["#2ca02c" if value >= 1.0 else "#d62728" for value in fractions]
    bars = ax1.bar(labels, fractions, color=colors, edgecolor="#333333", linewidth=0.6, width=0.6)
    ax1.axhline(1.0, color="#333333", linestyle="--", linewidth=1.0)
    ax1.text(0.02, 1.04, "validation passes only at 100% exact pins", fontsize=8, transform=ax1.get_yaxis_transform())
    for bar, value in zip(bars, fractions):
        verdict = "PASS" if value >= 1.0 else "FAIL"
        ax1.text(
            bar.get_x() + bar.get_width() / 2, value + 0.03, f"{value:.0%} {verdict}",
            ha="center", fontsize=8, fontweight="bold",
        )
    ax1.set_ylim(0, 1.18)
    ax1.set_ylabel("fraction of requirements exactly pinned")
    ax1.set_title("Lockfile strictness spectrum")
    plt.setp(ax1.get_xticklabels(), rotation=12, ha="right", fontsize=8)
    ax1.grid(True, axis="y", alpha=0.3)
    simulated = dict(installed)
    simulated["numpy"] = _bump_patch(installed["numpy"])
    drift = check_pin_drift(pinned, simulated)
    drifted = {item.package for item in drift}
    _strip_axes(ax2)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    columns = (("package", 0.4), ("locked", 3.2), ("installed (simulated)", 6.2), ("verdict", 8.8))
    for text, x in columns:
        ax2.text(x, 8.7, text, fontsize=8.5, fontweight="bold")
    y = 7.2
    for name, version in installed.items():
        if version == "not-installed":
            continue
        locked = f"{name}=={version}"
        sim_version = simulated[name]
        verdict, color = ("DRIFT", "#a01818") if name in drifted else ("match", "#1a7a1a")
        ax2.text(0.4, y, name, fontsize=8.5)
        ax2.text(3.2, y, locked, fontsize=8.5)
        ax2.text(6.2, y, sim_version, fontsize=8.5)
        ax2.text(8.8, y, verdict, fontsize=8.5, color=color, fontweight="bold")
        y -= 1.5
    ax2.set_title("Pin-drift check: lockfile vs simulated drifted environment")
    ax2.set_xlabel("one row per package; verdicts from check_pin_drift()")
    ax2.set_ylabel("environment comparison")
    path = fig_dir / "MATH037_fig3_lockfile_strictness.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


# ---------------------------------------------------------------------------
# Exercise solutions (runnable classes, per the guide's convention)
# ---------------------------------------------------------------------------


@dataclass
class Exercise1Solution:
    """Solution to Exercise 1: make the broken trainer bit-reproducible."""

    steps: int = 30
    seed: int = MODULE_SEED

    def run(self) -> None:
        """Show the broken shared-RNG trainer, then the fixed private-stream one."""
        reset_global_seeds()
        section("Exercise 1 solution: bit-reproducible training")
        config = TrainingConfig(steps=self.steps)
        broken = GlobalRngTrainer(config)
        np.random.seed(MODULE_SEED)  # seeded ONCE, then the trainer runs twice
        losses_a, weights_a = broken.run_once()
        losses_b, weights_b = broken.run_once()
        same = np.array_equal(losses_a, losses_b) and all(
            np.array_equal(np.asarray(weights_a[key]), np.asarray(weights_b[key]))
            for key in weights_a
        )
        print(f"broken (shared global RNG): two calls identical -> {same} (expected False)")
        assert not same

        def fixed_run(seed: int) -> tuple[np.ndarray, dict[str, Any]]:
            """FIX: build a private generator inside every call (stream [seed, 0])."""
            rng = np.random.default_rng([seed, 0])
            weights = {
                "w1": rng.normal(0.0, 0.5, size=(config.n_features, config.hidden)),
                "b1": np.zeros(config.hidden),
                "w2": rng.normal(0.0, 0.5, size=(config.hidden,)),
                "b2": 0.0,
            }
            velocity = {
                key: (np.zeros_like(value) if isinstance(value, np.ndarray) else 0.0)
                for key, value in weights.items()
            }
            return GlobalRngTrainer.full_batch_train(
                broken.X, broken.y, weights, velocity, config.steps, config.lr, config.momentum
            )

        fixed_a = fixed_run(self.seed)
        fixed_b = fixed_run(self.seed)
        same_fixed = np.array_equal(fixed_a[0], fixed_b[0]) and all(
            np.array_equal(np.asarray(fixed_a[1][key]), np.asarray(fixed_b[1][key]))
            for key in fixed_a[1]
        )
        print(f"fixed (private generator per call): identical -> {same_fixed} (expected True)")
        assert same_fixed
        different_seed = fixed_run(self.seed + 1)
        diverged = not np.array_equal(fixed_a[0], different_seed[0])
        print(
            f"fixed trainer with seed {self.seed + 1}: diverges -> {diverged} "
            "(expected True: the seed IS the experiment's identity)"
        )
        assert diverged


@dataclass
class Exercise2Solution:
    """Solution to Exercise 2: the config-hash registry with tamper detection."""

    steps: int = 20

    def run(self) -> None:
        """Register, detect the duplicate, then catch a post-hoc config edit."""
        reset_global_seeds()
        section("Exercise 2 solution: registry with tamper detection")
        config = TrainingConfig(steps=self.steps)
        stored_config = asdict(config)
        digest = config_hash(stored_config)
        run_id = "run_" + digest[:12]
        print(f"config hash: {digest}")
        print(f"experiment id: {run_id}")
        with tempfile.TemporaryDirectory(prefix="math037_ex2_") as tmp:
            registry = ExperimentRegistry(Path(tmp) / "registry.jsonl")
            commit = simulate_git_commit(CODE_MANIFEST)
            record = RunRecord(
                experiment_id=run_id,
                config=stored_config,
                config_hash=digest,
                git_commit=commit,
                data_version=data_version_of(config),
                tokenizer_hash=TOKENIZER_HASH,
                seed=config.model_seed,
                metrics=_run_metrics(config),
            )
            rid, dup = registry.register(record)
            assert (rid, dup) == (run_id, False)
            print(f"registered {rid} (duplicate: {dup})")
            again = RunRecord(
                experiment_id=run_id,
                config=stored_config,
                config_hash=digest,
                git_commit=commit,
                data_version=data_version_of(config),
                tokenizer_hash=TOKENIZER_HASH,
                seed=config.model_seed,
                metrics=_run_metrics(config),
            )
            rid2, dup2 = registry.register(again)
            assert dup2 is True and rid2 == run_id
            print(f"identical config registered again -> duplicate: {dup2} (existing id returned)")
            stored = registry.read_back()[0]
            consistent = config_hash(stored["config"]) == stored["config_hash"]
            print(f"self-consistency: stored config still hashes to the stored hash: {consistent}")
            assert consistent
            tampered_config = copy.deepcopy(stored["config"])
            tampered_config["lr"] = round(tampered_config["lr"] + 0.01, 10)
            tampered_hash = config_hash(tampered_config)
            print(f"post-hoc edit of the stored config (lr +0.01) -> hash {tampered_hash[:16]}...")
            print(
                f"tamper detected (stored hash != recomputed hash): "
                f"{tampered_hash != stored['config_hash']}"
            )
            assert tampered_hash != stored["config_hash"]


@dataclass
class Exercise3Solution:
    """Solution to Exercise 3: checkpoint round-trip with content addressing."""

    steps: int = 20

    def run(self) -> None:
        """Save, load, verify the digest, then prove a 1e-9 edit breaks it."""
        reset_global_seeds()
        section("Exercise 3 solution: checkpoint round-trip with verification")
        config = TrainingConfig(steps=self.steps)
        meta = _make_run_metadata(config, checkpoint_step=self.steps)
        result = TinyNumpyTrainer(config).run()
        with tempfile.TemporaryDirectory(prefix="math037_ex3_") as tmp:
            manager = CheckpointManager(Path(tmp))
            record = manager.save(result.state, meta.to_dict())
            print(f"saved {record.filename}, digest {record.sha256[:16]}...")
            loaded = manager.load(record.filename)  # verifies the digest
            equal = all(
                np.array_equal(
                    np.asarray(result.state["weights"][key]),
                    np.asarray(loaded["payload"]["state"]["weights"][key]),
                )
                for key in result.state["weights"]
            )
            print(f"loaded weights bit-identical to saved weights: {equal}")
            assert equal
            rerun = TinyNumpyTrainer(config).run()
            record2 = CheckpointManager(Path(tmp) / "again").save(rerun.state, meta.to_dict())
            print(
                f"identical rerun digest equal: {record2.sha256 == record.sha256} "
                "(content addressing: same content, same address)"
            )
            assert record2.sha256 == record.sha256
            document = manager.load(record.filename)
            original_value = document["payload"]["state"]["weights"]["w1"][0][0]
            document["payload"]["state"]["weights"]["w1"][0][0] = original_value + 1e-9
            try:
                manager.verify_document(document, record.filename)
                raise AssertionError("verification accepted a tampered checkpoint")
            except CheckpointIntegrityError as err:
                print(
                    f"tamper of {original_value!r} -> {original_value + 1e-9!r} "
                    f"rejected: {err}"
                )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, all exercises, and all figures."""
    reset_global_seeds()
    section("MATH-037: Reproducibility and Training Infrastructure for Small-Scale LLM Builders")
    print(f"Python {sys.version.split()[0]}, CPU-only sandbox, module seed = {MODULE_SEED}")
    versions = library_versions()
    print("installed versions: " + ", ".join(f"{name} {version}" for name, version in versions.items()))
    print(f"torch available: {_TORCH_AVAILABLE} (used only by the guarded probe)")
    BitwiseReproScenario().run()
    FailureModesScenario().run()
    ConfigHashRegistryScenario().run()
    CheckpointScenario().run()
    ResumeScenario().run()
    LockfileScenario().run()
    TorchDeterminismScenario().run()
    eli5_walkthrough()
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure_seeded_vs_unseeded(FIG_DIR)
    figure_tamper_detection(FIG_DIR)
    figure_lockfile_strictness(FIG_DIR)
    section("DONE: all scenarios, exercises, and figures completed successfully")


if __name__ == "__main__":
    main()
