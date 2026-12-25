"""
MATH-001 - Python Syntax, Data Structures, and Control Flow for ML
==================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


A single-file, runnable learning module for curriculum card MATH-001 of the 37-card
AI curriculum. Read this docstring top to bottom, then run the file:

    python3 MATH-001_python_syntax_data_structures.py

Every numbered section printed to the console matches a section below.

1. Concept Summary (ELI5)
-------------------------
Building a language model is like building with toy bricks: before you build the
rocket, you must be comfortable snapping the small bricks together. In Python those
bricks are lists, dicts, tuples, sets, functions and loops. A list is a shopping
list you can keep editing; a dict is a row of labeled drawers where the label
instantly finds the thing you stored; a tuple is a sealed envelope whose contents
never change; a set is a sticker album that only ever keeps one of each sticker.
Control flow (if / for / while) is the recipe that tells the computer what to do
first and what to do next, and functions are little machines that take ingredients
in and give results out. This module practices all of those bricks on a small, fake
dataset of 'tokenized records' (little lists of numbers that stand for words), so
the later, scarier cards about neural networks feel like building with bricks you
already know.

2. Use Cases
------------
The card lists three use cases; this module expands them into seven concrete
situations, each grounded in the card's content.

2.1 Reading configuration files for training runs
    Nearly every training run starts as a JSON file: model_name, vocab_size, max_len,
    batch_size, learning_rate and seed are written once and read by every later
    script. This module implements that flow with parse_json_config() and
    load_config_file(), which turn raw JSON text into a plain dict and hand it to
    validate_config(). The dict is the natural structure here because a configuration
    is a keyed lookup: given the key 'batch_size' you want its value immediately, not
    a scan through a list. Validation happens at the boundary: every required key is
    checked for presence and every value for type, so a learning_rate that arrives as
    the string '0.001' is rejected on the spot with a TypeError instead of failing
    three days later inside a training loop that tried to multiply by text. Range
    checks (batch_size >= 1, learning_rate > 0) catch values with the right type that
    are still wrong. The validated dict is then frozen into a TrainingConfig
    dataclass, giving readers a typed, immutable snapshot of the run. This is the
    card's prescribed workflow: typed function signatures, a helper that loads a JSON
    config into a dict, and a helper that validates required keys and types. The
    checks are a handful of isinstance calls, so they stay cheap enough to keep
    enabled in every run.

2.2 Transforming tokenized records into batched lists
    Raw text becomes numbers before a model ever sees it: each document is tokenized
    into ids, padded to one fixed length, and later regrouped into batches. This
    module carries a synthetic corpus of 24 such records (seed 42) and transforms it
    the way real pipelines do. The card's own example, token_ids = [tok for tok in
    tokenize(text) if tok != pad_id], is implemented literally as strip_pad_tokens():
    a comprehension that keeps every id except <pad>. The same logic is also written
    as an explicit for-loop with append, so you can compare the two: identical
    output, different verbosity, and the comprehension reads like a sentence, 'keep
    the token if it is not the pad id'. batch_records() then slices the ordered list
    into consecutive batches of a configurable size; a list is the right container
    because batches are ordered, indexed and still mutable (you may shuffle one or
    drop a short final batch). The demo asserts that the loop version and the
    comprehension version return equal lists with ==, a one-line check that catches
    refactoring mistakes. It also times both with time.perf_counter and prints the
    measured milliseconds; exact timing is machine-dependent, so treat it as a
    demonstration rather than a benchmark. Edge behavior is deliberate: batch_size
    must be a real int >= 1 (bool is rejected even though it subclasses int), an
    empty records list returns an empty batch list rather than an error, and a final
    partial batch is kept, not dropped.

2.3 Streaming large corpora with generators
    A corpus can be far larger than RAM, so a pipeline that first materializes every
    document into a list will simply die. Generators solve this: stream_records()
    yields one TokenRecord at a time, and only that one record needs to exist in
    memory. This module makes the laziness visible, because prints fire only when a
    value is actually requested and next() pulls records one by one, like a candy
    dispenser that hands out a single candy per press. A counting example sums
    lengths over a generator expression without ever building the intermediate list,
    which is exactly how corpus statistics are computed over streams that do not fit
    in memory. The card's principle is that lazy evaluation keeps memory bounded for
    large corpora, and its exercise asks you to implement precisely this generator.
    Two practical warnings are demonstrated too. First, a generator is one-shot: once
    exhausted it yields nothing on a second pass, so code that needs several passes
    must rebuild the generator or materialize a list. Second, sys.getsizeof() shows
    the generator object costing a couple of hundred bytes, while the equivalent
    list is bigger and also keeps every record object alive behind it, a concrete
    measurement rather than a vague promise. Prefer lists when you need indexing,
    len() or repeated iteration; prefer generators when a single forward pass is
    enough.

2.4 Choosing list, dict, set or tuple by access pattern
    Which structure to pick is an access-pattern decision, and choosing badly turns
    clean code into slow code. The card's method 'Data structure selection' gives
    the rule of thumb, and this module encodes it as a printed guidance table plus
    live examples. Lists are for ordered, mutable sequences: batches of records, a
    running history of losses, a queue of files to process. Dicts are for keyed
    lookups: the tokenizer vocabulary maps each word to an id, the configuration maps
    key names to values, and a metrics dict maps a run name to its score. Sets are
    for membership and deduplication: the corpus contains six deliberately
    duplicated documents, and dedupe_records() drops them by remembering seen
    contents in a set, turning 24 records into 18, because set membership is average
    O(1) while 'in list' scans every element. Tuples are for fixed-shape, immutable
    metadata: a batch shape like (6, 16) must never be edited in place, and tuples
    are hashable, so they can serve as dict keys and set members; the dedup key
    (label, token_ids) relies on exactly that property. The frozen dataclass
    TokenRecord follows the same immutability principle: once built, a record cannot
    be mutated by accident. Run the pipeline scenario to watch each structure in its
    natural habitat; the guidance table printed at the end summarizes when to reach
    for each one.

2.5 Assertion-based validation at function boundaries
    Errors are cheapest where they are born. A wrong shape or type that slips past
    a loader surfaces later as a cryptic training crash, or worse, as silently wrong
    numbers. The card's method 'Assertion-based validation' prescribes guards at
    function boundaries, and this module shows both tools. assert statements with
    messages state invariants that should be impossible to violate; run_self_checks()
    is built from them and doubles as the lightweight unit-test pass that the card's
    evaluation criteria ask for. Assertions document intent and can be disabled in
    optimized runs with python -O, so they suit internal sanity checks. For anything
    crossing an API boundary, such as a JSON file a human may edit or records from
    another team's script, the code raises TypeError or ValueError with informative
    messages instead, because those cannot be compiled away. The EdgeCaseLab drives
    fifteen probes through the validator: a missing key produces one ValueError
    listing every missing key at once; a string where an int is expected produces a
    TypeError naming the key, the expected type and the value received; None values,
    a boolean batch_size, a zero batch_size and a negative learning_rate are each
    rejected with a specific, actionable message. Every probe prints its outcome, and
    figure 2 shows them side by side. Keep the checks cheap, just a few isinstance
    calls, so validation stays enabled in production; that is the whole point.

2.6 Writing small reusable utility modules with imports
    The card's workflow ends with 'write a small utility module that will later be
    reused across the pipeline', and this file is that module compressed into one
    deliverable. Every public function carries type hints on its signature,
    strip_pad_tokens(token_ids: Sequence[int], pad_id: int) -> list[int], because
    hints are executable documentation: they tell the reader what crosses the
    boundary and give a type checker something to verify, which the card lists as an
    evaluation criterion. from __future__ import annotations keeps hints cheap by
    deferring their evaluation. The functions are small and single-purpose on
    purpose: the card flags functions longer than about fifty lines as a failure
    signal, and every helper here fits on one screen. Imports follow the standard
    layout, stdlib first (json, pathlib, random, sys, tempfile, time, dataclasses,
    typing), then third-party (matplotlib for figures only, numpy to seed the random
    generator), and the if __name__ == '__main__' guard makes the file both an
    importable library and a runnable demo: importing it defines the functions
    without triggering the demo, while executing the file runs main(). The exercise
    suite drives the utilities against a valid config and deliberately broken ones,
    and a config is even written to a temporary directory and read back with
    load_config_file() to prove the file-based path works. Treat this layout as a
    template: the later cards of the curriculum grow from exactly this skeleton.

2.7 Debugging the four classic Python pitfalls
    Four bugs account for a remarkable share of lost afternoons in ML code, and the
    card lists all of them; this module stages each as a runnable scenario with a
    buggy version, the observed damage, and the fix. Mutable default arguments: a
    function defined with log=[] shares one list across all calls, so 'epoch 2'
    mysteriously appears next to 'epoch 1' in a fresh call's log; the fix is a None
    sentinel plus a fresh list inside the function. Shadowing built-ins: local names
    list, dict and id silently replace the constructors, so list((4, 5)) later
    explodes with a confusing TypeError; renaming to token_list, options and
    record_id restores the built-ins. Integer vs float division: averaging token
    counts with // truncates 8.375 to 8 and turns a 0.75 success rate into 0, and
    negative numbers floor toward minus infinity (-7 // 2 is -4); use / for measured
    quantities and // only when you mean whole units. Mutating a list while
    iterating: removing pad tokens in place makes the iterator skip elements, so
    pads survive a filter that 'ran fine'; build a new list or iterate over a copy
    instead. Two more edges complete the set: averaging zero records raises a clear
    ValueError instead of a ZeroDivisionError, and wrong types raise TypeError with
    the received value printed. All of these are demonstrated in the pitfall and
    edge-case scenarios below.

3. Assumptions
--------------
- Runtime: Python 3.12.16 on Linux (verified), CPU-only, no network at run time;
  the code targets Python 3.10+ per the card.
- Libraries: ALL core logic is stdlib only (json, random, sys, tempfile, time,
  dataclasses, pathlib, typing, collections.abc). matplotlib 3.9.2 (Agg) is used
  ONLY to save the three figures; numpy 2.1.3 is imported ONLY for np.random.seed(42),
  the curriculum-wide seeding convention. torch IS installed in this environment
  but is deliberately NOT imported: this card is the pure-Python baseline, and a
  deep-learning framework would add nothing to a lesson about syntax while hiding
  the very language features being taught.
- Data format: config arrives as JSON text (an in-file constant, or a file in a
  temporary directory); records are frozen TokenRecord dataclasses held in memory.
- Determinism: everything comes from random.Random(42) plus module seeds; re-runs
  are identical except the two time.perf_counter timings (machine-dependent).
- Scope limits: no file I/O outside figures/ and tempfile.TemporaryDirectory; no
  real tokenizer - the card's tokenize() example is interpreted as a fixed word-to-id
  vocabulary lookup (stated interpretation, not a silent guess).
- pytest is optional in the card; testing is realized as run_self_checks(), an
  inline assert battery run by main() (single-file deliverable). The
  modules/packages objective is met via the import layout and __main__ guard.

4. Source Datasets
------------------
Dataset 1 - "MATH-001 synthetic tokenized-records corpus"
- Origin: synthetic; generated by this module with fixed seed 42 via
  random.Random(42); the module also calls random.seed(42) and np.random.seed(42)
  at import and in every entry point (convention).
- License: generated by this module, CC0.
- Size: 24 records; vocabulary of 24 content words plus the <pad> token (id 0);
  each record holds exactly 16 token ids (content ids 1..24 then <pad> fill); the
  last 6 records are deliberate content-copies of the first 6, powering the
  set-deduplication demo.
- Schema: doc_id: str ("doc_00".."doc_23"); label: str in {math, code, story};
  token_ids: tuple[int, ...] of length 16.
- Generation code location: generate_tokenized_corpus(), VOCAB_WORDS and
  WORD_TO_ID in the "synthetic corpus" part of this same file.

Dataset 2 - "MATH-001 training-config JSON"
- Origin: synthetic constant DEFAULT_CONFIG_JSON written by this module (also
  written to a temp file for the file-loading demo). License: generated by this
  module, CC0.
- Schema (CONFIG_SCHEMA): model_name str, vocab_size int, max_len int, batch_size
  int, learning_rate int or float, seed int.
- No scikit-learn bundled dataset is used: the card teaches language constructs,
  not modeling data.

5. Working Code
--------------
- TokenRecord: frozen dataclass for one tokenized document (hashable, so it works
  as a set/dict member).
- Config trio: validate_config() (required keys + types + bool exclusion),
  parse_json_config() (JSON text -> validated dict), load_config_file() (path ->
  validated dict); TrainingConfig.from_mapping() adds range checks and freezes.
- Record utilities: strip_pad_tokens() (comprehension filter, card example) and
  strip_pads_with_loop() (same logic as an explicit loop, for the
  comprehension-vs-loop comparison), batch_records(), stream_records()
  (generator), dedupe_records() (set), average_content_length() (float division),
  classify_doc() (if/elif/else).
- PipelineScenario: the happy path end to end; returns a PipelineSummary.
- EdgeCaseLab: labelled edge-case groups (empty input, missing values, wrong
  types, extreme values); every probe is a ValidationProbe.
- PitfallScenario base plus MutableDefaultPitfall, ShadowingPitfall,
  IntegerDivisionPitfall and MutateWhileIteratingPitfall: the card's four common
  pitfalls, each with buggy and fixed versions.
- Exercise1Solution, Exercise2Solution, Exercise3Solution: runnable answers to
  the section 9 exercises; plus eli5_walkthrough(), run_self_checks(), three
  figure functions and main().

6. ELI5 Code Walkthrough
------------------------
Call eli5_walkthrough() (or run the module and read "Step 5"). It narrates lists,
dicts, tuples, sets, comprehensions, generators and if/for with toy examples - a
toy train, labeled drawers, a sealed envelope, a sticker album, a candy sorter and
a candy dispenser - printing every value it computes.

7. Visualization
----------------
The module saves exactly three figures (all deterministic for seed 42):
- figures/MATH001_fig1_input_records.png - the raw input: per-record stacked bars
  of content tokens vs pad tokens, duplicated-record block highlighted.
- figures/MATH001_fig2_validation_result.png - the validation outcome: one bar
  per edge-case probe, green accepted vs red rejected, exception type labeled.
- figures/MATH001_fig3_pipeline_output.png - the pipeline output: total vs
  distinct content tokens per batch after <pad> filtering.

8. Expected Outcomes
--------------------
The module exits 0 in a few seconds, well inside the 240 s budget. Except for the
two perf_counter timings (machine-dependent), every value below is deterministic
for seed 42 and reproduces on every run.
- Step 0 (corpus): 24 records of exactly 16 token ids each; doc_18..doc_23 are
  content-copies of doc_00..doc_05; labels come from {math, code, story}.
- Step 1 (config): the constant JSON validates; the frozen config prints
  model_name='tiny-lm', vocab_size=24, max_len=16, batch_size=6,
  learning_rate=0.001, seed=42.
- Step 2 (pipeline): loop filter and comprehension filter return equal lists; 24
  records / batch_size 6 -> 4 batches of sizes [6, 6, 6, 6]; deduplication keeps
  18 of 24 records; 201 content tokens vs 183 pad tokens; average content length
  8.3750; vocabulary coverage 100.00%; length classes {'short': 10, 'medium': 7,
  'long': 7}. The timing lines are machine-dependent demonstrations (the
  comprehension helper also validates types, which adds overhead), not benchmarks.
- Step 3 (edge cases): 15 probes run; by construction 5 are accepted (empty-input
  and extreme-value cases that are documented, schema-valid behavior) and 10 are
  rejected with a named TypeError or ValueError.
- Step 4 (pitfalls): the mutable-default log grows ['epoch 1'] -> ['epoch 1',
  'epoch 2'] -> ['epoch 1', 'epoch 2', 'epoch 3'] while the fixed version stays
  clean; the shadowing demo raises TypeError for both list((4, 5)) and
  id(records), and the fixed names print [4, 5] plus a real object address; the
  division demo prints the truncated 201 // 24 = 8 next to the true average
  8.3750, plus 3 // 400 * 100 == 0 next to the true 0.75%, and -7 // 2 == -4; the
  mutation demo leaves [1, 2, 0, 3] after the buggy loop and [1, 2, 3] after both
  fixes.
- Step 5 (ELI5): the sticker album keeps 2 unique stickers out of 5 pasted; the
  candy sorter picks 3 red out of 5; the dispenser yields 'red' then 'green'.
- Step 6 (self-checks): all 10 inline checks pass and print a 10/10 line.
- Step 7 (exercises): the valid config loads; a missing batch_size key raises a
  ValueError naming it; vocab_size '24' raises a TypeError; the temp-file round
  trip loads 6 keys; the generator yields on demand, sums 201 content tokens
  without building a list, and is one-shot on a second pass; nested-loop pairs and
  comprehension pairs come out equal in content and length (201 pairs each); the
  printed timing is machine-dependent.
- Step 8 (figures): all three PNG files listed in section 7 exist under figures/
  and are non-blank.

9. Exercises
------------
Exercise 1 (from the card): write a function that loads a JSON config and
    validates required keys. Hints: json.loads raises JSONDecodeError, so catch it
    and re-raise as a ValueError with context; collect ALL missing keys in one
    pass before raising so the user fixes everything in a single edit; remember
    that bool is a subclass of int, so a plain isinstance(value, int) check lets
    True sneak through.
Exercise 2 (from the card): implement a generator that yields tokenized documents
    one at a time. Hints: put yield inside a for loop; prove the laziness with a
    print inside the generator body; consume the same generator object twice and
    watch what happens; compare sys.getsizeof() of the generator with the list it
    would produce.
Exercise 3 (from the card): convert a nested loop into a comprehension and
    compare readability. Hints: the comprehension's clause order mirrors the loop
    nesting (outer for first, then inner for, filter last); after two nested
    for-clauses, ask whether a plain loop would read better, because the card
    warns that overusing nested comprehensions hurts readability.

10. Exercise Solutions
----------------------
The three solutions are implemented as runnable dataclasses in this same file, per
the curriculum convention: Exercise1Solution (config loader with required-key and
type validation, plus a temp-file round trip), Exercise2Solution (a narrated
streaming generator and its one-shot behavior) and Exercise3Solution (nested loop
vs comprehension, equality assertion and a readability verdict). main() runs all
three under "Step 7".
"""

# Module: MATH-001 - Python Syntax, Data Structures, and Control Flow for ML
# 
# Purpose: single-file, runnable learning module for curriculum card MATH-001
# of the 37-card AI curriculum; pure-Python core logic, stdlib only.

from __future__ import annotations

import json
import random
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Sequence

import numpy as np  # only used to seed the RNG (curriculum-wide convention)

import matplotlib

matplotlib.use("Agg")  # headless backend: must be set BEFORE importing pyplot
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def _set_seeds() -> None:
    """Re-seed both RNGs so every entry point is reproducible (DRY helper).

    numpy is seeded purely to honor the curriculum-wide convention; no numpy
    math is used in this module.
    """
    random.seed(SEED)
    np.random.seed(SEED)


_set_seeds()  # seed at import time as the module contract requires


def section(title: str) -> None:
    """Print a banner so long console transcripts stay navigable."""
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# -- synthetic corpus (dataset 1 of section 4) -------------------------------

PAD_TOKEN = "<pad>"
PAD_ID = 0
VOCAB_WORDS: tuple[str, ...] = (
    "model", "token", "vector", "layer", "loss", "gradient", "batch", "epoch",
    "weight", "bias", "attention", "embedding", "softmax", "dropout",
    "learning", "rate", "optimizer", "training", "inference", "dataset",
    "prompt", "context", "shape", "mask",
)
# Dict comprehension building the tokenizer vocabulary: word -> id.
WORD_TO_ID: dict[str, int] = {PAD_TOKEN: PAD_ID} | {
    word: idx + 1 for idx, word in enumerate(VOCAB_WORDS)
}


@dataclass(frozen=True)
class TokenRecord:
    """One synthetic tokenized document.

    frozen makes instances immutable and hashable, so records can serve as set
    members and dict keys (needed by dedupe_records). token_ids is a tuple,
    not a list, for the same reason: fixed-shape metadata belongs in an
    immutable container.
    """

    doc_id: str
    label: str
    token_ids: tuple[int, ...]


def generate_tokenized_corpus(
    seed: int = SEED, n_records: int = 24, n_duplicates: int = 6, max_len: int = 16
) -> list[TokenRecord]:
    """Build the synthetic tokenized-records corpus described in section 4.

    Deterministic for a given seed: a local random.Random drives everything, so
    the corpus does not depend on global RNG state. The last n_duplicates
    records are replaced by content-copies of the first n_duplicates records so
    the set-deduplication demo has real work to do.
    """
    rng = random.Random(seed)
    labels = ("math", "code", "story")
    records: list[TokenRecord] = []
    for i in range(n_records):
        label = labels[rng.randrange(len(labels))]
        content_len = rng.randint(4, max_len - 2)  # 4..14 content tokens
        content = tuple(rng.randint(1, len(VOCAB_WORDS)) for _ in range(content_len))
        records.append(
            TokenRecord(f"doc_{i:02d}", label, content + (PAD_ID,) * (max_len - content_len))
        )
    # Plant duplicates: copy label+token_ids of the first records into the last
    # ones (doc ids stay unique so records remain distinguishable).
    for j in range(n_duplicates):
        source = records[j]
        target = records[n_records - n_duplicates + j]
        records[n_records - n_duplicates + j] = TokenRecord(
            target.doc_id, source.label, source.token_ids
        )
    return records


# -- training config: JSON loading + validation (dataset 2 of section 4) -----

CONFIG_SCHEMA: dict[str, tuple[type, ...]] = {
    "model_name": (str,),
    "vocab_size": (int,),
    "max_len": (int,),
    "batch_size": (int,),
    "learning_rate": (int, float),
    "seed": (int,),
}

DEFAULT_CONFIG_JSON = """{
  "model_name": "tiny-lm",
  "vocab_size": 24,
  "max_len": 16,
  "batch_size": 6,
  "learning_rate": 0.001,
  "seed": 42
}"""


def validate_config(
    config: Mapping[str, object], schema: Mapping[str, tuple[type, ...]]
) -> None:
    """Check that every required key exists with an allowed type.

    Raises ValueError when required keys are missing (ALL missing keys are
    listed at once so the user can fix them in a single edit) and TypeError
    when a value has the wrong type. bool is rejected wherever int is required
    because bool subclasses int, so isinstance(True, int) is True and True
    would sneak through.
    """
    missing = sorted(key for key in schema if key not in config)
    if missing:
        raise ValueError("config is missing required key(s): " + ", ".join(missing))
    for key in sorted(schema):
        allowed, value = schema[key], config[key]
        type_ok = isinstance(value, allowed) and not (
            isinstance(value, bool) and bool not in allowed
        )
        if value is None or not type_ok:
            expected = " or ".join(t.__name__ for t in allowed)
            raise TypeError(
                f"config key '{key}' must be {expected}, got "
                f"{type(value).__name__}: {value!r}"
            )


def parse_json_config(
    json_text: str, schema: Mapping[str, tuple[type, ...]]
) -> dict[str, object]:
    """Parse JSON text into a dict and validate it (card workflow step 2).

    The JSONDecodeError from json.loads is re-raised as a ValueError so callers
    only need to handle validation-style exceptions.
    """
    try:
        config = json.loads(json_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"config is not valid JSON: {exc}") from exc
    if not isinstance(config, dict):
        raise TypeError(f"config JSON must decode to an object, got {type(config).__name__}")
    validate_config(config, schema)
    return config


def load_config_file(
    path: Path, schema: Mapping[str, tuple[type, ...]]
) -> dict[str, object]:
    """Read a JSON config from disk and validate it (file-based variant)."""
    return parse_json_config(path.read_text(encoding="utf-8"), schema)


@dataclass(frozen=True)
class TrainingConfig:
    """Typed, immutable view of the JSON config.

    Freezing the config (card principle: immutable structures are safer for
    metadata) means no code downstream can quietly edit the run settings.
    """

    model_name: str
    vocab_size: int
    max_len: int
    batch_size: int
    learning_rate: float
    seed: int

    @classmethod
    def from_mapping(cls, config: Mapping[str, object]) -> TrainingConfig:
        """Validate types and ranges, then build the frozen config.

        Raises ValueError for right-type-but-wrong-range values, which a pure
        type check would happily accept.
        """
        validate_config(config, CONFIG_SCHEMA)
        if int(config["vocab_size"]) < 1:
            raise ValueError(f"vocab_size must be >= 1, got {config['vocab_size']!r}")
        if int(config["max_len"]) < 1:
            raise ValueError(f"max_len must be >= 1, got {config['max_len']!r}")
        if int(config["batch_size"]) < 1:
            raise ValueError(f"batch_size must be >= 1, got {config['batch_size']!r}")
        if float(config["learning_rate"]) <= 0:
            raise ValueError(f"learning_rate must be > 0, got {config['learning_rate']!r}")
        return cls(
            model_name=str(config["model_name"]),
            vocab_size=int(config["vocab_size"]),
            max_len=int(config["max_len"]),
            batch_size=int(config["batch_size"]),
            learning_rate=float(config["learning_rate"]),
            seed=int(config["seed"]),
        )


# -- record utilities (the card's "small utility module" workflow) ------------

def strip_pad_tokens(token_ids: Sequence[int], pad_id: int = PAD_ID) -> list[int]:
    """Drop pad ids from a token sequence (the card's comprehension example).

    This is the literal implementation of
    token_ids = [tok for tok in tokenize(text) if tok != pad_id]. Raises
    TypeError for non-list/tuple input or non-int elements, so the error
    surfaces here instead of deep inside a training loop.
    """
    if not isinstance(token_ids, (list, tuple)):
        raise TypeError(f"token_ids must be a list or tuple, got {type(token_ids).__name__}")
    bad = [t for t in token_ids if isinstance(t, bool) or not isinstance(t, int)]
    if bad:
        raise TypeError(f"token_ids must contain only ints; offending values: {bad[:5]!r}")
    return [tok for tok in token_ids if tok != pad_id]


def strip_pads_with_loop(token_ids: Sequence[int], pad_id: int = PAD_ID) -> list[int]:
    """Same result as strip_pad_tokens but with an explicit for-loop.

    Kept next to the comprehension on purpose: the module compares the two
    styles (use case 2.2) and asserts their outputs are equal.
    """
    kept: list[int] = []
    for tok in token_ids:
        if tok != pad_id:
            kept.append(tok)
    return kept


def batch_records(
    records: Sequence[TokenRecord], batch_size: int
) -> list[list[TokenRecord]]:
    """Group records into consecutive batches (use case: batched lists).

    An empty records list returns an empty batch list (documented behavior, not
    an error); a final partial batch is kept. bool is rejected for batch_size
    because it subclasses int and would silently mean batch_size=1.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError(f"batch_size must be int, got {type(batch_size).__name__}: {batch_size!r}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if not isinstance(records, (list, tuple)):
        raise TypeError(f"records must be a list or tuple, got {type(records).__name__}")
    return [list(records[i : i + batch_size]) for i in range(0, len(records), batch_size)]


def stream_records(records: Sequence[TokenRecord]) -> Iterator[TokenRecord]:
    """Generator: yield records one at a time (lazy, memory-bounded).

    Only the record currently being yielded needs to exist, which is how real
    pipelines walk corpora far larger than RAM.
    """
    for record in records:
        yield record


def dedupe_records(records: Sequence[TokenRecord]) -> list[TokenRecord]:
    """Keep the first record for each unique (label, token_ids) content.

    A set remembers what has been seen: membership tests are average O(1),
    versus scanning a list. The tuple key works because tuples are hashable.
    """
    seen: set[tuple[str, tuple[int, ...]]] = set()
    unique: list[TokenRecord] = []
    for record in records:
        key = (record.label, record.token_ids)
        if key not in seen:
            seen.add(key)
            unique.append(record)
    return unique


def average_content_length(records: Sequence[TokenRecord]) -> float:
    """Mean number of content (non-pad) tokens per record, via float division.

    Raises ValueError on empty input instead of letting a ZeroDivisionError
    escape from somewhere deeper.
    """
    if not records:
        raise ValueError("records is empty: cannot average zero records")
    total = sum(len(strip_pad_tokens(r.token_ids)) for r in records)  # genexp
    return total / len(records)  # NOT // : see IntegerDivisionPitfall


def classify_doc(content_length: int) -> str:
    """Bucket a document by content length with if/elif/else (conditionals)."""
    if content_length <= 6:
        return "short"
    elif content_length <= 10:
        return "medium"
    else:
        return "long"


# Card method "Data structure selection": the rule of thumb, printed by the
# happy-path scenario and applied throughout the module.
STRUCTURE_GUIDANCE: tuple[tuple[str, str, str], ...] = (
    ("list", "ordered, mutable, index by position", "batches, loss history, work queues"),
    ("dict", "key -> value mapping, lookup by key", "configs, vocabularies, metrics"),
    ("set", "unordered unique items, fast membership", "deduplication, seen-trackers"),
    ("tuple", "ordered, immutable, hashable", "tensor shapes, frozen metadata, keys"),
)


@dataclass(frozen=True)
class PipelineSummary:
    """Computed outcomes of the happy-path run; feeds figure 3 and section 8."""

    n_records: int
    n_unique: int
    batch_totals: list[int]
    batch_uniques: list[int]
    total_content: int
    total_pad: int
    avg_content_length: float
    vocab_coverage: float


@dataclass
class PipelineScenario:
    """Happy path: config -> filter pads -> batch -> dedupe -> statistics.

    Covers card workflow steps 2-5 with the comprehension/loop comparison, and
    prints the data-structure guidance table at the end.
    """

    config: TrainingConfig
    records: list[TokenRecord]

    def run(self) -> PipelineSummary:
        """Execute every stage and return the computed summary."""
        _set_seeds()
        cfg = self.config
        print(f"  loaded config: {cfg}")
        print("\n  comprehension vs explicit loop (strip <pad> tokens):")
        first = self.records[0]
        via_comp = strip_pad_tokens(first.token_ids)
        via_loop = strip_pads_with_loop(first.token_ids)
        assert via_comp == via_loop, "both styles must agree"
        print(f"    record {first.doc_id}: {len(first.token_ids)} raw tokens "
              f"-> {len(via_comp)} content tokens")
        print(f"    comprehension result == loop result: {via_comp == via_loop}")
        repeats = 500
        t0 = time.perf_counter()
        for _ in range(repeats):
            for record in self.records:
                strip_pad_tokens(record.token_ids)
        t_comp = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(repeats):
            for record in self.records:
                strip_pads_with_loop(record.token_ids)
        t_loop = time.perf_counter() - t0
        print(f"    timing {repeats} corpus passes (machine-dependent): comprehension "
              f"{t_comp:.4f}s, loop {t_loop:.4f}s")
        print("    (note: the comprehension helper also validates types, so its timing"
              " includes that extra work)")
        print("\n  batching (transform records into batched lists):")
        batches = batch_records(self.records, cfg.batch_size)
        sizes = [len(batch) for batch in batches]
        print(f"    {len(self.records)} records / batch_size {cfg.batch_size} -> "
              f"{len(batches)} batches with sizes {sizes}")
        print("\n  deduplication with a set (6 planted duplicates):")
        unique = dedupe_records(self.records)
        print(f"    {len(self.records)} records -> {len(unique)} unique contents")
        content_lengths = [len(strip_pad_tokens(r.token_ids)) for r in self.records]
        total_content = sum(content_lengths)
        total_pad = sum(r.token_ids.count(PAD_ID) for r in self.records)
        avg = average_content_length(self.records)
        coverage = len({t for r in self.records for t in r.token_ids if t != PAD_ID}) / cfg.vocab_size
        print(f"    total content tokens {total_content}, pad tokens {total_pad}")
        print(f"    average content length: {avg:.4f} tokens per record (float division)")
        print(f"    vocabulary coverage: {coverage:.2%} of {cfg.vocab_size} ids")
        counts = {"short": 0, "medium": 0, "long": 0}
        for length in content_lengths:
            counts[classify_doc(length)] += 1
        print(f"    length classes (if/elif/else): {counts}")
        batch_totals = [sum(len(strip_pad_tokens(r.token_ids)) for r in b) for b in batches]
        batch_uniques = [len({t for r in b for t in r.token_ids if t != PAD_ID}) for b in batches]
        print("\n  data-structure guidance (card method 'Data structure selection'):")
        for structure, when, examples in STRUCTURE_GUIDANCE:
            print(f"    {structure:6s} | {when:36s} | {examples}")
        return PipelineSummary(
            n_records=len(self.records), n_unique=len(unique),
            batch_totals=batch_totals, batch_uniques=batch_uniques,
            total_content=total_content, total_pad=total_pad,
            avg_content_length=avg, vocab_coverage=coverage,
        )


# -- edge cases and failure scenarios -----------------------------------------

@dataclass(frozen=True)
class ValidationProbe:
    """Outcome of one validation experiment (printed and drawn in figure 2)."""

    name: str
    accepted: bool
    error_type: str  # "" when accepted
    detail: str


def _run_probe(name: str, action: Callable[[], object], note: str = "") -> ValidationProbe:
    """Run one validation probe, catching the informative error (DRY helper)."""
    try:
        result = action()
        return ValidationProbe(name, True, "", note if note else repr(result)[:70])
    except (TypeError, ValueError) as exc:
        return ValidationProbe(name, False, type(exc).__name__, str(exc)[:90])


def _print_probe(probe: ValidationProbe) -> None:
    """One-line verdict for a probe (DRY helper)."""
    if probe.accepted:
        print(f"  [accepted] {probe.name}: {probe.detail}")
    else:
        print(f"  [rejected] {probe.name}: {probe.error_type}: {probe.detail}")


@dataclass
class EdgeCaseLab:
    """Labelled edge-case groups required by the module contract.

    Each group is a separate method: empty input, missing values, wrong
    types, extreme values. Every probe prints its outcome; figure 2 draws all.
    """

    def empty_input_case(self) -> list[ValidationProbe]:
        """Empty inputs: some are legal and documented, some must raise."""
        return [
            _run_probe("empty records list", lambda: batch_records([], 6),
                       note="returns [] - nothing to batch (documented)"),
            _run_probe("empty token tuple", lambda: strip_pad_tokens(()),
                       note="returns [] - zero content tokens"),
            _run_probe("average of zero records", lambda: average_content_length([])),
            _run_probe("empty JSON text", lambda: parse_json_config("", CONFIG_SCHEMA)),
        ]

    def missing_values_case(self) -> list[ValidationProbe]:
        """Missing keys and None values."""
        base = json.loads(DEFAULT_CONFIG_JSON)
        no_batch = {k: v for k, v in base.items() if k != "batch_size"}
        none_lr = dict(base, learning_rate=None)
        return [
            _run_probe("missing key 'batch_size'",
                       lambda: parse_json_config(json.dumps(no_batch), CONFIG_SCHEMA)),
            _run_probe("empty config object", lambda: parse_json_config("{}", CONFIG_SCHEMA)),
            _run_probe("learning_rate is None",
                       lambda: parse_json_config(json.dumps(none_lr), CONFIG_SCHEMA)),
        ]

    def wrong_type_case(self) -> list[ValidationProbe]:
        """Right-looking values with the wrong type."""
        base = json.loads(DEFAULT_CONFIG_JSON)
        str_vocab = dict(base, vocab_size="24")
        bool_batch = dict(base, batch_size=True)
        return [
            _run_probe("vocab_size as string '24'",
                       lambda: parse_json_config(json.dumps(str_vocab), CONFIG_SCHEMA)),
            _run_probe("batch_size as bool True",
                       lambda: parse_json_config(json.dumps(bool_batch), CONFIG_SCHEMA)),
            _run_probe("JSON array instead of object",
                       lambda: parse_json_config("[1, 2, 3]", CONFIG_SCHEMA)),
            _run_probe("records passed as dict", lambda: batch_records({"a": 1}, 6)),
            _run_probe("token_ids containing 'x'", lambda: strip_pad_tokens([1, "x", 0])),
        ]

    def extreme_value_case(self) -> list[ValidationProbe]:
        """Extreme values: schema-valid, so they pass; sanity is a domain call."""
        base = json.loads(DEFAULT_CONFIG_JSON)
        return [
            _run_probe("batch_size = 10**9", lambda: TrainingConfig.from_mapping(
                dict(base, batch_size=10 ** 9)),
                note="schema-valid: 1 batch holding all 24 records"),
            _run_probe("learning_rate = 1e12", lambda: TrainingConfig.from_mapping(
                dict(base, learning_rate=1e12)),
                note="schema-valid but suspicious - add domain range checks"),
            _run_probe("max_len = 999999999", lambda: TrainingConfig.from_mapping(
                dict(base, max_len=999_999_999)),
                note="schema-valid; memory risk is a semantic problem"),
        ]

    def run(self) -> list[ValidationProbe]:
        """Run all labelled groups, print each verdict, return every probe."""
        _set_seeds()
        groups = [
            ("empty input", self.empty_input_case()),
            ("missing values / missing keys", self.missing_values_case()),
            ("wrong types", self.wrong_type_case()),
            ("extreme values", self.extreme_value_case()),
        ]
        all_probes: list[ValidationProbe] = []
        for group_name, probes in groups:
            print(f"  case group: {group_name}")
            for probe in probes:
                _print_probe(probe)
            all_probes.extend(probes)
        accepted = sum(1 for probe in all_probes if probe.accepted)
        print(f"  -> {len(all_probes)} probes: {accepted} accepted, "
              f"{len(all_probes) - accepted} rejected with a named exception")
        return all_probes


# -- the four classic pitfalls (card "common_pitfalls") -----------------------

class PitfallScenario:
    """Base class shared by all pitfall demos (DRY: seeding, banner, order).

    Subclasses implement buggy() and fixed(); run() always shows the damage
    first, then the repair.
    """

    name = "pitfall"

    def run(self) -> None:
        """Show the buggy version, then the fixed version, under one banner."""
        _set_seeds()
        section(f"Pitfall: {self.name}")
        print("-- buggy version --")
        self.buggy()
        print("-- fixed version --")
        self.fixed()

    def buggy(self) -> None:
        """Demonstrate the damage the pitfall causes."""
        raise NotImplementedError

    def fixed(self) -> None:
        """Demonstrate the repair."""
        raise NotImplementedError


class MutableDefaultPitfall(PitfallScenario):
    """Card pitfall: 'Mutable default function arguments.'"""

    name = "mutable default arguments"

    def buggy(self) -> None:
        """A default list is created ONCE, at function-definition time."""

        def append_log(message: str, log: list[str] = []) -> list[str]:
            log.append(message)  # the default list is shared across ALL calls
            return log

        print(f"  call 1 -> {append_log('epoch 1')}")
        print(f"  call 2 -> {append_log('epoch 2')}   <- 'epoch 1' leaked in!")
        print(f"  call 3 -> {append_log('epoch 3')}   <- keeps growing")

    def fixed(self) -> None:
        """None sentinel + fresh list inside the function body."""

        def append_log(message: str, log: list[str] | None = None) -> list[str]:
            if log is None:
                log = []  # a NEW list is created on every call
            log.append(message)
            return log

        print(f"  call 1 -> {append_log('epoch 1')}")
        print(f"  call 2 -> {append_log('epoch 2')}   <- clean")


class ShadowingPitfall(PitfallScenario):
    """Card pitfall: 'Shadowing built-ins such as list, dict, or id.'"""

    name = "shadowing built-ins (list, dict, id)"

    def buggy(self) -> None:
        """Local names list/dict/id hide the real built-ins."""
        records = [4, 5]

        def shadowing_bug() -> None:
            list = [1, 2, 3]  # the demo IS the warning: these names shadow built-ins
            dict = {"a": 1}
            id = 99
            print(f"  local names look harmless: list={list}, dict={dict}, id={id}")
            try:
                list((4, 5))  # tries to CALL the list we just made
            except TypeError as exc:
                print(f"  list((4, 5)) -> TypeError: {exc}")
            try:
                id(records)  # tries to CALL the int 99
            except TypeError as exc:
                print(f"  id(records) -> TypeError: {exc}")

        shadowing_bug()

    def fixed(self) -> None:
        """Name variables after the DATA, never after the type."""

        def shadowing_fixed(records: list[int]) -> None:
            token_list, options, record_id = [1, 2, 3], {"a": 1}, 99
            print(f"  token_list={token_list}, options={options}, record_id={record_id}")
            print(f"  list((4, 5)) -> {list((4, 5))}   <- built-in still works")
            print(f"  id(records)  -> {id(records)}   <- real object identity")

        shadowing_fixed([4, 5])


@dataclass
class IntegerDivisionPitfall(PitfallScenario):
    """Card pitfall: 'Relying on integer division when float division is intended.'"""

    name = "int vs float division"
    records: list[TokenRecord]

    def buggy(self) -> None:
        """Show truncated averages and floored negatives from //."""
        total = sum(len(strip_pad_tokens(r.token_ids)) for r in self.records)
        n = len(self.records)
        print(f"  total content tokens = {total}, records = {n}")
        print(f"  total // n = {total // n}   <- truncated, plausible, silently wrong")
        print(f"  total / n  = {total / n:.4f}   <- the real average")
        print(f"  success rate: 3 // 400 * 100 = {3 // 400 * 100}% "
              f"(true value {3 / 400 * 100:.2f}%)")
        print(f"  floor surprise: -7 // 2 = {-7 // 2} (floors to -infinity, not -3)")

    def fixed(self) -> None:
        """Use / for measured quantities; // only when whole units are meant."""
        lengths = [float(len(strip_pad_tokens(r.token_ids))) for r in self.records[:5]]
        print(f"  first five exact lengths (floats): {lengths}")
        print("  rule of thumb: / for measurements and averages, // for counts of")
        print("  whole units (how many full batches fit), never for means.")


class MutateWhileIteratingPitfall(PitfallScenario):
    """Card pitfall: 'Mutating a list while iterating over it.'"""

    name = "mutating a list while iterating"

    def buggy(self) -> None:
        """Removing in place makes the iterator skip elements."""
        tokens = [1, 0, 0, 2, 0, 3]  # ids 1..3 are content, 0 is <pad>
        print(f"  before: {tokens}  (goal: remove every 0)")
        for tok in tokens:  # BUG: the list shrinks under the iterator's feet
            if tok == PAD_ID:
                tokens.remove(tok)
        print(f"  after : {tokens}  <- a 0 survived: the iterator skipped over it")

    def fixed(self) -> None:
        """Build a new list, or iterate over a copy."""
        tokens = [1, 0, 0, 2, 0, 3]
        print(f"  fix A (comprehension): {[t for t in tokens if t != PAD_ID]}")
        original = tokens
        for tok in list(tokens):  # iterate over a COPY of the list
            if tok == PAD_ID:
                original.remove(tok)  # mutate the original safely
        print(f"  fix B (iterate over a copy): {original}")


def all_pitfalls(records: Sequence[TokenRecord]) -> tuple[PitfallScenario, ...]:
    """Instantiate the four pitfall demos in card order."""
    return (
        MutableDefaultPitfall(),
        ShadowingPitfall(),
        IntegerDivisionPitfall(list(records)),
        MutateWhileIteratingPitfall(),
    )


# -- ELI5 walkthrough ---------------------------------------------------------

def eli5_walkthrough() -> None:
    """Narrate the core structures with toys, for a complete beginner.

    Every printed value is computed right here from toy data defined in this
    function; run the module and read along.
    """
    _set_seeds()
    section("ELI5 walkthrough: the bricks, explained with toys")
    print("A LIST is a toy train: cars keep their order, and you can add more.")
    train: list[str] = ["engine", "coal car", "caboose"]
    train.append("dining car")
    print(f"  train = {train}")
    print("\nA DICT is a shelf of labeled drawers: the label finds the thing.")
    drawers: dict[str, int] = {"socks": 3, "crayons": 12}
    drawers["stickers"] = 7
    print(f"  drawers = {drawers}; drawers['crayons'] = {drawers['crayons']}")
    print("\nA TUPLE is a sealed envelope: what is inside never changes.")
    box_shape: tuple[int, int] = (6, 16)  # 6 records of 16 tokens each
    print(f"  box_shape = {box_shape} - frozen forever")
    print("\nA SET is a sticker album that keeps only one of each sticker.")
    stickers: set[str] = set()
    for sticker in ("cat", "dog", "cat", "cat", "dog"):
        stickers.add(sticker)
    print(f"  pasted 5 stickers, kept {len(stickers)}: {sorted(stickers)}")
    print("\nA COMPREHENSION is a candy-sorting machine: it picks for you.")
    candies = ["red", "green", "red", "blue", "red"]
    red_only = [candy for candy in candies if candy == "red"]
    print(f"  candies = {candies}; red_only = {red_only}")
    print("\nA GENERATOR is a candy dispenser: one candy per press, no more.")
    dispenser = (candy for candy in candies)  # generator expression
    print(f"  press 1 -> {next(dispenser)}, press 2 -> {next(dispenser)}")
    print("\nIF and FOR are the recipe: check, then repeat.")
    for candy in candies:
        if candy == "red":
            print(f"    {candy}: keep it")
        else:
            print(f"    {candy}: not red, skip it")


# -- exercise solutions (sections 9 and 10) -----------------------------------

@dataclass
class Exercise1Solution:
    """Solution to Exercise 1: load a JSON config and validate required keys.

    load_and_validate() composes the module helpers (DRY) and returns a frozen,
    typed TrainingConfig. The card's hints are honored: JSON decode errors
    become ValueError, missing keys are reported together, and bool is rejected
    where int is required.
    """

    def load_and_validate(self, json_text: str) -> TrainingConfig:
        """Parse, validate and freeze a JSON training config."""
        return TrainingConfig.from_mapping(parse_json_config(json_text, CONFIG_SCHEMA))

    def run(self) -> None:
        """Show the valid case, two broken cases, and a file round trip."""
        _set_seeds()
        print(f"  1) valid config -> {self.load_and_validate(DEFAULT_CONFIG_JSON)}")
        no_batch = json.loads(DEFAULT_CONFIG_JSON)
        del no_batch["batch_size"]
        try:
            self.load_and_validate(json.dumps(no_batch))
        except ValueError as exc:
            print(f"  2) missing key -> ValueError: {exc}")
        str_vocab = json.loads(DEFAULT_CONFIG_JSON)
        str_vocab["vocab_size"] = "24"
        try:
            self.load_and_validate(json.dumps(str_vocab))
        except TypeError as exc:
            print(f"  3) wrong type  -> TypeError: {exc}")
        with tempfile.TemporaryDirectory() as tmp:  # cleaned up automatically
            cfg_path = Path(tmp) / "config.json"
            cfg_path.write_text(DEFAULT_CONFIG_JSON, encoding="utf-8")
            loaded = load_config_file(cfg_path, CONFIG_SCHEMA)
            print(f"  4) file round trip: loaded {len(loaded)} keys from {cfg_path.name}")


@dataclass
class Exercise2Solution:
    """Solution to Exercise 2: a generator that yields documents one at a time."""

    records: list[TokenRecord]

    def stream_documents(self) -> Iterator[TokenRecord]:
        """Yield records lazily; the print proves values appear on demand."""
        for record in self.records:
            print(f"    ... generator yielded {record.doc_id} only now (lazily)")
            yield record

    def run(self) -> None:
        """Pull records by hand, total the corpus, expose the one-shot rule."""
        _set_seeds()
        stream = self.stream_documents()
        print("  pulling documents one at a time with next():")
        for _ in range(3):
            rec = next(stream)
            content = len(strip_pad_tokens(rec.token_ids))
            print(f"    got {rec.doc_id}: label={rec.label}, {content} content tokens")
        total = sum(len(strip_pad_tokens(r.token_ids)) for r in stream_records(self.records))
        print(f"  total content tokens via generator expression (no list built): {total}")
        remaining = list(stream)  # the same generator object resumes where it left off
        print(f"  same generator object, continued: {len(remaining)} records left")
        exhausted = list(stream)  # a second full pass over the SAME object
        print(f"  same generator object again -> {len(exhausted)} records (one-shot!)")
        gen = stream_records(self.records)
        materialized = list(self.records)
        print(f"  sys.getsizeof(generator) = {sys.getsizeof(gen)} bytes vs the records "
              f"list object = {sys.getsizeof(materialized)} bytes (the list also keeps "
              f"{len(materialized)} records alive)")


@dataclass
class Exercise3Solution:
    """Solution to Exercise 3: nested loop vs comprehension, with a verdict."""

    records: list[TokenRecord]

    def pairs_nested_loop(self) -> list[tuple[str, int]]:
        """Explicit nested loop building (doc_id, token) pairs, pad excluded."""
        pairs: list[tuple[str, int]] = []
        for record in self.records:  # outer loop
            for token in record.token_ids:  # inner loop
                if token != PAD_ID:  # filter
                    pairs.append((record.doc_id, token))
        return pairs

    def pairs_comprehension(self) -> list[tuple[str, int]]:
        """Single comprehension; clause order mirrors the loop nesting."""
        return [
            (record.doc_id, token)
            for record in self.records  # outer for first
            for token in record.token_ids  # then inner for
            if token != PAD_ID  # filter last
        ]

    def run(self) -> None:
        """Build both, assert equality, time both, give the readability verdict."""
        _set_seeds()
        loop_pairs = self.pairs_nested_loop()
        comp_pairs = self.pairs_comprehension()
        print(f"  nested loop built {len(loop_pairs)} pairs; "
              f"comprehension built {len(comp_pairs)} pairs")
        assert loop_pairs == comp_pairs, "both constructions must agree"
        print("  assert loop_pairs == comp_pairs -> True (the check is free)")
        repeats = 200
        t0 = time.perf_counter()
        for _ in range(repeats):
            self.pairs_nested_loop()
        t_loop = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(repeats):
            self.pairs_comprehension()
        t_comp = time.perf_counter() - t0
        print(f"  timing {repeats} builds (machine-dependent): loop {t_loop:.4f}s "
              f"vs comprehension {t_comp:.4f}s")
        print("  readability verdict: two for-clauses plus one filter is the practical")
        print("  limit; the card warns overusing nested comprehensions hurts")
        print("  readability, so past that point an explicit loop with a well-named")
        print("  variable reads better.")


# -- inline unit tests (card evaluation: "unit tests for helper functions") ---

def run_self_checks() -> None:
    """Assert the helper contracts; prints a final 10/10 line.

    These are plain asserts: cheap invariants that can be stripped with
    `python -O`, which is exactly why user-facing validation raises
    exceptions instead of asserting (see EdgeCaseLab).
    """
    _set_seeds()
    passed = 0
    assert strip_pad_tokens([1, 0, 0, 2, 0, 3]) == [1, 2, 3]
    passed += 1
    assert strip_pad_tokens(()) == []
    passed += 1
    assert strip_pads_with_loop((5, 0, 6)) == strip_pad_tokens([5, 0, 6])
    passed += 1
    assert batch_records([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]
    passed += 1
    assert batch_records([], 3) == []
    passed += 1
    assert batch_records([1, 2, 3], 10) == [[1, 2, 3]]
    passed += 1
    records = generate_tokenized_corpus()
    assert len(records) == 24
    passed += 1
    assert len({(r.label, r.token_ids) for r in records}) == 18  # 6 planted duplicates
    passed += 1
    assert classify_doc(4) == "short" and classify_doc(8) == "medium"
    assert classify_doc(13) == "long"
    passed += 1
    for bad_call in (
        lambda: batch_records([1], 0),
        lambda: batch_records([1], True),
        lambda: average_content_length([]),
        lambda: strip_pad_tokens([1, "x"]),
    ):
        try:
            bad_call()
            raise AssertionError("expected TypeError or ValueError")
        except (TypeError, ValueError):
            pass
    passed += 1
    print(f"  self-checks passed: {passed}/10")


# -- visualization (section 7) -----------------------------------------------

def make_fig1_input_records(records: Sequence[TokenRecord]) -> Path:
    """Save figure 1: per-record content vs pad token counts (the raw input)."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "MATH001_fig1_input_records.png"
    idx = list(range(len(records)))
    content = [len(strip_pad_tokens(r.token_ids)) for r in records]
    pads = [r.token_ids.count(PAD_ID) for r in records]
    fig, ax = plt.subplots(figsize=(10.5, 5.0), constrained_layout=True)
    ax.axvspan(17.5, 23.5, color="#F7E6C4", alpha=0.55, zorder=0)
    ax.bar(idx, content, color="#4C72B0", label="content tokens (ids 1-24)")
    ax.bar(idx, pads, bottom=content, color="#C8C8C8", label="pad tokens (id 0, <pad>)")
    ax.set_title("MATH-001 synthetic corpus: content vs pad tokens per record (seed 42)")
    ax.set_xlabel("record index (doc_00 to doc_23, generation order)")
    ax.set_ylabel("token count")
    ax.set_xticks(idx)
    handles, _ = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#F7E6C4", alpha=0.55, label="duplicated records (dedup demo)"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")
    return path


def make_fig2_validation_result(probes: Sequence[ValidationProbe]) -> Path:
    """Save figure 2: accepted vs rejected validation probes."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "MATH001_fig2_validation_result.png"
    n = len(probes)
    ypos = list(range(n))
    colors = ["#55A868" if p.accepted else "#C44E52" for p in probes]
    accepted = sum(1 for p in probes if p.accepted)
    fig, ax = plt.subplots(figsize=(10.5, max(4.5, 0.4 * n + 1.4)), constrained_layout=True)
    ax.barh(ypos, [1] * n, color=colors, edgecolor="white")
    for y, probe in zip(ypos, probes):
        label = "ok" if probe.accepted else probe.error_type
        ax.text(0.5, y, label, ha="center", va="center", color="white",
                fontsize=8, fontweight="bold")
    ax.set_yticks(ypos, [p.name for p in probes], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["rejected (raised)", "accepted"])
    ax.set_xlabel("validation outcome")
    ax.set_ylabel("validation probe")
    ax.set_title(f"MATH-001 validation probes: {accepted} accepted, {n - accepted} rejected")
    ax.legend(
        handles=[
            Patch(facecolor="#55A868", label="accepted (valid or documented)"),
            Patch(facecolor="#C44E52", label="rejected (TypeError / ValueError)"),
        ],
        loc="upper left", bbox_to_anchor=(1.01, 1.0),
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")
    return path


def make_fig3_pipeline_output(summary: PipelineSummary) -> Path:
    """Save figure 3: total vs distinct content tokens per batch."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / "MATH001_fig3_pipeline_output.png"
    x = list(range(len(summary.batch_totals)))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9.0, 5.0), constrained_layout=True)
    bars_total = ax.bar([i - width / 2 for i in x], summary.batch_totals, width,
                        color="#4C72B0", label="content tokens (total)")
    bars_unique = ax.bar([i + width / 2 for i in x], summary.batch_uniques, width,
                         color="#DD8452", label="distinct token ids")
    ax.bar_label(bars_total, fontsize=8, padding=2)
    ax.bar_label(bars_unique, fontsize=8, padding=2)
    ax.set_xticks(x, [f"batch {i}" for i in x])
    ax.set_xlabel("batch (batch_size = 6 records each)")
    ax.set_ylabel("token count")
    ax.set_ylim(0, max(summary.batch_totals) * 1.18)
    ax.set_title("After <pad> filtering: total vs distinct content tokens per batch")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")
    return path


# -- driver -------------------------------------------------------------------

def main() -> None:
    """Run every scenario in a readable order and save all figures."""
    _set_seeds()
    section("MATH-001: Python Syntax, Data Structures, and Control Flow for ML")
    print(f"  Python {sys.version.split()[0]} | seed {SEED} | figures: {FIGURES_DIR}")

    section("Step 0: the synthetic dataset (docstring section 4)")
    records = generate_tokenized_corpus()
    first = records[0]
    print(f"  vocabulary: {len(VOCAB_WORDS)} content words + <pad> (id {PAD_ID})")
    print(f"  generated {len(records)} records of {len(first.token_ids)} token ids each")
    print(f"  example record: doc_id={first.doc_id!r}, label={first.label!r}")
    print(f"  token_ids={first.token_ids}")
    print("  the last 6 records are planted duplicates for the set-dedup demo")

    section("Step 1: JSON config loading and validation (card workflow)")
    config = TrainingConfig.from_mapping(parse_json_config(DEFAULT_CONFIG_JSON, CONFIG_SCHEMA))
    print(f"  validated and frozen: {config}")

    section("Step 2: happy-path record pipeline")
    summary = PipelineScenario(config, records).run()

    section("Step 3: edge cases and failure scenarios (empty / missing / wrong / extreme)")
    probes = EdgeCaseLab().run()

    section("Step 4: the four classic pitfalls (card 'common_pitfalls')")
    for pitfall in all_pitfalls(records):
        pitfall.run()

    section("Step 5: ELI5 walkthrough")
    eli5_walkthrough()

    section("Step 6: self-checks (inline unit tests for the helpers)")
    run_self_checks()

    section("Step 7: exercise solutions (docstring sections 9 and 10)")
    Exercise1Solution().run()
    Exercise2Solution(records).run()
    Exercise3Solution(records).run()

    section("Step 8: figures (docstring section 7)")
    make_fig1_input_records(records)
    make_fig2_validation_result(probes)
    make_fig3_pipeline_output(summary)

    section("Run complete")
    print(f"  figures saved under {FIGURES_DIR}")
    print("  every section finished; seed 42 makes the whole run reproducible")


if __name__ == "__main__":
    main()
