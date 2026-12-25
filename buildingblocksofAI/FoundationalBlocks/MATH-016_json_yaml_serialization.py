"""
MATH-016: JSON, YAML, and Data Serialization (AI curriculum, card 16 of 37)
===========================================================================
A self-contained learning module. Run `python3 MATH-016_json_yaml_serialization.py`.

#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


1. Concept Summary (ELI5)
-------------------------
Serialization is packing your toys into labeled boxes so a friend can carry
them home; deserialization is unpacking the boxes back into toys. JSON is a
very strict packing style — quotes, braces, no extra commas — so any friend
can unpack it. YAML is a friendlier style that reads like an indented list
and allows little sticky notes (comments), but its looseness means the word
"yes" can quietly turn into "True" while you are not looking. A schema is
the packing checklist the grown-up writes so nobody forgets the toothbrush:
it says which boxes must exist and what may go inside each one. This module
packs boxes, unpacks them, checks them against checklists, and deliberately
breaks a few so you learn to recognize the sound they make.

2. Use Cases
------------
Seven use cases, each mapped to the card's content (core_content, use_cases,
limitations_and_risks, common_pitfalls, controls_or_best_practices).

UC1 - Defining training configurations
Nearly every serious training run is launched from a configuration file
rather than hard-coded constants, because separation of code and
configuration is a core reliability practice. A typical YAML config names
the model (hidden size, number of layers, vocabulary size), the optimizer
(learning rate, weight decay), and the data (dataset path, batch size,
number of epochs). YAML is preferred here because it supports comments, so
each field can carry a one-line explanation of why its value was chosen,
and because anchors let you define a defaults block once and merge it into
several sections without copy-paste drift. The module demonstrates writing
this file, reloading it with yaml.safe_load, and verifying that the nested
dictionaries survive the round trip unchanged. It then reproduces the
failure modes a beginner will actually hit: a tab character used for
indentation, which YAML's scanner rejects outright; the word yes, which
YAML 1.1 quietly parses as the boolean True instead of the string you
meant; and calling yaml.load without a Loader, which PyYAML 6 refuses
because untrusted YAML can otherwise construct arbitrary Python objects.
Each mistake is triggered deliberately inside a temporary directory and
caught with a targeted exception, so you learn to read the real error
messages instead of fearing them. The payoff is a config file your
teammates can read, diff, and trust, and a run whose behavior is fully
described by a file rather than by tribal memory of who edited the code.

UC2 - Storing instruction-response datasets as JSONL
Instruction-tuning datasets such as prompt/response pairs are almost always
shipped as JSONL — one independent JSON object per line — rather than as one
giant JSON array, and this module shows why. A single 2 GB JSON array cannot
be loaded incrementally: the parser must read the whole document before the
first record is usable, and a truncated download becomes unrecoverable.
JSONL streams: you read a line, parse it with json.loads, validate it, and
move on, so a forty-million-record corpus can be processed with constant
memory and can even be resumed mid-file after a crash. The module
generates a synthetic training-metrics log in this format and streams it —
once to compute per-epoch mean losses, and once in Exercise 3 with
deliberately corrupted lines, showing that one bad record costs you one
skipped line instead of the whole file. Records are written compactly with
separators=(',', ':') because indentation is meaningless when each line is
parsed independently, and raw newline characters never appear inside a
record, which is exactly what makes line-by-line splitting safe. The format
also composes with everyday tooling: grep, wc -l, and shuf operate on it
natively, and appending new records is O(1) with no rewrite of the file.
For ML specifically, JSONL is the native shape of training logs, evaluation
dumps, and inference request traces, which is why the card names
record-oriented data as JSONL's canonical use case. After this module you
can build a streaming dataset reader in a dozen lines.

UC3 - Documenting model metadata and tokenizer vocabularies
Model cards and tokenizer files are JSON documents that other tools must
read without your code present, which makes them a natural fit for the
strictest format in this module. A tokenizer vocabulary is literally a
dictionary mapping token strings to integer ids — plus a handful of
reserved special tokens such as <pad>, <unk>, <bos>, and <eos> — and JSON
represents it directly. The module builds such a vocabulary (46 entries:
4 reserved tokens plus digits, letters, and punctuation), writes it with
json.dump using indent=2 and sort_keys=True so diffs between versions are
stable and reviewable, reloads it, and asserts full round-trip fidelity.
Two JSON traits matter here. First, keys are always strings: an
integer-keyed Python dict silently becomes string-keyed after a round trip,
and two distinct Python keys 1 and '1' collide into a single JSON key, so
vocabulary entries must be designed as strings from the start. Second, JSON
has exactly one number family, so ids survive as integers, but
floating-point metadata can expose representation artifacts; versions and
sizes therefore belong in integers or strings. The module also demonstrates
that Python's json module writes NaN and Infinity by default even though
the JSON specification forbids them, and how allow_nan=False turns a silent
interop bug into a loud error before your vocabulary file poisons a
downstream Rust or JavaScript loader. This is metadata as a contract, not
as a comment.

UC4 - Saving configs alongside checkpoints for reproducibility
A training run that cannot be reconstructed is a training run you cannot
debug, so the card's workflow ends by archiving the validated config next
to the model weights. The module simulates exactly that: it writes
config.json and a small NumPy weight array into a per-run directory,
reloads the config from disk, and re-validates it, so the archived copy is
provably the one the run launched with. The key detail is round-trip
fidelity — writing a Python object and reading it back must yield an equal
object, and the module makes both directions of failure visible. A tuple
becomes a list after a JSON round trip; an integer key becomes a string;
NaN sneaks through Python's encoder but crashes strict parsers elsewhere.
Each demo serializes, deserializes, and compares with ==, printing an
explicit PASS or FAIL with the differing types, because a config that
silently drifts between save and load is precisely how runs become
irreproducible. Versioning interacts here too: because configs are plain
text, they diff cleanly in git, and a saved copy lets you answer "which
learning rate produced this checkpoint?" without archaeology. The module's
exercise set closes the loop by reloading the archived config and verifying
it against the same schema used at launch, so a checkpoint directory is
self-describing. Reproducibility is evaluated by exactly two tests in the
card — invalid configs fail early, and configs are saved with checkpoints
— and both are demonstrated here as runnable behavior rather than as
advice.

UC5 - Streaming and aggregating training metrics logs
Training loops emit metrics as JSONL because each step's record is written
once and read many times by different consumers, and this module builds the
consumer side. A synthetic log is generated deterministically (seed 42,
3 epochs x 20 steps) with fields step, epoch, loss, and lr, then
aggregated in a single streaming pass: open the file, iterate line by
line, skip blanks, json.loads each line, validate each record against a
small schema of required keys and types, and accumulate running sums per
epoch. Memory stays flat regardless of log size because no list of records
is ever materialized — the same code pattern scales from a laptop debug run
to a multi-gigabyte production log. The aggregation also demonstrates
failure isolation: when a line is malformed or fails validation, the error
is counted by category (JSON syntax versus schema violation) and the pass
continues, which mirrors how a monitoring job should tolerate one
corrupted line from a preempted worker without dropping the whole epoch.
Output is a small table of per-epoch mean losses plus line-level
statistics, and the same result feeds the module's second figure, which
draws the pipeline as a flow diagram next to the actually computed loss
curve. The card's evaluation criterion — validation coverage — is directly
visible here: every record passes through the same FieldSpec checks used
for top-level configs, so a log line with a string loss or a missing epoch
is caught by name, not discovered later as a NaN in a chart.

UC6 - Validating configs against a schema to fail early
The most expensive config error is the one that surfaces at hour 30 of a
40-hour training run, so the card's single named method is config
validation: load the file, check required keys exist, check value types
and ranges, and raise informative errors. The module implements this as a
ConfigValidator built from FieldSpec entries — each declaring a key, its
allowed types, and optional bounds or allowed values — and the same
validator is reused for model configs, JSONL log records, and exercise
solutions, keeping the logic DRY. The checks target the classic silent
failures. Type confusion: the string '3' is not the integer 3, and JSON
round-trips preserve that distinction, so a learning rate quoted as '0.1'
must be rejected. Boolean confusion: in Python, True is an instance of
int, so an "epochs: true" would pass a naive isinstance check; the
validator rejects booleans for integer fields. Range errors: a negative
batch size or a dropout of 7.0 parses perfectly and then destroys a run,
so bounds are part of the schema. Unknown keys produce a message with a
closest-match suggestion from difflib — 'warmup_stepz' points at
'warmup_steps' — catching typos that would otherwise be silently ignored.
The loader half is covered too: an empty file and a UTF-8 BOM are both
converted from cryptic parse errors into messages naming the file and the
fix. Validation here is strict, loud, and early: a config error caught at
launch costs seconds, not the run.

UC7 - Versioning and comparing configuration files across runs
Configs drift: you tune a learning rate on Tuesday, a batch size on
Wednesday, and by Friday nobody remembers which combination produced the
best checkpoint. The card lists this both as a limitation (configs drift
from defaults if not versioned) and as a pitfall (editing configs in place
without history), and the module addresses it with two concrete
techniques. First, canonical serialization: writing JSON with
sort_keys=True and YAML through safe_dump produces byte-stable output, so
git diffs show only real semantic changes instead of random key reordering;
the module demonstrates a diff-friendly write-and-reload of the same
config. Second, layered configuration with explicit precedence: a
defaults.yaml holds the baseline, an experiment.yaml overrides a handful
of fields, and Exercise 2 implements a recursive deep-merge in which
override values win at every nesting level without mutating the base
dict. This is how real frameworks combine a repository default, a
cluster-level override, and a per-experiment tweak — and because the
merge is pure, the same base can back several parallel experiments. The
module also shows YAML anchors as an in-file version of layering: a
defaults block is defined once with &defaults and merged into multiple
sections with <<:, so shared values are updated in one place. The
combination — readable formats in git, archived copies beside checkpoints,
and scripted precedence merging — turns configuration from folklore into
an artifact you can diff, review, and reproduce. The exercises then have
you build the merge machinery yourself.

3. Assumptions
--------------
- Environment: Python 3.12.16, Linux, CPU-only (2 cores), no network at
  run time; json (stdlib), PyYAML 6.0.3, numpy 2.1.3, matplotlib 3.9.2
  (Agg backend, headless). PyYAML implements YAML 1.1, so yes/no/on/off
  parse as booleans — a documented risk, never relied upon.
- pydantic is listed as optional in the card; it is NOT used (a
  hand-rolled ConfigValidator teaches the schema concepts with no extra
  dependency). Binary formats (pickle, safetensors) and the formal JSON
  Schema language are also out of scope.
- All file writes go to tempfile.TemporaryDirectory(); only the two
  figures persist on disk (under figures/).
- Interpretations of ambiguous card fields (stated, not guessed):
  * "JSONL" = UTF-8 text, exactly one JSON object per line, no raw
    newlines inside a record (RFC 8259 + the JSON Lines convention).
  * "anchors briefly" = one short merge-key demo (<<: *anchor).
  * "wrong encoding" is demonstrated as a UTF-8 BOM, the most common
    encoding bug for configs shared between Linux and Windows.
  * The readability scores in figure 1 are the author's qualitative
    teaching aid, not measured data.
  * The unsafe yaml.load demo relies on PyYAML 6 refusing to run
    without a Loader; no unsafe payload is ever executed.
- Card context: foundational prerequisite card; related cards MATH-013,
  MATH-014, MATH-037.

4. Source Datasets
------------------
All data is synthetic, generated inside this module with fixed seeds, and
released as CC0 (no external datasets, no network access, nothing
fabricated):

- Tokenizer vocabulary (TokenizerVocab.build_default): 4 reserved special
  tokens (<pad>, <unk>, <bos>, <eos> with ids 0-3) plus 42 characters
  (0-9, a-z, and !?.,'-: with ids 4-45) = 46 entries. No randomness.
- Training config dicts (HappyPathScenarios, exercises): literal Python
  dicts written to files inside a temp dir. No randomness.
- JSONL metrics log (MetricsLogAggregator.generate_records, reused by
  Exercise 3): seed 42 via numpy.random.default_rng(42). Scenario 7 uses
  3 epochs x 20 steps = 60 records with loss =
  linspace(1.8, 0.6, epochs)[epoch] + Normal(0, 0.05) and
  lr = 3e-4 * 0.95**step; fields are
  {step: int, epoch: int, loss: float, lr: float}. The Exercise 3 log uses
  4 epochs x 25 steps = 100 valid records plus exactly 1 blank line,
  1 truncated-JSON line, and 1 schema-violating line (counts fixed by
  construction).
- Checkpoint weights (HappyPathScenarios.demo_config_with_checkpoint): a
  4x2 float array from default_rng(42), used only to show a config being
  archived beside an artifact.

Determinism: every generator re-seeds locally with default_rng(seed), so
outputs do not depend on call order; module import additionally sets
random.seed(42) and np.random.seed(42), and main() re-seeds both.

5. Working Code
---------------
- ConfigValidationError, FieldSpec, ConfigValidator — schema-driven
  validation (required keys, types, ranges, choices, unknown-key hints).
- load_config_file — safe JSON/YAML loading shared by every demo (empty
  file and BOM handling in one place).
- reject_duplicate_keys — object_pairs_hook that makes duplicate JSON keys
  loud instead of silently last-wins.
- NumpySafeEncoder — json encoder mapping numpy types to built-ins.
- round_trip_report / mark — serialize-deserialize-compare and PASS/FAIL
  helpers reused everywhere (DRY).
- TokenizerVocab — character vocabulary saved as JSON (the motivating
  example), with save, reload, and fidelity check.
- HappyPathScenarios — five demos: JSON config round trip; YAML nesting
  and anchors; tokenizer vocab; numpy arrays through JSON; config archived
  beside a checkpoint.
- SerializationEdgeCases — ten deliberate failures: trailing comma,
  duplicate keys, NaN/Infinity, type confusion ('3' vs 3, bool vs int),
  tuple and int-key loss, empty file, UTF-8 BOM, YAML yes/NO booleans,
  tab indentation, yaml.load without a Loader.
- MetricsLogAggregator + AggregationResult — deterministic synthetic log
  (seed 42) written as JSONL, then streamed, validated, and aggregated
  per epoch with per-category skip counts.
- Exercise1Solution / Exercise2Solution / Exercise3Solution — runnable
  answers to the exercises in section 9.

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): it packs a tiny "lunchbox" dict into a JSON string,
unpacks it, compares before and after, checks it against a checklist
(a schema), and politely skips a squished (corrupt) note — narrated in
plain language suitable for a complete beginner.

7. Visualization
----------------
Saved under figures/ (relative to this file):
- figures/MATH016_fig1_serialization_format_matrix.png — feature and
  readability matrix comparing JSON, YAML, and JSONL.
- figures/MATH016_fig2_jsonl_pipeline.png — the streaming JSONL pipeline
  as a flow diagram, next to the actual per-epoch mean losses it produced.

8. Expected Outcomes
-------------------
Running this module prints one section per scenario and exits 0.
- Scenario 1 (JSON round trip): equality prints PASS; pretty form uses
  indent=2 + sorted keys; compact form has no spaces; no RNG involved.
- Scenario 2 (YAML): merged model section reports optimizer='sgd'
  (override wins) while inheriting weight_decay=0.01 and
  gradient_clip=1.0 from the anchor; safe_dump -> safe_load = PASS.
- Scenario 3 (vocab): exactly 46 entries; ids <pad>->0, 0->4, a->14,
  ':'->45 (fixed by construction); reloaded JSON equals original (PASS).
- Scenario 4 (numpy): raw json.dumps on numpy values raises TypeError;
  tolist() and NumpySafeEncoder both yield [0.0, 0.25, 0.5, 0.75, 1.0]
  from np.linspace(0, 1, 5); round trip compares equal (PASS).
- Scenario 5 (config + checkpoint): run dir lists checkpoint.npz and
  config.json; reloaded config equals launched config (PASS).
- Scenario 6 (edge cases): each failure prints the real exception class
  and first message line — JSONDecodeError (trailing comma; BOM),
  ConfigValidationError (duplicate-key hook), ValueError (allow_nan=False),
  yaml ScannerError (tab indent), TypeError (yaml.load without Loader);
  silent dangers (last-wins duplicates, int-key collision, tuple -> list,
  yes -> True) print before/after values.
- Scenario 7 (JSONL): 60 records, valid=60, all skip counters 0;
  per-epoch mean losses strictly decreasing (deterministic under seed 42:
  epoch levels differ by ~0.6, per-mean noise ~0.01).
- ELI5 walkthrough: the lunchbox dict round-trips PASS; the squished
  note is skipped with a friendly message.
- Exercise 1: valid config passes; broken copy raises one
  ConfigValidationError listing exactly 4 problems (missing vocab_size,
  dropout as a string, activation not in choices, unknown key
  'warmup_stepz' suggested as 'warmup_steps').
- Exercise 2: merged optimizer.lr is 3e-4, weight_decay stays 0.01,
  train.epochs is 5, base dict provably unmodified (all PASS).
- Exercise 3: 100 valid records over 4 epochs, strictly decreasing
  means; skipped blank=1, json_syntax=1, schema=1 (exact by construction).
- Both figure files exist under figures/ and are non-blank.

9. Exercises
------------
Exercise 1 — Config validator for a model config.
  Write a JSON model config (model_name, hidden_size, num_layers,
  vocab_size, dropout, activation, warmup_steps), load it from disk, and
  validate it so that a missing key, a wrong type ('0.1' vs 0.1), an
  out-of-range value, a bad enum choice, and a typo'd key name each fail
  loudly. Hint: build a tuple of FieldSpec entries and reuse
  ConfigValidator with allow_unknown=False; test one valid and one broken
  config. Solution: class Exercise1Solution.

Exercise 2 — Merge two YAML configs with precedence.
  Given defaults.yaml and experiment.yaml, produce the effective config in
  which override values win at every nesting level, without mutating
  either input. Hint: recurse into dicts, copy everything else, and
  afterwards assert the base dict is unchanged. Solution: class
  Exercise2Solution.

Exercise 3 — Stream a JSONL metrics log.
  Aggregate the average training loss per epoch from a .jsonl log in one
  streaming pass, tolerating blank and malformed lines. Hint: iterate the
  file line by line, count failures by category (blank / JSON syntax /
  schema), accumulate (sum, count) per epoch, and never materialize the
  full list of records. Solution: class Exercise3Solution.

10. Exercise Solutions
----------------------
Each exercise is implemented as a runnable dataclass in this same file (the
exercise-as-solution-class convention): Exercise1Solution validates a
model config against a schema, Exercise2Solution merges two YAML configs
with precedence, and Exercise3Solution streams a JSONL log with malformed
lines and aggregates mean loss per epoch. main() runs all three.
"""

# MATH-016: JSON, YAML, and Data Serialization
# 
# Purpose: self-contained learning module for card MATH-016 of a 37-card
#          AI curriculum. Teaches JSON/YAML/JSONL serialization, schema
#          validation, round-trip fidelity, and numpy conversion pitfalls.
# Run:     python3 MATH-016_json_yaml_serialization.py   (~5 s, CPU only)

from __future__ import annotations

import difflib
import json
import random
import tempfile
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import yaml

import matplotlib

matplotlib.use("Agg")  # headless backend: must be set before importing pyplot

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

SEED = 42  # fixed seed for every synthetic dataset in this module
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Seed at import time AND in every entry point (see main), per the guide.
random.seed(SEED)
np.random.seed(SEED)


def section(title: str) -> None:
    """Print a clearly delimited section header for the module output."""
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def mark(ok: bool) -> str:
    """Return PASS or FAIL — one helper so every check prints the same way."""
    return "PASS" if ok else "FAIL"


class ConfigValidationError(ValueError):
    """Raised when a config or record violates its schema.

    Subclasses ValueError (not TypeError) because the *content* of the
    file is wrong, not its Python type; the message always names the
    source and lists every problem found, not just the first.
    """


@dataclass(frozen=True)
class FieldSpec:
    """One schema entry: what a single config key must look like.

    `expected` is the allowed Python type (or tuple of types) AFTER the
    file has been parsed by json/yaml. `minimum`/`maximum` are optional
    numeric bounds, `choices` an optional allow-list of values, and
    `description` is used to make error messages informative.
    """

    key: str
    expected: type | tuple[type, ...]
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[Any, ...] | None = None
    description: str = ""

    def __post_init__(self) -> None:
        # Normalize a bare type like `int` into a 1-tuple so the validator
        # can treat every spec identically (DRY).
        if isinstance(self.expected, type):
            object.__setattr__(self, "expected", (self.expected,))
        else:
            object.__setattr__(self, "expected", tuple(self.expected))

    @property
    def type_names(self) -> str:
        """Readable type list for error messages, e.g. 'int or float'."""
        return " or ".join(t.__name__ for t in self.expected)


def type_matches(value: Any, expected: type) -> bool:
    """True if `value` is an acceptable instance of `expected` for configs.

    Why not plain isinstance: in Python `bool` is a subclass of `int`, so
    isinstance(True, int) is True — a config {"epochs": true} must NOT
    pass an int field. JSON also has one number family, so int values are
    accepted for float fields, but booleans never are.
    """
    if expected is bool:
        return isinstance(value, bool)
    if expected is int and isinstance(value, bool):
        return False
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, expected)


@dataclass
class ConfigValidator:
    """Schema-driven validator: required keys, types, ranges, choices.

    This is the module's DRY core: the same validator class checks model
    configs, JSONL log records, and the exercise configs. It raises one
    ConfigValidationError listing EVERY problem (never just the first), so a
    user can fix a broken config in a single edit round-trip.
    """

    specs: tuple[FieldSpec, ...]
    allow_unknown: bool = True  # unknown keys warn (True) or raise (False)

    def validate(self, config: Mapping[str, Any], source: str = "config") -> dict[str, Any]:
        """Validate `config` against the specs; return it unchanged.

        Raises TypeError if config is not a mapping at all, and
        ConfigValidationError (with all problems listed) otherwise.
        """
        if not isinstance(config, Mapping):
            raise TypeError(
                f"{source}: expected a JSON/YAML object (dict), "
                f"got {type(config).__name__}"
            )
        known = {spec.key for spec in self.specs}
        errors: list[str] = []
        for key in config:
            if key in known:
                continue
            suggestion = difflib.get_close_matches(key, known, n=1)
            hint = f" (did you mean '{suggestion[0]}'?)" if suggestion else ""
            if self.allow_unknown:
                # A soft warning catches typos without breaking forward
                # compatibility when the schema simply lags behind.
                print(f"  warning [{source}]: unknown key '{key}'{hint}")
            else:
                errors.append(f"unknown key '{key}'{hint}")
        for spec in self.specs:
            if spec.key not in config:
                note = f" ({spec.description})" if spec.description else ""
                errors.append(f"missing required key '{spec.key}'{note}")
                continue
            value = config[spec.key]
            if not any(type_matches(value, t) for t in spec.expected):
                errors.append(
                    f"key '{spec.key}': expected {spec.type_names}, "
                    f"got {type(value).__name__} {value!r}"
                )
                continue
            if spec.choices is not None and value not in spec.choices:
                errors.append(
                    f"key '{spec.key}': {value!r} not in allowed "
                    f"choices {list(spec.choices)}"
                )
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if spec.minimum is not None and value < spec.minimum:
                    errors.append(
                        f"key '{spec.key}': {value!r} is below the "
                        f"minimum {spec.minimum}"
                    )
                if spec.maximum is not None and value > spec.maximum:
                    errors.append(
                        f"key '{spec.key}': {value!r} is above the "
                        f"maximum {spec.maximum}"
                    )
        if errors:
            raise ConfigValidationError(
                f"{source} failed validation:\n  - " + "\n  - ".join(errors)
            )
        return dict(config)

    def validate_file(self, path: Path, source: str | None = None) -> dict[str, Any]:
        """Load a JSON/YAML file safely and validate it in one call."""
        return self.validate(load_config_file(path), source or path.name)


def load_config_file(path: Path) -> dict[str, Any]:
    """Safely load a JSON or YAML config file into a dict.

    Shared by every demo and exercise (DRY). Handles the two loader-level
    traps in one place: a UTF-8 BOM (read with utf-8-sig, which strips it)
    and an empty file (yaml.safe_load returns None for empty input, so we
    raise an informative error ourselves).
    """
    text = path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ConfigValidationError(
            f"{path.name}: file is empty — expected a JSON/YAML object"
        )
    if path.suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(text)  # safe_load: never constructs objects
    else:
        data = json.loads(text)
    if not isinstance(data, dict):
        raise ConfigValidationError(
            f"{path.name}: top level must be an object/dict, "
            f"got {type(data).__name__}"
        )
    return data


def reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """object_pairs_hook that makes duplicate JSON keys loud.

    Standard json.loads silently keeps the LAST value for a duplicated
    key. Passing this hook turns that silent last-wins behavior into a
    ConfigValidationError naming the key and both values.
    """
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ConfigValidationError(
                f"duplicate JSON key '{key}': last value would silently "
                f"win ({result[key]!r} -> {value!r})"
            )
        result[key] = value
    return result


class NumpySafeEncoder(json.JSONEncoder):
    """JSON encoder that converts numpy types to plain built-ins.

    json has no idea what an ndarray or np.int64 is, so it raises
    TypeError. One encoder fixes every numpy shape (DRY): arrays become
    lists, numpy scalars become Python scalars. Note the trap this class
    documents: np.float64 SUBCLASSES float, so it serializes by accident
    while np.float32 does not — portability argues for converting all
    numpy values explicitly.
    """

    def default(self, o: Any) -> Any:
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        return super().default(o)  # let json raise its normal TypeError


def round_trip_report(obj: Any, **dumps_kwargs: Any) -> tuple[bool, Any, str]:
    """Serialize obj to JSON, parse it back, and compare.

    Returns (equal, restored, text). Round-trip fidelity is the module's
    core reproducibility test: a config that changes when saved and
    reloaded is how runs quietly stop being reproducible.
    """
    text = json.dumps(obj, **dumps_kwargs)
    restored = json.loads(text)
    return obj == restored, restored, text


@dataclass
class TokenizerVocab:
    """Character-level tokenizer vocabulary — the motivating example.

    Real tokenizer and model metadata files are JSON for exactly this
    shape: a string->int mapping plus a few reserved special tokens. The
    ids are fixed by construction: specials occupy 0-3, characters 4-45.
    """

    special_tokens: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")
    token_to_id: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build_default(cls) -> TokenizerVocab:
        """Build the fixed 46-entry vocabulary (no randomness)."""
        regular = "0123456789abcdefghijklmnopqrstuvwxyz!?.,'-:"
        token_to_id = {tok: i for i, tok in enumerate(cls.special_tokens)}
        offset = len(cls.special_tokens)
        token_to_id.update({tok: offset + i for i, tok in enumerate(regular)})
        return cls(special_tokens=cls.special_tokens, token_to_id=token_to_id)

    def to_config_dict(self) -> dict[str, Any]:
        """The plain dict that gets written to disk."""
        return {
            "format": "char-level-vocab",
            "version": 1,
            "special_tokens": list(self.special_tokens),
            "token_to_id": dict(self.token_to_id),
        }

    def save(self, path: Path) -> None:
        """Write pretty, key-sorted JSON so version diffs are stable."""
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_config_dict(), fh, indent=2, sort_keys=True)
            fh.write("\n")


class HappyPathScenarios:
    """Five happy-path demos: the everyday, working side of serialization."""

    def demo_json_config_round_trip(self) -> None:
        """Write and reload a training config with json.dumps/loads."""
        config = {
            "model_name": "tiny-lm",
            "hidden_size": 128,
            "num_layers": 4,
            "dropout": 0.1,
            "optimizer": {"name": "adamw", "lr": 3e-4, "weight_decay": 0.01},
            "dataset": {"path": "data/train.jsonl", "batch_size": 32},
            "seed": 42,
        }
        pretty = json.dumps(config, indent=2, sort_keys=True)
        compact = json.dumps(config, separators=(",", ":"))
        print("  pretty form (configs: indent=2, sort_keys=True for reviewable diffs):")
        for line in pretty.splitlines():
            print("   ", line)
        print("  compact form (records: no wasted bytes):")
        print("   ", compact[:90] + "...")
        equal, restored, _ = round_trip_report(config, indent=2, sort_keys=True)
        print(f"  round trip identical: {mark(equal)} (restored == {restored == config})")
        print("  note: JSON keys are always strings — int keys would silently")
        print("        become strings (see edge case 5 below)")

    def demo_yaml_nested_and_anchors(self) -> None:
        """Nested YAML config with an anchor and a merge key (<<:)."""
        yaml_text = (
            "defaults: &defaults\n"
            "  optimizer: adam\n"
            "  weight_decay: 0.01\n"
            "  gradient_clip: 1.0\n"
            "\n"
            "model:\n"
            "  <<: *defaults\n"
            "  optimizer: sgd      # override just this inherited field\n"
            "  hidden_size: 256\n"
            "\n"
            "data:\n"
            "  <<: *defaults\n"
            "  batch_size: 32\n"
        )
        print("  YAML source (with a comment and an anchor):")
        for line in yaml_text.splitlines():
            print("   ", line)
        config = yaml.safe_load(yaml_text)
        model = config["model"]
        print(f"  merged model section: {model}")
        print(f"  anchor inherited weight_decay={model['weight_decay']}, "
              f"local override optimizer={model['optimizer']!r}")
        # safe_dump -> safe_load must give back the same structure.
        dumped = yaml.safe_dump(config, sort_keys=True)
        equal = yaml.safe_load(dumped) == config
        print(f"  yaml safe_dump -> safe_load round trip: {mark(equal)}")

    def demo_tokenizer_vocab(self) -> None:
        """Save and reload a tokenizer vocabulary as JSON."""
        vocab = TokenizerVocab.build_default()
        print(f"  built vocabulary: {len(vocab.token_to_id)} entries "
              f"({len(vocab.special_tokens)} reserved special tokens)")
        print(f"  sample ids: <pad> -> {vocab.token_to_id['<pad>']}, "
              f"0 -> {vocab.token_to_id['0']}, "
              f"a -> {vocab.token_to_id['a']}, "
              f": -> {vocab.token_to_id[':']}")
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "vocab.json"
            vocab.save(path)
            text = path.read_text(encoding="utf-8")
            print("  first lines of vocab.json:")
            for line in text.splitlines()[:4]:
                print("   ", line)
            loaded = json.loads(text)
            print(f"  reload equals original config dict: "
                  f"{mark(loaded == vocab.to_config_dict())}")

    def demo_numpy_serialization(self) -> None:
        """numpy values have no native JSON form — show both standard fixes."""
        arr = np.linspace(0.0, 1.0, 5)
        payload = {"step": np.int64(7), "scale": np.float32(0.5), "weights": arr}
        try:
            json.dumps(payload)
            print("  unexpected: raw numpy payload serialized (should not happen)")
        except TypeError as exc:
            print(f"  plain json.dumps refuses numpy types: {exc}")
        fix1 = {
            "step": int(payload["step"]),
            "scale": float(payload["scale"]),
            "weights": payload["weights"].tolist(),  # ndarray -> nested lists
        }
        print(f"  fix 1, explicit tolist()/int()/float(): {json.dumps(fix1)}")
        fix2_text = json.dumps(payload, cls=NumpySafeEncoder)
        print(f"  fix 2, NumpySafeEncoder:                {fix2_text}")
        restored = json.loads(fix2_text)["weights"]
        print(f"  weights round trip: {restored}; equal to the array: "
              f"{mark(bool(np.allclose(arr, restored)))}")
        print("  trap: np.float64 subclasses float and serializes 'by accident';")
        print("        np.float32 and np.int64 do not — convert explicitly.")

    def demo_config_with_checkpoint(self) -> None:
        """Archive the validated config beside a checkpoint, then reload it."""
        schema = (
            FieldSpec("model_name", str, description="run identifier"),
            FieldSpec("learning_rate", float, minimum=1e-6, maximum=1.0),
            FieldSpec("epochs", int, minimum=1, maximum=100),
            FieldSpec("batch_size", int, minimum=1, maximum=4096),
        )
        validator = ConfigValidator(specs=schema)
        config = {
            "model_name": "tiny-lm",
            "learning_rate": 3e-4,
            "epochs": 3,
            "batch_size": 32,
        }
        validator.validate(config, source="config.json")  # validate BEFORE launch
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td) / "run_20260101"
            run_dir.mkdir()
            with (run_dir / "config.json").open("w", encoding="utf-8") as fh:
                json.dump(config, fh, indent=2, sort_keys=True)
            rng = np.random.default_rng(SEED)
            np.savez(run_dir / "checkpoint.npz", weights=rng.normal(size=(4, 2)))
            print("  run directory contents:",
                  ", ".join(sorted(p.name for p in run_dir.iterdir())))
            reloaded = load_config_file(run_dir / "config.json")
            validator.validate(reloaded, source="archived config.json")
            print(f"  reloaded config equals launched config: {mark(reloaded == config)}")
            print("  the checkpoint directory is now self-describing — the run can")
            print("  be reconstructed exactly (the card's reproducibility workflow).")


class SerializationEdgeCases:
    """Ten deliberate failures — learn the error messages, not just the rules."""

    @staticmethod
    def _show_failure(label: str, func: Callable[[], Any]) -> None:
        """Run func; print the exception class + first message line if it raises.

        A deliberate catch-all: this class exists to demonstrate failures,
        so we display the real error rather than letting it propagate.
        """
        try:
            result = func()
        except Exception as exc:  # noqa: BLE001 - educational catch-all
            first = str(exc).splitlines()[0] if str(exc) else "(no message)"
            print(f"  {label}: {type(exc).__name__}: {first}")
        else:
            print(f"  {label}: no error (returned {result!r})")

    def trailing_comma(self) -> None:
        """JSON rejects trailing commas (YAML happens to accept them — know both)."""
        print("\n-- edge 1: trailing comma in JSON")
        bad = '{"learning_rate": 0.1,}'
        self._show_failure("json.loads with a trailing comma", lambda: json.loads(bad))
        print(f"  without the comma it parses: {json.loads('{"learning_rate": 0.1}')}")

    def duplicate_keys(self) -> None:
        """Duplicate JSON keys: the last one silently wins — unless you hook it."""
        print("\n-- edge 2: duplicate JSON keys")
        silent = json.loads('{"learning_rate": 0.1, "learning_rate": 0.01}')
        print(f"  silent default behavior: {silent}  (the 0.1 vanished, no warning)")
        self._show_failure(
            "json.loads with reject_duplicate_keys hook",
            lambda: json.loads(
                '{"learning_rate": 0.1, "learning_rate": 0.01}',
                object_pairs_hook=reject_duplicate_keys,
            ),
        )

    def nonstandard_numbers(self) -> None:
        """NaN and Infinity are NOT valid JSON, but Python writes them by default."""
        print("\n-- edge 3: NaN and Infinity are non-standard JSON")
        nan_text = json.dumps({"loss": float("nan")})
        print(f"  json.dumps(nan) writes {nan_text!r} — invalid strict JSON")
        print(f"  json.loads happily reads it back: {json.loads(nan_text)} "
              "(other parsers may crash)")
        self._show_failure(
            "json.dumps(..., allow_nan=False)",
            lambda: json.dumps({"loss": float("inf")}, allow_nan=False),
        )
        print("  control: exporters should use allow_nan=False so bad values fail")
        print("  at write time, not at read time in someone else's language.")

    def type_confusion(self) -> None:
        """The string '3' is not the integer 3; bool is an int in Python."""
        print("\n-- edge 4: type confusion — '3' vs 3, bool vs int")
        confused = json.loads('{"epochs": "3", "use_amp": 1}')
        print(f"  parsed: {confused}  (epochs is a str; use_amp is an int as a bool)")
        print(f"  isinstance(True, int) is {isinstance(True, int)} — naive int "
              "checks accept booleans!")
        schema = (
            FieldSpec("epochs", int, minimum=1, maximum=100),
            FieldSpec("use_amp", bool),
        )
        try:
            ConfigValidator(specs=schema).validate(confused, source="confused.json")
        except ConfigValidationError as exc:
            print("  validator catches both problems:")
            for line in str(exc).splitlines():
                print("   ", line)
        on_yaml = yaml.safe_load("mode: on\nversion: 3")
        print(f"  YAML 1.1: 'mode: on' parses to {on_yaml!r} — quote values "
              "('mode': 'on') if you mean text")

    def tuple_and_int_key_loss(self) -> None:
        """Silent data loss: tuples become lists; int keys become (colliding) strings."""
        print("\n-- edge 5: silent data loss on round trip")
        equal, restored, text = round_trip_report({"schedule": (10, 20)})
        print(f"  tuple: (10, 20) -> {text} -> {restored['schedule']!r}; "
              f"equal: {equal}")
        mixed = {1: "first", "1": "second"}
        mixed_text = json.dumps(mixed)
        print(f"  int-key collision: {mixed} -> {mixed_text}")
        print(f"  ... and parsing it back keeps only: {json.loads(mixed_text)}")

    def empty_file(self, tmp: Path) -> None:
        """An empty file is not valid JSON; yaml.safe_load returns None."""
        print("\n-- edge 6: empty file")
        path = tmp / "empty.json"
        path.write_text("", encoding="utf-8")
        self._show_failure("json.loads on empty text",
                           lambda: json.loads(path.read_text(encoding="utf-8")))
        print(f"  yaml.safe_load on empty text returns: "
              f"{yaml.safe_load(path.read_text(encoding='utf-8'))!r} (silent None!)")
        self._show_failure("load_config_file on empty file",
                           lambda: load_config_file(path))

    def wrong_encoding(self, tmp: Path) -> None:
        """A UTF-8 BOM (common from Windows editors) breaks strict JSON readers."""
        print("\n-- edge 7: wrong encoding — UTF-8 BOM")
        path = tmp / "bom.json"
        path.write_text('{"seed": 42}', encoding="utf-8-sig")
        bom_text = path.read_text(encoding="utf-8")  # wrong: BOM survives as \ufeff
        self._show_failure("json.loads on BOM text", lambda: json.loads(bom_text))
        fixed = load_config_file(path)  # reads with utf-8-sig, which strips the BOM
        print(f"  fix: read with encoding='utf-8-sig' -> {fixed}")

    def yaml_yes_no_booleans(self) -> None:
        """YAML 1.1 turns yes/no/on/off — and even NO — into booleans."""
        print("\n-- edge 8: YAML 1.1 booleans (the Norway problem)")
        parsed = yaml.safe_load("use_amp: yes\nsave_logs: no\ncountry: NO")
        print(f"  parsed: {parsed}  ('NO' became False)")
        quoted = yaml.safe_load("country: 'NO'\nanswer: 'yes'")
        print(f"  quoted values stay strings: {quoted}")

    def yaml_tab_error(self) -> None:
        """YAML forbids tabs for indentation — the classic copy-paste failure."""
        print("\n-- edge 9: tab characters cannot indent YAML")
        tabbed = "model:\n\tname: tiny-lm"
        self._show_failure("yaml.safe_load on tab-indented text",
                           lambda: yaml.safe_load(tabbed))
        spaced = "model:\n    name: tiny-lm"
        print(f"  spaces work: {yaml.safe_load(spaced)}")

    def unsafe_load_refused(self) -> None:
        """PyYAML 6 refuses yaml.load without a Loader — and for good reason."""
        print("\n-- edge 10: yaml.load without a Loader")
        self._show_failure("yaml.load('a: 1')", lambda: yaml.load("a: 1"))
        print("  PyYAML 6 makes you choose: yaml.safe_load for data;")
        print("  yaml.load(x, Loader=...) only for files you fully trust.")
        print("  (Unsafe YAML can construct arbitrary Python objects — the")
        print("  classic deserialization attack. Use safe_load. Always.)")

    def run_all(self, tmp: Path) -> None:
        """Run all ten edge-case demos in order."""
        self.trailing_comma()
        self.duplicate_keys()
        self.nonstandard_numbers()
        self.type_confusion()
        self.tuple_and_int_key_loss()
        self.empty_file(tmp)
        self.wrong_encoding(tmp)
        self.yaml_yes_no_booleans()
        self.yaml_tab_error()
        self.unsafe_load_refused()


@dataclass
class AggregationResult:
    """Per-epoch aggregates plus line-level parsing statistics."""

    epochs: tuple[int, ...]
    mean_losses: tuple[float, ...]
    counts: tuple[int, ...]
    valid_lines: int
    blank_lines: int
    json_errors: int
    schema_errors: int


class MetricsLogAggregator:
    """Write and stream-aggregate a JSONL training-metrics log.

    JSONL (JSON Lines): a text file where every line is one independent
    JSON object. Streaming means we never hold the whole file in memory:
    records are read, validated, and folded into running sums one at a
    time, so memory stays flat for a log of any size.
    """

    RECORD_SPEC: tuple[FieldSpec, ...] = (
        FieldSpec("step", int, minimum=0, description="global optimizer step"),
        FieldSpec("epoch", int, minimum=0, description="epoch index"),
        FieldSpec("loss", float, minimum=0.0, description="training loss"),
        FieldSpec("lr", float, minimum=0.0, description="learning rate"),
    )

    def __init__(self) -> None:
        self._validator = ConfigValidator(specs=self.RECORD_SPEC)

    @staticmethod
    def generate_records(epochs: int = 3, steps_per_epoch: int = 20,
                         seed: int = SEED) -> list[dict[str, Any]]:
        """Deterministic synthetic log: loss decays linearly across epochs.

        Every call re-seeds with default_rng(seed), so the output is
        identical regardless of when or how often it runs.
        """
        rng = np.random.default_rng(seed)
        base = np.linspace(1.8, 0.6, num=epochs)  # per-epoch loss level
        records: list[dict[str, Any]] = []
        step = 0
        for epoch in range(epochs):
            for _ in range(steps_per_epoch):
                records.append({
                    "step": step,
                    "epoch": epoch,
                    "loss": round(float(base[epoch] + rng.normal(0.0, 0.05)), 6),
                    "lr": round(3e-4 * (0.95 ** step), 8),
                })
                step += 1
        return records

    @staticmethod
    def write_log(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
        """Write records one per line, compactly (indentation is meaningless in JSONL)."""
        with path.open("w", encoding="utf-8") as fh:
            for record in records:
                fh.write(json.dumps(record, separators=(",", ":")) + "\n")

    def stream_and_aggregate(self, path: Path) -> AggregationResult:
        """One streaming pass: parse, validate, and aggregate mean loss per epoch.

        Malformed or invalid lines are skipped and counted by category, so
        one corrupt line from a preempted worker never drops the whole log.
        """
        sums: dict[int, float] = {}
        counts: dict[int, int] = {}
        valid = blank = json_errs = schema_errs = 0
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    blank += 1
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    json_errs += 1
                    print(f"  line {lineno}: skipped (JSON syntax: {exc.msg})")
                    continue
                try:
                    self._validator.validate(record, source=f"{path.name}:line {lineno}")
                except ConfigValidationError as exc:
                    schema_errs += 1
                    print(f"  line {lineno}: skipped (schema: {str(exc).splitlines()[0]})")
                    continue
                sums[record["epoch"]] = sums.get(record["epoch"], 0.0) + record["loss"]
                counts[record["epoch"]] = counts.get(record["epoch"], 0) + 1
                valid += 1
        epochs = tuple(sorted(sums))
        return AggregationResult(
            epochs=epochs,
            mean_losses=tuple(sums[e] / counts[e] for e in epochs),
            counts=tuple(counts[e] for e in epochs),
            valid_lines=valid,
            blank_lines=blank,
            json_errors=json_errs,
            schema_errors=schema_errs,
        )

    @classmethod
    def demo(cls) -> AggregationResult:
        """Happy path: generate a clean log, write it, stream it, aggregate it."""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "metrics.jsonl"
            records = cls.generate_records(epochs=3, steps_per_epoch=20, seed=SEED)
            cls.write_log(path, records)
            print(f"  wrote metrics.jsonl with {len(records)} records; first line:")
            print(f"  {json.dumps(records[0], separators=(',', ':'))}")
            result = cls().stream_and_aggregate(path)
        for epoch, mean, count in zip(result.epochs, result.mean_losses, result.counts):
            print(f"  epoch {epoch}: mean loss {mean:.4f} over {count} records")
        print(f"  stats: valid={result.valid_lines}, blank={result.blank_lines}, "
              f"json_errors={result.json_errors}, schema_errors={result.schema_errors}")
        decreasing = all(a > b for a, b in zip(result.mean_losses, result.mean_losses[1:]))
        print(f"  per-epoch means strictly decreasing (expected): {decreasing}")
        return result


def eli5_walkthrough() -> None:
    """Narrate serialization in plain words, with toy data.

    Speaks as if to a 5-year-old: pack the lunchbox (serialize), unpack it
    (deserialize), check the packing checklist (schema), and throw away a
    squished note (a corrupt line) instead of going hungry.
    """
    section("ELI5 walkthrough: the lunchbox note")
    lunch = {"sandwich": "peanut butter", "apples": 1, "napkin": True}
    print("Our toys are a tiny Python dictionary:", lunch)
    note = json.dumps(lunch, indent=2, sort_keys=True)
    print("Packing it up (that is called 'serializing') makes one strict text note:")
    for line in note.splitlines():
        print(" ", line)
    unpacked = json.loads(note)
    print("Unpacking the note (that is called 'deserializing') gives it back:",
          unpacked)
    print("Are the toys the same as before? ->", mark(unpacked == lunch))
    checklist = ConfigValidator(specs=(
        FieldSpec("sandwich", str),
        FieldSpec("apples", int, minimum=0, maximum=5),
        FieldSpec("napkin", bool),
    ))
    checklist.validate(lunch, source="lunchbox")
    print("The packing checklist (a 'schema') says every box is present and")
    print("filled with the right kind of thing — no missing toothbrush.")
    squished = '{"sandwich": "jam", "apples": 2, "napkin": false'
    try:
        json.loads(squished)
    except json.JSONDecodeError as exc:
        print("One note got squished in the bag (a corrupt line). We skip it")
        print(f"politely instead of going hungry. The box says: {exc.msg}.")
    print("That is the whole idea: pack, unpack, check the checklist, skip")
    print("the squished notes.")


@dataclass
class Exercise1Solution:
    """Exercise 1: parse a model config JSON and validate it against a schema.

    Demonstrates the card's 'invalid configs fail early' criterion: the
    valid config passes silently, while the broken copy fails BEFORE any
    training starts, with every problem listed in one message.
    """

    SCHEMA: ClassVar[tuple[FieldSpec, ...]] = (
        FieldSpec("model_name", str, description="run identifier"),
        FieldSpec("hidden_size", int, minimum=16, maximum=4096),
        FieldSpec("num_layers", int, minimum=1, maximum=96),
        FieldSpec("vocab_size", int, minimum=1000, maximum=200000),
        FieldSpec("dropout", float, minimum=0.0, maximum=0.9),
        FieldSpec("activation", str, choices=("relu", "gelu", "silu")),
        FieldSpec("warmup_steps", int, minimum=0, maximum=10000),
    )

    VALID_CONFIG: ClassVar[dict[str, Any]] = {
        "model_name": "tiny-lm",
        "hidden_size": 128,
        "num_layers": 4,
        "vocab_size": 32000,
        "dropout": 0.1,
        "activation": "gelu",
        "warmup_steps": 250,
    }

    BROKEN_CONFIG: ClassVar[dict[str, Any]] = {
        "model_name": "tiny-lm",
        "hidden_size": 128,
        "num_layers": 4,
        "dropout": "0.1",        # string where a number is required
        "activation": "tanh",    # not one of the allowed choices
        "warmup_stepz": 250,     # typo'd key name
        # vocab_size is missing entirely
    }

    def run(self) -> None:
        """Validate one good and one broken config; only the good one launches."""
        validator = ConfigValidator(specs=self.SCHEMA, allow_unknown=False)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for name, cfg in (("model_config.json", self.VALID_CONFIG),
                              ("model_config_broken.json", self.BROKEN_CONFIG)):
                (tmp / name).write_text(
                    json.dumps(cfg, indent=2, sort_keys=True), encoding="utf-8")
            loaded = load_config_file(tmp / "model_config.json")
            validator.validate(loaded, source="model_config.json")
            print("  valid config: PASS — validated before launch (silence is success)")
            try:
                validator.validate(
                    load_config_file(tmp / "model_config_broken.json"),
                    source="model_config_broken.json",
                )
            except ConfigValidationError as exc:
                print("  broken config: FAIL — the loud, early failure we want:")
                for line in str(exc).splitlines():
                    print("   ", line)


@dataclass
class Exercise2Solution:
    """Exercise 2: merge two YAML configs with override precedence.

    deep_merge recurses into nested dicts; override values win at every
    level; neither input is mutated (the merge is pure, so one baseline can
    back many experiments).
    """

    BASE_YAML: ClassVar[str] = (
        "model:\n"
        "  hidden_size: 128\n"
        "  num_layers: 4\n"
        "optimizer:\n"
        "  name: adam\n"
        "  lr: 0.001\n"
        "  weight_decay: 0.01\n"
        "train:\n"
        "  epochs: 3\n"
        "  batch_size: 32\n"
    )

    OVERRIDE_YAML: ClassVar[str] = (
        "optimizer:\n"
        "  lr: 0.0003\n"
        "train:\n"
        "  epochs: 5\n"
        "  batch_size: 64\n"
    )

    @staticmethod
    def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
        """Recursive merge where `override` wins at every nesting level."""
        merged: dict[str, Any] = dict(base)
        for key, value in override.items():
            if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
                merged[key] = Exercise2Solution.deep_merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    def run(self) -> None:
        """Load both files with safe_load, merge, and verify the precedence rules."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            base_path = tmp / "defaults.yaml"
            override_path = tmp / "experiment.yaml"
            base_path.write_text(self.BASE_YAML, encoding="utf-8")
            override_path.write_text(self.OVERRIDE_YAML, encoding="utf-8")
            base = yaml.safe_load(base_path.read_text(encoding="utf-8"))
            override = yaml.safe_load(override_path.read_text(encoding="utf-8"))
            before = json.dumps(base, sort_keys=True)  # canonical snapshot
            merged = self.deep_merge(base, override)
            print("  effective config after merge (override wins, base fills gaps):")
            for line in yaml.safe_dump(merged, sort_keys=True).strip().splitlines():
                print("   ", line)
            checks = [
                ("override lr wins", merged["optimizer"]["lr"] == 3e-4),
                ("base weight_decay preserved", merged["optimizer"]["weight_decay"] == 0.01),
                ("override epochs wins", merged["train"]["epochs"] == 5),
                ("base hidden_size preserved", merged["model"]["hidden_size"] == 128),
                ("base dict unmodified", json.dumps(base, sort_keys=True) == before),
            ]
            for label, ok in checks:
                print(f"  {label}: {mark(ok)}")


@dataclass
class Exercise3Solution:
    """Exercise 3: stream a JSONL metrics log and aggregate mean loss per epoch.

    Reuses the deterministic record generator and the shared record schema
    (DRY), but implements its own streaming loop: read line by line, skip
    and count bad lines by category, accumulate (sum, count) per epoch,
    and never materialize the full record list.
    """

    def run(self) -> None:
        """Aggregate 4 epochs of metrics while tolerating 3 broken lines."""
        records = MetricsLogAggregator.generate_records(
            epochs=4, steps_per_epoch=25, seed=SEED)
        validator = ConfigValidator(specs=MetricsLogAggregator.RECORD_SPEC)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "exercise_metrics.jsonl"
            MetricsLogAggregator.write_log(path, records)
            with path.open("a", encoding="utf-8") as fh:
                fh.write("\n")  # a stray blank line
                fh.write('{"step": 100, "epoch": 3, "loss": 0.51\n')  # truncated JSON
                fh.write('{"step": 101, "epoch": "three", "loss": 0.5, "lr": 0.0001}\n')
            sums: dict[int, float] = {}
            counts: dict[int, int] = {}
            skipped = {"blank": 0, "json_syntax": 0, "schema": 0}
            with path.open("r", encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, start=1):
                    stripped = line.strip()
                    if not stripped:
                        skipped["blank"] += 1
                        continue
                    try:
                        record = json.loads(stripped)
                        validator.validate(record, source=f"line {lineno}")
                    except json.JSONDecodeError:
                        skipped["json_syntax"] += 1
                        continue
                    except ConfigValidationError:
                        skipped["schema"] += 1
                        continue
                    sums[record["epoch"]] = sums.get(record["epoch"], 0.0) + record["loss"]
                    counts[record["epoch"]] = counts.get(record["epoch"], 0) + 1
        means = [sums[e] / counts[e] for e in sorted(sums)]
        for epoch in sorted(sums):
            print(f"  epoch {epoch}: mean loss {sums[epoch] / counts[epoch]:.4f} "
                  f"over {counts[epoch]} records")
        print(f"  valid records: {sum(counts.values())} (expected 100)")
        print(f"  skipped by reason: {skipped} (expected blank=1, "
              "json_syntax=1, schema=1)")
        decreasing = all(a > b for a, b in zip(means, means[1:]))
        print(f"  per-epoch means strictly decreasing: {mark(decreasing)}")


def visualize_format_matrix() -> Path:
    """Figure 1: feature/readability matrix comparing JSON, YAML, and JSONL."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    columns = ["Feature / criterion", "JSON", "YAML", "JSONL"]
    rows = [
        ["Comments allowed", "no", "yes", "no (per line)"],
        ["Anchors + merge keys", "no", "yes", "no"],
        ["Strict, single grammar", "yes", "no (yes/no booleans)", "yes (each line)"],
        ["Stream record by record", "partial (whole doc)", "partial (whole doc)", "yes (native)"],
        ["Keys must be strings", "yes", "no", "yes"],
        ["Stdlib support in Python", "yes (json)", "no (needs PyYAML)", "yes (json)"],
        ["Typical role in ML", "records, interchange", "training configs", "logs, datasets"],
        ["Readability score (author's, of 5)", "3/5", "5/5", "4/5"],
    ]

    def cell_fill(value: str) -> str:
        """Green = supported, red = not supported, yellow = qualified/subjective."""
        lowered = value.lower()
        if lowered.startswith("yes"):
            return "#c8e6c9"
        if lowered.startswith("no"):
            return "#ffcdd2"
        return "#fff9c4"

    fig, ax = plt.subplots(figsize=(10.5, 6.0), constrained_layout=True)
    ax.set_axis_off()
    ax.set_title("Serialization formats for ML configs and records: "
                 "JSON vs YAML vs JSONL", fontsize=12, pad=12)
    table = ax.table(cellText=rows, colLabels=columns, cellLoc="center",
                     loc="center", bbox=[0.0, 0.0, 1.0, 1.0],
                     colWidths=[0.40, 0.20, 0.22, 0.18])
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#8a8a8a")
        if row == 0:
            cell.set_facecolor("#4a6fa5")
            cell.set_text_props(color="white", fontweight="bold")
        elif col == 0:
            cell.set_facecolor("#e8eef7")
            cell.set_text_props(fontweight="bold")
        else:
            cell.set_facecolor(cell_fill(rows[row - 1][col]))
    path = FIGURES_DIR / "MATH016_fig1_serialization_format_matrix.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")
    return path


def visualize_jsonl_pipeline(result: AggregationResult) -> Path:
    """Figure 2: the streaming JSONL pipeline beside its aggregated outcome."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax_flow, ax_loss) = plt.subplots(
        1, 2, figsize=(12.5, 6.4), constrained_layout=True,
        gridspec_kw={"width_ratios": [1.15, 1.0]},
    )
    steps = [
        "metrics.jsonl\n(one JSON object per line)",
        "open file, iterate line by line\n(handle stays open, low memory)",
        "line.strip() — skip blank lines",
        "json.loads(line)\n(syntax check per record)",
        "schema check\n(step/epoch int, loss/lr float)",
        "accumulate (sum, count) per epoch\n(no record list kept in memory)",
        "report mean loss per epoch\n+ skipped-line counts",
    ]
    box_h, gap, top = 0.096, 0.036, 0.97
    centers = [top - box_h / 2 - i * (box_h + gap) for i in range(len(steps))]
    ax_flow.set_xlim(0, 1)
    ax_flow.set_ylim(0, 1)
    ax_flow.set_axis_off()
    ax_flow.set_title("Pipeline: stream a JSONL training log", fontsize=12)
    for i, (text, y) in enumerate(zip(steps, centers)):
        last = i == len(steps) - 1
        box = FancyBboxPatch(
            (0.07, y - box_h / 2), 0.86, box_h,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            facecolor="#d8efd8" if last else "#dce9f9",
            edgecolor="#3a7d44" if last else "#4a6fa5", linewidth=1.3,
        )
        ax_flow.add_patch(box)
        ax_flow.text(0.5, y, text, ha="center", va="center",
                     fontsize=8.6, color="#1c2733")
        if i > 0:
            arrow = FancyArrowPatch(
                (0.5, centers[i - 1] - box_h / 2), (0.5, y + box_h / 2),
                arrowstyle="-|>", mutation_scale=15, color="#4a6fa5",
                linewidth=1.4,
            )
            ax_flow.add_patch(arrow)
    xs = np.arange(len(result.epochs))
    ax_loss.bar(xs, result.mean_losses, width=0.5, color="#4a6fa5",
                edgecolor="#24405f", label="mean loss per epoch")
    for x, value, count in zip(xs, result.mean_losses, result.counts):
        ax_loss.annotate(f"{value:.3f}\n(n={count})", (x, value), ha="center",
                         va="bottom", xytext=(0, 4), textcoords="offset points",
                         fontsize=8.6)
    ax_loss.set_xticks(xs, [f"epoch {e}" for e in result.epochs])
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Mean training loss")
    ax_loss.set_title(f"Outcome: mean loss per epoch\n"
                      f"({result.valid_lines} valid records, seed {SEED})",
                      fontsize=12)
    ax_loss.set_ylim(0, max(result.mean_losses) * 1.22)
    ax_loss.grid(axis="y", alpha=0.3)
    ax_loss.legend(loc="upper right", fontsize=9)
    path = FIGURES_DIR / "MATH016_fig2_jsonl_pipeline.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved figure: {path}")
    return path


def main() -> None:
    """Driver: run every scenario, the walkthrough, the exercises, the figures."""
    random.seed(SEED)
    np.random.seed(SEED)
    section("Scenario 1: JSON config round trip (happy path)")
    happy = HappyPathScenarios()
    happy.demo_json_config_round_trip()
    section("Scenario 2: YAML nested configs and anchors (happy path)")
    happy.demo_yaml_nested_and_anchors()
    section("Scenario 3: tokenizer vocabulary as JSON (happy path)")
    happy.demo_tokenizer_vocab()
    section("Scenario 4: numpy arrays through JSON (happy path)")
    happy.demo_numpy_serialization()
    section("Scenario 5: config archived beside a checkpoint (happy path)")
    happy.demo_config_with_checkpoint()
    section("Scenario 6: edge cases — breaking serialization on purpose")
    with tempfile.TemporaryDirectory() as td:
        SerializationEdgeCases().run_all(Path(td))
    section("Scenario 7: streaming a JSONL metrics log (happy path)")
    aggregate = MetricsLogAggregator.demo()
    eli5_walkthrough()
    section("Exercise solutions")
    Exercise1Solution().run()
    section("Exercise 2: merging YAML configs with precedence")
    Exercise2Solution().run()
    section("Exercise 3: streaming a JSONL log with malformed lines")
    Exercise3Solution().run()
    section("Figures")
    visualize_format_matrix()
    visualize_jsonl_pipeline(aggregate)
    print("\nMATH-016 module run completed: 5 happy-path scenarios, 10 edge cases, "
          "3 exercises, 2 figures.")


if __name__ == "__main__":
    main()
