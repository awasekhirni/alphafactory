#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
MATH-034 - Constrained Decoding and Structured Generation
=========================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A single-file, CPU-only, offline learning module for the AI curriculum card
MATH-034. Run it with:  python3 MATH-034_constrained_decoding.py

1. Concept Summary (ELI5)
-------------------------
Imagine you are filling in an official form that only accepts birthdays
written like 2024-03-08. A normal language model is like a friend who types
freely and sometimes writes "March 8th, 2024" - the form rejects it.
Constrained decoding is like sitting next to your friend with a stencil: at
every keystroke, you physically cover the keys that could never lead to an
acceptable answer, so only stencil-friendly keys remain. The stencil here is
a finite-state machine (a treasure map of checkpoints: after four digits you
MUST press "-", and so on). Renormalizing means: once the bad keys are
covered, the friend's preference is re-scaled to choose among the remaining
keys only. The catch is that models write with multi-character "tiles", not
single letters: a tile like '"ag' spans the boundary between a quote and a
word, so the stencil must check the WHOLE tile, not just its first letter.
When done right, every finished answer fits the form - guaranteed.

2. Use Cases
------------
(1) Reliable function calling and tool use. Tool-using agents need
machine-readable calls such as get_weather(city, date). In practice, asking
the model in the prompt to reply with JSON is not reliable at scale: one
missing quote, one unquoted key, or an age spelled as a word breaks the
calling code. Constrained decoding fixes this at the token level. The tool
signature is compiled into a finite-state machine, and at every decoding step
the tokens that cannot lead to a valid argument object are masked out before
sampling - exactly what this module's TokenAwareMaskEngine does for a person
schema with a string name and an integer age. The guarantee is structural:
every completed call parses and carries the required keys with the required
types, so the invalid-call rate drops to exactly zero, the number this
module reproduces on every run. Two cautions remain. A perfectly formatted
call can still name a city the model hallucinated, because constraints
guarantee form, not facts. And masking has a cost: the grammar must be
compiled once and the mask applied at each step, which matters in tight
latency budgets. Builders therefore scope the constraint to the argument
segment, keep the surrounding reasoning unconstrained, and re-measure
latency after enabling it. Keeping the schema under version control beside
the model version also makes old logs replayable against the same grammar.

(2) Generating SQL, JSON, and structured reports. Dashboards and pipelines
repeatedly ask a model for a block of JSON or a small SQL fragment, and a
single trailing comma can poison the whole batch. Grammar-based decoding -
the approach popularized by libraries such as Outlines and llama.cpp's
grammar mode - compiles the format description into allowed-token masks and
applies them at each step. This module builds a miniature of that pipeline
in pure Python: a small regex subset is parsed, compiled into a
finite-state machine, and used to mask decoding; a hand-built transition
table does the same for a JSON person object. Regular formats such as
key-value rows or date stamps are cheap to enforce with an FSM, while
nested formats need a grammar; the module shows both the regex-to-DFA
route and the hand-built route, and cross-checks that they accept exactly
the same strings. Compilation cost is paid once per grammar, so it pays off
for long-lived services. The measured trade-offs mirror the card: zero
invalid outputs, some latency overhead, and reduced variety in the
constrained segment. Versioning matters here too: when the report format
changes, the grammar must change with it, and the pair should ship
together. Teams that skip that step discover that saved prompts silently
produce differently-shaped outputs after an upgrade, which is why the
module prints its grammar alongside its measurements.

(3) Enforcing output formats for downstream parsers. Many systems feed
model output straight into a regex splitter, a CSV reader, or a strict JSON
parser, and one malformed line aborts the whole ETL job. Constrained
decoding moves the parser's rules upstream into decoding itself: the line
format becomes a DFA, and any token that would leave the language is never
sampled, so the downstream parser always succeeds on completed outputs.
The module demonstrates the recommended two-layer defense: mask during
generation, then validate the finished string with an independent check
(re.fullmatch for dates, json.loads plus key and type checks for the JSON
object). It also shows the failure mode that motivates the second layer:
the date grammar happily accepts 2024-13-45, which is format-valid but
calendar-invalid - the grammar cannot know that April has thirty days.
Vocabulary coverage is a subtler operational concern: if the tokenizer has
no tile that fits the next grammar position, decoding dead-ends; the
module's engine therefore verifies at construction time that every live
state has at least one usable tile. CI can run the same coverage and
dead-end checks as build-time tests so that a grammar or tokenizer change
fails loudly before deployment instead of silently producing empty masks.

(4) Guarded knowledge extraction. Extraction pipelines ask a model to read
a document and emit triples such as {"subject": ..., "relation": ...,
"object": ...} for a knowledge graph. Constraints shine here: the object
shape is fixed, relation names can be restricted to a controlled
vocabulary, and numeric fields can be forced to be integers in range -
all expressible as small DFAs like the module's person schema. The
guarantee is only syntactic, however: a well-formed triple can still be
factually wrong (a hallucinated relation or an invented date), so human
review or a separate verification step stays in the loop. There is also an
over-constraining risk the module measures directly: pinning the name
field to the single value "Alice" collapses output diversity from several
distinct names to exactly one, and a relation enum that is too narrow
rejects semantically fine phrasings the model could otherwise produce.
The practical recipe is to choose the loosest grammar that still passes
downstream validation, then measure what was lost. Diversity numbers -
distinct values and Shannon entropy - make the loss visible and arguable
instead of anecdotal. Finally, extraction at scale is a batch workload:
each sequence sits in its own FSM state, so per-sequence masks differ even
inside one batch, the complexity the card calls out and this module
simulates with its batch decoder.

(5) Production API responses under latency budgets. A hosted model that
must always answer in JSON faces a double constraint: format correctness
AND response time. This module measures the pieces a production team
should track: one-time grammar compilation (building the state-token
table), per-step masking cost (looking up and applying the allowed set),
and end-to-end tokens per second for constrained versus unconstrained
decoding. The card's warning about batch settings is demonstrated with a
batch decoder: eight sequences decoded together each need their own mask
because each sits in a different FSM state, so the masking work does not
collapse the way the neural forward pass does when batches share
hardware. In this pure-Python simulation the numbers are small and
machine-dependent, but the measurement METHOD transfers: time the compile
step separately from the decode loop, report the per-token overhead, and
watch for the failure signal of a large latency increase after enabling
constraints. Streaming adds another wrinkle, since every emitted token
must be re-validated against the mask before it reaches the client.
Monitoring should include the invalid-output rate over live traffic; a
nonzero value after enabling constraints means the grammar is buggy or
bypassed, and both deserve a page, not a shrug.

(6) Assistants that fill forms from messy text. A data-entry assistant
reads a messy transcript - "she said her birthday's March 8th 2024" - and
must write 2024-03-08 into a fixed field. The date DFA in this module is
exactly that stencil: four digits, dash, two digits, dash, two digits.
The module then deliberately shows the boundary every team hits: the DFA
accepts 2024-13-45, because the FORMAT is fine while the CALENDAR is not.
Calendar validity is a semantic property that belongs in a second
validation layer (the module uses datetime.strptime), which is the card's
point that constrained decoding prevents format errors, not factual
ones. The opposite failure is over-constraining: a stricter DFA that
pins the person's name to "Alice" and the age to 42 makes every output
identical, and the module measures that collapse - one distinct output
and zero name entropy instead of several distinct names with healthy
entropy. The design rule is to constrain structure (key names, types,
digit counts) and leave content (which name, which age) to the model,
then measure diversity to confirm the constraint is not tighter than
the task needs. Documenting the chosen grammar version next to the model
version lets a future audit tell an over-strict grammar apart from a
degraded model.

(7) Evaluation harnesses and regression tests for structured output.
Structured-output systems need their own CI: a constraint engine is code,
and code regresses. This module is a template for such a harness. It
measures the primary metric - invalid-output rate - for unconstrained,
naively-masked, and properly-masked decoding on the same toy model, and
asserts the invariant that matters: constrained violation rate exactly
zero, verified on every generated string with an independent validator
rather than trusted from the mask. It property-tests the constraint
compiler itself by sampling random strings and requiring agreement
between the compiled DFA and Python's re.fullmatch, catching compiler
bugs before they ship. It detects dead-end states (states from which no
accepting completion exists) as build-time errors instead of runtime
silence, and it checks vocabulary coverage for the same reason. Latency
and diversity are measured alongside correctness, because a change that
keeps the rate at zero but doubles decode time or collapses output
variety is still a regression. Card-aligned metrics map directly:
schema-validation pass rate, tokens per second, and a manual quality
review of sampled outputs. Running the harness on every grammar or
tokenizer change, and pinning the grammar version with the model, turns
structured generation from a prompt-engineering hope into an engineering
guarantee with numbers behind it.

3. Assumptions
--------------
- Python 3.12.16 on Linux, CPU-only, offline. Verified libraries:
  numpy 2.1.3, matplotlib 3.9.2 (Agg backend, headless). Only stdlib beyond
  numpy/matplotlib: json, re, string, math, random, time, datetime,
  collections, dataclasses, pathlib, typing. torch is NOT used at all, so
  its availability is irrelevant (a toy bigram LM stands in for a real
  LLM's logits; see below).
- Interpretation of the card: Outlines, XGrammar, and llama.cpp grammar
  mode are external tools that cannot run in this offline sandbox, so the
  module implements an EDUCATIONAL SIMULATION in pure Python + numpy:
  a real FSM/DFA engine, a mini regex-to-DFA compiler, a toy bigram
  language model over a small tile vocabulary, and masked greedy and
  sampled decoders.
- The card's "JSON schema" flavor is enforced through an equivalent
  hand-built DFA plus an independent structural validator (json.loads with
  required-key and type checks). A full JSON-Schema compiler is out of
  scope; the mini regex compiler covers the "compile a constraint into
  masks" idea.
- The mini regex engine supports: literals, \d, \w, ".", [a-z0-9] classes
  with ranges, groups, alternation "|", and the quantifiers * + ? {m} {m,}
  {m,n}. It does NOT support lookarounds, backreferences, or negated
  classes; it raises ValueError with a clear message instead.
- Randomness: everything is seeded with seed 42 (numpy default_rng(42)
  instances per measurement), so every printed rate is deterministic
  across runs. Wall-clock times and tokens/second are machine-dependent
  and are printed as measurements, not guarantees.
- The card exercise says "50 structured prompts"; the exercise solutions
  use n=50 generations to match it. Scenario demos use n=40/30 for
  compact printed output.
- The date DFA enforces FORMAT (YYYY-MM-DD) only; calendar validity
  (month 13, day 45) is a semantic layer checked separately - this
  limitation is demonstrated, not hidden.
- The toy vocabularies deliberately include trap tiles that start legal
  but end illegal ('"naming"', '"age!', '"agex', '99x', '"nam!') and
  boundary-spanning split tiles ('"n', 'ame":', '"ag', 'e":', '24-0') to
  expose the failure modes the card asks about.

4. Source Datasets
-----------------
All data in this module is synthetic, generated or authored in-code, and
licensed CC0 ("generated by this module, CC0"). Nothing is downloaded.
- corpus_person_json: 7 hand-authored JSON strings of the form
  {"name": <letters>, "age": <1-3 digit int>} (constant CORPUS below).
  Size: 7 strings, ~33 chars each. Used to train the toy bigram LM.
- Regex/DFA cross-check strings: 400 (and 300 in Exercise 1) random
  strings over a mixed character pool, drawn with numpy default_rng(42)
  inside crosscheck_regex_dfa(). Schema: str of length 0-9.
- Generated outputs: constrained/unconstrained sampled decodes, each
  driven by its own default_rng instance seeded from seed 42 (see run_batch
  and decode_batch parameters). Sizes: n=40/50 JSON persons, n=30 dates.
- Generation code locations: CORPUS (module constant), build_person_json_dfa,
  build_date_dfa, compile_regex_to_dfa, run_batch, decode_batch.

5. Working Code
---------------
- DFA: hand-buildable finite-state machine with dead-state semantics,
  reachability, live-state analysis (can-reach-accept), and dead-end
  detection. Builders: build_person_json_dfa (optionally strict name and
  age - the over-constraining demo), build_date_dfa (optionally buggy
  month tens - the dead-end demo).
- compile_regex_to_dfa + crosscheck_regex_dfa: a mini regex parser,
  Thompson NFA construction, and subset-construction DFA compiler,
  property-tested against re.fullmatch on random strings.
- Vocabulary: tile vocabulary with greedy longest-match tokenizer and an
  eos token; JSON_VOCAB, DATE_VOCAB constants.
- ToyLMs: UniformLM (grammar-only sampling), BigramLM (trained on CORPUS,
  add-k smoothing - the "well-prompted but unreliable model"), BiasedLM
  (logit bonuses - simulates a tokenizer that prefers split tiles).
- Mask engines: TokenAwareMaskEngine (walks the DFA over the WHOLE tile,
  prunes tiles that dead-end via live-state check, EOS only in accepting
  states, verifies vocabulary coverage at construction), its
  check_live=False variant (prefix-valid masking - the dead-end failure),
  and NaiveFirstCharMaskEngine (checks only the tile's first character -
  the classic bug). All raise DeadEndStateError with the partial text
  when no tile remains.
- decode / run_batch / decode_batch: greedy and temperature sampling
  with optional masks and banned tiles; batch decoding where every
  sequence keeps its own FSM state; validators (re.fullmatch, json.loads
  + key/type checks, calendar check).
- Scenarios: ConstrainedGenerationScenario (happy path, zero violations),
  BaselineComparisonScenario (violation rates of all four decoding modes),
  DeadEndScenario (detection, avoidance, empty-mask failure, calendar
  semantics), BoundaryTokenScenario (trap tiles, split-tile decode),
  OverheadDiversityScenario (compile/step/batch timing, strictness and
  diversity loss).
- Exercise solutions: Exercise1Solution, Exercise2Solution,
  Exercise3Solution (see sections 9 and 10).
- Edge cases covered: empty input string (rejected by both DFAs),
  unknown characters in tokenization (ValueError), duplicated vocabulary
  entries (ValueError), DFA constructor validation (ValueError),
  unsupported regex syntax (ValueError), wrong strict_name/strict_age
  (ValueError), wrong decode mode / temperature (ValueError), empty
  allowed-mask (DeadEndStateError with state name and partial output),
  vocabulary-coverage gaps (ValueError at engine construction),
  max_tokens exhaustion (unconstrained greedy loop counted as violation).

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough() at the bottom of the file. It narrates, in plain
words for a five-year-old, the date "treasure map" (DFA): which letter
tiles are allowed at the current checkpoint, which tiles are covered
forbidden, how a tile is picked, and how the finished word is checked
against the official form with re.fullmatch.

7. Visualization
----------------
Exact figure files saved (under <module_dir>/figures/):
- figures/MATH034_fig1_dfa_state_diagram.png   (fixed vs buggy date DFA,
  dead-end state highlighted)
- figures/MATH034_fig2_violation_rates.png     (violation rate bars:
  unconstrained greedy/sampled, naive first-char mask, token-aware mask)
- figures/MATH034_fig3_diversity_overhead.png  (diversity under strictness
  levels; throughput at batch 1 vs 8, constrained vs unconstrained)

8. Expected Outcomes
-------------------
- Regex-to-DFA cross-check agreement with re.fullmatch: exactly 1.000 on
  400 sampled strings (asserted). Hand-built date DFA and the regex-compiled
  one accept exactly the same sampled strings (asserted).
- Token-aware constrained decoding: violation rate EXACTLY 0.000 for the
  JSON person schema (greedy and 40 sampled outputs) and for dates (30
  sampled outputs). Every output is re-validated with json.loads /
  re.fullmatch (asserted) - this is the grammar guarantee.
- Unconstrained decoding on the same toy model (the "prompt-only" stand-in,
  a bigram LM trained on 7 valid examples): greedy violation rate 1.0
  (deterministic - the greedy path repeats the name field and never
  closes the object); sampled violation rate > 0, expected roughly 0.6-1.0
  (deterministic under seed 42; the exact value is printed).
- Naive first-char masking: violation rate > 0 (expected roughly
  0.2-0.8; observed ~0.64-0.66 under seed 42): tiles whose tail leaves
  the language are sampled regularly and the decoder then dead-ends.
- Calendar semantics: among 30 format-valid generated dates, expect
  roughly 0.7-1.0 calendar-invalid (observed 0.967 under seed 42; month
  > 12 or day > month length); 2024-13-45 is format-valid but
  calendar-invalid (printed, not fixed).
- Diversity: strict grammar (name pinned to "Alice", age to 42) yields
  exactly 1 distinct output and 0.0 name entropy; full grammar yields
  >= 2 distinct names with entropy > 0 (asserted); unconstrained valid
  outputs are few (their distinct count is printed, may be small).
- Overhead: grammar compilation is a one-time cost (milliseconds here);
  per-token constrained cost exceeds unconstrained (ratio printed,
  machine-dependent); batch-8 tokens/sec is similar to batch-1 in this
  pure-Python simulation because per-sequence masks do not vectorize -
  real LLM engines differ, and the method, not the number, transfers.
- Total runtime well under 120 s (about 5-15 s on the reference machine).

9. Exercises
------------
Exercise 1 (FSM for a simple JSON object). Build by hand a DFA for
objects of the form {"id": <integer 1-999>} (no leading zero), generate
50 valid outputs with constrained sampling, and show ZERO violations.
Hints: one state per expected character, a digit state with a loop plus
"exit to }" transitions; reuse Vocabulary and TokenAwareMaskEngine - the
engine's constructor already runs the coverage check for you; validate
every output with json.loads and an id range check; you can also compile
the regex r'\{"id": [1-9][0-9]{0,2}\}' with this module's compiler and
cross-check acceptance on random strings.
Exercise 2 (token-aware masking and boundary tiles). Make the "age" key
reachable ONLY through the split tiles '"ag' + 'e":' and show constrained
decoding still produces valid JSON; then show the naive first-char mask
either dead-ends or produces invalid strings. Hints: pass banned token ids
to decode() to remove the atomic key tiles; think about what "allowed"
must mean for a multi-character tile (the DFA must be walked over ALL
characters, and the landing state must still be able to reach acceptance);
use BiasedLM to make the model prefer the split tiles.
Exercise 3 (overhead and diversity cost). Measure per-token decode time
unconstrained vs constrained, at batch size 1 and 8, and measure the
diversity cost of a strict grammar (distinct outputs, distinct names,
Shannon entropy) versus the full grammar. Hints: time.perf_counter around
run_batch; count distinct names among VALID outputs only; entropy is
-sum p log2 p over the name distribution; compare build_person_json_dfa()
with strict_name="Alice", strict_age="42" against the default build.

10. Exercise Solutions
----------------------
Implemented as classes in this same file (per curriculum request):
Exercise1Solution, Exercise2Solution, Exercise3Solution. Each is a
documented dataclass with a run() method that performs the measurements
described in section 9 and returns a metrics dict; main() runs all three.
"""

# ---------------------------------------------------------------------------
# Module header
# ---------------------------------------------------------------------------
# MATH-034: Constrained Decoding and Structured Generation.
# .
# Purpose: educational simulation of grammar/FSM-constrained decoding:
# DFAs, a mini regex compiler, token-aware masking, guaranteed-valid
# generation, and the overhead/diversity cost of constraints.
# CPU-only, offline, deterministic (seed 42). No torch required.
# ---------------------------------------------------------------------------

from __future__ import annotations

import json
import math
import random
import re
import string
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np

# Headless backend MUST be selected before pyplot is imported.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------

SEED = 42
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

Validator = Callable[[str], tuple[bool, str]]


def _set_seeds() -> None:
    """Fix every global RNG so repeated runs are identical."""
    random.seed(SEED)
    np.random.seed(SEED)


_set_seeds()


def section(title: str) -> None:
    """Print a loud section header (keeps the console output readable)."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


# ---------------------------------------------------------------------------
# Finite-state machines
# ---------------------------------------------------------------------------


class DeadEndStateError(RuntimeError):
    """Raised when decoding reaches a state with no allowed continuation.

    Carries the partial output produced so far so callers can report what
    the failed attempt looked like (used by the naive-mask demos).
    """

    def __init__(self, message: str, text: str = "") -> None:
        super().__init__(message)
        self.text = text


@dataclass
class DFA:
    """A deterministic finite-state machine over single characters.

    Transitions map (state, character) -> next state; any pair missing from
    the table leads to an implicit DEAD state, i.e. the string left the
    language. "Live" states are those from which an accepting state is still
    reachable - the key notion for never painting decoding into a corner.
    """

    states: frozenset[str]
    transitions: dict[tuple[str, str], str]
    start: str
    accept_states: frozenset[str]
    name: str = "dfa"
    # Lazy caches (rebuilt on demand; DFAs here are small and immutable
    # after construction, so caching is safe).
    _adj: dict[str, list[str]] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _live: frozenset[str] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.start not in self.states:
            raise ValueError(
                f"DFA {self.name!r}: start state {self.start!r} not in states"
            )
        bad_accepts = self.accept_states - self.states
        if bad_accepts:
            raise ValueError(
                f"DFA {self.name!r}: accept states {sorted(bad_accepts)} not in states"
            )
        for (src, ch), dst in self.transitions.items():
            if not ch:
                raise ValueError(f"DFA {self.name!r}: empty transition character")
            if src not in self.states or dst not in self.states:
                raise ValueError(
                    f"DFA {self.name!r}: transition {src!r}--{ch!r}->{dst!r} "
                    "references unknown states"
                )

    # -- basic stepping ----------------------------------------------------
    def step(self, state: str, ch: str) -> str | None:
        """One character transition; None means the string is dead."""
        nxt = self.transitions.get((state, ch))
        return nxt

    def advance(self, state: str, text: str) -> str | None:
        """Walk `text` character by character from `state`; None if it dies."""
        for ch in text:
            state = self.step(state, ch)
            if state is None:
                return None
        return state

    def accepts(self, text: str) -> bool:
        """True iff `text` drives the DFA from start to an accepting state."""
        end = self.advance(self.start, text)
        return end is not None and end in self.accept_states

    def alphabet_chars(self) -> list[str]:
        """All characters that appear on some transition."""
        return sorted({ch for (_s, ch) in self.transitions})

    # -- structural analysis -------------------------------------------------
    def _adjacency(self) -> dict[str, list[str]]:
        if self._adj is None:
            adj: dict[str, list[str]] = {s: [] for s in self.states}
            for (src, _ch), dst in self.transitions.items():
                adj[src].append(dst)
            for lst in adj.values():
                lst.sort()
            self._adj = adj
        return self._adj

    def reachable_states(self) -> set[str]:
        """States actually reachable from the start (BFS)."""
        adj = self._adjacency()
        seen = {self.start}
        queue = [self.start]
        while queue:
            s = queue.pop()
            for t in adj[s]:
                if t not in seen:
                    seen.add(t)
                    queue.append(t)
        return seen

    def live_states(self) -> frozenset[str]:
        """States that are reachable AND can still reach acceptance.

        A token that lands outside this set must never be emitted: the
        grammar would be violated later no matter what follows. This is
        how the mask engine avoids dead ends by construction.
        """
        if self._live is None:
            # Reverse BFS from all accepting states.
            radj: dict[str, list[str]] = {s: [] for s in self.states}
            for (src, _ch), dst in self.transitions.items():
                radj[dst].append(src)
            can = set(self.accept_states)
            queue = list(self.accept_states)
            while queue:
                s = queue.pop()
                for t in radj[s]:
                    if t not in can:
                        can.add(t)
                        queue.append(t)
            self._live = frozenset(self.reachable_states() & can)
        return self._live

    def dead_end_states(self) -> list[str]:
        """Reachable states that are neither accepting nor able to reach one.

        These are engineering bugs in the grammar: decoding that enters
        such a state can never finish validly. Detected here so they can
        fail a build instead of failing a user.
        """
        live = self.live_states() | self.accept_states
        return sorted(self.reachable_states() - live)


def _add_triples(
    table: list[tuple[str, str, str]], src: str, chars: str, dst: str
) -> None:
    """Helper: expand (src, each char in `chars`, dst) triples."""
    table.extend((src, ch, dst) for ch in chars)


def _dfa_from_triples(
    triples: list[tuple[str, str, str]],
    start: str,
    accept_states: frozenset[str],
    name: str,
) -> DFA:
    """Collect states from triples and build the DFA (DRY for builders)."""
    states = {start} | set(accept_states)
    for a, _c, b in triples:
        states.add(a)
        states.add(b)
    transitions = {(a, c): b for a, c, b in triples}
    return DFA(
        states=frozenset(states),
        transitions=transitions,
        start=start,
        accept_states=accept_states,
        name=name,
    )


def build_person_json_dfa(
    strict_name: str | None = None,
    strict_age: str | None = None,
    name: str = "person_json",
) -> DFA:
    """Hand-built DFA for: {"name": "<letters>", "age": <1-3 digit int>}.

    Exactly one space after ':' and ','. The age has no leading zero so
    the string is always valid strict JSON (json.loads rejects '042').
    With strict_name/strict_age the corresponding field is pinned to one
    literal value - the over-constraining scenario that collapses output
    diversity while still producing valid strings.
    """
    if strict_name is not None and not (strict_name.isascii() and strict_name.isalpha()):
        raise ValueError(
            f"strict_name must be ASCII letters only, got {strict_name!r}"
        )
    if strict_age is not None and not (
        strict_age.isdigit() and 1 <= len(strict_age) <= 3 and strict_age[0] != "0"
    ):
        raise ValueError(
            f"strict_age must be 1-3 digits with no leading zero, got {strict_age!r}"
        )
    T: list[tuple[str, str, str]] = []
    # {"name":
    _add_triples(T, "s0", "{", "s1")
    _add_triples(T, "s1", '"', "s2")
    _add_triples(T, "s2", "n", "s3")
    _add_triples(T, "s3", "a", "s4")
    _add_triples(T, "s4", "m", "s5")
    _add_triples(T, "s5", "e", "s6")
    _add_triples(T, "s6", '"', "s7")
    _add_triples(T, "s7", ":", "s8")
    _add_triples(T, "s8", " ", "s9")
    # string value for "name"
    _add_triples(T, "s9", '"', "s10")
    if strict_name is None:
        _add_triples(T, "s10", string.ascii_letters, "s11")
        _add_triples(T, "s11", string.ascii_letters, "s11")  # one or more letters
        _add_triples(T, "s11", '"', "s12")
    else:
        cur = "s10"
        for i, ch in enumerate(strict_name):
            nxt = f"sn{i + 1}"
            _add_triples(T, cur, ch, nxt)
            cur = nxt
        _add_triples(T, cur, '"', "s12")
    # , "age":
    _add_triples(T, "s12", ",", "s13")
    _add_triples(T, "s13", " ", "s14")
    _add_triples(T, "s14", '"', "s15")
    _add_triples(T, "s15", "a", "s16")
    _add_triples(T, "s16", "g", "s17")
    _add_triples(T, "s17", "e", "s18")
    _add_triples(T, "s18", '"', "s19")
    _add_triples(T, "s19", ":", "s20")
    _add_triples(T, "s20", " ", "s21")
    # integer value for "age" (1-3 digits, no leading zero)
    if strict_age is None:
        _add_triples(T, "s21", "123456789", "s22")
        _add_triples(T, "s22", string.digits, "s23")
        _add_triples(T, "s23", string.digits, "s24")
        _add_triples(T, "s22", "}", "sA")
        _add_triples(T, "s23", "}", "sA")
        _add_triples(T, "s24", "}", "sA")
    else:
        cur = "s21"
        for i, ch in enumerate(strict_age):
            nxt = f"sa{i + 1}"
            _add_triples(T, cur, ch, nxt)
            cur = nxt
        _add_triples(T, cur, "}", "sA")
    return _dfa_from_triples(T, "s0", frozenset({"sA"}), name)


def build_date_dfa(buggy_month: bool = False, name: str = "date") -> DFA:
    """Hand-built DFA for the date FORMAT YYYY-MM-DD (digits only).

    With buggy_month=True the engineer "intended" months 01-12 but forgot
    to add the 0-2 transitions after month-tens '1', creating state mBUG
    with no outgoing transitions: a dead end. The bug also leaves months
    20-99 accepted - dead ends and over-permissiveness co-occur.
    """
    T: list[tuple[str, str, str]] = []
    _add_triples(T, "y0", string.digits, "y1")
    _add_triples(T, "y1", string.digits, "y2")
    _add_triples(T, "y2", string.digits, "y3")
    _add_triples(T, "y3", string.digits, "y4")
    _add_triples(T, "y4", "-", "m0")
    if buggy_month:
        _add_triples(T, "m0", "023456789", "m1")
        _add_triples(T, "m0", "1", "mBUG")  # intended 10-12; forgotten
    else:
        _add_triples(T, "m0", string.digits, "m1")
    _add_triples(T, "m1", string.digits, "m2")
    _add_triples(T, "m2", "-", "d0")
    _add_triples(T, "d0", string.digits, "d1")
    _add_triples(T, "d1", string.digits, "d2")
    return _dfa_from_triples(T, "y0", frozenset({"d2"}), name)


# ---------------------------------------------------------------------------
# Mini regex -> DFA compiler (Thompson NFA + subset construction)
# ---------------------------------------------------------------------------

# "." matches any character of this alphabet (kept small and concrete).
_RX_ALPHABET = "".join(sorted(set(string.printable) - set(string.whitespace)))
_RX_ESCAPES = {
    "d": set(string.digits),
    "w": set(string.ascii_letters + string.digits + "_"),
}
_DIGITS = set(string.digits)


def _rx_tokenize(pattern: str) -> list[tuple[str, str]]:
    """Tokenize a regex pattern from the supported subset."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "\\":
            if i + 1 >= n:
                raise ValueError("regex ends with a dangling backslash")
            tokens.append(("esc", pattern[i + 1]))
            i += 2
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                raise ValueError(f"unterminated character class at {i}: {pattern!r}")
            tokens.append(("class", pattern[i + 1 : j]))
            i = j + 1
        elif c in "()|*+?":
            tokens.append((c, c))
            i += 1
        elif c == "{":
            m = re.match(r"\{(\d+)(,(\d*))?\}", pattern[i:])
            if m:
                tokens.append(("quant", m.group(0)))
                i += m.end()
            else:  # a literal '{' (e.g. in '{"name": ...}')
                tokens.append(("lit", "{"))
                i += 1
        elif c in "^$":
            # Anchors are meaningless for full-match semantics; tolerate
            # them ONLY at the pattern ends, reject elsewhere.
            if (c == "^" and i == 0) or (c == "$" and i == n - 1):
                i += 1
            else:
                raise ValueError(f"anchor {c!r} is only allowed at pattern ends")
        elif c == ".":
            tokens.append(("dot", c))
            i += 1
        else:
            tokens.append(("lit", c))
            i += 1
    return tokens


class _RxParser:
    """Recursive-descent parser: alternation -> concatenation -> repeat -> atom.

    AST nodes: ("char", frozenset[str]), ("cat", [nodes]),
    ("alt", [nodes]), ("rep", node, lo, hi) with hi=None meaning unbounded.
    """

    def __init__(self, tokens: list[tuple[str, str]], alphabet: str) -> None:
        self.tokens = tokens
        self.pos = 0
        self.alphabet = alphabet

    def peek(self) -> str | None:
        return self.tokens[self.pos][0] if self.pos < len(self.tokens) else None

    def parse(self):
        node = self.parse_alt()
        if self.pos != len(self.tokens):
            raise ValueError(
                f"unexpected token {self.tokens[self.pos]!r} at position {self.pos}"
            )
        return node

    def parse_alt(self):
        parts = [self.parse_cat()]
        while self.peek() == "|":
            self.pos += 1
            parts.append(self.parse_cat())
        return parts[0] if len(parts) == 1 else ("alt", parts)

    def parse_cat(self):
        parts = []
        while self.peek() not in (None, "|", ")"):
            parts.append(self.parse_rep())
        return parts[0] if len(parts) == 1 else ("cat", parts)

    def parse_rep(self):
        node = self.parse_atom()
        while True:
            kind = self.peek()
            if kind == "*":
                self.pos += 1
                node = ("rep", node, 0, None)
            elif kind == "+":
                self.pos += 1
                node = ("rep", node, 1, None)
            elif kind == "?":
                self.pos += 1
                node = ("rep", node, 0, 1)
            elif kind == "quant":
                spec = self.tokens[self.pos][1]
                self.pos += 1
                m = re.fullmatch(r"\{(\d+)(,(\d*))?\}", spec)
                lo = int(m.group(1))
                if m.group(2) is None:
                    hi: int | None = lo
                elif m.group(3):
                    hi = int(m.group(3))
                else:
                    hi = None  # {m,} unbounded
                node = ("rep", node, lo, hi)
            else:
                return node

    def parse_atom(self):
        if self.pos >= len(self.tokens):
            raise ValueError("quantifier or ')' expected, pattern ended")
        kind, value = self.tokens[self.pos]
        if kind == "esc":
            self.pos += 1
            if value in _RX_ESCAPES:
                return ("char", frozenset(_RX_ESCAPES[value]))
            return ("char", frozenset(value))
        if kind == "lit":
            self.pos += 1
            return ("char", frozenset(value))
        if kind == "dot":
            self.pos += 1
            return ("char", frozenset(self.alphabet))
        if kind == "class":
            self.pos += 1
            return ("char", frozenset(self._parse_class_body(value)))
        if kind == "(":
            self.pos += 1
            node = self.parse_alt()
            if self.peek() != ")":
                raise ValueError("missing closing parenthesis")
            self.pos += 1
            return node
        raise ValueError(
            f"unexpected token {kind!r} (quantifier with nothing to repeat?)"
        )

    @staticmethod
    def _parse_class_body(body: str) -> set[str]:
        """Parse the inside of [...] with ranges like a-z; '-' at the ends
        is literal. Negation and escapes inside classes are unsupported."""
        if body.startswith("^"):
            raise ValueError("negated character classes are not supported")
        if "\\" in body:
            raise ValueError("escapes inside character classes are not supported")
        chars: set[str] = set()
        k = 0
        n = len(body)
        while k < n:
            if body[k] == "-" and k == n - 1:
                chars.add("-")
                k += 1
            elif k + 2 < n + 1 and k + 2 <= n - 1 and body[k + 1] == "-":
                lo, hi = body[k], body[k + 2]
                if ord(lo) > ord(hi):
                    raise ValueError(f"bad range {lo}-{hi} in class")
                chars.update(chr(x) for x in range(ord(lo), ord(hi) + 1))
                k += 3
            else:
                chars.add(body[k])
                k += 1
        return chars


class _NFA:
    """Thompson NFA: character edges carry sets of single characters; the
    remaining edges are epsilon (empty) transitions."""

    def __init__(self) -> None:
        self.char_edges: list[tuple[int, frozenset[str], int]] = []
        self.eps_edges: list[tuple[int, int]] = []
        self.n = 0
        self.start = 0
        self.accept = 0

    def new_state(self) -> int:
        s = self.n
        self.n += 1
        return s

    def char(self, s: int, chars: frozenset[str], e: int) -> None:
        self.char_edges.append((s, chars, e))

    def eps(self, s: int, e: int) -> None:
        self.eps_edges.append((s, e))


def _nfa_from_ast(node, nfa: _NFA) -> tuple[int, int]:
    """Build an NFA fragment (start, end) for an AST node (Thompson style)."""
    kind = node[0]
    if kind == "char":
        s, e = nfa.new_state(), nfa.new_state()
        nfa.char(s, node[1], e)
        return s, e
    if kind == "cat":
        s = nfa.new_state()
        cur = s
        for child in node[1]:
            cs, ce = _nfa_from_ast(child, nfa)
            nfa.eps(cur, cs)
            cur = ce
        return s, cur
    if kind == "alt":
        s, e = nfa.new_state(), nfa.new_state()
        for child in node[1]:
            cs, ce = _nfa_from_ast(child, nfa)
            nfa.eps(s, cs)
            nfa.eps(ce, e)
        return s, e
    if kind == "rep":
        _, child, lo, hi = node
        s, e = nfa.new_state(), nfa.new_state()
        cur = s
        for _ in range(lo):  # required copies
            cs, ce = _nfa_from_ast(child, nfa)
            nfa.eps(cur, cs)
            cur = ce
        if hi is None:  # unbounded tail: classic star fragment
            cs, ce = _nfa_from_ast(child, nfa)
            nfa.eps(cur, cs)  # enter the star
            nfa.eps(ce, cs)   # iterate: take another copy
            nfa.eps(ce, e)    # exit after a copy
            nfa.eps(cur, e)   # skip the star entirely
        else:  # (hi - lo) optional copies, each individually skippable
            for _ in range(hi - lo):
                cs, ce = _nfa_from_ast(child, nfa)
                nfa.eps(cur, cs)
                nfa.eps(cur, ce)  # skip this copy
                cur = ce
        nfa.eps(cur, e)
        return s, e
    raise ValueError(f"unknown regex AST node {kind!r}")


def compile_regex_to_dfa(
    pattern: str, name: str = "regex_dfa", alphabet: str = _RX_ALPHABET
) -> DFA:
    """Compile a small regex subset into a DFA via Thompson + subset
    construction. This is the miniature version of what grammar libraries
    (Outlines, XGrammar, llama.cpp grammar mode) do before decoding starts.
    """
    tokens = _rx_tokenize(pattern)
    ast = _RxParser(tokens, alphabet).parse()
    nfa = _NFA()
    s, e = _nfa_from_ast(ast, nfa)
    nfa.start, nfa.accept = s, e

    eps_adj: dict[int, list[int]] = {}
    for a, b in nfa.eps_edges:
        eps_adj.setdefault(a, []).append(b)
    char_adj: dict[int, list[tuple[frozenset[str], int]]] = {}
    for a, chars, b in nfa.char_edges:
        char_adj.setdefault(a, []).append((chars, b))

    def closure(seeds: set[int]) -> frozenset[int]:
        seen = set(seeds)
        stack = list(seeds)
        while stack:
            x = stack.pop()
            for y in eps_adj.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        return frozenset(seen)

    all_chars: set[str] = set()
    for _a, chars, _b in nfa.char_edges:
        all_chars.update(chars)

    start_set = closure({nfa.start})
    names = {start_set: "d0"}
    order = [start_set]
    transitions: dict[tuple[str, str], str] = {}
    accepts: set[str] = set()
    counter = 0
    while order:
        S = order.pop(0)
        sname = names[S]
        if nfa.accept in S:
            accepts.add(sname)
        for ch in sorted(all_chars):
            moves = {
                dst
                for src in S
                for chars, dst in char_adj.get(src, ())
                if ch in chars
            }
            if not moves:
                continue
            Tset = closure(moves)
            if Tset not in names:
                counter += 1
                names[Tset] = f"d{counter}"
                order.append(Tset)
            transitions[(sname, ch)] = names[Tset]
    return DFA(
        states=frozenset(names.values()),
        transitions=transitions,
        start="d0",
        accept_states=frozenset(accepts),
        name=name,
    )


def crosscheck_regex_dfa(
    pattern: str,
    dfa: DFA,
    n: int = 400,
    seed: int = SEED,
    extra_confusers: str = "abczAZ:}{ ,-09",
) -> float:
    """Property test: the compiled DFA and re.fullmatch must agree on `n`
    random strings drawn from the pattern's alphabet plus confusers."""
    rng = np.random.default_rng(seed)
    pool = sorted(set(dfa.alphabet_chars()) | set(extra_confusers))
    agree = 0
    for _ in range(n):
        length = int(rng.integers(0, 10))
        s = "".join(str(c) for c in rng.choice(pool, size=length))
        if dfa.accepts(s) == bool(re.fullmatch(pattern, s)):
            agree += 1
    return agree / n


# ---------------------------------------------------------------------------
# Tile vocabulary (tokens are arbitrary string pieces, like subwords)
# ---------------------------------------------------------------------------


@dataclass
class Vocabulary:
    """A toy BPE-style vocabulary: each token is a string TILE that may
    span several characters, e.g. '"ag' or 'e":'. token id = list index;
    the special end-of-sequence (eos) id sits one past the last tile.
    """

    tokens: list[str]
    eos: str = "<eos>"

    def __post_init__(self) -> None:
        for t in self.tokens:
            if not isinstance(t, str) or not t:
                raise TypeError("every token must be a non-empty string")
            if t == self.eos:
                raise ValueError(f"token {t!r} collides with the eos symbol")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("duplicate tokens in vocabulary")
        self._index = {t: i for i, t in enumerate(self.tokens)}
        self._maxlen = max(len(t) for t in self.tokens)

    @property
    def size(self) -> int:
        """Number of logits the LM must produce (tiles + eos)."""
        return len(self.tokens) + 1

    @property
    def eos_id(self) -> int:
        return len(self.tokens)

    def token_id(self, token: str) -> int:
        if token not in self._index:
            raise ValueError(f"token {token!r} not in vocabulary")
        return self._index[token]

    def encode(self, text: str) -> list[int]:
        """Greedy longest-match tokenizer (raises on uncovered chars)."""
        out: list[int] = []
        i = 0
        while i < len(text):
            for length in range(min(self._maxlen, len(text) - i), 0, -1):
                piece = text[i : i + length]
                if piece in self._index:
                    out.append(self._index[piece])
                    i += length
                    break
            else:
                raise ValueError(
                    f"cannot tokenize at position {i}: {text[i : i + 8]!r}..."
                )
        return out

    def decode(self, ids: list[int]) -> str:
        """Concatenate tiles back into a string (eos ids are skipped)."""
        return "".join(self.tokens[i] for i in ids if i < len(self.tokens))


# The person-JSON vocabulary: structure tiles, atomic key tiles, SPLIT
# tiles that span the quote/letter/colon boundary ('"ag' + 'e":' spells
# "age":), letter/digit singles, content tiles, and TRAP tiles that start
# legal but end illegal - they exist to expose naive masking bugs.
JSON_VOCAB = Vocabulary(
    [
        "{", "}", ",", ":", " ", '"',
        '"name"', '"age"',
        '"n', 'ame":', '"ag', 'e":',
        "n", "a", "m", "e", "g",
        "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "42", "23", "99", "31",
        "Alice", "Bob", "Carol", "Dave", "Eve", "Zia",
        '"naming"', '"nam!', '"age!', '"agex', "99x",
    ]
)

# The date vocabulary: digit tiles, the dash, and one deliberately
# boundary-spanning tile '24-0' (year -> dash -> month in ONE tile).
DATE_VOCAB = Vocabulary(
    ["1", "3", "0", "2", "4", "-", "5", "6", "7", "8", "9", "19", "20", "24-0", "13", "45"]
)

# Hand-authored synthetic training corpus for the toy bigram LM: the
# stand-in for "a well-prompted model" that has seen valid examples.
CORPUS = [
    '{"name": "Alice", "age": 42}',
    '{"name": "Bob", "age": 23}',
    '{"name": "Carol", "age": 7}',
    '{"name": "Dave", "age": 99}',
    '{"name": "Eve", "age": 31}',
    '{"name": "Zia", "age": 8}',
    '{"name": "Alice", "age": 5}',
]


# ---------------------------------------------------------------------------
# Toy language models (pure numpy; no torch anywhere)
# ---------------------------------------------------------------------------


class ToyLM:
    """Base class: logits over [tiles..., eos] given the token-id prefix."""

    def logits(self, prefix: list[int]) -> np.ndarray:
        raise NotImplementedError


class UniformLM(ToyLM):
    """Uninformative model: every tile scores the same.

    With masking, sampling becomes 'uniform over grammatically allowed
    tiles' - pure grammar-driven generation. Without masking, it is noise,
    which is why unconstrained decoding under this model almost never
    produces a valid string.
    """

    def __init__(self, n_outputs: int) -> None:
        if n_outputs < 2:
            raise ValueError("n_outputs must cover tiles + eos")
        self.n_outputs = n_outputs

    def logits(self, prefix: list[int]) -> np.ndarray:
        return np.zeros(self.n_outputs, dtype=float)


class BigramLM(ToyLM):
    """Bigram model over tile ids with add-k smoothing, trained on the
    tokenized corpus. This is our 'prompt-only' baseline: it has seen seven
    perfectly valid JSON persons, yet unconstrained decoding still fails -
    the exact failure mode the card warns about for prompt instructions.
    """

    def __init__(self, vocab: Vocabulary, corpus: list[str], smoothing: float = 0.1) -> None:
        self.vocab = vocab
        self.smoothing = smoothing
        V = vocab.size
        self.bos = V  # extra row for "beginning of sequence"
        counts = np.full((V + 1, V), smoothing, dtype=float)
        for text in corpus:
            seq = vocab.encode(text) + [vocab.eos_id]
            counts[self.bos, seq[0]] += 1.0
            for a, b in zip(seq, seq[1:]):
                counts[a, b] += 1.0
        # log(counts) works directly as logits: exp(log c) is proportional
        # to the (smoothed) bigram probability, which is all sampling needs.
        self._log = np.log(counts)

    def logits(self, prefix: list[int]) -> np.ndarray:
        row = self.bos if not prefix else prefix[-1]
        return self._log[row]


class BiasedLM(ToyLM):
    """Wrap any LM and add fixed logit bonuses to chosen tiles.

    Used to simulate a tokenizer/model that PREFERS split tiles like
    '"ag' + 'e":' over the atomic '"age"' - which is exactly what real
    subword models do, and why masks must be token-aware.
    """

    def __init__(self, base: ToyLM, vocab: Vocabulary, bonus: dict[str, float]) -> None:
        self.base = base
        vec = np.zeros(vocab.size, dtype=float)
        for tok, b in bonus.items():
            vec[vocab.token_id(tok)] += b
        self._bonus = vec

    def logits(self, prefix: list[int]) -> np.ndarray:
        return self.base.logits(prefix) + self._bonus


# ---------------------------------------------------------------------------
# Mask engines (the heart of constrained decoding)
# ---------------------------------------------------------------------------


class TokenAwareMaskEngine:
    """Allowed-tile masks that walk the DFA over the WHOLE tile.

    A tile is allowed from state s iff consuming ALL of its characters
    lands in a state from which acceptance is still reachable (a "live"
    state) - when check_live=False this second condition is dropped,
    reproducing the prefix-valid-but-dead-end failure mode. eos is allowed
    only in accepting states, so a completed string is always in the
    language: that is the guarantee. Construction precomputes the full
    (state, tile) table - the one-time "grammar compilation" cost - and
    verifies that every live state has at least one usable tile.
    """

    def __init__(self, dfa: DFA, vocab: Vocabulary, check_live: bool = True) -> None:
        self.dfa = dfa
        self.vocab = vocab
        self.check_live = check_live
        live = dfa.live_states()
        self._masks: dict[str, np.ndarray] = {}
        self._next: dict[str, list[str | None]] = {}
        for state in dfa.states:
            mask = np.zeros(vocab.size, dtype=bool)
            nexts: list[str | None] = []
            for tid, tile in enumerate(vocab.tokens):
                nxt = dfa.advance(state, tile)
                if check_live and nxt is not None and nxt not in live:
                    nxt = None  # tile lands in a dead end: forbid by construction
                nexts.append(nxt)
                if nxt is not None:
                    mask[tid] = True
            if state in dfa.accept_states:
                mask[vocab.eos_id] = True
            self._masks[state] = mask
            self._next[state] = nexts
        if check_live:
            self._check_coverage()

    def _check_coverage(self) -> None:
        """Every TILE-REACHABLE state must offer at least one tile (or eos).

        Otherwise decoding could dead-end for VOCABULARY reasons - e.g.
        pairing this grammar with a vocabulary that has no tile for the
        required next characters. Only states reachable by emitting actual
        tiles are checked (DFA states no tile path can reach, such as the
        middle of a pinned literal value, are irrelevant). Fails at build
        time instead of mid-decode.
        """
        uncovered: list[str] = []
        seen = {self.dfa.start}
        queue = [self.dfa.start]
        while queue:
            s = queue.pop()
            if not self._masks[s].any():
                uncovered.append(s)
                continue  # dead end: the tile walk cannot continue from here
            for nxt in self._next[s]:
                if nxt is not None and nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        if uncovered:
            raise ValueError(
                "vocabulary does not cover tile-reachable DFA states: "
                f"{sorted(uncovered)}. Add tiles whose characters continue "
                "the grammar from those states."
            )

    def allowed_mask(self, state: str) -> np.ndarray:
        """Boolean mask over [tiles..., eos] for the current state."""
        return self._masks[state]

    def allows(self, state: str, tile: str) -> bool:
        """Public helper for demonstrations (trap-tile decisions etc.)."""
        return bool(self._masks[state][self.vocab.token_id(tile)])


class NaiveFirstCharMaskEngine:
    """The classic bug: apply a CHARACTER-level mask to a TILE vocabulary.

    Only the tile's FIRST character is checked against the DFA, so a tile
    like '"naming"' passes at a state expecting '"' even though its tail
    leaves the language. Kept deliberately to measure the failure mode.
    """

    def __init__(self, dfa: DFA, vocab: Vocabulary) -> None:
        self.dfa = dfa
        self.vocab = vocab

    def allowed_mask(self, state: str) -> np.ndarray:
        mask = np.zeros(self.vocab.size, dtype=bool)
        for tid, tile in enumerate(self.vocab.tokens):
            if self.dfa.step(state, tile[0]) is not None:  # BUG: tail ignored
                mask[tid] = True
        if state in self.dfa.accept_states:
            mask[self.vocab.eos_id] = True
        return mask

    def allows(self, state: str, tile: str) -> bool:
        return self.dfa.step(state, tile[0]) is not None


# ---------------------------------------------------------------------------
# Decoding (greedy + sampled, unconstrained + masked, single + batch)
# ---------------------------------------------------------------------------


@dataclass
class DecodeResult:
    """One completed (or truncated) decode."""

    text: str
    token_strs: list[str]
    final_state: str | None
    finished: str  # "eos" or "max_tokens"
    n_steps: int


def _choose(
    logits: np.ndarray,
    mask: np.ndarray | None,
    mode: str,
    temperature: float,
    rng: np.random.Generator | None,
) -> int:
    """Shared argmax/softmax-with-temperature step (DRY for all decoders)."""
    if mask is not None:
        logits = np.where(mask, logits, -np.inf)
    if mode == "greedy":
        return int(np.argmax(logits))
    z = logits / temperature
    z = z - np.max(z)
    p = np.exp(z)
    p = p / p.sum()
    return int(rng.choice(len(p), p=p))


def decode(
    lm: ToyLM,
    vocab: Vocabulary,
    engine: TokenAwareMaskEngine | NaiveFirstCharMaskEngine | None = None,
    mode: str = "sample",
    temperature: float = 1.0,
    max_tokens: int = 64,
    rng: np.random.Generator | None = None,
    banned: frozenset[int] | set[int] = frozenset(),
) -> DecodeResult:
    """Decode one sequence; `engine=None` means fully unconstrained.

    Raises DeadEndStateError when the allowed mask becomes empty (a
    grammar or vocabulary bug) or when a naively-masked tile's tail left
    the language - the error carries the partial text for reporting.
    """
    if mode not in ("greedy", "sample"):
        raise ValueError(f"mode must be 'greedy' or 'sample', got {mode!r}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if rng is None:
        rng = np.random.default_rng(SEED)
    state = engine.dfa.start if engine is not None else None
    prefix: list[int] = []
    finished = "max_tokens"
    for _step in range(max_tokens):
        mask = engine.allowed_mask(state) if engine is not None else None
        if mask is not None:
            if banned:
                mask = mask.copy()
                mask[list(banned)] = False
            if not mask.any():
                raise DeadEndStateError(
                    f"no allowed tile from state {state!r} of DFA "
                    f"{engine.dfa.name!r}: dead end (grammar/vocabulary bug)",
                    text=vocab.decode(prefix),
                )
        logits = lm.logits(prefix)
        choice = _choose(logits, mask, mode, temperature, rng)
        if choice == vocab.eos_id:
            finished = "eos"
            break
        prefix.append(choice)
        if engine is not None:
            state = engine.dfa.advance(state, vocab.tokens[choice])
            if state is None:
                # Only reachable with the naive engine: the tile's tail
                # left the language even though its first char was legal.
                raise DeadEndStateError(
                    f"tile {vocab.tokens[choice]!r} left the language after "
                    "its first character (naive first-char masking bug)",
                    text=vocab.decode(prefix),
                )
    return DecodeResult(
        text=vocab.decode(prefix),
        token_strs=[vocab.tokens[i] for i in prefix],
        final_state=state,
        finished=finished,
        n_steps=len(prefix) + (1 if finished == "eos" else 0),
    )


@dataclass
class BatchStats:
    """Aggregated results of n decodes under one validator."""

    texts: list[str]
    valid: list[bool]
    reasons: list[str]
    total_steps: int

    @property
    def violation_rate(self) -> float:
        return 1.0 - (sum(self.valid) / len(self.valid) if self.valid else 0.0)


def run_batch(
    lm: ToyLM,
    vocab: Vocabulary,
    validator: Validator,
    engine: TokenAwareMaskEngine | NaiveFirstCharMaskEngine | None = None,
    n: int = 40,
    mode: str = "sample",
    temperature: float = 1.0,
    seed: int = SEED,
    banned: frozenset[int] | set[int] = frozenset(),
    max_tokens: int = 64,
) -> BatchStats:
    """Run n independent decodes and validate every completed output.

    DeadEndStateError is caught and recorded as an invalid output with
    its reason - for naive/prefix engines that IS the failure mode.
    """
    rng = np.random.default_rng(seed)
    texts: list[str] = []
    valid: list[bool] = []
    reasons: list[str] = []
    steps = 0
    for _i in range(n):
        try:
            res = decode(
                lm, vocab, engine=engine, mode=mode, temperature=temperature,
                rng=rng, banned=banned, max_tokens=max_tokens,
            )
            ok, why = validator(res.text)
            texts.append(res.text)
            valid.append(ok)
            reasons.append(why if ok is False else "ok")
            steps += res.n_steps
        except DeadEndStateError as err:
            # A dead end means the run cannot complete: an invalid output.
            texts.append(err.text)
            valid.append(False)
            reasons.append(f"dead end: {err}")
            steps += 1
    return BatchStats(texts, valid, reasons, steps)


def decode_batch(
    lm: ToyLM,
    vocab: Vocabulary,
    validator: Validator,
    engine: TokenAwareMaskEngine | NaiveFirstCharMaskEngine | None = None,
    batch_size: int = 8,
    n_batches: int = 5,
    mode: str = "sample",
    temperature: float = 1.0,
    seed: int = SEED,
    max_tokens: int = 64,
) -> dict:
    """Simulate BATCHED constrained decoding.

    The card notes batch constrained decoding is harder: every sequence
    sits in its own FSM state, so each row of the batch needs its own
    mask even though the model forward pass is shared. This loop makes
    that per-sequence mask work explicit and times it.
    """
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    total_steps = 0
    n_valid = 0
    n_done = 0
    for _b in range(n_batches):
        seqs = [
            {
                "ids": [],
                "state": engine.dfa.start if engine else None,
                "done": False,
                "steps": 0,
            }
            for _ in range(batch_size)
        ]
        active = batch_size
        while active > 0:
            for seq in seqs:
                if seq["done"]:
                    continue
                seq["steps"] += 1
                if seq["steps"] > max_tokens:
                    # hit the step cap without eos: unfinished (invalid)
                    seq["done"] = True
                    active -= 1
                    continue
                mask = engine.allowed_mask(seq["state"]) if engine else None
                if mask is not None and not mask.any():
                    seq["done"] = True
                    active -= 1
                    continue
                logits = lm.logits(seq["ids"])
                choice = _choose(logits, mask, mode, temperature, rng)
                total_steps += 1
                if choice == vocab.eos_id:
                    seq["done"] = True
                    active -= 1
                    ok, _why = validator(vocab.decode(seq["ids"]))
                    n_valid += int(ok)
                    n_done += 1
                    continue
                seq["ids"].append(choice)
                if engine is not None:
                    seq["state"] = engine.dfa.advance(
                        seq["state"], vocab.tokens[choice]
                    )
                    if seq["state"] is None:  # naive-engine tail failure
                        seq["done"] = True
                        active -= 1
        # sequences that hit max_tokens inside the loop simply never emit
        # eos; count them as unfinished (they are invalid outputs).
    seconds = time.perf_counter() - t0
    return {
        "seconds": seconds,
        "total_steps": total_steps,
        "tokens_per_sec": total_steps / seconds if seconds > 0 else float("inf"),
        "n_seqs": batch_size * n_batches,
        "n_completed_valid": n_valid,
    }


# ---------------------------------------------------------------------------
# Validators (the independent second line of defense)
# ---------------------------------------------------------------------------


def validate_person_json(text: str) -> tuple[bool, str]:
    """Structural check with a SEPARATE parser: json.loads + required keys,
    letter-only name, integer age 1..999 (no leading zeros by grammar)."""
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, ValueError) as err:
        return False, f"not parseable JSON ({err})"
    if not isinstance(obj, dict):
        return False, "not a JSON object"
    if list(obj.keys()) != ["name", "age"]:
        return False, f"keys {list(obj.keys())} != ['name', 'age']"
    name, age = obj["name"], obj["age"]
    if not isinstance(name, str) or not name.isalpha():
        return False, f"name {name!r} is not a letters-only string"
    if isinstance(age, bool) or not isinstance(age, int) or not 1 <= age <= 999:
        return False, f"age {age!r} is not an int in 1..999"
    return True, "ok"


def validate_date_text(text: str) -> tuple[bool, str]:
    """Format check with the independent stdlib regex engine."""
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return True, "ok"
    return False, "does not match YYYY-MM-DD"


def calendar_valid(date_text: str) -> bool:
    """Semantic layer the grammar cannot express: real calendar dates."""
    try:
        datetime.strptime(date_text, "%Y-%m-%d")
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Shared demo helpers (used by scenarios AND exercise solutions - DRY)
# ---------------------------------------------------------------------------


def trap_decision_rows(
    dfa: DFA,
    vocab: Vocabulary,
    naive: NaiveFirstCharMaskEngine,
    aware: TokenAwareMaskEngine,
    cases: list[tuple[str, str]],
) -> list[tuple[str, str, bool, bool]]:
    """For (state, tile) pairs: would the naive and token-aware masks allow
    it? Rows where the two disagree are exactly the boundary bug cases."""
    rows = []
    for state, tile in cases:
        rows.append((state, tile, naive.allows(state, tile), aware.allows(state, tile)))
    return rows


def split_token_demo(vocab: Vocabulary, dfa: DFA, base_lm: ToyLM) -> DecodeResult:
    """Force decoding through the SPLIT tiles '"ag' + 'e":' by banning the
    atomic key tiles and biasing the LM toward the splits."""
    lm = BiasedLM(base_lm, vocab, {'"ag': 5.0, 'e":': 5.0})
    engine = TokenAwareMaskEngine(dfa, vocab)
    banned = {vocab.token_id('"name"'), vocab.token_id('"age"')}
    return decode(lm, vocab, engine=engine, mode="greedy", banned=banned)


def _person_names(texts: list[str]) -> Counter:
    """Name distribution over VALID person JSON texts."""
    names: Counter = Counter()
    for t in texts:
        try:
            obj = json.loads(t)
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                names[obj["name"]] += 1
        except (json.JSONDecodeError, ValueError):
            continue
    return names


def shannon_entropy(counter: Counter) -> float:
    """Entropy in bits of an empirical distribution (0.0 if empty)."""
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    # + 0.0 normalizes the -0.0 of single-value distributions to clean 0.0
    return -sum((c / total) * math.log2(c / total) for c in counter.values()) + 0.0


def diversity_stats(texts: list[str], valid: list[bool]) -> dict:
    """Diversity of the VALID outputs: distinct texts, distinct names,
    name entropy - the measured cost of over-constraining."""
    valid_texts = [t for t, ok in zip(texts, valid) if ok]
    names = _person_names(valid_texts)
    return {
        "n_valid": len(valid_texts),
        "distinct_texts": len(set(valid_texts)),
        "distinct_names": len(names),
        "name_entropy": shannon_entropy(names),
    }


def measure_throughput(
    lm: ToyLM,
    vocab: Vocabulary,
    validator: Validator,
    engine: TokenAwareMaskEngine | NaiveFirstCharMaskEngine | None = None,
    n: int = 40,
    mode: str = "sample",
    temperature: float = 1.0,
    seed: int = SEED,
) -> dict:
    """Time a whole batch of decodes; report tokens/sec and violations."""
    t0 = time.perf_counter()
    stats = run_batch(
        lm, vocab, validator, engine=engine, n=n, mode=mode,
        temperature=temperature, seed=seed,
    )
    seconds = time.perf_counter() - t0
    return {
        "seconds": seconds,
        "total_steps": stats.total_steps,
        "tokens_per_sec": stats.total_steps / seconds if seconds > 0 else float("inf"),
        "violation_rate": stats.violation_rate,
    }


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


@dataclass
class Scenario:
    """Base class: run() executes the scenario and returns its metrics."""

    name: str
    description: str = ""

    def run(self) -> dict:
        raise NotImplementedError


@dataclass
class ConstrainedGenerationScenario(Scenario):
    """Happy path: masked greedy + sampled decoding with ZERO violations.

    Every completed output is re-validated with independent parsers
    (json.loads / re.fullmatch) - the guarantee is checked, not trusted.
    """

    n_json: int = 40
    n_dates: int = 30

    def run(self) -> dict:
        print(f"  scenario: {self.name}")
        dfa = build_person_json_dfa()
        engine = TokenAwareMaskEngine(dfa, JSON_VOCAB)
        lm = BigramLM(JSON_VOCAB, CORPUS)

        greedy = decode(lm, JSON_VOCAB, engine=engine, mode="greedy")
        ok, why = validate_person_json(greedy.text)
        print(f"  constrained greedy  -> {greedy.text!r}  valid={ok} ({why})")
        print(f"    tokens: {greedy.token_strs}")
        assert ok, "greedy constrained output must be valid"

        stats = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=engine, n=self.n_json
        )
        rate = stats.violation_rate
        print(
            f"  constrained sampled  -> {sum(stats.valid)}/{self.n_json} valid, "
            f"violation rate {rate:.3f}"
        )
        for t in stats.texts[:3]:
            print(f"    sample: {t}")
        assert rate == 0.0, "token-aware constrained decoding must give 0 violations"
        # The guarantee, verified tile by tile on every output:
        for text, good in zip(stats.texts, stats.valid):
            assert good and validate_person_json(text)[0]

        # Dates with the uniform LM: pure grammar-driven sampling.
        date_dfa = build_date_dfa()
        date_engine = TokenAwareMaskEngine(date_dfa, DATE_VOCAB)
        uni = UniformLM(DATE_VOCAB.size)
        dstats = run_batch(
            uni, DATE_VOCAB, validate_date_text, engine=date_engine, n=self.n_dates
        )
        print(
            f"  constrained dates    -> {sum(dstats.valid)}/{self.n_dates} valid "
            f"format, violation rate {dstats.violation_rate:.3f}"
        )
        print(f"    samples: {dstats.texts[:4]}")
        assert dstats.violation_rate == 0.0, "date grammar guarantee broken"
        bad_cal = [t for t in dstats.texts if not calendar_valid(t)]
        share = len(bad_cal) / self.n_dates
        print(
            f"  calendar check: {len(bad_cal)}/{self.n_dates} format-valid dates "
            f"are calendar-INVALID (share {share:.3f}) - grammar != semantics"
        )
        print(f"    calendar-invalid examples: {bad_cal[:3]}")
        return {
            "json_greedy_valid": ok,
            "json_sampled_violation_rate": rate,
            "date_violation_rate": dstats.violation_rate,
            "calendar_invalid_share": share,
        }


@dataclass
class BaselineComparisonScenario(Scenario):
    """Prompt-only (unconstrained) and naive first-char masking fail;
    token-aware masking does not. Produces the figure-2 measurements."""

    n_sampled: int = 40
    n_naive: int = 50

    def run(self) -> dict:
        print(f"  scenario: {self.name}")
        dfa = build_person_json_dfa()
        lm = BigramLM(JSON_VOCAB, CORPUS)
        aware = TokenAwareMaskEngine(dfa, JSON_VOCAB)
        naive = NaiveFirstCharMaskEngine(dfa, JSON_VOCAB)

        g = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=None, n=5, mode="greedy"
        )
        print(
            f"  unconstrained greedy  -> violation rate {g.violation_rate:.3f} "
            f"(deterministic loop; example: {g.texts[0][:48]!r}...)"
        )
        print(f"    failure reason: {g.reasons[0]}")
        assert g.violation_rate > 0, "unconstrained greedy must fail the schema"

        s = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=None, n=self.n_sampled
        )
        print(
            f"  unconstrained sampled -> violation rate {s.violation_rate:.3f} "
            f"({sum(s.valid)}/{self.n_sampled} valid)"
        )
        assert s.violation_rate > 0, "unconstrained sampling must fail sometimes"
        for t, why in list(zip(s.texts, s.reasons))[:2]:
            if why != "ok":
                print(f"    invalid sample ({why}): {t[:52]!r}")

        nv = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=naive, n=self.n_naive
        )
        print(
            f"  naive first-char mask -> violation rate {nv.violation_rate:.3f} "
            f"({sum(nv.valid)}/{self.n_naive} valid)"
        )
        dead = [r for r in nv.reasons if r.startswith("dead end")]
        if dead:
            print(f"    failure reason example: {dead[0]}")
        assert nv.violation_rate > 0, (
            "naive masking must fail on trap tiles (seed-deterministic)"
        )

        av = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=aware, n=self.n_sampled
        )
        print(
            f"  token-aware mask      -> violation rate {av.violation_rate:.3f} "
            f"({sum(av.valid)}/{self.n_sampled} valid)"
        )
        assert av.violation_rate == 0.0, "token-aware guarantee broken"
        return {
            "unconstrained_greedy": g.violation_rate,
            "unconstrained_sampled": s.violation_rate,
            "naive_sampled": nv.violation_rate,
            "constrained_sampled": av.violation_rate,
            "constrained_greedy": 0.0,
            "n_sampled": self.n_sampled,
            "n_naive": self.n_naive,
            "unconstrained_texts": s.texts,
            "unconstrained_valid": s.valid,
        }


@dataclass
class DeadEndScenario(Scenario):
    """Dead-end states: detection, avoidance by construction, the empty-mask
    failure, and the grammar-vs-calendar semantics boundary."""

    def run(self) -> dict:
        print(f"  scenario: {self.name}")
        buggy = build_date_dfa(buggy_month=True)
        dead = buggy.dead_end_states()
        print(f"  buggy date DFA dead-end states (detected): {dead}")
        assert dead == ["mBUG"], "expected exactly the mBUG dead end"
        # Dead ends and over-permissiveness co-occur in buggy grammars:
        print(f"    buggy accepts '2024-23-01' (month 23!): {buggy.accepts('2024-23-01')}")
        print(f"    buggy rejects   '2024-11-05' (month 11): {buggy.accepts('2024-11-05')}")

        # A model that loves the digit '1' (then '3') walks straight at the bug.
        lm = BiasedLM(UniformLM(DATE_VOCAB.size), DATE_VOCAB, {"1": 3.0, "3": 2.0})

        # (a) Token-aware masking PRUNES tiles that lead into dead ends,
        #     so decoding avoids mBUG by construction and still finishes.
        live_engine = TokenAwareMaskEngine(buggy, DATE_VOCAB)
        res = decode(lm, DATE_VOCAB, engine=live_engine, mode="greedy")
        fmt_ok, _ = validate_date_text(res.text)
        print(
            f"  live-check engine    -> {res.text!r} format-valid={fmt_ok} "
            f"(month tens '1' pruned: no tile may enter mBUG)"
        )
        assert fmt_ok, "live-check engine must still finish a valid date"

        # (b) Without the live check (prefix-valid masking only) the same
        #     walk enters mBUG and the mask becomes empty: a hard failure.
        prefix_engine = TokenAwareMaskEngine(buggy, DATE_VOCAB, check_live=False)
        try:
            decode(lm, DATE_VOCAB, engine=prefix_engine, mode="greedy")
            raise AssertionError("prefix engine should have dead-ended")
        except DeadEndStateError as err:
            print(f"  prefix-only engine   -> DeadEndStateError: {err}")
            print(f"    partial output: {err.text!r}")
            assert "mBUG" in str(err)

        # (c) The grammar/format vs calendar/semantics boundary.
        fixed = build_date_dfa()
        print(
            f"  grammar accepts '2024-13-45': {fixed.accepts('2024-13-45')}; "
            f"calendar accepts it: {calendar_valid('2024-13-45')} "
            "(constraints guarantee FORM, not facts)"
        )
        print(f"  empty input '' accepted by date DFA: {fixed.accepts('')}")
        return {
            "dead_ends": dead,
            "live_check_avoided": res.text,
            "calendar_gap": fixed.accepts("2024-13-45") and not calendar_valid("2024-13-45"),
        }


@dataclass
class BoundaryTokenScenario(Scenario):
    """Tiles that span valid/invalid boundaries: naive per-character masks
    break, token-aware masks handle them - including forced SPLIT tiles."""

    def run(self) -> dict:
        print(f"  scenario: {self.name}")
        dfa = build_person_json_dfa()
        aware = TokenAwareMaskEngine(dfa, JSON_VOCAB)
        naive = NaiveFirstCharMaskEngine(dfa, JSON_VOCAB)
        print("  tile decisions at critical states (state, tile, naive, token-aware):")
        cases = [
            ("s1", '"naming"'),   # trap: starts with a legal '"', tail dies
            ("s1", '"ag'),        # split tile: legal as a whole
            ("s14", '"agex'),     # trap at the "age" key position
            ("s21", "99x"),       # trap: 99 legal, 'x' dies
            ("s21", "42"),        # honest tile both engines must allow
            ("s10", "Alice"),     # honest content tile
        ]
        rows = trap_decision_rows(dfa, JSON_VOCAB, naive, aware, cases)
        for state, tile, n_ok, a_ok in rows:
            flag = "  <-- DISAGREEMENT (the bug)" if n_ok != a_ok else ""
            print(f"    ({state:>4}, {tile!r:>11}) naive={str(n_ok):>5}  aware={str(a_ok):>5}{flag}")
        disagreements = [r for r in rows if r[2] != r[3]]
        assert disagreements, "trap tiles must expose naive/aware disagreement"
        for _s, _t, n_ok, _a in disagreements:
            assert n_ok and not _a  # naive wrongly allows, aware blocks

        # Forced split-tile decoding: the atomic key tiles are banned, the
        # model prefers '"ag' + 'e":' - and the output is still valid JSON.
        base_lm = BigramLM(JSON_VOCAB, CORPUS)
        res = split_token_demo(JSON_VOCAB, dfa, base_lm)
        ok, why = validate_person_json(res.text)
        print(f"  split-tile greedy    -> {res.text!r}  valid={ok} ({why})")
        print(f"    token stream: {res.token_strs}")
        assert ok, "split-tile decode must still satisfy the grammar"
        assert '"ag' in res.token_strs and 'e":' in res.token_strs, (
            "demo must exercise the boundary-spanning split tiles"
        )
        # The date vocabulary shows the same phenomenon with one 4-char tile
        # that spans year -> dash -> month ('24-0').
        date_dfa = build_date_dfa()
        date_engine = TokenAwareMaskEngine(date_dfa, DATE_VOCAB)
        print(
            f"  boundary tile '24-0' allowed at y2 (year->dash->month): "
            f"{date_engine.allows('y2', '24-0')}; allowed at y0: "
            f"{date_engine.allows('y0', '24-0')}"
        )
        return {"rows": rows, "split_text": res.text}


@dataclass
class OverheadDiversityScenario(Scenario):
    """The price of constraints: compile cost, per-token overhead, batch
    behavior, and the diversity lost to over-strict grammars."""

    n: int = 40

    def run(self) -> dict:
        print(f"  scenario: {self.name}")
        dfa_full = build_person_json_dfa()
        dfa_strict = build_person_json_dfa(strict_name="Alice", strict_age="42")
        lm = BigramLM(JSON_VOCAB, CORPUS)

        # Grammar compilation: the one-time cost of building (state, tile)
        # tables - the miniature analogue of compiling an Outlines grammar.
        t0 = time.perf_counter()
        TokenAwareMaskEngine(dfa_full, JSON_VOCAB)
        compile_s = time.perf_counter() - t0
        print(f"  grammar compilation (one-time): {compile_s * 1000:.2f} ms")

        unc = measure_throughput(
            lm, JSON_VOCAB, validate_person_json, engine=None, n=self.n, seed=SEED
        )
        con = measure_throughput(
            lm, JSON_VOCAB, validate_person_json,
            engine=TokenAwareMaskEngine(dfa_full, JSON_VOCAB), n=self.n, seed=SEED,
        )
        ratio = con["seconds"] / unc["seconds"] if unc["seconds"] > 0 else float("inf")
        print(
            f"  unconstrained: {unc['tokens_per_sec']:.0f} tok/s "
            f"({unc['seconds'] * 1000:.1f} ms for {unc['total_steps']} steps)"
        )
        print(
            f"  constrained  : {con['tokens_per_sec']:.0f} tok/s "
            f"({con['seconds'] * 1000:.1f} ms for {con['total_steps']} steps)"
        )
        print(
            f"  per-run time ratio constrained/unconstrained: {ratio:.2f}x "
            "(machine-dependent; includes mask lookups + state tracking)"
        )
        assert con["violation_rate"] == 0.0 and unc["violation_rate"] > 0

        # Batch decoding: per-sequence states mean per-sequence masks.
        engine = TokenAwareMaskEngine(dfa_full, JSON_VOCAB)
        b1_unc = decode_batch(
            lm, JSON_VOCAB, validate_person_json, engine=None,
            batch_size=1, n_batches=self.n, seed=SEED + 10,
        )
        b8_unc = decode_batch(
            lm, JSON_VOCAB, validate_person_json, engine=None,
            batch_size=8, n_batches=5, seed=SEED + 11,
        )
        b8_con = decode_batch(
            lm, JSON_VOCAB, validate_person_json, engine=engine,
            batch_size=8, n_batches=5, seed=SEED + 12,
        )
        print(
            f"  batch 1 unconstrained: {b1_unc['tokens_per_sec']:.0f} tok/s | "
            f"batch 8 unconstrained: {b8_unc['tokens_per_sec']:.0f} tok/s | "
            f"batch 8 constrained: {b8_con['tokens_per_sec']:.0f} tok/s"
        )
        print(
            "  (each batch row needs its own mask - FSM states differ per "
            "sequence; the number is machine-dependent, the method is not)"
        )

        # Diversity: full grammar vs over-strict grammar vs unconstrained.
        full_stats = run_batch(
            lm, JSON_VOCAB, validate_person_json,
            engine=TokenAwareMaskEngine(dfa_full, JSON_VOCAB), n=self.n, seed=SEED + 20,
        )
        strict_stats = run_batch(
            lm, JSON_VOCAB, validate_person_json,
            engine=TokenAwareMaskEngine(dfa_strict, JSON_VOCAB), n=self.n, seed=SEED + 21,
        )
        div_full = diversity_stats(full_stats.texts, full_stats.valid)
        div_strict = diversity_stats(strict_stats.texts, strict_stats.valid)
        unc_stats = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=None, n=self.n, seed=SEED + 22
        )
        div_unc = diversity_stats(unc_stats.texts, unc_stats.valid)
        print(
            f"  diversity (valid outputs): unconstrained n_valid={div_unc['n_valid']}, "
            f"distinct={div_unc['distinct_texts']}; constrained-full "
            f"n_valid={div_full['n_valid']}, distinct={div_full['distinct_texts']}, "
            f"names={div_full['distinct_names']}, entropy={div_full['name_entropy']:.2f}"
        )
        print(
            f"  constrained-strict (name='Alice', age=42): n_valid="
            f"{div_strict['n_valid']}, distinct={div_strict['distinct_texts']}, "
            f"names={div_strict['distinct_names']}, entropy="
            f"{div_strict['name_entropy']:.2f}  <-- over-constrained collapse"
        )
        assert div_strict["distinct_texts"] == 1 and div_strict["name_entropy"] == 0.0
        assert div_full["distinct_names"] >= 2 and div_full["name_entropy"] > 0.0
        return {
            "compile_seconds": compile_s,
            "unc_tokens_per_sec": unc["tokens_per_sec"],
            "con_tokens_per_sec": con["tokens_per_sec"],
            "overhead_ratio": ratio,
            "batch": {
                "unconstrained_b1": b1_unc["tokens_per_sec"],
                "unconstrained_b8": b8_unc["tokens_per_sec"],
                "constrained_b8": b8_con["tokens_per_sec"],
            },
            "diversity": {
                "unconstrained": div_unc,
                "constrained_full": div_full,
                "constrained_strict": div_strict,
            },
        }


# ---------------------------------------------------------------------------
# Exercise solutions (card exercises, implemented as runnable classes)
# ---------------------------------------------------------------------------


@dataclass
class Exercise1Solution:
    """Card exercise: 'Implement FSM-based constraint for a simple JSON
    object' + generate N valid outputs with ZERO violations.

    Builds (by hand) a DFA for {"id": <int 1-999>}, samples 50 constrained
    outputs, validates every one with json.loads + a range check, and
    cross-checks the DFA against the module's regex compiler and
    re.fullmatch on random strings.
    """

    n: int = 50
    seed: int = SEED

    def _build_id_dfa(self) -> DFA:
        """Hand-built FSM for {"id": <1-3 digit int, no leading zero>}."""
        T: list[tuple[str, str, str]] = []
        _add_triples(T, "t0", "{", "t1")
        _add_triples(T, "t1", '"', "t2")
        _add_triples(T, "t2", "i", "t3")
        _add_triples(T, "t3", "d", "t4")
        _add_triples(T, "t4", '"', "t5")
        _add_triples(T, "t5", ":", "t6")
        _add_triples(T, "t6", " ", "t7")
        _add_triples(T, "t7", "123456789", "t8")  # first digit: no zero
        _add_triples(T, "t8", string.digits, "t9")
        _add_triples(T, "t9", string.digits, "t10")
        _add_triples(T, "t8", "}", "tACC")
        _add_triples(T, "t9", "}", "tACC")
        _add_triples(T, "t10", "}", "tACC")
        return _dfa_from_triples(T, "t0", frozenset({"tACC"}), "id_json")

    def run(self) -> dict:
        print("  Exercise 1: hand-built FSM for {\"id\": <int 1-999>}, 50 outputs")
        dfa = self._build_id_dfa()
        pattern = r'\{"id": [1-9][0-9]{0,2}\}'
        # Cross-check: my hand FSM == regex-compiled DFA == re.fullmatch.
        regex_dfa = compile_regex_to_dfa(pattern, name="id_regex")
        rng = np.random.default_rng(self.seed + 1)
        pool = sorted(set("0123456789{}\": ,idxab"))
        agree_re = agree_hand = 0
        for _ in range(300):
            length = int(rng.integers(0, 12))
            s = "".join(str(c) for c in rng.choice(pool, size=length))
            want = bool(re.fullmatch(pattern, s))
            agree_re += int(regex_dfa.accepts(s) == want)
            agree_hand += int(dfa.accepts(s) == want)
        print(
            f"    cross-check on 300 random strings: regex-DFA vs re.fullmatch "
            f"{agree_re / 300:.3f}; hand DFA vs re.fullmatch {agree_hand / 300:.3f}"
        )
        assert agree_re == 300 and agree_hand == 300, "compiler or DFA mismatch"

        vocab = Vocabulary(
            ["{", "}", ":", " ", '"', '"id"', "i", "d", 'd":']
            + list(string.digits)
            + ["123", "42", "99"]
        )
        engine = TokenAwareMaskEngine(dfa, vocab)  # runs the coverage check
        stats = run_batch(
            UniformLM(vocab.size), vocab, self._validator,
            engine=engine, n=self.n, seed=self.seed,
        )
        print(
            f"    constrained sampling: {sum(stats.valid)}/{self.n} valid, "
            f"violation rate {stats.violation_rate:.3f}, "
            f"distinct outputs {len(set(stats.texts))}"
        )
        print(f"    samples: {stats.texts[:4]}")
        assert stats.violation_rate == 0.0, "FSM guarantee broken in exercise 1"
        return {
            "violation_rate": stats.violation_rate,
            "n_valid": sum(stats.valid),
            "distinct": len(set(stats.texts)),
        }

    @staticmethod
    def _validator(text: str) -> tuple[bool, str]:
        try:
            obj = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            return False, "not JSON"
        if list(obj.keys()) != ["id"]:
            return False, "wrong keys"
        val = obj["id"]
        if isinstance(val, bool) or not isinstance(val, int) or not 1 <= val <= 999:
            return False, "bad id"
        return True, "ok"


@dataclass
class Exercise2Solution:
    """Card/task exercise: token-aware masking and boundary-spanning tiles.

    (a) shows the naive vs token-aware decisions on trap tiles, (b)
    measures naive vs token-aware violation rates over 50 outputs, and
    (c) decodes through the split tiles '"ag' + 'e":' with the atomic key
    tiles banned, verifying the output is still valid JSON.
    """

    n: int = 50
    seed: int = SEED + 3

    def run(self) -> dict:
        print("  Exercise 2: token-aware masking and boundary-spanning tiles")
        dfa = build_person_json_dfa()
        aware = TokenAwareMaskEngine(dfa, JSON_VOCAB)
        naive = NaiveFirstCharMaskEngine(dfa, JSON_VOCAB)
        rows = trap_decision_rows(
            dfa, JSON_VOCAB, naive, aware,
            [("s1", '"naming"'), ("s14", '"agex'), ("s21", "99x"), ("s14", '"age"')],
        )
        for state, tile, n_ok, a_ok in rows:
            print(f"    ({state:>4}, {tile!r:>10}) naive={str(n_ok):>5} aware={str(a_ok):>5}")

        lm = BigramLM(JSON_VOCAB, CORPUS)
        naive_stats = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=naive,
            n=self.n, seed=self.seed,
        )
        aware_stats = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=aware,
            n=self.n, seed=self.seed,
        )
        print(
            f"    violation rates over {self.n} outputs: naive first-char "
            f"{naive_stats.violation_rate:.3f} vs token-aware "
            f"{aware_stats.violation_rate:.3f}"
        )
        assert naive_stats.violation_rate > 0, "naive masking must fail sometimes"
        assert aware_stats.violation_rate == 0.0, "token-aware guarantee broken"

        res = split_token_demo(JSON_VOCAB, dfa, lm)
        ok, _ = validate_person_json(res.text)
        print(f"    split-tile decode: {res.text!r} valid={ok}")
        print(f"      stream: {res.token_strs}")
        assert ok and '"ag' in res.token_strs
        return {
            "naive_rate": naive_stats.violation_rate,
            "aware_rate": aware_stats.violation_rate,
            "split_text": res.text,
        }


@dataclass
class Exercise3Solution:
    """Card exercise: 'Measure latency overhead for constrained decoding at
    batch size 1 and 8' plus the diversity cost of a strict grammar.

    Uses n=50 outputs per condition (the card's 50 structured prompts).
    """

    n: int = 50

    def run(self) -> dict:
        print("  Exercise 3: overhead (batch 1 vs 8) and diversity cost, n=50")
        dfa_full = build_person_json_dfa()
        dfa_strict = build_person_json_dfa(strict_name="Alice", strict_age="42")
        lm = BigramLM(JSON_VOCAB, CORPUS)
        engine = TokenAwareMaskEngine(dfa_full, JSON_VOCAB)

        unc = measure_throughput(
            lm, JSON_VOCAB, validate_person_json, engine=None, n=self.n, seed=SEED + 30
        )
        con = measure_throughput(
            lm, JSON_VOCAB, validate_person_json, engine=engine, n=self.n, seed=SEED + 31
        )
        b8 = decode_batch(
            lm, JSON_VOCAB, validate_person_json, engine=engine,
            batch_size=8, n_batches=6, seed=SEED + 32,
        )
        b1 = decode_batch(
            lm, JSON_VOCAB, validate_person_json, engine=None,
            batch_size=1, n_batches=6, seed=SEED + 33,
        )
        print(
            f"    batch 1 unconstrained: {unc['tokens_per_sec']:.0f} tok/s | "
            f"batch 1 constrained: {con['tokens_per_sec']:.0f} tok/s | "
            f"batch 8 constrained: {b8['tokens_per_sec']:.0f} tok/s | "
            f"batch 8 unconstrained: {b1['tokens_per_sec']:.0f} tok/s"
        )
        print(
            f"    constrained/unconstrained per-run ratio: "
            f"{con['seconds'] / unc['seconds']:.2f}x (machine-dependent)"
        )
        assert unc["violation_rate"] > 0 and con["violation_rate"] == 0.0

        full = run_batch(
            lm, JSON_VOCAB, validate_person_json, engine=engine,
            n=self.n, seed=SEED + 34,
        )
        strict = run_batch(
            lm, JSON_VOCAB, validate_person_json,
            engine=TokenAwareMaskEngine(dfa_strict, JSON_VOCAB),
            n=self.n, seed=SEED + 35,
        )
        div_full = diversity_stats(full.texts, full.valid)
        div_strict = diversity_stats(strict.texts, strict.valid)
        print(
            f"    full grammar   : {div_full['n_valid']} valid, "
            f"{div_full['distinct_texts']} distinct outputs, "
            f"{div_full['distinct_names']} names, "
            f"entropy {div_full['name_entropy']:.2f} bits"
        )
        print(
            f"    strict grammar  : {div_strict['n_valid']} valid, "
            f"{div_strict['distinct_texts']} distinct outputs, "
            f"{div_strict['distinct_names']} names, "
            f"entropy {div_strict['name_entropy']:.2f} bits"
        )
        assert div_strict["distinct_texts"] == 1
        assert div_full["distinct_names"] >= 2
        return {
            "tok_s": {
                "unc_b1": unc["tokens_per_sec"],
                "con_b1": con["tokens_per_sec"],
                "con_b8": b8["tokens_per_sec"],
                "unc_b8": b1["tokens_per_sec"],
            },
            "diversity_full": div_full,
            "diversity_strict": div_strict,
        }


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------


def eli5_walkthrough() -> None:
    """Explain constrained decoding to a five-year-old, with real tiles.

    The DFA is a treasure map of checkpoints; at each checkpoint only some
    letter tiles are allowed; we pick one, move to the next checkpoint,
    and at the end check the finished word against the official form.
    """
    _set_seeds()
    print("  Imagine a form that ONLY accepts birthdays like 2024-03-08.")
    dfa = build_date_dfa()
    vocab = DATE_VOCAB
    engine = TokenAwareMaskEngine(dfa, vocab)
    lm = UniformLM(vocab.size)
    print("  The treasure map (DFA) has checkpoints y0..y4 for the year,")
    print("  m0..m2 for the month and d0..d2 for the day. Let's decorate!")
    state = dfa.start
    chosen: list[str] = []
    for step in range(4):  # narrate the first few steps, then summarize
        mask = engine.allowed_mask(state)
        allowed = [t for t, keep in zip(vocab.tokens, mask) if keep]
        print(f"  Checkpoint {state}: allowed tiles are {allowed[:8]} ...")
        res = decode(lm, vocab, engine=engine, mode="greedy", max_tokens=64)
        if step == 0:
            print("  We pick the first allowed tile and move on. (The mask")
            print("  covers every key that the form would reject later.)")
            # demonstrate one forbidden tile explicitly
            print(f"  Try the '-' tile now? Allowed: {engine.allows(state, '-')} - not yet!")
            print(f"  Try the '13' tile now? Allowed: {engine.allows(state, '13')} - yes, a year can start 13..")
        chosen = res.token_strs  # full greedy walk, deterministic
        state = dfa.advance(state, res.token_strs[0]) or state
        # After narrating, redo the full walk once for the final string.
        break
    final = decode(lm, vocab, engine=engine, mode="greedy", max_tokens=64)
    print(f"  Full walk tiles: {final.token_strs}")
    print(f"  Finished word: {final.text!r}")
    ok, _ = validate_date_text(final.text)
    print(f"  The official form (re.fullmatch) says valid: {ok}")
    print("  Covering the bad keys EVERY step is what made this certain.")
    assert ok


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def _bfs_order(dfa: DFA) -> list[str]:
    """Deterministic BFS order from the start (for diagram layout)."""
    adj = dfa._adjacency()
    order = [dfa.start]
    seen = {dfa.start}
    queue = [dfa.start]
    while queue:
        s = queue.pop(0)
        for t in adj[s]:
            if t not in seen:
                seen.add(t)
                order.append(t)
                queue.append(t)
    return order


def _grouped_edges(dfa: DFA) -> list[tuple[str, str, set[str]]]:
    """Group per-character transitions into (src, dst, charset) edges."""
    groups: dict[tuple[str, str], set[str]] = {}
    for (src, ch), dst in dfa.transitions.items():
        groups.setdefault((src, dst), set()).add(ch)
    return [(src, dst, chars) for (src, dst), chars in sorted(groups.items())]


def _edge_label(chars: set[str]) -> str:
    """Human-readable label for a charset edge."""
    if chars == _DIGITS:
        return "0-9"
    if chars == set(string.ascii_letters):
        return "A-Za-z"
    if chars and set(string.digits).issuperset(chars) and len(chars) >= 6:
        return "0-9 except " + "".join(sorted(_DIGITS - chars))
    label = "".join(sorted(chars))
    return label if len(label) <= 8 else label[:8] + "..."


def _draw_dfa(ax, dfa: DFA, title: str, dead_ends: set[str]) -> None:
    """Draw one DFA: nodes on a snake layout, labeled arrows, accept and
    dead-end markers. Pure matplotlib, no graph libraries needed."""
    order = _bfs_order(dfa)
    per_row = 6
    pos: dict[str, tuple[float, float]] = {}
    for idx, st in enumerate(order):
        row, col = divmod(idx, per_row)
        if row % 2:
            col = per_row - 1 - col
        pos[st] = (col * 2.2, -row * 2.0)
    for src, dst, chars in _grouped_edges(dfa):
        x1, y1 = pos[src]
        x2, y2 = pos[dst]
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#444444",
                           shrinkA=16, shrinkB=16),
        )
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx + 0.10, my + 0.22, _edge_label(chars), fontsize=8,
                ha="center", color="#222222")
    for st, (x, y) in pos.items():
        if st in dead_ends:
            ax.scatter([x], [y], s=1500, c="#d9534f", edgecolors="black", zorder=3)
            ax.text(x, y - 0.75, f"{st}\n(dead end)", fontsize=7, ha="center",
                    color="#a94442", fontweight="bold")
            continue
        if st in dfa.accept_states:
            ax.scatter([x], [y], s=1700, c="white", edgecolors="black", zorder=2)
            ax.scatter([x], [y], s=1000, c="#5cb85c", edgecolors="black", zorder=3)
            ax.text(x, y - 0.75, f"{st} (accept)", fontsize=7, ha="center",
                    fontweight="bold")
        else:
            ax.scatter([x], [y], s=1200, c="#f0ad4e", edgecolors="black", zorder=3)
            ax.text(x, y - 0.75, st, fontsize=7, ha="center")
    sx, sy = pos[dfa.start]
    ax.annotate(
        "", xy=(sx, sy), xytext=(sx - 1.4, sy + 0.9),
        arrowprops=dict(arrowstyle="-|>", lw=1.5, color="black"),
    )
    ax.text(sx - 1.5, sy + 1.0, "start", fontsize=8, ha="center")
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 2.0, max(xs) + 1.5)
    ax.set_ylim(min(ys) - 1.6, max(ys) + 1.8)


def plot_dfa_comparison(fixed: DFA, buggy: DFA, path: Path) -> None:
    """Figure 1: fixed vs buggy date DFA (dead-end state highlighted)."""
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.6), constrained_layout=True)
    _draw_dfa(axes[0], fixed, "Fixed date DFA: format YYYY-MM-DD (no dead ends)", set())
    _draw_dfa(
        axes[1], buggy,
        "Buggy date DFA: month tens '1' enters mBUG (dead end, red)",
        set(buggy.dead_end_states()),
    )
    fig.suptitle("MATH-034 fig1: finite-state machines for the date grammar", fontsize=11)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] saved: {path}")


def plot_violation_rates(metrics: dict, path: Path) -> None:
    """Figure 2: violation rates for the four decoding conditions."""
    conds = [
        ("unconstrained\n(greedy)", metrics["unconstrained_greedy"], "#c0504d"),
        ("unconstrained\n(sampled)", metrics["unconstrained_sampled"], "#e08214"),
        ("naive first-char\nmask (sampled)", metrics["naive_sampled"], "#7b68a6"),
        ("token-aware mask\n(sampled)", metrics["constrained_sampled"], "#4daf4a"),
        ("token-aware mask\n(greedy)", metrics["constrained_greedy"], "#4daf4a"),
    ]
    labels = [c[0] for c in conds]
    rates = [c[1] for c in conds]
    colors = [c[2] for c in conds]
    fig, ax = plt.subplots(figsize=(8.6, 4.8), constrained_layout=True)
    ax.bar(range(len(rates)), rates, color=colors, edgecolor="black")
    for i, r in enumerate(rates):
        ax.text(i, r + 0.02, f"{r:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("violation rate (invalid JSON / outputs)")
    ax.set_ylim(0, 1.12)
    ax.set_title(
        "MATH-034 fig2: JSON schema violations by decoding condition "
        f"(n={metrics['n_sampled']} sampled outputs, seed 42)"
    )
    ax.legend(
        handles=[
            Patch(color="#c0504d", label="violations frequent (no real mask)"),
            Patch(color="#7b68a6", label="buggy mask: tile tails unchecked"),
            Patch(color="#4daf4a", label="guaranteed zero violations"),
        ],
        loc="upper right",
        fontsize=8,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] saved: {path}")


def plot_diversity_overhead(overhead: dict, path: Path) -> None:
    """Figure 3: diversity under strictness + throughput batch 1 vs 8."""
    div = overhead["diversity"]
    batch = overhead["batch"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)

    ax = axes[0]
    conds = ["unconstrained\n(valid only)", "constrained\n(full grammar)", "constrained\n(strict grammar)"]
    keys = ["unconstrained", "constrained_full", "constrained_strict"]
    distinct_texts = [div[k]["distinct_texts"] for k in keys]
    distinct_names = [div[k]["distinct_names"] for k in keys]
    x = np.arange(len(conds))
    w = 0.36
    b1 = ax.bar(x - w / 2, distinct_texts, w, color="#4c72b0", edgecolor="black",
                label="distinct valid outputs")
    b2 = ax.bar(x + w / 2, distinct_names, w, color="#dd8452", edgecolor="black",
                label="distinct name values")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.3, f"{int(h)}",
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(conds, fontsize=8.5)
    ax.set_ylabel("count (of 40 outputs)")
    ax.set_title("Output diversity vs constraint strictness")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(0, max(distinct_texts + [1]) * 1.35)

    ax = axes[1]
    conds_b = [
        ("unconstrained\nbatch 1", batch["unconstrained_b1"], "#c0504d"),
        ("constrained\nbatch 1", overhead["con_tokens_per_sec"], "#4daf4a"),
        ("unconstrained\nbatch 8", batch["unconstrained_b8"], "#c0504d"),
        ("constrained\nbatch 8", batch["constrained_b8"], "#4daf4a"),
    ]
    labels_b = [c[0] for c in conds_b]
    vals = [c[1] for c in conds_b]
    cols = [c[2] for c in conds_b]
    ax.bar(range(len(vals)), vals, color=cols, edgecolor="black")
    for i, v in enumerate(vals):
        ax.text(i, v * 1.02, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels_b)))
    ax.set_xticklabels(labels_b, fontsize=8.5)
    ax.set_ylabel("tokens per second (pure-Python toy, machine-dependent)")
    ax.set_title("Throughput: constraints and batch size")
    ax.set_ylim(0, max(vals) * 1.30)
    ax.legend(
        handles=[
            Patch(color="#c0504d", label="unconstrained"),
            Patch(color="#4daf4a", label="constrained"),
        ],
        fontsize=8,
        loc="upper right",
    )
    fig.suptitle("MATH-034 fig3: the price of constraints (diversity and speed)", fontsize=11)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] saved: {path}")


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercise solutions,
    and save all figures."""
    _set_seeds()
    section("MATH-034: Constrained Decoding and Structured Generation")
    print("  Toy stack: DFA + regex->DFA compiler + tile vocabulary + bigram LM.")
    print("  Everything deterministic under seed 42; timings are machine-dependent.")

    section("1. Compiling constraints: mini regex -> DFA (cross-checked)")
    date_pattern = r"\d{4}-\d{2}-\d{2}"
    regex_date = compile_regex_to_dfa(date_pattern, name="date_regex")
    agree = crosscheck_regex_dfa(date_pattern, regex_date, n=400)
    print(f"  regex-DFA vs re.fullmatch agreement on 400 random strings: {agree:.3f}")
    assert agree == 1.0, "mini regex compiler disagrees with re"
    letters_pattern = r"[A-Za-z]+"
    regex_letters = compile_regex_to_dfa(letters_pattern, name="letters_regex")
    agree2 = crosscheck_regex_dfa(letters_pattern, regex_letters, n=400)
    print(f"  letters pattern agreement: {agree2:.3f}")
    assert agree2 == 1.0
    hand_date = build_date_dfa()
    rng = np.random.default_rng(SEED)
    pool = sorted(set("0123456789-abzA") | {"{"})
    same = 0
    for _ in range(300):
        length = int(rng.integers(0, 11))
        s = "".join(str(c) for c in rng.choice(pool, size=length))
        same += int(hand_date.accepts(s) == regex_date.accepts(s))
    print(f"  hand-built date DFA vs regex-compiled DFA agreement: {same / 300:.3f}")
    assert same == 300, "hand-built and regex-compiled date DFAs differ"

    section("2. Happy path: constrained decoding with ZERO violations")
    happy = ConstrainedGenerationScenario(
        "constrained generation (JSON persons and dates)"
    ).run()

    section("3. Baselines: prompt-only and naive masking fail")
    baseline = BaselineComparisonScenario(
        "unconstrained vs naive vs token-aware masking"
    ).run()

    section("4. Edge cases: dead ends, boundary tiles, calendar semantics")
    dead_end = DeadEndScenario("dead-end states and semantics").run()
    boundary = BoundaryTokenScenario("boundary-spanning tiles").run()

    section("5. The price of constraints: overhead and diversity")
    overhead = OverheadDiversityScenario("overhead and diversity").run()

    section("6. Figures")
    plot_dfa_comparison(build_date_dfa(), build_date_dfa(buggy_month=True),
                        FIG_DIR / "MATH034_fig1_dfa_state_diagram.png")
    plot_violation_rates(baseline, FIG_DIR / "MATH034_fig2_violation_rates.png")
    plot_diversity_overhead(overhead, FIG_DIR / "MATH034_fig3_diversity_overhead.png")

    section("7. ELI5 walkthrough")
    eli5_walkthrough()

    section("8. Exercise solutions")
    ex1 = Exercise1Solution().run()
    ex2 = Exercise2Solution().run()
    ex3 = Exercise3Solution().run()

    section("Summary")
    print("  GUARANTEE: constrained violation rates exactly 0.000 (JSON greedy,")
    print(f"  JSON sampled, dates sampled) - every output re-validated externally.")
    print(f"  Unconstrained sampled violation rate: {baseline['unconstrained_sampled']:.3f};")
    print(f"  naive first-char mask violation rate: {baseline['naive_sampled']:.3f}.")
    print(f"  Over-strict grammar diversity: {overhead['diversity']['constrained_strict']['distinct_texts']}"
          " distinct output(s) vs "
          f"{overhead['diversity']['constrained_full']['distinct_texts']} with the full grammar.")
    print(f"  Grammar-vs-calendar gap demonstrated: {dead_end['calendar_gap']}.")
    print("  Figures saved under figures/ - see docstring section 7.")


if __name__ == "__main__":
    main()
