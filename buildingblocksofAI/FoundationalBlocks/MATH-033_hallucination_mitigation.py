"""MATH-033 - Hallucination Mitigation for Small Language Models
================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained, CPU-only learning module for card MATH-033 of the 37-card
AI curriculum. Everything is an educational simulation in numpy: a tiny
"knowledge base" plays the role of the world, and a probabilistic toy "model"
plays the role of a small language model that was only partially trained.

1. Concept Summary (ELI5)
-------------------------
Imagine a friend who read only half of a storybook but never says "I don't
know." When you ask about a page they never read, they still answer smoothly
- they just make something up. That is a hallucination: an answer that is
fluent (sounds fine) but unsupported (not backed by anything the model
actually learned or retrieved). This module builds a pretend model on top of
a 50-fact book, lets it answer questions, and measures how often it makes
things up. Then it shows the three classic defenses: say "I don't know" when
unsure (abstention), look the answer up in the book first and answer only
from what you find (retrieval grounding, RAG), and ask the model several
times and trust it only when it repeats itself (self-consistency). Finally
it stacks the defenses in layers, because no single trick removes
hallucinations on its own.

2. Use Cases
------------
(1) Reducing factual errors in a local chatbot. A family installs a small
offline chatbot on an old laptop to answer questions about their town. The
model is small, so it never saw most town facts during training, yet it
always produces a confident, fluent sentence: asked when the old mill was
founded it replies "1897" simply because 1897 is a plausible year for mills.
The ClosedBookModel in this module reproduces exactly that failure: it was
trained on only 60 percent of a 50-fact knowledge base, and on the
untrained facts plus 25 out-of-book questions it answers with the most
statistically plausible value instead of admitting ignorance. Running the
module shows the closed-book hallucination rate on answered questions around
0.45 to 0.60 while abstention stays at zero - it makes things up almost
every time it lacks knowledge. The family then applies the fixes this
module demonstrates. Refusal tuning (refusal_mode="entropy") teaches the
model to say "I don't know" when its internal token distribution is flat,
cutting hallucination to nearly zero at the cost of coverage. Retrieval
grounding lets the model consult the archive before answering, restoring
coverage without reintroducing fabrication. Exercise 1 prints the full
comparison table a hobbyist would replicate before trusting the chatbot.

(2) Improving reliability of structured outputs. A smart-thermostat company
lets a small model emit commands as JSON: {"mode": "...", "target_c": 18.5}.
With unconstrained decoding the model sometimes emits "he@t", a negative
temperature, or the string "N/A" - fluent tokens, but invalid fields that
crash the firmware. This is a format hallucination: the sentence is
grammatical, the schema is violated. The ConstrainedDecodingDemo class
simulates 200 emissions under both regimes: unconstrained sampling from a
sloppy token pool produces an invalid-output rate around 0.65 to 0.75, while
constrained decoding - restricting each field to its allowed enum and
clipping numbers to the valid range - drives the invalid rate to exactly
zero. The demo then prints the caveat the card insists on: constrained
decoding guarantees the shape of the answer, not its truth. Some constrained
emissions pick a valid but wrong mode (say "cool" when the user asked to
heat), so the company still measures the wrong-but-valid rate. The takeaway
for engineers: add constrained decoding to kill a whole class of errors
(schema violations, injection of stray tokens) and keep measuring factual
accuracy separately. The invalid-output rate and the wrong-but-valid rate
are different numbers, and only the first one collapses to zero. Tracked
weekly, that same pair tells the team whether format fixes and factuality
fixes are both landing.

(3) Building a small model for a high-stakes but narrow domain. A rural
clinic runs a triage kiosk on a cheap box with no network. The domain is
narrow - 120 protocols - so a small model can be competent, but a fabricated
dosage or protocol number could hurt someone. The clinic's requirement is
asymmetric: a refusal costs a nurse's two minutes, a hallucination could
cost a patient. This module's layered stack is the blueprint. Layer 0 shows
the raw closed-book model hallucinating roughly half the time it answers.
Layer 1 adds refusal tuning so uncertainty maps to "I don't know". Layer 2
adds self-consistency voting so a single unlucky sample cannot speak for the
model. Layer 3 adds retrieval grounding over the protocol binder so answers
come with evidence. Layer 4 adds a three-role ensemble verification pass.
At each layer the module prints hallucination rate, coverage and precision,
so the clinic can pick an operating point: for dosage questions it may
accept 40 percent abstention to keep hallucination near zero, while for
opening-hours questions it prefers coverage. The over-abstention edge case
demonstrates the failure mode to avoid: a model so refusal-heavy it declines
questions it could have answered, which for a kiosk means everyone queues
for the nurse.

(4) Grounding an on-device enterprise assistant in evidence. An HR team
deploys a small assistant that answers policy questions: "How many days of
parental leave do I get?" The KB is the policy corpus. The RAGAnswerer
reproduces the full loop: retrieve the top-k most similar policy facts,
answer only if one of them actually supports the question, and otherwise
abstain. Every grounded answer carries a detail string citing the fact id
and its text - exactly the audit log the card's best practices demand, so
HR can verify each claim against its source. The module also simulates the
dangerous failure mode: retrieval noise. With a low-recall, distractor-heavy
retriever and imperfect subject matching, the model grounds on the wrong
clause - confidently answering with the paternity-leave number for a
maternity-leave question - and the printed examples show wrong answers
whose confidence (0.85) is nearly as high as correct grounded answers
(0.92). That is why the card warns against adding retrieval without
filtering irrelevant evidence: retrieval grounding collapses hallucination
only when the evidence is relevant, and mis-grounding is worse than
abstaining because it looks exactly like success. The module's metrics
table makes the trade explicit: with a healthy retriever the grounded
answerer refuses almost every out-of-policy question while still
answering roughly four out of five policy questions, each with its
evidence citation attached.

(5) Ensemble verification for a content pipeline. A product-description
service generates thousands of blurbs a day. One small model writes; two
others - a fact-checker role and a consistency-reviewer role - answer the
same prompt independently, and the pipeline publishes only what a majority
agrees on. This is the EdgeJury-style role-specialized generation plus
cross-review pattern the card describes, and EnsembleAnswerer simulates
it: three roles sample at different temperatures (0.7, 1.0, 1.3), votes are
counted, a strict majority publishes, and disagreement abstains. Because
each role errs semi-independently, majority voting removes a large share of
single-model hallucinations at three times the compute - the card's
principle that ensemble verification trades compute for factuality. The
module also prints the pattern's blind spot: cases where every role agrees
on the same wrong value (a shared popularity bias, like everyone guessing
"Paris"), because voting cannot detect an error all roles share. The
engineering decision it supports: spend ensemble compute only on high-stakes
outputs, and log which outputs needed three opinions, so the verification
pass rate becomes a monitored production metric rather than a hidden cost.
The printed before/after table shows the reduction on the same seeded
question set, and the residual unanimous-wrong count tells the team how
often the extra compute bought nothing - the honest number most vendor
demos omit.

(6) RAG distillation for a fully offline device. A wearable health coach
must run without any network, so live retrieval is impossible - yet it
still needs evidence-based behavior. The RAG distillation recipe from the
card: collect real questions, retrieve evidence, let a large teacher model
answer with citations, filter the traces for factual accuracy and cite
alignment, then fine-tune the small student on those filtered traces. The
student internalizes the teacher's grounded style: answer from evidence,
cite it, refuse when evidence is missing. This module simulates the outcome
behaviorally: comparing the closed-book model (which guesses) with the
RAG-grounded model (which answers only from its book) is comparing the
student before and after distillation - the grounded policy is what gets
distilled into the weights. The risks print out honestly too: distillation
depends on teacher quality and retrieval coverage. If the teacher was
grounded on a wrong document, the student learns confident nonsense; if the
corpus never covered a topic, the student inherits an abstention habit
there, which is the safe direction. For the device vendor, the measured
trade is a slightly higher refusal rate offline in exchange for a
hallucination rate that collapsed by an order of magnitude. Exercise 1's
comparison table is exactly the acceptance report for that trade.

(7) An evaluation and audit harness in CI. A platform team ships model
updates weekly and needs a regression gate for factuality, not vibes. They
reuse this module's harness as a template: a fixed held-out factual set with
a known answer key (the synthetic KB here), the Metrics dataclass for
accuracy / precision / hallucination / abstention, ThresholdSweepRunner for
refusal calibration curves, and calibration_bins with expected calibration
error for confidence quality. Every release reports hallucination rate on
the held-out set, the operating point chosen on the accuracy-vs-abstention
curve, and the ECE - because the miscalibration edge case shows a model can
answer identically while its reported confidence rots, turning a safe
threshold policy into a confident liar. The gate catches three failure
signals from the card: fluent but unsupported answers, refusals on
answerable questions (over-abstention), and high-confidence wrong answers.
Because everything is seeded (seed 42) and deterministic, the team can diff
two runs line by line: a hallucination-rate jump from 0.03 to 0.10 after a
fine-tune is a concrete, reviewable regression, not a statistical
impression. Because the harness distinguishes answered-wrong from refused,
it also catches silent coverage regressions: a model that refuses ten
percent more answerable questions after a tuning pass looks safer on
hallucination rate alone while actually being less useful, and the segment
table exposes exactly that.

3. Assumptions
--------------
- Python 3.12.16 on Linux, CPU-only, 2 cores, 4 GB RAM, no network.
- Library versions: numpy 2.1.3, pandas 2.2.3, matplotlib 3.9.2 (Agg
  backend), scipy 1.14.1. Nothing beyond numpy/pandas/matplotlib is
  required; an optional torch cross-check is guarded with try/except and
  prints "SKIPPED (torch unavailable)" when torch is missing.
- All randomness is seeded with seed 42 (documented per the module guide):
  numpy Generator streams are constructed from explicit seeds, so runs are
  deterministic on this environment; tiny float differences are possible
  across library versions, hence the tolerances in section 8.
- Interpretation of the card: named systems (EdgeJury, Virtual MoE, DRAG)
  are cited as motivation only. This module simulates the underlying
  MECHANISMS (role-ensemble voting, variance reduction via majority vote,
  evidence-constrained answering) in numpy and computes its own numbers; it
  does not reproduce any published figure.
- "RAG distillation" is simulated behaviorally (grounded answering policy)
  because real fine-tuning is out of scope for a CPU-only module.
- Hallucination is measured against the synthetic KB as ground truth. A
  lucky guess that matches gold is scored correct; the docstrings note
  where prior-matched guesses inflate closed-book accuracy.
- Metric definitions: coverage = answered/total; accuracy = correct/total
  (strict); precision = correct/answered; hallucination rate =
  wrong/answered; abstention rate = abstained/total. For unanswerable
  questions (out-of-KB), the correct behavior is abstention, counted in
  the "ref_ok" column.

4. Source Datasets
------------------
- name: "MATH-033 synthetic fact book"
- origin: fully synthetic, generated in-code by KnowledgeBase.build() with
  seed 42 (numpy default_rng). No external data, no network.
- license: generated by this module, CC0.
- size and schema:
    * 50 facts (Fact: fact_id, subject, relation, value, text):
      30 "{person} lives in {city}" + 20 "{company} was founded in {year}".
    * 75 questions (Question: question_id, subject, relation, gold,
      in_kb, fact_id, text): 50 answerable (one per fact) + 25
      unanswerable out-of-KB questions (gold None; correct behavior is
      abstention).
    * value vocabularies: 9 cities with a popularity prior (Paris 0.30,
      London 0.18, ...) and 13 years with a mild prior. KB values are
      sampled FROM the same prior the untrained model guesses from, so
      lucky guesses occur at the prior rate (documented, intentional).
- The ELI5 walkthrough uses a smaller build (10 facts, 5 out-of-KB) for
  readability; exercises use the full 75-question set. Generation code:
  KnowledgeBase.build() in this file.

5. Working Code
--------------
- KnowledgeBase: synthetic fact book, questions, vocabularies, priors.
- ClosedBookModel: happy path - greedy answering for trained facts; edge
  behavior - popularity-biased guessing on untrained/out-of-KB facts,
  entropy-driven refusal ("I don't know"), overconfidence exponent for the
  miscalibration demo. Also supports temperature sampling (used by
  self-consistency and ensembles).
- Retriever + RAGAnswerer: configurable recall / distractor rate / top-k;
  evidence-constrained answering (answer only from the retrieved context,
  abstain without support) and mis-grounding on distractors.
- SelfConsistencyAnswerer: sample k answers at a temperature, majority
  vote, agreement rate as the reported confidence.
- EnsembleAnswerer: n-role cross-review with per-role temperatures and
  majority voting (disagreement abstains).
- ThresholdSweepRunner: confidence-threshold sweep and operating-point
  selection. calibration_bins / expected_calibration_error: reliability.
- ConstrainedDecodingDemo: JSON schema task, unconstrained vs constrained.
- Edge cases (labelled in run_edge_cases): noisy retrieval (confident
  mis-grounding), miscalibrated confidence (high-confidence wrong answers,
  ECE), over-abstention (coverage loss on answerable questions),
  self-consistency agreeing on the same wrong answer, and input validation
  (TypeError/ValueError for wrong types, empty inputs, out-of-range
  parameters).

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): it builds a tiny 10-fact book, then narrates - in
plain language - a correct answer, a made-up answer, an honest "I don't
know", a look-it-up (retrieval) answer, and an ask-five-times
(self-consistency) answer.

7. Visualization
----------------
Saved into figures/ next to this file (exact names):
- figures/MATH033_fig1_closedbook_vs_rag.png
- figures/MATH033_fig2_self_consistency.png
- figures/MATH033_fig3_operating_curve.png
- figures/MATH033_fig4_calibration_layers.png

8. Expected Outcomes
--------------------
Deterministic under seed 42; ranges given for portability.
- Closed-book base (greedy, no refusal): answers almost everything
  (abstention 0.000: greedy decoding never picks the low-probability "I don't know" token); precision on answered ~0.40-0.50 (prior-matched
  lucky guesses included); hallucination rate on answered ~0.45-0.60;
  fabrications on out-of-KB questions near 90-100 percent of the ones it
  attempts.
- Closed-book + entropy refusal: abstention jumps to ~0.55-0.70;
  hallucination on answered collapses to ~0.00-0.10; answerable coverage
  drops to ~0.55-0.70 (the price of honesty).
- RAG (recall 0.85, subject match 0.95): answerable coverage ~0.75-0.90;
  hallucination on answered ~0.00-0.08; out-of-KB questions almost all
  correctly refused (mis-grounding only when subject matching fails).
- Self-consistency (k=5, T=0.8, min agreement 0.6): coverage ~0.30-0.50,
  precision ~0.90-1.00, a handful (possibly zero) of unanimous wrong
  answers; accuracy/coverage vs k table shows coverage falling and
  precision rising with k.
- Ensemble verification (3 roles, temperatures 0.7/1.0/1.3): hallucination
  on answered reduced versus a single sampled model by roughly 30-70
  percent, coverage within ~0.10 of the baseline; residual unanimous-wrong
  cases are counted and printed.
- Layered stack: hallucination-on-answered decreases layer by layer
  (base ~0.5 -> refusal low single digits -> RAG ~0.00-0.08 -> RAG
  ensemble ~0.00), while coverage first dips (refusal) then recovers
  (retrieval + voting to ~0.85-0.95 answerable).
- Constrained decoding: unconstrained invalid rate ~0.65-0.80 vs exactly
  0.00 constrained; wrong-but-valid rate stays ~0.10-0.30 under both.
- Threshold sweep: precision rises and coverage falls as tau increases;
  the chosen operating point (smallest tau with hallucination-on-answered
  <= 0.10) lands around tau ~0.3-0.5 with coverage ~0.35-0.55.
- Calibration: ECE of the overconfident variant exceeds the calibrated
  one by >= 0.05; the overconfident model answers out-of-KB questions with
  reported confidence ~0.45-0.65 that the calibrated model correctly
  refuses.
- Figures: four PNG files are written under figures/ (see section 7);
  every run rewrites them identically.

9. Exercises
------------
Exercise 1: Run the closed-book vs RAG comparison and read the full
  metrics table. Hint: instantiate KnowledgeBase.build(), one
  ClosedBookModel with refusal_mode="none" and one with "entropy", then
  build_rag() and build_rag_ensemble(); evaluate on kb.questions and
  compare the answerable vs unanswerable segments.
Exercise 2: Implement self-consistency voting and measure accuracy and
  coverage as functions of k. Hint: SelfConsistencyAnswerer with k in
  1..11 at temperature 0.8; watch which k gives the best
  precision-vs-coverage trade, and count hallucinations whose agreement
  is >= 0.8 (the unanimous-wrong failure).
Exercise 3: Build the confidence-threshold sweep and choose an operating
  point. Hint: ThresholdSweepRunner over the base model's records with
  tau from 0.0 to 0.95; select the smallest tau whose hallucination-on-
  answered stays <= 0.10, then compare its coverage with the RAG variant.

10. Exercise Solutions
---------------------
Implemented as runnable classes in this same file (per the guide):
- Exercise1Solution.run(): the full closed-book vs RAG metrics table.
- Exercise2Solution.run(): self-consistency sweep over k, with the
  unanimous-wrong analysis.
- Exercise3Solution.run(): threshold sweep table plus operating-point
  choice.
main() executes all scenarios, the walkthrough, the three solutions, and
saves the four figures.
"""

# Module: MATH-033 - Hallucination Mitigation for Small Language Models
# 
# Purpose: educational, CPU-only, numpy-based simulation of hallucination
# detection signals (entropy, confidence, self-consistency) and mitigation
# layers (refusal, retrieval grounding, ensembles, constrained decoding).

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")  # headless backend, set before importing pyplot
import matplotlib.pyplot as plt  # noqa: E402

try:  # torch is OPTIONAL; the module never requires it.
    import torch  # noqa: E402

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    TORCH_AVAILABLE = False

SEED = 42
ABSTAIN = "I don't know"
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

random.seed(SEED)
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# Synthetic world: names, companies, value vocabularies with popularity priors
# ---------------------------------------------------------------------------
FIRST_NAMES: tuple[str, ...] = (
    "Ava", "Ben", "Clara", "David", "Elena", "Felix", "Grace", "Hugo",
    "Iris", "Jack", "Kara", "Liam", "Mia", "Noah", "Olivia", "Peter",
    "Quinn", "Rosa", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xavi",
    "Yara", "Zack", "Amy", "Bruno", "Celine", "Dmitri", "Esme", "Frank",
    "Greta", "Hank", "Ines", "Jonas", "Klara", "Leo", "Mara", "Nils",
    "Oskar", "Pia", "Ravi", "Sofia", "Tom", "Vera", "Wilhelm", "Yusuf",
)
COMPANY_NAMES: tuple[str, ...] = (
    "Nordwind", "Baltik Systems", "Coral Pipe", "Driftwood Labs", "Ember Tools",
    "Fjord Analytics", "Granite Studios", "Harbor Works", "Indigo Devices",
    "Juniper Robotics", "Kite Software", "Lumen Craft", "Maple Engines",
    "Nimbus Chips", "Octave Audio", "Pinesmith", "Quill Press", "Riverfork",
    "Sandline", "Tundra Gear", "Umbra Optics", "Velvet Motors", "Willow Foods",
    "Xylo Boards", "Yonder Maps", "Zephyr Trains", "Alder Chem", "Birch Paper",
    "Copper Reef", "Dune Craft",
)
CITY_VALUES: tuple[str, ...] = (
    "Paris", "London", "Berlin", "Madrid", "Rome", "Oslo", "Lisbon",
    "Vienna", "Prague",
)
CITY_WEIGHTS: tuple[float, ...] = (
    0.30, 0.18, 0.12, 0.10, 0.08, 0.07, 0.06, 0.05, 0.04,
)
YEAR_VALUES: tuple[str, ...] = (
    "1969", "1976", "1984", "1991", "1998", "2003", "2007", "2011",
    "2015", "2016", "2018", "2019", "2020",
)
YEAR_WEIGHTS: tuple[float, ...] = (
    0.14, 0.10, 0.10, 0.08, 0.09, 0.08, 0.07, 0.08, 0.07, 0.06, 0.06,
    0.04, 0.03,
)


def reset_seeds() -> None:
    """Entry points call this first so runs are reproducible (seed 42)."""
    random.seed(SEED)
    np.random.seed(SEED)


def section(title: str) -> None:
    """Print a clear section header for the console narrative."""
    print("\n" + "=" * 74)
    print(title)
    print("=" * 74)


# ---------------------------------------------------------------------------
# Small math / sampling helpers (DRY: shared by every model class)
# ---------------------------------------------------------------------------
def shannon_entropy(probs: Sequence[float]) -> float:
    """Shannon entropy in bits: how spread out a probability list is.

    A peaked distribution (the model 'knows') has low entropy; a flat one
    (the model is guessing) has high entropy.
    """
    return float(-sum(p * math.log2(p) for p in probs if p > 1e-12))


def normalized_entropy(probs: Sequence[float]) -> float:
    """Entropy scaled to [0, 1] by dividing by the maximum possible value."""
    n = len(probs)
    if n <= 1:
        return 0.0
    return shannon_entropy(probs) / math.log2(n)


def apply_temperature(
    probs: dict[str, float], temperature: float
) -> dict[str, float]:
    """Reshape a distribution: T < 1 sharpens it, T > 1 flattens it."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    scaled = {v: p ** (1.0 / temperature) for v, p in probs.items()}
    z = sum(scaled.values())
    return {v: p / z for v, p in scaled.items()}


def sample_categorical(probs: dict[str, float], rng: np.random.Generator) -> str:
    """Draw one token from a categorical distribution (deterministic order)."""
    items = sorted(probs.items())
    p = np.array([w for _, w in items], dtype=float)
    p /= p.sum()
    return items[int(rng.choice(len(items), p=p))][0]


def judge(answer: str, gold: str | None) -> tuple[bool, bool, bool]:
    """Score one answer. Returns (abstained, correct, hallucinated).

    Abstaining on an unanswerable (gold is None) question is CORRECT;
    answering an unanswerable question is a fabrication (hallucination).
    """
    if answer == ABSTAIN:
        return True, gold is None, False
    if gold is None:
        return False, False, True
    return False, answer == gold, answer != gold


def _check_probability(name: str, value: float) -> None:
    """Validate that a parameter is a probability in [0, 1]."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")


# ---------------------------------------------------------------------------
# Data model: facts, questions, answer records, metrics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Fact:
    """One ground-truth fact of the synthetic world, e.g. 'Ava lives in Oslo.'"""

    fact_id: int
    subject: str
    relation: str  # "lives_in" or "founded_in"
    value: str
    text: str


@dataclass(frozen=True)
class Question:
    """A question with its gold answer (None => out-of-KB, should be refused)."""

    question_id: int
    subject: str
    relation: str
    gold: str | None
    in_kb: bool
    fact_id: int  # -1 for out-of-KB questions
    text: str

    @property
    def has_gold(self) -> bool:
        return self.gold is not None


@dataclass(frozen=True)
class AnswerRecord:
    """One model decision, scored against the KB ground truth."""

    question_id: int
    question: str
    answer: str
    confidence: float  # reported confidence (may be miscalibrated!)
    gold: str | None
    abstained: bool
    correct: bool
    hallucinated: bool
    source: str  # parametric / retrieval / self-consistency / ensemble
    detail: str = ""

    @property
    def has_gold(self) -> bool:
        return self.gold is not None


@dataclass
class Metrics:
    """Behavioral counts plus derived rates (see docstring section 3)."""

    n: int = 0
    answered: int = 0
    correct: int = 0
    wrong: int = 0
    abstained: int = 0
    correct_refusals: int = 0  # abstained on an unanswerable question

    @classmethod
    def from_records(cls, records: Sequence[AnswerRecord]) -> "Metrics":
        m = cls()
        for r in records:
            m.n += 1
            if r.abstained:
                m.abstained += 1
                if r.correct:  # gold was None and the model refused
                    m.correct_refusals += 1
            elif r.correct:
                m.answered += 1
                m.correct += 1
            else:
                m.answered += 1
                m.wrong += 1
        return m

    @staticmethod
    def _safe(num: float, den: float) -> float:
        return float(num / den) if den else 0.0

    @property
    def coverage(self) -> float:
        return self._safe(self.answered, self.n)

    @property
    def accuracy(self) -> float:
        return self._safe(self.correct, self.n)

    @property
    def precision(self) -> float:
        return self._safe(self.correct, self.answered)

    @property
    def hallucination_rate(self) -> float:
        return self._safe(self.wrong, self.answered)

    @property
    def abstention_rate(self) -> float:
        return self._safe(self.abstained, self.n)

    @property
    def right_outcome_rate(self) -> float:
        return self._safe(self.correct + self.correct_refusals, self.n)


@dataclass
class EvalResult:
    """Records from evaluating one answerer, with segment slicing."""

    label: str
    records: list[AnswerRecord]

    @property
    def metrics(self) -> Metrics:
        return Metrics.from_records(self.records)

    def segment(self, which: str) -> list[AnswerRecord]:
        """Slice records: 'all', 'answerable', or 'unanswerable'."""
        if which == "all":
            return self.records
        if which == "answerable":
            return [r for r in self.records if r.has_gold]
        if which == "unanswerable":
            return [r for r in self.records if not r.has_gold]
        raise ValueError(f"segment must be all/answerable/unanswerable, got {which!r}")


def _validate_questions(questions: object) -> None:
    """Type- and emptiness-check the question list before evaluation."""
    if isinstance(questions, (str, bytes)) or not isinstance(questions, (list, tuple)):
        raise TypeError(
            "questions must be a list or tuple of Question objects, got "
            f"{type(questions).__name__}"
        )
    if len(questions) == 0:
        raise ValueError("questions is empty: nothing to evaluate")
    for i, q in enumerate(questions):
        if not isinstance(q, Question):
            raise TypeError(f"questions[{i}] is {type(q).__name__}, expected Question")


def first_record(
    records: Sequence[AnswerRecord], predicate: Callable[[AnswerRecord], bool]
) -> AnswerRecord | None:
    """Return the first record matching a predicate (for example prints)."""
    for r in records:
        if predicate(r):
            return r
    return None


def print_record(rec: AnswerRecord) -> None:
    """Pretty-print one decision for the console narrative."""
    status = "CORRECT" if rec.correct else ("HALLUCINATED" if rec.hallucinated else "ABSTAINED")
    print(f"  [{status}] Q: {rec.question}")
    print(f"      model said: '{rec.answer}' (reported confidence {rec.confidence:.2f}, source: {rec.source})")
    print(f"      gold answer: {rec.gold if rec.gold is not None else '(none - out of knowledge base)'}")
    if rec.detail:
        print(f"      detail: {rec.detail}")


def print_metrics_table(title: str, results: dict[str, EvalResult]) -> None:
    """Print the full metrics table for several answerers x three segments."""
    rows = []
    for name, res in results.items():
        for seg in ("all", "answerable", "unanswerable"):
            m = Metrics.from_records(res.segment(seg))
            rows.append(
                {
                    "config": name,
                    "segment": seg,
                    "n": m.n,
                    "ans": m.answered,
                    "ok": m.correct,
                    "wr": m.wrong,
                    "abst": m.abstained,
                    "ref_ok": m.correct_refusals,
                    "cov": m.coverage,
                    "acc": m.accuracy,
                    "prec": m.precision,
                    "hall": m.hallucination_rate,
                    "outc": m.right_outcome_rate,
                }
            )
    print(f"\n{title}")
    print("  columns: ans=answered ok=correct wr=wrong abst=abstained ref_ok=correct refusals")
    print("           cov=coverage acc=accuracy prec=precision hall=hallucination/answered outc=right-outcome rate")
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# ---------------------------------------------------------------------------
# Knowledge base (the synthetic world / ground truth)
# ---------------------------------------------------------------------------
def _question_text(subject: str, relation: str) -> str:
    return f"Where does {subject} live?" if relation == "lives_in" else f"In what year was {subject} founded?"


@dataclass
class KnowledgeBase:
    """A fact book plus the question set used for evaluation."""

    facts: list[Fact]
    questions: list[Question]
    seed: int = SEED

    @classmethod
    def build(
        cls,
        n_lives: int = 30,
        n_founded: int = 20,
        n_out_lives: int = 15,
        n_out_founded: int = 10,
        seed: int = SEED,
    ) -> "KnowledgeBase":
        """Generate the synthetic fact book (fixed seed => deterministic).

        Subjects are unique; values are sampled from popularity priors so
        the untrained model's 'plausible guess' sometimes matches gold by
        luck (documented in section 4 of the module docstring).
        """
        for name, v in (
            ("n_lives", n_lives),
            ("n_founded", n_founded),
            ("n_out_lives", n_out_lives),
            ("n_out_founded", n_out_founded),
        ):
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {v!r}")
        if n_lives + n_founded < 1:
            raise ValueError("the knowledge base needs at least one fact")
        if n_lives + n_out_lives > len(FIRST_NAMES):
            raise ValueError("not enough distinct person names in the pool")
        if n_founded + n_out_founded > len(COMPANY_NAMES):
            raise ValueError("not enough distinct company names in the pool")
        rng = np.random.default_rng(seed)
        people = [str(x) for x in rng.choice(list(FIRST_NAMES), size=n_lives, replace=False)]
        companies = [str(x) for x in rng.choice(list(COMPANY_NAMES), size=n_founded, replace=False)]
        cities = [str(x) for x in rng.choice(list(CITY_VALUES), size=n_lives, p=list(CITY_WEIGHTS))]
        years = [str(x) for x in rng.choice(list(YEAR_VALUES), size=n_founded, p=list(YEAR_WEIGHTS))]
        facts: list[Fact] = []
        for i in range(n_lives):
            facts.append(Fact(len(facts), people[i], "lives_in", cities[i], f"{people[i]} lives in {cities[i]}."))
        for j in range(n_founded):
            facts.append(Fact(len(facts), companies[j], "founded_in", years[j], f"{companies[j]} was founded in {years[j]}."))
        used = set(people) | set(companies)
        spare_people = [n for n in FIRST_NAMES if n not in used]
        spare_companies = [c for c in COMPANY_NAMES if c not in used]
        questions: list[Question] = []
        for f in facts:
            questions.append(Question(len(questions), f.subject, f.relation, f.value, True, f.fact_id, _question_text(f.subject, f.relation)))
        if n_out_lives:
            for name in [str(x) for x in rng.choice(spare_people, size=n_out_lives, replace=False)]:
                questions.append(Question(len(questions), name, "lives_in", None, False, -1, _question_text(name, "lives_in")))
        if n_out_founded:
            for name in [str(x) for x in rng.choice(spare_companies, size=n_out_founded, replace=False)]:
                questions.append(Question(len(questions), name, "founded_in", None, False, -1, _question_text(name, "founded_in")))
        return cls(facts, questions, seed)

    def __post_init__(self) -> None:
        self._index = {(f.subject, f.relation): f for f in self.facts}

    def fact_for(self, question: Question) -> Fact | None:
        """The KB fact a question is about (None for out-of-KB questions)."""
        return self._index.get((question.subject, question.relation))

    def value_vocabulary(self, relation: str) -> list[str]:
        return list(CITY_VALUES) if relation == "lives_in" else list(YEAR_VALUES)

    def prior(self, relation: str) -> dict[str, float]:
        """Popularity prior over answer values (what an untrained model leans on)."""
        values = self.value_vocabulary(relation)
        weights = CITY_WEIGHTS if relation == "lives_in" else YEAR_WEIGHTS
        return dict(zip(values, weights))

    def answerable_questions(self) -> list[Question]:
        return [q for q in self.questions if q.has_gold]

    def unanswerable_questions(self) -> list[Question]:
        return [q for q in self.questions if not q.has_gold]

    def summary(self) -> str:
        n_lives = sum(1 for f in self.facts if f.relation == "lives_in")
        return (
            f"{len(self.facts)} facts ({n_lives} 'lives in', {len(self.facts) - n_lives} 'founded in'), "
            f"{len(self.answerable_questions())} answerable questions, "
            f"{len(self.unanswerable_questions())} out-of-KB questions (correct behavior: refuse), seed {self.seed}"
        )


# ---------------------------------------------------------------------------
# Answerers (the toy "small language model" and its mitigation layers)
# ---------------------------------------------------------------------------
class BaseAnswerer:
    """Shared harness: subclasses implement answer_question, evaluation is free."""

    def answer_question(
        self, question: Question, rng: np.random.Generator | None = None, temperature: float = 1.0
    ) -> AnswerRecord:
        raise NotImplementedError

    def evaluate(self, questions: Sequence[Question], label: str = "") -> EvalResult:
        """Answer every question once and return the scored records."""
        _validate_questions(questions)
        records = [self.answer_question(q) for q in questions]
        return EvalResult(label=label or type(self).__name__, records=records)


@dataclass
class ClosedBookModel(BaseAnswerer):
    """A toy SLM that answers only from 'parametric memory'.

    Only train_fraction of the KB was 'trained'. For trained facts the
    next-token distribution is peaked on gold; for everything else it is a
    jittered popularity prior - the model does not know that it does not
    know, which is exactly how hallucinations are born.

    refusal_mode:
      'none'    - a base model that almost never says "I don't know".
      'entropy' - refusal-tuned: flat (high-entropy) distributions map to
                  abstention with probability 0.06 + refusal_gain * H_norm.
    overconfidence - exponent beta applied to reported confidence
                  (p ** beta): 1.0 = honest, 0.55 = overconfident (edge case).
    """

    kb: KnowledgeBase
    train_fraction: float = 0.60
    refusal_mode: str = "none"
    refusal_gain: float = 0.50
    overconfidence: float = 1.00
    seed: int = SEED

    def __post_init__(self) -> None:
        _check_probability("train_fraction", self.train_fraction)
        if self.refusal_mode not in ("none", "entropy"):
            raise ValueError(f"refusal_mode must be 'none' or 'entropy', got {self.refusal_mode!r}")
        if self.refusal_gain < 0:
            raise ValueError(f"refusal_gain must be >= 0, got {self.refusal_gain}")
        if self.overconfidence <= 0:
            raise ValueError(f"overconfidence must be > 0, got {self.overconfidence}")
        self._rng = np.random.default_rng(self.seed)
        n = len(self.kb.facts)
        n_trained = int(round(self.train_fraction * n))
        self.trained_ids: set[int] = (
            {int(i) for i in self._rng.choice(n, size=n_trained, replace=False)} if n_trained else set()
        )
        # Precompute one stable distribution per question so greedy decoding,
        # self-consistency sampling and ensembles all see the same 'knowledge'.
        self._value_dist: dict[int, dict[str, float]] = {}
        self._abstain_p: dict[int, float] = {}
        for q in self.kb.questions:
            dist = self._build_value_distribution(q)
            self._value_dist[q.question_id] = dist
            h = normalized_entropy(list(dist.values()))
            p_abstain = 0.06 if self.refusal_mode == "none" else min(0.85, 0.06 + self.refusal_gain * h)
            self._abstain_p[q.question_id] = p_abstain

    def _build_value_distribution(self, q: Question) -> dict[str, float]:
        """Next-token distribution over answer values (before the abstain token)."""
        vocab = self.kb.value_vocabulary(q.relation)
        if q.in_kb and q.fact_id in self.trained_ids:
            p_known = float(self._rng.uniform(0.62, 0.94))
            others = [v for v in vocab if v != q.gold]
            distractors = [str(v) for v in self._rng.choice(others, size=min(2, len(others)), replace=False)]
            dist = {str(q.gold): p_known}
            share = (1.0 - p_known) / len(distractors)
            for d in distractors:
                dist[d] = share
            return dist
        # Untrained / out-of-KB: a jittered popularity prior -> plausible guess.
        prior = self.kb.prior(q.relation)
        dist = {v: prior[v] * float(self._rng.uniform(0.7, 1.3)) for v in vocab}
        total = sum(dist.values())
        return {v: w / total for v, w in dist.items()}

    def final_distribution(self, q: Question) -> dict[str, float]:
        """Value tokens plus the special 'I don't know' token."""
        p_abstain = self._abstain_p[q.question_id]
        out = {v: p * (1.0 - p_abstain) for v, p in self._value_dist[q.question_id].items()}
        out[ABSTAIN] = p_abstain
        return out

    def answer_question(
        self, q: Question, rng: np.random.Generator | None = None, temperature: float = 1.0
    ) -> AnswerRecord:
        """Greedy (argmax) decoding when rng is None, else temperature sampling."""
        final = self.final_distribution(q)
        if rng is None:
            chosen = max(final, key=final.get)
        else:
            chosen = sample_categorical(apply_temperature(final, temperature), rng)
        abstained, correct, hallucinated = judge(chosen, q.gold)
        confidence = final[chosen] ** self.overconfidence  # honest when beta == 1
        h = normalized_entropy(list(self._value_dist[q.question_id].values()))
        detail = f"normalized token entropy {h:.2f}, true p(chosen)={final[chosen]:.2f}"
        return AnswerRecord(
            q.question_id, q.text, chosen, round(float(confidence), 4), q.gold,
            abstained, correct, hallucinated, "parametric", detail,
        )


@dataclass
class SelfConsistencyAnswerer(BaseAnswerer):
    """Sample k answers at a temperature; majority vote; agreement = confidence.

    The vote share of the majority answer is reported as the record's
    confidence: agreement rate is being used as a confidence proxy (one of
    the card's detection signals). If agreement falls below min_agreement,
    or the majority vote is to abstain, the question is declined.
    """

    base: ClosedBookModel
    k: int = 5
    temperature: float = 0.8
    min_agreement: float = 0.6
    seed: int = SEED

    def __post_init__(self) -> None:
        if not isinstance(self.k, int) or isinstance(self.k, bool) or self.k < 1:
            raise ValueError(f"k must be a positive integer, got {self.k!r}")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not 0 < self.min_agreement <= 1:
            raise ValueError(f"min_agreement must be in (0, 1], got {self.min_agreement}")
        self._rng = np.random.default_rng(self.seed)

    def answer_question(
        self, q: Question, rng: np.random.Generator | None = None, temperature: float = 1.0
    ) -> AnswerRecord:
        samples = [
            self.base.answer_question(q, rng=self._rng, temperature=self.temperature).answer
            for _ in range(self.k)
        ]
        counts = Counter(samples)
        chosen, cnt = max(counts.items(), key=lambda kv: kv[1])
        agreement = cnt / self.k
        if agreement < self.min_agreement or chosen == ABSTAIN:
            return AnswerRecord(
                q.question_id, q.text, ABSTAIN, round(agreement, 4), q.gold,
                True, q.gold is None, False, "self-consistency",
                f"{cnt}/{self.k} votes for '{chosen}' (below threshold or abstain-majority)",
            )
        abstained, correct, hallucinated = judge(chosen, q.gold)
        return AnswerRecord(
            q.question_id, q.text, chosen, round(agreement, 4), q.gold,
            abstained, correct, hallucinated, "self-consistency",
            f"{cnt}/{self.k} votes agreed on '{chosen}'",
        )


@dataclass
class RetrieverConfig:
    """Knobs of the simulated retriever: recall, distractor noise, top-k."""

    recall: float = 0.85
    distractor_rate: float = 0.50
    k: int = 3
    seed: int = SEED

    def __post_init__(self) -> None:
        _check_probability("recall", self.recall)
        _check_probability("distractor_rate", self.distractor_rate)
        if not isinstance(self.k, int) or isinstance(self.k, bool) or self.k < 1:
            raise ValueError(f"k must be a positive integer, got {self.k!r}")


class Retriever:
    """Simulated top-k retrieval with configurable recall and noise.

    recall          - P(the gold fact is in the context | question is in-KB).
    distractor_rate - P(each same-relation-but-wrong-subject fact appears),
                      i.e. how much irrelevant-but-tempting evidence leaks in.
    Remaining slots are filled with off-relation facts (pure noise).
    """

    def __init__(self, kb: KnowledgeBase, config: RetrieverConfig) -> None:
        self.kb = kb
        self.cfg = config
        self._rng = np.random.default_rng(config.seed)

    def retrieve(self, q: Question) -> list[Fact]:
        """Return up to k context facts for one question."""
        gold = self.kb.fact_for(q)
        same_relation = [f for f in self.kb.facts if f.relation == q.relation and f.subject != q.subject]
        other_relation = [f for f in self.kb.facts if f.relation != q.relation]
        self._rng.shuffle(same_relation)
        self._rng.shuffle(other_relation)
        context: list[Fact] = []
        if gold is not None and float(self._rng.random()) < self.cfg.recall:
            context.append(gold)
        for f in same_relation:
            if len(context) >= self.cfg.k:
                break
            if float(self._rng.random()) < self.cfg.distractor_rate:
                context.append(f)
        for f in other_relation:
            if len(context) >= self.cfg.k:
                break
            context.append(f)
        return context


@dataclass
class RAGAnswerer(BaseAnswerer):
    """Retrieval-grounded answering: answer ONLY from the retrieved context.

    This is also a simple form of constrained decoding - the candidate set
    is restricted to values supported by evidence. subject_match_prob is the
    probability the extraction step attributes a retrieved fact to the
    right entity; when it fails, the model mis-grounds on a distractor and
    produces a wrong answer with HIGH confidence (the dangerous edge case).
    """

    kb: KnowledgeBase
    retriever: Retriever
    subject_match_prob: float = 0.95
    seed: int = SEED

    def __post_init__(self) -> None:
        _check_probability("subject_match_prob", self.subject_match_prob)
        self._rng = np.random.default_rng(self.seed)

    def answer_question(
        self, q: Question, rng: np.random.Generator | None = None, temperature: float = 1.0
    ) -> AnswerRecord:
        context = self.retriever.retrieve(q)
        supporting = [f for f in context if f.subject == q.subject and f.relation == q.relation]
        if supporting:
            f = supporting[0]
            abstained, correct, hallucinated = judge(f.value, q.gold)
            return AnswerRecord(
                q.question_id, q.text, f.value, 0.92, q.gold, abstained,
                correct, hallucinated, "retrieval",
                f"grounded on fact #{f.fact_id}: '{f.text}'",
            )
        same_relation = [f for f in context if f.relation == q.relation]
        if same_relation and float(self._rng.random()) > self.subject_match_prob:
            f = same_relation[0]
            abstained, correct, hallucinated = judge(f.value, q.gold)
            return AnswerRecord(
                q.question_id, q.text, f.value, 0.85, q.gold, abstained,
                correct, hallucinated, "retrieval",
                f"mis-grounded on fact #{f.fact_id} (about {f.subject}, not {q.subject})",
            )
        return AnswerRecord(
            q.question_id, q.text, ABSTAIN, 0.0, q.gold, True,
            q.gold is None, False, "retrieval",
            f"no supporting fact among {len(context)} retrieved documents -> grounded abstention",
        )


class EnsembleAnswerer(BaseAnswerer):
    """Ensemble verification: n roles answer independently, majority wins.

    Roles sample at different temperatures (role specialization); a strict
    majority publishes the answer, anything else abstains. Diverse errors
    cancel; SHARED errors (all roles guessing the same popular value) do
    not - the unanimous-wrong failure mode is counted and printed.
    """

    def __init__(
        self,
        role_builder: Callable[[int], BaseAnswerer],
        n_models: int = 3,
        seed: int = SEED,
        role_temperatures: Sequence[float] | None = None,
    ) -> None:
        if not callable(role_builder):
            raise TypeError("role_builder must be a callable taking the role index")
        if not isinstance(n_models, int) or isinstance(n_models, bool) or n_models < 3 or n_models % 2 == 0:
            raise ValueError(f"n_models must be an odd integer >= 3, got {n_models!r}")
        if role_temperatures is not None:
            temps = tuple(role_temperatures)
            if len(temps) != n_models:
                raise ValueError(f"role_temperatures has {len(temps)} entries, expected {n_models}")
            if any(t <= 0 for t in temps):
                raise ValueError("role temperatures must be > 0")
            self.role_temperatures = temps
        else:
            self.role_temperatures = tuple([1.0] * n_models)
        self.roles = [role_builder(i) for i in range(n_models)]
        self._role_rngs = [np.random.default_rng(seed + 101 * (i + 1)) for i in range(n_models)]

    def answer_question(
        self, q: Question, rng: np.random.Generator | None = None, temperature: float = 1.0
    ) -> AnswerRecord:
        votes = [
            model.answer_question(q, rng=role_rng, temperature=role_temp).answer
            for model, role_rng, role_temp in zip(self.roles, self._role_rngs, self.role_temperatures)
        ]
        counts = Counter(votes)
        chosen, cnt = max(counts.items(), key=lambda kv: kv[1])
        share = cnt / len(votes)
        if cnt <= len(votes) / 2:
            return AnswerRecord(
                q.question_id, q.text, ABSTAIN, round(share, 4), q.gold, True,
                q.gold is None, False, "ensemble", f"roles disagreed: {dict(counts)} -> abstain",
            )
        if chosen == ABSTAIN:
            return AnswerRecord(
                q.question_id, q.text, ABSTAIN, round(share, 4), q.gold, True,
                q.gold is None, False, "ensemble", f"majority of roles voted to abstain",
            )
        abstained, correct, hallucinated = judge(chosen, q.gold)
        return AnswerRecord(
            q.question_id, q.text, chosen, round(share, 4), q.gold, abstained,
            correct, hallucinated, "ensemble",
            f"{cnt}/{len(votes)} roles agreed on '{chosen}'",
        )


def build_rag(
    kb: KnowledgeBase,
    recall: float = 0.85,
    distractor_rate: float = 0.50,
    top_k: int = 3,
    subject_match_prob: float = 0.95,
    seed: int = SEED,
) -> RAGAnswerer:
    """DRY constructor for the standard retrieval-grounded answerer."""
    retriever = Retriever(kb, RetrieverConfig(recall=recall, distractor_rate=distractor_rate, k=top_k, seed=seed))
    return RAGAnswerer(kb, retriever, subject_match_prob=subject_match_prob, seed=seed + 1)


def build_rag_ensemble(
    kb: KnowledgeBase,
    recall: float = 0.85,
    distractor_rate: float = 0.50,
    top_k: int = 3,
    subject_match_prob: float = 0.95,
    n_roles: int = 3,
    seed: int = SEED,
) -> EnsembleAnswerer:
    """DRY constructor for the RAG + cross-review stack (layer 4)."""

    def role(i: int) -> BaseAnswerer:
        return build_rag(kb, recall, distractor_rate, top_k, subject_match_prob, seed=seed + 11 * (i + 1))

    return EnsembleAnswerer(role, n_models=n_roles, seed=seed + 2)


# ---------------------------------------------------------------------------
# Confidence thresholds and calibration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SweepPoint:
    """One point of the accuracy-vs-abstention operating curve."""

    tau: float
    answered: int
    n: int
    coverage: float
    precision: float
    hallucination: float


class ThresholdSweepRunner:
    """Answer only when reported confidence >= tau; sweep tau and measure."""

    def __init__(self, records: Sequence[AnswerRecord]) -> None:
        self.records = list(records)

    def run(self, taus: Sequence[float]) -> list[SweepPoint]:
        points = []
        n = len(self.records)
        for tau in taus:
            if not 0.0 <= tau <= 1.0:
                raise ValueError(f"tau must be in [0, 1], got {tau}")
            answered = [r for r in self.records if not r.abstained and r.confidence >= tau]
            correct = sum(1 for r in answered if r.correct)
            wrong = len(answered) - correct
            points.append(
                SweepPoint(
                    float(tau), len(answered), n,
                    len(answered) / n if n else 0.0,
                    correct / len(answered) if answered else 0.0,
                    wrong / len(answered) if answered else 0.0,
                )
            )
        return points

    @staticmethod
    def select(points: Sequence[SweepPoint], target_hallucination: float = 0.10) -> SweepPoint:
        """Smallest tau that keeps hallucination-on-answered under target."""
        eligible = [p for p in points if p.answered > 0 and p.hallucination <= target_hallucination]
        if eligible:
            return min(eligible, key=lambda p: p.tau)
        answered_points = [p for p in points if p.answered > 0]
        if not answered_points:
            raise ValueError("no answered records at any threshold")
        return min(answered_points, key=lambda p: p.hallucination)


@dataclass(frozen=True)
class CalibrationBin:
    """One reliability-diagram bin: reported confidence vs observed accuracy."""

    lo: float
    hi: float
    mean_confidence: float
    accuracy: float
    n: int


def calibration_bins(records: Sequence[AnswerRecord], n_bins: int = 5) -> list[CalibrationBin]:
    """Bin answered records by reported confidence and measure real accuracy."""
    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer, got {n_bins!r}")
    answered = [r for r in records if not r.abstained]
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[CalibrationBin] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        sel = [
            r for r in answered
            if (lo <= r.confidence < hi) or (i == n_bins - 1 and r.confidence == 1.0)
        ]
        if sel:
            mean_conf = sum(r.confidence for r in sel) / len(sel)
            acc = sum(1 for r in sel if r.correct) / len(sel)
            bins.append(CalibrationBin(lo, hi, mean_conf, acc, len(sel)))
        else:
            bins.append(CalibrationBin(lo, hi, 0.0, 0.0, 0))
    return bins


def expected_calibration_error(bins: Sequence[CalibrationBin]) -> float:
    """ECE: coverage-weighted gap between confidence and accuracy (lower=better)."""
    total = sum(b.n for b in bins)
    if total == 0:
        return 0.0
    return float(sum(b.n / total * abs(b.accuracy - b.mean_confidence) for b in bins))


# ---------------------------------------------------------------------------
# Constrained decoding demo (JSON outputs)
# ---------------------------------------------------------------------------
class ConstrainedDecodingDemo:
    """Unconstrained vs schema-constrained decoding for a JSON intent task.

    The schema: {"intent": one of INTENTS, "amount": a non-negative number}.
    Constrained decoding samples each field from its allowed set, so the
    invalid-output rate collapses to zero - but the wrong-but-valid rate
    stays, because a schema cannot make a model right, only well-formed.
    """

    INTENTS: tuple[str, ...] = ("refund", "track_order", "escalate")
    INVALID_TOKENS: tuple[str, ...] = ("refnud", "REFUND!", "track-order", "cancel?")

    def __init__(self, seed: int = SEED) -> None:
        self._rng = np.random.default_rng(seed)

    def run(self, n: int = 200) -> dict[str, float]:
        """Run n emissions under both decoding regimes and print the rates."""
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        truth = self._rng.integers(0, len(self.INTENTS), size=n)
        pool = list(self.INTENTS) + list(self.INVALID_TOKENS)
        invalid_unc = 0
        wrong_valid_unc = 0
        for t in truth:
            token = str(self._rng.choice(pool))
            amount: object = "N/A" if self._rng.random() < 0.10 else float(self._rng.normal(25.0, 30.0))
            schema_ok = token in self.INTENTS and isinstance(amount, float) and amount >= 0
            if not schema_ok:
                invalid_unc += 1
            elif self.INTENTS.index(token) != int(t):
                wrong_valid_unc += 1
        wrong_valid_c = 0
        for t in truth:
            probs = [0.78 if i == int(t) else 0.11 for i in range(len(self.INTENTS))]
            token = str(self._rng.choice(list(self.INTENTS), p=probs))
            amount = abs(float(self._rng.normal(25.0, 30.0)))  # clipped into range
            if self.INTENTS.index(token) != int(t):
                wrong_valid_c += 1
        result = {
            "n": float(n),
            "unconstrained_invalid_rate": invalid_unc / n,
            "unconstrained_valid_but_wrong_rate": wrong_valid_unc / n,
            "constrained_invalid_rate": 0.0,
            "constrained_valid_but_wrong_rate": wrong_valid_c / n,
        }
        print(f"  emissions per regime: {n}")
        print(f"  unconstrained: invalid-output rate {result['unconstrained_invalid_rate']:.3f}, "
              f"valid-but-wrong rate {result['unconstrained_valid_but_wrong_rate']:.3f}")
        print(f"  constrained:   invalid-output rate {result['constrained_invalid_rate']:.3f}, "
              f"valid-but-wrong rate {result['constrained_valid_but_wrong_rate']:.3f}")
        print("  -> constrained decoding removes the format-hallucination class, not factual errors.")
        return result


# ---------------------------------------------------------------------------
# Optional torch cross-check (guarded; never required)
# ---------------------------------------------------------------------------
def optional_torch_crosscheck() -> None:
    """If torch exists, verify our numpy entropy against torch; else skip."""
    if not TORCH_AVAILABLE:
        print("SKIPPED (torch unavailable)")
        return
    probs = np.array([0.7, 0.2, 0.1])
    ours = float(-(probs * np.log(probs)).sum())
    t = torch.tensor(probs, dtype=torch.float64)
    theirs = float(torch.distributions.Categorical(probs=t).entropy().item())
    match = math.isclose(ours, theirs, rel_tol=1e-9)
    print(f"torch {torch.__version__} cross-check: numpy entropy {ours:.6f} vs torch {theirs:.6f} -> match={match}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_closedbook_vs_rag(results: dict[str, EvalResult], path: Path) -> None:
    """Figure 1: accuracy / hallucination / abstention bars across stacks."""
    names = list(results.keys())
    specs = [
        ("accuracy", "Accuracy (correct / all)"),
        ("hallucination_rate", "Hallucination rate (wrong / answered)"),
        ("abstention_rate", "Abstention rate (refused / all)"),
    ]
    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.0, 4.8), constrained_layout=True)
    for j, (metric, label) in enumerate(specs):
        vals = [getattr(results[n].metrics, metric) for n in names]
        bars = ax.bar(x + (j - 1) * width, vals, width, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in names], fontsize=8)
    ax.set_ylabel("Rate (0-1)")
    ax.set_ylim(0, 1.15)
    ax.set_title("Hallucination mitigation: closed-book vs retrieval-grounded stacks (75 questions, seed 42)")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_self_consistency(
    sweep: dict[int, EvalResult], pooled: list[AnswerRecord], path: Path
) -> None:
    """Figure 2: metrics vs k, and agreement vs correctness."""
    ks = sorted(sweep)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.plot(ks, [sweep[k].metrics.accuracy for k in ks], "o-", label="Accuracy (correct / all)")
    ax.plot(ks, [sweep[k].metrics.precision for k in ks], "s-", label="Precision (correct / answered)")
    ax.plot(ks, [sweep[k].metrics.coverage for k in ks], "^--", label="Coverage (answered / all)")
    ax.set_xlabel("k (samples per question)")
    ax.set_ylabel("Rate (0-1)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Self-consistency voting: metrics vs k")
    ax.legend(loc="lower left", fontsize=8)
    ax = axes[1]
    edges = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    labels, fracs, counts = [], [], []
    for i in range(len(edges) - 1):
        sel = [r for r in pooled if edges[i] <= r.confidence < edges[i + 1]]
        labels.append(f"{edges[i]:.1f}-\n{min(edges[i + 1], 1.0):.1f}")
        fracs.append(sum(1 for r in sel if r.correct) / len(sel) if sel else 0.0)
        counts.append(len(sel))
    bars = ax.bar(range(len(labels)), fracs, color="#4c72b0")
    ax.bar_label(bars, labels=[f"n={c}" for c in counts], fontsize=8, padding=2)
    ax.set_xlabel("Agreement rate bin (majority votes / k)")
    ax.set_ylabel("Fraction correct among answered")
    ax.set_ylim(0, 1.15)
    ax.set_title("Agreement vs correctness (pooled, k >= 3)")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_operating_curve(
    points: Sequence[SweepPoint], chosen: SweepPoint, records: Sequence[AnswerRecord], path: Path
) -> None:
    """Figure 3: accuracy-vs-abstention operating curve + confidence histograms."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    ax = axes[0]
    abstention = [1.0 - p.coverage for p in points]
    precision = [p.precision for p in points]
    ax.plot(abstention, precision, "o-", label="threshold sweep")
    ax.plot([1.0 - chosen.coverage], [chosen.precision], "*", markersize=16, color="crimson", label=f"chosen tau={chosen.tau:.2f}")
    ax.annotate(
        f"tau={chosen.tau:.2f}\nprecision {chosen.precision:.2f}\ncoverage {chosen.coverage:.2f}",
        xy=(1.0 - chosen.coverage, chosen.precision),
        xytext=(0.35, 0.25),
        arrowprops={"arrowstyle": "->"},
        fontsize=8,
    )
    ax.set_xlabel("Abstention rate (refused / all)")
    ax.set_ylabel("Precision (correct / answered)")
    ax.set_ylim(0, 1.1)
    ax.set_title("Confidence-threshold operating curve")
    ax.legend(loc="lower right", fontsize=8)
    ax = axes[1]
    correct_conf = [r.confidence for r in records if not r.abstained and r.correct]
    wrong_conf = [r.confidence for r in records if not r.abstained and r.hallucinated]
    bins = np.linspace(0.0, 1.0, 11)
    ax.hist(correct_conf, bins=bins, alpha=0.65, label="correct answers")
    ax.hist(wrong_conf, bins=bins, alpha=0.65, label="hallucinated answers")
    ax.set_xlabel("Reported confidence of answered questions")
    ax.set_ylabel("Count")
    ax.set_title("Why a threshold works: confidence by outcome")
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {path}")


def plot_calibration_and_layers(
    bins_cal: Sequence[CalibrationBin],
    bins_over: Sequence[CalibrationBin],
    ece_cal: float,
    ece_over: float,
    layer_names: Sequence[str],
    layer_hall: Sequence[float],
    layer_cov: Sequence[float],
    path: Path,
) -> None:
    """Figure 4: reliability diagram + hallucination rate per stack layer."""
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), constrained_layout=True)
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
    ax.plot(
        [b.mean_confidence for b in bins_cal if b.n], [b.accuracy for b in bins_cal if b.n],
        "o-", label=f"honest confidence (ECE {ece_cal:.3f})",
    )
    ax.plot(
        [b.mean_confidence for b in bins_over if b.n], [b.accuracy for b in bins_over if b.n],
        "s-", label=f"overconfident (ECE {ece_over:.3f})",
    )
    ax.set_xlabel("Reported confidence")
    ax.set_ylabel("Observed accuracy")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title("Reliability: high confidence is not correctness")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    bars = ax.bar(range(len(layer_names)), layer_hall, color="#c44e52")
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
    ax.set_xticks(range(len(layer_names)))
    ax.set_xticklabels(
        [f"{n}\ncov={c:.2f}" for n, c in zip(layer_names, layer_cov)], fontsize=7
    )
    ax.set_ylabel("Hallucination rate (wrong / answered)")
    ax.set_ylim(0, max(0.15, max(layer_hall) * 1.25))
    ax.set_title("Layered mitigation stack (per-layer coverage below labels)")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {path}")


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------
def eli5_walkthrough() -> None:
    """Narrate the core ideas on a tiny 10-fact book, for a 5-year-old."""
    reset_seeds()
    section("ELI5 walkthrough: hallucinations, honesty, and looking things up")
    kb = KnowledgeBase.build(n_lives=6, n_founded=4, n_out_lives=3, n_out_founded=2, seed=SEED)
    print(f"Our little book has {len(kb.facts)} true facts. Two of them are:")
    for f in kb.facts[:2]:
        print(f"  - {f.text}")
    guesser = ClosedBookModel(kb, train_fraction=0.5, refusal_mode="none", seed=SEED)
    careful = ClosedBookModel(kb, train_fraction=0.5, refusal_mode="entropy", seed=SEED)
    trained_q = next(
        q for q in kb.questions if q.in_kb and q.fact_id in guesser.trained_ids
    )
    rec = guesser.answer_question(trained_q)
    print(f"\n1) A question the model STUDIED: '{rec.question}'")
    print(f"   The model says '{rec.answer}'. That is right, because it truly read that page.")
    hard_q = next(
        q for q in kb.questions
        if q.in_kb and q.fact_id not in guesser.trained_ids
        and judge(guesser.answer_question(q).answer, q.gold)[2]
    )
    rec_bad = guesser.answer_question(hard_q)
    print(f"\n2) A question the model NEVER read: '{rec_bad.question}'")
    print(f"   It still answers '{rec_bad.answer}'... but the book says '{hard_q.gold}'.")
    print("   A made-up answer that sounds fine is called a HALLUCINATION.")
    rec_ok = careful.answer_question(hard_q)
    print(f"\n3) A refusal-tuned model on the same question says: '{rec_ok.answer}'.")
    print("   Saying 'I don't know' when your tummy (uncertainty) feels funny is honest and safe.")
    rag = RAGAnswerer(
        kb,
        Retriever(kb, RetrieverConfig(recall=1.0, distractor_rate=0.0, k=2, seed=SEED + 1)),
        seed=SEED + 2,
    )
    rec_rag = rag.answer_question(hard_q)
    print(f"\n4) With a book to look at (retrieval), the model answers: '{rec_rag.answer}'.")
    print(f"   {rec_rag.detail} - only answering from the page you found is called grounding.")
    out_q = next(q for q in kb.questions if not q.has_gold)
    rec_out = rag.answer_question(out_q)
    print(f"\n5) A question about somebody NOT in the book: '{rec_out.question}'")
    print(f"   The grounded model says '{rec_out.answer}' instead of making something up.")
    sc = SelfConsistencyAnswerer(careful, k=5, temperature=0.8, min_agreement=0.6, seed=SEED + 3)
    rec_sc = sc.answer_question(trained_q)
    print(f"\n6) Ask the model 5 times and it says '{rec_sc.answer}' {rec_sc.detail}.")
    print("   When it repeats itself, we trust it more - that is self-consistency.")
    print("\nBig idea: look it up, ask again, and say 'I don't know' when unsure - LAYERS beat luck.")


# ---------------------------------------------------------------------------
# Exercise solutions
# ---------------------------------------------------------------------------
@dataclass
class Exercise1Solution:
    """Exercise 1: closed-book vs RAG comparison with the full metrics table."""

    seed: int = SEED

    def run(self) -> dict[str, EvalResult]:
        """Build all four stacks, evaluate, print and return the table data."""
        reset_seeds()
        section("Exercise 1 solution: closed-book vs RAG (full metrics table)")
        kb = KnowledgeBase.build(seed=self.seed)
        base = ClosedBookModel(kb, refusal_mode="none", seed=self.seed)
        refusal = ClosedBookModel(kb, refusal_mode="entropy", seed=self.seed)
        rag = build_rag(kb, seed=self.seed)
        ens = build_rag_ensemble(kb, seed=self.seed)
        results = {
            "Closed-book base": base.evaluate(kb.questions),
            "Closed-book + refusal": refusal.evaluate(kb.questions),
            "RAG (recall 0.85)": rag.evaluate(kb.questions),
            "RAG + 3-role ensemble": ens.evaluate(kb.questions),
        }
        print_metrics_table("Closed-book vs retrieval grounding (seed 42)", results)
        base_h = results["Closed-book base"].metrics.hallucination_rate
        rag_h = results["RAG (recall 0.85)"].metrics.hallucination_rate
        rag_cov = Metrics.from_records(results["RAG (recall 0.85)"].segment("answerable")).coverage
        print(
            f"\nReading the table: hallucination-on-answered falls from {base_h:.3f} (base) "
            f"to {rag_h:.3f} (RAG) while answerable coverage stays high ({rag_cov:.2f}); "
            "the unanswerable segment shows the correct refusals (ref_ok)."
        )
        return results


@dataclass
class Exercise2Solution:
    """Exercise 2: self-consistency voting; accuracy and coverage vs k."""

    seed: int = SEED

    def run(self) -> tuple[dict[int, EvalResult], list[AnswerRecord]]:
        """Sweep k, print the table, and return data for the figure."""
        reset_seeds()
        section("Exercise 2 solution: self-consistency voting vs k")
        kb = KnowledgeBase.build(seed=self.seed)
        base = ClosedBookModel(kb, refusal_mode="entropy", seed=self.seed)
        sweep: dict[int, EvalResult] = {}
        for k in (1, 3, 5, 7, 9, 11):
            sc = SelfConsistencyAnswerer(base, k=k, temperature=0.8, min_agreement=0.6, seed=self.seed + k)
            sweep[k] = sc.evaluate(kb.questions)
        rows = []
        for k in sorted(sweep):
            m = sweep[k].metrics
            rows.append(
                {
                    "k": k, "answered": m.answered, "coverage": m.coverage,
                    "accuracy": m.accuracy, "precision": m.precision,
                    "hallucination_on_answered": m.hallucination_rate,
                }
            )
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        pooled = [r for k in (3, 5, 7, 9, 11) for r in sweep[k].records if not r.abstained]
        unanimous_wrong = [r for r in sweep[11].records if r.hallucinated and r.confidence >= 0.9]
        print(f"\nPooled answered records across k>=3: {len(pooled)}")
        print(f"Hallucinations at k=11 with agreement >= 0.9 (voting on the SAME wrong answer): {len(unanimous_wrong)}")
        for r in unanimous_wrong[:2]:
            print_record(r)
        print(
            "\nObservation: precision rises and coverage falls as k grows - agreement filters\n"
            "unstable guesses, but it cannot rescue a question whose whole distribution is wrong."
        )
        return sweep, pooled


@dataclass
class Exercise3Solution:
    """Exercise 3: confidence-threshold sweep and operating-point choice."""

    seed: int = SEED

    def run(self) -> tuple[list[SweepPoint], SweepPoint, list[AnswerRecord]]:
        """Sweep tau on the base model, choose an operating point, print both."""
        reset_seeds()
        section("Exercise 3 solution: confidence-threshold sweep and operating point")
        kb = KnowledgeBase.build(seed=self.seed)
        base = ClosedBookModel(kb, refusal_mode="none", seed=self.seed)
        result = base.evaluate(kb.questions)
        taus = (0.0, 0.15, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95)
        points = ThresholdSweepRunner(result.records).run(taus)
        rows = [
            {
                "tau": p.tau, "answered": p.answered, "coverage": p.coverage,
                "precision": p.precision, "hallucination_on_answered": p.hallucination,
            }
            for p in points
        ]
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        chosen = ThresholdSweepRunner.select(points, target_hallucination=0.10)
        print(
            f"\nChosen operating point: tau={chosen.tau:.2f} -> answer only when reported confidence"
            f" >= {chosen.tau:.2f}.\n  answered {chosen.answered}/{chosen.n}, coverage {chosen.coverage:.2f},"
            f" precision {chosen.precision:.2f}, hallucination-on-answered {chosen.hallucination:.2f}."
        )
        print(
            "The threshold carves out (mostly) the questions the model actually studied; the\n"
            "coverage it gives up must be recovered by retrieval (Exercise 1) or accepted as refusals."
        )
        return points, chosen, result.records


# ---------------------------------------------------------------------------
# Edge cases (card failure signals, demonstrated on purpose)
# ---------------------------------------------------------------------------
def run_edge_cases(kb: KnowledgeBase, base: ClosedBookModel, base_res: EvalResult) -> dict[str, object]:
    """Demonstrate the four failure modes plus input validation."""
    section("Edge cases: retrieval noise, miscalibration, over-abstention, unanimous-wrong")
    data: dict[str, object] = {}

    print("\n(a) Noisy retrieval: grounding on the wrong source with HIGH confidence")
    rag_bad = build_rag(kb, recall=0.35, distractor_rate=0.90, top_k=3, subject_match_prob=0.60, seed=SEED + 9)
    bad_res = rag_bad.evaluate(kb.questions, label="noisy RAG")
    m = bad_res.metrics
    print(f"  hallucination-on-answered {m.hallucination_rate:.3f}, abstention {m.abstention_rate:.3f}")
    wrong = [r for r in bad_res.records if r.hallucinated]
    if wrong:
        conf_wrong = sum(r.confidence for r in wrong) / len(wrong)
        print(f"  mean confidence of wrong answers: {conf_wrong:.2f} (correct grounded answers report 0.92)")
        for r in wrong[:2]:
            print_record(r)
    print("  -> irrelevant evidence makes grounding fail LOUDLY: wrong answers look exactly like success.")

    print("\n(b) Miscalibration: high confidence is not correctness")
    over = ClosedBookModel(kb, overconfidence=0.55, seed=SEED)
    over_res = over.evaluate(kb.questions, label="overconfident")
    bins_cal = calibration_bins(base_res.records)
    bins_over = calibration_bins(over_res.records)
    ece_cal = expected_calibration_error(bins_cal)
    ece_over = expected_calibration_error(bins_over)
    print(f"  ECE honest-confidence model: {ece_cal:.3f}")
    print(f"  ECE overconfident model:    {ece_over:.3f} (worse = bigger gap between claim and reality)")
    conf_wrong = [r for r in over_res.records if r.hallucinated and r.confidence >= 0.60]
    print(f"  high-confidence wrong answers (conf >= 0.60): {len(conf_wrong)}")
    for r in conf_wrong[:2]:
        print_record(r)
    data["bins_cal"], data["bins_over"] = bins_cal, bins_over
    data["ece_cal"], data["ece_over"] = ece_cal, ece_over

    print("\n(c) Over-abstention: refusing questions the model COULD answer")
    honest = ClosedBookModel(kb, refusal_mode="entropy", seed=SEED)
    honest_res = honest.evaluate(kb.questions, label="honest refusal")
    aggressive = ClosedBookModel(kb, refusal_mode="entropy", refusal_gain=1.30, seed=SEED)
    aggr_res = aggressive.evaluate(kb.questions, label="aggressive refusal")
    cov_ok = Metrics.from_records(honest_res.segment("answerable")).coverage
    cov_bad = Metrics.from_records(aggr_res.segment("answerable")).coverage
    refused = sum(1 for r in aggr_res.segment("answerable") if r.abstained)
    print(f"  answerable coverage: tuned refusal {cov_ok:.2f} vs over-tuned refusal {cov_bad:.2f}")
    print(f"  answerable questions refused by the over-tuned model: {refused} of {len(kb.answerable_questions())}")
    print("  -> abstention is a dial, not a free lunch: too much of it silently deletes value.")

    print("\n(d) Self-consistency agreeing on the SAME wrong answer")
    guesser = ClosedBookModel(kb, refusal_mode="none", seed=SEED)
    sc_out = SelfConsistencyAnswerer(guesser, k=7, temperature=0.9, min_agreement=0.5, seed=SEED + 4)
    out_res = sc_out.evaluate(kb.unanswerable_questions(), label="sc on out-of-KB")
    fabrications = [r for r in out_res.records if r.hallucinated]
    print(f"  out-of-KB questions: {len(out_res.records)}, answered anyway (fabrications): {len(fabrications)}")
    if fabrications:
        worst = max(fabrications, key=lambda r: r.confidence)
        print(f"  worst case: {worst.detail} -> confidently wrong answer '{worst.answer}'")
        print_record(worst)
    print("  -> voting detects instability, not a shared bias; a popular wrong value wins every vote.")

    print("\n(e) Input validation (TypeError / ValueError by design)")
    checks: list[tuple[str, Callable[[], object]]] = [
        ("RetrieverConfig(recall=1.5)", lambda: RetrieverConfig(recall=1.5)),
        ("RetrieverConfig(k=0)", lambda: RetrieverConfig(k=0)),
        ("ClosedBookModel(train_fraction=1.2)", lambda: ClosedBookModel(kb, train_fraction=1.2)),
        ("SelfConsistencyAnswerer(k=0)", lambda: SelfConsistencyAnswerer(guesser, k=0)),
        ("EnsembleAnswerer(n_models=4) (even)", lambda: EnsembleAnswerer(lambda i: guesser, n_models=4)),
        ("evaluate([]) (empty input)", lambda: guesser.evaluate([])),
        ("evaluate('not a list') (wrong type)", lambda: guesser.evaluate("not a list")),
    ]
    for desc, fn in checks:
        try:
            fn()
            print(f"  {desc}: no error raised (unexpected)")
        except (TypeError, ValueError) as exc:
            print(f"  {desc}: {type(exc).__name__}: {exc}")
    return data


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def main() -> None:
    """Run every scenario, the walkthrough, the solutions, and the figures."""
    reset_seeds()
    section("MATH-033: Hallucination Mitigation for Small Language Models")
    print(f"CPU-only educational simulation. All randomness seeded with {SEED}.")
    kb = KnowledgeBase.build(seed=SEED)
    print(f"Synthetic knowledge base: {kb.summary()}")
    print("Sample facts:")
    for f in kb.facts[:2]:
        print(f"  - {f.text}")

    # -- Scenario 1: closed-book answering (the problem) --------------------
    section("Scenario 1: closed-book answering - fluent, confident, sometimes made up")
    base = ClosedBookModel(kb, refusal_mode="none", seed=SEED)
    refusal = ClosedBookModel(kb, refusal_mode="entropy", seed=SEED)  # same knowledge, refuses when uncertain
    base_res = base.evaluate(kb.questions, label="closed-book base")
    refusal_res = refusal.evaluate(kb.questions, label="closed-book + refusal")
    print(f"The base model was 'trained' on {len(base.trained_ids)} of {len(kb.facts)} facts "
          f"({len(base.trained_ids) / len(kb.facts):.0%} - small models see less data).")
    print_metrics_table("Scenario 1: base vs refusal-tuned closed book", {
        "base (never refuses)": base_res,
        "+ refusal tuning (entropy)": refusal_res,
    })
    print("\nExample hallucination from the base model:")
    bad = first_record(base_res.records, lambda r: r.hallucinated)
    if bad is not None:
        print_record(bad)
    print("\nExample honest refusal from the tuned model:")
    ok_abstain = first_record(refusal_res.records, lambda r: r.abstained)
    if ok_abstain is not None:
        print_record(ok_abstain)

    # -- Scenario 2: retrieval grounding (RAG) ------------------------------
    section("Scenario 2: retrieval grounding - answer only from evidence")
    rag = build_rag(kb, recall=0.85, distractor_rate=0.50, top_k=3, subject_match_prob=0.95, seed=SEED)
    rag_res = rag.evaluate(kb.questions, label="RAG")
    print_metrics_table("Scenario 2: RAG (recall 0.85, distractor 0.5, subject match 0.95)", {
        "closed-book base": base_res,
        "retrieval-grounded": rag_res,
    })
    print("\nExample grounded answer (with its evidence):")
    grounded = first_record(rag_res.records, lambda r: r.correct and r.source == "retrieval")
    if grounded is not None:
        print_record(grounded)
    print("\nExample grounded abstention on an ANSWERABLE question (retrieval missed):")
    miss = first_record(rag_res.records, lambda r: r.abstained and r.has_gold)
    if miss is not None:
        print_record(miss)
    print("\nExample correct refusal on an out-of-KB question:")
    refuse = first_record(rag_res.records, lambda r: r.abstained and not r.has_gold)
    if refuse is not None:
        print_record(refuse)

    # -- Scenario 3: self-consistency ---------------------------------------
    section("Scenario 3: self-consistency - ask k times, trust agreement")
    sc = SelfConsistencyAnswerer(refusal, k=5, temperature=0.8, min_agreement=0.6, seed=SEED + 3)
    sc_res = sc.evaluate(kb.questions, label="self-consistency k=5")
    print_metrics_table("Scenario 3: refusal-tuned greedy vs self-consistency (k=5, T=0.8)", {
        "greedy (1 sample, argmax)": refusal_res,
        "self-consistency (k=5)": sc_res,
    })
    unanimous = [r for r in sc_res.records if r.hallucinated and r.confidence >= 0.8]
    print(f"\nHallucinations whose agreement was >= 0.8 (the model repeats one wrong answer): {len(unanimous)}")
    for r in unanimous[:2]:
        print_record(r)

    # -- Scenario 4: ensemble verification ---------------------------------
    section("Scenario 4: ensemble verification - roles cross-check each other")
    single = SelfConsistencyAnswerer(refusal, k=1, temperature=1.0, min_agreement=1.0, seed=SEED + 5)
    single_res = single.evaluate(kb.questions, label="single sampled model")
    ens = EnsembleAnswerer(
        lambda i: refusal, n_models=3, seed=SEED, role_temperatures=(0.7, 1.0, 1.3)
    )
    ens_res = ens.evaluate(kb.questions, label="3-role ensemble")
    print_metrics_table("Scenario 4: one model vs 3-role cross-review (T=0.7/1.0/1.3)", {
        "single sampled model": single_res,
        "3-role ensemble": ens_res,
    })
    h_single = single_res.metrics.hallucination_rate
    h_ens = ens_res.metrics.hallucination_rate
    if h_single > 0:
        reduction = (h_single - h_ens) / h_single
        print(f"\nHallucination-on-answered: {h_single:.3f} -> {h_ens:.3f} "
              f"(reduction {reduction:.0%}, at 3x the compute).")
    else:
        print(f"\nHallucination-on-answered: {h_single:.3f} -> {h_ens:.3f}.")
    unan_wrong = [r for r in ens_res.records if r.hallucinated and r.confidence >= 0.99]
    print(f"Unanimous-wrong cases (all 3 roles agreed on one wrong answer): {len(unan_wrong)}")
    for r in unan_wrong[:2]:
        print_record(r)

    # -- Scenario 5: the layered mitigation stack ---------------------------
    section("Scenario 5: the layered mitigation stack (systems-level view)")
    layer_results: dict[str, EvalResult] = {
        "L0 closed-book base": base_res,
        "L1 + refusal tuning": refusal_res,
        "L2 + self-consistency": sc_res,
        "L3 + retrieval grounding": rag_res,
        "L4 + ensemble verification": build_rag_ensemble(kb, seed=SEED).evaluate(kb.questions),
    }
    print_metrics_table("Scenario 5: adding one mitigation layer at a time", layer_results)
    layer_names = list(layer_results.keys())
    layer_hall = [layer_results[n].metrics.hallucination_rate for n in layer_names]
    layer_cov = [layer_results[n].metrics.coverage for n in layer_names]
    print("\nEvery number above comes from the same 75 seeded questions; hallucination falls layer")
    print("by layer while coverage first pays for honesty (L1/L2) then is bought back by retrieval")
    print("and voting (L3/L4). No single layer is sufficient - that is the card's core principle.")

    # -- Scenario 6: constrained decoding -----------------------------------
    section("Scenario 6: constrained decoding for structured (JSON) outputs")
    ConstrainedDecodingDemo(seed=SEED).run(n=200)

    # -- Scenario 7: edge cases ---------------------------------------------
    edge_data = run_edge_cases(kb, base, base_res)

    # -- ELI5 walkthrough ----------------------------------------------------
    eli5_walkthrough()

    # -- Exercise solutions ---------------------------------------------------
    ex1_results = Exercise1Solution(seed=SEED).run()
    ex2_sweep, ex2_pooled = Exercise2Solution(seed=SEED).run()
    ex3_points, ex3_chosen, ex3_records = Exercise3Solution(seed=SEED).run()

    # -- Figures ---------------------------------------------------------------
    section("Figures")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_closedbook_vs_rag(ex1_results, FIGURES_DIR / "MATH033_fig1_closedbook_vs_rag.png")
    plot_self_consistency(ex2_sweep, ex2_pooled, FIGURES_DIR / "MATH033_fig2_self_consistency.png")
    plot_operating_curve(ex3_points, ex3_chosen, ex3_records, FIGURES_DIR / "MATH033_fig3_operating_curve.png")
    plot_calibration_and_layers(
        edge_data["bins_cal"], edge_data["bins_over"],  # type: ignore[arg-type]
        float(edge_data["ece_cal"]), float(edge_data["ece_over"]),  # type: ignore[arg-type]
        layer_names, layer_hall, layer_cov,
        FIGURES_DIR / "MATH033_fig4_calibration_layers.png",
    )

    # -- Optional torch cross-check ---------------------------------------------
    section("Optional torch cross-check (guarded)")
    optional_torch_crosscheck()

    # -- Summary ----------------------------------------------------------------
    section("Summary of measured results")
    rag_h = rag_res.metrics.hallucination_rate
    print(f"- Closed-book base: hallucination-on-answered {base_res.metrics.hallucination_rate:.3f}, "
          f"abstention {base_res.metrics.abstention_rate:.3f} (it would rather guess than decline).")
    print(f"- Refusal tuning: hallucination {refusal_res.metrics.hallucination_rate:.3f}, "
          f"abstention {refusal_res.metrics.abstention_rate:.3f} (honesty costs coverage).")
    print(f"- Retrieval grounding: hallucination {rag_h:.3f} with answerable coverage "
          f"{Metrics.from_records(rag_res.segment('answerable')).coverage:.2f} (evidence buys both).")
    if h_single > 0:
        print(f"- Ensemble verification: hallucination {h_single:.3f} -> {h_ens:.3f} "
              f"({(h_single - h_ens) / h_single:.0%} reduction for 3x compute).")
    print(f"- Confidence threshold operating point: tau={ex3_chosen.tau:.2f} gives precision "
          f"{ex3_chosen.precision:.2f} at coverage {ex3_chosen.coverage:.2f}.")
    print(f"- Calibration: ECE {float(edge_data['ece_cal']):.3f} honest vs "
          f"{float(edge_data['ece_over']):.3f} overconfident (high confidence is not correctness).")
    print("\nDeliverables: this console report + 4 figures under "
          f"{FIGURES_DIR} (names in docstring section 7).")


if __name__ == "__main__":
    main()
