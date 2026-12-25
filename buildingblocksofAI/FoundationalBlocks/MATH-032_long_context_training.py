"""
MATH-032 - Long-Context Training for Small Models: Scheduling, Packing, and
Compressive Memory
=============================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

1. Concept Summary (ELI5)
-------------------------
Training a small model on very long texts is like moving house: sending a
huge truck for every little box wastes money. So we fill each training row
completely with many documents (packing), but we put a divider between them
so no document can peek at its neighbor (the block-diagonal attention
mask). Each word's position is like a seat with a spinning pointer; two
words can talk when their pointers point the same way, and when we want
more seats we simply slow the spinning down (RoPE frequency scaling)
instead of rebuilding the whole theater. Finally, instead of keeping every
page of a very long story, we keep a small fixed notebook that we update
page by page (compressive memory) - and we measure how much the notebook
forgets.

2. Use Cases
------------
Use case 1 - Building a compact long-document question-answering model. A
team wants a 1B-parameter assistant that answers questions over 20-to-40
page contracts, so the whole document must fit in an 8K-to-32K context
window. Training at 32K from step one is wasteful because attention cost
per token grows with sequence length, so the team first trains at short
context where tokens are cheap, then extends in stages, logging tokens per
second at each stage exactly the way this module's CurriculumSimulator
prints its per-stage throughput. The extension phase uses structured
packing: contracts, exhibits and definitions that belong together are
collated into long training samples, separated by EOS tokens, and
attention is blocked across document boundaries so supervision never leaks
between unrelated contracts. This module's SequencePacker shows the
utilization gain (padding waste drops from roughly two thirds of every
sequence to a few percent), and AttentionLeakMeter proves the
block-diagonal mask drives cross-document attention mass to exactly zero
while a naive mask silently leaks up to half of some queries' attention
into a neighboring document. Evaluation then separates retrieval from
reasoning: a needle-in-a-haystack check confirms the model can find the
clause, and a reasoning task checks it can combine what it finds. The team
avoids the classic failure where retrieval succeeds but reasoning fails,
and the per-stage cost log shows the schedule reached the target at a
fraction of the compute a 32K-from-scratch run would have burned.

Use case 2 - Cutting the training bill for long-context capability. A
research group must deliver a 3B model with an 8K window on a fixed GPU
budget, so every choice becomes a cost decision. The per-token cost of
attention grows with sequence length, and this module makes that explicit
by charging each token c1 + c2*L compute units: at L=1024 a token costs
about half of what it costs at L=4096, which means ordinary language
structure is learned twice as expensively when it is bought at full length.
The group therefore spends 75 percent of the budget at short context and
reserves 25 percent for a long-context extension phase with RoPE
frequencies rescaled for the target length. The CurriculumSimulator prints
exactly this comparison: at matched compute the short-to-long schedule
wins both the standard-context evaluation and the long-context
evaluation, while a matched-token run that trains long from the start
needs about 1.8 times more compute to process the same number of tokens.
The published SkyLadder schedule used the same logic to take 1B models to
32K context and 3B models to 8K on 100B tokens, and the group mirrors its
reporting discipline: tokens per second at every stage, the schedule
itself, and the total token budget all go into the run log, because a
context extension that costs more than training long from the start, with
no quality gain, is a named failure signal rather than a footnote.

Use case 3 - Comparing compressive memory with full attention on a small
model. A team maintains a 300M-parameter assistant and wants a context far
larger than the memory its hardware allows, so it studies
Infini-attention-style compressive memory: keep a local attention window
for recent tokens and compress everything older into a fixed-size state.
This module's SlotMemory is a transparent stand-in for that mechanism.
Each chunk of tokens is softly routed to a handful of memory slots, and
every slot's stored value is blended with the new content using a write
strength: a gentle update preserves old facts but blurs new ones, while an
aggressive update overwrites old facts that are still needed. The lab
plants a needle fact in the first chunk, streams eleven more chunks of
distractions, and measures how much of the needle survives, producing a
retention curve instead of a vague promise. The full-attention baseline,
which simply re-reads every past token, stays near-perfect, and that gap
is the honest headline: compression trades exact recall for bounded state.
The team reads the retention-versus-write-strength sweep, picks the
operating point where day-long conversations still recall the opening
instruction, and documents the capacity limit exposed by the collision
test: once the number of distinct facts approaches the number of slots,
retention degrades regardless of tuning, which is the practical limit of
compressive memory at small scale.

Use case 4 - Building the pretraining data pipeline. An engineer owns the
collation stage of a small-model pretraining run and must feed the model
fixed-length sequences without wasting half the compute on padding. The
pipeline starts by measuring the problem: documents of random lengths
padded one-per-sequence waste roughly two thirds of every row, and this
module's SequencePacker shows that greedy first-fit-decreasing packing cuts
that to a few percent. But packing is not free of subtleties. Each packed
sequence concatenates several documents, so the pipeline inserts an EOS
separator after every document and builds the attention mask
block-diagonal per document, so no query ever attends into a neighboring
text; the AttentionLeakMeter demonstrates that a naive full mask silently
lets a large fraction of some queries' attention mass leak across
boundaries, which is the single most common packing bug. Forgetting the
EOS separators is the second trap: the boundary statistics in this module
count the spurious bigrams that appear when the last word of one document
is glued to the first word of the next, teaching the model transitions
that exist nowhere in real text. The engineer also compares plain
length-based packing with structured packing that groups same-topic
documents, accepting a few extra points of padding waste for long samples
whose content belongs together, and tracks retriever quality, because
structured packing is only as good as the relevance signal behind it.

Use case 5 - Extending an existing short-context checkpoint. A startup has
a fine-tuned 1B model that works well at 1024 tokens, and customers now
demand 4096. Retraining from scratch is out of the question, so the team
reaches for rotary position embedding surgery. RoPE encodes each token's
position as rotation angles drawn from a geometric ladder of frequencies,
and the model has only ever seen the angles generated by relative
distances up to 1024. The RoPELab in this module shows the three standard
options side by side: keep the frequencies and hope for extrapolation,
which leaves the usable similarity range barely past the training
horizon; linear interpolation, which divides every frequency by the
extension factor so the whole kernel stretches by exactly four times but
also distorts every short-range distance the model relies on; and
NTK-aware scaling, which rescales only the low frequencies, barely
touching short-range behavior while guaranteeing coverage of far fewer
dimensions. The team measures exactly these trade-offs - short-range
kernel distortion and the fraction of dimensions whose extended-length
angles stay inside the trained range - then fine-tunes briefly at the
scaled frequencies, because applying interpolation to a model that never
trained with it is a train-test mismatch that hurts short contexts first.
Position-ID hygiene travels with the change: reset positions per document
inside packed sequences and mask across boundaries, or the model computes
nonsense relative distances at every document seam.

Use case 6 - An evaluation harness that separates retrieval from
reasoning. A model reports a perfect needle-in-a-haystack score, yet
customers complain it summarizes contracts incorrectly, and the team needs
to find out why. The harness built in the spirit of this module treats
long-context retrieval and long-context reasoning as different
capabilities and scores them separately. Retrieval is measured with a
needle task: hide a distinctive statement at a controlled depth inside a
long packed context and ask for one of its details, sweeping the depth so
a weakness at far distances shows up as a curve rather than a single
number. Reasoning is measured with tasks that require combining two or
more retrieved facts, such as counting or comparing across sections, where
a model can pass retrieval while failing the combination step. The
failure mode the harness is built to expose is exactly the one the card
names: retrieval succeeds but reasoning fails, which no needle score alone
can reveal. The harness also checks for the packing artifact: if accuracy
dips precisely at document boundaries inside packed training data,
cross-document attention contamination is the likely cause, and the
zero-leak property demonstrated in this module is the fix to verify. Every
evaluation runs at each stage of the context schedule and is reported
together with the schedule, the token budget, and tokens per second, so a
claimed long-context gain can never be quietly bought with many times
more training compute than the baseline it is compared against.

Use case 7 - An on-device assistant with bounded memory. A phone assistant
must remember a morning briefing, a shopping list, and a correction from
an hour ago, but the device can hold neither the weights nor the full
transcript of an all-day conversation. The engineer therefore designs a
hybrid context: a sliding local attention window over the last few
hundred tokens for exact recent recall, plus a fixed-size compressive
summary of everything older, updated once per chunk, mirroring the
SlotMemory in this module. The design questions are quantitative. How many
slots should the summary state have, and what write strength should each
update use? The retention sweep answers the first-order trade-off: gentle
updates keep the morning briefing but blur each new message, aggressive
updates track the conversation but overwrite the briefing, and the
capacity test shows what happens when the number of distinct facts
approaches the slot count. The engineer also plants canary facts at known
depths and measures whether they survive an hour of chatter, which turns a
vague reliability worry into a curve that can be regression-tested on
every release. The honest limits travel with the design: compression loses
exact wording, so tasks that need verbatim recall must stay inside the
local window, and the summary must be re-warmed after topic switches.
What the engineer gains is a hard memory bound: the cost per turn stays
flat no matter how long the day runs.

3. Assumptions
--------------
- Python 3.12, numpy 2.1.3, matplotlib 3.9.2 with the Agg backend; no
  network, CPU only, total runtime far below 60 seconds.
- torch is NOT required. Its import is guarded; when torch is absent the
  RoPE cross-check prints "SKIPPED (torch unavailable)" and everything
  still runs on numpy.
- Interpretations of the card (the card JSON is the source of truth):
  1. SkyLadder, SPLiCe, Infini-attention and PERK are referenced
     conceptually; their published results are NOT reproduced. Every
     number printed by this module comes from the toy simulations defined
     in this file.
  2. The "length curriculum" is curve-simulated: a parametric learning
     curve per relative-distance bin (see CurriculumConfig), not gradient
     training. The perplexity proxy is exp(mean bin loss).
  3. Packing is first-fit-decreasing WITHOUT splitting documents; a
     document longer than the sequence raises ValueError by design.
  4. SlotMemory is a simplified, inspectable analogue of Infini-attention's
     compressed memory (soft slot assignment plus an exponential moving
     average write), not the exact published algorithm.
  5. Simulations use 1024 -> 4096 (the same 4x ratio as the card's 2K ->
     8K workflow) so everything runs instantly on a CPU.
  6. Rotary "similarity" is the expected kernel mean_i cos(delta *
     omega_i); a single random query fluctuates around this mean.
  7. Curriculum evaluation weights relative-distance bins log-uniformly
     (each octave of distance carries equal evaluation mass).
- All synthetic data uses seed 42; reruns are bit-identical.

4. Source Datasets
------------------
All data is synthetic and generated inside this module (license:
"generated by this module, CC0"). No network access, no bundled datasets.
- Document corpus: class SyntheticCorpus.generate(), numpy PCG64 with
  seed 42. 200 documents; lengths lognormal (median 165, sigma 0.55)
  clipped to [8, 500]; topics uniform over 10 groups; tokens uniform over
  the content range [2, 1001] (0 = PAD and 1 = EOS are reserved). Schema:
  Document(doc_id: int, topic: int, tokens: int64[length]); roughly 38k
  content tokens in total.
- Attention demo queries/keys: seeded Gaussian matrices [n, 32] inside
  AttentionLeakMeter (seed 42).
- RoPE: analytic frequencies (no random data); the translation-invariance
  test vector is seeded (seed 42).
- Memory streams: seeded Gaussians (seed 42), 12 chunks x 24 tokens of
  dimension 32, with one distinctive needle fact planted at index 0.

5. Working Code
---------------
- SyntheticCorpus: seeded random-length, topic-labelled documents.
- SequencePacker: first-fit-decreasing packing with EOS separators,
  per-topic structured packing (SPLiCe-style collation), padding
  statistics, and materialization of a packed row into tokens plus
  per-position document ids.
- build_naive_mask / build_packed_mask + AttentionLeakMeter: quantify
  cross-document attention mass under a naive causal mask (the classic
  packing bug) versus the correct block-diagonal mask (leak exactly 0).
- RoPELab: rotary similarity kernel, linear interpolation (position
  scaling), NTK-aware scaling (frequency scaling), usable range, angle
  coverage, short-range distortion, a translation-invariance self-test,
  and a guarded optional torch cross-check.
- CurriculumSimulator: curve-simulated short-to-long schedule comparison
  (short_only / direct_long / curriculum / matched_tokens) with per-stage
  throughput and a transfer-coefficient sensitivity.
- SlotMemory + CompressiveMemoryLab: fixed-size slot summary updated per
  chunk, needle retention curves, a full-attention baseline, and a
  capacity (collision) test.
- Edge cases, all demonstrated in the run: naive packing without boundary
  masking (the leak), missing EOS separators (spurious boundary bigrams),
  position ids continuing versus reset across documents, RoPE
  interpolation applied without retraining (train/test kernel mismatch),
  and compressive memory overwriting still-needed old facts.
  demonstrate_input_validation shows TypeError/ValueError on wrong types,
  empty input and extreme values.
- Exercises are implemented as runnable classes Exercise1Solution,
  Exercise2Solution and Exercise3Solution.

6. ELI5 Code Walkthrough
-------------------------
Run eli5_walkthrough() (called from main): it packs three tiny stories into
one 16-slot lunchbox, prints the divider (mask) grid character by
character, shows the spinning-pointer similarity at growing seat
distances, and reads a fact back from a two-slot notebook before and after
five more pages. Every step is narrated with one short print.

7. Visualization
----------------
Saved next to this module under figures/ (dpi=120, Agg backend):
- figures/MATH032_fig1_padding_waste.png - document-length histogram and
  padding waste with/without packing.
- figures/MATH032_fig2_attention_masks.png - naive causal mask versus the
  block-diagonal per-document mask, with the measured leak.
- figures/MATH032_fig3_rope_scaling.png - rotary similarity versus
  relative distance for raw / linear / NTK-scaled frequencies.
- figures/MATH032_fig4_length_curriculum.png - perplexity proxy of four
  training schedules at standard and long evaluation.
- figures/MATH032_fig5_compress_memory.png - needle retention versus
  chunks streamed for three write strengths plus the full-attention
  baseline.

8. Expected Outcomes
--------------------
Deterministic given seed 42; reruns print identical numbers.
- Scenario 1 (packing, 200 docs, L=512): padding waste without packing
  about 55-70%, greedy packing about 1-8%, structured packing a few points
  above greedy but with about 100% same-topic neighbors (greedy sits near
  chance). Naive-mask cross-document attention mass about 0.2-0.7 on
  average; block-diagonal mask exactly 0.0. Without EOS separators,
  nearly all boundary bigrams are spurious.
- Scenario 2 (RoPE, dim 64, base 10000, 1024 -> 4096): similarity at
  distance 0 is exactly 1.0; translation-invariance error below 1e-8.
  Usable range (last distance with similarity >= 0.10, measured to
  65536): raw in the low thousands; linear equals 4x raw (exact
  stretch); NTK between the two. Angle coverage at 4096: raw 0%, linear
  100%, NTK about 3% (1 of 32 frequency dimensions). Short-range
  distortion over distances 1..128: linear > NTK > 0.
- Scenario 3 (curriculum, curve simulation): expect ppl@1024 ordering
  short_only < curriculum < direct_long; at ppl@4096 short_only is
  clearly worst (untrained far bins carry a penalty) and curriculum beats
  direct_long at matched compute; matched_tokens ties or beats curriculum
  on the long eval but spends about 1.76x the compute. Perplexity proxies
  land roughly in 25-50 with the shipped configuration.
- Scenario 4 (memory): initial retention about 0.3-0.8; curves ordered
  beta=0.9 > beta=0.5 > beta=0.1; beta=0.1 collapses toward 0 within a
  few chunks; the full-attention baseline stays high and flat (about
  0.9). Capacity test: 12 facts retain less than 4 facts in 16 slots.
- Exercise 1 asserts the block-diagonal leak is below 1e-12 (it is
  exactly 0.0). Exercise 2 asserts the linear-interpolation kernel
  stretches by exactly alpha. Exercise 3 asserts retention at beta=0.9
  exceeds beta=0.1.

9. Exercises
------------
- Exercise 1: pack a fresh seeded document stream (60 documents, sequence
  length 256) and PROVE the correct mask gives zero cross-document leak.
  Hint: reuse SyntheticCorpus, SequencePacker.pack_ffd, build_packed_mask
  and AttentionLeakMeter.leakage; average the leak over every packed bin.
- Exercise 2: rebuild the RoPE scaling comparison at extension factor 8
  (1024 -> 8192) instead of 4. Which mode's usable range changes most?
  Hint: RoPELab.scaled_frequencies(mode, alpha) plus usable_range, and
  check the exact stretch property kernel_linear(d) == kernel_raw(d/8).
- Exercise 3: sweep the write strength. Stream 12 chunks for beta in
  (0.95, 0.75, 0.5, 0.25) and report retention after chunk 6 and 12;
  where would you operate a daily-assistant memory? Hint:
  CompressiveMemoryLab.stream(beta) returns retention and baseline arrays.

10. Exercise Solutions
----------------------
Implemented as dataclasses in this same file and executed by main():
- Exercise1Solution: packs a 60-document stream (seed 42, sequence length
  256), averages the leak over every packed bin for both masks, and
  asserts the block-diagonal leak is exactly zero.
- Exercise2Solution: builds the RoPE scaling comparison at extension
  factor 8, reports usable range / coverage / distortion per mode, and
  verifies the exact 8x kernel stretch of linear interpolation.
- Exercise3Solution: streams 12 chunks at two write strengths, reports
  the retention metric against the full-attention baseline, and asserts
  the gentle update retains more of the old fact.
"""

# Module: MATH-032 - Long-Context Training for Small Models.
# .
# Purpose: deterministic, CPU-only educational simulations of sequence
# packing with block-diagonal attention masks, RoPE frequency scaling,
# short-to-long context scheduling, and slot-based compressive memory.

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")  # headless backend, set BEFORE importing pyplot
import matplotlib.pyplot as plt

try:  # torch is OPTIONAL; every use is guarded and never required.
    import torch
    TORCH_AVAILABLE = True
except ImportError:  # torch is not installed in this sandbox
    torch = None
    TORCH_AVAILABLE = False

SEED = 42
FIG_DIR = Path(__file__).resolve().parent / "figures"
PAD_TOKEN, EOS_TOKEN = 0, 1  # reserved ids inside every packed sequence
VOCAB_SIZE = 1002            # content tokens live in [2, 1001]

random.seed(SEED)
np.random.seed(SEED)


def section(title: str) -> None:
    """Print one clearly delimited section header for the run log."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity, the retention metric used by the memory lab."""
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 0.0 else 0.0


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax along one axis."""
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


@dataclass
class Document:
    """One synthetic document: a token array plus its topic group id."""

    doc_id: int
    topic: int
    tokens: np.ndarray

    @property
    def length(self) -> int:
        return int(self.tokens.size)


@dataclass
class PackedBin:
    """One fixed-length training sequence holding several documents."""

    bin_id: int
    doc_ids: list[int]
    used: int          # slots consumed (content + EOS separators)
    capacity: int

    @property
    def padding_waste_pct(self) -> float:
        return 100.0 * (self.capacity - self.used) / self.capacity


class SyntheticCorpus:
    """Seeded synthetic corpus of random-length, topic-labelled documents.

    Lengths are lognormal (most documents short, a long tail), which is the
    realistic case where packing pays off: padding each document to a full
    sequence wastes most of the compute.
    """

    def __init__(self, n_docs: int = 200, median_len: float = 165.0,
                 sigma: float = 0.55, n_topics: int = 10, max_len: int = 500,
                 seed: int = SEED) -> None:
        if not isinstance(n_docs, int) or n_docs < 1:
            raise ValueError(f"n_docs must be a positive int, got {n_docs!r}")
        if max_len < 8:
            raise ValueError(f"max_len must be >= 8, got {max_len}")
        self.n_docs, self.sigma, self.n_topics = n_docs, sigma, n_topics
        self.median_len, self.max_len, self.seed = median_len, max_len, seed

    def generate(self) -> list[Document]:
        """Return the documents; doc_id equals the position in this list."""
        rng = np.random.default_rng(self.seed)
        lengths = rng.lognormal(mean=math.log(self.median_len),
                                sigma=self.sigma, size=self.n_docs)
        lengths = np.clip(np.rint(lengths).astype(int), 8, self.max_len)
        docs: list[Document] = []
        for i, ln in enumerate(lengths):
            topic = int(rng.integers(0, self.n_topics))
            tokens = rng.integers(2, VOCAB_SIZE, size=int(ln))
            docs.append(Document(i, topic, tokens.astype(np.int64)))
        return docs


def build_naive_mask(seq_len: int, causal: bool = True) -> np.ndarray:
    """The BUGGY mask: plain (block-less) causal attention over the row."""
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    m = np.ones((seq_len, seq_len), dtype=bool)
    if causal:
        m = np.tril(m)
    return m


def build_packed_mask(doc_ids: np.ndarray, causal: bool = True) -> np.ndarray:
    """The CORRECT mask: block-diagonal per document inside a packed row.

    Attention may only flow between tokens that belong to the SAME
    document (mask[i, j] True iff doc_ids[i] == doc_ids[j] and j <= i).
    This is the divider that stops one document reading its neighbor.
    """
    d = np.asarray(doc_ids)
    if d.ndim != 1:
        raise TypeError(f"doc_ids must be 1-D, got shape {d.shape}")
    same = d[:, None] == d[None, :]
    if not causal:
        return same
    return same & np.tril(np.ones(d.shape[0], dtype=bool)[None, :].repeat(d.shape[0], axis=0))


class SequencePacker:
    """First-fit-decreasing packing of documents into fixed-length rows.

    Every document costs its length plus one EOS separator slot. Documents
    longer than the sequence raise ValueError: real pipelines split them,
    which is deliberately not simulated here.
    """

    def __init__(self, seq_len: int, eos_sep: bool = True) -> None:
        if isinstance(seq_len, bool) or not isinstance(seq_len, int):
            raise TypeError(f"seq_len must be an int, got {type(seq_len).__name__}")
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}")
        self.seq_len, self.eos_sep = seq_len, eos_sep

    def _cost(self, doc: Document) -> int:
        return doc.length + (1 if self.eos_sep else 0)

    def pack_ffd(self, docs: Sequence[Document]) -> list[PackedBin]:
        """Greedy first-fit-decreasing bin packing over all documents."""
        if len(docs) == 0:
            raise ValueError("no documents to pack: received an empty stream")
        bins: list[PackedBin] = []
        for doc in sorted(docs, key=self._cost, reverse=True):
            cost = self._cost(doc)
            if cost > self.seq_len:
                raise ValueError(
                    f"document {doc.doc_id} needs {cost} slots but the sequence "
                    f"length is {self.seq_len}; real pipelines split long "
                    "documents (not simulated here)")
            for b in bins:  # first fit
                if b.used + cost <= b.capacity:
                    b.doc_ids.append(doc.doc_id)
                    b.used += cost
                    break
            else:          # no bin fits: open a new one
                bins.append(PackedBin(len(bins), [doc.doc_id], cost, self.seq_len))
        return bins

    def pack_structured(self, docs: Sequence[Document]) -> list[PackedBin]:
        """SPLiCe-style structured packing: collate same-topic documents.

        Documents are grouped by topic and each group is packed
        independently, so a row never mixes topics. This costs a little
        extra padding but produces long samples whose content belongs
        together (relevance over raw efficiency).
        """
        groups: dict[int, list[Document]] = {}
        for d in docs:
            groups.setdefault(d.topic, []).append(d)
        bins: list[PackedBin] = []
        for topic in sorted(groups):
            for b in self.pack_ffd(groups[topic]):
                bins.append(PackedBin(len(bins), b.doc_ids, b.used, b.capacity))
        return bins

    def materialize(self, bin_: PackedBin,
                    docs: Sequence[Document]) -> tuple[np.ndarray, np.ndarray]:
        """Lay out one bin: tokens and per-position doc ids (PAD = -1)."""
        tokens = np.full(bin_.capacity, PAD_TOKEN, dtype=np.int64)
        doc_ids = np.full(bin_.capacity, -1, dtype=np.int64)
        pos = 0
        for did in bin_.doc_ids:  # doc_id equals the index into docs
            t = docs[did].tokens
            tokens[pos:pos + t.size] = t
            doc_ids[pos:pos + t.size] = did
            pos += t.size
            if self.eos_sep:
                tokens[pos] = EOS_TOKEN
                doc_ids[pos] = did
                pos += 1
        return tokens, doc_ids

    def padding_stats(self, docs: Sequence[Document],
                      bins_ffd: list[PackedBin],
                      bins_structured: list[PackedBin]) -> dict[str, float]:
        """Padding waste for: no packing vs greedy vs structured."""
        n, cap = len(docs), self.seq_len
        total = sum(d.length for d in docs)
        # Without packing every document gets its own padded row (+1 EOS).
        without = 100.0 * (n * cap - (total + n)) / (n * cap)
        return {
            "n_docs": float(n),
            "total_tokens": float(total),
            "n_bins": float(len(bins_ffd)),
            "waste_without_pct": without,
            "waste_ffd_pct": self._waste(bins_ffd),
            "waste_structured_pct": self._waste(bins_structured),
            "same_topic_ffd_pct": self._same_topic_pct(docs, bins_ffd),
            "same_topic_structured_pct": self._same_topic_pct(docs, bins_structured),
        }

    def _waste(self, bins: list[PackedBin]) -> float:
        if not bins:
            return 0.0
        slots = len(bins) * self.seq_len
        return 100.0 * (slots - sum(b.used for b in bins)) / slots

    def _same_topic_pct(self, docs: Sequence[Document],
                        bins: list[PackedBin]) -> float:
        """Share of neighboring document pairs inside rows sharing a topic."""
        same = total = 0
        for b in bins:
            for i, j in zip(b.doc_ids, b.doc_ids[1:]):
                total += 1
                same += docs[i].topic == docs[j].topic
        return 100.0 * same / total if total else 0.0


def boundary_statistics(docs: Sequence[Document],
                        bins: Sequence[PackedBin]) -> tuple[int, int, tuple[int, int]]:
    """Count spurious last-word-to-first-word pairs at packed boundaries.

    A boundary bigram is spurious when it never occurs INSIDE any real
    document: without EOS separators the packed corpus would teach the
    model transitions that exist nowhere in the data.
    """
    internal: set[tuple[int, int]] = set()
    for d in docs:
        t = d.tokens
        internal.update(zip(t[:-1].tolist(), t[1:].tolist()))
    boundaries = spurious = 0
    example: tuple[int, int] = (-1, -1)
    for b in bins:
        for a, c in zip(b.doc_ids, b.doc_ids[1:]):
            pair = (int(docs[a].tokens[-1]), int(docs[c].tokens[0]))
            boundaries += 1
            if pair not in internal:
                spurious += 1
                if example == (-1, -1):
                    example = pair
    return boundaries, spurious, example


class AttentionLeakMeter:
    """Quantifies cross-document attention mass under a given mask.

    Random queries/keys (seeded) make a toy attention distribution; the
    leak of a query is the probability mass it places on tokens of OTHER
    documents. With the naive causal mask this is large; with the
    block-diagonal mask it is exactly zero.
    """

    def __init__(self, dim: int = 32, seed: int = SEED) -> None:
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        self.dim, self.seed = dim, seed

    def _masked_probs(self, doc_ids: np.ndarray,
                      allowed: np.ndarray) -> np.ndarray:
        n = len(doc_ids)
        rng = np.random.default_rng(self.seed)
        q = rng.normal(size=(n, self.dim))
        k = rng.normal(size=(n, self.dim))
        scores = (q @ k.T) / math.sqrt(self.dim)
        s = np.where(allowed, scores, -np.inf)
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        return p / p.sum(axis=1, keepdims=True)

    def leakage(self, doc_ids: np.ndarray, allowed: np.ndarray) -> float:
        """Average attention mass placed on wrong-document tokens."""
        d = np.asarray(doc_ids)
        p = self._masked_probs(d, allowed)
        foreign = d[None, :] != d[:, None]
        return float((p * foreign).sum(axis=1).mean())

    def worst_query(self, doc_ids: np.ndarray,
                    allowed: np.ndarray) -> tuple[int, float, int]:
        """Return (query pos, its leak, its most-attended foreign token)."""
        d = np.asarray(doc_ids)
        p = self._masked_probs(d, allowed)
        foreign = d[None, :] != d[:, None]
        leak = (p * foreign).sum(axis=1)
        i = int(leak.argmax())
        j = int((p[i] * foreign[i]).argmax())
        return i, float(leak[i]), j


@dataclass
class RoPEConfig:
    """Rotary position embedding experiment parameters."""

    dim: int = 64          # must be even; d/2 frequency pairs
    base: float = 10000.0
    train_len: int = 1024
    target_len: int = 4096
    threshold: float = 0.10  # similarity floor defining the usable range


class RoPELab:
    """Rotary position embedding (RoPE) frequency experiments.

    RoPE splits a d-dim vector into d/2 pairs and rotates pair i of a token
    at position m by the angle m * omega_i, where the frequency basis is
    omega_i = base**(-2i/d). Dot products of two rotated vectors depend
    only on the RELATIVE distance between their tokens, so RoPE is a
    relative position encoding. The expected similarity kernel is
    mean_i cos(delta * omega_i).
    """

    def __init__(self, config: RoPEConfig) -> None:
        if config.dim % 2 != 0:
            raise ValueError(f"RoPE dim must be even, got {config.dim}")
        if config.base <= 1.0:
            raise ValueError(f"RoPE base must be > 1, got {config.base}")
        if config.target_len <= config.train_len:
            raise ValueError("target_len must exceed train_len")
        self.cfg = config
        i = np.arange(config.dim // 2)
        self.freqs = config.base ** (-2.0 * i / config.dim)

    def kernel(self, deltas: np.ndarray,
               freqs: np.ndarray | None = None) -> np.ndarray:
        """Expected rotary similarity at each relative distance."""
        f = self.freqs if freqs is None else np.asarray(freqs, dtype=float)
        d = np.atleast_1d(np.asarray(deltas, dtype=float))
        return np.cos(d[:, None] * f[None, :]).mean(axis=1)

    def scaled_frequencies(self, mode: str, alpha: float) -> np.ndarray:
        """Frequency basis after length-extension scaling.

        raw    : unchanged basis (pure extrapolation beyond train_len).
        linear : every frequency / alpha (position interpolation; the
                 whole kernel stretches by exactly alpha).
        ntk    : new base base * alpha**(dim/(dim-2)) so only LOW
                 frequencies are interpolated (frequency scaling).
        """
        if alpha <= 1.0:
            raise ValueError(f"alpha must be > 1, got {alpha}")
        if mode == "raw":
            return self.freqs.copy()
        if mode == "linear":
            return self.freqs / alpha
        if mode == "ntk":
            new_base = self.cfg.base * alpha ** (self.cfg.dim / (self.cfg.dim - 2))
            i = np.arange(self.cfg.dim // 2)
            return new_base ** (-2.0 * i / self.cfg.dim)
        raise ValueError(f"unknown scaling mode {mode!r} (use raw, linear, ntk)")

    def usable_range(self, max_delta: int, mode: str, alpha: float) -> int:
        """Largest measured distance with similarity still >= threshold."""
        deltas = np.arange(1, max_delta + 1)
        sims = self.kernel(deltas, self.scaled_frequencies(mode, alpha))
        idx = np.where(sims >= self.cfg.threshold)[0]
        return int(deltas[idx[-1]]) if idx.size else 0

    def angle_coverage(self, mode: str, alpha: float) -> float:
        """Share of dims whose target-length angles stay inside training."""
        f2 = self.scaled_frequencies(mode, alpha)
        covered = (f2 * self.cfg.target_len) <= (self.freqs * self.cfg.train_len + 1e-9)
        return float(covered.mean())

    def short_range_distortion(self, mode: str, alpha: float,
                               max_delta: int = 128) -> float:
        """Mean kernel change on SHORT distances (1..max_delta) vs raw."""
        d = np.arange(1, max_delta + 1)
        return float(np.abs(self.kernel(d, self.scaled_frequencies(mode, alpha))
                            - self.kernel(d)).mean())

    @staticmethod
    def apply_rotary(vec: np.ndarray, pos: float,
                     freqs: np.ndarray) -> np.ndarray:
        """Rotate each 2D pair of vec by pos * omega_i (one position)."""
        v = np.asarray(vec, dtype=float).copy()
        theta = pos * np.asarray(freqs, dtype=float)
        x, y = v[0::2], v[1::2]
        out = np.empty_like(v)
        out[0::2] = x * np.cos(theta) - y * np.sin(theta)
        out[1::2] = x * np.sin(theta) + y * np.cos(theta)
        return out

    def translation_invariance_error(self) -> float:
        """RoPE self-test: sim(a, b) must equal sim(a-b, 0) exactly."""
        rng = np.random.default_rng(SEED)
        q = rng.normal(size=self.cfg.dim)
        a, b = 1234, 717
        v1 = float(self.apply_rotary(q, a, self.freqs)
                   @ self.apply_rotary(q, b, self.freqs))
        v2 = float(self.apply_rotary(q, 0, self.freqs)
                   @ self.apply_rotary(q, a - b, self.freqs))
        return abs(v1 - v2)

    def optional_torch_crosscheck(self) -> None:
        """If torch exists, verify our rotation matches torch's math."""
        if not TORCH_AVAILABLE:
            print("  SKIPPED (torch unavailable): RoPE cross-check vs torch not executed")
            return
        torch.manual_seed(SEED)
        q = torch.randn(self.cfg.dim, dtype=torch.float64)
        pos = 2000
        th = torch.tensor(pos * self.freqs, dtype=torch.float64)
        pairs = q.view(-1, 2)
        x, y = pairs[:, 0], pairs[:, 1]
        out = torch.stack([x * torch.cos(th) - y * torch.sin(th),
                           x * torch.sin(th) + y * torch.cos(th)], dim=1).flatten()
        diff = float(np.abs(out.numpy()
                            - self.apply_rotary(q.numpy(), pos, self.freqs)).max())
        print(f"  torch cross-check: max |torch - numpy| = {diff:.2e}")


@dataclass
class CurriculumConfig:
    """Toy parameters of the short-to-long schedule simulation."""

    l_short: int = 1024
    l_long: int = 4096
    compute_budget: float = 4.0e8   # arbitrary compute units
    cost_fixed: float = 1.0          # per-token cost independent of length
    cost_attn: float = 5.0e-4       # per-token cost proportional to length
    short_share: float = 0.75       # share of compute spent at short context
    transfer: float = 0.40          # short-context knowledge transfer rate
    loss_min: float = 1.8           # saturated bin loss (ppl floor e^1.8)
    loss_max: float = 4.5
    e50: float = 30.0               # pair exposure at half the loss gap
    gamma: float = 1.5              # learning-curve steepness
    pair_scale: float = 2.0e-9      # tokens -> bin exposure conversion
    unseen_penalty: float = 1.0     # extra loss for never-trained bins


class CurriculumSimulator:
    """Curve-simulated short-to-long context schedule (SkyLadder-style).

    This is NOT gradient training: each log-spaced relative-distance bin
    has a parametric learning curve driven by how many (query, key) pairs
    the schedule exposed it to, and the perplexity proxy is exp(mean bin
    loss). It makes the cost mechanics of scheduling visible and computable.
    """

    STRATEGIES = ("short_only", "direct_long", "curriculum", "matched_tokens")

    def __init__(self, cfg: CurriculumConfig) -> None:
        for name, v in (("l_short", cfg.l_short), ("l_long", cfg.l_long)):
            if v < 2 or (v & (v - 1)) != 0:
                raise ValueError(f"{name} must be a power of two >= 2, got {v}")
        if cfg.l_long <= cfg.l_short:
            raise ValueError(f"l_long ({cfg.l_long}) must exceed l_short ({cfg.l_short})")
        if not 0.0 < cfg.short_share < 1.0:
            raise ValueError(f"short_share must be in (0, 1), got {cfg.short_share}")
        if cfg.compute_budget <= 0:
            raise ValueError("compute_budget must be positive")
        self.cfg = cfg
        k = int(round(math.log2(cfg.l_long)))
        self.edges = 2.0 ** np.arange(0, k + 1)  # [1, 2, ..., l_long]
        self.widths = self.edges                  # bin i covers (2^i, 2^(i+1)]
        self.uppers = self.edges[1:]              # [2, 4, ..., l_long]

    def per_token_cost(self, length: int) -> float:
        """Attention-aware cost: fixed part plus a part growing with L."""
        return self.cfg.cost_fixed + self.cfg.cost_attn * length

    def phase_plan(self, strategy: str) -> list[tuple[int, float]]:
        """(context length, tokens) for each training phase of a strategy."""
        c = self.cfg
        if strategy not in self.STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; use one of {self.STRATEGIES}")
        if strategy == "short_only":
            return [(c.l_short, c.compute_budget / self.per_token_cost(c.l_short))]
        if strategy == "direct_long":
            return [(c.l_long, c.compute_budget / self.per_token_cost(c.l_long))]
        if strategy == "curriculum":
            return [
                (c.l_short, c.short_share * c.compute_budget / self.per_token_cost(c.l_short)),
                (c.l_long, (1.0 - c.short_share) * c.compute_budget / self.per_token_cost(c.l_long)),
            ]
        tokens = sum(t for _, t in self.phase_plan("curriculum"))
        return [(c.l_long, tokens)]  # same tokens as curriculum, all at long

    def bin_experience(self, plan: list[tuple[int, float]],
                       transfer: float | None = None) -> np.ndarray:
        """Pair exposure per distance bin under a (context, tokens) plan."""
        tr = self.cfg.transfer if transfer is None else transfer
        e = np.zeros(len(self.uppers))
        for i, upper in enumerate(self.uppers):
            seen = sum(t for L, t in plan if L >= upper)
            if seen <= 0.0:
                continue  # this distance was never trained at all
            shorter = sum(t for L, t in plan if L < upper)
            e[i] = self.cfg.pair_scale * self.widths[i] * (seen + tr * shorter)
        return e

    def bin_losses(self, e: np.ndarray) -> np.ndarray:
        """Saturating learning curve; never-trained bins get a penalty."""
        c = self.cfg
        losses = np.full(e.shape, c.loss_max + c.unseen_penalty)
        m = e > 0
        losses[m] = c.loss_min + (c.loss_max - c.loss_min) / (
            1.0 + (e[m] / c.e50) ** c.gamma)
        return losses

    def evaluate(self, plan: list[tuple[int, float]], eval_len: int,
                 transfer: float | None = None) -> float:
        """Perplexity proxy at eval_len (log-uniform bin weights)."""
        losses = self.bin_losses(self.bin_experience(plan, transfer))
        covered = self.uppers <= eval_len
        return float(np.exp(losses[covered].mean()))

    def compute_used(self, plan: list[tuple[int, float]]) -> float:
        return float(sum(t * self.per_token_cost(L) for L, t in plan))

    def summarize(self, strategy: str) -> dict[str, object]:
        plan = self.phase_plan(strategy)
        return {
            "strategy": strategy,
            "tokens": sum(t for _, t in plan),
            "compute": self.compute_used(plan),
            "ppl_short": self.evaluate(plan, self.cfg.l_short),
            "ppl_long": self.evaluate(plan, self.cfg.l_long),
            "plan": plan,
        }


@dataclass
class MemoryConfig:
    """Parameters of the slot-memory needle experiments."""

    n_slots: int = 16
    dim: int = 32
    chunk_size: int = 24
    n_chunks: int = 12
    sharpen: float = 4.0                # attention temperature
    betas: tuple[float, ...] = (0.9, 0.5, 0.1)


class SlotMemory:
    """Fixed-size slot-based compressive memory (Infini-attention analogue).

    State: n_slots key vectors and n_slots value vectors. Writing a chunk
    softly routes each token to slots by key affinity and blends the
    routed content into the slot values with an exponential moving
    average, V <- beta * V + (1 - beta) * routed_content. beta near 1
    preserves old content but blurs new; beta near 0 overwrites old facts
    (fast forgetting). Reading mixes slot values by key affinity. Unlike
    full attention, the state size never grows.
    """

    def __init__(self, n_slots: int, dim: int, beta: float,
                 sharpen: float = 4.0, seed: int = SEED) -> None:
        if isinstance(n_slots, bool) or not isinstance(n_slots, int) or n_slots < 1:
            raise ValueError(f"n_slots must be a positive int, got {n_slots!r}")
        if dim < 2:
            raise ValueError(f"dim must be >= 2, got {dim}")
        if not 0.0 <= beta < 1.0:
            raise ValueError(f"beta must be in [0, 1) (write strength 1-beta), got {beta}")
        if sharpen <= 0:
            raise ValueError(f"sharpen must be > 0, got {sharpen}")
        self.n_slots, self.dim, self.beta, self.sharpen = n_slots, dim, beta, sharpen
        rng = np.random.default_rng(seed)
        k = rng.normal(size=(n_slots, dim))
        self.keys = k / np.linalg.norm(k, axis=1, keepdims=True)
        self.values = np.zeros((n_slots, dim))

    def _affinity(self, chunk_keys: np.ndarray) -> np.ndarray:
        return _softmax(chunk_keys @ self.keys.T * self.sharpen, axis=1)

    def write(self, chunk_keys: np.ndarray, chunk_values: np.ndarray) -> None:
        """Soft-assign the chunk to slots and EMA-blend it in."""
        ck = np.atleast_2d(np.asarray(chunk_keys, dtype=float))
        cv = np.atleast_2d(np.asarray(chunk_values, dtype=float))
        if ck.shape != cv.shape:
            raise ValueError(f"key/value shape mismatch: {ck.shape} vs {cv.shape}")
        a = self._affinity(ck)                    # [chunk, slots]
        mass = a.sum(axis=0) + 1e-8                # [slots]
        new_v = (a.T @ cv) / mass[:, None]
        new_k = (a.T @ ck) / mass[:, None]
        self.values = self.beta * self.values + (1.0 - self.beta) * new_v
        upd = self.beta * self.keys + (1.0 - self.beta) * new_k
        self.keys = upd / (np.linalg.norm(upd, axis=1, keepdims=True) + 1e-12)

    def read(self, query: np.ndarray) -> np.ndarray:
        """Retrieve a value estimate for one query vector."""
        w = _softmax(np.asarray(query, dtype=float) @ self.keys.T * self.sharpen)
        return w @ self.values


class CompressiveMemoryLab:
    """Needle-retention experiments for the fixed-size slot memory."""

    def __init__(self, cfg: MemoryConfig) -> None:
        self.cfg = cfg

    def _make_stream(self, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
        """Unit keys/values for all chunks; needle at index 0 of chunk 0."""
        c = self.cfg
        keys = rng.normal(size=(c.n_chunks * c.chunk_size, c.dim))
        values = rng.normal(size=keys.shape)
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        keys[0] = 2.0 * keys[0]   # distinctive (double-length) needle key
        return keys, values, keys[0], values[0]

    def stream(self, beta: float, seed: int = SEED) -> dict[str, object]:
        """Stream chunks through a slot memory; retention after each chunk.

        The needle (a key fact from far back) is planted in chunk 1; the
        retention metric is the cosine between the memory's answer and the
        needle's true value. The full-attention baseline re-reads every
        streamed token exactly, the way a non-compressed model would.
        """
        c = self.cfg
        rng = np.random.default_rng(seed)
        keys, values, nk, nv = self._make_stream(rng)
        mem = SlotMemory(c.n_slots, c.dim, beta, sharpen=c.sharpen, seed=seed)
        retention, baseline = [], []
        for ch in range(c.n_chunks):
            sl = slice(ch * c.chunk_size, (ch + 1) * c.chunk_size)
            mem.write(keys[sl], values[sl])
            retention.append(_cos(mem.read(nk), nv))
            w = _softmax(nk @ keys[: sl.stop].T * c.sharpen)
            baseline.append(_cos(w @ values[: sl.stop], nv))
        return {"beta": beta, "retention": np.array(retention),
                "baseline": np.array(baseline)}

    def capacity_test(self, n_facts: int, beta: float = 0.5,
                      seed: int = SEED) -> float:
        """Mean final retention when n_facts needles share the memory.

        Once the number of distinct facts approaches the slot count, slots
        collide and old facts are blended away regardless of tuning.
        """
        c = self.cfg
        rng = np.random.default_rng(seed + 1000)
        mem = SlotMemory(c.n_slots, c.dim, beta, sharpen=c.sharpen, seed=seed + 1000)
        needles = []
        for _ in range(n_facts):
            k = rng.normal(size=c.dim)
            k *= 2.0 / np.linalg.norm(k)
            v = rng.normal(size=c.dim)
            needles.append((k, v / np.linalg.norm(v)))
        total = c.n_chunks * c.chunk_size
        keys = rng.normal(size=(total, c.dim))
        values = rng.normal(size=(total, c.dim))
        keys /= np.linalg.norm(keys, axis=1, keepdims=True)
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        for f, (k, v) in enumerate(needles):  # one needle per early chunk
            idx = f * c.chunk_size
            keys[idx], values[idx] = k, v
        for ch in range(c.n_chunks):
            sl = slice(ch * c.chunk_size, (ch + 1) * c.chunk_size)
            mem.write(keys[sl], values[sl])
        return float(np.mean([_cos(mem.read(k), v) for k, v in needles]))


class LongContextScenarios:
    """Runs the four happy-path scenarios plus every card edge case."""

    def run_packing(self) -> dict[str, object]:
        """Packing utilization, the mask, and the cross-document leak."""
        section("Scenario 1 - Packing: utilization, masks, and the leak")
        docs = SyntheticCorpus().generate()
        packer = SequencePacker(512)
        bins_ffd = packer.pack_ffd(docs)
        bins_structured = packer.pack_structured(docs)
        stats = packer.padding_stats(docs, bins_ffd, bins_structured)
        print(f"  corpus: {int(stats['n_docs'])} documents, "
              f"{int(stats['total_tokens'])} content tokens, rows of length 512")
        print(f"  padding waste  w/o packing : {stats['waste_without_pct']:.1f}%"
              "   (every document padded to a full row)")
        print(f"  padding waste  greedy FFD  : {stats['waste_ffd_pct']:.1f}%"
              f"   ({int(stats['n_bins'])} packed rows)")
        print(f"  padding waste  structured : {stats['waste_structured_pct']:.1f}%"
              "   (topic groups, a little worse)")
        print(f"  same-topic neighbors: greedy {stats['same_topic_ffd_pct']:.0f}%"
              f" vs structured {stats['same_topic_structured_pct']:.0f}%")
        # Leak demo on the fullest row; PAD slots are dropped so the leak
        # measures PURELY the cross-document effect.
        demo = max(bins_ffd, key=lambda b: b.used)
        _, doc_ids = packer.materialize(demo, docs)
        d = doc_ids[doc_ids >= 0]
        meter = AttentionLeakMeter(dim=32, seed=SEED)
        leak_naive = meter.leakage(d, build_naive_mask(len(d)))
        leak_blocked = meter.leakage(d, build_packed_mask(d))
        i, worst, j = meter.worst_query(d, build_naive_mask(len(d)))
        print(f"  demo row: {len(demo.doc_ids)} documents, {len(d)} real tokens")
        print(f"  naive (buggy) mask : attention mass on WRONG documents = "
              f"{leak_naive * 100:.1f}% average")
        print(f"  block-diagonal mask : wrong-document mass = "
              f"{leak_blocked * 100:.1f}% (exactly zero)")
        print(f"  worst query: token {i} (doc {d[i]}) sends {worst * 100:.1f}% of "
              f"its attention to foreign text; its top attended token {j} is from "
              f"doc {d[j]}")
        self.edge_missing_eos(docs, bins_ffd)
        self.edge_position_conventions(RoPELab(RoPEConfig()))
        return {"docs": docs, "stats": stats, "demo_doc_ids": d,
                "leak_naive": leak_naive, "leak_blocked": leak_blocked}

    def edge_missing_eos(self, docs: list[Document],
                         bins: list[PackedBin]) -> None:
        """EDGE CASE: forgetting EOS separators at packed boundaries."""
        bnd, spurious, pair = boundary_statistics(docs, bins)
        pct = 100.0 * spurious / max(1, bnd)
        print(f"  EDGE: without EOS separators, {bnd} packed boundaries create "
              f"{spurious} spurious bigrams ({pct:.0f}% never occur inside any "
              f"real document), e.g. token pair {pair}")

    def edge_position_conventions(self, lab: RoPELab) -> None:
        """EDGE CASE: position ids continuing vs reset across documents."""
        k1 = float(lab.kernel(np.array([1.0]))[0])
        k0 = float(lab.kernel(np.array([0.0]))[0])
        print("  EDGE: position ids across documents (doc A of 4, doc B of 3):")
        print(f"    continuous A=0..3, B=4..6: pair (A3, B0) gets distance 1, "
              f"similarity {k1:.3f} - the boundary looks like a normal word "
              "transition")
        print(f"    reset      A=0..3, B=0..2: pair (A3, B0) gets distance 0, "
              f"similarity {k0:.3f} - unrelated tokens look like the SAME "
              "position")
        print("    fix: block-diagonal masking makes either convention safe")

    def run_rope(self) -> dict[str, object]:
        """RoPE frequency scaling: linear interpolation vs NTK-aware."""
        section("Scenario 2 - RoPE frequency scaling for length extension (1024 -> 4096)")
        cfg = RoPEConfig()
        lab = RoPELab(cfg)
        alpha = cfg.target_len / cfg.train_len
        print(f"  dim {cfg.dim}, base {cfg.base:.0f}, extension factor alpha "
              f"= {alpha:.0f}")
        print(f"  self-test translation invariance: max error "
              f"{lab.translation_invariance_error():.2e} (expect < 1e-8)")
        lab.optional_torch_crosscheck()
        print("  mode    usable range (last distance with sim >= 0.10)   "
              "angle coverage  distortion")
        for mode in ("raw", "linear", "ntk"):
            r = lab.usable_range(65536, mode, alpha)
            cov = 100.0 * lab.angle_coverage(mode, alpha)
            dis = lab.short_range_distortion(mode, alpha)
            print(f"  {mode:<7} {r:>8d} tokens                         "
                  f"{cov:11.0f}%  {dis:10.3f}")
        print("  raw    : kernel never stretched; far distances were never trained")
        print("  linear : every frequency / alpha, the kernel stretches exactly 4x")
        print("  ntk    : only low frequencies scaled: tiny short-range change, "
              "less guaranteed coverage")
        self.edge_rope_mismatch(lab)
        return {"lab": lab, "cfg": cfg}

    def edge_rope_mismatch(self, lab: RoPELab) -> None:
        """EDGE CASE: interpolation applied to a never-retrained model."""
        d = np.arange(1, lab.cfg.train_len + 1)
        f = lab.scaled_frequencies("linear", lab.cfg.target_len / lab.cfg.train_len)
        shift = float(np.abs(lab.kernel(d, f) - lab.kernel(d)).mean())
        print(f"  EDGE: swapping in scaled frequencies WITHOUT retraining changes "
              f"the kernel on already-trained distances too (mean |change| "
              f"{shift:.3f} over 1..{lab.cfg.train_len})")
        print("        -> the long phase of the schedule must retrain at the "
              "scaled frequencies (trained-vs-not mismatch)")

    def run_curriculum(self) -> dict[str, object]:
        """Short-to-long scheduling vs direct long at matched compute."""
        section("Scenario 3 - Short-to-long context scheduling (curve simulation)")
        sim = CurriculumSimulator(CurriculumConfig())
        c = sim.cfg
        print(f"  toy budget {c.compute_budget:.1e} compute units; per-token "
              f"cost {c.cost_fixed} + {c.cost_attn} * length")
        print(f"  throughput: {c.l_short} ctx -> {1.0 / sim.per_token_cost(c.l_short):.2f}"
              f" tokens/unit, {c.l_long} ctx -> "
              f"{1.0 / sim.per_token_cost(c.l_long):.2f} tokens/unit "
              f"({sim.per_token_cost(c.l_long) / sim.per_token_cost(c.l_short):.2f}x"
              " cost per token)")
        print("  strategy         tokens    compute   ppl@1024   ppl@4096")
        results = {}
        for s in CurriculumSimulator.STRATEGIES:
            r = sim.summarize(s)
            results[s] = r
            print(f"  {s:<15} {r['tokens'] / 1e6:5.1f}M  {r['compute'] / 1e8:6.2f}e8"
                  f"  {r['ppl_short']:9.2f}  {r['ppl_long']:9.2f}")
        ratio = results["matched_tokens"]["compute"] / results["curriculum"]["compute"]
        print(f"  matched_tokens spends {ratio:.2f}x the compute of curriculum "
              "for the same token count")
        p0 = sim.evaluate(sim.phase_plan("curriculum"), c.l_long, transfer=0.0)
        print(f"  sensitivity: curriculum ppl@{c.l_long} = {p0:.2f} with zero "
              f"transfer vs {results['curriculum']['ppl_long']:.2f} with "
              f"transfer {c.transfer}")
        print("  reading: at matched compute the schedule wins standard AND long "
              "eval; short_only collapses at 4096")
        return {"results": results}

    def run_memory(self) -> dict[str, object]:
        """Compressive memory: bounded state vs full attention."""
        section("Scenario 4 - Compressive memory: bounded state vs full attention")
        cfg = MemoryConfig()
        lab = CompressiveMemoryLab(cfg)
        curves: dict[float, dict[str, object]] = {}
        for beta in cfg.betas:
            res = lab.stream(beta)
            curves[beta] = res
            r, b = res["retention"], res["baseline"]
            print(f"  beta={beta:.1f} (write strength {1 - beta:.1f}): needle "
                  f"retention {r[0]:.2f} -> {r[5]:.2f} -> {r[-1]:.2f} over "
                  f"{len(r)} chunks; full attention {b[-1]:.2f}")
        for nf in (4, 12):
            ret = lab.capacity_test(n_facts=nf)
            print(f"  capacity: {nf} facts in {cfg.n_slots} slots -> mean final "
                  f"retention {ret:.2f}")
        print("  EDGE: overwriting still-needed old facts is the core "
              "compressive-memory limit at small scale")
        return {"curves": curves, "cfg": cfg}


# ----------------------------- visualization ------------------------------

def plot_padding_waste(docs: list[Document], stats: dict[str, float]) -> Path:
    """Figure 1: input document lengths and padding waste per strategy."""
    path = FIG_DIR / "MATH032_fig1_padding_waste.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.0), constrained_layout=True)
    ax1.hist([d.length for d in docs], bins=24, color="#4C72B0", edgecolor="white")
    ax1.axvline(512, color="#C44E52", ls="--", label="sequence length L=512")
    ax1.set(title="Synthetic document lengths (seed 42)",
            xlabel="document length (tokens)", ylabel="documents")
    ax1.legend(fontsize=8)
    labels = ["w/o packing\n(pad each doc)", "greedy packing\n(FFD)",
              "structured packing\n(by topic)"]
    vals = [stats["waste_without_pct"], stats["waste_ffd_pct"],
            stats["waste_structured_pct"]]
    ax2.bar(labels, vals, color=["#C44E52", "#55A868", "#8172B2"])
    for i, v in enumerate(vals):
        ax2.text(i, v + 1.0, f"{v:.1f}%", ha="center", fontsize=9)
    ax2.set(title="Padding waste per collation strategy",
            xlabel="collation strategy", ylabel="padding waste (% of slots)")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


def plot_attention_masks(doc_ids: np.ndarray, leak_naive: float,
                         leak_blocked: float) -> Path:
    """Figure 2: naive causal mask vs block-diagonal packed mask."""
    path = FIG_DIR / "MATH032_fig2_attention_masks.png"
    n = len(doc_ids)
    masks = [build_naive_mask(n), build_packed_mask(doc_ids)]
    titles = [f"Naive causal mask (leak {leak_naive * 100:.1f}%)",
              f"Block-diagonal mask (leak {leak_blocked * 100:.1f}%)"]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), constrained_layout=True)
    for ax, m, t in zip(axes, masks, titles):
        ax.imshow(m.astype(int), cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        ax.set(title=t, xlabel="key position", ylabel="query position")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


def plot_rope_scaling(lab: RoPELab, cfg: RoPEConfig) -> Path:
    """Figure 3: rotary similarity vs relative distance for 3 scalings."""
    path = FIG_DIR / "MATH032_fig3_rope_scaling.png"
    deltas = np.arange(1, 8193)
    alpha = cfg.target_len / cfg.train_len
    fig, ax = plt.subplots(figsize=(8.6, 4.6), constrained_layout=True)
    colors = {"raw": "#C44E52", "linear": "#4C72B0", "ntk": "#55A868"}
    for mode, color in colors.items():
        sims = lab.kernel(deltas, lab.scaled_frequencies(mode, alpha))
        ax.plot(deltas, sims, color=color, label=f"{mode} frequencies")
        idx = np.where(sims >= cfg.threshold)[0]
        if idx.size:  # mark where similarity degrades below the threshold
            ax.plot(deltas[idx[-1]], sims[idx[-1]], "o", color=color, ms=5)
            ax.annotate(f"{deltas[idx[-1]]}", (deltas[idx[-1]], sims[idx[-1]]),
                        textcoords="offset points", xytext=(4, 5),
                        fontsize=8, color=color)
    ax.axvline(cfg.train_len, color="gray", ls=":",
               label=f"training length {cfg.train_len}")
    ax.axhline(cfg.threshold, color="black", ls="--", lw=0.8,
               label=f"similarity threshold {cfg.threshold}")
    ax.set_xscale("log")
    ax.set(title="RoPE rotary similarity vs relative distance (1024 -> 4096)",
           xlabel="relative distance between two tokens (log scale)",
           ylabel="expected rotary similarity")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


def plot_curriculum(results: dict[str, dict[str, object]]) -> Path:
    """Figure 4: perplexity proxy of four schedules at two eval lengths."""
    path = FIG_DIR / "MATH032_fig4_length_curriculum.png"
    order = ["short_only", "direct_long", "curriculum", "matched_tokens"]
    ratio = (results["matched_tokens"]["compute"]
             / results["curriculum"]["compute"])
    labels = ["short only\n(1024)", "direct long\n(4096)",
              "curriculum\n1024 -> 4096", f"matched tokens\n({ratio:.2f}x compute)"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    for ax, key, title in ((ax1, "ppl_short", "Standard eval @1024"),
                           (ax2, "ppl_long", "Long eval @4096")):
        vals = [float(results[s][key]) for s in order]
        ax.bar(labels, vals, color=["#8172B2", "#C44E52", "#55A868", "#CCB974"])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set(title=f"{title} (perplexity proxy, lower is better)",
               xlabel="training strategy", ylabel="perplexity proxy")
        ax.grid(axis="y", alpha=0.3)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


def plot_memory(curves: dict[float, dict[str, object]], n_slots: int) -> Path:
    """Figure 5: needle retention vs chunks streamed for each write strength."""
    path = FIG_DIR / "MATH032_fig5_compress_memory.png"
    first = next(iter(curves.values()))
    x = np.arange(1, len(first["retention"]) + 1)
    fig, ax = plt.subplots(figsize=(8.2, 4.4), constrained_layout=True)
    for beta, c in curves.items():
        ax.plot(x, c["retention"], marker="o", ms=4,
                label=f"slot memory, beta={beta:.1f}")
    ax.plot(x, first["baseline"], "k--", label="full attention (exact recall)")
    ax.set(title=f"Needle retention vs chunks streamed ({n_slots} slots)",
           xlabel="chunks streamed (needle planted in chunk 1)",
           ylabel="retention (cosine to needle value)")
    ax.set_ylim(-0.2, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


def eli5_walkthrough() -> None:
    """Narrate packing, masking, rotary positions and memory for a child."""
    section("ELI5 walkthrough (spoken to a 5-year-old)")
    print("  1) PACKING: three tiny stories, one lunchbox with 16 squares.")
    docs = [Document(0, 0, np.array([11, 12, 13, 14, 15])),
            Document(1, 1, np.array([21, 22, 23])),
            Document(2, 0, np.array([31, 32, 33, 34]))]
    packer = SequencePacker(seq_len=16, eos_sep=True)
    bins = packer.pack_ffd(docs)
    _, doc_ids = packer.materialize(bins[0], docs)
    letters = {0: "A", 1: "B", 2: "C"}
    row = "".join(letters.get(int(x), ".") for x in doc_ids)
    print("     story lengths:", [d.length for d in docs], "-> one packed row:")
    print(f"     [{row}]")
    print("     Letters are story pieces, '.' is wasted space. Without packing "
          "we would need 3 lunchboxes.")
    print("  2) THE DIVIDER (mask): stories sharing a box must not peek at "
          "each other.")
    d = doc_ids[doc_ids >= 0]
    mask = build_packed_mask(d)
    print("     Who may look at whom (# = yes, . = no):")
    for i in range(len(d)):
        print("      " + "".join("#" if mask[i, j] else "." for j in range(len(d))))
    print("     The B row only ever sees B. No story copies from its neighbor. "
          "That is the whole bug fixed.")
    print("  3) SPINNING SEATS (RoPE): every word sits on a seat with a "
          "spinning pointer.")
    lab = RoPELab(RoPEConfig())
    for dist in (1, 8, 64, 512, 4096):
        s = float(lab.kernel(np.array([float(dist)]))[0])
        print(f"     two words {dist:>4d} seats apart -> similarity {s:+.2f}")
    print("     Close seats point the same way, so words can see each other. "
          "Far seats spin apart.")
    print("     To add MORE seats we slow the spinning (frequency scaling) so "
          "far seats still match a little.")
    print("  4) THE NOTEBOOK (compressive memory): keep a 2-slot notebook "
          "instead of every page.")
    mem = SlotMemory(n_slots=2, dim=8, beta=0.9, sharpen=4.0, seed=SEED)
    rng = np.random.default_rng(SEED)
    k = rng.normal(size=8)
    k = 2.0 * k / np.linalg.norm(k)
    v = rng.normal(size=8)
    v = v / np.linalg.norm(v)
    ck = rng.normal(size=(4, 8))
    ck /= np.linalg.norm(ck, axis=1, keepdims=True)
    cv = rng.normal(size=(4, 8))
    cv /= np.linalg.norm(cv, axis=1, keepdims=True)
    ck[0], cv[0] = k, v      # the important fact lives on the first page
    mem.write(ck, cv)
    first = _cos(mem.read(k), v)
    for _ in range(5):
        ck = rng.normal(size=(4, 8))
        ck /= np.linalg.norm(ck, axis=1, keepdims=True)
        cv = rng.normal(size=(4, 8))
        cv /= np.linalg.norm(cv, axis=1, keepdims=True)
        mem.write(ck, cv)
    later = _cos(mem.read(k), v)
    print(f"     the fact is remembered {first:.2f} right away, but only "
          f"{later:.2f} after 5 more pages.")
    print("     A notebook never grows, but it slowly forgets. Full attention "
          "never forgets, but never stops growing.")


def demonstrate_input_validation() -> None:
    """Show the informative errors raised for wrong types and extremes."""
    section("Input validation (each error below is caught on purpose)")
    checks: list[tuple[str, Callable[[], object]]] = [
        ("SequencePacker(seq_len=0)", lambda: SequencePacker(0)),
        ("SequencePacker(seq_len='512')", lambda: SequencePacker("512")),
        ("build_packed_mask on a 2-D array",
         lambda: build_packed_mask(np.zeros((2, 2), dtype=int))),
        ("SlotMemory(beta=1.2)", lambda: SlotMemory(4, 8, 1.2)),
        ("RoPELab(dim=63)", lambda: RoPELab(RoPEConfig(dim=63))),
        ("CurriculumSimulator(l_long=512 < l_short)",
         lambda: CurriculumSimulator(CurriculumConfig(l_long=512))),
        ("pack_ffd([])", lambda: SequencePacker(512).pack_ffd([])),
    ]
    for label, fn in checks:
        try:
            fn()
            print(f"  {label}: NO ERROR (unexpected)")
        except (TypeError, ValueError) as exc:
            print(f"  {label}: caught {type(exc).__name__}: {exc}")


@dataclass
class Exercise1Solution:
    """Pack a document stream and verify zero leak with the correct mask."""

    n_docs: int = 60
    seq_len: int = 256
    seed: int = SEED

    def run(self) -> dict[str, float]:
        corpus = SyntheticCorpus(n_docs=self.n_docs, median_len=70.0,
                                 sigma=0.6, max_len=200, seed=self.seed)
        docs = corpus.generate()
        packer = SequencePacker(self.seq_len)
        bins = packer.pack_ffd(docs)
        meter = AttentionLeakMeter(dim=32, seed=self.seed)
        leaks_naive, leaks_blocked = [], []
        for b in bins:
            _, doc_ids = packer.materialize(b, docs)
            d = doc_ids[doc_ids >= 0]
            leaks_naive.append(meter.leakage(d, build_naive_mask(len(d))))
            leaks_blocked.append(meter.leakage(d, build_packed_mask(d)))
        assert max(leaks_blocked) < 1e-12, "block-diagonal mask must leak 0"
        print(f"  {len(bins)} packed rows; average naive leak "
              f"{np.mean(leaks_naive) * 100:.1f}%, worst naive leak "
              f"{max(leaks_naive) * 100:.1f}%, max block-diagonal leak "
              f"{max(leaks_blocked):.1e} (exactly zero: PASS)")
        return {"avg_naive": float(np.mean(leaks_naive)),
                "max_blocked": float(max(leaks_blocked))}


@dataclass
class Exercise2Solution:
    """RoPE scaling comparison at extension factor 8 (1024 -> 8192)."""

    alpha: float = 8.0
    max_delta: int = 65536

    def run(self) -> dict[str, int]:
        lab = RoPELab(RoPEConfig())
        print("  mode    usable range  coverage  distortion")
        out: dict[str, int] = {}
        for mode in ("raw", "linear", "ntk"):
            r = lab.usable_range(self.max_delta, mode, self.alpha)
            cov = 100.0 * lab.angle_coverage(mode, self.alpha)
            dis = lab.short_range_distortion(mode, self.alpha)
            out[mode] = r
            print(f"  {mode:<7} {r:>8d}        {cov:5.0f}%      {dis:.3f}")
        a = float(lab.kernel(np.array([2000.0]),
                             lab.scaled_frequencies("linear", self.alpha))[0])
        b = float(lab.kernel(np.array([250.0]))[0])
        assert abs(a - b) < 1e-12, "linear interpolation stretches by exactly alpha"
        print(f"  verified: linear kernel(2000) == raw kernel(250) = {a:.6f}; "
              f"the kernel stretches by exactly {self.alpha:.0f}x")
        return out


@dataclass
class Exercise3Solution:
    """Compressive-memory update demo with a retention metric."""

    betas: tuple[float, ...] = (0.9, 0.1)
    n_chunks: int = 12

    def run(self) -> dict[float, float]:
        lab = CompressiveMemoryLab(
            MemoryConfig(betas=self.betas, n_chunks=self.n_chunks))
        out: dict[float, float] = {}
        for beta in self.betas:
            res = lab.stream(beta)
            final = float(res["retention"][-1])
            base = float(res["baseline"][-1])
            out[beta] = final
            print(f"  beta={beta:.1f}: retention after {self.n_chunks} chunks "
                  f"= {final:.3f} (full attention: {base:.3f})")
        assert out[self.betas[0]] > out[self.betas[1]], \
            "the gentler update must retain more of the old fact"
        print("  conclusion: the write strength trades new-content tracking "
              "against old-fact retention")
        return out


def main() -> None:
    """Run all scenarios, the ELI5 walkthrough, exercises and figures."""
    random.seed(SEED)
    np.random.seed(SEED)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    section("MATH-032: Long-Context Training for Small Models - scheduling, "
            "packing, compressive memory")
    print("  All data is synthetic (seed 42). Every number below is computed "
          "by this run.")

    scenarios = LongContextScenarios()
    res1 = scenarios.run_packing()
    fig1 = plot_padding_waste(res1["docs"], res1["stats"])
    fig2 = plot_attention_masks(res1["demo_doc_ids"], res1["leak_naive"],
                                res1["leak_blocked"])

    res2 = scenarios.run_rope()
    fig3 = plot_rope_scaling(res2["lab"], res2["cfg"])

    res3 = scenarios.run_curriculum()
    fig4 = plot_curriculum(res3["results"])

    res4 = scenarios.run_memory()
    fig5 = plot_memory(res4["curves"], res4["cfg"].n_slots)

    demonstrate_input_validation()
    eli5_walkthrough()

    section("Exercise solutions")
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()

    section("Figures saved")
    for p in (fig1, fig2, fig3, fig4, fig5):
        print(f"  {p}")


if __name__ == "__main__":
    main()
