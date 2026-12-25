"""
MATH-031 - Tokenizer Frontiers: Beyond BPE, Byte-Level Models, and Adaptive Tokenization
=========================================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained, CPU-only learning module for card MATH-031 of a 37-card AI
curriculum. It builds four tokenizer families from scratch (word-level with UNK,
character BPE, byte-level BPE, unigram LM with Viterbi), adds an entropy-based
byte-patch simulation and an adaptive vocabulary-extension demo, then compares
them with the card's metrics: fertility, compression, unknown-token rate,
round-trip consistency, and a tiny downstream model at a fixed budget.

1. Concept Summary (ELI5)
-------------------------
Imagine turning sentences into LEGO bricks for a computer. A word-level
tokenizer keeps only whole words it has seen before, so any new word becomes
one blank brick. Byte-pair encoding (BPE) glues frequent letter pairs into
bigger bricks until common words fit in a few pieces. A byte-level tokenizer
goes further: its bricks are the 256 possible bytes, so ANY text - emoji,
Chinese, code - can be built and a blank brick is impossible. A unigram
tokenizer treats cutting words like slicing cake: it keeps the vocabulary whose
pieces make the training text most probable, and finds the best cut with a
dynamic-programming search called Viterbi. Finally, the frontier ideas:
patches of bytes glued where the next byte is predictable (entropy), and
vocabularies that adapt when a new domain arrives.

2. Use Cases
------------
Use case 1 - Choosing a tokenizer for a multilingual corpus.
When a team trains a small language model on text that mixes English,
accented Latin, Cyrillic, and a little Arabic, the tokenizer choice decides how
much meaning fits into each fixed-length sequence. This module's TokenizerLab
runs the card's full selection workflow on synthetic data: prepare samples per
domain, encode them with every candidate, and print a comparison table with
fertility (tokens per word), compression (bytes per token), unknown-token rate,
and vocabulary utilization. On the held-out multilingual lines the word-level
tokenizer emits an unknown-token storm because unseen words collapse into a
single blank symbol, character-level BPE shatters the Greek, Devanagari, and
CJK letters it never saw, and byte-level BPE never fails because its bricks
are the 256 possible bytes. Every number the lab prints is computed live from
seed-42 data, so the same table can be attached to a design document and
reproduced after any change. The recommended follow-through, matching the
card's best practices, is to keep byte fallback enabled, shortlist two
candidates, and compare held-out loss at a fixed budget with the TinyBigramLM
proxy before committing to one tokenizer. Exercise 1 walks this path end to
end, and the same harness generalizes to your own domains by swapping out the
corpus builder.

Use case 2 - Byte-level fallback for production robustness.
Production systems meet inputs their training corpus never anticipated: a user
pastes a flag emoji, an emoji family joined by zero-width joiners, or a word
in a script the tokenizer's alphabet never included. The card's byte-level
fallback method is the standard defense, and this module implements it twice:
as byte-level BPE, whose base alphabet is all 256 bytes from the start, and as
a byte-fallback flag on the unigram tokenizer that spells any unknown
character as literal byte pieces. The round-trip check then verifies the
property that actually matters: decode(encode(x)) == x for emoji, accents,
kanji, tabs, and mixed newline runs, printing a pass or fail per string so a
regression is caught before users see replacement characters. The second half
of the card's method is measuring the sequence-length penalty: on the
multilingual test lines, byte fallback converts one rare word into several
byte tokens, and the lab quantifies exactly how much fertility and
compression pay for the guarantee. That trade - robustness in exchange for
longer sequences - is exactly the limitation the card lists, so the module
prints both sides: a zero unknown-token rate and the measured bytes-per-token
drop. Keep fallback enabled unless profiling shows the length penalty hurts;
the report tells you the size of the penalty you are accepting.

Use case 3 - Diagnosing over-fragmentation and long sequences.
Long sequences are expensive twice over: attention cost grows with sequence
length, and short tokens waste model capacity. This module shows how to
diagnose over-fragmentation before it becomes a training bill. The metrics
harness computes fertility, the average number of tokens per word, for every
tokenizer on every domain of the synthetic corpus. Rare-script words
illustrate the failure mode vividly: one CJK word expands into a dozen byte
tokens for a byte-level tokenizer because each Chinese character costs three
UTF-8 bytes, while an English word typically costs one or two tokens. The
token-length distribution figure makes the same point graphically: a
tokenizer tuned to English concentrates mass on long pieces, while on the
multilingual slice the histogram shifts toward length-one tokens, the
signature of over-fragmentation. Once the diagnosis lands, the module
demonstrates the two standard remedies from the card: extend the vocabulary
with merges learned on the affected domain (the adaptive extension demo), or
group digits deliberately so numbers stop fragmenting randomly. Reprinting
the metrics table after the fix quantifies the recovery in fertility and
compression. The same loop - measure, localize the domain that fragments,
adapt, remeasure - is the diagnostic workflow the card recommends, and
because every number here is computed live from seed-42 data, the whole audit
is reproducible and cheap enough to run inside continuous integration.

Use case 4 - Tokenizing a code-heavy corpus.
Source code breaks naive tokenizers in ways prose never does: indentation
carries meaning, operators cluster, and identifiers mix letters with digits
and underscores. This module trains every candidate on a synthetic
Python-flavored slice and reports what happens. A word-level tokenizer drops
whitespace entirely, so decode(encode(x)) does not equal x, and the model
would never see the difference between a top-level statement and a nested
one. Byte-level BPE, by contrast, learns merges for the whitespace runs that
actually occur, so a four-space indent or a newline-plus-indent becomes one
predictable token; the printed merge list shows exactly which indentation runs
got glued together. The edge-case scenario encodes an indented code sample
under each tokenizer, prints the token counts side by side, and verifies the
round trip, so you can see the price of each design instead of guessing. The
card's guidance for code-heavy corpora follows directly: prefer byte-level
bases, keep whitespace pre-tokens intact rather than stripping them, and
measure fertility on the code domain specifically, because an English-tuned
vocabulary quietly fragments operators into single-character tokens. When a
new language or framework enters the corpus later, rerun the lab; the adaptive
extension demo shows how to absorb the new tokens without retraining from
scratch, along with the checkpoint warning that vocabulary changes invalidate
old embeddings.

Use case 5 - Consistent number tokenization for finance and science.
Anyone who has watched a language model miscount digits should look at
tokenization first. Because BPE merges whatever digit pairs happen to be
frequent in the corpus, "2024" can split as 20+24 while "2025" splits as
2+0+2+5, and the model inherits no consistent notion of place value across
magnitudes. Exercise 2 demonstrates the inconsistency concretely: it scans
thousands of numbers under a byte-BPE tokenizer trained on the module's
corpus, groups them by how many tokens each costs, and prints real pairs of
same-length numbers that tokenize differently. The fix demonstrated alongside
is the one production tokenizers adopted: pre-split every digit run into
groups of at most three digits, right-aligned, so "1234" always becomes
1|234 and "12345" becomes 12|345 no matter which digits surround it. After
retraining with digit grouping enabled, the same scan shows uniform group
boundaries, every token boundary falls inside a group, and the round trip
still holds for every number checked. The exercise also reports average
tokens per number before and after the fix, which is the number a project
owner cares about: consistent internal structure for arithmetic, at a small,
measured cost in tokens. The pattern generalizes: whenever a domain has
internal structure - dates, hexadecimal literals, units - encode the structure
into the pre-tokenizer instead of hoping merges discover it.

Use case 6 - Small-scale experiments with byte-level and entropy-patch models.
Research frontiers treat tokenization as part of the model rather than
preprocessing. The card names two directions: byte-level language models with
learnable tokenization such as FlexiTokens, and Pagnoni et al.'s
tokenization-free architecture, whose variable-length byte patches are defined
dynamically by entropy. This module gives both ideas a CPU-safe,
dependency-free prototype you can read in one sitting. The
EntropyPatchTokenizer estimates, from training bytes alone, how predictable
each next byte is given the previous one (bigram conditional entropy), then
glues bytes across low-entropy junctions into patches and cuts boundaries
where the next byte would be surprising - the same intuition the paper uses,
deliberately simplified to a bigram table so every step stays inspectable.
The compression-versus-vocabulary figure plots this rule against character
BPE, byte BPE, and the unigram LM at matched vocabulary sizes, so you can see
where each family sits on the efficiency frontier. Because the whole
experiment runs in seconds on two CPU cores with seed 42, the next questions
are cheap to ask: what happens to patch boundaries on the multilingual slice,
and does lower tokenizer entropy actually track better downstream
bits-per-byte in the TinyBigramLM comparison? The module prints both
measurements so the correlation the card claims - lower entropy, better
compression, better downstream results - can be checked on real numbers
instead of assumed.

Use case 7 - Tokenizer governance and benchmarking before training.
The card's best practices read like release management for tokenizers: report
fertility, compression, and round-trip accuracy per domain; freeze the
tokenizer and its hash with every checkpoint; and train a downstream model
with each candidate before deciding. This module turns those practices into a
runnable checklist. The lab prints the per-domain metrics table that belongs
in a design document, the round-trip results that belong in a regression
test, and a downstream comparison at a fixed byte budget, normalized to bits
per byte so tokenizers with different vocabulary sizes are compared on the
same scale - directly addressing the card's pitfall of comparing losses
across tokenizers while ignoring sequence length. The adaptive extension demo
deliberately breaks a rule to teach it: after extending the merge list for a
new domain, it reprints the metrics and then the reminder that every
checkpoint trained with the old vocabulary is now invalid, because token ids
no longer mean the same thing. The closing summary consolidates the decision
rules: enable byte fallback, measure before and after any change, and never
change tokenizers mid-project without retraining or re-embedding. Because the
module is deterministic under seed 42, teams can diff the printed reports
across tokenizer versions and catch silent drift the way they diff any other
artifact. Treat the tokenizer as an API with a version and a contract, and
the whole failure class - silent vocabulary drift, unmeasured fertility
regressions - leaves the project's risk list.

3. Assumptions
--------------
- Python 3.12.16 on a CPU-only Linux sandbox; numpy 2.1.3, pandas 2.2.3,
  matplotlib 3.9.2 (Agg backend, headless). No network access at run time.
- torch is NOT installed here: the optional neural demo (maybe_torch_demo) is
  guarded with try/except ImportError and prints "SKIPPED (torch
  unavailable)". The required downstream comparison uses the numpy
  TinyBigramLM proxy instead.
- Hugging Face tokenizers and SentencePiece are not used; all tokenizer
  families are faithful small-scale pure-Python reimplementations.
- Metric definitions (interpretation of the card's words): fertility = tokens
  emitted for word pre-tokens divided by the number of word pre-tokens;
  compression = UTF-8 bytes of the text divided by all emitted tokens;
  unknown rate = UNK tokens divided by all tokens; vocabulary utilization =
  distinct test tokens found in the vocabulary divided by vocabulary size.
- "Fixed token budget" is implemented as a fixed 4,000-byte training-text
  budget so every tokenizer's tiny model sees exactly the same text.
- The entropy-patch tokenizer is a deliberately simplified simulation
  (bigram conditional entropy threshold), not a reproduction of Pagnoni et
  al. (2025); it is deterministic and documented as an educational toy.
- Multilingual/emoji lines are fixed literal strings (real code points are
  required); test-only scripts (Greek, Arabic, Devanagari, CJK, emoji) never
  appear in training, which is what makes the unknown-token experiments
  meaningful. Everything else is template-generated with random.Random(42)
  (train) and random.Random(43) (test).
- Word-level decode joins tokens with single spaces by design, so its round
  trip is expected to FAIL on unusual spacing or unknown words; that loss is
  the lesson, not a bug.

4. Source Datasets
------------------
- Name: tokfront-mixed-v1. Origin: synthetic, generated by this module with
  random.Random(42) for the train split and random.Random(43) for the test
  split (numpy seeded with 42 as well). License: "generated by this module,
  CC0". Schema: list of (domain, text) tuples; domains: english, code,
  numbers, multilingual. Size: ~208 train lines (~7 KB) and ~76 test lines
  (~3 KB); exact counts are printed by main(). Generation code location:
  build_corpus() in this file; the multilingual constants are module-level
  literals. Test English uses held-out adjectives so word-level UNK on
  English is small but nonzero, and the test multilingual subset adds
  scripts never seen at train time.

5. Working Code
---------------
- CorpusBundle / build_corpus: synthetic mixed-domain corpus (seed 42).
- BaseTokenizer: shared interface plus the metrics suite and round-trip
  check (DRY); WordLevelTokenizer (UNK on unseen words), BPETokenizer
  (character or byte base alphabet, iterative merge learning, digit-group
  option, adaptive extend_merges), UnigramLMTokenizer (seed from frequent
  substrings, EM re-estimation, pruning, Viterbi and greedy segmentation,
  byte fallback), EntropyPatchTokenizer (entropy-threshold byte patches).
- TokenizerLab: happy path - trains all families, prints the metrics tables,
  round-trip report, downstream bits-per-byte at a fixed budget, and the
  adaptive extension demo.
- EdgeCases: rare scripts (UNK storm vs never-UNK), number splits, NFC vs
  NFD byte streams, code with whitespace, greedy vs Viterbi sample.
- Input validation: pretokenize and metrics raise TypeError on non-str;
  trainers raise ValueError for invalid vocab sizes and thresholds;
  segment_pretoken validates the mode; TinyBigramLM.fit requires 2+ tokens.
- Edge inputs handled: empty strings, whitespace-only strings, emoji with
  zero-width joiners, combining accents (NFD), CJK, RTL, and digit runs.

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): a four-word toy corpus narrates word-level guest
lists, live BPE merge learning, byte bricks, unigram cake slicing with the
toy vocabulary, and entropy gluing, all in plain language.

7. Visualization
-----------------
- figures/MATH031_fig1_corpus_overview.png - corpus bytes per domain/split
  plus distinct-word pressure per domain (the input).
- figures/MATH031_fig2_compression_vs_vocab.png - compression (bytes per
  token) vs vocabulary size curves per algorithm family (the outcome).
- figures/MATH031_fig3_token_length_dist.png - token piece length
  distributions per tokenizer on the test corpus (the outcome).

8. Expected Outcomes
-------------------
All outputs are deterministic (seed 42): rerunning gives identical values.
- The metrics tables print vocab size, token count, bytes/token, fertility,
  unknown rate, and vocabulary utilization per tokenizer. Byte-level BPE and
  unigram+fallback show unknown rate exactly 0.0 everywhere; word-level shows
  unknown rate > 0 on the multilingual subset; character BPE shows unknown
  rate > 0 there too.
- Round-trip on tricky strings: byte-level BPE, unigram+fallback, and
  entropy patches pass 12/12 (including the empty string); word-level fails
  on UNK/spacing; character BPE fails only on strings with unseen characters.
- NFC vs NFD: same visible word, different byte streams (5 vs 6 bytes for
  "cafe" + accent) and different token counts; both still round-trip.
- Numbers: before the fix, same-length numbers can cost different token
  counts (the scan prints real pairs); after digit grouping, 100% of
  4-digit numbers split only at group boundaries and all round-trip.
- Viterbi total log-likelihood >= greedy total (equal only where they agree);
  the toy vocabulary shows greedy picking "abc" (0.05) over the better
  "ab"+"c" (0.0625).
- Approximate magnitudes (computed live): bytes/token roughly 1-6 depending
  on family; English fertility near 1.0-1.6; multilingual fertility up to ~10
  for byte-level families. Runtime is well under 120 s on 2 CPU cores.

9. Exercises
------------
Exercise 1 - Metric shootout. Train word-level, character BPE, byte-level
BPE, and unigram (with byte fallback) on the synthetic corpus; print the
metrics table on the held-out test split and on the multilingual subset, and
count round-trip passes on the tricky strings. Hint: use
train_all_tokenizers(families=...) plus BaseTokenizer.metrics, and read the
unknown-rate column against the compression column before declaring a winner.
Exercise 2 - Number inconsistency. Find same-magnitude numbers that tokenize
differently under byte-BPE, then fix it with digit-group pre-splitting and
prove the fix. Hint: scan numbers and group them by token count; after
retraining with digit_groups=True, check that every token boundary falls on a
group boundary (cumulative-length sets work well).
Exercise 3 - Greedy vs Viterbi. Under the trained unigram model, compare
greedy longest-match with Viterbi segmentation: total log-likelihood and
fertility on the test corpus, plus a toy vocabulary where greedy is provably
suboptimal. Hint: Viterbi maximizes the sum by construction, so its total
can never be lower; find a pre-token where the two disagree and print both
segmentations.

10. Exercise Solutions
----------------------
Implemented as runnable classes in this same file (per the curriculum
request): Exercise1Solution (metric shootout + round-trip + multilingual
subset), Exercise2Solution (number inconsistency, digit-group fix, boundary
consistency proof, round-trip proof), Exercise3Solution (toy vocabulary, corpus
totals, fertility and gap). main() executes all three after the scenarios.
"""

# MATH-031 - Tokenizer Frontiers: Beyond BPE, Byte-Level Models, and Adaptive
# Tokenization. . Educational simulation
# for the 37-card AI curriculum: CPU-only, offline, deterministic (seed 42).

from __future__ import annotations

import math
import random
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")  # headless backend: never call plt.show()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEED = 42
FIG_DIR = Path(__file__).resolve().parent / "figures"
random.seed(SEED)
np.random.seed(SEED)

PRETOK_RE = re.compile(r"\s+|\w+|[^\w\s]+")
WORD_RE = re.compile(r"\w+")
BYTE_PIECE_RE = re.compile(r"^<0x([0-9A-F]{2})>$")
FALLBACK_LL = math.log(1e-6)  # fixed penalty for byte-fallback / UNK pieces
# Toy vocabulary shared by the ELI5 walkthrough and Exercise 3 (DRY):
# greedy picks "abc" (0.05) even though "ab"+"c" (0.0625) is more probable.
TOY_UNIGRAM_PROBS: dict[str, float] = {
    "a": 0.35, "b": 0.05, "c": 0.25, "ab": 0.25, "bc": 0.05, "abc": 0.05,
}


def section(title: str) -> None:
    """Print a loud section header so long console output stays readable."""
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def fmt4(value: float) -> str:
    """Format table floats to 4 decimals."""
    return f"{value:.4f}"


def save_fig(fig: plt.Figure, filename: str) -> Path:
    """Save a figure into figures/ at dpi=120, print the path, close it."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"[figure] saved: {path}")
    return path


def pretokenize(text: str) -> list[str]:
    """Split text into pre-tokens: whitespace runs, word runs, punct runs."""
    if not isinstance(text, str):
        raise TypeError(f"pretokenize expects str, got {type(text).__name__}")
    return PRETOK_RE.findall(text)


def is_word_pretoken(pretoken: str) -> bool:
    """True when the pre-token is a word run (letters/digits/underscore)."""
    return WORD_RE.fullmatch(pretoken) is not None


def digit_grouped_parts(pretoken: str) -> list[str]:
    """Split digit runs into right-aligned groups of at most 3 digits.

    This is the standard production fix for inconsistent number splitting:
    "1234" -> ["1", "234"], "12345" -> ["12", "345"], "999" -> ["999"].
    """
    out: list[str] = []
    for run in re.findall(r"\d+|\D+", pretoken):
        if run.isdigit():
            first = len(run) % 3 or 3
            out.append(run[:first])
            out.extend(run[i:i + 3] for i in range(first, len(run), 3))
        else:
            out.append(run)
    return out


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable-character table (every byte = ONE char)."""
    bs = (list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


BYTE_TO_UNI = bytes_to_unicode()
UNI_TO_BYTE = {v: k for k, v in BYTE_TO_UNI.items()}


def mapped_to_bytes(piece: str) -> bytes:
    """Invert the GPT-2 table for a piece made of mapped characters."""
    return bytes(UNI_TO_BYTE[ch] for ch in piece)


def to_units(part: str, byte_level: bool) -> list[str]:
    """Base units for one pre-token part: mapped bytes, or plain characters."""
    if byte_level:
        return [BYTE_TO_UNI[b] for b in part.encode("utf-8")]
    return list(part)


def byte_pieces(char: str) -> list[str]:
    """SentencePiece-style byte fallback: one <0xNN> piece per UTF-8 byte."""
    return [f"<0x{b:02X}>" for b in char.encode("utf-8")]


def decode_mapped(tokens: Iterable[str]) -> str:
    """Decode mapped-character pieces back to text via raw bytes."""
    bs = bytearray()
    for t in tokens:
        try:
            bs.extend(mapped_to_bytes(t))
        except KeyError:  # e.g. a literal "<unk>" piece has no mapping
            bs.extend(t.encode("utf-8"))
    return bs.decode("utf-8", errors="replace")


def learn_bpe_merges(seqs: Counter, n_merges: int) -> list[tuple[str, str]]:
    """Classic BPE training: repeatedly merge the most frequent unit pair.

    Ties break deterministically on the lexicographically larger pair.
    """
    merges: list[tuple[str, str]] = []
    for _ in range(n_merges):
        pairs: Counter = Counter()
        for seq, c in seqs.items():
            for i in range(len(seq) - 1):
                pairs[(seq[i], seq[i + 1])] += c
        if not pairs:
            break
        pair, count = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        if count < 2:  # merging a pair seen once cannot improve compression
            break
        merges.append(pair)
        seqs = _merge_in_seqs(seqs, pair)
    return merges


def _merge_in_seqs(seqs: Counter, pair: tuple[str, str]) -> Counter:
    """Apply one merge everywhere in the counted unit sequences."""
    out: Counter = Counter()
    a, b = pair
    for seq, c in seqs.items():
        new, i = [], 0
        while i < len(seq):
            if i < len(seq) - 1 and seq[i] == a and seq[i + 1] == b:
                new.append(a + b)
                i += 2
            else:
                new.append(seq[i])
                i += 1
        out[tuple(new)] += c
    return out


def cap_bytes(texts: list[str], budget: int) -> list[str]:
    """Take whole texts until the UTF-8 byte budget is reached.

    Using the SAME text for every tokenizer is what makes the fixed-budget
    downstream comparison fair (the card's "fixed token budget").
    """
    out, total = [], 0
    for t in texts:
        size = len(t.encode("utf-8"))
        if total + size > budget:
            break
        out.append(t)
        total += size
    return out


# --------------------------------------------------------------------------
# Synthetic corpus (seed 42)
# --------------------------------------------------------------------------
EN_TEMPLATES = [
    "the {a1} {n1} {v} the {a2} {n2}",
    "{name} said the {n1} was {a1}",
    "a {a1} {n1} often {v} a {a2} {n2}",
    "we measured the {n1} and found the {n2} {a1}",
]
ADJ_TRAIN = ["bright", "quiet", "heavy", "simple", "modern", "rapid", "clean", "solid"]
ADJ_HELDOUT = ["peculiar", "vivid", "quaint"]  # test-only -> small word-level UNK
NOUNS = ["model", "vector", "corpus", "token", "server", "gradient", "kernel", "matrix"]
VERBS = ["changed", "described", "matched", "replaced", "joined", "blocked"]
NAMES = ["ada", "linus", "grace", "alan"]
CODE_LINES = [
    "def process(items):",
    "    total = 0",
    "    for x in items:",
    "        total += x * 2",
    "    return total",
    "class Model(nn.Module):",
    "    def forward(self, x):",
    "        return self.linear(x)",
    "import numpy as np",
    "from torch import nn",
    "    if loss < 1e-4:",
    "        print('converged')",
    "        break",
    "data = load('train.json')",
    "model.train()",
]
NUM_TEMPLATES = [
    "year {year} revenue {rev} count {cnt}",
    "batch 128 lr {lr} steps {steps} seed {sv}",
    "price $19.99 quantity 1234 total {total}",
    "port 8080 dim 256 heads 8 ctx 4096",
]
MULTI_TRAIN = [  # accented Latin + Cyrillic (seen at train time)
    "le café était très naïf , non ?",
    "Grüße aus Köln , schön .",
    "привет мир , как дела ?",
    "são Paulo órgão coração",
]
MULTI_TEST_ONLY = [  # scripts NEVER seen at train time
    "你好，世界",
    "こんにちは世界",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "λογαριασμός και ανανέωση",
    "emoji check 🙂👍🎉 done",
    "family 👨‍👩‍👧‍👦 flag 🇺🇳 wave",
]
NFC_SAMPLE = "café"
NFD_SAMPLE = unicodedata.normalize("NFD", NFC_SAMPLE)
TRICKY_STRINGS = [
    "naïve café Grüße",
    unicodedata.normalize("NFD", "naïve café"),
    "你好，世界",
    "こんにちは世界",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "λογαριασμός",
    "emoji 🙂👍🎉 and family 👨‍👩‍👧‍👦 flag 🇺🇳",
    "def f(x):\n    return x + 1  # comment\n",
    "tabs\tand\nnewlines  with  double spaces",
    "1234567890 and 3.14159 and 1e-4",
    "",
]


@dataclass
class CorpusBundle:
    """Named-domain synthetic corpus with a train/test split."""

    train: list[tuple[str, str]]
    test: list[tuple[str, str]]

    def texts(self, split: str) -> list[str]:
        """All texts of one split, in order."""
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        return [text for _, text in (self.train if split == "train" else self.test)]

    def domain(self, split: str, name: str) -> list[str]:
        """Texts of one domain ('english'|'code'|'numbers'|'multilingual')."""
        data = self.train if split == "train" else self.test
        return [text for dom, text in data if dom == name]

    @property
    def domains(self) -> list[str]:
        """Sorted domain names."""
        return sorted({dom for dom, _ in self.train + self.test})


def _render(template: str, rng: random.Random, adjectives: list[str]) -> str:
    """Fill one English template from the word pools."""
    return template.format(a1=rng.choice(adjectives), a2=rng.choice(adjectives),
                           n1=rng.choice(NOUNS), n2=rng.choice(NOUNS),
                           v=rng.choice(VERBS), name=rng.choice(NAMES))


def _num_line(rng: random.Random) -> str:
    """Fill one numbers template with seeded random values."""
    vals = {"year": rng.randint(2020, 2026), "rev": rng.randint(10000, 99999),
            "cnt": rng.randint(1, 999), "lr": rng.choice(["0.001", "0.0003", "0.01"]),
            "steps": rng.randint(1000, 49999), "sv": rng.randint(1, 9999),
            "total": rng.randint(10000, 99999)}
    return rng.choice(NUM_TEMPLATES).format(**vals)


def build_corpus() -> CorpusBundle:
    """Assemble the deterministic mixed-domain corpus (seeds 42 train / 43 test)."""
    rng = random.Random(SEED)
    train: list[tuple[str, str]] = []
    for _ in range(90):
        train.append(("english", _render(rng.choice(EN_TEMPLATES), rng, ADJ_TRAIN)))
    for _ in range(60):
        train.append(("code", rng.choice(CODE_LINES)))
    for _ in range(50):
        train.append(("numbers", _num_line(rng)))
    train += [("multilingual", t) for t in MULTI_TRAIN * 2]
    rng2 = random.Random(SEED + 1)
    test: list[tuple[str, str]] = []
    for _ in range(30):
        test.append(("english", _render(rng2.choice(EN_TEMPLATES), rng2, ADJ_TRAIN + ADJ_HELDOUT)))
    for _ in range(20):
        test.append(("code", rng2.choice(CODE_LINES)))
    for _ in range(15):
        test.append(("numbers", _num_line(rng2)))
    test += [("multilingual", t) for t in MULTI_TRAIN + MULTI_TEST_ONLY]
    return CorpusBundle(train, test)


# --------------------------------------------------------------------------
# Tokenizers (shared interface = DRY)
# --------------------------------------------------------------------------
class BaseTokenizer(ABC):
    """Interface + metric suite shared by every tokenizer in this module."""

    name: str
    unk_token: str

    def encode(self, text: str) -> list[str]:
        """Encode text to token pieces (pre-tokenize, then encode each part)."""
        return [t for p in pretokenize(text) for t in self._encode_pretoken(p)]

    @abstractmethod
    def _encode_pretoken(self, pretoken: str) -> list[str]:
        """Encode a single pre-token into pieces."""

    @abstractmethod
    def decode(self, tokens: list[str]) -> str:
        """Rebuild text from token pieces."""

    @abstractmethod
    def vocab_pieces(self) -> list[str]:
        """All vocabulary pieces (base alphabet plus learned pieces)."""

    @property
    def vocab_size(self) -> int:
        """Number of vocabulary pieces."""
        return len(self.vocab_pieces())

    def round_trip_passes(self, texts: list[str]) -> list[bool]:
        """decode(encode(x)) == x for every text."""
        return [self.decode(self.encode(t)) == t for t in texts]

    def metrics(self, texts: Iterable[str]) -> dict[str, object]:
        """Fertility, compression, unknown rate, vocabulary utilization.

        Definitions (see docstring section 3): fertility counts only word
        pre-tokens; compression divides ALL text bytes by ALL emitted tokens;
        the unknown rate divides UNK tokens by all tokens.
        """
        texts = list(texts)
        for t in texts:
            if not isinstance(t, str):
                raise TypeError(f"texts must contain str, got {type(t).__name__}")
        total_bytes = total_tokens = word_tokens = n_words = n_unk = 0
        used: set[str] = set()
        for t in texts:
            total_bytes += len(t.encode("utf-8"))
            for p in pretokenize(t):
                toks = self._encode_pretoken(p)
                total_tokens += len(toks)
                used.update(toks)
                if is_word_pretoken(p):
                    n_words += 1
                    word_tokens += len(toks)
                n_unk += sum(1 for x in toks if x == self.unk_token)
        vset = set(self.vocab_pieces())
        return {"tokenizer": self.name, "vocab": len(vset), "tokens": total_tokens,
                "bytes/tok": total_bytes / total_tokens if total_tokens else 0.0,
                "fertility": word_tokens / n_words if n_words else 0.0,
                "unk_rate": n_unk / total_tokens if total_tokens else 0.0,
                "vocab_util": len(used & vset) / len(vset) if vset else 0.0}


class WordLevelTokenizer(BaseTokenizer):
    """Whole-word vocabulary; anything unseen becomes <unk> (information loss)."""

    def __init__(self, name: str, vocab: dict[str, int]) -> None:
        self.name = name
        self.vocab = dict(vocab)
        self.unk_token = "<unk>"

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 300, name: str = "word-level") -> "WordLevelTokenizer":
        """Keep the most frequent non-whitespace pre-tokens (deterministic)."""
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        counts = Counter(p for t in texts for p in pretokenize(t) if not p.isspace())
        words = sorted(counts, key=lambda w: (-counts[w], w))[:vocab_size]
        return cls(name, {w: i for i, w in enumerate(words)})

    def _encode_pretoken(self, pretoken: str) -> list[str]:
        if pretoken.isspace():  # word level simply drops whitespace
            return []
        return [pretoken if pretoken in self.vocab else self.unk_token]

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)  # spacing is lost by design

    def vocab_pieces(self) -> list[str]:
        return list(self.vocab) + [self.unk_token]


class BPETokenizer(BaseTokenizer):
    """Byte-pair encoding. byte_level=True gives the GPT-2/DeepSeek-style
    variant whose base alphabet is all 256 bytes, so ANY Unicode string is
    encodable and <unk> can never occur. digit_groups=True pre-splits digit
    runs into right-aligned groups of <= 3 digits (the number fix)."""

    def __init__(self, name: str, merges: list[tuple[str, str]], byte_level: bool,
                 base_alphabet: set[str] | None = None, digit_groups: bool = False) -> None:
        if not byte_level and base_alphabet is None:
            raise ValueError("character-level BPE needs an explicit base alphabet")
        self.name = name
        self.byte_level = byte_level
        self.digit_groups = digit_groups
        self.merges = list(merges)
        self.rank = {pair: i for i, pair in enumerate(self.merges)}
        self.base_alphabet = set(BYTE_TO_UNI.values()) if byte_level else set(base_alphabet or ())
        self.unk_token = "<unk>"

    @classmethod
    def train(cls, texts: list[str], vocab_size: int, byte_level: bool,
              name: str = "bpe", digit_groups: bool = False) -> "BPETokenizer":
        """Learn merges greedily from pair frequencies over training pre-tokens."""
        seqs: Counter = Counter()
        for t in texts:
            for p in pretokenize(t):
                for part in (digit_grouped_parts(p) if digit_groups else [p]):
                    seqs[tuple(to_units(part, byte_level))] += 1
        base = set(BYTE_TO_UNI.values()) if byte_level else {u for seq in seqs for u in seq}
        if vocab_size <= len(base):
            raise ValueError(f"vocab_size must exceed the base alphabet ({len(base)}), got {vocab_size}")
        merges = learn_bpe_merges(seqs, vocab_size - len(base))
        return cls(name, merges, byte_level, base_alphabet=base, digit_groups=digit_groups)

    def _parts(self, pretoken: str) -> list[str]:
        """Pre-token parts after the optional digit-group pre-split."""
        return digit_grouped_parts(pretoken) if self.digit_groups else [pretoken]

    def _apply_merges(self, units: list[str]) -> list[str]:
        """Apply learned merges by rank (lowest rank first) until none apply."""
        units = list(units)
        while len(units) >= 2:
            best, bi = None, -1
            for i in range(len(units) - 1):
                r = self.rank.get((units[i], units[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            a, b = units[bi], units[bi + 1]
            merged, new, i = a + b, [], 0
            while i < len(units):
                if i < len(units) - 1 and units[i] == a and units[i + 1] == b:
                    new.append(merged)
                    i += 2
                else:
                    new.append(units[i])
                    i += 1
            units = new
        return units

    def _encode_pretoken(self, pretoken: str) -> list[str]:
        out: list[str] = []
        for part in self._parts(pretoken):
            units = to_units(part, self.byte_level)
            if not self.byte_level:  # characters unseen at train time -> UNK
                units = [u if u in self.base_alphabet else self.unk_token for u in units]
            out.extend(self._apply_merges(units))
        return out

    def extend_merges(self, texts: list[str], n_merges: int) -> None:
        """Adaptive tokenization: continue merge learning on a NEW domain.

        Existing merges are respected (applied before counting), then extra
        merges are learned from the new text. The old vocabulary grows, which
        invalidates checkpoints trained with the old ids (card limitation).
        """
        seqs: Counter = Counter()
        for t in texts:
            for p in pretokenize(t):
                for part in self._parts(p):
                    units = self._apply_merges(to_units(part, self.byte_level))
                    seqs[tuple(units)] += 1
        for pair in learn_bpe_merges(seqs, n_merges):
            self.rank[pair] = len(self.merges)
            self.merges.append(pair)

    def decode(self, tokens: list[str]) -> str:
        if self.byte_level:
            return decode_mapped(tokens)
        bs = bytearray()
        for t in tokens:
            bs.extend(t.encode("utf-8"))
        return bs.decode("utf-8", errors="replace")

    def vocab_pieces(self) -> list[str]:
        return list(self.base_alphabet) + [a + b for a, b in self.merges]


class UnigramLMTokenizer(BaseTokenizer):
    """SentencePiece-style unigram LM tokenizer.

    Pieces carry probabilities; the best segmentation of a pre-token maximizes
    the sum of piece log-probabilities (found with Viterbi dynamic
    programming). Training: seed pieces from frequent substrings, re-estimate
    with EM, prune to the target vocabulary. byte_fallback=True spells unknown
    characters as <0xNN> pieces so round-trips never fail.
    """

    def __init__(self, name: str, probs: dict[str, float], byte_fallback: bool = False) -> None:
        total = sum(probs.values())
        if not probs or abs(total - 1.0) > 0.05:
            raise ValueError(f"piece probabilities must sum to ~1.0, got {total:.4f}")
        self.name = name
        self.probs = dict(probs)
        self.logp = {p: math.log(q) for p, q in probs.items()}
        self.byte_fallback = byte_fallback
        self.singles = {p for p in probs if len(p) == 1}
        self.max_piece = max(len(p) for p in probs)
        self.unk_token = "<unk>"

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 700, em_iters: int = 3,
              byte_fallback: bool = False, name: str = "unigram") -> "UnigramLMTokenizer":
        """Seed from frequent substrings, run EM, prune to vocab_size."""
        if vocab_size < 8:
            raise ValueError(f"vocab_size must be >= 8, got {vocab_size}")
        counts = Counter(p for t in texts for p in pretokenize(t))
        sub: Counter = Counter()
        for tok, c in counts.items():  # candidate substrings up to length 8
            for ln in range(1, min(8, len(tok)) + 1):
                for i in range(len(tok) - ln + 1):
                    sub[tok[i:i + ln]] += c
        singles = sorted(s for s in sub if len(s) == 1)
        multis = sorted((s for s, c in sub.items() if len(s) > 1 and c >= 2),
                        key=lambda s: (-sub[s], s))
        seed_size = max(2 * vocab_size, len(singles) + 1)
        pieces = set(singles) | set(multis[: max(0, seed_size - len(singles))])
        denom = sum(sub[p] + 0.5 for p in pieces)
        probs = {p: (sub[p] + 0.5) / denom for p in pieces}
        tok = cls(name, probs, byte_fallback)
        for _ in range(em_iters):  # E-step: segment; M-step: re-estimate
            expected: Counter = Counter()
            for word, c in counts.items():
                for piece in tok._segment_known(word)[0]:
                    expected[piece] += c
            denom = sum(expected.values()) + 0.5 * len(pieces)
            probs = {p: (expected.get(p, 0.0) + 0.5) / denom for p in pieces}
            tok = cls(name, probs, byte_fallback)
        multis = sorted((p for p in probs if len(p) > 1), key=lambda p: (-probs[p], p))
        keep = set(singles) | set(multis[: max(0, vocab_size - len(singles))])
        scale = sum(probs[p] for p in keep)
        return cls(name, {p: probs[p] / scale for p in keep}, byte_fallback)

    def _segment_known(self, s: str, mode: str = "viterbi") -> tuple[list[str], float]:
        """Segment a string made of known characters; returns pieces + logprob."""
        if not s:
            return [], 0.0
        if mode == "greedy":
            return self._greedy_known(s)
        return self._viterbi_known(s)

    def _viterbi_known(self, s: str) -> tuple[list[str], float]:
        """Dynamic programming: best sum of piece log-probs over all cuts."""
        n, neg = len(s), float("-inf")
        best = [neg] * (n + 1)
        best[0] = 0.0
        back = [-1] * (n + 1)
        for i in range(1, n + 1):
            for j in range(max(0, i - self.max_piece), i):
                lp = self.logp.get(s[j:i])
                if lp is not None and best[j] > neg and best[j] + lp > best[i]:
                    best[i] = best[j] + lp
                    back[i] = j
        if back[n] < 0:  # cannot happen: single chars are always pieces
            return [self.unk_token], neg
        pieces, i = [], n
        while i > 0:
            j = back[i]
            pieces.append(s[j:i])
            i = j
        return pieces[::-1], best[n]

    def _greedy_known(self, s: str) -> tuple[list[str], float]:
        """Greedy longest-match: fast but not optimal (Exercise 3 shows why)."""
        pieces, ll, i = [], 0.0, 0
        while i < len(s):
            for ln in range(min(self.max_piece, len(s) - i), 0, -1):
                piece = s[i:i + ln]
                if piece in self.logp:
                    pieces.append(piece)
                    ll += self.logp[piece]
                    i += ln
                    break
            else:  # single chars are always pieces; kept for safety
                pieces.append(self.unk_token)
                ll += FALLBACK_LL
                i += 1
        return pieces, ll

    def segment_pretoken(self, p: str, mode: str = "viterbi") -> tuple[list[str], float]:
        """Segment one pre-token; unknown chars use byte fallback or UNK."""
        if mode not in ("viterbi", "greedy"):
            raise ValueError(f"mode must be 'viterbi' or 'greedy', got {mode!r}")
        out: list[str] = []
        ll, buf = 0.0, []
        for ch in p:  # maximal runs of known characters go to the segmenter
            if ch in self.singles:
                buf.append(ch)
                continue
            if buf:
                seg, sc = self._segment_known("".join(buf), mode)
                out.extend(seg)
                ll += sc
                buf = []
            if self.byte_fallback:
                pieces = byte_pieces(ch)
                out.extend(pieces)
                ll += FALLBACK_LL * len(pieces)
            else:
                out.append(self.unk_token)
                ll += FALLBACK_LL
        if buf:
            seg, sc = self._segment_known("".join(buf), mode)
            out.extend(seg)
            ll += sc
        return out, ll

    def _encode_pretoken(self, pretoken: str) -> list[str]:
        return self.segment_pretoken(pretoken)[0]

    def decode(self, tokens: list[str]) -> str:
        bs = bytearray()
        for t in tokens:
            m = BYTE_PIECE_RE.match(t)
            if m:  # byte-fallback piece -> raw byte
                bs.append(int(m.group(1), 16))
            else:
                bs.extend(t.encode("utf-8"))
        return bs.decode("utf-8", errors="replace")

    def vocab_pieces(self) -> list[str]:
        return sorted(self.logp)


class EntropyPatchTokenizer(BaseTokenizer):
    """Educational simulation of entropy-based byte patches (Pagnoni et al.,
    2025 flavor): a patch keeps growing while the next byte is predictable
    given the previous one (bigram conditional entropy below `threshold`
    bits), and a boundary is cut where the next byte would be surprising.
    Patches are defined dynamically by the rule, so no UNK can ever occur."""

    def __init__(self, name: str, threshold: float, H: np.ndarray,
                 patches: set[str], max_len: int = 6) -> None:
        if threshold < 0:
            raise ValueError(f"threshold (bits) must be >= 0, got {threshold}")
        self.name = name
        self.threshold = float(threshold)
        self.H = H  # conditional entropy of the NEXT byte given this byte (bits)
        self.patches = set(patches)
        self.max_len = max_len
        self.unk_token = "<unk>"

    @classmethod
    def train(cls, texts: list[str], threshold: float, max_len: int = 6,
              name: str = "entropy-patch") -> "EntropyPatchTokenizer":
        """Estimate byte bigram entropies, then collect the induced patches."""
        data = "\n".join(texts).encode("utf-8")
        a = np.frombuffer(data, dtype=np.uint8)
        counts = np.zeros((256, 256))
        np.add.at(counts, (a[:-1], a[1:]), 1.0)
        row = counts.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            logp = np.log2(np.where(counts > 0, counts / np.maximum(row[:, None], 1.0), 1.0))
        H = -(counts * logp).sum(axis=1) / np.maximum(row, 1.0)
        H = np.where(row == 0, np.inf, H)  # unseen prev byte -> never merge
        tok = cls(name, threshold, H, set(), max_len)
        for t in texts:
            for p in pretokenize(t):
                tok.patches.update(tok._encode_pretoken(p))
        return tok

    def _encode_pretoken(self, pretoken: str) -> list[str]:
        bs = pretoken.encode("utf-8")
        if not bs:
            return []
        pieces, cur = [], [bs[0]]
        for b in bs[1:]:
            if len(cur) < self.max_len and self.H[cur[-1]] < self.threshold:
                cur.append(b)  # next byte was predictable -> extend the patch
            else:
                pieces.append("".join(BYTE_TO_UNI[x] for x in cur))
                cur = [b]
        pieces.append("".join(BYTE_TO_UNI[x] for x in cur))
        return pieces

    def decode(self, tokens: list[str]) -> str:
        return decode_mapped(tokens)

    def vocab_pieces(self) -> list[str]:
        return sorted(self.patches)


@dataclass
class TinyBigramLM:
    """Numpy 'tiny model' proxy: smoothed bigram LM over token pieces.

    The card asks for a tiny downstream model per tokenizer at a fixed
    budget; torch is unavailable here, so this deterministic stand-in
    measures held-out loss in bits per BYTE (normalizing by bytes makes the
    score comparable across vocabularies, answering the card's pitfall about
    comparing losses across tokenizers with different sequence lengths).
    """

    alpha: float = 0.1

    def fit(self, token_lists: list[list[str]]) -> "TinyBigramLM":
        """Fit on the concatenated token stream (all tokenizers see the same text)."""
        flat = [t for lst in token_lists for t in lst]
        if len(flat) < 2:
            raise ValueError("need at least 2 tokens to fit a bigram model")
        self.index = {t: i for i, t in enumerate(sorted(set(flat)))}
        v = len(self.index) + 1
        self.unk = v - 1
        ids = np.array([self.index[t] for t in flat])
        counts = np.zeros((v, v))
        np.add.at(counts, (ids[:-1], ids[1:]), 1.0)
        self.logp = np.log((counts + self.alpha)
                           / (counts.sum(axis=1, keepdims=True) + self.alpha * v))
        return self

    def nll_bits_per_byte(self, token_lists: list[list[str]], n_bytes: int) -> float:
        """Held-out negative log-likelihood in bits per UTF-8 byte."""
        if n_bytes <= 0:
            raise ValueError("n_bytes must be positive")
        flat = [t for lst in token_lists for t in lst]
        if len(flat) < 2:
            return 0.0
        ids = np.array([self.index.get(t, self.unk) for t in flat])
        nats = -self.logp[ids[:-1], ids[1:]].sum()
        return float(nats / math.log(2) / n_bytes)


def train_all_tokenizers(train_texts: list[str], vocab: int = 700,
                         families: tuple[str, ...] = ("word", "bpe-char", "bpe-byte",
                                                       "unigram", "unigram+fbk", "entropy")
                         ) -> dict[str, BaseTokenizer]:
    """Shared factory: every scenario trains tokenizers the same way (DRY)."""
    if vocab < 100:
        raise ValueError("vocab must be >= 100 for meaningful merge learning")
    made: dict[str, BaseTokenizer] = {}
    if "word" in families:
        made["word-level(300)"] = WordLevelTokenizer.train(train_texts, 300)
    if "bpe-char" in families:
        made[f"bpe-char-{vocab}"] = BPETokenizer.train(
            train_texts, vocab, byte_level=False, name=f"bpe-char-{vocab}")
    if "bpe-byte" in families:
        made[f"bpe-byte-{vocab}"] = BPETokenizer.train(
            train_texts, vocab, byte_level=True, name=f"bpe-byte-{vocab}")
    if "unigram" in families:
        made[f"unigram-{vocab}"] = UnigramLMTokenizer.train(
            train_texts, vocab, name=f"unigram-{vocab}")
    if "unigram+fbk" in families:
        made[f"unigram-{vocab}+fbk"] = UnigramLMTokenizer.train(
            train_texts, vocab, byte_fallback=True, name=f"unigram-{vocab}+fbk")
    if "entropy" in families:
        made["entropy-patch"] = EntropyPatchTokenizer.train(train_texts, threshold=2.0)
    return made


# --------------------------------------------------------------------------
# Scenarios
# --------------------------------------------------------------------------
@dataclass
class TokenizerLab:
    """Happy-path scenario: train every family and compare with card metrics."""

    corpus: CorpusBundle
    vocab: int = 700
    tokenizers: dict[str, BaseTokenizer] = field(init=False)

    def __post_init__(self) -> None:
        self.tokenizers = train_all_tokenizers(self.corpus.texts("train"), self.vocab)

    def run(self) -> None:
        """Print the comparison tables, round-trip report, downstream proxy."""
        test = self.corpus.texts("test")
        print(f"corpus: {len(self.corpus.train)} train / {len(self.corpus.test)} test lines; "
              f"test bytes: {sum(len(t.encode('utf-8')) for t in test)}")
        print("\nMetrics on the held-out TEST corpus (all domains):")
        print(pd.DataFrame([t.metrics(test) for t in self.tokenizers.values()]
                           ).to_string(index=False, float_format=fmt4))
        print("\n(word-level drops whitespace pre-tokens, so its bytes/tok flatters it;")
        print(" read it together with the unk_rate column.)")
        multi = self.corpus.domain("test", "multilingual")
        print("\nMetrics on the multilingual subset only (domain robustness):")
        print(pd.DataFrame([t.metrics(multi) for t in self.tokenizers.values()]
                           ).to_string(index=False, float_format=fmt4))
        print("\nRound-trip decode(encode(x)) == x on tricky strings:")
        for name, tok in self.tokenizers.items():
            res = tok.round_trip_passes(TRICKY_STRINGS)
            print(f"  {name:26} {sum(res)}/{len(res)}")
        self.downstream_report()
        self.adaptive_extension_demo()

    def downstream_report(self) -> None:
        """Card workflow: a tiny model per tokenizer on the SAME training bytes."""
        budget_texts = cap_bytes(self.corpus.texts("train"), 4000)
        n_bytes = sum(len(t.encode("utf-8")) for t in budget_texts)
        print(f"\nDownstream proxy: numpy bigram LM on the same {n_bytes} training bytes.")
        test = self.corpus.texts("test")
        test_bytes = sum(len(t.encode("utf-8")) for t in test)
        rows = []
        for name, tok in self.tokenizers.items():
            if tok.vocab_size > 4000:
                print(f"  {name}: skipped (vocab {tok.vocab_size} too large for the dense demo)")
                continue
            lm = TinyBigramLM().fit([tok.encode(t) for t in budget_texts])
            bpb = lm.nll_bits_per_byte([tok.encode(t) for t in test], test_bytes)
            rows.append({"tokenizer": name, "heldout_bits_per_byte": round(bpb, 4)})
        print(pd.DataFrame(rows).to_string(index=False))
        print("(bits per byte normalizes for vocabulary size - the card's warning about")
        print(" comparing losses across tokenizers without accounting for length.)")

    def adaptive_extension_demo(self) -> None:
        """Adaptive tokenization: extend the vocabulary for a new domain."""
        print("\nAdaptive extension: byte-BPE (vocab 400) meets unseen scripts.")
        tok = BPETokenizer.train(self.corpus.texts("train"), 400, byte_level=True,
                                 name="bpe-byte-400")
        before = tok.metrics(MULTI_TEST_ONLY)
        tok.extend_merges(MULTI_TEST_ONLY, 40)
        after = tok.metrics(MULTI_TEST_ONLY)
        for label, m in (("before", before), ("after +40 adapted merges", after)):
            print(f"  {label:26} bytes/tok={m['bytes/tok']:.3f} "
                  f"fertility={m['fertility']:.3f} unk_rate={m['unk_rate']:.3f}")
        print("  card limitation: tokenizer changes invalidate embeddings and")
        print("  checkpoints; retrain or re-embed before reusing old weights.")


@dataclass
class EdgeCases:
    """Edge-case and failure scenarios from the card, on the trained lab."""

    lab: TokenizerLab

    def run(self) -> None:
        """Run all edge-case scenarios in order."""
        self.unseen_scripts()
        self.number_splits()
        self.nfc_vs_nfd()
        self.code_whitespace()
        self.greedy_vs_viterbi()

    def unseen_scripts(self) -> None:
        """Rare scripts: word-level UNK storm vs byte-level never-UNK."""
        print("\n--- unseen scripts (present in test only) ---")
        for t in MULTI_TEST_ONLY[:3]:
            print(f"  {t!r}")
        rows = [t.metrics(MULTI_TEST_ONLY) for t in self.lab.tokenizers.values()]
        print(pd.DataFrame(rows).to_string(index=False, float_format=fmt4))
        print("  word-level/char-BPE lose information (unk_rate > 0); byte-level")
        print("  families encode ANY string (unk_rate = 0), at a fertility cost.")

    def number_splits(self) -> None:
        """Numbers: the same digits split differently across magnitudes."""
        print("\n--- number tokenization (byte-BPE) ---")
        tok = self.lab.tokenizers[f"bpe-byte-{self.lab.vocab}"]
        for n in ("1234", "12345", "2024", "2025"):
            print(f"  {n:>6} -> {tok.encode(n)}")
        print("  (Exercise 2 scans all numbers 0..9999 and fixes the inconsistency.)")

    def nfc_vs_nfd(self) -> None:
        """NFC vs NFD normalization changes the byte stream and the merges."""
        print("\n--- NFC vs NFD normalization ---")
        tok = self.lab.tokenizers[f"bpe-byte-{self.lab.vocab}"]
        for label, s in (("NFC (composed)  ", NFC_SAMPLE), ("NFD (decomposed)", NFD_SAMPLE)):
            bs = s.encode("utf-8")
            print(f"  {label}: {s!r} chars={len(s)} bytes={len(bs)} hex={bs.hex(' ')}")
            print(f"      tokens ({len(tok.encode(s))}): {tok.encode(s)}")
        print("  same visible word, different bytes -> different merges fire;")
        print("  pick ONE normalization form corpus-wide (GPT-2 uses NFC).")
        print(f"  round-trip still holds for both: "
              f"{tok.decode(tok.encode(NFC_SAMPLE)) == NFC_SAMPLE}, "
              f"{tok.decode(tok.encode(NFD_SAMPLE)) == NFD_SAMPLE}")

    def code_whitespace(self) -> None:
        """Code: whitespace runs merge into single tokens for byte-BPE."""
        print("\n--- code with whitespace ---")
        sample = "def f(x):\n    return x + 1"
        for key in ("word-level(300)", f"bpe-byte-{self.lab.vocab}"):
            tok = self.lab.tokenizers[key]
            toks = tok.encode(sample)
            ok = tok.decode(toks) == sample
            print(f"  {key:16} {len(toks):2d} tokens, round-trip {'OK' if ok else 'FAILS'}")
        tok = self.lab.tokenizers[f"bpe-byte-{self.lab.vocab}"]
        ws = [pair for pair in tok.merges
              if any(c <= 32 for c in mapped_to_bytes(pair[0] + pair[1]))]
        print(f"  whitespace-containing merges learned ({len(ws)}), first few:")
        for a, b in ws[:4]:
            print(f"    {mapped_to_bytes(a + b)!r}")

    def greedy_vs_viterbi(self) -> None:
        """Greedy longest-match vs Viterbi segmentation preview."""
        print("\n--- greedy vs Viterbi (unigram model) ---")
        uni = self.lab.tokenizers[f"unigram-{self.lab.vocab}+fbk"]
        for w in ("λογαριασμός", "process", "2024"):
            print(f"  {w}")
            print(f"    greedy : {uni.segment_pretoken(w, 'greedy')[0]}")
            print(f"    viterbi: {uni.segment_pretoken(w)[0]}")
        print("  (Exercise 3 totals both strategies over the whole test corpus.)")


def eli5_walkthrough() -> None:
    """Narrate tokenization for a 5-year-old with a tiny toy word box."""
    print("\nImagine we turn words into LEGO bricks for a computer.\n")
    toy_counts = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
    print(f"Our toy word box: {toy_counts}")
    print("\n1) Word level: keep a guest list of whole words seen before.")
    text = " ".join(w for w, c in toy_counts.items() for _ in range(c))
    wl = WordLevelTokenizer.train([text], 4)
    print(f"   guest list: {sorted(wl.vocab)}")
    print(f"   'low' is on the list -> {wl.encode('low')}; a brand-new word")
    print(f"   'slowly' is NOT -> {wl.encode('slowly')} (a blank brick: information lost).")
    print("\n2) BPE: glue the most frequent LETTER PAIRS, one round at a time.")
    seqs: Counter = Counter()
    for w, c in toy_counts.items():
        seqs[tuple(w)] += c
    merges = learn_bpe_merges(seqs, 3)
    print(f"   learned merges (in order): {merges}")
    toy_bpe = BPETokenizer("toy-bpe", merges, byte_level=False,
                           base_alphabet=set("".join(toy_counts)))
    print(f"   after gluing, 'newest' becomes {toy_bpe.encode('newest')} "
          f"(it was 6 single-letter bricks).")
    print("\n3) Byte level: the 256 possible bytes ARE the bricks, so ANY word,")
    print(f"   emoji or script can be built. 'é' = {len('é'.encode('utf-8'))} bytes, "
          f"'🙂' = {len('🙂'.encode('utf-8'))} bytes -> no blank brick, ever.")
    print("\n4) Unigram: slicing a word like cake. Each slice has a probability;")
    print("   keep the cuts that make the whole cake most likely (Viterbi search).")
    toy_uni = UnigramLMTokenizer("toy-unigram", TOY_UNIGRAM_PROBS)
    print(f"   slices and chances: {TOY_UNIGRAM_PROBS}")
    g = toy_uni.segment_pretoken("abc", "greedy")
    v = toy_uni.segment_pretoken("abc")
    print(f"   greedy takes the longest slice 'abc' (chance {g[1]:.3f} in log space),")
    print(f"   but the best cuts are {v[0]} (chance {v[1]:.3f}) - bigger is not always better!")
    print("\n5) Entropy patches: glue bytes while the next byte is easy to guess,")
    print("   cut where it is surprising. That is the tokenization-free frontier")
    print("   idea this module simulates with EntropyPatchTokenizer.\n")


# --------------------------------------------------------------------------
# Exercise solutions
# --------------------------------------------------------------------------
@dataclass
class Exercise1Solution:
    """Exercise 1: metric shootout - word vs BPE vs byte-BPE vs unigram."""

    vocab: int = 700

    def run(self) -> None:
        """Train four families, print metrics tables and round-trip counts."""
        corpus = build_corpus()
        toks = train_all_tokenizers(corpus.texts("train"), self.vocab,
                                    families=("word", "bpe-char", "bpe-byte", "unigram+fbk"))
        test = corpus.texts("test")
        print("Metrics on the held-out test corpus (all domains):")
        print(pd.DataFrame([t.metrics(test) for t in toks.values()]
                           ).to_string(index=False, float_format=fmt4))
        multi = corpus.domain("test", "multilingual")
        print("\nMetrics on the multilingual subset:")
        print(pd.DataFrame([t.metrics(multi) for t in toks.values()]
                           ).to_string(index=False, float_format=fmt4))
        print("\nRound-trip decode(encode(x)) == x on the tricky strings:")
        for name, tok in toks.items():
            res = tok.round_trip_passes(TRICKY_STRINGS)
            print(f"  {name:26} {sum(res)}/{len(res)}")
        print("\nReading: word-level compresses well but loses unknown words;")
        print("byte-BPE and unigram+fallback never emit <unk>; fertility spikes")
        print("on the multilingual subset (over-fragmentation of rare scripts).")


@dataclass
class Exercise2Solution:
    """Exercise 2: number-splitting inconsistency and the digit-group fix."""

    vocab: int = 700

    def run(self) -> None:
        """Show the inconsistency, then retrain with digit grouping and prove it."""
        corpus = build_corpus()
        plain = BPETokenizer.train(corpus.texts("train"), self.vocab, byte_level=True,
                                   name="bpe-byte-plain")
        grouped = BPETokenizer.train(corpus.texts("train"), self.vocab, byte_level=True,
                                     digit_groups=True, name="bpe-byte-digits")
        showcase = ("1234", "12345", "2024", "2025", "128", "129", "4096", "10000")
        print("Before the fix (plain byte BPE):")
        for n in showcase:
            print(f"  {n:>6} -> {plain.encode(n)}")
        self._scan(plain, "before")
        print("\nAfter the fix (digit runs pre-split into groups of <= 3, right-aligned):")
        for n in showcase:
            print(f"  {n:>6} -> {grouped.encode(n)}")
        self._scan(grouped, "after")
        consistent = rt_ok = 0
        for n in range(1000, 10000):  # prove: boundaries only at group edges
            s = str(n)
            toks = grouped.encode(s)
            gb, acc = {0}, 0
            for g in digit_grouped_parts(s):
                acc += len(g)
                gb.add(acc)
            tb, acc = {0}, 0
            for t in toks:
                acc += len(t)
                tb.add(acc)
            consistent += tb <= gb
            rt_ok += grouped.decode(toks) == s
        print(f"\n  4-digit numbers split ONLY at digit-group boundaries: "
              f"{consistent}/9000 ({100 * consistent / 9000:.2f}%)")
        print(f"  round-trip on those 9000 numbers: {rt_ok}/9000 passed")
        print("\nReading: compare the two 'avg tokens per number' lines above - the")
        print("fix buys consistent place-value structure (card: compression is not")
        print("the only metric; consistency matters for arithmetic behaviour).")

    @staticmethod
    def _scan(tok: BPETokenizer, label: str) -> None:
        """Summarize token counts for 0..9999 and show inconsistent pairs."""
        counts = {n: len(tok.encode(str(n))) for n in range(10000)}
        avg = sum(counts.values()) / len(counts)
        print(f"  tokens per number over 0..9999 ({label}): avg={avg:.3f} "
              f"min={min(counts.values())} max={max(counts.values())}")
        for lo, hi in ((100, 999), (1000, 9999)):
            sub = {n: counts[n] for n in range(lo, hi + 1)}
            lo_n = min(sub, key=lambda n: (sub[n], n))
            hi_n = max(sub, key=lambda n: (sub[n], -n))
            width = f"{len(str(lo))}-digit numbers"
            if sub[lo_n] == sub[hi_n]:
                print(f"  {width}: uniform {sub[lo_n]} token(s), "
                      f"e.g. {lo_n} -> {tok.encode(str(lo_n))}")
            else:
                print(f"  {width}: INCONSISTENT - {lo_n} -> {tok.encode(str(lo_n))} "
                      f"({sub[lo_n]} tokens)")
                print(f"      but {hi_n} -> {tok.encode(str(hi_n))} ({sub[hi_n]} tokens)")


@dataclass
class Exercise3Solution:
    """Exercise 3: greedy longest-match vs Viterbi segmentation."""

    vocab: int = 700

    def run(self) -> None:
        """Toy proof + corpus-wide totals for both segmentation strategies."""
        print("Toy vocabulary where greedy is provably suboptimal:")
        toy = UnigramLMTokenizer("toy-unigram", TOY_UNIGRAM_PROBS)
        print("  " + "  ".join(f"{p}:{q:.2f}" for p, q in sorted(TOY_UNIGRAM_PROBS.items())))
        for word in ("abc", "abcab"):
            g = toy.segment_pretoken(word, "greedy")
            v = toy.segment_pretoken(word)
            print(f"  {word}: greedy {g[0]} LL={g[1]:.4f} | "
                  f"viterbi {v[0]} LL={v[1]:.4f}")
        corpus = build_corpus()
        uni = train_all_tokenizers(corpus.texts("train"), self.vocab,
                                   families=("unigram+fbk",))[f"unigram-{self.vocab}+fbk"]
        tot = {"greedy": 0.0, "viterbi": 0.0}
        counts = {"greedy": 0, "viterbi": 0}
        wtok = {"greedy": 0, "viterbi": 0}
        n_words = diffs = 0
        sample: tuple[str, tuple[list[str], float], tuple[list[str], float]] | None = None
        for text in corpus.texts("test"):
            for p in pretokenize(text):
                g = uni.segment_pretoken(p, "greedy")
                v = uni.segment_pretoken(p)
                tot["greedy"] += g[1]
                tot["viterbi"] += v[1]
                counts["greedy"] += len(g[0])
                counts["viterbi"] += len(v[0])
                if is_word_pretoken(p):
                    n_words += 1
                    wtok["greedy"] += len(g[0])
                    wtok["viterbi"] += len(v[0])
                if g[0] != v[0]:
                    diffs += 1
                    if sample is None:
                        sample = (p, g, v)
        print(f"\nOver the test corpus ({n_words} word pre-tokens):")
        print(f"  total log-likelihood: greedy={tot['greedy']:.2f}  viterbi={tot['viterbi']:.2f}")
        print(f"  gap (viterbi - greedy) = {tot['viterbi'] - tot['greedy']:.2f} nats "
              f"(never negative: Viterbi maximizes the sum by construction)")
        print(f"  tokens: greedy={counts['greedy']} viterbi={counts['viterbi']}")
        print(f"  fertility (tokens/word): greedy={wtok['greedy'] / n_words:.3f} "
              f"viterbi={wtok['viterbi'] / n_words:.3f}")
        print(f"  pre-tokens segmented differently: {diffs}")
        if sample:
            p, g, v = sample
            print(f"  example {p!r}:")
            print(f"    greedy : {g[0]} (LL={g[1]:.3f})")
            print(f"    viterbi: {v[0]} (LL={v[1]:.3f})")


# --------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------
def fig_corpus_overview(corpus: CorpusBundle) -> None:
    """Figure 1 (the input): corpus bytes per domain/split + word pressure."""
    domains = corpus.domains
    train_bytes = [sum(len(t.encode("utf-8")) for t in corpus.domain("train", d))
                   for d in domains]
    test_bytes = [sum(len(t.encode("utf-8")) for t in corpus.domain("test", d))
                  for d in domains]
    words = [len({p for t in corpus.domain("train", d) for p in pretokenize(t)
                  if is_word_pretoken(p)}) for d in domains]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    x = np.arange(len(domains))
    ax1.bar(x - 0.2, train_bytes, 0.4, label="train", color="#4C72B0")
    ax1.bar(x + 0.2, test_bytes, 0.4, label="test", color="#DD8452")
    ax1.set_xticks(x, domains)
    ax1.set_xlabel("Domain")
    ax1.set_ylabel("UTF-8 bytes")
    ax1.set_title("Corpus size per domain (synthetic, seed 42)")
    ax1.legend()
    ax2.bar(x, words, 0.6, color="#55A868")
    ax2.set_xticks(x, domains)
    ax2.set_xlabel("Domain")
    ax2.set_ylabel("Distinct word pre-tokens (train)")
    ax2.set_title("Vocabulary pressure per domain")
    save_fig(fig, "MATH031_fig1_corpus_overview.png")


def fig_compression_vs_vocab(corpus: CorpusBundle) -> None:
    """Figure 2 (the outcome): compression vs vocabulary size per family."""
    sizes = [300, 450, 600, 750]
    train, test = corpus.texts("train"), corpus.texts("test")
    fig, ax = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)

    def curve(marker, color, label, points):
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        order = np.argsort(xs)
        ax.plot(np.array(xs)[order], np.array(ys)[order], marker + "-", color=color, label=label)

    for label, byte_level, color in (("character BPE", False, "#4C72B0"),
                                     ("byte BPE", True, "#DD8452")):
        pts = []
        for v in sizes:
            tok = BPETokenizer.train(train, v, byte_level=byte_level)
            pts.append((tok.vocab_size, float(tok.metrics(test)["bytes/tok"])))
        curve("o", color, label, pts)
    pts = []
    for v in sizes:
        tok = UnigramLMTokenizer.train(train, v)
        pts.append((tok.vocab_size, float(tok.metrics(test)["bytes/tok"])))
    curve("s", "#55A868", "unigram LM", pts)
    pts = []
    for th in (0.5, 1.5, 2.5, 3.5):  # entropy threshold sweeps the vocabulary size
        tok = EntropyPatchTokenizer.train(train, threshold=th)
        pts.append((tok.vocab_size, float(tok.metrics(test)["bytes/tok"])))
    curve("^", "#C44E52", "entropy patches", pts)
    wl = WordLevelTokenizer.train(train, 300)
    ax.plot([wl.vocab_size], [float(wl.metrics(test)["bytes/tok"])], "*", markersize=16,
            color="black", label="word-level (300)")
    ax.set_xlabel("Vocabulary size (pieces)")
    ax.set_ylabel("Compression: UTF-8 bytes per token")
    ax.set_title("Compression vs vocabulary size (held-out test corpus, seed 42)")
    ax.grid(alpha=0.3)
    ax.legend()
    save_fig(fig, "MATH031_fig2_compression_vs_vocab.png")


def fig_token_length_distribution(lab: TokenizerLab) -> None:
    """Figure 3 (the outcome): token piece length distributions on the test corpus."""
    test = lab.corpus.texts("test")
    fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
    series = ((f"bpe-byte-{lab.vocab}", "#4C72B0"),
              (f"unigram-{lab.vocab}+fbk", "#55A868"),
              ("word-level(300)", "#DD8452"),
              ("entropy-patch", "#C44E52"))
    for key, color in series:
        lengths = [len(t) for text in test for t in lab.tokenizers[key].encode(text)]
        ax.hist(lengths, bins=np.arange(0.5, 12.5, 1.0), histtype="step",
                density=True, color=color, label=key)
    ax.set_xlabel("Token piece length (characters)")
    ax.set_ylabel("Fraction of tokens")
    ax.set_title("Token-length distribution per tokenizer (test corpus)")
    ax.legend()
    save_fig(fig, "MATH031_fig3_token_length_dist.png")


def maybe_torch_demo() -> None:
    """Optional tiny neural demo; safely skipped when torch is missing."""
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        print("SKIPPED (torch unavailable) - the numpy TinyBigramLM above already")
        print("covers the fixed-budget downstream comparison for this module.")
        return
    torch.manual_seed(SEED)  # reachable only where torch exists
    ids = torch.randint(0, 64, (512,))
    emb = nn.Embedding(64, 16)
    head = nn.Linear(16, 64)
    opt = torch.optim.Adam(list(emb.parameters()) + list(head.parameters()), lr=0.05)
    for _ in range(30):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(head(emb(ids[:-1])), ids[1:])
        loss.backward()
        opt.step()
    print(f"torch tiny bigram model final loss: {loss.item():.4f}")


def main() -> None:
    """Driver: all scenarios, the ELI5 walkthrough, exercises, figures."""
    random.seed(SEED)
    np.random.seed(SEED)
    section("MATH-031 step 1/7: synthetic corpus (seed 42)")
    corpus = build_corpus()
    print(f"train: {len(corpus.train)} lines, test: {len(corpus.test)} lines, "
          f"domains: {', '.join(corpus.domains)}")
    section("MATH-031 step 2/7: TokenizerLab - happy-path comparison")
    lab = TokenizerLab(corpus)
    lab.run()
    section("MATH-031 step 3/7: edge cases (rare scripts, numbers, NFC/NFD, code, greedy)")
    EdgeCases(lab).run()
    section("MATH-031 step 4/7: ELI5 walkthrough")
    eli5_walkthrough()
    section("MATH-031 step 5/7: exercise solutions")
    Exercise1Solution().run()
    Exercise2Solution().run()
    Exercise3Solution().run()
    section("MATH-031 step 6/7: figures")
    fig_corpus_overview(corpus)
    fig_compression_vs_vocab(corpus)
    fig_token_length_distribution(lab)
    section("MATH-031 step 7/7: optional torch demo + takeaways")
    maybe_torch_demo()
    print("Takeaways (card principles):")
    print(" - Tokenization affects sequence length, embedding size, and downstream quality.")
    print(" - Lower entropy / better compression tends to track better downstream results.")
    print(" - Fixed tokenizers degrade on out-of-distribution text; byte fallback removes UNK.")
    print(" - Adaptive segmentation trades tokenizer complexity for domain robustness.")
    print(" - Freeze the tokenizer (and its hash) with every checkpoint.")


if __name__ == "__main__":
    main()
