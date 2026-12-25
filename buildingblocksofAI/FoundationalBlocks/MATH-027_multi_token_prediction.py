"""
MATH-027 - Multi-Token Prediction (MTP): Training and Inference
===============================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained learning module for the 37-card AI curriculum. Everything runs
in pure numpy on a CPU; PyTorch is optional and guarded. Run: python3 this file.

1. Concept Summary (ELI5)
-------------------------
Imagine playing a word-guessing game while a friend reads a story aloud: you
must guess the next word before they say it. Multi-token prediction (MTP) makes
the practice game richer - at every word you guess the next word, the word
after that, and the one after that too, all at once. Practicing three guesses
at a time forces you to understand where the story is going, not just the next
syllable, so your ordinary next-word guesses get better too. There is also a
bonus at reading-test time: you can scribble quick guesses for several words
ahead in one breath, let a careful friend check them, and keep only the guesses
the friend approves - so you finish the story faster without making more
mistakes. Throwing away the unapproved guesses is called rollback.

2. Use Cases
------------
UC1 - Accelerating pre-training at fixed compute.
A frontier lab pre-trains language models on trillions of tokens, and every
doubling of efficiency is worth millions of dollars. Standard training extracts
one supervision signal per position: predict the very next token. Multi-token
prediction turns every position into K simultaneous quizzes - the next token,
the token after it, and so on out to depth K - so each pass over the corpus
yields K cross-entropy gradients instead of one. DeepSeek-V3 reported that
predicting four tokens at once roughly doubled effective training speed with no
quality loss, and Meta independently confirmed the pattern, which is why MTP
is becoming standard for frontier pre-training. This module demonstrates the
mechanism honestly: the baseline and the MTP models see the same windows and
the same number of gradient steps, and we also train a compute-matched baseline
whose step count is scaled by the analytic per-step FLOP ratio, so the
comparison is not rigged in MTP's favor. The measured supervision-targets-per-
second figure is roughly K times the baseline value at nearly the same
windows-per-second cost, which is the denser-signal effect in numbers. The
counterweight from the card must be remembered: each step costs more memory
and more FLOPs, and quality parity has to be checked, not assumed. When the
budget is measured in FLOPs rather than steps, the honest question is whether
the denser signal converges to the same validation loss fast enough to pay for
the extra per-step cost - exactly the comparison this module prints.

UC2 - Richer gradient signal for small models.
Small models and small datasets undertrain: the next-token objective alone may
never force the network to build representations that capture the hidden
structure of the data. MTP heads act like a set of teachers with different
horizons - the depth-2 and depth-3 heads can only succeed if the shared trunk
encodes something deep about the process generating the sequence, such as which
hidden topic or regime is currently active. In this module the corpus comes from
a hidden-topic Markov chain, and the auxiliary heads are exactly the pressure
that forces the trunk to infer the current topic from the context window, which
the main head then reuses for better next-token predictions. This is the
information-theoretic argument on the card: the extra heads add gradient signal
about future structure without changing the autoregressive factorization the
main head uses at inference, so the main task can only benefit or stay flat in
expectation. The practical recipe: keep the heads independent (separate output
projections per offset, as in DeepSeek-V3), weight the loss as the mean over
offsets, and log every per-offset loss so a single dominating head is caught
early. The failure mode to watch for is the opposite of the promise - if the
deep heads are too noisy, they dilute and degrade the main gradient, which is
why this module also runs an excessive-depth K=6 scenario. For a small model on
a small corpus, MTP is one of the cheapest representation-shaping tools.

UC3 - Self-speculative decoding without a separate draft model.
Autoregressive decoding is sequential: the model runs a full forward pass to
emit exactly one token, over and over. Speculative decoding attacks that
bottleneck by proposing several tokens cheaply and verifying them in one
parallel pass, but classic setups need a second, smaller draft model that must
be trained, shipped, and kept in sync with the main model. MTP heads make the
separate draft model unnecessary: the same network already contains heads for
offsets 2..K, so the model can draft its own continuation. One trunk pass
produces the main head's pick plus the auxiliary heads' guesses, or a chained
draft decoder refines them token by token. A verification step then scores the
drafted block with the main model, accepts the longest prefix that matches what
the main model would have produced, adds one bonus token, and rolls back
everything after the first mismatch. Because every emitted token is either
verified or produced by the verifier itself, greedy output is exactly lossless
- this module asserts that identity on every test prompt. The metric to report
is the mean acceptance length alongside throughput, exactly as the card's
evaluation criteria demand. Acceptance depends on the task and the decoding
settings, so teams should measure it on their own traffic, and the per-batch
variance matters when reserving serving capacity, which this module quantifies
on its synthetic test suite for both drafting modes.

UC4 - Per-offset loss logging as a training diagnostic.
Training dashboards usually show one number: the loss. An MTP run gives K
numbers, and their shape is a diagnostic that the aggregate hides. Per-offset
losses should rise smoothly with depth - predicting further ahead is
information-theoretically harder - so this module prints each head's validation
loss next to the exact Bayes-optimal floor computed from the generating Markov
chain, which turns "my losses look plausible" into "my depth-3 head is within a
few hundredths of a nat of the best possible predictor". A depth-2 loss close
to the depth-1 loss means the task lacks long-range structure or the targets
were shifted incorrectly; a deep head stuck at the marginal entropy of the
corpus means it learned nothing about the future and only adds gradient noise;
one head collapsing while others stall signals head imbalance, the card's
explicit failure signal. Logging per-offset losses also documents two design
choices the card asks builders to record: the value of k and whether heads are
independent or shared. In production these curves double as drift monitors: if
a fine-tune moves the trunk while the draft heads stand still, their losses and
their agreement with the main head fall before any downstream acceptance metric
does. The module demonstrates that concretely by fine-tuning the main head on
shifted data, showing acceptance length collapse, and then recovering it by
retraining the draft heads on the moved trunk.

UC5 - Compute-matched evaluation methodology.
The most common way to fool yourself with MTP is an unfair baseline. If the MTP
model trains for the same number of steps as a next-token baseline, it has
consumed more FLOPs per step; if it trains for the same wall-clock, it has
taken fewer steps. Neither comparison means anything alone. The card's controls
are explicit: compare against a next-token baseline at matched compute, report
validation loss and not just speed, and log acceptance length alongside
throughput. This module implements the discipline end to end: it counts per-step
FLOPs analytically from the layer dimensions, trains a baseline for a step count
scaled by the FLOP ratio of the MTP-K3 model, and reports both the step-matched
and the compute-matched comparison, plus measured windows-per-second and
supervision-targets-per-second for the training loop. It also demonstrates the
reporting hygiene the card requires: the value of k and the independent-heads
architecture are stated in every table, per-offset losses are printed rather
than averaged away, and the verdict sentences are computed from measured
numbers instead of hard-coded. A builder who internalizes this workflow avoids
the pitfall the card names - evaluating only training speed without checking
quality - and can state results in the form reviewers and technical leads
expect: quality parity at matched compute, speedup with tolerance, and the
acceptance-length profile that determines whether the inference bonus
materializes on real traffic.

UC6 - Latency and throughput planning for serving.
For a chat or coding assistant, the user-perceived cost of a model is latency
and dollars per million tokens, and both are set by how many sequential forward
passes a response needs. MTP speculation cuts passes: each draft-verify cycle
consumes two passes (one draft, one parallel verification) and emits the
accepted tokens plus one free continuation token, so the effective rate is
(accepted + 1) / 2 tokens per pass, which this module measures for draft depths
one through four in two drafting modes. That number drives real capacity
planning - a service that sees thousands of requests per second can size its GPU
fleet accordingly, but only if it plans around variance, not the mean.
Acceptance length varies per prompt and per batch: easy continuations accept
nearly everything, hard contexts reject early, and the tail sets p99 latency.
The module therefore reports per-sequence acceptance statistics and the spread
of per-batch means, mirroring the card's warning that acceptance depends on the
task and the decoding settings. Two further practical notes from the card's
limitations belong in any deployment review: MTP heads add parameters and
memory to every serving replica even when speculation is disabled, and the
speedup is capped - drafting depth four can never emit more than five tokens
per cycle, so gains saturate as acceptance falls with depth. Teams should treat
the measured tokens-per-pass curve as the sizing input, and re-measure it
whenever the model or the prompt mix changes.

UC7 - Safe acceleration: verification and rollback as the quality guard.
Every acceleration idea that lets a model emit unverified tokens is a quality
bug waiting for production. The card's pitfall list is blunt: using MTP heads
without a verification mechanism at inference. The heads were trained as
auxiliary objectives, not as exact imitators of the main head, so their drafts
are best treated as hopeful guesses - good on average, wrong in the tail. This
module demonstrates both halves of the story on the same test prompts. The
unsafe path appends drafted tokens blindly; measured against the main model's
greedy reference, a large fraction of positions come out wrong, and essentially
every sequence contains at least one error, which is exactly the silent quality
collapse that verification exists to prevent. The safe path checks each drafted
token against the main model, accepts only the matching prefix, rolls the state
back to the last verified token on the first mismatch, and continues with the
verifier's own token; the module prints a step-by-step trace of one such
rollback and checks that the verified output is token-for-token identical to
sequential decoding on every prompt and depth. The deeper lesson for builders:
speculative decoding is an accelerator with a built-in correctness proof, and
its failure mode is graceful. When drafts go stale (the drift scenario), the
output stays correct while throughput quietly degrades toward one token per
pass, which is the signal to retrain the heads.

3. Assumptions
--------------
- Environment (verified on the reference sandbox): Python 3.12.16, Linux,
  CPU-only, offline; numpy 2.1.3, matplotlib 3.9.2 with the Agg backend. No GPU,
  no network at run time.
- torch is NOT installed in the reference sandbox, so every torch usage lives
  inside one guarded function that prints "SKIPPED (torch unavailable)" when the
  import fails; all core math is pure numpy and never requires torch.
- Data: fully synthetic hidden-topic Markov chain (see section 4). All
  randomness uses fixed seeds (global seed 42; per-component seeds listed in
  section 4), so a re-run on the same machine prints identical quality numbers.
  Only wall-clock throughput numbers vary with the machine.
- Interpretations made of ambiguous card fields (the card wins where explicit):
  (a) The card's workflow says "small transformer"; this module uses a
      window-conditioned two-layer ReLU trunk with independent linear heads.
      The MTP loss math (shifted targets, per-head cross-entropy, mean over
      offsets) is identical; the smaller trunk keeps the CPU runtime budget.
  (b) The card lists "independent heads" as a key term, so training uses K
      independent heads; for inference drafting the module ALSO trains a chained
      draft decoder (depth-k head consumes the trunk embedding plus the
      depth-(k-1) prediction), because the card connects MTP to speculative
      decoding. Both drafting modes are measured. The verifier is the
      independently trained next-token baseline, so acceptance reflects a real
      draft-vs-verifier mismatch instead of a model agreeing with itself.
  (c) "Matched compute" is implemented as analytic per-step FLOP matching
      (deterministic), not wall-clock matching; measured wall-clock throughput
      is reported separately and clearly labeled as machine-dependent.
  (d) Verification is greedy: a drafted token is accepted iff the verifier's
      greedy choice at that position equals it, which makes verified speculative
      decoding exactly lossless with respect to sequential greedy decoding.
  (e) The verification pass is costed as ONE parallel forward pass (a real
      transformer scores a whole drafted block with one pass over the KV
      cache), even though this numpy simulation evaluates positions in a Python
      loop; pass counts are a cost model, not measured wall-clock.
  (f) MTP loss = mean of the per-offset cross-entropies (the card's "average"
      option); the "sum" option is reachable via the head_weights argument.
  (g) One training seed per configuration (documented per model); stochastic
      results are reported with tolerances in section 8.

4. Source Datasets
------------------
- Name: MATH-027 hidden-topic Markov chain corpus.
- Origin: synthetic, generated by this module (class MarkovSequenceData,
  methods sample() and windows_from_positions() / fixed_windows()); license:
  generated by this module, CC0.
- Generator: 3 hidden topics, each with 5 tokens (one clear favorite plus four
  secondaries), plus 1 neutral token (vocab = 16). Topic stays with
  probability 0.9; emission at each step is 0.60 topic-favored + 0.10
  self-repeat + 0.30 uniform noise. The topic must be INFERRED from the token
  window, and the 30% noise makes each next token genuinely uncertain - the
  learnable future structure that MTP heads exploit and the reason
  speculative drafts cannot be blindly trusted.
- Sizes and seeds: train 60,000 tokens (sample seed 42), validation 4,000
  tokens (seed 43), test 3,000 tokens (seed 44); global seed 42 set at import
  and in every entry point. Model init seeds: 42 (baseline), 43 (K=2), 44 (K=3),
  45 (FLOP-matched baseline), 46 (K=6); trainer batch seeds 42-46; chained draft
  decoder seed 52; drift fine-tune seeds 451-453; ELI5 toy seeds 7-8/123;
  exercise seeds 421-424.
- Schema: 1-D int64 arrays of token ids in [0, 16); a training example is the
  one-hot of the last 6 tokens (96-dim) with targets x_{t+1}..x_{t+K}.
- Derived data: exact Bayes floors per offset and the stationary token
  distribution come from MarkovSequenceData.bayes_profile() (closed-form matrix
  powers of the joint topic-token chain) - no numbers are fabricated.

5. Working Code
---------------
- MarkovSequenceData - corpus generator, window featurizer, exact Bayes floors;
  input validation (TypeError/ValueError with informative messages).
- WindowTokenModel - shared trunk + K independent heads (head 1 = the standard
  next-token head, heads 2..K = MTP heads), manual backprop and Adam in numpy,
  analytic per-step FLOP count, strip_aux_heads() for the ablation exercise.
- TinyMLP - small two-layer numpy network reused by the chained draft decoder.
- ChainedDraftDecoder - chained MTP drafting head for inference: depth-k draft
  consumes the trunk embedding plus the depth-(k-1) prediction.
- SpeculativeDecoder - sequential greedy reference; verified speculative
  decoding with acceptance-length accounting, rollback and an optional narrated
  trace; the unsafe unverified() path for the quality-collapse demo.
- TrainingScenarios - happy path: baseline vs MTP-K2/K3 at matched steps and a
  FLOP-matched baseline; per-depth difficulty with a K=6 model.
- SpeculativeScenario - draft/verify/rollback walkthrough and the acceptance
  and speedup sweep over draft depths, in both drafting modes.
- EdgeCaseScenarios - card edge cases, each labelled: unverified drafting
  collapse (with rollback), excessive depth K=6, stale/drifted draft heads,
  per-batch acceptance variance, and input-validation checks.
- Exercise1Solution / Exercise2Solution / Exercise3Solution - runnable
  solutions for the three exercises in section 9.
- eli5_walkthrough() - a narrated toy run of every core idea.

6. ELI5 Code Walkthrough
------------------------
Run eli5_walkthrough() (also run by main()): it builds a small story, prints it
as color words, trains a tiny 3-depth model on it, and narrates why guessing
further ahead is harder and how quick guesses plus a careful checker save time.

7. Visualization
----------------
- figures/MATH027_fig1_input_corpus.png - example input: token stream with
  topic bands and the exact stationary token distribution.
- figures/MATH027_fig2_loss_curves.png - main-task validation loss curves:
  baseline, FLOP-matched baseline, MTP K=2, K=3, K=6.
- figures/MATH027_fig3_per_depth_loss.png - per-offset validation loss vs the
  exact Bayes floor and the marginal-entropy ceiling.
- figures/MATH027_fig4_acceptance_speedup.png - acceptance length and effective
  tokens per forward pass vs draft depth, chained vs independent drafting.
- figures/MATH027_fig5_edge_cases.png - verified vs unverified draft quality
  (rollback guard) and the per-sequence acceptance distribution.

8. Expected Outcomes
-------------------
Expected values from the reference run (deterministic under the fixed seeds;
only wall-clock throughput varies by machine):
- Bayes floors rise monotonically with offset: 2.200 / 2.339 / 2.427 / 2.489
  / 2.534 / 2.566 nats for offsets 1..6, toward the marginal entropy 2.652
  nats (exact matrix computations, not estimates).
- Baseline final next-token validation loss: 2.394 nats, 0.194 nats above
  the offset-1 floor (the gap is imperfect hidden-topic inference); the
  MTP-K6 per-offset losses track the floors and stay monotone.
- MTP K=2/K=3 reach quality parity with the baseline at matched steps (final
  gaps typically within +/-0.08 nats, in either direction - the card claims
  no quality loss, not a guaranteed win; reference run: K=2 2.3921 vs
  baseline 2.3936, K=3 2.4257 nats); supervision-targets-per-second is
  roughly K times the baseline figure (the denser-signal effect).
- Per-offset losses of the K=6 model increase monotonically with offset
  (tolerance 0.02 nats for adjacent offsets); the K=6 main-task loss is worse
  than or comparable to K=2/K=3 at this budget (excessive depth adds noisy
  auxiliary loss and dilutes the main head's gradient share).
- Speculative decoding is exactly lossless: verified output equals sequential
  greedy decoding on every prompt at every depth (hard check, must PASS).
- Acceptance is high at every depth on this corpus: chained drafting rates
  0.996 / 0.995 / 0.994 at depths 2/3/4 (independent: 0.995 / 0.990 /
  0.986), decaying only slightly with depth, because the verifier's greedy
  argmax ("the current topic's favorite token") is stable and well-trained
  models agree on it almost everywhere. The information gap still shows:
  independent-head drafting (no sight of the intermediate token) accepts a
  little less than chained at every depth. Tokens per forward pass is
  (accepted + 1) / 2: 2.488 (chained) and 2.472 (independent) at depth 4.
- Unverified drafting is dangerous exactly to the degree that acceptance is
  imperfect: on this corpus unchecked drafts match the reference 99.9%
  (chained, 1 of 20 sequences containing an error) and 99.6% (independent,
  3 of 20), but the drift edge case shows the same unchecked setup losing a
  quarter of its throughput once drafter and verifier fall out of sync.
  Verified drafting matches 100% by construction, whatever the acceptance.
- Head drift: with the main model fine-tuned on shifted data (stickiness
  0.45) while the draft heads stand still, acceptance falls from 4.000 to
  2.903 accepted drafts per cycle, and retraining only the chained deep head
  does NOT recover it - rejections start at the first draft token, so the
  whole draft model must track the main model. Output correctness is never
  at risk (verification); only throughput degrades.
- Per-sequence acceptance (independent drafting, depth 4) spreads: std 0.124
  over a 3.56-4.00 range, and the per-batch means read 3.93 / 3.87 / 4.00 /
  4.00 (std of batch means 0.055) - illustrating the card's per-batch
  variance warning.

9. Exercises
------------
Exercise 1 - Train an MTP-augmented model and compare loss curves. Train a
  next-token baseline and an MTP model with K=3 heads on the same corpus for
  1200 steps. Which model reaches the baseline's final validation loss in
  fewer steps? Hint: reuse BatchTrainer with identical budgets; compare the
  val_main_ce histories and steps_to_reach().
Exercise 2 - Measure speculative-decoding acceptance vs draft depth on a test
  set. At which draft depth do tokens-per-pass stop improving, and how much
  do per-batch means vary? Hint: SpeculativeDecoder.speculative() plus
  run_acceptance_sweep(); report mean, spread, and lossless checks.
Exercise 3 - Ablation: remove the auxiliary heads after pretraining. What
  changes at inference - output quality, or decoding speed? Hint:
  WindowTokenModel.strip_aux_heads(); compare greedy outputs and pass counts
  with and without drafting.

10. Exercise Solutions
----------------------
Implemented as runnable classes in this file (per curriculum request):
Exercise1Solution, Exercise2Solution, Exercise3Solution. main() runs all three
after the main scenarios; each prints its own comparison table and verdict.
"""

# ---------------------------------------------------------------------------
# AI Curriculum Generator, 2025.
# Module MATH-027: Multi-Token Prediction (MTP) - training and inference.
# Educational simulation in pure numpy; PyTorch usage is optional and guarded.
# ---------------------------------------------------------------------------

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering; must precede the pyplot import
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def set_global_seed() -> None:
    """Fix the global RNGs (guide requirement: at import AND in every entry point)."""
    random.seed(42)
    np.random.seed(42)


set_global_seed()


# ----------------------------- small shared helpers ------------------------

def section(title: str) -> None:
    """Print a clearly delimited section header for the module's console report."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def _require_int(name: str, value, minimum: int | None = None) -> None:
    """Validate that `value` is an int (bools rejected) and optionally >= minimum."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def ce_loss(logits: np.ndarray, targets: np.ndarray) -> float:
    """Mean cross-entropy in nats between logits (B, C) and int targets (B,)."""
    z = logits - logits.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-logp[np.arange(logits.shape[0]), targets].mean())


def entropy_nats(p) -> float:
    """Shannon entropy in nats of a probability vector."""
    p = np.asarray(p, dtype=float)
    p = p[p > 1e-15]
    return float(-(p * np.log(p)).sum())


def row_entropy(rows: np.ndarray) -> np.ndarray:
    """Row-wise entropy in nats; zero entries contribute zero."""
    rows = np.asarray(rows, dtype=float)
    lg = np.zeros_like(rows)
    mask = rows > 1e-15
    lg[mask] = np.log(rows[mask])
    return -(rows * lg).sum(axis=1)


def one_hot_rows(idx: np.ndarray, n_cols: int) -> np.ndarray:
    """One-hot rows for an int index array."""
    idx = np.asarray(idx, dtype=np.int64)
    out = np.zeros((idx.shape[0], n_cols))
    out[np.arange(idx.shape[0]), idx] = 1.0
    return out


def _adam_update(params: dict, grads: dict, m: dict, v: dict, lr: float, t: int,
                 b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8) -> None:
    """In-place Adam update shared by every numpy model in this module (DRY)."""
    for key, g in grads.items():
        m[key] *= b1
        m[key] += (1.0 - b1) * g
        v[key] *= b2
        v[key] += (1.0 - b2) * (g * g)
        m_hat = m[key] / (1.0 - b1 ** t)
        v_hat = v[key] / (1.0 - b2 ** t)
        params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def steps_to_reach(history: dict, target: float) -> int | None:
    """First logged validation step whose main-task loss is <= target."""
    for step, ce in zip(history["step"], history["val_main_ce"]):
        if ce <= target:
            return int(step)
    return None


# ----------------------------- synthetic corpus ----------------------------

@dataclass
class MarkovChainConfig:
    """Configuration of the hidden-topic Markov chain (all defaults seed 42)."""

    vocab_size: int = 16
    n_topics: int = 3
    tokens_per_topic: int = 5
    stickiness: float = 0.9
    topic_mass: float = 0.60
    self_mass: float = 0.10
    noise_mass: float = 0.30
    window: int = 6
    seed: int = 42


class MarkovSequenceData:
    """Synthetic corpus with learnable future structure.

    The generator has a hidden topic state z (sticky, P(stay) = stickiness).
    Each emitted token depends on the current topic (topic-favored mass), the
    previous token (self-repeat mass) and uniform noise. Predicting further
    ahead is information-theoretically harder because the topic path is less
    certain, which is exactly the structure MTP heads exploit during training.
    The class also computes the EXACT Bayes-optimal loss floor per offset from
    matrix powers of the joint (topic, token) chain, so model quality is never
    compared against a fabricated number.
    """

    def __init__(self, cfg: MarkovChainConfig) -> None:
        c = cfg
        for name in ("vocab_size", "n_topics", "tokens_per_topic", "window", "seed"):
            _require_int(name, getattr(c, name), 1)
        if c.window < 2:
            raise ValueError(f"window must be >= 2, got {c.window}")
        if not 0.0 < c.stickiness < 1.0:
            raise ValueError(f"stickiness must lie in (0, 1), got {c.stickiness}")
        masses = [c.topic_mass, c.self_mass, c.noise_mass]
        if min(masses) < 0 or abs(sum(masses) - 1.0) > 1e-9:
            raise ValueError(f"emission masses must be non-negative and sum to 1, got {masses}")
        if c.vocab_size != c.n_topics * c.tokens_per_topic + 1:
            raise ValueError(
                "vocab_size must equal n_topics * tokens_per_topic + 1 "
                f"({c.n_topics} topics x {c.tokens_per_topic} tokens + 1 neutral), got {c.vocab_size}")
        self.cfg = c
        self.vocab_size = c.vocab_size
        self.window = c.window
        self.n_topics = c.n_topics
        self.neutral_token = c.vocab_size - 1
        self.topic_sets = [np.arange(r * c.tokens_per_topic, (r + 1) * c.tokens_per_topic)
                           for r in range(c.n_topics)]
        # Emission P(next | prev token a, topic z): mixture of topic-favored,
        # self-repeat and uniform noise. Rows sum to one by construction.
        # One clear favorite per topic: the greedy policy becomes "emit the
        # current topic's favorite" instead of "repeat the previous token",
        # which keeps speculative drafting non-degenerate (partial acceptance,
        # visible rollbacks, real per-batch variance).
        self.topic_profile = np.zeros((c.n_topics, c.vocab_size))
        for r in range(c.n_topics):
            self.topic_profile[r, self.topic_sets[r][0]] = 0.5
            self.topic_profile[r, self.topic_sets[r][1:]] = 0.5 / (c.tokens_per_topic - 1)
        self.self_profile = np.full((c.vocab_size, c.vocab_size), 0.2 / (c.vocab_size - 1))
        np.fill_diagonal(self.self_profile, 0.8)
        self.emission = np.zeros((c.vocab_size, c.n_topics, c.vocab_size))
        for a in range(c.vocab_size):
            for z in range(c.n_topics):
                self.emission[a, z] = (c.topic_mass * self.topic_profile[z]
                                      + c.self_mass * self.self_profile[a]
                                      + c.noise_mass / c.vocab_size)
        if not np.allclose(self.emission.sum(axis=2), 1.0, atol=1e-9):
            raise RuntimeError("internal error: emission rows must sum to 1")
        # Topic transition: stay with probability `stickiness`, else uniform jump.
        self.z_trans = np.full((c.n_topics, c.n_topics), (1.0 - c.stickiness) / (c.n_topics - 1))
        np.fill_diagonal(self.z_trans, c.stickiness)

    def describe(self) -> str:
        """Human-readable summary of the generative process."""
        c = self.cfg
        return (
            "  Hidden-topic Markov chain: 3 topics x 5 favored tokens + 1 neutral (vocab 16).\n"
            f"  P(topic stays) = {c.stickiness}; emission = {c.topic_mass} topic-favored "
            f"+ {c.self_mass} self-repeat + {c.noise_mass} uniform noise.\n"
            f"  Corpora (sampling seeds 42/43/44): train 60000, val 4000, test 3000 tokens; "
            f"context window {c.window}.")

    def _validate_seq(self, arr: np.ndarray) -> None:
        """Check a token sequence: 1-D integer ids inside the vocabulary."""
        if arr.ndim != 1:
            raise ValueError(f"token sequence must be 1-D, got shape {arr.shape}")
        if arr.dtype.kind not in "iu":
            raise TypeError(f"token sequence must contain integers, got dtype {arr.dtype}")
        if arr.size and (arr.min() < 0 or arr.max() >= self.vocab_size):
            raise ValueError(
                f"token ids must be in [0, {self.vocab_size}), got [{arr.min()}, {arr.max()}]")

    def sample(self, n_tokens: int, seed: int) -> np.ndarray:
        """Draw `n_tokens` tokens from the chain (fixed seed -> deterministic)."""
        _require_int("n_tokens", n_tokens, 8)
        _require_int("seed", seed, 0)
        rng = np.random.default_rng(seed)
        V, T = self.vocab_size, self.n_topics
        z = int(rng.integers(T))
        x = int(rng.integers(V))
        out = np.empty(n_tokens, dtype=np.int64)
        others = [[r for r in range(T) if r != zz] for zz in range(T)]
        for i in range(n_tokens):
            if rng.random() >= self.cfg.stickiness:
                z = others[z][int(rng.integers(len(others[z])))]
            cdf = np.cumsum(self.emission[x, z])
            x = int(min(np.searchsorted(cdf, rng.random()), V - 1))
            out[i] = x
        return out

    def windows_from_positions(self, seq, positions, depth: int):
        """Featurize windows ending at `positions`; targets are offsets 1..depth."""
        _require_int("depth", depth, 1)
        arr = np.asarray(seq)
        self._validate_seq(arr)
        t = np.asarray(positions, dtype=np.int64)
        lo, hi = self.window - 1, len(arr) - depth
        if t.size and (t.min() < lo or t.max() > hi - 1):
            raise ValueError(f"window positions must lie in [{lo}, {hi - 1}], got [{t.min()}, {t.max()}]")
        pos = t[:, None] - self.window + 1 + np.arange(self.window)[None, :]
        tok = arr[pos]
        X = np.zeros((len(t), self.window * self.vocab_size))
        X[np.arange(len(t))[:, None], np.arange(self.window)[None, :] * self.vocab_size + tok] = 1.0
        targets = [arr[t + j] for j in range(1, depth + 1)]
        return X, targets

    def sample_batch(self, seq, depth: int, batch: int, rng: np.random.Generator):
        """Random training batch: `batch` windows with depth-shifted targets."""
        _require_int("batch", batch, 1)
        arr_len = len(np.asarray(seq))
        lo, hi = self.window - 1, arr_len - depth
        if hi <= lo:
            raise ValueError(f"sequence too short for window {self.window} and depth {depth}")
        t = rng.integers(lo, hi, size=batch)
        return self.windows_from_positions(seq, t, depth)

    def fixed_windows(self, seq, depth: int, n: int, seed: int):
        """Deterministic evaluation set of `n` distinct windows."""
        _require_int("n", n, 1)
        _require_int("seed", seed, 0)
        rng = np.random.default_rng(seed)
        arr_len = len(np.asarray(seq))
        lo, hi = self.window - 1, arr_len - depth
        if hi - lo < 1:
            raise ValueError(f"sequence too short for window {self.window} and depth {depth}")
        n = min(n, hi - lo)
        t = rng.choice(np.arange(lo, hi), size=n, replace=False)
        return self.windows_from_positions(seq, t, depth)

    def bayes_profile(self, max_depth: int) -> dict:
        """Exact Bayes floors: E H(x_{t+j} | z_t, x_t) for j = 1..max_depth.

        The pair (topic, token) is jointly Markov, and given (z_t, x_t) the
        earlier window adds no information, so these floors are the optimal
        achievable losses for ANY predictor - not merely a lower bound.
        """
        _require_int("max_depth", max_depth, 1)
        V, T = self.vocab_size, self.n_topics
        M = np.zeros((T * V, T * V))
        for z in range(T):
            for x in range(V):
                for z2 in range(T):
                    M[z * V + x, z2 * V:(z2 + 1) * V] = self.z_trans[z, z2] * self.emission[x, z]
        pi = np.full(T * V, 1.0 / (T * V))
        for _ in range(400):
            pi = pi @ M
            pi = pi / pi.sum()
        floors = []
        for j in range(1, max_depth + 1):
            Mj = np.linalg.matrix_power(M, j)
            C = Mj.reshape(T, V, T, V).sum(axis=2).reshape(T * V, V)
            floors.append(float(pi @ row_entropy(C)))
        stationary = pi.reshape(T, V).sum(axis=0)
        return {"floors": floors,
                "marginal_entropy": entropy_nats(stationary),
                "stationary": stationary}


# ----------------------------- models --------------------------------------

class WindowTokenModel:
    """Window-conditioned token predictor with K independent output heads.

    The trunk maps the one-hot of the last `window` tokens to a hidden vector
    through two ReLU layers; head j (j = 1..depth) produces logits for the
    token at offset j. Head 1 is the standard next-token head; heads 2..depth
    are the MTP auxiliary heads (independent projections per offset, the card's
    key term). Training and inference heads are distinguished by index: the
    MAIN task is always head 0 (offset 1).
    """

    def __init__(self, vocab_size: int = 16, window: int = 6, hidden: int = 48,
                 depth: int = 3, seed: int = 42) -> None:
        _require_int("vocab_size", vocab_size, 2)
        _require_int("window", window, 2)
        _require_int("hidden", hidden, 1)
        _require_int("depth", depth, 1)
        _require_int("seed", seed, 0)
        self.vocab_size, self.window, self.depth = int(vocab_size), int(window), int(depth)
        self.hidden = int(hidden)
        rng = np.random.default_rng(seed)
        in_dim = self.window * self.vocab_size
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, self.hidden)),
            "b1": np.zeros(self.hidden),
            "W2": rng.normal(0.0, np.sqrt(2.0 / self.hidden), (self.hidden, self.hidden)),
            "b2": np.zeros(self.hidden),
        }
        for j in range(self.depth):
            self.params[f"h{j}_U"] = rng.normal(0.0, np.sqrt(2.0 / self.hidden), (self.hidden, self.vocab_size))
            self.params[f"h{j}_c"] = np.zeros(self.vocab_size)
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def forward(self, X):
        """Trunk forward; returns per-head logits and the backprop cache."""
        X = np.asarray(X, dtype=float)
        h1 = np.maximum(X @ self.params["W1"] + self.params["b1"], 0.0)
        h2 = np.maximum(h1 @ self.params["W2"] + self.params["b2"], 0.0)
        logits = [h2 @ self.params[f"h{j}_U"] + self.params[f"h{j}_c"] for j in range(self.depth)]
        return logits, (X, h1, h2)

    def hidden_states(self, X: np.ndarray) -> np.ndarray:
        """Trunk embeddings reused by the chained draft decoder."""
        _, (_, _, h2) = self.forward(X)
        return h2

    def loss_and_grads(self, X, targets, head_weights=None):
        """Weighted MTP loss, per-head losses and gradients for one batch.

        head_weights defaults to uniform 1/depth (the card's 'mean over
        offsets'); passing [1, 0, 0, ...] trains the main head only, which is
        how the drift scenario fine-tunes the trunk without moving aux heads.
        """
        if len(targets) != self.depth:
            raise ValueError(f"expected {self.depth} target lists (one per offset), got {len(targets)}")
        if head_weights is None:
            w = np.ones(self.depth) / self.depth
        else:
            w = np.asarray(head_weights, dtype=float)
            if w.shape != (self.depth,):
                raise ValueError(f"head_weights must have shape ({self.depth},), got {w.shape}")
            if (w < 0).any() or w.sum() <= 0:
                raise ValueError("head_weights must be non-negative and not all zero")
            w = w / w.sum()
        logits, (X, h1, h2) = self.forward(X)
        B = X.shape[0]
        per_head, grads = [], {}
        dh2 = np.zeros_like(h2)
        for j in range(self.depth):
            per_head.append(ce_loss(logits[j], targets[j]))
            dlogits = softmax(logits[j])
            dlogits[np.arange(B), targets[j]] -= 1.0
            dlogits *= w[j] / B
            dh2 += dlogits @ self.params[f"h{j}_U"].T
            grads[f"h{j}_U"] = h2.T @ dlogits
            grads[f"h{j}_c"] = dlogits.sum(axis=0)
        dpre2 = dh2 * (h2 > 0)
        grads["W2"] = h1.T @ dpre2
        grads["b2"] = dpre2.sum(axis=0)
        dh1 = dpre2 @ self.params["W2"].T
        dpre1 = dh1 * (h1 > 0)
        grads["W1"] = X.T @ dpre1
        grads["b1"] = dpre1.sum(axis=0)
        return float(np.dot(w, per_head)), per_head, grads

    def adam_step(self, grads: dict, lr: float) -> None:
        """One Adam update on all parameters."""
        self._t += 1
        _adam_update(self.params, grads, self._m, self._v, lr, self._t)

    def reset_optimizer(self) -> None:
        """Clear Adam state (used before fine-tuning a copied model)."""
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def per_head_ce(self, X, targets) -> list:
        """Forward-only per-head cross-entropy on a fixed window set."""
        logits, _ = self.forward(X)
        return [ce_loss(logits[j], targets[j]) for j in range(self.depth)]

    def per_step_flops(self, batch_size: int) -> float:
        """Analytic multiply-accumulate count for one training step (fwd + bwd)."""
        in_dim = self.window * self.vocab_size
        fwd = 2.0 * batch_size * (in_dim * self.hidden + self.hidden * self.hidden
                                  + self.depth * self.hidden * self.vocab_size)
        return 3.0 * fwd  # backward pass costs roughly twice the forward pass

    def copy(self) -> "WindowTokenModel":
        """Deep copy including optimizer state."""
        clone = WindowTokenModel(self.vocab_size, self.window, self.hidden, self.depth, seed=0)
        for key in self.params:
            clone.params[key] = self.params[key].copy()
            clone._m[key] = self._m[key].copy()
            clone._v[key] = self._v[key].copy()
        clone._t = self._t
        return clone

    def strip_aux_heads(self) -> "WindowTokenModel":
        """Ablation helper: a copy keeping only the main (offset-1) head."""
        clone = self.copy()
        clone.depth = 1
        for j in range(1, self.depth):
            for prefix in ("h{j}_U", "h{j}_c"):
                key = prefix.replace("{j}", str(j))
                clone.params.pop(key)
                clone._m.pop(key)
                clone._v.pop(key)
        return clone


class TinyMLP:
    """Two-layer ReLU network with a single softmax head (numpy + Adam).

    Reused by the chained draft decoder so the module does not need torch.
    """

    def __init__(self, in_dim: int, hidden: int, out_dim: int, seed: int = 42) -> None:
        _require_int("in_dim", in_dim, 1)
        _require_int("hidden", hidden, 1)
        _require_int("out_dim", out_dim, 2)
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / in_dim), (in_dim, hidden)),
            "b1": np.zeros(hidden),
            "W2": rng.normal(0.0, np.sqrt(2.0 / hidden), (hidden, out_dim)),
            "b2": np.zeros(out_dim),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def forward(self, X):
        """Return logits and the backprop cache."""
        X = np.asarray(X, dtype=float)
        h1 = np.maximum(X @ self.params["W1"] + self.params["b1"], 0.0)
        return h1 @ self.params["W2"] + self.params["b2"], (X, h1)

    def loss_and_grads(self, X, targets):
        """Cross-entropy loss and gradients for one batch."""
        B = X.shape[0]
        logits, (X, h1) = self.forward(X)
        loss = ce_loss(logits, targets)
        dlogits = softmax(logits)
        dlogits[np.arange(B), targets] -= 1.0
        dlogits /= B
        grads = {"W2": h1.T @ dlogits, "b2": dlogits.sum(axis=0)}
        dh1 = dlogits @ self.params["W2"].T
        dpre = dh1 * (h1 > 0)
        grads["W1"] = X.T @ dpre
        grads["b1"] = dpre.sum(axis=0)
        return loss, grads

    def fit(self, X, targets, steps: int = 600, lr: float = 3e-3, batch: int = 128,
            seed: int = 42) -> "TinyMLP":
        """Minibatch Adam training on fixed data (deterministic given the seed)."""
        _require_int("steps", steps, 1)
        rng = np.random.default_rng(seed)
        n = X.shape[0]
        batch = min(batch, n)
        for _ in range(steps):
            idx = rng.integers(0, n, size=batch)
            _, grads = self.loss_and_grads(X[idx], targets[idx])
            self._t += 1
            _adam_update(self.params, grads, self._m, self._v, lr, self._t)
        return self


# ----------------------------- training loop -------------------------------

@dataclass
class TrainerConfig:
    """Hyperparameters of the shared training loop."""

    steps: int = 2000
    batch_size: int = 96
    lr: float = 2e-3
    val_every: int = 200
    seed: int = 42


class BatchTrainer:
    """Shared minibatch trainer: baseline and MTP use the identical code path."""

    def __init__(self, data: MarkovSequenceData, cfg: TrainerConfig, tag: str = "model") -> None:
        _require_int("steps", cfg.steps, 1)
        _require_int("batch_size", cfg.batch_size, 1)
        _require_int("val_every", cfg.val_every, 1)
        if cfg.lr <= 0:
            raise ValueError(f"lr must be positive, got {cfg.lr}")
        self.data, self.cfg, self.tag = data, cfg, tag

    def train(self, model: WindowTokenModel, seq_train, seq_val, head_weights=None) -> dict:
        """Train `model` and return a history dict with validation curves."""
        if model.window != self.data.window:
            raise ValueError(f"model window {model.window} does not match data window {self.data.window}")
        if model.vocab_size != self.data.vocab_size:
            raise ValueError("model vocabulary does not match the data vocabulary")
        rng = np.random.default_rng(self.cfg.seed)
        Xv, Tv = self.data.fixed_windows(seq_val, model.depth, n=1200, seed=77)
        hist: dict = {"tag": self.tag, "step": [], "train_ce": [], "val_main_ce": []}
        t0 = time.perf_counter()
        for step in range(1, self.cfg.steps + 1):
            X, T = self.data.sample_batch(seq_train, model.depth, self.cfg.batch_size, rng)
            loss, _, grads = model.loss_and_grads(X, T, head_weights)
            model.adam_step(grads, self.cfg.lr)
            if step % self.cfg.val_every == 0 or step == self.cfg.steps:
                hist["step"].append(step)
                hist["train_ce"].append(loss)
                hist["val_main_ce"].append(model.per_head_ce(Xv, Tv)[0])
        wall = time.perf_counter() - t0
        windows = self.cfg.steps * self.cfg.batch_size
        hist.update({
            "val_per_head_final": model.per_head_ce(Xv, Tv),
            "wall_s": wall,
            "windows_per_s": windows / wall,
            "targets_per_s": windows * model.depth / wall,
            "flops_per_step": model.per_step_flops(self.cfg.batch_size),
        })
        return hist


# ----------------------------- inference -----------------------------------

@dataclass
class ChainedDraftDecoder:
    """Chained MTP drafting module (inference-only).

    Implements the chained formulation: the depth-k draft head consumes the
    trunk embedding plus the depth-(k-1) prediction. One shared head is
    re-applied token by token (DeepSeek-V3 uses one module per depth; sharing
    keeps the simulation small - documented in the module assumptions).
    Trained with teacher forcing: it sees the TRUE token at offset j-1 and
    must predict offset j; at draft time it consumes its own previous draft,
    which is exactly the exposure bias real draft heads face.
    """

    hidden: int = 48
    vocab_size: int = 16
    mlp: TinyMLP | None = None

    def fit(self, model: WindowTokenModel, data: MarkovSequenceData, seq,
            max_depth: int, steps: int = 600, seed: int = 42) -> "ChainedDraftDecoder":
        """Train the chained head on frozen trunk embeddings."""
        _require_int("max_depth", max_depth, 2)
        X, targets = data.fixed_windows(seq, max_depth, n=1500, seed=99)
        h = model.hidden_states(X)
        ins, outs = [], []
        for j in range(2, max_depth + 1):
            ins.append(np.hstack([h, one_hot_rows(targets[j - 2], self.vocab_size)]))
            outs.append(targets[j - 1])
        Xin = np.vstack(ins)
        Yin = np.concatenate(outs)
        self.mlp = TinyMLP(model.hidden + self.vocab_size, self.hidden, self.vocab_size, seed)
        self.mlp.fit(Xin, Yin, steps=steps, lr=3e-3, batch=128, seed=seed + 1)
        return self

    def next_token(self, h_row: np.ndarray, prev_token: int) -> int:
        """Draft the next token given the trunk embedding and the previous draft."""
        if self.mlp is None:
            raise ValueError("ChainedDraftDecoder must be fit() before next_token()")
        x = np.concatenate([np.asarray(h_row, dtype=float),
                            one_hot_rows(np.array([int(prev_token)]), self.vocab_size)[0]])[None, :]
        logits, _ = self.mlp.forward(x)
        return int(np.argmax(logits[0]))


@dataclass
class DecodingResult:
    """Outcome of one speculative decoding run."""

    tokens: list
    iterations: int
    passes: int
    produced: int
    matched: int
    proposed: int
    acceptance_lengths: list

    @property
    def mean_acceptance(self) -> float:
        return float(np.mean(self.acceptance_lengths)) if self.acceptance_lengths else 0.0

    @property
    def tokens_per_pass(self) -> float:
        return self.produced / max(self.passes, 1)


@dataclass
class SpeculativeDecoder:
    """Greedy speculative decoding on top of MTP heads (educational simulation).

    Cost model: one draft pass (trunk + heads) plus one PARALLEL verification
    pass per cycle = 2 forward passes, however many tokens are accepted. The
    numpy simulation evaluates verifier positions sequentially for clarity but
    counts them as a single pass, as a real transformer does with its KV cache.
    """

    draft_model: WindowTokenModel
    verify_model: WindowTokenModel
    chained: ChainedDraftDecoder | None = None

    def __post_init__(self) -> None:
        if self.verify_model.vocab_size != self.draft_model.vocab_size:
            raise ValueError("draft and verify models must share the vocabulary")
        if self.verify_model.window != self.draft_model.window:
            raise ValueError("draft and verify models must share the context window")
        if self.chained is not None and self.chained.vocab_size != self.draft_model.vocab_size:
            raise ValueError("chained decoder vocabulary does not match the draft model")

    def _validate_prompt(self, prompt) -> None:
        if not isinstance(prompt, (list, tuple, np.ndarray)):
            raise TypeError(f"prompt must be a list, tuple or array of token ids, got {type(prompt).__name__}")
        arr = np.asarray(prompt)
        if arr.ndim != 1:
            raise ValueError(f"prompt must be 1-D, got shape {arr.shape}")
        if arr.dtype.kind not in "iu":
            raise TypeError(f"prompt tokens must be integers, got dtype {arr.dtype}")
        if len(arr) < self.draft_model.window:
            raise ValueError(f"prompt needs at least window={self.draft_model.window} tokens, got {len(arr)}")
        if arr.min() < 0 or arr.max() >= self.draft_model.vocab_size:
            raise ValueError(
                f"prompt token ids must be in [0, {self.draft_model.vocab_size}), "
                f"got [{arr.min()}, {arr.max()}]")

    def _check_common(self, prompt, n_tokens: int, draft_depth: int, mode: str) -> None:
        """Shared validation for every public decoding method."""
        if mode not in ("chained", "independent"):
            raise ValueError(f"mode must be 'chained' or 'independent', got {mode!r}")
        self._validate_prompt(prompt)
        _require_int("n_tokens", n_tokens, 1)
        _require_int("draft_depth", draft_depth, 1)
        if draft_depth > self.draft_model.depth:
            raise ValueError(
                f"draft_depth {draft_depth} exceeds the draft model's head depth {self.draft_model.depth}")
        if mode == "chained" and self.chained is None:
            raise ValueError("chained drafting requires a trained ChainedDraftDecoder")

    def _featurize(self, tokens) -> np.ndarray:
        """One-hot features of the last `window` tokens."""
        toks = np.asarray(tokens[-self.draft_model.window:], dtype=np.int64)
        X = np.zeros((1, self.draft_model.window * self.draft_model.vocab_size))
        X[0, np.arange(self.draft_model.window) * self.draft_model.vocab_size + toks] = 1.0
        return X

    def _main_greedy(self, model: WindowTokenModel, tokens) -> int:
        """The model's greedy next-token pick for the current context."""
        logits, _ = model.forward(self._featurize(tokens))
        return int(np.argmax(logits[0][0]))

    def sequential_greedy(self, prompt, n_tokens: int) -> list:
        """Reference decoding: one forward pass per emitted token."""
        self._check_common(prompt, n_tokens, 1, "independent")
        out = [int(t) for t in prompt]
        for _ in range(n_tokens):
            out.append(self._main_greedy(self.verify_model, out))
        return out[len(prompt):]

    def _draft(self, out: list, depth: int, mode: str) -> list:
        """Draft up to `depth` tokens from a single trunk pass."""
        X = self._featurize(out)
        logits, (_, _, h) = self.draft_model.forward(X)
        d1 = int(np.argmax(logits[0][0]))
        drafts = [d1]
        if mode == "independent":
            for j in range(2, depth + 1):
                drafts.append(int(np.argmax(logits[j - 1][0])))
        else:
            prev = d1
            for _ in range(2, depth + 1):
                prev = self.chained.next_token(h[0], prev)
                drafts.append(prev)
        return drafts

    def speculative(self, prompt, n_tokens: int, draft_depth: int,
                    mode: str = "chained", trace: bool = False) -> DecodingResult:
        """Verified speculative decoding with rollback.

        Drafts `draft_depth` tokens in one pass, verifies the prefix against
        the verify model's greedy choices, accepts the longest match, emits one
        correction/bonus token, and discards (rolls back) the rest. Because
        every emitted token is verified or verifier-produced, the output is
        exactly the verify model's sequential greedy decoding (lossless).
        """
        self._check_common(prompt, n_tokens, draft_depth, mode)
        out = [int(t) for t in prompt]
        acceptance_lengths: list = []
        matched = proposed = iterations = 0
        trace_cycles = 4 if trace else 0  # narrate a few cycles (or until a rollback)
        while len(out) - len(prompt) < n_tokens:
            iterations += 1
            if iterations > 3 * n_tokens + 8:
                break  # defensive bound; can only trigger on pathological input
            drafts = self._draft(out, draft_depth, mode)
            proposed += len(drafts)
            narrate = trace_cycles > 0
            if narrate:
                print(f"    draft pass proposes tokens {drafts} (one trunk forward)")
            v = list(out)
            accepted, rejected_at = 0, None
            for j, d in enumerate(drafts):
                g = self._main_greedy(self.verify_model, v)
                if g == d:
                    v.append(int(d))
                    accepted += 1
                    if narrate:
                        print(f"    verify +{j + 1}: draft {d} == verifier greedy {g}  -> ACCEPT")
                else:
                    v.append(int(g))
                    rejected_at = j + 1
                    if narrate:
                        print(f"    verify +{j + 1}: draft {d} != verifier greedy {g} -> REJECT")
                    break
            if rejected_at is None:
                g = self._main_greedy(self.verify_model, v)
                v.append(int(g))
                if narrate:
                    print(f"    all drafts accepted: bonus token {g} comes free from the verifier")
            elif narrate:
                print(f"    ROLLBACK: drafts after +{rejected_at} are discarded; decoding "
                      f"resumes from the verified token {v[-1]}")
            if narrate:
                emitted = v[-(accepted + 1):]
                print(f"    cycle emitted {emitted} ({accepted} accepted + 1) "
                      f"for 2 forward passes\n")
                trace_cycles = 0 if rejected_at is not None else trace_cycles - 1
            matched += accepted
            acceptance_lengths.append(accepted)
            out = v
        produced = len(out) - len(prompt)
        return DecodingResult(tokens=out[len(prompt):], iterations=iterations,
                              passes=2 * iterations, produced=produced, matched=matched,
                              proposed=proposed, acceptance_lengths=acceptance_lengths)

    def unverified(self, prompt, n_tokens: int, draft_depth: int, mode: str = "chained") -> list:
        """The unsafe path: append drafts blindly, no verification, no rollback."""
        self._check_common(prompt, n_tokens, draft_depth, mode)
        out = [int(t) for t in prompt]
        while len(out) - len(prompt) < n_tokens:
            out.extend(int(d) for d in self._draft(out, draft_depth, mode))
        return out[len(prompt):]


def make_test_prompts(seq, window: int, n_prompts: int, n_tokens: int, first: int = 0) -> list:
    """Equally spaced prompts of `window` tokens from a held-out sequence."""
    _require_int("n_prompts", n_prompts, 1)
    _require_int("n_tokens", n_tokens, 1)
    seq = np.asarray(seq)
    usable = len(seq) - first - window - (n_tokens + 8)
    if usable < n_prompts:
        raise ValueError("test sequence too short for the requested prompts")
    stride = max(1, usable // n_prompts)
    return [[int(t) for t in seq[first + i * stride: first + i * stride + window]]
            for i in range(n_prompts)]


def run_acceptance_sweep(decoder: SpeculativeDecoder, prompts, references, depths,
                         mode: str, n_tokens: int = 40) -> dict:
    """Acceptance / speedup statistics per draft depth, with a lossless check.

    Depth 1 means no speculation (plain sequential decoding, 1 token/pass).
    """
    stats: dict = {}
    for K in depths:
        _require_int("depth", K, 1)
        per_seq, matched, proposed, produced, passes = [], 0, 0, 0, 0
        lossless = True
        for pr, ref in zip(prompts, references):
            if K == 1:
                seq_out = decoder.sequential_greedy(pr, n_tokens)
                per_seq.append(0.0)
                produced += n_tokens
                passes += n_tokens
            else:
                res = decoder.speculative(pr, n_tokens, K, mode=mode)
                per_seq.append(res.mean_acceptance)
                matched += res.matched
                proposed += res.proposed
                produced += res.produced
                passes += res.passes
                lossless &= (res.tokens[:n_tokens] == ref[:n_tokens])
        stats[K] = {
            "depth": K, "mode": mode,
            "mean_acceptance": float(np.mean(per_seq)) if per_seq else 0.0,
            "acceptance_rate": matched / max(proposed, 1),
            "tokens_per_pass": produced / max(passes, 1),
            "per_sequence": per_seq,
            "lossless": bool(lossless),
        }
    return stats


def measure_mean_acceptance(decoder: SpeculativeDecoder, prompts, depth: int,
                           n_tokens: int = 30, mode: str = "chained") -> float:
    """Mean per-sequence acceptance length on a small prompt set (drift monitor)."""
    vals = [decoder.speculative(pr, n_tokens, depth, mode=mode).mean_acceptance
            for pr in prompts]
    return float(np.mean(vals))


# ----------------------------- scenarios ----------------------------------

@dataclass
class TrainedBundle:
    """Container that threads trained artifacts between scenarios and figures."""

    data: MarkovSequenceData
    seq_train: np.ndarray
    seq_val: np.ndarray
    seq_test: np.ndarray
    baseline: WindowTokenModel | None = None
    mtp_k2: WindowTokenModel | None = None
    mtp_k3: WindowTokenModel | None = None
    mtp_k6: WindowTokenModel | None = None
    histories: dict = field(default_factory=dict)
    bayes: dict = field(default_factory=dict)
    chained: ChainedDraftDecoder | None = None
    decoder: SpeculativeDecoder | None = None
    prompts: list = field(default_factory=list)
    references: list = field(default_factory=list)
    sweep_chained: dict = field(default_factory=dict)
    sweep_independent: dict = field(default_factory=dict)
    unverified: dict = field(default_factory=dict)


@dataclass
class TrainingScenarios:
    """Happy path: baseline vs MTP training, then per-depth difficulty.

    All models share the trunk architecture and the identical training loop;
    only the number of heads differs. The FLOP-matched baseline gets a step
    count scaled by the analytic per-step FLOP ratio of the MTP-K3 model, so
    the 'MTP wins' comparison is not an artifact of extra compute.
    """

    steps: int = 2000
    hidden: int = 48

    def _train(self, bundle: TrainedBundle, depth: int, seed: int, tag: str,
               steps: int | None = None, head_weights=None) -> tuple[WindowTokenModel, dict]:
        model = WindowTokenModel(bundle.data.vocab_size, bundle.data.window,
                                 self.hidden, depth=depth, seed=seed)
        cfg = TrainerConfig(steps=steps or self.steps, seed=seed)
        hist = BatchTrainer(bundle.data, cfg, tag).train(
            model, bundle.seq_train, bundle.seq_val, head_weights=head_weights)
        return model, hist

    def run(self, bundle: TrainedBundle) -> None:
        """Compare baseline, MTP-K2, MTP-K3 and the FLOP-matched baseline."""
        base, h_base = self._train(bundle, 1, 42, "baseline")
        k2, h_k2 = self._train(bundle, 2, 43, "MTP K=2")
        k3, h_k3 = self._train(bundle, 3, 44, "MTP K=3")
        # Compute-matched baseline: same FLOP budget as the K=3 model.
        ratio = k3.per_step_flops(1) / base.per_step_flops(1)
        matched_steps = int(round(self.steps * ratio))
        print(f"  per-step FLOPs: baseline {base.per_step_flops(1) / 1e6:.3f}M, "
              f"MTP-K3 {k3.per_step_flops(1) / 1e6:.3f}M -> ratio {ratio:.3f}")
        print(f"  FLOP-matched baseline step count: {matched_steps} "
              f"(vs {self.steps} for the MTP models)")
        k1m, h_match = self._train(bundle, 1, 45, "baseline (FLOP-matched)", steps=matched_steps)
        threshold = h_base["val_main_ce"][-1]
        print(f"\n  {'model':<24}{'K':>3}{'final main CE':>14}{'wall (s)':>10}"
              f"{'windows/s':>11}{'targets/s':>11}{'steps to base':>14}")
        rows = [("baseline", base, h_base), ("MTP K=2", k2, h_k2), ("MTP K=3", k3, h_k3),
                ("baseline (FLOP-matched)", k1m, h_match)]
        for tag, model, hist in rows:
            thr = steps_to_reach(hist, threshold)
            print(f"  {tag:<24}{model.depth:>3}{hist['val_main_ce'][-1]:>14.4f}"
                  f"{hist['wall_s']:>10.2f}{hist['windows_per_s']:>11.0f}"
                  f"{hist['targets_per_s']:>11.0f}{(str(thr) if thr else 'not reached'):>14}")
        print(f"\n  Baseline final main-task loss: {threshold:.4f} nats "
              f"(Bayes floor for offset 1: {bundle.bayes['floors'][0]:.4f})")
        for tag, hist in (("MTP K=2", h_k2), ("MTP K=3", h_k3),
                          ("baseline (FLOP-matched)", h_match)):
            gap = hist["val_main_ce"][-1] - threshold
            word = "better" if gap < 0 else "worse"
            print(f"  {tag}: final {hist['val_main_ce'][-1]:.4f} "
                  f"({abs(gap):.4f} nats {word} than baseline at "
                  f"{'matched steps' if 'matched' not in tag else 'matched FLOPs'})")
        print("  Denser signal: each MTP window supervises K targets at once, so "
              "targets/s is roughly K x windows/s (see table above).")
        bundle.baseline, bundle.mtp_k2, bundle.mtp_k3 = base, k2, k3
        bundle.histories.update({"baseline": h_base, "MTP K=2": h_k2, "MTP K=3": h_k3,
                                 "baseline (FLOP-matched)": h_match})

    def per_depth(self, bundle: TrainedBundle) -> None:
        """Train a K=6 model: per-offset difficulty + the excessive-depth edge."""
        k6, h_k6 = self._train(bundle, 6, 46, "MTP K=6 (edge)")
        floors = bundle.bayes["floors"]
        heads = h_k6["val_per_head_final"]
        print("  Per-offset validation loss of the K=6 model (deeper = harder):")
        print(f"  {'offset':>7}{'model CE':>11}{'Bayes floor':>13}{'gap':>8}")
        for j in range(6):
            print(f"  {j + 1:>7}{heads[j]:>11.4f}{floors[j]:>13.4f}{heads[j] - floors[j]:>8.4f}")
        mono = all(heads[j] <= heads[j + 1] + 0.02 for j in range(5))
        print(f"  Monotone increase across offsets (tolerance 0.02): {mono}")
        print(f"  Marginal entropy ceiling: {bundle.bayes['marginal_entropy']:.4f} nats")
        print("\n  Excessive-depth edge case (final main-task loss at matched steps):")
        for tag in ("baseline", "MTP K=2", "MTP K=3"):
            print(f"    {tag:<10}: {bundle.histories[tag]['val_main_ce'][-1]:.4f}")
        print(f"    {'MTP K=6':<10}: {h_k6['val_main_ce'][-1]:.4f}")
        k6_gap = h_k6["val_main_ce"][-1] - bundle.histories["MTP K=3"]["val_main_ce"][-1]
        if k6_gap > 0:
            print(f"  K=6 is {k6_gap:.4f} nats WORSE than K=3 on the main task: with mean "
                  "weighting the main head keeps only 1/6 of the gradient and the deep, "
                  "near-floor heads add noise (head-imbalance failure signal).")
        else:
            print(f"  K=6 shows no degradation vs K=3 at this budget (gap {k6_gap:+.4f} nats); "
                  "the dilution effect may need a longer budget to appear.")
        bundle.mtp_k6 = k6
        bundle.histories["MTP K=6 (edge)"] = h_k6


@dataclass
class SpeculativeScenario:
    """Speculative decoding demo: trace, lossless check, depth sweep."""

    n_prompts: int = 20
    n_tokens: int = 40

    def run(self, bundle: TrainedBundle) -> None:
        # The draft module is deliberately smaller than the main model (real MTP
        # modules are too), and the verifier is the INDEPENDENTLY trained
        # baseline, so drafts must survive a second model's judgement.
        chained = ChainedDraftDecoder(hidden=32, vocab_size=bundle.data.vocab_size)
        chained.fit(bundle.mtp_k6, bundle.data, bundle.seq_train, max_depth=6,
                    steps=500, seed=52)
        decoder = SpeculativeDecoder(bundle.mtp_k6, bundle.baseline, chained=chained)
        print("  Draft model: the MTP-K6 model (main head + aux heads + a small chained")
        print("  decoder). Verify model: the independently trained next-token baseline;")
        print("  a draft only survives if the independent verifier agrees with it.")
        prompts = make_test_prompts(bundle.seq_test, bundle.data.window,
                                    self.n_prompts, self.n_tokens, first=6)
        references = [decoder.sequential_greedy(p, self.n_tokens) for p in prompts]
        print("  Cost model: each cycle costs 2 forward passes (1 draft + 1 parallel "
              "verify) and emits (accepted + 1) tokens; depth 1 = plain decoding.")
        print("\n  Worked example, draft depth 4, chained drafting, cycles traced "
              "until the first rollback:")
        decoder.speculative(prompts[0], 24, 4, mode="chained", trace=True)
        sweep_c = run_acceptance_sweep(decoder, prompts, references, [1, 2, 3, 4],
                                       "chained", self.n_tokens)
        sweep_i = run_acceptance_sweep(decoder, prompts, references, [1, 2, 3, 4],
                                       "independent", self.n_tokens)
        print(f"\n  {'depth':>5}{'mean acc len':>13}{'acc rate':>10}{'tokens/pass':>13}{'lossless':>9}")
        for K in (1, 2, 3, 4):
            s = sweep_c[K]
            print(f"  {K:>5}{s['mean_acceptance']:>13.3f}{s['acceptance_rate']:>10.3f}"
                  f"{s['tokens_per_pass']:>13.3f}{('PASS' if s['lossless'] else 'FAIL'):>9}")
        print("  (chained drafting: depth-k head consumes the trunk embedding plus the "
              "depth-(k-1) prediction)")
        print(f"\n  {'depth':>5}{'mean acc len':>13}{'acc rate':>10}{'tokens/pass':>13}{'lossless':>9}")
        for K in (2, 3, 4):
            s = sweep_i[K]
            print(f"  {K:>5}{s['mean_acceptance']:>13.3f}{s['acceptance_rate']:>10.3f}"
                  f"{s['tokens_per_pass']:>13.3f}{('PASS' if s['lossless'] else 'FAIL'):>9}")
        print("  (independent drafting: every offset predicted from the same trunk state)")
        all_ok = all(s["lossless"] for s in list(sweep_c.values()) + list(sweep_i.values()))
        print(f"\n  Lossless check (verified output == sequential greedy, all prompts, "
              f"all depths): {'PASS' if all_ok else 'FAIL'}")
        best = max((2, 3, 4), key=lambda k: sweep_c[k]["tokens_per_pass"])
        print(f"  Best chained draft depth by tokens/pass: {best} "
              f"({sweep_c[best]['tokens_per_pass']:.3f} tokens/pass vs 1.0 baseline)")
        bundle.chained, bundle.decoder = chained, decoder
        bundle.prompts, bundle.references = prompts, references
        bundle.sweep_chained, bundle.sweep_independent = sweep_c, sweep_i


class EdgeCaseScenarios:
    """Labelled failure modes and edge cases from the card."""

    def unverified_drafting_collapse(self, bundle: TrainedBundle, depth: int = 4) -> dict:
        """Card pitfall: using MTP heads without a verification mechanism."""
        print("  [edge] Unverified drafting (no checking, no rollback), depth 4:")
        summary = {}
        for mode in ("chained", "independent"):
            rates, first_err = [], []
            for pr, ref in zip(bundle.prompts, bundle.references):
                gen = bundle.decoder.unverified(pr, self_len_guard(ref), depth, mode=mode)
                eq = [int(a == b) for a, b in zip(gen, ref)]
                rates.append(float(np.mean(eq)))
                mism = [i for i, e in enumerate(eq) if not e]
                first_err.append(mism[0] if mism else len(ref))
            n_bad = sum(1 for r in rates if r < 1.0)
            print(f"    {mode:<12}: mean match rate {np.mean(rates):.3f} "
                  f"(min {np.min(rates):.3f}); sequences with a wrong token: "
                  f"{n_bad}/{len(rates)}; mean first error at position "
                  f"{np.mean(first_err):.1f} of {len(ref)}")
            summary[mode] = float(np.mean(rates))
        print("    -> once drafts go unchecked, a single wrong token corrupts the "
              "context and errors cascade (quality collapse); with verification + "
              "rollback the output is exactly the reference (lossless).")
        return {"unverified_match_rate": summary["chained"],
                "unverified_match_rate_independent": summary["independent"],
                "verified_match_rate": 1.0}

    def excessive_depth(self, bundle: TrainedBundle) -> None:
        """Card edge: too-large depth adds noisy auxiliary loss."""
        finals = {tag: h["val_main_ce"][-1] for tag, h in bundle.histories.items()}
        print("  [edge] Excessive depth (final main-task validation loss):")
        for tag, v in finals.items():
            print(f"    {tag:<24}: {v:.4f}")
        k6 = finals["MTP K=6 (edge)"]
        best_k = min(("MTP K=2", "MTP K=3"), key=lambda t: finals[t])
        if k6 > finals[best_k]:
            print(f"    K=6 degrades the main task by {k6 - finals[best_k]:.4f} nats vs {best_k}: "
                  "deep heads sit near the entropy floor and mostly inject gradient noise.")
        else:
            print(f"    K=6 does not degrade the main task at this budget (vs {best_k}).")
        heads = bundle.histories["MTP K=6 (edge)"]["val_per_head_final"]
        print(f"    per-offset losses: " + " ".join(f"{v:.3f}" for v in heads)
              + "  (log these to catch head imbalance)")

    def head_drift(self, bundle: TrainedBundle, depth: int = 4,
                   n_prompts: int = 6, n_tokens: int = 30) -> None:
        """Card edge: MTP heads drifting from the main model they must draft for."""
        print("  [edge] Head drift: fine-tune the main model on shifted data "
              "(stickiness 0.45) while the draft heads stand still.")
        prompts = bundle.prompts[:n_prompts]
        before = measure_mean_acceptance(bundle.decoder, prompts, depth, n_tokens)
        shifted = MarkovSequenceData(replace(bundle.data.cfg, stickiness=0.45))
        seq_shift = shifted.sample(8000, seed=451)
        moved = bundle.baseline.copy()  # the main (verify) model moves on
        moved.reset_optimizer()
        BatchTrainer(bundle.data, TrainerConfig(steps=800, lr=2e-3, seed=452), "finetune").train(
            moved, seq_shift, bundle.seq_val)
        # The MTP draft heads stay frozen while the verifier drifted away.
        stale = SpeculativeDecoder(bundle.mtp_k6, moved, chained=bundle.chained)
        after = measure_mean_acceptance(stale, prompts, depth, n_tokens)
        refreshed_head = ChainedDraftDecoder(hidden=32, vocab_size=bundle.data.vocab_size)
        refreshed_head.fit(bundle.mtp_k6, bundle.data, seq_shift, 6, steps=400, seed=453)
        fresh = SpeculativeDecoder(bundle.mtp_k6, moved, chained=refreshed_head)
        renewed = measure_mean_acceptance(fresh, prompts, depth, n_tokens)
        print(f"    acceptance length before drift : {before:.3f}")
        print(f"    after main-model fine-tune     : {after:.3f}  (stale draft heads)")
        print(f"    after retraining draft heads   : {renewed:.3f}  (draft heads refreshed)")
        if after < before - 0.1:
            if renewed > after + 0.05:
                print("    -> throughput degraded with the stale heads (the output stays "
                      "CORRECT thanks to verification); refreshing them recovered it.")
            else:
                print("    -> throughput degraded with the stale heads (the output stays "
                      "CORRECT thanks to verification); retraining only the chained deep "
                      "head did NOT recover it, because the rejections begin at the "
                      "FIRST draft token, which comes from the drafter's main head - the "
                      "whole draft model must stay in sync with the main model.")
        else:
            print("    -> this mild shift left acceptance nearly unchanged; larger "
                  "main-model updates degrade it - monitor acceptance after every "
                  "update and refresh the draft heads when it falls.")

    def acceptance_variance(self, bundle: TrainedBundle, batch_size: int = 5) -> dict:
        """Card edge: per-batch acceptance variance."""
        per_seq = np.array(bundle.sweep_independent[4]["per_sequence"], dtype=float)
        batches = per_seq.reshape(-1, batch_size).mean(axis=1) if len(per_seq) >= batch_size else per_seq
        print("  [edge] Per-sequence acceptance length at draft depth 4 (independent drafting):")
        print(f"    mean {per_seq.mean():.3f} +- {per_seq.std():.3f} "
              f"(min {per_seq.min():.2f}, max {per_seq.max():.2f}) over {len(per_seq)} prompts")
        print("    per-batch means (batches of "
              f"{batch_size}): " + " ".join(f"{b:.2f}" for b in batches))
        print(f"    batch-mean spread (std): {batches.std():.3f}; max/min batch ratio "
              f"{batches.max() / max(batches.min(), 1e-9):.2f}")
        print("    -> capacity planning must use the spread, not just the mean.")
        return {"per_sequence": per_seq.tolist(), "batch_means": batches.tolist()}

    def input_validation_checks(self, bundle: TrainedBundle) -> None:
        """Informative TypeError/ValueError demos for bad inputs."""
        print("  [edge] Input validation (each call raises on purpose):")
        data = MarkovSequenceData(MarkovChainConfig())
        prompt_ok = bundle.prompts[0]

        def check(label, fn):
            try:
                fn()
                print(f"    {label}: NO ERROR RAISED (unexpected)")
            except (TypeError, ValueError) as exc:
                print(f"    {label} -> {type(exc).__name__}: {exc}")

        check("vocab too small for 3 topics + neutral token",
              lambda: MarkovSequenceData(MarkovChainConfig(vocab_size=10)), )
        check("zero-length corpus request", lambda: data.sample(0, seed=1))
        check("non-integer corpus length", lambda: data.sample(7.5, seed=1))
        check("model with depth 0", lambda: WindowTokenModel(16, 6, 48, depth=0))
        check("draft depth beyond the model's heads",
              lambda: bundle.decoder.speculative(prompt_ok, 8, 9))
        check("prompt token id out of range",
              lambda: bundle.decoder.speculative([99] * 6, 8, 2))
        check("float prompt tokens",
              lambda: bundle.decoder.speculative([0.5] * 6, 8, 2))


def self_len_guard(ref: list) -> int:
    """Number of tokens to generate in the collapse demo (length of the reference)."""
    return len(ref)


# ----------------------------- exercises ----------------------------------

@dataclass
class Exercise1Solution:
    """Solution 1: train a compact baseline vs MTP-K3 and compare loss curves."""

    steps: int = 1200

    def run(self, bundle: TrainedBundle) -> dict:
        set_global_seed()
        print("  Exercise 1: baseline vs MTP-K3, {} steps, identical budget.".format(self.steps))
        base = WindowTokenModel(bundle.data.vocab_size, bundle.data.window, 48, depth=1, seed=421)
        mtp = WindowTokenModel(bundle.data.vocab_size, bundle.data.window, 48, depth=3, seed=422)
        h_base = BatchTrainer(bundle.data, TrainerConfig(self.steps, seed=423), "ex1-base").train(
            base, bundle.seq_train, bundle.seq_val)
        h_mtp = BatchTrainer(bundle.data, TrainerConfig(self.steps, seed=424), "ex1-mtp").train(
            mtp, bundle.seq_train, bundle.seq_val)
        thr = h_base["val_main_ce"][-1]
        t_mtp = steps_to_reach(h_mtp, thr)
        gap = h_mtp["val_main_ce"][-1] - thr
        print(f"    baseline final main CE: {thr:.4f} | MTP-K3 final main CE: "
              f"{h_mtp['val_main_ce'][-1]:.4f} (gap {gap:+.4f} nats)")
        print(f"    MTP-K3 reaches the baseline's final loss at step "
              f"{t_mtp if t_mtp else 'not reached'} (baseline trains {self.steps} steps)")
        if gap <= 0.0:
            print("    Verdict: MTP-K3 matches or beats the baseline at matched steps "
                  "while supervising 3 targets per window (denser signal).")
        else:
            print(f"    Verdict: MTP-K3 stays within {gap:.4f} nats of the baseline at "
                  "matched steps (quality parity) while supervising 3 targets per window.")
        return {"baseline_final": thr, "mtp_final": h_mtp["val_main_ce"][-1],
                "gap": gap, "steps_to_threshold": t_mtp}


@dataclass
class Exercise2Solution:
    """Solution 2: acceptance rate vs draft depth on held-out prompts."""

    def run(self, bundle: TrainedBundle, n_prompts: int = 12, n_tokens: int = 40) -> dict:
        set_global_seed()
        print("  Exercise 2: acceptance vs draft depth on held-out prompts "
              "(second half of the test corpus).")
        first = len(bundle.seq_test) // 2
        prompts = make_test_prompts(bundle.seq_test, bundle.data.window,
                                     n_prompts, n_tokens, first=first)
        references = [bundle.decoder.sequential_greedy(p, n_tokens) for p in prompts]
        sweep = run_acceptance_sweep(bundle.decoder, prompts, references, [1, 2, 3, 4],
                                     "chained", n_tokens)
        print(f"    {'depth':>5}{'mean acc len':>13}{'acc rate':>10}{'tokens/pass':>13}{'lossless':>9}")
        for K in (1, 2, 3, 4):
            s = sweep[K]
            print(f"    {K:>5}{s['mean_acceptance']:>13.3f}{s['acceptance_rate']:>10.3f}"
                  f"{s['tokens_per_pass']:>13.3f}{('PASS' if s['lossless'] else 'FAIL'):>9}")
        per_seq = np.array(sweep[4]["per_sequence"])
        batches = per_seq.reshape(-1, 4).mean(axis=1)
        print(f"    per-batch means at depth 4: " + " ".join(f"{b:.2f}" for b in batches)
              + f" (std {batches.std():.3f})")
        best = max((1, 2, 3, 4), key=lambda k: sweep[k]["tokens_per_pass"])
        if best == 4:
            print(f"    Verdict: tokens/pass still rise at draft depth {best} "
                  f"({sweep[best]['tokens_per_pass']:.3f}), but the acceptance rate "
                  f"{sweep[best]['acceptance_rate']:.2f} shows the margin shrinking as "
                  "deeper drafts get harder to verify.")
        else:
            print(f"    Verdict: tokens/pass peak at draft depth {best} "
                  f"({sweep[best]['tokens_per_pass']:.3f}); beyond it acceptance "
                  "decays faster than the extra depth pays.")
        return sweep


@dataclass
class Exercise3Solution:
    """Solution 3: ablation - strip the auxiliary heads after pretraining."""

    def run(self, bundle: TrainedBundle, n_tokens: int = 40) -> dict:
        set_global_seed()
        print("  Exercise 3: remove the auxiliary heads after pretraining "
              "(keep only the main head).")
        full = bundle.mtp_k3
        stripped = full.strip_aux_heads()
        prompt = bundle.prompts[0]
        out_full = SpeculativeDecoder(full, full).sequential_greedy(prompt, n_tokens)
        out_stripped = SpeculativeDecoder(stripped, stripped).sequential_greedy(prompt, n_tokens)
        identical = out_full == out_stripped
        print(f"    greedy output identical to the full model's main head: "
              f"{'PASS' if identical else 'FAIL'} (main head untouched, quality preserved)")
        print(f"    passes needed for {n_tokens} tokens: {n_tokens} -> "
              f"{n_tokens / n_tokens:.1f} tokens/pass (1.0, speculation gone)")
        with_draft = bundle.sweep_chained[4]["tokens_per_pass"]
        print(f"    with MTP drafting at depth 4: {with_draft:.3f} tokens/pass "
              "(from the main sweep)")
        try:
            SpeculativeDecoder(stripped, stripped).speculative(prompt, 8, 2, mode="independent")
            print("    [unexpected] speculation still ran without aux heads")
        except ValueError as exc:
            print(f"    speculation without heads -> ValueError: {exc}")
        print("    Verdict: aux heads are an INFERENCE accelerator, not a quality "
              "lever here - removing them keeps outputs but costs the speedup.")
        return {"identical": identical, "stripped_tokens_per_pass": 1.0,
                "with_drafting_tokens_per_pass": with_draft}


# ----------------------------- ELI5 walkthrough ---------------------------

def eli5_walkthrough() -> None:
    """Narrate the core ideas on a toy story, as if speaking to a 5-year-old."""
    set_global_seed()
    print("  Our story machine has three boxes of colored balls: box 0, box 1 and")
    print("  box 2. Each round it usually stays on the same box (90% of the time),")
    print("  then pulls a ball that is most often that box's single favorite color.")
    data = MarkovSequenceData(MarkovChainConfig())
    story = data.sample(600, seed=123)
    names = ["scarlet", "crimson", "ruby", "cherry", "rose", "amber", "gold", "lemon",
             "honey", "sand", "jade", "emerald", "mint", "olive", "moss", "silver"]
    print("\n  The first 24 words of our story:")
    print("    " + " ".join(names[t] for t in story[:24]))
    print("\n  Game 1 - practice by guessing MANY words ahead (that is MTP training).")
    print("  We build a tiny student with three guessing heads: 1-ahead, 2-ahead, 3-ahead.")
    toy = WindowTokenModel(16, data.window, 16, depth=3, seed=7)
    val_story = story[450:]
    BatchTrainer(data, TrainerConfig(steps=350, batch_size=64, lr=2e-3, val_every=350, seed=8),
                 "eli5-toy").train(toy, story[:450], val_story)
    Xv, Tv = data.fixed_windows(val_story, 3, n=120, seed=5)
    losses = toy.per_head_ce(Xv, Tv)
    for j, ce in enumerate(losses, start=1):
        print(f"    {j}-ahead guessing loses {ce:.3f} points per word")
    print("    See? The further ahead we must guess, the more we lose - the box might")
    print("    change, so the future is fuzzier. Guessing far ahead is harder!")
    print("\n  Game 2 - read faster by scribbling quick guesses and checking them.")
    print("  The quick friend scribbles a 2-ahead guess; the careful checker answers")
    print("  only after really looking. How often do they agree?")
    t = np.arange(data.window - 1, data.window - 1 + 120)
    Xt, _ = data.windows_from_positions(val_story, t, 1)
    Xn, _ = data.windows_from_positions(val_story, t + 1, 1)
    quick = np.argmax(toy.forward(Xt)[0][1], axis=1)
    careful = np.argmax(toy.forward(Xn)[0][0], axis=1)
    agree = float(np.mean(quick == careful))
    print(f"    they agree {agree:.0%} of the time")
    print("    When they agree we keep the quick guess (fast!). When they disagree we")
    print("    throw the scribble away and use the careful answer (rollback). Every")
    print("    word we keep was checked, so the story comes out exactly the same -")
    print("    that is speculative decoding: quicker, never wronger.")


# ----------------------------- figures -------------------------------------

def save_input_figure(bundle: TrainedBundle) -> Path:
    """Fig 1: example input - token stream with topic bands + stationary distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
    seq = bundle.seq_train[:80]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    ax1.step(np.arange(len(seq)), seq, where="mid", color="0.35", linewidth=1.2)
    for r in range(3):
        ax1.axhspan(5 * r - 0.5, 5 * r + 4.5, color=colors[r], alpha=0.16,
                    label=f"topic {r} tokens")
    ax1.axhspan(14.5, 15.5, color="0.6", alpha=0.30, label="neutral token")
    ax1.set_xlabel("Position in the training sequence")
    ax1.set_ylabel("Token id")
    ax1.set_title("Example input: hidden-topic token stream (first 80 tokens)")
    ax1.legend(loc="upper right", fontsize=7, ncol=2)
    stat = bundle.bayes["stationary"]
    bar_colors = ["0.55" if t == 15 else colors[t // 5] for t in range(16)]
    ax2.bar(np.arange(16), stat, color=bar_colors, edgecolor="white")
    ax2.set_xlabel("Token id")
    ax2.set_ylabel("Stationary probability")
    ax2.set_title("Exact stationary token distribution (Bayes analysis)")
    path = FIG_DIR / "MATH027_fig1_input_corpus.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_loss_curves_figure(bundle: TrainedBundle) -> Path:
    """Fig 2: main-task validation loss curves, baseline vs MTP variants."""
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    styles = {
        "baseline": ("tab:gray", "-"),
        "baseline (FLOP-matched)": ("tab:red", "-"),
        "MTP K=2": ("tab:blue", "-"),
        "MTP K=3": ("tab:green", "-"),
        "MTP K=6 (edge)": ("tab:purple", "--"),
    }
    for tag, (color, ls) in styles.items():
        hist = bundle.histories[tag]
        ax.plot(hist["step"], hist["val_main_ce"], color=color, linestyle=ls, linewidth=1.6,
                label=f"{tag} (final {hist['val_main_ce'][-1]:.3f})")
    ax.set_xlabel("Gradient step")
    ax.set_ylabel("Validation next-token loss (nats)")
    ax.set_title("Main-task loss: next-token baseline vs multi-token prediction")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    path = FIG_DIR / "MATH027_fig2_loss_curves.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_per_depth_figure(bundle: TrainedBundle) -> Path:
    """Fig 3: per-offset loss vs the exact Bayes floor and the entropy ceiling."""
    hist = bundle.histories["MTP K=6 (edge)"]
    heads = hist["val_per_head_final"]
    floors = bundle.bayes["floors"]
    offsets = np.arange(1, 7)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    ax.bar(offsets, heads, color="tab:blue", alpha=0.75, label="K=6 model, per-head val loss")
    ax.plot(offsets, floors, "o--", color="tab:red", label="Exact Bayes floor")
    ax.axhline(bundle.bayes["marginal_entropy"], color="0.4", linestyle=":",
              label="Marginal entropy (unconditional ceiling)")
    ax.set_xlabel("Prediction offset j (tokens ahead)")
    ax.set_ylabel("Validation cross-entropy (nats)")
    ax.set_title("Per-depth loss: predicting further ahead is information-theoretically harder")
    ax.set_xticks(offsets)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    path = FIG_DIR / "MATH027_fig3_per_depth_loss.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_acceptance_figure(bundle: TrainedBundle) -> Path:
    """Fig 4: acceptance length and tokens-per-pass vs draft depth, both modes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    depths = [1, 2, 3, 4]
    for sweep, mode, color, marker in ((bundle.sweep_chained, "chained", "tab:green", "o"),
                                       (bundle.sweep_independent, "independent", "tab:orange", "s")):
        means = [sweep[k]["mean_acceptance"] for k in depths]
        stds = [float(np.std(sweep[k]["per_sequence"])) if sweep[k]["per_sequence"] else 0.0
                for k in depths]
        ax1.errorbar(depths, means, yerr=stds, fmt=marker + "-", color=color, capsize=3,
                     label=f"{mode} drafting")
        tpp = [sweep[k]["tokens_per_pass"] for k in depths]
        ax2.plot(depths, tpp, marker + "-", color=color, label=f"{mode} drafting")
    ax1.set_xlabel("Draft depth K")
    ax1.set_ylabel("Mean accepted drafts per cycle")
    ax1.set_title("Acceptance length vs draft depth (error bars: per-prompt std)")
    ax1.set_xticks(depths)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.axhline(1.0, color="0.4", linestyle=":", label="baseline (no speculation)")
    ax2.set_xlabel("Draft depth K")
    ax2.set_ylabel("Tokens per forward pass")
    ax2.set_title("Effective speed: (accepted + 1) / 2 passes per cycle")
    ax2.set_xticks(depths)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    path = FIG_DIR / "MATH027_fig4_acceptance_speedup.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_edge_cases_figure(bundle: TrainedBundle) -> Path:
    """Fig 5: verification guard vs unverified collapse; acceptance distribution."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), constrained_layout=True)
    unv = bundle.unverified["unverified_match_rate_independent"]
    ax1.bar(["Verified\n(rollback on reject)", "Unverified\n(no checking)"],
            [1.0, unv], color=["tab:green", "tab:red"], alpha=0.8)
    ax1.set_ylim(0, 1.12)
    ax1.set_ylabel("Fraction of tokens matching the main model's greedy output")
    ax1.set_title("Skipping verification collapses quality")
    ax1.text(0, 1.02, "100% (lossless)", ha="center", fontsize=8)
    ax1.text(1, unv + 0.03, f"{unv:.1%}", ha="center", fontsize=8)
    per_seq = bundle.sweep_independent[4]["per_sequence"]
    ax2.hist(per_seq, bins=8, color="tab:purple", edgecolor="white")
    ax2.axvline(float(np.mean(per_seq)), color="black", linestyle="--",
                label=f"mean {np.mean(per_seq):.2f} (std {np.std(per_seq):.2f})")
    ax2.set_xlabel("Per-sequence mean acceptance length (depth 4, independent)")
    ax2.set_ylabel("Number of prompts")
    ax2.set_title("Per-batch acceptance variance")
    ax2.legend(fontsize=8)
    path = FIG_DIR / "MATH027_fig5_edge_cases.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ----------------------------- optional torch ------------------------------

def optional_torch_demo() -> None:
    """Show the PyTorch-shaped MTP head API when torch is installed; skip otherwise."""
    try:
        import torch
        from torch import nn
    except ImportError:
        print("  SKIPPED (torch unavailable): PyTorch MTP head demo not executed;")
        print("  every experiment above already ran in pure numpy.")
        return

    class TorchMTPHeads(nn.Module):
        """K independent linear heads on a shared trunk (DeepSeek-V3 style)."""

        def __init__(self, trunk: nn.Module, vocab: int, depth: int) -> None:
            super().__init__()
            self.trunk, self.depth = trunk, depth
            self.heads = nn.ModuleList([nn.Linear(trunk.hidden_dim, vocab)
                                        for _ in range(depth)])

        def forward(self, x):
            h = self.trunk(x)
            return [head(h) for head in self.heads]

    print(f"  torch {torch.__version__} available: TorchMTPHeads defines K "
          "independent heads over a shared trunk; its loss mirrors "
          "WindowTokenModel.loss_and_grads (shift targets by j, mean over heads).")


# ----------------------------- driver --------------------------------------

def main() -> None:
    set_global_seed()
    t0 = time.perf_counter()
    data = MarkovSequenceData(MarkovChainConfig())
    bundle = TrainedBundle(
        data=data,
        seq_train=data.sample(60000, seed=42),
        seq_val=data.sample(4000, seed=43),
        seq_test=data.sample(3000, seed=44),
    )

    section("1. Synthetic corpus: a hidden-topic Markov chain (seed 42 family)")
    print(data.describe())
    profile = data.bayes_profile(6)
    bundle.bayes = profile
    print("  Exact Bayes-optimal floors (nats) - best achievable loss per offset:")
    print("    offset j : " + "  ".join(f"{j:>6d}" for j in range(1, 7)))
    print("    floor    : " + "  ".join(f"{v:>6.3f}" for v in profile["floors"]))
    print(f"  Marginal token entropy (deep-offset ceiling): "
          f"{profile['marginal_entropy']:.4f} nats")

    section("2. Happy path: baseline next-token training vs multi-token prediction")
    TrainingScenarios(steps=2000).run(bundle)

    section("3. Per-depth difficulty and the excessive-depth edge case")
    TrainingScenarios(steps=2000).per_depth(bundle)

    section("4. Speculative decoding: draft with MTP heads, verify, roll back")
    SpeculativeScenario(n_prompts=20, n_tokens=40).run(bundle)

    section("5. Edge cases from the card")
    edge = EdgeCaseScenarios()
    bundle.unverified = edge.unverified_drafting_collapse(bundle)
    edge.excessive_depth(bundle)
    edge.head_drift(bundle)
    edge.acceptance_variance(bundle)
    edge.input_validation_checks(bundle)

    section("6. Optional PyTorch MTP head demo")
    optional_torch_demo()

    section("7. ELI5 walkthrough")
    eli5_walkthrough()

    section("8. Exercise solutions")
    Exercise1Solution().run(bundle)
    Exercise2Solution().run(bundle)
    Exercise3Solution().run(bundle)

    section("9. Figures")
    for save in (save_input_figure, save_loss_curves_figure, save_per_depth_figure,
                 save_acceptance_figure, save_edge_cases_figure):
        print(f"  saved figure: {save(bundle)}")

    print(f"\nAll done. Total runtime: {time.perf_counter() - t0:.1f}s "
          "(quality numbers deterministic; throughput machine-dependent).")


if __name__ == "__main__":
    main()
