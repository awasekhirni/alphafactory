"""MATH-028 - KV Cache Compression: H2O, SnapKV, PyramidKV, and StreamingLLM.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained learning module for card MATH-028 of a 37-card AI curriculum.
Run:  python3 MATH-028_kv_cache_compression.py      (CPU-only, offline, < 60 s)

1. Concept Summary (ELI5)
-------------------------
Imagine reading a very long story and, for every new sentence, keeping a sticky
note that remembers every sentence so far. The longer the story, the more notes
pile up until your desk overflows: that desk is the KV cache, and its paper usage
grows line by line with story length. KV cache compression is a bag of tricks for
throwing away notes you probably will not need again: H2O keeps the notes everyone
kept re-reading ("heavy hitters"), SnapKV decides using only the last few sentences
you read (an observation window), PyramidKV gives early chapters a big desk and
later chapters a small one, and StreamingLLM always keeps the first few "anchor"
notes plus the most recent ones. The danger is the same for every trick: once you
throw a note away you cannot get it back, so each method trades desk space against
the risk of forgetting something important.

2. Use Cases
-----------
UC1 - Serving long-context prompts under memory constraints. An inference platform serves a
legal-review assistant whose prompts routinely reach 32k tokens and occasionally 128k
tokens. The KV cache (the stored key and value tensors for every past token) then dominates
accelerator memory: bytes = 2 x layers x KV heads x head dim x sequence length x dtype size,
which grows linearly in sequence length. For a representative 1.5B-class model with 28
layers, 2 grouped-query KV heads, head dimension 128 and fp16 keys, each token costs 28 KiB,
so a 128k-token prompt needs about 3.5 GiB of cache for a single sequence. Under that load
only a few sequences fit per device, so throughput and latency suffer. A practical remedy is
heavy-hitter eviction (H2O): accumulate attention scores as decoding proceeds and keep only
the top half of tokens by accumulated score, which roughly halves cache bytes while usually
preserving most of the attention mass on genuinely important tokens. The team then re-runs
its needle-in-a-haystack suite at 50% and 75% retained-token budgets and publishes the
compression ratio next to every accuracy number, because memory savings without a quality
number are meaningless. This module mirrors that workflow: a KVCacheBudget calculator
produces concrete MiB and GiB figures, and a policy benchmark reports attention-mass
retention at compression ratios from 2x to 32x so the operator can pick the largest ratio
whose quality floor still holds.

UC2 - Streaming generation beyond the training context length. A coding assistant keeps one
session open all day: the user pastes a 40-page document at 9 a.m., asks questions at noon,
and expects the assistant to still remember the header at 5 p.m. The raw token count quickly
passes the model's training context length, so a full KV cache cannot even be built. A pure
sliding window looks like the obvious fix: keep only the last 256 tokens and generation can
continue forever. The catch is that transformer attention learned to dump a large share of
its probability mass on the first few tokens of a sequence (attention sinks); once those are
evicted, the softmax must spread that mass over arbitrary recent tokens and long-range
coherence collapses -- retrieving the morning's document header becomes impossible.
StreamingLLM fixes this by pinning four sink tokens at the start of the cache and sliding a
256-token local window behind them, which keeps generation stable far beyond the training
length. This module reproduces the effect in miniature: a 1500-step synthetic stream with
drifting anchor scores shows the sink+window layout holding a perplexity proxy in the single
digits while the window-only layout jumps to about the window size (complete confusion about
the anchor) as soon as the anchor token leaves the window. Practical takeaways: never let a
generic eviction policy remove the sink tokens, and always test stability at stream lengths
well past the intended window.

UC3 - Reducing inference cost for retrieval-augmented generation. A retrieval-augmented
generation service assembles each prompt from ten to twenty retrieved chunks plus
instructions, so a 2,000-token question becomes a 12,000-token prompt. Caches are short-
lived because each query is independent, so the cost is throughput: every prompt pays full
prefill, and peak KV memory caps how many requests run concurrently. Prefill-time
compression (SnapKV) fits here: run prefill once, record which prompt tokens the queries in
a small observation window at the end of the prompt actually attend to, score tokens by
window-weighted attention, and keep only the top budget before the first decoding step
starts. The compressed cache then serves the whole answer at a fraction of the memory. The
risk from the card is explicit: aggressive compression degrades long-context retrieval --
exactly the skill RAG depends on -- and retrieval accuracy can collapse at moderate
compression ratios if the needle chunk's tokens are evicted because the observation window
happened to look elsewhere. A safe deployment therefore sweeps budgets per corpus, runs a
needle-in-a-haystack probe where the needle sits inside a retrieved chunk, and reports the
compression ratio next to retrieval accuracy and tokens per second. This module's SnapKV
implementation (weighted pooling over the last observation rows) and retention benchmark
give a template for that sweep on synthetic data before spending GPU hours on real traffic.

UC4 - Multi-tenant serving throughput. A shared inference cluster serves hundreds of tenants
from one GPU pool. The hard limit on batch size is rarely compute; it is KV cache memory,
because every active sequence holds its own cache. If a 1.5B-class model needs about 896 MiB
of cache for a 32k-token sequence, only a handful of sequences fit on a 24 GB card alongside
the weights, and tokens per second suffer from small batches. Compressing every sequence to
a 25-50% heavy-hitter budget multiplies the number of concurrent sequences several-fold and
can raise throughput more than any kernel tweak. The accounting, however, must be honest:
batch size, batch composition and hardware all change measured tokens per second, and the
card's pitfall warns against comparing compression methods under different batch or hardware
settings. A fair evaluation fixes the batch size, sweeps the budget, and reports peak KV
memory, throughput and long-context quality together, so a "2x faster" claim cannot hide a
collapsed retrieval score. This module supports that workflow with a byte-exact memory
calculator (per-token bytes and MiB per sequence length for several representative configs)
and a policy benchmark that keeps the quality axis (attention-mass retention) next to the
memory axis (compression ratio) in one table, so the memory-throughput- quality triangle is
always visible in a single printout.

UC5 - Edge and on-device deployment. On-device assistants on laptops and phones share 8-16
GB of unified memory between the operating system, the app and the model, so a 1-3B
parameter model gets only a small slice for the KV cache. The math is unforgiving: even a
1.5B-class model with grouped-query attention needs about 28 KiB per token, so a 32k-token
conversation wants roughly 896 MiB before any activation memory. Eviction policies such as
H2O cut that to a budgeted fraction, and shrinking the KV dtype from fp16 to int8 halves it
again; the module's calculator prints these exact numbers so an engineer can size a budget
before writing any deployment code. Edge deployments also face thermal and battery limits,
so smaller caches help twice: less memory traffic and fewer bytes scanned per attention
step. The failure modes from the card are most visible here because there is no headroom to
hide a mistake: a budget that is too small degrades every policy (the module's tiny-budget
edge case shows all five policies losing almost all of the important attention mass), and
layer-uniform budgets waste the early layers' capacity exactly where broad attention needs
more slots. A sensible on-device recipe is sinks plus a modest window for the chat UI, H2O
for document questions, and a PyramidKV-style profile validated per task before shipping the
build.

UC6 - Layer-wise budget tuning with PyramidKV. A platform team notices that their 32-layer
model's attention behaves differently by depth: layer 3 attends broadly across the whole
prompt, while layer 29 concentrates on a handful of tokens. Giving every layer the same
cache budget is simple but wasteful in both directions -- early layers are starved exactly
where broad attention needs many slots, and late layers receive slots they never fill.
PyramidKV addresses this with a layer-wise budget: larger caches for early layers and
smaller caches for later layers, at the same total memory. This module implements the
allocation as a planner that produces a per-layer table (uniform versus pyramid budgets
under an identical token total) and a retention study showing uniform budgets losing
attention mass on the early, broad layers while gaining nothing on the late, concentrated
ones -- the card's "uniform budgets wasting early-layer capacity" point made concrete.
Operationally, the team profiles attention spread on representative prompts, picks the
pyramid steepness, and re-validates long-context quality, because a profile tuned on one
task (summarization) can misfire on another (multi-hop retrieval). The card also flags the
cost: layer-wise budgets add configuration complexity, so this module's allocator keeps a
single total-tokens parameter plus a documented shape, and every table it prints states the
token total so reviewers can check that the pyramid reallocates memory rather than quietly
reducing it.

UC7 - Building the evaluation harness and reporting methodology. An evaluation engineer owns
the go/no-go decision for enabling KV compression in production. The card's best practices
define the checklist: report the compression ratio alongside quality on a long-context task,
sweep budgets and select by a quality threshold, keep sink tokens when streaming, and
document the method, budget and observation window. The engineer therefore builds a small
harness: for each method and budget it records peak KV memory (from the byte formula, not
guesswork), needle-in-a-haystack accuracy at several depths, and tokens per second, then
plots quality versus memory so the Pareto frontier is visible. The failure signals to watch
for are equally specific -- large memory savings with a severe quality drop, and retrieval
accuracy that collapses at moderate compression (working at 2x but broken by 8x), which
indicates the policy is evicting tokens that later queries need. The harness must also pin
randomness (fixed seeds) and re-run to confirm stability, because a single lucky seed can
flatter a weak policy; this module fixes seed 42 everywhere and prints tolerances so
expected values can be checked against re-runs. Finally, the harness documents each
experiment the way the module does: name the method, the budget, and the observation window
next to every number, so a future reader can reproduce the exact configuration. The exercise
solutions model the two halves of such a report -- the memory calculator table and the
retention-at-budget table -- that every compression experiment should ship with.

3. Assumptions
--------------
- Python 3.12.16, Linux, CPU-only (2 cores), offline; numpy 2.1.3, pandas 2.2.3,
  matplotlib 3.9.2 (Agg, headless).
- torch is NOT installed here; its single use is a guarded optional cross-check
  that prints "SKIPPED (torch unavailable)". Nothing in the module requires torch.
- "Attention scores" are pre-softmax matrices; the module SIMULATES attention
  statistics -- no model weights, no real perplexity.
- The model configs (TinyLM-160M, SmallLM-1.5B, MidLM-7B) represent public
  small-model classes approximately; their numbers feed the memory math only.
- "Budget" of 50% means 50% of tokens RETAINED (H2O convention), i.e. a
  compression ratio of 2x = original tokens / retained tokens.
- "Perplexity proxy" = exp(NLL of a long-range anchor token under a softmax over
  the surviving cache): a stability indicator, not a language-model perplexity.
- Determinism: seed 42 at import and every entry point; re-runs print identical
  numbers. Scope: policy logic, memory math, allocation tables, streaming
  simulation -- no GPU kernels, no network, no real model.

4. Source Datasets
------------------
All datasets are synthetic, generated in-code with seed 42, license "generated
by this module, CC0"; generation code is SyntheticAttentionSimulator and
StreamingSimulator in this file. Peak memory footprint: a few MB.
- D1 benchmark scores: (96 queries, 512 keys) float64 plus 48 planted important
  key indices; Gaussian noise, sparse boosts on important keys, sink boost on
  key 0. Used by the policy benchmark.
- D2 recurrence matrix: (96, 96); key token 7 is important early (rows 0-18),
  quiet mid-stream (rows 19-47), and needed again later (rows 48-95).
- D3 streaming stream: 1500 decoding steps of logits (drifting anchor 6.0 -> 4.0,
  3 sinks, 128-token recent window) for the StreamingLLM comparison.
- D4 pyramid study: 16 layers of (96, 512) matrices, important keys 200 (layer 0)
  down to 24 (layer 15) -- broad early, concentrated late attention.
- D5 toy matrix: (4, 12), important keys {2, 7, 11}, used by eli5_walkthrough().

5. Working Code
---------------
- ModelConfig, KVCacheBudget: happy-path memory calculator (bytes = 2 x layers x
  kv_heads x head_dim x seq_len x dtype_bytes) with MiB tables and validation.
- SyntheticAttentionSimulator: score matrices with planted important tokens plus
  a recurrence variant (edge-case input).
- EvictionPolicy base plus RandomEviction, RecencyWindowEviction, H2OEviction,
  SnapKVEviction, SinkWindowEviction: five policies, shared validation and top-k.
- PolicyBenchmark: retention vs compression ratio (2x-32x).
- StreamingSimulator: sink+window vs window-only on a drifting stream.
- PyramidBudgetPlanner: uniform vs pyramid layer budgets and retention study.
- EdgeCaseScenarios: recurrence, tiny budget, position-index confusion, wasted
  early-layer capacity, invalid inputs (TypeError/ValueError).
- eli5_walkthrough, four figure functions, Exercise1-3Solution.

6. ELI5 Code Walkthrough
------------------------
See eli5_walkthrough(): a 12-sentence toy story in which only 5 sticky notes
fit, important sentences are about the dog, and H2O keeps the notes with the
largest looked-at totals. Every step is narrated in plain language.

7. Visualization
----------------
Saved into ./figures/ next to this module (dpi=120, Agg):
- figures/MATH028_fig1_attention_matrix.png    (input: synthetic scores + the
  cumulative H2O ranking signal, important tokens highlighted)
- figures/MATH028_fig2_retention_vs_ratio.png  (outcome: retention vs
  compression ratio for the five policies)
- figures/MATH028_fig3_stream_stability.png    (outcome: sink+window vs
  window-only perplexity proxy over a 1500-step stream)
- figures/MATH028_fig4_pyramid_budgets.png     (outcome: per-layer uniform vs
  pyramid budgets and the resulting retention)

8. Expected Outcomes
--------------------
Deterministic given seed 42; re-runs reproduce every number exactly.
- Memory table (MiB at 1k/8k/32k/128k tokens): TinyLM-160M fp16 36,864 B/token
  -> 36 / 288 / 1,152 / 4,608; SmallLM-1.5B fp16 28,672 -> 28 / 224 / 896 /
  3,584; SmallLM-1.5B int8 exactly half; MidLM-7B 131,072 -> 128 / 1,024 /
  4,096 / 16,384. The torch cross-check prints "SKIPPED (torch unavailable)".
- Policy benchmark: at 2x, H2O and SnapKV retain ~0.95-1.00 of the important
  attention mass while random / recency / sink+window sit near 0.4-0.6; at 32x,
  H2O ~0.4-0.6, SnapKV slightly below, unaware policies ~0.01-0.10.
- Streaming (1500 steps, window 128): sink+window tail(300) mean proxy in single
  digits (~6-9); window-only equals 128.0 after the collapse; first collapse step
  (proxy > 50) is 128.
- Pyramid: same 2,048-token total; pyramid mean retention exceeds uniform by
  several points (uniform ~0.6-0.7 on early broad layers, pyramid ~0.95+; late
  layers ~0.97-1.00 under both).
- Edge cases: recurrence -- H2O keeps the token (future retention 1.00), SnapKV /
  recency / sink+window evict it (0.00), random by seed luck; tiny budget (3 of
  512) degrades all policies below ~0.15; invalid inputs raise TypeError /
  ValueError; the position demo shows 5 (naive) vs 9 (true distance).

9. Exercises
------------
Exercise 1 (memory math): compute bytes/token and MiB at 1k/8k/32k/128k tokens
for the four configs; verify fp16 -> int8 exactly halves the cache. Hint: bytes
= 2 x layers x kv_heads x head_dim x seq_len x dtype_bytes.
Exercise 2 (heavy hitters): implement H2O on a synthetic 96x512 matrix (48
important keys, seed 42) and report retention at 75/50/25% retained budgets
against a recency-only window. Hint: H2O ranks by column sums; retention =
kept important mass / total important mass.
Exercise 3 (streaming): compare sink+window vs window-only on a 1500-step
stream (window 128, 4 sinks); report tail proxy and collapse step. Hint: the
anchor lives among the sink tokens; without sinks it is evicted past the window.

10. Exercise Solutions
----------------------
Implemented as runnable classes in this same file: Exercise1Solution (memory
calculator table), Exercise2Solution (H2O retention at 75/50/25% budgets vs
recency), Exercise3Solution (sink+window vs window-only stability statistics).
"""

# MATH-028 | KV Cache Compression: H2O, SnapKV, PyramidKV, and StreamingLLM.
# . Self-contained, deterministic, CPU-only
# educational simulation on synthetic attention-score data.

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless backend; must be set BEFORE importing pyplot
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

random.seed(SEED)
np.random.seed(SEED)
plt.rcParams["axes.unicode_minus"] = False
def section(title: str) -> None:
    """Print a prominent section header for readable module output."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
def sub(title: str) -> None:
    """Print a subsection header inside a section."""
    print(f"\n--- {title} ---")
def _fig_path(filename: str) -> Path:
    """Resolve (and create) the figures directory for one figure file."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR / filename
def attention_mass_retention(scores: np.ndarray, keep_mask: np.ndarray,
                             important: np.ndarray) -> float:
    """Fraction of attention mass on `important` keys surviving eviction (1.0
    = nothing important lost); the quality axis used throughout the module."""
    imp = np.zeros(scores.shape[1], dtype=bool)
    imp[important] = True
    total = float(scores[:, imp].sum())
    if total <= 0.0:
        return 0.0
    kept = float(scores[:, imp & keep_mask].sum())
    return kept / total
@dataclass(frozen=True)
class ModelConfig:
    """Transformer shape parameters that determine KV cache size. n_kv_heads is
    the number of KEY/VALUE heads: with grouped-query attention (GQA) it is
    smaller than the query-head count, which shrinks the cache."""
    name: str
    n_layers: int
    n_kv_heads: int
    head_dim: int
    dtype_bytes: int = 2
    max_seq_len: int = 32768
    def __post_init__(self) -> None:
        """Validate types and ranges so bad configs fail loudly (edge case)."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        for fname in ("n_layers", "n_kv_heads", "head_dim", "dtype_bytes", "max_seq_len"):
            value = getattr(self, fname)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{fname} must be an int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{fname} must be >= 1, got {value}")

REPRESENTATIVE_CONFIGS = [
    ModelConfig("TinyLM-160M (MHA, fp16)", 12, 12, 64, 2),
    ModelConfig("SmallLM-1.5B (GQA, fp16)", 28, 2, 128, 2),
    ModelConfig("SmallLM-1.5B (GQA, int8)", 28, 2, 128, 1),
    ModelConfig("MidLM-7B (GQA, fp16)", 32, 8, 128, 2)]
class KVCacheBudget:
    """KV cache memory calculator: bytes = 2 (K and V tensors) x n_layers x
    n_kv_heads x head_dim x seq_len x dtype_bytes -- linear in sequence
    length, the whole motivation for compression."""
    @staticmethod
    def bytes_per_token(cfg: ModelConfig) -> int:
        """Cache bytes carried by ONE cached token across all layers."""
        return 2 * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim * cfg.dtype_bytes
    @staticmethod
    def total_bytes(cfg: ModelConfig, seq_len: int) -> int:
        """Cache bytes for a sequence of `seq_len` cached tokens."""
        if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 1:
            raise ValueError(f"seq_len must be a positive int, got {seq_len!r}")
        return KVCacheBudget.bytes_per_token(cfg) * seq_len
    @staticmethod
    def table(configs: list[ModelConfig], seq_lens: list[int]) -> pd.DataFrame:
        """Cache size in MiB (rows: configs, columns: sequence lengths)."""
        rows: dict[str, dict[str, float]] = {}
        for cfg in configs:
            per_token = KVCacheBudget.bytes_per_token(cfg)
            row: dict[str, float] = {"bytes/token": per_token}
            for seq_len in seq_lens:
                row[f"{seq_len // 1024}k tok"] = KVCacheBudget.total_bytes(cfg, seq_len) / 2**20
            rows[cfg.name] = row
        return pd.DataFrame.from_dict(rows, orient="index")
def optional_torch_crosscheck(cfg: ModelConfig, seq_len: int) -> None:
    """Verify the byte formula against a real torch tensor when available; in
    this sandbox torch is absent, so this prints SKIPPED."""
    try:
        import torch  # heavy optional import, guarded on purpose
    except ImportError:
        print("SKIPPED (torch unavailable) -- byte formula verified by arithmetic instead.")
        return
    cache = torch.zeros((2, cfg.n_layers, cfg.n_kv_heads, cfg.head_dim, seq_len),
                        dtype=torch.float16)
    torch_bytes = cache.numel() * cache.element_size()
    formula = KVCacheBudget.total_bytes(cfg, seq_len)
    print(f"torch tensor = {torch_bytes:,} B, formula = {formula:,} B, match = {torch_bytes == formula}")
class SyntheticAttentionSimulator:
    """Generates synthetic pre-softmax attention score matrices imitating the
    statistics compression papers exploit: few "important" keys collect most
    of the attention mass (sparsity), key 0 absorbs stray mass (sink)."""
    def __init__(self, seed: int = SEED) -> None:
        """Store the seed; every call re-derives its own rng (deterministic)."""
        self.seed = seed
    def score_matrix(self, n_queries: int = 96, n_keys: int = 512,
                     n_important: int = 48, noise_scale: float = 0.35,
                     boost: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, important), scores of shape (n_queries, n_keys). Each
        query boosts a random subset of the important keys, so a small
        observation window sees only part of the important set."""
        if n_important < 1 or n_important > n_keys or n_queries < 1:
            raise ValueError("need 1 <= n_important <= n_keys and n_queries >= 1")
        rng = np.random.default_rng(self.seed)
        scores = rng.normal(0.0, noise_scale, size=(n_queries, n_keys))
        important = np.sort(rng.choice(n_keys, size=n_important, replace=False))
        picks = max(1, n_important // 8)  # per-query sparsity: only a subset is boosted
        for q in range(n_queries):
            chosen = rng.choice(important, size=min(picks, n_important), replace=False)
            scores[q, chosen] += boost * rng.uniform(0.6, 1.4, size=chosen.size)
        scores[:, 0] += 1.0  # attention sink: key 0 absorbs stray mass
        return scores, important
    def recurrent_matrix(self, n_queries: int = 96, n_keys: int = 96,
                         key_token: int = 7) -> tuple[np.ndarray, int]:
        """Scores where `key_token` is important early, quiet mid-stream, then
        needed again; the quiet phase is slightly negative so window-only
        observation (like SnapKV's) ranks it below average at compression time."""
        rng = np.random.default_rng(self.seed)
        scores = rng.normal(0.0, 0.35, size=(n_queries, n_keys))
        early_end = n_queries // 5                 # rows 0..18: important now
        mid_end = n_queries // 2                    # rows 19..47: drifted away
        scores[:early_end, key_token] += rng.uniform(2.5, 3.5, early_end)
        scores[early_end:mid_end, key_token] -= 0.15
        scores[mid_end:, key_token] += rng.uniform(2.5, 3.5, n_queries - mid_end)
        return scores, key_token
class EvictionPolicy(ABC):
    """Base class for budget-limited token selection. Subclasses implement
    _keep(); select() adds shared validation and the budget >= n_keys
    short-circuit and returns a boolean keep mask of length n_keys."""
    name: str = "base"
    def select(self, scores: np.ndarray, budget: int) -> np.ndarray:
        """Return the boolean keep mask for `budget` tokens of the cache."""
        self._validate(scores, budget)
        n_keys = scores.shape[1]
        if budget >= n_keys:
            return np.ones(n_keys, dtype=bool)  # nothing to evict
        return self._keep(scores, budget)
    def _validate(self, scores: np.ndarray, budget: int) -> None:
        """Reject wrong types, NaN/inf scores, empty caches and bad budgets."""
        if not isinstance(scores, np.ndarray) or scores.ndim != 2:
            raise TypeError("scores must be a 2-D numpy array (n_queries, n_keys)")
        if not np.issubdtype(scores.dtype, np.floating):
            raise TypeError("scores must be a floating-point array")
        if not np.all(np.isfinite(scores)):
            raise ValueError("scores contain NaN or infinity")
        if scores.shape[1] < 1:
            raise ValueError("scores must contain at least one key/token column")
        if isinstance(budget, bool) or not isinstance(budget, (int, np.integer)):
            raise TypeError(f"budget must be an int, got {type(budget).__name__}")
        if budget < 1:
            raise ValueError(f"budget must be >= 1, got {budget}")
    @abstractmethod
    def _keep(self, scores: np.ndarray, budget: int) -> np.ndarray:
        """Policy-specific selection of `budget` keys."""
    @staticmethod
    def top_k_mask(values: np.ndarray, budget: int) -> np.ndarray:
        """Boolean mask keeping the `budget` largest entries of `values`."""
        keep = np.zeros(values.size, dtype=bool)
        keep[np.argsort(values, kind="stable")[::-1][:budget]] = True
        return keep
class RandomEviction(EvictionPolicy):
    """Baseline: keep `budget` uniformly random tokens (uses no attention info)."""
    name = "uniform-random"
    def __init__(self, seed: int = SEED) -> None:
        """Fix the seed so random eviction is reproducible."""
        self.seed = seed
    def _keep(self, scores: np.ndarray, budget: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        return EvictionPolicy.top_k_mask(rng.random(scores.shape[1]), budget)
class RecencyWindowEviction(EvictionPolicy):
    """Baseline: keep only the `budget` most recent tokens (sliding window)."""
    name = "recency-window"
    def _keep(self, scores: np.ndarray, budget: int) -> np.ndarray:
        keep = np.zeros(scores.shape[1], dtype=bool)
        keep[scores.shape[1] - budget:] = True
        return keep
class H2OEviction(EvictionPolicy):
    """H2O (heavy hitters): keep tokens with the largest ACCUMULATED score
    (column sum over all observed queries) -- early importance stays visible
    forever, which lets H2O survive the recurrence edge case."""
    name = "H2O (heavy hitters)"
    def _keep(self, scores: np.ndarray, budget: int) -> np.ndarray:
        return EvictionPolicy.top_k_mask(scores.sum(axis=0), budget)
class SnapKVEviction(EvictionPolicy):
    """SnapKV: score tokens from a small observation window at the END of the
    queries; pooling is window-weighted (recent rows count more), imitating
    prefill-time compression."""
    name = "SnapKV (window obs.)"
    def __init__(self, obs_window: int = 16) -> None:
        """Validate and store the observation window size (in query rows)."""
        if isinstance(obs_window, bool) or not isinstance(obs_window, int) or obs_window < 1:
            raise ValueError(f"obs_window must be an int >= 1, got {obs_window!r}")
        self.obs_window = obs_window
    def _keep(self, scores: np.ndarray, budget: int) -> np.ndarray:
        window = scores[-self.obs_window:, :]
        weights = np.linspace(0.25, 1.0, window.shape[0])[:, None]  # recency-weighted
        pooled = (window * weights).sum(axis=0) / weights.sum()
        return EvictionPolicy.top_k_mask(pooled, budget)
class SinkWindowEviction(EvictionPolicy):
    """StreamingLLM: pin the first `n_sink` sink tokens, fill with a recent window."""
    name = "sink+window (StreamingLLM)"
    def __init__(self, n_sink: int = 4) -> None:
        """Validate and store the number of pinned sink tokens."""
        if isinstance(n_sink, bool) or not isinstance(n_sink, int) or n_sink < 0:
            raise ValueError(f"n_sink must be an int >= 0, got {n_sink!r}")
        self.n_sink = n_sink
    def _keep(self, scores: np.ndarray, budget: int) -> np.ndarray:
        n = scores.shape[1]
        keep = np.zeros(n, dtype=bool)
        n_sink = min(self.n_sink, budget, n)
        keep[:n_sink] = True  # sinks take priority: they are not ordinary content
        remaining = budget - n_sink
        if remaining > 0:
            keep[n - remaining:] = True  # sliding local window fills the rest
        return keep
def default_policies(n_sink: int = 4, obs_window: int = 16) -> list[EvictionPolicy]:
    """The five policies compared throughout the module (single factory, DRY)."""
    return [RandomEviction(), RecencyWindowEviction(), H2OEviction(),
            SnapKVEviction(obs_window), SinkWindowEviction(n_sink)]
class PolicyBenchmark:
    """Sweeps compression ratios and measures retention per policy (1.0 =
    nothing important lost). Compression ratio = original tokens / retained
    tokens, so budget = n_keys // ratio."""
    RATIOS: tuple[int, ...] = (2, 4, 8, 16, 32)
    def __init__(self, scores: np.ndarray, important: np.ndarray,
                 policies: list[EvictionPolicy] | None = None) -> None:
        """Store the dataset and the policies to compare."""
        self.scores, self.important = scores, important
        self.policies = policies if policies is not None else default_policies()
    def run(self) -> pd.DataFrame:
        """One retention row per (policy, compression ratio); deterministic."""
        rows: list[dict] = []
        for ratio in self.RATIOS:
            budget = max(1, self.scores.shape[1] // ratio)
            for policy in self.policies:
                keep = policy.select(self.scores, budget)
                retention = attention_mass_retention(self.scores, keep, self.important)
                rows.append({"policy": policy.name, "compression_ratio": ratio,
                             "budget_tokens": budget, "retention": retention})
        return pd.DataFrame(rows)
class StreamingSimulator:
    """Long-stream decoding with drifting attention scores and a quality
    proxy. One long-range anchor token lives among the first `n_sink`
    positions (like a document header); its logit drifts 6.0 -> 4.0 over the
    stream. The perplexity proxy is exp(NLL) of the anchor under a softmax
    over the surviving cache; without sinks the anchor is evicted once the
    stream exceeds the window and the proxy collapses to ~window size."""
    def __init__(self, n_steps: int = 1500, window: int = 128, n_sink: int = 4,
                 seed: int = SEED) -> None:
        """Validate sizes and store the stream parameters."""
        if n_steps <= window or window < 8 or n_sink < 1:
            raise ValueError("need n_steps > window >= 8 and n_sink >= 1")
        self.n_steps, self.window, self.n_sink, self.seed = n_steps, window, n_sink, seed
    def run(self, keep_sinks: bool) -> pd.DataFrame:
        """Simulate the stream; returns per-step anchor probability and proxy."""
        rng = np.random.default_rng(self.seed)
        steps, probs, ppls = [], [], []
        for t in range(self.n_steps):
            anchor_logit = 6.0 - 2.0 * (t / (self.n_steps - 1))  # attention drift
            recent = rng.normal(1.0, 0.4, size=self.window)      # local context logits
            if keep_sinks:
                sinks = np.concatenate(([anchor_logit], rng.normal(0.8, 0.3, self.n_sink - 1)))
                logits = np.concatenate((sinks, recent))
                p_anchor = float(np.exp(anchor_logit) / np.exp(logits).sum())
                nll = -np.log(max(p_anchor, 1e-12))
            elif t < self.window:
                # anchor is still inside the recent window early in the stream
                logits = np.concatenate(([anchor_logit], recent[:-1]))
                p_anchor = float(np.exp(anchor_logit) / np.exp(logits).sum())
                nll = -np.log(max(p_anchor, 1e-12))
            else:
                nll = float(np.log(self.window))  # anchor evicted: uniform fallback
            steps.append(t)
            probs.append(float(np.exp(-nll)))
            ppls.append(float(np.exp(nll)))
        df = pd.DataFrame({"step": steps, "anchor_prob": probs, "proxy_ppl": ppls})
        df["ppl_ma"] = df["proxy_ppl"].rolling(50, min_periods=1).mean()
        return df
def first_collapse_step(df: pd.DataFrame) -> int:
    """First decoding step whose raw perplexity proxy exceeds 50 (-1 if never)."""
    hits = df.loc[df["proxy_ppl"] > 50.0, "step"]
    return int(hits.iloc[0]) if len(hits) else -1
class PyramidBudgetPlanner:
    """Layer-wise KV budget allocation: uniform versus pyramid (PyramidKV style
    -- EARLY layers larger, LATER layers smaller, matching broad early
    attention and concentrated late attention). Both allocations spend the
    same total token budget: pure reallocation, not reduction."""
    def __init__(self, n_layers: int = 16, n_keys: int = 512,
                 per_layer_uniform: int = 128, seed: int = SEED) -> None:
        """Validate and store the study parameters."""
        if n_layers < 2 or n_keys < 16 or per_layer_uniform < 4:
            raise ValueError("need n_layers >= 2, n_keys >= 16, per_layer_uniform >= 4")
        self.n_layers, self.n_keys = n_layers, n_keys
        self.per_layer = per_layer_uniform
        self.total = per_layer_uniform * n_layers
        self.seed = seed
    def uniform_budgets(self) -> np.ndarray:
        """The naive flat allocation: every layer gets the same budget."""
        return np.full(self.n_layers, self.per_layer, dtype=int)
    def pyramid_budgets(self, min_budget: int = 8) -> np.ndarray:
        """Decreasing allocation (early heavy -> late light), same exact total."""
        weights = np.linspace(1.7, 0.3, self.n_layers)
        budgets = np.maximum(np.floor(self.total * weights / weights.sum()).astype(int),
                             min_budget)
        diff = self.total - int(budgets.sum())  # hand back rounding/clipping drift
        idx, guard = 0, 0
        while diff != 0 and guard < 10000:
            j = idx % self.n_layers
            if diff > 0:
                budgets[j] += 1
                diff -= 1
            elif budgets[j] > min_budget:
                budgets[j] -= 1
                diff += 1
            idx, guard = idx + 1, guard + 1
        if int(budgets.sum()) != self.total:
            raise RuntimeError("pyramid allocation failed to match the total budget")
        return budgets
    def compare_retention(self, n_queries: int = 96) -> pd.DataFrame:
        """Per-layer H2O retention under uniform vs pyramid budgets; important
        keys decrease with depth, so a fixed per-layer budget starves early
        layers and wastes slots on late ones."""
        simulator = SyntheticAttentionSimulator(self.seed)
        n_important = np.linspace(200, 24, self.n_layers).astype(int)
        uniform, pyramid = self.uniform_budgets(), self.pyramid_budgets()
        rows: list[dict] = []
        for layer in range(self.n_layers):
            scores, important = simulator.score_matrix(
                n_queries=n_queries, n_keys=self.n_keys,
                n_important=int(n_important[layer]))
            r_uni = attention_mass_retention(
                scores, H2OEviction().select(scores, int(uniform[layer])), important)
            r_pyr = attention_mass_retention(
                scores, H2OEviction().select(scores, int(pyramid[layer])), important)
            rows.append({"layer": layer, "n_important": int(n_important[layer]),
                         "uniform_budget": int(uniform[layer]), "pyramid_budget": int(pyramid[layer]),
                         "retention_uniform": r_uni, "retention_pyramid": r_pyr})
        return pd.DataFrame(rows)
@dataclass(frozen=True)
class CachedToken:
    """One KV cache entry: token id plus its ABSOLUTE sequence position."""
    token_id: int
    position: int
class EdgeCaseScenarios:
    """Edge cases: what breaks each policy and why (clearly labelled demos)."""
    def __init__(self, scores: np.ndarray, important: np.ndarray) -> None:
        """Keep the benchmark dataset for the budget-related edge cases."""
        self.scores, self.important = scores, important
    def recurrence(self) -> None:
        """Recurrence: a token evicted at mid-stream is needed again later. H2O's
        accumulated score remembers the early phase and keeps the token;
        policies that only look at recent observations evict it."""
        simulator = SyntheticAttentionSimulator(SEED)
        scores, key_token = simulator.recurrent_matrix()
        mid, budget = scores.shape[0] // 2, scores.shape[1] // 2
        print(f"Token {key_token} is important early, quiet at the compression point")
        print(f"(row {mid}, budget {budget} of {scores.shape[1]} tokens), then needed again.")
        rows = []
        for policy in default_policies():
            keep = policy.select(scores[:mid], budget)  # only past is visible here
            rows.append({"policy": policy.name, "kept_key_token": bool(keep[key_token]),
                         "future_retention": attention_mass_retention(
                             scores[mid:], keep, np.array([key_token]))})
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("Only the cumulative policy (H2O) remembers early importance and recovers.")
    def tiny_budget(self) -> None:
        """Cache budget far too small: every policy loses most important mass."""
        budget = 3
        print(f"Budget of {budget} tokens out of {self.scores.shape[1]} ({self.important.size} important):")
        rows = []
        for policy in default_policies():
            keep = policy.select(self.scores, budget)
            rows.append({"policy": policy.name,
                         "retention": attention_mass_retention(
                             self.scores, keep, self.important)})
        print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print("All policies degrade; no eviction trick can fit 48 important tokens into 3 slots.")
    def position_index_confusion(self) -> None:
        """After eviction, array index != sequence position (RoPE needs positions)."""
        evicted = {2, 3, 4, 5}
        cache = [CachedToken(token_id=100 + p, position=p)
                 for p in range(12) if p not in evicted]
        kept_positions = [t.position for t in cache]
        print(f"Cache after evicting {sorted(evicted)}: kept absolute positions {kept_positions}")
        a, b = 0, 9
        naive = kept_positions.index(b) - kept_positions.index(a)
        print(f"Relative distance between absolute positions {a} and {b}:")
        print(f"  naive (array index after eviction): {naive}   <- wrong, eviction shifted the array")
        print(f"  correct (stored absolute positions): {b - a}")
        print("Rotary embeddings need relative positions, so real caches store (token, position) pairs.")
    def uniform_wastes_capacity(self, pyramid_study: pd.DataFrame) -> None:
        """Uniform layer budgets starve early layers and over-serve late ones."""
        starved = int((pyramid_study["n_important"] - pyramid_study["uniform_budget"])
                      .clip(lower=0).sum())
        wasted = int((pyramid_study["uniform_budget"] - pyramid_study["n_important"])
                     .clip(lower=0).sum())
        print(f"Uniform budgets across {len(pyramid_study)} layers leave {starved} slots unfilled")
        print(f"where broad attention needs them, spending {wasted} slots on late layers")
        print("whose important sets are small; the pyramid moves those slots early at the SAME total:")
        print(f"  mean retention uniform = {pyramid_study['retention_uniform'].mean():.3f}")
        print(f"  mean retention pyramid = {pyramid_study['retention_pyramid'].mean():.3f}")
    def input_validation_errors(self) -> None:
        """Invalid inputs must raise informative TypeError/ValueError, not corrupt state."""
        bad_nan = self.scores.astype(float).copy()
        bad_nan[0, 0] = np.nan
        cases = [
            ("budget = 0", lambda: H2OEviction().select(self.scores, 0)),
            ("budget as string '32'", lambda: H2OEviction().select(self.scores, "32")),
            ("scores as a python list", lambda: H2OEviction().select([[1.0, 2.0]], 1)),
            ("scores containing NaN", lambda: H2OEviction().select(bad_nan, 8)),
            ("empty cache (0 key columns)", lambda: H2OEviction().select(np.zeros((4, 0)), 1)),
            ("ModelConfig with n_layers = 0", lambda: ModelConfig("bad", 0, 2, 128)),
            ("SnapKV with obs_window = 0", lambda: SnapKVEviction(obs_window=0)),
        ]
        for label, attempt in cases:
            try:
                attempt()
                print(f"  {label}: NO ERROR RAISED (this would be a bug)")
            except (TypeError, ValueError) as err:
                print(f"  {label}: {type(err).__name__}: {err}")
    def run_all(self, pyramid_study: pd.DataFrame) -> None:
        """Run every edge case with clear sub-headers."""
        sub("Edge case 1: recurrence - a token evicted now is needed again later")
        self.recurrence()
        sub("Edge case 2: cache budget too small (all policies degrade)")
        self.tiny_budget()
        sub("Edge case 3: position-index confusion after eviction")
        self.position_index_confusion()
        sub("Edge case 4: uniform budgets waste early-layer capacity")
        self.uniform_wastes_capacity(pyramid_study)
        sub("Edge case 5: invalid inputs must raise informative errors")
        self.input_validation_errors()
def eli5_walkthrough() -> None:
    """Toy 12-sentence story narrated in plain language for a 5-year-old."""
    random.seed(SEED)
    np.random.seed(SEED)
    print("We are reading a story with 12 sentences, but our desk only fits 5 sticky notes.")
    print("Three sentences are about the dog -- those are the important ones to remember.")
    rng = np.random.default_rng(SEED)
    scores = rng.normal(0.0, 0.3, size=(4, 12))       # 4 questions, 12 sentence notes
    important = np.array([2, 7, 11])                  # the sentences about the dog
    scores[:, important] += 2.0                       # everyone keeps looking at the dog
    print("\nStep 1: count how much each sentence was looked at (add up the attention).")
    cumulative = scores.sum(axis=0)
    for i in range(12):
        marker = "   <- about the dog" if i in important else ""
        print(f"  sentence {i:2d}: looked-at total = {cumulative[i]:6.2f}{marker}")
    keep = H2OEviction().select(scores, 5)
    print(f"\nStep 2: keep the 5 biggest totals -> {np.flatnonzero(keep).tolist()}")
    print("Step 3: throw the other notes away -- our note pile is now less than half as big.")
    retention = attention_mass_retention(scores, keep, important)
    print(f"Step 4: of all the looking-at-dog attention, {retention:.0%} still has its note;")
    print("we remember everything important on a much smaller desk. That is H2O: keep the")
    print("heavy hitters and evict the rest -- evicted notes never come back.")
def plot_attention_matrix(scores: np.ndarray, important: np.ndarray) -> Path:
    """Figure 1: the input score matrix plus the H2O cumulative ranking signal."""
    path = _fig_path("MATH028_fig1_attention_matrix.png")
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9, 7), constrained_layout=True,
        gridspec_kw={"height_ratios": [2.4, 1.0]})
    image = ax_top.imshow(scores, aspect="auto", cmap="viridis", interpolation="nearest")
    fig.colorbar(image, ax=ax_top, label="Attention score (pre-softmax)")
    ax_top.set_xlabel("Key (cached token) position")
    ax_top.set_ylabel("Query position")
    ax_top.set_title(f"Synthetic attention scores: {scores.shape[0]} queries x {scores.shape[1]} keys (seed {SEED})")
    cumulative = scores.sum(axis=0)
    colors = np.where(np.isin(np.arange(cumulative.size), important), "tab:red", "tab:blue")
    ax_bot.bar(np.arange(cumulative.size), cumulative, color=colors, width=1.0)
    ax_bot.set_xlabel("Key (cached token) position")
    ax_bot.set_ylabel("H2O cumulative score")
    ax_bot.set_title("H2O ranking signal: accumulated attention per token")
    ax_bot.legend(handles=[Patch(color="tab:red", label="planted important token"),
                           Patch(color="tab:blue", label="other token")],
                  loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path
def plot_retention_vs_ratio(bench: pd.DataFrame) -> Path:
    """Figure 2: retention vs compression ratio for the five policies."""
    path = _fig_path("MATH028_fig2_retention_vs_ratio.png")
    pivot = bench.pivot(index="compression_ratio", columns="policy", values="retention")
    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    for policy in pivot.columns:
        ax.plot(pivot.index, pivot[policy], marker="o", label=policy)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(pivot.index))
    ax.set_xticklabels([f"{int(r)}x" for r in pivot.index])
    ax.set_xlabel("Compression ratio (original tokens / retained tokens)")
    ax.set_ylabel("Attention-mass retention on important tokens")
    ax.set_title("Quality vs memory: retention per compression ratio and eviction policy")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), title="Policy")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path
def plot_stream_stability(df_sink: pd.DataFrame, df_win: pd.DataFrame, window: int) -> Path:
    """Figure 3: sink+window vs window-only perplexity proxy over the stream."""
    path = _fig_path("MATH028_fig3_stream_stability.png")
    fig, ax = plt.subplots(figsize=(9.5, 5.2), constrained_layout=True)
    ax.plot(df_sink["step"], df_sink["ppl_ma"], color="tab:green",
            label="sink tokens + sliding window (StreamingLLM)")
    ax.plot(df_win["step"], df_win["ppl_ma"], color="tab:red",
            label="sliding window only (no sinks)")
    ax.axvline(window, color="gray", linestyle="--", label=f"anchor leaves a {window}-token window")
    ax.set_yscale("log")
    ax.set_xlabel("Decoding step (stream position)")
    ax.set_ylabel("Perplexity proxy (50-step rolling mean)")
    ax.set_title("Streaming stability: attention sinks keep the long-range anchor reachable")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path
def plot_pyramid_budgets(study: pd.DataFrame) -> Path:
    """Figure 4: per-layer uniform vs pyramid budgets and resulting retention."""
    path = _fig_path("MATH028_fig4_pyramid_budgets.png")
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    x, width = study["layer"], 0.4
    ax_left.bar(x - width / 2, study["uniform_budget"], width, label="uniform budgets")
    ax_left.bar(x + width / 2, study["pyramid_budget"], width, label="pyramid budgets")
    ax_left.set_xlabel("Layer index")
    ax_left.set_ylabel("KV budget (retained tokens)")
    ax_left.set_title("Per-layer KV cache budgets (same total)")
    ax_left.set_xticks(range(0, len(study), 2))
    ax_left.legend(loc="upper right")
    ax_right.plot(x, study["retention_uniform"], marker="o", label="uniform budgets")
    ax_right.plot(x, study["retention_pyramid"], marker="s", label="pyramid budgets")
    ax_right.set_xlabel("Layer index")
    ax_right.set_ylabel("H2O attention-mass retention")
    ax_right.set_title("Layer-wise retention under each allocation")
    ax_right.set_ylim(0.0, 1.05)
    ax_right.set_xticks(range(0, len(study), 2))
    ax_right.grid(True, alpha=0.3)
    ax_right.legend(loc="lower right")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path
@dataclass
class Exercise1Solution:
    """Exercise 1: KV cache memory calculator for several model configurations."""
    seq_lens: tuple = (1024, 8192, 32768, 131072)
    configs: list = field(default_factory=lambda: list(REPRESENTATIVE_CONFIGS))
    def run(self) -> pd.DataFrame:
        """Print the MiB table and the fp16 -> int8 halving check."""
        table = KVCacheBudget.table(self.configs, self.seq_lens)
        print(table.to_string(float_format=lambda v: f"{v:,.1f}"))
        fp16 = KVCacheBudget.bytes_per_token(self.configs[1])
        int8 = KVCacheBudget.bytes_per_token(self.configs[2])
        print(f"fp16 -> int8 KV halves the cache: {fp16:,} -> {int8:,} bytes/token (exact = {int8 * 2 == fp16})")
        seven_b_gib = KVCacheBudget.total_bytes(self.configs[3], 131072) / 2**30
        print(f"A 128k-token prompt on the 7B-class config holds {seven_b_gib:,.1f} GiB.")
        return table
@dataclass
class Exercise2Solution:
    """Exercise 2: H2O eviction on a synthetic matrix; retention at 75/50/25% budgets."""
    n_queries: int = 96
    n_keys: int = 512
    n_important: int = 48
    keep_fractions: tuple = (0.75, 0.50, 0.25)
    def run(self) -> pd.DataFrame:
        """Compare H2O retention against a recency window at equal budgets."""
        scores, important = SyntheticAttentionSimulator(SEED).score_matrix(
            self.n_queries, self.n_keys, self.n_important)
        h2o, recency = H2OEviction(), RecencyWindowEviction()
        rows = []
        for fraction in self.keep_fractions:
            budget = max(1, int(round(self.n_keys * fraction)))
            for policy in (h2o, recency):
                keep = policy.select(scores, budget)
                retention = attention_mass_retention(scores, keep, important)
                rows.append({"keep_budget": f"{int(fraction * 100)}%", "policy": policy.name,
                             "budget_tokens": budget, "retention": retention})
        df = pd.DataFrame(rows)
        print(df.pivot(index="keep_budget", columns="policy", values="retention")
              .to_string(float_format=lambda v: f"{v:.3f}"))
        print("H2O keeps the important mass at every budget; recency loses roughly the tokens it drops.")
        return df
@dataclass
class Exercise3Solution:
    """Exercise 3: sink+window vs window-only stability on a long synthetic stream."""
    n_steps: int = 1500
    window: int = 128
    n_sink: int = 4
    def run(self) -> dict:
        """Print tail perplexity proxies and the collapse step for both layouts."""
        streamer = StreamingSimulator(self.n_steps, self.window, self.n_sink)
        df_sink, df_win = streamer.run(keep_sinks=True), streamer.run(keep_sinks=False)
        stats = {
            "sink_tail_mean_ppl": round(float(df_sink["proxy_ppl"].tail(300).mean()), 2),
            "window_tail_mean_ppl": round(float(df_win["proxy_ppl"].tail(300).mean()), 2),
            "window_collapse_step": first_collapse_step(df_win),
        }
        print(f"sink+window tail(300) mean proxy ppl = {stats['sink_tail_mean_ppl']}")
        print(f"window-only tail(300) mean proxy ppl = {stats['window_tail_mean_ppl']}")
        print(f"window-only collapse step (proxy > 50) = {stats['window_collapse_step']}")
        print("Conclusion: pinning 4 sink tokens keeps the long-range anchor reachable for")
        print("the whole stream; a pure sliding window collapses once the anchor leaves it.")
        return stats
def main() -> None:
    """Run all scenarios, the ELI5 walkthrough, the exercises; save all figures."""
    random.seed(SEED)
    np.random.seed(SEED)

    section("MATH-028 | 1. KV cache memory grows linearly (memory calculator)")
    print("KV cache bytes = 2 (K and V) x layers x kv_heads x head_dim x seq_len x dtype_bytes")
    configs = REPRESENTATIVE_CONFIGS
    print("Cache size in MiB (1 MiB = 2**20 bytes):")
    print(KVCacheBudget.table(configs, (1024, 8192, 32768, 131072))
          .to_string(float_format=lambda v: f"{v:,.1f}"))
    cfg = configs[1]
    print(f"\n{cfg.name}: {KVCacheBudget.bytes_per_token(cfg):,} bytes per cached token.")
    base_mib = KVCacheBudget.total_bytes(cfg, 32768) / 2**20
    print(f"A 32k-token prompt holds {base_mib:,.1f} MiB of KV cache; retained MiB by ratio:")
    for ratio in PolicyBenchmark.RATIOS:
        print(f"  compression ratio {ratio:>2}x -> {base_mib / ratio:7.1f} MiB retained")
    optional_torch_crosscheck(cfg, 1024)

    section("MATH-028 | 2. Eviction policies on synthetic attention scores")
    simulator = SyntheticAttentionSimulator(SEED)
    scores, important = simulator.score_matrix(n_queries=96, n_keys=512, n_important=48)
    print(f"Synthetic scores {scores.shape}; important: {important.size} of {scores.shape[1]} (seed {SEED}).")
    plot_attention_matrix(scores, important)
    bench = PolicyBenchmark(scores, important).run()
    print("\nAttention-mass retention on important tokens (higher is better):")
    print(bench.pivot(index="compression_ratio", columns="policy", values="retention")
          .to_string(float_format=lambda v: f"{v:.3f}"))
    plot_retention_vs_ratio(bench)

    section("MATH-028 | 3. StreamingLLM: sink tokens + sliding window vs window-only")
    streamer = StreamingSimulator(n_steps=1500, window=128, n_sink=4)
    df_sink, df_win = streamer.run(keep_sinks=True), streamer.run(keep_sinks=False)
    print("Perplexity proxy = exp(NLL of the long-range anchor token); lower is better.")
    for label, df in (("sink+window", df_sink), ("window-only", df_win)):
        tail = df["proxy_ppl"].tail(300)
        print(f"  {label:12s}: tail mean {tail.mean():6.2f}, max {tail.max():6.1f}, collapse {first_collapse_step(df)}")
    sample = df_sink[df_sink["step"].isin([0, 500, 1000, 1499])][["step", "anchor_prob", "proxy_ppl"]]
    print("\nSink+window layout, sample steps (anchor drifts, stays reachable):")
    print(sample.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    plot_stream_stability(df_sink, df_win, streamer.window)

    section("MATH-028 | 4. PyramidKV: layer-wise budget allocation")
    planner = PyramidBudgetPlanner(n_layers=16, n_keys=512, per_layer_uniform=128)
    study = planner.compare_retention()
    print("Same 2,048-token total over 16 layers; important tokens decrease with depth:")
    print(study.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"mean retention: uniform = {study['retention_uniform'].mean():.3f}, "
          f"pyramid = {study['retention_pyramid'].mean():.3f}")
    plot_pyramid_budgets(study)

    section("MATH-028 | 5. Edge cases and failure modes")
    EdgeCaseScenarios(scores, important).run_all(study)

    section("MATH-028 | 6. ELI5 walkthrough (toy example)")
    eli5_walkthrough()

    section("MATH-028 | 7. Exercise solutions")
    sub("Exercise 1: KV cache memory calculator")
    Exercise1Solution().run()
    sub("Exercise 2: H2O eviction retention at 75/50/25% budgets")
    Exercise2Solution().run()
    sub("Exercise 3: sink+window vs window-only stream stability")
    Exercise3Solution().run()

    section("MATH-028 | done")
    print("Fixed seed 42: re-runs reproduce every number. Figures live in ./figures/:")
    for figure in sorted(FIGURES_DIR.glob("MATH028_fig*.png")):
        print(f"  {figure.name}")

if __name__ == "__main__":
    main()
