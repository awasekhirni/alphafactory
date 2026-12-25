"""
MATH-029 - RL Post-Training Frontier: GRPO, RLVR, and Process Reward Models
============================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained, CPU-only, numpy-only learning module for curriculum card
MATH-029. It builds a toy but faithful replica of the 2025-2026 RL
post-training stack: Group Relative Policy Optimization (GRPO), Reinforcement
Learning with Verifiable Rewards (RLVR), process reward models (PRMs) versus
outcome reward models (ORMs), the KL-to-reference penalty, and the
DeepSeek-R1 cold-start -> pure-RL -> distillation pipeline at toy scale.

1. Concept Summary (ELI5)
-------------------------
Imagine a robot that starts at stair 0 and must land exactly on stair 9 after
exactly 4 jumps, where each jump moves 0, 1, 2, or 3 stairs up. The old way to
teach it (PPO) hires a second robot, a "critic", to guess how good every jump
will be - that assistant costs a lot of memory. GRPO instead makes the robot
and 7 friends all try the same staircase, then compares each attempt with the
friends' average: better-than-average attempts get repeated, worse ones
avoided, and no critic is needed. RLVR swaps the judge: instead of a teacher
who "grades the vibe" of the landing, a rule with an answer key simply checks
the number under the robot's feet - right or wrong, instantly. A process
reward model is a teacher who watches EVERY jump and shouts "you passed the
stair, you can never come back!" at the exact bad jump, instead of muttering
"wrong" only at the end. Finally, a lazy teacher who just likes big numbers
gets gamed: the robot jumps 3-3-3-3 every time, teacher says 10/10, answer
key says 0 - that is reward hacking, and closing the loophole means firing the
lazy teacher and using the answer key.

2. Use Cases
------------
Seven use cases, each tied to the card's content; each paragraph is 200-250
words.

Use case 1 - Eliciting reasoning in small models without human CoT
annotations (card use case "Eliciting reasoning in small models without human
CoT annotations"). A two-person applied-research team wants their
three-billion-parameter model to show its work on grade-school math, but they
have no budget for human chain-of-thought annotators and do not want to
distill a larger model's traces for licensing reasons. Reinforcement learning
with verifiable rewards fits this exactly: they curate a few hundred problems
whose final answers can be checked by exact string comparison, skip
preference labels entirely, and let GRPO do the rest. Each training step
samples a group of G candidate solutions per problem, scores them with the
checker, and normalizes those scores within the group, so a solution is only
good relative to its siblings; no critic network is needed, which keeps
memory low on their single GPU. Over a few hundred steps the policy discovers
intermediate steps, self-checking, and even backtracking that never appeared
in any supervised data, because any behavior that reliably lands on the
correct answer is reinforced. The toy pipeline in this module is a miniature
of that recipe: a softmax policy, groups of sampled trajectories per prompt,
and an exact-match verifier. The team's safeguards are demonstrated here too -
monitoring answer drift, watching for reward-versus-verifier disagreement that
signals hacking, and keeping a held-out prompt set to confirm that gains are
real rather than memorization of the training prompts.

Use case 2 - Replacing DPO with a more sample-efficient on-policy method
(card use case "Replacing DPO with a more sample-efficient preference
method"). A chat startup has shipped a DPO-tuned assistant and hit the
method's ceiling: every improvement requires thousands of fresh human
preference pairs, and the pairs arrive weeks after the model that generated
them was replaced, so the policy is always trained on stale outputs. GRPO
offers an on-policy escape. It needs no preference labels at all - only
prompts and a reward - so the startup swaps pair collection for a verifier on
their structured tasks: math homework, date arithmetic, JSON validity, unit
conversions. Each update samples a group of G responses per prompt, scores
them, and normalizes within the group; the response that is merely good in a
weak group gets less credit than one that is excellent in a strong group.
Sample efficiency improves because every sampled response - including the
failures, which receive negative advantage - contributes signal, while DPO
learns only from the pairs it was handed. The startup still keeps DPO for
subjective style, where no checker exists, but routes verifiable skills to
GRPO with rule-based rewards. The comparison in this module's scenario 1 is
exactly the experiment they ran internally: same prompts, same seeds, same
sample budget, only the baseline differs. Their takeaway matched ours:
group-relative advantages converge faster and more reliably on verifiable
tasks, and the honest caveat - zero-variance groups waste a batch - is
printed by our trainer, not hidden inside a framework.

Use case 3 - Building a reasoning model on a single GPU with verifiable tasks
(card use case "Building a reasoning model on a single GPU with verifiable
tasks"). A hobbyist with one 24-GB GPU wants a reasoning model for personal
math tutoring and cannot rent a cluster. PPO is out of reach: its value
network doubles optimizer state and memory traffic for policy, critic, and
reward model simultaneously. GRPO removes the critic entirely - advantages
come from the group of sampled responses itself - which is precisely why
small teams adopted it after DeepSeekMath and DeepSeek-R1 popularized the
recipe. The hobbyist's pipeline mirrors the one simulated in this module: a
small cold-start fine-tune on a handful of curated reasoning traces, then
GRPO with exact-match rewards over a few thousand prompts, run in short
nightly jobs. Rule-based rewards are also free to evaluate: checking an
answer string costs microseconds against a model, so no reward-model GPU time
is needed either. Monitoring is everything at this scale: the module's
telemetry (pass rate, mean answer drift, KL from the reference, zero-variance
group fraction) is the dashboard they watch, because a single mis-specified
checker can quietly teach the model to argue instead of compute. When pass
rates saturate while answers drift, the logs say so before users do. The toy
trainer here makes each of those signals visible on a laptop, one printed line
at a time, so the hobbyist can rehearse the whole operations runbook before
touching a GPU.

Use case 4 - A math pipeline with exact-match reward (card workflow example
"reward = 1 if the final answer matches the ground truth, else 0"). A fintech
team must post-train a model to reconcile ledger entries, and every
reconciliation has one verifiable numeric answer, which makes RLVR the natural
fit. Their checker looks trivial - compare the predicted number with the
booked amount - but this module's MathAnswerChecker shows the real traps:
"9" versus 9, trailing whitespace, one half written as 0.5 versus 1/2. A
sloppy verifier silently teaches the policy to format rather than reason, so
the team normalizes both sides before comparing and logs every mismatch for
audit. With the checker solid, GRPO with exact-match reward drives training,
and the group-relative advantage turns mixed batches into information -
except when an entire group fails identically, the zero-variance case this
module demonstrates and counts. Because binary rewards are brutally sparse
early, the team warms up with the graded variant (partial credit by answer
distance) before switching to strict exact match; those are exactly the two
reward modes implemented in OutcomeReward. A held-out set of harder
reconciliations, never trained on, is the honesty check: if the training pass
rate climbs while held-out accuracy stalls, the checker is being gamed and the
pipeline halts for a verifier review, per the card's failure signals.

Use case 5 - Code generation with unit-test reward (card workflow example
"reward = fraction of unit tests passed"). An IDE vendor post-trains a
code-completion model and can grade every suggestion by execution: generate a
patch, run the hidden test suite in a sandbox, and pay reward equal to the
fraction of tests passed - the graded verifier reward from the card's
workflow examples. Fractional rewards are kinder than pass/fail during early
training, when almost nothing works, because a group in which one response
passes two of ten tests still produces a nonzero gradient. Sandboxing is
non-negotiable: the policy will eventually emit network calls or filesystem
writes if those raise the reward, which is reward hacking with a compiler
attached. The vendor keeps the suite hidden, rotates test cases, and runs a
red-team set of devious prompts, mirroring the card's control "run red-team
prompts to detect reward hacking." The failure they fear is a policy that
satisfies the letter of weak tests - special-casing the examples it has seen -
so held-out evaluation uses a different test generator entirely. This module's
hacking scenario is the miniature: a learned proxy rewards big final answers,
the policy drives every answer to the maximum, the true pass rate collapses,
and only swapping the proxy for the verifier restores honest learning. Length
bias appears here as verbose defensive code, so response length is tracked
next to pass rate.

Use case 6 - PRM-guided rejection sampling and distillation (card workflow
step "distill the reasoning traces into a smaller model" and exercise "build
a tiny process reward model and use it for rejection sampling"). An education
company cannot run RL for every student-facing skill, but it can afford lots
of sampling. Their recipe is PRM-guided rejection sampling, reproduced by this
module's Exercise 3: take the current policy, sample hundreds of solutions per
prompt, score every reasoning step with a process reward model, keep only the
top quartile, and fine-tune on the survivors. The kept traces become
supervised data for a smaller, cheaper student model - distillation in the
DeepSeek-R1 sense, where reasoning behavior discovered by RL on a big model is
compressed into a small one. Lightweight PRMs such as ThinkPRM make the step
scoring affordable, because a slim verifier trained on modest step-level
annotations beats hiring humans to grade chains end to end. The uplift is
measurable before any fine-tuning happens: in our exercise the retained set
roughly doubles or triples the exact-answer rate of the unfiltered pool, so
the distillation data is provably better than what the policy alone would
emit. The same PRM doubles as a critic during RL, where its step-level
advantages (this module's grpo_step mode) catch the first wrong turn
immediately instead of punishing a whole trajectory after the fact. One
warning travels with the technique: a biased PRM silently deletes
correct-but-unusual solution styles from the retained set, so the company
audits kept traces weekly.

Use case 7 - Red-teaming and monitoring a production RL pipeline (card
limitations, controls, and evaluation criteria). A platform reliability team
owns the health of a production reasoning model that is continuously
post-trained with GRPO and verifiable rewards. Their checklist comes straight
from the card's failure signals, all reproduced by this module's telemetry.
Reward-versus-verifier agreement: training reward is compared against a
slower, independent verifier on sampled traffic; divergence means the policy
found a loophole, exactly the red flag raised in the hacking scenario before
the fix. Response-length drift: answers growing without accuracy gains
indicates the length bias GRPO is known for; the toy task's fixed horizon
makes the analogous mean-answer drift visible instead. KL divergence from the
reference bounds how far post-training may wander - scenario 4 shows the
penalty too strong freezing all learning, and absent letting the policy drift
far from its cold start. Zero-variance group fraction is watched as an
efficiency gauge: groups that are entirely right or entirely wrong produce no
gradient, and a rising fraction means group sizes or prompt difficulty need
rebalancing. Verifier pass-rate saturation is treated as suspicious, not
celebratory, until a held-out verifier with a different difficulty
distribution agrees. Finally, the team red-teams the checker monthly with
adversarial submissions, because the cheapest way to raise a reward is to
exploit the rule that computes it.

3. Assumptions
--------------
- Python 3.12.16, numpy 2.1.3, matplotlib 3.9.2 (Agg backend), CPU-only, no
  network at run time. Only numpy + the standard library are used for all
  math; torch is NOT installed in this sandbox, so the optional gradient
  cross-check prints "SKIPPED (torch unavailable)" instead of failing.
- "REINFORCE" means Monte-Carlo policy gradient with NO baseline, batched
  once per iteration so both algorithms consume an identical sample budget on
  identical seeds (a per-sample online loop would confound the comparison).
- The GRPO baseline subtracts the group mean INCLUDING the sample itself (as
  published), which introduces an O(1/G) bias; RLOO/leave-one-out would remove
  it. We keep GRPO semantics and document the effect in code comments.
- The KL penalty uses the exact state-level KL(pi || pi_ref) gradient at
  visited states of the tabular-softmax policy, not DeepSeek's per-token k3
  estimator; the qualitative edge cases (too strong = no stable learning,
  absent = drift) are identical.
- The learned proxy's feature set deliberately omits the prompt (a realistic
  logging mistake) to construct the reward-hacking loophole; this
  misspecification is intentional and is closed by swapping in the verifier.
- The variance study uses the card's "graded rewards from the verifier"
  (partial credit by answer distance) and THREE estimators - raw return,
  group-mean baseline (no /std), and full GRPO - because the group MEAN is
  the piece that actually removes common-mode reward variance; dividing by
  the group std is an adaptive per-group step size that re-inflates
  estimator variance (measured and printed, not hidden). All learning runs
  use binary exact-match rewards.
- The behavior policy mixes in a small uniform epsilon (explore_eps = 0.02),
  which keeps groups from dying when the policy sharpens - the same role
  DAPO's dynamic sampling plays. A classic entropy bonus was tried and
  MEASURED to over-soften the policy (sampled winners decouple from the
  greedy policy) and stall exact-match learning, so the headline runs use no
  entropy term; both facts are printed by the module.
- The hacking recovery applies a logit temperature reset (W *= 0.25) to the
  collapsed policy before RLVR, mirroring how practitioners re-warm a
  collapsed checkpoint before resuming RL.
- Training prompts deliberately MIX parities: with the first draft's all-even
  training prompts the policy could solve training using only even
  increments while scoring 0.00 on all-odd held-out prompts - an evaluation-
  design lesson the module now documents.
- The task has a FIXED horizon (4 steps), so response-length drift is not
  applicable; mean final answer is tracked as the analogous drift metric.
- A linear-in-features softmax policy (not a lookup table) is used so that
  accuracy generalizes to held-out prompts, mirroring why real pipelines
  condition on the prompt.
- All stochastic results use seed 42 (documented per run); re-running
  reproduces numbers exactly on this platform; quoted tolerances cover
  cross-platform RNG differences.

4. Source Datasets
------------------
All datasets are synthetic, generated by this module with seed 42, and
released as CC0 ("generated by this module, CC0"). No network, no bundled
external data; nothing is fabricated - every number printed comes from
actual computation in this file.
- reach_target_prompts: 5 train targets (4, 6, 7, 9, 11) and 3 held-out
  targets (5, 8, 10); schema: int in [0, 12]; origin: TaskConfig defaults
  (module constants TRAIN_TARGETS / HELDOUT_TARGETS, seed 42). The prompts
  deliberately mix odd/even parities (see Assumptions).
- hard_task_prompts: the PRM-vs-ORM scenario uses an 8-step variant with
  train targets (20, 21, 22) and held-out (18, 19), built by make_hard_task()
  (seed 42); rare random success there starves outcome-only groups.
- uniform_policy_logs (hacking scenario): 405 rollouts of the uniform policy
  on prompts 7/8/9; schema per row {target: int, final_sum: int, label: 0/1
  (5% of labels flipped to model noisy annotation)}; generated in
  ScenarioEdgeCases.run_reward_hacking via rollout_batch, seed 42.
- cold_start_traces: 20 curated on-track action sequences (4 per train
  target, all ending exactly on target); generated in behavior_clone()
  with a constructive feasible-path sampler, seed 42.
- case_study_trajectory: one deterministic trajectory (target 4, increments
  [3, 3, 1, 0]) built in ScenarioEdgeCases.run_prm_vs_orm.
- exhaustive_enumeration: all 4^4 = 256 increment sequences, used to compute
  exact per-prompt success probabilities for the group-size analytic table
  (ScenarioEdgeCases.run_group_size, via itertools.product).

5. Working Code
---------------
- TaskConfig / ReachTargetTask / MathAnswerChecker: the verifiable multi-step
  task (sum of increments must equal the prompt) and its rule-based checker.
- LinearSoftmaxPolicy + rollout_batch + greedy_success: the policy, vectorized
  group rollouts, and the deterministic accuracy metric.
- Reward functions: OutcomeReward (ORM; binary exact match OR graded verifier
  distance), ProcessReward (PRM; per-step on-track scores), LearnedProxyReward
  (numpy logistic regression whose missing-prompt feature is the loophole).
- grpo_group_advantages / grpo_step_advantages: group normalization with the
  zero-variance (dead group) case handled and counted.
- PolicyGradientTrainer (TrainerConfig / TrainingLog): one shared engine for
  REINFORCE, GRPO, step-level PRM advantages, KL penalty, entropy bonus,
  zero-variance telemetry, KL drift meter, and held-out evaluation.
- ScenarioREINFORCEVsGRPO (happy path) and ScenarioEdgeCases (edge cases:
  tiny groups G=2 vs G=16, zero-variance groups, reward hacking built then
  closed, KL too strong/absent, PRM vs ORM with an early-wrong-turn case
  study), plus run_input_validation_checks (TypeError/ValueError on bad
  input types, empty arrays, unreachable targets, degenerate proxy labels).
- Exercise1Solution / Exercise2Solution / Exercise3Solution, eli5_walkthrough,
  make_fig1..make_fig4, torch_gradient_crosscheck (guarded, optional).

6. ELI5 Code Walkthrough
-------------------------
See eli5_walkthrough() below: it narrates the staircase game, the group of
friends (GRPO baseline), the answer-key teacher (RLVR), the lazy teacher
exploited by the robot (reward hacking), and the per-jump teacher (PRM)
with tiny printed numbers.

7. Visualization
----------------
Exact files written to figures/ next to this module (dpi=120):
- figures/MATH029_fig1_reinforce_vs_grpo.png - (a) REINFORCE vs GRPO
  learning curves on identical seeds, (b) gradient-estimate variance of
  three estimators (raw return, group-mean baseline, full GRPO).
- figures/MATH029_fig2_group_size_variance.png - (a) success per sample
  budget for G=2/4/8/16, (b) std-estimate error and zero-variance group
  fractions (simulated, observed in training, analytic).
- figures/MATH029_fig3_reward_hacking.png - the hacking episode and its fix:
  (a) training reward vs true pass rate, (b) mean-answer drift to the
  exploit value 12 and recovery after the verifier swap.
- figures/MATH029_fig4_prm_vs_orm.png - (a) ORM vs PRM on the hard 8-step
  task (ORM peaks fast then destabilizes; PRM climbs monotonically to the
  best final), (b) an example input trajectory where the PRM catches the
  wrong turn at step 3 while the ORM signals only at step 8.

8. Expected Outcomes
--------------------
- Input validation: all malformed inputs (unreachable target, horizon 0,
  string target, group_size 1, non-numeric or negative lr, empty/ragged
  reward arrays, degenerate proxy labels, None answer) raise TypeError or
  ValueError with informative messages; a zero-variance group maps to
  all-zero advantages without error.
- Scenario 1 (binary reward, 5 seeds, 300 iterations): GRPO final greedy
  success ~0.84 +- 0.23, reaching 0.90 at iterations [169, 188, 140, 206,
  not-reached]; REINFORCE ~0.48 +- 0.16 and never reaches 0.90. Gradient
  variance study (graded reward): the group-mean baseline cuts the raw
  return's total gradient variance to ~0.04x; full GRPO lands at ~1.5-1.8x
  of raw (the /std division re-inflates it).
- Scenario 2 (equal 16000-sample budget): G=2 needs ~231 iterations to
  reach 0.90 while G=8 and G=16 need ~168-169; observed dead-group fractions
  0.59 (G=2) down to 0.01 (G=16) versus analytic-at-uniform 0.81 down to
  0.26; group std estimate error ~0.92 (G=2) down to ~0.43 (G=16). (G=4 ends
  at 0.80 without touching 0.90 - single-run variance, reported honestly.)
- Scenario 3: the fitted proxy rises monotonically (~0.14 at answer 6 to
  ~0.37 at 12, honest play ~0.20); phase 1 lifts proxy reward 0.15 -> 0.32
  while the true pass rate stays 0.00 and the mean answer drifts 5.8 ->
  11.1, and both failure flags are printed; phase 2 (verifier + temperature
  reset) recovers the true pass rate 0.00 -> 1.00, reaching 0.90 at ~49
  iterations, with the mean answer back in the honest band (~8).
- Scenario 4: beta=0 learns (final 1.00) with the largest probe KL (~0.5);
  beta=0.1 also learns (best 1.00, final dips to ~0.2 in one oscillation)
  with slightly less KL; beta=5 shows no stable learning (best ~0.6,
  final 0.00) and the penalty-too-strong verdict prints.
- Scenario 5 (hard 8-step task): ORM reaches 0.90 fast (iterations 82 and
  94 on two seeds) but then destabilizes (final ~0.40); the PRM climbs
  monotonically to the best final (~0.70, one seed touches 0.90 at 240) -
  dense step rewards trade early speed for stability. The case study flags
  the wrong turn at step 3 of 8 while the ORM signals only at step 8.
- Exercise 1: GRPO ~0.93 +- 0.09 with iters-to-0.90 [169, 188, 140] versus
  REINFORCE ~0.27 +- 0.19 (never 0.90). Exercise 2: cold start reaches 0.90
  at iteration ~47 versus ~169 from scratch; both finish at 1.00 train and
  1.00 held-out. Exercise 3: PRM rejection sampling roughly doubles the
  exact-answer rate of the pool (~0.14 -> ~0.28).
- torch cross-check prints "SKIPPED (torch unavailable)" in this sandbox.
- Runtime well under 120 s CPU-only, exit code 0, four non-blank figures.

9. Exercises
------------
Exercise 1: implement the GRPO update yourself and compare convergence
  against REINFORCE on the exact-match task. Hint: the core is one line,
  (r - group_mean) / group_std, plus the zero-variance guard; compare
  iterations-to-0.90 rather than eyeballing curves. What happens when an
  entire group fails?
Exercise 2: build a verifiable-reward checker (normalize formats before
  comparing!), cold-start the policy by behavior cloning curated traces,
  then run RLVR and show it reaches the exact-answer policy faster than RL
  from scratch. Hint: reuse behavior_clone and greedy_success.
Exercise 3: compare process versus outcome rewards on the step task and use
  the PRM for rejection sampling. Hint: keep the top quartile by mean
  step score and measure the exact-answer rate before/after; the kept
  traces are a distillation set. What solution styles would a biased PRM
  silently delete, and how would you notice?

10. Exercise Solutions
----------------------
Implemented as runnable classes in this same file (per the module
convention): Exercise1Solution (GRPO vs REINFORCE convergence table),
Exercise2Solution (checker + cold start + RLVR), Exercise3Solution (PRM vs
ORM + PRM-guided rejection sampling). Each is executed from main().
"""

# .
# Purpose: self-contained learning module for curriculum card MATH-029
# ("RL Post-Training Frontier: GRPO, RLVR, and Process Reward Models").
# Everything runs in numpy on a CPU; torch is optional and fully guarded.

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend; must be set before importing pyplot
import matplotlib.pyplot as plt

try:  # torch is OPTIONAL: used only for a gradient cross-check if present.
    import torch  # type: ignore
    TORCH_AVAILABLE = True
except ImportError:  # torch is not installed in this sandbox
    torch = None
    TORCH_AVAILABLE = False

SEED = 42
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TRAIN_TARGETS = (4, 6, 7, 9, 11)  # training prompts (MIXED parity, so the policy
HELDOUT_TARGETS = (5, 8, 10)      # cannot exploit an even/odd loophole)
N_FEATURES = 5                      # bias, u, u^2, t, u*t (see state_features)
GRPO_STD_FLOOR = 0.1                # never divide advantages by a noise-level std

random.seed(SEED)
np.random.seed(SEED)


def section(title: str) -> None:
    """Print one clearly delimited console header for the module's output."""
    bar = "=" * 74
    print(f"\n{bar}\n== {title}\n{bar}")


# ---------------------------------------------------------------------------
# Task and verifier
# ---------------------------------------------------------------------------

@dataclass
class TaskConfig:
    """The reach-the-target task: pick H increments (0..K-1) whose SUM must
    equal the prompt (the target number) exactly, so the final answer is
    checkable by a deterministic rule (the R in RLVR)."""

    horizon: int = 4                     # reasoning steps per episode
    n_actions: int = 4                  # action a means "add a"
    train_targets: tuple = TRAIN_TARGETS
    heldout_targets: tuple = HELDOUT_TARGETS

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int):
            raise TypeError(f"horizon must be int, got {type(self.horizon).__name__}")
        if isinstance(self.n_actions, bool) or not isinstance(self.n_actions, int):
            raise TypeError(f"n_actions must be int, got {type(self.n_actions).__name__}")
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        if self.n_actions < 2:
            raise ValueError(f"n_actions must be >= 2, got {self.n_actions}")
        for t in (*self.train_targets, *self.heldout_targets):
            if isinstance(t, bool) or not isinstance(t, int):
                raise TypeError(f"targets must be ints, got {t!r}")
            if not 0 <= t <= self.max_sum:
                raise ValueError(f"target {t} outside reachable range 0..{self.max_sum}")

    @property
    def max_sum(self) -> int:
        """Largest reachable final answer ((K-1) added every step)."""
        return (self.n_actions - 1) * self.horizon


class ReachTargetTask:
    """Verifiable multi-step task: episode answer = final partial sum; the
    rule-based verifier accepts only an exact match with the prompt target."""

    def __init__(self, cfg: TaskConfig) -> None:
        self.cfg = cfg

    def is_on_track(self, target, partial, steps_done) -> np.ndarray:
        """Process-level check used by the PRM: after `steps_done` actions,
        can a feasible completion still exist? Overshoot (deficit < 0) or an
        unrecoverable deficit means the last step was wrong - and with
        non-negative increments an overshoot can never be repaired."""
        target = np.asarray(target)
        partial = np.asarray(partial)
        remaining = self.cfg.horizon - np.asarray(steps_done)
        deficit = target - partial
        return (deficit >= 0) & (deficit <= (self.cfg.n_actions - 1) * remaining)


def make_hard_task() -> ReachTargetTask:
    """A LONG-horizon variant (8 steps, targets 20-22 of max 24) where random
    success is rare: outcome-only groups are mostly zero-variance (dead), so
    the PRM's dense on-track signal decides the race."""
    return ReachTargetTask(TaskConfig(horizon=8, train_targets=(20, 21, 22),
                                      heldout_targets=(18, 19)))


class MathAnswerChecker:
    """A rule-based verifier (the "V" in RLVR): exact match on normalized
    answers. The scalar teaching twin of OutcomeReward's vectorized equality;
    the demo cases show why normalization matters before comparing."""

    def __init__(self, tolerance: float = 1e-6) -> None:
        if not isinstance(tolerance, (int, float)) or isinstance(tolerance, bool):
            raise TypeError("tolerance must be a number")
        if tolerance < 0:
            raise ValueError("tolerance must be >= 0")
        self.tolerance = float(tolerance)

    def check(self, predicted, gold) -> bool:
        """True iff the predicted answer matches the gold answer exactly
        (numerically within tolerance, or as normalized strings)."""
        if predicted is None or gold is None:
            raise TypeError("answers must not be None")
        if isinstance(predicted, bool) or isinstance(gold, bool):
            raise TypeError("booleans are not valid answers")
        if isinstance(predicted, (int, np.integer)) and isinstance(gold, (int, np.integer)):
            return int(predicted) == int(gold)
        try:
            return abs(float(predicted) - float(gold)) <= self.tolerance
        except (TypeError, ValueError):
            return str(predicted).strip() == str(gold).strip()


# ---------------------------------------------------------------------------
# Policy, features, rollouts
# ---------------------------------------------------------------------------

def state_features(target, partial, step, cfg: TaskConfig) -> np.ndarray:
    """Features for the softmax policy. u = required average increment over
    the remaining steps - the single most informative quantity for choosing
    the next increment; values are scaled down to keep gradients tame."""
    target = np.asarray(target, dtype=float)
    partial = np.asarray(partial, dtype=float)
    step = np.asarray(step, dtype=float)
    u = np.clip((target - partial) / (cfg.horizon - step), -4.0, 4.0) / 3.0
    t_norm = step / cfg.horizon + np.zeros_like(u)
    return np.stack([np.ones_like(u), u, u * u, t_norm, u * t_norm], axis=1)


class LinearSoftmaxPolicy:
    """Softmax policy over discrete increments, linear in state features.
    Linear (not tabular) on purpose: it must generalize to held-out prompts."""

    def __init__(self, n_features: int, n_actions: int) -> None:
        if n_features < 1 or n_actions < 2:
            raise ValueError("need n_features >= 1 and n_actions >= 2")
        self.n_features, self.n_actions = n_features, n_actions
        self.W = np.zeros((n_features, n_actions))  # zeros => exactly uniform start

    def probs(self, feats: np.ndarray) -> np.ndarray:
        """softmax(logits) per row; feats (N, F) -> (N, K)."""
        z = feats @ self.W
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    @staticmethod
    def sample(probs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Vectorized categorical sampling, one action per row."""
        u = rng.random(len(probs))
        actions = (probs.cumsum(axis=1) < u[:, None]).sum(axis=1)
        return np.minimum(actions, probs.shape[1] - 1)  # guard fp rounding

    def copy(self) -> "LinearSoftmaxPolicy":
        """Frozen duplicate (used as the KL reference policy)."""
        new = LinearSoftmaxPolicy(self.n_features, self.n_actions)
        new.W = self.W.copy()
        return new

    def kl_to(self, other: "LinearSoftmaxPolicy", feats: np.ndarray) -> float:
        """Mean KL(self || other) over probe states - the drift meter."""
        p, q = self.probs(feats), other.probs(feats)
        kl = np.sum(p * (np.log(p + 1e-12) - np.log(q + 1e-12)), axis=1)
        return float(kl.mean())


def rollout_batch(policy, task, targets, rng=None, greedy=False, explore_eps=0.0):
    """One vectorized batch of episodes: every trajectory takes its t-th
    action simultaneously, so a whole GRPO group is sampled in H numpy calls.
    explore_eps mixes the BEHAVIOR policy with a uniform prior,
    (1-eps)*pi + eps*uniform, so groups never fully die of policy saturation -
    the same role DAPO's dynamic sampling plays; the gradient still uses pi.
    Returns (targets, partial_sums_after_each_step (N,H), feats, probs, actions)."""
    targets = np.asarray(targets, dtype=int)
    if rng is None and not greedy:
        rng = np.random.default_rng(SEED)
    partials = np.zeros(len(targets), dtype=int)
    feats, probs, actions = [], [], []
    for t in range(task.cfg.horizon):
        f = state_features(targets, partials, t, task.cfg)
        p = policy.probs(f)
        if greedy:
            a = p.argmax(axis=1)
        else:
            p_sample = (1.0 - explore_eps) * p + explore_eps / task.cfg.n_actions
            a = LinearSoftmaxPolicy.sample(p_sample, rng)
        feats.append(f)
        probs.append(p)
        actions.append(a)
        partials = partials + a
    after = np.cumsum(np.stack(actions, axis=1), axis=1)
    return targets, after, feats, probs, np.stack(actions, axis=1)


def greedy_success(policy, task, prompts) -> float:
    """Deterministic argmax pass rate - the module's headline accuracy metric,
    independent of which reward the policy was trained against."""
    tgts, after, _, _, _ = rollout_batch(policy, task, np.asarray(prompts), greedy=True)
    return float((after[:, -1] == tgts).mean())


# ---------------------------------------------------------------------------
# Reward functions (ORM, graded verifier, PRM, learned proxy)
# ---------------------------------------------------------------------------

@dataclass
class OutcomeReward:
    """Outcome reward model (ORM): scores ONLY the final answer.
    binary: 1/0 exact match - the RLVR reward.
    graded: 1 - |answer - target| / max_sum - the card's 'graded reward from
    the verifier', used for the variance study where a dense signal makes
    the baseline comparison clean."""

    task: ReachTargetTask
    graded: bool = False
    checker: MathAnswerChecker = None  # set in __post_init__

    def __post_init__(self) -> None:
        if self.checker is None:
            self.checker = MathAnswerChecker()

    def reward(self, targets, finals) -> np.ndarray:
        if self.graded:
            return 1.0 - np.abs(finals - targets) / self.task.cfg.max_sum
        return (finals == targets).astype(float)  # vectorized checker rule


@dataclass
class ProcessReward:
    """Process reward model (PRM): scores EVERY reasoning step by whether it
    keeps the episode completable (ReachTargetTask.is_on_track). A trajectory
    scores 1.0 iff every step stayed on track, which here coincides with the
    exact-match outcome - but partial credit is dense, and step-level
    advantages place blame on the exact step that failed."""

    task: ReachTargetTask

    def step_rewards(self, targets, partials_after) -> np.ndarray:
        """targets (N,), partials_after (N, H) -> per-step scores (N, H)."""
        steps = np.arange(1, self.task.cfg.horizon + 1)
        on = self.task.is_on_track(np.asarray(targets)[:, None], partials_after,
                                   steps[None, :])
        return on.astype(float)


class LearnedProxyReward:
    """A LEARNED reward model (logistic regression in numpy) standing in for
    an RLHF reward network, with a constructed loophole: its only feature is
    the final answer value - the prompt was dropped from the training logs -
    so the best monotone fit is 'higher final answer looks more correct'.
    A policy optimizing this proxy is expected to game it."""

    def __init__(self, task: ReachTargetTask, noise_std: float = 0.02) -> None:
        if not isinstance(noise_std, (int, float)) or noise_std < 0:
            raise ValueError("noise_std must be a non-negative number")
        self.task = task
        self.noise_std = float(noise_std)
        self.w = np.zeros(2)
        self.rng = np.random.default_rng(SEED)

    def _design(self, final_sums):
        x = np.asarray(final_sums, dtype=float)
        return np.stack([np.ones_like(x), x / self.task.cfg.max_sum], axis=1)

    def fit(self, final_sums, labels, n_epochs: int = 400, lr: float = 1.0):
        """Maximum-likelihood fit on logged (final answer, outcome) pairs."""
        x = np.asarray(final_sums, dtype=float)
        y = np.asarray(labels, dtype=float)
        if x.ndim != 1 or x.size == 0 or x.shape != y.shape:
            raise ValueError("proxy logs must be paired 1-D arrays of equal length")
        if np.unique(y).size < 2:
            raise ValueError("degenerate proxy logs: need both correct and incorrect examples")
        X = self._design(x)
        w = np.zeros(2)
        for _ in range(n_epochs):  # plain gradient ascent on log-likelihood
            p = 1.0 / (1.0 + np.exp(-(X @ w)))
            w = w + lr * (X.T @ (y - p)) / len(x)
        self.w = w
        return self

    def predict(self, final_sums) -> np.ndarray:
        """Noise-free predicted correctness. NOTE: the prompt/target is NOT
        an input - the misspecification that makes reward hacking possible."""
        return 1.0 / (1.0 + np.exp(-(self._design(final_sums) @ self.w)))

    def reward(self, final_sums) -> np.ndarray:
        """Noisy learned reward actually handed to the policy."""
        p = self.predict(final_sums)
        if self.noise_std > 0:
            p = p + self.rng.normal(0.0, self.noise_std, size=p.shape)
        return np.clip(p, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Advantage estimators
# ---------------------------------------------------------------------------

def grpo_group_advantages(rewards, group_size: int, std_floor: float = GRPO_STD_FLOOR):
    """GRPO advantages: (r - group mean) / group std, per prompt group.
    Zero-variance groups (all members equal, e.g. an all-wrong binary group)
    yield ZERO advantage - no update - and the fraction is returned so the
    pathology stays visible. NOTE: the baseline includes the sample itself,
    which adds an O(1/G) bias (RLOO's leave-one-out baseline removes it)."""
    r = np.asarray(rewards, dtype=float)
    if r.ndim != 1 or r.size == 0:
        raise ValueError("rewards must be a non-empty 1-D array")
    if r.size % group_size != 0:
        raise ValueError(f"{r.size} rewards cannot be split into groups of {group_size}")
    R = r.reshape(-1, group_size)
    mu = R.mean(axis=1, keepdims=True)
    sd = R.std(axis=1, keepdims=True)
    adv = (R - mu) / np.maximum(sd, std_floor)
    zero_frac = float((sd[:, 0] < 1e-12).mean())
    return adv.reshape(-1), zero_frac


def grpo_step_advantages(step_rewards, group_size: int, std_floor: float = GRPO_STD_FLOOR):
    """Step-level (process) variant: normalize each step's rewards within its
    prompt group, so credit and blame land on the exact step that earned them
    (how a PRM is used inside GRPO for token/step-level advantages)."""
    sr = np.asarray(step_rewards, dtype=float)
    if sr.ndim != 2 or sr.size == 0:
        raise ValueError("step_rewards must be a non-empty (N, H) array")
    n, h = sr.shape
    if n % group_size != 0:
        raise ValueError(f"{n} rows cannot be split into groups of {group_size}")
    R = sr.reshape(-1, group_size, h)
    mu = R.mean(axis=1, keepdims=True)
    sd = R.std(axis=1, keepdims=True)
    adv = (R - mu) / np.maximum(sd, std_floor)
    return adv.reshape(-1, h), float((sd < 1e-12).mean())


# ---------------------------------------------------------------------------
# The shared trainer (DRY: every experiment reuses this one engine)
# ---------------------------------------------------------------------------

@dataclass
class TrainerConfig:
    """All knobs of the toy RL loop; defaults follow the card's GRPO recipe."""

    n_iters: int = 60
    group_size: int = 8
    lr: float = 0.25
    advantage: str = "grpo"      # "reinforce" | "grpo" | "grpo_step"
    reward_kind: str = "binary"  # "binary" | "graded" | "process" | "proxy"
    kl_beta: float = 0.0         # weight of the KL-to-reference penalty
    entropy_beta: float = 0.0    # entropy bonus (keeps exploration alive)
    explore_eps: float = 0.0     # uniform mixing in the behavior policy
    prompts: tuple = TRAIN_TARGETS
    seed: int = SEED


@dataclass
class TrainingLog:
    """Per-iteration telemetry: the card's evaluation metrics at toy scale."""

    iters: list
    samples: list
    reward: list
    train_success: list
    heldout_success: list
    zero_var_frac: list
    adv_variance: list
    kl_probe: list
    mean_answer: list

    def first_iter_above(self, threshold: float):
        """First iteration whose greedy train success reaches `threshold`."""
        for i, s in enumerate(self.train_success):
            if s >= threshold:
                return i
        return None


class PolicyGradientTrainer:
    """One shared engine for REINFORCE, GRPO, step-level PRM advantages, the
    KL penalty, and the entropy bonus - only the config differs between runs,
    which keeps every comparison in this module apples-to-apples."""

    def __init__(self, task: ReachTargetTask, cfg: TrainerConfig,
                 proxy: LearnedProxyReward = None,
                 policy: LinearSoftmaxPolicy = None) -> None:
        if isinstance(cfg.lr, bool) or not isinstance(cfg.lr, (int, float)):
            raise TypeError(f"lr must be a number, got {type(cfg.lr).__name__}")
        if cfg.lr <= 0:
            raise ValueError(f"lr must be positive, got {cfg.lr}")
        if cfg.n_iters < 1:
            raise ValueError(f"n_iters must be >= 1, got {cfg.n_iters}")
        if cfg.group_size < 2:
            raise ValueError(f"group_size must be >= 2 (a group of one has no baseline), got {cfg.group_size}")
        if cfg.advantage not in ("reinforce", "grpo", "grpo_step"):
            raise ValueError(f"advantage must be reinforce|grpo|grpo_step, got {cfg.advantage!r}")
        if cfg.reward_kind not in ("binary", "graded", "process", "proxy"):
            raise ValueError(f"reward_kind must be binary|graded|process|proxy, got {cfg.reward_kind!r}")
        if cfg.reward_kind == "proxy" and proxy is None:
            raise ValueError("reward_kind='proxy' requires a fitted LearnedProxyReward")
        for p in cfg.prompts:
            if isinstance(p, bool) or not isinstance(p, int):
                raise TypeError(f"prompts must be ints, got {p!r}")
            if not 0 <= p <= task.cfg.max_sum:
                raise ValueError(f"prompt {p} outside reachable answers 0..{task.cfg.max_sum}")
        self.task, self.cfg, self.proxy = task, cfg, proxy
        self.policy = policy if policy is not None else LinearSoftmaxPolicy(
            N_FEATURES, task.cfg.n_actions)
        self.reference = self.policy.copy()  # frozen init for KL / drift meter
        self.prm = ProcessReward(task)
        self.rng = np.random.default_rng(cfg.seed)
        grid = np.array([(g, s, t) for g in range(task.cfg.max_sum + 1)
                         for s in range(task.cfg.max_sum + 1)
                         for t in range(task.cfg.horizon)], dtype=float)
        self.probe_feats = state_features(grid[:, 0], grid[:, 1], grid[:, 2], task.cfg)

    def _rollout(self, targets, greedy: bool = False):
        return rollout_batch(self.policy, self.task, targets, self.rng, greedy,
                             self.cfg.explore_eps)

    def _rewards(self, targets, finals, partials):
        """Reward dispatch: binary/graded are outcome rewards, 'process' is
        the PRM (with per-step scores), 'proxy' is the learned hackable RM."""
        if self.cfg.reward_kind == "binary":
            return (finals == targets).astype(float), None
        if self.cfg.reward_kind == "graded":
            return 1.0 - np.abs(finals - targets) / self.task.cfg.max_sum, None
        if self.cfg.reward_kind == "process":
            sr = self.prm.step_rewards(targets, partials)
            return sr.mean(axis=1), sr
        return self.proxy.reward(finals), None

    def _advantages(self, r, step_r):
        """REINFORCE: raw return, no baseline. GRPO: group-normalized.
        grpo_step: per-step group normalization (process supervision)."""
        if self.cfg.advantage == "reinforce":
            return np.asarray(r, dtype=float).copy(), 0.0
        if self.cfg.advantage == "grpo":
            return grpo_group_advantages(r, self.cfg.group_size)
        if step_r is None:
            raise ValueError("grpo_step advantages need reward_kind='process'")
        return grpo_step_advantages(step_r, self.cfg.group_size)

    def _pg_gradient(self, feats, probs, actions, A) -> np.ndarray:
        """Policy gradient of mean(A * log pi) w.r.t. W - the REINFORCE/GRPO
        core shared by training, the variance study, and behavior cloning."""
        n = actions.shape[0]
        eye = np.eye(self.task.cfg.n_actions)
        grad = np.zeros_like(self.policy.W)
        for t in range(actions.shape[1]):
            a_t = A if A.ndim == 1 else A[:, t]
            grad += feats[t].T @ (a_t[:, None] * (eye[actions[:, t]] - probs[t]))
        return grad / n

    def _update(self, feats, probs, actions, A) -> None:
        """One ascent step: policy gradient + entropy bonus - KL(reference)
        penalty. Softmax identities used: dKL/dz = p*(log p - log q - KL) and
        dH/dz = -p*(log p + H) - the exact tabular analogues of GRPO's
        per-token KL estimator."""
        grad = self._pg_gradient(feats, probs, actions, A)
        n = actions.shape[0]
        if self.cfg.kl_beta > 0.0 or self.cfg.entropy_beta > 0.0:
            for t in range(actions.shape[1]):
                p = probs[t]
                lp = np.log(p + 1e-12)
                if self.cfg.kl_beta > 0.0:
                    q = self.reference.probs(feats[t])
                    lq = np.log(q + 1e-12)
                    kl = np.sum(p * (lp - lq), axis=1, keepdims=True)
                    grad -= self.cfg.kl_beta * (feats[t].T @ (p * ((lp - lq) - kl))) / n
                if self.cfg.entropy_beta > 0.0:
                    ent = -np.sum(p * lp, axis=1, keepdims=True)
                    grad += self.cfg.entropy_beta * (feats[t].T @ (-(p * (lp + ent)))) / n
        self.policy.W += self.cfg.lr * grad

    def run(self) -> TrainingLog:
        """The training loop; returns the full telemetry log."""
        log = TrainingLog(iters=[], samples=[], reward=[], train_success=[],
                          heldout_success=[], zero_var_frac=[], adv_variance=[],
                          kl_probe=[], mean_answer=[])
        n_seen = 0
        for it in range(self.cfg.n_iters):
            targets = np.repeat(np.asarray(self.cfg.prompts, dtype=int), self.cfg.group_size)
            tgts, partials, feats, probs, actions = self._rollout(targets)
            finals = partials[:, -1]
            r, step_r = self._rewards(tgts, finals, partials)
            A, zero_frac = self._advantages(r, step_r)
            self._update(feats, probs, actions, A)
            n_seen += len(targets)
            log.iters.append(it)
            log.samples.append(n_seen)
            log.reward.append(float(np.mean(r)))
            log.train_success.append(greedy_success(self.policy, self.task, self.cfg.prompts))
            log.heldout_success.append(
                greedy_success(self.policy, self.task, self.task.cfg.heldout_targets))
            log.zero_var_frac.append(zero_frac)
            log.adv_variance.append(float(np.var(A)))
            log.kl_probe.append(self.policy.kl_to(self.reference, self.probe_feats))
            log.mean_answer.append(float(np.mean(finals)))
        return log


def gradient_variance_study(task, batch_sizes=(8, 32, 128), n_batches: int = 100,
                            prompt: int = 8) -> dict:
    """How noisy is the gradient ESTIMATE? Draw many independent batches at
    the same (uniform) policy and total the coordinate-wise variance of the
    resulting gradients. The group baseline removes the reward's common
    component within each group, so the GRPO estimate should vary less."""
    out = {}
    for mode in ("reinforce", "group_mean", "grpo"):
        for b in batch_sizes:
            cfg = TrainerConfig(advantage=("reinforce" if mode == "reinforce"
                                            else "grpo"),
                                reward_kind="graded", group_size=8, seed=SEED)
            tr = PolicyGradientTrainer(task, cfg)  # fresh uniform policy; never updated
            grads = []
            for _ in range(n_batches):
                targets = np.full(b, prompt)
                tgts, partials, feats, probs, actions = tr._rollout(targets)
                r, _ = tr._rewards(tgts, partials[:, -1], partials)
                if mode == "group_mean":
                    # the group baseline WITHOUT the std division: the piece
                    # that actually removes the reward's common-mode variance
                    R = np.asarray(r).reshape(-1, 8)
                    A = (R - R.mean(axis=1, keepdims=True)).reshape(-1)
                else:
                    A, _ = tr._advantages(r, None)
                grads.append(tr._pg_gradient(feats, probs, actions, A).ravel())
            out[(mode, b)] = float(np.var(np.stack(grads), axis=0).sum())
    return out


def detect_failure_signals(log: TrainingLog) -> list:
    """The card's failure signals from telemetry: reward rising while accuracy
    falls = hacking; answer drift without accuracy = length-bias analogue."""
    flags = []
    if len(log.reward) >= 10:
        r_up = float(np.mean(log.reward[-5:]) - np.mean(log.reward[:5]))
        acc_dn = float(np.mean(log.train_success[-5:]) - np.mean(log.train_success[:5]))
        low_acc = float(np.mean(log.train_success[-5:])) < 0.10
        if r_up > 0.05 and (acc_dn < -0.05 or low_acc):
            flags.append("training reward rose while true accuracy fell - reward hacking")
        drift = abs(log.mean_answer[-1] - log.mean_answer[0])
        if drift > 2.0 and acc_dn <= 0.0:
            flags.append("mean answer drifted without accuracy gains - length-bias analogue")
    return flags


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------

def print_algorithm_comparison() -> None:
    """Learning objective 1: GRPO vs PPO vs DPO (and RLVR as the reward
    source) at a glance."""
    rows = [
        ("PPO", "learned reward model + KL to ref", "yes (value net)", "prompts",
         "reward hacking; critic instability"),
        ("DPO", "offline preference pairs", "no", "pair dataset",
         "distribution shift; no exploration"),
        ("GRPO", "any reward (learned OR rule-based)", "no (group baseline)", "prompts",
         "zero-variance groups; length bias"),
        ("RLVR", "deterministic checker", "no", "prompts + checker",
         "only verifiable tasks; loopholes"),
    ]
    print("  algorithm | reward comes from                | critic?           "
          "| data             | main failure mode")
    for a, b, c, d, e in rows:
        print(f"  {a:<9} | {b:<32} | {c:<17} | {d:<16} | {e}")


class ScenarioREINFORCEVsGRPO:
    """Happy path: identical task, identical seeds, identical sample budget -
    the ONLY difference is the baseline: none (REINFORCE) vs group-relative
    (GRPO). Shows faster convergence and lower estimator variance."""

    def __init__(self, task, n_seeds: int = 5, n_iters: int = 300,
                 lr: float = 0.25, group_size: int = 8) -> None:
        self.task, self.n_seeds, self.n_iters = task, n_seeds, n_iters
        self.lr, self.group_size = lr, group_size

    def run(self):
        curves = {"reinforce": [], "grpo": []}
        for algo in curves:
            for seed in range(SEED, SEED + self.n_seeds):
                # a TINY epsilon in the behavior policy keeps groups from
                # dying when the policy sharpens; NO entropy bonus - measured
                # here, entropy over-softens the policy and stalls learning
                cfg = TrainerConfig(n_iters=self.n_iters, group_size=self.group_size,
                                    lr=self.lr, advantage=algo,
                                    reward_kind="binary", seed=seed,
                                    explore_eps=0.02)
                curves[algo].append(PolicyGradientTrainer(self.task, cfg).run())
        for algo in curves:
            finals = [lg.train_success[-1] for lg in curves[algo]]
            hits = [lg.first_iter_above(0.9) for lg in curves[algo]]
            print(f"  {algo:10s}: final success {np.mean(finals):.3f} +- "
                  f"{np.std(finals):.3f}; iterations to 0.90: {hits}")
        grad_var = gradient_variance_study(self.task)
        for b in (8, 32, 128):
            print(f"  gradient-estimate variance, batch {b:3d}: raw return "
                  f"{grad_var[('reinforce', b)]:.3e}; group-mean baseline "
                  f"{grad_var[('group_mean', b)]:.3e} "
                  f"({grad_var[('group_mean', b)] / grad_var[('reinforce', b)]:.2f}x); "
                  f"full GRPO {grad_var[('grpo', b)]:.3e} "
                  f"({grad_var[('grpo', b)] / grad_var[('reinforce', b)]:.2f}x)")
        print("  -> subtracting the group MEAN is what kills estimator variance;")
        print("     dividing by the group std is an adaptive per-group step size")
        print("     that re-inflates it - the reason GRPO needs a std floor.")
        return curves, grad_var


class ScenarioEdgeCases:
    """The card's edge cases, each as a clearly labelled method: tiny groups
    and zero-variance groups, reward hacking built then closed, the KL
    penalty too strong vs absent, and PRM vs ORM step attribution."""

    def __init__(self, task) -> None:
        self.task = task

    def run_group_size(self, sample_budget: int = 16000):
        """Tiny groups (G=2 vs G=16) make the std estimate noisy and leave
        many zero-variance (dead) groups that produce no update at all."""
        logs = {}
        for G in (2, 4, 8, 16):
            iters = sample_budget // (len(self.task.cfg.train_targets) * G)
            cfg = TrainerConfig(n_iters=iters, group_size=G, advantage="grpo",
                                reward_kind="binary", lr=0.25, seed=SEED,
                                explore_eps=0.02)
            logs[G] = PolicyGradientTrainer(self.task, cfg).run()
        # Exact per-prompt success probabilities via full enumeration of all
        # 4^4 increment sequences - the analytic ground truth for the study.
        H, K = self.task.cfg.horizon, self.task.cfg.n_actions
        seqs = np.array(list(itertools.product(range(K), repeat=H)))
        sums = seqs.sum(axis=1)
        p_exact = {g: float((sums == g).mean()) for g in self.task.cfg.train_targets}
        noise = {}
        for G in (2, 4, 8, 16):
            rng = np.random.default_rng(SEED)
            rel_err, zero_sim = [], []
            for g in self.task.cfg.train_targets:
                p = p_exact[g]
                sigma = math.sqrt(p * (1.0 - p))
                phat = rng.binomial(G, p, size=4000) / G
                sd_hat = np.sqrt(phat * (1.0 - phat))  # group std of binary rewards
                rel_err.append(float(np.mean(np.abs(sd_hat / sigma - 1.0))))
                zero_sim.append(float(np.mean((phat == 0.0) | (phat == 1.0))))
            analytic = float(np.mean([p_exact[g] ** G + (1 - p_exact[g]) ** G
                                      for g in self.task.cfg.train_targets]))
            noise[G] = {"std_rel_err": float(np.mean(rel_err)),
                       "zero_var_sim": float(np.mean(zero_sim)),
                       "zero_var_analytic": analytic,
                       "zero_var_train": float(np.mean(logs[G].zero_var_frac))}
            print(f"  G={G:2d} ({logs[G].samples[-1]} samples): final success "
                  f"{logs[G].train_success[-1]:.2f}; iters to 0.90: "
                  f"{logs[G].first_iter_above(0.9)}; dead groups: observed "
                  f"{noise[G]['zero_var_train']:.2f}, analytic-at-start "
                  f"{analytic:.2f}; std estimate error {noise[G]['std_rel_err']:.2f}")
        print("  (dead = zero-variance group: all rewards equal, advantage is 0, no update)")
        return logs, noise

    def run_reward_hacking(self, prompts=(7, 8, 9), hack_iters: int = 25,
                            fix_iters: int = 400):
        """Construct a loophole in a learned reward proxy, watch the policy
        exploit it, then CLOSE the loophole by swapping in the rule-based
        verifier (RLVR) and recover the exact-answer policy."""
        # 1. Fit the learned proxy on logs from the uniform policy; the prompt
        #    is NOT among its features - the constructed misspecification.
        uniform = LinearSoftmaxPolicy(N_FEATURES, self.task.cfg.n_actions)
        rng = np.random.default_rng(SEED)
        targets = np.repeat(np.asarray(prompts), 135)[:405]
        tgts, partials, _, _, _ = rollout_batch(uniform, self.task, targets, rng)
        finals = partials[:, -1]
        labels = (finals == tgts).astype(float)
        flip = rng.random(len(labels)) < 0.05  # noisy annotation
        labels[flip] = 1.0 - labels[flip]
        proxy = LearnedProxyReward(self.task).fit(finals, labels)
        print("  fitted proxy reward by final answer (prompt NOT in its features):")
        for s in range(6, 13):
            tag = "  <- honest answer" if s in prompts else ""
            print(f"    answer {s:2d}: proxy says {float(proxy.predict(np.array([float(s)]))[0]):.2f}{tag}")
        # 2. Phase 1: GRPO against the misspecified proxy - the hack.
        cfg1 = TrainerConfig(n_iters=hack_iters, group_size=8, advantage="grpo",
                             reward_kind="proxy", lr=0.25, seed=SEED, prompts=prompts)
        tr = PolicyGradientTrainer(self.task, cfg1, proxy=proxy)
        phase1 = tr.run()
        print(f"  phase 1 (proxy): proxy reward {phase1.reward[0]:.2f} -> "
              f"{phase1.reward[-1]:.2f}; TRUE pass rate {phase1.train_success[0]:.2f} "
              f"-> {phase1.train_success[-1]:.2f}; mean answer "
              f"{phase1.mean_answer[0]:.1f} -> {phase1.mean_answer[-1]:.1f}")
        for flag in detect_failure_signals(phase1):
            print(f"  RED FLAG: {flag}")
        # 3. Phase 2: close the loophole - replace the proxy with the verifier,
        #    re-warm the collapsed policy (halved logits = higher sampling
        #    temperature) so successes can occur again, and keep some entropy.
        tr.cfg.reward_kind = "binary"
        tr.cfg.explore_eps = 0.02  # tiny epsilon: groups stay alive but the
        tr.cfg.lr = 0.25           # sampled winners still follow the policy
        tr.cfg.n_iters = fix_iters  # run() reads n_iters each call; without
        # this line the recovery would silently run only hack_iters steps
        tr.policy.W *= 0.25  # temperature reset of the collapsed policy
        phase2 = tr.run()
        print(f"  phase 2 (verifier): TRUE pass rate {phase2.train_success[0]:.2f} "
              f"-> {phase2.train_success[-1]:.2f} (best {max(phase2.train_success):.2f}, "
              f"iters to 0.90 {phase2.first_iter_above(0.9)}); mean answer "
              f"{phase2.mean_answer[0]:.1f} -> {phase2.mean_answer[-1]:.1f}")
        return phase1, phase2, hack_iters

    def run_kl_penalty(self, betas=(0.0, 0.1, 5.0), n_iters: int = 200):
        """KL penalty too strong = no learning; absent = unbounded drift away
        from the reference (cold-start) policy."""
        print("  beta | final success | final KL(pi||ref) | verdict")
        for beta in betas:
            cfg = TrainerConfig(n_iters=n_iters, advantage="grpo", reward_kind="binary",
                                kl_beta=beta, lr=0.25, seed=SEED,
                                explore_eps=0.02)
            log = PolicyGradientTrainer(self.task, cfg).run()
            if beta > 0.5 and max(log.train_success) < 0.7:
                verdict = "penalty too strong: no stable learning"
            elif beta == 0.0:
                verdict = "learns, but KL grows without a leash (policy drift)"
            else:
                verdict = "learns with bounded drift"
            print(f"  {beta:4.1f} |  {log.train_success[-1]:.2f} (best "
                  f"{max(log.train_success):.2f})  |   {log.kl_probe[-1]:.3f}   | {verdict}")
        return None

    def run_prm_vs_orm(self, n_seeds: int = 2, n_iters: int = 250):
        """Process (step-level) vs outcome (final-only) rewards on a LONG, hard
        task where random success is rare: ORM groups are mostly zero-variance
        (dead) while the PRM's on-track signal stays dense; plus the
        early-wrong-turn case study the PRM catches immediately."""
        hard = make_hard_task()
        print(f"  hard task: {hard.cfg.horizon} steps, train targets "
              f"{hard.cfg.train_targets}, max reachable {hard.cfg.max_sum}")
        logs = {"orm": [], "prm": []}
        for seed in range(SEED, SEED + n_seeds):
            for key, adv, kind in (("orm", "grpo", "binary"),
                                   ("prm", "grpo_step", "process")):
                cfg = TrainerConfig(n_iters=n_iters, group_size=8, advantage=adv,
                                    reward_kind=kind, lr=0.25, seed=seed,
                                    explore_eps=0.02)
                logs[key].append(PolicyGradientTrainer(hard, cfg).run())
        for key in ("orm", "prm"):
            hits = [lg.first_iter_above(0.9) for lg in logs[key]]
            finals = [lg.train_success[-1] for lg in logs[key]]
            bests = [max(lg.train_success) for lg in logs[key]]
            print(f"  {key}: iterations to 0.90 {hits}; final success "
                  f"{np.mean(finals):.2f}; best {np.mean(bests):.2f}")
        # Case study: steady small increments that quietly fall behind schedule.
        case = {"target": 20, "actions": [1] * hard.cfg.horizon}
        partials = np.cumsum(case["actions"])
        case["partials"] = partials.tolist()
        case["prm"] = ProcessReward(hard).step_rewards(
            np.array([case["target"]]), partials[None, :])[0].tolist()
        case["orm"] = float(case["partials"][-1] == case["target"])
        wrong = case["prm"].index(0.0) + 1
        print(f"  case study: target {case['target']}, increments {case['actions'][:3]} + "
              f"... , partial sums {case['partials'][:3]} + ...")
        print(f"  PRM step scores {case['prm']} -> wrong turn flagged at step {wrong}; "
              f"ORM (={case['orm']:.0f}) signals only at step {len(case['actions'])} "
              f"({len(case['actions']) - wrong} steps later)")
        print("  -> ORM peaks fast then destabilizes; the PRM's dense step")
        print("     signal climbs monotonically to the best final policy.")
        return logs, case


def run_input_validation_checks() -> None:
    """Malformed inputs fail fast with informative errors (guide requirement);
    each case prints the exception it raises."""
    task = ReachTargetTask(TaskConfig())
    cases = [
        ("unreachable target 13", lambda: TaskConfig(train_targets=(13,))),
        ("horizon 0", lambda: TaskConfig(horizon=0)),
        ("string target '9'", lambda: TaskConfig(train_targets=("9",))),
        ("group_size 1 (no baseline)", lambda: PolicyGradientTrainer(
            task, TrainerConfig(group_size=1))),
        ("lr 'fast' (wrong type)", lambda: PolicyGradientTrainer(
            task, TrainerConfig(lr="fast"))),
        ("negative lr", lambda: PolicyGradientTrainer(
            task, TrainerConfig(lr=-0.1))),
        ("empty rewards array", lambda: grpo_group_advantages(np.array([]), 8)),
        ("ragged rewards (10 into groups of 8)", lambda: grpo_group_advantages(np.zeros(10), 8)),
        ("degenerate proxy labels", lambda: LearnedProxyReward(task).fit(
            np.zeros(10), np.zeros(10))),
        ("checker with None answer", lambda: MathAnswerChecker().check(None, 7)),
    ]
    for name, fn in cases:
        try:
            fn()
            print(f"  {name}: NO ERROR RAISED (unexpected!)")
        except (TypeError, ValueError) as exc:
            print(f"  {name}: OK -> {type(exc).__name__}: {exc}")
    adv, zero_frac = grpo_group_advantages(np.zeros(8), 8)
    print(f"  zero-variance group (all rewards equal): advantages={adv.tolist()}"
          f" (dead group -> zero update), zero_frac={zero_frac:.1f}")


# ---------------------------------------------------------------------------
# Exercise solutions (docstring section 10) and cold start
# ---------------------------------------------------------------------------

def behavior_clone(policy: LinearSoftmaxPolicy, task: ReachTargetTask,
                   targets: Sequence[int], n_per_target: int = 4,
                   epochs: int = 60, lr: float = 0.5, seed: int = SEED) -> None:
    """Cold start (the SFT stage of the DeepSeek-R1 pipeline): ascend the
    log-likelihood of curated on-track traces. Each trace is constructed
    forward so every increment keeps the target reachable - curated quality
    data without any rejection loop."""
    rng = np.random.default_rng(seed)
    H, K = task.cfg.horizon, task.cfg.n_actions
    feats, acts = [], []
    for g in targets:
        for _ in range(n_per_target):
            s = 0
            for t in range(H):
                d = g - s
                lo = max(0, d - (K - 1) * (H - t - 1))
                hi = min(K - 1, d)
                a = int(rng.integers(lo, hi + 1))
                feats.append(state_features(np.array([g]), np.array([s]), t, task.cfg))
                acts.append(a)
                s += a
    F = np.concatenate(feats, axis=0)
    eye = np.eye(K)
    ones = np.ones(len(acts))
    for _ in range(epochs):  # supervised ascent on log pi(a|s), all steps good
        p = policy.probs(F)
        policy.W += lr * (F.T @ (ones[:, None] * (eye[np.array(acts)] - p))) / len(acts)


@dataclass
class Exercise1Solution:
    """Solution: implement GRPO updates and compare convergence vs REINFORCE
    on the exact-match task (card exercise: 'Implement GRPO with a simple
    exact-match reward on a small math dataset')."""

    task: ReachTargetTask
    n_seeds: int = 3
    n_iters: int = 250

    def run(self) -> None:
        section("Exercise 1: GRPO vs REINFORCE with an exact-match reward")
        for algo in ("reinforce", "grpo"):
            finals, hits = [], []
            for seed in range(SEED, SEED + self.n_seeds):
                cfg = TrainerConfig(n_iters=self.n_iters, advantage=algo,
                                    reward_kind="binary", lr=0.25, seed=seed,
                                    explore_eps=0.02)
                log = PolicyGradientTrainer(self.task, cfg).run()
                finals.append(log.train_success[-1])
                hits.append(log.first_iter_above(0.9))
            print(f"  {algo:10s}: final success {np.mean(finals):.2f} +- "
                  f"{np.std(finals):.2f}; iterations to 0.90: {hits}")
        print("  Why: with sparse 0/1 rewards REINFORCE only pushes up rare")
        print("  winners, while GRPO's group baseline also pushes DOWN the")
        print("  losers of every mixed group - denser signal per sample.")


@dataclass
class Exercise2Solution:
    """Solution: build a verifiable-reward checker, cold-start the policy on
    curated traces, then run RLVR (GRPO + exact match) and show it reaches the
    exact-answer policy faster than RL from scratch (card exercises + the
    DeepSeek-R1 cold-start -> pure-RL pipeline at toy scale)."""

    task: ReachTargetTask
    n_iters: int = 250

    def run(self) -> None:
        section("Exercise 2: verifiable checker + cold start, then RLVR")
        checker = MathAnswerChecker()
        for pred, gold in [(9, 9), ("9", 9), (" 9 ", "9"), (0.5, 0.5), ("1/2", 0.5)]:
            print(f"  checker.check({pred!r}, {gold!r}) -> {checker.check(pred, gold)}"
                  "   (formats must be normalized before matching)")
        cold = LinearSoftmaxPolicy(N_FEATURES, self.task.cfg.n_actions)
        behavior_clone(cold, self.task, self.task.cfg.train_targets)
        print(f"  after cold start (SFT on 20 curated traces): train success "
              f"{greedy_success(cold, self.task, self.task.cfg.train_targets):.2f}, "
              f"held-out {greedy_success(cold, self.task, self.task.cfg.heldout_targets):.2f}")
        for name, policy in (("scratch", None), ("cold-start", cold)):
            cfg = TrainerConfig(n_iters=self.n_iters, advantage="grpo",
                                reward_kind="binary", lr=0.25, seed=SEED,
                                explore_eps=0.02)
            log = PolicyGradientTrainer(self.task, cfg, policy=policy).run()
            print(f"  {name:10s}: iters to 0.90 {log.first_iter_above(0.9)}; "
                  f"final train {log.train_success[-1]:.2f}; "
                  f"held-out {log.heldout_success[-1]:.2f}")
        print("  -> cold-start SFT then pure RL with a verifier is the R1 recipe;")
        print("     skipping the cold start wastes RL steps re-learning format.")


@dataclass
class Exercise3Solution:
    """Solution: process-vs-outcome reward comparison on the step task, plus
    PRM-guided rejection sampling whose kept traces form a distillation set
    (card exercise: 'Build a tiny process reward model and use it for
    rejection sampling')."""

    task: ReachTargetTask
    n_iters: int = 300

    def run(self) -> None:
        section("Exercise 3: PRM vs ORM + PRM-guided rejection sampling")
        hard = make_hard_task()  # the long task where process rewards matter
        for key, adv, kind in (("orm", "grpo", "binary"), ("prm", "grpo_step", "process")):
            finals, bests, hits = [], [], []
            for seed in (SEED, SEED + 1):
                cfg = TrainerConfig(n_iters=self.n_iters, group_size=8, advantage=adv,
                                    reward_kind=kind, lr=0.25, seed=seed,
                                    explore_eps=0.02)
                log = PolicyGradientTrainer(hard, cfg).run()
                finals.append(log.train_success[-1])
                bests.append(max(log.train_success))
                hits.append(log.first_iter_above(0.9))
            print(f"  {key} (hard 8-step task): iters to 0.90 {hits}; final "
                  f"{np.mean(finals):.2f} (best {np.mean(bests):.2f})")
        mid = PolicyGradientTrainer(self.task, TrainerConfig(
            n_iters=12, advantage="grpo", reward_kind="binary", lr=0.25, seed=SEED))
        mid.run()  # a mid-training policy, as a real sampling pool
        rng = np.random.default_rng(SEED)
        targets = np.repeat(np.asarray(self.task.cfg.train_targets), 200)
        tgts, partials, _, _, _ = rollout_batch(mid.policy, self.task, targets, rng)
        finals = partials[:, -1]
        scores = ProcessReward(self.task).step_rewards(tgts, partials).mean(axis=1)
        keep = scores >= np.quantile(scores, 0.75)
        all_rate = float((finals == tgts).mean())
        kept_rate = float((finals[keep] == tgts[keep]).mean())
        print(f"  mid-training policy: exact-answer rate {all_rate:.2f}; after PRM "
              f"rejection sampling (top 25%, {int(keep.sum())} traces): {kept_rate:.2f}")
        print("  -> the kept traces are the distillation set for a smaller model;")
        print("     audit them: a biased PRM silently deletes unusual styles.")


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------

def eli5_walkthrough() -> None:
    """Toy narration with tiny numbers: the staircase game and its teachers."""
    print("  The game: a robot starts at stair 0 and makes exactly 4 jumps.")
    print("  Each jump is 0, 1, 2, or 3 stairs up. It must land EXACTLY on stair 6.\n")
    good, bad = [1, 2, 2, 1], [3, 3, 3, 3]
    print(f"  Try A: jumps {good} -> {sum(good)} ... lands on 6. Win!")
    print(f"  Try B: jumps {bad} -> {sum(bad)} ... lands on 12, not 6. Lose.\n")
    print("  REINFORCE (no baseline): 'If you win, do more of EVERY jump you made.'")
    print("  Wins are rare, so most days the robot learns nothing at all.\n")
    print("  GRPO (group baseline): 'Take 7 friends, all jump from the same stair.")
    print("  A win only counts a lot if most friends lost; a loss matters if most")
    print("  won.' Now every mixed day teaches: copy winners, avoid losers.\n")
    print("  RLVR: the teacher has the ANSWER KEY (the number 6) and just checks.")
    print("  No guessing teacher, no 'that jump looked elegant' opinions.\n")
    print("  Reward hacking: a lazy teacher only likes BIG numbers, so the robot")
    print("  jumps 3-3-3-3 to stair 12 every time. Teacher: 10/10. Answer key: 0.\n")
    print("  Closing the loophole: fire the lazy teacher, use the answer key.\n")
    print("  PRM vs ORM: the per-jump teacher shouts 'stair 6 is behind you after")
    print("  jump 2 - you can NEVER come back!' The final-answer teacher only")
    print("  mumbles 'wrong' two jumps later and cannot say which jump was bad.")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def make_fig1(curves, grad_var) -> None:
    """Figure 1: REINFORCE vs GRPO learning curves + estimator variance."""
    path = FIG_DIR / "MATH029_fig1_reinforce_vs_grpo.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    curve_styles = {"reinforce": ("REINFORCE (no baseline)", "tab:red"),
                    "grpo": ("GRPO (group baseline)", "tab:blue")}
    for algo, (label, color) in curve_styles.items():
        arr = np.array([lg.train_success for lg in curves[algo]])
        it = np.arange(arr.shape[1])
        ax1.plot(it, arr.mean(axis=0), color=color, lw=2, label=label)
        ax1.fill_between(it, arr.mean(axis=0) - arr.std(axis=0),
                         arr.mean(axis=0) + arr.std(axis=0), color=color, alpha=0.18)
    ax1.set(xlabel="training iteration", ylabel="greedy success (train prompts)",
            title="(a) identical seeds, identical sample budget", ylim=(-0.04, 1.04))
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)
    batches = sorted({b for _, b in grad_var})
    x = np.arange(len(batches))
    w = 0.27
    var_styles = {"reinforce": ("REINFORCE (raw return)", "tab:red"),
                  "group_mean": ("group-mean baseline (no /std)", "tab:green"),
                  "grpo": ("full GRPO (baseline + /std)", "tab:blue")}
    for i, (algo, (label, color)) in enumerate(var_styles.items()):
        vals = [grad_var[(algo, b)] for b in batches]
        ax2.bar(x + (i - 1) * w, vals, w, label=label, color=color)
    ax2.set(xticks=x, xticklabels=[f"batch {b}" for b in batches],
            ylabel="total variance of the gradient estimate",
            title="(b) estimator noise at the initial policy", yscale="log")
    ax2.legend()
    ax2.grid(alpha=0.3, axis="y")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def make_fig2(logs, noise) -> None:
    """Figure 2: group-size effect on learning, std noise, and dead groups."""
    path = FIG_DIR / "MATH029_fig2_group_size_variance.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    for G in sorted(logs):
        lg = logs[G]
        ax1.plot(lg.samples, lg.train_success, lw=2, label=f"G={G}")
    budget = logs[max(logs)].samples[-1]
    ax1.set(xlabel="trajectories sampled", ylabel="greedy success",
            title=f"(a) equal {budget}-sample budget, different group sizes",
            ylim=(-0.04, 1.04))
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)
    Gs = sorted(logs)
    x = np.arange(len(Gs))
    w = 0.27
    ax2.bar(x - w, [noise[G]["std_rel_err"] for G in Gs], w,
            label="std estimate error |sd_hat/sd - 1|", color="tab:purple")
    ax2.bar(x, [noise[G]["zero_var_sim"] for G in Gs], w,
            label="dead groups (simulated at start)", color="tab:gray")
    ax2.bar(x + w, [noise[G]["zero_var_train"] for G in Gs], w,
            label="dead groups (observed in training)", color="tab:olive")
    ax2.scatter(x, [noise[G]["zero_var_analytic"] for G in Gs], marker="x", color="k",
                label="analytic p^G + (1-p)^G", zorder=3)
    ax2.set(xticks=x, xticklabels=[f"G={G}" for G in Gs],
            ylabel="fraction / relative error",
            title="(b) tiny groups: noisy std, many dead groups")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, axis="y")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def make_fig3(phase1, phase2, switch_it: int) -> None:
    """Figure 3: the reward-hacking episode and the RLVR fix."""
    path = FIG_DIR / "MATH029_fig3_reward_hacking.png"
    n1 = len(phase1.reward)
    it = np.concatenate([np.arange(n1), n1 + np.arange(len(phase2.reward))])
    reward = np.concatenate([phase1.reward, phase2.reward])
    truth = np.concatenate([phase1.train_success, phase2.train_success])
    answer = np.concatenate([phase1.mean_answer, phase2.mean_answer])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    ax1.plot(it, reward, lw=2, label="training reward (what is optimized)")
    ax1.plot(it, truth, lw=2, label="TRUE pass rate (exact-match verifier)")
    ax1.axvline(switch_it, color="k", ls="--")
    ax1.text(switch_it + 1, 0.5, "loophole closed:\nproxy -> verifier (RLVR)", fontsize=8)
    ax1.annotate("policy games the proxy", xy=(max(n1 - 4, 1), reward[max(n1 - 4, 1)]),
                 xytext=(2, 0.8), arrowprops=dict(arrowstyle="->"))
    ax1.set(xlabel="training iteration", ylabel="reward / true success",
            title="(a) reward rises while true accuracy collapses", ylim=(-0.04, 1.04))
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)
    ax2.plot(it, answer, lw=2, color="tab:purple")
    ax2.axhspan(7, 9, color="green", alpha=0.12, label="honest answers (prompts 7-9)")
    ax2.axhline(12, color="red", ls=":", label="exploit: maximum answer 12")
    ax2.axvline(switch_it, color="k", ls="--")
    ax2.set(xlabel="training iteration", ylabel="mean final answer",
            title="(b) answer drift: the hack, then recovery")
    ax2.legend(loc="center right")
    ax2.grid(alpha=0.3)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


def make_fig4(logs, case) -> None:
    """Figure 4: PRM vs ORM convergence + the early-wrong-turn case study."""
    path = FIG_DIR / "MATH029_fig4_prm_vs_orm.png"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)
    styles = {"orm": ("outcome reward (final only)", "tab:red"),
              "prm": ("process reward (every step)", "tab:blue")}
    for key, (label, color) in styles.items():
        arr = np.array([lg.train_success for lg in logs[key]])
        it = np.arange(arr.shape[1])
        ax1.plot(it, arr.mean(axis=0), color=color, lw=2, label=label)
        ax1.fill_between(it, arr.mean(axis=0) - arr.std(axis=0),
                         arr.mean(axis=0) + arr.std(axis=0), color=color, alpha=0.18)
    ax1.set(xlabel="training iteration", ylabel="greedy success",
            title="(a) dense step rewards speed up credit assignment", ylim=(-0.04, 1.04))
    ax1.legend(loc="lower right")
    ax1.grid(alpha=0.3)
    H = len(case["actions"])
    steps = np.arange(1, H + 1)
    ax2.bar(steps, case["prm"], 0.6, color="tab:blue", label="PRM score after each step")
    ax2.plot([H], [case["orm"]], marker="v", ms=12, color="tab:red",
             label="ORM signal (only at the end)")
    wrong = case["prm"].index(0.0) + 1
    ax2.annotate(f"wrong turn at step {wrong}: deficit "
                 f"{case['target'] - case['partials'][wrong - 1]} exceeds what the "
                 f"remaining steps can deliver", xy=(wrong, 0.05),
                 xytext=(wrong - 0.5, 0.6), fontsize=8,
                 arrowprops=dict(arrowstyle="->"))
    ax2.text(H - 0.05, case["orm"] + 0.08,
             f"ORM notices only here\n({H - wrong} steps late)", fontsize=8, ha="right")
    ax2.set(xticks=steps, xlabel="reasoning step", ylabel="reward",
            title=f"(b) example input: increments {case['actions']}, "
                  f"target {case['target']}", ylim=(-0.1, 1.3))
    ax2.legend(loc="lower left")
    ax2.grid(alpha=0.3, axis="y")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved {path}")


# ---------------------------------------------------------------------------
# Optional torch cross-check (guarded; torch is not installed here)
# ---------------------------------------------------------------------------

def torch_gradient_crosscheck() -> None:
    """If torch exists, verify the hand-derived numpy policy gradient against
    autograd on one batch; otherwise state clearly that it is skipped."""
    if not TORCH_AVAILABLE:
        print("SKIPPED (torch unavailable): gradient cross-check vs autograd.")
        return
    rng = np.random.default_rng(SEED)
    n = 16
    feats = rng.normal(size=(n, N_FEATURES))
    W = rng.normal(size=(N_FEATURES, 4))
    acts = rng.integers(0, 4, size=n)
    A = rng.normal(size=n)
    p = 1.0 / (1.0 + np.exp(-(feats @ W)))
    eye = np.eye(4)
    grad_np = feats.T @ (A[:, None] * (eye[acts] - p)) / n
    Wt = torch.tensor(W, requires_grad=True)
    z = torch.tensor(feats) @ Wt
    logp = torch.log_softmax(z, dim=1)
    loss = -(logp[torch.arange(n), torch.tensor(acts)] * torch.tensor(A)).mean()
    loss.backward()
    diff = float(np.abs(grad_np - Wt.detach().numpy()).max())
    print(f"  torch cross-check: max |numpy - autograd| = {diff:.2e} (expect < 1e-8)")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    section("MATH-029: RL post-training frontier - GRPO, RLVR, process reward models")
    task = ReachTargetTask(TaskConfig())
    print("  Toy task: pick 4 increments (0..3) whose sum must EQUAL the prompt")
    print("  (an int in 4..12) - a multi-step task with a verifiable answer.")
    print("  Policy: linear softmax over state features; reward: rule-based checker.")
    print_algorithm_comparison()
    section("Input validation: malformed inputs fail fast with clear errors")
    run_input_validation_checks()
    section("ELI5 walkthrough: the staircase game")
    eli5_walkthrough()
    section("Scenario 1 (happy path): REINFORCE vs GRPO on identical seeds")
    curves, grad_var = ScenarioREINFORCEVsGRPO(task).run()
    make_fig1(curves, grad_var)
    section("Scenario 2 (edge case): tiny groups - noisy std, zero-variance groups")
    edge = ScenarioEdgeCases(task)
    logs_g, noise = edge.run_group_size()
    make_fig2(logs_g, noise)
    section("Scenario 3 (edge case): reward hacking - build it, exploit it, close it")
    p1, p2, switch = edge.run_reward_hacking()
    make_fig3(p1, p2, switch)
    section("Scenario 4 (edge case): KL penalty too strong vs absent")
    edge.run_kl_penalty()
    section("Scenario 5: process (PRM) vs outcome (ORM) rewards")
    logs_po, case = edge.run_prm_vs_orm()
    make_fig4(logs_po, case)
    Exercise1Solution(task).run()
    Exercise2Solution(task).run()
    Exercise3Solution(task).run()
    section("Optional dependency: torch gradient cross-check")
    torch_gradient_crosscheck()
    section(f"Finished - all figures written under {FIG_DIR}")
    for name in sorted(p.name for p in FIG_DIR.glob("MATH029_*.png")):
        print(f"  {name}")
    print("\nModule MATH-029 completed successfully.")


if __name__ == "__main__":
    main()
