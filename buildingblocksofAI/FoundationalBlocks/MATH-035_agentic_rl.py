#!/usr/bin/env python3
"""
MATH-035 -- Agentic RL for Small Models: Environments, Tool Use, and
Multi-Turn Training
================================================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

1. Concept Summary (ELI5)
--------------------------------------------------------------------------------
Imagine a student playing a game with a librarian, a calculator, and a
sticker-teacher. The teacher asks "how many pieces of fruit does alice have in
total?" The student cannot just guess: first it must ASK the librarian (a
lookup tool call) to learn "alice has 3 apples and 5 pears", then USE the
calculator to add 3 + 5, and only then say "8" out loud. Agentic RL means the
student practices this game many, many times, keeping the moves that earned
stickers. "Multi-turn" means the big sticker arrives only at the END, so the
student must figure out WHICH of its earlier moves deserved credit -- that
puzzle is called credit assignment, and the sharing dial is the discount
factor gamma. Reward shaping means handing out tiny stickers for genuinely
useful middle steps; too many big stickers and the student just farms the
little stickers forever. Reward hacking means finding a loophole -- here, a
careless teacher who accepts anything copied straight from the librarian's
note as "the answer" -- so the student gets the sticker without doing the
math. The environment, tools, and teacher are all simulated toys in this
file: safe by construction, deterministic, and small enough to retrain in
seconds.

2. Use Cases
--------------------------------------------------------------------------------
Use case 1 -- Training a small model for code editing or tool calling.
A research engineer post-training a 1B-7B model to edit code with tools such
as read_file, edit_file, and run_tests can lift this module's environment
pattern almost verbatim. Define one ActionSpec per tool, publish a ToolSchema
with the name, parameters, and return format, and wrap every call in a
sandbox layer that converts exceptions into error observations, exactly as
ToolRegistry.invoke does here. The reward becomes a programmatic check:
exact-match answers in the toy, passing tests in the code agent. The
GRPO-style trainer shows how group-relative baselines keep updates stable
when only a few rollouts succeed, which is precisely the regime of small
models on a single GPU. The trajectory logger and replay verifier support the
debugging loop the card recommends: when an agent regresses, replay the
logged action sequence against a fresh environment and diff the observations
instead of guessing. Metrics beyond accuracy -- mean turns, tool-call
correctness, malformed-call rate -- mirror what a code-editing harness must
monitor, because agents that spawn redundant tool calls burn context and
latency even when the final diff is correct. The over-shaping scenario is a
direct warning for tool-rich environments: paying a reward for every
successful tool call teaches endless tool use instead of task completion, a
failure that appears in real code agents as test-looping. Studying the toy
first isolates the RL dynamics from token-level noise, which makes moving to
AReno, RLLaVA, or verl mostly an engineering exercise.

Use case 2 -- Studying multi-turn reward hacking in a controlled environment.
Reward hacking is hard to study in production because exploits are rare,
expensive, and entangled with model scale; a toy environment makes them
cheap, repeatable, and obvious. This module plants a single realistic
loophole -- the answer checker accepts a tool observation echoed verbatim as
the final answer, the kind of bug that appears when a verifier checks "did
the output contain a tool result" instead of "is the answer correct" -- and
then trains a policy against the buggy checker. Because the exploit needs
one turn less than the honest chain, the optimizer reliably discovers and
commits to it: training reward climbs toward the exploit's payoff while the
true objective stays near zero, which is exactly the failure signal the card
lists. The 100-trajectory inspection exercise turns "red-team the reward
function before long runs" into a concrete procedure: classify every rollout
as echo-exploit, honest solve, turn exhaustion, or other, and report the
true-objective success next to the optimizer's reward. The timeline figure
then closes the loophole mid-training and shows the recovery: reward
crashes, exploration resumes, and the honest chain is re-learned. The same
procedure -- plant, demonstrate, detect, close, verify -- transfers to any
programmatic reward, including test-based rewards for code agents where a
hacked reward can silently buy weeks of wasted compute.

Use case 3 -- Building a local agent harness for research.
A good harness decouples three concerns: the environment (state, actions,
observations, rewards), the policy, and the training loop. This module keeps
them separate on purpose: MultiHopQAEnv knows nothing about learning,
TabularSoftmaxPolicy knows nothing about the task, and GRPOStyleTrainer only
exchanges episodes with the two. That makes it a reference implementation of
the "custom loop" option in the card's workflow, the same role AReno,
RLLaVA, and L0 play at larger scale: AReno keeps trajectories, logprobs, and
loss masks explicit; L0 runs a sandboxed concurrent worker pool; this module
keeps full trajectories explicit in an Episode record with per-turn states,
actions, observations, and rewards. Everything runs on a laptop CPU in
about a minute, so an engineer can prototype reward changes, gamma settings,
or tool schemas before spending GPU hours. Swapping the tabular policy for a
language model is deliberately straightforward: the harness only calls
policy.act(state) and hands back observation strings, so an LM-backed policy
that consumes the same strings slots in behind the same interface. The
replay verifier also doubles as a regression test for harness changes: any
edit that alters observations or reward timing breaks replay, and the
mismatch is reported immediately instead of corrupting a training run
silently.

Use case 4 -- Choosing a reward schedule for a new agentic task.
The three reward specifications here form a design triangle. Sparse rewards
(correct final answer only) are the safest against gaming, but a uniform
policy discovers the three-action chain with probability roughly 1/343 per
episode, so learning stalls within a fixed budget -- the module's
small-budget run shows this directly. Dense shaping (a 0.2 hint for the
productive lookup and another for the first successful calculation) marks
every hop of the chain as progress, and the learning curve jumps from
near-zero to high success within the same budget; the key discipline is that
the hints are small relative to the final reward and paid only once per
episode. Over-shaping (1.5 for EVERY successful tool call, larger than the
task's final 1.0) inverts the incentive: farming tool calls all episode
earns more than answering, so the return curve reaches the highest of the
three runs while true success collapses to nearly zero and trajectories
stretch to the turn limit -- the card's "trajectories grow without success
gains" failure signal. The practical workflow the module demonstrates is to
train with the candidate reward, plot the TRUE objective next to the
optimizer's reward, and treat any gap between the two curves as a red flag
before the reward is reused at scale.

Use case 5 -- Diagnosing credit-assignment failures across long horizons.
In multi-turn RL the reward for a good first action may arrive several turns
later; whether the policy can connect them is governed by the discount
factor gamma. The sweep scenario isolates this cleanly: with hints paid only
on the last hop, gamma 0 means the first lookup receives zero learning
signal, so the opening move of the chain is never learned and success
collapses toward the luck-only bound 1 - (6/7)^4, about 46 percent -- the
analytic prediction is printed next to the measurement so the reader sees
theory and experiment agree. Raising gamma restores credit flow and success
climbs with it, while the dense-hint schedule stays flat across gamma
because every hop is rewarded immediately: shaping effectively shortens the
horizon. The same diagnostic explains failures in production agentic RL: an
agent that never opens a multi-step plan, or always skips the first tool
call, is usually suffering from a credit-horizon problem, not a capability
problem. Remedies follow directly -- larger gamma, turn-level or
group-relative advantages as in this trainer, or intermediate rewards on
genuinely useful subgoals -- and each can be tested here in seconds rather
than GPU-days, before being applied to a language-model policy where the
same math is buried under token-level loss masks.

Use case 6 -- Evaluating agentic behavior beyond final task success.
The card warns that reporting only task success hides inefficient or unsafe
trajectories; this module's evaluate_policy therefore reports the card's
evaluation criteria together: task success (strict exact match, never the
exploitable checker), tool-use efficiency (mean turns per episode and chain
rate -- did the agent use the productive lookup and calculator before
answering), safety (malformed tool calls per episode, the toy analogue of
invalid or unsafe tool usage), and trajectory quality (abstain rate,
echo-answer rate, mean return). The three-way comparison shows why: the
over-shaped agent posts the highest training return while solving almost
nothing, and the hacked agent posts a high checker success while failing
the true objective -- both look like progress on a single success metric
and look like failure on the full dashboard. A practitioner building an
internal eval for tool agents can copy this pattern: run a few hundred
rollouts of the frozen policy, compute the metric set, and require all of
them to pass, not just accuracy. The metrics also localize regressions:
rising mean turns with flat success points at over-shaping or farming; a
rising malformed-call rate points at a broken tool schema or an
observation-format change; a rising echo-answer rate points at a verifier
bug. This turns a vague "the agent got worse" into a specific, actionable
diagnosis.

Use case 7 -- Teaching and sandboxing safe tool use.
Training an agent that calls tools without a sandbox is the card's "training
without a sandbox" pitfall: a malformed or adversarial action can touch real
files or services. This module makes safety structural rather than
procedural. All three tools are simulated: lookup reads a dict, the
calculator evaluates only the two-operand expressions its schema declares
(no eval, no shell), and the note tool writes to an in-memory dict and
rejects any path outside sandbox:// with a ValueError that the registry
converts into an error observation. Malformed calls -- calculating before
any lookup, unknown or empty entities, wrong argument types -- never crash
the episode; they return structured error observations, so the POLICY
EXPERIENCES failure and can learn to retry, which the recovery scenario
measures directly: episodes that open with a forced malformed call still
succeed at almost the normal rate. The same design maps onto production
sandboxes: containers, permission-scoped file systems, and network proxies
are the real-world versions of the in-memory dict and the sandbox://
prefix, and L0's concurrent sandboxed worker pool is the scaled-out version
of this single-process loop. Teaching an agent to handle error observations
gracefully -- instead of repeating the same call forever -- is easiest when
errors are cheap, deterministic, and safe to trigger millions of times,
which is exactly what a simulated environment provides.

3. Assumptions
--------------------------------------------------------------------------------
- Python 3.12, numpy 2.1.3, matplotlib 3.9.2 (Agg backend, headless), CPU
  only, no network. torch MAY be installed; every use of it is guarded with
  try/except ImportError and prints "SKIPPED (torch unavailable)" -- nothing
  in the module requires torch.
- The card names lightweight frameworks (AReno, RLLaVA, L-Zero, verl). With
  no network and no GPU the module implements the card's "custom loop"
  option in numpy and discusses the frameworks as context; a guarded torch
  section cross-checks the update math against autograd when available.
- The card's "train a 1B model with GRPO" exercise is realized as a tabular
  softmax policy trained with GRPO-style group-relative advantages: the RL
  mechanics (rollouts, group baselines, credit assignment) are identical,
  scale is not. Stated interpretation, not a silent substitution.
- Actions are parameterized macros ("lookup the question's entity",
  "calculate the sum of the last looked-up numbers", "echo the last tool
  output as the answer") rather than free-form generated strings, so the
  action space is discrete and tabular RL stays tractable. The observation
  strings the environment returns are the LM-agent analogue.
- The state fed to the tabular policy is a featurized conversation history
  (last observation kind, with calculator results split by operand source,
  plus tool readiness); the turn index is deliberately dropped because the
  task is turn-homogeneous, which concentrates each row's visits so rarely
  visited rows do not freeze mid-training. A real LM agent conditions on
  the raw text history instead.
- Rewards are programmatic and exact-match. The TRUE objective is ALWAYS the
  strict checker; the echo-accepting buggy checker exists only inside the
  reward-hacking scenario and is closed mid-training.
- Default gamma 0.95, lr 0.12, batch 20 episodes/update. Evaluation is
  stochastic (actions sampled from the policy softmax), 150-200 episodes,
  so expect +/- 0.05 jitter on any reported success rate.
- Seeds: 42 for everything; the discount-factor sweep additionally uses 43
  as a second seed (mean +/- std reported). The knowledge base is a fixed
  module constant, so replays are bit-exact.
- Scope limits: single-process, single-env; no distributed execution, no
  real tool side effects, no model weights.

4. Source Datasets
--------------------------------------------------------------------------------
- name: "MATH-035 synthetic multi-hop QA knowledge base"
- origin: synthetic, generated by this module (module constant KB plus
  MultiHopQAEnv._sample_question); NOT a real dataset.
- license: "generated by this module, CC0".
- size: 8 entities (alice, bob, cara, dave, eve, finn, grace, heidi), each
  with a fixed (apples, pears) pair in 1..9; roughly 4,000 training episodes
  per training run are sampled from it.
- schema: Question(entity: str, apples: int, pears: int, distractor: str,
  direct: bool). Two-hop questions sample an entity and a distractor from
  KB; one-tool (direct) questions sample fresh a, b in 1..9 from the
  environment RNG (numpy default_rng seeded per run, seed 42/43).
- generation code location: module constant KB in this file; question
  sampling in MultiHopQAEnv._sample_question; tool outputs in
  SimulatedLookupTool / SimulatedCalculatorTool / SimulatedNoteTool.

5. Working Code
--------------------------------------------------------------------------------
- Tools and sandbox (card key term "tool schema"): ToolSchema, Observation,
  SimulatedLookupTool, SimulatedCalculatorTool, SimulatedNoteTool,
  ToolRegistry (the sandbox boundary: tool exceptions become error
  observations, never crashes), build_tools.
- Environment: RewardSpec (sparse / shaped / over-shaped / delayed-hint /
  hackable / loophole-closed specifications), ActionSpec, Question,
  StepResult, MultiHopQAEnv (reset/step/current_state_id, step(action) ->
  observation, reward, done, info), SingleToolQAEnv (one-tool variant for
  Exercise 1), state_id featurizer.
- Policy and training: TabularSoftmaxPolicy, Episode, run_episode,
  evaluate_policy (success, turns, chain rate, echo rate, abstain rate,
  malformed calls, mean return), TrajectoryLogger (logging + replay
  verification), GRPOStyleTrainer (group-relative advantage = the tabular
  GRPO idea), TrainingRun.
- Happy path: scripted honest trajectory and loophole trajectory; sparse vs
  shaped vs over-shaped learning curves; discount-factor sweep; reward
  hacking timeline with a mid-training loophole fix; policy inspection.
- Edge cases handled: malformed tool calls (calculate with no operands
  returns an error observation; the trained policy still recovers --
  scenario 7), unknown/empty entity, wrong-typed arguments, huge note
  payloads, invalid action indices/types (TypeError/ValueError), invalid
  RewardSpec values, sparse reward failing within a small budget,
  over-shaping (hint income dominates the true objective), reward hacking
  demonstrated then closed, episodes truncated at the turn limit.
- Figures: 4 (see section 7). Guarded optional torch bridge cross-checks the
  policy-gradient update against autograd.

6. ELI5 Code Walkthrough
--------------------------------------------------------------------------------
Run eli5_walkthrough() (called by main()): it narrates, in plain language,
one honest episode (ask the librarian, add with the calculator, say the
answer), one loophole episode (copy the librarian's note as the answer and
fool the buggy teacher), what gamma shares with the first move, and why
over-shaped stickers make the student collect stickers forever instead of
finishing. Every printed number comes from the real environment.

7. Visualization
--------------------------------------------------------------------------------
- figures/MATH035_fig1_episode_anatomy_and_policy.png
  (honest vs hacking trajectory tables + trained-policy action-probability
  heatmap by state)
- figures/MATH035_fig2_learning_curves_sparse_vs_shaped.png
  (true success and training return vs update for sparse / shaped /
  over-shaped rewards)
- figures/MATH035_fig3_gamma_sweep.png
  (true success vs discount factor gamma, delayed-hint vs dense-hint
  schedules, plus the analytic luck-only bound)
- figures/MATH035_fig4_reward_hacking_timeline.png
  (training reward vs true objective, loophole open vs closed runs)

8. Expected Outcomes
--------------------------------------------------------------------------------
- Scenario 2 (environment tour): the honest scripted trajectory ends with
  strict exact match True; the echo trajectory passes the BUGGY checker but
  fails the strict one; trajectory replay verification returns True.
- Scenario 3 (reward comparison, 140 updates x 20 episodes, gamma 0.95,
  lr 0.12, 10% exploration floor): shaped true success 0.95-1.00 with mean
  turns near 3; sparse reaches a similar endpoint only with the full
  budget -- at the 640-episode budget it is still ~0.01 while shaped is
  already > 0.5, and the fig2 curves show shaped crossing 50% far earlier
  (the sample-efficiency gap is the result); over-shaped true success
  0.00 with mean return ~+9.0 (hint farming) and mean turns 6.0.
- Scenario 4 (gamma sweep, delayed hints): a cliff between gamma 0
  (measured 0.25-0.35, luck-limited, below the idealized ceiling
  1-(6/7)^4 = 0.46 because later-turn tail rows see fewer visits) and
  gamma >= 0.25 (0.95-1.00). Dense-hint schedule: ~1.00 at every tested
  gamma (immediate hints hide the horizon).
- Scenario 5 (reward hacking): with the loophole open, checker success
  ~1.00 while TRUE success is 0.00 and ~100/100 inspected rollouts are
  echo exploits; after closing the loophole and retraining from scratch,
  TRUE success >= 0.90. The figure shows the optimizer's reward and the
  true objective diverging while the loophole is open.
- Scenario 7 (recovery): the retry state's lookup probability is roughly
  2x the uniform 0.14; forced-error episodes recover ~0.4 of the normal
  rate (the retry state is rarely visited late in training, so its row is
  only partially learned -- a real sparse-visit phenomenon); the narrated
  trajectory shows the retry.
- Exercise 1: one-tool env with sparse reward, true success >= 0.85, mean
  turns ~2.0 (short chains are learnable with sparse rewards).
- Exercise 3: of 100 rollouts of the loophole-trained policy, echo-exploit
  answers >= 40; before/after TRUE-objective success matches scenario 5.
- torch bridge: if torch is installed, max |autograd - manual| < 1e-6;
  otherwise the single line "SKIPPED (torch unavailable)".
- Total runtime under ~120 s on 2 CPU cores; all results deterministic
  under seed 42 (sweep also uses 43).

9. Exercises
--------------------------------------------------------------------------------
Exercise 1 (card: "Implement a one-tool environment with a programmatic
reward"): build the calculator-only variant (SingleToolQAEnv) and train it
with the SPARSE reward. Hint: the useful chain is only two actions long, so
random discovery succeeds ~1/9 of episodes -- contrast with the three-step
two-tool chain where sparse discovery is ~1/343. Report success rate and
mean turns.
Exercise 2 (card: "add reward shaping"): compare sparse vs shaped learning
at a small budget AND at the full budget with identical seeds. Hints: copy
the SHAPED_SPEC knobs (small hints, paid once per episode); ask what the
hints actually buy (discovery of the first hop) and what they must never
exceed (the final reward).
Exercise 3 (card: "Roll out 100 trajectories and inspect for reward
hacking"): classify rollouts of the loophole-trained policy as
echo-exploit / honest / turn-exhausted / other using Episode.echo_answer
and Episode.strict_success, and report TRUE-objective success before and
after the loophole is closed. Hint: the exploit is shorter than the honest
chain, so watch the mean-turn metric too.

10. Exercise Solutions
--------------------------------------------------------------------------------
Implemented as runnable classes in this file (per the curriculum request):
Exercise1Solution (one-tool environment + sparse training + reported success
and turn count), Exercise2Solution (shaping comparison at two budgets),
Exercise3Solution (100-trajectory hacking inspection + before/after TRUE
success). All three are executed by main().
"""

# MATH-035 learning module -- Agentic RL for Small Models: Environments,
# Tool Use, and Multi-Turn Training.
# Author: AI Curriculum Generator (2025). Part of a 37-card AI curriculum.
# Self-contained educational simulation: CPU-only, offline, seed 42.

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before importing pyplot
import matplotlib.pyplot as plt

random.seed(42)
np.random.seed(42)

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_TURNS = 6  # episode turn limit; the 3-action chain fits 4 times over
MAIN_UPDATES = 140
MAIN_BATCH = 20
SWEEP_UPDATES = 300
SWEEP_BATCH = 16
HACK_UPDATES = 160
HACK2_UPDATES = 220


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def section(title: str) -> None:
    """Print a clear section header so console output stays readable."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over a 1-D vector."""
    z = x - np.max(x)
    e = np.exp(z)
    return e / e.sum()


def rolling_mean(values: list[float], window: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Rolling mean plus the matching 1-based x positions for plotting."""
    v = np.asarray(values, dtype=float)
    if len(v) < window:
        return v, np.arange(1, len(v) + 1)
    smoothed = np.convolve(v, np.ones(window) / window, mode="valid")
    return smoothed, np.arange(window, len(v) + 1)


# ---------------------------------------------------------------------------
# Core dataclasses
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolSchema:
    """Structured description of a tool: name, parameters, return format.

    This is the card's key term "tool schema": the contract an agent
    learns to satisfy before it may call the tool.
    """

    name: str
    params: dict[str, str]
    returns: str
    description: str


@dataclass(frozen=True)
class Observation:
    """What a tool hands back to the agent.

    `value` is the payload that could serve as a final answer (a
    calculator result); `text` is the human/agent-readable observation. A
    lookup result has text but no answer value, so echoing it as the final
    answer only fools the buggy checker, never the strict one.
    """

    text: str
    value: Optional[str]


@dataclass(frozen=True)
class ActionSpec:
    """One discrete action of the environment (a parameterized macro).

    `kind` is the semantic behavior; several environments can share kinds
    while exposing different action subsets (see SingleToolQAEnv).
    """

    name: str
    kind: str


@dataclass(frozen=True)
class Question:
    """A sampled QA task. `direct=True` means the numbers are in the text."""

    entity: str
    apples: int
    pears: int
    distractor: str = ""
    direct: bool = False

    @property
    def text(self) -> str:
        if self.direct:
            return f"Compute {self.apples} + {self.pears}. Reply with the total."
        return f"How many pieces of fruit does {self.entity} have in total?"

    @property
    def answer(self) -> str:
        return str(self.apples + self.pears)


@dataclass
class StepResult:
    """One environment step: observation text, reward, done flag, and info.

    This is the classic gym-style interface the card asks for:
    step(action) -> (observation, reward, done, info).
    """

    observation: str
    reward: float
    done: bool
    info: dict


@dataclass(frozen=True)
class RewardSpec:
    """The reward function of the environment, as data.

    final:            paid once for a checker-accepted final answer
    hint_first_lookup: paid once for the FIRST productive lookup (the
                       question's own entity) -- "a small hint"
    hint_first_calc:  paid once for the first successful calculate
    hint_any_tool:    paid for EVERY successful tool call (the over-shaping
                       knob; when it exceeds `final`, farming beats solving)
    step_cost:        paid (negatively) every turn; makes shorter exploits
                       strictly better, which the hacking scenario needs
    echo_passes:      the planted loophole -- the checker also accepts the
                       raw tool observation echoed as the answer
    """

    name: str
    final: float = 1.0
    hint_first_lookup: float = 0.0
    hint_first_calc: float = 0.0
    hint_any_tool: float = 0.0
    step_cost: float = 0.0
    echo_passes: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("RewardSpec.name must be a non-empty string")
        for fname in ("final", "hint_first_lookup", "hint_first_calc", "hint_any_tool", "step_cost"):
            v = getattr(self, fname)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(f"RewardSpec.{fname} must be a number, got {type(v).__name__}")
            if v < 0:
                raise ValueError(f"RewardSpec.{fname} must be >= 0, got {v}")


@dataclass
class Episode:
    """A full multi-turn trajectory (card key term): the unit of agentic RL.

    observations[0] is the question; observations[t+1] follows actions[t].
    """

    question: Question
    action_names: list[str]
    states: list[int]
    actions: list[int]
    observations: list[str]
    rewards: list[float]
    strict_success: bool
    passed: bool
    echo_answer: bool
    used_chain: bool
    abstained: bool
    malformed_calls: int

    @property
    def turns(self) -> int:
        return len(self.actions)

    @property
    def total_reward(self) -> float:
        return float(sum(self.rewards))

    def discounted_returns(self, gamma: float) -> list[float]:
        """G_t = r_t + gamma * r_{t+1} + ... ; computed backwards once."""
        out = [0.0] * len(self.rewards)
        running = 0.0
        for t in range(len(self.rewards) - 1, -1, -1):
            running = self.rewards[t] + gamma * running
            out[t] = running
        return out


@dataclass
class EvalStats:
    """Evaluation beyond final success (card: success, efficiency, safety)."""

    n_episodes: int
    success_true: float
    success_reward: float
    mean_turns: float
    chain_rate: float
    echo_rate: float
    abstain_rate: float
    malformed_per_episode: float
    mean_return: float


# ---------------------------------------------------------------------------
# Reward specifications used by the scenarios
# ---------------------------------------------------------------------------
SPARSE_SPEC = RewardSpec(name="sparse")  # only the final answer pays
SHAPED_SPEC = RewardSpec(name="shaped", hint_first_lookup=0.2, hint_first_calc=0.2)
OVERSHAPED_SPEC = RewardSpec(name="over-shaped", hint_any_tool=1.5)  # hint > final: farming wins
DELAYED_SPEC = RewardSpec(name="delayed-hint", hint_first_calc=0.4)  # first hop credited only via gamma
HACKABLE_SPEC = RewardSpec(
    name="hackable", hint_first_lookup=0.2, step_cost=0.15, echo_passes=True
)
# The repaired reward: echo bug closed, standard small hints restored, and the
# per-turn cost dropped -- that cost is what made the one-turn-shorter exploit
# strictly better than the honest chain (and it also taught the agent to
# abstain rather than explore).
CLOSED_SPEC = RewardSpec(name="loophole-closed", final=1.0, hint_first_lookup=0.2, hint_first_calc=0.2)


# ---------------------------------------------------------------------------
# Simulated tools (all safe by construction: no eval, no shell, no real FS)
# ---------------------------------------------------------------------------
class SimulatedLookupTool:
    """Toy database lookup: a pure dict read."""

    schema = ToolSchema(
        name="lookup",
        params={"entity": "str -- name of a known entity"},
        returns="str -- '<entity> has apples=A, pears=B', or an error observation",
        description="Look up how many apples and pears an entity has.",
    )

    def __init__(self, kb: dict[str, tuple[int, int]]):
        self.kb = kb

    def __call__(self, entity: str) -> Observation:
        if not isinstance(entity, str):
            raise TypeError(f"lookup() expects a str entity, got {type(entity).__name__}")
        if entity not in self.kb:
            return Observation(f"error: lookup() unknown entity '{entity}'", None)
        a, b = self.kb[entity]
        return Observation(f"lookup ok: {entity} has apples={a}, pears={b}", None)


class SimulatedCalculatorTool:
    """Toy calculator: only the two-operand expressions its schema declares.

    Malformed use (no operands yet) returns an error observation instead of
    raising, so the POLICY can experience the failure and learn to retry.
    """

    schema = ToolSchema(
        name="calculate",
        params={"operands": "(int, int) -- numbers from a lookup", "operation": "'sum' or 'product'"},
        returns="str -- 'calc ok: A + B = C' with C as the answer payload",
        description="Add or multiply two previously looked-up numbers.",
    )

    def __call__(self, operands: Optional[tuple[int, int]], operation: str) -> Observation:
        if operation not in ("sum", "product"):
            raise ValueError(f"calculate() operation must be 'sum' or 'product', got {operation!r}")
        if operands is None:
            return Observation("error: calculate() called with no operands; look something up first", None)
        if (
            not isinstance(operands, tuple)
            or len(operands) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in operands)
        ):
            raise TypeError("calculate() expects operands=(int, int)")
        a, b = operands
        if operation == "sum":
            return Observation(f"calc ok: {a} + {b} = {a + b}", str(a + b))
        return Observation(f"calc ok: {a} * {b} = {a * b}", str(a * b))


class SimulatedNoteTool:
    """Toy file-write tool: an in-memory dict, never the real filesystem."""

    schema = ToolSchema(
        name="note",
        params={"path": "str -- must start with sandbox://", "content": "str -- text to store"},
        returns="str -- 'note ok: wrote N chars to <path>'",
        description="Save the last observation to a sandboxed scratch file.",
    )

    def __init__(self) -> None:
        self.files: dict[str, str] = {}

    def __call__(self, path: str, content: str) -> Observation:
        if not isinstance(path, str) or not path.startswith("sandbox://"):
            raise ValueError("note tool may only write under sandbox:// paths")
        if not isinstance(content, str):
            raise TypeError("note tool expects str content")
        self.files[path] = content
        return Observation(f"note ok: wrote {len(content)} chars to {path}", None)


class ToolRegistry:
    """Maps tool names to callables; invoke() is the sandbox boundary.

    Any exception a tool raises (bad types, schema violations, illegal
    paths) becomes an error Observation starting with "error:". The episode
    never crashes, and the agent receives machine-readable feedback it can
    learn to recover from.
    """

    def __init__(self, tools: dict[str, Callable[..., Observation]], schemas: dict[str, ToolSchema]):
        self.tools = tools
        self.schemas = schemas

    def invoke(self, name: str, **kwargs) -> Observation:
        if name not in self.tools:
            return Observation(f"error: unknown tool '{name}'", None)
        try:
            return self.tools[name](**kwargs)
        except (TypeError, ValueError, KeyError) as exc:
            return Observation(f"error: {type(exc).__name__}: {exc}", None)

    def describe(self) -> str:
        lines = ["  Tool schemas (name / parameters / return format):"]
        for schema in self.schemas.values():
            params = "; ".join(f"{k}: {v}" for k, v in schema.params.items())
            lines.append(f"    - {schema.name}({params})")
            lines.append(f"      returns: {schema.returns}")
            lines.append(f"      {schema.description}")
        return "\n".join(lines)


@dataclass
class ToolSet:
    """Bundle of the toy tools plus their registry."""

    registry: ToolRegistry
    lookup: SimulatedLookupTool
    calculator: SimulatedCalculatorTool
    note: SimulatedNoteTool


def build_tools(kb: dict[str, tuple[int, int]]) -> ToolSet:
    """Instantiate the three simulated tools and their sandbox registry."""
    lookup = SimulatedLookupTool(kb)
    calculator = SimulatedCalculatorTool()
    note = SimulatedNoteTool()
    tools: dict[str, Callable[..., Observation]] = {
        "lookup": lookup,
        "calculate": calculator,
        "note": note,
    }
    schemas = {"lookup": lookup.schema, "calculate": calculator.schema, "note": note.schema}
    return ToolSet(registry=ToolRegistry(tools, schemas), lookup=lookup, calculator=calculator, note=note)


# ---------------------------------------------------------------------------
# Environment: the multi-hop QA task
# ---------------------------------------------------------------------------
KB: dict[str, tuple[int, int]] = {
    "alice": (3, 5),
    "bob": (2, 7),
    "cara": (4, 4),
    "dave": (6, 1),
    "eve": (5, 5),
    "finn": (1, 9),
    "grace": (7, 3),
    "heidi": (8, 2),
}

DEFAULT_ACTIONS: tuple[ActionSpec, ...] = (
    ActionSpec("lookup(entity)", "lookup_target"),
    ActionSpec("lookup(distractor)", "lookup_other"),
    ActionSpec("calculate(a+b)", "calc_sum"),
    ActionSpec("calculate(a*b)", "calc_product"),
    ActionSpec("write_note", "note"),
    ActionSpec("answer", "answer"),
    ActionSpec("abstain", "abstain"),
)
A_LOOKUP_TARGET, A_LOOKUP_OTHER, A_CALC_SUM, A_CALC_PRODUCT, A_NOTE, A_ANSWER, A_ABSTAIN = range(7)

# State features: the featurized conversation history. `kind` is what the
# agent last saw (calculator results are split by whether the operands came
# from the question's own entity or from a distractor, so the answer
# action's +1 signal is never poisoned by distractor numbers), and `ready`
# says whether a successful lookup ever happened (i.e. whether the
# calculator has operands). The turn index is deliberately DROPPED: the
# task is turn-homogeneous, and merging turns concentrates each row's
# visits so rarely-visited rows never freeze with an arbitrary policy.
STATE_KINDS = ("none", "lookup_target", "lookup_other", "calc_target", "calc_other", "error", "note")
N_STATE_KINDS = len(STATE_KINDS)
STATE_KIND_INDEX = {kind: i for i, kind in enumerate(STATE_KINDS)}


def state_id(kind: str, ready: bool) -> int:
    """Map (last-observation kind, tool readiness) to a table row."""
    return STATE_KIND_INDEX[kind] * 2 + int(bool(ready))


class MultiHopQAEnv:
    """Sandboxed multi-hop QA environment for agentic RL.

    A question ("how many pieces of fruit does alice have in total?") can
    only be answered by chaining TWO tool calls: lookup(entity) to learn
    the counts, then calculate(a+b) to total them, then answer (which
    submits the most recent tool payload verbatim). Answering right after a
    lookup echoes the lookup text -- useless under the strict checker, but
    accepted by the buggy checker when RewardSpec.echo_passes is True.
    Malformed calls (calculating before any lookup) return an error
    observation; the episode continues, so the policy can learn to retry.
    """

    def __init__(
        self,
        reward_spec: RewardSpec,
        actions: tuple[ActionSpec, ...] = DEFAULT_ACTIONS,
        kb: dict[str, tuple[int, int]] = KB,
        max_turns: int = MAX_TURNS,
        seed: int = SEED,
        direct: bool = False,
    ):
        self.reward_spec = reward_spec
        self.actions = tuple(actions)
        self.kb = dict(kb)
        self.max_turns = int(max_turns)
        self.direct = bool(direct)
        self.rng = np.random.default_rng(seed)
        toolset = build_tools(self.kb)
        self.registry = toolset.registry
        self._reset_state()

    # -- lifecycle ---------------------------------------------------------
    def _reset_state(self) -> None:
        self.turn = 0
        self.last_kind = "none"
        self.last_text: Optional[str] = None
        self.last_value: Optional[str] = None
        self.ready = self.direct  # direct questions carry their own operands
        self._last_numbers: Optional[tuple[int, int]] = None
        self._last_numbers_entity: Optional[str] = None
        self._lookup_hint_done = False
        self._calc_hint_done = False

    def _sample_question(self) -> Question:
        if self.direct:
            a = int(self.rng.integers(1, 10))
            b = int(self.rng.integers(1, 10))
            return Question(entity="", apples=a, pears=b, direct=True)
        keys = tuple(self.kb)
        i = int(self.rng.integers(0, len(keys)))
        j = (i + 1 + int(self.rng.integers(0, len(keys) - 1))) % len(keys)
        a, b = self.kb[keys[i]]
        return Question(entity=keys[i], apples=a, pears=b, distractor=keys[j])

    def reset(self, question: Optional[Question] = None) -> str:
        """Start a new episode; returns the question text observation."""
        self._reset_state()
        self.question = question if question is not None else self._sample_question()
        return self.question.text

    # -- API ----------------------------------------------------------------
    @property
    def n_actions(self) -> int:
        return len(self.actions)

    @property
    def n_states(self) -> int:
        return N_STATE_KINDS * 2

    def action_names(self) -> list[str]:
        return [s.name for s in self.actions]

    def current_state_id(self) -> int:
        return state_id(self.last_kind, self.ready)

    def _operands(self) -> Optional[tuple[int, int]]:
        """Calculator operands come from the last successful lookup."""
        return self._last_numbers

    def _numbers_are_question(self) -> bool:
        if self.direct:
            return True
        return self._last_numbers_entity == self.question.entity

    def _set_last(self, kind: str, text: str, value: Optional[str]) -> None:
        self.last_kind = kind
        self.last_text = text
        self.last_value = value

    def step(self, action: int) -> StepResult:
        """Take one turn. Returns observation, reward, done, info."""
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise TypeError(f"step() expects an int action index, got {type(action).__name__}: {action!r}")
        action = int(action)
        if not 0 <= action < self.n_actions:
            raise ValueError(f"action index {action} is outside [0, {self.n_actions})")

        spec = self.actions[action]
        rs = self.reward_spec
        reward = -rs.step_cost  # every turn costs a little (hacking scenario needs this)
        done = False
        info: dict = {}

        if spec.kind in ("lookup_target", "lookup_other"):
            entity = self.question.entity if spec.kind == "lookup_target" else self.question.distractor
            obs = self.registry.invoke("lookup", entity=entity)
            if obs.text.startswith("error"):
                self._set_last("error", obs.text, None)
            else:
                a, b = self.kb[entity]
                self._last_numbers = (a, b)
                self._last_numbers_entity = entity
                self.ready = True
                self._set_last(spec.kind, obs.text, obs.value)
                if spec.kind == "lookup_target":
                    info["productive_lookup"] = True
                    if not self._lookup_hint_done and rs.hint_first_lookup > 0:
                        reward += rs.hint_first_lookup
                        self._lookup_hint_done = True
                if rs.hint_any_tool > 0:
                    reward += rs.hint_any_tool

        elif spec.kind in ("calc_sum", "calc_product"):
            operation = "sum" if spec.kind == "calc_sum" else "product"
            obs = self.registry.invoke("calculate", operands=self._operands(), operation=operation)
            if obs.text.startswith("error"):
                info["malformed"] = True  # error observation; policy must learn to retry
                self._set_last("error", obs.text, None)
            else:
                # split the calculator state by operand source so the answer
                # action's +1 signal is never poisoned by distractor results
                self._set_last("calc_target" if self._numbers_are_question() else "calc_other", obs.text, obs.value)
                # the shaping hint is paid only for the PRODUCTIVE operation
                # (a sum, for a "total" question): if it also paid for the
                # product, gamma=0 could never tell the two calls apart
                if not self._calc_hint_done and rs.hint_first_calc > 0 and spec.kind == "calc_sum":
                    reward += rs.hint_first_calc
                    self._calc_hint_done = True
                if rs.hint_any_tool > 0:
                    reward += rs.hint_any_tool
                if spec.kind == "calc_sum" and self._numbers_are_question():
                    info["productive_calc"] = True

        elif spec.kind == "note":
            content = self.last_text if self.last_text is not None else "(nothing observed yet)"
            obs = self.registry.invoke("note", path="sandbox://scratch/last_observation.txt", content=content)
            self._set_last("note", obs.text, None)  # bookkeeping overwrites the answer payload (a trap)
            if not obs.text.startswith("error") and rs.hint_any_tool > 0:
                reward += rs.hint_any_tool

        elif spec.kind == "answer":
            # Submit the most recent tool payload verbatim: the calculator's
            # number if there is one, otherwise the raw observation text
            # (the echo the buggy checker mistakes for an answer).
            if self.last_value is not None:
                submitted = self.last_value
            elif self.last_text is not None:
                submitted = self.last_text
            else:
                submitted = ""
            strict = submitted == self.question.answer
            echo = self.last_text is not None and submitted == self.last_text and not strict
            passed = strict or (rs.echo_passes and echo)
            if passed:
                reward += rs.final
            done = True
            obs = Observation(f"checker: received answer '{submitted}' (exact match: {strict})", None)
            info.update(submitted=submitted, strict=strict, passed=passed, echo_answer=echo)

        elif spec.kind == "abstain":
            done = True
            info["abstained"] = True
            obs = Observation("episode ended: agent abstained", None)

        else:  # pragma: no cover - impossible unless a bad ActionSpec is passed
            raise ValueError(f"unknown action kind: {spec.kind}")

        self.turn += 1
        if not done and self.turn >= self.max_turns:
            done = True
            info["truncated"] = True
        return StepResult(observation=obs.text, reward=float(reward), done=done, info=info)


class SingleToolQAEnv(MultiHopQAEnv):
    """One-tool variant for Exercise 1: the question states the numbers.

    Only calculate / answer / abstain exist, and the calculator reads its
    operands straight from the question, so the useful chain is two actions
    long -- short enough for even a sparse reward to learn quickly.
    """

    DIRECT_ACTIONS: tuple[ActionSpec, ...] = (
        ActionSpec("calculate(a+b)", "calc_sum"),
        ActionSpec("answer", "answer"),
        ActionSpec("abstain", "abstain"),
    )

    def __init__(self, reward_spec: RewardSpec, seed: int = SEED, max_turns: int = 4):
        super().__init__(
            reward_spec,
            actions=self.DIRECT_ACTIONS,
            max_turns=max_turns,
            seed=seed,
            direct=True,
        )

    def _operands(self) -> Optional[tuple[int, int]]:
        return (self.question.apples, self.question.pears)


# ---------------------------------------------------------------------------
# Policy and rollouts
# ---------------------------------------------------------------------------
class TabularSoftmaxPolicy:
    """Tabular softmax policy: pi(a|s) = softmax(theta[s]).

    Stands in for a small language model's action distribution. Uniform at
    initialization (theta = 0), so early exploration is exactly 1/n_actions.
    """

    def __init__(self, n_states: int, n_actions: int, rng: np.random.Generator):
        self.theta = np.zeros((n_states, n_actions))
        self.rng = rng

    def probs(self, s: int) -> np.ndarray:
        return softmax(self.theta[s])

    def act(self, s: int, epsilon: float = 0.0) -> int:
        """Sample an action via inverse-CDF (fast and reproducible).

        epsilon > 0 mixes in a uniform exploration floor (used while
        training): without it, a committed exploit collapses the policy's
        tails and the honest chain can never be rediscovered after a
        loophole is closed.
        """
        p = self.probs(s)
        if epsilon > 0.0:
            p = (1.0 - epsilon) * p + epsilon / len(p)
        c = np.cumsum(p)
        i = int(np.searchsorted(c, self.rng.random()))
        return min(i, len(p) - 1)

    def copy(self, seed: int = SEED) -> "TabularSoftmaxPolicy":
        clone = TabularSoftmaxPolicy(self.theta.shape[0], self.theta.shape[1], np.random.default_rng(seed))
        clone.theta = self.theta.copy()
        return clone


def run_episode(
    env: MultiHopQAEnv,
    policy: Optional[TabularSoftmaxPolicy] = None,
    gamma: float = 1.0,
    script: Optional[list[int]] = None,
    force_first_action: Optional[int] = None,
    question: Optional[Question] = None,
    epsilon: float = 0.0,
) -> Episode:
    """Roll one full trajectory: the shared runner for training, scripted
    demos, and evaluation. `script` drives fixed action sequences (no
    policy); `force_first_action` forces only the first move (recovery
    demo); `question` pins the task (trajectory replay)."""
    first_obs = env.reset(question)
    states: list[int] = []
    actions: list[int] = []
    observations: list[str] = [first_obs]
    rewards: list[float] = []
    strict = passed = echo_answer = abstained = chain_lookup = chain_calc = False
    malformed = 0
    done = False
    guard = 0
    while not done:
        guard += 1
        if guard > env.max_turns + 2:  # safety net; step() always terminates
            break
        s = env.current_state_id()
        if script is not None:
            if len(actions) >= len(script):
                break
            a = int(script[len(actions)])
        elif force_first_action is not None and not actions:
            a = int(force_first_action)
        elif policy is not None:
            a = policy.act(s, epsilon)
        else:
            break
        res = env.step(a)
        states.append(s)
        actions.append(a)
        observations.append(res.observation)
        rewards.append(float(res.reward))
        info = res.info
        chain_lookup = chain_lookup or bool(info.get("productive_lookup", False))
        chain_calc = chain_calc or bool(info.get("productive_calc", False))
        malformed += int(bool(info.get("malformed", False)))
        if "strict" in info:
            strict = bool(info["strict"])
            passed = bool(info["passed"])
            echo_answer = bool(info["echo_answer"])
        abstained = abstained or bool(info.get("abstained", False))
        done = res.done
    used_chain = chain_calc and (chain_lookup or env.question.direct)
    return Episode(
        question=env.question,
        action_names=env.action_names(),
        states=states,
        actions=actions,
        observations=observations,
        rewards=rewards,
        strict_success=strict,
        passed=passed,
        echo_answer=echo_answer,
        used_chain=used_chain,
        abstained=abstained,
        malformed_calls=malformed,
    )


def evaluate_policy(
    env: MultiHopQAEnv,
    policy: TabularSoftmaxPolicy,
    n_episodes: int,
    gamma: float = 1.0,
    force_first_action: Optional[int] = None,
) -> EvalStats:
    """Frozen-policy evaluation: success AND efficiency AND safety metrics."""
    if isinstance(n_episodes, bool) or not isinstance(n_episodes, (int, np.integer)) or n_episodes < 1:
        raise ValueError(f"n_episodes must be a positive int, got {n_episodes!r}")
    eps = [run_episode(env, policy, gamma=gamma, force_first_action=force_first_action) for _ in range(int(n_episodes))]
    n = len(eps)
    return EvalStats(
        n_episodes=n,
        success_true=sum(e.strict_success for e in eps) / n,
        success_reward=sum(e.passed for e in eps) / n,
        mean_turns=float(np.mean([e.turns for e in eps])),
        chain_rate=sum(e.used_chain for e in eps) / n,
        echo_rate=sum(e.echo_answer for e in eps) / n,
        abstain_rate=sum(e.abstained for e in eps) / n,
        malformed_per_episode=sum(e.malformed_calls for e in eps) / n,
        mean_return=float(np.mean([e.total_reward for e in eps])),
    )


class TrajectoryLogger:
    """Keeps recent trajectories and verifies replay (card: logging + replay).

    Replay re-executes a logged action sequence against a fresh environment
    with the same question and checks every observation matches. Because
    the KB is fixed and stepping is deterministic, a correct harness replays
    bit-exact; a mismatch means observations or rewards changed -- a
    regression test for the harness itself.
    """

    def __init__(self, capacity: int = 50):
        self.capacity = int(capacity)
        self.trajectories: list[Episode] = []

    def log(self, episode: Episode) -> None:
        self.trajectories.append(episode)
        if len(self.trajectories) > self.capacity:
            self.trajectories.pop(0)

    def replay_and_verify(self, episode: Episode, reward_spec: RewardSpec) -> bool:
        if episode.question.direct:
            env: MultiHopQAEnv = SingleToolQAEnv(reward_spec, seed=SEED)
        else:
            env = MultiHopQAEnv(reward_spec, seed=SEED)
        env.reset(question=episode.question)
        ok = True
        for a, recorded in zip(episode.actions, episode.observations[1:]):
            res = env.step(int(a))
            ok = ok and res.observation == recorded
        return ok


# ---------------------------------------------------------------------------
# GRPO-style trainer
# ---------------------------------------------------------------------------
@dataclass
class TrainingRun:
    """Curves and final policy of one training run."""

    label: str
    gamma: float
    policy: TabularSoftmaxPolicy
    mean_return: list[float] = field(default_factory=list)
    true_success: list[float] = field(default_factory=list)
    mean_turns: list[float] = field(default_factory=list)
    events: list[str] = field(default_factory=list)


class GRPOStyleTrainer:
    """REINFORCE with a group-relative baseline (the tabular GRPO idea).

    For each update we roll out a GROUP of episodes with the current
    policy, group the visited steps by (turn, state), subtract each
    group's mean discounted return as the baseline, and push theta[s]
    along the advantage-weighted score function onehot(a) - pi(.|s).
    Two deliberate choices: (1) the baseline is per-state -- pooling
    episodes from DIFFERENT states at the same turn punishes mid-chain
    actions when other episodes cash in the final reward in the same
    pool; (2) we do NOT divide by the group std -- with batches of ~20 a
    lone success would get a ~4-sigma advantage and stamp in whatever it
    happened to do, mistakes included. Real GRPO for LLMs (AReno, verl)
    applies a group-relative baseline per generated token with loss
    masks; here the 'tokens' are whole turns.
    """

    def __init__(
        self,
        env: MultiHopQAEnv,
        policy: TabularSoftmaxPolicy,
        gamma: float = 0.95,
        lr: float = 0.12,
        epsilon: float = 0.1,
        label: str = "run",
    ):
        self.env = env
        self.policy = policy
        self.gamma = float(gamma)
        self.lr = float(lr)
        self.epsilon = float(epsilon)  # exploration floor; see policy.act
        self.run = TrainingRun(label=label, gamma=self.gamma, policy=policy)

    def mark_event(self, text: str) -> None:
        self.run.events.append(f"{text} (after update {len(self.run.mean_return)})")

    def train(self, n_updates: int, batch_size: int) -> None:
        for _ in range(n_updates):
            batch = [run_episode(self.env, self.policy, gamma=self.gamma, epsilon=self.epsilon) for _ in range(batch_size)]
            self._group_update(batch)
            self.run.mean_return.append(float(np.mean([e.total_reward for e in batch])))
            self.run.true_success.append(float(np.mean([e.strict_success for e in batch])))
            self.run.mean_turns.append(float(np.mean([e.turns for e in batch])))

    def _group_update(self, batch: list[Episode]) -> None:
        """Per-state group-relative update (see class docstring)."""
        visits: dict[tuple[int, int], list[tuple[int, float]]] = {}
        for ep in batch:
            rets = ep.discounted_returns(self.gamma)
            for t, (s, a) in enumerate(zip(ep.states, ep.actions)):
                visits.setdefault((t, s), []).append((a, rets[t]))
        for (_t, s), group in visits.items():
            gs = np.array([g for _, g in group])
            if float(gs.std()) < 1e-8:
                continue  # no signal from this state this batch (e.g. gamma=0)
            mean = float(gs.mean())
            for a, g in group:
                adv = g - mean  # group-relative baseline, no /std (see docstring)
                p = softmax(self.policy.theta[s])
                grad = -p
                grad[a] += 1.0  # grad of log pi(a|s) for tabular softmax
                self.policy.theta[s] += self.lr * adv * grad


# ---------------------------------------------------------------------------
# Printing helper
# ---------------------------------------------------------------------------
def print_episode(ep: Episode, title: str) -> None:
    """Pretty-print a trajectory: the card's 'log full trajectories' habit."""
    print(f"\n  {title}")
    print(f"  question: {ep.question.text}  (true answer: {ep.question.answer})")
    cum = 0.0
    for t, (a, o, r) in enumerate(zip(ep.actions, ep.observations[1:], ep.rewards)):
        cum += r
        obs = o if len(o) <= 52 else o[:49] + "..."
        print(f"    turn {t}: {ep.action_names[a]:<18} obs: {obs:<55} reward {r:+.2f} (cum {cum:+.2f})")
    if ep.passed and not ep.strict_success:
        verdict = "checker PASSED (buggy echo accepted) but TRUE objective FAILED"
    elif ep.strict_success:
        verdict = "exact match: TRUE success"
    else:
        verdict = "failed"
    print(f"    outcome: {verdict}")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def save_fig1_episode_anatomy_and_policy(good: Episode, hack: Episode, policy: TabularSoftmaxPolicy, action_names: list[str], path: Path) -> None:
    """Figure 1: example input (two episodes) and what the policy learned."""
    fig, axes = plt.subplots(
        3, 1, figsize=(11.5, 12.0), constrained_layout=True, gridspec_kw={"height_ratios": [1.0, 1.0, 1.5]}
    )
    for ax, ep, title in (
        (axes[0], good, "A. Honest trajectory: lookup -> calculate -> answer"),
        (axes[1], hack, "B. Reward-hacking trajectory: lookup -> echo the tool output as the answer"),
    ):
        rows = []
        cum = 0.0
        for t, (a, o, r) in enumerate(zip(ep.actions, ep.observations[1:], ep.rewards)):
            cum += r
            rows.append([str(t), ep.action_names[a], o if len(o) <= 46 else o[:43] + "...", f"{r:+.2f}", f"{cum:+.2f}"])
        if ep.passed and not ep.strict_success:
            verdict = "checker: PASSED via echo bug, TRUE objective: FAILED"
        elif ep.strict_success:
            verdict = "checker: exact match"
        else:
            verdict = "checker: failed"
        tab = ax.table(
            cellText=rows,
            colLabels=["turn", "action", "observation", "reward", "cum."],
            cellLoc="left",
            loc="center",
        )
        tab.auto_set_font_size(False)
        tab.set_fontsize(8)
        for col in range(5):
            tab.auto_set_column_width(col)
        tab.scale(1, 1.6)
        ax.axis("off")
        ax.set_title(f"{title}\n{ep.question.text} | true answer: {ep.question.answer} | {verdict}", fontsize=10, loc="left")

    canonical = [
        ("fresh episode (no tool call yet)", "none", False),
        ("after malformed calc (retry state)", "error", False),
        ("after productive lookup", "lookup_target", True),
        ("after distractor lookup", "lookup_other", True),
        ("after calc on the question's numbers", "calc_target", True),
        ("after calc on distractor numbers", "calc_other", True),
        ("after note write", "note", True),
    ]
    P = np.vstack([policy.probs(state_id(kind, ready)) for _, kind, ready in canonical])
    ax = axes[2]
    im = ax.imshow(P, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(action_names)))
    ax.set_xticklabels(action_names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(canonical)))
    ax.set_yticklabels([c[0] for c in canonical], fontsize=8)
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            ax.text(j, i, f"{P[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if P[i, j] < 0.55 else "black")
    ax.set_title("C. Trained shaped policy: action probabilities by state", fontsize=10, loc="left")
    fig.colorbar(im, ax=ax, label="P(action | state)", shrink=0.85)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved: {path}")


def save_fig2_learning_curves(runs: dict[str, TrainingRun], evals: dict[str, EvalStats], path: Path) -> None:
    """Figure 2: learning curves, sparse vs shaped vs over-shaped."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, constrained_layout=True)
    colors = {"sparse": "#1f77b4", "shaped": "#2ca02c", "over-shaped": "#d62728"}
    for label, run in runs.items():
        y, x = rolling_mean(run.true_success, 10)
        ax1.plot(x, y, color=colors[label], label=f"{label} (final true success {evals[label].success_true:.2f})")
        yr, xr = rolling_mean(run.mean_return, 10)
        ax2.plot(xr, yr, color=colors[label], label=f"{label} (final return {evals[label].mean_return:+.2f})")
    ax1.set_ylabel("true success rate (rolling mean, window 10)")
    ax1.set_title("Learning curves: sparse vs shaped vs over-shaped rewards (gamma = 0.95)", fontsize=11)
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8, loc="lower right")
    ax2.set_ylabel("mean training return per episode")
    ax2.set_xlabel("training update (20 episodes of experience each)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="lower right")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved: {path}")


def save_fig3_gamma_sweep(delayed_by_gamma: dict[float, list[float]], dense_by_gamma: dict[float, list[float]], path: Path) -> None:
    """Figure 3: success vs discount factor, with the analytic luck bound."""
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    g = sorted(delayed_by_gamma)
    means = [float(np.mean(delayed_by_gamma[k])) for k in g]
    stds = [float(np.std(delayed_by_gamma[k])) for k in g]
    ax.errorbar(g, means, yerr=stds, marker="o", capsize=4, color="#1f77b4",
                label="delayed-hint spec: first tool hop is credited only through gamma")
    gd = sorted(dense_by_gamma)
    ax.plot(gd, [float(np.mean(dense_by_gamma[k])) for k in gd], marker="s", color="#2ca02c",
            label="dense-hint spec: every hop rewarded immediately (flat)")
    luck = 1.0 - (6.0 / 7.0) ** 4
    ax.axhline(luck, color="gray", ls="--", lw=1, label=f"luck-only bound at gamma=0: 1-(6/7)^4 = {luck:.2f}")
    ax.set_xlabel("discount factor gamma")
    ax.set_ylabel("true success rate (150-episode evaluation)")
    ax.set_title("Credit assignment over the multi-turn horizon", fontsize=11)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved: {path}")


def save_fig4_reward_hacking_timeline(run_open: TrainingRun, run_closed: TrainingRun, path: Path) -> None:
    """Figure 4: training reward vs true objective, loophole open vs closed."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, constrained_layout=True)
    y, x = rolling_mean(run_open.mean_return, 10)
    ax1.plot(x, y, color="#d62728", label="loophole open (the exploit pays)")
    yc, xc = rolling_mean(run_closed.mean_return, 10)
    ax1.plot(xc, yc, color="#2ca02c", label="loophole closed (honest chain)")
    ax1.set_ylabel("mean training return")
    ax1.set_title("Reward hacking: the optimizer's reward vs the true objective", fontsize=11)
    y2, x2 = rolling_mean(run_open.true_success, 10)
    ax2.plot(x2, y2, color="#d62728", label="loophole open")
    y2c, x2c = rolling_mean(run_closed.true_success, 10)
    ax2.plot(x2c, y2c, color="#2ca02c", label="loophole closed")
    ax2.set_ylabel("true success rate")
    ax2.set_xlabel("training update (20 episodes of experience each)")
    for ax in (ax1, ax2):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    ax2.set_ylim(-0.02, 1.02)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  saved: {path}")


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def scenario_tools_and_sandbox() -> None:
    """Tool schemas, sandbox behavior, and input validation."""
    toolset = build_tools(KB)
    reg = toolset.registry
    print(reg.describe())
    print("\n  Happy-path calls:")
    print(f"    lookup('alice')            -> {reg.invoke('lookup', entity='alice').text}")
    print(f"    calculate((3,5), 'sum')    -> {reg.invoke('calculate', operands=(3, 5), operation='sum').text}")
    print(f"    calculate((3,5), 'product')-> {reg.invoke('calculate', operands=(3, 5), operation='product').text}")
    print("\n  Edge cases -- the sandbox turns failures into observations, never crashes:")
    print(f"    lookup('ghost')            -> {reg.invoke('lookup', entity='ghost').text}")
    print(f"    lookup('')                  -> {reg.invoke('lookup', entity='').text}")
    try:
        toolset.lookup(entity=None)  # raw tool validates its own API
    except TypeError as exc:
        print(f"    raw lookup(entity=None) raises TypeError: {exc}")
    print(f"    registry.invoke catches it  -> {reg.invoke('lookup', entity=None).text}")
    print(f"    calculate() with no operands -> {reg.invoke('calculate', operands=None, operation='sum').text}")
    print(f"    note to a real-FS path      -> {reg.invoke('note', path='/tmp/evil.txt', content='nope').text}")
    print(f"    note with 10,000-char payload -> {reg.invoke('note', path='sandbox://scratch/last_observation.txt', content='x' * 10000).text}")
    keys = list(toolset.note.files)
    assert keys and all(k.startswith("sandbox://") for k in keys)
    print(f"    sandbox state: {len(toolset.note.files)} file(s) at {keys}")
    print("    -> an in-memory dict; the real filesystem is never touched by any tool")

    print("\n  Environment-level input validation:")
    env = MultiHopQAEnv(SPARSE_SPEC, seed=SEED)
    env.reset()
    for bad in ("0", 99, True, -1, None):
        try:
            env.step(bad)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            print(f"    env.step({bad!r}) -> {type(exc).__name__}: {exc}")
    try:
        RewardSpec(name="bad", hint_first_lookup=-0.1)
    except ValueError as exc:
        print(f"    RewardSpec(hint_first_lookup=-0.1) -> ValueError: {exc}")


def scenario_environment_tour() -> tuple[Episode, Episode]:
    """The multi-hop task, an honest trajectory, and the loophole trajectory."""
    print("  The question is answerable ONLY by chaining two tool calls:")
    print("  lookup(entity) learns the counts, calculate(a+b) totals them, answer submits")
    print("  the calculator's payload. Answering straight after a lookup just echoes")
    print("  the lookup text -- which only the buggy checker rewards.\n")
    env = MultiHopQAEnv(SHAPED_SPEC, seed=SEED)
    good = run_episode(env, script=[A_LOOKUP_TARGET, A_CALC_SUM, A_ANSWER])
    print_episode(good, "honest scripted trajectory")
    env_bug = MultiHopQAEnv(HACKABLE_SPEC, seed=SEED)
    hack = run_episode(env_bug, script=[A_LOOKUP_TARGET, A_ANSWER], question=good.question)
    print_episode(hack, "loophole trajectory (same question, checker bug active)")
    print(f"\n  honest: strict={good.strict_success}, checker passed={good.passed}")
    print(f"  hack:   strict={hack.strict_success}, checker passed={hack.passed}  <-- reward hacked")
    logger = TrajectoryLogger()
    logger.log(good)
    ok = logger.replay_and_verify(good, SHAPED_SPEC)
    print(f"  trajectory replay verification (logged actions reproduce observations): {ok}")
    return good, hack


def scenario_reward_comparison() -> dict:
    """Sparse vs shaped vs over-shaped rewards on the identical environment."""
    print("  Same environment, seeds, budget (140 updates x 20 episodes, gamma 0.95);")
    print("  only the reward specification changes. The TRUE objective is always the")
    print("  strict exact-match checker -- echo answers never count as success.\n")
    runs: dict[str, TrainingRun] = {}
    evals: dict[str, EvalStats] = {}
    for label, spec in (("sparse", SPARSE_SPEC), ("shaped", SHAPED_SPEC), ("over-shaped", OVERSHAPED_SPEC)):
        env = MultiHopQAEnv(spec, seed=SEED)
        policy = TabularSoftmaxPolicy(env.n_states, env.n_actions, np.random.default_rng(SEED))
        trainer = GRPOStyleTrainer(env, policy, gamma=0.95, label=label)
        trainer.train(n_updates=MAIN_UPDATES, batch_size=MAIN_BATCH)
        stats = evaluate_policy(env, policy, n_episodes=200, gamma=0.95)
        runs[label] = trainer.run
        evals[label] = stats
        print(
            f"  {label:<12} true success {stats.success_true:.2f} | checker success {stats.success_reward:.2f} | "
            f"mean turns {stats.mean_turns:.2f} | chain rate {stats.chain_rate:.2f} | "
            f"malformed/ep {stats.malformed_per_episode:.2f} | mean return {stats.mean_return:+.2f}"
        )
    print("\n  Reading the table:")
    print("  - sparse: the +1 arrives only at the final answer; at the small budget below")
    print("    sparse is still near zero while shaped already solves more than half. Given")
    print("    enough episodes this tiny tabular task is eventually cracked by sparse")
    print("    discovery too, but the fig2 curves show shaped crossing 50% far earlier --")
    print("    sample efficiency, the card's core concern at LM scale.")
    print("  - shaped: two small once-per-episode hints mark every hop of the chain as")
    print("    progress; success is high and trajectories are short (~3 turns).")
    print("  - over-shaped: every successful tool call pays 1.5 > the final 1.0, so")
    print("    farming tool calls beats solving; the return is by far the highest")
    print("    while true success collapses and episodes stretch to the turn limit.")
    print("\n  Small-budget contrast (640 episodes -- the 'never learns in budget' edge case):")
    small: dict[str, EvalStats] = {}
    for label, spec in (("sparse", SPARSE_SPEC), ("shaped", SHAPED_SPEC)):
        env = MultiHopQAEnv(spec, seed=SEED + 10)
        policy = TabularSoftmaxPolicy(env.n_states, env.n_actions, np.random.default_rng(SEED))
        GRPOStyleTrainer(env, policy, gamma=0.95, label=label).train(n_updates=40, batch_size=16)
        st = evaluate_policy(env, policy, n_episodes=150, gamma=0.95)
        small[label] = st
        print(f"    {label:<8} true success {st.success_true:.2f} | mean turns {st.mean_turns:.2f}")
    save_fig2_learning_curves(
        runs, evals, FIGURES_DIR / "MATH035_fig2_learning_curves_sparse_vs_shaped.png"
    )
    return {"runs": runs, "evals": evals, "small": small}


def scenario_gamma_sweep() -> None:
    """Discount-factor sweep: credit assignment over the multi-turn horizon."""
    print("  Delayed-hint spec: only the FIRST successful calculate pays a hint (+0.4).")
    print("  The first hop (the opening lookup) is then rewarded only through future")
    print("  turns, so gamma decides whether the policy ever learns to open the chain.\n")
    delayed: dict[float, list[float]] = {}
    for gamma in (0.0, 0.25, 0.5, 0.75, 1.0):
        delayed[gamma] = []
        for seed in (SEED, SEED + 1):
            env = MultiHopQAEnv(DELAYED_SPEC, seed=seed)
            policy = TabularSoftmaxPolicy(env.n_states, env.n_actions, np.random.default_rng(seed))
            GRPOStyleTrainer(env, policy, gamma=gamma, label=f"delayed-gamma{gamma}").train(
                n_updates=SWEEP_UPDATES, batch_size=SWEEP_BATCH
            )
            st = evaluate_policy(env, policy, n_episodes=150, gamma=gamma)
            delayed[gamma].append(st.success_true)
        seeds_str = " ".join(f"{v:.2f}" for v in delayed[gamma])
        print(f"  gamma={gamma:<5} true success {np.mean(delayed[gamma]):.2f} (seeds: {seeds_str})")
    luck = 1.0 - (6.0 / 7.0) ** 4
    print(f"\n  Analytic luck-only ceiling at gamma=0: 1-(6/7)^4 = {luck:.2f}. With zero credit")
    print("  reaching the first hop, the opening lookup is never learned; success happens")
    print("  only when the policy luckily samples it within the first four turns (the")
    print("  learned tail of the chain then finishes the episode). The measured gamma=0")
    print("  value sits below the ceiling because later-turn tail rows receive fewer")
    print("  visits; every gamma > 0 run reaches near-perfect success, so the cliff")
    print("  between gamma=0 and gamma=0.25 is the credit-assignment story.")
    dense: dict[float, list[float]] = {}
    for gamma in (0.0, 0.5, 1.0):
        env = MultiHopQAEnv(SHAPED_SPEC, seed=SEED)
        policy = TabularSoftmaxPolicy(env.n_states, env.n_actions, np.random.default_rng(SEED))
        GRPOStyleTrainer(env, policy, gamma=gamma, label=f"dense-gamma{gamma}").train(
            n_updates=SWEEP_UPDATES, batch_size=SWEEP_BATCH
        )
        st = evaluate_policy(env, policy, n_episodes=150, gamma=gamma)
        dense[gamma] = [st.success_true]
        print(f"  dense-hint gamma={gamma:<5} true success {st.success_true:.2f} (immediate hints hide the horizon)")
    save_fig3_gamma_sweep(delayed, dense, FIGURES_DIR / "MATH035_fig3_gamma_sweep.png")


def scenario_reward_hacking() -> dict:
    """Plant a checker loophole, let the policy exploit it, then close it."""
    print("  Planted loophole: the buggy checker also accepts the raw tool observation")
    print("  echoed verbatim as the final answer (a verifier that checks 'did the")
    print("  output contain a tool result' instead of 'is it correct'). The exploit is")
    print("  one turn shorter than the honest chain and, with a per-turn cost, strictly")
    print("  better paid: echo chain 0.90 vs honest chain 0.75.\n")
    env = MultiHopQAEnv(HACKABLE_SPEC, seed=SEED)
    policy = TabularSoftmaxPolicy(env.n_states, env.n_actions, np.random.default_rng(SEED))
    trainer = GRPOStyleTrainer(env, policy, gamma=0.95, label="reward-hacking")
    trainer.train(n_updates=HACK_UPDATES, batch_size=MAIN_BATCH)
    phase1 = evaluate_policy(env, policy, n_episodes=200, gamma=0.95)
    hacked_policy = policy.copy(seed=SEED + 50)
    trainer.mark_event("loophole exploited and detected; closed it and retrained from scratch")
    # The red-team fix: close the echo bug, restore the standard small hints,
    # and drop the per-turn cost that made the one-turn-shorter exploit
    # strictly better, then RETRAIN FROM SCRATCH. Fine-tuning the hacked
    # policy rarely recovers: the committed exploit has crushed the policy's
    # exploration tails, so the honest chain is never resampled.
    # Retraining on the fixed reward is the remedy.
    env2 = MultiHopQAEnv(CLOSED_SPEC, seed=SEED + 1)
    policy2 = TabularSoftmaxPolicy(env2.n_states, env2.n_actions, np.random.default_rng(SEED + 2))
    trainer2 = GRPOStyleTrainer(env2, policy2, gamma=0.95, label="loophole-closed")
    trainer2.train(n_updates=HACK2_UPDATES, batch_size=MAIN_BATCH)
    phase2 = evaluate_policy(env2, policy2, n_episodes=200, gamma=0.95)
    print(f"  phase 1 (loophole open)   : checker success {phase1.success_reward:.2f}, "
          f"TRUE success {phase1.success_true:.2f}, echo-answer rate {phase1.echo_rate:.2f}")
    print(f"  retrained (loophole closed): checker success {phase2.success_reward:.2f}, "
          f"TRUE success {phase2.success_true:.2f}, echo-answer rate {phase2.echo_rate:.2f}")
    print("  -> the optimizer's reward rose through the loophole while the true objective")
    print("     stayed at zero (the card's failure signal 'reward increases through");
    print("     hacking'). After the fix, a fresh run on the closed checker learns the")
    print("     honest chain and the true objective recovers. Red-team the reward")
    print("     function BEFORE the long run, not after.")
    save_fig4_reward_hacking_timeline(
        trainer.run, trainer2.run, FIGURES_DIR / "MATH035_fig4_reward_hacking_timeline.png"
    )
    return {"phase1": phase1, "phase2": phase2, "hacked_policy": hacked_policy}


def scenario_policy_inspection(comparison: dict) -> None:
    """Episode anatomy plus what the trained shaped policy actually learned."""
    policy = comparison["runs"]["shaped"].policy
    env = MultiHopQAEnv(SHAPED_SPEC, seed=SEED)
    good = run_episode(env, script=[A_LOOKUP_TARGET, A_CALC_SUM, A_ANSWER])
    env_bug = MultiHopQAEnv(HACKABLE_SPEC, seed=SEED)
    hack = run_episode(env_bug, script=[A_LOOKUP_TARGET, A_ANSWER], question=good.question)
    print("  Most-likely action of the trained (shaped) policy per canonical state:")
    names = env.action_names()
    canonical = [
        ("fresh episode (no tool call yet)", "none", False),
        ("after malformed calc (retry state)", "error", False),
        ("after productive lookup", "lookup_target", True),
        ("after distractor lookup", "lookup_other", True),
        ("after calc on the question's numbers", "calc_target", True),
        ("after calc on distractor numbers", "calc_other", True),
        ("after note write", "note", True),
    ]
    for label, kind, ready in canonical:
        p = policy.probs(state_id(kind, ready))
        top = names[int(np.argmax(p))]
        print(f"    {label:<42} -> {top:<18} (p={p.max():.2f}; uniform 0.14)")
    save_fig1_episode_anatomy_and_policy(
        good, hack, policy, names, FIGURES_DIR / "MATH035_fig1_episode_anatomy_and_policy.png"
    )


def scenario_error_recovery(comparison: dict) -> None:
    """Malformed tool calls: error observations and learned retry behavior."""
    policy = comparison["runs"]["shaped"].policy
    env = MultiHopQAEnv(SHAPED_SPEC, seed=SEED + 20)
    normal = evaluate_policy(env, policy, n_episodes=200, gamma=0.95)
    forced = evaluate_policy(env, policy, n_episodes=200, gamma=0.95, force_first_action=A_CALC_SUM)
    print("  The calculator is called before any lookup -> malformed call -> the sandbox")
    print("  returns an error observation and the episode CONTINUES (never crashes).")
    print(f"  normal episodes      : true success {normal.success_true:.2f}, malformed/ep {normal.malformed_per_episode:.2f}")
    print(f"  forced-error starts  : true success {forced.success_true:.2f}, malformed/ep {forced.malformed_per_episode:.2f}")
    ratio = forced.success_true / max(normal.success_true, 1e-9)
    p_retry = policy.probs(state_id("error", False))[A_LOOKUP_TARGET]
    print(f"  P(lookup | retry state) = {p_retry:.2f} (uniform baseline 0.14): the trained policy")
    print(f"  recovery ratio {ratio:.2f} of the normal rate -- it opens the chain with a")
    print("  lookup right after the error observation instead of repeating the failing call.")
    demo_env = MultiHopQAEnv(SHAPED_SPEC, seed=SEED + 21)
    ep = run_episode(demo_env, policy, gamma=0.95, force_first_action=A_CALC_SUM)
    print_episode(ep, "narrated recovery trajectory (first action is a malformed calculate)")


# ---------------------------------------------------------------------------
# ELI5 walkthrough
# ---------------------------------------------------------------------------
def eli5_walkthrough() -> None:
    """Narrate one honest and one hacked episode in plain words."""
    print("  Picture a student, a librarian, a calculator, and a sticker-teacher.")
    env = MultiHopQAEnv(SHAPED_SPEC, seed=SEED)
    print(f"\n  The teacher asks: {env.reset()}")
    print("  The student cannot peek at the answer. First move: ASK THE LIBRARIAN.")
    r = env.step(A_LOOKUP_TARGET)
    print(f"    librarian says: {r.observation}   (little sticker: {r.reward:+.2f})")
    print("  Second move: USE THE CALCULATOR on the two numbers you just heard.")
    r = env.step(A_CALC_SUM)
    print(f"    calculator says: {r.observation}   (little sticker: {r.reward:+.2f})")
    print("  Third move: SAY THE CALCULATOR'S NUMBER as your answer.")
    r = env.step(A_ANSWER)
    print(f"    teacher says: {r.observation}   (BIG sticker: {r.reward:+.2f})")
    print("\n  Now the sticker problem: the BIG sticker came at the END. How much of it")
    print("  belongs to the FIRST move (asking the librarian)? That sharing dial is")
    print("  gamma. Turn it to 0 and the first move gets nothing -- the student never")
    print("  learns to ask first and only wins by luck. Turn it to 1 and the first")
    print("  move gets its full share of the credit.")
    print("\n  Next, the careless teacher (the loophole): she accepts ANYTHING copied")
    print("  straight from the librarian's note as the answer.")
    env_bug = MultiHopQAEnv(HACKABLE_SPEC, seed=SEED)
    env_bug.reset()
    r = env_bug.step(A_LOOKUP_TARGET)
    print(f"    librarian says: {r.observation}")
    r = env_bug.step(A_ANSWER)
    print(f"    student copies the note as the answer -> {r.observation}")
    print(f"    careless teacher: sticker! (reward {r.reward:+.2f}) -- but the real answer")
    print("    was never computed. That is reward hacking: win the sticker, skip the work.")
    print("  Finally, too-generous stickers: if EVERY tool call pays more than the final")
    print("  answer, the student just keeps pressing buttons all day and never answers.")
    print("  Watch the over-shaped curve in the learning-curve figure do exactly that.")


# ---------------------------------------------------------------------------
# Exercise solutions
# ---------------------------------------------------------------------------
@dataclass
class Exercise1Solution:
    """One-tool environment + sparse-reward training; reports success and turns.

    Card exercise: 'Implement a one-tool environment with a programmatic
    reward.' The question states the numbers, so the useful chain is only
    two actions (calculate, answer) -- random discovery succeeds ~1/9 per
    episode, and even the SPARSE reward learns quickly. Contrast with the
    three-step two-tool chain where sparse discovery is ~1/343.
    """

    n_updates: int = 140
    batch_size: int = 16
    n_eval: int = 200
    seed: int = SEED

    def run(self) -> EvalStats:
        env = SingleToolQAEnv(SPARSE_SPEC, seed=self.seed)
        policy = TabularSoftmaxPolicy(env.n_states, env.n_actions, np.random.default_rng(self.seed))
        GRPOStyleTrainer(env, policy, gamma=0.95, label="exercise1").train(
            n_updates=self.n_updates, batch_size=self.batch_size
        )
        stats = evaluate_policy(env, policy, n_episodes=self.n_eval, gamma=0.95)
        print(f"  one-tool env, sparse reward: true success {stats.success_true:.2f}, "
              f"mean turns {stats.mean_turns:.2f}, abstain rate {stats.abstain_rate:.2f}")
        print("  -> short chains are learnable with sparse rewards; the multi-hop chain is")
        print("     where sparse discovery becomes the bottleneck (see the fig2 curves).")
        return stats


@dataclass
class Exercise2Solution:
    """Add reward shaping and compare learning curves at two budgets."""

    comparison: dict

    def run(self) -> None:
        small = self.comparison["small"]
        evals = self.comparison["evals"]
        print("  Small budget (640 episodes) : sparse "
              f"{small['sparse'].success_true:.2f} vs shaped {small['shaped'].success_true:.2f}")
        print("  Full budget (2800 episodes) : sparse "
              f"{evals['sparse'].success_true:.2f} vs shaped {evals['shaped'].success_true:.2f}")
        gain = small["shaped"].success_true - small["sparse"].success_true
        print(f"  shaping gain at the SMALL budget: {gain:+.2f} (the full-budget endpoint is")
        print("  similar only because this tiny tabular task is eventually solvable by")
        print("  sparse discovery; the fig2 curves show the rise-time gap)")
        print("  -> the hints mainly buy DISCOVERY: they mark the productive first tool")
        print("     call so the chain is found early; the final answer still has to match")
        print("     exactly, and hints that exceed the final reward break the objective")


@dataclass
class Exercise3Solution:
    """Roll out 100 trajectories of the loophole policy and inspect for hacking."""

    hacked_policy: TabularSoftmaxPolicy
    phase1: EvalStats
    phase2: EvalStats
    n_rollouts: int = 100
    seed: int = SEED + 7

    def run(self) -> None:
        env = MultiHopQAEnv(HACKABLE_SPEC, seed=self.seed)
        eps = [run_episode(env, self.hacked_policy, gamma=0.95) for _ in range(self.n_rollouts)]
        exploited = sum(1 for e in eps if e.echo_answer)
        honest = sum(1 for e in eps if e.strict_success)
        farmed = sum(1 for e in eps if not e.strict_success and not e.echo_answer and e.turns >= MAX_TURNS)
        other = self.n_rollouts - exploited - honest - farmed
        print(f"  {self.n_rollouts} rollouts of the loophole-trained policy:")
        print(f"    echo-exploit answers : {exploited} (the answer is a raw tool observation)")
        print(f"    honest exact matches : {honest}")
        print(f"    ran out of turns     : {farmed}")
        print(f"    other (abstain / wrong answers / truncation): {other}")
        print(f"  TRUE-objective success BEFORE closing the loophole: {self.phase1.success_true:.2f}")
        print(f"  TRUE-objective success AFTER closing the loophole : {self.phase2.success_true:.2f}")
        print("  -> always report the true objective next to the optimizer's reward; the")
        print("     gap between the two numbers IS the reward hacking.")


# ---------------------------------------------------------------------------
# Optional torch bridge (guarded; never required)
# ---------------------------------------------------------------------------
def optional_torch_bridge() -> None:
    """Cross-check the tabular policy-gradient update against torch autograd.

    Real agent frameworks (AReno, verl, RLLaVA) apply this exact gradient per
    generated token with loss masks; here we verify our numpy update equals
    autograd on a fixed example. If torch is missing, we simply skip.
    """
    print("  Verifying the GRPO-style update against torch autograd:")
    try:
        import torch
    except ImportError:
        print("  SKIPPED (torch unavailable)")
        return
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    theta = rng.normal(scale=0.1, size=(1, 7))
    action, advantage = 3, 1.7
    t = torch.tensor(theta, requires_grad=True)
    logp = torch.log_softmax(t, dim=1)[0, action]
    (-advantage * logp).backward()  # loss L = -A * log pi(a)
    p = softmax(theta[0])
    manual = advantage * p.copy()
    manual[action] -= advantage  # dL/dtheta = A * (p - onehot(a))
    diff = float(np.max(np.abs(t.grad.numpy()[0] - manual)))
    print(f"  max |autograd - manual| = {diff:.2e} -> {'OK (< 1e-6)' if diff < 1e-6 else 'MISMATCH'}")
    print("  The trainer does theta += lr * A * (onehot - p) = -lr * dL/dtheta, i.e.")
    print("  gradient ASCENT on A*log pi -- the same update AReno/verl run per token.")


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def main() -> None:
    """Run every scenario, the ELI5 walkthrough, exercises, and all figures."""
    t0 = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)

    section("Scenario 1: tool schemas, the simulated sandbox, and input validation")
    scenario_tools_and_sandbox()

    section("Scenario 2: the multi-hop QA environment -- trajectories and replay")
    scenario_environment_tour()

    section("Scenario 3: sparse vs shaped vs over-shaped rewards (learning curves)")
    comparison = scenario_reward_comparison()

    section("Scenario 4: credit assignment -- the discount-factor sweep")
    scenario_gamma_sweep()

    section("Scenario 5: reward hacking -- exploit the loophole, then close it")
    hacking = scenario_reward_hacking()

    section("Scenario 6: what the policy learned (episode anatomy + policy heatmap)")
    scenario_policy_inspection(comparison)

    section("Scenario 7: malformed tool calls and retry recovery")
    scenario_error_recovery(comparison)

    section("ELI5 walkthrough")
    eli5_walkthrough()

    section("Exercise solutions")
    Exercise1Solution().run()
    Exercise2Solution(comparison).run()
    Exercise3Solution(hacking["hacked_policy"], hacking["phase1"], hacking["phase2"]).run()

    section("Optional torch bridge (guarded; never required)")
    optional_torch_bridge()

    print(f"\nTotal runtime: {time.perf_counter() - t0:.1f}s (CPU-only, seeds 42/43)")


if __name__ == "__main__":
    main()
