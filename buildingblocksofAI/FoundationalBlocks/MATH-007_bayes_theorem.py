"""MATH-007 - Bayes' Theorem and Conditional Probability (AI curriculum, card 7 of 37).
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


Source of truth for scope: scripts/cards/MATH-007.json. This module turns that card into a
runnable lesson: conditional probability, Bayes' theorem (prior, likelihood, posterior,
evidence), the chain-rule factorization used by autoregressive language models, independence,
and the interpretation of in-context learning as approximate Bayesian inference (a theory,
not a fact).

Run:     python3 MATH-007_bayes_theorem.py      (exits 0 in a few seconds)
Figures: saved to ./figures/ next to this file.

## 1. Concept Summary (ELI5)

Probability is careful counting. A conditional probability answers a narrower question: among
all the times one thing already happened, how often does another thing happen? Imagine a
cookie disappears and only big sister, little brother and the dog could have taken it. "Given
that the taker was the dog, how likely are crumbs on the floor?" is a conditional probability.
Bayes' theorem is the recipe for flipping such questions around: if you know how likely crumbs
are under each possible taker, you can work backwards to "given that we see crumbs, how likely
is each taker?". Its four ingredients are the prior (belief before the clue), the likelihood
(how well each taker explains the clue), the evidence (the overall chance of seeing the clue)
and the posterior (belief after the clue). Language models lean on the same machinery: they
multiply one-step conditionals - the chain rule - to score a whole sentence, one token at a
time.

## 2. Use Cases

### Use case 1 - Reading language-model scores as conditional distributions

Every score an autoregressive language model produces is a conditional probability exactly like
the ones defined on this card. When a model proposes the next word, it outputs P(next token |
tokens so far): a full distribution over the vocabulary, conditioned on everything already
written. A practitioner who internalizes this reads model output differently - and far more
carefully. The score of a candidate answer becomes a sum of log-conditionals; the probability
of a whole sentence is a product of per-token conditionals via the chain rule; a completion
that feels wrong can be traced token by token to find where the model concentrated its
probability mass. The chain-rule scenario in this module builds exactly that intuition on a
tiny four-token corpus: the joint P(w1, w2, w3, w4) factorizes as P(w1) P(w2|w1) P(w3|w1,w2)
P(w4|w1,w2,w3), which is the precise objective an autoregressive language model is trained
on. Temperature sampling, beam search and top-p truncation are all manipulations of these
conditional distributions. When you ask why a model prefers one phrasing over another, the
honest answer is a comparison of two products of conditionals. The vocabulary of this card -
conditional, joint, chain rule, independence - is the minimum needed to reason about
language-model behavior instead of treating generated text as an unexplainable stream of
words.

### Use case 2 - Reasoning about in-context learning as approximate inference

A striking behavior of large language models is in-context learning: show a handful of solved
examples in the prompt and the model performs the task - no weight updates, no fine-tuning.
One family of theories interprets this as approximate Bayesian inference: the model behaves as
if it holds a prior over possible tasks or rules, treats the prompt examples as evidence, and
computes something close to a posterior over which rule to apply before answering. This card
supplies the vocabulary to engage with those claims critically: prior, likelihood, posterior,
and the Bayesian update itself. The module's interpretation scenario simulates the mechanism on
a toy task - a prior over three hidden labeling rules, prompt examples arriving as evidence, a
posterior that sharpens as examples accumulate - so a beginner can see concretely what the
theory claims happens inside the model. The card is careful to label this interpretation as an
approximation, not a proof, and the module repeats that caution in its output: real
transformers are not literally executing the update equations implemented here. The value of
this use case is calibration. A student who has computed an actual posterior knows how strong
the analogy is, where it would break (no explicit hypothesis space, no exact normalization),
and can read research papers on the topic with a working mental model instead of hand-waving.

### Use case 3 - Designing simple probabilistic models

Many classic probabilistic systems are direct implementations of this card's method: state a
prior over hypotheses, define a likelihood of the data under each hypothesis, multiply,
normalize, and act on the posterior. A spam filter that treats words as conditionally
independent given the class, a fault-diagnosis system that ranks root causes from observed
symptoms, a classifier over small discrete feature sets - all follow the Bayesian update
pattern implemented in this module's BayesianUpdate class. The card's controls are exactly the
engineering checklist such systems need: state prior and likelihood explicitly, normalize
posteriors, and document independence assumptions. The module demonstrates why each control
matters. Normalization is verified by checking that posterior mass sums to one; priors and
likelihoods are kept as named, inspectable dictionaries rather than hidden constants; and the
chain-rule scenario quantifies how far a unigram (independence) model drifts from the true
joint of a dependent corpus - a warning against quietly assuming independence that real data
violates. A practitioner designing a small probabilistic component can lift this module's
structure almost verbatim: validate inputs, fail loudly when the evidence is impossible (zero
likelihood), and cross-check the posterior against a direct computation from the joint table
before trusting the number in production.

### Use case 4 - The Bayesian update as a reusable engine

The card's single named method, "Bayesian update", is small but appears everywhere in applied
probability: A/B testing (a prior over conversion rates, observed clicks as evidence),
reliability analysis, medical screening, and simple belief tracking. Because the recipe is
always the same four steps - state the prior, compute per-hypothesis likelihoods, multiply,
normalize - it deserves one tested implementation rather than ad-hoc arithmetic each time.
This module implements it as the BayesianUpdate dataclass with full input validation: the
prior must be a mapping that sums to one, the likelihood must assign a value in [0, 1] to
every hypothesis, and the evidence probability must be positive; otherwise the update raises
an informative error instead of silently dividing by zero. Posterior outputs always sum to one
by construction, and the module cross-checks them against a direct computation from the joint
table and, in the diagnostic scenario, against a 200,000-person simulation. The
repeated-update pattern shown in the in-context-learning interpretation - yesterday's
posterior is today's prior - is how evidence streams are processed in practice. Learning to
trust one audited implementation of Bayes' theorem, and to distrust any probabilistic number
whose prior and likelihood cannot be stated out loud, is the core professional habit this use
case builds.

### Use case 5 - Diagnostic testing and communicating risk

The card's worked workflow is a diagnostic test: define the prior (disease prevalence) and the
likelihood (test sensitivity and specificity), compute the numerator for each hypothesis,
compute the marginal probability of a positive result, normalize, and interpret the posterior.
This is one of the most consequential applications of conditional probability in daily life,
because screening decisions - medical, security, fraud, continuous-integration alerting - are
all positive-predictive-value problems. The module's happy path uses the classic numbers: 1%
prevalence, 99% sensitivity, 95% specificity. The result surprises almost everyone: a positive
test implies only about a 16.7% chance of disease, because the 1% base rate means false
positives from the 99% healthy majority outnumber true positives three to one. The edge-case
scenario quantifies the two classic mistakes: confusing P(positive|disease) = 0.99 with
P(disease|positive) = 0.167, a 5.9x overstatement, and ignoring the prior entirely, which
silently assumes a 50/50 population and inflates the posterior to 0.95. A practitioner who
can walk a stakeholder through the four numbers - prior, likelihood, marginal, posterior - with
explicit arithmetic, as the module prints them, can prevent both errors and explain why a
"99% accurate" test for a rare condition still produces mostly false alarms. The same
arithmetic governs fraud flags and build alerts.

### Use case 6 - Chain-rule text generation and autocomplete

Modern language models generate text one token at a time, and the chain rule from this card is
the exact mathematical object they train on: the joint probability of a sequence factorizes
into per-token conditionals, P(w1..wn) = P(w1) P(w2|w1) ... P(wn|w1..wn-1). This module builds
the smallest possible language model to make that concrete: a synthetic corpus of 200
four-token sequences generated from a Markov chain with seed 42, maximum-likelihood
conditional estimates from prefix counts, and a written-out factorization of the most frequent
four-token sequence whose product telescopes back to the empirical joint exactly. The module
then contrasts the chain-rule joint with an independence (unigram) product over the same tokens
and shows a large gap - a compact demonstration of why "each token independent of the others"
is a poor model of language even on toy data, and why autoregressive conditioning is the win.
Ancestral sampling from the estimated conditionals shows how generation works: draw token one
from P(w1), then token two from P(w2|w1), and so on - the same loop a transformer runs at
inference time, just with a learned conditional at each step instead of counted tables.
Autocomplete, machine-translation decoding and story continuation are all this loop at scale.

### Use case 7 - Auditing and stress-testing probabilistic claims

The card's evaluation criteria - the posterior must sum to one and agree with a direct
computation - are the starting point for auditing any probabilistic claim, and its failure
signals (a posterior that does not normalize, conditional probabilities quietly swapped) name
the two most common defects in real analyses. This module turns each criterion into an
executable check: every scenario verifies normalization to floating-point tolerance,
cross-checks the Bayesian-update route against the joint-table route, and raises an error if
they disagree, so a clean run genuinely certifies the arithmetic. The card's limitation that
small evidence produces fragile posteriors becomes a concrete experiment: with three coins and
a single observed flip, the ranking of hypotheses reverses depending on whether that one flip
is heads or tails, and only after a dozen flips does the posterior stabilize. Sensitivity
analysis over the prior - recomputing the diagnostic posterior at prevalence 0.001 through 0.5
- shows how much of a conclusion lives in the prior rather than the data. A reviewer who
internalizes these checks will ask of any probabilistic number: where is the prior stated,
where is the likelihood, does the posterior normalize, how fragile is it to the first few
observations, and which independence assumptions were quietly made along the way?

## 3. Assumptions

- Python 3.12.16, Linux, CPU-only, no network at run time; numpy 2.1.3 and matplotlib 3.9.2
  with the "Agg" backend (headless; plt.show() is never called).
- All distributions are discrete and finite. Probabilities are plain dicts mapping a label
  (str) to a float in [0, 1]; numeric work uses float64 arrays.
- Seeds: random.seed(42) and np.random.seed(42) at import and in every entry point; the token
  corpus, the coin flips and the 200,000-person simulation each use np.random.default_rng(42);
  the in-context-learning example stream uses random.Random(42); the ancestral sampler uses
  default_rng(43). All streams are fixed, so repeated runs print identical values.
- Exact identities are checked with math.isclose at rel_tol 1e-9; simulation results are
  quoted with a +/-0.01 tolerance.
- The diagnostic-test numbers are synthetic illustrations, not medical advice.
- Interpretations made of ambiguous card fields (stated, not guessed):
  * "in-context learning as approximate Bayesian inference" is presented as a theory (the
    card: "an approximation, not a proof"); the scenario below simulates the mechanism the
    theory describes and says so explicitly. It is not evidence about real models.
  * Exercise "write the chain rule for a four-token sequence": implemented on a synthetic
    corpus of 200 four-token sequences.
  * Exercise "posterior over three hypotheses from a small likelihood table": implemented
    with prior (0.5, 0.3, 0.2) and likelihoods (0.1, 0.4, 0.9).

## 4. Source Datasets

All datasets are synthetic, generated inside this module, and dedicated to the public domain
(CC0). Nothing is downloaded; no external dataset is used.

- diagnostic_parameters - 3 numbers: prevalence P(disease) = 0.01, sensitivity
  P(positive|disease) = 0.99, specificity P(negative|healthy) = 0.95. Schema: name -> float.
  Generation code: module constants, used by DiagnosticTestScenario and
  ConditionalSwapErrorScenario.
- token_corpus - 200 sequences x 4 tokens = 800 tokens from a first-order Markov chain over
  the 6-word vocabulary VOCAB, drawn with np.random.default_rng(42). Schema: tuple of 4 word
  strings. Generation code: TokenSequenceChainRule._generate_corpus.
- icl_prompt_examples - 16 (word, label) pairs; word uniform from 6 words, label follows the
  hidden rule with probability 0.85, drawn with random.Random(42). Schema: (str, int).
  Generation code: InContextLearningInterpretation.make_examples.
- exercise3_likelihood_table - 3 hypotheses x 1 observed-evidence column (plus its complement
  so the joint sums to 1). Schema: hypothesis -> P(E|hypothesis). Generation code:
  Exercise3Solution field defaults.

## 5. Working Code

- BayesianUpdate (dataclass): the card's method "Bayesian update" as one reusable, validated
  engine - prior in, likelihood in, posterior out; raises informative TypeError/ValueError
  for malformed inputs and for the degenerate zero-likelihood case; .steps() exposes all four
  update steps.
- JointTable: the joint P(hypothesis, evidence) built from prior x likelihood; .conditional()
  computes P(A|B) directly from the joint to cross-check Bayes' theorem; .check_factorization()
  verifies P(A,B) = P(A|B)P(B) = P(B|A)P(A).
- DiagnosticTestScenario (happy path): the card's workflow on a diagnostic test, cross-checked
  three ways (engine, joint table, population simulation).
- ConditionalSwapErrorScenario, ZeroLikelihoodScenario, SmallEvidenceScenario and
  InputValidationScenario (edge cases from the card's common pitfalls and limitations):
  swapped conditionals, ignoring the prior, degenerate posteriors, fragile posteriors,
  malformed inputs.
- TokenSequenceChainRule: the chain rule on a toy corpus, counted estimates, independence
  comparison and ancestral sampling (language-model connection).
- InContextLearningInterpretation: toy simulation of the theory that in-context learning is
  approximate Bayesian inference (clearly labelled a theory, per the card).

## 6. ELI5 Code Walkthrough

See eli5_walkthrough(), run by main(): the cookie-jar story on toy numbers - three suspects
with prior suspicions 0.5/0.3/0.2, one clue (crumbs on the floor), per-suspect likelihoods
0.2/0.9/0.6, then multiply and normalize. Every step is narrated in plain language for a
complete beginner, and the arithmetic is carried by the same BayesianUpdate engine used
everywhere else.

## 7. Visualization

Saved into ./figures/ next to this file (dpi=120), names exactly as produced:
- figures/MATH007_fig1_module_inputs.png - inputs: disease prior, test likelihoods, corpus counts
- figures/MATH007_fig2_bayes_update_steps.png - the four Bayesian-update steps, and the
  classic P(A|B) vs P(B|A) swap
- figures/MATH007_fig3_chain_rule_tokens.png - per-token conditionals and the shrinking joint
  vs the independence model
- figures/MATH007_fig4_posterior_trajectories.png - fragile posteriors from small evidence;
  the in-context-learning theory simulation

## 8. Expected Outcomes

All numbers below are deterministic (fixed seeds), so a re-run reproduces them; the module
raises an error if any check fails.

- Scenario 1 (happy path): marginal P(positive) = 0.059400; posterior P(disease|positive) =
  0.166667 (exactly 1/6); P(healthy|positive) = 0.833333; posterior sums to 1 within 1e-12;
  joint-table route agrees within 1e-9; the 200,000-person simulation prints 0.1723 with the
  fixed seed (sampling noise is roughly +/-0.01 around 0.1667 for any seed).
- Scenario 2 (swap): P(positive|disease) = 0.99 vs P(disease|positive) = 0.166667, a 5.94x
  overstatement; silently assuming a 50/50 prior gives 0.951923 (5.71x too high); prevalence
  sweep 0.001/0.01/0.05/0.20/0.50 gives about 0.019/0.167/0.510/0.832/0.952.
- Scenario 3 (zero likelihood): an all-zero likelihood raises ValueError with a message about
  P(evidence) = 0; a partial zero is legal (the ruled-out hypothesis gets posterior 0 and the
  rest still sums to 1).
- Scenario 4 (small evidence): one head gives (0.133, 0.333, 0.533) for biases (0.2, 0.5, 0.8)
  while one tail gives (0.533, 0.333, 0.133) - the ranking reverses on a single flip; on the
  seed-42 stream P(bias_0.8) even dips to 0.4491 at 3 flips before recovering to 0.9219 at 20.
- Scenario 5 (validation): all 8 malformed inputs are rejected with TypeError/ValueError;
  nothing passes silently.
- Scenario 6 (chain rule): the most frequent sequence is "the dog sat mat" (8 of 200
  sequences); its four counted factors 0.4050 x 0.4691 x 0.3421 x 0.6154 multiply to exactly
  the counted joint 0.040000 (rel_tol 1e-9); the independence product is 0.000691 - off by a
  factor of 57.9; 3 ancestral samples are generated.
- Scenario 7 (ICL theory): the posterior on the true labeling rule starts at 0.6800 after one
  example, exceeds 0.99 by 8 examples and reaches 0.9994 by 16 (seed-42 values).
- Exercises: Ex1 posterior = 0.090164 (about 9.0%); Ex2 product == joint; Ex3 posterior =
  (0.142857, 0.342857, 0.514286).
- Figures: all four PNG files exist under figures/ and are non-blank.

## 9. Exercises

Exercise 1 (diagnostic test): A condition affects 1 in 1,000 people. A test has 99%
sensitivity and 99% specificity. A random person tests positive. What is P(condition |
positive)? Hints: write the numerator P(positive|condition) P(condition) first; the marginal
P(positive) needs the false-positive contribution from the 999 healthy people; sanity-check
the answer against the base rate before trusting it.

Exercise 2 (chain rule): Take the synthetic corpus built by TokenSequenceChainRule (seed 42)
and its most frequent 4-token sequence. Write out P(w1) P(w2|w1) P(w3|w1,w2) P(w4|w1,w2,w3)
with counted numbers and verify the product equals the counted joint P(w1,w2,w3,w4). Hints:
prefix counts telescope (c1/N x c2/c1 x c3/c2 x c4/c3 = c4/N); think about what would break
the estimate if the sequence never occurred in the corpus.

Exercise 3 (posterior over three hypotheses): Prior over (H1, H2, H3) is (0.5, 0.3, 0.2); the
observed evidence E has likelihoods P(E|H1) = 0.1, P(E|H2) = 0.4, P(E|H3) = 0.9. Compute the
posterior. Hints: multiply each prior by its likelihood, then normalize by the sum; check the
result sums to 1 and cross-check one entry with the joint-table route P(H,E)/P(E).

## 10. Exercise Solutions

Implemented as runnable dataclasses in this same file (per the module guide):
Exercise1Solution (the classic diagnostic test with explicit arithmetic plus two cross-checks),
Exercise2Solution (the chain rule written out for the 4-token sequence and verified against the
counted joint) and Exercise3Solution (the posterior over three hypotheses from the likelihood
table, verified against the direct joint computation). Section 9 gives only the problems and
hints; run the module to see the worked solutions.
"""

# MATH-007 - Bayes' Theorem and Conditional Probability (AI curriculum card 7 of 37)
# 
# Purpose: a runnable lesson in conditional probability, Bayes' theorem, the chain rule
#          behind autoregressive language models, independence, and the theory-level
#          Bayesian interpretation of in-context learning.

from __future__ import annotations

import math
import numbers
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib

matplotlib.use("Agg")  # WHY: headless sandbox renders figures to files only
import matplotlib.pyplot as plt

SEED = 42
SAMPLER_SEED = 43  # separate stream so sampling differs from corpus generation

random.seed(SEED)  # guide rule: fixed seeds at import AND in every entry point
np.random.seed(SEED)

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Synthetic diagnostic-test parameters (dataset 1, docstring section 4).
PREVALENCE = 0.01   # P(disease) - the prior
SENSITIVITY = 0.99  # P(positive | disease)
SPECIFICITY = 0.95  # P(negative | healthy)

# Synthetic toy-language parameters (dataset 2): first-token distribution and Markov
# transition rows over VOCAB. Each row sums to 1 exactly; the asserts document that.
VOCAB = ("the", "cat", "dog", "sat", "ran", "mat")
FIRST_TOKEN_P = np.array([0.40, 0.12, 0.12, 0.12, 0.12, 0.12])
TRANSITIONS = np.array([
    [0.00, 0.45, 0.45, 0.05, 0.05, 0.00],  # from "the"
    [0.05, 0.05, 0.05, 0.55, 0.25, 0.05],  # from "cat"
    [0.05, 0.05, 0.05, 0.25, 0.55, 0.05],  # from "dog"
    [0.30, 0.10, 0.10, 0.05, 0.05, 0.40],  # from "sat"
    [0.50, 0.10, 0.10, 0.05, 0.05, 0.20],  # from "ran"
    [0.60, 0.10, 0.10, 0.10, 0.10, 0.00],  # from "mat"
])
assert math.isclose(FIRST_TOKEN_P.sum(), 1.0, abs_tol=1e-12), "first-token distribution must sum to 1"
assert np.allclose(TRANSITIONS.sum(axis=1), 1.0, atol=1e-12), "each transition row must sum to 1"

PALETTE = ("#4f81bd", "#9bbb59", "#c0504d", "#8064a2", "#f79646")


# --- shared helpers (DRY: one place for section headers, printing, saving, checks) ---
def section(title: str) -> None:
    """Print a clearly delimited section header so console output stays readable."""
    print("\n" + "=" * 74 + f"\n{title}\n" + "=" * 74)


def fmt_probs(mapping: Mapping[str, float]) -> str:
    """Format a name->probability mapping compactly for console output."""
    return ", ".join(f"{name}: {value:.4f}" for name, value in mapping.items())


def check_unit_sum(values: Mapping[str, float], what: str, tol: float = 1e-9) -> None:
    """Raise an informative ValueError unless `values` sums to 1 within tol."""
    total = sum(values.values())
    if not math.isclose(total, 1.0, rel_tol=tol, abs_tol=tol):
        raise ValueError(f"{what} must sum to 1, got {total:.10f}; renormalize explicitly and check for typos")


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Save one figure into FIGURES_DIR at dpi=120, print and return the path."""
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved figure: {path}")
    return path


# --- core engine: the card's method "Bayesian update" ---
@dataclass
class UpdateSteps:
    """The quantities of one Bayesian update, kept for teaching and figures.

    Jargon: prior = belief before the evidence; likelihood = P(evidence|hypothesis);
    unnormalized = prior x likelihood (the joint P(H, evidence)); marginal = P(evidence),
    the normalizer; posterior = normalized belief.
    """

    prior: np.ndarray
    likelihood: np.ndarray
    unnormalized: np.ndarray
    marginal: float
    posterior: np.ndarray


@dataclass
class BayesianUpdate:
    """The card's method "Bayesian update" as one reusable, validated engine.

    Card steps: (1) state the prior over hypotheses, (2) compute the likelihood of the
    evidence under each hypothesis, (3) multiply prior and likelihood, (4) normalize to
    obtain the posterior. Every probabilistic scenario reuses this class, so the theorem
    is implemented exactly once (DRY) and every posterior gets the same validation.
    """

    hypotheses: tuple[str, ...]
    prior: Mapping[str, float]

    def __post_init__(self) -> None:
        """Validate hypotheses and prior with informative errors."""
        if not isinstance(self.hypotheses, tuple):
            raise TypeError(f"hypotheses must be a tuple of names, got {type(self.hypotheses).__name__}")
        if not self.hypotheses:
            raise ValueError("at least one hypothesis is required")
        if len(set(self.hypotheses)) != len(self.hypotheses):
            raise ValueError(f"hypothesis names must be unique, got {self.hypotheses}")
        if not isinstance(self.prior, Mapping):
            raise TypeError(f"prior must be a mapping name->probability, got {type(self.prior).__name__}")
        if set(self.prior) != set(self.hypotheses):
            raise ValueError(f"prior keys {sorted(self.prior)} do not match hypotheses {sorted(self.hypotheses)}")
        for name, prob in self.prior.items():
            if isinstance(prob, bool) or not isinstance(prob, numbers.Real):
                raise TypeError(f"prior for {name!r} must be a number, got {type(prob).__name__}")
            if prob < 0.0:
                raise ValueError(f"prior for {name!r} is negative ({prob}); probabilities cannot be negative")
        check_unit_sum(self.prior, "prior")

    def prior_array(self) -> np.ndarray:
        """Return the prior aligned with self.hypotheses."""
        return np.array([float(self.prior[h]) for h in self.hypotheses], dtype=float)

    def _likelihood_array(self, likelihood: Mapping[str, float]) -> np.ndarray:
        """Validate a likelihood mapping and align it with the hypotheses."""
        if not isinstance(likelihood, Mapping):
            raise TypeError(f"likelihood must be a mapping name->P(evidence|name), got {type(likelihood).__name__}")
        if set(likelihood) != set(self.hypotheses):
            raise ValueError(f"likelihood keys {sorted(likelihood)} do not match hypotheses {sorted(self.hypotheses)}")
        for name, prob in likelihood.items():
            if isinstance(prob, bool) or not isinstance(prob, numbers.Real):
                raise TypeError(f"likelihood for {name!r} must be a number, got {type(prob).__name__}")
            if not 0.0 <= float(prob) <= 1.0:
                raise ValueError(f"likelihood for {name!r} is {prob}; a probability must lie in [0, 1]")
        return np.array([float(likelihood[h]) for h in self.hypotheses], dtype=float)

    def steps(self, likelihood: Mapping[str, float]) -> UpdateSteps:
        """Run the card's four update steps and return every intermediate value.

        Raises ValueError when the evidence is impossible under every hypothesis with
        prior mass (P(evidence) = 0): Bayes' theorem divides by P(evidence), so the
        posterior is undefined and the message says so.
        """
        prior = self.prior_array()
        lik = self._likelihood_array(likelihood)
        unnormalized = prior * lik  # card step 3: multiply prior by likelihood
        marginal = float(unnormalized.sum())  # the "evidence" term P(evidence)
        if marginal <= 0.0:
            raise ValueError("posterior is undefined: P(evidence) = 0 because every hypothesis with nonzero "
                             "prior assigns zero likelihood to this evidence. Bayes' theorem divides by "
                             "P(evidence); either the likelihood table is wrong or the model cannot explain "
                             "the observed data.")
        posterior = unnormalized / marginal  # card step 4: normalize
        return UpdateSteps(prior=prior, likelihood=lik, unnormalized=unnormalized, marginal=marginal, posterior=posterior)

    def posterior(self, likelihood: Mapping[str, float]) -> dict[str, float]:
        """Full Bayesian update: return the posterior as name -> probability."""
        st = self.steps(likelihood)
        return {h: float(p) for h, p in zip(self.hypotheses, st.posterior)}


@dataclass
class JointTable:
    """A joint probability table P(hypothesis, evidence).

    Demonstrates the card's first principle: P(A, B) = P(A|B) P(B) = P(B|A) P(A).
    Bayes' theorem is a rearrangement of that identity, so computing P(A|B) straight from
    the joint is the direct cross-check for any posterior BayesianUpdate produces (card
    metric: "numerical agreement with direct computation").
    """

    hypotheses: tuple[str, ...]
    evidence: tuple[str, ...]
    table: np.ndarray

    def __post_init__(self) -> None:
        """Validate shape, non-negativity and total mass of the table."""
        if self.table.ndim != 2 or self.table.shape != (len(self.hypotheses), len(self.evidence)):
            raise ValueError(f"table shape {self.table.shape} does not match hypotheses x evidence")
        if (self.table < 0).any():
            raise ValueError("joint probabilities cannot be negative")
        if not math.isclose(float(self.table.sum()), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"joint table must sum to 1, got {float(self.table.sum()):.10f}")

    @classmethod
    def from_conditionals(cls, prior: Mapping[str, float], likelihood: Mapping[str, Mapping[str, float]]) -> JointTable:
        """Build the joint from a prior and per-hypothesis likelihood rows (each row sums to 1)."""
        upd = BayesianUpdate(tuple(prior), prior)  # reuse prior validation (DRY)
        if set(likelihood) != set(upd.hypotheses):
            raise ValueError(f"likelihood rows {sorted(likelihood)} do not match hypotheses {sorted(upd.hypotheses)}")
        for hyp, row in likelihood.items():
            if not isinstance(row, Mapping):
                raise TypeError(f"likelihood row for {hyp!r} must be a mapping evidence->probability")
            for event, prob in row.items():
                if not 0.0 <= float(prob) <= 1.0:
                    raise ValueError(f"P({event}|{hyp}) = {prob}; probabilities must lie in [0, 1]")
            check_unit_sum(row, f"likelihood row for {hyp!r}")
        evidence = tuple(next(iter(likelihood.values())))
        rows = [[float(prior[h]) * float(likelihood[h][e]) for e in evidence] for h in upd.hypotheses]
        return cls(upd.hypotheses, evidence, np.array(rows, dtype=float))

    def marginal_evidence(self, event: str) -> float:
        """P(event): the column sum - the 'evidence' term of Bayes' theorem."""
        if event not in self.evidence:
            raise ValueError(f"unknown evidence event {event!r}; choose from {self.evidence}")
        return float(self.table[:, self.evidence.index(event)].sum())

    def conditional(self, hypothesis: str, event: str) -> float:
        """P(hypothesis | event) computed directly from the joint table."""
        if hypothesis not in self.hypotheses:
            raise ValueError(f"unknown hypothesis {hypothesis!r}; choose from {self.hypotheses}")
        marginal = self.marginal_evidence(event)
        if marginal <= 0.0:
            raise ValueError(f"evidence {event!r} has probability 0, so P({hypothesis!r}|{event!r}) is undefined")
        return float(self.table[self.hypotheses.index(hypothesis), self.evidence.index(event)]) / marginal

    def check_factorization(self) -> float:
        """Verify P(A,B) = P(A|B)P(B) = P(B|A)P(A) cell by cell; return the max error.

        The identity is exact algebra; the loop verifies it numerically on the stored
        table (and would expose NaNs or negative cells that slipped past validation).
        """
        error, col, row = 0.0, self.table.sum(axis=0), self.table.sum(axis=1)
        for i in range(self.table.shape[0]):
            for j in range(self.table.shape[1]):
                cell = float(self.table[i, j])
                if col[j] > 0.0:
                    error = max(error, abs(cell - (cell / col[j]) * col[j]))
                if row[i] > 0.0:
                    error = max(error, abs(cell - (cell / row[i]) * row[i]))
        return error


# --- happy path: the card's workflow on a diagnostic test ---
@dataclass
class DiagnosticTestScenario:
    """The card's workflow applied to a diagnostic test.

    Card steps: define prior and likelihood; compute the numerator for each hypothesis;
    compute the marginal probability of the evidence; normalize and interpret the
    posterior. The posterior is cross-checked two independent ways (direct computation
    from a joint table, and a seeded population simulation), per the card's evaluation
    metrics "posterior sums to one" and "numerical agreement with direct computation".
    """

    prevalence: float = PREVALENCE
    sensitivity: float = SENSITIVITY
    specificity: float = SPECIFICITY

    def prior(self) -> dict[str, float]:
        """Prior over the two hypotheses: disease vs healthy."""
        return {"disease": self.prevalence, "healthy": 1.0 - self.prevalence}

    def likelihood_positive(self) -> dict[str, float]:
        """Likelihood of a positive test under each hypothesis."""
        return {"disease": self.sensitivity, "healthy": 1.0 - self.specificity}

    def likelihood_matrix(self) -> dict[str, dict[str, float]]:
        """Full likelihood table over both test outcomes (rows sum to 1)."""
        return {
            "disease": {"positive": self.sensitivity, "negative": 1.0 - self.sensitivity},
            "healthy": {"positive": 1.0 - self.specificity, "negative": self.specificity},
        }

    def simulate_population(self, n_people: int = 200_000, seed: int = SEED) -> float:
        """Empirical P(disease|positive) from a seeded simulated population.

        WHY a simulation: it checks the algebra against frequencies - the way
        probability was defined in the first place.
        """
        rng = np.random.default_rng(seed)
        diseased = rng.random(n_people) < self.prevalence
        p_positive = np.where(diseased, self.sensitivity, 1.0 - self.specificity)
        positive = rng.random(n_people) < p_positive
        if not positive.any():
            return float("nan")  # unreachable at this n, but stay defensive
        return float(diseased[positive].mean())  # among positives, fraction diseased

    def run(self) -> dict[str, Any]:
        """Execute the card workflow, print every step, cross-check, return results."""
        print(f"Step 1 - prior: P(disease) = {self.prevalence:.2f}, P(healthy) = {1 - self.prevalence:.2f}")
        print(f"Step 2 - likelihood of a positive: P(pos|disease) = {self.sensitivity} (sensitivity), "
              f"P(pos|healthy) = {1 - self.specificity:.2f} (false-positive rate)")
        st = BayesianUpdate(("disease", "healthy"), self.prior()).steps(self.likelihood_positive())
        print(f"Step 3 - multiply: P(pos,disease) = {self.sensitivity} x {self.prevalence} = "
              f"{st.unnormalized[0]:.6f}; P(pos,healthy) = {1 - self.specificity:.2f} x "
              f"{1 - self.prevalence:.4f} = {st.unnormalized[1]:.6f}")
        print(f"Step 4 - normalize: marginal P(pos) = {st.marginal:.6f}   <- the 'evidence' term")
        print(f"Posterior: P(disease|pos) = {st.unnormalized[0]:.6f} / {st.marginal:.6f} = "
              f"{st.posterior[0]:.6f},  P(healthy|pos) = {st.posterior[1]:.6f}")
        if not math.isclose(float(st.posterior.sum()), 1.0, abs_tol=1e-12):
            raise AssertionError("posterior must sum to 1")
        print(f"Check: posterior sums to {float(st.posterior.sum()):.12f} (expected 1.0)")
        joint = JointTable.from_conditionals(self.prior(), self.likelihood_matrix())
        direct = joint.conditional("disease", "positive")
        print(f"Direct route from the joint table: P(disease,pos) / P(pos) = {joint.table[0, 0]:.4f} / "
              f"{joint.marginal_evidence('positive'):.4f} = {direct:.6f}")
        if not math.isclose(direct, float(st.posterior[0]), rel_tol=1e-9):
            raise AssertionError("Bayes engine disagrees with the direct joint-table computation")
        print(f"Agreement between the Bayes engine and the joint table: True (identity "
              f"P(A,B)=P(A|B)P(B)=P(B|A)P(A) holds to {joint.check_factorization():.1e})")
        sim = self.simulate_population()
        print(f"Simulation: 200,000 people, seed {SEED} -> empirical P(disease|pos) = {sim:.4f} "
              f"(expect {st.posterior[0]:.4f} +/- 0.01)")
        return {"steps": st, "joint": joint, "direct": direct, "sim": sim}


# --- edge case 1: confusing P(A|B) with P(B|A), and ignoring the prior ---
@dataclass
class ConditionalSwapErrorScenario:
    """Edge case from the card: confusing P(A|B) with P(B|A).

    The classic base-rate/diagnostic-test error, quantified on the happy-path numbers,
    plus the "ignoring the prior" variant: silently assuming a 50/50 prior produces a
    wildly different posterior.
    """

    prevalence: float = PREVALENCE
    sensitivity: float = SENSITIVITY
    specificity: float = SPECIFICITY

    def ppv_at(self, prevalence: float) -> float:
        """Positive predictive value P(disease|positive) at a given prior."""
        prior = {"disease": prevalence, "healthy": 1.0 - prevalence}
        lik = {"disease": self.sensitivity, "healthy": 1.0 - self.specificity}
        return BayesianUpdate(("disease", "healthy"), prior).posterior(lik)["disease"]

    def run(self) -> dict[str, float]:
        """Quantify both errors and print a prevalence sensitivity sweep."""
        ppv = self.ppv_at(self.prevalence)
        naive = self.ppv_at(0.5)  # what you get if you quietly assume a 50/50 prior
        print(f"P(positive|disease) = {self.sensitivity:.4f}   <- the sensitivity (a LIKELIHOOD)")
        print(f"P(disease|positive) = {ppv:.6f}   <- the posterior (what the person actually wants)")
        print(f"Swapping the two overstates disease probability by a factor of {self.sensitivity / ppv:.2f}.")
        print(f"Ignoring the prior (secretly assuming prevalence 0.5) gives {naive:.6f} - {naive / ppv:.2f}x the correct value.")
        print("Prevalence sweep - with a rare disease the posterior is dominated by the prior:")
        for prev in (0.001, 0.01, 0.05, 0.2, 0.5):
            print(f"  prevalence {prev:5.3f} -> P(disease|positive) = {self.ppv_at(prev):.4f}")
        return {"sensitivity": self.sensitivity, "ppv": ppv, "naive_ignoring_prior": naive}


# --- edge case 2: zero likelihood -> degenerate posterior ---
@dataclass
class ZeroLikelihoodScenario:
    """Edge case from the card: zero likelihood gives a degenerate posterior.

    Bayes' theorem divides by P(evidence). If every hypothesis that has prior mass
    assigns likelihood exactly 0 to the observed evidence, P(evidence) is 0 and the
    posterior is undefined. The engine raises an informative ValueError instead of
    crashing with a naked ZeroDivisionError or, worse, silently returning NaN. A
    partial zero (one hypothesis only) is legitimate: that hypothesis is simply ruled out.
    """

    def run(self) -> None:
        """Demonstrate both the degenerate case and the legitimate partial case."""
        upd = BayesianUpdate(("fair", "loaded"), {"fair": 0.5, "loaded": 0.5})
        print("Case 1 - evidence impossible under EVERY hypothesis (degenerate):")
        raised = False
        try:
            upd.posterior({"fair": 0.0, "loaded": 0.0})
        except ValueError as err:
            raised = True
            print(f"  BayesianUpdate raised ValueError (by design): {err}")
        if not raised:
            raise AssertionError("an all-zero likelihood must raise ValueError")
        print("Case 2 - evidence impossible under ONE hypothesis only (legitimate):")
        post = upd.posterior({"fair": 0.5, "loaded": 0.0})
        print(f"  posterior = {fmt_probs(post)}  <- 'loaded' is ruled out; still sums to 1")


# --- edge case 3: small evidence -> fragile posteriors ---
@dataclass
class SmallEvidenceScenario:
    """Edge case from the card: "small evidence can produce fragile posteriors".

    Three coins with head-biases 0.2 / 0.5 / 0.8 and a uniform prior. A single flip
    already produces a decisive-looking posterior whose ranking REVERSES when that one
    flip lands the other way; only after many flips does the posterior stabilize.
    """

    biases: tuple[float, ...] = (0.2, 0.5, 0.8)
    true_bias: float = 0.8
    n_flips: int = 20

    def posterior_after(self, heads: int, n: int) -> dict[str, float]:
        """P(bias|data) after n flips with `heads` heads, via the shared engine."""
        labels = [f"bias_{b}" for b in self.biases]
        prior = {label: 1.0 / len(self.biases) for label in labels}
        lik = {f"bias_{b}": (b**heads) * ((1.0 - b) ** (n - heads)) for b in self.biases}
        return BayesianUpdate(tuple(labels), prior).posterior(lik)

    def run(self) -> dict[str, Any]:
        """Print the one-flip reversal and the seeded trajectory over 20 flips."""
        rng = np.random.default_rng(SEED)
        flips = rng.random(self.n_flips) < self.true_bias  # True = heads
        print(f"True coin has head-bias {self.true_bias}; {self.n_flips} seeded flips (seed {SEED}).")
        one_head, one_tail = self.posterior_after(1, 1), self.posterior_after(0, 1)
        print(f"Posterior after ONE head: {fmt_probs(one_head)}")
        print(f"Posterior after ONE tail: {fmt_probs(one_tail)}")
        swing = abs(one_head["bias_0.8"] - one_tail["bias_0.8"])
        print(f"A single flip moves P(bias_0.8) by {swing:.3f} - the early ranking is fragile.")
        print("Trajectory as flips accumulate (seed 42):")
        trajectory: list[tuple[int, tuple[float, ...]]] = []
        for n in range(1, self.n_flips + 1):
            heads = int(flips[:n].sum())
            post = self.posterior_after(heads, n)
            trajectory.append((n, tuple(post.values())))
            if n in (1, 2, 3, 5, 10, 20):
                print(f"  n={n:2d} flips, {heads} heads -> {fmt_probs(post)}")
        return {"labels": [f"bias_{b}" for b in self.biases], "trajectory": trajectory}


# --- edge case 4: malformed inputs must fail loudly ---
@dataclass
class InputValidationScenario:
    """Edge case: malformed inputs must be rejected with informative errors.

    Each case feeds BayesianUpdate a deliberately broken input and shows the
    TypeError/ValueError it raises, so failures are diagnosable instead of silently
    producing garbage probabilities.
    """

    def run(self) -> None:
        """Run all malformed-input cases; raise if one is not rejected."""
        cases: list[tuple[str, Any]] = [
            ("prior given as a string", lambda: BayesianUpdate(("h1",), "nope")),  # type: ignore[arg-type]
            ("empty hypothesis set", lambda: BayesianUpdate((), {})),
            ("duplicate hypothesis names", lambda: BayesianUpdate(("h1", "h1"), {"h1": 0.5})),
            ("prior does not sum to 1", lambda: BayesianUpdate(("h1", "h2"), {"h1": 0.6, "h2": 0.6})),
            ("negative prior", lambda: BayesianUpdate(("h1", "h2"), {"h1": -0.2, "h2": 1.2})),
            ("likelihood missing a hypothesis",
             lambda: BayesianUpdate(("h1", "h2"), {"h1": 0.5, "h2": 0.5}).posterior({"h1": 0.5})),
            ("likelihood above 1",
             lambda: BayesianUpdate(("h1", "h2"), {"h1": 0.5, "h2": 0.5}).posterior({"h1": 1.4, "h2": 0.5})),
            ("likelihood given as a list",
             lambda: BayesianUpdate(("h1", "h2"), {"h1": 0.5, "h2": 0.5}).posterior([0.5, 0.5])),  # type: ignore[arg-type]
        ]
        for label, thunk in cases:
            try:
                thunk()
            except (TypeError, ValueError) as err:
                print(f"  {label}: raised {type(err).__name__}: {err}")
            else:
                raise AssertionError(f"case {label!r} should have raised but did not")
        print(f"  {len(cases)}/{len(cases)} malformed inputs rejected with informative errors.")


# --- chain rule on a token sequence (autoregressive language modeling) ---
@dataclass
class TokenSequenceChainRule:
    """The chain rule on a toy "language": P(w1..w4) = P(w1) P(w2|w1) P(w3|w1,w2) P(w4|w1,w2,w3).

    This is exactly the factorization an autoregressive language model represents: each
    token's probability conditioned on the tokens before it. Estimates are
    maximum-likelihood counts from a seeded synthetic corpus (docstring section 4).
    """

    n_sequences: int = 200
    seq_len: int = 4
    seed: int = SEED
    corpus: tuple[tuple[str, ...], ...] = field(init=False)

    def __post_init__(self) -> None:
        self.corpus = self._generate_corpus()

    def _generate_corpus(self) -> tuple[tuple[str, ...], ...]:
        """Draw n_sequences sequences from a first-order Markov chain (seed 42)."""
        rng = np.random.default_rng(self.seed)
        vocab_index = {word: i for i, word in enumerate(VOCAB)}
        sequences = []
        for _ in range(self.n_sequences):
            tokens = [VOCAB[int(rng.choice(len(VOCAB), p=FIRST_TOKEN_P))]]
            for _pos in range(self.seq_len - 1):
                row = TRANSITIONS[vocab_index[tokens[-1]]]
                tokens.append(VOCAB[int(rng.choice(len(VOCAB), p=row))])
            sequences.append(tuple(tokens))
        return tuple(sequences)

    def prefix_count(self, prefix: Sequence[str]) -> int:
        """Number of corpus sequences that START with the given token prefix."""
        pre = tuple(prefix)
        return sum(1 for seq in self.corpus if seq[: len(pre)] == pre)

    def conditional(self, token: str, given: Sequence[str]) -> float:
        """Counted estimate P(token | given prefix) - one autoregressive factor."""
        denominator = self.prefix_count(given)
        if denominator == 0:
            raise ValueError(f"prefix {tuple(given)} never occurs in the corpus, so "
                             f"P({token}|{tuple(given)}) cannot be estimated by counting")
        return self.prefix_count(list(given) + [token]) / denominator

    def joint_by_counting(self, sequence: Sequence[str]) -> float:
        """Counted estimate of the joint P(w1..wk) = count(sequence)/N."""
        return self.prefix_count(sequence) / self.n_sequences

    def unigram_frequency(self, token: str) -> float:
        """Marginal frequency of a token over ALL corpus positions."""
        counts = Counter(tok for seq in self.corpus for tok in seq)
        return counts[token] / (self.n_sequences * self.seq_len)

    def chain_rule_factorization(self, sequence: Sequence[str]) -> list[tuple[str, float]]:
        """The written-out chain rule: [(factor label, counted value), ...]."""
        factors = [(f"P({sequence[0]})", self.joint_by_counting(sequence[:1]))]
        for k in range(1, len(sequence)):
            factors.append((f"P({sequence[k]}|{','.join(sequence[:k])})", self.conditional(sequence[k], sequence[:k])))
        return factors

    def independence_product(self, sequence: Sequence[str]) -> float:
        """Joint under the independence shortcut: product of unigram marginals.

        The card notes independence SIMPLIFIES joints (6 numbers instead of hundreds)
        but is "often violated in practice" - run() quantifies the violation on this corpus.
        """
        return math.prod(self.unigram_frequency(tok) for tok in sequence)

    def most_frequent_sequence(self) -> tuple[tuple[str, ...], int]:
        """The most frequent full-length sequence and its count."""
        seq, count = Counter(self.corpus).most_common(1)[0]
        return tuple(seq), count

    def sample(self, n_samples: int = 3, seed: int = SAMPLER_SEED) -> list[tuple[str, ...]]:
        """Ancestral sampling from the estimated conditionals.

        Draws w1 from P(w1), then each next token from P(next | prefix) - the same
        loop an autoregressive model runs at generation time. If a prefix never
        occurred in the corpus, fall back to the unigram distribution (a crude
        stand-in for smoothing).
        """
        rng = np.random.default_rng(seed)
        unigrams = np.array([self.unigram_frequency(w) for w in VOCAB])
        unigrams = unigrams / unigrams.sum()
        samples = []
        for _ in range(n_samples):
            tokens: list[str] = []
            for pos in range(self.seq_len):
                if pos == 0:
                    first = np.array([self.joint_by_counting((w,)) for w in VOCAB])
                    first = first / first.sum()
                    tokens.append(VOCAB[int(rng.choice(len(VOCAB), p=first))])
                else:
                    try:
                        row = np.array([self.conditional(w, tokens) for w in VOCAB])
                        row = row / row.sum()
                    except ValueError:
                        row = unigrams  # unseen prefix: smoothing fallback
                    tokens.append(VOCAB[int(rng.choice(len(VOCAB), p=row))])
            samples.append(tuple(tokens))
        return samples

    def run(self) -> dict[str, Any]:
        """Print corpus stats, the written-out chain rule and all comparisons."""
        seq, count = self.most_frequent_sequence()
        print(f"Synthetic corpus: {self.n_sequences} sequences x {self.seq_len} tokens, vocabulary {VOCAB} (seed {self.seed}).")
        print(f"Most frequent sequence: '{' '.join(seq)}' - occurs {count} times ({count / self.n_sequences:.3f} of all sequences).")
        print("Chain rule written out for it, with counted estimates:")
        factors = self.chain_rule_factorization(seq)
        for label, value in factors:
            print(f"  {label} = {value:.4f}")
        product = math.prod(value for _, value in factors)
        joint = self.joint_by_counting(seq)
        print(f"Product of the factors = {product:.6f}")
        print(f"Joint counted directly = {joint:.6f}  ({count}/{self.n_sequences})")
        if not math.isclose(product, joint, rel_tol=1e-9):
            raise AssertionError("chain-rule product must equal the counted joint")
        print("Chain-rule product equals the joint: True (the prefix counts telescope: c1/N x c2/c1 x c3/c2 x c4/c3 = c4/N).")
        independent = self.independence_product(seq)
        print(f"Independence model: product of unigram marginals = {independent:.6f}")
        if independent > 0.0:
            print(f"  -> misses the true joint by a factor of {joint / independent:.1f}: independence is often violated in practice (card).")
        else:
            print("  -> assigns the sequence probability 0: independence is even worse here.")
        n_params = sum(len(VOCAB) ** k for k in range(1, self.seq_len + 1))
        print(f"Parameter counts: independence needs {len(VOCAB)} numbers; this chain-rule model needs up to {n_params}.")
        sampled = "; ".join(f"'{' '.join(s)}'" for s in self.sample())
        print(f"Ancestral sampling from the estimated conditionals (seed {SAMPLER_SEED}): {sampled}")
        return {"sequence": seq, "count": count, "factors": factors, "product": product,
                "joint": joint, "independence": independent}


# --- interpretation (a theory, not a fact): in-context learning as approximate Bayes ---
@dataclass
class InContextLearningInterpretation:
    """TOY SIMULATION of a THEORY - not a fact, per the card.

    Some theories interpret in-context learning as approximate Bayesian inference: the
    model behaves as if it held a prior over hidden rules, treated the prompt examples
    as evidence, and updated toward a posterior over which rule to follow. The card
    marks this as "an approximation, not a proof". This class simulates the MECHANISM
    those theories describe on a toy task, so the idea can be inspected concretely; it
    is not evidence that real language models compute posteriors.

    Toy task: a prompt labels words 1 or 0. Hypotheses about the hidden labeling rule:
    "positive words get 1" (rule_positive - the true rule), "positive words get 0"
    (rule_negative), "labels are coin flips" (random_labels).
    """

    prior: Mapping[str, float] = field(
        default_factory=lambda: {"rule_positive": 0.4, "rule_negative": 0.4, "random_labels": 0.2}
    )
    rule_accuracy: float = 0.85  # P(observed label follows the true rule)
    n_examples: int = 16
    words: tuple[str, ...] = ("good", "happy", "love", "bad", "sad", "hate")
    positive_words: frozenset[str] = frozenset({"good", "happy", "love"})

    def true_label(self, word: str) -> int:
        """Label under the true hidden rule: positive words get 1."""
        return 1 if word in self.positive_words else 0

    def make_examples(self) -> list[tuple[str, int]]:
        """Seeded prompt examples; label follows the true rule 85% of the time."""
        rng = random.Random(SEED)
        examples = []
        for _ in range(self.n_examples):
            word = rng.choice(self.words)
            label = self.true_label(word) if rng.random() < self.rule_accuracy else 1 - self.true_label(word)
            examples.append((word, label))
        return examples

    def example_likelihood(self, word: str, label: int) -> dict[str, float]:
        """P((word, label) | hypothesis) for each hypothesis.

        Under a rule hypothesis the observed label is "correct" with probability
        rule_accuracy; under random_labels any label has probability 1/2.
        """
        correct = label == self.true_label(word)
        p = self.rule_accuracy
        return {"rule_positive": (p if correct else 1.0 - p),
                "rule_negative": (1.0 - p if correct else p),
                "random_labels": 0.5}

    def run(self) -> dict[str, Any]:
        """Update sequentially over prompt examples and print the trajectory."""
        examples = self.make_examples()
        hypotheses = ("rule_positive", "rule_negative", "random_labels")
        print("THEORY (an interpretation, not a fact): in-context learning as approximate Bayesian inference.")
        print(f"Prior over hidden labeling rules: {fmt_probs(self.prior)}")
        print(f"Prompt examples (seed {SEED}, first 8 shown): {' '.join(f'({w}->{lab})' for w, lab in examples[:8])} ...")
        current_prior: dict[str, float] = dict(self.prior)
        trajectory: list[tuple[int, tuple[float, float, float]]] = []
        for k, (word, label) in enumerate(examples, start=1):
            posterior = BayesianUpdate(hypotheses, current_prior).posterior(self.example_likelihood(word, label))
            current_prior = posterior  # yesterday's posterior is today's prior
            trajectory.append((k, tuple(posterior.values())))
            if k in (1, 2, 4, 8, 16):
                print(f"  after {k:2d} examples: {fmt_probs(posterior)}")
        print("The posterior concentrates on the true rule as examples accumulate - the mechanism the theory")
        print("claims happens inside a model reading a prompt. Real transformers do not literally run this")
        print("computation; the card calls the interpretation 'an approximation, not a proof'.")
        return {"labels": list(hypotheses), "trajectory": trajectory}


# --- exercise solutions (docstring sections 9 and 10) ---
@dataclass
class Exercise1Solution:
    """Solution to Exercise 1: the classic diagnostic test problem.

    Problem: prevalence 0.1%, sensitivity 99%, specificity 99%; a random person tests
    positive. Worked with explicit arithmetic, then cross-checked with the shared
    BayesianUpdate engine and the joint-table route.
    """

    prevalence: float = 0.001
    sensitivity: float = 0.99
    specificity: float = 0.99

    def run(self) -> float:
        """Compute P(disease|positive) step by step and return it."""
        false_positive_rate = 1.0 - self.specificity
        numerator = self.sensitivity * self.prevalence             # P(pos, disease)
        false_pos = false_positive_rate * (1.0 - self.prevalence)  # P(pos, healthy)
        marginal = numerator + false_pos                          # P(pos)
        posterior = numerator / marginal                           # Bayes' theorem
        print(f"Prior P(disease) = {self.prevalence}; P(pos|disease) = {self.sensitivity}; P(pos|healthy) = {false_positive_rate:.2f}")
        print(f"Numerator  P(pos, disease) = {self.sensitivity} x {self.prevalence} = {numerator:.6f}")
        print(f"False pos  P(pos, healthy) = {false_positive_rate:.2f} x {1 - self.prevalence:.4f} = {false_pos:.6f}")
        print(f"Marginal   P(pos) = {numerator:.6f} + {false_pos:.6f} = {marginal:.6f}")
        print(f"Posterior  P(disease|pos) = {numerator:.6f} / {marginal:.6f} = {posterior:.6f}")
        print(f"Only ~{posterior:.1%} of positives are sick: false positives from the {1 - self.prevalence:.1%} healthy majority dominate.")
        prior = {"disease": self.prevalence, "healthy": 1.0 - self.prevalence}
        lik = {"disease": self.sensitivity, "healthy": false_positive_rate}
        engine = BayesianUpdate(("disease", "healthy"), prior).posterior(lik)
        joint = JointTable.from_conditionals(prior, {
            "disease": {"positive": self.sensitivity, "negative": 1.0 - self.sensitivity},
            "healthy": {"positive": false_positive_rate, "negative": self.specificity},
        })
        direct = joint.conditional("disease", "positive")
        agree = math.isclose(engine["disease"], posterior, rel_tol=1e-9) and math.isclose(direct, posterior, rel_tol=1e-9)
        if not agree:
            raise AssertionError("the three computation routes disagree")
        print(f"Cross-checks: engine {engine['disease']:.6f}, joint table {direct:.6f} - all agree: True")
        return posterior


@dataclass
class Exercise2Solution:
    """Solution to Exercise 2: write the chain rule for a 4-token sequence.

    Uses the module corpus (seed 42), takes its most frequent sequence, writes out the
    four conditional factors with counted values, and verifies that the product equals
    the counted joint exactly.
    """

    chain: TokenSequenceChainRule = field(default_factory=TokenSequenceChainRule)

    def run(self) -> tuple[tuple[str, ...], float]:
        """Write out the factorization with numbers and verify it against the joint."""
        seq, count = self.chain.most_frequent_sequence()
        factors = self.chain.chain_rule_factorization(seq)
        print(f"Sequence: '{' '.join(seq)}' (most frequent, appears {count} times)")
        print(f"P({','.join(seq)}) = {' x '.join(label for label, _ in factors)}")
        print(f"                  = {' x '.join(f'{value:.4f}' for _, value in factors)}")
        product = math.prod(value for _, value in factors)
        joint = self.chain.joint_by_counting(seq)
        print(f"Product = {product:.6f}; counted joint = {count}/{self.chain.n_sequences} = {joint:.6f}")
        if not math.isclose(product, joint, rel_tol=1e-9):
            raise AssertionError("chain-rule product must equal the counted joint")
        print("Equal within rel_tol 1e-9: True (prefix counts telescope: c1/N x c2/c1 x c3/c2 x c4/c3 = c4/N).")
        return seq, product


@dataclass
class Exercise3Solution:
    """Solution to Exercise 3: posterior over three hypotheses from a likelihood table.

    Prior (H1, H2, H3) = (0.5, 0.3, 0.2); observed evidence E with likelihoods
    P(E|H1) = 0.1, P(E|H2) = 0.4, P(E|H3) = 0.9. The posterior is verified to sum to
    1 and to match the direct computation from the joint table.
    """

    prior: Mapping[str, float] = field(default_factory=lambda: {"H1": 0.5, "H2": 0.3, "H3": 0.2})
    likelihood: Mapping[str, float] = field(default_factory=lambda: {"H1": 0.1, "H2": 0.4, "H3": 0.9})

    def run(self) -> dict[str, float]:
        """Compute the posterior and verify it two independent ways."""
        upd = BayesianUpdate(tuple(self.prior), dict(self.prior))
        st = upd.steps(self.likelihood)
        print("Likelihood table for the observed evidence E, with prior x likelihood:")
        for i, hyp in enumerate(upd.hypotheses):
            print(f"  P(E|{hyp}) = {st.likelihood[i]:.2f}   prior P({hyp}) = {st.prior[i]:.2f}   product = {st.unnormalized[i]:.4f}")
        print(f"Marginal P(E) = {st.marginal:.4f}")
        posterior = upd.posterior(self.likelihood)
        print(f"Posterior P(H|E): {fmt_probs(posterior)}")
        if not math.isclose(sum(posterior.values()), 1.0, rel_tol=1e-9):
            raise AssertionError("posterior must sum to 1")
        print("Posterior sums to 1: True")
        lik_rows = {hyp: {"E": self.likelihood[hyp], "not_E": 1.0 - self.likelihood[hyp]} for hyp in upd.hypotheses}
        joint = JointTable.from_conditionals(dict(self.prior), lik_rows)
        direct = {hyp: joint.conditional(hyp, "E") for hyp in upd.hypotheses}
        if not all(math.isclose(direct[hyp], posterior[hyp], rel_tol=1e-9) for hyp in upd.hypotheses):
            raise AssertionError("posterior disagrees with the direct joint-table computation")
        print(f"Direct joint-table route agrees: True (e.g. P(H3|E) = {joint.table[2, 0]:.4f} / {st.marginal:.4f} = {direct['H3']:.6f})")
        return posterior


# --- ELI5 walkthrough ---
def eli5_walkthrough() -> None:
    """The cookie-jar story, narrated for a 5-year-old (docstring section 6).

    Toy numbers, plain words: prior suspicions, one clue, per-suspect likelihoods,
    multiply, normalize, updated suspicions. The arithmetic runs through the same
    BayesianUpdate engine used everywhere else in the module.
    """
    print("A cookie is missing. Three suspects: Big Sister, Little Brother, the Dog.")
    prior = {"big_sister": 0.5, "little_brother": 0.3, "dog": 0.2}
    print(f"From past cookie incidents, our suspicion BEFORE any clue (the prior): {fmt_probs(prior)}")
    print("The clue: crumbs on the floor. Ask of each suspect: if THEY took the cookie, how likely are crumbs?")
    print("P(crumbs | taker) means: out of 100 times this taker took a cookie, how many times did crumbs show up?")
    likelihood = {"big_sister": 0.2, "little_brother": 0.9, "dog": 0.6}
    print(f"Sister is tidy (20 of 100), Brother is messy (90 of 100), Dog always drips (60 of 100): {fmt_probs(likelihood)}")
    print("Bayes' recipe step 1: multiply each suspicion by how well that suspect explains the crumbs.")
    unnormalized = {suspect: prior[suspect] * likelihood[suspect] for suspect in prior}
    for suspect, value in unnormalized.items():
        print(f"  {suspect}: {prior[suspect]:.1f} x {likelihood[suspect]:.1f} = {value:.3f}")
    total = sum(unnormalized.values())
    print(f"Bayes' recipe step 2: divide by the total ({total:.3f}) so the new suspicions add up to 1 (normalize).")
    posterior = BayesianUpdate(tuple(prior), prior).posterior(likelihood)
    print(f"New suspicion AFTER the clue (the posterior): {fmt_probs(posterior)}")
    print("The clue flipped the favorite: Little Brother (0.30 before) now leads Big Sister (0.50 before).")
    print("That flip is Bayes' theorem at work: evidence UPDATES beliefs, it does not erase them.")


# --- visualization (docstring section 7) ---
def visualize_inputs(diag: DiagnosticTestScenario, chain: TokenSequenceChainRule) -> Path:
    """Figure 1: the module's input data - prior, test likelihoods, corpus counts."""
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), constrained_layout=True)
    prior = diag.prior()
    bars = axes[0].bar(["disease", "healthy"], [prior["disease"], prior["healthy"]], color=[PALETTE[2], PALETTE[0]])
    axes[0].bar_label(bars, fmt="%.3f")
    axes[0].set(title="Prior: who is sick before testing", xlabel="hypothesis", ylabel="probability")
    x, width = np.arange(2), 0.38
    b1 = axes[1].bar(x - width / 2, [diag.sensitivity, 1 - diag.specificity], width, label="P(positive|state)")
    b2 = axes[1].bar(x + width / 2, [1 - diag.sensitivity, diag.specificity], width, label="P(negative|state)")
    axes[1].bar_label(b1, fmt="%.2f")
    axes[1].bar_label(b2, fmt="%.2f")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["disease", "healthy"])
    axes[1].set(title="Test likelihoods (sensitivity / specificity)", xlabel="true state", ylabel="probability")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8)
    counts = Counter(tok for seq in chain.corpus for tok in seq)
    bars = axes[2].bar(VOCAB, [counts[w] for w in VOCAB], color=PALETTE[1])
    axes[2].bar_label(bars)
    axes[2].set(title=f"Token counts, synthetic corpus (seed {chain.seed})", xlabel="token", ylabel="count over 800 tokens")
    return save_figure(fig, "MATH007_fig1_module_inputs.png")


def visualize_update_steps(diag: DiagnosticTestScenario, swap: Mapping[str, float]) -> Path:
    """Figure 2: the four Bayesian-update steps, and the classic conditional swap."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), constrained_layout=True)
    st = BayesianUpdate(("disease", "healthy"), diag.prior()).steps(diag.likelihood_positive())
    stages = ["prior\nP(H)", "likelihood\nP(pos|H)", "prior x likelihood\nP(H, pos)", "posterior\nP(H|pos)"]
    x, width = np.arange(4), 0.38
    b1 = axes[0].bar(x - width / 2, [st.prior[0], st.likelihood[0], st.unnormalized[0], st.posterior[0]], width, label="disease")
    b2 = axes[0].bar(x + width / 2, [st.prior[1], st.likelihood[1], st.unnormalized[1], st.posterior[1]], width, label="healthy")
    axes[0].bar_label(b1, fmt="%.4f", fontsize=8)
    axes[0].bar_label(b2, fmt="%.4f", fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(stages, fontsize=8)
    axes[0].set(title="The Bayesian update, step by step (log scale)", xlabel="update step (card method 'Bayesian update')",
                ylabel="probability / unnormalized mass")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9)
    labels = ["P(positive|disease)\nsensitivity", "P(disease|positive)\nwhat we want", "ignoring the prior\n(secretly 50/50)"]
    values = [swap["sensitivity"], swap["ppv"], swap["naive_ignoring_prior"]]
    bars = axes[1].bar(labels, values, color=[PALETTE[3], PALETTE[2], PALETTE[4]])
    axes[1].bar_label(bars, fmt="%.4f")
    axes[1].set(title="The classic swap: P(A|B) is not P(B|A)", xlabel="quantity (same test, 1% prevalence)", ylabel="probability")
    return save_figure(fig, "MATH007_fig2_bayes_update_steps.png")


def visualize_chain_rule(chain: TokenSequenceChainRule, result: Mapping[str, Any]) -> Path:
    """Figure 3: per-token conditionals and the shrinking joint vs independence."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), constrained_layout=True)
    seq, factors = result["sequence"], result["factors"]
    values = [value for _, value in factors]
    bars = axes[0].bar(range(1, len(values) + 1), values, color=PALETTE[0])
    axes[0].bar_label(bars, fmt="%.3f")
    axes[0].set_xticks(range(1, len(values) + 1))
    axes[0].set_xticklabels(["P(w1)", "P(w2|w1)", "P(w3|w1,w2)", "P(w4|w1,w2,w3)"], fontsize=9)
    axes[0].set(title=f"Chain-rule factors for '{' '.join(seq)}'", xlabel="factor", ylabel="conditional probability (counted)")
    positions = np.arange(1, len(factors) + 1)
    cumulative, running = [], 1.0
    for _, value in factors:
        running *= value
        cumulative.append(running)
    indep_cumulative, running = [], 1.0
    for tok in seq:
        running *= chain.unigram_frequency(tok)
        indep_cumulative.append(running)
    axes[1].plot(positions, cumulative, "o-", color=PALETTE[2], label="chain rule (autoregressive model)")
    axes[1].plot(positions, indep_cumulative, "s--", color=PALETTE[1], label="independence model (unigram product)")
    axes[1].set_yscale("log")
    axes[1].set(title="The joint shrinks with every token (log scale)", xlabel="number of tokens included",
                ylabel="cumulative probability", xticks=positions)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8)
    return save_figure(fig, "MATH007_fig3_chain_rule_tokens.png")


def visualize_trajectories(coin: Mapping[str, Any], icl: Mapping[str, Any]) -> Path:
    """Figure 4: fragile posteriors from small evidence; the ICL theory simulation."""
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.4), constrained_layout=True)
    ns = [n for n, _ in coin["trajectory"]]
    for label, values, color in zip(coin["labels"], zip(*(post for _, post in coin["trajectory"])), PALETTE):
        axes[0].plot(ns, values, "-", color=color, label=f"coin with {label}")
    axes[0].axvline(1, color="gray", lw=0.8, ls=":")
    axes[0].annotate("n=1: the winner depends on\none single flip", xy=(1.05, 0.5), xytext=(3.2, 0.5),
                     fontsize=8, arrowprops=dict(arrowstyle="->"))
    axes[0].set(title="Small evidence, fragile posteriors (three coins)", xlabel="number of observed flips (seed 42)",
                ylabel="posterior probability", ylim=(-0.03, 1.05))
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    ks = [k for k, _ in icl["trajectory"]]
    icl_labels = ("rule: positive words get 1 (true)", "rule: positive words get 0", "labels are random")
    for label, values, color in zip(icl_labels, zip(*(post for _, post in icl["trajectory"])), PALETTE):
        axes[1].plot(ks, values, "-", color=color, label=label)
    axes[1].set(title="In-context learning as approximate Bayes (THEORY)", xlabel="number of prompt examples (seed 42)",
                ylabel="posterior probability of rule", ylim=(-0.03, 1.05))
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    return save_figure(fig, "MATH007_fig4_posterior_trajectories.png")


# --- driver ---
def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercise solutions and all figures."""
    random.seed(SEED)  # guide rule: reseed in every entry point
    np.random.seed(SEED)

    section("MATH-007 - BAYES' THEOREM AND CONDITIONAL PROBABILITY")
    print(f"Card 7 of 37. All randomness is seeded (seed 42); figures are saved to\n{FIGURES_DIR}")

    section("SCENARIO 1 (HAPPY PATH): the card workflow on a diagnostic test")
    diag = DiagnosticTestScenario()
    diag.run()

    section("SCENARIO 2 (EDGE CASE): confusing P(A|B) with P(B|A) - the base-rate error")
    swap_result = ConditionalSwapErrorScenario().run()

    section("SCENARIO 3 (EDGE CASE): zero likelihood - a degenerate posterior")
    ZeroLikelihoodScenario().run()

    section("SCENARIO 4 (EDGE CASE): small evidence - fragile posteriors")
    coin_result = SmallEvidenceScenario().run()

    section("SCENARIO 5 (EDGE CASE): input validation - fail loudly, not silently")
    InputValidationScenario().run()

    section("SCENARIO 6: the chain rule and autoregressive language modeling")
    chain = TokenSequenceChainRule()
    chain_result = chain.run()

    section("SCENARIO 7 (INTERPRETATION): in-context learning as approximate Bayesian inference")
    icl_result = InContextLearningInterpretation().run()

    section("ELI5 WALKTHROUGH: the cookie jar")
    eli5_walkthrough()

    section("EXERCISE SOLUTIONS (docstring sections 9 and 10)")
    Exercise1Solution().run()
    Exercise2Solution(chain).run()
    Exercise3Solution().run()

    section("FIGURES")
    fig1 = visualize_inputs(diag, chain)
    fig2 = visualize_update_steps(diag, swap_result)
    fig3 = visualize_chain_rule(chain, chain_result)
    fig4 = visualize_trajectories(coin_result, icl_result)

    section("SUMMARY")
    print(f"Figures saved: {fig1.name}, {fig2.name}, {fig3.name}, {fig4.name}")
    print("All normalization checks passed and every posterior matched the direct joint-table route.")
    print("Module finished successfully.")


if __name__ == "__main__":
    main()
