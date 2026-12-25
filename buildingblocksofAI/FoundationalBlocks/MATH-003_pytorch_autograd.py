"""MATH-003 - PyTorch Tensors, Autograd, and Computation Graphs
==============================================================
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


A self-contained, CPU-only learning module for card MATH-003 of a 37-card AI
curriculum. Run it with:  python3 MATH-003_pytorch_autograd.py

## 1. Concept Summary (ELI5)

PyTorch keeps a notebook of every arithmetic operation performed on special
tensors - the ones flagged requires_grad=True. When you call backward(),
PyTorch reads the notebook backwards and reports, for every tracked number,
how much it contributed to the final result; those contributions are the
gradients. Training is then just five moves: make a guess, measure how wrong
it was (the loss), ask the notebook who caused the wrongness (backward),
nudge every culprit a little in the blame-reducing direction (the optimizer
step), erase the blame notes, and repeat. The same notebook explains why
erasing matters: blame notes ADD UP if you never clear them. And when you
only want an answer instead of a lesson (inference), you can tell PyTorch to
skip note-taking entirely with torch.no_grad(), which saves time and memory.

## 2. Use Cases

### Use case 1: Prototyping a training loop from scratch

Prototyping a training loop is the most direct application of this card. Suppose
you want to sanity-check whether a model can fit a small regression dataset before
committing to a full experiment. You create input and target tensors, define a
small nn.Module (a class whose trainable members are parameters: tensors with
requires_grad=True that an optimizer can update), and write the five-step loop
the card lists: zero the gradients, run the forward pass, compute the loss, call
loss.backward(), and step the optimizer. Running this loop on a few hundred
synthetic samples takes milliseconds on a laptop CPU, so you can watch the loss
fall and print gradients and parameter values at each step, exactly as the card's
workflow suggests. This micro-loop is the skeleton of every trainer in PyTorch,
from a two-layer net to a large finetune job; only the model and the data loaders
grow. Prototyping at this scale also builds the habit of reading intermediate
values: if the loss does not move, you can immediately check whether gradients
are None or all zero (a failure signal from the card) instead of debugging a
giant job hours later. The ManualTrainingScenario below is deliberately tiny so
every printed number is understandable by hand; the same structure is what you
later wrap in epochs, batches, and checkpoints once the prototype works.

### Use case 2: Debugging gradient flow

When a model refuses to learn, the first question is whether gradients reach the
parameters at all. The card's failure signals - gradients that are None or all
zero, or a loss that never changes - each point to a specific mechanical cause
you can inspect with the tools in this module. A gradient of None usually means
the parameter never touched the loss: somewhere a tensor was created or moved
with requires_grad=False, or an operation ran under torch.no_grad() by accident
(a listed pitfall). All-zero gradients often mean a disconnected branch or a loss
computed on the wrong values. Because autograd builds a computation graph only
for tensors with requires_grad=True, you can inspect a produced tensor's grad_fn
chain and see exactly which operations were recorded; if the chain is empty where
you expected history, tracking was switched off upstream. Printing parameter.grad
immediately after backward() on a one-batch toy problem, as this module does,
trains your eye for the healthy pattern: small, non-zero, finite numbers. For
suspicious cases the card's evaluation section recommends gradient checks against
finite differences; Exercise 2 of this module implements exactly that for softmax
cross-entropy. Once the numerical gradient matches the automatic one, any
remaining learning problem lives in the update rule or the data, not in autograd.

### Use case 3: Implementing custom losses or layers

Because autograd records every tensor operation, you can implement a new loss or
layer by writing its forward math with plain PyTorch ops and get its gradients
for free - no hand-derived chain rule. Suppose you need a weighted squared error
or a from-scratch softmax cross-entropy: you compose tensor operations, and
autograd builds the graph that backward() later traverses. This design is what
makes the card's third use case possible. The discipline that comes with it is
verification: before trusting a custom loss in training, compare the automatic
gradient against a numerical approximation obtained by nudging each parameter and
measuring how the loss responds (central finite differences). If the two
disagree, the forward math, not the gradient machinery, is at fault - autograd
differentiates whatever you wrote, including your bugs. The same logic applies to
custom layers: as long as the layer is a composition of differentiable tensor ops
on inputs and nn.Parameter tensors (the trainable tensors an nn.Module
registers), the gradient flows through it correctly. Registering parameters is all
an optimizer needs to see and update them. Exercise 2 works through the full
check for softmax cross-entropy in float64, where agreement to about 1e-10
between automatic and numerical gradients confirms the implementation.

### Use case 4: Simulating larger batches with intentional accumulation

The gradient accumulation that ruins an innocent training loop is the same
mechanism that enables a popular memory-saving technique, and the card's best
practice - zero gradients every step unless accumulation is intentional - is what
separates the bug from the feature. To simulate a larger batch on limited memory
you deliberately skip optimizer.zero_grad() for a few micro-batches: each
backward() call ADDS its gradient contribution into .grad, and only after the
last micro-batch do you step the optimizer and zero the gradients. The result is
an update computed from the summed direction of all micro-batches, as if they had
been one big batch. This module shows both sides: the pitfall scenario runs two
training loops, one that zeros every step and one that never zeros, and shows the
broken one using the SUM of past gradients for every update and ending with a
loss roughly two hundred times higher; the autograd scenario shows the identical
tensor state (a .grad that keeps growing by 2.0 per call) which, when planned,
becomes the deliberate running sum. Knowing that .grad is an accumulator, not an
assignment, changes how you read training code everywhere: whenever you see
step(), you look for the matching zero_grad() and ask whether its absence is a bug
or a batch-size strategy.

### Use case 5: Building a fast inference and evaluation path

At evaluation time you know no optimizer step will follow, so building the
computation graph is pure waste: it spends time allocating node objects and
memory keeping them alive until the tensors go out of scope. Wrapping evaluation
code in torch.no_grad() tells autograd not to record anything, which the card
lists as essential for inference and evaluation. The effect is structural even
when it is small: a no_grad forward produces tensors with no grad_fn at all, so
they are cheap to hold, compare, and convert. Two companions complete the
pattern. First, .detach() returns a tensor that shares the data but is cut out of
the graph - the right tool when a training-time value must be handed to
evaluation or logging logic, for example converting predictions with
pred.detach().numpy(), since calling .numpy() on a tensor that requires grad
raises a RuntimeError. Second, .item() copies a one-element tensor into a Python
float; use it only when logging scalars, never inside a hot loop, where per-call
overhead and the implicit device synchronization dominate (the module measures
this). The mirror-image pitfall is wrapping the training step itself in no_grad()
by accident, which silently produces gradients of None and a loss that never
improves; the module's evaluation demo shows the correct boundary between the
training step and the evaluation block.

### Use case 6: Writing device-portable code before you own a GPU

Device placement must be consistent across a computation, as the card's
principles state: every tensor and every parameter in one calculation must live
on the same device. In this CPU-only sandbox the rule sounds theoretical, but the
failure is easy to demonstrate: arithmetic between a tensor on device meta and
one on cpu raises a RuntimeError naming the expected device, and requesting a
cuda tensor on a build without CUDA raises before anything is computed. On a real
GPU machine the classic versions are a model moved to the GPU but fed CPU inputs,
or a loss computed while the labels stayed behind - the pitfall the card calls
computing the loss on the wrong device. The defensive pattern is mechanical and
worth building on cheap hardware: pick the device once with
torch.device('cuda' if torch.cuda.is_available() else 'cpu'), move the model and
every batch with .to(device), and assert device and shape consistency before the
forward pass so failures surface with your message instead of a cryptic
traceback deep inside a kernel. The module's device scenario shows the raw
errors, caught and explained, plus the guarded code path that passes, so the
habit of validating tensors at the boundary is formed before a single GPU-second
is billed.

### Use case 7: Keeping long training jobs memory-stable

A training job that slowly eats memory until it crashes usually suffers from
exactly the risk the card names: keeping references to tensors with graphs alive.
Appending the loss tensor itself to a history list after each step stores not
just the number but the whole computation graph that produced it, because the
tensor keeps its grad_fn alive; over thousands of steps these graphs pile up
until memory is exhausted. The fixes are one-liners demonstrated in this module:
store loss.item() (a plain float) or loss.detach() (same data, no graph) when
logging. The same discipline answers the evaluation criterion of no memory growth
across steps. Two related traps complete the picture. Calling backward() twice on
the same graph raises a RuntimeError by default, because the intermediate values
autograd saved were freed after the first pass; that error is a signal that you
kept and reused a graph, and retain_graph=True exists only for the rare cases
where that is intended. And in-place operations on a leaf tensor that requires
grad raise an error of their own, because autograd may still need the original
value that was overwritten. Optimizers avoid this by updating parameters inside
a no_grad() block internally - one more reason to let optimizer.step() do the
job instead of hand-rolled in-place math.

## 3. Assumptions

- Python 3.12.16; torch 2.16.0+cpu; numpy 2.1.3; matplotlib 3.9.2 (Agg).
- torch is used beyond the numpy/pandas/matplotlib/scipy baseline because
  the card IS about PyTorch: the tool is the topic, not a convenience.
- CPU-only sandbox, no CUDA. The device-mismatch edge case is shown with
  (a) a caught cuda-tensor request and (b) a live RuntimeError from mixing
  a meta-device tensor with a cpu tensor, standing in for a GPU/CPU mix.
- Fixed seeds: random.seed(42), np.random.seed(42), torch.manual_seed(42)
  at import AND inside every entry point (data factory, each scenario,
  each exercise solution, eli5_walkthrough, main).
- Interpretations: the card's method says logits + cross-entropy while its
  workflow fits a linear model with MSE - both are implemented; "print
  gradients and parameter values at each step" is honored with full prints
  for the first 6 steps then summaries; timing results (.item() overhead,
  no_grad speedup) are machine-dependent measurements, not pass/fail
  assertions, while the structural benefit (graph nodes 0 vs 19) IS
  asserted. Exercises ship as full runnable solution classes (curriculum
  convention); section 9 lists learner-facing exercises with hints.
- Runtime target: under 120 s on 2 CPU cores (measured ~20 s).

## 4. Source Datasets

All datasets are synthetic, generated in-code with fixed seeds; nothing is
downloaded. License for every dataset: generated by this module, CC0.

1. MATH003 synthetic linear regression (main dataset): make_linear_data()
   in this file, seed 42 (torch.manual_seed(42) and np.random.seed(42) via
   set_all_seeds(42)). X float32 (400, 3) ~ N(0, 1); y float32 (400, 1)
   with y = X @ [1.5, -2.0, 0.5] + 0.3 + eps, eps ~ N(0, 0.1^2); used by
   ManualTrainingScenario, PitfallScenarios and figure 1.
2. Tiny classification batch for the cross-entropy step: same method, seed
   42. X float32 (32, 4) ~ N(0, 1); labels int64 (32,) = argmax(X @ W + b)
   for seeded W (4, 3), b (3,); 3 classes.
3. Exercise variants: Exercise 1 uses a 200 x 3 dataset with noise 0.05
   (seed 42); Exercise 2 a 6 x 5 float64 logits matrix with 6 labels;
   Exercise 3 batches of 256 x 512 randn floats (all seed 42).

## 5. Working Code

Happy paths: TensorAutogradScenario (tensor creation and inspection,
requires_grad, grad_fn, backward() vs analytical derivatives, .grad
accumulation vs zeroing) and ManualTrainingScenario (the five-step loop on
an nn.Module with torch.optim.SGD and per-step prints, the card's
cross-entropy-on-logits recipe, the no_grad / detach evaluation pattern).
Edge cases: PitfallScenarios - show_missing_zero_grad, show_device_mismatch,
show_item_misuse, show_kept_graph_references, show_inplace_corruption,
every expected error caught and explained. Shared validated helpers:
make_linear_data, assert_same_device, count_graph_nodes. Exercises:
Exercise1Solution / Exercise2Solution / Exercise3Solution, plus
eli5_walkthrough() for the narrated beginner demo.

## 6. ELI5 Code Walkthrough

Run eli5_walkthrough() (called by main) to see the guess -> measure -> blame ->
nudge -> erase cycle narrated in plain language on toy data where PyTorch must
rediscover the secret multiplier 4.0 and the loss falls from 64.0 to about 0.004
in three rounds.

## 7. Visualization

Saved into figures/ next to this file (dpi=120, every axis labelled):
- figures/MATH003_fig1_synthetic_dataset.png
- figures/MATH003_fig2_gradient_zeroing.png
- figures/MATH003_fig3_exercise_outcomes.png

## 8. Expected Outcomes

Deterministic (seeded) values from a run on the verified environment:
- Env: torch 2.16.0+cpu, CUDA available: False.
- TensorAutogradScenario: w.grad == 2.0, b.grad == 1.0 (the analytical
  derivatives); x.grad is None; accumulation [2.0, 4.0, 6.0]; with
  zeroing [2.0, 2.0, 2.0].
- ManualTrainingScenario: loss falls from ~10.2 to ~0.01 within the 6
  printed steps; final MSE ~= 0.0093 (noise floor sigma^2 = 0.01);
  learned w ~= [1.50, -2.00, 0.50], b ~= 0.29; cross-entropy step 1.4047
  -> 0.2758 (+/- 0.01) over 40 steps; the no_grad evaluation loss equals
  the final training loss; detached predictions have grad_fn None.
- PitfallScenarios: both loops share the step-1 loss (~4.89); the
  never-zeroed loop then updates with grad_1+...+grad_k and ends ~190x
  higher (~1.79 vs ~0.0093). The cuda request raises AssertionError
  ("Torch not compiled with CUDA enabled"); meta+cpu arithmetic raises
  RuntimeError; assert_same_device raises ValueError; the (2,3) @ (4,5)
  matmul raises RuntimeError. .item() costs ~0.14 us/call (measured over
  200k calls); per-100-step vs per-step logging differs by ~2 ms per
  2000-step loop. Stored losses pin 4 graph nodes each, detached 0; a
  second backward() through a stored graph raises RuntimeError; an
  in-place op on a tracked leaf raises RuntimeError, allowed under
  no_grad().
- Exercise1Solution: closed-form theta ~= [1.5038, -1.9983, 0.5022,
  0.2991]; autograd matches within 5e-7 (tolerance 0.05).
- Exercise2Solution: max |autograd - finite difference| ~= 3e-10 (< 1e-6);
  manual CE equals F.cross_entropy to < 1e-12; softmax rows sum to 1
  within 2.2e-16.
- Exercise3Solution: ~3.1-3.5 ms per forward for both modes here; the
  ratio is within run-to-run noise (about 1.0) - the guaranteed no_grad
  win is structural: 0 vs 19 graph nodes per forward.
- ELI5: losses 64.0, 2.56, 0.1024, then 0.0041; guess_w -> 3.968.

## 9. Exercises

1. Implement linear regression trained purely by autograd (manual update
   loop) on synthetic data and compare the learned parameters against the
   closed-form solution of the normal equations. Hint: append a ones column
   to X so the bias is solved jointly, use torch.linalg.solve on
   (X^T X) theta = X^T y, and compare with max abs difference.
2. Verify autograd's gradients of softmax cross-entropy numerically. Hint:
   build the loss in float64 (dtype=torch.float64), call backward(), then
   perturb one element at a time by +/- 1e-6 and use central finite
   differences; agreement to < 1e-6 is expected.
3. Time repeated forward passes of the same model with and without
   torch.no_grad(). Hint: warm up both code paths first, take the minimum
   of several repeats, and also compare how many autograd graph nodes each
   mode builds per forward - on CPU the time gap can hide in noise while
   the structural difference is always visible.

## 10. Exercise Solutions

- class Exercise1Solution - linear regression with autograd vs closed form.
- class Exercise2Solution - finite-difference gradient check of softmax
  cross-entropy (also cross-checked against F.cross_entropy).
- class Exercise3Solution - forward-pass timing, no_grad vs grad mode,
  including a deterministic graph-node count per forward.
"""

# 
# Purpose: self-contained learning module for card MATH-003 of the AI
# curriculum (PyTorch tensors, autograd, computation graphs). CPU-only.

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import matplotlib

matplotlib.use("Agg")  # headless backend; must be chosen before pyplot import
import matplotlib.pyplot as plt

SEED = 42
TRUE_W = (1.5, -2.0, 0.5)
TRUE_B = 0.3
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def set_all_seeds(seed: int = SEED) -> None:
    """Fix every RNG this module uses (stdlib, numpy, torch)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_all_seeds()  # fixed seeds at import time, as the module guide requires

def section(title: str) -> None:
    """Print a loud section header so long console output stays navigable."""
    bar = "=" * 78
    print(f"\n{bar}\n{title}\n{bar}")

def expect_error(description: str, fn: Callable[[], object]) -> None:
    """Run fn() expecting RuntimeError/AssertionError/ValueError, explain it.

    WHY: the failure demos in this module must teach, never crash the run.
    """
    try:
        fn()
    except (RuntimeError, AssertionError, ValueError) as exc:
        print(f"  [caught] {type(exc).__name__}: {exc}")
        print(f"  why: {description}")
    else:
        print(f"  [unexpected] no error was raised; expected: {description}")

def check(label: str, ok: bool) -> bool:
    """Print a PASS/FAIL line for a deterministic self-check; return ok."""
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    return ok

def make_linear_data(n_samples: int, n_features: int = 3, noise_std: float = 0.1,
                     seed: int = SEED) -> tuple[Tensor, Tensor, Tensor, float]:
    """Return (X, y, true_w, true_b): a seeded synthetic regression dataset.

    Schema: X float32 (n_samples, n_features) ~ N(0, 1); y float32
    (n_samples, 1) = X @ true_w + true_b + eps, eps ~ N(0, noise_std^2).
    The generator is reseeded here so every caller gets identical data for
    identical arguments regardless of call order (reproducible module).

    Raises:
        TypeError: n_samples/n_features/seed not ints, noise_std not a number.
        ValueError: n_samples < 1, n_features < 1 or noise_std < 0.
    """
    for value, name, kind in ((n_samples, "n_samples", "an int"),
                              (n_features, "n_features", "an int"),
                              (seed, "seed", "an int"),
                              (noise_std, "noise_std", "a number")):
        ok_types = (int, float) if kind == "a number" else int
        if isinstance(value, bool) or not isinstance(value, ok_types):
            raise TypeError(f"{name} must be {kind}, got {type(value).__name__}")
    if n_samples < 1 or n_features < 1:
        raise ValueError(f"need n_samples >= 1 and n_features >= 1, "
                         f"got {n_samples}, {n_features}")
    if noise_std < 0:
        raise ValueError(f"noise_std must be >= 0, got {noise_std}")
    set_all_seeds(seed)  # WHY: call-order-independent reproducibility
    X = torch.randn(n_samples, n_features)
    true_w = torch.tensor(list(TRUE_W[:n_features]), dtype=torch.float32).reshape(-1, 1)
    y = X @ true_w + TRUE_B + noise_std * torch.randn(n_samples, 1)
    return X, y, true_w, TRUE_B

def assert_same_device(*tensors: Tensor) -> None:
    """Raise ValueError unless all tensors live on one torch device.

    The card's best practice "assert device and shape consistency" made
    concrete: a clear message beats a cryptic kernel traceback later.
    """
    if not tensors:
        raise ValueError("assert_same_device needs at least one tensor")
    devices = sorted({str(t.device) for t in tensors})
    if len(devices) > 1:
        raise ValueError(f"Device mismatch: tensors live on {devices}. "
                         "Move them onto one device with .to(device) before computing.")

def count_graph_nodes(grad_fn: object | None) -> int:
    """Count autograd graph nodes reachable from grad_fn (BFS, deduped).

    WHY: a deterministic proxy for "is a computation graph still alive
    because this tensor references it" - the tensor pins node objects via
    its grad_fn chain (next_functions edges), which we can count without
    reading process memory.
    """
    if grad_fn is None:
        return 0
    seen: set[int] = set()
    stack: list[object] = [grad_fn]
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        for nxt, _ in getattr(node, "next_functions", ()):
            if nxt is not None:
                stack.append(nxt)
    return len(seen)

@dataclass
class TensorAutogradScenario:
    """Happy path 1: create tensors, inspect them, and watch autograd work.

    Covers card objectives 1-2: tensor creation, shape/dtype/device
    inspection, the requires_grad flag, the computation graph recorded
    through grad_fn, and backward() compared against hand-computed
    derivatives, plus the accumulation behavior of .grad.
    """
    seed: int = SEED

    def run(self) -> dict[str, list[float]]:
        """Run the scenario; return gradient histories used by figure 2."""
        set_all_seeds(self.seed)
        print("-- tensor creation and inspection --")
        for name, t in [("from list", torch.tensor([[1.0, 2.0], [3.0, 4.0]])),
                        ("randn", torch.randn(2, 3)), ("zeros", torch.zeros(3))]:
            print(f"  {name:9s} shape={tuple(t.shape)} dtype={t.dtype} device={t.device}")
        print("-- the requires_grad flag builds a computation graph --")
        x = torch.tensor([2.0])  # plain input: no gradient needed
        w = torch.tensor([3.0], requires_grad=True)  # parameter-like leaf
        b = torch.tensor([1.0], requires_grad=True)
        y = w * x + b  # every op on w/b is recorded (autograd's notebook)
        print(f"  x.requires_grad={x.requires_grad}  w.requires_grad={w.requires_grad}")
        print(f"  y = w * x + b has grad_fn={type(y.grad_fn).__name__} (graph edge that made y)")
        print(f"  w.is_leaf={w.is_leaf}, y.is_leaf={y.is_leaf} (leaves = what autograd blames)")
        y.backward()  # walks the recorded graph in reverse
        print("-- backward() vs hand-computed derivatives --")
        print(f"  dy/dw should equal x = {x.item():.1f} -> w.grad = {w.grad.item():.1f}")
        print(f"  dy/db should equal 1.0 -> b.grad = {b.grad.item():.1f}")
        print(f"  x.grad = {x.grad}  (requires_grad was False: nothing recorded)")
        print("-- .grad is an ACCUMULATOR: values add up unless zeroed --")
        w2 = torch.tensor([3.0], requires_grad=True)
        accumulated: list[float] = []
        for call in range(1, 4):
            (w2 * 2.0).backward()  # same gradient (2.0) every time
            accumulated.append(w2.grad.item())
            print(f"  backward #{call} without zeroing -> w2.grad = {w2.grad.item():.1f}")
        zeroed: list[float] = []
        for call in range(1, 4):
            w2.grad.zero_()  # the discipline every training step needs
            (w2 * 2.0).backward()
            zeroed.append(w2.grad.item())
            print(f"  backward #{call} WITH zeroing    -> w2.grad = {w2.grad.item():.1f}")
        return {"grad_accumulated": accumulated, "grad_zeroed": zeroed}

@dataclass
class ManualTrainingScenario:
    """Happy path 2: the five-step manual training loop of the card.

    Fits a tiny nn.Linear on the synthetic regression dataset with
    torch.optim.SGD, prints loss/gradients/parameters for the first steps
    (card workflow: "print gradients and parameter values at each step"),
    runs the exact logits + cross-entropy recipe from the card's method,
    and finishes with the no_grad/detach evaluation pattern (objective 4).
    """
    seed: int = SEED
    n_samples: int = 400
    steps: int = 150
    watch_steps: int = 6
    lr: float = 0.3

    def __post_init__(self) -> None:
        """Validate constructor input (guide requirement: informative errors)."""
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")

    def run(self) -> dict[str, object]:
        """Run the training loop, the CE step and the evaluation; return data."""
        set_all_seeds(self.seed)
        X, y, _, _ = make_linear_data(self.n_samples, 3, 0.1, self.seed)
        model = nn.Linear(3, 1)  # weight/bias are parameters (requires_grad=True)
        optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        history: list[float] = []
        print("-- the five-step loop: zero_grad -> forward -> loss -> backward -> step --")
        for step in range(1, self.steps + 1):
            optimizer.zero_grad()  # 1. erase last step's blame notes
            prediction = model(X)  # 2. forward pass
            loss = loss_fn(prediction, y)  # 3. how wrong are we?
            loss.backward()  # 4. blame every parameter (fills .grad)
            if step <= self.watch_steps:
                print(f"  step {step:2d} loss={loss.item():8.4f} "
                      f"grad_w={[round(v, 4) for v in model.weight.grad.flatten().tolist()]} "
                      f"grad_b={round(model.bias.grad.item(), 4)}")
                print(f"           params w={[round(v, 4) for v in model.weight.flatten().tolist()]} "
                      f"b={round(model.bias.item(), 4)}")
            optimizer.step()  # 5. nudge the parameters downhill
            history.append(loss.item())
        print(f"  after {self.steps} steps: final loss={history[-1]:.4f} (noise floor 0.01)")
        print(f"  learned w={[round(v, 4) for v in model.weight.flatten().tolist()]} "
              f"(true {list(TRUE_W)}) b={round(model.bias.item(), 4)} (true {TRUE_B})")
        ce_losses = self.run_cross_entropy_step()
        eval_loss = self.run_evaluation_pattern(model, loss_fn, X, y)
        return {"loss_history": history, "X": X, "y": y, "final_loss": history[-1],
                "ce_losses": ce_losses, "eval_loss": eval_loss,
                "learned_w": model.weight.flatten().tolist(),
                "learned_b": model.bias.item()}

    def run_cross_entropy_step(self) -> list[float]:
        """Run the card's exact method: logits in, cross-entropy loss out.

        Tiny synthetic classification batch (32 x 4 inputs, 3 classes) so
        every step stays inspectable; the recipe is identical to the
        regression loop except the loss consumes logits.
        """
        set_all_seeds(self.seed)
        print("-- the card's method on logits: cross-entropy manual step --")
        X_cls = torch.randn(32, 4)
        labels = (X_cls @ torch.randn(4, 3) + torch.randn(3)).argmax(dim=1)
        clf = nn.Linear(4, 3)
        optimizer = torch.optim.SGD(clf.parameters(), lr=0.5)
        losses: list[float] = []
        for step in range(1, 41):
            optimizer.zero_grad()  # 1. zero gradients on parameters
            logits = clf(X_cls)  # 2. forward pass produces logits (32, 3)
            loss = F.cross_entropy(logits, labels)  # 3. cross-entropy loss
            loss.backward()  # 4. populate gradients
            optimizer.step()  # 5. update parameters
            losses.append(loss.item())
            if step <= 3 or step == 40:
                print(f"  step {step:2d} loss={loss.item():7.4f} "
                      f"grad_norm={clf.weight.grad.norm().item():.4f} "
                      f"logits[0]={[round(v, 3) for v in logits[0].tolist()]}")
        return losses

    def run_evaluation_pattern(self, model: nn.Module, loss_fn: nn.Module,
                               X: Tensor, y: Tensor) -> float:
        """Demonstrate no_grad, .detach() and the .numpy() guard (objective 4).

        Returns the no_grad evaluation loss so main() can compare it with
        the final training loss.
        """
        print("-- inference: no_grad() builds no graph, detach() cuts one --")
        with torch.no_grad():  # wrap evaluation: no graph, no .grad writes
            pred_eval = model(X)
            eval_loss = loss_fn(pred_eval, y)
        print(f"  eval loss={eval_loss.item():.4f} (same data as training) "
              f"grad_fn={pred_eval.grad_fn} requires_grad={pred_eval.requires_grad}")
        live = model(X)  # grad mode: this tensor carries a graph
        detached = live.detach()  # same numbers, graph cut off
        print(f"  detached equals live values: {torch.allclose(detached, live)}; "
              f"detached.grad_fn={detached.grad_fn}")
        expect_error("numpy() refuses a graph-tracking tensor; the fix is "
                     "tensor.detach().numpy() exactly as the message says",
                     lambda: model(X).numpy())
        print(f"  correct bridge to numpy: pred.detach().numpy() shape "
              f"{tuple(detached.numpy().shape)}")
        return eval_loss.item()

@dataclass
class PitfallScenarios:
    """Edge cases and failure modes from the card; every error is caught.

    Each show_* method demonstrates one limitation/pitfall pair from the
    card and never crashes the module: expected errors are caught by
    expect_error() and explained, correct patterns shown alongside.
    """
    seed: int = SEED
    init_seed: int = 7  # identical starting weights for fair comparisons
    steps: int = 30
    lr: float = 0.3

    def __post_init__(self) -> None:
        """Validate constructor input (guide requirement: informative errors)."""
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if self.lr <= 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")

    def run(self) -> dict[str, list[float]]:
        """Run all five pitfall demos; return loss histories for figure 2."""
        set_all_seeds(self.seed)
        correct_hist, broken_hist = self.show_missing_zero_grad()
        self.show_device_mismatch()
        self.show_item_misuse()
        self.show_kept_graph_references()
        self.show_inplace_corruption()
        return {"correct_loss_history": correct_hist, "broken_loss_history": broken_hist}

    def show_missing_zero_grad(self) -> tuple[list[float], list[float]]:
        """Pitfall: backward() without zeroing produces wrong updates.

        Two identical models, same data, same lr; the only difference is
        optimizer.zero_grad(). The broken run updates with the SUM of all
        gradients so far, so its loss stays ~190x higher.
        """
        print("-- pitfall: forgetting optimizer.zero_grad() --")
        X, y, _, _ = make_linear_data(400, 3, 0.1, self.seed)
        histories: dict[str, list[float]] = {}
        for label, zero, key in [("correct (zero_grad every step)", True, "correct"),
                                 ("broken (never zeroed)", False, "broken")]:
            torch.manual_seed(self.init_seed)  # same starting weights
            model = nn.Linear(3, 1)
            optimizer = torch.optim.SGD(model.parameters(), lr=self.lr)
            hist: list[float] = []
            for step in range(1, self.steps + 1):
                if zero:
                    optimizer.zero_grad()
                loss = ((model(X) - y) ** 2).mean()
                loss.backward()
                if step <= 3:
                    grad = optimizer.param_groups[0]["params"][0].grad
                    print(f"  {label}: step {step} loss={loss.item():7.4f} grad used for "
                          f"update={[round(v, 3) for v in grad.flatten().tolist()]}")
                optimizer.step()
                hist.append(loss.item())
            histories[key] = hist
        print(f"  after {self.steps} steps: correct loss={histories['correct'][-1]:.4f} vs "
              f"broken loss={histories['broken'][-1]:.4f} "
              f"(broken is {histories['broken'][-1] / histories['correct'][-1]:.0f}x higher)")
        print("  the broken loop stepped with grad_1+...+grad_k each time - the "
              "accumulation that is a bug here and a feature only when planned "
              "(micro-batching to fake a bigger batch)")
        return histories["correct"], histories["broken"]

    def show_device_mismatch(self) -> None:
        """Risk: mixing devices causes runtime errors; show the guards.

        This sandbox is CPU-only, so instead of a real cpu-vs-cuda mix the
        module shows (a) the error a cuda request raises on a CUDA-less
        build, (b) a LIVE device-mismatch RuntimeError from mixing a
        meta-device tensor with a cpu tensor, and (c) the guards the card
        recommends.
        """
        print("-- pitfall: device mismatch (CPU-only sandbox) --")
        print(f"  torch.cuda.is_available() = {torch.cuda.is_available()}")
        expect_error("this torch build has no CUDA support; on a GPU machine the "
                     "mirror-image error appears when a cpu tensor meets a cuda tensor",
                     lambda: torch.zeros(3, device="cuda"))
        cpu_t = torch.ones(3)
        meta_t = torch.zeros(3, device="meta")
        print(f"  cpu tensor device={cpu_t.device}, meta tensor device={meta_t.device}")
        expect_error("exactly the class of error a GPU/CPU mix raises: arithmetic "
                     "refuses to guess which device should host the result",
                     lambda: meta_t + cpu_t)
        assert_same_device(cpu_t, cpu_t.new_ones(3))  # guard passes silently
        expect_error("the card's best practice 'assert device consistency' as a clear "
                     "ValueError instead of a kernel traceback",
                     lambda: assert_same_device(cpu_t, meta_t))
        expect_error("shape consistency matters too: matmul cannot combine (2,3) @ (4,5)",
                     lambda: torch.randn(2, 3) @ torch.randn(4, 5))
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        moved = cpu_t.to(device)  # portable pattern: pick once, .to() everything
        assert_same_device(cpu_t, moved)
        print(f"  guarded pattern OK: model and data all moved to {moved.device}")

    def show_item_misuse(self) -> None:
        """Pitfall: calling .item() too often in hot loops (measured, CPU).

        .item() copies a one-element tensor into a Python float; the card
        allows it only when logging scalars. Measured here: (a) the net
        per-call cost, (b) the overhead of logging every step vs every
        100th step in a real training loop.
        """
        print("-- pitfall: .item() in hot loops (measured, CPU) --")
        t = torch.rand(1)
        n_calls = 200_000
        t0 = time.perf_counter()
        acc = 0.0
        for _ in range(n_calls):
            acc += t.item()
        t1 = time.perf_counter()
        ctrl = 0.0
        for _ in range(n_calls):  # control loop: identical Python float adds
            ctrl += 1.0
        t2 = time.perf_counter()
        net_us = (t1 - t0) / n_calls * 1e6 - (t2 - t1) / n_calls * 1e6
        print(f"  net .item() cost ~{net_us:.3f} us/call ({n_calls} calls); at 100k "
              f"steps x 4 scalars that is {net_us * 400_000 / 1e6:.2f} s of "
              "pure conversion overhead")
        print("  on CUDA each .item() ALSO forces a device synchronization - the "
              "real reason the rule exists")

        def logged_loop(log_every: int, steps: int = 2000) -> float:
            """Tiny training loop; only cost variable: .item() frequency."""
            model = nn.Linear(8, 1)
            opt = torch.optim.SGD(model.parameters(), lr=0.1)
            Xs, ys = torch.randn(64, 8), torch.randn(64, 1)
            t_start = time.perf_counter()
            for step in range(steps):
                opt.zero_grad()
                loss = ((model(Xs) - ys) ** 2).mean()
                loss.backward()
                opt.step()
                if step % log_every == 0:
                    _ = loss.item()  # the only .item() calls
            return (time.perf_counter() - t_start) * 1000

        logged_loop(1)  # warm both code paths so allocator noise cancels
        every_ms, rare_ms = logged_loop(1), logged_loop(100)
        print(f"  2000-step loop, log every step: {every_ms:.1f} ms; log every 100th "
              f"step: {rare_ms:.1f} ms (delta {every_ms - rare_ms:.1f} ms, "
              "machine-dependent)")
        print(f"  .item() returns a plain float: {isinstance(acc, float)}; the graph "
              "is gone, so never call backward() on it - log, don't compute")

    def show_kept_graph_references(self) -> None:
        """Risk: keeping graph references alive wastes memory.

        Storing loss tensors keeps every computation graph alive via their
        grad_fn; count_graph_nodes() shows stored vs detached history
        entries, plus the classic backward-twice error.
        """
        print("-- pitfall: stored losses keep computation graphs alive --")
        w = torch.tensor([2.0], requires_grad=True)
        losses: list[Tensor] = []
        for _ in range(5):
            loss = (w * 3.0).pow(2).sum()
            loss.backward()
            losses.append(loss)  # BUG: keeps grad_fn and its graph alive
        kept = [count_graph_nodes(l.grad_fn) for l in losses]
        as_floats = [l.item() for l in losses]  # fix 1: plain floats
        freed = [count_graph_nodes(l.detach().grad_fn) for l in losses]  # fix 2
        print(f"  graph nodes pinned per stored loss: {kept} (x 5 steps x thousands "
              f"of steps = the memory leak); detached/float history pins: {freed}")
        print(f"  values identical as floats: {[round(v, 3) for v in as_floats]}")
        expect_error("backward frees the graph's saved values by default; this error "
                     "means a stored graph was reused - use loss.item()/detach() when "
                     "logging, and retain_graph=True only when a second pass is intended",
                     lambda: losses[0].backward())
        with torch.no_grad():
            y = w * 3.0
        print(f"  inside no_grad(): y.grad_fn={y.grad_fn} - no graph exists to pin")

    def show_inplace_corruption(self) -> None:
        """Risk: in-place operations can corrupt autograd when misused.

        A leaf tensor that requires grad cannot be overwritten in place
        because autograd may still need its original value; the allowed
        patterns are an update under no_grad() or the optimizer's own
        in-place step.
        """
        print("-- pitfall: in-place update of a leaf that requires grad --")
        w = torch.tensor([1.0], requires_grad=True)
        expect_error("autograd forbids overwriting a tracked leaf in place because "
                     "backprop may need the value it destroyed",
                     lambda: w.sub_(0.1))
        with torch.no_grad():
            w -= 0.1  # allowed: we told autograd this update is not tracked
        print(f"  same in-place update inside no_grad(): w = {w.item():.2f}")
        print("  the no_grad guard is exactly what torch.optim.SGD.step() uses "
              "internally - prefer optimizer.step() over hand-rolled math")

@dataclass
class Exercise1Solution:
    """Exercise 1: linear regression with autograd vs the closed-form solution.

    Trains w, b by plain gradient descent where the gradients come from
    autograd (a manual update loop - the optimizer-free version of the
    card's manual training step), then solves the same problem exactly
    with the normal equations (X^T X) theta = X^T y on a ones-augmented
    design matrix, and compares parameters and predictions.
    """
    seed: int = SEED
    n_samples: int = 200
    steps: int = 800
    lr: float = 0.1

    def run(self) -> dict[str, object]:
        """Train, solve, compare; return data used by figure 3."""
        set_all_seeds(self.seed)
        X, y, _, _ = make_linear_data(self.n_samples, 3, 0.05, self.seed)
        # closed form: augment with a ones column so the bias is solved too
        Xa = torch.cat([X, torch.ones(self.n_samples, 1)], dim=1)
        theta_closed = torch.linalg.solve(Xa.T @ Xa, Xa.T @ y)  # [w1..w3, b]
        # autograd route: gradient descent with manual, no_grad-guarded updates
        w = torch.zeros(3, 1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        for _ in range(self.steps):
            loss = ((X @ w + b - y) ** 2).mean()
            for p in (w, b):  # manual zeroing - what zero_grad() automates
                if p.grad is not None:
                    p.grad.zero_()
            loss.backward()
            with torch.no_grad():  # the allowed in-place update (see pitfalls)
                w -= self.lr * w.grad
                b -= self.lr * b.grad
        gd_params = torch.cat([w.flatten(), b.flatten()])
        max_abs_diff = (theta_closed.flatten() - gd_params).abs().max().item()
        print("  parameter   closed-form   autograd GD")
        for name, cf, gd in zip(("w1", "w2", "w3", "bias"),
                                theta_closed.flatten().tolist(), gd_params.tolist()):
            print(f"  {name:8s} {cf:12.5f} {gd:13.5f}")
        print(f"  max abs parameter difference: {max_abs_diff:.2e} (both found the "
              "same least-squares optimum; tolerance 0.05)")
        return {"X": X, "y": y, "pred_closed": Xa @ theta_closed,
                "pred_gd": (X @ w + b).detach(), "max_abs_diff": max_abs_diff}

@dataclass
class Exercise2Solution:
    """Exercise 2: verify autograd's gradients of softmax cross-entropy.

    Builds the loss manually from stable log-softmax ops (the "custom
    loss" use case), takes its gradient with backward(), re-derives it
    with central finite differences in float64, and cross-checks the loss
    value against torch.nn.functional.cross_entropy.
    """
    seed: int = SEED
    h: float = 1e-6  # finite-difference step

    def run(self) -> dict[str, float]:
        """Run the gradient check; return metrics for the self-check summary."""
        set_all_seeds(self.seed)
        logits = torch.randn(6, 5, dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 3, 4, 0])
        rows = torch.arange(6)

        def ce_loss(m: Tensor) -> Tensor:
            """Mean softmax cross-entropy, written out long-hand."""
            shifted = m - m.max(dim=1, keepdim=True).values  # numeric stability
            log_probs = shifted - shifted.exp().sum(dim=1, keepdim=True).log()
            return -log_probs[rows, labels].mean()

        loss = ce_loss(logits)
        loss.backward()
        auto_grad = logits.grad.clone()  # autograd's answer
        num_grad = torch.zeros_like(logits)
        for i in range(logits.shape[0]):
            for j in range(logits.shape[1]):
                plus, minus = logits.detach().clone(), logits.detach().clone()
                plus[i, j] += self.h  # nudge ONE element up...
                minus[i, j] -= self.h  # ...and down
                num_grad[i, j] = (ce_loss(plus) - ce_loss(minus)) / (2 * self.h)
        max_grad_diff = (auto_grad - num_grad).abs().max().item()
        ref_value = F.cross_entropy(logits.detach(), labels).item()
        manual_value = ce_loss(logits.detach()).item()
        row_sum_err = (logits.detach().softmax(dim=1).sum(dim=1) - 1).abs().max().item()
        print(f"  loss (manual) = {manual_value:.10f}  "
              f"loss (F.cross_entropy) = {ref_value:.10f}")
        print(f"  max |autograd - finite difference| = {max_grad_diff:.2e} "
              f"(float64 central differences, tolerance 1e-6)")
        print(f"  softmax rows sum to 1 within {row_sum_err:.1e}")
        return {"max_grad_diff": max_grad_diff,
                "ce_value_diff": abs(ref_value - manual_value),
                "row_sum_err": row_sum_err}

@dataclass
class Exercise3Solution:
    """Exercise 3: time forward passes with and without torch.no_grad().

    Same model, same batch: grad mode builds the autograd graph, no_grad
    does not. Reports best-of-N wall-clock times plus the structural
    difference (graph nodes per forward), the part guaranteed everywhere.
    """
    seed: int = SEED
    n_iter: int = 30
    warmup: int = 10
    repeats: int = 4
    batch: int = 256
    width: int = 512

    def run(self) -> dict[str, float]:
        """Measure both modes; return timings and graph-node counts."""
        set_all_seeds(self.seed)
        model = nn.Sequential(
            nn.Linear(self.width, self.width), nn.ReLU(),
            nn.Linear(self.width, self.width), nn.ReLU(),
            nn.Linear(self.width, self.width), nn.ReLU(),
            nn.Linear(self.width, self.width))
        X = torch.randn(self.batch, self.width)

        def forward(no_grad: bool) -> None:
            """One forward pass in the chosen tracking mode."""
            if no_grad:
                with torch.no_grad():
                    model(X)
            else:
                model(X)

        def best_time(no_grad: bool) -> float:
            """Best-of-repeats ms/iter (warmup first; the sandbox is noisy)."""
            for _ in range(self.warmup):
                forward(no_grad)
            best = float("inf")
            for _ in range(self.repeats):
                t0 = time.perf_counter()
                for _ in range(self.n_iter):
                    forward(no_grad)
                best = min(best, (time.perf_counter() - t0) / self.n_iter * 1000)
            return best

        grad_ms, nograd_ms = best_time(False), best_time(True)
        out_g = model(X)  # grad mode: graph exists
        with torch.no_grad():
            out_n = model(X)  # no graph exists
        nodes_grad = count_graph_nodes(out_g.grad_fn)
        nodes_nograd = count_graph_nodes(out_n.grad_fn)
        print(f"  forward pass: {grad_ms:.3f} ms with grad tracking vs "
              f"{nograd_ms:.3f} ms under no_grad() (ratio {grad_ms / nograd_ms:.2f})")
        print(f"  graph nodes per forward: {nodes_grad} (grad mode) vs "
              f"{nodes_nograd} (no_grad) - the guaranteed structural saving")
        print("  note: on this 2-core CPU sandbox the timing ratio is within run-to-run "
              "noise; on CUDA the gap is typically larger because no_grad also skips "
              "bookkeeping allocations - measure, do not assume")
        return {"grad_ms": grad_ms, "nograd_ms": nograd_ms,
                "ratio": grad_ms / nograd_ms,
                "nodes_grad": float(nodes_grad), "nodes_nograd": float(nodes_nograd)}

def eli5_walkthrough() -> None:
    """Narrate the guess -> measure -> blame -> nudge -> erase cycle.

    Toy problem a 5-year-old can follow: PyTorch must rediscover the secret
    multiplier 4.0 (it only sees that x=2 must produce y=8), starting from
    the worst possible guess, 0.0, using exactly the mechanics of the card.
    """
    set_all_seeds()
    section("ELI5 walkthrough: teach PyTorch to guess a secret number")
    print("We play a guessing game. PyTorch must find the secret number 4.")
    print("Its only clue: when the secret multiplies x = 2, the answer is 8.")
    x = torch.tensor([2.0])
    target = 4.0 * x  # the clue PyTorch can measure but cannot see inside
    guess_w = torch.tensor([0.0], requires_grad=True)  # the notebook is ON
    print("guess_w is created with requires_grad=True: PyTorch will remember")
    print("every arithmetic step that touches it - that notebook is autograd.")
    for round_no in range(1, 4):
        print(f"round {round_no}:")
        prediction = guess_w * x
        loss = (prediction - target) ** 2
        print(f"  guess {guess_w.item():.3f} predicts {prediction.item():.3f} "
              f"(want 8.0) -> wrongness {loss.item():.4f}")
        loss.backward()
        print(f"  reading the notebook backwards, the blame on guess_w is "
              f"{guess_w.grad.item():.2f}")
        with torch.no_grad():
            guess_w -= 0.1 * guess_w.grad  # nudge AGAINST the blame
        guess_w.grad.zero_()  # erase the blame notes before the next round
        print(f"  nudged guess_w to {guess_w.item():.3f}; blame notes erased")
    final_loss = ((guess_w * x - target) ** 2).item()
    print(f"wrongness went 64.0 -> 2.56 -> 0.10 -> {final_loss:.4f}; the guess "
          f"is now {guess_w.item():.3f} - almost the secret 4")
    print("That is all of training: guess, measure wrongness, blame, nudge,")
    print("erase, repeat. Everything else in this module is the same game")
    print("played with bigger tensors and an optimizer doing the nudging.")

def save_and_report(fig: plt.Figure, path: Path) -> None:
    """Save a figure at dpi=120, print the path, close the figure (DRY)."""
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")

def figure_synthetic_dataset(X: Tensor, y: Tensor, path: Path) -> None:
    """Figure 1: the input data - feature/target scatters and target histogram."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    Xn, yn = X.numpy(), y.numpy().ravel()
    for ax, j in zip(axes[:2], (0, 1)):
        ax.scatter(Xn[:, j], yn, s=8, alpha=0.6, label=f"feature x{j + 1}")
        ax.set(xlabel=f"x{j + 1} value", ylabel="target y",
               title=f"target y vs feature x{j + 1}")
        ax.legend()
    axes[2].hist(yn, bins=30, color="tab:orange", label="target y")
    axes[2].set(xlabel="target y", ylabel="count", title="target distribution")
    axes[2].legend()
    fig.suptitle("MATH-003 synthetic regression dataset (seed 42, 400 samples)")
    save_and_report(fig, path)

def figure_gradient_zeroing(autograd_result: dict[str, list[float]],
                             pitfall_result: dict[str, list[float]], path: Path) -> None:
    """Figure 2: gradient accumulation vs zeroing, and its training outcome."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    calls = [1, 2, 3]
    ax1.bar([c - 0.18 for c in calls], autograd_result["grad_zeroed"], width=0.36,
            label="zero_grad() before each backward()")
    ax1.bar([c + 0.18 for c in calls], autograd_result["grad_accumulated"], width=0.36,
            label="no zeroing (gradients accumulate)")
    ax1.set_xticks(calls)
    ax1.set(xlabel="backward() call number", ylabel="w.grad after the call",
            title=".grad is an accumulator")
    ax1.legend()
    steps = range(1, len(pitfall_result["correct_loss_history"]) + 1)
    ax2.plot(steps, pitfall_result["correct_loss_history"], label="zero_grad() every step")
    ax2.plot(steps, pitfall_result["broken_loss_history"], label="never zeroed (wrong updates)")
    ax2.set_yscale("log")
    ax2.set(xlabel="training step", ylabel="MSE loss (log scale)",
            title="same data, same lr: zeroing decides the outcome")
    ax2.legend()
    fig.suptitle("MATH-003: gradient accumulation, with and without zeroing")
    save_and_report(fig, path)

def figure_exercise_outcomes(ex1: dict[str, object], ex3: dict[str, float],
                             path: Path) -> None:
    """Figure 3: exercise outcomes - fit quality and no_grad timing."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    y_np = ex1["y"].numpy().ravel()
    pred_closed = ex1["pred_closed"].numpy().ravel()
    pred_gd = ex1["pred_gd"].numpy().ravel()
    lo = min(y_np.min(), pred_closed.min())
    hi = max(y_np.max(), pred_closed.max())
    ax1.plot([lo, hi], [lo, hi], "k--", lw=1, label="perfect prediction")
    ax1.scatter(y_np, pred_gd, s=12, alpha=0.55, label="autograd-trained")
    ax1.scatter(y_np, pred_closed, s=12, alpha=0.55, marker="x", label="closed-form")
    ax1.set(xlabel="actual target y", ylabel="predicted target",
            title=f"Exercise 1: max parameter diff {ex1['max_abs_diff']:.1e}")
    ax1.legend()
    bars = ax2.bar(["with grad tracking", "under no_grad()"],
                   [ex3["grad_ms"], ex3["nograd_ms"]], color=["tab:red", "tab:green"],
                   label=[f"{int(ex3['nodes_grad'])} graph nodes per forward",
                          f"{int(ex3['nodes_nograd'])} graph nodes per forward"])
    ax2.bar_label(bars, fmt="%.2f ms")
    ax2.set(ylabel="forward pass time (ms, best of 4)", title="Exercise 3: forward-pass cost")
    ax2.legend()
    fig.suptitle("MATH-003 exercise outcomes: autograd fit and no_grad timing")
    save_and_report(fig, path)

def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercises, the figures."""
    set_all_seeds()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    section("MATH-003 - PyTorch Tensors, Autograd, and Computation Graphs")
    print(f"environment: torch {torch.__version__} | numpy {np.__version__} | "
          f"matplotlib {matplotlib.__version__} | cuda available: {torch.cuda.is_available()}")
    section("Scenario 1: tensors and the autograd graph (happy path)")
    s1 = TensorAutogradScenario().run()
    section("Scenario 2: manual training step on an nn.Module (happy path)")
    s2 = ManualTrainingScenario().run()
    section("Scenario 3: pitfalls and edge cases from the card")
    p3 = PitfallScenarios().run()
    eli5_walkthrough()
    section("Exercise 1 solution: linear regression - autograd vs closed form")
    e1 = Exercise1Solution().run()
    section("Exercise 2 solution: numerical gradient check of softmax cross-entropy")
    e2 = Exercise2Solution().run()
    section("Exercise 3 solution: forward-pass timing with and without no_grad")
    e3 = Exercise3Solution().run()
    section("Self-checks (deterministic, seeded results only)")
    all_ok = True
    all_ok &= check("S1: first backward grad == 2.0",
                    abs(s1["grad_accumulated"][0] - 2.0) < 1e-12)
    all_ok &= check("S1: accumulation [2, 4, 6]", s1["grad_accumulated"] == [2.0, 4.0, 6.0])
    all_ok &= check("S1: with zeroing [2, 2, 2]", s1["grad_zeroed"] == [2.0, 2.0, 2.0])
    all_ok &= check("S2: final MSE near noise floor (< 0.05)", s2["final_loss"] < 0.05)
    all_ok &= check("S2: learned weights within 0.1 of the truth",
                    max(abs(a - e) for a, e in zip(s2["learned_w"], TRUE_W)) < 0.1)
    all_ok &= check("S2: cross-entropy loss decreased over 40 steps",
                    s2["ce_losses"][-1] < s2["ce_losses"][0])
    all_ok &= check("S2: no_grad eval loss equals final training loss",
                    abs(float(s2["eval_loss"]) - s2["final_loss"]) < 1e-6)
    all_ok &= check("P1: forgetting zero_grad leaves loss >= 10x higher",
                    p3["broken_loss_history"][-1] > 10 * p3["correct_loss_history"][-1])
    all_ok &= check("E1: autograd matches closed form (max diff < 0.05)",
                    e1["max_abs_diff"] < 0.05)
    all_ok &= check("E2: autograd matches finite differences (< 1e-6)",
                    e2["max_grad_diff"] < 1e-6)
    all_ok &= check("E2: manual CE equals F.cross_entropy (< 1e-12)",
                    e2["ce_value_diff"] < 1e-12)
    all_ok &= check("E2: softmax rows sum to 1 (< 1e-9)", e2["row_sum_err"] < 1e-9)
    all_ok &= check("E3: no_grad builds 0 graph nodes, grad mode > 0",
                    e3["nodes_nograd"] == 0 and e3["nodes_grad"] > 0)
    print("ALL deterministic self-checks passed" if all_ok
          else "SOME SELF-CHECKS FAILED - inspect the output above")
    section("Figures")
    figure_synthetic_dataset(s2["X"], s2["y"], FIGURES_DIR / "MATH003_fig1_synthetic_dataset.png")
    figure_gradient_zeroing(s1, p3, FIGURES_DIR / "MATH003_fig2_gradient_zeroing.png")
    figure_exercise_outcomes(e1, e3, FIGURES_DIR / "MATH003_fig3_exercise_outcomes.png")
    section("Done")
    print(f"figures directory: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
