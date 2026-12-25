"""MATH-014 -- Virtual Environments and Dependency Management (card 14 of 37).
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

A self-contained, offline, CPU-only learning module. It teaches what a virtual
environment is, how to create and activate one, how requirements files differ
from lockfiles, how a dependency resolver picks compatible versions (and how
it reports conflicts), and how to install platform-specific extras
conditionally. The module creates REAL virtual environments inside temporary
directories and probes them, and it simulates pip's resolver in pure Python.

1. Concept Summary (ELI5)
-------------------------
A virtual environment is like giving each of your projects its own lunchbox
instead of letting everyone grab food from one shared table. If project A
needs torch 2.3.0 and project B needs numpy 2.1.3 while the shared table (the
system Python) holds only one copy of each package, somebody's program
breaks. The lunchbox (a `.venv` folder) gets its own `site-packages`
directory, so `pip install` drops packages into the lunchbox, not onto the
shared table. A requirements file is the shopping list ("get torch 2.2 or
newer"), a lockfile is the exact receipt ("we ended up with torch 2.3.0,
tokenizers 0.19.0, numpy 1.26.4, and everything else they dragged in"), and
the dependency resolver is the shop assistant who checks that the whole
shopping list can be served without a fight.

2. Use Cases
------------

**Use case 1 - Preparing a project for reproducibility.**
You finished training a model for a builder project and want to guarantee that the exact same stack can be installed six months from now. Start by creating one virtual environment per project (`python -m venv .venv`), activating it (`source .venv/bin/activate`), and installing only what that project needs. Next, convert loose requirements into exact pins: `pip freeze > requirements.txt` writes lines such as `torch==2.3.0` and `tokenizers==0.19.0`, where `==` means "this exact version, never anything else". A pinned file is your insurance policy: when numpy 3.0 ships with breaking changes, your project keeps installing numpy 1.26.4 and keeps behaving exactly as it did today. This module demonstrates the full loop in code: a small resolver computes a compatible set of versions (torch 2.3.0 pulls numpy>=1.24,<2.1, pandas 2.2.2 pulls numpy>=1.22,<2, so the shared numpy becomes 1.26.4), the pins are written to a requirements file inside a temporary directory, and the file is verified line by line so every entry is an exact `name==version` pin. The same scenario shows the opposite failure mode: leaving `datasets` unpinned lets every fresh machine pick a different version, so two runs of the same script can behave differently. Reproducibility is a property you engineer deliberately, not an accident.

**Use case 2 - Building CI environments.**
Your continuous-integration server starts from a blank machine on every run, so the environment must be buildable with one command and produce the same package set every time. The CI recipe is exactly the card's workflow: `python -m venv .venv`, then `source .venv/bin/activate`, then `pip install -r requirements.txt` -- or, inside scripts, simply call `.venv/bin/python` directly, which is what this module does with `subprocess`, because activation only edits the parent shell's PATH. With a lockfile committed to the repository, the CI run installs tokenizers 0.19.0 today, tomorrow, and after numpy 3.0 ships, so a green test means your code works -- not that the internet happened to serve compatible versions that night. Without pins, the same commit can pass on Monday and fail on Wednesday because a transitive dependency published a breaking release: the classic "nothing changed in my code" incident. This module's `ReproducibilityChecker` models the CI gate: it reads requirement lines, reads lockfile lines, and refuses to say "reproducible" when a pin is missing, when a version drifted (machine B quietly resolved numpy 2.1.3 while the lockfile says 1.26.4), or when the lockfile itself is absent. Running the module shows all three verdicts on synthetic data, including the failure message a CI log would print before the job turns red.

**Use case 3 - Onboarding collaborators.**
A new teammate clones your repository on day one and wants a working environment before lunch. If the README says only "pip install torch transformers", their machine resolves whatever was published that morning, and their first bug report may be a version mismatch that never existed on your machine -- the exact "works on my machine" trap the card warns about. A proper onboarding needs three artifacts: a virtual-environment convention (`python -m venv .venv`, `source .venv/bin/activate`), a pinned requirements or lockfile (`pip freeze > requirements.txt`, entries like `torch==2.3.0` and `tokenizers==0.19.0`), and a one-line verification step proving the fresh environment matches the project's pins. This module builds all three: the `VenvSandbox` class creates a real `.venv` inside a temporary directory, writes a pinned requirements file from the resolver's output, and re-reads the file to confirm that every line is an exact `name==version` pin and that the pinned set equals the resolved set. The ELI5 walkthrough narrates the same story in plain words -- lunchboxes, shopping lists, receipts -- so a beginner can explain to a colleague why step one is always "make your own environment, never install into the shared system Python". After running this module once, a newcomer can reproduce the whole ceremony from memory.

**Use case 4 - Diagnosing dependency conflicts with a resolver.**
Two packages you want make incompatible demands: your project asks for `torch==2.3.0`, a teammate's utility asks for `numpy>=2.1`, and torch 2.3.0 itself requires `numpy>=1.24,<2.1`. No single numpy can satisfy both, and the failure appears at the worst moment -- mid-install, or worse, as a runtime `ImportError` on a fresh machine. A dependency resolver is the component that catches this before installation finishes: it collects every constraint from every package, intersects the allowed version ranges, and picks one version per package, or explains precisely why that is impossible. This module implements a small but honest resolver (`DependencyResolver`) over a synthetic package index: it keeps the highest version satisfying all constraints, re-evaluates a package when a later constraint arrives (watch numpy get downgraded from 2.1.3 to 1.26.4 once torch 2.2.2 appears), and raises `ResolutionConflict` with a report listing each constraint with its source plus every rejected candidate version and the reason. The printed conflict reads like a real pip error, teaching learners to read resolver output instead of fearing it. The same machinery explains why lockfiles exist: the resolver's answer is recorded so it never has to be recomputed differently on another machine.

**Use case 5 - Managing platform-specific extras.**
ML stacks are not platform-neutral: MLX publishes wheels only for Apple Silicon, CUDA builds of torch only make sense next to an NVIDIA driver, and the MPS backend exists only on macOS. If your requirements file installs mlx unconditionally, every Linux CI runner and every Windows laptop fails at install time -- the card's pitfall "installing MLX unconditionally". The fix is a conditional extra: a named group of packages that the install step adds only when the platform matches, so Apple Silicon laptops get `mlx==0.14.3` while Linux servers simply skip it. This module models the whole decision as pure, platform-agnostic logic: `PlatformExtras.conditional_specs(platform)` returns the extra only for `apple_silicon`, an install plan reports exactly what would be installed and what would be skipped on each of four platforms, and the resolver enforces the rule mechanically -- asking it for `mlx` while resolving for platform `linux` raises an informative conflict naming the platforms the package actually supports. The lesson generalizes: any dependency that depends on hardware or operating system (GPU wheels, Metal kernels, platform audio libraries) belongs behind a condition, and "it works on every supported platform" is a claim you test, not assume. Afterwards, guarding the extra with a platform check feels like the obvious move.

**Use case 6 - Detecting a forgotten activation.**
You run `python train.py`, see an ImportError for a package you installed yesterday, and lose an hour -- because your shell quietly used the system interpreter while your packages live in `.venv`. Activation is only a convenience that prepends the venv to PATH; forgetting it, or running a script from an IDE configured with a different interpreter, sends your imports to the wrong `site-packages`. The reliable check uses two attributes: inside a virtual environment `sys.prefix` differs from `sys.base_prefix`; on the shared system interpreter the two are equal. This module demonstrates the check concretely by creating a real venv and probing both interpreters: the system Python reports identical prefix and base_prefix (isolated: no), while the venv's Python reports a prefix pointing inside the temporary `.venv` directory and a base_prefix pointing at the system installation (isolated: yes). It then simulates the mistake itself -- probing the system binary as if a fresh shell had typed `python` -- and prints the diagnosis you would want in a log: which executable ran, what its prefix was, and the one-line fix (`source .venv/bin/activate`, or call `.venv/bin/python` explicitly). The `activation_verdict` helper turns the comparison into a sentence you can drop into any entry-point script as a guard that fails fast.

**Use case 7 - Auditing environments for version drift.**
Six weeks after the project started, "the same" code produces different numbers on two laptops. Nothing changed in the repository -- but machine A installed from the lockfile while machine B ran a bare `pip install datasets` on a Tuesday, and now B quietly runs numpy 2.1.3 where A runs 1.26.4. Mixed installs like this (some pinned, some latest) plus global installs leaking into a venv are the drift patterns the card calls pitfalls. An audit compares two environments line by line: every package both machines share must carry the same exact pin, and every requirement in the project file must be satisfied by the lockfile. This module implements that audit on requirement strings: `ReproducibilityChecker.check` parses pins like `numpy==1.26.4`, verifies each against the requirement specs (exact `==` or ranges like `>=1.24,<2.1`), reports a drifted pin as a hard problem, and treats a missing lockfile as an outright failure because a fresh machine then resolves whatever is newest. The mixed-install audit simulates the same package existing as 2.1.3 globally and 1.26.4 in the venv, showing how the wrong interpreter silently selects the global one. This is what the card's evaluation means by "same versions on Linux and macOS" -- a claim verified with a script, not a shrug.

3. Assumptions
--------------
- Interpreter: Python 3.12.x on Linux (sandbox: 3.12.16), CPU-only, no network
  at run time; the module is expected to run under the SYSTEM python3
  (sys.prefix == sys.base_prefix), which the live probe verifies.
- Libraries: matplotlib 3.9.2 with the headless Agg backend; numpy is imported
  only to honor the curriculum seed convention (every output here is
  deterministic; no stochastic results are produced, so no tolerances apply).
- pip is NEVER asked to install anything (offline): every `pip install ...`
  line in the output is printed TEXT; pins come from the resolver simulation
  or from reading real `pip list` / `pip freeze` output of a fresh venv.
- TWO real venvs are created with `sys.executable -m venv` (the same thing as
  `python3 -m venv`) inside tempfile.TemporaryDirectory sandboxes and are
  fully deleted afterwards; nothing outside `figures/` and temp dirs is
  written. Total runtime is dominated by venv creation (well under 120 s).
- The package registry is a hand-authored SYNTHETIC index for teaching, not a
  PyPI mirror; a few versions match real releases named by the card
  (torch==2.3.0, tokenizers==0.19.0) for familiarity.
- Interpretation of the card: "uv" and "pip-tools" are real lockfile tools
  mentioned as text only; the lockfile concept is modeled as a pip-freeze
  style list of exact `name==version` lines.
- Interpretation: "reproduce on a second machine" is simulated by comparing
  requirement strings against lockfile strings, because a real reproduction
  needs network installs, which are impossible here.
- Interpretation: platforms are modeled as the four strings linux,
  macos_intel, apple_silicon, windows; in the registry mlx exists only for
  apple_silicon (mirroring reality), so forcing it elsewhere fails.

4. Source Datasets
------------------
- Dataset A, "synthetic package registry": origin hand-authored in this module
  (see `build_registry()`); no randomness is involved, and the curriculum seed
  42 is still fixed at import and in every entry point. License: generated by
  this module, CC0. Size: 8 package names, 15 releases. Schema per release:
  name, version, depends (list of (package, spec) pairs such as
  ("numpy", ">=1.24,<2.1")), platforms.
- Dataset B, "live interpreter probe": observed at run time from the real
  machine -- sys.executable / sys.prefix / sys.base_prefix of the system
  interpreter and of the freshly created venv interpreter, plus the venv's
  `pip list` output. These are environment facts, not authored data: exact
  paths and the bundled pip version are machine-specific, the relationships
  (isolated or not, empty freeze) are not.
- Dataset C, "builder-project requirement and lockfile strings": authored in
  this module for the reproducibility scenarios (7 pinned requirement lines,
  one matching lockfile, one drifted variant). License: generated by this
  module, CC0.
- No sklearn datasets are needed: the topic is packaging, not modeling.

5. Working Code
---------------
- `parse_version` / `compare_versions` / `Requirement` / `parse_requirement`
  parse specs like `numpy>=1.24,<2` with TypeError/ValueError validation.
- `Release` / `build_registry` -- the synthetic package index.
- `DependencyResolver` -- happy-path resolution (highest version satisfying
  every constraint), a downgrade when a later constraint arrives, and
  `ResolutionConflict` reports for conflicting requirements and for
  platform mismatches (mlx on linux).
- `PlatformExtras` -- conditional install plans (the Apple Silicon extra).
- `probe_interpreter` / `InterpreterReport` / `VenvSandbox` -- real venv
  creation in a temp dir, live probing of both interpreters, pip list /
  pip freeze of the fresh venv, and the forgot-to-activate diagnosis.
- `MixedInstallAuditor` -- simulation of mixing global and virtual installs.
- `ReproducibilityChecker` / `LockfileReport` -- requirements vs lockfile
  verification: exact-pin match, unpinned notes, version drift, and the
  missing-lockfile failure.
- `Exercise1Solution`, `Exercise2Solution`, `Exercise3Solution`.

6. ELI5 Code Walkthrough
------------------------
See `eli5_walkthrough()` near the bottom of this file: it narrates the
shared table, the lunchboxes, the name-tag check (sys.prefix), the shopping
list vs the receipt, and the shop assistant, using toy dictionaries.

7. Visualization
----------------
Saved into `figures/` next to this file (dpi=120, Agg backend):
- figures/MATH014_fig1_venv_isolation.png -- the version each interpreter
  would import: one column per environment (system vs. two project venvs),
  with the live probe verdict embedded in the caption.
- figures/MATH014_fig2_dependency_graph.png -- the resolver's chosen
  dependency graph for the builder project: direct requirements vs.
  transitive dependencies, constraint specs on every edge.

8. Expected Outcomes
--------------------
All results are deterministic (no tolerances); only probe paths and the
bundled pip version are machine-specific.
- Happy path resolves exactly 7 packages: datasets==2.19.1, numpy==1.26.4,
  pandas==2.2.2, safetensors==0.4.3, tokenizers==0.19.0, torch==2.3.0,
  transformers==4.41.2 (4 requested, 3 pulled in transitively).
- Conflict case (torch==2.3.0 + numpy>=2.1) raises ResolutionConflict
  listing both constraints with their sources and every rejected numpy
  version with a reason.
- Downgrade case (bare numpy + torch==2.2.2): numpy 2.1.3 -> 1.26.4 once
  torch's numpy>=1.21,<2 constraint arrives; final pins numpy==1.26.4,
  torch==2.2.2.
- Platform extras: the mlx extra installs only on apple_silicon and is
  skipped on linux/macos_intel/windows; resolving ["mlx"] on linux raises a
  conflict naming apple_silicon; base + extra on apple_silicon resolves 8
  packages including mlx==0.14.3.
- Live venv: system report has sys.prefix == sys.base_prefix (NOT isolated);
  the venv report has sys.prefix inside the temp .venv and !=
  sys.base_prefix (isolated); a fresh venv's pip freeze prints nothing and
  pip list shows only pip (version varies by machine).
- Reproducibility: loose requirements + matching lockfile -> REPRODUCIBLE
  (with an unpinned note for datasets); machine A pins vs drifted machine B
  lockfile -> NOT REPRODUCIBLE (numpy drift named); missing lockfile ->
  NOT REPRODUCIBLE.
- Exercise 1 writes 7 exact pins and verifies line format plus set equality;
  exercise 2 prints PASS / FAIL (drift) / FAIL (missing lockfile);
  exercise 3 prints per-platform plans and proves the wrong-platform
  rejection.
- Both figure files exist and are non-blank.

9. Exercises
------------
Exercise 1 (create and pin): create a real venv in a temporary directory,
resolve the builder requirements, and write a pinned requirements.txt;
verify that every line is an exact `name==version` pin and that the pinned
set equals the resolved set. Hint: reuse VenvSandbox and compare its empty
`pip freeze` with your file to feel the list-vs-receipt difference.
Exercise 2 (reproduce on a second machine): given machine A's pins and
machine B's lockfile, detect the drifted package and explain it; then make
the check fail for a machine that committed no lockfile at all. Hint: one
drifted line is enough -- what does numpy==2.1.3 do to numpy==1.26.4?
Exercise 3 (conditional extra): write platform-agnostic logic that adds the
mlx extra only on Apple Silicon, and prove that forcing it on linux fails
loudly. Hint: keep it pure logic over platform strings; let the resolver,
not an if-statement in the install script, have the final word.

10. Exercise Solutions
----------------------
Implemented as runnable dataclasses in this same file (per the curriculum
request): Exercise1Solution, Exercise2Solution, Exercise3Solution. main()
executes all three after the teaching scenarios.
"""

# =====================================================================
# Module : MATH-014 - Virtual Environments and Dependency Management
# Author : AI Curriculum Generator, 2025
# Purpose: teach venv isolation, requirements pinning, lockfiles,
#          dependency resolution and platform extras with a safe,
#          CPU-only, offline simulation (plus real venvs in temp dirs).
# =====================================================================

from __future__ import annotations

import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: must be selected BEFORE pyplot

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

# Curriculum convention: fix the seed at import AND in every entry point.
# This module's outputs are fully deterministic anyway; the seeds guarantee
# that any stochastic API called by future edits also stays reproducible.
random.seed(42)
np.random.seed(42)

FIGURES_DIR = Path(__file__).resolve().parent / "figures"
KNOWN_PLATFORMS = ("linux", "macos_intel", "apple_silicon", "windows")
PIN_RE = re.compile(r"^[A-Za-z0-9_.-]+==\d+(?:\.\d+)*$")  # exact pin line


def validate_platform(platform: str) -> None:
    """Reject unknown platform strings with an informative error."""
    if not isinstance(platform, str):
        raise TypeError(f"platform must be a str, got {type(platform).__name__}")
    if platform not in KNOWN_PLATFORMS:
        raise ValueError(f"unknown platform {platform!r}; expected one of {KNOWN_PLATFORMS}")


# --------------------------------------------------------------------------
# Version math and requirement parsing
# --------------------------------------------------------------------------

def parse_version(version: str) -> tuple[int, ...]:
    """'1.26.4' -> (1, 26, 4). WHY tuples: Python compares them exactly like
    version numbers (2.1.3 < 2.10.0 because (2,1,3) < (2,10,0))."""
    if not isinstance(version, str):
        raise TypeError(f"version must be a str, got {type(version).__name__}")
    try:
        return tuple(int(part) for part in version.strip().split("."))
    except ValueError as exc:
        raise ValueError(f"version {version!r} is not dotted integers") from exc


_OPS = {
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    "<": lambda a, b: a < b,
}


def compare_versions(version: str, op: str, target: str) -> bool:
    """True when `version OP target` holds, e.g. compare('1.26', '>=', '1.24')."""
    if op not in _OPS:
        raise ValueError(f"unknown operator {op!r}; expected one of {sorted(_OPS)}")
    return _OPS[op](parse_version(version), parse_version(target))


@dataclass(frozen=True)
class Requirement:
    """One package specification, e.g. torch==2.3.0 or numpy>=1.24,<2.

    `constraints` is a tuple of (operator, version) pairs; an empty tuple
    means "any version" (a bare name like `datasets`).
    """

    name: str
    constraints: tuple[tuple[str, str], ...] = ()

    def satisfies(self, version: str) -> bool:
        """True when `version` satisfies every constraint of this spec."""
        return all(compare_versions(version, op, target) for op, target in self.constraints)


_REQ_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)\s*(.*)$")


def parse_requirement(spec: str) -> Requirement:
    """Parse 'name==1.0', 'name>=1.24,<2' or bare 'name' into a Requirement."""
    if not isinstance(spec, str):
        raise TypeError(f"requirement spec must be a str, got {type(spec).__name__}")
    match = _REQ_RE.match(spec)
    if not match or not match.group(1):
        raise ValueError(f"cannot parse requirement spec: {spec!r}")
    name, rest = match.group(1), match.group(2).strip()
    constraints: list[tuple[str, str]] = []
    if rest:
        for part in rest.split(","):
            cm = re.match(r"^(==|!=|>=|<=|>|<)\s*([0-9][0-9.]*)$", part.strip())
            if not cm:
                raise ValueError(f"cannot parse constraint {part!r} inside {spec!r}")
            constraints.append((cm.group(1), cm.group(2)))
    return Requirement(name=name.lower(), constraints=tuple(constraints))


def _constraint_text(spec: str) -> str:
    """'numpy>=1.24,<2' -> '>=1.24,<2'; bare 'datasets' -> '(any version)'."""
    req = parse_requirement(spec)
    if not req.constraints:
        return "(any version)"
    return ",".join(f"{op}{version}" for op, version in req.constraints)


# --------------------------------------------------------------------------
# Synthetic package registry (Dataset A)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Release:
    """One releasable version of a package in the synthetic index."""

    name: str
    version: str
    depends: tuple[tuple[str, str], ...] = ()      # e.g. (("numpy", ">=1.24,<2.1"),)
    platforms: tuple[str, ...] = ("any",)           # "any" = installable everywhere


def build_registry() -> dict[str, tuple[Release, ...]]:
    """Hand-authored synthetic package index (NOT a PyPI mirror).

    WHY a fixed table: the lesson is the resolution LOGIC, so the data must
    be identical on every run and every machine. A few versions match real
    releases named by the card (torch 2.3.0, tokenizers 0.19.0) so learners
    recognize them; the dependency edges are chosen to make the interesting
    cases (shared numpy, conflict, downgrade, platform extra) reachable.
    """
    # (name, version, {dependency: spec}, [platforms])
    rows: list[tuple[str, str, dict[str, str], list[str]]] = [
        ("numpy", "1.23.5", {}, []),
        ("numpy", "1.24.4", {}, []),
        ("numpy", "1.26.4", {}, []),
        ("numpy", "2.1.3", {}, []),
        ("torch", "2.1.2", {"numpy": ">=1.21"}, []),
        ("torch", "2.2.2", {"numpy": ">=1.21,<2"}, []),
        ("torch", "2.3.0", {"numpy": ">=1.24,<2.1"}, []),
        ("tokenizers", "0.15.2", {}, []),
        ("tokenizers", "0.19.0", {}, []),
        ("transformers", "4.38.2", {"tokenizers": ">=0.14,<0.19", "numpy": ">=1.17"}, []),
        ("transformers", "4.41.2", {"tokenizers": ">=0.19,<0.20", "numpy": ">=1.17"}, []),
        ("safetensors", "0.4.3", {}, []),
        ("pandas", "2.2.2", {"numpy": ">=1.22,<2"}, []),
        ("datasets", "2.19.1", {"pandas": ">=2.0"}, []),
        ("mlx", "0.14.3", {}, ["apple_silicon"]),
    ]
    grouped: dict[str, list[Release]] = {}
    for name, version, deps, platforms in rows:
        plats = tuple(platforms) if platforms else ("any",)
        grouped.setdefault(name, []).append(
            Release(name, version, tuple(deps.items()), plats))
    return {name: tuple(releases) for name, releases in grouped.items()}


# --------------------------------------------------------------------------
# The dependency resolver (happy path + edge cases)
# --------------------------------------------------------------------------

class ResolutionConflict(ValueError):
    """No compatible set of package versions exists.

    Subclasses ValueError so a plain `except ValueError` also catches it,
    while giving precise callers an exact type to catch.
    """


@dataclass
class DependencyResolver:
    """A tiny educational resolver: pip's brain, minus backtracking.

    Rules: collect constraints in arrival order; always keep the HIGHEST
    version satisfying every constraint seen so far; re-evaluate a package
    when a later constraint arrives (it may be downgraded); when no
    candidate survives, raise ResolutionConflict with a full report.
    Simplification vs. real pip: we never undo dependencies of an abandoned
    version (our synthetic data never needs that step).
    """

    registry: dict[str, tuple[Release, ...]]
    platform: str = "linux"
    downgrades: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        validate_platform(self.platform)

    def resolve(self, specs: list[str] | tuple[str, ...]) -> dict[str, str]:
        """Return {package: version} -- one exact, compatible version each."""
        if not isinstance(specs, (list, tuple)):
            raise TypeError(f"specs must be a list of requirement strings, "
                            f"got {type(specs).__name__}")
        if not specs:
            raise ValueError("resolve() needs at least one requirement string")
        for spec in specs:
            if not isinstance(spec, str):
                raise TypeError(f"each requirement must be a str, "
                                f"got {type(spec).__name__}: {spec!r}")
        constraints: dict[str, list[tuple[str, str]]] = {}   # name -> [(spec, source)]
        chosen: dict[str, str] = {}
        queue: list[tuple[str, str]] = [(s, "direct requirement") for s in specs]
        queued: set[tuple[str, str]] = set(queue)
        while queue:
            spec, source = queue.pop(0)
            req = parse_requirement(spec)
            constraints.setdefault(req.name, []).append((spec, source))
            candidates = self._candidates(req.name, constraints[req.name])
            if not candidates:
                raise ResolutionConflict(self._explain(req.name, constraints[req.name]))
            best = candidates[0]
            if req.name in chosen and chosen[req.name] != best.version:
                # constraints only accumulate, so a changed pick is a downgrade
                self.downgrades.append(
                    f"{req.name} {chosen[req.name]} -> {best.version} "
                    f"(new constraint {_constraint_text(spec)} from {source})")
            chosen[req.name] = best.version
            for dep_name, dep_spec in best.depends:  # enqueue this release's deps
                entry = (f"{dep_name}{dep_spec}",
                         f"required by {req.name}=={best.version}")
                if entry not in queued:
                    queued.add(entry)
                    queue.append(entry)
        return dict(sorted(chosen.items()))

    def _candidates(self, name: str,
                    pairs: list[tuple[str, str]]) -> list[Release]:
        """Releases of `name` installable here that satisfy every constraint,
        ordered highest version first."""
        out = [rel for rel in self.registry.get(name, ())
               if (self.platform in rel.platforms or "any" in rel.platforms)
               and all(parse_requirement(s).satisfies(rel.version) for s, _ in pairs)]
        out.sort(key=lambda rel: parse_version(rel.version), reverse=True)
        return out

    def _explain(self, name: str, pairs: list[tuple[str, str]]) -> str:
        """Human-readable conflict report (like a pip error, but teachable)."""
        all_releases = self.registry.get(name, ())
        if not all_releases:
            return (f"ResolutionConflict: package {name!r} is not in the registry.\n"
                    f"  known packages: {', '.join(sorted(self.registry))}")
        if not any(self.platform in r.platforms or "any" in r.platforms
                   for r in all_releases):
            plats = ", ".join(sorted({p for r in all_releases for p in r.platforms}))
            return (f"ResolutionConflict: cannot install {name!r} on platform "
                    f"{self.platform!r}.\n"
                    f"  {name} is published only for: {plats}.\n"
                    f"  fix: make it a conditional platform extra instead of an "
                    f"unconditional requirement.")
        lines = [f"ResolutionConflict: no version of {name!r} satisfies all constraints:"]
        lines += [f"  - {_constraint_text(spec):<16} from {source}"
                  for spec, source in pairs]
        lines.append(f"  candidate versions of {name!r} on platform {self.platform!r}:")
        for rel in all_releases:
            if self.platform not in rel.platforms and "any" not in rel.platforms:
                lines.append(f"    {rel.version}: not published for "
                             f"platform {self.platform!r}")
                continue
            reasons = [f"fails {_constraint_text(spec)} (from {source})"
                       for spec, source in pairs
                       if not parse_requirement(spec).satisfies(rel.version)]
            lines.append(f"    {rel.version}: "
                         + ("; ".join(reasons) if reasons else "ok"))
        lines.append("  fix: relax or remove one constraint, or pick a version of "
                     "the package that imposes it.")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Platform extras (conditional installs)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PlatformExtras:
    """A conditional package group: installed only on matching platforms.

    Real-world parallels from the card: MLX (Apple Silicon only), CUDA
    wheels (NVIDIA Linux/Windows), MPS (macOS). Installing them
    unconditionally is the card pitfall "installing MLX unconditionally".
    """

    name: str = "mlx"
    specs: tuple[str, ...] = ("mlx==0.14.3",)
    platforms: tuple[str, ...] = ("apple_silicon",)

    def conditional_specs(self, platform: str) -> tuple[str, ...]:
        """Extra specs for this platform (empty tuple when it does not apply)."""
        validate_platform(platform)
        return self.specs if platform in self.platforms else ()

    def install_plan(self, base_specs: list[str],
                     platform: str) -> tuple[list[str], list[str]]:
        """Return (install-now, skip-because-wrong-platform) for base + extra."""
        validate_platform(platform)
        skipped = list(self.specs) if platform not in self.platforms else []
        return list(base_specs) + list(self.conditional_specs(platform)), skipped


# --------------------------------------------------------------------------
# Live interpreter probing and the real venv sandbox
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class InterpreterReport:
    """Facts about one Python interpreter -- the name tag on a lunchbox."""

    label: str
    executable: str
    prefix: str
    base_prefix: str

    @property
    def is_isolated(self) -> bool:
        """THE isolation test: a venv has sys.prefix != sys.base_prefix."""
        return self.prefix != self.base_prefix

    def describe(self) -> str:
        """Four-line report of the interpreter's identity."""
        state = ("ISOLATED -- own site-packages" if self.is_isolated
                 else "NOT isolated -- shared system site-packages")
        return (f"{self.label}:\n"
                f"  sys.executable  = {self.executable}\n"
                f"  sys.prefix      = {self.prefix}\n"
                f"  sys.base_prefix = {self.base_prefix}\n"
                f"  -> {state}")

    def activation_verdict(self) -> str:
        """Diagnosis for the classic 'I forgot to activate' mistake."""
        if self.is_isolated:
            return (f"OK: {self.label} -- sys.prefix != sys.base_prefix, so "
                    "imports come from this environment's own site-packages.")
        return (f"PROBLEM: {self.label} -- sys.prefix == sys.base_prefix, so you "
                "are on the SHARED system interpreter: the venv is not active "
                "for this command.\n"
                "  fix: `source .venv/bin/activate`, or call .venv/bin/python "
                "directly (what subprocess-based tools should do).")


def probe_interpreter(python_cmd: list[str], label: str,
                      timeout: int = 30) -> InterpreterReport:
    """Run a Python binary and report its identity attributes.

    WHY subprocess: this is exactly what happens when you type `python ...`
    in a shell -- a NEW process starts, and only ITS sys values matter.
    """
    code = "import sys; print(sys.executable); print(sys.prefix); print(sys.base_prefix)"
    proc = subprocess.run([*python_cmd, "-c", code], capture_output=True,
                          text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"probing {' '.join(python_cmd)} failed:\n"
                           + (proc.stderr or "")[-300:])
    lines = [line.strip() for line in proc.stdout.splitlines()[:3]]
    return InterpreterReport(label, lines[0], lines[1], lines[2])


class VenvSandbox:
    """A REAL virtual environment created inside a throwaway directory.

    Card shell workflow -> what this class does instead:
      python -m venv .venv      -> subprocess [sys.executable, -m, venv, dir]
      source .venv/bin/activate -> NOT needed here: we call .venv/bin/python
                                   directly, because activation only edits the
                                   parent shell's PATH (a child process never
                                   inherits that edit)
      pip list / pip freeze     -> <venv>/bin/python -m pip ...
    Everything lives inside one tempfile.TemporaryDirectory, so closing the
    sandbox deletes the venv completely and nothing outside temp dirs + the
    figures folder is ever written.
    """

    def __init__(self, label: str = ".venv", timeout: int = 120) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="math014_")
        self.root = Path(self._tmp.name)
        self.venv_dir = self.root / label
        self.timeout = timeout

    def __enter__(self) -> "VenvSandbox":
        return self.create()

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Delete the whole sandbox (the venv included) -- full cleanup."""
        self._tmp.cleanup()

    def create(self) -> "VenvSandbox":
        """Create the venv (the exact equivalent of `python3 -m venv .venv`)."""
        proc = subprocess.run([sys.executable, "-m", "venv", str(self.venv_dir)],
                              capture_output=True, text=True, timeout=self.timeout)
        if proc.returncode != 0:
            raise RuntimeError("venv creation failed:\n" + (proc.stderr or "")[-400:])
        return self

    @property
    def python(self) -> Path:
        """The venv's own interpreter -- the reliable 'activated' way."""
        return self.venv_dir / "bin" / "python"

    def run(self, args: list[str], timeout: int = 60) -> str:
        """Run the venv python with CLI args; return stdout (checked)."""
        proc = subprocess.run([str(self.python), *args], capture_output=True,
                              text=True, timeout=timeout)
        if proc.returncode != 0:
            raise RuntimeError(f"{self.python} failed:\n" + (proc.stderr or "")[-400:])
        return proc.stdout.strip()

    def probe(self) -> InterpreterReport:
        """InterpreterReport of the venv's own python binary."""
        return probe_interpreter([str(self.python)],
                                 f"venv '{self.venv_dir.name}' (real, in temp dir)")

    def pip_list(self) -> dict[str, str]:
        """Installed packages as {'name': 'version'} (a fresh venv: pip only)."""
        pkgs: dict[str, str] = {}
        for line in self.run(["-m", "pip", "list", "--format=freeze"]).splitlines():
            if "==" in line:
                name, version = line.split("==", 1)
                pkgs[name.strip()] = version.strip()
        return pkgs

    def pip_freeze(self) -> list[str]:
        """`pip freeze` output -- exact pins of everything installed."""
        return [line for line in self.run(["-m", "pip", "freeze"]).splitlines()
                if line.strip()]

    def write_requirements(self, lines: list[str]) -> Path:
        """Write requirements.txt inside the sandbox and return its path."""
        path = self.root / "requirements.txt"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path


@dataclass
class MixedInstallAuditor:
    """Simulation of the 'mixing global and virtual installs' pitfall.

    `system_installed` models the shared interpreter's site-packages,
    `venv_installed` the project venv. Same name with different versions in
    the two is exactly how silent bugs are born: the wrong interpreter
    imports the global version without any error message.
    """

    system_installed: dict[str, str]
    venv_installed: dict[str, str]

    def audit(self) -> list[str]:
        """Human-readable findings, one string per package-overlap decision."""
        findings: list[str] = []
        for name in sorted(set(self.system_installed) & set(self.venv_installed)):
            sys_v, venv_v = self.system_installed[name], self.venv_installed[name]
            if sys_v != venv_v:
                findings.append(
                    f"CONFLICT {name}: system has {sys_v}, venv has {venv_v}. A\n"
                    f"  script started with the wrong interpreter silently "
                    f"imports {sys_v}.")
        for name in sorted(set(self.system_installed) - set(self.venv_installed)):
            findings.append(
                f"GLOBAL-ONLY {name}=={self.system_installed[name]}: installed on "
                f"the shared\n  interpreter; the project does not own it, so a "
                f"fresh machine will lack it.")
        for name in sorted(set(self.venv_installed) - set(self.system_installed)):
            findings.append(f"OK {name}=={self.venv_installed[name]}: "
                            "owned by the venv only.")
        if not findings:
            findings.append("OK: no overlap between system and venv installs.")
        return findings


# --------------------------------------------------------------------------
# Lockfiles and reproducibility
# --------------------------------------------------------------------------

@dataclass
class LockfileReport:
    """Outcome of a reproducibility check (ok=False means 'not reproducible')."""

    ok: bool
    problems: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


class ReproducibilityChecker:
    """Verifies that a lockfile (pip-freeze style pins) satisfies requirements.

    A requirements file lists what YOU asked for (often loose, e.g. torch>=2.2).
    A lockfile records what the resolver ACTUALLY installed -- exact pins for
    the whole dependency graph (torch==2.3.0, numpy==1.26.4, pandas==2.2.2,
    ...). Reproducibility means: every requirement is satisfied by the
    lockfile, nothing is missing, and nothing is left to chance.
    """

    @staticmethod
    def requirements_to_lockfile(resolved: dict[str, str]) -> list[str]:
        """Turn a resolver result into pip-freeze-style lockfile lines."""
        return [f"{name}=={version}" for name, version in sorted(resolved.items())]

    @staticmethod
    def check(requirement_lines: list[str] | tuple[str, ...],
              lockfile_lines: list[str] | tuple[str, ...]) -> LockfileReport:
        """Check every requirement line against the lockfile's exact pins."""
        if not isinstance(requirement_lines, (list, tuple)) or \
                not isinstance(lockfile_lines, (list, tuple)):
            raise TypeError("check() takes two lists of requirement/pin strings")
        problems: list[str] = []
        notes: list[str] = []
        pins: dict[str, str] = {}
        for raw in lockfile_lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue  # comments and blank lines are legal in lockfiles
            if "==" not in line:
                problems.append(f"lockfile line is not an exact pin: {line!r}")
                continue
            name, version = line.split("==", 1)
            pins[name.strip().lower()] = version.strip()
        if not pins:
            problems.append("lockfile contains no pins: a fresh machine has "
                            "nothing exact to install.")
        for raw in requirement_lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            req = parse_requirement(line)
            if not req.constraints:
                notes.append(f"'{line}' is unpinned; reproducibility relies on "
                             f"the lockfile alone.")
            if req.name not in pins:
                problems.append(f"lockfile is missing {req.name!r} "
                                f"(required as '{line}').")
            elif not req.satisfies(pins[req.name]):
                problems.append(f"version drift: requirements ask for '{line}' "
                                f"but the lockfile pins {req.name}=={pins[req.name]}.")
        return LockfileReport(ok=not problems, problems=problems, notes=notes)

    @staticmethod
    def check_files(requirements_path: Path, lockfile_path: Path) -> LockfileReport:
        """File-level variant: a missing lockfile is itself a failure."""
        if not lockfile_path.exists():
            return LockfileReport(
                ok=False,
                problems=[f"lockfile not found: {lockfile_path}. Without a "
                          "committed lockfile a fresh machine resolves whatever "
                          "is newest and reproducibility is lost (card pitfall: "
                          "'omitting lockfiles')."])
        req_lines = requirements_path.read_text(encoding="utf-8").splitlines()
        lock_lines = lockfile_path.read_text(encoding="utf-8").splitlines()
        return ReproducibilityChecker.check(req_lines, lock_lines)


# --------------------------------------------------------------------------
# ELI5 walkthrough
# --------------------------------------------------------------------------

def eli5_walkthrough() -> None:
    """Narrate the topic for a 5-year-old: tables, lunchboxes, lists, receipts."""
    random.seed(42)
    np.random.seed(42)
    print("Step 1 -- one shared table (the system python) can serve only one menu")
    shared = {"numpy": "2.1.3", "torch": "2.1.2"}
    print("  project A wants torch 2.3.0, project B wants numpy 1.26.4,")
    print(f"  but the one shared table only holds: {shared}")
    print("  -> two projects, one table: somebody's program always breaks")
    print()
    print("Step 2 -- give every project its own lunchbox (a virtual environment)")
    lunchbox_a = {"numpy": "1.26.4", "torch": "2.3.0"}
    lunchbox_b = {"numpy": "2.1.3"}
    print(f"  lunchbox A (project A's .venv): {lunchbox_a}")
    print(f"  lunchbox B (project B's .venv): {lunchbox_b}")
    print("  -> pip install now drops packages into a lunchbox, never onto the table")
    print()
    print("Step 3 -- read the name tag (sys.prefix) before you eat")
    print("  system python: sys.prefix == sys.base_prefix  -> eating from the shared table")
    print("  venv python:   sys.prefix != sys.base_prefix  -> eating from your lunchbox")
    print("  -> this module runs that exact test live on a real venv (scenario 4)")
    print()
    print("Step 4 -- the shopping list (requirements.txt) vs the receipt (lockfile)")
    shopping_list = ["torch>=2.2", "datasets"]
    receipt = ["torch==2.3.0", "datasets==2.19.1", "pandas==2.2.2", "numpy==1.26.4"]
    print(f"  shopping list (what you ask for): {shopping_list}")
    print("  receipt (what you ACTUALLY got, exact versions):")
    for line in receipt:
        print(f"    {line}")
    print("  -> the receipt lists packages you never wrote down yourself,")
    print("     because torch and datasets dragged them along")
    print()
    print("Step 5 -- the shop assistant (the resolver) checks the whole list at once")
    print("  assistant: 'torch 2.3.0 needs numpy>=1.24,<2.1 ...'")
    print("  assistant: 'pandas 2.2.2 needs numpy>=1.22,<2 ...'")
    print("  assistant: 'so numpy 1.26.4 for everybody -- one version, no fighting!'")
    print("  -> if the list were impossible, the assistant refuses and explains why")
    print("     (that is exactly our ResolutionConflict from scenario 2)")


# --------------------------------------------------------------------------
# Exercise solutions
# --------------------------------------------------------------------------

@dataclass
class Exercise1Solution:
    """Card exercise 1: 'Create an environment and freeze dependencies.'

    Creates a REAL venv in a temp dir, writes a pinned requirements.txt from
    the resolver's happy-path result, then verifies the file: every line is
    an exact `name==version` pin and the pin set equals the resolved set.
    Offline: `pip install` is never run, so `pip freeze` of the fresh env is
    empty -- the file we write is the PIN LIST the project would commit.
    """

    requirements: tuple[str, ...] = ("torch>=2.2", "transformers>=4.40",
                                     "datasets", "safetensors")

    def run(self) -> dict[str, str]:
        """Do the exercise and print the verification steps."""
        resolved = DependencyResolver(build_registry(), platform="linux").resolve(
            list(self.requirements))
        pins = sorted(f"{name}=={version}" for name, version in resolved.items())
        with VenvSandbox(".venv") as box:
            print(box.probe().describe())
            freeze = box.pip_freeze()
            print(f"pip freeze of the FRESH environment: "
                  f"{freeze if freeze else '(nothing installed yet)'}")
            path = box.write_requirements(pins)
            print(f"wrote {path.name} in the temp sandbox with {len(pins)} exact pins:")
            for pin in pins:
                print(f"  {pin}")
            lines = path.read_text(encoding="utf-8").splitlines()
            bad = [line for line in lines if not PIN_RE.match(line)]
            names_file = {line.split("==")[0] for line in lines}
            print("verification:")
            print(f"  every line is an exact name==version pin: "
                  f"{'YES' if not bad else 'NO: ' + str(bad)}")
            print(f"  pinned names equal the resolved set: "
                  f"{'YES' if names_file == set(resolved) else 'NO'}")
        print("sandbox removed (the temp dir and its venv are deleted).")
        return resolved


@dataclass
class Exercise2Solution:
    """Card exercise 2: 'Reproduce the environment on a second machine.'

    Offline simulation on requirement STRINGS: machine A's pins vs machine
    B's lockfile. Verdicts: matching lockfile -> PASS, drifted lockfile ->
    FAIL (numpy drifted to 2.1.3), missing lockfile -> FAIL.
    """

    machine_a_pins: tuple[str, ...] = (
        "datasets==2.19.1", "numpy==1.26.4", "pandas==2.2.2", "safetensors==0.4.3",
        "tokenizers==0.19.0", "torch==2.3.0", "transformers==4.41.2")
    machine_b_lockfile: tuple[str, ...] = (
        "datasets==2.19.1", "numpy==2.1.3", "pandas==2.2.2", "safetensors==0.4.3",
        "tokenizers==0.19.0", "torch==2.3.0", "transformers==4.41.2")

    def run(self) -> None:
        """Run the three verdicts a fresh-install check would produce."""
        checker = ReproducibilityChecker()
        good = checker.check(list(self.machine_a_pins), list(self.machine_a_pins))
        print(f"machine A lockfile vs A pins:    "
              f"{'PASS - reproducible' if good.ok else 'FAIL'}")
        drift = checker.check(list(self.machine_a_pins), list(self.machine_b_lockfile))
        print(f"machine B lockfile vs A pins:    "
              f"{'PASS - reproducible' if drift.ok else 'FAIL'}")
        for problem in drift.problems:
            print(f"  {problem}")
        with tempfile.TemporaryDirectory(prefix="math014_ex2_") as tmp:
            root = Path(tmp)
            req_path = root / "requirements.txt"
            req_path.write_text("\n".join(self.machine_a_pins) + "\n",
                                encoding="utf-8")
            missing = checker.check_files(req_path, root / "requirements.lock")
            print(f"machine C (no lockfile at all): "
                  f"{'PASS - reproducible' if missing.ok else 'FAIL'}")
            for problem in missing.problems:
                print(f"  {problem}")


@dataclass
class Exercise3Solution:
    """Card exercise 3: 'Add a conditional installation for an Apple Silicon extra.'

    Pure, platform-agnostic logic: the mlx extra joins the install plan only
    on apple_silicon; forcing it on linux makes the resolver refuse with an
    informative conflict; on apple_silicon the plan resolves cleanly.
    """

    base: tuple[str, ...] = ("torch>=2.2", "transformers>=4.40",
                              "datasets", "safetensors")

    def run(self) -> dict[str, tuple[str, ...]]:
        """Print per-platform plans and prove the wrong-platform rejection."""
        extra = PlatformExtras()
        plans: dict[str, tuple[str, ...]] = {}
        print("conditional install plan per platform:")
        for platform in KNOWN_PLATFORMS:
            plan, skipped = extra.install_plan(list(self.base), platform)
            plans[platform] = tuple(plan)
            note = f"skip {skipped}" if skipped else "no extra needed"
            print(f"  {platform:<13} install {plan}   ({note})")
        print("unconditional install of the extra on linux (the pitfall):")
        try:
            DependencyResolver(build_registry(), platform="linux").resolve(["mlx"])
        except ResolutionConflict as exc:
            lines = str(exc).splitlines()
            print(f"  {lines[0]}")
            print(f"  {lines[1].strip()}")
        resolved = DependencyResolver(build_registry(), platform="apple_silicon").resolve(
            list(self.base) + list(extra.conditional_specs("apple_silicon")))
        print(f"correct usage on apple_silicon resolves {len(resolved)} packages "
              f"incl. mlx=={resolved.get('mlx')}")
        return plans


# --------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------

def _save(fig: plt.Figure, path: Path) -> Path:
    """Save one figure (dpi=120), print the path, and close the figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"saved figure: {path}")
    return path


def figure_venv_isolation(system: InterpreterReport, venv: InterpreterReport,
                          path: Path) -> Path:
    """Figure 1 (input view): the version each interpreter would import.

    Columns are environments (each is a separate site-packages directory),
    rows are packages -- the concrete reason isolation prevents
    cross-project conflicts.
    """
    envs = ["system python\n(shared table)", "project A\n.venv", "project B\n.venv2"]
    packages = ["numpy", "torch", "transformers"]
    cells = [["2.1.3", "2.1.2", "--"],
             ["1.26.4", "2.3.0", "4.41.2"],
             ["2.1.3", "--", "--"]]
    colors = [["#FFE0B2", "#FFE0B2", "#EEEEEE"],   # amber: system decides / grey: absent
              ["#C8E6C9", "#C8E6C9", "#C8E6C9"],   # green: pinned by this project
              ["#C8E6C9", "#EEEEEE", "#EEEEEE"]]
    fig, ax = plt.subplots(figsize=(9.5, 5.8), constrained_layout=True)
    for row in range(len(packages)):
        for col in range(len(envs)):
            y = len(packages) - 1 - row
            ax.add_patch(Rectangle((col - 0.46, y - 0.38), 0.92, 0.76,
                                   facecolor=colors[row][col],
                                   edgecolor="0.4", lw=0.8))
            ax.text(col, y, cells[row][col], ha="center", va="center", fontsize=11)
    ax.set_xlim(-0.6, len(envs) - 0.4)
    ax.set_ylim(-0.55, len(packages) - 0.45)
    ax.set_xticks(range(len(envs)))
    ax.set_xticklabels(envs, fontsize=10)
    ax.set_yticks(range(len(packages)))
    ax.set_yticklabels(packages[::-1], fontsize=11)
    ax.set_xlabel(
        "one environment per column -- each is a separate site-packages directory\n"
        "color key: green = pinned by this project | amber = whatever the system "
        "happens to ship | grey = not installed here\n"
        f"live probe: system isolated = {system.is_isolated} | created venv "
        f"isolated = {venv.is_isolated} (its sys.prefix points inside the temp .venv)",
        fontsize=9)
    ax.set_ylabel("package (what `import numpy` would give you)", fontsize=10)
    ax.set_title("Why isolation prevents cross-project conflicts: "
                 "shared system python vs. per-project venvs", fontsize=11)
    return _save(fig, path)


def figure_dependency_graph(resolved: dict[str, str],
                            registry: dict[str, tuple[Release, ...]],
                            path: Path) -> Path:
    """Figure 2 (outcome view): the graph the resolver chose, with constraints."""
    direct = {"torch", "transformers", "datasets", "safetensors"}
    pos = {"torch": (1.0, 2.0), "transformers": (3.2, 2.0), "datasets": (5.4, 2.0),
           "safetensors": (7.4, 2.0), "tokenizers": (3.2, 1.0), "pandas": (5.4, 1.0),
           "numpy": (4.3, 0.0)}
    labels = {("torch", "numpy"): (1.9, 1.16, "center"),
              ("transformers", "numpy"): (4.02, 1.12, "left"),
              ("transformers", "tokenizers"): (3.42, 1.5, "left"),
              ("datasets", "pandas"): (5.62, 1.5, "left"),
              ("pandas", "numpy"): (5.02, 0.42, "left")}
    fig, ax = plt.subplots(figsize=(10.5, 5.6), constrained_layout=True)
    for name, (x, y) in pos.items():
        is_direct = name in direct
        ax.text(x, y, f"{name}\n{resolved[name]}", ha="center", va="center",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.45",
                          facecolor="#DCE6F2" if is_direct else "#FDE9D9",
                          edgecolor="#4C72B0" if is_direct else "#DD8452", lw=1.6))
    for name, version in resolved.items():
        release = next(r for r in registry[name] if r.version == version)
        for dep_name, dep_spec in release.depends:
            x1, y1 = pos[name]
            x2, y2 = pos[dep_name]
            ax.annotate("", xy=(x2, y2 + 0.34), xytext=(x1, y1 - 0.34),
                        arrowprops=dict(arrowstyle="->", color="0.35", lw=1.2))
            lx, ly, ha = labels[(name, dep_name)]
            ax.text(lx, ly, dep_spec, fontsize=8, ha=ha, va="center", color="0.25",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                              edgecolor="0.7", lw=0.5))
    ax.set_xlim(-0.1, 8.1)
    ax.set_ylim(-1.0, 2.65)
    ax.set_yticks([2, 1, 0])
    ax.set_yticklabels(["layer 2: your requirements\n(direct)",
                        "layer 1: their dependencies",
                        "layer 0: shared foundation"], fontsize=9)
    ax.set_xticks([])
    ax.set_xlabel("position inside a layer is for readability only -- color key: "
                  "blue box = direct requirement you wrote; orange box = transitive "
                  "dependency the resolver pulled in for you", fontsize=9)
    ax.set_title("Resolver output for the builder project: one exact, compatible "
                 "version per package", fontsize=11)
    ax.text(-0.05, -0.68,
            "merged constraints on numpy: >=1.24,<2.1 (torch) AND >=1.17 "
            "(transformers) AND >=1.22,<2 (pandas)\n-> highest version satisfying "
            "all three: numpy 1.26.4", fontsize=8, ha="left", va="center", color="0.2")
    ax.text(8.05, -0.68, "asking for numpy>=2.1 as well\n-> ResolutionConflict "
            "(edge case)", fontsize=8, ha="right", va="center", color="0.45")
    return _save(fig, path)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def section(title: str) -> None:
    """Curriculum-standard console header so the output stays scannable."""
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercises, and the figures."""
    random.seed(42)
    np.random.seed(42)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    print("MATH-014 -- Virtual Environments and Dependency Management "
          "(offline, CPU-only)")
    registry = build_registry()
    builder_reqs = ["torch>=2.2", "transformers>=4.40", "datasets", "safetensors"]

    section("SCENARIO 1 - happy path: resolve the builder project")
    print("top-level requirements (the shopping list):")
    for spec in builder_reqs:
        print(f"  {spec}")
    resolved = DependencyResolver(registry, platform="linux").resolve(builder_reqs)
    print("resolver decision (one exact version per package):")
    for name, version in resolved.items():
        print(f"  {name}=={version}")
    print(f"-> {len(resolved)} packages total: {len(builder_reqs)} requested, "
          f"{len(resolved) - len(builder_reqs)} pulled in as dependencies")

    section("SCENARIO 2 - edge cases: conflict, downgrade, wrong platform")
    print("[edge case 1] conflicting requirements: torch==2.3.0 needs numpy<2.1, "
          "we also ask numpy>=2.1")
    try:
        DependencyResolver(registry).resolve(["torch==2.3.0", "numpy>=2.1"])
    except ResolutionConflict as exc:
        print(exc)
    print()
    print("[edge case 2] a constraint that arrives later forces a downgrade")
    demo = DependencyResolver(registry)
    downgrade_resolved = demo.resolve(["numpy", "torch==2.2.2"])
    for note in demo.downgrades:
        print(f"  downgrade during resolution: {note}")
    for name, version in downgrade_resolved.items():
        print(f"  {name}=={version}")
    print("-> bare 'numpy' first picked the newest 2.1.3; torch 2.2.2 then "
          "required numpy<2")
    print()
    print("[edge case 3] installing the Apple-Silicon extra unconditionally "
          "on linux")
    try:
        DependencyResolver(registry, platform="linux").resolve(["mlx"])
    except ResolutionConflict as exc:
        print(exc)

    section("SCENARIO 3 - platform extras: install conditionally, never blindly")
    extra = PlatformExtras()
    for plat in KNOWN_PLATFORMS:
        specs = extra.conditional_specs(plat)
        print(f"  platform {plat:<13} extra to install: "
              f"{list(specs) if specs else '(none)'}")
    mac_resolved = DependencyResolver(registry, platform="apple_silicon").resolve(
        builder_reqs + list(extra.conditional_specs("apple_silicon")))
    print(f"  base + mlx extra on apple_silicon -> {len(mac_resolved)} packages "
          f"(mlx=={mac_resolved['mlx']})")
    print("  on linux the same plan skips mlx; forcing it fails (edge case 3 above)")

    section("SCENARIO 4 - a REAL virtual environment vs. the system interpreter")
    system_report = probe_interpreter([sys.executable],
                                      "system python (running this module)")
    print(system_report.describe())
    print()
    with VenvSandbox(".venv") as box:
        venv_report = box.probe()
        print(venv_report.describe())
        print()
        print("pip list in the fresh venv (we never installed anything -- offline):")
        for name, version in sorted(box.pip_list().items()):
            print(f"  {name}=={version}")
        freeze = box.pip_freeze()
        print(f"pip freeze in the fresh venv: "
              f"{freeze if freeze else '(empty -- no third-party packages yet)'}")
        print()
        print("[edge case 4] forgetting to activate: what a fresh shell really runs")
        fresh_shell = probe_interpreter([sys.executable],
                                        "fresh shell: you typed 'python train.py'")
        print(fresh_shell.describe())
        print(fresh_shell.activation_verdict())
    print()
    print("[edge case 5] mixing global and virtual installs (simulation)")
    auditor = MixedInstallAuditor(
        system_installed={"numpy": "2.1.3", "torch": "2.1.2", "requests": "2.31.0"},
        venv_installed={"numpy": "1.26.4", "torch": "2.3.0",
                        "transformers": "4.41.2", "tokenizers": "0.19.0"})
    for finding in auditor.audit():
        print(f"  {finding}")
    print()
    print("requirements.txt vs lockfile -- the TEXT every builder meets "
          "(never executed offline):")
    for line in ["  # requirements.txt (what YOU ask for)", "  torch>=2.2",
                 "  transformers>=4.40", "  datasets", "  safetensors",
                 "  # requirements.lock (pip freeze: EVERY package, exact pins)",
                 "  torch==2.3.0", "  tokenizers==0.19.0", "  ..."]:
        print(line)

    section("SCENARIO 5 - reproducibility: requirements vs lockfile")
    checker = ReproducibilityChecker()
    lockfile_a = checker.requirements_to_lockfile(resolved)
    print("machine A lockfile (from the resolver, pip-freeze style):")
    for pin in lockfile_a:
        print(f"  {pin}")
    lockfile_b = list(lockfile_a)
    lockfile_b[lockfile_b.index("numpy==1.26.4")] = "numpy==2.1.3"
    print("machine B lockfile: identical except numpy==2.1.3 (drifted)")
    loose = checker.check(builder_reqs, lockfile_a)
    print(f"loose requirements + machine A lockfile -> "
          f"{'REPRODUCIBLE' if loose.ok else 'NOT REPRODUCIBLE'}")
    for note in loose.notes:
        print(f"  note: {note}")
    drift = checker.check(lockfile_a, lockfile_b)
    print(f"machine A pins vs machine B lockfile -> "
          f"{'REPRODUCIBLE' if drift.ok else 'NOT REPRODUCIBLE'}")
    for problem in drift.problems:
        print(f"  problem: {problem}")
    print()
    print("[edge case 6] no lockfile committed at all")
    with tempfile.TemporaryDirectory(prefix="math014_lock_") as tmp:
        root = Path(tmp)
        req_path = root / "requirements.txt"
        req_path.write_text("\n".join(lockfile_a) + "\n", encoding="utf-8")
        no_lock = checker.check_files(req_path, root / "requirements.lock")
        print(f"pinned requirements but missing lockfile -> "
              f"{'REPRODUCIBLE' if no_lock.ok else 'NOT REPRODUCIBLE'}")
        for problem in no_lock.problems:
            print(f"  problem: {problem}")

    section("SCENARIO 6 - ELI5 walkthrough (lunchboxes, lists, receipts)")
    eli5_walkthrough()

    section("SCENARIO 7 - exercise solutions (docstring sections 9 and 10)")
    print("exercise 1: create an environment and pin dependencies")
    Exercise1Solution().run()
    print()
    print("exercise 2: reproduce the environment on a second machine")
    Exercise2Solution().run()
    print()
    print("exercise 3: conditional installation for an Apple Silicon extra")
    Exercise3Solution().run()

    section("SCENARIO 8 - figures")
    figure_venv_isolation(system_report, venv_report,
                          FIGURES_DIR / "MATH014_fig1_venv_isolation.png")
    figure_dependency_graph(resolved, registry,
                            FIGURES_DIR / "MATH014_fig2_dependency_graph.png")
    print()
    print("done: every scenario completed; all temp sandboxes were cleaned up.")


if __name__ == "__main__":
    main()
