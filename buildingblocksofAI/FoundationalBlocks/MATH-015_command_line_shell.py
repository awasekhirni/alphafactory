"""MATH-015 — Command-Line Basics and Shell Scripting (AI curriculum card MATH-015)
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 


A self-contained, sandboxed lesson on the command-line skills needed to run
training jobs: navigation (pwd/ls/cd/find), pipes and redirection (|, >, >>,
2>&1, tee), filtering (grep/sort/uniq/wc/head/tail), exit codes, globbing
(*, ?, [abc]), variables and quoting, small shell scripts, argparse CLIs and
reproducible paths. Every shell command runs inside an auto-deleted temporary
directory via subprocess; nothing outside those sandboxes and figures/ is
touched, and no network is used.

1. Concept Summary (ELI5)
-------------------------
The shell is a robot chef living in your computer: you type one line of
instructions, it does exactly that, then waits for the next line. A pipe (|)
is a bucket brigade — the chef pours the result of one command into the next
command's bowl, so grep, sort and wc can team up like one bigger machine.
Redirection (> and >>) is the chef writing results into a notebook file
instead of saying them out loud, and 2>&1 makes even the complaints (stderr)
land in the same notebook. Every command ends with a secret thumbs-up (exit
code 0) or thumbs-down (any other number), and checking that thumb is how
scripts notice trouble. A shell script is just a saved list of one-line
instructions — a recipe the chef can repeat perfectly every night.

2. Use Cases
------------
Seven use cases, each 200-250 words and each tied to this card's content.

UC1 — Launching and monitoring training runs (card use case 1)
A practitioner starts nearly every training job from the shell. One line —
`python train.py --config config.json 2>&1 | tee logs/run-01.log` — already
chains four ideas from this card: the shell finds and starts the Python
program, `2>&1` merges the error stream into the standard output stream, the
pipe `|` feeds every line to `tee`, and `tee` shows the log live while saving
a copy under `logs/`. Monitoring uses the same window: `grep 'loss='
logs/run-01.log | tail -3` shows the newest loss values without an editor,
and `grep -c ERROR` counts the failures. The exit code closes the loop:
`echo $?` returns 0 only when the run finished cleanly, so a launcher knows
whether to schedule the next experiment or alert a human. On GPU servers
reached over SSH the shell is usually the only interface, so these skills are
not optional. When a job dies at hour three, the saved log becomes the
evidence: `grep ERROR logs/run-01.log | sort` groups the failures and `wc -l`
counts them. Restarting from a checkpoint is the same skill with new flags,
such as `python train.py --resume ckpt-20.pt`. This module simulates the
whole loop inside temporary sandboxes with a deterministic fake training job,
so a beginner practises the exact commands a production server would accept.

UC2 — Batch-processing datasets (card use case 2)
Dataset preparation is repetitive, and repetition is exactly what the shell
automates. `find data -name '*.json' -type f` discovers every input shard
without hard-coding names; glob patterns such as `shard_??.json` or
`model_[abc].json` select matching subsets in one keystroke. Counts come
from `wc -l`, per-file summaries from `grep`, and a `for` loop can push one
conversion command across hundreds of files. A quick question such as
"how many examples are labelled cat?" becomes `cat shards/*.json | grep -c
'"label": "cat"'`, answered in seconds. The batch driver must also be
honest about failures: if one shard is corrupt, the conversion command
returns a non-zero exit code, and a well-written loop checks `$?` per file
(or uses `set -e`) instead of marching on and silently producing a smaller
dataset. Paths deserve quoting care: `my dataset/train.json` works only
until the shell splits it into two arguments, at which point the script
reports a missing file even though it is plainly on disk. This module builds
a synthetic shard tree inside a temporary sandbox and demonstrates
discovery, counting and filtering, plus the silent-shrink failure mode, then
shows the identical logic in pure Python for team mates on platforms
without bash. After this card, batch jobs stop being copy-paste sessions
and become reviewed, versioned scripts that fail loudly when a file is
missing.

UC3 — Debugging installation issues (card use case 3)
When `import torch` fails at midnight before a deadline, the shell is the
diagnostic instrument. `which python3` reveals which interpreter is actually
first on PATH — often a system Python rather than the project's virtual
environment, a classic cause of "but it worked yesterday". `python3 -c
'import torch; print(torch.__version__)'` returns exit code 0 when the
package imports and 1 with a traceback when it does not, so the probe can
run inside a script that checks several packages in one go. Environment
variables explain the rest: `echo $PYTHONPATH` shows the extra directories
Python searches, and `echo $CUDA_VISIBLE_DEVICES` shows whether device
hiding is in effect on GPU machines. Capturing evidence is the same
redirection skill as logging: `python3 -c 'import torch' 2>&1 |
tee install-check.log` saves the exact traceback to share with a colleague.
From there, `grep 'ModuleNotFoundError' install-check.log` extracts the
decisive line, and `find . -name '*.pth'` hunts for stray path files that
shadow the intended environment. Case-sensitivity traps also live here:
`Notes.md` is not `notes.md`, so commands that "cannot find" a file often
just contain a capital letter in the wrong place. Probe commands written
this way are reusable: the same checks can run in CI later, turning one
midnight session into a permanent guard. This module practises each probe
safely inside a sandbox.

UC4 — Log capture and filtering pipelines (card method)
The card's central method — "save training output and filter relevant
lines" — decomposes into three shell habits. Capture: redirect standard
output to a file with `>`, append with `>>`, or merge both streams with
`2>&1` so a crash message lands in the same log as the metrics. Watch and
save simultaneously: `python train.py 2>&1 | tee logs/run-01.log` keeps the
terminal live while writing the archive, because `tee` copies its standard
input to both the screen and a file. Filter: `grep ERROR train.log` keeps
matching lines, `sort` orders them, `uniq -c` counts duplicates, `wc -l`
totals, and `head`/`tail` slice. Composing these with pipes turns a
hundred-megabyte log into one decisive number, for example `grep ERROR
logs/*.log | sort | uniq -c | sort -rn | head -5` — the five most frequent
errors across every run. The same questions translate directly into pure
Python (`read_text().splitlines()` plus `sorted` and `sum`), which matters
because the card warns that shell scripts are less portable than Python
across platforms, and GNU tools also vary with locale settings. This module
runs the shell pipeline and the Python equivalent over the same seeded
synthetic log and asserts both produce the same counts, teaching the
translation in both directions.

UC5 — Environment variables as configuration (card principle)
Environment variables decouple configuration from code — one of the four
principles on this card. Instead of editing a script to change the number of
steps, the launcher writes `TRAIN_STEPS=5 python train.py`, and the program
reads the value at start-up; the code never changes between experiments.
Shell scripts adopt the same contract with defaults: `TRAIN_DEVICE=
"${TRAIN_DEVICE:-cpu}"` uses the caller's value when present and falls back
to `cpu` otherwise, so one script runs unchanged on a laptop and on a
server. On GPU machines the canonical example is `CUDA_VISIBLE_DEVICES=0
python train.py`, which hides every GPU except device 0 from the process —
as much a scheduling tool as a configuration one; `PYTHONPATH` plays the
same role for import paths. Because this module's sandbox has no GPUs, it
demonstrates the identical mechanism with device-agnostic variables and
documents the interpretation instead of pretending to control hardware.
Best practices follow from the card: log the effective configuration (`echo
"device=$TRAIN_DEVICE steps=$TRAIN_STEPS"`) so a saved log explains its own
run; keep secrets out of variables that get printed; and quote every
expansion (`"$VAR"`) so values containing spaces survive intact. The
exercise solutions reuse this pattern to tag archives without editing the
archiver, which is the whole point of decoupling.

UC6 — Checkpoint archiving and restart automation (card core content)
Routine tasks — start a run, archive checkpoints, restart from the last
good checkpoint — become scripts so the exact procedure survives the person
who wrote it. An archiver is a good first script: with `set -euo pipefail`
at the top it stops at the first failing command instead of continuing;
`SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"` anchors it to
its own location, so it works from any current directory; and `tar -czf
"archive/ckpt-$RUN_TAG.tar.gz" checkpoints` bundles the run's state into
one named file. Verification is part of the job, not an afterthought: `tar
-tzf archive/ckpt-run-01.tar.gz` lists the members, and `find checkpoints
-type f | wc -l` compares the count on disk with the count inside the
archive. A restart script then picks the newest checkpoint with `ls -t
checkpoints/*.pt | head -1` and relaunches training with identical flags,
propagating the exit code so any scheduler watching the job learns the real
outcome. Determinism matters for reproducibility: a run tag passed as an
environment variable with a default (`RUN_TAG="${RUN_TAG:-run-01}"`) names
artifacts predictably, while a wall-clock timestamp would make re-running
the same day collide with itself. The failure mode taught here is the
silent one — an archiver that ignores a missing directory and exits 0
leaves no archive at all while reporting success.

UC7 — Reproducible paths and portable experiment scripts (card pitfalls)
A script that only works when the caller happens to stand in the right
directory is a trap, and the card names it directly: "depending on the
current directory without checking". The failure looks mysterious: `python3
train_stub.py` reports "No such file or directory" even though the file
clearly exists — somewhere else. The fix is to make the script locate
itself: `SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"`, then
`cd "$SCRIPT_DIR"` or build absolute paths from `$SCRIPT_DIR`. Combined
with `set -euo pipefail` and quoted variables, the script behaves
identically whether launched by hand, by a scheduler, or by another script.
Portability is the neighbouring concern (card limitation: "shell scripts
are less portable than Python across platforms"): GNU `sort` orders text
differently in another locale, so disciplined pipelines pin `LC_ALL=C`;
grep flags vary between implementations; and Windows has no bash at all.
The practical curriculum answer is bilingual: keep the shell pipeline for
interactive exploration, and mirror it in pure Python when a step must run
on a colleague's machine or inside a product. This module demonstrates the
relative-path failure, the SCRIPT_DIR fix, and a locale-pinned environment
in every sandboxed session, then closes with a side-by-side
shell-versus-Python comparison so the translation becomes a habit.

3. Assumptions
--------------
- Environment: Python 3.12.16 on Linux, CPU-only (no CUDA/GPU), no network
  at run time; bash + GNU coreutils/grep/find/tar expected (the tar
  exercise prints a skip note if tar is absent); matplotlib 3.9.2 headless
  (Agg); only the standard library plus matplotlib is used.
- Safety (hard): every shell command runs via subprocess inside a
  per-scenario tempfile.TemporaryDirectory sandbox with cwd pinned to it; a
  guard refuses destructive patterns (rm -rf /, mkfs, sudo, ...); nothing
  outside those sandboxes and figures/ is ever written.
- Determinism: random.seed(42) at import and in main(); the synthetic log
  uses random.Random(42); LC_ALL=C pins the sort/grep locale, so pipeline
  output is byte-identical across machines and re-runs.
- Interpretations of the card (stated, never silent): (a) the card names
  CUDA_VISIBLE_DEVICES and zsh, but this sandbox has neither GPUs nor zsh,
  so env-var configuration is taught with bash and TRAIN_DEVICE, while
  CUDA_VISIBLE_DEVICES is explained in narration only; (b) `tail -f`
  (follow mode) never terminates in a batch lesson, so tail is taught with
  line counts; (c) "batch-processing datasets" is interpreted as
  discovery/counting/filtering over a synthetic shard tree rather than
  real data conversion; (d) the GPU training example is simulated by a
  deterministic train_stub.py (fixed arithmetic losses), not a real model.

4. Source Datasets
------------------
All data is synthetic, generated by this module, license "generated by this
module, CC0". No external or bundled datasets are used, so no URLs or
third-party licenses apply.
- train.log — built by SyntheticLogFactory.build(); seed 42
  (random.Random(42)); 34 lines fixed BY CONSTRUCTION: 20 INFO lines with
  seeded losses (2.5 * 0.87**step + U(-0.03, 0.03)), 5 WARNING, 6 ERROR,
  3 DEBUG. Schema: `YYYY-MM-DD HH:MM:SS LEVEL message` (LEVEL in INFO,
  WARNING, ERROR, DEBUG). Line order is shuffled by the seeded RNG, so the
  file is byte-identical on every run.
- Directory tree — NavigationScenario.TREE_DIRS / TREE_FILES: config.json,
  notes.md, data/raw/shard-001.json, data/raw/shard-002.json,
  data/processed/features.parquet, logs/run-01.log,
  checkpoints/run-01/ckpt-10.pt (deterministic text stubs).
- Program sources — TRAIN_STUB_SOURCE (fake training job), CLI_SOURCE (the
  trainlog argparse CLI) and the shell scripts embedded in the scenario
  classes; all synthetic, all executed only inside sandboxes.

5. Working Code
---------------
- ShellSession — DRY base class: sandboxed bash/Python execution, safety
  guard (ValueError), type checks (TypeError), LC_ALL=C, file helpers.
- NavigationScenario — pwd/ls/cd/find; edges: cd into a missing directory
  (exit 1), case-sensitivity mistakes (NOTES.MD vs notes.md).
- PipeRedirectionScenario — |, >, >>, grep/sort/uniq/wc/head/tail over
  train.log, with exact counts by construction.
- ExitCodeScenario — $? vs subprocess returncode; edge: a script without
  set -e exits 0 even after a failure (the silent failure).
- GlobbingQuotingScenario — *, ?, [abc]; variables, ${VAR:-default};
  edges: unquoted path with spaces, unquoted variable splitting one
  directory name into three.
- ShellScriptScenario — the card's workflow script (shebang, set -euo
  pipefail, env-var defaults, tee, PIPESTATUS); edge: relative-path
  fragility versus the SCRIPT_DIR fix.
- Exercise1/2/3Solution — see sections 9 and 10; Exercise2Solution also
  demonstrates the argparse CLI (--help, happy path, usage failures).

6. ELI5 Code Walkthrough
------------------------
Open eli5_walkthrough() below: it builds three toy recipe files inside a
sandbox and narrates pwd, ls, cat, a three-stage pipe, exit codes and what a
script is, in sentences a five-year-old can follow.

7. Visualization
----------------
Saved by this module into figures/ (resolved next to this file):
- figures/MATH015_fig1_pipeline_stages.png — capturing the log with tee and
  filtering it with a grep|sort|wc pipe chain; all stream arrows labelled.
- figures/MATH015_fig2_exit_codes_cli.png — left: the exit-code decision
  flow; right: the anatomy of the argparse CLI (program, subcommands, flags).

8. Expected Outcomes
-------------------
Deterministic (seed 42, LC_ALL=C); the numbers below are exact.
- ELI5: 3 recipe files; `ls | sort | wc -l` prints 3; true -> 0; false -> 1.
- Navigation: find '*.json' -> 3 paths; cd into a missing directory ->
  exit 1 with pwd unchanged; ls NOTES.MD -> exit 2, ls notes.md -> exit 0.
- Pipes: wc -l train.log -> 34; grep -c ERROR -> 6; the uniq -c pipeline ->
  20 INFO, 6 ERROR, 5 WARNING, 3 DEBUG; metrics.txt holds the 20 loss lines
  after > and 21 lines after >> appends one.
- Exit codes: `sys.exit(3)` -> 3; fragile.sh -> exit 0 while printing the
  misleading "pipeline finished OK" (the silent failure); robust.sh ->
  exit 2 with no OK line.
- Globbing/quoting: model_?.json -> 4 names; model_[abc].json -> 3 names;
  ${TRAIN_DEVICE:-cpu} -> cpu; `cat my notes.txt` -> exit 1; unquoted mkdir
  -> three directories (archive, run, 02) instead of one.
- Shell script: train_and_log.sh -> exit 0, prints "config: device=cpu
  steps=3", tee log holds epoch 01 loss=1.5000, epoch 02 loss=0.9000,
  epoch 03 loss=0.5400 (pure arithmetic); TRAIN_STEPS=2/TRAIN_DEVICE=gpu0
  adapts without edits; job/fragile.sh -> exit 2; job/robust.sh -> exit 0.
- CLI (Exercise2Solution): --help -> exit 0; stats -> counts 20/5/6/3; top
  --top 2 -> the two largest seeded losses (identical every run); --top -5,
  a missing --log file or an unknown --level -> exit 2.
- Exercises: Ex1 shell == pure Python on all three metrics; Ex2 matrix
  exits (0, 2, 2, 2); Ex3 archives 4 checkpoints and fails loudly (exit 1)
  from an empty job directory.
- Figures: both PNG files exist, non-blank, saved at dpi=120.

9. Exercises
------------
Exercise 1 — one log pipeline, two languages. Over train.log: (a) count
total lines, (b) count ERROR lines, (c) list the first three ERROR lines in
sorted order — once as a shell pipeline, once in pure Python; check both
agree. Hints: `wc -l < file`, `grep -c`, `grep | sort | head -3`; Python:
read_text().splitlines(), sum() with a generator, sorted()[:3].
Solution: Exercise1Solution.
Exercise 2 — the CLI validation contract. Show that the trainlog CLI keeps
the contract: 0 for a valid invocation, 2 for every bad one (negative
--top, missing log file, unknown --level). Sketch adding a --min-loss flag
that rejects negatives. Hints: a custom type function raising
argparse.ArgumentTypeError; parser.error for semantic checks.
Solution: Exercise2Solution.
Exercise 3 — a safe script generator. Write and run a script that archives
a checkpoints directory: set -euo pipefail, SCRIPT_DIR anchoring, RUN_TAG
from the environment with a default, tar creation, member verification,
and a loud exit 1 when there is nothing to archive. Hints: "$(dirname
"${BASH_SOURCE[0]}")", "${RUN_TAG:-run-01}", tar -czf / tar -tzf.
Solution: Exercise3Solution.

10. Exercise Solutions
----------------------
Implemented as runnable classes in this same file (per curriculum request):
- Exercise1Solution — runs the grep|sort|wc pipeline via subprocess and the
  pure-Python mirror over the same seeded log, prints a match table, raises
  AssertionError on any disagreement.
- Exercise2Solution — demonstrates the trainlog argparse CLI (--help, happy
  path) and drives the validation matrix, asserting the 0/2/2/2 contract.
- Exercise3Solution — generates archive_checkpoints.sh, executes it (4
  checkpoints, env-default tag), verifies the tar members, and shows the
  loud failure from an empty job directory.
"""

# MATH-015 module — AI Curriculum Generator, 2025.
# Purpose: teach command-line and shell-scripting basics for ML training jobs
# through safe, sandboxed, deterministic demonstrations (docstring sections 3-5).

from __future__ import annotations

import os
import random
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Iterator

import matplotlib

matplotlib.use("Agg")  # headless backend: save figure files, never open a window

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

AUTHOR = "AI Curriculum Generator"
SEED = 42
MODULE_DIR = Path(__file__).resolve().parent
FIGURES_DIR = MODULE_DIR / "figures"
FIG1_NAME = "MATH015_fig1_pipeline_stages.png"
FIG2_NAME = "MATH015_fig2_exit_codes_cli.png"

random.seed(SEED)  # fixed seed at import; main() reseeds before every run

@dataclass
class ShellResult:
    """Outcome of one sandboxed command; returncode mirrors the shell's $?:
    0 means success, anything else is a failure the caller must notice."""

    cmd: str
    returncode: int
    stdout: str
    stderr: str

    @property
    def ok(self) -> bool:
        """True exactly when the command succeeded (exit code 0)."""
        return self.returncode == 0

class ShellSession:
    """DRY base: run bash/Python commands confined to ONE sandbox directory.

    cwd is always the sandbox (never the real working directory), a guard
    refuses destructive commands outright, and LC_ALL=C keeps sort/grep
    output deterministic on every machine.
    """

    BLOCKED_SUBSTRINGS: ClassVar[tuple[str, ...]] = (
        "rm -rf /", "rm -rf ~", "rm -rf $HOME", "mkfs", "shutdown",
        "reboot", "sudo ", ":){", "dd if=", " > /dev/sd",
    )

    def __init__(self, sandbox: Path, env_extra: dict[str, str] | None = None) -> None:
        """Pin the session to `sandbox` and prepare a deterministic environment."""
        if not isinstance(sandbox, Path):
            raise TypeError(f"sandbox must be a Path, got {type(sandbox).__name__}")
        self.sandbox = sandbox
        self.sandbox.mkdir(parents=True, exist_ok=True)
        # LC_ALL=C => byte-order collation: identical sort/grep everywhere.
        self.env = {**os.environ, "LC_ALL": "C", **(env_extra or {})}

    def run(self, cmd: str, timeout: float = 30.0) -> ShellResult:
        """Run one bash command inside the sandbox and capture everything."""
        if not isinstance(cmd, str):
            raise TypeError(f"cmd must be a str, got {type(cmd).__name__}")
        for pattern in self.BLOCKED_SUBSTRINGS:
            if pattern in cmd:
                raise ValueError(f"safety guard: refusing command containing {pattern!r}")
        proc = subprocess.run(["bash", "-c", cmd], cwd=self.sandbox, env=self.env,
                              capture_output=True, text=True, timeout=timeout)
        return ShellResult(cmd, proc.returncode, proc.stdout, proc.stderr)

    def run_py(self, args: list[str], timeout: float = 30.0) -> ShellResult:
        """Run `python <script> <args...>` in the sandbox via sys.executable."""
        proc = subprocess.run([sys.executable, *args], cwd=self.sandbox, env=self.env,
                              capture_output=True, text=True, timeout=timeout)
        return ShellResult("python3 " + " ".join(args), proc.returncode, proc.stdout, proc.stderr)

    def write(self, rel_path: str, text: str) -> Path:
        """Create/overwrite a file inside the sandbox and return its path."""
        path = self.sandbox / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def mkdir(self, rel_path: str) -> Path:
        """Create a directory (and parents) inside the sandbox."""
        path = self.sandbox / rel_path
        path.mkdir(parents=True, exist_ok=True)
        return path

def show(result: ShellResult, note: str = "") -> None:
    """Narrate one command (DRY): the command, its output, its exit code."""
    print(f"  $ {result.cmd}")
    for line in result.stdout.strip().splitlines():
        print(f"    {line}")
    for line in result.stderr.strip().splitlines()[:2]:
        print(f"    [stderr] {line}")
    status = "OK" if result.ok else "FAILED"
    print(f"    -> exit code {result.returncode} ({status})")
    if note:
        print(f"    {note}")

@contextmanager
def sandboxed(label: str) -> Iterator[ShellSession]:
    """Yield a ShellSession in a fresh TemporaryDirectory (hard safety rule:
    commands run there with cwd pinned to it; the directory self-destructs)."""
    with tempfile.TemporaryDirectory(prefix=f"math015_{label}_") as td:
        print(f"  [sandbox: {label}] {td}  (auto-deleted on exit)")
        yield ShellSession(Path(td))

@dataclass
class SyntheticLogFactory:
    """Generate the synthetic training log (section 4): 20 INFO, 5 WARNING,
    6 ERROR, 3 DEBUG = 34 lines BY CONSTRUCTION, so section 8 is exact.
    Only the 20 loss values are random (random.Random(42)): the file is
    byte-identical on every run of this module.
    """

    seed: int = 42
    info_steps: ClassVar[int] = 20
    error_messages: ClassVar[tuple[str, ...]] = (
        "CUDA out of memory while allocating 2048MiB buffer",
        "NaN loss detected at step 118, aborting epoch",
        "checkpoint not found: checkpoints/ckpt-03.pt",
        "disk quota exceeded while writing tensorboard events",
        "connection to data server lost after 3 retries",
        "invalid config key 'batch_szie' (typo in config.json)",
    )
    warning_messages: ClassVar[tuple[str, ...]] = (
        "learning rate dropped below 1e-5",
        "validation loss plateaued for 3 epochs",
        "dataloader worker queue almost full",
        "disk usage above 80 percent on /scratch",
        "gradient norm clipped 17 times this epoch",
    )
    debug_messages: ClassVar[tuple[str, ...]] = (
        "allocated tensor 4096x1024 fp32",
        "seeded worker rng with 42",
        "opened dataset shard 3/8 read-only",
    )

    def __post_init__(self) -> None:
        # Input validation: a bad seed type would silently break reproducibility.
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError(f"seed must be an int, got {type(self.seed).__name__}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")

    def build(self) -> str:
        """Return the 34-line log as one deterministic string (seed 42)."""
        rng = random.Random(self.seed)
        lines: list[str] = []
        for step in range(1, self.info_steps + 1):
            loss = 2.5 * (0.87 ** step) + rng.uniform(-0.03, 0.03)
            stamp = 10 * 60 + 18 * step  # unique seconds after 10:00:00 per step
            hh, mm, ss = 10, stamp // 60, stamp % 60
            lines.append(
                f"2026-01-05 {hh:02d}:{mm:02d}:{ss:02d} INFO  step {step:03d} loss={loss:.4f}"
            )
        for i, msg in enumerate(self.warning_messages):
            lines.append(f"2026-01-05 11:{i:02d}:00 WARNING {msg}")
        for i, msg in enumerate(self.error_messages):
            lines.append(f"2026-01-05 11:{20 + i:02d}:00 ERROR {msg}")
        for i, msg in enumerate(self.debug_messages):
            lines.append(f"2026-01-05 12:{i:02d}:00 DEBUG {msg}")
        rng.shuffle(lines)
        return "\n".join(lines) + "\n"

    def write(self, session: ShellSession, name: str = "train.log") -> Path:
        """Write the log into a sandbox and return its path."""
        return session.write(name, self.build())

# --- synthetic program sources used by the scenarios (all CC0, module-made) ---

TRAIN_STUB_SOURCE = '''#!/usr/bin/env python3
"""train_stub.py -- deterministic fake training job (no GPU, no randomness)."""
import sys
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3
for step in range(1, steps + 1):
    print(f"epoch {step:02d} loss={2.5 * 0.6 ** step:.4f}")
print("training complete")
'''

CLI_SOURCE = '''#!/usr/bin/env python3
"""trainlog -- tiny argparse CLI over a training log (MATH-015 demo tool)."""
import argparse
import re
import sys
from pathlib import Path
LEVELS = ("INFO", "WARNING", "ERROR", "DEBUG")
LOSS_PAT = re.compile(r"loss=([0-9.]+)")

def build_parser() -> argparse.ArgumentParser:
    """Two subcommands (stats, top) with flags; --help is generated for free."""
    parser = argparse.ArgumentParser(
        prog="trainlog", description="Summarise a training log (MATH-015 demo CLI).")
    sub = parser.add_subparsers(dest="command", required=True)
    stats = sub.add_parser("stats", help="count lines per log level")
    stats.add_argument("--log", required=True, type=Path, help="path of the log file")
    top = sub.add_parser("top", help="show the N highest loss values")
    top.add_argument("--log", required=True, type=Path, help="path of the log file")
    top.add_argument("--top", type=int, default=3, help="number of lines to show (> 0)")
    top.add_argument("--level", choices=LEVELS, default="INFO",
                     help="only consider lines with this level")
    return parser

def validate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Fail fast with exit code 2 on bad input (card: error handling)."""
    if not args.log.is_file():
        parser.error(f"log file not found: {args.log}")
    if args.command == "top" and args.top <= 0:
        parser.error(f"--top must be a positive integer, got {args.top}")

def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate(parser, args)
    lines = args.log.read_text(encoding="utf-8").splitlines()
    if args.command == "stats":
        counts = {level: 0 for level in LEVELS}
        for line in lines:
            for level in LEVELS:
                if level in line:
                    counts[level] += 1
        for level, count in counts.items():
            print(f"level={level} count={count}")
    else:
        rows = [(float(m.group(1)), line) for line in lines
                if args.level in line and (m := LOSS_PAT.search(line))]
        for value, line in sorted(rows, reverse=True)[:args.top]:
            print(f"loss={value:.4f}  {line}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
'''

TRAIN_AND_LOG_SOURCE = '''#!/usr/bin/env bash
# train_and_log.sh -- card workflow: configure via env vars, run, log, exit.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # reproducible base dir
cd "$SCRIPT_DIR"                       # never depend on the caller's directory
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$LOG_DIR"
TRAIN_STEPS="${TRAIN_STEPS:-3}"         # env var with a default: decoupling
TRAIN_DEVICE="${TRAIN_DEVICE:-cpu}"
echo "config: device=$TRAIN_DEVICE steps=$TRAIN_STEPS"
python3 train_stub.py "$TRAIN_STEPS" 2>&1 | tee "$LOG_DIR/run-01.log"
exit "${PIPESTATUS[0]}"                 # propagate python's exit code through the pipe
'''

@dataclass
class NavigationScenario:
    """pwd / ls / cd / find plus two card pitfalls: cd into a missing
    directory (exit 1, location unchanged) and case-sensitivity mistakes
    (Linux treats NOTES.MD and notes.md as two different names)."""

    sh: ShellSession
    TREE_DIRS: ClassVar[tuple[str, ...]] = (
        "data/raw", "data/processed", "logs", "checkpoints/run-01",
    )
    TREE_FILES: ClassVar[tuple[str, ...]] = (
        "config.json", "notes.md",
        "data/raw/shard-001.json", "data/raw/shard-002.json",
        "data/processed/features.parquet",
        "logs/run-01.log", "checkpoints/run-01/ckpt-10.pt",
    )

    def __post_init__(self) -> None:
        """Build the deterministic toy tree every method below explores."""
        for rel in self.TREE_DIRS:
            self.sh.mkdir(rel)
        for rel in self.TREE_FILES:
            self.sh.write(rel, f"synthetic content for {rel}\n")

    def happy_path(self) -> None:
        """Where am I (pwd), what is here (ls), where did I go (cd, find)."""
        print("  -- happy path: where am I, what is here, where did I go --")
        show(self.sh.run("pwd"), "the sandbox root: an absolute path")
        show(self.sh.run("ls"))
        show(self.sh.run("cd data/raw && pwd && ls"), "one bash call can chain cd and pwd")
        show(self.sh.run("find . -name '*.json' -type f | sort"), "find searches recursively by name")

    def edge_cd_nonexistent(self) -> None:
        """cd into a directory that does not exist: exit 1, location unchanged."""
        print("  -- edge case: cd into a directory that does not exist --")
        show(self.sh.run("cd no_such_directory"))
        show(self.sh.run("cd no_such_directory; pwd"), "after a failed cd, you stay where you were")

    def edge_case_sensitivity(self) -> None:
        """Linux file names are case-sensitive: NOTES.MD is not notes.md."""
        print("  -- edge case: Linux file names are case-sensitive --")
        show(self.sh.run("ls NOTES.MD"), "NOTES.MD does not exist ...")
        show(self.sh.run("ls notes.md"), "... notes.md does: only the case differs")

@dataclass
class PipeRedirectionScenario:
    """Pipes (|) and redirection (>, >>) with grep/sort/uniq/wc/head/tail."""

    sh: ShellSession

    def __post_init__(self) -> None:
        """Write the seeded synthetic log into the sandbox (section 4)."""
        self.log = SyntheticLogFactory().write(self.sh)

    def run(self) -> None:
        """Chain small commands, then send output to a file instead of the screen."""
        print("  -- pipes: each command reads the previous one's output --")
        show(self.sh.run("wc -l train.log"), "34 lines by construction (section 4)")
        show(self.sh.run("grep -c ERROR train.log"))
        show(self.sh.run("grep -oE 'INFO|WARNING|ERROR|DEBUG' train.log | sort | uniq -c | sort -rn"),
             "line count per level: 20 INFO, 6 ERROR, 5 WARNING, 3 DEBUG")
        print("  -- redirection: > overwrites a file, >> appends to it --")
        show(self.sh.run("grep 'loss=' train.log > metrics.txt"),
             "the 20 loss lines now live in metrics.txt")
        show(self.sh.run("echo 'run-01 status=finished' >> metrics.txt"), ">> appends one line")
        show(self.sh.run("wc -l metrics.txt"), "20 lines became 21: the append really happened")
        show(self.sh.run("tail -1 metrics.txt"), "tail shows the appended line")

@dataclass
class ExitCodeScenario:
    """Exit codes are the shell's only error signal; ignoring them bites.

    Edge case (card failure signal "silent failures"): a script without
    set -e reports success even though its inner command failed.
    """

    sh: ShellSession
    FRAGILE: ClassVar[str] = (
        "#!/usr/bin/env bash\n"
        "# fragile.sh: no set -e, exit codes never checked (card pitfall)\n"
        "python3 does_not_exist.py\n"
        'echo "pipeline finished OK"\n'
    )
    ROBUST: ClassVar[str] = (
        "#!/usr/bin/env bash\n"
        "# robust.sh: set -euo pipefail stops at the first failure (card control)\n"
        "set -euo pipefail\n"
        "python3 does_not_exist.py\n"
        'echo "this line never runs"\n'
    )

    def happy_path(self) -> None:
        """Every command answers with one number: $? (0 means success)."""
        print("  -- every command answers with one number: $? --")
        show(self.sh.run("true; echo $?; false; echo $?"),
             "true succeeds (0); false fails (1)")
        show(self.sh.run("python3 -c 'import sys; sys.exit(3)'; echo $?"),
             "programs choose their own failure codes: this one picks 3")
        print("    (subprocess saw the same numbers in the '-> exit code' lines)")

    def edge_silent_failure(self) -> None:
        """A script that ignores exit codes exits 0 after a failure: a lie."""
        print("  -- edge case: the silent failure (card failure signal) --")
        self.sh.write("fragile.sh", self.FRAGILE)
        self.sh.write("robust.sh", self.ROBUST)
        show(self.sh.run('bash fragile.sh; echo "script exit=$?"'),
             "exit=0 even though python failed: the script lied about success")
        show(self.sh.run('bash robust.sh; echo "script exit=$?"'),
             "set -e stopped the script; the exit code now reflects the failure")

@dataclass
class GlobbingQuotingScenario:
    """Glob patterns (*, ?, [abc]) and quoting; the unquoted-variable trap."""

    sh: ShellSession
    MODELS: ClassVar[tuple[str, ...]] = (
        "model_a.json", "model_b.json", "model_c.json", "model_x.json", "model_ab.json",
    )

    def __post_init__(self) -> None:
        """Create the toy model files, including one name with a space."""
        for name in self.MODELS:
            self.sh.write(name, '{"synthetic": true}\n')
        self.sh.write("my notes.txt", "paths with spaces need quoting\n")

    def run(self) -> None:
        """Globbing, variables with defaults, then the two quoting traps."""
        print("  -- globbing: patterns the shell expands BEFORE running the command --")
        show(self.sh.run("ls *.json"), "* matches any number of characters")
        show(self.sh.run("ls model_?.json"), "? matches exactly one character (4 of 5 files)")
        show(self.sh.run("ls model_[abc].json"), "[abc] matches one character from the set (3 files)")
        print("  -- variables: assign with name=value, read back with $name --")
        show(self.sh.run('TRAIN_STEPS=5; echo "steps=$TRAIN_STEPS"'))
        show(self.sh.run('echo "device=${TRAIN_DEVICE:-cpu}"'), ":-cpu supplies a default value")
        print("  -- edge case: unquoted paths split into separate arguments --")
        show(self.sh.run("cat my notes.txt"), "two arguments ('my', 'notes.txt'): neither file exists")
        show(self.sh.run('cat "my notes.txt"'), "quoted: one argument, the file is found")
        self.edge_unquoted_variable()

    def edge_unquoted_variable(self) -> None:
        """An unquoted variable holding a path with spaces explodes into words."""
        print("  -- edge case: an unquoted variable holding a path with spaces --")
        good = (
            "#!/usr/bin/env bash\n"
            'LOG_DIR="logs run 01"; mkdir "$LOG_DIR"   # quoted: ONE directory created\n'
        )
        self.sh.write("quoted_mkdir.sh", good)
        show(self.sh.run("bash quoted_mkdir.sh"), 'one directory: "logs run 01"')
        bad = (
            "#!/usr/bin/env bash\n"
            'LOG_DIR2="archive run 02"; mkdir $LOG_DIR2   # unquoted: three words\n'
        )
        self.sh.write("unquoted_mkdir.sh", bad)
        show(self.sh.run("bash unquoted_mkdir.sh"), "mkdir reported success anyway")
        show(self.sh.run("find . -maxdepth 1 -type d | sort"),
             "three directories (archive, run, 02) exist instead of one 'archive run 02'")

@dataclass
class ShellScriptScenario:
    """Write and run a real script: shebang, set -euo pipefail, env config, tee.
    Also shows the card pitfall "depending on the current directory without
    checking" (reproducible paths) with a fragile/robust pair of scripts."""

    sh: ShellSession

    def __post_init__(self) -> None:
        """Write the fake training job and the card's workflow script."""
        self.sh.write("train_stub.py", TRAIN_STUB_SOURCE)
        self.sh.write("train_and_log.sh", TRAIN_AND_LOG_SOURCE)

    def run(self) -> None:
        """Run the workflow twice with different environment configuration."""
        print("  -- the card's workflow script, run with default configuration --")
        show(self.sh.run("bash train_and_log.sh"), "shebang, set -euo pipefail, env defaults, tee")
        show(self.sh.run("cat logs/run-01.log"), "tee saved exactly what the terminal showed")
        show(self.sh.run("TRAIN_DEVICE=gpu0 TRAIN_STEPS=2 bash train_and_log.sh"),
             "same script, different run: no code was edited (env decoupling)")
        print("    note: on a GPU box the same slot would read CUDA_VISIBLE_DEVICES=0;")
        print("    this CPU sandbox demonstrates the identical mechanism with TRAIN_DEVICE.")
        print("  -- edge case: the script depends on its own location, not your cwd --")
        self.edge_relative_path()

    def edge_relative_path(self) -> None:
        """Relative paths break when the caller's directory differs."""
        job = self.sh.mkdir("job")
        (job / "train_stub.py").write_text(TRAIN_STUB_SOURCE, encoding="utf-8")
        fragile = "#!/usr/bin/env bash\npython3 train_stub.py\n"
        robust = (
            "#!/usr/bin/env bash\n"
            "set -euo pipefail\n"
            'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
            'cd "$SCRIPT_DIR"\n'
            "python3 train_stub.py\n"
        )
        self.sh.write("job/fragile.sh", fragile)
        self.sh.write("job/robust.sh", robust)
        show(self.sh.run("bash job/fragile.sh"),
             "fails: cwd is the sandbox root, but train_stub.py lives in job/")
        show(self.sh.run("bash job/robust.sh"),
             "works: the script cd's to its own directory first (reproducible path)")

@dataclass
class Exercise1Solution:
    """Section 9 exercise 1: shell pipeline vs pure Python, side by side.
    Runs the pipeline via subprocess, mirrors it in pure Python over the
    same seeded log, and raises AssertionError if they ever disagree.
    """

    sh: ShellSession

    def run(self) -> None:
        """Compute three metrics twice (shell and Python) and compare them."""
        log = SyntheticLogFactory().write(self.sh)
        lines = log.read_text(encoding="utf-8").splitlines()

        shell_total = self.sh.run("wc -l < train.log").stdout.strip()
        py_total = str(len(lines))
        shell_errors = self.sh.run("grep -c ERROR train.log").stdout.strip()
        py_errors = str(sum("ERROR" in line for line in lines))
        shell_head = self.sh.run("grep ERROR train.log | sort | head -3").stdout
        py_head = "\n".join(sorted(ln for ln in lines if "ERROR" in ln)[:3])
        head_match = shell_head.splitlines() == py_head.splitlines()

        print("  metric                                shell   python   match")
        for label, s, p, match in (
            ("total lines (wc -l / len())", shell_total, py_total, shell_total == py_total),
            ("ERROR lines (grep -c / sum())", shell_errors, py_errors, shell_errors == py_errors),
            ("first 3 sorted ERROR lines", "3 lines", "3 lines", head_match),
        ):
            print(f"  {label:<38} {s:>6} {p:>8}   {match}")
        if not (shell_total == py_total and shell_errors == py_errors and head_match):
            raise AssertionError("shell pipeline and pure Python disagree: investigate")
        print("  -> both computation styles agree on every metric")

@dataclass
class Exercise2Solution:
    """Section 9 exercise 2: an argparse CLI that validates its inputs.

    The trainlog CLI (CLI_SOURCE) is run via subprocess with --help and a
    happy path, then through a matrix of invalid inputs; argparse signals
    usage errors with exit code 2, and this solution asserts that contract.
    """

    sh: ShellSession

    def run(self) -> None:
        """Show --help and the happy path, then assert exit codes 0 / 2."""
        self.sh.write("trainlog.py", CLI_SOURCE)
        SyntheticLogFactory().write(self.sh)
        print("  -- argparse writes the --help text for you; note exit code 0 --")
        show(self.sh.run_py(["trainlog.py", "--help"]))
        print("  -- happy path: subcommands select behaviour, flags tune it --")
        show(self.sh.run_py(["trainlog.py", "stats", "--log", "train.log"]))
        show(self.sh.run_py(["trainlog.py", "top", "--log", "train.log", "--top", "2"]))
        print("  -- invalid input is rejected BEFORE any work happens --")
        cases: list[tuple[str, list[str], int]] = [
            ("valid input (stats)", ["trainlog.py", "stats", "--log", "train.log"], 0),
            ("negative --top", ["trainlog.py", "top", "--log", "train.log", "--top", "-5"], 2),
            ("missing --log file", ["trainlog.py", "top", "--log", "missing.log"], 2),
            ("unknown --level choice", ["trainlog.py", "top", "--log", "train.log", "--level", "FATAL"], 2),
        ]
        for label, args, expected in cases:
            result = self.sh.run_py(args)
            verdict = "PASS" if result.returncode == expected else "FAIL"
            print(f"  {label:<26} exit={result.returncode} expected={expected} -> {verdict}")
            if result.returncode != expected:
                raise AssertionError(f"exit-code contract broken: {label}")
        print("  -> validation matrix complete: 0 for success, 2 for usage errors")

@dataclass
class Exercise3Solution:
    """Section 9 exercise 3: generate and safely execute an archive script."""

    sh: ShellSession
    SCRIPT: ClassVar[str] = (
        "#!/usr/bin/env bash\n"
        "# archive_checkpoints.sh -- safe, reproducible archiver (MATH-015).\n"
        "set -euo pipefail\n"
        'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'SRC="$SCRIPT_DIR/checkpoints"; DST="$SCRIPT_DIR/archive"\n'
        'RUN_TAG="${RUN_TAG:-run-01}"\n'
        'if [ ! -d "$SRC" ]; then echo "no checkpoints at $SRC" >&2; exit 1; fi\n'
        'mkdir -p "$DST"; ARCHIVE="$DST/ckpt-$RUN_TAG.tar.gz"\n'
        'tar -czf "$ARCHIVE" -C "$SCRIPT_DIR" checkpoints\n'
        'COUNT="$(find "$SRC" -type f | wc -l)"\n'
        'echo "archived=$COUNT tag=$RUN_TAG archive=$ARCHIVE"\n'
        'tar -tzf "$ARCHIVE" | sort\n'
    )

    def run(self) -> None:
        """Archive the checkpoints once, then fail loudly from an empty job dir."""
        if shutil.which("tar") is None:
            print("  [skipped] tar is not installed in this environment")
            return
        for name in ("ckpt-10.pt", "ckpt-20.pt", "ckpt-30.pt", "ckpt-40.pt"):
            self.sh.write(f"checkpoints/{name}", "synthetic weights\n")
        self.sh.write("archive_checkpoints.sh", self.SCRIPT)
        print("  -- happy path: archive 4 checkpoints, then verify the members --")
        show(self.sh.run("bash archive_checkpoints.sh"),
             "RUN_TAG fell back to its run-01 default without any code edits")
        print("  -- edge case: run from a location with no checkpoints -> loud failure --")
        empty = self.sh.mkdir("empty_job")
        (empty / "archive_checkpoints.sh").write_text(self.SCRIPT, encoding="utf-8")
        show(self.sh.run("bash empty_job/archive_checkpoints.sh"),
             "exit 1 with a message: the failure is visible, never silent")

def eli5_walkthrough() -> None:
    """Narrate the four big ideas with toy data, for a total beginner (section 6)."""
    with sandboxed("eli5") as sh:
        print("  The shell is a robot chef in your computer's kitchen.\n"
              "  You type one line, the chef does exactly that, then waits for the next.")
        sh.write("cookie.txt", "a cookie recipe\n")
        sh.write("cake.txt", "a cake recipe\n")
        sh.write("soup.txt", "a soup recipe\n")
        show(sh.run("pwd"), "'where am I?' -- the chef tells you the kitchen's address")
        show(sh.run("ls"), "'what is here?' -- the chef reads out the shelves")
        show(sh.run("cat cookie.txt"), "'show me this file' -- the chef reads one recipe aloud")
        print("  A pipe is a bucket chain: each chef passes the result to the next chef.")
        show(sh.run("ls | sort | wc -l"), "count the recipes by passing them along the chain")
        print("  An exit code is a thumbs-up (0) or a thumbs-down (any other number).")
        show(sh.run("true"), "thumbs-up: the command worked")
        show(sh.run("false"), "thumbs-down: the command failed -- always check the thumb")
        print("  A script is a written recipe: saved lines the chef repeats in order,\n"
              "  perfectly, every time you ask. That is all a shell script is.")

def _box(ax, xy: tuple[float, float], wh: tuple[float, float], text: str,
         face: str = "#dce9f7", fontsize: int = 9) -> tuple[float, float]:
    """Draw a labelled rounded box on a diagram axes; return its centre."""
    x, y = xy
    w, h = wh
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10",
                                facecolor=face, edgecolor="#333333", linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)
    return x + w / 2, y + h / 2

def _arrow(ax, start: tuple[float, float], end: tuple[float, float], label: str,
           color: str = "#1f4e79", dashed: bool = False, rad: float = 0.0,
           dy: float = 0.10) -> None:
    """Draw a labelled (optionally curved / dashed) arrow between diagram boxes."""
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                                 color=color, linewidth=1.5,
                                 linestyle="--" if dashed else "-",
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2 + dy
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=8, color=color)

def fig1_pipeline_stages() -> Path:
    """Save figure 1: capture a log with tee, then filter it through a pipe chain."""
    fig, ax = plt.subplots(figsize=(11.5, 6.4), constrained_layout=True)
    # Capture row (top): the card's method "log capture".
    _box(ax, (0.2, 5.5), (2.5, 1.0), "python train.py")
    _box(ax, (3.6, 5.5), (2.6, 1.0), "tee logs/run-01.log")
    _box(ax, (7.6, 5.5), (2.4, 1.0), "terminal\n(watch live)")
    _box(ax, (0.2, 3.7), (2.5, 0.9), "stderr (fd 2)", face="#fde2e2")
    _box(ax, (3.6, 3.7), (2.6, 0.9), "logs/run-01.log\n(on disk)", face="#e8e8e8")
    _arrow(ax, (2.7, 6.0), (3.6, 6.0), "stdout (fd 1)")
    _arrow(ax, (6.2, 6.0), (7.6, 6.0), "passes a copy on")
    _arrow(ax, (4.9, 5.5), (4.9, 4.6), "tee writes a copy", color="#555555", dy=0.08)
    _arrow(ax, (2.7, 4.3), (3.6, 5.5), "2>&1 merges stderr\ninto the pipe",
           color="#b03a2e", dashed=True, rad=-0.2, dy=0.02)
    # Filter row (bottom): the card's method "filtering".
    _box(ax, (0.2, 1.2), (2.1, 0.9), "grep ERROR")
    _box(ax, (3.0, 1.2), (1.4, 0.9), "sort")
    _box(ax, (5.1, 1.2), (1.4, 0.9), "wc -l")
    _box(ax, (7.2, 1.2), (2.9, 0.9), "terminal or\n> counts.txt")
    _arrow(ax, (4.9, 3.7), (1.25, 2.1), "stdin (fd 0): the\nlog file is read",
           color="#555555", rad=0.25, dy=0.30)
    _arrow(ax, (2.3, 1.65), (3.0, 1.65), "pipe |")
    _arrow(ax, (4.4, 1.65), (5.1, 1.65), "pipe |")
    _arrow(ax, (6.5, 1.65), (7.2, 1.65), "stdout")
    handles = [
        Line2D([0], [0], color="#1f4e79", lw=2, label="stdout / stdin flow"),
        Line2D([0], [0], color="#b03a2e", lw=2, ls="--", label="stderr merged by 2>&1"),
        Line2D([0], [0], color="#555555", lw=2, label="file written to / read from disk"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0.6, 7.0)
    ax.axis("off")
    ax.set_title("Figure 1 — Capture a training log with tee (top), then filter it with a pipe chain (bottom)")
    path = FIGURES_DIR / FIG1_NAME
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path

def fig2_exit_codes_cli() -> Path:
    """Save figure 2: the exit-code decision flow and the argparse CLI anatomy."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.8), constrained_layout=True)
    # Left panel: what $? means and who checks it.
    _box(ax1, (0.2, 4.5), (2.5, 0.9), "bash runs\na command")
    _box(ax1, (0.2, 3.1), (2.5, 0.9), "exit code $?")
    _box(ax1, (3.4, 4.5), (2.3, 0.9), "0 = success", face="#d8efd8")
    _box(ax1, (3.4, 2.3), (2.3, 0.9), "1-255 = failure", face="#fde2e2")
    _box(ax1, (6.3, 4.5), (3.1, 0.9), "script continues\nto the next line")
    _box(ax1, (6.3, 3.4), (3.1, 0.9), "bare shell: keeps going\n(silent failure risk!)", face="#fde2e2")
    _box(ax1, (6.3, 2.3), (3.1, 0.9), "set -e / pipefail:\nstop immediately", face="#d8efd8")
    _box(ax1, (6.3, 1.2), (3.1, 0.9), "cmd || fallback:\nhandle and continue")
    _arrow(ax1, (1.45, 4.5), (1.45, 4.0), "")
    _arrow(ax1, (2.7, 3.7), (3.4, 4.8), "0", color="#2e7d32")
    _arrow(ax1, (2.7, 3.4), (3.4, 2.75), "non-zero", color="#b03a2e")
    _arrow(ax1, (5.7, 4.95), (6.3, 4.95), "")
    _arrow(ax1, (5.7, 3.0), (6.3, 3.85), "no set -e", color="#b03a2e", dy=0.05)
    _arrow(ax1, (5.7, 2.75), (6.3, 2.75), "set -e", color="#b03a2e")
    _arrow(ax1, (5.7, 2.5), (6.3, 1.65), "|| fallback", color="#b03a2e", dy=-0.45)
    ax1.set_xlim(0, 9.6)
    ax1.set_ylim(0.8, 5.6)
    ax1.axis("off")
    ax1.set_title("Exit codes: $? decides what happens next")
    # Right panel: anatomy of the demo CLI.
    _box(ax2, (0.2, 2.9), (2.8, 1.1), "trainlog\n(argparse program)")
    _box(ax2, (3.5, 4.3), (2.3, 0.9), "subcommand:\nstats")
    _box(ax2, (3.5, 2.6), (2.3, 0.9), "subcommand:\ntop")
    _box(ax2, (6.3, 4.3), (3.7, 0.9), "--log PATH (required)")
    _box(ax2, (6.3, 3.4), (3.7, 0.8), "--log PATH (required)", face="#f2f2f2")
    _box(ax2, (6.3, 2.5), (3.7, 0.8), "--top N (default 3, must be > 0)", face="#f2f2f2")
    _box(ax2, (6.3, 1.6), (3.7, 0.8), "--level {INFO,WARNING,ERROR,DEBUG}", face="#f2f2f2")
    _arrow(ax2, (3.0, 3.6), (3.5, 4.75), "")
    _arrow(ax2, (3.0, 3.3), (3.5, 3.05), "")
    _arrow(ax2, (5.8, 4.75), (6.3, 4.75), "")
    _arrow(ax2, (5.8, 3.05), (6.3, 3.8), "")
    _arrow(ax2, (5.8, 3.05), (6.3, 2.9), "")
    _arrow(ax2, (5.8, 3.05), (6.3, 2.0), "")
    ax2.set_xlim(0, 10.2)
    ax2.set_ylim(1.2, 5.4)
    ax2.axis("off")
    ax2.set_title("Anatomy of the demo CLI: program, subcommands, flags")
    fig.suptitle("Figure 2 — Exit-code flow (left) and argparse CLI structure (right)")
    path = FIGURES_DIR / FIG2_NAME
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path

def section(title: str) -> None:
    """Print one clearly delimited lesson section header."""
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)

def main() -> None:
    """Run every scenario, the ELI5 walkthrough, all exercise solutions, all figures."""
    random.seed(SEED)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    section("MATH-015 — Command-Line Basics and Shell Scripting")
    print(f"  author: {AUTHOR} | seed: {SEED} | figures directory: {FIGURES_DIR}")
    print("  every shell command runs inside an auto-deleted temporary sandbox")

    section("1. ELI5 walkthrough (toy data)")
    eli5_walkthrough()

    section("2. Navigation: pwd, ls, cd, find")
    with sandboxed("nav") as sh:
        nav = NavigationScenario(sh)
        nav.happy_path()
        nav.edge_cd_nonexistent()
        nav.edge_case_sensitivity()

    section("3. Pipes and redirection: |, >, >>, grep, sort, uniq, wc, head, tail")
    with sandboxed("pipes") as sh:
        PipeRedirectionScenario(sh).run()

    section("4. Exit codes and the silent-failure trap")
    with sandboxed("exit") as sh:
        ec = ExitCodeScenario(sh)
        ec.happy_path()
        ec.edge_silent_failure()

    section("5. Globbing, variables and quoting")
    with sandboxed("glob") as sh:
        GlobbingQuotingScenario(sh).run()

    section("6. Writing a shell script (shebang, set -euo pipefail, env vars, tee)")
    with sandboxed("script") as sh:
        ShellScriptScenario(sh).run()

    section("7. Exercise solutions (docstring sections 9-10)")
    with sandboxed("ex1") as sh:
        Exercise1Solution(sh).run()
    with sandboxed("ex2") as sh:
        Exercise2Solution(sh).run()
    with sandboxed("ex3") as sh:
        Exercise3Solution(sh).run()

    section("8. Figures (docstring section 7)")
    for path in (fig1_pipeline_stages(), fig2_exit_codes_cli()):
        print(f"  saved figure: {path}")

    print("\nmodule finished: all scenarios behaved exactly as documented in section 8")

if __name__ == "__main__":
    main()
