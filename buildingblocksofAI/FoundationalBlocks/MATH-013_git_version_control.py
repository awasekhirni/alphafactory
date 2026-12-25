"""MATH-013 learning module: Git Version Control and Collaborative Workflows.
#2025-26 Copyright Beta ORI Inc. All Rights Reserved.
#Syed, Awase Khirni 
# below documentation updated using AI 

Teaches Git by ACTUALLY RUNNING git: every command goes through one subprocess helper
inside a throwaway tempfile.TemporaryDirectory(), so nothing outside those sandboxes
(and the figures/ directory) is ever touched. A local bare clone stands in for a
GitHub remote, keeping the whole module offline, deterministic (seed 42) and safe.

1. Concept Summary (ELI5)
   Git is a magic photo album for your project's files. Whenever you finish a small
   piece of work you take a snapshot ("commit") and stick a label on it: who, when,
   and why. Old photos are never thrown away, so you can always copy an old version
   back when something breaks. To try a risky idea, you photocopy the album
   ("branch"), scribble only in the copy, and glue the good ending back into the
   main album ("merge"). Teams keep a shared album ("remote") and, before adding
   pages, they look at the spot-the-difference puzzle ("diff") and the album's
   table of contents ("log").

2. Use Cases
   Each use case below is tied to the MATH-013 card's content.

   Use case 1 — Tracking experiments and configurations
   Every machine-learning result depends on an exact combination of configuration files, data-split definitions, and
   evaluation scripts, and Git is the cheapest reliable way to keep those three in sync. Instead of copying folders
   named final_v2_REALLY_final, a learner commits each meaningful change: "Lower learning rate to 0.005 after loss
   spikes", "Switch optimizer to AdamW", "Freeze the split seed at 42". Each commit is an immutable snapshot, so the
   exact inputs that produced a checkpoint can be recovered by hash months later, which is precisely the card's
   evaluation criterion "ability to reproduce a prior run from a commit". The GitBasicsScenario in this module runs
   the whole loop on a synthetic config.yaml and train_log.csv: stage, commit, diff, and log, then restore an older
   config when a newer one regresses. Because every commit stores its parents, history forms a DAG that Git can walk
   in either direction, and git log doubles as a lab notebook that answers "what changed between the run that scored
   0.71 and the run that scored 0.74?". Branch names or tags can bookmark the commit behind a reported metric. The
   habit costs seconds per experiment and converts vague memories into an auditable trail that reviewers and
   future-you can interrogate. Generated files such as checkpoints and caches stay out of the history through
   .gitignore, so the trail remains small and readable.

   Use case 2 — Collaborating on shared codebases
   A shared repository turns scattered solo work into a reviewable team product, and the card's feature-branch
   workflow is the social contract that keeps it sane: nobody commits straight to main; each person creates a
   branch, commits in small increments, pushes the branch, opens a pull request, and merges only after review.
   This module runs that exact workflow offline against a local bare clone acting as the remote, because the
   sandbox has no network access. The pull request itself is simulated with a review record — the list of commits
   and the combined diffstat a reviewer would see on the pull-request page, produced here by git log main..feature
   and git diff --numstat main...feature. Small, focused commits improve reviewability: a reviewer can read five
   15-line commits in a few minutes, while one 800-line commit gets skimmed and mistakes slip through, which is
   why the card's controls demand reviewing diffs before committing. Descriptive branch names such as
   add-tokenizer-validation tell teammates what to expect before they open a single file. The merge preserves both
   histories, so git blame and git log still attribute every line to its author and purpose. Merging and deleting
   the branch afterwards keeps the branch list short. These same mechanics scale from a two-person study group to
   a large open-source project, which is why employers treat branch discipline as a hiring signal.

   Use case 3 — Recovering from accidental changes
   Everyone eventually breaks a working project: a refactor gone wrong, a config overwritten with nonsense, a
   delete aimed at the wrong file. Git makes most mistakes recoverable because every commit is an immutable
   snapshot that stays in history forever. This module demonstrates the recovery toolbox on purpose. git status
   reveals uncommitted damage, git diff shows exactly what changed, and git checkout <hash> -- <path> restores one
   file from any commit without touching the rest of the project. The ELI5 walkthrough frames it as a photo album
   that never throws old photos away, so you can always copy an old photo back over today's page. Exercise 3
   practices the full loop: review the log, identify the commit before the regression, restore the previous
   version of a single file, and commit that restoration as its own honest entry in history. Recovery also covers
   prevention: because .gitignore kept checkpoints out of the repository, undoing a bad day never means
   re-downloading gigabytes of weights. One caution from the card's risks: history-rewriting operations such as
   force-pushing shared branches disrupt collaborators, so the module demonstrates plain recovery (restoring a
   path from an old commit) rather than destructive rewrites. The evaluation metric "clean git status" after
   recovery is the proof that the rescue actually worked.

   Use case 4 — Reproducing a prior run from a commit
   Reproducibility is the difference between science and anecdote. When a report claims 0.84 accuracy, the number
   only matters if the exact code, configuration, and data split that produced it can be summoned again, and Git
   supplies the anchor: the commit hash. This module's scenarios treat every commit as a checkpoint of record,
   printing real hashes and showing how git log identifies the state that produced a metric. The card's core
   content makes the pattern explicit: model configurations, data splits, and evaluation scripts evolve quickly,
   and reproducible comparisons require knowing exactly which code produced which results. Large weights stay
   outside Git in separate artifact storage and are referenced by commit hash or metadata, while the small text
   files that define a run all live in history. The synthetic project demonstrates the habit with a config.yaml
   that pins its own random seed, so any committed state can be replayed bit-for-bit. Reviewers of machine-
   learning work increasingly ask for exactly this: "give me the commit" is the reproducibility question. Because
   commits are content-addressed immutable snapshots, the promise is trustworthy — a hash cannot silently change
   underneath you. Students who internalize this stop saying "it worked on my machine" and start saying "it works
   at commit 4f2a91c", which is a permanent upgrade in credibility.

   Use case 5 — Keeping repositories lean: .gitignore and artifact storage
   Git stores every version of every tracked file forever, which is wonderful for 40-line YAML configs and
   terrible for 2 GiB model checkpoints. The LargeArtifactScenario proves the point with measurements instead of
   opinion: committing a 2 MiB dummy checkpoint (random bytes, seed 42, so the number is deterministic) grows the
   .git directory by roughly the same amount, and a real project would multiply that by hundreds of saved
   checkpoints. The fix is a .gitignore, created before the first git add, that excludes checkpoints/, data/,
   caches, and __pycache__. The demo then shows ignored files stay untracked — git status stays clean and git
   check-ignore -v explains which rule matched which file. The nuance that bites beginners is covered too:
   .gitignore only affects untracked files, so a binary that was already committed must be removed from the index
   with git rm --cached, and even then the blob already inside history keeps taking space, which is why
   prevention beats removal. Following the card's guidance, weights are stored separately (for example as
   safetensors on an artifact store) and referenced by commit hash or metadata, so code history stays small while
   binaries live where they belong. A lean repository clones fast, diffs stay readable, and continuous
   integration stays cheap; a bloated one makes every collaboration operation painful for everyone.

   Use case 6 — Review hygiene: diffs before commits, messages that age well
   A commit is a message to two audiences: the reviewer today and the debugger in six months. The card's controls
   read "review diffs before committing" and "write descriptive commit messages", and the module enforces both
   with small tools instead of mere advice. A CommitMessageLinter scores candidate messages: "update" and "update
   stuff" are rejected as vague noise, while the card's own example, "Add round-trip tokenizer validation test",
   scores full marks. The lesson generalizes: a good subject is a capitalized imperative verb plus a specific
   object, short enough to scan in a log listing. The reviewability figure turns the same idea into data by
   plotting insertions and deletions per commit from real git log --numstat output: one giant commit of about 160
   changed lines towers over five focused commits of 10 to 20 lines, and the giant one is exactly the kind nobody
   actually reviews. Reviewing the diff before each commit also catches secrets, debug leftovers, and
   accidentally added artifacts while they are still cheap to fix. The evaluation criterion "history clarity"
   rewards this discipline: a clean log tells the project's story without opening a single file. Teams that lint
   commit messages in continuous integration institutionalize the habit so it no longer depends on each
   contributor's memory or mood, and new members learn the standard from their first merged pull request.

   Use case 7 — Branch-per-experiment for safe ML exploration
   Machine learning is a search problem: try five optimizers, three learning-rate schedules, and two tokenizers,
   keep the winner, and explain the losers. Branches make that search safe. Each experiment lives on its own
   branch — experiment/lr-tune, add-tokenizer-validation — so main always holds the last known-good pipeline,
   exactly as the card's method prescribes: isolate work on a branch and merge when complete. The
   FeatureBranchWorkflowScenario runs the full cycle: branch from main, commit in small increments, push to the
   remote, produce a review record, merge, and delete the branch. Because a branch is just a movable pointer to a
   commit (the card's definition), creating one costs nothing, and abandoning a failed experiment is a one-line
   branch deletion instead of a week of untangling edits. The MergeConflictScenario covers the interesting case
   where two experiments edit the same line: Git refuses to guess, writes conflict markers into the file, and the
   human resolves deliberately — a safer default than silent overwrites. History stays a DAG, so merged
   experiments remain visible in the log with their authors and intent, unlike copied folders that lose all
   provenance. When the winning experiment finally merges, its diff against main is small and reviewable. Branch
   discipline also answers the card's failure signal "no branch usage": committing directly to main is how teams
   lose their known-good baseline on a busy afternoon.

3. Assumptions
   - Python 3.12.16, CPU-only Linux; git on PATH (version printed at run time). Only flags
     stable across modern git are used (git checkout -b / git checkout <hash> -- <file>,
     not the newer git switch / git restore), so any git >= 2.x works.
   - numpy 2.1.3, matplotlib 3.9.2 (Agg, headless), PyYAML 6.0.3 (only to assert that a
     resolved merge still parses as YAML). No network access at run time.
   - INTERPRETATION of the card: "remotes (GitHub/GitLab)" become a local bare repository
     (git clone --bare / git init --bare) used as origin, and "open a pull request" becomes
     a review record (commits + diffstat between main and the feature branch), i.e. the
     data a PR page shows. "Large binary artifacts" are simulated with random bytes
     (seed 42); the safetensors format itself is out of scope for a git lesson.
   - SAFETY: every git command runs as `git -C <tempdir>` inside a TemporaryDirectory
     created by this module; nothing outside those sandboxes and figures/ is touched.
     Per repo, BEFORE the first commit, a local identity (Learner <learner@example.com>)
     is configured, signing is disabled, and hooks point at an empty directory — the
     sandbox has no global git identity to borrow.
   - Deterministic: seed 42 at import and in every entry point; file generators use
     numpy default_rng(42). Scope: git concepts only (no rebase, submodules, git-lfs).

4. Source Datasets
   All data is synthetic, generated by this module — license "generated by this module,
   CC0"; no external datasets. Generation code: class SyntheticProject and the scenario
   classes in this file. Fixed seed 42.
   - config.yaml (10 lines): YAML mapping {model: str, learning_rate: float, epochs: int,
     batch_size: int, seed: int, data: {split: float, shuffle: bool}}.
   - train_log.csv (13 lines): columns epoch:int, train_loss:float, val_loss:float;
     train_loss = 2.4*exp(-0.18*epoch) + N(0, 0.02) from numpy default_rng(42).
   - checkpoints/model_checkpoint.bin: 1-2 MiB of uniform random bytes
     (default_rng(42).bytes(...)) — deliberately incompressible so .git growth is visible.
   - README.md, tokenizer.py, validate_tokenizer.py, eval.py, experiment_notes.md: short
     deterministic text files (toy code, never executed).
   - The three figures are drawn from the REAL `git log` / `git log --numstat` output of
     the demo repositories, not from invented numbers.

5. Working Code
   - _run_command: the ONE subprocess helper (exit-code checks, informative errors); every
     git invocation in the module funnels through it.
   - GitRepo: throwaway-repository wrapper (init, add, commit, log, diff, branch, checkout,
     merge, push, status, ignore helpers) with input validation.
   - Happy path: GitBasicsScenario (setup, .gitignore, meaningful commits, diff, log,
     recovery of an old version, empty-repo edge case) and FeatureBranchWorkflowScenario
     (the card's method: branch, small commits, push to a bare remote, review record,
     merge, delete the branch).
   - Edge cases: MergeConflictScenario (deliberate conflict, markers inspected, resolved,
     YAML-validated), LargeArtifactScenario (2 MiB binary bloat vs .gitignore prevention,
     git rm --cached nuance), CommitHygieneScenario (vague messages linted, giant vs
     focused commits, dirty-tree guard), RemoteSyncScenario (push without pull rejected;
     fetch + pull recover).
   - Exercise1/2/3Solution implement the card's exercises; eli5_walkthrough narrates the
     photo-album story on a real repository; three figure functions visualize results.

6. ELI5 Code Walkthrough
   See eli5_walkthrough() near the bottom: it builds a real throwaway repository and
   narrates init, add, commit, diff, log, checkout -b, merge and restoring an old version
   as a photo-album story a 5-year-old could follow.

7. Visualization
   Saved under figures/ next to this file (matplotlib Agg, dpi=120):
   - figures/MATH013_fig1_commit_dag.png — history as a DAG (commit nodes, parent edges,
     branch lanes, merge commit, HEAD), parsed from real `git log` output.
   - figures/MATH013_fig2_branch_merge_timeline.png — the card's five feature-branch
     steps as a two-lane timeline with real commit hashes.
   - figures/MATH013_fig3_commit_reviewability.png — insertions/deletions per commit from
     `git log --numstat`: one giant commit vs five focused commits, 50-line review target.

8. Expected Outcomes
   Deterministic (seed 42); typical runtime 5-20 s, well under the 120 s target.
   - Scenario 1: three commits plus a restore commit; git diff shows the learning_rate
     change; the restored config contains "learning_rate: 0.001"; empty-repo edge returns
     0 commits without crashing.
   - Scenario 2: two commits on the feature branch; the review record lists two files;
     the merge commit has two parents; local and remote feature branches are deleted.
   - Scenario 3: git merge exits 1 with exactly one "UU" file; conflict markers printed;
     after resolution learning_rate == 0.005 and the file parses as YAML.
   - Scenario 4: .git grows by >= 1.5 MiB for a 2 MiB random checkpoint; the ignored repo
     reports a clean status and a matching check-ignore rule; git rm --cached untracks the
     file but the blob already in history keeps its space.
   - Scenario 5: "update", "update stuff", "wip" lint to REJECT (score <= 40); the card's
     example message scores 100 GOOD; the guard blocks exactly one uncommitted change and
     passes after committing it.
   - Scenario 6: the second push is rejected (non-fast-forward, exit != 0); after fetch +
     pull + push both collaborators' commits appear in the log.
   - Exercises: every verification line prints PASS; the restored file is byte-identical
     to the chosen old version (asserted).

9. Exercises
   1. Initialize a repository with a proper .gitignore (checkpoints/, data/, __pycache__,
      *.pyc) and make at least two meaningful commits. Hint: GitRepo.write/add/commit;
      pick messages the CommitMessageLinter rates GOOD; prove artifacts stay untracked
      with is_clean() and check_ignore().
   2. Create a branch, make small commits, simulate opening a pull request, then merge
      and print the decorated history. Hint: checkout(branch, create=True), push to the
      bare remote, open_pull_request(repo, branch), merge(..., no_ff=True), then print
      `git log --graph --oneline --all`.
   3. Use git diff and git log to review a change, then restore a previous version of a
      file. Hint: diff_text("HEAD~1", "HEAD"), `git log --follow --oneline -- <file>`,
      checkout_path(<hash>, <file>), and compare with read().

10. Exercise Solutions
    Per the module guide, runnable solutions live in this same file as the dataclasses
    Exercise1Solution, Exercise2Solution and Exercise3Solution; main() executes them after
    the scenarios and prints PASS/FAIL verification.
"""

# MATH-013 learning module: Git Version Control and Collaborative Workflows.
# . Educational simulation only: all git activity
# is sandboxed inside TemporaryDirectory trees (see docstring section 3).

from __future__ import annotations

import os
import random
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
import matplotlib

matplotlib.use("Agg")  # headless backend; must be set BEFORE importing pyplot
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SEED = 42
FIGURES_DIR = Path(__file__).resolve().parent / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
FIG1_NAME = "MATH013_fig1_commit_dag.png"
FIG2_NAME = "MATH013_fig2_branch_merge_timeline.png"
FIG3_NAME = "MATH013_fig3_commit_reviewability.png"
GITIGNORE_TEXT = (
    "# large artifacts (card MATH-013: never track checkpoints, data, caches)\n"
    "checkpoints/\ndata/\n__pycache__/\n*.pyc\n.cache/\n"
)


def seed_all(seed: int = SEED) -> None:
    """Fix every RNG so the whole module is reproducible run after run."""
    random.seed(seed)
    np.random.seed(seed)


def section(title: str) -> None:
    """Print a clear section header so long console output stays navigable."""
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def print_git_output(proc: subprocess.CompletedProcess, indent: str = "      ") -> None:
    """Echo captured git stdout/stderr (git writes most human messages to stderr)."""
    for stream in (proc.stdout or "", proc.stderr or ""):
        for line in stream.splitlines():
            if line.strip():
                print(f"{indent}{line}")


def _run_command(args: list[str], check: bool = True, timeout: float = 60.0) -> subprocess.CompletedProcess:
    """The ONE subprocess helper every git call funnels through (DRY by design).

    Output is captured (git can never open an editor or prompt), and non-zero exit
    codes become informative RuntimeErrors when check=True.
    """
    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"  # never hang waiting for credentials
    env["GIT_CONFIG_NOSYSTEM"] = "1"  # ignore the machine's /etc/gitconfig
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"command {' '.join(args)} timed out after {timeout}s") from exc
    if check and proc.returncode != 0:
        raise RuntimeError(
            "command failed (bug in the demo, not a git lesson):\n"
            f"  $ {' '.join(args)}\n  exit code: {proc.returncode}\n"
            f"  stdout: {(proc.stdout or '').strip()[:400]}\n"
            f"  stderr: {(proc.stderr or '').strip()[:400]}"
        )
    return proc


@dataclass(frozen=True)
class CommitRecord:
    """One commit as reported by `git log` (a node of the history DAG)."""
    hash: str
    parents: tuple[str, ...]
    subject: str
    author: str
    date: str
    refs: str

    @property
    def short_hash(self) -> str:
        return self.hash[:7]


@dataclass
class CommitSize:
    """Lines added/removed by one commit, parsed from `git log --numstat`."""
    short_hash: str
    subject: str
    insertions: int = 0
    deletions: int = 0
    files: int = 0
    binary: bool = False  # git prints '-' instead of counts for binary files


@dataclass(frozen=True)
class PullRequestRecord:
    """Offline stand-in for a pull request: what a reviewer sees on the page."""
    branch: str
    base: str
    commit_subjects: tuple[str, ...]
    files_changed: tuple[str, ...]
    insertions: int
    deletions: int

    def summary(self) -> str:
        lines = [f"  pull request (simulated): merge '{self.branch}' into '{self.base}'",
                 f"    commits: {len(self.commit_subjects)}"]
        lines += [f"      {s}" for s in self.commit_subjects]
        lines.append(f"    files changed: {len(self.files_changed)} (+{self.insertions}/-{self.deletions} lines)")
        lines += [f"      {name}" for name in self.files_changed]
        lines.append("    review verdict: approved (small, focused diffs)")
        return "\n".join(lines)


@dataclass(frozen=True)
class WorkflowEvent:
    """One step of the feature-branch workflow, as actually executed."""
    step: int  # 1..5, straight from the card's steps_or_details
    label: str
    kind: str  # branch | commit | push | review | merge | delete
    branch: str
    short_hash: str


@dataclass(frozen=True)
class LintReport:
    """Verdict for one candidate commit message."""
    message: str
    score: int
    verdict: str  # GOOD | NEEDS_WORK | REJECT
    issues: tuple[str, ...]


@dataclass
class CommitGraph:
    """Commits plus a deterministic layout: one lane per branch, depth = generation."""
    commits: list[CommitRecord]
    lane_of: dict[str, int]
    depth_of: dict[str, int]
    lane_names: list[str]


_ACTIVE_REPOS: list["GitRepo"] = []


def close_all_repos() -> None:
    """Delete every throwaway repository tree; called in main()'s finally block."""
    while _ACTIVE_REPOS:
        try:
            _ACTIVE_REPOS.pop().close()
        except OSError as exc:  # cleanup must never mask a real result
            print(f"  warning: temp dir cleanup issue: {exc}")


def init_bare_remote(path) -> Path:
    """Create an empty bare repository with HEAD on 'main' (stand-in remote).

    Without the symbolic-ref, a fresh bare repo points HEAD at 'master', and clones
    would check out a branch name that does not match the pushed 'main'.
    """
    path = Path(path)
    _run_command(["git", "init", "--quiet", "--bare", str(path)])
    _run_command(["git", "-C", str(path), "symbolic-ref", "HEAD", "refs/heads/main"])
    return path


class GitRepo:
    """A disposable Git repository living inside a TemporaryDirectory.

    All git invocations go through `git -C <root>` and the single helper
    _run_command, so the process can never touch files outside this throwaway
    tree. A per-repo identity is configured BEFORE the first commit because the
    sandbox has no global git identity.
    """

    def __init__(self, name: str = "project") -> None:
        self._setup_shell(name)
        self.root.mkdir(parents=True, exist_ok=True)
        self._git("init", "--quiet")
        self._git("symbolic-ref", "HEAD", "refs/heads/main")  # normalize branch on any git 2.x
        self._configure_identity()

    @classmethod
    def clone_from(cls, source, name: str = "project") -> "GitRepo":
        """Clone `source` (e.g. our bare stand-in remote) into a fresh throwaway repo."""
        repo = cls.__new__(cls)
        repo._setup_shell(name)
        _run_command(["git", "clone", "--quiet", str(source), str(repo.root)])
        repo._configure_identity()
        return repo

    def _setup_shell(self, name: str) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="math013_")
        self.base = Path(self._tmp.name)
        self.root = self.base / name
        # Empty hooks dir inside the temp tree: no hook anywhere on this machine runs.
        self._hooks_dir = self.base / "disabled-hooks"
        self._hooks_dir.mkdir()
        _ACTIVE_REPOS.append(self)

    def _configure_identity(self) -> None:
        for key, value in (("user.name", "Learner"), ("user.email", "learner@example.com"),
                           ("commit.gpgsign", "false"), ("core.hooksPath", str(self._hooks_dir))):
            self._git("config", key, value)

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        """Run one git command against this repo; the only git entry point (DRY)."""
        return _run_command(["git", "-C", str(self.root), *args], check=check)

    def write(self, rel: str, content: str | bytes) -> "GitRepo":
        """Write a file inside the repo; rejects paths escaping the work tree."""
        if not isinstance(rel, str):
            raise TypeError(f"relative path must be str, got {type(rel).__name__}")
        if not isinstance(content, (str, bytes)):
            raise TypeError(f"content must be str or bytes, got {type(content).__name__}")
        candidate = Path(rel)
        if candidate.is_absolute():
            raise ValueError(f"expected a path relative to the repo root, got {rel!r}")
        target = (self.root / candidate).resolve()
        if target != self.root.resolve() and self.root.resolve() not in target.parents:
            raise ValueError(f"path {rel!r} escapes the throwaway repository; refusing to write")
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
        return self

    def read(self, rel: str) -> str:
        return (self.root / rel).read_text(encoding="utf-8")

    def status_lines(self, ignored: bool = False) -> list[str]:
        args = ["status", "--porcelain"] + (["--ignored"] if ignored else [])
        return [l for l in self._git(*args).stdout.splitlines() if l.strip()]

    def is_clean(self) -> bool:
        return not self.status_lines()

    def add(self, *paths: str) -> None:
        self._git("add", *paths)

    def commit(self, message: str) -> str:
        self._git("commit", "-m", message)
        return self.head()

    def head(self) -> str:
        return self._git("rev-parse", "HEAD").stdout.strip()

    def branches(self) -> list[str]:
        return [l.strip() for l in self._git("branch", "--format=%(refname:short)").stdout.splitlines() if l.strip()]

    def checkout(self, branch: str, create: bool = False) -> None:
        self._git(*(("checkout", "-b") if create else ("checkout",)), branch)

    def checkout_path(self, ref: str, path: str) -> None:
        """Restore one file from any commit, e.g. checkout_path(hash, 'config.yaml')."""
        self._git("checkout", ref, "--", path)

    def merge(self, branch: str, message: str | None = None, no_ff: bool = False) -> subprocess.CompletedProcess:
        """Merge `branch`; conflicts are EXPECTED teaching moments, so check=False."""
        args = ["merge"] + (["--no-ff"] if no_ff else []) + (["-m", message] if message else [])
        return self._git(*args, branch, check=False)

    def commits(self, ref: str = "--all") -> list[CommitRecord]:
        """Commits reachable from `ref`; [] for a repo with no commits (edge case)."""
        fmt = "%H%x1f%P%x1f%s%x1f%an%x1f%ad%x1f%D"
        proc = self._git("log", ref, f"--format={fmt}", "--date=short", check=False)
        if proc.returncode != 0:
            return []  # fresh `git init`: log has nothing to show yet, do not crash
        records = []
        for line in proc.stdout.splitlines():
            if line.strip():
                h, parents, subject, author, date, refs = line.split("\x1f", 5)
                records.append(CommitRecord(h, tuple(parents.split()) if parents else (),
                                            subject, author, date, refs))
        return records

    def rev_list(self, *args: str) -> list[str]:
        return self._git("rev-list", *args).stdout.split()

    def rev_parse(self, ref: str) -> str:
        return self._git("rev-parse", ref).stdout.strip()

    def diff_text(self, *args: str) -> str:
        return self._git("diff", *args).stdout

    def diff_numstat(self, refspec: str) -> list[tuple[int, int, str]]:
        """Per-file (insertions, deletions, path) for a diff like 'main...branch'."""
        rows = []
        for line in self._git("diff", "--numstat", refspec).stdout.splitlines():
            add, dele, path = line.split("\t")
            rows.append((0 if add == "-" else int(add), 0 if dele == "-" else int(dele), path))
        return rows

    def commit_sizes(self, ref: str = "HEAD") -> list[CommitSize]:
        """Per-commit change size, parsed from real `git log --numstat` output."""
        sizes: list[CommitSize] = []
        for line in self._git("log", ref, "--numstat", "--format=%h%x1f%s").stdout.splitlines():
            if not line.strip():
                continue
            if "\t" in line:  # a numstat row belongs to the last seen commit header
                add, dele, _path = line.split("\t", 2)
                if not sizes:
                    continue
                current = sizes[-1]
                current.files += 1
                if add == "-" or dele == "-":
                    current.binary = True
                else:
                    current.insertions += int(add)
                    current.deletions += int(dele)
            else:
                short, subject = line.split("\x1f", 1)
                sizes.append(CommitSize(short_hash=short, subject=subject))
        return sizes

    def check_ignore(self, path: str) -> tuple[bool, str]:
        """(ignored?, matching rule) from `git check-ignore -v`."""
        proc = self._git("check-ignore", "-v", path, check=False)
        if proc.returncode not in (0, 1):
            raise RuntimeError(f"git check-ignore failed: {proc.stderr.strip()}")
        return proc.returncode == 0, proc.stdout.strip()

    def ls_files(self) -> list[str]:
        return self._git("ls-files").stdout.splitlines()

    def push(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        return self._git("push", *args, check=check)

    def remote_add(self, name: str, url) -> None:
        self._git("remote", "add", name, str(url))

    def git_size_bytes(self) -> int:
        """Total bytes under .git — measures how much history bloat costs."""
        return sum(p.stat().st_size for p in (self.root / ".git").rglob("*") if p.is_file())

    def new_sibling(self, name: str) -> Path:
        """A path next to the repo (same temp tree) for bare remotes."""
        return self.base / name

    def close(self) -> None:
        """Delete the whole throwaway tree (repo, bare remotes, disabled hooks)."""
        self._tmp.cleanup()
        if self in _ACTIVE_REPOS:
            _ACTIVE_REPOS.remove(self)


class SyntheticProject:
    """Deterministic (seed 42) generator of the tiny synthetic ML project files."""

    @staticmethod
    def config_yaml(lr: float = 0.001, epochs: int = 10, batch_size: int = 32, seed: int = SEED) -> str:
        return "\n".join(["# training configuration for the demo project", "model: tiny-mlp",
                          f"learning_rate: {lr}", f"epochs: {epochs}", f"batch_size: {batch_size}",
                          f"seed: {seed}", "data:", "  split: 0.8", "  shuffle: true"]) + "\n"

    @staticmethod
    def train_log(rows: int = 12, seed: int = SEED) -> str:
        rng = np.random.default_rng(seed)
        lines = ["epoch,train_loss,val_loss"]
        for epoch in range(1, rows + 1):
            train = 2.4 * np.exp(-0.18 * epoch) + rng.normal(0.0, 0.02)
            val = 2.5 * np.exp(-0.16 * epoch) + rng.normal(0.0, 0.03)
            lines.append(f"{epoch},{train:.4f},{val:.4f}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def checkpoint_bytes(mib: int = 2, seed: int = SEED) -> bytes:
        """Uniform random bytes: barely compressible, so .git growth is visible."""
        return np.random.default_rng(seed).bytes(mib * 1024 * 1024)

    @staticmethod
    def readme(title: str = "# Demo project",
               body: str = "Tiny ML project used to learn git basics (synthetic, seed 42).") -> str:
        return f"{title}\n\n{body}\nBuilt for card MATH-013.\n"

    @staticmethod
    def tokenizer_source(fixed: bool = False) -> str:
        """Toy tokenizer file; fixed=True adds the empty-input guard (branch change)."""
        lines = ['"""Toy tokenizer used as demo file content (never executed)."""', "",
                 "VOCAB = {'<pad>': 0, '<unk>': 1, 'robot': 2, 'count': 3}", "", "", "def encode(text):"]
        lines += (["    if not text.strip():", "        return []  # empty input must not crash",
                   "    return [VOCAB.get(tok, 1) for tok in text.split()]"] if fixed
                  else ["    return [VOCAB.get(tok, 1) for tok in text.split()]"])
        lines += ["", "", "def decode(ids):", "    inverse = {v: k for k, v in VOCAB.items()}",
                  '    return " ".join(inverse[i] for i in ids)', ""]
        return "\n".join(lines)

    @staticmethod
    def validation_script() -> str:
        return '''"""Round-trip tokenizer validation (card example; file content only)."""
from tokenizer import decode, encode

SAMPLES = ["robot count", "", "unknown words here"]

for text in SAMPLES:
    ids = encode(text)
    assert decode(ids) == " ".join(text.split()), f"round trip failed for {text!r}"
print("tokenizer round-trip: OK")
'''

    @staticmethod
    def eval_script() -> str:
        return '''"""Macro-F1 evaluation for the demo project (file content only)."""
def macro_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
'''

    @staticmethod
    def experiment_notes(rows: int = 120, seed: int = SEED) -> str:
        rng = np.random.default_rng(seed)
        lines = ["# experiment notes (all in one giant commit: hard to review)"]
        for i in range(1, rows + 1):
            loss = 2.4 * np.exp(-0.02 * i) + rng.normal(0.0, 0.05)
            lines.append(f"- run {i:03d}: lr={0.0005 * i:.4f} observed_loss={loss:.4f}")
        return "\n".join(lines) + "\n"


class CommitMessageLinter:
    """Scores commit messages; vague messages are the card's pitfall #2."""
    VAGUE_SINGLE = {"update", "updates", "fix", "fixed", "fixes", "change", "changes", "test",
                    "tests", "commit", "stuff", "misc", "tmp", "final", "done", "asdf", "wip"}
    LAZY_WORDS = {"wip", "stuff", "misc", "asdf", "whatever", "hack"}
    GENERIC = VAGUE_SINGLE | LAZY_WORDS | {"the", "thing", "things", "it", "some"}

    def lint(self, message) -> LintReport:
        if not isinstance(message, str):
            raise TypeError(f"commit message must be str, got {type(message).__name__}")
        text = message.strip()
        if not text:
            raise ValueError("commit message is empty")
        subject = text.splitlines()[0]
        words = [w.strip(".,!:;") for w in subject.split()]
        issues: list[str] = []
        score = 100
        if len(text) < 15:
            score -= 30
            issues.append("too short to explain why the change was made (<15 chars)")
        if len(words) <= 2 and subject.lower().strip(".,!:;") in self.VAGUE_SINGLE:
            score -= 50
            issues.append(f"single vague word {subject!r} says nothing about WHAT changed")
        if any(w.lower() in self.LAZY_WORDS for w in words):
            score -= 25
            issues.append("contains lazy filler (wip/stuff/misc) a reviewer cannot act on")
        if 1 <= len(words) <= 3 and all(w.lower() in self.GENERIC for w in words):
            score -= 40
            issues.append("every word is generic; name the file/feature you touched")
        if len(subject) > 72:
            score -= 15
            issues.append("subject over 72 characters; move detail into the body")
        if not subject[0].isupper():
            score -= 10
            issues.append("subject should start with a capital imperative verb (Add/Fix/...)")
        score = max(0, score)
        verdict = "GOOD" if score >= 80 else ("NEEDS_WORK" if score >= 50 else "REJECT")
        return LintReport(text, score, verdict, tuple(issues))


class ExperimentGuard:
    """Pre-flight check refusing to run an experiment on a dirty working tree.

    Implements the card's failure signal 'untracked changes during experiments':
    without a clean tree the run cannot be tied to a commit hash, so its results
    would not be reproducible.
    """

    def __init__(self, repo: GitRepo, action: str = "start the training run") -> None:
        self.repo = repo
        self.action = action

    def ensure_clean(self) -> None:
        changes = self.repo.status_lines()
        if changes:
            details = "\n".join(f"      {c}" for c in changes)
            raise RuntimeError(f"Refusing to {self.action}: {len(changes)} uncommitted change(s).\n"
                              f"{details}\n      Commit (or stash) first so the run can be tied to a commit hash.")


def open_pull_request(repo: GitRepo, branch: str, base: str = "main") -> PullRequestRecord:
    """Simulate a pull request: `git log base..branch` + `git diff --numstat base...branch`."""
    subjects = tuple(f"{c.short_hash} {c.subject}" for c in repo.commits(f"{base}..{branch}"))
    stats = repo.diff_numstat(f"{base}...{branch}")
    return PullRequestRecord(branch=branch, base=base, commit_subjects=subjects,
                             files_changed=tuple(path for _, _, path in stats),
                             insertions=sum(a for a, _, _ in stats),
                             deletions=sum(d for _, d, _ in stats))


class GitBasicsScenario:
    """Happy path: init, .gitignore, meaningful commits, diff, log, recovery."""

    def run(self) -> GitRepo:
        repo = GitRepo("basics-project")
        print(f"  throwaway repo at {repo.root} (TemporaryDirectory; nothing else is touched)")
        try:
            repo.write("../escape.txt", "must never be written")
        except ValueError as exc:
            print(f"  input validation: {exc}")
        repo.write("README.md", SyntheticProject.readme())
        repo.write(".gitignore", GITIGNORE_TEXT)
        repo.add(".")
        h1 = repo.commit("Add README and .gitignore for artifacts")
        print(f"  commit 1: {h1[:7]} (tracked files: {', '.join(repo.ls_files())})")
        repo.write("config.yaml", SyntheticProject.config_yaml(lr=0.001))
        repo.write("train_log.csv", SyntheticProject.train_log())
        repo.add(".")
        repo.commit("Add baseline training config and loss log")
        repo.write("config.yaml", SyntheticProject.config_yaml(lr=0.005))
        print("  edited learning_rate 0.001 -> 0.005; unstaged `git diff` shows:")
        for line in repo.diff_text().splitlines():
            if line[:1] in "+-" and not line.startswith(("+++", "---")):
                print(f"      {line}")
        repo.add("config.yaml")
        h3 = repo.commit("Lower learning rate to 0.005 after loss spikes")
        print(f"  commit 3: {h3[:7]}; git log --oneline (real output):")
        for line in repo._git("log", "--oneline").stdout.splitlines():
            print(f"      {line}")
        print("  recovery: the 0.005 run regressed, restoring config.yaml from commit 2 ...")
        second = [c for c in repo.commits() if "baseline training config" in c.subject][0]
        repo.checkout_path(second.hash, "config.yaml")
        restored = repo.read("config.yaml")
        assert "learning_rate: 0.001" in restored, "restore did not bring back the old config"
        lr_line = [l for l in restored.splitlines() if "learning_rate" in l][0]
        print(f"      restored file now contains: {lr_line}")
        repo.add("config.yaml")
        repo.commit("Restore lr 0.001 config after 0.005 regression")
        print("  parent links (newest first) prove history is a chain of immutable snapshots:")
        for c in repo.commits():
            parents = ", ".join(p[:7] for p in c.parents) or "none (root commit)"
            print(f"      {c.short_hash} <- parents: {parents} | {c.subject[:46]}")
        fresh = GitRepo("empty-repo-edge-case")
        print(f"  edge case (empty repo): commits() returns {len(fresh.commits())} entries, "
              f"clean status: {fresh.is_clean()} (git log itself would fail here)")
        return repo


class FeatureBranchWorkflowScenario:
    """The card's method end-to-end, with a local bare clone as the remote."""

    def __init__(self) -> None:
        self.repo: GitRepo | None = None
        self.events: list[WorkflowEvent] = []

    def run(self) -> None:
        repo = GitRepo("feature-branch-project")
        self.repo = repo
        branch = "add-tokenizer-validation"  # exact branch name from the card example
        repo.write("README.md", SyntheticProject.readme())
        repo.write("tokenizer.py", SyntheticProject.tokenizer_source())
        repo.add(".")
        repo.commit("Add project skeleton with toy tokenizer")
        repo.write("config.yaml", SyntheticProject.config_yaml())
        repo.add("config.yaml")
        base = repo.commit("Add training config")
        remote = repo.new_sibling("origin.git")
        _run_command(["git", "clone", "--quiet", "--bare", str(repo.root), str(remote)])
        repo.remote_add("origin", remote)
        print(f"  bare stand-in remote: {remote} (offline, safe; GitHub is unreachable here)")
        repo.checkout(branch, create=True)  # card example: git checkout -b add-tokenizer-validation
        self.events.append(WorkflowEvent(1, "branch from main", "branch", branch, base[:7]))
        repo.write("validate_tokenizer.py", SyntheticProject.validation_script())
        repo.add(".")
        ha = repo.commit("Add round-trip tokenizer validation test")  # card's example message
        self.events.append(WorkflowEvent(2, "commit: validation test", "commit", branch, ha[:7]))
        repo.write("tokenizer.py", SyntheticProject.tokenizer_source(fixed=True))
        repo.add(".")
        hb = repo.commit("Fix tokenizer edge case for empty input")
        self.events.append(WorkflowEvent(2, "commit: edge-case fix", "commit", branch, hb[:7]))
        push = repo.push("-u", "origin", branch)
        print(f"  pushed '{branch}' to the remote (git's own message follows):")
        print_git_output(push)
        self.events.append(WorkflowEvent(3, "push to origin", "push", branch, hb[:7]))
        print("  step 4, simulated pull request (what a reviewer sees):")
        print(open_pull_request(repo, branch).summary())
        self.events.append(WorkflowEvent(4, "PR review record", "review", branch, hb[:7]))
        repo.checkout("main")
        proc = repo.merge(branch, message=f"Merge branch '{branch}' into main", no_ff=True)
        assert proc.returncode == 0, "unexpected merge failure"
        merge_hash = repo.head()
        self.events.append(WorkflowEvent(5, "merge --no-ff", "merge", "main", merge_hash[:7]))
        repo.push("origin", "main")
        repo.push("origin", "--delete", branch)
        print(f"  merged and deleted the branch; local branches now: {repo.branches()}")
        self.events.append(WorkflowEvent(5, "delete branch", "delete", "main", merge_hash[:7]))
        print("  final history, git log --graph --oneline --all (real output):")
        for line in repo._git("log", "--graph", "--oneline", "--decorate", "--all").stdout.splitlines():
            print(f"      {line}")


class MergeConflictScenario:
    """Edge case: deliberately create a conflict, inspect it, resolve, validate."""

    def run(self) -> GitRepo:
        repo = GitRepo("merge-conflict-project")
        repo.write("config.yaml", SyntheticProject.config_yaml(lr=0.001))
        repo.add(".")
        repo.commit("Add baseline training config with lr 0.001")
        repo.checkout("feature/lr-tune", create=True)
        repo.write("config.yaml", SyntheticProject.config_yaml(lr=0.01))
        repo.add(".")
        repo.commit("Raise learning rate to 0.01 for faster convergence")
        repo.checkout("main")
        repo.write("config.yaml", SyntheticProject.config_yaml(lr=0.005))
        repo.add(".")
        repo.commit("Lower learning rate to 0.005 after loss spikes")
        print("  both branches edited the SAME learning_rate line; merging feature/lr-tune ...")
        proc = repo.merge("feature/lr-tune")
        print(f"  git merge exited with code {proc.returncode} (1 = conflict, as expected)")
        conflicted = [l[3:] for l in repo.status_lines() if l.startswith("UU")]
        assert conflicted == ["config.yaml"], f"expected exactly one conflict, got {conflicted}"
        print(f"  conflicted files (git status 'UU'): {conflicted}")
        print("  conflict markers in the working file (real content):")
        for line in repo.read("config.yaml").splitlines():
            if line.startswith(("<<<<<<<", "=======", ">>>>>>>")) or "learning_rate" in line:
                print(f"      {line}")
        repo.write("config.yaml", SyntheticProject.config_yaml(lr=0.005))  # deliberate choice
        repo.add("config.yaml")
        repo.commit("Merge feature/lr-tune: keep lr 0.005 (main) after resolving the conflict")
        parsed = yaml.safe_load(repo.read("config.yaml"))  # guard against silently broken merges
        assert parsed["learning_rate"] == 0.005, "resolved config lost the chosen value"
        print(f"  resolved file parses as YAML, learning_rate == {parsed['learning_rate']} "
              f"(card risk 'improperly resolved conflicts' checked)")
        merge = [c for c in repo.commits() if len(c.parents) == 2][0]
        print(f"  merge commit {merge.short_hash} has {len(merge.parents)} parents: "
              f"both histories preserved -> the graph really is a DAG")
        return repo


class LargeArtifactScenario:
    """Edge case: a committed binary bloats history; .gitignore prevents it."""

    def run(self) -> None:
        repo = GitRepo("bloated-project")
        repo.write("README.md", SyntheticProject.readme())
        repo.add(".")
        repo.commit("Add README")
        before = repo.git_size_bytes()
        chunk = SyntheticProject.checkpoint_bytes(mib=2)
        repo.write("checkpoints/model_checkpoint.bin", chunk)
        repo.add("checkpoints/model_checkpoint.bin")
        repo.commit("Add model checkpoint (mistake: binary inside git)")
        grew = (repo.git_size_bytes() - before) / 1024 / 1024
        assert grew >= 1.5, f"expected >= 1.5 MiB growth, saw {grew:.2f} MiB"
        size = repo.commit_sizes()[0]
        print(f"  .git grew by {grew:.2f} MiB from ONE 2 MiB checkpoint; numstat says "
              f"+{size.insertions}/-{size.deletions} lines, binary={size.binary} "
              "(git prints '-' for binaries, so reviews miss the bulk)")
        good = GitRepo("lean-project")
        good.write(".gitignore", GITIGNORE_TEXT)
        good.write("README.md", SyntheticProject.readme())
        good.add(".")
        good.commit("Add README and .gitignore for artifacts")
        good.write("checkpoints/model_checkpoint.bin", chunk)
        good.write("data/raw_split.csv", "id,label\n0,neg\n1,pos\n2,neg\n3,pos\n")
        good.write("__pycache__/tokenizer.cpython-312.pyc", b"\x00" + chunk[:64])
        ignored, rule = good.check_ignore("checkpoints/model_checkpoint.bin")
        print(f"  lean repo: check-ignore matched rule -> {rule or '(none)'}")
        print(f"  git status --porcelain is EMPTY: {good.is_clean()} (artifacts stay untracked)")
        print("  git status --short --ignored marks them '!!' (real output):")
        for line in good.status_lines(ignored=True):
            print(f"      {line}")
        repo.write(".gitignore", GITIGNORE_TEXT)
        repo.add(".gitignore")
        repo.commit("Add .gitignore (too late for the already-tracked checkpoint)")
        still_tracked = "checkpoints/model_checkpoint.bin" in repo.ls_files()
        print(f"  pitfall: .gitignore does NOT untrack already-committed files (tracked: {still_tracked})")
        repo._git("rm", "--cached", "checkpoints/model_checkpoint.bin")
        repo.commit("Untrack checkpoint; store weights outside git, reference by commit hash")
        print(f"  after git rm --cached: tracked? "
              f"{'checkpoints/model_checkpoint.bin' in repo.ls_files()} | "
              f"still on disk: {(repo.root / 'checkpoints/model_checkpoint.bin').exists()}")
        print(f"  but .git keeps {repo.git_size_bytes() / 1024 / 1024:.2f} MiB: history never "
              "forgets committed blobs, so prevention beats removal")


class CommitHygieneScenario:
    """Edge cases: vague messages, one giant commit vs small ones, dirty-tree guard."""

    def __init__(self) -> None:
        self.bad_repo: GitRepo | None = None
        self.good_repo: GitRepo | None = None

    def run(self) -> None:
        linter = CommitMessageLinter()
        print("  linting vague messages (card pitfall 'vague commit messages'):")
        for bad in ("update", "update stuff", "wip"):
            r = linter.lint(bad)
            print(f"      {r.message!r:16} -> {r.verdict:10} score={r.score:3} "
                  f"issues={'; '.join(r.issues) or 'none'}")
        try:
            linter.lint(None)
        except TypeError as exc:
            print(f"      wrong type rejected: {exc}")
        good_msg = "Add round-trip tokenizer validation test"
        print(f"      {good_msg!r} -> {linter.lint(good_msg).verdict} (the card's own example)")
        bad = GitRepo("one-shot-commit-project")
        bad.write("README.md", SyntheticProject.readme())
        bad.write("config.yaml", SyntheticProject.config_yaml(epochs=20))
        bad.write("validate_tokenizer.py", SyntheticProject.validation_script())
        bad.write("train_log.csv", SyntheticProject.train_log())
        bad.write("experiment_notes.md", SyntheticProject.experiment_notes(rows=120))
        bad.add(".")
        bad.commit("update")  # vague message committed anyway to show the failure mode
        good = GitRepo("focused-commits-project")
        good.write(".gitignore", GITIGNORE_TEXT)
        good.write("README.md", SyntheticProject.readme())
        good.add(".")
        good.commit("Add README and .gitignore for artifacts")
        good.write("config.yaml", SyntheticProject.config_yaml())
        good.add("config.yaml")
        good.commit("Add baseline training config")
        good.write("validate_tokenizer.py", SyntheticProject.validation_script())
        good.add("validate_tokenizer.py")
        good.commit("Add round-trip tokenizer validation test")
        good.write("train_log.csv", SyntheticProject.train_log())
        good.add("train_log.csv")
        good.commit("Add baseline loss log")
        good.write("config.yaml", SyntheticProject.config_yaml(epochs=20))
        good.add("config.yaml")
        good.commit("Extend training to 20 epochs")
        print("  change size per commit, from real git log --numstat:")
        for tag, r in (("one-shot", bad), ("focused", good)):
            for s in r.commit_sizes():
                print(f"      {tag:9} {s.short_hash} +{s.insertions}/-{s.deletions} "
                      f"in {s.files} file(s): {s.subject[:38]}")
        print("  experiment guard (card failure signal 'untracked changes during experiments'):")
        guard = ExperimentGuard(good, action="start the evaluation run")
        good.write("config.yaml", SyntheticProject.config_yaml(lr=0.003))
        try:
            guard.ensure_clean()
            print("      guard passed although the tree is dirty (unexpected!)")
        except RuntimeError as exc:
            print(f"      guard blocked the run: {str(exc).splitlines()[0]}")
        good.add("config.yaml")
        good.commit("Try lr 0.003 for the evaluation run")
        guard.ensure_clean()
        print("      after committing: guard passes, the run is tied to a commit hash")
        self.bad_repo, self.good_repo = bad, good


class RemoteSyncScenario:
    """Edge case: pushing without pulling first is rejected; fetch + pull recover."""

    def run(self) -> None:
        alice = GitRepo("alice-project")
        alice.write("README.md", "# shared demo\nline by alice\n")
        alice.add(".")
        alice.commit("Add README skeleton")
        remote = init_bare_remote(alice.new_sibling("team-remote.git"))
        alice.remote_add("origin", remote)
        print("  git remote -v (real output):")
        for line in alice._git("remote", "-v").stdout.splitlines():
            print(f"      {line}")
        print("  alice pushes her first commit:")
        print_git_output(alice.push("-u", "origin", "main"))
        bob = GitRepo.clone_from(remote, "bob-project")
        bob.write("README.md", "# shared demo\nline by alice\nline by bob\n")
        bob.add(".")
        bob.commit("Document the pull-before-push rule")
        print("  bob clones, commits and pushes (git's own message):")
        print_git_output(bob.push("origin", "main"))
        alice.write("notes.md", "experiment notes from alice\n")
        alice.add("notes.md")
        alice.commit("Add experiment notes")
        rejected = alice.push("origin", "main", check=False)
        print(f"  alice pushes WITHOUT pulling -> exit code {rejected.returncode}; git says:")
        print_git_output(rejected)
        alice._git("fetch", "origin")
        print("  after git fetch, git status -sb reports (real output):")
        for line in alice._git("status", "-sb").stdout.splitlines():
            print(f"      {line}")
        pull = alice._git("pull", "--no-rebase", "--no-edit", "origin", "main", check=False)
        if pull.returncode != 0:
            raise RuntimeError(f"pull failed unexpectedly:\n{pull.stderr}")
        print(f"  pulled and merged: {alice.head()[:7]} now contains both lines of work")
        print("  the push succeeds after pulling (git's own message):")
        print_git_output(alice.push("origin", "main"))
        print("  card risk (deliberately NOT run): force-push would overwrite bob's history;")
        print("  only ever force-push branches nobody else tracks.")
        print("  merged history, git log --graph --oneline --all (real output):")
        for line in alice._git("log", "--graph", "--oneline", "--all").stdout.splitlines():
            print(f"      {line}")


def build_commit_graph(repo: GitRepo) -> CommitGraph:
    """Assign each commit a lane (main first-parent lane = 0) and a generation depth."""
    commits = repo.commits()
    by_hash = {c.hash: c for c in commits}
    lane_of: dict[str, int] = {h: 0 for h in repo.rev_list("--first-parent", "main")}
    lane_names = ["main"]
    for branch in sorted(repo.branches()):
        if branch == "main" or repo.rev_parse(branch) in lane_of:
            continue
        members = [h for h in repo.rev_list(branch, "--not", "main") if h not in lane_of]
        if members:
            lane_of.update({h: len(lane_names) for h in members})
            lane_names.append(branch)
    leftover = [c.hash for c in commits if c.hash not in lane_of]  # deleted merged branches
    if leftover:
        lane_of.update({h: len(lane_names) for h in leftover})
        lane_names.append("merged feature branch")
    depth_of: dict[str, int] = {}
    pending = set(by_hash)
    while pending:  # fixpoint instead of recursion: roots get depth 0
        progressed = False
        for h in sorted(pending):
            if all(p in depth_of for p in by_hash[h].parents):
                depth_of[h] = 1 + max((depth_of[p] for p in by_hash[h].parents), default=-1)
                pending.discard(h)
                progressed = True
        if not progressed:
            break
    return CommitGraph(commits, lane_of, depth_of, lane_names)


def save_commit_dag_figure(repo: GitRepo, filename: str) -> None:
    """Figure 1: the commit history as a DAG, drawn from real `git log` output."""
    graph = build_commit_graph(repo)
    if not graph.commits:
        print(f"  [figure] skipped {filename}: repository has no commits")
        return
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    fig, ax = plt.subplots(figsize=(10.5, 4.6), constrained_layout=True)
    for c in graph.commits:
        x, y = graph.depth_of[c.hash], graph.lane_of[c.hash]
        for p in c.parents:
            if p in graph.lane_of and p in graph.depth_of:
                ax.plot([x, graph.depth_of[p]], [y, graph.lane_of[p]], color="0.7", lw=1.4, zorder=1)
    for c in graph.commits:
        x, y = graph.depth_of[c.hash], graph.lane_of[c.hash]
        ax.scatter([x], [y], s=170, color=colors[y % len(colors)], edgecolor="black", linewidth=0.9, zorder=2)
        ax.annotate(c.subject[:26], (x, y), xytext=(6, 6), textcoords="offset points", fontsize=6.5)
    merges = [c for c in graph.commits if len(c.parents) >= 2]
    for c in merges:
        ax.scatter([graph.depth_of[c.hash]], [graph.lane_of[c.hash]], marker="D", s=150,
                   color="#d62728", edgecolor="black", linewidth=0.9, zorder=3)
    head = repo.head()
    ax.scatter([graph.depth_of[head]], [graph.lane_of[head]], marker="*", s=330, color="gold",
               edgecolor="black", linewidth=0.9, zorder=4)
    ax.set_yticks(range(len(graph.lane_names)), labels=graph.lane_names, fontsize=9)
    ax.set_ylim(len(graph.lane_names) - 0.45, -0.55)
    ax.set_xlim(-0.45, max(graph.depth_of.values()) + 0.9)
    ax.set_xlabel("generation depth from the root commit (history flows left to right)")
    ax.set_ylabel("branch lane")
    ax.set_title("Commits are immutable snapshots; history is a DAG (real `git log` output)")
    proxies = [Line2D([0], [0], marker="o", color="w", markerfacecolor=colors[i % len(colors)],
                      markeredgecolor="black", markersize=9, label=f"{name} commits")
               for i, name in enumerate(graph.lane_names)]
    if merges:
        proxies.append(Line2D([0], [0], marker="D", color="w", markerfacecolor="#d62728",
                              markeredgecolor="black", markersize=9, label="merge commit (two parents)"))
    proxies.append(Line2D([0], [0], marker="*", color="w", markerfacecolor="gold",
                          markeredgecolor="black", markersize=13, label="HEAD (current checkout)"))
    ax.legend(handles=proxies, loc="lower right", fontsize=8)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  [figure] saved: {path}")


def save_workflow_timeline_figure(events: list[WorkflowEvent], filename: str) -> None:
    """Figure 2: the card's five feature-branch steps as a two-lane timeline."""
    branches = ["main"]
    for e in events:
        if e.branch not in branches:
            branches.append(e.branch)
    y_of = {b: i for i, b in enumerate(branches)}
    style = {"commit": ("o", "#1f77b4", 130), "push": ("*", "#ff7f0e", 260),
             "review": ("s", "#2ca02c", 130), "merge": ("D", "#d62728", 170),
             "branch": ("^", "#9467bd", 170), "delete": ("X", "#7f7f7f", 130)}
    n = len(events)
    fig, ax = plt.subplots(figsize=(11.5, 4.6), constrained_layout=True)
    for y in y_of.values():
        ax.hlines(y, -0.6, n - 0.4, color="0.9", lw=7, zorder=1)
    feature = next((e.branch for e in events if e.branch != "main"), None)
    for i, e in enumerate(events):
        if e.kind == "branch":
            ax.plot([i - 0.45, i], [y_of["main"], y_of[e.branch]], ls="--", color="#9467bd", lw=1.8, zorder=2)
        elif e.kind == "merge" and feature is not None:
            j = max(k for k, ev in enumerate(events[:i]) if ev.branch == feature)
            ax.plot([j, i], [y_of[feature], y_of[e.branch]], ls="--", color="#d62728", lw=1.8, zorder=2)
    for i, e in enumerate(events):
        marker, color, size = style[e.kind]
        ax.scatter([i], [y_of[e.branch]], marker=marker, s=size, color=color,
                   edgecolor="black", linewidth=0.8, zorder=3)
        ax.annotate(f"{e.step}. {e.label}", (i, y_of[e.branch]),
                    xytext=(0, 14 if e.branch == "main" else -20), textcoords="offset points",
                    fontsize=7, rotation=18, ha="center")
    ax.set_xticks(range(n), labels=[e.short_hash for e in events])
    ax.tick_params(axis="x", labelsize=7)
    ax.set_yticks(range(len(branches)), labels=branches, fontsize=9)
    ax.set_xlim(-0.7, n - 0.3)
    ax.set_ylim(len(branches) - 0.35, -0.8)
    ax.set_xlabel("workflow events in execution order (time flows left to right)")
    ax.set_ylabel("branch lane")
    ax.set_title("Feature-branch workflow, card MATH-013 (real commit hashes from the demo repo)")
    proxies = [Line2D([0], [0], marker=m, color="w", markerfacecolor=c, markeredgecolor="black",
                      markersize=9, label=lbl)
               for m, c, lbl in (("o", "#1f77b4", "commit"), ("*", "#ff7f0e", "push to remote"),
                                 ("s", "#2ca02c", "pull-request review record"),
                                 ("D", "#d62728", "merge into main"))]
    proxies.append(Line2D([0], [0], ls="--", color="#9467bd", label="branch out / merge back"))
    ax.legend(handles=proxies, loc="lower right", fontsize=8, ncol=2)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  [figure] saved: {path}")


def save_reviewability_figure(bad_sizes: list[CommitSize], good_sizes: list[CommitSize],
                              filename: str) -> None:
    """Figure 3: lines changed per commit — one giant commit vs five focused ones."""
    rows = [("one-shot history", s) for s in bad_sizes] + [("focused history", s) for s in good_sizes]
    labels = [f"{group}: {s.short_hash} {s.subject[:32]}" for group, s in rows]
    y = list(range(len(rows)))[::-1]
    fig, ax = plt.subplots(figsize=(11, max(3.2, 0.6 * len(rows))), constrained_layout=True)
    for yi, (_, s) in zip(y, rows):
        ax.barh(yi, s.insertions, height=0.55, color="#2ca02c")
        ax.barh(yi, s.deletions, left=s.insertions, height=0.55, color="#d62728")
    ax.axvline(50, color="black", ls="--", lw=1.2)
    ax.text(51, y[0] + 0.4, "review target: keep commits under 50 changed lines", fontsize=8)
    ax.set_yticks(y, labels=labels, fontsize=8)
    ax.set_xlabel("lines changed per commit (from real `git log --numstat` output)")
    ax.set_ylabel("commit")
    ax.set_title("Small, focused commits improve reviewability (card principle)")
    ax.legend(handles=[Patch(facecolor="#2ca02c", label="insertions"),
                       Patch(facecolor="#d62728", label="deletions")], loc="lower right", fontsize=8)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"  [figure] saved: {path}")


def eli5_walkthrough() -> None:
    """Photo-album story on a real throwaway repo, narrated for a 5-year-old."""
    seed_all()
    print("  Imagine your project is a drawing book, and git is a magic photo album for it.")
    repo = GitRepo("storybook")
    print("  1. 'git init' buys an empty photo album. It lives in a throwaway folder,")
    print("     so we can play as much as we like and nothing real gets hurt.")
    repo.write("story.txt", "Once upon a time there was a little robot who loved to count.\n")
    print("  2. You draw page one: the robot story. 'git add' picks the page, and")
    print("     'git commit' takes a photo of it and sticks on a label: who, when, why.")
    repo.add("story.txt")
    photo1 = repo.commit("Start the robot story")
    print(f"     photo 1 = {photo1[:7]}")
    repo.write("story.txt", "Once upon a time there was a little robot who loved to count.\n"
                            "The robot counted stars every night.\n")
    print("  3. You add a second line. 'git diff' is a spot-the-difference puzzle; the")
    print("     lines with a + are the new bits:")
    for line in repo.diff_text().splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            print(f"        {line}")
    repo.add("story.txt")
    photo2 = repo.commit("Add the robot counting stars")
    print(f"     photo 2 = {photo2[:7]} ('git log' is the album's table of contents)")
    print("  4. 'git checkout -b new-ending' photocopies the whole album so far, so you")
    print("     can try a new ending without ever damaging the good copy.")
    repo.checkout("new-ending", create=True)
    repo.write("story.txt", "Once upon a time there was a little robot who loved to count.\n"
                            "The robot counted stars every night.\n"
                            "One night, the stars counted back.\n")
    repo.add("story.txt")
    repo.commit("Try the ending where the stars count back")
    repo.checkout("main")
    print(f"     on 'main' the story still ends the safe way: "
          f"{repo.read('story.txt').splitlines()[-1]!r}")
    print("  5. 'git merge new-ending' glues the good ending from the photocopy back")
    print("     into the main album:")
    outcome = repo.merge("new-ending")
    kind = ("fast-forward (main just catches up with the branch photo)"
            if "Fast-forward" in outcome.stdout else "merge commit")
    print(f"     merged ({kind}); last line now: {repo.read('story.txt').splitlines()[-1]!r}")
    print("  6. Oops, we miss the very first ending. The album never throws photos")
    print("     away, so we copy the old photo back over today's page:")
    repo.checkout_path(photo1, "story.txt")
    repo.add("story.txt")
    repo.commit("Go back to the first ending, it felt friendlier")
    print(f"     story now ends with: {repo.read('story.txt').splitlines()[-1]!r}")
    print("  7. 'git log' shows every photo, even the ones we changed our mind about:")
    for line in repo._git("log", "--oneline").stdout.splitlines():
        print(f"        {line}")
    print("  That is all of git's magic: take photos, label them, photocopy to try")
    print("  ideas, glue the good ones back, and copy an old photo over whenever you")
    print("  need to. Nothing outside our throwaway folder was touched.")


@dataclass
class Exercise1Solution:
    """Exercise 1: initialize a repo with a proper .gitignore and meaningful commits."""
    repo_name: str = "exercise1-project"

    def run(self) -> dict[str, bool]:
        linter = CommitMessageLinter()
        repo = GitRepo(self.repo_name)
        msg1 = "Add README and .gitignore for large artifacts"
        msg2 = "Add training config and baseline loss log"
        repo.write(".gitignore", GITIGNORE_TEXT)
        repo.write("README.md", SyntheticProject.readme())
        repo.add(".")
        repo.commit(msg1)
        repo.write("config.yaml", SyntheticProject.config_yaml())
        repo.write("train_log.csv", SyntheticProject.train_log())
        repo.add(".")
        repo.commit(msg2)
        repo.write("checkpoints/model_checkpoint.bin", SyntheticProject.checkpoint_bytes(mib=1))
        repo.write("data/raw_split.csv", "id,label\n0,neg\n1,pos\n2,neg\n3,pos\n")
        checks = {
            "clean status despite untracked artifacts": repo.is_clean(),
            "checkpoint not tracked": "checkpoints/model_checkpoint.bin" not in repo.ls_files(),
            "data dir not tracked": not any(p.startswith("data/") for p in repo.ls_files()),
            "both commit messages lint GOOD": all(linter.lint(m).verdict == "GOOD" for m in (msg1, msg2)),
        }
        print("  Exercise 1 verification:")
        for name, ok in checks.items():
            print(f"      [{'PASS' if ok else 'FAIL'}] {name}")
        ignored, rule = repo.check_ignore("checkpoints/model_checkpoint.bin")
        print(f"      check-ignore matched: {rule or '(nothing)'} (ignored={ignored})")
        print("      git log --oneline (real output):")
        for line in repo._git("log", "--oneline").stdout.splitlines():
            print(f"        {line}")
        return checks


@dataclass
class Exercise2Solution:
    """Exercise 2: branch, small commits, simulated pull request, merge, printed log."""
    branch_name: str = "feature/eval-metric"

    def run(self) -> PullRequestRecord:
        repo = GitRepo("exercise2-project")
        repo.write("README.md", SyntheticProject.readme())
        repo.write("config.yaml", SyntheticProject.config_yaml())
        repo.add(".")
        repo.commit("Add project skeleton with training config")
        repo.checkout(self.branch_name, create=True)
        repo.write("eval.py", SyntheticProject.eval_script())
        repo.add("eval.py")
        repo.commit("Add macro-F1 evaluation script")
        repo.write("config.yaml", SyntheticProject.config_yaml().replace(
            "batch_size: 32", "batch_size: 32\nmetric: macro_f1"))
        repo.add("config.yaml")
        repo.commit("Register macro_f1 as the reported metric")
        remote = init_bare_remote(repo.new_sibling("origin.git"))
        repo.remote_add("origin", remote)
        repo.push("-u", "origin", self.branch_name)
        record = open_pull_request(repo, self.branch_name)
        print("  Exercise 2 pull-request record (what a reviewer sees):")
        print(record.summary())
        repo.checkout("main")
        proc = repo.merge(self.branch_name, message=f"Merge branch '{self.branch_name}' into main", no_ff=True)
        assert proc.returncode == 0
        repo.push("origin", "main")
        repo.push("origin", "--delete", self.branch_name)
        print("  Exercise 2 resulting history (git log --graph --oneline --all, real output):")
        for line in repo._git("log", "--graph", "--oneline", "--all").stdout.splitlines():
            print(f"        {line}")
        return record


@dataclass
class Exercise3Solution:
    """Exercise 3: review a change with diff/log, then restore a previous file version."""

    def run(self) -> None:
        repo = GitRepo("exercise3-project")
        v1 = SyntheticProject.config_yaml(lr=0.001, epochs=10)
        v2 = SyntheticProject.config_yaml(lr=0.002, epochs=20)
        v3 = SyntheticProject.config_yaml(lr=0.010, epochs=20)
        repo.write("config.yaml", v1)
        repo.add(".")
        repo.commit("Add initial config with lr 0.001")
        repo.write("config.yaml", v2)
        repo.add("config.yaml")
        c2 = repo.commit("Raise lr to 0.002 and epochs to 20")
        repo.write("config.yaml", v3)
        repo.add("config.yaml")
        repo.commit("Bump lr to 0.010 for a quick experiment")
        print("  Exercise 3 review: diff between the last two commits (real output):")
        for line in repo.diff_text("HEAD~1", "HEAD").splitlines():
            if line[:1] in "+-" and not line.startswith(("+++", "---")):
                print(f"        {line}")
        print("  history of config.yaml (git log --follow --oneline, real output):")
        for line in repo._git("log", "--follow", "--oneline", "--", "config.yaml").stdout.splitlines():
            print(f"        {line}")
        print(f"  lr 0.010 diverged badly; restoring config.yaml from commit {c2[:7]} ...")
        repo.checkout_path(c2, "config.yaml")
        assert repo.read("config.yaml") == v2, "restored file does not match the v2 snapshot"
        print("      assert passed: restored file is byte-identical to the v2 commit content")
        repo.add("config.yaml")
        repo.commit("Restore lr 0.002 config after the 0.010 experiment regressed")
        print("  final history (git log --oneline, real output):")
        for line in repo._git("log", "--oneline").stdout.splitlines():
            print(f"        {line}")


def main() -> None:
    """Run every scenario, the ELI5 walkthrough, the exercises and all figures."""
    seed_all()
    print("=" * 72 + "\nMATH-013: Git Version Control and Collaborative Workflows\n" + "=" * 72)
    print(f"  {_run_command(['git', '--version']).stdout.strip()} | python seed {SEED} | figures: {FIGURES_DIR}")
    try:
        section("Scenario 1/6: basics — snapshots, diff, log, recovering old versions")
        GitBasicsScenario().run()
        section("Scenario 2/6: feature-branch workflow with a bare clone as remote")
        feature = FeatureBranchWorkflowScenario()
        feature.run()
        section("Scenario 3/6: merge conflict — create, inspect, resolve, validate")
        MergeConflictScenario().run()
        section("Scenario 4/6: large binary artifacts versus .gitignore")
        LargeArtifactScenario().run()
        section("Scenario 5/6: commit hygiene — message lint, commit size, clean-tree guard")
        hygiene = CommitHygieneScenario()
        hygiene.run()
        section("Scenario 6/6: remote synchronization — pull before you push")
        RemoteSyncScenario().run()
        section("Figures")
        assert feature.repo is not None and hygiene.bad_repo is not None and hygiene.good_repo is not None
        save_commit_dag_figure(feature.repo, FIG1_NAME)
        save_workflow_timeline_figure(feature.events, FIG2_NAME)
        save_reviewability_figure(hygiene.bad_repo.commit_sizes(),
                                   hygiene.good_repo.commit_sizes(), FIG3_NAME)
        section("ELI5 walkthrough (photo-album story)")
        eli5_walkthrough()
        section("Exercise solutions")
        Exercise1Solution().run()
        Exercise2Solution().run()
        Exercise3Solution().run()
        section("Done")
        print(f"  all figures saved under: {FIGURES_DIR}")
        print(f"  git ran ONLY inside TemporaryDirectory sandboxes; "
              f"{len(_ACTIVE_REPOS)} repo trees will now be cleaned up")
    finally:
        close_all_repos()


if __name__ == "__main__":
    main()
