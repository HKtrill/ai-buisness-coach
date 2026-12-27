"""Identity check of the accepted Phase 1 reproduction (PR 39). It executes nothing historical and deserializes nothing.

    python -m cascade_workbench phase1 [--store DIR] [--notebooks DIR] [--out FILE]

Run ``c6_20261116_194111`` executed both cascade notebooks completely and compared them with the accepted baseline. Its five records
passed. That evidence is accepted; this check shows that it still belongs together:

* the source commit, its tree and the historical tag are the known ones;
* the five records and their sidecars are, byte for byte, the files in the source commit;
* the code of the source commit has the production and analysis identities that all five records state. The commit's own
  ``code_identity`` computes them in a temporary worktree. It hashes files and runs no step;
* the fitted artifacts the records name, and the four notebook copies outside the repository, have their recorded digests.

``preflight``, ``execute``, ``compare`` and the notebooks are never run: they would evaluate the exposed test split again. The
notebook copies are hashed, not read. A file that is not here is reported as missing, with its identity, and the check is then
incomplete, not passed. The tag is only read. The worktree has a unique name in the system's temporary folder, and only that one is
removed."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import manifest as M
from . import reference as R

SOURCE, TREE = "3aeb36f571ea1380b6ccb61f37e22b88e0038edd", "77806beebd77ff77028b43de4af94a01170ccad6"
TAG, TAG_OBJECT, TAG_COMMIT = ("phase1-baseline-2026-11-17", "aaba8b9efe404ffbfb08e7287e4067183e8f85f8",
                               "a9aa0b5a08782dd65b830136b45786b23a5b00c2")
RUN, FOLDER = "c6_20261116_194111", "research_logs/pr39/c6_20261116_194111"
RECORDS = ("preflight", "execution_glass", "execution_blackbox", "reproduction", "phase1_freeze")
NOTEBOOK_ENV = "CASCADE_WORKBENCH_PHASE1_NOTEBOOKS"
FORMAT = "pr49.phase1_identity/1"
WINDOWS = os.name == "nt"
VERIFIED, FAILED, MISSING = "verified", "failed", "missing"
#: what separates the source commit from the tagged one, below prototype/bank_pipeline/ except for README.md
BETWEEN = ("README.md", "blackbox_pipeline/models/mlp/estimator.py", "documentation/research_roadmap.md",
           "tests/stage1/test_blackbox_mlp_params.py", "tests/stage1/test_blackbox_mlp_stage.py", "tests/stage1/test_stage1_calibration.py",
           "tests/stage1/test_stage1_fold_isolation.py", "tests/stage2/test_rf_router_handoff.py", "tests/stage4/test_meta_xgb_handoff.py")
WHY = ("The tag was set after PR 40's maintenance. PR 40 clips the MLP's batch size to the number of rows in "
       "blackbox_pipeline/models/mlp/estimator.py, as scikit-learn did with a warning, and drops that warning's filter from six tests. "
       "The records identify the code before this change. They name Git head 830a244 because the reproduction tooling was not committed "
       "yet; 3aeb36f is the commit that holds the tree they identify. The tag stays where it is")


def _git(*args: str, cwd: Optional[Path] = None, text: bool = True):
    return subprocess.run(["git", *args], cwd=cwd or M.BANK, capture_output=True, check=True, timeout=900, **(
        dict(text=True, encoding="utf-8") if text else {})).stdout


def _check(name: str, expected: Any, found: Any, detail: str = "", required: bool = True) -> Dict[str, Any]:
    return dict(check=name, status=VERIFIED if expected == found else FAILED, expected=expected, found=found, detail=detail, required=required)


def _missing(name: str, expected: Any, where: str, required: bool = True) -> Dict[str, Any]:
    return dict(check=name, status=MISSING, expected=expected, found=None, detail=where, required=required)


# =========================================================================== git
def history() -> List[Dict[str, Any]]:
    """The commit, its tree, the tag and what lies between them. Everything is read from the repository's objects."""
    try:
        out = [_check("source commit: tree", TREE, _git("rev-parse", f"{SOURCE}^{{tree}}").strip())]
    except subprocess.CalledProcessError:
        return [_missing("source commit: tree", TREE, f"commit {SOURCE} is not in this repository. Run: git fetch origin {SOURCE}")]
    try:
        out.append(_check("tag: object and commit", [TAG_OBJECT, TAG_COMMIT], [
            _git("rev-parse", f"refs/tags/{TAG}").strip(), _git("rev-parse", f"refs/tags/{TAG}^{{commit}}").strip()]))
    except subprocess.CalledProcessError:
        return [*out, _missing("tag: object and commit", [TAG_OBJECT, TAG_COMMIT], f"run: git fetch origin tag {TAG}")]
    related = subprocess.run(["git", "merge-base", "--is-ancestor", SOURCE, TAG_COMMIT], cwd=M.BANK, capture_output=True).returncode == 0
    changed = [p.removeprefix("prototype/bank_pipeline/") for p in _git("diff", "--name-only", SOURCE, TAG_COMMIT).split()]
    return [*out, _check("tag: a later commit with other code", dict(source_is_an_ancestor=True, files=sorted(BETWEEN)),
                         dict(source_is_an_ancestor=related, files=sorted(changed)), WHY)]


def committed(relative: str) -> bytes:
    return _git("show", f"{SOURCE}:prototype/bank_pipeline/{relative}", text=False)


# =========================================================================== the records
def read_records() -> tuple:
    """(checks, records). The commit id pins the bytes; the sidecar and the working copy must agree with them."""
    checks, records = [], {}
    sha = lambda b: hashlib.sha256(b).hexdigest()
    for name in (*RECORDS, "upstream_pins"):
        data, side = committed(f"{FOLDER}/{name}.json"), committed(f"{FOLDER}/{name}.json.sha256").decode("ascii").strip()
        here = M.BANK / FOLDER / f"{name}.json"
        beside = here.with_name(here.name + ".sha256")
        found = [sha(here.read_bytes()) if here.is_file() else None, beside.read_text(encoding="ascii").strip() if beside.is_file() else None]
        checks.append(_check(f"record {name}: working copy and sidecar", [sha(data), side], found, "expected: the bytes in the source commit"))
        records[name] = json.loads(data)
        if name in RECORDS:
            r = records[name]
            checks.append(_check(f"record {name}: run and outcome", [RUN, True], [r.get("run_id"), r.get("passed")]))
    freeze = records["phase1_freeze"]
    for suite, x in sorted(freeze["regression"].items()):
        checks.append(_check(f"test evidence {suite}: digest", x["sha256"], sha(committed(f"{FOLDER}/{x['file']}")), x["file"]))
    for arm, x in sorted(freeze["executions"].items()):
        checks.append(_check(f"execution {arm}: the freeze names this record", sha(committed(f"{FOLDER}/{x['record']}")), x["sha256"]))
        ran = records[f"execution_{arm}"]["full_copy"]
        checks.append(_check(f"execution {arm}: it ran the source commit's notebook", ran["notebook_sha256"], sha(
            committed(ran["notebook"]).replace(b"\n", b"\r\n")), "the committed notebook with the Windows line endings it was run with"))
    return checks, records


# =========================================================================== the code, in a temporary worktree
def _worktrees() -> List[str]:
    return [line for line in _git("worktree", "list", "--porcelain").splitlines() if line.startswith("worktree ")]


def _remove(home: Path, tree: Path) -> str:
    """Remove the worktree this check made, and nothing else. An empty string, or what is left and how to remove it."""
    for attempt in range(5):
        done = subprocess.run(["git", "worktree", "remove", "--force", str(tree)], cwd=M.BANK, capture_output=True, text=True)
        if done.returncode == 0 or not tree.exists():
            shutil.rmtree(home, ignore_errors=True)
            return "" if not home.exists() else f"an empty folder is left: {home}"
        time.sleep(1 + attempt)                                         # a virus scanner can hold a file for a moment on Windows
    return f"the worktree is left at {tree}: {done.stderr.strip()}. Remove it with: git worktree remove --force \"{tree}\""


def code_identity() -> tuple:
    """(identity, cleanup). The source commit's own ``code_identity``, computed on its own files."""
    before = _worktrees()
    home = Path(tempfile.mkdtemp(prefix="pr49_phase1_")).resolve()
    tree, left = home / "source", ""
    (home / "no_hooks").mkdir()
    try:
        _git("-c", f"core.hooksPath={home / 'no_hooks'}", "-c", "core.longpaths=true", "-c", "core.autocrlf=false", "worktree", "add",
             "--detach", "--quiet", str(tree), SOURCE)
        M.require(_git("rev-parse", "HEAD", cwd=tree).strip() == SOURCE and not _git("status", "--porcelain", cwd=tree).strip(),
                  "the temporary worktree is not the source commit")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSTARTUP")}
        done = subprocess.run([sys.executable, "-B", "-c", "import json; from phase1_reproduction.runner import code_identity as c; "
                               "print('IDENTITY ' + json.dumps(c()))"], cwd=tree / "prototype" / "bank_pipeline", env=env, capture_output=True,
                              text=True, encoding="utf-8", timeout=900)
        line = next((x for x in done.stdout.splitlines() if x.startswith("IDENTITY ")), None)
        M.require(line, f"the source commit's code identity could not be computed: {done.stderr.strip()[-600:]}")
        identity = json.loads(line[len("IDENTITY "):])
    finally:
        left = _remove(home, tree) if tree.exists() else shutil.rmtree(home, ignore_errors=True) or ""
    return identity, _check("temporary worktree: removed, others untouched", dict(left="", worktrees=before), dict(
        left=left, worktrees=_worktrees()))


def code_checks(records: Mapping[str, Any]) -> List[Dict[str, Any]]:
    try:
        found, cleanup = code_identity()
    except (M.ManifestError, subprocess.SubprocessError, OSError, ValueError) as exc:
        said = getattr(exc, "stderr", "") or str(exc)
        return [dict(_check("source code: production and analysis identity", "computed", "not computed"), detail=str(said).strip()[-800:])]
    out = [cleanup]
    for part, keys in (("production", ("code_sha256", "files", "stage4_regeneration_sha256", "stage4_regeneration_files")),
                       ("analysis", ("sha256", "phase1_reproduction_files", "tests"))):
        have = {k: found[part][k] for k in keys}
        for name in RECORDS:
            stated = records[name]["code"][part]
            out.append(_check(f"source code: {part} identity of {name}", {k: stated[k] for k in keys}, have))
    return out


# =========================================================================== files outside Git
def _hash(name: str, places: Sequence[Path], sha256: str, required: bool = True) -> Dict[str, Any]:
    from shared.pinned_artifacts import sha256_file
    path = next((p for p in places if p.is_file()), None)
    if path is None:
        return _missing(name, sha256, "not found at " + "; ".join(map(str, dict.fromkeys(places))), required)
    return _check(name, sha256, sha256_file(path), str(path), required)


def artifacts(records: Mapping[str, Any], stores: R.Stores) -> List[Dict[str, Any]]:
    """Every fitted file the run pinned or produced, hashed and never opened. The older baseline files it was compared with are checked
    too when they are here. They are not part of the run, so an absent one does not make this check incomplete."""
    named: Dict[str, Dict[str, Any]] = {}
    groups = dict(pins=records["upstream_pins"]["files"], glass=records["execution_glass"]["produced"],
                  opaque=records["execution_blackbox"]["produced"], baseline=records["phase1_freeze"]["baseline"]["artifacts"])
    for group, files in groups.items():
        for role, f in files.items():
            one = named.setdefault(f["path"], dict(sha256=f["sha256"], stated=[]))
            if one["sha256"] != f["sha256"]:
                return [_check(f"artifact {f['path']}: one identity in every record", one["sha256"], f["sha256"])]
            one["stated"].append(f"{group}.{role}")
    return [_hash(f"artifact {', '.join(x['stated'])}", [stores.path(path)], x["sha256"], any(not g.startswith("baseline.") for g in x["stated"]))
            for path, x in sorted(named.items())]


def recorded_places(recorded: str) -> List[Path]:
    """The absolute path a record states for its notebook copy. It is a Windows path, so it names a file only there."""
    return [Path(recorded)] if WINDOWS else []


def notebook_places(recorded: str, notebooks: Optional[os.PathLike] = None) -> List[Path]:
    """Where a notebook copy may be, given the path its record states. A named folder, from ``notebooks`` or else from
    ``$CASCADE_WORKBENCH_PHASE1_NOTEBOOKS``, is the only place: a copy that is not in it is missing, whatever lies elsewhere. Without one:
    a folder ``pr39_c6_notebooks`` beside the repository or in the user's ``projects`` folder, and last the recorded path itself."""
    name, named = PureWindowsPath(recorded).name, notebooks or os.environ.get(NOTEBOOK_ENV)
    if named:
        return [Path(named).expanduser() / name]
    beside = Path(_git("rev-parse", "--show-toplevel").strip()).parent
    return [*(p / "pr39_c6_notebooks" / name for p in (beside, Path.home() / "projects")), *recorded_places(recorded)]


def notebook_copies(records: Mapping[str, Any], notebooks: Optional[os.PathLike] = None) -> List[Dict[str, Any]]:
    out = []
    for arm, x in sorted(records["phase1_freeze"]["executions"].items()):
        for kind in ("input_copy", "executed_copy"):
            recorded, ran = x[kind]["path"], records[f"execution_{arm}"]["execution"][kind]
            stated = ran["sha256"] if isinstance(ran, Mapping) else x[kind]["sha256"]
            out.append(_check(f"notebook {arm} {kind}: one identity in both records", x[kind]["sha256"], stated))
            out.append(_hash(f"notebook {arm} {kind}", notebook_places(recorded, notebooks), x[kind]["sha256"]))
    return out


# =========================================================================== all of it
def verify(stores: Optional[R.Stores] = None, notebooks: Optional[os.PathLike] = None, say=print) -> Dict[str, Any]:
    """Every check, whatever the others say. ``status``: verified, incomplete (something is missing) or failed."""
    from feature_research.research_records import content_digest
    stores, tag = stores or R.Stores.find(), lambda: _git("for-each-ref", "--format=%(objectname) %(refname)", "refs/tags")
    tags, checks = tag(), history()
    if checks[0]["status"] == VERIFIED:
        more, records = read_records()
        checks += [*more, *code_checks(records), *artifacts(records, stores), *notebook_copies(records, notebooks)]
    checks.append(_check("tags: none moved, added or removed", tags, tag()))
    if checks[-1]["status"] == VERIFIED:
        checks[-1].update(expected=f"{len(tags.split()) // 2} tags", found=f"{len(tags.split()) // 2} tags")
    states = [c["status"] for c in checks]
    status = "failed" if FAILED in states else "incomplete" if any(c["status"] == MISSING and c["required"] for c in checks) else "verified"
    for c in checks:
        if c["status"] != VERIFIED:
            say(f"  {c['status']}{'' if c['required'] else ' (not required)'}: {c['check']}: expected {c['expected']}, found {c['found']}. "
                f"{c['detail']}", flush=True)
    body = dict(format=FORMAT, status=status, source=SOURCE, run=RUN, tag=TAG, tag_differs=WHY, checks=checks, counts={
        s: states.count(s) for s in (VERIFIED, FAILED, MISSING)}, scope="identity only: nothing was executed, deserialized or evaluated",
        next_step="" if status == "verified" else "Give the missing files with --store (a copy of prototype/bank_pipeline that has models/) or "
                                                  "--notebooks (the folder of the four copies) and run the check again. It takes about a minute")
    body = json.loads(json.dumps(body, sort_keys=True))
    return dict(body, content_sha256=content_digest(body))
