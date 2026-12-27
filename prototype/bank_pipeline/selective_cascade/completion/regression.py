"""The regression of PR 48 Commit 6: which suites are required, what each one ran, and whether that is enough to close.

* ``SUITES`` defines the groups. Each runs in a process of its own, so nothing one suite leaves behind reaches another.
* ``run`` asks pytest which tests a suite collects *before* it runs them, and keeps that inventory beside the JUnit report. A
  test that was collected and has no outcome is therefore found, and no total is written down anywhere.
* ``judge`` decides. A required suite needs its evidence, an outcome for every collected test, no failure, and no skip that
  stands for a missing research check. The checks in ``STORE_TESTS`` need the local stores and must have run and passed.
* ``KNOWN`` holds the one failure that is allowed: a pinned historical test whose expectation PR 48 cannot meet and may not
  edit. It counts as known only with the registered message, and only when the unmodified Commit 5 tree fails it too.
* ``diagnose`` makes that evidence, and shows the cause of the order-dependent Stage 2 failure. Diagnostics are reported apart
  and are never part of the passing regression; a test that got worse since Commit 5 still blocks.

**Counting** (``count``). A test is its module, class, name and parameters; two parameter sets are two tests. If it ran more
than once, the order of the reports does not matter: failed or errored anywhere is failed or errored, else passed anywhere is
passed, else it is skipped. Every outcome of such a test is kept, with the reason of each skip."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .. import contract as K
from . import require

#: the accepted Commit 5 tree, which the diagnostics run unmodified
BASE = "d61c3676f78c00c5852a56ccd41230791aca6339"


class Suite(NamedTuple):
    args: Tuple[str, ...]
    gate: str                    # "required": the exit matrix needs it; "final": the acceptance after the records needs it
    about: str


COMMITTED = "selective_cascade/completion/test_committed.py"
#: runs every PR 48 policy once in a small world, so it belongs to the long suite and does not hold up the replay
DECISIONS = "selective_cascade/completion/test_decisions.py"


def _own() -> List[str]:
    """The test files of this package, which the ``commit6`` suite runs."""
    return sorted(f"selective_cascade/completion/{p.name}" for p in Path(__file__).resolve().parent.glob("test_*.py"))


SUITES: Dict[str, Suite] = {
    "commit6": Suite((f"--ignore={COMMITTED}", f"--ignore={DECISIONS}", "selective_cascade/completion"), "required",
                     "the Commit 6 code"),
    "upstream": Suite(("tests/corrected_stage4", "standalone5a", "selective5b", "pr47_validation/test_replay.py",
                       "tests/feature_research/test_pr46_amendment.py"), "required",
                      "the PR 46 and PR 47 code that the replay and the comparison amendment rest on"),
    "stage2": Suite(("tests/stage2",), "required", "the Stage 2 routers"),
    "packaging": Suite(("tests/notebook_packaging",), "required", "the notebook manifest and its packaging tool"),
    "realdata": Suite(("-m", "realdata", "tests/realdata/test_pr47_asof_features.py", "tests/realdata/test_pr47_partition_graph.py",
                       "tests/realdata/test_pr47_step2b_pools.py", "pr47_validation/test_replay.py",
                       "tests/corrected_stage4/test_step4a.py"), "required", "PR 47's checks on the real training rows"),
    "selective_cascade": Suite((*(f"--ignore={p}" for p in _own() if p != DECISIONS), "selective_cascade"), "required",
                               "PR 48 Commits 1 to 5, and the replay of their seven policies"),
    "records": Suite((COMMITTED,), "final", "the records and the report as a clone will find them")}
#: tests that skip or fail without the Git-ignored stores of the research machine
STORE_TESTS = (
    "selective_cascade.corrections.test_repairs::test_r1_the_run_a_lock_records_pass_with_their_sealed_arrays[glass]",
    "selective_cascade.corrections.test_repairs::test_r1_the_run_a_lock_records_pass_with_their_sealed_arrays[opaque]",
    "selective_cascade.corrections.test_runs::test_run_b_registers_both_implementations_and_stage_8_consumes_each_iteration_once",
    "tests.corrected_stage4.test_step4a::test_the_check_is_fit_free_and_passes",
    "tests.corrected_stage4.test_step4a::test_the_real_seal_preflight_reads_no_outer_label_and_fits_nothing",
    "pr47_validation.test_replay::test_independent_thresholds_reject_a_changed_fold_count")
#: the tests of the written records, by name: a file that quietly defines fewer is not enough
RECORD_TESTS = tuple(f"selective_cascade.completion.test_committed::{n}" for n in (
    "test_the_records_bind_each_other_and_the_accepted_commit5_record",
    "test_the_exit_matrix_follows_from_the_evidence_it_holds", "test_the_report_is_the_one_the_records_give"))
#: what a skip means, by its reason and by the only modules it may come from. Any other skip is a missing research check
SKIPS = (("platform", r"may not create symbolic links|symbolic links need a privilege", r"selective_cascade\.closeout\.test_backup$",
          "the account may not create symbolic links; no research value depends on it"),
         ("synthetic fixture", r"the synthetic world did not lock every fold|the fixture's screen opened a fold",
          r"(selective_cascade\.corrections\.test_(glass_g1|opaque_a0l)|tests\.corrected_stage4\.test_step4a)$",
          "a small random fixture did not reach the branch under test on this machine; the recorded runs did not use it"))
MISSING = "missing", "a research check did not run"

MANIFEST = "tests/notebook_packaging/test_notebook_packaging.py::test_the_repository_manifest_lists_every_tracked_notebook"
STAGE2 = "tests/stage2/test_glass_union_obligations.py::test_explicit_none_arguments_equal_the_historical_call"
LEAKING = ("tests/corrected_cascade/test_step3b_recovery.py::"
           "test_a_real_cbc_proof_omits_exactly_phase_2_in_the_fit_and_its_repeat")
_PR48 = "prototype/bank_pipeline/research_logs/pr48/"
_ONE = r"Left contains one more item: '{} notebook " + re.escape(_PR48) + r"{}\.ipynb is not {}'"


def identity(nodeid: str) -> str:
    """A pytest node id as its JUnit report names it: ``module.Class::test[parameters]``."""
    address, bracket, parameters = nodeid.partition("[")
    parts = address.split("::")
    parts[0] = re.sub(r"\.py$", "", parts[0].replace("/", "."))
    return ".".join(parts[:-1]) + "::" + parts[-1] + bracket + parameters


KNOWN = {identity(MANIFEST): dict(
    suite="packaging", owner="PR 50", cause=(
        "the pinned test allows exactly two notebooks without an accepted execution, and PR 48 has two more. PR 47's identity "
        "check pins every file under tests/, so the test and that check have to change together"),
    #: at Commit 5; and now, before and after the commit that starts to track the evidence notebook
    base=(_ONE.format("tracked", "glass_stage2_development", "listed in the manifest"),),
    now=(_ONE.format("manifest", "final_evidence", "a tracked notebook"),
         r"Extra items in the left set:\s+'" + re.escape(_PR48) + r"final_evidence\.ipynb'\s+'" + re.escape(_PR48) +
         r"glass_stage2_development\.ipynb'(?!\s+')"))}


# =========================================================================== outcomes and counting
RANK = dict(skipped=0, passed=1, error=2, failed=3)


def outcomes(report: Path) -> List[Dict[str, Any]]:
    """Every invocation in one JUnit report: test, outcome, and the reason of a skip or the message of a failure."""
    out = []
    for c in ET.parse(report).getroot().iter("testcase"):
        found = {tag: c.find(tag) for tag in ("failure", "error", "skipped")}
        tag = next((t for t in ("failure", "error", "skipped") if found[t] is not None), None)
        text = "" if tag is None else " ".join(((found[tag].get("message") or "") + " " + (found[tag].text or "")
                                                if tag != "skipped" else (found[tag].get("message") or found[tag].text
                                                                          or "no reason given")).split())
        out.append(dict(test=f"{c.get('classname')}::{c.get('name')}", report=Path(report).name, message=text,
                        outcome=dict(failure="failed", error="error", skipped="skipped").get(tag, "passed")))
    return out


def _skip(test: str, reason: str) -> Dict[str, str]:
    module = test.partition("::")[0]
    kind, meaning = next(((k, text) for k, why, where, text in SKIPS if re.search(why, reason) and re.match(where, module)), MISSING)
    return dict(reason=reason[:300], kind=kind, implication=meaning)


def count(reports: Iterable[Path]) -> Dict[str, Any]:
    """Distinct tests of several reports, whatever their order (see the module docstring), beside the total invocations."""
    seen: Dict[str, List[Dict[str, Any]]] = {}
    runs = []
    for report in sorted(map(Path, reports), key=lambda p: p.name):
        cases = outcomes(report)
        require(cases, f"{report.name} holds no test")
        runs.append(dict(report=report.name, invocations=len(cases)))
        for c in cases:
            seen.setdefault(c["test"], []).append(c)
    final = {t: max((c["outcome"] for c in cs), key=RANK.__getitem__) for t, cs in seen.items()}
    skips = {t: _skip(t, min(c["message"] for c in seen[t] if c["outcome"] == "skipped"))
             for t, o in sorted(final.items()) if o == "skipped"}
    repeated = {t: [dict(report=c["report"], outcome=c["outcome"], **({"reason": c["message"][:300]} if c["message"] else {}))
                    for c in cs] for t, cs in sorted(seen.items()) if len(cs) > 1}
    return dict(distinct=len(seen), **{o: sum(v == o for v in final.values()) for o in RANK},
                invocations=sum(r["invocations"] for r in runs), runs=runs, skips=skips,
                failures=sorted(t for t, o in final.items() if RANK[o] > 1), repeated=repeated,
                missing_checks=sorted(t for t, v in skips.items() if v["kind"] == MISSING[0]))


# =========================================================================== running a suite
PYTEST = (sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider")


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(args: Sequence[str]) -> Tuple[List[str], int]:
    """What pytest collects for these arguments, without running it, and how many tests the markers leave out."""
    r = subprocess.run([*PYTEST, "--collect-only", "-q", *args], cwd=str(K.BANK), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    require(r.returncode == 0, f"pytest cannot collect {' '.join(args)}: {(r.stdout + r.stderr)[-1500:]}")
    lines = r.stdout.splitlines()
    names = [x for x in (lines[:lines.index("")] if "" in lines else lines) if "::" in x]
    left = re.search(r"(\d+) deselected", r.stdout)
    return [identity(n) for n in names], int(left[1]) if left else 0


def run(name: str, folder: Path, say=print) -> Dict[str, Any]:
    """One suite, with its inventory and its report in ``folder``; both are new files."""
    from ..closeout.backup import write_new
    s, folder = SUITES[name], Path(folder)
    report, evidence = folder / f"tests_{name}.xml", folder / f"tests_{name}.json"
    require(not report.exists() and not evidence.exists(), f"{report.name} exists already: a report is never overwritten")
    inventory, left = collect(s.args)
    say(f"{name}: {len(inventory)} tests" + (f", {left} more are left out by their marker" if left else ""), flush=True)
    clock = perf_counter()
    code = subprocess.run([*PYTEST, "-q", "-rs", f"--junitxml={report}", *s.args], cwd=str(K.BANK)).returncode
    write_new(evidence, (json.dumps(dict(
        kind="pr48.test_suite/1", suite=name, gate=s.gate, args=list(s.args), inventory=inventory, deselected=left, exit_code=code,
        seconds=round(perf_counter() - clock, 1), report=report.name, digest=_sha(report) if report.exists() else None),
        indent=1) + "\n").encode("utf-8"))
    return suite(name, folder)


# =========================================================================== judging
def _known(test: str, message: str, when: str) -> bool:
    return test in KNOWN and any(re.search(p, message) for p in KNOWN[test][when])


def suite(name: str, folder: Path) -> Dict[str, Any]:
    """What one suite's evidence shows, and every reason why it is not enough. A missing piece is a reason, never a guess."""
    s, folder, problems = SUITES[name], Path(folder), []
    path = folder / f"tests_{name}.json"
    empty = dict(suite=name, gate=s.gate, about=s.about, tests=0, known_failures=[], reports=[])
    if not path.is_file():
        return dict(empty, problems=["it did not run"])
    e = json.loads(path.read_text(encoding="utf-8"))
    if (e["kind"], e["suite"], e["gate"], tuple(e["args"])) != ("pr48.test_suite/1", name, s.gate, s.args):
        return dict(empty, problems=["its evidence is of another definition of the suite"])
    report = folder / f"tests_{name}.xml"
    if not e["digest"] or not report.is_file() or _sha(report) != e["digest"]:
        return dict(empty, problems=[f"its report is missing or altered (pytest ended with {e['exit_code']})"])
    cases, expected = outcomes(report), set(e["inventory"])
    seen = {c["test"] for c in cases}
    if e["exit_code"] not in (0, 1):
        problems.append(f"pytest ended with {e['exit_code']}, so the run is not complete")
    if not expected:
        problems.append("it collects no test")
    for a in (a for a in s.args if (K.BANK / a).exists()):
        root = re.sub(r"\.py$", "", a).replace("/", ".")
        if not any(re.match(re.escape(root) + r"(\.|::)", t) for t in expected):
            problems.append(f"nothing in {a} was collected")
    if expected - seen:
        problems.append(f"{len(expected - seen)} collected tests have no outcome: {sorted(expected - seen)[:3]}")
    if seen - expected:
        problems.append(f"{len(seen - expected)} tests ran that were not collected: {sorted(seen - expected)[:3]}")
    bad = [c for c in cases if c["outcome"] in ("failed", "error")]
    known = sorted({c["test"] for c in bad if c["outcome"] == "failed" and _known(c["test"], c["message"], "now")})
    problems += [f"{c['outcome']}: {c['test']}" for c in bad if c["test"] not in known]
    if (e["exit_code"] == 0) != (not bad):
        problems.append(f"pytest ended with {e['exit_code']}, which its report contradicts")
    problems += [f"skipped without an accepted reason: {c['test']} ({c['message'][:160]})" for c in cases
                 if c["outcome"] == "skipped" and _skip(c["test"], c["message"])["kind"] == MISSING[0]]
    if name == "records":
        ran = {c["test"] for c in cases if c["outcome"] == "passed"}
        problems += [f"did not pass: {t}" for t in RECORD_TESTS if t not in ran]
    return dict(suite=name, gate=s.gate, about=s.about, tests=len(seen), deselected=e["deselected"], seconds=e["seconds"],
                inventory_digest=hashlib.sha256("\n".join(sorted(expected)).encode("utf-8")).hexdigest(), known_failures=known,
                reports=[report.name] if cases else [], report_digest=e["digest"], problems=problems)


def judge(folder: Path) -> Dict[str, Any]:
    """The required regression as a whole: every suite, the store-dependent checks, the known failure and the diagnostics."""
    folder = Path(folder)
    rows = [suite(n, folder) for n, s in SUITES.items() if s.gate == "required"]
    reports = [folder / r for row in rows for r in row["reports"]]
    t = count(reports) if reports else dict(distinct=0, invocations=0, failures=[], skips={}, missing_checks=[], repeated={}, runs=[],
                                            **{o: 0 for o in RANK})
    ran: Dict[str, str] = {}
    for r in reports:
        for c in outcomes(r):
            ran[c["test"]] = max(ran.get(c["test"], "skipped"), c["outcome"], key=RANK.__getitem__)
    stores = {n: ran.get(n, "did not run") for n in STORE_TESTS}
    d = diagnosis(folder)
    used = sorted({k for row in rows for k in row["known_failures"]})
    return dict(required=[r["suite"] for r in rows], suites={r["suite"]: {k: v for k, v in r.items() if k != "suite"} for r in rows}, counts=t, store_tests=stores,
                known_failures={k: dict(owner=KNOWN[k]["owner"], cause=KNOWN[k]["cause"], fails_at_commit5=k in d["base_failures"])
                                for k in used},
                other_failures=sorted(set(t["failures"]) - set(used)), diagnostics=d)


# =========================================================================== the diagnostics
#: PR 47's recovery fixture without its fits: the hook goes on, a monkeypatch keeps the hooked method, the hook is removed,
#: and then the monkeypatch puts the hooked method back. It stays on the class for the rest of the process
LEAK = """import sys, pytest
from corrected_cascade import recovery as R
from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import ILPRuleSelector as S
with pytest.MonkeyPatch.context() as mp:
    R.install()
    mp.setattr(S, '_optimize_pass', S._optimize_pass)
    R.uninstall()
assert not R.installed() and S._optimize_pass.__module__ == 'corrected_cascade.recovery'
sys.exit(pytest.main(sys.argv[1:]))
"""
#: scenario -> (tree, what runs before the test, the test); the last one repeats the real fixture, which fits a router
SCENARIOS = {
    "base_manifest": ("base", None, MANIFEST), "base_stage2_alone": ("base", None, STAGE2),
    "base_stage2_after_leak": ("base", "leak", STAGE2), "now_stage2_after_leak": ("now", "leak", STAGE2),
    "now_stage2_after_fixture": ("now", LEAKING, STAGE2)}


def baseline(folder: Path) -> Path:
    """The unmodified Commit 5 tree in ``folder``: a clone that borrows the repository's objects and only reads it."""
    folder, root = Path(folder), Path(__file__).resolve().parents[4]

    def git(*args) -> str:
        r = subprocess.run(["git", "-c", "core.longpaths=true", *args], capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        require(r.returncode == 0, f"git {args[0]} failed: {r.stderr[-500:]}")
        return r.stdout.strip()
    if not folder.exists():
        git("clone", "--quiet", "--shared", "--no-checkout", str(root), str(folder))
        git("-C", str(folder), "checkout", "--quiet", "--detach", BASE)
    require(git("-C", str(folder), "rev-parse", "HEAD") == BASE and
            git("-C", str(folder), "status", "--porcelain", "--untracked-files=no") == "",
            f"{folder} is not the unmodified Commit 5 tree: move it away and run again")
    return folder / K.BANK.relative_to(root)


def diagnose(folder: Path, say=print, scenarios: Optional[Mapping[str, Tuple[str, Optional[str], str]]] = None) -> Dict[str, Any]:
    """Both historical failures, at Commit 5 and now, each scenario in a process of its own."""
    from ..closeout.backup import write_new
    folder, rows = Path(folder), {}
    base = baseline(folder / "baseline")
    for name, (tree, before, test) in (scenarios or SCENARIOS).items():
        report = folder / f"diagnostic_{name}.xml"
        require(not report.exists(), f"{report.name} exists already: a report is never overwritten")
        head = [sys.executable, "-B", "-c", LEAK] if before == "leak" else list(PYTEST)
        say(f"  {name} ...", flush=True)
        r = subprocess.run([*head, "-p", "no:cacheprovider", "-q", f"--junitxml={report}",
                            *([before] if before not in (None, "leak") else []), test], cwd=str(base if tree == "base" else K.BANK),
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        require(report.is_file(), f"{name}: pytest wrote no report (exit {r.returncode}): {(r.stdout + r.stderr)[-1500:]}")
        rows[name] = dict(report=report.name, digest=_sha(report))
        say(f"  {name}: {_outcome(report, test)['outcome']}", flush=True)
    write_new(folder / "diagnostics.json", (json.dumps(dict(kind="pr48.test_diagnostics/1", base=BASE, scenarios=rows), indent=1)
                                            + "\n").encode("utf-8"))
    return diagnosis(folder)


def _outcome(report: Path, nodeid: str) -> Dict[str, Any]:
    return next((c for c in outcomes(report) if c["test"] == identity(nodeid)), dict(outcome="did not run", message=""))


def diagnosis(folder: Path) -> Dict[str, Any]:
    """What the diagnostics show. ``worse`` names a scenario that passes at Commit 5 and fails now."""
    folder = Path(folder)
    path, empty = folder / "diagnostics.json", dict(gate="diagnostic", complete=False, scenarios={}, base_failures=[], worse=[])
    if not path.is_file():
        return empty
    d, got = json.loads(path.read_text(encoding="utf-8")), {}
    if d["kind"] != "pr48.test_diagnostics/1" or d["base"] != BASE:
        return empty
    for name, (_, _, test) in SCENARIOS.items():
        report, row = folder / f"diagnostic_{name}.xml", d["scenarios"].get(name)
        if row is None or not report.is_file() or _sha(report) != row["digest"]:
            return empty
        got[name] = _outcome(report, test)
    manifest = identity(MANIFEST)
    return dict(
        gate="diagnostic", complete=all(v["outcome"] in ("passed", "failed") for v in got.values()), base=BASE,
        scenarios={n: dict(tree="Commit 5, unmodified" if SCENARIOS[n][0] == "base" else "this tree", test=identity(SCENARIOS[n][2]),
                           after=dict(leak="PR 47's recovery hook left on the class").get(SCENARIOS[n][1], SCENARIOS[n][1]),
                           outcome=v["outcome"], message=v["message"][:300]) for n, v in got.items()},
        base_failures=[manifest] if got["base_manifest"]["outcome"] == "failed" and _known(
            manifest, got["base_manifest"]["message"], "base") else [],
        worse=[n for a, n in (("base_stage2_after_leak", "now_stage2_after_leak"),)
               if got[a]["outcome"] == "passed" and got[n]["outcome"] != "passed"],
        cause="tests/corrected_cascade/test_step3b_recovery.py removes PR 47's recovery hook before the monkeypatch that saved the "
              "hooked method is undone, so the hook returns to ILPRuleSelector and stays. It adds a fingerprint of the call to each "
              "report and changes no selection. The Stage 2 test compares two reports whose calls differ on purpose. It is "
              "a teardown order in test code, and no suite here runs both files in one process", owner="PR 50")
