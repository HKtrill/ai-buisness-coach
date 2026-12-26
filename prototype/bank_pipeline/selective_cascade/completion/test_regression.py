"""The regression gate: counting that ignores the order of the reports, suites whose evidence is complete, the one registered
historical failure, and the cause of the order-dependent one."""
import ast
import itertools
import json
import subprocess
import sys

import pytest

from selective_cascade import contract as K
from selective_cascade.completion import exits
from selective_cascade.completion import regression as G

KNOWN = next(iter(G.KNOWN))
NOW = ("AssertionError: assert ['manifest no...ked notebook'] == [] Left contains one more item: 'manifest notebook prototype/"
       "bank_pipeline/research_logs/pr48/final_evidence.ipynb is not a tracked notebook' Use -v to get more diff")
COMMITTED = ("AssertionError: assert {'prototype/b...} == {'prototype/c...} Extra items in the left set: 'prototype/bank_pipeline/"
             "research_logs/pr48/final_evidence.ipynb' 'prototype/bank_pipeline/research_logs/pr48/glass_stage2_development.ipynb' Use -v")
AT_BASE = ("AssertionError: assert ['tracked not...the manifest'] == [] Left contains one more item: 'tracked notebook prototype/"
           "bank_pipeline/research_logs/pr48/glass_stage2_development.ipynb is not listed in the manifest' Use -v to get more diff")
LINK = "this Windows account may not create symbolic links"


def case(test, outcome="passed", message=""):
    module, _, name = test.partition("::")
    tag = dict(failed="failure", error="error", skipped="skipped").get(outcome)
    from xml.sax.saxutils import quoteattr
    inner = "" if tag is None else f"<{tag} message={quoteattr(message)}/>"
    return f"<testcase classname={quoteattr(module)} name={quoteattr(name)}>{inner}</testcase>"


def report(path, cases):
    path.write_text("<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- counting
@pytest.mark.parametrize("outcomes, final", [
    (("passed", "skipped"), "passed"), (("passed", "failed"), "failed"), (("passed", "error"), "error"), (("skipped", "failed"), "failed"),
    (("skipped", "error"), "error"), (("failed", "error"), "failed"), (("passed", "skipped", "failed"), "failed"),
    (("passed", "skipped", "error"), "error"), (("skipped", "skipped"), "skipped"), (("passed", "passed"), "passed"),
    (("passed", "skipped", "failed", "error"), "failed")])
def test_the_order_of_the_reports_never_changes_the_outcome(tmp_path, outcomes, final):
    seen = []
    for n, order in enumerate(itertools.permutations(outcomes)):
        folder = tmp_path / str(n)
        folder.mkdir()
        files = [report(folder / f"{i}.xml", [case("m::t", o, f"why {o}")]) for i, o in enumerate(order)]
        for given in (files, files[::-1]):
            c = G.count(given)
            assert (c["distinct"], c["invocations"], c[final]) == (1, len(order), 1)
            assert sum(c[o] for o in G.RANK) == 1
            assert (c["failures"] == ["m::t"]) == (final in ("failed", "error"))              # a failure is never hidden
            kept = sorted((r["outcome"], r.get("reason", "")) for r in c["repeated"]["m::t"])
            assert kept == sorted((o, "" if o == "passed" else f"why {o}") for o in order)       # every outcome and reason is kept
        seen.append({k: c[k] for k in (*G.RANK, "distinct", "invocations", "failures", "skips", "missing_checks")})
    assert all(s == seen[0] for s in seen)


def test_a_case_repeated_inside_one_report_and_two_parameter_sets(tmp_path):
    c = G.count([report(tmp_path / "a.xml", [case("m::t[1]"), case("m::t[2]", "skipped", LINK), case("m::t[1]", "error", "teardown"),
                                             case("m.C::t[1]"), case("n::t[1]")])])
    assert (c["distinct"], c["invocations"]) == (4, 5) and c["failures"] == ["m::t[1]"] and list(c["skips"]) == ["m::t[2]"]
    with pytest.raises(K.ContractError, match="holds no test"):
        G.count([report(tmp_path / "b.xml", [])])


def test_a_skip_counts_only_with_its_registered_reason_and_module():
    assert G._skip("selective_cascade.closeout.test_backup::t", LINK)["kind"] == "platform"
    assert G._skip("selective_cascade.corrections.test_runs::t", LINK)["kind"] == "missing"                    # another module
    assert G._skip("selective_cascade.closeout.test_backup::t", "local (Windows run evidence)")["kind"] == "missing"
    assert G._skip("tests.corrected_stage4.test_step4a::t", "the fixture's screen opened a fold")["kind"] == "synthetic fixture"


@pytest.mark.parametrize("node, name", [
    ("a/b/test_x.py::test_y", "a.b.test_x::test_y"), ("a/test_x.py::TestC::test_y[p::q/r.py]", "a.test_x.TestC::test_y[p::q/r.py]")])
def test_a_node_id_is_named_as_its_report_names_it(node, name):
    assert G.identity(node) == name


def test_pytest_itself_agrees_on_every_name(tmp_path):
    """The inventory and the report of a real run hold the same names, whatever the parameters look like."""
    from pathlib import Path
    f = tmp_path / "test_names.py"
    f.write_text("import pytest\n@pytest.mark.parametrize('v', ['a::b', 'c[d]', 'e/f.py', '\\u00e9', 'x y', '<&\"'])\n"
                 "def test_p(v): pass\nclass TestK:\n    def test_m(self): pass\n", encoding="utf-8")
    run = [sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-c", str(tmp_path / "none.ini"), "-q"]
    (tmp_path / "none.ini").write_text("[pytest]\n", encoding="utf-8")
    listed = subprocess.run([*run, "--collect-only", f.name], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8").stdout
    names = {G.identity(x) for x in listed.splitlines() if "::" in x}
    subprocess.run([*run, "--junitxml=r.xml", f.name], cwd=tmp_path, capture_output=True, check=True)
    assert names == {c["test"] for c in G.outcomes(Path(tmp_path / "r.xml"))} and len(names) == 7


# --------------------------------------------------------------------------- a suite's evidence
def plant(folder, name, cases=None, inventory=None, code=None, **change):
    """The evidence of a suite as ``run`` leaves it."""
    args = G.SUITES[name].args
    if inventory is None:
        inventory = [G.identity(a if "::" in a else (a if a.endswith(".py") else f"{a}/test_x.py") + ("::r" if name == "realdata" else "::t"))
                     for a in args if (K.BANK / a).exists()]
        inventory += [t for t in G.STORE_TESTS if any(t.startswith(a.removesuffix(".py").replace("/", ".")) for a in args) and (
            name != "upstream" or "fit_free" in t) and (name != "realdata" or "fit_free" not in t)]
        inventory += list(G.RECORD_TESTS) if name == "records" else [KNOWN] if name == "packaging" else []
    changed = cases or {}
    rows = [case(t, *changed.get(t, ("failed", NOW) if t == KNOWN else ("passed",))) for t in inventory if changed.get(t) != "absent"]
    xml = report(folder / f"tests_{name}.xml", rows)
    failed = any("<failure" in r or "<error" in r for r in rows)
    body = dict(kind="pr48.test_suite/1", suite=name, gate=G.SUITES[name].gate, args=list(args), inventory=inventory, deselected=0,
                exit_code=int(failed) if code is None else code, seconds=1.0, report=xml.name, digest=G._sha(xml))
    (folder / f"tests_{name}.json").write_text(json.dumps(dict(body, **change)), encoding="utf-8")


def diagnose(folder, **outcome):
    got = dict(base_manifest=("failed", AT_BASE), base_stage2_alone=("passed", ""), base_stage2_after_leak=("failed", "problem"),
               now_stage2_after_leak=("failed", "problem"), now_stage2_after_fixture=("failed", "problem"))
    got.update(outcome)
    rows = {n: dict(report=f"diagnostic_{n}.xml", digest=G._sha(report(folder / f"diagnostic_{n}.xml", [
        case(G.identity(G.SCENARIOS[n][2]), *v)]))) for n, v in got.items()}
    (folder / "diagnostics.json").write_text(json.dumps(dict(kind="pr48.test_diagnostics/1", base=G.BASE, scenarios=rows)), encoding="utf-8")


REQUIRED = [n for n, s in G.SUITES.items() if s.gate == "required"]


@pytest.fixture
def world(tmp_path):
    for n in REQUIRED:
        plant(tmp_path, n)
    diagnose(tmp_path)
    return tmp_path


def unmet(folder):
    return [f["fact"].split(":")[0] for f in exits._regression(G.judge(folder)) if not f["holds"]]


def test_a_complete_regression_holds_and_reports_the_known_failure_apart(world):
    g = G.judge(world)
    assert unmet(world) == [] and list(g["known_failures"]) == [KNOWN] == g["counts"]["failures"] and g["other_failures"] == []
    assert g["known_failures"][KNOWN]["owner"] == "PR 50" and g["diagnostics"]["gate"] == "diagnostic"
    assert set(g["store_tests"].values()) == {"passed"} and set(g["suites"]) == set(REQUIRED) and "records" not in g["suites"]


SUITE, STORE, FAILED, SKIP, DIAG = ("every required suite ran to its end, with an outcome for each test it collects",
                                    "the checks that need the local stores ran and passed",
                                    "nothing failed but a registered historical failure, which the unmodified Commit 5 tree has too",
                                    "no skip stands for a missing research check",
                                    "the diagnostics ran, and no historical failure got worse")


@pytest.mark.parametrize("name", REQUIRED)
def test_a_suite_that_did_not_run_is_found(world, name):
    (world / f"tests_{name}.json").unlink()
    assert SUITE in unmet(world) and G.suite(name, world)["problems"] == ["it did not run"]


def test_an_empty_folder_supports_nothing(tmp_path):
    assert unmet(tmp_path) == [SUITE, STORE, FAILED, SKIP, DIAG]
    assert set(f["holds"] for f in exits._regression({})) == {False}


@pytest.mark.parametrize("break_it, why", [
    (lambda w: plant(w, "stage2", inventory=[]), "it collects no test"),
    (lambda w: plant(w, "stage2", {"tests.stage2.test_x::t": "absent"}), "collected tests have no outcome"),
    (lambda w: plant(w, "upstream", inventory=["standalone5a.test_x::t"]), "nothing in tests/corrected_stage4 was collected"),
    (lambda w: plant(w, "stage2", code=2), "pytest ended with 2, so the run is not complete"),
    (lambda w: plant(w, "stage2", code=1), "which its report contradicts"),
    (lambda w: plant(w, "stage2", args=["tests/stage2", "-k", "x"]), "another definition"),
    (lambda w: plant(w, "stage2", gate="diagnostic"), "another definition"),
    (lambda w: report(w / "tests_stage2.xml", [case("tests.stage2.test_x::t")] * 2), "missing or altered"),
    (lambda w: (w / "tests_stage2.xml").unlink(), "missing or altered"),
    (lambda w: plant(w, "stage2", {"tests.stage2.test_x::t": ("failed", "new")}), "failed: tests.stage2.test_x::t"),
    (lambda w: plant(w, "stage2", {"tests.stage2.test_x::t": ("error", "new")}), "error: tests.stage2.test_x::t"),
    (lambda w: plant(w, "stage2", {"tests.stage2.test_x::t": ("skipped", "no stores")}), "skipped without an accepted reason")])
def test_incomplete_or_altered_evidence_is_not_enough(world, break_it, why):
    break_it(world)
    name = "upstream" if "stage4" in why else "stage2"
    assert any(why in p for p in G.suite(name, world)["problems"]) and SUITE in unmet(world)


@pytest.mark.parametrize("test", G.STORE_TESTS)
@pytest.mark.parametrize("state", ["absent", ("skipped", "the archive is local (Windows run evidence)"), ("failed", "x")])
def test_each_store_check_must_have_run_and_passed(world, test, state):
    name = "upstream" if "fit_free" in test else "realdata" if test.startswith(("tests.", "pr47")) else "selective_cascade"
    plant(world, name, {test: state})
    assert STORE in unmet(world) and SUITE in unmet(world)


# --------------------------------------------------------------------------- the registered failure and the diagnostics
@pytest.mark.parametrize("message, known", [
    (NOW, True), (COMMITTED, True), ("AssertionError: something new", False), (AT_BASE, False),
    (NOW.replace("one more item", "2 more items"), False), (NOW.replace("final_evidence", "another"), False),
    (COMMITTED.replace("' Use", "' 'prototype/bank_pipeline/x.ipynb' Use"), False)])
def test_the_registered_failure_counts_only_with_its_registered_message(world, message, known):
    plant(world, "packaging", {KNOWN: ("failed", message)})
    assert (unmet(world) == []) == known and (KNOWN in G.judge(world)["other_failures"]) != known


def test_the_registered_failure_must_fail_at_commit_5_too_and_may_be_fixed(world):
    diagnose(world, base_manifest=("passed", ""))
    assert unmet(world) == [FAILED]
    diagnose(world, base_manifest=("failed", "for another reason"))
    assert unmet(world) == [FAILED]
    plant(world, "packaging", {KNOWN: ("passed",)})
    assert unmet(world) == [] and G.judge(world)["known_failures"] == {}
    plant(world, "packaging", {KNOWN: ("error", NOW)})                              # an error is not the registered failure
    assert FAILED in unmet(world)


def test_the_diagnostics_are_needed_and_a_worse_result_blocks(world):
    diagnose(world, base_stage2_after_leak=("passed", ""))
    assert unmet(world) == [DIAG] and G.diagnosis(world)["worse"] == ["now_stage2_after_leak"]
    diagnose(world, now_stage2_after_leak=("passed", ""), now_stage2_after_fixture=("passed", ""))
    assert unmet(world) == []                                                       # better than Commit 5 is no problem
    (world / "diagnostic_base_manifest.xml").unlink()
    assert set(unmet(world)) == {FAILED, DIAG}


def test_the_stage_2_failure_is_the_leaked_hook_and_nothing_else():
    """The real test, alone and behind the leak: it fails only because each report then carries a fingerprint of its own call."""
    alone = subprocess.run([*G.PYTEST, "-q", G.STAGE2], cwd=K.BANK, capture_output=True, text=True, encoding="utf-8", errors="replace")
    after = subprocess.run([sys.executable, "-B", "-c", G.LEAK, "-p", "no:cacheprovider", "-q", G.STAGE2], cwd=K.BANK,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert (alone.returncode, after.returncode) == (0, 1), alone.stdout[-800:] + after.stdout[-800:]
    assert "pr47.step3b.recovery_problem/1" in after.stdout and "Omitting 16 identical items" in after.stdout


# --------------------------------------------------------------------------- definitions
def test_the_definitions_name_files_and_tests_that_exist():
    for n, s in G.SUITES.items():
        paths = [a.removeprefix("--ignore=") for a in s.args if "/" in a or a in ("standalone5a", "selective5b", "selective_cascade")]
        assert paths and all((K.BANK / p).exists() for p in paths), n
    assert [n for n, s in G.SUITES.items() if s.gate == "final"] == ["records"]
    for node in (*G.STORE_TESTS, *G.RECORD_TESTS, *map(G.identity, (G.MANIFEST, G.STAGE2, G.LEAKING))):
        module, _, name = node.partition("[")[0].partition("::")
        tree = ast.parse((K.BANK / (module.replace(".", "/") + ".py")).read_text(encoding="utf-8"))
        assert name in {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}, node


def test_the_registered_names_of_the_record_tests_are_all_of_them():
    tree = ast.parse((K.BANK / G.COMMITTED).read_text(encoding="utf-8"))
    names = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name.startswith("test_")}
    assert {t.partition("::")[2] for t in G.RECORD_TESTS} == names


@pytest.mark.parametrize("change", ["absent", ("skipped", LINK), ("failed", "x"), ("error", "x")])
@pytest.mark.parametrize("test", G.RECORD_TESTS)
def test_each_test_of_the_written_records_must_pass(tmp_path, test, change):
    plant(tmp_path, "records")
    assert G.suite("records", tmp_path)["problems"] == []
    plant(tmp_path, "records", {test: change})
    assert G.suite("records", tmp_path)["problems"]
    plant(tmp_path, "records", inventory=[t for t in G.RECORD_TESTS if t != test])       # a file that defines fewer tests
    assert G.suite("records", tmp_path)["problems"] == [f"did not pass: {test}"]


def test_run_keeps_an_inventory_and_overwrites_nothing(tmp_path, monkeypatch):
    small = G.Suite(("selective_cascade/completion/test_regression.py::test_a_node_id_is_named_as_its_report_names_it",), "required", "x")
    monkeypatch.setitem(G.SUITES, "stage2", small)
    r = G.run("stage2", tmp_path, say=lambda *a, **k: None)
    e = json.loads((tmp_path / "tests_stage2.json").read_text(encoding="utf-8"))
    assert r["problems"] == [] and r["tests"] == len(e["inventory"]) == 2 and e["exit_code"] == 0
    with pytest.raises(K.ContractError, match="never overwritten"):
        G.run("stage2", tmp_path)
