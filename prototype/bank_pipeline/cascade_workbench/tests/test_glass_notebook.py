"""The GLASS notebook (``notebooks/glass_cascade.ipynb``): how it is written, two clean kernels, its training cells, and an experiment of one's own in it.

It is executed on the small accepted run of ``accepted``, with genuine models and genuine rule searches on made-up rows. That shows that the notebook works
and says nothing about the accepted cascade: its numbers come from the research machine. The numbers that stand in its text are held against the records.

The tools are those of ``test_opaque_notebook``, because both notebooks promise the same."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

import nbformat
import numpy as np
import pytest

from cascade_workbench import curves, kernels as K
from cascade_workbench import manifest as M
from cascade_workbench import outputs as O
from cascade_workbench import planning as PL
from cascade_workbench import replay_steps as S
from cascade_workbench import rulebook as B
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.experiments import Unconfirmed

from . import accepted
from . import examples as X
from .test_experiments import go
from .test_opaque_notebook import played, replaced, source_of, tampered, text_of, twice_a_figure, without_figure

NAME = "glass_cascade"
SOURCE = O.HERE / f"{NAME}.ipynb"
SECTIONS = ("Identity and status", "Architecture", "Configuration", "Population and features", "Stage 1: logistic regression",
            "Stage 2: two-pass symbolic router", "Stage 3: explainable boosting machine", "Stage 4: weighted formula", "Decisions and selective policies",
            "One customer", "A developer's experiment", "Cost and limitations")
#: The cells that show something which may differ between two clean runs, and the declared names of it. Everything else in them has to be the same.
MOVING = {"11.2": ["destination"], "11.8": ["destination"], "11.10": ["folder"], "12.2": ["seconds"]}
FIGURES = 29


@pytest.fixture(scope="module")
def nb():
    return json.loads(SOURCE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def whole(nb):
    """All of its text, on one line."""
    return " ".join("\n".join(text_of(c) for c in nb["cells"] if c["cell_type"] == "markdown").split())


# =========================================================================== how it is written
def test_it_has_its_twelve_sections_in_order_and_a_way_to_each(nb):
    said = "\n".join(text_of(c) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert tuple(re.findall(r"^## \d\d — (.+)$", said, flags=re.M)) == SECTIONS
    assert re.findall(r'<a id="(s\d\d)"></a>\n## (\d\d)', said) == [(f"s{n:02d}", f"{n:02d}") for n in range(1, 13)]
    first = text_of(nb["cells"][0])
    assert re.findall(r"^\| \[(\d\d)\]\(#s(\d\d)\)", first, flags=re.M) == [(f"{n:02d}",) * 2 for n in range(1, 13)], "a table of contents that leads there"
    assert set(re.findall(r"\]\(#(\w+)\)", said)) <= {f"s{n:02d}" for n in range(1, 13)}
    assert "It fits nothing and searches for no rules" in first and "Training starts only in" in first
    assert "Every figure and table says how its numbers came about" in first and re.search(r"proved optimal \| .*a better set may exist", first)


def test_every_cell_is_numbered_and_explained_before_it_runs(nb):
    cells, before = K.cells(nb), {}
    for c in cells:
        section, k = map(int, c.number.split("."))
        assert k == before.get(section, 0) + 1 and section >= max(before, default=1), c.number
        before[section] = k
        said = text_of(nb["cells"][c.index - 1])
        assert nb["cells"][c.index - 1]["cell_type"] == "markdown" and f"**{c.number}** " in said and len(said) < 1800, c.number
        assert max(map(len, text_of(nb["cells"][c.index]).split("\n"))) <= 118, c.number
    assert set(before) == set(range(1, 13)) and len({c["id"] for c in nb["cells"]}) == len(nb["cells"]) and all(
        re.fullmatch(r"glass-[\w-]+", c["id"]) for c in nb["cells"])


def test_every_stage_has_an_executable_cell_of_its_own_in_its_own_section(nb):
    calls = {c.number: {ast.unparse(n.func) for n in ast.walk(ast.parse(text_of(nb["cells"][c.index]))) if isinstance(n, ast.Call)} for c in K.cells(nb)}
    at = {call: [n for n, names in calls.items() if f"run.{call}" in names] for call in ("open", "features", "stage1", "stage2", "stage3", "votes", "stage4",
                                                                                         "verify", "decide")}
    assert at == dict(open=["4.1"], features=["4.4"], stage1=["5.3"], stage2=["6.5"], stage3=["7.2"], votes=["8.1"], stage4=["8.4"], verify=["8.12"],
                      decide=["9.1"])


def test_the_file_is_clean(nb):
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")               # a Windows checkout may have other line endings
    assert b"\r" not in raw and raw.endswith(b"}\n") and len(raw) < 100_000
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in nb["cells"] if c["cell_type"] == "code") and all(
        c["metadata"] == {} for c in nb["cells"])
    assert nb["metadata"] == dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python"))
    nbformat.validate(nbformat.reads(raw.decode("utf-8"), as_version=4))


def test_the_code_calls_the_workbench_and_trains_nothing_by_itself(nb):
    names, called = set(), []
    for c in K.cells(nb):
        for n in ast.walk(ast.parse(text_of(nb["cells"][c.index]))):
            if isinstance(n, ast.ImportFrom):
                names.add(n.module)
            elif isinstance(n, ast.Import):
                names |= {a.name for a in n.names}
            elif isinstance(n, ast.Call):
                called.append(ast.unparse(n.func))
    assert names == {"os", "sys", "tempfile", "pathlib", "numpy", "pandas", "IPython.display", "cascade_workbench", "cascade_workbench.configuration",
                     "cascade_workbench.experiments"}
    assert not [c for c in called if c.split(".")[-1] in ("fit", "partial_fit", "evaluate", "enter", "system", "Popen", "to_csv", "to_pickle", "dump", "save",
                                                          "solve")]
    assert [c for c in called if c.endswith(".run")] == ["trial.run", "trial.run"]


def test_no_confirmation_is_written_into_it(nb):
    """The code that confirms fits has twelve hexadecimal digits. The two cells that can train have an empty one."""
    raw = SOURCE.read_text(encoding="utf-8")
    assert not re.search(r"\b[0-9a-f]{12}\b", raw) and not re.search(r"\b20\d{6}-\d{6}\b", raw)
    for number, name in (("11.3", "CODE"), ("11.4", "CODE_FOR_THE_REST")):
        tree = ast.parse(source_of(nb, number))
        given = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) for t in n.targets}
        call, = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == "trial.run"]
        assert given == {name: ""} and {k.arg: ast.unparse(k.value) for k in call.keywords}["confirm"] == name
        assert "except Unconfirmed" in source_of(nb, number)
    assert raw.count("confirm=") == 2


def test_the_inventory_names_exactly_what_the_cells_keep(nb):
    asked, cells = O.inventory(NAME)["outputs"], K.cells(nb)
    kept = [(n, int(c.number.split(".")[0])) for c in cells for n in c.keeps]
    assert [(o["name"], o["section"]) for o in asked] == kept and len(set(n for n, _ in kept)) == len(kept) == 79
    assert all(o["what"] and (o["kind"] != "exhibit" or o["tables"]) for o in asked)
    without = [c.number for c in cells if not c.keeps]
    assert without == ["1.1", "1.2", "3.6", "4.7", "5.4", "6.6", "7.3", "11.3", "11.4",
                       "12.3"], "setup, texts of refusals, excerpts of kept arrays, the inventory"


def test_the_inventory_says_for_every_cell_what_is_to_be_seen(nb):
    """Independent of any run: a figure for every output that draws one, and nothing that belongs to no output but texts and prints."""
    body, cells = O.inventory(NAME), K.cells(nb)
    by = {o["name"]: o["display"] for o in body["outputs"]}
    assert list(body["cells"]) == [c.number for c in cells] and all(by.values()) and {v for d in by.values() for v in d} == {O.FIGURE, O.TEXT}
    for c in cells:
        assert [v for v in body["cells"][c.number] if v == O.FIGURE] == [v for n in c.keeps for v in by[n] if v == O.FIGURE], c.number
        assert not c.keeps or body["cells"][c.number] == [v for n in c.keeps for v in by[n]], c.number
    drawn = [n for n, d in by.items() if O.FIGURE in d]
    assert len(drawn) == FIGURES and {"architecture", "stage1.regression", "stage1.contributions", "stage2.rulebook", "stage2.searches", "stage2.rules_outer",
                                      "stage2.routes", "stage3.importance", "stage3.shapes", "stage4.formula", "stage4.ballots", "stage4.contributions",
                                      "stage4.changes", "policy.actions", "customer.stage1", "customer.stage2", "customer.stage3", "customer.stage4",
                                      "customer.way", "cost"} <= set(drawn)
    assert [o["name"] for o in body["outputs"] if o.get("changed")] == ["raw_rows", "stage1.by_hand", "stage3.by_hand"]


def test_only_cell_1_2_reads_what_chooses_the_run(nb):
    """A line that was changed there and not run again can then change nothing. Every other cell asks the run, its folder and what was made of them."""
    used = {c.number: {v.id for v in ast.walk(ast.parse(text_of(nb["cells"][c.index]))) if isinstance(v, ast.Name)} for c in K.cells(nb)}
    assert {n for n, names in used.items() if names & {"ACTIVE", "ONLY", "FOLDER"}} == {"1.2"} and {"ACTIVE", "ONLY", "FOLDER"} <= used["1.2"]
    known = {ast.unparse(t): ast.unparse(n.value) for n in ast.parse(source_of(nb, "1.2")).body if isinstance(n, ast.Assign) for t in n.targets}
    assert known["ONLY"] == "None" and known["FOLDER"] == "None" and known["run"] == "replay.Replay(lab.experiment(ACTIVE, fold=ONLY))"
    assert known["ACTIVE"] == "WorkbenchConfig.reference('glass')" and known["FOLD"] == "0 if ONLY is None else ONLY"


def test_the_inventory_covers_what_the_brief_asks_for():
    """Every stage with its raw outputs, the terms of the three sums, the rules and their solver, the votes, the policy, the verification and the customer."""
    by = {o["name"]: o for o in O.inventory(NAME)["outputs"]}
    arrays = {n: set(o.get("arrays", ())) for n, o in by.items()}
    assert {"rows", "refused", "raw"} == arrays["opened"] and {f"{w}{i}" for w in ("features", "history", "fallback") for i in (1, 2, 3)} == arrays["features"]
    assert {"stage1_proba", "stage1_flag", "linear", "lr_terms"} == arrays["stage1"]
    assert {"rule", "stage2_decision", "stage2_confidence", "router_base_rate", "router_score"} <= arrays["stage2"]
    assert {"stage3_raw", "stage3_calibrated", "stage3_flag", "ebm_terms"} <= arrays["stage3"]
    assert set(S.VOTES) == arrays["stage4.inputs"] == {"estimate", "vote", "confidence", "weight"} and arrays["policy"] == {"action"}
    assert {"R.score", "R.u", "R.decision", "R.confidence", "formula_terms", "action"} <= arrays["stage4"]
    tables = {n: set(o.get("tables", ())) for n, o in by.items()}
    assert {"rules", "bins", "passes", "searches", "overlaps", "checks"} == tables["stage2.rulebook"]
    assert {"searches", "status", "inner"} <= tables["stage2.searches"]
    assert {"stopped", "rules", "kept", "folds"} == tables["stage2.recovery"] and {"curves", "pairs"} == tables["stage3.shapes"]
    assert {"stage1.regression", "stage2.rules_outer", "stage2.rule_sets", "stage3.importance", "stage3.choices", "stage4.formula", "stage4.boundary",
            "stage4.overruled", "verification", "policy.tally", "customer.stage2", "customer.way", "inference", "trial.router"} <= set(by)


def test_only_tables_of_sums_and_comparisons_may_leave_the_computer():
    for o in O.inventory(NAME)["outputs"]:
        for t in o.get("outside", ()):
            columns = set(o["tables"][t])
            assert not columns & {"row", "customer", "score", "probability", "value_of_row"}, f"{o['name']}.{t}"
        if o.get("outside") or o.get("picture"):
            assert not o["name"].startswith(("customer", "raw", "inference")) and "by_hand" not in o["name"], o["name"]


# =========================================================================== what stands in the text
def test_the_numbers_in_the_text_are_those_of_the_accepted_cascade(nb, whole):
    known, ref = M.current()["populations"], W.reference("glass")
    rows, common, two = known["training"]["identity"]["rows"], known["common_development"], ref.values("stage2")
    kept = M.current()["systems"]["pr47_selective_reference.glass"]["policy"]["requested_retention"]
    from cascade_workbench import presentation as show
    routes = show.routes("glass")
    uncertain = None
    if "routes" in routes.tables:
        uncertain = int(routes.frame("routes").set_index("route")["rows"][lambda s: s.index.str.contains("ncertain")].iloc[0])
    for said in (
            f"{rows:,} training rows lose {rows - common['rows']:,}", f"leaves {common['rows']:,} rows with {common['positives']:,} subscribers",
            f"most rows are uncertain, {uncertain:,} of {common['rows']:,}",
            f"at least {two['min_union_npv_pass1']:.0%} non-subscribers, at most {two['max_union_leakage_rate_pass1']:.0%} of all subscribers, and "
            f"{two['min_union_support_pass1']} rows or more",
            f"at least {two['min_union_precision_pass2']:.0%} subscribers, and {two['min_union_support_pass2']} rows or more",
            f"With 64 bins instead of {ref.values('stage3')['max_bins']}",
            f"the surest {float(kept['positive']):.0%} of the positive and {float(kept['negative']):.0%} of the negative calls"):
        assert said in whole, said
    assert (two["max_pass1_rules"], two["max_pass2_rules"], two["max_complexity"]) == (8, 8, 3)
    assert "a set of at most eight" in whole and "A rule names one to three bins" in whole


def test_what_the_text_says_about_the_accepted_rules_and_their_solver_is_on_record(whole):
    """None of the five is proved optimal, all were accepted because the fit repeated itself, and what had stopped is counted as PR 47 has it."""
    from corrected_cascade import recovery as R
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import ILPRuleSelector
    proofs = [B.sealed_proof(f"outer_{k}") for k in range(5)]
    assert not any(p.optimal for p in proofs) and {p.status for p in proofs} == {"valid_unproven_documented"}
    assert "**In the accepted run no router of the five folds is proved optimal.**" in whole and "That does not make it the best" in whole
    assert "That no better set exists is not proved for any of the five folds" in whole
    assert f"The solver gets {ILPRuleSelector.TIME_LIMIT_PER_SOLVE} seconds for each phase" in whole
    assert "each has its own *solver gap*: the distance to its bound, divided by its own objective" in whole, "one number does not speak for both phases"
    assert "nothing open in the first and be far from a proof in the second" in whole and "Where none was recorded, the table says that" in whole
    scope = R.registration()["scope"]
    failed, blocked = len(scope["failed"]), len(scope["blocked"])
    words = {4: "Four"}
    assert f"{words[failed]} searches of PR 47 had stopped, and {blocked} steps were waiting for them" in whole
    assert f"completed these {failed + blocked} steps, and left the other {scope['completed']} as they were" in whole
    assert [n for n in scope["failed"] if n.startswith("outer")] == ["outer_1.glass_router"] and "the rules of fold 1 come from a second attempt" in whole
    assert sum(d["impossible"] for d in B.recovered().values()) == 3 and "in three cross-fits a Pass 1 takes no row" in whole
    plan = lambda k: PL.resolve(W.reference("glass").override(stage2=dict(max_pass2_rules=12)), fold=k)
    assert not plan(0).recovered and all(plan(k).recovered for k in range(1, 5)), "Fold 0 has none of them"
    assert len(plan(1).recovered) == max(len(plan(k).recovered) for k in range(5)) and "In folds 1 to 4 some searches had stopped" in whole


def test_what_the_text_says_about_the_accepted_models_is_on_record(whole):
    locks = json.loads((M.BANK / "research_logs/pr47/c4_20261213_152316/step4a_locks.json").read_text(encoding="utf-8"))["sites"]["glass"]
    weights = [locks[str(k)]["reference"]["outer"]["weights"] for k in range(5)]
    low, high = (f([w["glass"] for w in weights]) for f in (min, max))
    assert all(w["glass"] == min(w.values()) for w in weights) and f"weighs least in every fold, between {low:.2f} and {high:.2f}" in whole
    nodes = PL.seal()["nodes"]
    assert {nodes[f"outer_{k}.ebm_lock"]["lock"]["choice"] for k in range(5)} == {"zero"} and "all five folds chose the design without a pair" in whole
    seconds = [sum(nodes[n]["seconds"] for n in PL.resolve(W.reference("glass").override(stage2=dict(max_pass2_rules=12)), fold=k).nodes if n.split(".")[
        1] in ("glass_router", "glass_crossfit")) for k in range(5)]
    assert min(seconds) > 3600 and "PR 47 needed hours for the searches of one fold" in whole


def test_its_links_lead_somewhere(nb):
    for link in re.findall(r"\]\(((?!#)[^)]+)\)", "\n".join(text_of(c) for c in nb["cells"] if c["cell_type"] == "markdown")):
        assert (SOURCE.parent / link).resolve().is_file(), link


# =========================================================================== two clean kernels
@pytest.fixture(scope="module")
def world(accepted_glass_run):
    with pytest.MonkeyPatch.context() as mp:
        yield accepted.install(accepted_glass_run, mp)
        accepted_glass_run.leave()


@pytest.fixture(scope="module")
def checked(world, tmp_path_factory):
    """The folder of a complete check: both runs and their comparison."""
    folder = tmp_path_factory.mktemp("check") / "runs"
    before = ["import sys", f"sys.path.insert(0, {str(M.BANK)!r})", "from cascade_workbench.tests import accepted", f"accepted.enter({str(world.root)!r})"]
    for name in K.RUNS:
        r = K.run(NAME, folder, name, before=before, say=lambda line: None)
        assert r["state"] == "finished", r["problem"]
    return folder


def test_two_clean_kernels_agree_on_every_value(checked):
    """With two hash seeds. PR 47 keeps the conditions of a rule as a set, so this is where an order that depends on the process would show."""
    found = K.compare(checked)
    assert found["agree"] and found["values"]["differing"] == 0 and len(found["values"]["outputs"]) == len(O.inventory(NAME)["outputs"])
    assert found["values"]["values"] > 200_000 and not found["values"]["incomplete"] and found["synthetic"]
    moved = {c["number"]: c["differs_in"] for c in found["cells"] if not c["same_text"]}
    assert all(c["same"] and c["holds"] for c in found["cells"]) and {"12.2": MOVING["12.2"], **moved} == MOVING, "the rounded times can be the same by chance"
    assert found["figures"] == dict(expected=FIGURES, first=FIGURES, second=FIGURES) and found["cells_unlike_the_inventory"] == dict(first=[], second=[])
    drawn, warned = found["pictures"], [c["number"] for c in K.read(checked, "first")["cells"] if c["warned"]]
    assert drawn["all"] == FIGURES and (sys.platform == "win32" or not drawn["other_bytes"] + warned), "both are reported and decide nothing elsewhere"
    one, other = (K.read(checked, n)["kernel"]["settings"] for n in K.RUNS)
    assert one["hash_seed_zero"] and not other["hash_seed_zero"] and one["native_threads"] == 1
    assert set(found["by_stage"]) >= {"Stage 1", "Stage 2", "Stage 3", "Stage 4"}


def said_by(checked):
    nb = nbformat.read(checked / "first" / f"{NAME}_executed.ipynb", as_version=4)
    return {c.number: str(nb.cells[c.index].outputs) for c in K.cells(nb)}


def test_a_normal_run_trains_nothing_searches_for_nothing_and_reads_no_label_for_an_experiment(checked):
    kept = O.opened(checked / "first" / "outputs")
    table = lambda name, t: kept.output(name).scientific["tables"][t]["columns"]
    total = dict(zip(table("spent", "total")["what"], table("spent", "total")["value"]))
    assert total.pop("Models that scored").startswith("20, four for each of 5 folds")
    assert total.pop("Reproduction gate") in ("missing or incomplete", "stale", "passed within registered tolerances"), "as this made-up store has it"
    assert set(total.values()) == {"0"} and len(total) == 4 and set(table("spent", "steps")["fits"]) == {0} and len(table("spent", "steps")["step"]) == 8
    assert not list((checked / "first" / "experiments").glob("attempts/*")) and not list((checked / "first" / "experiments").glob("history/*.json"))
    said = said_by(checked)
    assert "this would make 185 EBM fits. Nothing was run" in said["11.3"] and "Nothing was run" in said["11.4"]
    assert "stage3.max_bin" in said["3.6"] and "stage1.duration = true: GLASS Stage 1 has no such setting" in said["3.6"]
    assert "replay: stored models scored these rows again" in said["5.6"] and "read from stored results, and no model ran" in said["9.5"]
    assert "inference: a frozen cascade scored new raw rows" in said["10.11"] and "synthetic fixture, made-up rows" in said["8.10"]
    assert "read from the stored models, and nothing was solved again" in said["6.2"], "every number says how it came about"


def test_the_stages_by_hand_give_what_the_stages_give(checked):
    """Cells 5.2, 6.4, 7.1 and 8.3 have formulas of their own. Their results stand beside the outputs of the stages for the same five rows."""
    kept = O.opened(checked / "first" / "outputs")
    frames = {n: kept.output(n).scientific["columns"] for n in ("stage1.by_hand", "stage2.by_hand", "stage3.by_hand", "stage4.by_hand")}
    five = kept.output("raw_rows").scientific["columns"]["index"]
    assert all(f["index"] == five for f in frames.values()) and list(kept.output("opened").arrays["fold0.rows"][:5]) == five
    stage = lambda n: {k.split(".", 1)[1]: v[:5] for k, v in kept.output(n).arrays.items() if k.startswith("fold0.")}
    one, two, three, four = (stage(n) for n in ("stage1", "stage2", "stage3", "stage4"))
    np.testing.assert_allclose(frames["stage1.by_hand"]["linear"], one["linear"], atol=1e-12)
    np.testing.assert_allclose(frames["stage1.by_hand"]["probability"], one["stage1_proba"], atol=1e-12)
    assert [bool(v) for v in frames["stage1.by_hand"]["call"]] == [bool(v) for v in one["stage1_flag"]]
    assert [("none" if r < 0 else str(r + 1)) for r in two["rule"]] == list(frames["stage2.by_hand"]["rule"])
    assert list(frames["stage2.by_hand"]["route"]) == [str(v) for v in two["stage2_decision"]]
    np.testing.assert_allclose(frames["stage3.by_hand"]["raw_score"], three["stage3_raw"], atol=1e-12)
    np.testing.assert_allclose(frames["stage3.by_hand"]["probability"], three["stage3_calibrated"], atol=1e-12)
    np.testing.assert_allclose(frames["stage4.by_hand"]["margin"], four["R.score"], atol=1e-15)
    assert [bool(v) for v in frames["stage4.by_hand"]["call"]] == [bool(v) for v in four["R.decision"]]


def test_the_solver_is_named_wherever_the_notebook_shows_the_router(checked):
    """On every page with rules, routes or votes. The small routers are proved, so the words differ from those of the accepted run. The place is the same."""
    said = said_by(checked)
    for number in ("1.3", "4.1", "6.1", "6.2", "6.5", "6.7", "6.8", "6.9", "6.10", "6.11", "8.1", "8.2", "8.6", "8.7", "8.8", "8.10", "9.2", "10.4", "10.6",
                   "10.7", "10.8", "10.10", "10.11"):
        assert re.search("proved", said[number], flags=re.I), number


# --------------------------------------------------------------------------- what the comparison finds
def _array(name, change):
    def altered(outputs):
        with np.load(outputs / f"{name}.npz") as z:
            arrays = {n: z[n] for n in z.files}
        change(arrays)
        np.savez_compressed(outputs / f"{name}.npz", **arrays)
        return name
    return altered


def _cell(name, table, column, value):
    def altered(outputs):
        path = outputs / f"{name}.json"
        body = json.loads(path.read_text(encoding="utf-8"))
        held = body["scientific"]["tables"][table]["columns"][column]
        held[0] = value(held[0])
        path.write_text(json.dumps(body), encoding="utf-8")
        return name
    return altered


def _up(key, at):
    def change(arrays):
        arrays[key] = arrays[key].copy()
        arrays[key][at] = np.nextafter(arrays[key][at], np.inf)
    return change


@pytest.mark.parametrize("change", [
    _array("stage1", _up("fold1.lr_terms", (3, 1))), _array("stage3", _up("fold4.ebm_terms", (9, 2))), _array("stage4", _up("fold2.formula_terms", (7, 2))),
    _array("stage4.inputs", _up("fold0.weight", (0, 0))), _array("stage2", lambda a: a.update({"fold3.rule": np.where(np.arange(len(a["fold3.rule"])) == 5, a[
        "fold3.rule"] + 1, a["fold3.rule"])})), _cell("stage2.rule_sets", "folds", "identity", lambda v: v[::-1]),
    _cell("stage2.rulebook", "rules", "says", lambda v: v.replace(" = ", " is ")), _cell("stage2.searches", "searches", "phase1", lambda v: "stopped"),
    _cell("stage3.shapes", "curves", "adds", lambda v: float(np.nextafter(v, 9))), _cell("customer.stage1", "inputs", "adds", lambda v: v + 1e-15)],
                         ids=["a term of the regression", "a term of the EBM", "a term of the formula", "a weight", "a rule that fired",
                              "the digest of the rules", "the words of a rule", "the state of a search", "a point of a curve", "a term of the customer"])
def test_a_changed_value_in_the_second_run_is_found(checked, tmp_path, change):
    """One bit, one rule or one word is enough, however the record around it looks. No tolerance stands between two runs on one computer."""
    found = tampered(checked, tmp_path / "run", change)
    assert not found["agree"] and [v["differing"] for v in found["values"]["outputs"].values() if v["differing"]] == [1]


@pytest.mark.parametrize("number, change", [
    ("8.8", replaced("text/html", "overrules", "confirms")), ("6.2", without_figure), ("7.7", twice_a_figure), ("8.7", lambda cell: cell.outputs.reverse()),
    ("6.2", replaced("text/plain", "proved optimal", "proved")), ("12.2", replaced("text/plain", "Models fitted by this run", "Models fitted")),
    ("11.2", replaced("text/plain", "185 EBM fits", "186 EBM fits")), ("11.8", replaced("text/plain", "10 steps: Stage 2 10", "9 steps: Stage 2 9")),
    ("11.10", replaced("text/plain", "none", "1")), ("3.6", lambda cell: cell.outputs.clear())],
                         ids=["a word", "no figure", "one figure more", "another order", "the word about a proof", "a line beside a time",
                              "fits beside a path", "steps beside a path", "a count beside a path", "nothing shown"])
def test_a_changed_page_in_the_second_run_is_found(checked, tmp_path, number, change):
    """Also on the four pages that show a time or a path. The values behind them are the same, so only the page tells it."""
    found = tampered(checked, tmp_path / "run", change, number)
    assert not found["agree"] and found["cells_that_differ"] == [number] and found["values"]["agree"] and found["cells_unlike_the_inventory"]["first"] == []


def test_an_output_that_is_missing_or_at_another_place_is_no_agreement(checked, tmp_path):
    """Both runs lack the same output, or have it under another name. They agree with each other, and not with the inventory."""
    import shutil
    for how in ("missing", "misplaced"):
        folder = tmp_path / how
        shutil.copytree(checked, folder)
        for name in K.RUNS:
            index_path = folder / name / "outputs" / O.INDEX
            index = json.loads(index_path.read_text())
            taken = index["outputs"].pop("stage2.rule_sets")
            if how == "misplaced":
                index["outputs"]["stage2.sets"] = taken
            index["sha256"] = O._overall(index["outputs"])
            index_path.write_text(json.dumps(index))
            record = json.loads((folder / name / K.RECORD).read_text())
            record["outputs"] = K._sha(index_path.read_bytes())
            record["content_sha256"] = K._digest(record)
            (folder / name / K.RECORD).write_text(json.dumps(record))
        try:
            found = K.compare(folder)
        except Exception as refused:                                 # an index that names what is not there is no record of a run
            assert "stage2" in str(refused) or "outputs" in str(refused)
        else:
            assert not found["agree"]


def test_what_leaves_the_computer_has_no_customer_in_it(checked, world, tmp_path):
    names = K.outside(checked, tmp_path / "outside", K.compare(checked))
    assert {n for n in names if n.endswith(".png")} == {"architecture.png", "stage2_routes.png", "stage2_searches.png", "stage3_importance.png",
                                                       "stage4_changes.png", "policy_actions.png"}
    tables = json.loads((tmp_path / "outside" / "tables.json").read_text())
    everything = "".join((tmp_path / "outside" / n).read_text() for n in names if n.endswith(".json"))
    kept = O.opened(checked / "first" / "outputs")
    chosen = kept.output("customer.examples").scientific["tables"]["examples"]["columns"]["row"]
    numbers = set(re.findall(r"(?<![\w.])\d+(?![\w.])", json.dumps(tables)))
    assert not {str(int(r)) for r in chosen if r != "NaN"} & numbers
    assert not any(json.dumps(str(place))[1:-1] in everything for place in (checked, world.root)), "no place on this computer"
    sizes = {len(v) for v in kept.output("opened").arrays.values()}
    assert not {t["rows"] for v in tables.values() for t in v.values()} & sizes, "no table with a line for each customer"
    assert set(tables) == {o["name"] for o in O.inventory(NAME)["outputs"] if o.get("outside")}


# =========================================================================== the training cells, and an experiment in the notebook
def moved_to(config, only, tmp_path, monkeypatch, folder=None):
    """The three lines of cell 1.2, changed as the end of Section 11 says and with the code that stands there. The home folder is one of the test."""
    said, home = next(text_of(c) for c in json.loads(SOURCE.read_text(encoding="utf-8"))["cells"] if c["id"] == "glass-11-11"), tmp_path / "home"
    save, load = (re.search(rf"`({call}\([^`]+\))`", said)[1] for call in (r"TRIAL\.export", r"WorkbenchConfig\.load"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    if not home.exists():
        home.mkdir()
        exec(save, dict(TRIAL=config, Path=Path))
    return [('WorkbenchConfig.reference("glass")         ', load), ("ONLY = None ", f"ONLY = {only} "),
            *([("FOLDER = None ", f"FOLDER = {str(folder)!r} ")] if folder else [])]


#: Fewer rounds than the trial of the notebook has, so that its 185 fits are made in a short time.
QUICK = [('stage3={"max_bins": 64}', 'stage3={"max_bins": 64, "max_rounds": 30}')]


def test_the_training_cells_and_the_way_from_the_trial_to_the_whole_notebook(nb, world, tmp_path, monkeypatch, capsys):
    """The trial of Section 11 is trained by its cells, with the code of the review and genuine EBMs. No rule is searched for. Then it is set in cell 1.2 as
    the end of Section 11 says. With all five folds, in another folder or before it is complete it is refused. On its one fold it goes through every cell."""
    from cascade_workbench.replay import ReplayError
    space = played(nb, ("1.1", "1.2", "3.5", "11.1", "11.2"), tmp_path, monkeypatch, cell_3_5=QUICK)
    trial, lab, config = space["trial"], space["lab"], space["TRIAL"]
    moved = lambda only, place: played(nb, ("1.1", "1.2"), place, monkeypatch, cell_1_2=moved_to(config, only, tmp_path, monkeypatch))
    assert trial.request["fold"] == 0 and config.identity != space["run"].config.identity
    train = lambda number, a, b: exec(compile(source_of(nb, number).replace(a, b), number, "exec"), space)
    for wrong in ("", "0123456789ab"):
        train("11.3", 'CODE = ""', f'CODE = "{wrong}"')
        assert "Nothing was run" in capsys.readouterr().out and lab.folder.attempts() == []
    code = trial.review(stage=3).data["confirmation"]
    with pytest.raises(Unconfirmed):
        trial.run(confirm=code)                                      # it stands for Stage 3 alone
    train("11.3", 'CODE = ""', f'CODE = "{code}"')
    counts = lambda: lab.counts().data["counts"]["glass"]
    assert counts()["fits"] == {"ebm_fits": 185} and counts()["attempts"] == 1, "bounded training on made-up rows, and no router and no ranking forest"
    capsys.readouterr()
    train("11.3", 'CODE = ""', f'CODE = "{code}"')                   # once more with the same code: nothing is left to do
    assert "nothing is left to run" in capsys.readouterr().out and counts()["attempts"] == 1
    with pytest.raises(ReplayError, match=r"has no complete set of models: \d+ steps did not run, for example outer_0"):
        moved(0, tmp_path)                                           # the scores and Stage 4 are missing
    train("11.4", 'CODE_FOR_THE_REST = ""', f'CODE_FOR_THE_REST = "{trial.review().data["confirmation"]}"')
    assert set(counts()["fits"]) == {"ebm_fits", "stage4_fits"} and counts()["K"] == counts()["outer_scorings"] == 0
    for number in ("11.5", "11.6", "11.7"):
        exec(compile(source_of(nb, number), number, "exec"), space)
    assert {s["state"] for n in (3, 4) for s in trial.stage(n).data["steps"]} == {"done"} and "positive to negative" in trial.compare("reference").text

    with pytest.raises(ReplayError, match="Fold 0 can be taken alone, because nothing of it is missing: ONLY = 0 in cell 1.2"):
        moved(None, tmp_path)
    with pytest.raises(ReplayError, match="has no complete set of models"):
        moved(0, tmp_path / "elsewhere")
    fits, attempts = counts()["fits"], counts()["attempts"]
    trial.evaluate(say=lambda line: None)
    curves.enter(trial)
    space = played(nb, None, tmp_path / "other", monkeypatch, cell_1_2=moved_to(config, 0, tmp_path, monkeypatch, tmp_path / "experiments"))
    run, table = space["run"], trial.table(0)
    assert space["lab"].folder.path == lab.folder.path and not (tmp_path / "other").exists(), "FOLDER counts, and not the folder of the surroundings"
    assert (run.config.identity, run.folds, run.accepted, space["FOLD"]) == (config.identity, (0, ), False, 0) and space["keep"].missing() == {}
    assert (run.evidence().frame.native_call.to_numpy() == table.native_call.to_numpy()).all()
    receipts = run.receipts(0)
    assert receipts["outer_0.ebm_producer"] != receipts["outer_0.glass_router"] and "outer_0.lr" in receipts
    assert counts()["fits"] == fits and counts()["attempts"] == attempts + 1, "nothing was fitted for it. The one more attempt is the evaluation"


def test_an_experiment_of_ones_own_goes_through_the_whole_notebook(nb, world, tmp_path, monkeypatch):
    """The notebook with another configuration in cell 1.2, after it was run, evaluated and entered for curves, with a selective policy of its own. Its EBMs
    have no pair of features, as those of all accepted folds. Those of the small accepted run have two."""
    space = played(nb, ("1.1", "1.2"), tmp_path, monkeypatch)
    lab = space["lab"]
    config = W.profile("glass", "conservative").override(
        stage3=dict(interactions="zero", max_rounds=60, max_bins=32), stage4=dict(alpha=.1), name="no pairs, and weights by votes")
    mine = lab.experiment(config, fold=0)
    assert go(mine).data["state"] == "completed"
    mine.evaluate(say=lambda line: None)
    curves.enter(mine)
    space = played(nb, None, tmp_path, monkeypatch, cell_1_2=moved_to(config, 0, tmp_path, monkeypatch))
    run = space["run"]
    assert not run.accepted and run.folds == (0, ) and space["SELECTIVE"].identity == config.identity
    found, table = run.evidence(), mine.table(0)
    assert (found.frame.action.to_numpy() == table.action.to_numpy()).all() and set(table.action) == {-1, 0, 1}
    stored = mine.result().data["evaluation"]["folds"]["0"]["policy"]
    from cascade_workbench import presentation as show
    tally = show.tally(found).frame("measures").set_index("measure")
    assert tally.final["precision"] == pytest.approx(stored["precision"]) and tally.final["coverage"] == pytest.approx(stored["coverage"])
    assert space["keep"].missing() == {}


#: The cells that need the outcomes of outer rows, and those that show less without them, as the end of Section 11 names them.
OUTCOMES, LESS = {"5.6", "5.7", "7.8", "7.9", "8.9", "9.3", "10.9"}, {"6.8", "6.9", "6.11", "8.6", "8.8", "8.10", "9.2"}


def test_a_trial_without_an_evaluation_shows_everything_but_outcomes(nb, world, tmp_path, monkeypatch):
    from cascade_workbench.presentation import PresentationError
    said = next(text_of(c) for c in nb["cells"] if c["id"] == "glass-11-11")
    named = [set(re.findall(r"\b\d+\.\d+\b", s)) - {"1.2"} for s in re.findall(r"\(([^()]*\d+\.\d+[^()]*)\)", said)]
    assert named == [OUTCOMES, LESS]
    space = played(nb, ("1.1", "1.2"), tmp_path, monkeypatch)
    config = W.reference("glass").override(stage4=dict(alpha=.1), name="weights by votes")
    go(space["lab"].experiment(config, fold=2))
    space, refused = {}, {}
    for c in K.cells(nb):
        try:
            line = moved_to(config, 2, tmp_path, monkeypatch) if c.number == "1.2" else ()
            space.update(played(nb, (c.number, ), tmp_path, monkeypatch, space=space, cell_1_2=line))
        except PresentationError as why:
            refused[c.number] = str(why)
    assert set(refused) == OUTCOMES and all("was not evaluated" in v and "evaluate() comes first" in v for v in refused.values())
    lacking = {n for c in K.cells(nb) if c.number in OUTCOMES | LESS for n in c.keeps}
    assert space["run"].folds == (2, ) and space["FOLD"] == 2 and set(space["keep"].missing()) == lacking


def test_what_was_changed_and_not_run_does_not_mix_with_the_run(nb, world, tmp_path, monkeypatch):
    """The names of cell 1.2 get other values without a new run. Later cells ask the run, so they show what it has, and rows of another fold are refused."""
    from cascade_workbench.replay import OutOfOrder
    space = played(nb, ("1.1", "1.2", "4.1", "4.3", "4.4", "5.3", "6.5", "7.2", "8.1", "8.4"), tmp_path, monkeypatch)
    play = lambda number: exec(compile(source_of(nb, number), number, "exec"), space)
    before = space["run"].evidence().frame
    space.update(ACTIVE=W.reference("glass").override(stage3=dict(max_bins=32)), ONLY=3, FOLDER=str(tmp_path / "other"))
    for number in ("3.1", "3.5", "6.1", "9.1", "9.2"):
        play(number)
    assert space["SELECTIVE"].values("stage3") == W.reference("glass").values("stage3") and space["TRIAL"].values("stage3")["max_bins"] == 64
    assert space["run"].evidence().frame.equals(before) and "GLASS reference" in space["run"].evidence().scope().subject
    space["FOLD"] = 3                                                # another fold for the details, and the five rows are still those of fold 0
    for number in ("4.7", "5.2", "5.4", "6.4", "6.6", "7.1", "7.3", "8.3"):
        with pytest.raises(OutOfOrder, match="5 of 5 rows are no scored rows of fold 3. They were chosen in another fold or another run"):
            play(number)
    play("4.3")
    for number in ("4.7", "5.2", "5.4", "6.4", "8.3"):
        play(number)
    space["SELECTIVE"] = W.reference("glass").override(stage2=dict(max_pass2_rules=4))
    with pytest.raises(OutOfOrder, match="differs from this run in Stage 2"):
        play("9.2")
    keep, own = space["keep"], S.stage2                              # a stage that fails takes what was kept with it from the inventory
    assert "stage2" not in keep.missing()
    monkeypatch.setattr(S, "stage2", lambda *a: (_ for _ in ()).throw(MemoryError()))
    with pytest.raises(MemoryError):
        play("6.5")
    lost = keep.missing()
    assert lost["stage2"] == ["it was made before stage2 failed or changed"]
    assert lost["stage4"] == ["it was made before stage2, inputs and stage4 failed or changed"], "and what hangs on it"
    assert not {"features", "stage1"} & set(lost) and space["run"].part("stage3"), "what does not hang on it stays"
    with pytest.raises(OutOfOrder):
        play("6.9")
    monkeypatch.setattr(S, "stage2", own)
    play("6.5")
    assert not {"stage2", "stage4"} & set(keep.missing()), "the same values again, so what follows them is valid again"
    play("1.2")                                                      # cell 1.2 again: a new run that knows nothing yet
    with pytest.raises(OutOfOrder, match=r"Run open\(\) \(Section 4\)"):
        play("5.3")


def test_one_fold_of_the_reference_goes_through_the_whole_notebook(nb, world, tmp_path, monkeypatch, capsys):
    """Only ``ONLY`` is another one in cell 1.2. Every cell then shows this fold alone, with its outcomes, and no output is missing."""
    space = played(nb, None, tmp_path, monkeypatch, cell_1_2=[("ONLY = None ", "ONLY = 2 ")])
    run = space["run"]
    assert (run.folds, run.accepted, space["FOLD"], space["trial"].request["fold"]) == ((2, ), True, 2, 2) and space["keep"].missing() == {}
    assert run.evidence().labelled and set(run.evidence().frame.fold) == {2} and "Policies" not in run.checked and "Fold 2" in run.checked
    assert run.x.lab.counts().data["counts"]["glass"]["attempts"] == 0


def test_an_active_policy_is_used_and_not_replaced(nb, world, tmp_path, monkeypatch):
    """Another decision policy on the accepted models needs no fit. The notebook shows it, and not the one that PR 47 has kept."""
    config = W.profile("glass", "balanced")
    space = played(nb, ("1.1", "1.2", "4.1", "4.4", "5.3", "6.5", "7.2", "8.1", "8.4", "9.1", "9.2"), tmp_path, monkeypatch, cell_1_2=[
        ('WorkbenchConfig.reference("glass")         ', 'WorkbenchConfig.profile("glass", "balanced")'), ("ONLY = None ", "ONLY = 1 ")])
    run = space["run"]
    assert run.accepted and space["SELECTIVE"].identity == config.identity and not run.evidence().labelled
    assert "is an experiment" in run.evidence().why and "is not complete" in run.evidence().why


def test_the_review_of_a_rule_change_explains_the_recovery_before_it_gives_a_code_and_starts_nothing(nb, world, tmp_path, monkeypatch):
    """Cell 11.8 is about the accepted run of PR 47. A plan is made from its seal, so this is shown for the real one in ``test_rulebook``. Here the cell
    itself: it reviews, it runs nothing, and the text before it names what a developer has to know."""
    space = played(nb, ("1.1", "1.2", "11.8"), tmp_path, monkeypatch)
    assert space["lab"].folder.attempts() == [] and space["RULES"].values("stage2")["max_pass2_rules"] == 12
    cell = next(c for c in K.cells(nb) if c.number == "11.8")
    said = " ".join(text_of(nb["cells"][cell.index - 1]).split())
    for words in ("It takes long", "It can stop", "It can differ", "The solver reads a clock", "Fold 0 has none of them", "Nothing is started"):
        assert words in said, words


# =========================================================================== the chapter of the guide
def chapter():
    text = X.GUIDE.read_text(encoding="utf-8")
    return text[text.index("## 17. Work in the GLASS notebook"):text.index("## 18. ")]


def test_the_examples_of_the_guide_that_run_the_stages_work(world):
    """On the small accepted run, one after another as a reader would type them."""
    found = X.stage_outputs(X.GUIDE.read_text(encoding="utf-8"), "glass")
    assert len(found) >= 3 and sum(e.code in chapter() for e, _ in found) == len(found)
    for example, output in found:
        assert example.shown and example.agrees(output), (f"line {example.line}: {output}. Run python -m cascade_workbench.tests.examples --write "
                                                          "--stages glass")


def test_the_guide_names_cells_that_exist(nb):
    named = set(re.findall(r"\b(\d{1,2}\.\d{1,2})\b(?!%)", re.sub(r"^```.*?^```", "", chapter(), flags=re.S | re.M))) - {"17."}
    assert named <= {c.number for c in K.cells(nb)} and {"1.2", "8.12", "10.1", "11.8"} <= named, named - {c.number for c in K.cells(nb)}


def test_the_guide_covers_what_a_developer_of_glass_has_to_know():
    said = " ".join(chapter().split()).lower()
    for words in ("fits nothing", "not proved", "recovery", "term", "rule", "margin", "confirm", "stopping and going on", "compare", "used again",
                  "fold 0 has none"):
        assert words in said, words
