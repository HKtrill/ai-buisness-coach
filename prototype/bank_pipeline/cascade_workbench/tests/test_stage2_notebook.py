"""The workshop of the GLASS router (``notebooks/glass_stage2.ipynb``): how it is written, two clean kernels in which nothing is fitted or solved, its cells
that start something only after a confirmation, and its chapter in the guide.

It is executed on the small accepted GLASS run and the small arbiter of ``workshop``. That shows that the notebook works and says nothing about the accepted
router or about R-1: their numbers come from the research machine. The tools are those of ``test_opaque_notebook``."""
from __future__ import annotations

import ast
import json
import re

import nbformat
import pytest

from cascade_workbench import kernels as K
from cascade_workbench import manifest as M
from cascade_workbench import outputs as O
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.stage2 import archive as Z

from . import accepted, workshop
from . import examples as X
from .test_opaque_notebook import source_of, text_of

NAME = "glass_stage2"
SOURCE = O.HERE / f"{NAME}.ipynb"
SECTIONS = ("Identity and mode", "Architecture and rows", "Configuration", "Rows and bins", "Pass 1", "Pass 2", "Candidates and refusals", "What was possible",
            "The solver", "Both passes together", "Your experiments", "R-1 once more, cost and limits")
#: The cells that start something, with the name of their switch.
GATED = {"11.4": ("LOOK", False), "11.5": ("CODE", ""), "11.7": ("CODE_FOR_ALL", "")}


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
    assert re.findall(r"^\| \[(\d\d)\]\(#s(\d\d)\)", first, flags=re.M) == [(f"{n:02d}", ) * 2 for n in range(1, 13)]
    assert "It fits no model, starts no solver and tries no other setting" in first


def test_every_cell_is_numbered_and_explained_before_it_runs(nb):
    cells, before = K.cells(nb), {}
    for c in cells:
        section, k = map(int, c.number.split("."))
        assert k == before.get(section, 0) + 1 and section >= max(before, default=1), c.number
        before[section] = k
        said = text_of(nb["cells"][c.index - 1])
        assert nb["cells"][c.index - 1]["cell_type"] == "markdown" and f"**{c.number}** " in said and len(said) < 1800, c.number
        assert max(map(len, text_of(nb["cells"][c.index]).split("\n"))) <= 118, c.number
    assert set(before) == set(range(1, 13)) and len({c["id"] for c in nb["cells"]}) == len(nb["cells"])


def test_the_file_is_clean(nb):
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")               # a Windows checkout may have other line endings
    assert b"\r" not in raw and raw.endswith(b"}\n") and len(raw) < 100_000
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in nb["cells"] if c["cell_type"] == "code")
    assert all(c["metadata"] == {} for c in nb["cells"])
    assert nb["metadata"] == dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"), language_info=dict(name="python"))
    nbformat.validate(nbformat.reads(raw.decode("utf-8"), as_version=4))


def test_nothing_starts_by_itself_and_no_code_is_written_into_it(nb):
    """A solver or a list of candidates for another setting needs a switch or a code, and both are off. A fit cannot be started here at all."""
    raw = SOURCE.read_text(encoding="utf-8")
    assert not re.search(r"\b[0-9a-f]{12}\b", raw) and not re.search(r"\b20\d{6}-\d{6}\b", raw)
    for number, (name, off) in GATED.items():
        given = {t.id: ast.literal_eval(n.value) for n in ast.parse(source_of(nb, number)).body if isinstance(n, ast.Assign) for t in n.targets}
        assert given == {name: off}, number
    calls = {c.number: [ast.unparse(n.func) for n in ast.walk(ast.parse(text_of(nb["cells"][c.index]))) if isinstance(n, ast.Call)] for c in K.cells(nb)}
    last = lambda names: {n: [c for c in called if c.split(".")[-1] in names] for n, called in calls.items() if any(c.split(".")[-1] in names for c in called)}
    assert last(("run", "look", "table")) == {"11.4": ["first.look", "second.look"], "11.5": ["second.run"], "11.7": ["interplay.table"]}
    assert not last(("fit", "evaluate", "solve", "system", "Popen", "to_csv", "to_pickle", "dump", "save", "enter"))
    for number, name in (("11.5", "CODE"), ("11.7", "CODE_FOR_ALL")):
        assert f"confirm={name}" in source_of(nb, number) and "except trials.Unconfirmed" in source_of(nb, number)
    assert source_of(nb, "12.3").count(".review(") == 1 and ".run(" not in source_of(nb, "12.3")


def test_the_inventory_names_exactly_what_the_cells_keep(nb):
    body, cells = O.inventory(NAME), K.cells(nb)
    kept = [(n, int(c.number.split(".")[0])) for c in cells for n in c.keeps]
    assert [(o["name"], o["section"]) for o in body["outputs"]] == kept and len({n for n, _ in kept}) == len(kept)
    assert [c.number for c in cells if not c.keeps] == ["1.1", "1.2", "5.1", *GATED, "12.6"]
    by = {o["name"]: o["display"] for o in body["outputs"]}
    assert list(body["cells"]) == [c.number for c in cells] and all(by.values()) and all(o["what"] for o in body["outputs"])
    for c in cells:
        assert not c.keeps or [v for v in body["cells"][c.number] if v != "print"] == [v for n in c.keeps for v in by[n]], c.number


def test_only_tables_of_sums_may_leave_the_computer():
    """No rule, no set of rules, no score and no row. The rules of the router are a part of the model, and the scores beside an edge are those of customers."""
    out = {o["name"]: o for o in O.inventory(NAME)["outputs"] if o.get("outside")}
    single = {"rule", "set", "conditions", "row", "customer", "next_below", "next_above", "probability"}
    for name, o in out.items():
        for t in o["outside"]:
            assert not set(o["tables"][t]) & single, f"{name}.{t}"
    of_rules = {f"{p}.{n}" for p in ("pass1", "pass2") for n in ("rules", "candidates", "front")}
    assert not {*of_rules, "follow", "arbiter.edges", "bins"} & set(out)
    assert {"populations", "agreement", "limits", "binding", "arbiter.replay", "spent"} <= set(out)


def test_only_the_cells_of_a_choice_read_what_chooses(nb):
    used = {c.number: {v.id for v in ast.walk(ast.parse(text_of(nb["cells"][c.index]))) if isinstance(v, ast.Name)} for c in K.cells(nb)}
    assert {n for n, names in used.items() if names & {"FOLDER", "EXTRACTION"}} == {"1.2", "1.5"}
    known = {ast.unparse(t): ast.unparse(n.value) for n in ast.parse(source_of(nb, "1.2")).body if isinstance(n, ast.Assign) for t in n.targets}
    assert known["FOLDER"] == known["EXTRACTION"] == "None" and known["FOLD"] == "0" and known["ACTIVE"] == "WorkbenchConfig.reference('glass')"


def test_the_numbers_in_the_text_are_on_record(whole):
    from selective_cascade.corrections import stage2_dev as D
    from cascade_workbench.stage2 import trials as T
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_rule_selector import ILPRuleSelector
    assert ILPRuleSelector.TIME_LIMIT_PER_SOLVE == T.LIMIT == 300 and "Each phase may take 300 seconds" in whole
    kept = Z.Archive.tracked()
    rows, rate = [f["pass2_rows"] for f in kept.frontier["folds"]], [f["pass2_subscribers"] / f["pass2_rows"] for f in kept.frontier["folds"]]
    assert (round(min(rows), -2), round(max(rows), -2)) == (6600, 9200) and .06 < min(rate) and max(rate) < .08
    assert "It is about 6,600 to 9,200 rows of Pass 2 in each fold" in whole and "with about 7 subscribers in 100" in whole
    open_ = [kept.run("R-1").fits[k]["record"]["prepare"]["remainder"]["rows"] for k in range(5)]
    assert (round(min(open_), -2), round(max(open_), -2)) == (6800, 10100)
    assert "6,800 to 10,100" in X.GUIDE.read_text(encoding="utf-8")
    g1 = kept.gates("G-1")
    assert (g1[g1.step == "pass2"].eligible == 0).all() and "In G-1 no candidate of Pass 2 got past them" in whole
    assert W.reference("glass").values("stage2")["max_complexity"] == 3 and "every rule with one to three conditions over its bins" in whole
    assert D.config_for("r1")[1] == "r1" and "the best 100 rules of a length" in whole


def test_its_links_lead_somewhere_and_others_lead_to_it(nb):
    for link in re.findall(r"\]\(((?!#)[^)]+)\)", "\n".join(text_of(c) for c in nb["cells"] if c["cell_type"] == "markdown")):
        assert (SOURCE.parent / link).resolve().is_file(), link
    glass = json.loads((SOURCE.parent / "glass_cascade.ipynb").read_text(encoding="utf-8"))
    assert "(glass_stage2.ipynb)" in "\n".join(text_of(c) for c in glass["cells"])
    for page in ("documentation/developer_guide.md", "documentation/notebook_map.md", "cascade_workbench/README.md"):
        assert "glass_stage2.ipynb" in (M.BANK / page).read_text(encoding="utf-8"), page


# =========================================================================== two clean kernels
@pytest.fixture(scope="module")
def world(accepted_glass_run):
    folder = workshop.made(accepted_glass_run.root)
    with pytest.MonkeyPatch.context() as mp:
        w = accepted.install(accepted_glass_run, mp)
        workshop.install(mp, folder)
        yield w
        accepted_glass_run.leave()


def before(world):
    return ["import sys", f"sys.path.insert(0, {str(M.BANK)!r})", "from cascade_workbench.tests import workshop", f"workshop.enter({str(world.root)!r})"]


@pytest.fixture(scope="module")
def checked(world, tmp_path_factory):
    """The folder of a complete check: both runs and their comparison."""
    folder = tmp_path_factory.mktemp("check") / "runs"
    for name in K.RUNS:
        r = K.run(NAME, folder, name, before=before(world), say=lambda line: None)
        assert r["state"] == "finished", r["problem"]
    return folder


def test_two_clean_kernels_agree_on_every_value(checked):
    found = K.compare(checked)
    assert found["agree"] and found["values"]["differing"] == 0 and len(found["values"]["outputs"]) == len(O.inventory(NAME)["outputs"])
    assert not found["values"]["incomplete"] and found["synthetic"] and found["cells_unlike_the_inventory"] == dict(first=[], second=[])
    assert {c["number"] for c in found["cells"] if not c["same_text"]} <= {"12.3", "12.4"}       # a folder, and seconds
    drawn = sum(O.FIGURE in o["display"] for o in O.inventory(NAME)["outputs"])
    assert found["figures"] == dict(expected=drawn, first=drawn, second=drawn) and drawn >= 12


def said_by(checked):
    nb = nbformat.read(checked / "first" / f"{NAME}_executed.ipynb", as_version=4)
    return {c.number: " ".join(str(nb.cells[c.index].outputs).replace("\\n", " ").split()) for c in K.cells(nb)}


def test_a_normal_run_fits_nothing_solves_nothing_and_tries_no_other_setting(checked):
    kept = O.opened(checked / "first" / "outputs")
    f = kept.output("spent").scientific["tables"]["work"]["columns"]
    work = dict(zip(f["what"], f["count"]))
    assert work["Searches of the solver"] == work["Searches read from the folder"] == work["Models fitted, by the attempts in the folder"] == 0
    assert work["Lists of candidates made"] == 10 + 5 + 1            # both passes in five folds, R-1 on the rows of GLASS-A0, and once on its own
    folder = checked / "first" / "experiments"
    assert not list(folder.glob("attempts/*")) and not list(folder.glob("stage2/*"))
    said = said_by(checked)
    assert "Nothing was run" in said["11.5"] and "Nothing was run" in said["11.7"] and said["11.4"] == "[]"
    assert "Refused:" in said["4.5"] and "belongs to the corrected cascade" in said["4.5"]


def test_r1_is_repeated_and_nothing_contradicts_its_record(checked):
    f = O.opened(checked / "first" / "outputs").output("arbiter.replay").scientific["tables"]
    assert not any(f["summary"]["columns"]["contradict"]) and not f["differences"]["rows"] and f["lines"]["rows"] > 150
    assert {"rows", "rules", "sets", "routes", "points", "lock", "outer, row by row", "searches", "gates", "PR 48's replay",
            "frontier"} <= set(f["summary"]["columns"]["part"])


def test_every_table_says_its_rows_and_its_way(checked):
    """System, fold and population, how the numbers came about, and what they may be used for."""
    kept = O.opened(checked / "first" / "outputs")
    words = {"ways", "definitions", "limitations", "spent", "systems", "settings", "records", "status"}
    for o in O.inventory(NAME)["outputs"]:
        if o["kind"] == "exhibit" and o["name"] not in words:
            says = kept.faces(o["name"])[0]["says"]
            assert "corrected cascade" in says or "PR 48 arbiter" in says or "GLASS reference" in says, o["name"]
            assert "Numbers: " in says and ("fold" in says or "outer rows" in says), o["name"]


def test_without_the_extraction_the_rest_still_runs_and_the_notebook_says_what_is_missing(world, tmp_path, monkeypatch):
    lines = [*before(world), "import os", f"os.environ[{Z.PLACE!r}] = {str(tmp_path)!r}"]
    r = K.run(NAME, tmp_path / "runs", "first", before=lines, say=lambda line: None)
    assert r["state"] != "finished"
    lost = O.check(O.opened(tmp_path / "runs" / "first" / "outputs"))
    assert {n for n, why in lost.items() if why == ["it was not made"]} == {"arbiter.rows", "arbiter.replay"}
    page = next((tmp_path / "runs" / "first").glob("*.ipynb")).read_text(encoding="utf-8")
    assert "To look for it in PowerShell" in page and "not found. What needs it is left out below" in page


# =========================================================================== the guide
def test_the_guide_covers_the_workshop():
    text = X.GUIDE.read_text(encoding="utf-8")
    assert "[`glass_stage2.ipynb`](../cascade_workbench/notebooks/glass_stage2.ipynb)" in text
    chapter = text[text.index("## 18. Work on the rules of GLASS"):text.index("## 19. Troubleshooting")]
    for said in ("stage2 find", "stage2 replay R-1", "stage2 interaction", "stage2 agreement", "--stage router", "same_rows", "review()", "look()", "confirm=",
                 "outcome"):
        assert said in chapter, said


def test_the_examples_of_the_workshop_give_what_the_page_shows(world):
    found = X.stage_outputs(X.GUIDE.read_text(encoding="utf-8"), "workshop")
    assert len(found) >= 10
    wrong = {e.line: said[:300] for e, said in found if not e.agrees(said)}
    assert not wrong, wrong
