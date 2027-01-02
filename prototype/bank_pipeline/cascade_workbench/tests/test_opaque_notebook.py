"""The OPAQUE notebook (``notebooks/opaque_cascade.ipynb``): how it is written, two clean kernels, its training cells, and an experiment of one's own in it.

It is executed on the small accepted run of ``accepted``, with genuine models on made-up rows. That shows that the notebook works, and says nothing about the
accepted cascade: its numbers come from the research machine."""
from __future__ import annotations

import ast
import json
import re
import shutil
import sys
from pathlib import Path

import nbformat
import numpy as np
import pytest

from cascade_workbench import curves, kernels as K
from cascade_workbench import manifest as M
from cascade_workbench import outputs as O
from cascade_workbench import replay_steps as S
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.experiments import Unconfirmed

from . import accepted
from . import examples as X
from .test_experiments import go

NAME = "opaque_cascade"
SOURCE = O.HERE / f"{NAME}.ipynb"
SECTIONS = ("Identity and status", "Architecture", "Configuration", "Population and features", "Stage 1: multilayer perceptron",
            "Stage 2: two-pass random forest router", "Stage 3: XGBoost", "Stage 4: Meta-XGBoost", "Decisions and selective policies", "One customer",
            "A developer's experiment", "Cost and limitations")
#: The cells that show something which may differ between two clean runs, and the declared names of it. Everything else in them has to be the same.
MOVING = {"11.2": ["destination"], "11.9": ["folder"], "12.2": ["seconds"]}


@pytest.fixture(scope="module")
def nb():
    return json.loads(SOURCE.read_text(encoding="utf-8"))


def text_of(cell):
    return "".join(cell["source"])


def source_of(nb, number):
    return next(text_of(nb["cells"][c.index]) for c in K.cells(nb) if c.number == number)


# =========================================================================== how it is written
def test_it_has_its_twelve_sections_in_order_and_a_way_to_each(nb):
    whole = "\n".join(text_of(c) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert tuple(re.findall(r"^## \d\d — (.+)$", whole, flags=re.M)) == SECTIONS
    assert [int(n) for n in re.findall(r"^## (\d\d) — ", whole, flags=re.M)] == list(range(1, 13))
    assert re.findall(r'<a id="(s\d\d)"></a>\n## (\d\d)', whole) == [(f"s{n:02d}", f"{n:02d}") for n in range(1, 13)]
    first = text_of(nb["cells"][0])
    assert re.findall(r"^\| \[(\d\d)\]\(#s(\d\d)\)", first, flags=re.M) == [(f"{n:02d}",) * 2 for n in range(1, 13)], "a table of contents that leads there"
    assert set(re.findall(r"\]\(#(\w+)\)", whole)) <= {f"s{n:02d}" for n in range(1, 13)}
    assert "fits nothing" in first and "Training starts only in" in first and "Every figure and table says how its numbers came about" in first


def test_every_cell_is_numbered_and_explained_before_it_runs(nb):
    cells, before = K.cells(nb), {}
    for n, c in enumerate(cells):
        section, k = map(int, c.number.split("."))
        assert k == before.get(section, 0) + 1 and section >= max(before, default=1), c.number
        before[section] = k
        said = text_of(nb["cells"][c.index - 1])
        assert nb["cells"][c.index - 1]["cell_type"] == "markdown" and f"**{c.number}** " in said and len(said) < 1800, c.number
        assert max(map(len, text_of(nb["cells"][c.index]).split("\n"))) <= 118, c.number
    assert set(before) == set(range(1, 13)) and len({c["id"] for c in nb["cells"]}) == len(nb["cells"]) and all(
        re.fullmatch(r"opaque-[\w-]+", c["id"]) for c in nb["cells"])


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
        tree = ast.parse(text_of(nb["cells"][c.index]))
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                names.add(n.module)
            elif isinstance(n, ast.Import):
                names |= {a.name for a in n.names}
            elif isinstance(n, ast.Call):
                called.append(ast.unparse(n.func))
    assert names == {"os", "sys", "tempfile", "pathlib", "numpy", "pandas", "IPython.display", "cascade_workbench", "cascade_workbench.configuration",
                     "cascade_workbench.experiments"}
    assert not [c for c in called if c.split(".")[-1] in ("fit", "partial_fit", "evaluate", "enter", "system", "Popen", "to_csv", "to_pickle", "dump", "save")]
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
    assert [(o["name"], o["section"]) for o in asked] == kept and len(set(n for n, _ in kept)) == len(kept)
    assert all(o["what"] and (o["kind"] != "exhibit" or o["tables"]) for o in asked)
    without = [c.number for c in cells if not c.keeps]
    assert without == ["1.1", "1.2", "3.6", "4.7", "5.4", "6.4", "7.3", "11.3", "11.4",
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
    assert len(drawn) == 21 and {"architecture", "stage1.ranking", "stage2.routes", "stage3.calibration", "stage3.contributions", "stage4.changes",
                                 "stage4.contributions", "policy.actions", "customer.way", "customer.stage3", "customer.stage4", "cost"} <= set(drawn)
    assert [o["name"] for o in body["outputs"] if o.get("changed")] == ["raw_rows"]


def test_only_cell_1_2_reads_what_chooses_the_run(nb):
    """A line that was changed there and not run again can then change nothing. Every other cell asks the run, its folder and what was made of them."""
    used = {c.number: {v.id for v in ast.walk(ast.parse(text_of(nb["cells"][c.index]))) if isinstance(v, ast.Name)} for c in K.cells(nb)}
    assert {n for n, names in used.items() if names & {"ACTIVE", "ONLY", "FOLDER"}} == {"1.2"} and {"ACTIVE", "ONLY", "FOLDER"} <= used["1.2"]
    known = {ast.unparse(t): ast.unparse(n.value) for n in ast.parse(source_of(nb, "1.2")).body if isinstance(n, ast.Assign) for t in n.targets}
    assert known["ONLY"] == "None" and known["FOLDER"] == "None" and known["run"] == "replay.Replay(lab.experiment(ACTIVE, fold=ONLY))"
    assert known["ACTIVE"] == "WorkbenchConfig.reference('opaque')" and known["FOLD"] == "0 if ONLY is None else ONLY"


def test_the_inventory_covers_what_the_brief_asks_for():
    """Every stage with its raw outputs, its meta-features, the policy, the verification, both contribution views and the customer."""
    by = {o["name"]: o for o in O.inventory(NAME)["outputs"]}
    arrays = {n: set(o.get("arrays", ())) for n, o in by.items()}
    assert {"rows", "refused", "raw"} == arrays["opened"] and {f"{w}{i}" for w in ("features", "history", "fallback") for i in (1, 2, 3)} == arrays["features"]
    assert {"stage1_proba", "stage1_flag", "network"} == arrays["stage1"] and {"rf_p1", "rf_p2", "stage2_decision", "router_score"} <= arrays["stage2"]
    assert {"stage3_raw", "stage3_calibrated", "stage3_flag"} <= arrays["stage3"] and arrays["stage4.inputs"] == {"meta"} and arrays["policy"] == {"action"}
    assert {"R.score", "R.decision", "R.confidence", "action"} <= arrays["stage4"]
    assert {"verification", "stage3.contributions", "stage4.contributions", "customer.stage3", "customer.stage4", "customer.way", "policy.tally"} <= set(by)


def test_only_tables_of_sums_and_comparisons_may_leave_the_computer():
    for o in O.inventory(NAME)["outputs"]:
        for t in o.get("outside", ()):
            columns = set(o["tables"][t])
            assert not columns & {"row", "customer", "score", "probability", "value_of_row"}, f"{o['name']}.{t}"
        assert not (o.get("outside") or o.get("picture")) or not o["name"].startswith(("customer", "raw", "inference")) and "by_hand" not in o["name"]


def test_the_numbers_in_the_text_are_those_of_the_accepted_cascade(nb):
    whole = "\n".join(text_of(c) for c in nb["cells"] if c["cell_type"] == "markdown")
    known, ref = M.current()["populations"], W.reference("opaque")
    rows, common, router = known["training"]["identity"]["rows"], known["common_development"], ref.values("stage2")
    kept = M.current()["systems"]["pr47_selective_reference.opaque"]["policy"]["requested_retention"]
    for said in (
            f"{rows:,} training rows lose {rows - common['rows']:,}", f"leaves {common['rows']:,} rows with {common['positives']:,} subscribers",
        (f"at least {router['min_precision_not_subscribe']:.0%} non-subscribers and at most {router['max_subscriber_leakage_rate']:.0%} of all subscribers in "
         f"Pass 1, at least {router['min_precision_subscribe']:.0%} subscribers in Pass 2"),
            f"{ref.values('stage3')['n_estimators']:,} boosted trees read 13",
            f"the surest {float(kept['positive']):.0%} of the positive and {float(kept['negative']):.0%} of the negative calls"):
        assert said in whole, said
    assert len(ref.values("stage4")["proposals"]) == 12 and "Twelve sets of parameters" in whole


def test_its_links_lead_somewhere(nb):
    for link in re.findall(r"\]\(((?!#)[^)]+)\)", "\n".join(text_of(c) for c in nb["cells"] if c["cell_type"] == "markdown")):
        assert (SOURCE.parent / link).resolve().is_file(), link


# =========================================================================== two clean kernels
@pytest.fixture(scope="module")
def world(accepted_run):
    with pytest.MonkeyPatch.context() as mp:
        yield accepted.install(accepted_run, mp)
        accepted_run.leave()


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
    found = K.compare(checked)
    assert found["agree"] and found["values"]["differing"] == 0 and len(found["values"]["outputs"]) == len(O.inventory(NAME)["outputs"])
    assert found["values"]["values"] > 400_000 and not found["values"]["incomplete"] and found["synthetic"]
    moved = {c["number"]: c["differs_in"] for c in found["cells"] if not c["same_text"]}
    assert all(c["same"] and c["holds"] for c in found["cells"]) and {"12.2": MOVING["12.2"], **moved} == MOVING, "the rounded times can be the same by chance"
    assert found["figures"] == dict(expected=21, first=21, second=21) and found["cells_unlike_the_inventory"] == dict(first=[], second=[])
    drawn, warned = found["pictures"], [c["number"] for c in K.read(checked, "first")["cells"] if c["warned"]]
    assert drawn["all"] == 21 and (sys.platform == "win32" or not drawn["other_bytes"] + warned), "both are reported and decide nothing on another computer"
    one, other = (K.read(checked, n)["kernel"]["settings"] for n in K.RUNS)
    assert one["hash_seed_zero"] and not other["hash_seed_zero"] and one["native_threads"] == 1


def test_a_normal_run_trains_nothing_and_reads_no_label_for_an_experiment(checked):
    kept = O.opened(checked / "first" / "outputs")
    table = lambda name, t: kept.output(name).scientific["tables"][t]["columns"]
    total = dict(zip(table("spent", "total")["what"], table("spent", "total")["value"]))
    assert total.pop("Models that scored").startswith("20, four for each of 5 folds")
    assert total.pop("Reproduction gate") == "missing or incomplete", "nobody has run the gate on this made-up run, and the notebook says so"
    assert set(total.values()) == {"0"} and len(total) == 4 and set(table("spent", "steps")["fits"]) == {0} and len(table("spent", "steps")["step"]) == 8
    assert not list((checked / "first" / "experiments").glob("attempts/*")) and not list((checked / "first" / "experiments").glob("history/*.json"))
    nb = nbformat.read(checked / "first" / f"{NAME}_executed.ipynb", as_version=4)
    said = {c.number: str(nb.cells[c.index].outputs) for c in K.cells(nb)}
    assert "this would make 125 XGBoost fits. Nothing was run" in said["11.3"] and "Nothing was run" in said["11.4"]
    assert "stage3.max_depht" in said["3.6"] and "stage1.duration = true: OPAQUE Stage 1 has no such setting" in said["3.6"]
    assert said["5.6"].count("replay: stored models scored these rows again") and "read from stored results, and no model ran" in said["9.5"]
    assert "inference: a frozen cascade scored new raw rows" in said["10.9"] and "synthetic fixture, made-up rows" in said["8.7"]


def tampered(checked, folder, change, number=None):
    """A copy of the check in which the page of a cell, or an output, of the second run is another one, with a record around it that fits."""
    shutil.copytree(checked, folder)
    here, record = folder / "second", json.loads((folder / "second" / K.RECORD).read_text())
    if number:
        path = here / record["executed"]["file"]
        nb = nbformat.read(path, as_version=4)
        c = next(c for c in K.cells(nb) if c.number == number)
        change(nb.cells[c.index])
        path.write_text(nbformat.writes(nb) + "\n", encoding="utf-8", newline="\n")
        record["executed"]["sha256"] = K._sha(path.read_bytes())
        kept = O.opened(here / "outputs")
        next(v for v in record["cells"] if v["number"] == number).update(K._looks(nb.cells[c.index], [f for n in c.keeps for f in kept.faces(n)]))
    else:
        index = json.loads((here / "outputs" / O.INDEX).read_text())
        name = change(here / "outputs")
        index["outputs"][name] = O.opened(here / "outputs").output(name).shape()
        index["sha256"] = O._overall(index["outputs"])
        (here / "outputs" / O.INDEX).write_text(json.dumps(index))
        record["outputs"] = K._sha((here / "outputs" / O.INDEX).read_bytes())
    record["content_sha256"] = K._digest(record)
    (here / K.RECORD).write_text(json.dumps(record))
    return K.compare(folder)


def test_a_changed_value_in_the_second_run_is_found(checked, tmp_path):
    """The comparison has to notice a second run that differs in one bit, however the record around it looks."""
    def score(outputs):
        with np.load(outputs / "stage4.npz") as z:
            arrays = {n: z[n] for n in z.files}
        arrays["fold2.R.score"][7] = np.nextafter(arrays["fold2.R.score"][7], 1)
        np.savez_compressed(outputs / "stage4.npz", **arrays)
        return "stage4"

    def tally(outputs):
        body = json.loads((outputs / "policy.tally.json").read_text())
        body["scientific"]["tables"]["cells"]["columns"]["final"][0] += 1
        (outputs / "policy.tally.json").write_text(json.dumps(body))
        return "policy.tally"
    for change in (score, tally):
        found = tampered(checked, tmp_path / change.__name__, change)
        assert not found["agree"] and [v["differing"] for v in found["values"]["outputs"].values() if v["differing"]] == [1]


def replaced(kind, old, new):
    def change(cell):
        hits = 0
        for o in cell.outputs:
            for k in o.get("data", {}):
                if k == kind and old in o["data"][k]:
                    o["data"][k], hits = o["data"][k].replace(old, new, 1), hits + 1
        assert hits, f"{old} is not there"
    return change


def without_figure(cell):
    cell.outputs = [o for o in cell.outputs if K.PICTURE not in o.get("data", {})]


def twice_a_figure(cell):
    cell.outputs.insert(0, next(o for o in cell.outputs if K.PICTURE in o.get("data", {})))


@pytest.mark.parametrize("number, change", [
    ("8.8", replaced("text/html", "Stage 4", "Stage 5")), ("8.8", without_figure), ("5.6", twice_a_figure), ("7.8", lambda cell: cell.outputs.reverse()),
    ("12.2", replaced("text/html", "made-up rows", "accepted rows")), ("12.2", replaced("text/plain", "Models fitted by this run", "Models fitted")),
    ("12.2", replaced("text/html", ">0</td>", ">1</td>")), ("11.2", replaced("text/plain", "125 XGBoost fits", "126 XGBoost fits")),
    ("11.9", replaced("text/plain", "none", "1")), ("11.9", without_figure and (lambda cell: cell.outputs.clear()))],
                         ids=["a word", "no figure", "one figure more", "another order", "the standing beside a time", "a line beside a time", "fits beside a "
                              "time", "fits beside a path", "a count beside a path", "nothing shown"])
def test_a_changed_page_in_the_second_run_is_found(checked, tmp_path, number, change):
    """Also on the three pages that show a time or a path. The values behind them are the same, so only the page tells it."""
    found = tampered(checked, tmp_path / "run", change, number)
    assert not found["agree"] and found["cells_that_differ"] == [number] and found["values"]["agree"] and found["cells_unlike_the_inventory"]["first"] == []


def test_another_drawing_of_the_same_data_in_the_second_run_is_reported_and_no_difference(checked, tmp_path):
    def drawn(cell):
        out = next(o for o in cell.outputs if K.PICTURE in o.get("data", {}))
        out["data"][K.PICTURE] = out["data"][K.PICTURE][:-8] + "AAAAAAA="
    found = tampered(checked, tmp_path / "run", drawn, "8.8")
    assert found["agree"] and (found["pictures"]["other_bytes"] == ["8.8"] or sys.platform == "win32")


def test_what_leaves_the_computer_has_no_customer_in_it(checked, world, tmp_path):
    names = K.outside(checked, tmp_path / "outside", K.compare(checked))
    assert {n for n in names if n.endswith(".png")} == {"architecture.png", "stage2_routes.png", "stage4_changes.png", "policy_actions.png"}
    tables = json.loads((tmp_path / "outside" / "tables.json").read_text())
    whole = "".join((tmp_path / "outside" / n).read_text() for n in names if n.endswith(".json"))
    kept = O.opened(checked / "first" / "outputs")
    chosen = kept.output("customer.examples").scientific["tables"]["examples"]["columns"]["row"]
    numbers = set(re.findall(r"(?<![\w.])\d+(?![\w.])", json.dumps(tables)))
    assert not {str(int(r)) for r in chosen if r != "NaN"} & numbers
    assert not any(json.dumps(str(place))[1:-1] in whole for place in (checked, world.root)), "no place on this computer"
    sizes = {len(v) for v in kept.output("opened").arrays.values()}
    assert not {t["rows"] for v in tables.values() for t in v.values()} & sizes, "no table with a line for each customer"
    assert set(tables) == {o["name"] for o in O.inventory(NAME)["outputs"] if o.get("outside")}


# =========================================================================== the training cells, and an experiment in the notebook
def played(nb, numbers, tmp_path, monkeypatch, space=None, **changes):
    """Some cells of the notebook in this process, one after another, with their code changed as a developer would change it."""
    monkeypatch.setenv("CASCADE_WORKBENCH_EXPERIMENTS", str(tmp_path / "experiments"))
    monkeypatch.delenv(O.ENV, raising=False)
    monkeypatch.chdir(SOURCE.parent)
    space = {} if space is None else space
    for c in K.cells(nb):
        if numbers is None or c.number in numbers:
            source = text_of(nb["cells"][c.index])
            for a, b in changes.get(f"cell_{c.number.replace('.', '_')}", ()):
                assert source.count(a) == 1, a
                source = source.replace(a, b)
            exec(compile(source, f"cell {c.number}", "exec"), space)
    return space


def test_the_training_cells_and_the_way_from_the_trial_to_the_whole_notebook(nb, world, tmp_path, monkeypatch, capsys):
    """The trial of Section 11 is trained by its cells, with the code of the review. Then it is set in cell 1.2 as the end of Section 11 says. With all five
    folds, in another folder or before it is complete it is refused. On its one fold it goes through every cell."""
    from cascade_workbench.replay import ReplayError
    space = played(nb, ("1.1", "1.2", "3.5", "11.1", "11.2"), tmp_path, monkeypatch)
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
    counts = lambda: lab.counts().data["counts"]["opaque"]
    assert counts()["fits"] == {"xgb_fits": 125} and counts()["attempts"] == 1, "bounded training on made-up rows"
    capsys.readouterr()
    train("11.3", 'CODE = ""', f'CODE = "{code}"')                   # once more with the same code: nothing is left to do
    assert "nothing is left to run" in capsys.readouterr().out and counts()["attempts"] == 1
    with pytest.raises(ReplayError, match=r"has no complete set of models: \d+ steps did not run, for example outer_0"):
        moved(0, tmp_path)                                           # the scores and Stage 4 are missing
    train("11.4", 'CODE_FOR_THE_REST = ""', f'CODE_FOR_THE_REST = "{trial.review().data["confirmation"]}"')
    assert counts()["fits"]["stage4_fits"] == 37 and counts()["K"] == counts()["outer_scorings"] == 0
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
    assert (run.evidence().frame.native_call.to_numpy() == table.native_call.to_numpy()).all() and run.receipts(0)["outer_0.xgb_producer"] != "sealed"
    assert counts()["fits"] == fits and counts()["attempts"] == attempts + 1, "nothing was fitted for it. The one more attempt is the evaluation"


def test_an_experiment_of_ones_own_goes_through_the_whole_notebook(nb, world, tmp_path, monkeypatch):
    """The notebook with another configuration in cell 1.2, after it was run, evaluated and entered for curves, with a selective policy of its own."""
    space = played(nb, ("1.1", "1.2"), tmp_path, monkeypatch)
    lab = space["lab"]
    config = W.profile("opaque", "conservative").override(stage4=dict(class_cuts=[.35]), name="earlier positive calls")
    mine = lab.experiment(config, fold=0)
    assert go(mine).data["state"] == "completed"
    mine.evaluate(say=lambda line: None)
    curves.enter(mine)
    space = played(nb, None, tmp_path, monkeypatch, cell_1_2=moved_to(config, 0, tmp_path, monkeypatch))
    run = space["run"]
    assert not run.accepted and run.folds == (0, ) and space["SELECTIVE"].identity == config.identity and run.cuts(0)["stage4"] == .35
    found, table = run.evidence(), mine.table(0)
    assert (found.frame.action.to_numpy() == table.action.to_numpy()).all() and set(table.action) == {-1, 0, 1}
    stored = mine.result().data["evaluation"]["folds"]["0"]["policy"]
    from cascade_workbench import presentation as show
    tally = show.tally(found).frame("measures").set_index("measure")
    assert tally.final["precision"] == pytest.approx(stored["precision"]) and tally.final["coverage"] == pytest.approx(stored["coverage"])
    assert space["keep"].missing() == {}


def moved_to(config, only, tmp_path, monkeypatch, folder=None):
    """The three lines of cell 1.2, changed as the end of Section 11 says and with the code that stands there. The home folder is one of the test."""
    said, home = next(text_of(c) for c in json.loads(SOURCE.read_text(encoding="utf-8"))["cells"] if c["id"] == "opaque-11-10"), tmp_path / "home"
    save, load = (re.search(rf"`({call}\([^`]+\))`", said)[1] for call in (r"TRIAL\.export", r"WorkbenchConfig\.load"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    if not home.exists():
        home.mkdir()
        exec(save, dict(TRIAL=config, Path=Path))
    return [('WorkbenchConfig.reference("opaque")        ', load), ("ONLY = None ", f"ONLY = {only} "),
            *([("FOLDER = None ", f"FOLDER = {str(folder)!r} ")] if folder else [])]


#: The cells that need the outcomes of outer rows, and those that show less without them, as the end of Section 11 names them.
OUTCOMES, LESS = {"5.6", "5.7", "7.6", "7.7", "8.7", "9.3", "10.7"}, {"6.6", "6.7", "8.8", "9.2"}


def test_a_trial_without_an_evaluation_shows_everything_but_outcomes(nb, world, tmp_path, monkeypatch):
    from cascade_workbench.presentation import PresentationError
    said = next(text_of(c) for c in nb["cells"] if c["id"] == "opaque-11-10")
    named = [set(re.findall(r"\b\d+\.\d+\b", s)) - {"1.2"} for s in re.findall(r"\(([^()]*\d+\.\d+[^()]*)\)", said)]
    assert named == [OUTCOMES, LESS]
    space = played(nb, ("1.1", "1.2"), tmp_path, monkeypatch)
    config = W.reference("opaque").override(stage4=dict(class_cuts=[.35]), name="earlier positive calls")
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
    space = played(nb, ("1.1", "1.2", "4.1", "4.3", "4.4", "5.3", "6.3", "7.2", "8.1", "8.4"), tmp_path, monkeypatch)
    play = lambda number: exec(compile(source_of(nb, number), number, "exec"), space)
    before = space["run"].evidence().frame
    space.update(ACTIVE=W.reference("opaque").override(stage3=dict(max_depth=3)), ONLY=3, FOLDER=str(tmp_path / "other"))
    for number in ("3.1", "3.5", "6.1", "9.1", "9.2"):
        play(number)
    assert space["SELECTIVE"].values("stage3") == W.reference("opaque").values("stage3") and space["TRIAL"].values("stage3")["max_depth"] == 4
    assert space["run"].evidence().frame.equals(before) and "OPAQUE reference" in space["run"].evidence().scope().subject
    space["FOLD"] = 3                                                # another fold for the details, and the five rows are still those of fold 0
    for number in ("4.7", "5.2", "5.4", "6.2", "6.4", "7.1", "7.3", "8.3"):
        with pytest.raises(OutOfOrder, match="5 of 5 rows are no scored rows of fold 3. They were chosen in another fold or another run"):
            play(number)
    play("4.3")
    for number in ("4.7", "5.2", "5.4", "8.3"):
        play(number)
    space["SELECTIVE"] = W.reference("opaque").override(stage3=dict(max_depth=3))
    with pytest.raises(OutOfOrder, match="differs from this run in Stage 3"):
        play("9.2")
    keep, own = space["keep"], S.stage3                              # a stage that fails takes what was kept with it from the inventory
    assert "stage3" not in keep.missing()
    monkeypatch.setattr(S, "stage3", lambda *a: (_ for _ in ()).throw(MemoryError()))
    with pytest.raises(MemoryError):
        play("7.2")
    assert keep.missing()["stage3"] == ["it was made before stage3 failed or changed"] and "stage1" not in keep.missing()
    monkeypatch.setattr(S, "stage3", own)
    play("7.2")
    assert "stage3" not in keep.missing()
    play("1.2")                                                      # cell 1.2 again: a new run that knows nothing yet
    with pytest.raises(OutOfOrder, match=r"Run open\(\) \(Section 4\)"):
        play("5.3")


def test_one_fold_of_the_reference_goes_through_the_whole_notebook(nb, world, tmp_path, monkeypatch, capsys):
    """Only ``ONLY`` is another one in cell 1.2. Every cell then shows this fold alone, with its outcomes, and no output is missing."""
    space = played(nb, None, tmp_path, monkeypatch, cell_1_2=[("ONLY = None ", "ONLY = 2 ")])
    run = space["run"]
    assert (run.folds, run.accepted, space["FOLD"], space["trial"].request["fold"]) == ((2, ), True, 2, 2) and space["keep"].missing() == {}
    assert run.evidence().labelled and set(run.evidence().frame.fold) == {2} and "Policies" not in run.checked and "Fold 2" in run.checked
    assert run.x.lab.counts().data["counts"]["opaque"]["attempts"] == 0


def test_an_active_policy_is_used_and_not_replaced(nb, world, tmp_path, monkeypatch):
    """Another decision policy on the accepted models needs no fit. The notebook shows it, and not the one that PR 47 has kept."""
    config = W.profile("opaque", "balanced")
    space = played(nb, ("1.1", "1.2", "4.1", "4.4", "5.3", "6.3", "7.2", "8.1", "8.4", "9.1", "9.2"), tmp_path, monkeypatch, cell_1_2=[
        ('WorkbenchConfig.reference("opaque")        ', 'WorkbenchConfig.profile("opaque", "balanced")'), ("ONLY = None ", "ONLY = 1 ")])
    run, lab = space["run"], space["lab"]
    assert run.accepted and space["SELECTIVE"].identity == config.identity and not run.evidence().labelled
    assert "is an experiment" in run.evidence().why and "is not complete" in run.evidence().why
    mine = lab.experiment(config, fold=1)
    go(mine)
    assert "was not evaluated" in run.evidence().why
    mine.evaluate(say=lambda line: None)
    curves.enter(mine)
    e = run.evidence(config)
    assert e.labelled and (e.frame.action.to_numpy() == mine.table(1).action.to_numpy()).all()


# =========================================================================== the chapter of the guide
def chapter():
    text = X.GUIDE.read_text(encoding="utf-8")
    return text[text.index("## 16. Work in the OPAQUE notebook"):text.index("## 17. ")]


def test_the_examples_of_the_guide_that_run_the_stages_work(world):
    """On the small accepted run, one after another as a reader would type them."""
    found = X.stage_outputs(X.GUIDE.read_text(encoding="utf-8"), "opaque")
    assert len(found) == 3 and sum(e.code in chapter() for e, _ in found) == 3
    for example, output in found:
        assert example.shown and example.agrees(output), f"line {example.line}: {output}. Run python -m cascade_workbench.tests.examples --write --stages"


def test_the_guide_names_cells_that_do_what_it_says(nb):
    for number, does in {
            "1.2": "ACTIVE = ", "1.3": "show.status(run)", "3.5": "run.config.override(", "3.7": "TRIAL.preview(fold=FOLD)",
            "7.8": "show.mean_contributions(", "8.9": "show.mean_contributions(", "8.10": "run.verify()", "9.1": "run.decide(SELECTIVE)",
            "10.1": "CUSTOMER = run.choose(0)",
            "10.4": "show.contributions(run, 3", "10.5": "show.contributions(run, 4", "10.9": "replay.infer(", "11.2": "trial.review(stage=3)",
            "11.3": "trial.run(stage=3", "11.4": "trial.run(confirm"
    }.items():
        assert does in source_of(nb, number), number
    named = set(re.findall(r"\b(\d{1,2}\.\d{1,2})\b", re.sub(r"^```.*?^```", "", chapter(), flags=re.S | re.M))) - {"16."}
    assert named <= {c.number for c in K.cells(nb)} and {"1.2", "8.10", "10.1", "11.4"} <= named


def test_the_guide_explains_refusals_that_exist():
    """What the page quotes in italics is what the code says. The texts have places for values, so their fixed parts are compared."""
    said = " ".join(n.value for module in ("replay", "outputs", "kernels", "failures") for n in ast.walk(ast.parse(
        (M.BANK / "cascade_workbench" / f"{module}.py").read_text(encoding="utf-8"))) if isinstance(n, ast.Constant) and isinstance(n.value, str))
    text = X.GUIDE.read_text(encoding="utf-8")
    help_ = re.search(r"^## \d+\. Troubleshooting$.*?(?=^## )", text, flags=re.M | re.S)[0]
    for words in ("and this run has none yet", "somebody has changed it", "was made from other values", "does not repeat the stored result",
                  "Its calls would come from other models", "has no complete set of models", "PR 47 has locked no cut for this policy", "has the columns",
                  "is not in the inventory of", "The two runs do NOT agree"):
        assert words in help_ and words in said, words
    folder = re.findall(r"([\w.]+\.(?:json|txt))`", chapter())
    assert set(folder) == {K.RECORD, "problem.txt", "comparison.json"} and "comparison.json" in said and "problem.txt" in said
