"""The record of a notebook's outputs (``outputs``): what has to be there, what may differ, and whether a changed value is found. Everything is made up."""
from __future__ import annotations

import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import gate
from cascade_workbench import outputs as O
from cascade_workbench.presentation.exhibit import Exhibit, Scope, Table
from cascade_workbench.presentation.running import Computed
from cascade_workbench.views import Report, paragraph, table

FOLDS = {0: 3, 1: 2}
SCOPE = Scope("made up", "five rows", "invented", "nothing")


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """An inventory of four outputs for a run over two folds."""
    entries = [
        dict(name="summary", section=1, stage="", kind="exhibit", what="a table", tables={"rows": ["name", "value"], "empty": ["a"]}, may_be_empty=["empty"]),
        dict(name="stage", section=2, stage="Stage 1", kind="exhibit", what="arrays", tables={"folds": ["fold"]}, arrays=["score", "refused"],
             not_by_row=["refused"], outside=["folds"]),
        dict(name="time", section=2, stage="", kind="exhibit", what="a time", tables={"steps": ["step", "fits"]}),
        dict(name="report", section=3, stage="", kind="report", what="a report")]
    monkeypatch.setattr(O, "HERE", tmp_path / "notebooks")
    monkeypatch.setattr(O, "registered_folds", lambda folds: {k: FOLDS[k] for k in folds})
    (tmp_path / "notebooks").mkdir()
    entries = [dict(e, display=["text"]) for e in entries]
    (tmp_path / "notebooks" / "toy.outputs.json").write_text(json.dumps(dict(notebook="toy", outputs=entries, cells={})), encoding="utf-8")
    return tmp_path


def made(**changes):
    """The four outputs, or some of them with another content."""
    score = {"fold0.score": np.array([.1, .2, np.nan]), "fold1.score": np.array([.5, 0.]), "fold0.refused": np.array([7]), "fold1.refused": np.array([], int)}
    score.update(changes.get("arrays", {}))
    value = changes.get("value", .1 + .2)
    out = dict(
        summary=Exhibit("summary", "A title", SCOPE, dict(rows=Table(pd.DataFrame(dict(name=["a", "b"], value=[value, 2.]))), empty=Table(pd.DataFrame(dict(
            a=[]))))),
        stage=Computed("stage", "A stage", SCOPE, dict(folds=Table(pd.DataFrame(dict(fold=[0, 1])))), arrays=score),
        time=Exhibit("time", "Time", SCOPE, dict(steps=Table(pd.DataFrame(dict(step=["one"], fits=[0], seconds=[changes.get("seconds", 1.)])), variable=(
            "seconds", )))),
        report=Report("text", dict(value=changes.get("said", 3), destination=changes.get("folder", "/one"), seconds=12.)))
    return {k: v for k, v in out.items() if k not in changes.get("without", ())}


def kept(root, name, **changes):
    keep = O.Keeper("toy", FOLDS, root / name)
    for n, thing in made(**changes).items():
        assert keep(n, thing) is thing                               # the cell shows what it has kept
    keep.inventory()
    return O.opened(root / name)


# =========================================================================== what has to be there
def test_a_complete_run_has_every_output_and_one_digest(toy):
    keep = O.Keeper("toy", FOLDS)
    assert set(keep.missing()) == {"summary", "stage", "time", "report"} and all(v == ["it was not made"] for v in keep.missing().values())
    for n, thing in made().items():
        keep(n, thing)
    assert keep.missing() == {} and keep.folder is None
    shown = keep.inventory()
    assert list(shown.frame("sections").state) == ["complete"] * 3 and keep.sha256 in shown.text
    assert not list(toy.glob("**/*.npz"))                            # without a folder nothing is written


def test_an_output_that_nobody_registered_is_refused(toy):
    with pytest.raises(O.OutputError, match="'extra' is not in the inventory of toy"):
        O.Keeper("toy", FOLDS)("extra", made()["summary"])
    with pytest.raises(O.OutputError, match="no output that can be kept"):
        O.Keeper("toy", FOLDS)("summary", [1, 2])
    with pytest.raises(O.OutputError, match="other.outputs.json is not beside the notebook"):
        O.Keeper("other", FOLDS)


@pytest.mark.parametrize("arrays, said", [
    ({"fold1.score": np.array([.5])}, "fold1.score has 1 rows, and fold 1 has 2"), ({"fold2.score": np.zeros(2)}, "with an array fold2.score that nobody has"),
    ({"fold0.more": np.zeros(3)}, "with an array fold0.more that nobody has")])
def test_arrays_have_to_be_those_of_the_inventory_with_the_registered_rows(toy, arrays, said):
    keep = O.Keeper("toy", FOLDS)
    keep("stage", made(arrays=arrays)["stage"])
    assert said in " ".join(keep.missing()["stage"])


def test_a_lost_array_a_lost_table_an_empty_table_and_another_column_are_named(toy):
    keep, stage, summary = O.Keeper("toy", FOLDS), made()["stage"], made()["summary"]
    keep("stage", Computed("stage", "", SCOPE, stage.tables, arrays={k: v for k, v in stage.arrays.items() if k != "fold1.score"}))
    keep("summary", Exhibit("summary", "", SCOPE, dict(rows=Table(pd.DataFrame(dict(name=[], value=[]))))))
    assert keep.missing()["stage"] == ["without the array fold1.score"]
    assert keep.missing()["summary"] == ["without the table empty", "the table rows is empty"]
    keep("summary", Exhibit("summary", "", SCOPE, dict(summary.tables, rows=Table(pd.DataFrame(dict(name=["a"], val=[1.]))))))
    assert keep.missing()["summary"] == ["the table rows has the columns name and val"]
    keep("report", made()["summary"])
    assert "its kind is exhibit and not report" in keep.missing()["report"]


# =========================================================================== what may differ
def test_only_declared_metadata_may_differ_and_it_is_kept_apart(toy):
    a, b = O.content(made(seconds=1.)["time"]), O.content(made(seconds=9.)["time"])
    assert a.digest == b.digest and "seconds" not in json.dumps(a.scientific) and a.metadata != b.metadata
    odd = Exhibit("x", "", SCOPE, dict(t=Table(pd.DataFrame(dict(score=[1.])), variable=("score", ))))
    with pytest.raises(O.OutputError, match="score cannot differ between two runs"):
        O.content(odd)
    assert O.content(made(folder="/two")["report"]).digest == O.content(made()["report"]).digest != O.content(made(said=4)["report"]).digest


def test_the_recorded_seconds_of_a_report_have_to_be_the_same():
    a, b = (O.content(Report("", dict(seconds=s))) for s in (12., 13.))
    assert a.digest != b.digest


ONE, TWO = "20261229-091200-0a1b2c", "20261230-235959-ffffff"


@pytest.mark.parametrize("wrap", [lambda s: Report("", dict(rows=1, because=s)), lambda s: Exhibit("x", "", SCOPE, dict(t=Table(pd.DataFrame(dict(a=[
    1])))), about=dict(because=s))], ids=["report", "exhibit"])
def test_a_reason_is_no_attempt_id_and_only_the_id_in_it_may_differ(wrap):
    """The standing of a result is explained in a sentence that can name an attempt. The sentence is evidence like any other."""
    a, b = (O.content(wrap(f"attempt {i}: 3 steps did not make the fits that were planned")) for i in (ONE, TWO))
    assert a.digest == b.digest and a.metadata["attempt"] == [ONE] and b.metadata["attempt"] == [TWO] and a.moving() == ["attempt"]
    assert "attempt <attempt id>: 3 steps" in json.dumps(a.scientific) and ONE not in json.dumps(a.scientific)
    for other in (f"attempt {ONE}: 4 steps did not make the fits that were planned", f"attempt {ONE}: the gate passed", "3 steps", "", f"{ONE} {TWO}"):
        assert O.content(wrap(other)).digest != a.digest


# =========================================================================== what a page shows
def shown_by(thing, monkeypatch):
    """What a notebook gets of an exhibit, by its own display function."""
    import IPython.display
    seen = []
    monkeypatch.setattr(IPython.display, "display", lambda data, raw: seen.append(data))
    thing._ipython_display_()
    return seen


@pytest.mark.parametrize("draws, shows", [(True, ["t"]), (True, []), (False, ["t"]), (False, [])])
def test_the_faces_of_an_exhibit_are_what_it_displays(monkeypatch, draws, shows):
    from cascade_workbench.presentation import style
    e = Exhibit("x", "A title", SCOPE, dict(t=Table(pd.DataFrame(dict(a=[1.5], seconds=[2.])), variable=("seconds", ))), shown=shows, notes=["A note"],
                draw=(lambda f: style.canvas(1)[0]) if draws else None)
    seen, faces = shown_by(e, monkeypatch), O.faces(e)
    assert [f["part"] for f in faces] == [O.FIGURE if "image/png" in d else O.TEXT for d in seen] == [f["part"] for f in O.faces(e, words=False)]
    for f, d in zip(faces, seen):
        assert f["says"] == d["text/plain"] and f.get("html") == d.get("text/html")
        assert ("bare" in f) == (f["part"] == O.TEXT and bool(shows)), "only a text with a duration in it has another form"


def test_in_an_exhibit_only_the_cells_of_a_declared_column_get_a_word(monkeypatch):
    frame = lambda s: pd.DataFrame(dict(step=["one", "two"], fits=[358, 0], seconds=[s, 60.], score=[1.25, s]))
    columns = (("step", "Step"), ("fits", "Fits", "count"), ("seconds", "Time here", "time"), ("score", "Score", "value"))
    a, b = (O.faces(Exhibit("x", "Time", SCOPE, dict(t=Table(frame(s), columns, "Steps", ("seconds", ))), notes=["2 steps"]))[0] for s in (1., 7200.))
    assert a["bare"] != b["bare"], "the same number in another column is a score"
    c, d = (O.faces(Exhibit("x", "Time", SCOPE, dict(t=Table(frame(1.).assign(seconds=[s, 60.]), columns, "Steps", ("seconds", ))), notes=["2 steps"]))[0]
            for s in (1., 7200.))
    assert c["says"] != d["says"] and c["html"] != d["html"] and (c["bare"], c["bare_html"]) == (d["bare"], d["bare_html"])
    for text in (c["bare"], c["bare_html"]):
        assert all(v in text for v in ("Time", "two", "358", "Fits", "Time here", "1.25", "2 steps", "made up")) and text.count("duration") == 2
        assert "1.0 s" not in text and "60 s" not in text


@pytest.mark.parametrize("n", range(60, 125, 3))
def test_a_report_with_a_path_has_the_same_words_wherever_its_lines_break(n):
    """The path stands in a table whose last column wraps, and in a paragraph. Its length moves every line break behind it, or falls into the path itself."""
    def said(path, fits="125"):
        lines = [f"Review in {path}", table([("Destination", f"{path}. Nothing else is written there"), ("Fits", fits), ("Time", "7.2 s in PR 47")]),
                 paragraph(f"The results go to {path} and stay there. {fits} fits are owed, and none of them was made yet, because nobody confirmed them.", 2)]
        return Report("\n".join(lines), dict(destination=path, fits=int(fits)))
    path = ("/home/some one/research-evidence/pr49/" * 9)[:n].rstrip()
    a, b = (O.faces(said(f"{path}/{run}/experiments"))[0] for run in ("first", "second"))
    assert a["says"] != b["says"] and a["bare"] == b["bare"] and a["bare"].count("<path>") == 3 and "evidence" not in a["bare"]
    assert "Time 7.2 s in PR 47" in a["bare"] and "125 fits are owed, and none" in a["bare"]
    assert O.faces(said(f"{path}/first/experiments", "126"))[0]["bare"] != a["bare"]
    other = Report(said(f"{path}/first/experiments").text + "\nand /another/place", dict(destination=f"{path}/first/experiments", fits=125))
    assert O.faces(other)[0]["bare"] == a["bare"] + " and /another/place", "a path that nobody has declared stays"


def test_a_value_too_short_to_be_told_apart_gets_no_word():
    assert O.faces(Report("a b c 1 2 3", dict(folder="b")))[0]["bare"] == "a b c 1 2 3"


def test_an_output_that_does_not_show_itself_as_registered_is_not_complete(toy):
    from cascade_workbench.presentation import style
    keep = O.Keeper("toy", FOLDS)
    keep("time", Exhibit("time", "Time", SCOPE, made()["time"].tables, draw=lambda f: style.canvas(1)[0]))
    assert keep.missing()["time"] == ["it shows figure and text, and the inventory has text"]
    path = O.HERE / "toy.outputs.json"
    body = json.loads(path.read_text())
    del body["cells"]
    path.write_text(json.dumps(body))
    with pytest.raises(O.OutputError, match="does not say what is to be seen below each cell"):
        O.Keeper("toy", FOLDS)


# =========================================================================== two runs
def test_two_equal_runs_agree_whatever_their_times_and_places(toy):
    found = O.agreement(kept(toy, "one"), kept(toy, "two", seconds=5., folder="/two"))
    assert found["agree"] and found["differing"] == 0 and found["complete"] == dict(first=True, second=True)
    assert found["values"] == sum(v["values"] for v in found["outputs"].values()) > 10 and len(set(found["sha256"].values())) == 1
    assert O.summary(found).endswith("0 differ")


@pytest.mark.parametrize("change, output, where", [
    (dict(value=.3), "summary", "tables/rows/columns/value"),        # 0.1 + 0.2 is another number than 0.3
    (dict(value=np.float64(.1 + .2) + 0.), None, ""), (dict(said=4), "report", "value"), (dict(said=3.), "report", "value"),
    (dict(arrays={"fold0.score": np.array([.1, np.nextafter(.2, 1), np.nan])}), "stage", "array fold0.score: 1 of 3 values"),
    (dict(arrays={"fold0.score": np.array([.2, .1, np.nan])}), "stage", "array fold0.score: 2 of 3 values"),
    (dict(arrays={"fold1.score": np.array([.5, -0.])}), "stage", "array fold1.score: 1 of 2 values"),
    (dict(arrays={"fold1.score": np.array([.5, 0.], np.float32)}), "stage", "array fold1.score: another shape or type")])
def test_the_smallest_difference_is_found_and_its_place_is_named(toy, change, output, where):
    found = O.agreement(kept(toy, "one"), kept(toy, "two", **change))
    assert found["agree"] == (output is None)
    bad = {n: v["where"] for n, v in found["outputs"].items() if v["differing"]}
    assert bad == ({} if output is None else {output: [where]})
    if output:
        assert len(set(found["outputs"][output]["digests"])) == 2


def test_a_run_that_lacks_an_output_does_not_agree(toy):
    found = O.agreement(kept(toy, "one"), kept(toy, "two", without=("report", )))
    assert not found["agree"] and found["incomplete"] == {"second": {"report": ["it was not made"]}} and "lacks outputs" in O.summary(found)
    both = O.agreement(kept(toy, "three", without=("report", )), kept(toy, "four", without=("report", )))
    assert not both["agree"] and both["differing"] == 0              # two runs that forget the same thing are no agreement


def test_a_file_that_was_changed_later_is_noticed(toy):
    run = kept(toy, "one")
    path = run.folder / "summary.json"
    path.write_text(path.read_text().replace('"b"', '"c"'))
    assert O.check(run) == {"summary": ["its file is not what the run has stated"]}
    (run.folder / "stage.npz").unlink()
    assert "stage" in O.check(run)


def test_the_answer_repeats_no_value_of_an_output(toy):
    secret = 1234567.125
    found = O.agreement(kept(toy, "one"), kept(toy, "two", value=secret, arrays={"fold0.refused": np.array([987654])}))
    said = json.dumps(found)
    assert not found["agree"] and "1234567" not in said and "987654" not in said and "'c'" not in said
    assert found["outputs"]["summary"]["largest"] == 1e7 and found["outputs"]["stage"]["largest"] == 1e6, "how large the error is, and no value"


def test_every_run_needs_a_folder_of_its_own_and_notes_what_it_was(toy):
    run = kept(toy, "one")
    with pytest.raises(O.OutputError, match="holds the outputs of another run"):
        O.Keeper("toy", FOLDS, run.folder)
    kernel = json.loads((run.folder / O.KERNEL).read_text())
    assert {"process", "began", "executable", "python", "settings", "peak_memory_mb"} == set(kernel) and O.KERNEL not in run.index["outputs"]
    shutil.rmtree(run.folder)
    with pytest.raises(O.OutputError, match="holds no outputs"):
        O.opened(run.folder)


def test_an_index_that_a_scanner_holds_for_a_moment_is_waited_for(toy, monkeypatch):
    """The index is replaced after every output. Windows refuses that while another program, such as a virus scanner, reads the file."""
    tried, replace = [], os.replace

    def later(here, there):
        tried.append(there)
        if len(tried) % 2:
            raise PermissionError("a virus scanner reads it")
        replace(here, there)
    monkeypatch.setattr(os, "replace", later)
    monkeypatch.setattr(gate, "sleep", lambda seconds: None)
    assert O.check(kept(toy, "one")) == {} and len(tried) == 2 * len(made())


def test_shapes_and_stage_digests_for_a_reader_outside(toy):
    run = kept(toy, "one")
    assert {s["output"]: (s["section"], s["arrays"]) for s in O.shapes(run)} == dict(summary=(1, 0), stage=(2, 4), time=(2, 0), report=(3, 0))
    assert set(O.by_stage(run)) == {"Section 01", "Stage 1", "Section 02", "Section 03"}


# =========================================================================== the real inventory
def test_the_declared_names_are_of_the_closed_list():
    assert set(O.DECLARED.values()) == {"duration", "time of day", "attempt id", "path", "memory reading"}
    assert set(O.IN_REPORTS) <= set(O.DECLARED) and "seconds" not in O.IN_REPORTS
