"""Two clean runs of a notebook (``kernels``), on a notebook of a few cells: what is noticed on its values and on its pages, what is kept, and what leaves the
computer. Every number is made up. ``test_opaque_notebook`` runs the real notebook in the same way."""
from __future__ import annotations

import json
import os
from pathlib import Path

import nbformat
import pytest

from cascade_workbench import failures, gate
from cascade_workbench import kernels as K
from cascade_workbench import outputs as O

SETUP = """# 1.1  Setup
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from cascade_workbench import environment, outputs
from cascade_workbench.presentation import style
from cascade_workbench.presentation.exhibit import Exhibit, Scope, Table
from cascade_workbench.presentation.running import Computed
from cascade_workbench.views import Report, paragraph
outputs.HERE = Path({here!r})
outputs.registered_folds = lambda folds: {{0: 3}}
FIRST = os.environ["PYTHONHASHSEED"] == "0"          # in the second kernel, a test can let something be another thing
TOOK = 1.25 if FIRST else 7.75                       # a duration that is another one, whatever the clock of the computer says
if {light}:                                          # looking at every package takes longer than all the rest of a small notebook
    environment.current = lambda: dict(python="3", settings=dict(requested={{}}, hash_seed_zero=FIRST))
keep = outputs.Keeper("toy", [0])
scope = Scope("made up", "three rows", "invented", "nothing")"""
FRAME = """# 1.2  A table
keep("table", Exhibit("table", "A table", scope, dict(rows=Table(pd.DataFrame(dict(name=["a", "b"], value=[.1 + .2, 2.]))))))"""
ARRAYS = """# 2.1  Arrays
keep("stage", Computed("stage", "A stage", scope, dict(folds=Table(pd.DataFrame(dict(fold=[0])))), arrays={"fold0.score": np.array([.1, .2, .3])}))"""
TIME = """# 2.2  A time
keep("time", Exhibit("time", "A time", scope, dict(steps=Table(pd.DataFrame(dict(step=["one"], fits=[358], seconds=[TOOK])), variable=(
    "seconds", )))))"""
#: A figure of made-up data. The kernel that draws it can be told by its bytes, and not by its data.
DRAWN = """
def drawn(name, title="A figure", values=(1., 2., 3.)):
    def draw(f):
        fig, ax = style.canvas(1.5)
        ax.plot(f["line"].y)
        fig.text(0, 0, "first" if FIRST else "second")
        return fig
    return Exhibit(name, title, scope, dict(line=Table(pd.DataFrame(dict(y=list(values))))), draw=draw, shown=[])"""
FIGURE = "# 3.1  A figure" + DRAWN + """
keep("figure", drawn("figure"))"""
KNOWN = dict(
    table=dict(section=1, stage="", tables={"rows": ["name", "value"]}, outside=["rows"]),
    stage=dict(section=2, stage="Stage 1", tables={"folds": ["fold"]}, arrays=["score"]),
    time=dict(section=2, stage="", tables={"steps": ["step", "fits"]}),
    figure=dict(section=3, stage="", tables={"line": ["y"]}, display=["figure"]),
    other=dict(section=3, stage="", tables={"line": ["y"]}, display=["figure"]),
    report=dict(section=3, stage="", kind="report"))


def notebook(tmp_path, monkeypatch, *more, cells=(FRAME, ARRAYS, TIME), shows={}, known=("table", "stage", "time"), light=True):
    """A notebook with an inventory in a folder of its own, and the folder for its runs. ``shows``: what is to be seen below the cells of a test. A cell that
    is not named there shows one text, and the setup nothing."""
    here = tmp_path / "notebooks"
    here.mkdir(exist_ok=True)
    monkeypatch.setattr(O, "HERE", here)
    monkeypatch.setattr(O, "registered_folds", lambda folds: {0: 3})
    code = [nbformat.v4.new_code_cell(s, id=f"cell-{i}") for i, s in enumerate((SETUP.format(here=str(here), light=light), *cells, *more))]
    nbformat.write(nbformat.v4.new_notebook(cells=code), here / "toy.ipynb")
    entries = [dict(dict(name=n, kind="exhibit", what="", display=["text"]), **KNOWN[n]) for n in known]
    seen = {"1.1": [], **{s[2:5]: ["text"] for s in (*cells, *more)}, **shows}
    (here / "toy.outputs.json").write_text(json.dumps(dict(notebook="toy", outputs=entries, cells=seen)), encoding="utf-8")
    monkeypatch.setattr(K, "binding", lambda name, before=(): dict(notebook=K._lf(K.source(name)), code="made up", before=list(before)))
    monkeypatch.setenv("PYTHONPATH", str(Path(K.__file__).resolve().parents[1]))
    return tmp_path / "runs"


def both(folder, **how):
    return [K.run("toy", folder, name, say=lambda line: None, **how) for name in K.RUNS]


def why(folder, name="first"):
    """What the file beside a run says that did not finish."""
    return (folder / name / failures.LOCAL).read_text(encoding="utf-8")


# =========================================================================== agreement
def test_two_runs_agree_and_differ_only_in_what_may(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch, light=False)
    one, other = both(folder)
    assert (one["state"], other["state"]) == ("finished", "finished") and one["kernel"]["began"] != other["kernel"]["began"]
    assert one["kernel"]["settings"]["hash_seed_zero"] and one["kernel"]["settings"]["requested"]["OMP_NUM_THREADS"] == "1"
    assert other["kernel"]["settings"]["requested"] == dict.fromkeys(one["kernel"]["settings"]["requested"]) | {"PYTHONHASHSEED": K.SEED}
    found = K.compare(folder)
    assert found["agree"] and all(c["same"] for c in found["cells"]) and [c["number"] for c in found["cells"] if not c["same_text"]] == ["2.2"]
    assert found["cells"][-1]["differs_in"] == ["seconds"] and found["executed"]["first"] != found["executed"]["second"]
    assert "cells: all 4 show the same. In 1 of them a duration is another one, and nothing else\nThe two runs agree." in K.said(found)
    saved = nbformat.read(folder / "first" / one["executed"]["file"], as_version=4)
    assert [c.execution_count for c in saved.cells] == [1, 2, 3, 4] and "A table" in str(saved.cells[1].outputs)
    assert not K.source("toy").read_text(encoding="utf-8").count("A title") and nbformat.read(K.source("toy"), as_version=4).cells[1].outputs == []


def test_what_a_cell_shows_is_compared_too(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch, "# 3.1  Text that hangs on the order of hashing\nprint(list({'a', 'b', 'c', 'd', 'e', 'f'}))",
                      "# 3.2  A value that hangs on the settings\nos.environ['PYTHONHASHSEED']", "# 3.3  The same in both\nprint('one')",
                      "# 3.4  A frame that is not kept\npd.DataFrame(dict(threads=[os.environ.get('OMP_NUM_THREADS', 'free')]))",
                      shows={"3.1": ["print"], "3.3": ["print"]})
    both(folder)
    found = K.compare(folder)
    assert not found["agree"] and found["cells_that_differ"] == ["3.1", "3.2", "3.4"] and found["values"]["agree"]
    assert "cells that show something else: 3.1, 3.2 and 3.4" in K.said(found) and "do NOT agree" in K.said(found)


def test_a_printed_line_is_one_line_in_however_many_pieces_it_arrives(tmp_path, monkeypatch):
    """A kernel sends printed text when its clock says so. On a busy computer that can be between a line and its end."""
    pieces = ("# 3.1  A line in two pieces, in the second kernel\nprint('one', end=' ')\n"
              "if os.environ['PYTHONHASHSEED'] != '0':\n    sys.stdout.flush()\nprint('line')")
    folder = notebook(tmp_path, monkeypatch, pieces, shows={"3.1": ["print"]})
    _, other = both(folder)
    assert len(nbformat.read(folder / "second" / other["executed"]["file"], as_version=4).cells[-1].outputs) > 1 and K.compare(folder)["agree"]
    said = lambda text, name="stdout": dict(output_type="stream", name=name, text=text)
    look, table = lambda *outputs: K._looks(dict(outputs=outputs))["shown"], dict(output_type="display_data", data={"text/plain": "a table"})
    assert look(said("a\nb\n"), table) == look(said(["a\n"]), said("a warning", "stderr"), said("b\n"), table)
    assert look(said("a\nb\n"), table) != look(said("a\n"), table, said("b\n")), "the order of what a cell shows still counts"


# =========================================================================== around something that may differ, nothing else may
#: Cells that show a duration, which may differ, and beside it something else that may not. In the second kernel it is another one.
TIMED = """# {0}  {1}
{2}keep("{3}", Exhibit("time", {4}, Scope("made up", "three rows", "invented", {5}), dict(steps=Table(pd.DataFrame(dict(step=["one"], fits=[{6}], seconds=[
    TOOK])), variable=("seconds", )))))"""
SAME = ('"A time"', '"development evidence"', "358")
BESIDE = dict(
    count=("3.1", "A count beside it, which no output holds", 'print("fits made:", 358 if FIRST else 359)\n', "count", *SAME),
    table=("3.2", "A count in its own table", "", "table2", *SAME[:2], "358 if FIRST else 359"),
    standing=("3.3", "What it is worth", "", "standing", SAME[0], '"development evidence" if FIRST else "accepted result"', SAME[2]),
    title=("3.4", "Its title", "", "title", '"A time" if FIRST else "Another time"', *SAME[1:]),
    undeclared=("3.5", "A time that somebody prints", 'print("this took", TOOK, "s")\n', "undeclared", *SAME),
    nothing=("3.6", "Nothing but the time", "", "nothing", *SAME))


def test_whatever_stands_beside_a_time_has_to_be_the_same(tmp_path, monkeypatch):
    """A count, a sentence or a standing on the page of a duration may not differ, and neither may a time that somebody prints."""
    monkeypatch.setitem(globals(), "KNOWN", {**KNOWN, **{v[3]: KNOWN["time"] for v in BESIDE.values()}})
    folder = notebook(tmp_path, monkeypatch, *(TIMED.format(*v) for v in BESIDE.values()), known=("table", "stage", "time", *(v[3] for v in BESIDE.values())),
                      shows={"3.1": ["print", "text"], "3.5": ["print", "text"]})
    assert [r["state"] for r in both(folder)] == ["finished"] * 2, why(folder)
    found = K.compare(folder)
    assert not found["agree"] and found["cells_that_differ"] == ["3.1", "3.2", "3.3", "3.4", "3.5"]
    assert {n for n, v in found["values"]["outputs"].items() if v["differing"]} == {"table2", "standing", "title"}, "the other two are on the page alone"
    at = {c["number"]: c for c in found["cells"]}
    assert at["3.6"]["holds"] and at["3.6"]["differs_in"] == ["seconds"] and all(at[n]["differs_in"] == [] for n in found["cells_that_differ"])
    assert "cells that show something else: 3.1, 3.2, 3.3, 3.4 and 3.5" in K.said(found)


REPORT = """# 3.1  A review
place = os.environ["CASCADE_WORKBENCH_EXPERIMENTS"] + "{0}"
said = {1}
keep("report", Report("\\n".join(["A review", "", "  Fits         " + said, *paragraph("The results go to " + place + " and stay there, with the " + said, 2
    ).splitlines()]), dict(fits=125, destination=place)))"""


def test_a_path_may_differ_and_the_lines_that_it_moves_are_no_difference(tmp_path, monkeypatch):
    """The two runs lie in folders whose names are of different length, so a long line of a report breaks at another word."""
    long = "/a folder with-a long name" * 3
    folder = notebook(tmp_path, monkeypatch, REPORT.format(long, "'125 of XGBoost'"), known=("table", "stage", "time", "report"))
    both(folder)
    found = K.compare(folder)
    at = found["cells"][-1]
    assert found["agree"] and at["same"] and not at["same_text"] and at["differs_in"] == ["destination"]
    assert "In 2 of them a duration or a path is another one, and nothing else" in K.said(found)


def test_a_report_with_a_path_may_differ_in_nothing_else(tmp_path, monkeypatch):
    cell = REPORT.format("", "'125 of XGBoost' if FIRST else '126 of XGBoost'")
    folder = notebook(tmp_path, monkeypatch, cell, known=("table", "stage", "time", "report"))
    both(folder)
    found = K.compare(folder)
    assert not found["agree"] and found["values"]["agree"] and found["cells_that_differ"] == ["3.1"], "the data are the same, and the sentence is another one"


# =========================================================================== figures
def test_another_drawing_of_the_same_data_is_no_difference_and_other_data_are_one(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "KNOWN", {**KNOWN, "moved": KNOWN["figure"]})
    folder = notebook(tmp_path, monkeypatch, FIGURE, "# 3.2  Other data\nkeep('moved', drawn('moved', values=(1., 2., 3. if FIRST else 3.0000000000000004)))",
                      known=("table", "stage", "time", "figure", "moved"), shows={"3.1": ["figure"], "3.2": ["figure"]})
    both(folder)
    found = K.compare(folder)
    assert found["pictures"] == dict(all=2, other_bytes=["3.1", "3.2"]) and found["figures"] == dict(expected=2, first=2, second=2)
    assert "figures: 2 expected, 2 and 2 shown, with other bytes in 3.1 and 3.2. The data behind them decide" in K.said(found)
    assert {n for n, v in found["values"]["outputs"].items() if v["differing"]} == {"moved"} and found["cells_that_differ"] == [] and not found["agree"]


#: Cells that do something wrong with a figure and keep its data all the same: the cell, what the inventory has for it, what it shows, and what is said.
WRONG = (
    ("keep('{0}', drawn('{0}')).only('line')", ["figure"], ["text"], ["it shows text, and the inventory has figure", "the figure of {0} is not there"]),
    ("_ = keep('{0}', drawn('{0}'))", ["figure"], [], ["it shows nothing, and the inventory has figure", "the figure of {0} is not there"]),
    ("display(keep('{0}', drawn('{0}')))\ndrawn('more', 'More')", ["figure"], ["figure"] * 2, [
        "it shows figure and figure, and the inventory has figure", "a figure stands there that belongs to no output of this cell"]),
    ("_ = keep('{0}', drawn('{0}'))\ndrawn('{0}', 'Another title')", ["figure"], ["figure"], ["the figure of {0} is not there"]),
    ("a, b = keep('{0}', drawn('{0}', 'One')), keep('second', drawn('second', 'Two'))\ndisplay(b)\na", ["figure"] * 2, ["figure"] * 2, [
        "or the figures stand in another order"]),
    ("drawn('more')", [], ["figure"], ["it shows figure, and the inventory has nothing", "a figure stands there that belongs to no output of this cell"]))


def test_a_figure_that_is_missing_too_many_or_in_another_place_ends_the_run(tmp_path, monkeypatch):
    """All of this is the same in both runs, so a comparison of the two would find nothing. Every cell keeps its data all the same."""
    names = [f"wrong{i}" for i in range(len(WRONG) - 1)]
    monkeypatch.setitem(globals(), "KNOWN", {**KNOWN, **{n: KNOWN["figure"] for n in (*names, "second", "right")}})
    code = [f"# 4.{i + 1}  Something wrong\n{c[0].format(f'wrong{i}')}" for i, c in enumerate(WRONG)]
    right = "# 4.9  Two in their order\ndisplay(keep('right', drawn('right', 'Right')))\nkeep('figure', drawn('figure'))"
    folder = notebook(tmp_path, monkeypatch, "# 3.1  A figure" + DRAWN, *code, right, known=("table", "stage", "time", "figure", *names, "second", "right"),
                      shows={"3.1": [], **{f"4.{i + 1}": c[1] for i, c in enumerate(WRONG)}, "4.9": ["figure"] * 2})
    r = K.run("toy", folder, "first", say=lambda line: None)
    assert r["state"] == "failed" and r["problem"]["error"] == "OutputError" and "4.9" not in why(folder)
    lines, parts = dict(line[5:].split(": ", 1) for line in why(folder).splitlines()), {c["number"]: c["parts"] for c in r["cells"]}
    for i, (_, _, shown, said) in enumerate(WRONG):
        assert parts[f"4.{i + 1}"] == shown and all(s.format(f"wrong{i}") in lines[f"4.{i + 1}"] for s in said), lines
    assert [c["cell"] for c in r["problem"]["cells"]] == [f"4.{i + 1}" for i in range(len(WRONG))]
    with pytest.raises(K.KernelError, match="is not finished"):
        K.compare(folder)


def test_an_output_that_has_lost_its_figure_or_its_text_is_not_complete(tmp_path, monkeypatch):
    monkeypatch.setitem(globals(), "KNOWN", {**KNOWN, "table": dict(KNOWN["table"], display=["figure", "text"])})
    r = K.run("toy", notebook(tmp_path, monkeypatch), "first", say=lambda line: None)
    assert r["state"] == "failed" and r["problem"]["outputs"] == [dict(output="table", problems=1)]
    assert "table: it shows text, and the inventory has figure and text" in why(tmp_path / "runs")


def test_a_figure_that_only_one_run_shows_is_found(tmp_path, monkeypatch):
    """The reviewer's case: the cell has a time and keeps its output, so nothing else would have noticed it."""
    cell = "# 2.2  A time" + DRAWN + "\nif FIRST:\n    display(drawn('more'))\n" + TIME.split("\n", 1)[1]
    folder = notebook(tmp_path, monkeypatch, cells=(FRAME, ARRAYS, cell))
    one, other = both(folder)
    assert (one["state"], other["state"]) == ("failed", "finished") and "a figure stands there that belongs to no output of this cell" in why(folder)
    path = O.HERE / "toy.outputs.json"                               # and if the inventory had it, the other run would lack it
    path.write_text(path.read_text().replace('"2.2": ["text"]', '"2.2": ["figure", "text"]'))
    nb = [json.loads((folder / n / r["executed"]["file"]).read_text()) for n, r in zip(K.RUNS, (one, other))]
    said = [K.unlike(p, K.cells(p), O.opened(folder / n / "outputs")) for n, p in zip(K.RUNS, nb)]
    assert list(said[0]) == list(said[1]) == ["2.2"] and "it shows text, and the inventory has figure and text" in said[1]["2.2"][0]


def test_an_output_that_is_kept_and_not_shown_ends_the_run(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch, cells=(FRAME, ARRAYS, TIME.replace('keep("time"', 'kept = keep("time"') + "\npd.DataFrame(dict(a=[1]))"))
    r = K.run("toy", folder, "first", say=lambda line: None)
    assert r["state"] == "failed" and "cell 2.2: time is kept and not shown as it is" in why(folder)
    assert failures.words(r["problem"]) == "after the last cell: OutputError, the outputs are not complete. cell 2.2: not what the inventory has for it"


def test_a_result_that_hangs_on_the_settings_is_found(tmp_path, monkeypatch, capsys):
    moved = ARRAYS.replace("np.array([.1, .2, .3])", "np.array([.1, .2, .3 + 1e-16 * ('OMP_NUM_THREADS' not in os.environ) * 4])")
    folder = notebook(tmp_path, monkeypatch, cells=(FRAME, moved, TIME))
    both(folder)
    found = K.compare(folder)
    assert not found["agree"] and found["values"]["differing"] == 1 and found["values"]["outputs"]["stage"]["where"] == ["array fold0.score: 1 of 3 values"]
    assert not found["cells_that_differ"], "it can be seen in the values and not on the page"
    assert K.main(["toy", "--folder", str(folder), "--only", "compare"]) == 1 and json.loads((folder / "comparison.json").read_text())["agree"] is False
    assert "outputs that differ: stage. comparison.json says where" in capsys.readouterr().out


# =========================================================================== a run that does not finish
def test_a_failing_cell_is_named_and_what_there_is_is_kept(tmp_path, monkeypatch, capsys):
    folder = notebook(tmp_path, monkeypatch, "# 3.1  This one fails\nraise ValueError('customer GQXW has a score')", "# 3.2  Never reached\n1")
    code = K.main(["toy", "--folder", str(folder), "--outside", str(tmp_path / "outside")])
    said, record = capsys.readouterr().out, K.read(folder, "first")
    problem = record["problem"]
    assert code == 2 and record["state"] == "failed" and (problem["cell"], problem["number"], problem["title"]) == ("cell-4", "3.1", "This one fails")
    assert (problem["error"], problem["category"], problem["local"]) == ("ValueError", "another error", "first/problem.txt") and "said" not in problem
    assert "It stopped at 3.1 This one fails: ValueError" in said and "GQXW" not in said and "problem.txt" in said
    assert "customer GQXW" in (folder / "first" / "problem.txt").read_text(encoding="utf-8")
    assert (folder / "first" / "toy_stopped.ipynb").is_file() and K.finished(folder, "first", record["binding"]) is None and not (folder / "second").exists()
    assert not any("GQXW" in p.read_text() for p in (tmp_path / "outside").iterdir())
    with pytest.raises(K.KernelError, match="the first and second run is not finished"):
        K.compare(folder)


#: The kinds of errors whose messages were copied once, with a message that names a customer. What an error is called says nothing about its message. The
#: customer is a word that no digest can hold by chance. A number of a few digits would be in some of them.
SECRET = "GQXW"
RAISED = """# 3.1  Something is wrong with a customer
from cascade_workbench import attribution, manifest, reference, replay
kinds = dict(Mismatch=replay.Mismatch, OutOfOrder=replay.OutOfOrder, AttributionError=attribution.AttributionError, OutputError=outputs.OutputError,
             ManifestError=manifest.ManifestError, MissingArtifact=reference.MissingArtifact, AuthenticationError=reference.AuthenticationError)
raise kinds["{0}"]("customer GQXW subscribed")"""


@pytest.mark.parametrize("kind", ["Mismatch", "OutOfOrder", "AttributionError", "OutputError", "ManifestError", "MissingArtifact", "AuthenticationError"])
def test_the_message_of_no_error_leaves_this_computer(tmp_path, monkeypatch, capsys, kind):
    """What a run says at its end, and everything that is written for a reader outside."""
    folder, to = notebook(tmp_path, monkeypatch, RAISED.format(kind)), tmp_path / "outside"
    assert K.main(["toy", "--folder", str(folder), "--outside", str(to)]) == 2
    said, record = capsys.readouterr().out, json.loads((to / "first_run.json").read_text())
    assert SECRET in why(folder) and record["problem"]["error"] == kind and record["problem"]["category"] == failures.CATEGORIES[kind]
    text = "".join(p.read_text() for p in to.iterdir())
    for part in (SECRET, "subscribed"):
        assert part not in text and part not in said, part


def test_the_facts_on_an_error_leave_and_only_as_the_closed_list_has_them(tmp_path, monkeypatch, capsys):
    """An error with facts, as the replay hangs them on. Some of them are not what they should be, and one names a customer."""
    cell = """# 3.1  With facts
from cascade_workbench import failures, replay
raise failures.attach(replay.Mismatch("customer GQXW 4711"), step="stage3", fold=2, customer="GQXW", fields=[
    dict(field="stage3_raw", values=6400, differing=np.int64(1), largest=np.float64(3.2e-7), limit=1e-9, row=4711),
    dict(field="GQXW 4711", values="4711", differing=-1, largest=float("nan"), limit=None)], outputs=[dict(output="time", problems=1), dict(output="GQXW")])"""
    folder, to = notebook(tmp_path, monkeypatch, cell), tmp_path / "outside"
    assert K.main(["toy", "--folder", str(folder), "--outside", str(to)]) == 2
    problem = json.loads((to / "first_run.json").read_text())["problem"]
    assert problem == dict(
        cell="cell-4", number="3.1", title="With facts", error="Mismatch", category="does not repeat the stored result", step="stage3", fold=2, fields=[
            dict(field="stage3_raw", values=6400, differing=1, largest=1e-6, limit=1e-9), dict(field="unknown", values=None, differing=None, largest=None,
                                                                                               limit=None)], more_fields=0, outputs=[
            dict(output="time", problems=1), dict(output="unknown", problems=None)], more_outputs=0, cells=[], more_cells=0, local="first/problem.txt")
    said = capsys.readouterr().out
    assert ("It stopped at 3.1 With facts: Mismatch, does not repeat the stored result. It was Stage 3 of fold 2. stage3_raw: 1 of 6,400 values differ, by "
            "1e-06 at most where 1e-09 is allowed") in said and "GQXW" not in said
    large = dict(problem, fields=[dict(problem["fields"][0], largest=1e6, limit=0.)])
    assert failures.words(large).endswith("stage3_raw: 1 of 6,400 values differ, by 1,000,000 at most where 0 is allowed. time: not as the inventory has it. "
                                          "unknown: not as the inventory has it")


def test_an_error_whose_kind_nobody_knows_is_not_named(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch, "# 3.1  An odd kind\nraise type('Customer_4711', (Exception, ), {})('x')")
    problem = K.run("toy", folder, "first", say=lambda line: None)["problem"]
    assert problem["error"] == "unknown" and "4711" not in json.dumps(problem) and "Customer_4711" in why(folder)


def test_an_output_that_nobody_registered_stops_its_cell(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch, "# 3.1  A value that nobody registered\nkeep('other', dict(a=1))")
    r = K.run("toy", folder, "first", say=lambda line: None)
    assert r["problem"]["error"] == "OutputError" and r["problem"]["number"] == "3.1" and "'other' is not in the inventory of toy" in why(folder)


def test_a_run_that_lacks_an_output_is_not_finished(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch, cells=(FRAME, TIME))
    r = K.run("toy", folder, "first", say=lambda line: None)
    assert r["state"] == "failed" and "stage: it was not made" in why(folder) and r["problem"]["title"] == "after the last cell"
    assert r["problem"]["outputs"] == [dict(output="unknown", problems=1)], "no cell of this notebook keeps it, so its name is not repeated"


def test_a_kernel_that_dies_and_a_stopped_run_leave_a_record(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch, "# 3.1  The end of the process\nos._exit(3)")
    r = K.run("toy", folder, "first", say=lambda line: None)
    assert (r["state"], r["problem"]["error"], r["problem"]["number"]) == ("stopped", "DeadKernelError", "3.1")
    import upstream_regeneration.vehicle as vehicle

    def stop(client):
        raise KeyboardInterrupt
    monkeypatch.setattr(vehicle, "_run_notebook", stop)
    with pytest.raises(KeyboardInterrupt):
        K.run("toy", folder, "second", say=lambda line: None)
    assert K.read(folder, "second")["state"] == "stopped"


# =========================================================================== going on after an interruption
def test_a_finished_run_is_kept_until_something_it_stands_on_changes(tmp_path, monkeypatch):
    folder, said = notebook(tmp_path, monkeypatch), []
    first = K.run("toy", folder, "first", say=lambda line: None)
    again = K.run("toy", folder, "first", say=said.append)
    assert again == first and "is finished and still valid" in said[0] and len(said) == 1
    monkeypatch.setattr(K, "binding", lambda name, before=(): dict(notebook="another state", code="made up", before=[]))
    third = K.run("toy", folder, "first", say=said.append)
    assert third["kernel"]["began"] != first["kernel"]["began"] and (folder / "first_aside_1" / K.RECORD).is_file()
    assert "something it stands on has changed. It is in first_aside_1" in " ".join(said)


@pytest.mark.parametrize("damage", ["outputs/stage.npz", "outputs/table.json", "toy_executed.ipynb", K.RECORD])
def test_a_finished_run_that_was_touched_counts_no_longer(tmp_path, monkeypatch, damage):
    folder = notebook(tmp_path, monkeypatch)
    r = K.run("toy", folder, "first", say=lambda line: None)
    assert K.finished(folder, "first", r["binding"])
    path = folder / "first" / damage
    path.write_bytes(path.read_bytes().replace(b"toy", b"tay", 1) + b" " if damage == K.RECORD else path.read_bytes()[:-20])
    assert K.finished(folder, "first", r["binding"]) is None


def test_the_two_runs_have_to_be_two(tmp_path, monkeypatch):
    import shutil
    folder = notebook(tmp_path, monkeypatch)
    K.run("toy", folder, "first", say=lambda line: None)
    shutil.copytree(folder / "first", folder / "second")
    with pytest.raises(K.KernelError, match="both records are of one kernel"):
        K.compare(folder)


# =========================================================================== the surroundings of a kernel
def test_a_clean_kernel_has_nothing_of_the_user_and_this_process_keeps_its_settings(tmp_path, monkeypatch):
    startup = tmp_path / "mine.py"
    startup.write_text("LEFT = 1\n")
    monkeypatch.setenv("PYTHONSTARTUP", str(startup))
    monkeypatch.setenv("CASCADE_WORKBENCH_EXPERIMENTS", "/somewhere/else")
    folder, before = notebook(tmp_path, monkeypatch, "# 3.1  What there is\nprint('LEFT' in globals(), 'ADDED' in globals(), Path(os.environ["
                              "'CASCADE_WORKBENCH_EXPERIMENTS']).name)", shows={"3.1": ["print"]}), dict(os.environ)
    r = K.run("toy", folder, "first", before=["ADDED = 1"], say=lambda line: None)
    assert dict(os.environ) == before and r["state"] == "finished"
    saved = nbformat.read(folder / "first" / "toy_executed.ipynb", as_version=4)
    assert "".join(o.text for o in saved.cells[-1].outputs).split() == ["False", "True", "experiments"]
    K.run("toy", folder, "second", before=["ADDED = 1"], say=lambda line: None)
    assert K.compare(folder)["synthetic"], "a run with lines before its first cell is no run on accepted results"


def test_a_folder_inside_the_repository_is_refused(tmp_path, monkeypatch, capsys):
    notebook(tmp_path, monkeypatch)
    from cascade_workbench.history import ExperimentError
    inside = Path(K.__file__).parent / "runs"
    with pytest.raises(ExperimentError, match="inside"):
        K.run("toy", inside, "first")
    assert K.main(["toy", "--folder", str(inside)]) == 3 and "Nothing more was done" in capsys.readouterr().out
    assert not inside.exists()


def test_only_a_difference_between_the_runs_ends_with_1(tmp_path, monkeypatch, capsys):
    """An error of any other kind has a code of its own, so that nobody takes it for two runs that disagree."""
    folder = notebook(tmp_path, monkeypatch)
    for error, code, said in ((ZeroDivisionError("odd"), 3, "ZeroDivisionError: odd"), (KeyboardInterrupt(), 2, "Stopped")):
        with monkeypatch.context() as mp:
            mp.setattr(K, "binding", lambda *a, e=error: (_ for _ in ()).throw(e))
            assert K.main(["toy", "--folder", str(folder)]) == code and said in capsys.readouterr().out
    folder.mkdir(exist_ok=True)
    (folder / "first").mkdir()
    waited, replace = [], os.replace
    monkeypatch.setattr(gate, "sleep", waited.append)
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError("in use")))
    assert K.main(["toy", "--folder", str(folder)]) == 3 and "cannot be moved aside (PermissionError)" in capsys.readouterr().out and len(waited) == 4
    monkeypatch.setattr(os, "replace", replace)
    assert K.main(["toy", "--folder", str(folder), "--only", "first"]) == 0


def test_a_file_that_a_scanner_holds_for_a_moment_is_waited_for(tmp_path, monkeypatch):
    """Windows refuses to move a folder and to replace a file while another program reads it. A virus scanner does that with new files."""
    folder, tried, replace = notebook(tmp_path, monkeypatch), [], os.replace
    (folder / "first").mkdir(parents=True)

    def later(here, there):
        tried.append(Path(there).name)
        if tried.count(tried[-1]) == 1:
            raise PermissionError("a virus scanner reads it")
        replace(here, there)
    monkeypatch.setattr(os, "replace", later)
    monkeypatch.setattr(gate, "sleep", lambda seconds: None)
    assert K.run("toy", folder, "first", say=lambda line: None)["state"] == "finished"
    assert [tried.count(n) for n in ("first_aside_1", K.RECORD)] == [2, 2] and (folder / "first_aside_1").is_dir()


def test_a_notebook_with_outputs_or_without_numbers_is_refused(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch)
    nb = nbformat.read(K.source("toy"), as_version=4)
    nb.cells[1].outputs = [nbformat.v4.new_output("stream", text="old")]
    nbformat.write(nb, K.source("toy"))
    with pytest.raises(K.KernelError, match="toy has saved outputs"):
        K.run("toy", folder, "first", say=lambda line: None)
    with pytest.raises(K.KernelError, match="does not start with its number and title"):
        K.cells(dict(cells=[dict(cell_type="code", id="x", source="1 + 1")]))
    with pytest.raises(K.KernelError, match="the name of an output as a plain text"):
        K.kept_in("keep(name, 1)")
    assert K.kept_in("a = keep('one', keep('two', 1))\nb = other.keep('three')") == ("one", "two")


# =========================================================================== what leaves this computer
def test_two_runs_that_differ_are_told_apart_without_a_value(tmp_path, monkeypatch, capsys):
    """In the second run a table and a printed line name a customer. The comparison says where the runs differ, in how much and how far, and not what stands
    there. What an incomplete run lacks is said in words on this computer alone."""
    other = FRAME.replace('"b"]', '"b" if FIRST else "customer GQXW"]').replace("2.]", "2. if FIRST else 8123.456]")
    folder = notebook(tmp_path, monkeypatch, "# 3.1  A line\nprint('one' if FIRST else 'customer GQXW')", cells=(other, ARRAYS, TIME), shows={
        "3.1": ["print"]})
    both(folder)
    to = tmp_path / "outside"
    assert K.main(["toy", "--folder", str(folder), "--only", "compare", "--outside", str(to)]) == 1
    said, found = capsys.readouterr().out, json.loads((to / "comparison.json").read_text())
    table = found["values"]["outputs"]["table"]
    assert (table["differing"], table["largest"], table["where"]) == (2, 1e4, ["tables/rows/columns/name", "tables/rows/columns/value"])
    assert found["cells_that_differ"] == ["1.2", "3.1"] and "cells that show something else: 1.2 and 3.1" in said
    K.outside(folder, to, dict(found, values=dict(found["values"], incomplete=dict(second=dict(table=["the table rows has the columns GQXW"])))))
    assert json.loads((to / "comparison.json").read_text())["values"]["incomplete"] == {"second": ["table"]}
    text = said + "".join(p.read_text() for p in to.iterdir())
    assert "GQXW" not in text and "8123.4" not in text and "customer GQXW" in str(nbformat.read(folder / "second" / "toy_executed.ipynb", as_version=4))


def test_only_what_the_inventory_names_is_written_for_outside(tmp_path, monkeypatch):
    folder = notebook(tmp_path, monkeypatch)
    both(folder)
    to = tmp_path / "outside"
    names = K.outside(folder, to, K.compare(folder))
    assert sorted(names) == sorted(p.name for p in to.iterdir()) == ["comparison.json", "first_metadata.json", "first_run.json", "second_metadata.json",
                                                                    "second_run.json", "tables.json"]
    tables = json.loads((to / "tables.json").read_text())
    assert list(tables) == ["table"] and list(tables["table"]) == ["rows"], "the arrays and the other tables stay here"
    text = "".join(p.read_text() for p in to.iterdir())
    assert json.dumps(str(tmp_path))[1:-1] not in text and "executable" not in text, "no place on this computer"
    meta = json.loads((to / "first_metadata.json").read_text())
    assert set(meta) == {"began", "ended", "seconds", "peak_memory_mb", "cells"} and "seconds" not in (to / "first_run.json").read_text()
