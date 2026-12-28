"""The ``experiment`` commands: the same experiments as in Python, with the same specifications, codes, results and refusals.

Each command goes through ``main`` as a typed line does, on the small sealed OPAQUE run (``sealed``). The worker's code runs in this process."""
from __future__ import annotations

import json
import re
import shlex

import pytest

from cascade_workbench import __main__ as CLI
from cascade_workbench import experiments as X
from cascade_workbench import history as H
from cascade_workbench import steps as T
from cascade_workbench.configuration import ConfigurationError, WorkbenchConfig

from . import bench, sealed

CHANGE = ["--set", "stage4.class_cuts=[0.3, 0.4]", "--fold", "0"]
#: A call as it is written in Python. None may be left in what a terminal shows.
PYTHON = re.compile(r"\b(run|review|evaluate|result|compare|agreement|stage|preview|describe)\(|fresh=|confirm=|WorkbenchConfig")


@pytest.fixture
def terminal(opaque_run, tmp_path, monkeypatch, capsys):
    """``terminal(words)``: what a command prints, after a check of its exit code. ``terminal.lab`` is the same folder from Python."""
    real = X.Experiments

    def lab(folder, store=None):
        out = real(folder, store=store or opaque_run.root, basis=opaque_run.basis)
        out.start = bench.inline
        return out
    monkeypatch.setattr(X, "Experiments", lab)
    monkeypatch.setenv(H.ROOT_ENV, str(tmp_path / "lab"))

    def typed(*words, code=0):
        words = [*shlex.split(words[0]), *words[1:]]
        assert CLI.main(["experiment", *words]) == code, capsys.readouterr()
        typed.said = said = capsys.readouterr()
        text = said.out + said.err
        assert not PYTHON.search(text), PYTHON.search(text)
        return text
    with sealed.in_place(opaque_run):
        typed.lab = lab(tmp_path / "lab")
        yield typed


def suggested(text: str) -> list:
    """The command line that a review says to start with, as it is typed."""
    return shlex.split(re.search(r"To start: experiment (.*)", text)[1])


def test_a_session_from_the_review_to_the_counts(terminal):
    review = terminal("review", "opaque", *CHANGE)
    words = suggested(review)
    assert words == ["run", "opaque", *CHANGE], "no fit, so no code"
    said = terminal(*words)
    assert "[1/2] class_cut.fold0: started" in said and re.search(r"attempt \S+: completed", said)
    x = terminal.lab.experiment(WorkbenchConfig.reference("opaque").override(stage4=dict(class_cuts=[.3, .4])), fold=0)
    a, = x.attempts()
    assert a.start["front_end"] == "terminal" and json.loads(terminal("result", "opaque", *CHANGE, "--json")) == json.loads(json.dumps(x.result().data))
    for spec in (a.id, a.id[-6:]):
        assert json.loads(terminal("show", spec, "--json"))["attempt"] == a.id
    assert json.loads(terminal("result", a.id, "--json")) == json.loads(json.dumps(x.result().data)), "an attempt stands for its experiment"
    four = terminal("result", a.id, "--stage", "4")
    assert re.search(r"stage4\.fold0 +sealed", four) and re.search(r"class_cut\.fold0 +done", four) and a.id in terminal("list")
    assert "both experiments have to be evaluated" in terminal("compare", a.id)
    assert "entered in the history as number" in terminal("evaluate", a.id)
    assert json.loads(terminal("compare", a.id, "--json"))["measures"]["0"] and json.loads(terminal("counts", "--json"))["counts"]["opaque"]["K"] == 1
    assert "Nothing is left to run" in terminal("review", a.id)


def test_fits_need_the_code_of_the_review(terminal, tmp_path):
    change = ["opaque", "--set", "stage3.max_depth=4", "--set", "stage3.n_estimators=30", "--context", "outer_0"]
    said = terminal("run", *change, code=1)
    assert said.startswith("refused: this would make 25 XGBoost fits. Nothing was run. experiment review opaque --set stage3.max_depth=4")
    words = suggested(terminal("review", *change, "--out", str(tmp_path / "review.json")))
    code = json.loads((tmp_path / "review.json").read_text())["confirmation"]
    assert words == ["run", *change, "--confirm", code] and terminal.lab.folder.attempts() == []
    terminal("run", *change, "--stage", "3", "--confirm", code, code=1)
    assert terminal.lab.folder.attempts() == [], "the code stands for all stages, and not for this one alone"
    assert "completed" in terminal(*words)
    assert "never overwritten" in terminal("review", *change, "--out", str(tmp_path / "review.json"), code=1)


def test_a_file_of_results_stays_out_of_the_protected_places(terminal, tmp_path):
    """``--out`` writes an experiment's results too. It is refused before anything runs."""
    from cascade_workbench import manifest as M
    lab = terminal.lab
    for folder, what in ((M.BANK / "documentation", "the repository"), (lab.stores.root, "an artifact store"), (lab.folder.path, "experiment folder")):
        said = terminal("run opaque:balanced --fold 0", "--out", str(folder / "result.json"), code=1)
        assert said.startswith("refused: ") and what in said and not (folder / "result.json").exists()
    assert "the folder does not exist, so nothing was run" in terminal("run opaque:balanced --fold 0", "--out", str(tmp_path / "gone" / "result.json"), code=1)
    assert lab.folder.attempts() == [] and terminal("counts", "--out", str(tmp_path / "counts.json")) and (tmp_path / "counts.json").is_file()


def test_a_file_that_cannot_be_written_is_said_after_the_result(terminal, tmp_path):
    """A full disk or a missing right shows itself only then. Nobody needs a traceback for it."""
    name = "x" * 300 + ".json"                                       # no file system here takes such a name
    assert "stopped: the result above was not written to a file: " in terminal("list", "--out", str(tmp_path / name), code=1)
    with pytest.raises(ConfigurationError, match="cannot be written: "):
        WorkbenchConfig.reference("opaque").export(tmp_path / name)


def test_the_agreement_of_a_block_that_was_scored_again(terminal):
    again = ["opaque", "--context", "outer_0", "--again", "scores"]
    assert "nothing was refitted or scored again yet" in terminal("agreement", *again, code=1)
    terminal("run", *again, "--json")
    done = json.loads(terminal.said.out)
    assert done["state"] == H.COMPLETED and done["attempt"] in terminal.said.err, "what it says on the way does not get into the JSON"
    assert "an exact repetition" in terminal("agreement", *again)


def test_exit_codes_say_what_happened(terminal, monkeypatch, tmp_path):
    assert "refused" in terminal("show nobody", code=1) and "Did you mean" in terminal("review opaque --set stage3.max_dept=4", code=1)
    assert "Leave the other options out" in terminal("review 20270104-101500-3f9a1c --fold 0", code=1)
    monkeypatch.setattr(T.Steps, "_policy", lambda self, k: 1 / 0)
    assert "failed. policy.fold0: " in terminal("run opaque:balanced --fold 0", code=1)
    a, = terminal.lab.folder.attempts()
    assert a.state == H.FAILED and "It is not tried again on its own" in terminal("run opaque:balanced --fold 0", code=1)
    monkeypatch.setattr(T.Steps, "_policy", lambda self, k: (_ for _ in ()).throw(KeyboardInterrupt))
    terminal("run opaque:conservative --fold 0", code=130)
    assert [a.state for a in terminal.lab.folder.attempts()] == [H.FAILED, H.INTERRUPTED]
    (tmp_path / "empty").mkdir()
    assert "is missing" in terminal("run opaque:aggressive --fold 0", "--store", str(tmp_path / "empty"), code=2) and len(
        terminal.lab.folder.attempts()) == 2, "an empty store is found before an attempt exists"
