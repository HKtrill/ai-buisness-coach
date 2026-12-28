"""How an experiment is confirmed, run, stopped, resumed, reused and counted, on synthetic rows (``bench``).

Most of it runs Stage 1 or the features of one context, because these questions do not depend on which model is fitted. ``worker`` tests start
real worker processes. The others run the worker's code in this process, which ``bench.inline`` explains. ``test_training`` runs whole folds."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from cascade_workbench import __main__ as CLI
from cascade_workbench import environment as V
from cascade_workbench import experiments as X
from cascade_workbench import history as H
from cascade_workbench import manifest as M
from cascade_workbench import planning as PL
from cascade_workbench import steps as T
from cascade_workbench.configuration import WorkbenchConfig
from cascade_workbench.experiments import Unconfirmed
from cascade_workbench.history import ExperimentError
from corrected_cascade import execution as EX
from corrected_cascade import graph as G

from . import bench

AT = dict(context="pair_0_1")                                        # the smallest pool of the bench


def files(folder) -> list:
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file() and not p.name.endswith(".lock"))


def go(x, stage=None, **how):
    """Review and run it with the code of the review."""
    code = x.review(stage, **how).data["confirmation"]
    return x.run(stage, confirm=code, say=lambda line: None, **how)


@pytest.fixture
def lab(tmp_path):
    return bench.lab(tmp_path / "lab")


@pytest.fixture
def x(lab):
    return lab.experiment(bench.small("opaque"), **AT)


@pytest.fixture
def dry(monkeypatch):
    """Steps that learn nothing and leave three numbers, each time others. That is enough to see what runs, counts, is confirmed and is refused."""
    import itertools
    import numpy as np
    from cascade_workbench import results
    made = itertools.count()
    monkeypatch.setattr(T.Steps, "run", lambda self, name: ({}, dict(rows=np.arange(3), made=np.full(3, next(made))), {}))
    monkeypatch.setattr(results, "facts", lambda receipt: {})


def quiet(line):
    """For ``say``."""


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Stage 1 of one context, run by a real worker process."""
    lab = bench.lab(tmp_path_factory.mktemp("ran") / "lab", worker=True)
    x = lab.experiment(bench.small("opaque"), **AT)
    said = []
    report = x.run(1, confirm=x.review(1).data["confirmation"], say=said.append)
    return lab, x, report, said


# =========================================================================== looking never fits, runs or writes
def test_everything_but_run_and_evaluate_only_reads(ran):
    lab, x, *_ = ran
    before = files(lab.folder.path)
    with EX.Meter() as meter, mock.patch.object(lab, "start", side_effect=AssertionError("a worker was started")):
        x.review(), x.review(3), x.review(fresh=True), x.work(), x.stage(1), x.stage(3), x.result(), x.load("pair_0_1.mlp", "oof_proba")
        lab.list(), lab.counts(), lab.attempt(x.attempts()[0].id), lab.open(x.attempts()[0].id).review(), x.config.preview(fold=0)
    assert not {k for k in meter.calls if k.endswith("_fits") or k in ("forests", "cbc_solves", "cuts", "calibration_maps")}
    assert files(lab.folder.path) == before


def test_a_review_shows_what_the_brief_asks_for(x):
    r = x.review()
    for words in ("four_stage", "stage1.width = 8", "in pair_0_1", "refit in", "13 neural network fits, 222 random forest fits and 25 XGBoost fits",
                  "Destination", str(x.lab.folder.path), "One context gives Stage 1 to 3 diagnostics", "confirm=", x.specification):
        assert words in r.text, words
    said = " ".join(r.text.split())                                  # every effective setting of what is fitted, with the changed ones marked
    assert "Stage 1 n_layers 2, width* 8, activation relu" in said and "Stage 3 weighting selected, n_estimators* 30" in said and "Stage 4 proposals" not in said
    d = r.data
    assert d["specification"]["sha256"] == x.specification and d["settings"]["stage1"]["width"] == 8 and d["stage2_contract"]["decides"] == "registered"
    assert {"population", "code", "environment", "seeds", "contexts", "work", "stage2_contract", "experiment", "stage3_choice"} <= set(d["specification"])


def test_a_review_says_whether_the_environment_is_the_recorded_one(lab, x, monkeypatch):
    """Before a fit, because the result can differ. A review without a fit says nothing about it."""
    recorded = V.reference()
    here = dict(V.current(), **{k: recorded[k] for k in ("python", "os", "platform")}, packages=dict(recorded["packages"], **{
        n: "1.0" for n in recorded["not_recorded"]}))
    monkeypatch.setattr(V, "current", lambda: here)
    said = lambda *stage: " ".join(x.review(*stage).text.split())
    assert "Environment the recorded one" in said() and "Environment" not in said("features")
    here["packages"]["xgboost"] = "3.0.0"
    assert f"not the recorded one, so the fits can differ from PR 47's: xgboost 3.0.0 instead of {recorded['packages']['xgboost']}" in said()
    glass = X.Experiments(lab.folder.path.parent / "real").experiment(WorkbenchConfig.reference("glass"), context="outer_0", again="stage2")
    monkeypatch.setattr(PL, "solver", lambda: "0" * 64)
    assert "another CBC solver" in glass._environment(glass.work()), "the rule search has one more thing that has to be the same"


# =========================================================================== confirmation
def test_a_fit_needs_the_code_of_its_own_review(lab, x):
    code = x.review().data["confirmation"]
    other = lab.experiment(bench.small("opaque", stage3=dict(max_depth=2)), **AT)
    for call in (lambda: x.run(), lambda: x.run(1), lambda: x.run(confirm="0" * 12), lambda: x.run(1, confirm=code), lambda: x.run(fresh=True, confirm=code),
                 lambda: other.run(confirm=code), lambda: x.run(confirm=other.review().data["confirmation"])):
        with pytest.raises(Unconfirmed, match="Nothing was run|Nothing\nwas run"):
            call()
    assert files(lab.folder.path) == [H.MARKER], "a refused run leaves no attempt and no entry"


@pytest.mark.parametrize("moved", ("code", "packages", "rows", "settings"))
def test_a_code_dies_with_what_it_was_given_for(x, moved, monkeypatch):
    code = x.review(1).data["confirmation"]
    if moved == "code":
        monkeypatch.setattr(T, "code", lambda now=T.code(): dict(now, workbench="0" * 64))
    elif moved == "packages":
        monkeypatch.setattr(G, "environment", lambda now=G.environment(): dict(now, python="3.0.0"))
    elif moved == "rows":
        with bench.changed(row=1):
            x.lab._population = None
            x.lab.rows()
    else:
        x = x.lab.experiment(bench.small("opaque", stage1=dict(alpha=.01)), **AT)
    with pytest.raises(Unconfirmed, match="has changed, or another stage was asked for"):
        x.run(1, confirm=code)


def test_steps_without_a_fit_need_no_code(lab, x):
    r = x.review("features")
    assert r.data["fits"] == {} and r.data["confirmation"] is None and "To start: run(stage='features')" in r.text
    assert x.run("features", say=lambda line: None).data["state"] == H.COMPLETED


def test_what_is_left_after_an_interruption_keeps_its_code(lab, x, monkeypatch):
    """The code stands for the fits that were shown, so it also covers a part of them."""
    code, real = x.review().data["confirmation"], T.Steps.run

    def stops(self, name):
        if name.endswith("rf_crossfit"):
            raise KeyboardInterrupt
        return real(self, name)
    monkeypatch.setattr(T.Steps, "run", stops)
    with pytest.raises(KeyboardInterrupt):
        x.run(confirm=code, say=lambda line: None)
    left = x.review()
    assert left.data["confirmation"] != code and "pair_0_1.mlp" not in left.data["todo"]
    monkeypatch.setattr(T.Steps, "run", real)
    report = x.run(confirm=code, say=lambda line: None)
    assert report.data["state"] == H.COMPLETED and report.data["tally"]["fits"] == dict(rf_forests=222, xgb_fits=25)


def test_a_code_confirms_each_of_its_fits_once(lab, x, dry):
    code = x.review(1).data["confirmation"]
    x.run(1, confirm=code, say=quiet)
    made = x.work().found["pair_0_1.mlp"]
    (made.store.node_dir("pair_0_1.mlp") / "outputs" / "streams.npz").write_bytes(b"lost")
    with pytest.raises(Unconfirmed):
        x.run(1, confirm=code, say=quiet)                            # it was given for these fits, and they were made
    again = x.review(1, fresh=True).data["confirmation"]
    assert code != x.review(1).data["confirmation"] != again
    x.run(1, confirm=again, fresh=True, say=quiet)
    with pytest.raises(Unconfirmed):
        x.run(1, confirm=again, fresh=True, say=quiet)
    assert [a.state for a in lab.folder.attempts()] == [H.COMPLETED] * 2


def _until(monkeypatch, *steps):
    """A run that is stopped at the first of these steps, the next one at the second, and so on. After that nothing stops."""
    real, left = T.Steps.run, list(steps)

    def run(self, name):
        if left and name.endswith(left[0]):
            left.pop(0)
            raise KeyboardInterrupt
        return real(self, name)
    monkeypatch.setattr(T.Steps, "run", run)


def _stopped(x, code):
    with pytest.raises(KeyboardInterrupt):
        x.run(confirm=code, say=quiet)


def _spoil(x, step):
    made = x.work().found[step]
    (made.store.node_dir(step) / "outputs" / "streams.npz").write_bytes(b"damaged")
    return made


def test_a_code_dies_with_the_results_that_the_reviewed_fits_would_read(lab, x, dry):
    """The specification and the fits stay the same. Only the Stage 1 that is reused is another one, which somebody else has made since."""
    go(x, 1)
    y = lab.experiment(bench.small("opaque", stage3=dict(max_depth=2)), **AT)
    before, parent = y.review().data, y.work().found["pair_0_1.mlp"].receipt
    go(x, 1, fresh=True)
    now = y.review().data
    assert y.work().found["pair_0_1.mlp"].receipt != parent
    assert (now["specification"], now["fits"], now["todo"]) == (before["specification"], before["fits"], before["todo"])
    assert now["confirmation"] != before["confirmation"]
    with pytest.raises(Unconfirmed, match="a result to be reused has changed"):
        y.run(confirm=before["confirmation"], say=quiet)
    assert y.attempts() == [], "a refused run leaves no attempt"
    assert y.run(confirm=now["confirmation"], say=quiet).data["state"] == H.COMPLETED


def test_a_code_survives_every_interruption_as_long_as_its_results_are_there(lab, x, dry, monkeypatch):
    """What the confirmed runs made themselves may be read by the rest. Whoever repeats a shared step meanwhile changes nothing."""
    go(x, 1)
    y = lab.experiment(bench.small("opaque", stage3=dict(max_depth=2)), **AT)
    code, parent = y.review().data["confirmation"], y.work().found["pair_0_1.mlp"].receipt
    _until(monkeypatch, "rf_router", "xgb_producer")
    _stopped(y, code)
    go(x, 1, fresh=True)
    _stopped(y, code)
    assert y.run(confirm=code, say=quiet).data["state"] == H.COMPLETED
    assert y.work().found["pair_0_1.mlp"].receipt == parent and [a.state for a in y.attempts()] == [H.INTERRUPTED] * 2 + [H.COMPLETED]
    made = [n for a in y.attempts() for n in (r["node"] for r in a.finished().values())]
    assert len(made) == len(set(made)), "every step ran once"


@pytest.mark.parametrize("lost", ("a reused fit", "a reused table", "a fit of its own"))
def test_after_an_interruption_a_code_does_not_cover_other_upstream_results(lab, x, dry, monkeypatch, lost):
    """The rest would have the same fits as before. But a result it reads was lost, and another one would take its place."""
    go(x, 1)
    y = lab.experiment(bench.small("opaque", stage3=dict(max_depth=2)), **AT)
    code = y.review().data["confirmation"]
    _until(monkeypatch, "xgb_lock")
    _stopped(y, code)
    if lost == "a reused fit":
        go(x, 1, fresh=True)                                         # of the same contract, with the same number of fits
        _spoil(y, "pair_0_1.mlp")
    elif lost == "a reused table":
        _spoil(y, "pair_0_1.pool")                                   # it is made without a fit, so no fit is added
    else:
        _spoil(y, "pair_0_1.rf_router")
        z = lab.experiment(bench.small("opaque", stage3=dict(max_depth=1)), **AT)
        go(z, 2)
    left, attempts = y.review().data, len(y.attempts())
    with pytest.raises(Unconfirmed, match="Nothing was run"):
        y.run(confirm=code, say=quiet)
    assert left["fits"] and left["confirmation"] != code and len(y.attempts()) == attempts
    assert y.run(confirm=left["confirmation"], say=quiet).data["state"] == H.COMPLETED, "after another look it goes on"


def test_what_another_code_has_made_needs_another_look(lab, x, dry, monkeypatch):
    """Stage 1 was confirmed and run on its own in between. The first code stood for a Stage 1 that it would have made itself."""
    code = x.review().data["confirmation"]
    _until(monkeypatch, "mlp")
    _stopped(x, code)
    go(x, 1)
    with pytest.raises(Unconfirmed, match="pair_0_1.mlp is not the result this code was given for"):
        x.run(confirm=code, say=quiet)
    assert go(x).data["state"] == H.COMPLETED


def test_a_result_that_was_lost_since_the_review_is_not_fitted_again_unasked(x):
    """The review said that Stage 1 would be reused. Now it would have to be fitted, and nobody confirmed that."""
    go(x, 1)
    code = x.review().data["confirmation"]
    out = x.work().found["pair_0_1.mlp"].store.node_dir("pair_0_1.mlp") / "outputs" / "streams.npz"
    out.write_bytes(b"damaged")
    with pytest.raises(Unconfirmed, match="a result to be reused has changed"):
        x.run(confirm=code)
    assert "pair_0_1.mlp" in x.review().data["todo"]


# =========================================================================== one specification for the same request
def test_the_same_request_has_the_same_specification_wherever_it_comes_from(lab, x, tmp_path, monkeypatch):
    config = bench.small("opaque")
    named = config.override(stage1=dict(alpha=.01)).override(stage1=dict(alpha=config.values("stage1")["alpha"]), name="mine", note="why")
    exported = config.export(tmp_path / "trial.json")
    elsewhere = bench.lab(tmp_path / "other lab")
    elsewhere.front_end = "notebook"
    same = [lab.experiment(named, **AT), lab.experiment(WorkbenchConfig.load(exported), "context", **AT), elsewhere.experiment(config, **AT)]
    assert {e.specification for e in same} == {x.specification}
    monkeypatch.setattr(X, "Experiments", lambda folder, store=None: bench.lab(folder))
    out = tmp_path / "review.json"
    assert CLI.main(["experiment", "review", str(exported), "--context", AT["context"], "--stage", "1", "--folder", str(tmp_path / "terminal"), "--out",
                     str(out)]) == 0
    told = json.loads(out.read_text())
    assert told["specification"]["sha256"] == x.specification
    assert told["confirmation"] == x.review(1).data["confirmation"], "so a review in one place confirms the run in another"
    others = [lab.experiment(config, context="outer_0"), lab.experiment(config, fold=0), lab.experiment(bench.small("opaque", stage1=dict(alpha=.01)), **AT),
              lab.experiment(bench.small("glass"), **AT)]
    assert len({e.specification for e in (x, *others)}) == 5
    for zero in (np.int64(0), 0.):                                   # from a loop over an array, for example. The records say 0
        e = lab.experiment(config, fold=zero)
        assert e.specification == others[1].specification and type(e.request["fold"]) is int


def test_no_part_of_a_specification_is_left_out_of_its_digest(x):
    """``content_digest`` ignores a few names at the top level of a record, seeds, code and environment among them. A specification needs them all."""
    said = {k: v for k, v in x.blueprint.specification.items() if k != "sha256"}
    for key in said:
        assert G.digest(dict(said, **{key: "other"})) != x.specification, key
    plan = x.plan.specification()
    for key in plan:
        if key not in ("plan_sha256", "completed_by_an_attempt"):
            assert PL.plan_digest(dict({k: v for k, v in plan.items() if k not in ("plan_sha256", "completed_by_an_attempt")}, **{key: "x"})) != plan[
                "plan_sha256"], key


# =========================================================================== the worker process
def test_worker_has_the_registered_settings_and_the_chosen_configuration(ran):
    lab, x, report, said = ran
    a = x.attempts()[0]
    kept = a.store.read("worker")
    now = kept["process"]
    assert (now["settings"]["native_threads"], now["settings"]["parallel_jobs"], now["settings"]["hash_seed_zero"]) == (1, 1, True)
    assert now["pid"] != os.getpid() and V.setting_problems(now) == [] and now["packages"] == V.current()["packages"]
    assert kept["settings"]["provider"] == T.PROVIDER and kept["gate"] is None
    stage = x.load("pair_0_1.mlp")
    assert stage.model.net_.coefs_[0].shape[1] == 8, "the width of the configuration, and not the registered 16"
    assert report.data["tally"]["fits"] == dict(mlp_fits=13) and report.data["state"] == H.COMPLETED
    assert any("pair_0_1.mlp: started, 13 fits" in s for s in said) and any("done in" in s for s in said)
    told = [json.loads(line) for line in (a.path / "worker.log").read_text().splitlines() if line.startswith("{")]
    assert [e["fits"] for e in told if e["event"] == "progress"] == [dict(mlp_fits=n) for n in range(1, 14)], "every fit, although PR 47 is silent"
    assert not list(a.path.rglob("*.partial"))
    bench.evidence("workers", started_from="this test", **{k: now[k] for k in ("python", "packages", "settings", "machine")}, provider=kept["settings"][
        "provider"])


def test_worker_and_this_process_compute_the_same(ran, lab):
    """The inline mode of these tests is no other implementation."""
    import numpy as np
    x = lab.experiment(bench.small("opaque"), **AT)
    go(x, 1)
    assert np.array_equal(x.load("pair_0_1.mlp", "oof_proba"), ran[1].load("pair_0_1.mlp", "oof_proba"))


FAULTS = dict(
    configuration="the worker read another configuration than the one that was confirmed",
    rows="the worker's own specification is not the confirmed one", caps="does not have the registered execution settings",
    seed="does not have the registered execution settings", code="code differs from the run being resumed",
    packages="the worker runs in another environment than the one the experiment was planned in: packages differ")


@pytest.mark.parametrize("fault", FAULTS)
def test_worker_refuses_to_start_with_anything_else(tmp_path, fault, monkeypatch):
    """What it was given and what it loads itself must agree. There is no other configuration, row, package or setting to fall back to."""
    lab = bench.lab(tmp_path / "lab", worker=True)
    x, real, env = lab.experiment(bench.small("opaque"), **AT), X.start_worker, V.worker_env

    def start(path, hear):
        if fault == "configuration":
            (path / "configuration.json").write_text(json.dumps(WorkbenchConfig.reference("opaque").to_dict()))
        if fault in ("code", "packages"):
            plan = next(path.glob("c3_*")) / "plan.json"
            body = json.loads(plan.read_text())
            if fault == "code":
                body["code"]["files_sha256_lf"][T.CODE[0]] = "0" * 64
            else:
                body["environment"]["packages"]["xgboost"] = "3.0.0"
            text = json.dumps(body, indent=1, sort_keys=True).encode()
            plan.write_bytes(text)
            plan.with_name("plan.json.sha256").write_text(hashlib.sha256(text).hexdigest() + "\n")
        change = dict(rows={bench.CHANGE_ENV: json.dumps(dict(row=1))}, caps=dict(OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"), seed=dict(
            PYTHONHASHSEED="1")).get(fault, {})
        monkeypatch.setattr(V, "worker_env", lambda: {**env(), **change})
        return real(path, hear)
    lab.start = start
    report = x.run("features", say=lambda line: None)
    assert report.data["state"] == H.FAILED and FAULTS[fault] in report.data["end"]["reason"], report.data["end"]
    assert report.data["steps"] == {}, "no step ran"


def _wait(ready, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ready():
            return
        time.sleep(.1)
    raise AssertionError("waited too long")


def _alive(pid: int) -> bool:
    import psutil
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _stage1_runs(attempt) -> bool:
    log = attempt.path / "worker.log"
    return log.is_file() and '"started", "step": "pair_0_1.mlp"' in log.read_text(errors="replace")


@pytest.mark.parametrize("how", ("interrupted", "crashed"))
def test_worker_that_is_stopped_leaves_what_it_finished_and_the_next_run_goes_on(tmp_path, how):
    """The interruption comes where Ctrl+C or a notebook's stop button puts it: in the wait of ``start_worker``. The crash is a killed worker."""
    import psutil
    lab = bench.lab(tmp_path / "lab", worker=True)
    x = lab.experiment(bench.small("opaque", stage1=dict(max_epochs=150, patience=149, width=64)), **AT)   # long enough to be caught
    code, stopped = x.review(1).data["confirmation"], {}

    def hear(event):
        stopped.setdefault("first", lab.folder.attempts()[0])
        if event["event"] == "progress" and "pid" not in stopped:    # its first network is trained
            stopped["pid"] = stopped["first"].store.read("worker")["process"]["pid"]
            if how == "interrupted":
                raise KeyboardInterrupt
            psutil.Process(stopped["pid"]).kill()
    lab.start = lambda path, told: X.start_worker(path, lambda e: (told(e), hear(e)))
    if how == "interrupted":
        with pytest.raises(KeyboardInterrupt):
            x.run(1, confirm=code, say=lambda line: None)
    else:
        report = x.run(1, confirm=code, say=lambda line: None)
        assert report.data["state"] == H.FAILED and "crash" in report.data["end"]["reason"] and "worker.log" in report.data["end"]["reason"]
    _wait(lambda: not _alive(stopped["pid"]), 20)
    first = x.attempts()[0]
    assert first.state == (H.INTERRUPTED if how == "interrupted" else H.FAILED)
    assert [r["node"] for r in first.finished().values()] == ["pair_0_1.pool"], "the step that was running has no result"
    lab.start = X.start_worker
    report = x.run(1, confirm=code, say=lambda line: None)           # the same code: these are the fits it was given for
    second = x.attempts()[1]
    assert (second.start["continues"], second.start["execution"]) == (first.id, first.id) and report.data["state"] == H.COMPLETED
    assert [r["node"] for r in second.finished().values()] == ["pair_0_1.mlp"] and second.tally() == dict(
        fits=dict(mlp_fits=13), unfinished={}, reused=dict(experiments=1))
    lost, c = first.tally()["unfinished"]["mlp_fits"], lab.folder.counts()["opaque"]
    assert 1 <= lost < 13 and (c["attempts"], c["executions"], c["resumed_executions"], c["repeated"]) == (2, 1, 1, 0)
    assert (c["fits"], c["unfinished_fits"]) == (dict(mlp_fits=13 + lost), dict(mlp_fits=lost)), "what was trained and thrown away was trained too"
    assert f"{lost} neural network led to no result" in lab.attempt(first.id).text


@pytest.mark.parametrize("when", ("while it is created", "twice"))
def test_worker_never_goes_on_after_its_attempt_was_closed(tmp_path, when, monkeypatch):
    """Ctrl+C can come before anybody holds the new process, and again while it is being ended."""
    lab, made = bench.lab(tmp_path / "lab", worker=True), []
    x = lab.experiment(bench.small("opaque", stage1=dict(max_epochs=150, patience=149, width=64)), **AT)
    popen, terminate = subprocess.Popen, EX.terminate

    def create(command, *a, **how):
        process = popen(command, *a, **how)
        if "steps.main()" in str(command):                           # the worker, and not Git
            made.append(process)
            if when == "while it is created":
                raise KeyboardInterrupt
        return process

    def end(job, **how):
        if when == "twice" and len(made) < 2:
            made.append("interrupted once more")
            raise KeyboardInterrupt
        return terminate(job, **how)

    def hear(event):
        raise KeyboardInterrupt
    code = x.review(1).data["confirmation"]
    monkeypatch.setattr(X.subprocess, "Popen", create)
    monkeypatch.setattr(EX, "terminate", end)
    lab.start = lambda path, told: X.start_worker(path, hear)
    with pytest.raises(KeyboardInterrupt):
        x.run(1, confirm=code, say=quiet)
    _wait(lambda: made[0].poll() is not None, 120)                   # it first has to load what it needs to see that
    a, = lab.folder.attempts()
    assert a.state == H.INTERRUPTED and "pair_0_1.mlp" not in {r["node"] for r in a.finished().values()}
    with pytest.raises(H.ExperimentError, match="has ended"):
        T.work(a.path, quiet)                                        # and nobody starts it again by hand


UNGUARDED = """
import sys
from cascade_workbench.tests import bench
print("top of the script")
lab = bench.lab(sys.argv[1], worker=True)
x = lab.experiment(bench.small("opaque", **CHANGE), context="pair_0_1")
x.run(1, confirm=x.review(1).data["confirmation"])
print("end of the script")
"""


def test_worker_never_imports_the_script_that_started_it(tmp_path):
    """``multiprocessing`` would on Windows: it runs a script without a main guard again in every process it starts."""
    script = tmp_path / "unguarded.py"
    script.write_text(UNGUARDED.replace("**CHANGE", ""))
    done = subprocess.run([sys.executable, str(script), str(tmp_path / "lab")], cwd=M.BANK, env=dict(os.environ, PYTHONPATH=str(M.BANK)),
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.count("top of the script") == done.stdout.count("end of the script") == 1
    assert bench.lab(tmp_path / "lab").folder.attempts()[0].state == H.COMPLETED


def test_worker_ends_with_the_process_that_started_it(tmp_path):
    """A closed console, a killed kernel or a crash of the caller must not leave a fit behind that nobody can see."""
    import psutil
    script = tmp_path / "caller.py"
    script.write_text(UNGUARDED.replace("**CHANGE", "stage1=dict(max_epochs=199, patience=198, width=256)"))
    caller = subprocess.Popen([sys.executable, str(script), str(tmp_path / "lab")], cwd=M.BANK, env=dict(os.environ, PYTHONPATH=str(M.BANK)),
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lab = bench.lab(tmp_path / "watch" / "lab")
    lab.folder.path = tmp_path / "lab"
    lab.folder.attempts_at, lab.folder.history_at = tmp_path / "lab" / "attempts", tmp_path / "lab" / "history"
    _wait(lambda: lab.folder.attempts() and _stage1_runs(lab.folder.attempts()[0]), 120)
    a = lab.folder.attempts()[0]
    pid = a.store.read("worker")["process"]["pid"]
    assert a.state == H.RUNNING and _alive(pid)
    psutil.Process(caller.pid).kill()
    caller.wait(20)
    _wait(lambda: not _alive(pid), 30)
    assert a.state == H.INTERRUPTED and a.end is None and lab.folder.counts()["opaque"]["interrupted"] == 1


def test_a_worker_knows_when_nobody_waits_for_it(tmp_path):
    """On Windows its parent is Python's launcher and not the process that asked for it. So that process itself is looked at. Without psutil only the
    closed attempt says it."""
    import psutil
    closed, me, nobody, born = tmp_path / "end.json", os.getpid(), 999_999_999, psutil.Process().create_time()
    assert not any(T._gone(me, b, closed, tool, True) for b, tool in ((born, psutil), (None, psutil), (born, None)))
    assert T._gone(me, born - 100, closed, psutil, True), "another process has got the same number since"
    assert T._gone(nobody, born, closed, psutil, True) and T._gone(nobody, None, closed, psutil, True)
    assert not T._gone(nobody, born, closed, None, True), "without psutil a caller that was killed cannot be missed there, and no text may promise it"
    assert not T._gone(os.getppid(), born, closed, psutil, False) and T._gone(nobody, born, closed, None, False)
    closed.write_text("{}")
    assert all(T._gone(me, born, closed, tool, windows) for tool in (psutil, None) for windows in (True, False))


def test_a_review_says_if_a_killed_caller_would_leave_its_worker_behind(x, monkeypatch):
    assert not T.unwatched() and X.UNWATCHED not in x.review().data["notes"], "psutil is here, or this is not Windows"
    monkeypatch.setattr(T, "unwatched", lambda: True)
    assert X.UNWATCHED in x.review().data["notes"] and "its worker goes on until its last step is done" in " ".join(x.review().text.split())


KERNEL = """
from cascade_workbench.tests import bench
from cascade_workbench import history as H
lab = bench.lab({folder!r}, worker=True)
x = lab.experiment(bench.small("opaque", stage1=dict(max_epochs={epochs}, patience={epochs} - 1, width={width})), context="pair_0_1")
"""


@pytest.fixture(scope="module")
def kernel():
    """A real Jupyter kernel in this environment, as a notebook starts one."""
    from jupyter_client.manager import KernelManager
    km = KernelManager()
    km.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    km.start_kernel(cwd=str(M.BANK), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    kc = km.client()
    kc.start_channels()
    kc.wait_for_ready(timeout=120)
    yield km, kc
    kc.stop_channels()
    km.shutdown_kernel(now=True)


def _cell(kc, code, timeout=300, meanwhile=None):
    """Run a cell. What it printed, what it showed as its value, and the error it ended with."""
    import queue
    sent, printed, shown, error, end = kc.execute(textwrap.dedent(code)), [], "", "", time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            m = kc.get_iopub_msg(timeout=1)
        except queue.Empty:
            if meanwhile:
                meanwhile()
            continue
        if m["parent_header"].get("msg_id") != sent:
            continue
        kind, c = m["msg_type"], m["content"]
        if kind == "stream":
            printed.append(c["text"])
        elif kind == "execute_result":
            shown = c["data"]["text/plain"]
        elif kind == "error":
            error = c["ename"]
        elif kind == "status" and c["execution_state"] == "idle":
            return "".join(printed), shown, error
        if meanwhile:
            meanwhile()
    raise AssertionError("the cell did not end")


def test_worker_started_from_a_notebook_kernel(kernel, tmp_path):
    _, kc = kernel
    _cell(kc, KERNEL.format(folder=str(tmp_path / "lab"), epochs=6, width=8))
    _, shown, _ = _cell(kc, "x.review(1)")
    assert "Review of OPAQUE small" in shown and "confirm=" in shown, "a cell shows a view as it is, without print"
    _, _, error = _cell(kc, "x.run(1)")
    assert error == "Unconfirmed"
    printed, shown, error = _cell(kc, 'x.run(1, confirm=x.review(1).data["confirmation"])')
    assert not error and "pair_0_1.mlp: done in" in printed and "completed" in shown
    _, shown, _ = _cell(kc, "x.stage(1)")                            # another cell, later
    assert "pair_0_1.mlp" in shown and "13 neural network" in shown
    a = bench.lab(tmp_path / "lab").folder.attempts()[0]
    assert a.start["front_end"] == "notebook" and a.store.read("worker")["process"]["settings"]["hash_seed_zero"]


def test_worker_is_stopped_by_the_interrupt_of_a_notebook_kernel(kernel, tmp_path):
    km, kc = kernel
    _cell(kc, KERNEL.format(folder=str(tmp_path / "lab"), epochs=199, width=256))
    folder, sent = tmp_path / "lab" / "attempts", []

    def stop():
        if not sent and any('"started", "step": "pair_0_1.mlp"' in p.read_text(errors="replace") for p in folder.glob("*/worker.log")):
            sent.append(True)
            km.interrupt_kernel()
    _, _, error = _cell(kc, 'x.run(1, confirm=x.review(1).data["confirmation"])', meanwhile=stop)
    assert sent and error == "KeyboardInterrupt"
    a = bench.lab(tmp_path / "lab").folder.attempts()[0]
    assert a.state == H.INTERRUPTED and a.end["reason"].startswith("stopped by the user")
    _wait(lambda: not _alive(a.store.read("worker")["process"]["pid"]), 20)
    printed, _, error = _cell(kc, "print(x.review(1).data['todo'])")
    assert not error and "pair_0_1.mlp" in printed and "pool" not in printed, "the kernel lives on, and the finished step counts"


# =========================================================================== stages, reuse and refusal
def test_stages_run_one_at_a_time_and_name_what_they_lack(lab, x):
    with pytest.raises(ExperimentError, match="Stage 3 reads results of Stage 1 and Stage 2 that nobody has made yet"):
        go(x, 3)
    assert "run() would refuse" in x.review(3).text and lab.folder.attempts() == []
    first = go(x, 1)
    assert list(first.data["steps"]) == ["pair_0_1.mlp", "pair_0_1.pool"], "features come along with the stage that reads them"
    with pytest.raises(ExperimentError, match="reads results of Stage 2 that nobody has made yet: pair_0_1.rf_crossfit"):
        go(x, 3)
    said = []
    x.run(1, say=said.append)
    assert said == ["nothing is left to run"] and len(lab.folder.attempts()) == 1, "asking again for what is there runs nothing"
    c = lab.folder.counts()["opaque"]
    assert (c["attempts"], c["executions"], c["resumed_executions"], c["repeated"]) == (1, 1, 0, 0)


def test_a_repeated_attempt_fits_again_and_what_was_made_before_it_no_longer_fits_together(lab):
    x = lab.experiment(bench.small("opaque"), **AT)
    go(x, 1), go(x, "features")
    before = x.work().found["pair_0_1.mlp"]
    again = go(x, 1, fresh=True)
    assert again.data["tally"]["fits"] == dict(mlp_fits=13) and again.data["start"]["continues"] is None
    now = x.work().found["pair_0_1.mlp"]
    assert now.source == again.data["attempt"] != before.source and now.receipt != before.receipt and now.contract == before.contract
    c = lab.folder.counts()["opaque"]
    assert (c["configurations"], c["specifications"], c["repeated"], c["executions"], c["fits"]) == (1, 1, 1, 2, dict(mlp_fits=26))
    old = lab.open(before.source)                                    # an earlier execution can still be looked at and continued
    assert old.work().found["pair_0_1.mlp"].source == before.source
    pool = x.work().found["pair_0_1.pool"]
    go(x, "features", fresh=True)                                    # a new parent: what was learned from the old one is refused
    left = x.review(1)
    assert left.data["todo"] == ["pair_0_1.mlp"] and "what they were made from was computed again since" in left.text
    assert x.work().found["pair_0_1.pool"].receipt != pool.receipt


def test_whoever_repeats_a_shared_step_takes_nothing_away_from_another_experiment(lab, x, dry):
    go(x, 1)
    other = lab.experiment(bench.small("opaque", stage3=dict(max_depth=2)), **AT)
    go(other)                                                        # its Stage 1 is the one that x has made
    before = {n: r.receipt for n, r in other.work().found.items()}
    go(x, 1, fresh=True)
    now = other.work()
    assert now.todo == () and {n: r.receipt for n, r in now.found.items()} == before, "it stays on the results it was built on"
    assert lab.open(other.attempts()[0].id).work().todo == ()
    third = lab.experiment(bench.small("opaque", stage3=dict(max_depth=2), policy=dict(family="coverage", coverage=.8, ordering="margin")), **AT)
    assert third.work().todo == (), "a new experiment takes the complete older set, and not the newest single step"


def test_a_complete_older_set_is_used_before_a_part_of_a_newer_one(lab, x, dry):
    go(x)
    x.run("features", fresh=True, say=quiet)                         # a repeated run that got no further than this
    other = lab.experiment(bench.small("opaque", stage3=dict(max_depth=2)), **AT)
    assert {T.group(n) for n in other.review().data["todo"]} == {"stage3", "scores"}
    assert {T.group(n) for n in x.review().data["todo"]} == {"stage1", "stage2", "stage3", "scores"}, "for the repeated experiment itself it counts"


def test_an_opened_experiment_shows_and_continues_what_it_has_started(lab, x, dry):
    go(x, 1)
    old = lab.open(x.attempts()[0].id)
    again = go(old, 1, fresh=True).data["attempt"]
    assert old.work().found["pair_0_1.mlp"].source == again
    assert go(old, 2).data["start"]["continues"] == again and lab.folder.counts()["opaque"]["executions"] == 2


def test_a_review_of_the_evaluation_says_how_to_score(lab, dry):
    x = lab.experiment(bench.small("opaque"), context="outer_0")
    go(x)
    said = x.review("evaluation").text
    assert "To score it: evaluate()" in said and "run(" not in said and x.work().todo == ()


def test_the_same_settings_give_the_same_contract_whatever_else_was_changed(lab):
    """A result is reused where nothing it reads differs, also between the reference and a changed configuration, whose settings are built by
    another function. What differs is what a plan on the sealed run would refit."""
    changes = dict(glass=dict(stage1=dict(C=.5), stage2=dict(max_pass2_rules=12), stage3=dict(max_bins=64)),
                   opaque=dict(stage1=dict(alpha=.01), stage2=dict(min_samples_leaf=20), stage3=dict(max_depth=4)))
    for arm, each in changes.items():
        reference, at = WorkbenchConfig.reference(arm), dict(context="outer_0")
        same = lab.experiment(reference, **at).blueprint.digests
        for stage, change in each.items():
            changed = reference.override(**{stage: change})
            other, plan = lab.experiment(changed, **at).blueprint.digests, PL.resolve(changed, **at)
            refitted = {n for n, a in {**plan.nodes, **plan.requests}.items() if a != PL.KEEP}
            assert {n for n in same if same[n] != other[n]} == {*refitted, T.EVALUATION}, (arm, stage)


def test_another_experiment_reuses_what_is_the_same_and_says_why_the_rest_is_not(lab, x):
    go(x, 1)
    other = lab.experiment(bench.small("opaque", stage3=dict(max_depth=2)), **AT)
    assert other.specification != x.specification and "pair_0_1.mlp" in other.work().found, "Stage 1 does not read a Stage 3 setting"
    moved = lab.experiment(bench.small("opaque", stage1=dict(alpha=.01)), **AT)
    r = moved.review(1)
    assert r.data["todo"] == ["pair_0_1.mlp"] and "Stage 1: earlier results do not count here, because a setting they were made with differs" in r.text
    with mock.patch.object(G, "environment", lambda now=G.environment(): dict(now, python="3.0.0")):
        r = lab.experiment(bench.small("opaque"), **AT).review(1)
        assert r.data["todo"] == ["pair_0_1.pool", "pair_0_1.mlp"] and "Python or a package changed" in r.text
    with mock.patch.object(T, "code", lambda now=T.code(): dict(now, workbench="0" * 64)):
        assert "the workbench code changed" in lab.experiment(bench.small("opaque"), **AT).review(1).text


def test_a_result_that_was_altered_is_named_refused_and_made_again(lab, x):
    go(x, 1)
    made = x.work().found["pair_0_1.mlp"]
    out = made.store.node_dir("pair_0_1.mlp") / "outputs" / "stage.joblib"
    out.write_bytes(out.read_bytes()[:-1] + b"x")
    r = x.review(1)
    assert r.data["todo"] == ["pair_0_1.mlp"] and "does not count, because it was damaged" in r.text and "computed again since" not in r.text
    with pytest.raises(ExperimentError, match="did not run yet"):
        x.load("pair_0_1.mlp")
    assert go(x, 1).data["tally"] == dict(fits=dict(mlp_fits=13), unfinished={}, reused=dict(experiments=1))
    assert out.read_bytes().endswith(b"x"), "the damaged file stays as evidence"


def test_a_step_that_failed_for_its_own_reason_is_not_tried_again_by_itself(lab):
    """PR 47 repeats what crashed or was interrupted. A router that was not accepted, or an estimator that raised, stays as it ended."""
    x = lab.experiment(bench.small("opaque", stage2=dict(min_band_support_pass1=100_000)), **AT)
    report = go(x, 2)
    assert report.data["state"] == H.FAILED and "not accepted" in report.data["end"]["reason"]
    assert report.data["steps"].keys() == {"pair_0_1.pool"}, "a router that is not accepted is no result"
    lost = report.data["tally"]["unfinished"]
    assert lost == report.data["tally"]["fits"] and lost.keys() == {"rf_forests"} and lost["rf_forests"] > 0, "its fits were made, and they count"
    with pytest.raises(ExperimentError, match="It is not tried again on its own"):
        go(x, 2)
    assert "failed before" in x.review(2).text and x.stage(2).data["steps"][0]["state"] == "failed"
    go(x, 1)                                                         # another stage does not depend on it
    assert go(x, 2, fresh=True).data["state"] == H.FAILED            # asked for, it is repeated, and counted
    c = lab.folder.counts()["opaque"]
    assert (c["failed"], c["repeated"], c["K"]) == (2, 1, 0) and c["configurations"] == 1
    assert c["unfinished_fits"] == dict(rf_forests=2 * lost["rf_forests"]) and c["fits"]["rf_forests"] == 2 * lost["rf_forests"]


def _stops(monkeypatch, where, how):
    """The step that ends with ``where`` raises ``how`` until the returned list is emptied."""
    real, on = T.Steps.run, [True]

    def run(self, name):
        if on and name.endswith(where):
            raise how
        return real(self, name)
    monkeypatch.setattr(T.Steps, "run", run)
    return on


def test_a_failed_step_can_be_tried_again_without_losing_what_was_finished(lab, x, dry, monkeypatch):
    full = _stops(monkeypatch, "xgb_producer", OSError(28, "No space left on device"))
    code = x.review().data["confirmation"]
    first = x.run(confirm=code, say=quiet)
    assert first.data["state"] == H.FAILED and "No space left" in first.data["end"]["reason"] and "pair_0_1.xgb_lock" in first.data["steps"]
    with pytest.raises(ExperimentError, match="ask for it with retry=True"):
        x.run(confirm=code, say=quiet)
    r = x.review(retry=True)
    assert "would refuse" in x.review().text and "To start: run(retry=True, confirm=" in r.text and "pair_0_1.xgb_lock" not in r.data["todo"]
    full.clear()
    second = x.run(confirm=code, retry=True, say=quiet)              # these fits were confirmed and never finished
    c = lab.folder.counts()["opaque"]
    assert second.data["state"] == H.COMPLETED and not first.data["steps"].keys() & second.data["steps"].keys() and x.work().todo == ()
    assert (c["failed"], c["executions"], c["resumed_executions"], c["repeated"]) == (1, 1, 1, 0)


def test_an_interrupted_repeated_run_goes_on_without_fresh(lab, x, dry, monkeypatch):
    go(x)
    stop = _stops(monkeypatch, "rf_router", KeyboardInterrupt())
    code = x.review(fresh=True).data["confirmation"]
    with pytest.raises(KeyboardInterrupt):
        x.run(confirm=code, fresh=True, say=quiet)
    stop.clear()
    r = x.review()
    assert "pair_0_1.rf_crossfit" not in r.data["todo"] and "pair_0_1.rf_router" in r.data["todo"] and "this repeated run makes its own" in r.text
    assert x.run(confirm=code, say=quiet).data["state"] == H.COMPLETED and x.work().todo == ()
    c = lab.folder.counts()["opaque"]
    assert (c["executions"], c["repeated"], c["resumed_executions"], c["attempts"]) == (2, 1, 1, 3)


# =========================================================================== running twice at the same time
def test_the_same_experiment_does_not_run_twice_at_once_and_others_do(tmp_path):
    lab = bench.lab(tmp_path / "lab")
    x, y = (lab.experiment(bench.small("opaque", **c), **AT) for c in ({}, dict(stage1=dict(alpha=.01))))
    seen = {}

    def start(path, hear):                                           # while the first runs, others are asked for
        if not seen:
            seen["state"] = lab.folder.attempts()[0].state
            seen["counts"] = lab.folder.counts()["opaque"]["running"]
            seen["warned"] = ["runs now. pair_0_1.xgb_lock reads a clock" in " ".join(y.review(s).text.split()) for s in (None, 1)]
            with pytest.raises(ExperimentError, match="runs this experiment now"):
                x.run("features", say=lambda line: None)
            seen["other"] = y.run("features", say=lambda line: None).data["state"]
            seen["repeated"] = x.run("features", fresh=True, say=lambda line: None).data["state"]
        return bench.inline(path, hear)
    lab.start = start
    assert x.run("features", say=lambda line: None).data["state"] == H.COMPLETED
    assert seen == dict(state=H.RUNNING, counts=1, warned=[True, False], other=H.COMPLETED, repeated=H.COMPLETED)
    assert "reads a clock" not in y.review().text
    c = lab.folder.counts()["opaque"]
    assert (c["attempts"], c["repeated"], c["executions"], c["running"], c["completed"]) == (3, 1, 3, 0, 3)


def test_two_that_start_at_the_same_moment_do_not_both_run(lab, x, monkeypatch):
    """The other one starts, and even ends, after this one has looked and before it has entered itself."""
    other, given = lab.experiment(x.config, **AT), x._given

    def meanwhile(work):
        found = given(work)
        other.run("features", say=lambda line: None)
        return found
    monkeypatch.setattr(x, "_given", meanwhile)
    with pytest.raises(ExperimentError, match="started in the meantime. Nothing was run"):
        go(x, "features")
    a, = lab.folder.attempts()
    assert a.state == H.COMPLETED and len(lab.folder.entries()) == 2, "one attempt with its start and its end, and no trace of the other"
    monkeypatch.undo()
    lab.start = bench.inline
    assert x.review("features").data["todo"] == []


def test_fits_that_were_not_planned_are_named_wherever_the_attempt_is_shown(lab, x, monkeypatch):
    """The preview and the run have to agree. If they ever do not, nobody has to look for it."""
    go(x, "features")
    owed, said = T.Blueprint.expected, []
    monkeypatch.setattr(T.Blueprint, "expected", lambda b, n: {k: (low + 1, high + 1) for k, (low, high) in owed(b, n).items()})
    done = x.run(1, confirm=x.review(1).data["confirmation"], say=said.append)
    (kind, made), = done.data["tally"]["fits"].items()
    assert f"NOT AS PLANNED: {AT['context']}.mlp made {made} {X.STEP_FITS[kind]} fits, and its plan said {made + 1} to {made + 1}" in done.text
    assert any("NOT AS PLANNED" in line for line in said) and "NOT AS PLANNED" in lab.attempt(done.data["attempt"]).text


# =========================================================================== what is not offered
def test_what_cannot_be_run_is_refused_with_the_reason(lab, tmp_path):
    config = bench.small("opaque")
    for how, why in ((dict(scope="full_population"), "fits no full-population model"), (dict(context="full"), "fits no full-population model")):
        with pytest.raises(ExperimentError, match=why):
            lab.experiment(config, **how)
    with pytest.raises(ExperimentError, match="historical record"):
        lab.experiment(WorkbenchConfig.profile("glass", "legacy"))
    with pytest.raises(ExperimentError, match="no results on synthetic rows"):
        lab.experiment(WorkbenchConfig.preserved("R-1"))
    for wrong in ("opaque", config.to_dict()):
        with pytest.raises(ExperimentError, match="needs a configuration, and this is a (str|dict). Make one"):
            lab.experiment(wrong, **AT)
    x = lab.experiment(config, **AT)
    whole = lab.experiment(config, fold=0)
    assert whole.review(4).text != whole.review().text and "needs a complete fold" not in whole.review(4).text
    for call in (x.review, x.run, x.stage):
        for stage in (4, "policy"):
            with pytest.raises(ExperimentError, match="needs a complete fold, and this experiment is the one context pair_0_1"):
                call(stage)
    with pytest.raises(ExperimentError, match="context = 'outer_9': Stage 1 has no step there. This experiment has pair_0_1"):
        x.stage(1, "outer_9")
    for stage in ("stage5", 0, True, "evaluation "):
        with pytest.raises(ExperimentError, match="unknown"):
            x.review(stage)
    with pytest.raises(ExperimentError, match="evaluate\\(\\) scores an experiment"):
        x.run("evaluation")
    with pytest.raises(ExperimentError, match="scores rows that Stage 4 learns from, and no outer row"):
        x.evaluate()
    real = X.Experiments(tmp_path / "real")
    design = real.experiment(WorkbenchConfig.preserved("R-1"), fold=0)
    assert "Plan for GLASS pr48.R-1, replay of fold 0" in design.review().text
    for call in (design.run, design.evaluate, design.agreement, lambda: design.stage(1)):
        with pytest.raises(ExperimentError):
            call()
    reference = real.experiment(WorkbenchConfig.reference("glass"), fold=0)
    assert reference.review().data["todo"] == [] and "PR 47 evaluated the reference" in reference.result().text
    with pytest.raises(ExperimentError, match="PR 47 evaluated this configuration"):
        reference.evaluate()
    assert real.folder.attempts() == [] and real.folder.entries() == []


def test_missing_sealed_results_are_named_before_an_attempt_exists(tmp_path):
    """With an empty store: nothing is started, and nothing else is computed instead."""
    store = tmp_path / "store"
    store.mkdir()
    lab = X.Experiments(tmp_path / "lab", store=store)
    x = lab.experiment(WorkbenchConfig.reference("opaque").override(stage3=dict(max_depth=4)), fold=0)
    with pytest.raises(X.MissingResults, match="does not have the sealed results this run reads.*is missing"):
        x.run(confirm=x.review().data["confirmation"], say=lambda line: None)
    assert lab.folder.attempts() == [] and lab.folder.entries() == []
