"""PR 48's arbiter on the rows of the small accepted GLASS run, for the tests and rehearsals of ``stage2``. Synthetic: no value is a result.

PR 48's own code makes it: ``glass_a0.prepare`` filters the rows, the arbiters of GLASS-A0, G-2 and R-1 are fitted on what the filter leaves open, with
their recorders, ``lock_fold`` locks them, and ``decide`` scores the outer rows. The records and the extraction have the form of the tracked ones, and
``stage2.archive`` reads both as it reads those. Two things are smaller: the rules may use four of the bins and six of the score predicates, and
the filter has other floors (``FLOORS``), because with the registered ones it leaves too few rows open here.

``made`` builds it once and keeps it in ``$CASCADE_WORKBENCH_SMALL_RUNS``. ``enter`` installs it beside the small run for the rest of a process, which is how a
notebook kernel gets it."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from types import MappingProxyType, SimpleNamespace as NS
from typing import Any, Dict, Mapping, Tuple

import numpy as np
import pandas as pd

from ..stage2 import archive as Z
from ..stage2 import populations as P
from . import accepted, bench, sealed

FLOORS = dict(precision=.6, npv=.99, effective_recall=.3)
FOLDER = "pr48_g2_extract_20270101_000000"
SHORT = MappingProxyType({"GLASS-A0": "a0", "G-2": "g2", "R-1": "r1"})
#: What the small arbiter asks. R-1 keeps the differences that make it R-1.
SMALL = dict(min_support_pass1=150, min_support_pass2=20, min_union_support_pass1=160, min_union_support_pass2=40, min_precision_not_subscribe=.985,
             min_union_npv_pass1=.985, max_subscriber_leakage_rate=.04, max_pass1_rules=3, max_pass2_rules=3, min_precision_subscribe=.35,
             min_union_precision_pass2=.45)
R1 = dict(min_precision_subscribe=.30, min_support_pass2=15, min_union_precision_pass2=.36, min_union_support_pass2=25, min_pass2_rules=1,
          min_union_npv_pass1=.98)
COLUMNS = ("behav_cold", "behav_hot", "campaign_fresh", "campaign_heavy", "lrprob_low", "lrprob_high", "ebmprob_low", "ebmprob_high", "lr_vote", "disagree")


def config_for(profile: str, overrides=None) -> Tuple[Any, str]:
    """``stage2_dev.config_for`` with the values that suit so few rows."""
    import dataclasses
    config, search = _CONFIG_FOR(profile, overrides)
    small = {k: v for k, v in dict(SMALL, **(R1 if profile == "r1" else {})).items() if k not in (overrides or {})}
    return dataclasses.replace(config, remainder_min_size=60, **small), search


from selective_cascade.corrections.stage2_dev import config_for as _CONFIG_FOR  # noqa: E402  the sealed one, before a test puts the small one in its place


class _Narrow:
    """PR 48's provider of the inner folds, cut to the columns of the small arbiter."""

    def __init__(self, given: Any, X: pd.DataFrame):
        self.given, self.X, self.provenance = given, X, given.provenance

    def __call__(self, X, y, plan):
        return {k: f[list(COLUMNS)] for k, f in self.given(self.X, y, plan).items()}


def build(world: Any, folder: Path) -> None:
    """The records of the three runs as JSON, and the extraction beside them."""
    from corrected_cascade import graph as G
    from selective_cascade import a0 as R, glass_a0 as A
    from selective_cascade.corrections import glass_g1 as G1, glass_g2 as G2, glass_r1 as R1_
    from corrected_cascade import stage2
    from stage2_crossfit.evidence import unproven_selections
    folder.mkdir(parents=True)
    world.graph, lab = G.build("excluded_block"), NS(rows=lambda: world.population)
    tables, rf = accepted._tables(world), dict(stage2.settings().rf_params, n_estimators=40)
    preps = {}
    for k in Z.FOLDS:
        pool, pop = P.pool_of(lab, k)
        fit = tables[k]["fit"]
        prep = A.prepare(k, pool, fit, pop.y.loc[fit.index].to_numpy(), FLOORS)
        wide = prep["X_rem"]
        preps[k] = dict(prep, X_rem=wide[list(COLUMNS)], provider=_Narrow(prep["provider"], wide), pool=pool, registered=R.prep_summary(prep))
    records = {}
    for name, fit_one, generation in (("GLASS-A0", R._fit, None), ("G-2", G2._fit, G2.GenerationRecorder), ("R-1", R1_._fit, R1_.GenerationRecorder)):
        config, _ = config_for(Z.PROFILE[name])
        folds, fits = {}, {}
        for k, prep in preps.items():
            made = generation(k, config.min_union_precision_pass2, config.min_union_support_pass2) if generation else NS(
                __enter__=lambda: None, __exit__=lambda *a: False, report=lambda: None)
            with G1.GateRecorder(k) as gates:
                if generation:
                    with made:
                        glass, evidence, error = fit_one(prep, config, rf, "fold_rf", tables[k]["outer"].index)
                else:
                    glass, evidence, error = fit_one(prep, config, rf, "fold_rf", tables[k]["outer"].index)
            assert glass is not None, f"{name}, fold {k}: {error}"
            assert not unproven_selections(evidence), f"{name}, fold {k}: a search of the fixture had no proof in time"
            outs = A.arbiter_outputs(glass, prep)
            arbiter = dict(rules=outs["rules"], empty_passes=glass.empty_passes(), pass2_refusal=getattr(glass, "pass2_refusal_", None),
                           decisions_sha256=R.array_digest(np.array([R.PATH_CODE[d] for d in outs["decisions"]], np.int8)))
            selections = A.classify_selections(evidence, arbiter["empty_passes"], config.pass1_oof_folds, config.remainder_min_size)
            record = dict(fold=k, prepare=R.prep_summary(prep), evidence=evidence, arbiter=arbiter, seconds=1.)
            if generation:
                record.update(gate_rejections=gates.report()[0], generation=made.report())
            body = json.loads(json.dumps(R.jsonable(record)))
            fits[k] = dict(record=body, content_sha256=_sha(body))
            lock = A.lock_fold(prep, outs, selections)
            whole = dict(lock, prepare=body["prepare"], generation=body.get("generation"), gate_rejections=body.get("gate_rejections"),
                         nodes={R.base_node(k): dict(status="completed", content_sha256=fits[k]["content_sha256"])})
            folds[str(k)] = json.loads(json.dumps(R.jsonable(whole)))
        status = "locked" if all(f["status"] == "locked" for f in folds.values()) else "infeasible"
        locks = dict(status=status, folds=folds)
        kept = {str(k): v for k, v in fits.items()}
        records[name] = dict(name=name, run=f"synthetic_{SHORT[name]}", locks=dict(locks, content_sha256=_sha(locks)), fits=kept,
                             outer=None if name == "G-2" else _outer(folds, status, preps, tables, world), evaluation=None)
    for name, body in records.items():
        (folder / f"{SHORT[name]}.json").write_text(json.dumps(body, sort_keys=True), encoding="utf-8")
    sums = _extract(folder / FOLDER, preps, records)
    (folder / "frontier.json").write_text(json.dumps(_frontier(preps, records, sums), sort_keys=True), encoding="utf-8")


def _outer(folds: Mapping[str, Any], status: str, preps, tables, world: Any) -> Dict[str, Any]:
    """The decisions on the outer rows by PR 48's own function (``a0.outer_actions``), and their streams as its store writes them into a receipt
    (``corrected_cascade.store.NodeStore.complete``). The rows stand as PR 47 sealed them: fold after fold, each in the order of its table. A test holds this
    form against a genuine store and against the tracked record of R-1."""
    from corrected_cascade.store import array_digest
    from selective_cascade import a0 as R
    locks, common = {k: folds[str(k)] for k in preps}, np.concatenate([tables[k]["outer"].index.to_numpy(np.int64) for k in preps])
    data = dict(tables=tables, pop=world.population, pools={k: p["pool"] for k, p in preps.items()}, y={k: p["y"] for k, p in preps.items()})
    arrays, summary = R.outer_actions(data, locks, status, FLOORS, common, {k: p["registered"] for k, p in preps.items()})
    streams = {n: dict(sha256=array_digest(np.asarray(v)), shape=list(np.shape(v)), dtype=np.asarray(v).dtype.str) for n, v in arrays.items()}
    return json.loads(json.dumps(R.jsonable(dict(record=dict(status=status, folds=summary), streams=streams))))


def _extract(folder: Path, preps, records) -> str:
    """The extraction in the form of ``glass_g2.extract``, and the digest of its list of files."""
    from selective_cascade import glass_a0 as A
    folder.mkdir()
    for k, prep in preps.items():
        X, y, fit = prep["X_rem"], np.asarray(prep["y_rem"]).astype(np.int8), prep["fit"].loc[prep["X_rem"].index]
        ids = records["GLASS-A0"]["fits"][str(k)]["record"]["evidence"]["remainder"]["index"]
        np.savez(folder / f"fold{k}.npz", rows=np.asarray(X.index, np.int64), X=X.to_numpy().astype(np.int8), y=y, columns=np.array(list(X), dtype=str),
                 pass2_commit2=np.isin(X.index, ids).astype(np.int8), ebm_p=fit[A.EBM_P].to_numpy(float), lr_p=fit[A.LR_P].to_numpy(float),
                 fitting_rows=np.int64(len(prep["y"])), fitting_subscribers=np.int64(prep["y"].sum()),
                 filter_honest=np.asarray(prep["filter"]["honest"], np.int8))
    first = dict(run_id="synthetic_a0", a0_locks=records["GLASS-A0"]["locks"]["content_sha256"])
    (folder / Z.SUMMARY).write_text(json.dumps(dict(kind=Z.KIND, estimator_fits=0, commit2=first, folds={str(k): dict(k=k) for k in preps})), encoding="utf-8")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(folder.iterdir())]
    (folder / Z.SUMS).write_text("\n".join(lines) + "\n", encoding="ascii")
    return hashlib.sha256((folder / Z.SUMS).read_bytes()).hexdigest()


def _frontier(preps, records, sums: str) -> Dict[str, Any]:
    """The data of PR 48's frontier figure for these rows, by its own functions, and its replay of R-1 on the rows of GLASS-A0."""
    from selective_cascade.corrections import pass2_frontier as F, stage2_dev as D
    asked = dict(F.R1, f_min=R1["min_precision_subscribe"], s_min=R1["min_support_pass2"], p_union=R1["min_union_precision_pass2"],
                 s_union=R1["min_union_support_pass2"])
    folds, replayed = [], {}
    for k, prep in preps.items():
        X, y = prep["X_rem"], np.asarray(prep["y_rem"]).astype(int)
        left = np.isin(X.index, records["GLASS-A0"]["fits"][str(k)]["record"]["evidence"]["remainder"]["index"])
        lang = F.Language(list(X))
        p = F.Population(X.to_numpy(bool)[left], y[left].astype(bool), int(y.sum()), lang)
        best = p.solve(**asked)
        allowed = [dict(definition=lang.name(i), depth=int(lang.depth[i]), support=int(p.sup[i]), subscribers=int(p.tp[i])) for i in p.admissible(**asked)]
        said = lambda b: dict(status=b["status"], rows=b["rows"], subscribers=b["subscribers"])
        found = dict(said(best), rules=[r["definition"] for r in best["rules"]])
        loose = [dict(said(p.solve(**dict(asked, p_union=v))), p_union=v, s_union=asked["s_union"]) for v in (.55, .45, .36, .3)]
        whole = F.Population(X.to_numpy(bool), y.astype(bool), int(y.sum()), lang).solve(**asked)
        levels = []
        for name in ("GLASS-A0", "R-1"):
            c = records[name]["fits"][str(k)]["record"]["evidence"]["counts"]["pass1"]
            rows, lost = c["routed_rows"], c["routed_positives"]
            levels.append(dict(level=name, pass1_rows=rows, npv=None, pass1_npv=(rows - lost) / rows if rows else None, union_npv=None))
        stricter = p.solve(**dict(asked, p_union=SMALL["min_union_precision_pass2"], s_union=SMALL["min_union_support_pass2"]))["status"]
        folds.append(dict(fold=k, pass2_rows=p.n, pass2_subscribers=p.P, rules=allowed, loose=loose, pass1=levels, registered=stricter, r1=found,
                          no_pass1=said(whole), best_at_75=None, null=None))
        saved, D.config_for = D.config_for, config_for
        try:
            again = D.replay_pass2(dict(X=X, y=y, pass2=left), "r1", solve=True)
        finally:
            D.config_for = saved
        c, s = again["candidates"], again["selection"] or {}
        replayed[str(k)] = [int((c.depth == 2).sum()), int((c.depth == 3).sum()), int(c.eligible.sum()), int(s.get("union_rows") or 0),
                            int(s.get("union_subscribers") or 0)]
    return dict(kind="pr48_step4a_r1_frontier_figure", fits=0, extract=dict(folder=FOLDER, sums_sha256=sums), frontier_sha256="synthetic", folds=folds,
                asked=dict(asked), replayed=replayed)


def _sha(body: Any) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


# =========================================================================== using it
def made(root: Path) -> Path:
    """The folder of the arbiter for the small run in ``root``, built once for that very run and each state of the code behind both."""
    from corrected_cascade import graph as G
    from upstream_regeneration.records import file_sha256_lf
    from .. import manifest as M
    from .. import steps as T
    code = (*(f"cascade_workbench/tests/{n}.py" for n in ("workshop", "accepted", "bench")), "selective_cascade/glass_a0.py",
            *(f"selective_cascade/corrections/{n}.py" for n in ("glass_g2", "glass_r1", "pass2_frontier")))
    of, world = {f: file_sha256_lf(M.BANK / f) for f in code}, accepted.opened(Path(root))
    kept = Path(os.environ.get(sealed.KEPT_ENV) or Path(root).parent)
    said = dict(code=T.code(), environment=G.environment(), tests=of, run=world.source.seal["content_sha256"])
    folder = kept / f"arbiter_{G.digest(said)[:16]}"
    if not (folder / "FINISHED").is_file():
        part = kept / f"{folder.name}_{os.getpid()}"
        shutil.rmtree(part, ignore_errors=True)
        build(world, part)
        (part / "FINISHED").write_text("synthetic\n", encoding="utf-8")
        try:
            part.rename(folder)
        except OSError:                                              # another process was quicker
            assert (folder / "FINISHED").is_file()
    return folder


def opened(folder: Path) -> Z.Archive:
    """The records in a folder, read as ``Archive.tracked`` reads those of the repository."""
    front, runs = json.loads((folder / "frontier.json").read_text(encoding="utf-8")), {}
    for name, short in SHORT.items():
        b = json.loads((folder / f"{short}.json").read_text(encoding="utf-8"))
        runs[name] = Z.Sealed(name, b["run"], b["locks"], {int(k): v for k, v in b["fits"].items()}, b["outer"], b["evaluation"])
    registered = dict(folder=FOLDER, sums=front["extract"]["sums_sha256"], frontier=front["frontier_sha256"])
    return Z.Archive(runs, registered, synthetic=True, frontier=front, replayed={int(k): tuple(v) for k, v in front["replayed"].items()}, floors=FLOORS)


def install(mp: Any, folder: Path) -> Z.Archive:
    """Put the small arbiter where ``stage2`` looks for PR 48's, and tell it which bins the small router reads."""
    from selective_cascade.corrections import stage2_dev as D
    mp.setattr(P, "READS", MappingProxyType({bench.narrow_class(accepted.BINS): accepted.BINS}))
    mp.setattr(D, "config_for", config_for)
    mp.setattr(Z.Archive, "tracked", classmethod(lambda cls: opened(folder)))
    mp.setenv(Z.PLACE, str(folder / FOLDER))
    return opened(folder)


def enter(root: os.PathLike) -> Any:
    """The small run and the small arbiter for the rest of the process, for a notebook kernel."""
    import pytest
    folder, world = made(Path(root)), accepted.enter(root)
    install(pytest.MonkeyPatch(), folder)
    return world
