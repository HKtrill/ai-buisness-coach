"""PR 48 Step 4A: the development notebook's helpers (``selective_cascade.corrections.stage2_dev``), on synthetic
extracts; no fit of the bank data."""
import dataclasses
import hashlib
import json

import numpy as np
import pytest

from glass_pipeline.glass_router.core.config import GlassRouterConfig
from selective_cascade import contract as K
from selective_cascade.corrections import glass_g2 as G2
from selective_cascade.corrections import stage2_dev as D
from selective_cascade.corrections.test_glass_g2 import _frame


def test_historical_profiles_are_the_original_notebooks():
    p = D.historical_profiles()
    leg, rec = p["legacy"], p["recommended"]
    assert (leg["min_precision_subscribe"], leg["max_recall_subscribe"], leg["min_support_pass2"]) == (.2, .35, 25)
    assert leg["pass2_population"] == "full" and leg["max_union_leakage_rate_pass1"] == .14
    assert (rec["min_precision_subscribe"], rec["max_recall_subscribe"], rec["min_support_pass2"]) == (.3, .25, 50)
    assert rec["pass2_population"] == "oof_remainder" and leg["max_complexity"] == rec["max_complexity"] == 3


def test_profiles_mean_what_they_say():
    cfgs = {p: D.config_for(p) for p in D.PROFILES}
    assert cfgs["glass_a0"][0] == cfgs["g2"][0] and (cfgs["glass_a0"][1], cfgs["g2"][1]) == ("pr47", "g2")
    assert cfgs["glass_a0"][0].min_union_precision_pass2 == .33 and cfgs["pr47_corrected"][0].min_union_precision_pass2 == .3
    assert cfgs["legacy"][0].min_union_precision_pass2 is None
    custom, rule = D.config_for("custom", dict(min_pass2_rules=1))
    assert rule == "g2" and custom.min_pass2_rules == 1 and cfgs["g2"][0].min_pass2_rules == 2
    with pytest.raises(K.ContractError, match="custom profile only"):
        D.config_for("g2", dict(min_pass2_rules=1))


def test_every_field_says_what_a_change_needs():
    fields = {f.name for f in dataclasses.fields(GlassRouterConfig)}
    assert fields <= set(D.REQUIRES)
    t = D.parameter_table()
    assert t.loc["min_precision_subscribe", "differs"]                    # recommended: 0.30
    c = D.parameter_table(("pr47_corrected", "glass_a0", "g2"))
    assert c.loc["min_union_precision_pass2", "differs"] and not c.loc["min_precision_subscribe", "differs"]
    assert t.loc["pass2_depth2_rule", "g2"].startswith("per-rule") and t.loc["pass2_depth2_rule", "glass_a0"].startswith("structure")
    assert "re-solved" in t.loc["min_pass2_rules", "a change needs"]
    assert "regenerated" in t.loc["min_precision_subscribe", "a change needs"]


def _extract(tmp_path, **frame):
    folder = tmp_path / "pr48_g2_extract_test"
    folder.mkdir(parents=True)
    X, y = _frame(**frame)
    p2 = np.random.default_rng(0).random(len(y)) < .9
    for k in range(5):
        np.savez(folder / f"fold{k}.npz", rows=np.asarray(X.index, np.int64), X=X.to_numpy().astype(np.int8),
                 y=y.astype(np.int8), columns=np.array(list(X.columns)), pass2_commit2=p2.astype(np.int8),
                 ebm_p=np.linspace(.05, .09, len(y)), lr_p=np.linspace(.04, .1, len(y)), fitting_rows=np.int64(5000),
                 fitting_subscribers=np.int64(600), filter_honest=np.r_[np.full(1500, -1), np.ones(3500)].astype(np.int8))
    summary = dict(kind="pr48_g2_extract", estimator_fits=0, folds={str(k): dict(k=k) for k in range(5)})
    (folder / "extract.json").write_text(json.dumps(summary), encoding="utf-8")
    sums = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}" for p in sorted(folder.iterdir())]
    (folder / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="ascii")
    return folder


def test_replay_regenerates_pass2_without_fits_and_compares_the_profiles(tmp_path):
    ex = D.load_extract(_extract(tmp_path))
    pops = D.populations(ex)
    assert list(pops.index) == [0, 1, 2, 3, 4] and (pops["pass2_rows"] < pops["remainder_rows"]).all()
    f = ex["folds"][0]
    a0, g2 = D.replay_pass2(f, "glass_a0"), D.replay_pass2(f, "g2")
    assert a0["estimator_fits"] == g2["estimator_fits"] == 0 and a0["depth2"] == "pr47" and g2["depth2"] == "g2"
    c0, c2 = a0["candidates"], g2["candidates"]
    assert len(c0) and (c0["eligible"] == ~(c0["fails_precision"] | c0["fails_recall"])).all()
    assert (c0["fails_precision"] & c0["fails_recall"]).sum() >= .9 * len(c0)            # mostly broad rules
    assert len(c2) and c2["eligible"].all()
    adm = {r["definition"] for r in G2.admissible_depth2(f["X"].loc[f["pass2"]], f["y"][f["pass2"]],
                                                         D.config_for("g2")[0], g2["recall_scale"])["rules"]}
    assert set(c2.loc[c2["depth"] == 2, "definition"]) <= adm                 # the beam keeps admissible rules only
    leg = D.replay_pass2(f, "legacy")                         # legacy: Pass 2 on the whole arbiter population
    assert leg["pass2_population"] == "full" and leg["pass2_rows"] == len(f["X"]) and leg["recall_scale"] == 1.0
    assert a0["pass2_population"] == "oof_remainder" and a0["pass2_rows"] == int(f["pass2"].sum())
    assert leg["depth2"] == "pr47" and len(leg["candidates"])
    assert (leg["candidates"]["eligible"] == ~(leg["candidates"]["fails_precision"] | leg["candidates"]["fails_recall"])).all()
    assert D.g1_candidates(ex).empty


def test_replay_reports_a_proven_infeasible_pass2_selection(tmp_path):
    ex = D.load_extract(_extract(tmp_path, n=800, planted=.02, base=.02))
    out = D.replay_pass2(ex["folds"][0], "g2", solve=True)
    assert out["candidates"].empty and out["selection"]["status"] == "proven infeasible"
    assert "min_rules = 2" in out["selection"]["message"]


def test_a_changed_extract_file_is_refused(tmp_path):
    folder = _extract(tmp_path)
    (folder / "fold2.npz").write_bytes((folder / "fold2.npz").read_bytes() + b"x")
    with pytest.raises(K.ContractError, match="does not match"):
        D.load_extract(folder)


def test_experimental_execution_needs_confirmation_and_an_outside_ledger(tmp_path):
    with pytest.raises(K.ContractError, match="outside the repository"):
        D.Ledger(K.BANK / "research_logs" / "ledger.jsonl")
    led = D.Ledger(tmp_path / "ledger.jsonl")
    with pytest.raises(K.ContractError, match="confirm="):
        D.run_experiment("g2", ledger=led)
    assert led.entries() == []
    led.append(event="note")
    assert led.entries()[0]["role"].startswith("development evidence")


def test_the_r1_profile_is_r1s_registered_configuration_and_replays(tmp_path):
    """``r1``: GLASS-A0's arbiter with R-1's two thresholds and its Pass 2 search; replayed (zero fits) on a small
    extract, its eligible candidates are admissible rules of the exhaustive frontier."""
    from selective_cascade.corrections import glass_r1 as R1
    from selective_cascade.corrections import pass2_frontier as F
    from selective_cascade.corrections.test_pass2_frontier import SMALL, _small_extract
    a0, _ = D.config_for("glass_a0")
    r1, rule = D.config_for("r1")
    assert rule == "r1" and r1 == R1.r1_config(a0) and (r1.min_union_support_pass2, r1.min_pass2_rules) == (50, 1)
    t = D.parameter_table(("glass_a0", "g2", "r1"))
    assert t.loc["min_union_support_pass2", "differs"] and t.loc["pass2_depth2_rule", "r1"].endswith("(R-1)")
    f = D.load_extract(_small_extract(tmp_path))["folds"][0]
    out = D.replay_pass2(f, "r1", solve=True)
    assert out["estimator_fits"] == 0 and out["depth2"] == "r1"
    lang = F.Language(SMALL)
    p2 = f["pass2"]
    pop = F.Population(f["X"].to_numpy()[p2].astype(bool), f["y"][p2].astype(bool), int(f["y"].sum()), lang)
    adm = {" & ".join(sorted(lang.name(i).split(" & "))) for i in pop.admissible(**F.R1)}
    c = out["candidates"]
    elig = {" & ".join(sorted(d.split(" & "))) for d in c.loc[c["eligible"], "definition"]}
    assert elig <= adm
    assert out["selection"]["status"] in ("selected", "proven infeasible")
