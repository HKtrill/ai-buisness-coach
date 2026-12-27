"""PR 48 Step 4A: the exhaustive Pass 2 frontier (``selective_cascade.corrections.pass2_frontier``) against brute
force and the generator, on synthetic populations; no fit of the bank data."""
import hashlib
import itertools
import json

import numpy as np
import pytest

from glass_pipeline.glass_router.rule_generator.feature_validator import FeatureValidator
from selective_cascade.corrections import glass_g2 as G2
from selective_cascade.corrections import pass2_frontier as F
from selective_cascade.corrections.test_glass_g2 import _frame, cfg  # noqa: F401  (fixture)

PREFIXES = ('nsd', 'jed', 'cci', 'eci', 'dow', 'behav', 'campaign', 'cpi')
SMALL = ["nsd_hot", "nsd_cold", "dow_cold", "dow_hot", "behav_cold", "lr_vote", "disagree"]


@pytest.fixture(scope="module")
def val():
    return F.validator()


def test_the_language_is_every_structurally_valid_conjunction(val):
    lang = F.Language(SMALL, val)
    v = FeatureValidator(rule_prefixes=PREFIXES)
    want = set()
    for d in (1, 2, 3):
        for combo in itertools.combinations(SMALL, d):
            if len({v.extract_base_feature(c) for c in combo}) < d or not any(c.startswith(PREFIXES) for c in combo):
                continue
            for lv in itertools.product((1, 0), repeat=d):
                want.add(" & ".join(f"{c}={l}" for c, l in sorted(zip(combo, lv))))
    got = [lang.name(i) for i in range(len(lang.rules))]
    assert len(got) == len(set(got)) and set(got) == want
    assert set(val.rule_prefixes) == set(PREFIXES)
    assert F.Language([f"x{i}" for i in range(3)], val).rules == []              # no rule-eligible feature


def test_counts_are_exact(val):
    rng = np.random.default_rng(5)
    X, y = rng.random((517, len(SMALL))) < .4, rng.random(517) < .1             # not a multiple of 8
    lang = F.Language(SMALL, val)
    sup, tp = lang.counts(X, y)
    M = lang.masks(X, range(len(lang.rules)))
    assert np.array_equal(sup, M.sum(1)) and np.array_equal(tp, (M & y).sum(1))


def test_admissible_matches_the_generators_depth2_set_float_for_float(cfg):  # noqa: F811
    X, y = _frame(n=1200, seed=3)
    lang = F.Language(list(X.columns))
    P = int(y.sum())
    norm = lambda s: " & ".join(sorted(p.strip() for p in s.split("&")))         # noqa: E731
    for P_arb in (P + 30, int(P * 2.7)):
        g2 = {norm(r["definition"]) for r in G2.admissible_depth2(X, y, cfg, P / P_arb)["rules"]}
        pop = F.Population(X.to_numpy().astype(bool), y.astype(bool), P_arb, lang)
        mine = {norm(lang.name(i)) for i in pop.admissible() if lang.depth[i] == 2}
        assert g2 == mine


def _brute_union(M, y, p, s, kmin, kmax, nov):
    best = None
    for k in range(kmin, min(kmax, len(M)) + 1):
        for sub in itertools.combinations(range(len(M)), k):
            u = M[list(sub)].any(0)
            if u.sum() < s or y[u].sum() < p * u.sum():
                continue
            ok = True
            for j in sub:
                own = M[j] & ~M[[i for i in sub if i != j]].any(0) if k > 1 else M[j]
                if own.sum() < max(1, nov * M[j].sum()):
                    ok = False
            if ok and (best is None or u.sum() > best):
                best = int(u.sum())
    return best


@pytest.mark.parametrize("seed", range(8))
def test_union_ilp_is_the_exact_optimum(seed):
    """Against brute force over every subset, with rows held by three or more selected rules (seeds 4-7 share a
    common core), where the novelty linearisation must allow any number of holders."""
    rng = np.random.default_rng(seed)
    n = 90
    y = rng.random(n) < .25
    M = np.array([rng.random(n) < q for q in rng.uniform(.08, .3, 8)])
    M[0] |= y & (rng.random(n) < .5)                                             # a few precise rules
    if seed >= 4:
        M[:5] |= (rng.random(n) < .12) & y                                       # atoms of degree >= 3
    for kw in (dict(p_union=.33, s_union=25, k_min=1, k_max=8, novelty=.25),
               dict(p_union=.33, s_union=25, k_min=2, k_max=3, novelty=.25),
               dict(p_union=.30, s_union=40, k_min=2, k_max=8, novelty=0.)):
        r = F.union_ilp(M, y, time_limit=60, **kw)
        want = _brute_union(M, y, kw["p_union"], kw["s_union"], kw["k_min"], kw["k_max"], kw["novelty"])
        if want is None:
            assert r["status"] == "infeasible" and r["rows"] == 0
        else:
            assert r["status"] == "optimal" and r["rows"] == want
            u = M[r["rules"]].any(0)
            assert u.sum() == r["rows"] and y[u].sum() == r["subscribers"] >= kw["p_union"] * r["rows"]


def _small_extract(tmp_path, n=700, seed=4):
    """A zero-fit extract (``glass_g2 extract`` layout) over the small predicate set, with a planted segment."""
    folder = tmp_path / "pr48_g2_extract_small"
    folder.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    X = (rng.random((n, len(SMALL))) < rng.uniform(.15, .5, len(SMALL))).astype(np.int8)
    seg = (X[:, 0] == 1) & (X[:, 2] == 1)
    y = np.where(seg, rng.random(n) < .45, rng.random(n) < .06).astype(np.int8)
    p2 = rng.random(n) < .9
    for k in range(5):
        np.savez(folder / f"fold{k}.npz", rows=np.arange(n, dtype=np.int64), X=X, y=y, columns=np.array(SMALL),
                 pass2_commit2=p2.astype(np.int8), ebm_p=np.linspace(.05, .09, n), lr_p=np.linspace(.04, .1, n),
                 fitting_rows=np.int64(3000), fitting_subscribers=np.int64(300),
                 filter_honest=np.full(n, -1, np.int8))
    (folder / "extract.json").write_text(json.dumps(dict(kind="pr48_g2_extract", estimator_fits=0,
                                                         folds={str(k): dict(k=k) for k in range(5)})), encoding="utf-8")
    names = sorted(q.name for q in folder.iterdir())
    (folder / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256((folder / m).read_bytes()).hexdigest()}  {m}\n"
                                                   for m in names), encoding="ascii")
    return folder


def test_frontier_null_and_report_on_a_synthetic_extract(tmp_path):
    folder = _small_extract(tmp_path)
    rep = F.report(folder, null=3, folds=(0,), loose=False)
    f = rep["folds"]["0"]
    assert rep["estimator_fits"] == 0 and set(f) >= {"pass2_population", "arbiter_population", "oof_pass1_routed"}
    p = f["pass2_population"]
    assert set(p["frontier"]["grid"]) == {name for name, _ in F.GRID}
    assert p["null"]["permutations"] == 3 and set(p["null"]["best_precision_25"]) == {"mean", "q95", "max"}
    again = F.report(folder, null=3, folds=(0,), loose=False)
    assert json.dumps(again["folds"]["0"]["pass2_population"]["null"], sort_keys=True) == \
        json.dumps(p["null"], sort_keys=True)                                    # seeded
    assert p["summary"]["rows"] <= f["arbiter_population"]["summary"]["rows"]
    r1 = p["frontier"]["grid"][F.R1_KEY]
    reg = p["frontier"]["grid"]["registered"]
    assert r1["rows"] >= reg["rows"]                                             # R-1's obligations are weaker
    for name, c in F.GRID:                                                       # each optimum meets its obligations
        g = p["frontier"]["grid"][name]
        if g["status"] == "optimal":
            o = dict(F.REGISTERED, **c)
            assert g["rows"] >= o["s_union"] and g["subscribers"] >= o["p_union"] * g["rows"]
            assert o["k_min"] <= len(g["rules"]) <= o["k_max"]


def test_replay_counts_candidates_and_selections_by_profile(tmp_path):
    folder = _small_extract(tmp_path)
    rep = F.replay(folder, profiles=("glass_a0", "r1"), folds=(0,))
    assert rep["estimator_fits"] == 0 and set(rep["folds"]) == {"glass_a0", "r1"}
    for prof in ("glass_a0", "r1"):
        f = rep["folds"][prof]["0"]
        assert f["candidates"] == sum(f["by_depth"].values()) and f["eligible"] == sum(f["eligible_by_depth"].values())
        assert f["selection"]["status"] in ("selected", "proven infeasible")
    assert rep["folds"]["r1"]["0"]["eligible"] >= rep["folds"]["glass_a0"]["0"]["eligible"]


def test_integrated_arithmetic_and_the_loosened_frontier(val):
    """The integrated point adds Pass 1 negatives and then Pass 2 positives (first issued after Pass 1) to the lock's
    filter-only counts; looser levels never reach fewer rows than tighter ones."""
    point = dict(tp=100, fp=150, tn=900, fn=40, positives=300, rows=2000, kept=1190)
    y = np.array([1, 0, 0, 0, 1, 1, 0, 0, 0, 0], bool)
    p1 = np.array([0, 1, 1, 1, 0, 0, 0, 0, 0, 0], bool)
    p2 = np.array([1, 1, 0, 0, 1, 0, 1, 0, 0, 0], bool)          # row 1 is Pass 1's: never re-issued by Pass 2
    i = F.integrated(point, y, p1, p2)
    assert (i["pass1_rows"], i["pass1_subscribers"], i["pass2_rows"], i["pass2_subscribers"]) == (3, 0, 3, 2)
    assert i["precision"] == pytest.approx(102 / 253) and i["npv"] == pytest.approx(903 / 943)
    assert i["effective_recall"] == pytest.approx(102 / 300) and i["coverage"] == pytest.approx(1196 / 2000)
    assert i["meets"] == dict(precision=True, npv=True, effective_recall=False)
    rng = np.random.default_rng(9)
    n = 600
    X = rng.random((n, len(SMALL))) < rng.uniform(.15, .5, len(SMALL))
    yy = np.where(X[:, 0] & X[:, 2], rng.random(n) < .4, rng.random(n) < .06)
    lang = F.Language(SMALL, val)
    pop = F.Population(X, yy, int(yy.sum()), lang)
    lf = F.loose_frontier(pop, X, yy, np.zeros(n, bool), dict(point, rows=n, kept=0, positives=int(yy.sum()) + 1),
                          time_limit=30)
    assert len(lf) == len(F.LOOSE_RULES) * len(F.LOOSE_UNION)
    for (fm, sm, rm) in F.LOOSE_RULES:
        rows = [lf[f"rule {fm}/{sm} | union {pu}/{su}"]["rows"] for pu, su in F.LOOSE_UNION if su == 50]
        assert rows == sorted(rows)                                   # union precision 0.25 -> 0.15: more rows
    for e in lf.values():
        if e["status"] == "optimal":
            assert e["rows"] >= e["s_union"] and e["subscribers"] >= e["p_union"] * e["rows"] - 1e-9
            assert e["integrated"]["pass2_rows"] == e["rows"]


def test_large_candidate_sets_are_restricted_and_never_proofs(val):
    rng = np.random.default_rng(2)
    n = 400
    X = rng.random((n, len(SMALL))) < .4
    y = rng.random(n) < .2
    pop = F.Population(X, y, int(y.sum()), F.Language(SMALL, val))
    idx = pop.admissible(f_min=.1, s_min=10)
    assert len(idx) > 5
    full = pop.solve(idx=idx, f_min=.1, s_min=10, p_union=.15, s_union=25, k_min=1)
    cut = pop.solve(idx=idx, f_min=.1, s_min=10, p_union=.15, s_union=25, k_min=1, max_candidates=5)
    assert full["status"] in ("optimal", "infeasible") and "restricted_to" not in full
    assert cut["restricted_to"] == 5 and cut["status"] in ("feasible", "unresolved")
    if cut["status"] == "feasible":
        assert cut["rows"] <= full["rows"]
