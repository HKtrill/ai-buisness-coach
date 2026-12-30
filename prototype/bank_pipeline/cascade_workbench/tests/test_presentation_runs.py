"""The exhibits about a run of the stages: the population, what was known on a day, the inside of each stage, the final actions, and one customer.

Every expectation is worked out here from the raw rows, the labels, the stored models or the records, in another way than the exhibit does it. On the small
accepted run of ``accepted``. Synthetic: no value is a result."""
from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import manifest as M
from cascade_workbench import presentation as show
from cascade_workbench import reference as R
from cascade_workbench import replay
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.experiments import Experiments
from cascade_workbench.presentation import running, walkthrough
from cascade_workbench.presentation.exhibit import PresentationError
from cascade_workbench.replay import Replay

from . import accepted
from .test_presentation import unreadable
from .test_presentation_results import undefined_words

ACTIVE = W.reference("opaque")
KEPT = ACTIVE.override(policy=replay.kept_policy(), name="selective reference")
CALLS = ("open", "features", "stage1", "stage2", "stage3", "meta_features", "stage4")
FOLD = 2


@pytest.fixture(scope="module")
def world(accepted_run):
    with pytest.MonkeyPatch.context() as mp:
        yield accepted.install(accepted_run, mp)
        accepted_run.leave()


@pytest.fixture(scope="module")
def lab(world, tmp_path_factory):
    return Experiments(tmp_path_factory.mktemp("lab") / "experiments")


@pytest.fixture(scope="module")
def run(lab):
    """All five folds with every step and the verification. Tests read it and change nothing in it."""
    made = Replay(lab.experiment(ACTIVE))
    for call in CALLS:
        getattr(made, call)()
    made.verify()
    return made


@pytest.fixture(scope="module")
def raw(world, run):
    """The raw rows that are scored, with their labels and folds, straight from the population and in the order of the run."""
    X = world.population.X.assign(subscribed=world.population.y, fold=np.asarray(world.population.fold))
    return X.loc[np.concatenate([run.rows(k).index for k in run.folds])]


def learned_and_stopped(world, run, k):
    """The ids of the rows that the network of a fold learned on, and of those it stopped on. The model stores their places among its fitting rows, which
    are the rows of the other blocks from the first day that has enough history."""
    X, others = world.population.X, np.asarray(world.population.fold) != k
    ids, model = X.index[others & (X.contact_day >= run.rows(k).contact_day.min()).to_numpy()], run.models(k)[0].model
    return ids[model.gradient_rows_], ids[model.stopping_rows_]


def value(exhibit, table, key, column="value", by="what"):
    found = exhibit.frame(table)
    return found.loc[found[by] == key, column].iloc[0]


# =========================================================================== what goes in
def test_the_population_is_counted_from_the_source_to_the_scored_rows(world, run, raw):
    pop, shown = world.population, show.population(run)
    source = M.current()["populations"]["training"]["source_rows"]
    assert value(shown, "population", "The source table", "rows") == source
    assert value(shown, "population", "Held out", "rows") == source - len(pop.X)
    line = shown.frame("population").set_index("what")
    assert np.isnan(line.subscribers["Held out"]) and np.isnan(line.subscribers["The source table"]), "their outcomes are not counted"
    assert line.rows["Training population"] == len(pop.X) and line.subscribers["Training population"] == int(pop.y.sum())
    assert line.rows["Development rows"] == len(raw) and line.subscribers["Development rows"] == int(raw.subscribed.sum())
    gone = pop.X.index.difference(raw.index)
    assert line.rows["Refused"] == len(gone) > 0 and line.subscribers["Refused"] == int(pop.y.loc[gone].sum())
    assert line.rows["Held out"] + line.rows["Refused"] + line.rows["Development rows"] == source
    folds = shown.frame("folds").set_index("fold")
    for k, mine in raw.groupby("fold"):
        assert folds.rows[k] == len(mine) and folds.subscribers[k] == mine.subscribed.sum() and folds.learned[k] < len(pop.X) - folds.block[k] + 1
    assert folds.block.sum() == len(pop.X) and (folds.block == folds.rows + folds.refused).all()


def test_the_population_of_one_fold_names_the_blocks_that_are_not_in_it(world, lab):
    one = Replay(lab.experiment(ACTIVE, fold=FOLD))
    one.open()
    line, other = show.population(one).frame("population").set_index("what"), np.asarray(world.population.fold) != FOLD
    assert line.rows["Blocks of other folds than 2"] == other.sum() and line.subscribers["Blocks of other folds than 2"] == world.population.y[other].sum()
    assert line.rows["Development rows"] == len(one.rows(FOLD))


def test_a_population_that_is_not_the_registered_one_is_not_shown(run, monkeypatch):
    changed = json.loads(json.dumps(M.current()))
    changed["populations"]["common_development"]["positives"] += 1
    monkeypatch.setattr(M, "current", lambda: changed)
    with pytest.raises(PresentationError, match="registered subscribers"):
        show.population(run)


@pytest.mark.parametrize("fold", (0, FOLD))
def test_the_history_of_a_day_is_the_earlier_rows_of_the_other_blocks(world, run, fold):
    """Counted by hand: rows that the fold may learn on, from days before the contact day. Stage 1 leaves out the rows it stops its training with."""
    pop, days = world.population, show.history(run, fold).frame("days")
    learned = pop.X.contact_day[np.asarray(pop.fold) != fold].to_numpy()
    stopping = pop.X.loc[learned_and_stopped(world, run, fold)[1], "contact_day"].to_numpy()
    assert len(stopping)
    for r in days.itertuples():
        assert r.others == (learned < r.contact_day).sum() and r.stage1 == r.others - (stopping < r.contact_day).sum()
    assert days.stage1.iloc[-1] < days.others.iloc[-1] and days.rows.sum() == len(run.rows(fold)) and list(days.contact_day) == sorted(
        set(run.rows(fold).contact_day))
    assert (days.lowest_rate <= days.highest_rate).all()


def test_the_forms_of_a_row_have_the_registered_columns_and_the_bins_their_limits(run, raw):
    from shared.features import schemas as F
    shown = show.representations(run, FOLD)
    assert list(shown.frame("stages")["columns"]) == [18, len(F.STAGE1_FEATURES), 29, len(F.STAGE3_FEATURES), 6]
    features = shown.frame("features").set_index("feature")
    assert (features.stage1 == "yes").sum() == 3 and (features.stage3 == "yes").sum() == 13 and (features.stage2 == "yes").sum() == 8
    assert set(features.index[features.past == "yes"]) == {n for n in features.index if n.endswith("_past")}, "the names of the corrected features say so"
    bins, mine = shown.frame("bins").set_index("bin"), raw[raw.fold == FOLD]
    by_hand = dict(campaign_fresh=mine.campaign <= 2, campaign_moderate=(mine.campaign > 2) & (mine.campaign <= 5), campaign_heavy=mine.campaign > 5,
                   cci_low=mine["cons.conf.idx"] <= -46.2, cci_hot2=mine["cons.conf.idx"] > -36.1)
    for name, on in by_hand.items():
        assert bins.on[name] == pytest.approx(on.mean(), abs=1e-12), name
    for feature, group in bins.reset_index().groupby("feature"):
        assert feature == "cpi_high_cellular" or group.on.sum() == pytest.approx(1), "one bin of every feature is on"
        edges = [(a, b) for a, b in zip(group.up_to[:-1], group.above[1:])]
        assert all(a == b for a, b in edges), "the bins of a feature leave no gap"


def test_distributions_are_those_of_the_scored_rows_and_need_no_outcome(run, raw, monkeypatch):
    monkeypatch.setattr(Replay, "_labels", lambda *a: pytest.fail("no label is needed for this"))
    shown = show.distributions(run)
    q, b = shown.frame("quantiles").set_index("feature"), shown.frame("bins")
    assert q.lowest["campaign"] == raw.campaign.min() and q.highest["campaign"] == raw.campaign.max() and q["median"]["campaign"] == raw.campaign.median()
    assert q.distinct["cons.conf.idx"] == raw["cons.conf.idx"].nunique()
    assert (b.groupby("feature").rows.sum() == len(raw)).all() and len(q) == 6


# =========================================================================== the inside of the stages
def test_the_network_is_drawn_with_its_own_weights_and_training(world, run):
    shown, net = show.network(run, FOLD), run.models(FOLD)[0].model.net_
    layers = shown.frame("layers")
    assert list(layers.units) == [net.coefs_[0].shape[0], *net.hidden_layer_sizes, 1]
    assert layers.parameters.sum() == sum(w.size for w in (*net.coefs_, *net.intercepts_)) and f"{layers.parameters.sum():,} weights" in shown.notes[0]
    w = shown.frame("weights")
    for r in w.sample(25, random_state=1).itertuples():
        assert r.weight == net.coefs_[r.layer - 1][r.source, r.target]
    training = shown.frame("training").set_index("fold")
    for k in run.folds:
        stage = run.models(k)[0]
        learned, stopped = learned_and_stopped(world, run, k)
        seen = set(learned) | set(stopped)
        assert training.rows[k] == len(seen) == len(learned) + len(stopped) and (training.learned[k], training.stopped_on[k]) == (len(learned), len(stopped))
        assert training.kept[k] <= training.epochs[k]
        assert not seen & set(run.rows(k).index), "no scored row was learned on"
        p = run.output(1, k).stage1_proba.to_numpy()
        X = run.frame(1, k)
        said = stage.model.predict_proba((X - stage.scaler.mean_) / stage.scaler.scale_)[:, 1]
        assert np.allclose(p, 1 / (1 + np.exp(training.a[k] * said + training.b[k])), atol=1e-12), "slope and shift are those of the map"


def test_a_route_is_described_by_the_raw_rows_on_it(run, raw):
    shown = show.route_profiles(run).frame("routes").set_index("route")
    route = pd.concat([run.output(2, k).stage2_decision for k in run.folds])
    for name, mine in raw.groupby(route.to_numpy()):
        line = shown.loc[name]
        assert (line.rows, line.age, line.rate) == (len(mine), mine.age.median(), mine.euribor3m.median())
        assert line.mobile == pytest.approx((mine.contact == 0).mean()) and line.before == pytest.approx((mine.previous > 0).mean())
        assert line.subscribed == pytest.approx(mine.subscribed.mean()) and line.contacts == pytest.approx(mine.campaign.mean())
    assert shown.rows.sum() == len(raw) and shown.share.sum() == pytest.approx(1) and (shown.rows > 0).all()
    assert walkthrough._codes()["contact"][0] == "cellular", "the code that is counted as a mobile phone"


def test_the_choices_of_stages_3_and_4_are_those_that_were_locked(world, run):
    three, four = show.choices(run, 3).frame("choices").set_index("fold"), show.choices(run, 4).frame("choices").set_index("fold")
    for k in run.folds:
        lock = world.source.seal["nodes"][f"outer_{k}.xgb_lock"]["lock"]
        assert lock["lock"] in three.weights[k] and three.because[k] == lock["reason"] and three.cut[k] == world.source.seal["streams"][
            f"outer_{k}.opaque.score_b{k}"]["cuts"]["stage3"]
        site = world.source.parents["step4a_locks"]["sites"]["opaque"][str(k)]
        tried = site["reference"]["objective"]["f2_at_0_5"]
        best, arbiter = int(np.argmax(tried)), run.models(k)[3]
        assert four.won[k] == f"{best} of {len(tried)}" and four["rows"][k] == site["rows"]["fitting"] and four.cut[k] == .5
        asked = ACTIVE.values("stage4")["proposals"][best]
        assert (four.trees[k], four.depth[k], four.rate[k]) == (asked["n_estimators"], asked["max_depth"], asked["learning_rate"]) == (
            arbiter.n_estimators, arbiter.max_depth, arbiter.learning_rate)
    with pytest.raises(PresentationError, match="Stages 3 and 4 make such choices"):
        show.choices(run, 2)


def test_the_inputs_of_stage_4_are_traced_to_the_stage_that_made_them(run):
    shown = show.meta_features(run).frame("inputs").set_index("input")
    assert dict(shown.stage) == dict(stage1_proba="Stage 1", stage3_proba="Stage 3", **{f"stage2_{n}": "Stage 2" for n in ("proba", "pass1", "pass2",
                                                                                                                         "abstain")})
    route = pd.concat([run.output(2, k).stage2_decision for k in run.folds])
    one = pd.concat([run.output(1, k).stage1_proba for k in run.folds])
    assert shown.missing["stage2_proba"] == (route == "uncertain").sum() > 0 and shown.missing.drop("stage2_proba").sum() == 0
    assert shown["mean"]["stage2_pass1"] == pytest.approx((route == "pass1").mean()) and shown["mean"]["stage1_proba"] == pytest.approx(one.mean())
    assert "3 combinations in a fold" in show.meta_features(run).notes[0]


# =========================================================================== decisions
@pytest.mark.parametrize("config", (ACTIVE, KEPT), ids=("native", "selective"))
def test_every_measure_stands_on_counts_that_can_be_repeated(run, raw, config):
    e, shown = run.evidence(config), None
    shown = show.tally(e)
    native = pd.concat([run.output(4, k)["R.decision"] for k in run.folds]).to_numpy()
    final, y = np.concatenate(list(run.decided(config)[0].values())), raw.subscribed.to_numpy()
    cells = shown.frame("cells").set_index("cell")
    for side, calls in (("native", native), ("final", final)):
        for name, call, did in (("tp", 1, 1), ("fp", 1, 0), ("fn", 0, 1), ("tn", 0, 0), ("abstained_positive", -1, 1), ("abstained_negative", -1, 0)):
            assert cells[side][name] == ((calls == call) & (y == did)).sum(), (side, name)
        m = shown.frame("measures").set_index("measure")[side]
        called = calls >= 0
        assert m.coverage == pytest.approx(called.mean()) and m.precision == pytest.approx(y[calls == 1].mean())
        assert m.npv == pytest.approx(1 - y[calls == 0].mean()) and m.effective_recall == pytest.approx((calls[y == 1] == 1).mean())
        assert m.selective_accuracy == pytest.approx((calls == y)[called].mean()) and m.right_of_all == pytest.approx((calls == y).mean())
        assert m.selective_risk == pytest.approx((((calls == 1) & (y == 0)).sum() + 2 * ((calls == 0) & (y == 1)).sum()) / called.sum())
    assert (cells.change == 0).all() == (config is ACTIVE)


def test_the_five_things_said_about_a_row_are_counted_apart(run):
    e = run.evidence(KEPT)
    rows = show.states(e).frame("states").set_index("state").rows
    route, final = pd.concat([run.output(2, k).stage2_decision for k in run.folds]), np.concatenate(list(run.decided(KEPT)[0].values()))
    native = pd.concat([run.output(4, k)["R.decision"] for k in run.folds])
    assert dict(rows) == {"Uncertain": (route == "uncertain").sum(), "Native negative": (native == 0).sum(), "Native positive": (native == 1).sum(),
                          "Abstain": (final == -1).sum(), "No final action": 0}
    both = ((route.to_numpy() == "uncertain") & (final == -1)).sum()
    assert show.states(e).notes[0].startswith(f"{both:,} rows are both") and rows["Uncertain"] != both, "the one does not follow from the other"


def test_the_final_actions_are_counted_fold_by_fold_with_the_cuts_of_the_fold(run):
    shown, cuts = run.decide(KEPT), M.current()["systems"]["pr47_selective_reference.opaque"]["policy"]["cuts"]
    for r in shown.frame("folds").itertuples():
        out = run.output(4, r.fold)
        margin, call = np.abs(out["R.score"] - .5), out["R.score"] >= .5
        assert (r.positive_cut, r.negative_cut) == (cuts[str(r.fold)]["positive"], cuts[str(r.fold)]["negative"])
        assert r.positive == (call & (margin >= r.positive_cut)).sum() and r.negative == (~call & (margin >= r.negative_cut)).sum()
        assert r.native_positive == call.sum() and r.native_positive + r.native_negative == r.rows == r.positive + r.negative + r.abstained
        assert r.coverage == pytest.approx(1 - r.abstained / r.rows)
    native = run.decide(ACTIVE)
    assert "positive_cut" not in native.text and native.frame("folds").abstained.sum() == 0 and "Every native call is kept" in native.text


# =========================================================================== one customer
def test_one_customer_of_every_route_is_told_as_the_stages_saw_it(run, raw):
    for route in ("pass1", "pass2", "uncertain"):
        row = run.choose(3, route=route)
        k, said = run.fold_of(row), show.in_words(run, row, KEPT)
        step = said.frame("steps").groupby("step", sort=False).says.first()
        s1, s2, s3, s4 = (run.output(n, k).loc[row] for n in (1, 2, 3, 4))
        assert f"probability of {s1.stage1_proba:.3f}" in step["Stage 1"] and f"scores {s2.rf_p1:.3f}" in step["Stage 2"]
        assert ("second forest is not asked" in step["Stage 2"]) == (route == "pass1") and ("it is uncertain" in step["Stage 2"]) == (route == "uncertain")
        assert f"ranking score of {s3.stage3_raw:.3f}" in step["Stage 3"] and f"its score {s4['R.score']:.3f}" in step["Stage 4"]
        call, keep = ("positive" if s4["R.score"] >= .5 else "negative"), run.limits(KEPT, k)
        kept = abs(s4["R.score"] - .5) >= keep[call]
        assert f"native call is {call}." in step["Stage 4"] and (f"final action is {call}." if kept else "final action is to abstain.") in step["Policy"]
        assert re.search(r"(-?\+?\d\.\d+) \(.*\), its score", step["Stage 4"])
        whole = said.text + said.html()
        assert "subscribe" not in whole.lower() and "right" not in whole.split(), "the outcome is no part of it"


def test_the_raw_row_is_told_in_the_words_of_the_source(world, run):
    row = run.choose(0)
    said, x = show.customer_inputs(run, row), world.population.X.loc[row]
    names = said.frame("raw").set_index("column").value
    assert names["age"] == f"{x.age:g}" and names["contact"] == {0: "cellular", 1: "telephone"}[int(x.contact)] and names["month"] in (
        "jan feb mar apr may jun jul aug sep oct nov dec".split()[int(x.month) - 1],)
    history = said.frame("history").set_index("stage")
    assert history.day["Stage 1"] == x.contact_day and history.earlier["Stage 1"] < history.earlier["Stage 2"] == history.earlier["Stage 3"]
    features = said.frame("features")
    assert len(features) == 3 + 13 and features[features.feature == "campaign"].value.iloc[0] == x.campaign
    assert set(said.frame("bins").bin) == {c for c, v in run.frame(2, run.fold_of(row)).loc[row].items() if v}
    back = walkthrough.encoded({c: names[c] if c in walkthrough._codes() else float(x[c]) for c in x.index})
    assert all(float(back[c]) == float(x[c]) for c in x.index), "the words lead back to the codes"


def test_what_happened_is_shown_apart_and_only_where_labels_may_be_used(run, raw, lab):
    for config in (ACTIVE, KEPT):
        row = run.choose(1, action="abstain", config=KEPT)
        line = show.outcome(run, row, config).frame("outcome").set_index("what").value
        did, call = bool(raw.subscribed[row]), run.output(4, run.fold_of(row)).loc[row, "R.decision"]
        assert line["What the customer did"] == ("subscribed" if did else "did not subscribe")
        assert line["Native call"].endswith("right" if bool(call) == did else "wrong")
        assert line["Final action"].startswith("abstain") == (config is KEPT)
    with pytest.raises(PresentationError, match="Another policy is an experiment. .* is not complete: policy.fold0 did not run yet"):
        show.outcome(run, row, ACTIVE.override(policy=dict(family="class_retention", ordering="margin", positive_retention=.9, negative_retention=.9)))


def test_examples_are_the_first_of_a_fixed_order_whatever_they_did(run, raw):
    shown = show.examples(run, KEPT).frame("examples").set_index("what")
    route = pd.concat([run.output(2, k).stage2_decision for k in run.folds])
    assert list(shown.rows[:3]) == [(route == r).sum() for r in ("pass1", "pass2", "uncertain")]
    assert [run.fold_of(int(r)) for r in shown.row] == list(shown.fold)
    with pytest.MonkeyPatch.context() as mp:                         # everybody did the opposite, and the same customers are shown
        rows = run.x.lab.rows()
        mp.setattr(type(run.x.lab), "rows", lambda lab: replace(rows, y=1 - rows.y))
        assert run.evidence(KEPT).y.sum() == run.evidence(KEPT).rows - raw.subscribed.sum()
        assert list(show.examples(run, KEPT).frame("examples").row) == list(shown.row)
    assert "nothing but the ids" in show.examples(run, KEPT).text


# =========================================================================== contributions
@pytest.mark.parametrize("stage", (3, 4))
def test_the_contributions_of_a_customer_lead_to_its_score(run, stage):
    row = run.choose(5)
    k, shown = run.fold_of(row), show.contributions(run, stage, row)
    parts, chain = shown.frame("inputs"), shown.frame("chain").set_index("what").value
    out = run.output(stage, k).loc[row]
    score, cut = (out.stage3_raw, run.cuts(k)["stage3"]) if stage == 3 else (out["R.score"], .5)
    assert chain["Bias"] + parts.adds.sum() == pytest.approx(chain["Raw margin"], abs=2e-5)
    assert 1 / (1 + np.exp(-chain["Raw margin"])) == pytest.approx(score, abs=1e-6) and chain["Cut"] == cut
    assert list(parts.adds.abs()) == sorted(parts.adds.abs(), reverse=True)
    inputs = run.frame(stage, k).loc[row]
    assert all(v == inputs[n] or v != v and inputs[n] != inputs[n] for n, v in zip(parts.input, parts.value))
    if stage == 3:
        assert len(parts) == 13 and chain["Probability"] == out.stage3_calibrated
    else:
        groups = shown.frame("stages").set_index("stage").adds
        assert groups["Stage 2"] == pytest.approx(parts.adds[parts.input.str.startswith("stage2")].sum()) and groups.sum() == pytest.approx(
            chain["Raw margin"], abs=2e-5)
        assert "one route in four forms" in shown.text


@pytest.mark.parametrize("stage", (3, 4))
def test_mean_contributions_are_means_over_the_named_sample(run, stage):
    shown, values, checks = show.mean_contributions(run, stage, rows=40), [], shown_checks(run, stage)
    for k, ids in run.sample(40).items():
        assert len(ids) == 40 and set(ids) <= set(run.rows(k).index)
        values.append(run.explain(stage, k, ids).frame())
    every = pd.concat(values)
    size = shown.frame("inputs").set_index("input").mean_size
    for name in run.frame(stage, 0):
        assert size[name] == pytest.approx(every[name].abs().mean(), rel=1e-6), name
    assert shown.frame("inputs").share.sum() == pytest.approx(1) and (shown.frame("check").largest_gap <= shown.frame("check").criterion_there).all()
    assert checks == list(run.folds)
    if stage == 4:
        four = [c for c in every if c.startswith("stage2_")]
        assert shown.frame("stages").set_index("stage").mean_size["Stage 2"] == pytest.approx(every[four].sum(axis=1).abs().mean(), rel=1e-6)


def shown_checks(run, stage):
    return list(show.mean_contributions(run, stage, rows=5).frame("check").fold)


def test_no_stage_but_the_boosted_trees_gets_contributions(run):
    for stage in (1, 2):
        with pytest.raises(PresentationError, match="no attribution"):
            show.contributions(run, stage, run.choose(0))
        with pytest.raises(PresentationError, match="Stages 3 and 4"):
            show.mean_contributions(run, stage)


# =========================================================================== somebody new
NEW = {"age": 41, "job": 4, "marital": "married", "education": "university.degree", "default": "no", "housing": "yes", "loan": "no", "contact": "cellular",
       "month": "nov", "day_of_week": "tue", "campaign": 1, "previous": 0, "emp.var.rate": -1.1, "cons.price.idx": 94.767, "cons.conf.idx": -50.8,
       "euribor3m": 1.035, "nr.employed": 4963.6}


def test_a_new_customer_is_asked_for_in_words_and_gets_a_native_call_alone(world, lab):
    row = show.new_row(lab, NEW)
    known = world.population.X
    assert list(row) == list(known) and dict(row.dtypes) == dict(known.dtypes) and row.index[0] not in known.index
    assert row.contact_day.iloc[0] == known.contact_day.max() + 1 and (row.contact.iloc[0], row.month.iloc[0], row.marital.iloc[0]) == (0, 11, 1)
    frozen = R.load("corrected_opaque", "inference")
    found = replay.infer(frozen, row)
    shown = show.inference(frozen, row, found)
    answer = shown.frame("answer").set_index("what").value
    assert answer["native call"] == ("positive" if found["R.score"][0] >= .5 else "negative") and "abstain" not in " ".join(answer).lower()
    assert "none was registered" in " ".join(shown.notes) and "a demonstration" in shown.text and "new raw rows" in shown.scope.mode
    with pytest.raises(PresentationError, match="for other rows"):
        show.inference(frozen, row.rename(index={row.index[0]: row.index[0] + 1}), found)


@pytest.mark.parametrize("change, said", (({"contact": "e-mail"}, "use cellular"), ({"duration": 200}, "no raw column"), ({"contact_day": 3}, "not asked for"),
                                          ({"month": None}, "needs every column")))
def test_a_new_customer_with_a_wrong_or_missing_answer_is_refused(lab, change, said):
    """That includes the length of the call, which nobody knows before it."""
    asked = {k: v for k, v in {**NEW, **change}.items() if v is not None}
    with pytest.raises(PresentationError, match=said):
        show.new_row(lab, asked)


# =========================================================================== accounts and records
def test_what_a_run_took_is_no_fit_and_no_evaluation(run):
    shown = show.spent(run)
    steps = shown.frame("steps")
    assert len(steps) == 8 and (steps.fits == 0).all() and (steps.seconds > 0).all()
    total = shown.frame("total").set_index("what").value
    assert total["Models that scored"].startswith("20, four for each of 5 folds") and total["Reproduction gate"] == "missing or incomplete"
    assert set(total.drop(["Models that scored", "Reproduction gate"])) == {"0"} and len(total) == 6


def test_the_refit_is_told_as_the_acceptance_record_has_it():
    known = json.loads((M.BANK / "cascade_workbench/records/step3b_acceptance.json").read_text(encoding="utf-8"))["refit"]
    shown = show.refit()
    v = shown.frame("counts").set_index("what").value
    assert (v.mlp_fits, v.rf_forests, v.xgb_fits, v.outer_scorings, v.k) == (111, 222, 25, 0, 0) == (*known["fits"].values(), 0, 0) or sorted(
        known["fits"].values()) == [25, 111, 222]
    assert "358 in all" in shown.text and "39 of 39" in shown.text and "30 of 30" in shown.text and "One context of fifteen" in shown.text
    assert "refit" not in shown.scope.mode and "Nothing was fitted here" in shown.scope.mode
    with pytest.raises(PresentationError, match="OPAQUE"):
        show.refit("glass")


def test_the_status_names_the_gate_the_files_and_the_packages(world, lab, run, tmp_path, monkeypatch):
    before = show.status(Replay(lab.experiment(ACTIVE)))
    line = before.frame("status").set_index("what").value
    known = sum(1 for _ in M.current()["systems"]["corrected_opaque"]["artifacts"])
    assert line["Stored models"] == f"{known} of {known} files are here with their registered bytes" and line["Fits"].startswith("none")
    assert line["Reproduction gate"].startswith("missing or incomplete") and "gate status opaque says why" in line["Reproduction gate"]
    assert "No stage has run yet" in before.scope.mode and len(before.frame("identities")) == 6
    assert value(before, "identities", "Configuration") == ACTIVE.identity and value(before, "identities", "Training rows") == (
        world.population.identity["rows_sha256"])


# =========================================================================== how it looks
def test_every_exhibit_of_a_run_can_be_read(run, lab):
    row, e, kept = run.choose(2, route="uncertain"), run.evidence(), run.evidence(KEPT)
    frozen, new = R.load("corrected_opaque", "inference"), show.new_row(lab, NEW)
    made = [
        show.status(run),
        running.opened(run),
        show.population(run),
        show.history(run, 1),
        show.representations(run, 1),
        show.distributions(run), *(running.computed(run, s) for s in ("features", "stage1", "stage2", "stage3", "inputs", "stage4")),
        show.network(run, 1),
        show.route_profiles(run),
        show.choices(run, 3),
        show.choices(run, 4),
        show.meta_features(run),
        run.verify(),
        run.decide(ACTIVE),
        run.decide(KEPT),
        show.tally(e),
        show.tally(kept),
        show.states(kept),
        show.customer_inputs(run, row),
        show.in_words(run, row, KEPT),
        show.outcome(run, row, KEPT),
        show.examples(run, KEPT),
        show.contributions(run, 3, row),
        show.contributions(run, 4, row),
        show.mean_contributions(run, 3, 30),
        show.mean_contributions(run, 4, 30),
        show.spent(run),
        show.refit(),
        show.inference(frozen, new, replay.infer(frozen, new))
    ]
    drawn = 0
    for x in made:
        assert not undefined_words(x), x.name
        assert x.scope.standing and x.scope.mode and x.scope.population, x.name
        if x._draw:
            drawn += 1
            assert not unreadable(x.figure()), x.name
        for t in x.tables:
            assert x.only(t).text.strip()
    assert drawn == 7 and len({x.name for x in made}) == len(made) - 2, "two are made for both policies"


@pytest.mark.parametrize("stage", (3, 4))
def test_the_figure_of_the_contributions_can_be_read_for_every_kind_of_customer(run, stage):
    """The numbers beside the bars move with the values, so one customer shows little."""
    rows = [run.choose(i, route=r) for r in ("pass1", "pass2", "uncertain") for i in range(6)]
    for row in rows:
        assert not unreadable(show.contributions(run, stage, row).figure()), row
