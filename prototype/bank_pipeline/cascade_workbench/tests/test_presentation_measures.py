"""The numbers behind the figures against values that were worked out by hand or by another implementation, and the cases without an answer."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from cascade_workbench.presentation import measures as D
from cascade_workbench.presentation.exhibit import PresentationError

#: Eight rows whose curves can be drawn on paper. The two rows with .6 are a tie.
Y = np.array([1, 1, 0, 1, 0, 0, 1, 0])
SCORE = np.array([.9, .8, .7, .6, .6, .4, .3, .1])


def test_ranking_gives_the_values_that_were_worked_out_by_hand():
    """ROC AUC counts the 16 pairs: 4 + 4 + 2.5 + 1 = 11.5 are in order. Average precision adds precision times the recall gained at each cut."""
    found = D.ranking(Y, SCORE)
    assert found["roc_auc"] == 11.5 / 16 and (found["rows"], found["subscribers"], found["base_rate"], found["distinct_scores"]) == (8, 4, .5, 7)
    assert found["average_precision"] == pytest.approx(1 / 4 * 1 + 1 / 4 * 1 + 1 / 4 * 3 / 5 + 1 / 4 * 4 / 7, abs=1e-15) and found["undefined"] == ""


def test_the_curves_are_the_curves_of_these_numbers():
    roc = D.roc(Y, SCORE)
    assert np.trapezoid(roc.true_positive_rate, roc.false_positive_rate) == 11.5 / 16
    assert (roc.iloc[0, :2].tolist(), roc.iloc[-1, :2].tolist()) == ([0, 0], [1, 1])
    pr = D.precision_recall(Y, SCORE)
    assert pr.recall.is_monotonic_increasing and (pr.recall.iloc[0], pr.precision.iloc[0], pr.cut.iloc[0]) == (0, 1, np.inf) and pr.recall.iloc[-1] == 1
    # the figure draws steps whose height is the precision at their right end, and their area is average precision
    steps = float((np.diff(pr.recall) * pr.precision[1:]).sum())
    assert steps == pytest.approx(D.ranking(Y, SCORE)["average_precision"], abs=1e-15)


def test_average_precision_is_not_the_area_under_a_straightened_curve():
    y, score = [1, 0, 1], [.9, .5, .1]
    pr = D.precision_recall(y, score)
    assert D.ranking(y, score)["average_precision"] == pytest.approx(1 / 2 + 1 / 2 * 2 / 3)
    assert np.trapezoid(pr.precision, pr.recall) == pytest.approx(1 / 2 + 1 / 2 * (1 / 2 + 2 / 3) / 2)


@pytest.mark.parametrize("y, why, ap", [([0, 0, 0], "no subscriber among these rows", None), ([1, 1, 1], "only subscribers among these rows", 1.),
                                        ([], "no row", None)])
def test_a_missing_class_leaves_a_measure_undefined_and_never_zero(y, why, ap):
    found = D.ranking(y, np.linspace(.1, .9, len(y)))
    assert math.isnan(found["roc_auc"]) and found["undefined"] == why
    assert math.isnan(found["average_precision"]) if ap is None else found["average_precision"] == ap
    assert D.roc(y, np.linspace(.1, .9, len(y))).empty and D.precision_recall(y, np.linspace(.1, .9, len(y))).empty == (ap is None)


@pytest.mark.parametrize("y, score", [([0, 1], [.1, np.nan]), ([0, 1], [.1, np.inf]), ([0, 2], [.1, .2]), ([0, 1, 1], [.1, .2])])
def test_a_row_without_a_score_or_a_label_is_refused(y, score):
    for made in (D.ranking, D.roc, D.precision_recall, D.calibration):
        with pytest.raises(PresentationError):
            made(y, score)


def test_the_calls_at_a_cut():
    c = D.at_cut(Y, SCORE >= .6)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (3, 2, 1, 2) and (c["positive_calls"], c["negative_calls"]) == (5, 3)
    assert (c["precision"], c["npv"], c["effective_recall"], c["specificity"], c["selective_accuracy"]) == (3 / 5, 2 / 3, 3 / 4, 1 / 2, 5 / 8)
    none = D.at_cut(Y, SCORE > 2)
    assert math.isnan(none["precision"]) and none["effective_recall"] == 0 and none["npv"] == .5, "no positive call: no precision, and a recall of zero"


# =========================================================================== calibration
def test_the_bins_and_their_error_were_worked_out_by_hand():
    """Four rows in the bin up to .2, with .15 on average and one subscriber, and one row at exactly 1. The edge .1 belongs to the lower bin."""
    y, p = np.array([0, 0, 1, 0, 1, 0]), np.array([.2, .12, .13, .15, 1., .1])
    b = D.calibration(y, p)
    assert len(b) == 10 and b.rows.tolist() == [1, 4, 0, 0, 0, 0, 0, 0, 0, 1]
    assert b.mean_probability[1] == pytest.approx(.15) and b.subscriber_rate[1] == .25 and b.gap[1] == pytest.approx(.1)
    assert b.loc[2:8, ["mean_probability", "subscriber_rate", "gap"]].isna().all().all(), "an empty bin has no rate, and no zero"
    found = D.reliability(y, p)
    assert found["calibration_error"] == pytest.approx((4 * .1 + 1 * .1) / 6)
    assert found["calibration_error"] == pytest.approx(float((b.gap.abs() * b.rows).sum() / b.rows.sum())), "the panel shows what the error adds up"
    assert found["brier"] == pytest.approx(np.mean((p - y) ** 2)) and found["base_rate"] == 2 / 6 and found["mean_probability"] == pytest.approx(p.mean())
    assert found["log_loss"] == pytest.approx(-np.mean([math.log(.8), math.log(.88), math.log(.13), math.log(.85), math.log(1 - 1e-15), math.log(.9)]))


@pytest.mark.parametrize("bins", (5, 10, 20))
def test_the_bins_are_those_of_the_registered_error(bins):
    from shared.metrics import calculate_ece
    rng = np.random.default_rng(3)
    p = np.r_[rng.beta(1, 6, 3000), np.linspace(0, 1, bins + 1)]
    y = (rng.random(len(p)) < p ** 1.3).astype(int)
    b = D.calibration(y, p, bins)
    assert float((b.gap.abs() * b.rows).sum() / b.rows.sum()) == pytest.approx(calculate_ece(y, p, bins), abs=1e-12) and b.rows.sum() == len(p)


def test_only_numbers_from_0_to_1_can_be_probabilities_and_no_row_means_no_error():
    with pytest.raises(PresentationError, match="no probabilities"):
        D.calibration([0, 1], [-.2, .4])
    assert all(math.isnan(v) for v in D.reliability([], []).values()) and D.calibration([], []).rows.sum() == 0
    one = D.reliability([0, 0], [.1, .2])
    assert one["base_rate"] == 0 and one["calibration_error"] == pytest.approx(.15), "one class is enough for a calibration error"


def test_a_distribution_holds_every_row_once():
    d = D.distribution(SCORE, Y, bins=10)
    assert d.rows.sum() == 8 and (d.subscribers + d.others == d.rows).all() and d.subscribers.sum() == 4
    assert D.distribution([-1., 0., 1.], low=-1.).rows.sum() == 3 and D.distribution([], []).rows.sum() == 0
    with pytest.raises(PresentationError, match="outside 0 to 1"):
        D.distribution([-.1])


# =========================================================================== the router
ROWS, FOUND = dict(pass1=400, pass2=100, uncertain=500), dict(pass1=8, pass2=40, uncertain=52)


def test_every_share_of_the_router_names_what_it_is_a_share_of():
    check = D.Check()
    p, r = D.passes(ROWS, FOUND, check).set_index("step"), D.routes(ROWS, FOUND, check).set_index("route")
    assert p.sees.tolist() == [1000, 600, 500] and p.share_of_seen["Pass 2"] == 100 / 600 and p.share_of_all["Pass 2"] == .1
    assert math.isnan(p.share_of_seen["Uncertain"]) and r.share_of_rows.sum() == 1 and r.share_of_subscribers.sum() == pytest.approx(1)
    assert r.subscriber_rate.tolist() == [8 / 400, 40 / 100, 52 / 500]
    m = D.router_measures(ROWS, FOUND).set_index("measure")
    want = dict(coverage=(500, 1000), pass1_npv=(392, 400), pass1_leakage_share=(8, 100), pass2_precision=(40, 100), pass2_recall_eligible=(40, 92),
                pass2_recall=(40, 100), abstain_positive_rate=(52, 500))
    assert {k: (v.numerator, v.denominator) for k, v in m.iterrows()} == want and all(m.value[k] == a / b for k, (a, b) in want.items())


def test_the_measures_of_the_router_are_the_registered_ones():
    """The same rows through the functions of ``shared.stage2.diagnostics``, whose names these are."""
    from shared.stage2.diagnostics import metrics as K
    states = dict(pass1=K.PASS_1_NOT_SUBSCRIBE, pass2=K.PASS_2_SUBSCRIBE, uncertain=K.ABSTAIN)
    view = object.__new__(K.RouterOOFView)                           # its reader wants a stored router, and these functions read three fields
    for name, value in dict(index=np.arange(1000), state=np.repeat([states[r] for r in ROWS], list(ROWS.values())), y=np.concatenate(
            [np.r_[np.ones(FOUND[r]), np.zeros(ROWS[r] - FOUND[r])] for r in ROWS]).astype(int)).items():
        object.__setattr__(view, name, value)
    known, mine = {**K.pass1_metrics(view), **K.pass2_metrics(view)}, D.router_measures(ROWS, FOUND).set_index("measure")
    same = sorted(set(known) & set(mine.index))
    assert same == ["pass1_leakage_share", "pass1_npv", "pass2_precision", "pass2_recall", "pass2_recall_eligible"]
    for k in same:
        assert (known[k].numerator, known[k].denominator, known[k].value) == (mine.numerator[k], mine.denominator[k], mine.value[k]), k
    assert set(mine.index) <= set(K.METRIC_DEFINITIONS)


def test_a_route_that_nobody_takes_has_no_rate():
    rows, found = dict(pass1=0, pass2=0, uncertain=10), dict(pass1=0, pass2=0, uncertain=3)
    m = D.router_measures(rows, found).set_index("measure").value
    assert m["coverage"] == 0 and math.isnan(m["pass1_npv"]) and math.isnan(m["pass2_precision"]) and m["pass2_recall"] == 0
    assert math.isnan(D.routes(rows, found, D.Check()).subscriber_rate[0])


def test_counts_that_do_not_add_up_are_an_error():
    check = D.Check()
    check("two halves", [2, 3], 5)
    with pytest.raises(PresentationError, match="two halves give 6 and not 5"):
        check("two halves", [2, 4], 5)
    assert check.frame().total.tolist() == [5]
    with pytest.raises(PresentationError, match="more subscribers than rows"):
        D.routes(ROWS, dict(FOUND, pass2=101), D.Check())


# =========================================================================== calls, changes and actions
def _rows(seed=5, n=600):
    rng = np.random.default_rng(seed)
    route = rng.choice(["pass1", "pass2", "uncertain"], n, p=[.4, .2, .4])
    y, three, four = (rng.random(n) < .25).astype(int), rng.random(n) < .3, rng.random(n) < .3
    action = np.where(rng.random(n) < .3, -1, four.astype(int))
    return route, y, three, four, action


def _stagewise(route, y, three, four):
    from selective5b import analysis
    return analysis.stagewise(y, np.zeros(len(y), int), dict(route=route, s1flag=three, s3flag=three, d=four.astype(int)), None)


def test_changed_calls_are_counted_like_a_reader_would_count_them():
    route, y, three, four, _ = _rows()
    found = D.changes(_stagewise(route, y, three, four), D.Check()).set_index("route")
    plain = D.changes_without_labels(route, three, four, D.Check()).set_index("route")
    for r in found.index:
        mine = Counter(zip(three[route == r], four[route == r], y[route == r]))
        want = dict(subscribers_found=mine[False, True, 1], false_positives_added=mine[False, True, 0], false_positives_removed=mine[True, False, 0],
                    subscribers_lost=mine[True, False, 1])
        assert {k: found.loc[r, k] for k in want} == want and found.rows[r] == (route == r).sum()
        assert found.to_positive[r] == want["subscribers_found"] + want["false_positives_added"]
        assert found.to_negative[r] == want["false_positives_removed"] + want["subscribers_lost"]
    assert plain.equals(found[plain.columns]), "without labels: the same counts, as far as they need none"


def test_the_calls_of_every_stage_add_up_in_every_route():
    route, y, three, four, _ = _rows()
    c = D.calls_by_route(_stagewise(route, y, three, four), D.Check())
    for r in ("pass1", "pass2", "uncertain"):
        mine = c[(c.route == r) & (c.stage == "Stage 4")].iloc[0]
        at = route == r
        assert (mine.tp, mine.fp, mine.fn, mine.tn) == tuple(int((at & (four == a) & (y == b)).sum()) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0)))


def test_uncertain_and_abstain_are_two_things():
    """A route of Stage 2 on one side, a final action on the other. Every combination exists, and each is counted where it belongs."""
    route, y, _, four, action = _rows()
    t = D.actions_by_route(route, four, action, D.Check(), y)
    by = t.set_index(["route", "action"]).rows
    assert (by.xs("abstain", level="action") > 0).all() and (by.loc["uncertain"][["positive", "negative"]] > 0).all()
    assert by.loc["uncertain"].sum() == (route == "uncertain").sum() != by.xs("abstain", level="action").sum() == (action == -1).sum()
    assert t.rows.sum() == len(route) and t.subscribers.sum() == y.sum() and (t.native_positive + t.native_negative == t.rows).all()
    for bad, words in ((dict(route=np.where(route == "pass1", "abstain", route)), "the routes: .* are not pass1, pass2 or uncertain"), (
            dict(action=np.where(action == -1, 2, action)), "the final actions: .* are not 1 or 0 or -1")):
        with pytest.raises(PresentationError, match=words):
            D.actions_by_route(**dict(dict(route=route, native=four, action=action, check=D.Check()), **bad))


def test_the_frames_come_out_the_same_whatever_came_before():
    """No clock, no random number and no order of a set in any of them."""
    one, two = (pd.util.hash_pandas_object(D.calibration(Y, SCORE)).tolist() for _ in range(2))
    assert one == two and D.router_measures(ROWS, FOUND).equals(D.router_measures(dict(reversed(ROWS.items())), FOUND))


# =========================================================================== what comes in
class Exactly:
    """Values that a conversion to integers would make valid, and that are none."""
    LABELS = ([.9, 1.8], [1, .5], [0, 2], [0, -1], [1, np.nan], [1, None], ["0", "1"], [[0, 1]])
    ACTIONS = ([1.9, 0], [-.5, 1], [2, 0], ["1", "0"], [1, np.inf])


@pytest.mark.parametrize("bad", Exactly.LABELS, ids=repr)
def test_a_value_that_is_no_label_is_refused_and_not_converted(bad):
    """The finding of the review: [.9, 1.8] used to become [0, 1]. Every function that takes labels or calls looks at the given values."""
    score, good, route = [.1, .2], [0, 1], ["pass1", "pass2"]
    for made in (lambda: D.ranking(bad, score), lambda: D.roc(bad, score), lambda: D.precision_recall(bad, score), lambda: D.calibration(bad, score),
                 lambda: D.reliability(bad, score), lambda: D.distribution(score, bad), lambda: D.at_cut(bad, good), lambda: D.at_cut(good, bad),
                 lambda: D.changes_without_labels(route, bad, good, D.Check()), lambda: D.changes_without_labels(route, good, bad, D.Check()),
                 lambda: D.actions_by_route(route, bad, good, D.Check()), lambda: D.actions_by_route(route, good, good, D.Check(), bad)):
        with pytest.raises(PresentationError, match="are not 0 or 1|are no numbers|one value for each row"):
            made()


def test_exact_labels_of_every_type_mean_the_same():
    want = D.ranking([0, 1, 1], [.1, .2, .3])
    for y in ([False, True, True], [0., 1., 1.], np.array([0, 1, 1], np.int8), pd.Series([0, 1, 1], dtype="Int64"), np.array([0, True, 1.], object)):
        assert D.ranking(y, [.1, .2, .3]) == want
    assert D.at_cut([0, 1], np.array([True, False]))["fp"] == 1


@pytest.mark.parametrize("bad", Exactly.ACTIONS, ids=repr)
def test_a_value_that_is_no_action_is_refused(bad):
    with pytest.raises(PresentationError, match="the final actions"):
        D.actions_by_route(["pass1", "pass2"], [1, 0], bad, D.Check())


@pytest.mark.parametrize("route", (["pass1", "Pass 2"], ["pass1", None], ["pass1", 1], ["pass1", "abstain"], ["pass1", b"pass2"]), ids=repr)
def test_an_unknown_route_is_refused_and_its_rows_are_not_dropped(route):
    for made in (lambda: D.changes_without_labels(route, [0, 1], [1, 1], D.Check()), lambda: D.actions_by_route(route, [0, 1], [1, 1], D.Check())):
        with pytest.raises(PresentationError, match="the routes: 1 of 2 are not pass1, pass2 or uncertain"):
            made()


def test_a_message_counts_wrong_values_and_does_not_repeat_them():
    """A log is shared more widely than a row is."""
    for made in (lambda: D.ranking([41.5, 1], [.1, .2]), lambda: D.at_cut([0, 1], [41.5, 0]), lambda: D.actions_by_route(
            ["pass1", "41.5"], [1, 0], [1, 0], D.Check())):
        with pytest.raises(PresentationError) as found:
            made()
        assert "1 of 2" in str(found.value) and "41.5" not in str(found.value)


def test_counts_are_whole_numbers_and_none_is_negative():
    cells = dict(tp=1, fp=1, fn=1, tn=1)
    for bad in (dict(tp=1.9), dict(fp=-1), dict(fn=np.nan), dict(tn=None), dict(tp=True)):
        with pytest.raises(PresentationError, match="no whole number|is negative"):
            D.confusion({**cells, **bad})
    assert D.confusion({k: float(v) for k, v in cells.items()}) == D.confusion(cells)
    for made in (lambda: D.routes({**ROWS, "pass1": 400.5}, FOUND, D.Check()), lambda: D.passes({**ROWS, "pass2": -1}, FOUND, D.Check()),
                 lambda: D.router_measures(ROWS, {**FOUND, "pass2": 101}), lambda: D.Check()("halves", [2.5, 2.5], 5)):
        with pytest.raises(PresentationError):
            made()


@pytest.mark.parametrize("lengths", ((3, 2, 2), (2, 3, 2), (2, 2, 3)))
def test_columns_of_different_length_are_refused(lengths):
    a, b, c = lengths
    with pytest.raises(PresentationError, match="for each row"):
        D.actions_by_route(["pass1"] * a, [1] * b, [1] * c, D.Check())


@pytest.mark.parametrize("empty, gone, defined", (("pass1", "pass1_npv", "pass2_precision"), ("pass2", "pass2_precision", "pass1_npv")))
def test_a_pass_that_took_no_row_has_no_precision_and_everything_else_stays(empty, gone, defined):
    rows, found = {**ROWS, empty: 0}, {**FOUND, empty: 0}
    m = D.router_measures(rows, found).set_index("measure")
    assert math.isnan(m.value[gone]) and m.denominator[gone] == 0 and m.value[defined] > 0 and m.value["coverage"] == sum(
        rows[r] for r in ("pass1", "pass2")) / sum(rows.values())
    assert m.value["pass1_leakage_share"] == found["pass1"] / sum(found.values()), "a share of the subscribers is defined, and may be zero"


def test_rows_without_a_final_action_are_counted_apart():
    route, y, _, four, action = _rows()
    action = np.where(np.arange(len(route)) < 200, np.nan, action)
    t = D.actions_by_route(route, four, action, D.Check(), y)
    by = t.groupby("action").rows.sum()
    assert by["no final action"] == 200 and by["abstain"] == (action == -1).sum() and by.sum() == len(route)
    assert "no final action" not in set(D.actions_by_route(route[200:], four[200:], action[200:], D.Check()).action), "no line for what does not occur"
    none = D.actions_by_route(route, four, None, D.Check()).groupby("action").rows.sum()
    assert none["no final action"] == len(route) and none[["positive", "negative", "abstain"]].sum() == 0
