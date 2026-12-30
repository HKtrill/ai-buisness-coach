"""The frames behind the figures. Pure functions: arrays or counts in, a DataFrame out. Nothing is read, drawn or fitted here.

Every definition is an existing one, and this module only arranges its results:

=====================================  =======================================================================================================
ROC AUC, average precision             scikit-learn, as in PR 47 Step 5B. Average precision is the step-wise sum and not a trapezoidal area
calibration error                      ``shared.metrics.calculate_ece``: ten bins of equal width. The bins of the panel are the bins of that sum
routes, calls and changes by class     ``selective5b.analysis.stagewise``
names and denominators of a router     ``shared.stage2.diagnostics.metrics.METRIC_DEFINITIONS``
precision, recall, coverage and risk   ``selective5b.selective.from_counts``, with its ``DENOMINATORS``
=====================================  =======================================================================================================

**A ratio without a denominator is NaN**, and a reader sees *undefined*. It is never zero.

**Labels, calls, routes and actions are checked as they come in**, before anything is converted (``labels``, ``flags``, ``named_routes``). A value that
is close to a label is none.

**Counts have to add up.** ``Check`` compares a displayed total with the rows it was made from and stops the exhibit if they differ."""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .evidence import ACTIONS, NO_ACTION, ROUTES, final_actions, named_routes
from .exhibit import codes, count, need, numbers

STAGES = (("stage1", "Stage 1"), ("stage3", "Stage 3"), ("stage4", "Stage 4"))
CELLS = ("tp", "fp", "fn", "tn")
BINS = 10
NAN = float("nan")


def ratio(a: float, b: float) -> float:
    return float(a) / float(b) if b else NAN


def labels(y) -> np.ndarray:
    return codes(y, (0, 1), "the labels")


def flags(calls, what: str = "the calls") -> np.ndarray:
    return codes(calls, (0, 1), what).astype(bool)


def _tally(counts: Mapping[str, Any], keys: Sequence[str], what: str) -> Dict[str, int]:
    found = {k: count(counts[k], what) for k in keys}
    need(min(found.values()) >= 0, f"{what} is negative")
    return found


class Check:
    """The sums an exhibit rests on. One that does not hold is an error and not a footnote."""

    def __init__(self) -> None:
        self.held: List[Tuple[str, int]] = []

    def __call__(self, what: str, parts: Sequence[int], whole: int) -> None:
        total, whole = sum(count(p, what) for p in parts), count(whole, what)
        need(total == whole, f"the counts do not add up, so nothing is shown: {what} give {total:,} and not {whole:,}")
        self.held.append((what, total))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.held, columns=["check", "total"]).astype(dict(total=int))


# =========================================================================== how well a score ranks
def _scored(y, score) -> Tuple[np.ndarray, np.ndarray]:
    y, score = labels(y), numbers(score, "the scores")
    need(y.shape == score.shape, "one label for each score")
    need(np.isfinite(score).all(), f"{int((~np.isfinite(score)).sum()):,} rows have no score. Leave them out by name, not silently")
    return y, score


def ranking(y, score) -> Dict[str, Any]:
    """ROC AUC and average precision with what they rest on. ROC AUC needs both classes. Average precision needs a subscriber, and is 1 where there is
    nobody else. ``undefined`` says what is missing, if something is."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, score = _scored(y, score)
    rows, found = len(y), int(y.sum())
    both = 0 < found < rows
    return dict(rows=rows, subscribers=found, base_rate=ratio(found, rows), roc_auc=float(roc_auc_score(y, score)) if both else NAN,
                average_precision=float(average_precision_score(y, score)) if found else NAN, distinct_scores=int(len(np.unique(score))),
                undefined="" if both else "no row" if not rows else "no subscriber among these rows" if not found else "only subscribers among these rows")


def roc(y, score) -> pd.DataFrame:
    """The ROC curve, one line for each corner. Empty where a class is missing."""
    from sklearn.metrics import roc_curve
    y, score = _scored(y, score)
    if not 0 < y.sum() < len(y):
        return pd.DataFrame(dict(false_positive_rate=[], true_positive_rate=[], cut=[]), dtype=float)
    fpr, tpr, cut = roc_curve(y, score)
    return pd.DataFrame(dict(false_positive_rate=fpr, true_positive_rate=tpr, cut=cut))


def precision_recall(y, score) -> pd.DataFrame:
    """The precision-recall curve from the highest cut to the lowest, and empty without a subscriber. It is a step function: between two cuts the
    precision of the lower one holds, which is what average precision adds up. The first line, at recall 0, belongs to no cut."""
    from sklearn.metrics import precision_recall_curve
    y, score = _scored(y, score)
    if not y.sum():
        return pd.DataFrame(dict(recall=[], precision=[], cut=[]), dtype=float)
    precision, recall, cut = precision_recall_curve(y, score, drop_intermediate=True)
    return pd.DataFrame(dict(recall=recall, precision=precision, cut=np.r_[cut, np.inf]))[::-1].reset_index(drop=True)


def at_cut(y, flag) -> Dict[str, Any]:
    """The calls of a stage at its own cut."""
    y, flag = labels(y), flags(flag)
    need(y.shape == flag.shape, "one label for each call")
    return confusion(dict(tp=int((flag & (y == 1)).sum()), fp=int((flag & (y == 0)).sum()), fn=int((~flag & (y == 1)).sum()), tn=int(
        (~flag & (y == 0)).sum())))


def confusion(c: Mapping[str, int]) -> Dict[str, Any]:
    """The four counts of calls at full coverage and their registered ratios. Precision needs a positive call, NPV a negative one, and recall a
    subscriber."""
    from selective5b import selective as F
    counts = list(_tally(c, CELLS, "a count of calls").values())
    rows, found = sum(counts), counts[0] + counts[2]
    p = F.from_counts([*counts, *[0] * (len(F.COUNT_FIELDS) - 4)], rows, found)
    keep = ("precision", "npv", "effective_recall", "specificity", "selective_accuracy")
    return dict(rows=rows, subscribers=found, positive_calls=counts[0] + counts[1], negative_calls=counts[2] + counts[3], **dict(zip(CELLS, counts)), **{
        k: NAN if p[k] is None else float(p[k]) for k in keep})


# =========================================================================== whether a probability means what it says
def calibration(y, probability, bins: int = BINS) -> pd.DataFrame:
    """Rows, mean probability and share of subscribers in bins of equal width. They are the bins of ``calculate_ece``: open on the left, except the first.
    An empty bin stays in the table, without a rate."""
    y, p = _scored(y, probability)
    need(((p >= 0) & (p <= 1)).all(), "these values are no probabilities: some lie outside 0 to 1")
    edges, out = np.linspace(0., 1., bins + 1), []
    for i in range(bins):
        at = ((p >= edges[i]) if i == 0 else (p > edges[i])) & (p <= edges[i + 1])
        n = int(at.sum())
        mean, seen = (float(p[at].mean()), float(y[at].mean())) if n else (NAN, NAN)
        out.append(dict(low=float(edges[i]), high=float(edges[i + 1]), rows=n, subscribers=int(y[at].sum()), mean_probability=mean, subscriber_rate=seen,
                        gap=seen - mean))
    return pd.DataFrame(out)


def reliability(y, probability, bins: int = BINS) -> Dict[str, Any]:
    """Calibration error, Brier score and log loss of a probability, with its mean and the share of subscribers. One class is enough for all of them, and
    without a row all are undefined."""
    from sklearn.metrics import brier_score_loss, log_loss
    from shared.metrics import calculate_ece
    y, p = _scored(y, probability)
    if not len(y):
        return dict(calibration_error=NAN, brier=NAN, log_loss=NAN, mean_probability=NAN, base_rate=NAN)
    return dict(calibration_error=float(calculate_ece(y, p, bins)), brier=float(brier_score_loss(y, p)), log_loss=float(
        log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])), mean_probability=float(p.mean()), base_rate=float(y.mean()))


def distribution(score, y=None, low: float = 0., high: float = 1., bins: int = 40) -> pd.DataFrame:
    """How many rows have a score in each of ``bins`` equal parts of the range, by class where labels are given."""
    score = numbers(score, "the scores")
    need(np.isfinite(score).all() and (not len(score) or (score.min() >= low and score.max() <= high)), f"a score lies outside {low:g} to {high:g}")
    edges = np.linspace(low, high, bins + 1)
    out = dict(low=edges[:-1], high=edges[1:], rows=np.histogram(score, edges)[0].astype(int))
    if y is not None:
        y = labels(y)
        need(y.shape == score.shape, "one label for each score")
        out.update(subscribers=np.histogram(score[y == 1], edges)[0].astype(int), others=np.histogram(score[y == 0], edges)[0].astype(int))
    return pd.DataFrame(out)


# =========================================================================== what the router did
def _both(rows: Mapping[str, int], subscribers: Optional[Mapping[str, int]]) -> Tuple[Dict[str, int], Optional[Dict[str, int]]]:
    rows = _tally(rows, ROUTES, "the rows of a route")
    if subscribers is not None:
        subscribers = _tally(subscribers, ROUTES, "the subscribers of a route")
        need(all(subscribers[r] <= rows[r] for r in ROUTES), "a route holds more subscribers than rows")
    return rows, subscribers


def routes(rows: Mapping[str, int], subscribers: Optional[Mapping[str, int]], check: Check) -> pd.DataFrame:
    """Every route with its rows. The three routes are all rows, once."""
    rows, subscribers = _both(rows, subscribers)
    total = sum(rows.values())
    found = None if subscribers is None else sum(subscribers.values())
    out = pd.DataFrame(dict(route=list(ROUTES), rows=[int(rows[r]) for r in ROUTES], share_of_rows=[ratio(rows[r], total) for r in ROUTES]))
    if subscribers is not None:
        out["subscribers"] = [int(subscribers[r]) for r in ROUTES]
        out["subscriber_rate"] = [ratio(subscribers[r], rows[r]) for r in ROUTES]
        out["share_of_subscribers"] = [ratio(subscribers[r], found) for r in ROUTES]
    check("the rows of the three routes", out.rows, total)
    return out


def passes(rows: Mapping[str, int], subscribers: Optional[Mapping[str, int]], check: Check) -> pd.DataFrame:
    """The router step by step. Pass 1 sees every row and Pass 2 only what Pass 1 left, so each share names what it is a share of."""
    rows, _ = _both(rows, subscribers)
    total, left = sum(rows.values()), sum(rows.values()) - rows["pass1"]
    out = pd.DataFrame([
        dict(step="Pass 1", sees=total, routes=int(rows["pass1"]), share_of_seen=ratio(rows["pass1"], total), share_of_all=ratio(rows["pass1"], total)),
        dict(step="Pass 2", sees=left, routes=int(rows["pass2"]), share_of_seen=ratio(rows["pass2"], left), share_of_all=ratio(rows["pass2"], total)),
        dict(step="Uncertain", sees=int(left - rows["pass2"]), routes=0, share_of_seen=NAN, share_of_all=ratio(left - rows["pass2"], total))])
    check("Pass 1 and what it leaves for Pass 2", [rows["pass1"], left], total)
    check("what Pass 2 routes and the uncertain rows", [rows["pass2"], rows["uncertain"]], left)
    return out


def router_measures(rows: Mapping[str, int], subscribers: Mapping[str, int]) -> pd.DataFrame:
    """The registered measures of a router with numerator and denominator, under their registered names. A pass that took no row has no precision."""
    from shared.stage2.diagnostics.metrics import METRIC_DEFINITIONS as KNOWN
    rows, subscribers = _both(rows, subscribers)
    total, found = sum(rows.values()), sum(subscribers.values())
    parts = dict(
        coverage=(rows["pass1"] + rows["pass2"], total), pass1_npv=(rows["pass1"] - subscribers["pass1"], rows["pass1"]),
        pass1_leakage_share=(subscribers["pass1"], found), pass2_precision=(subscribers["pass2"], rows["pass2"]),
        pass2_recall_eligible=(subscribers["pass2"], found - subscribers["pass1"]), pass2_recall=(subscribers["pass2"], found),
        abstain_positive_rate=(subscribers["uncertain"], rows["uncertain"]))
    said = dict(coverage="Routed at all", pass1_npv="Pass 1: rows that are right (NPV)", pass1_leakage_share="Pass 1: subscribers it catches (leakage)",
                pass2_precision="Pass 2: rows that are right (precision)", pass2_recall_eligible="Pass 2: subscribers found, of those it sees",
                pass2_recall="Pass 2: subscribers found, of all", abstain_positive_rate="Uncertain rows: subscriber rate")
    word = lambda text: text.replace("abstained", "uncertain").replace("positives", "subscribers").replace("negatives", "others")
    return pd.DataFrame([dict(measure=k, what=said[k], value=ratio(a, b), numerator=int(a), denominator=int(b), of=word(KNOWN[k][1])) for k, (a, b) in
                         parts.items()])


# =========================================================================== calls, changes and final actions
def calls_by_route(stagewise: Mapping[str, Any], check: Check) -> pd.DataFrame:
    """The calls of Stages 1, 3 and 4 inside each route, each at its own cut."""
    out = []
    for route in ROUTES:
        r = stagewise["routes"][route]
        for key, name in STAGES:
            c = r[key]
            check(f"the calls of {name}, route {route}", [c[k] for k in CELLS], r["rows"])
            out.append(dict(route=route, stage=name, positive=c["tp"] + c["fp"], negative=c["fn"] + c["tn"], **{k: int(c[k]) for k in CELLS}))
    return pd.DataFrame(out)


def changes(stagewise: Mapping[str, Any], check: Check, before: str = "stage3", after: str = "stage4") -> pd.DataFrame:
    """What the later stage did to the calls of the earlier one, by route. A positive call that is taken back is a false positive removed or a subscriber
    lost, and one that is added is a subscriber found or a false positive added."""
    moved, out = stagewise["transitions"][f"{before}->{after}"], []
    for route in ROUTES:
        n, p, r = moved["negative"]["by_route"][route], moved["positive"]["by_route"][route], stagewise["routes"][route]
        row = dict(route=route, rows=int(r["rows"]), to_positive=int(p["recoveries"] + n["regressions"]), to_negative=int(n["recoveries"] + p["regressions"]),
                   subscribers_found=int(p["recoveries"]), false_positives_added=int(n["regressions"]), false_positives_removed=int(n["recoveries"]),
                   subscribers_lost=int(p["regressions"]))
        a, b = (r[s]["tp"] + r[s]["fp"] for s in (before, after))
        check(f"positive calls before and after, route {route}", [a, row["to_positive"], -row["to_negative"]], b)
        out.append(dict(row, unchanged=row["rows"] - row["to_positive"] - row["to_negative"]))
    return pd.DataFrame(out)


def changes_without_labels(route, before, after, check: Check) -> pd.DataFrame:
    """The same without knowing who subscribed: how many calls changed, and in which direction."""
    route, a, b, out = named_routes(route), flags(before), flags(after), []
    need(len(route) == len(a) == len(b), "one route and two calls for each row")
    for r in ROUTES:
        at = route == r
        up, down = int((at & ~a & b).sum()), int((at & a & ~b).sum())
        check(f"positive calls before and after, route {r}", [(at & a).sum(), up, -down], (at & b).sum())
        out.append(dict(route=r, rows=int(at.sum()), to_positive=up, to_negative=down, unchanged=int(at.sum()) - up - down))
    return pd.DataFrame(out)


def actions_by_route(route, native, action, check: Check, y=None) -> pd.DataFrame:
    """Routes against final actions. An uncertain row can get any action, and an abstention can come from any route. A row without an action, because
    its fold has no cut for the policy, is counted under ``NO_ACTION`` and never as an abstention. That line is there only if there are such rows."""
    route, native, action = named_routes(route), flags(native, "the native calls"), final_actions(action, len(route))
    y = None if y is None else labels(y)
    need(len({len(v) for v in (route, native, action, *([] if y is None else [y]))}) == 1, "one route, call and action for each row")
    kinds, out = [(name, action == v) for v, name in ACTIONS.items()], []
    if np.isnan(action).any():
        kinds.append((NO_ACTION, np.isnan(action)))
    for r in ROUTES:
        for name, those in kinds:
            at = (route == r) & those
            row = dict(route=r, action=name, rows=int(at.sum()), native_positive=int((at & native).sum()), native_negative=int((at & ~native).sum()))
            out.append(row if y is None else dict(row, subscribers=int(y[at].sum())))
    out = pd.DataFrame(out)
    check("the rows of every route and action", out.rows, len(route))
    for r in ROUTES:
        check(f"the actions of route {r}", out.rows[out.route == r], (route == r).sum())
    for name, those in kinds:
        check(f"the routes of action {name}", out.rows[out.action == name], those.sum())
    return out
