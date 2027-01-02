"""The exhibits about what goes into a cascade: the population, the history that a contact day allows, and the forms in which each stage reads a row.

Each takes a run (``replay.Replay``) and shows the rows and features that this run has opened or built. Subscribers are counted among training rows only."""
from __future__ import annotations

from functools import partial
from types import MappingProxyType
from typing import Any, Dict, Mapping, NamedTuple, Optional

import numpy as np
import pandas as pd

from ..views import listed
from . import measures as D
from . import panels, style
from .exhibit import Exhibit, Table, need
from .style import NAME

#: What every feature says, in words, from ``shared.features`` and ``shared.stage2.feature_engineering``. True: it uses what earlier contacts led to.
FEATURES = MappingProxyType({
    "cellular_downturn": ("reached on a mobile phone while three indicators say that the economy is weak", False),
    "subscribe_rate_by_euribor_bin_past": ("share of earlier contacts that subscribed at a similar interest rate", True),
    "subscribe_rate_by_dow_month_past": ("share of earlier contacts that subscribed on this weekday in this month, drawn towards the overall share", True),
    "dow_month_encoded_past": ("the same share by weekday and month, for Stages 2 and 3", True),
    "neighborhood_subscription_density_past": ("share of earlier contacts that subscribed in a similar state of the economy, a weighted average", True),
    "economic_curvature_intensity_past": ("how sharply the earlier subscription share bends near the present economic values", True),
    "joint_economic_decay": ("how low interest rate, employment and its change are together, from 0 to 1", False),
    "euribor3m_sigmoid_slope": ("how close the interest rate is to 1.5, where a fixed S-curve is steepest", False),
    "emp_var_rate_sigmoid_slope": ("how close the change of employment is to -1, where a fixed S-curve is steepest", False),
    "cons.conf.idx": ("consumer confidence, as it is", False), "age": ("age in years", False),
    "default": ("credit in default: 0 no, 1 yes, -1 unknown", False), "campaign": ("contacts in this campaign, this one included", False),
    "prior_x_stress": ("an index of economic stress if an earlier campaign had reached this customer, and 0 otherwise", False),
    "overlap_default_clean": ("no credit in default, at little economic stress", False),
    "cpi_high_cellular": ("reached on a mobile phone while consumer prices are high", False),
    "behavioral_favorability": ("weighted share of five good signs: mobile phone, a good month, an earlier contact, no default, age 50 or more", False)})
#: Features that are drawn as distributions: those of Stage 1, and four that show the range of forms in Stage 3.
DRAWN = ((1, "subscribe_rate_by_euribor_bin_past"), (1, "subscribe_rate_by_dow_month_past"), (3, "joint_economic_decay"), (3, "behavioral_favorability"),
         (3, "campaign"), (3, "cons.conf.idx"))


# =========================================================================== the population
def population(run) -> Exhibit:
    """From the source table to the rows that are scored, with every row that is left out and why."""
    from .. import manifest as M
    known, pop, check, folds = M.current()["populations"], run.x.lab.rows(), D.Check(), []
    fold, y = np.asarray(pop.fold), pop.y
    for k in run.folds:
        rows, refused = run.rows(k).index, run.refused(k)
        check(f"fold {k}: scored and refused", [len(rows), len(refused)], int((fold == k).sum()))
        learned = run.fitting_rows(k)
        folds.append(dict(fold=k, block=int((fold == k).sum()), refused=len(refused), rows=len(rows), subscribers=int(y.loc[rows].sum()), share=D.ratio(int(
            y.loc[rows].sum()), len(rows)), learned=learned))
    folds, source, every = pd.DataFrame(folds), int(known["training"]["source_rows"]), len(run.folds) == 5
    scored, late = int(folds.rows.sum()), int(folds.refused.sum())
    lines = [("The source table", source, D.NAN, "Bank Marketing, one line for each customer contact"),
             ("Held out", source - len(pop.X), D.NAN, "Never scored, counted or shown here"),
             ("Training population", len(pop.X), int(y.sum()), "Five blocks. Each is scored by models that learned on the other four")]
    if not every:
        lines.append((f"Blocks of other folds than {listed(run.folds)}", len(pop.X) - scored - late, int(y.sum() - y[np.isin(fold, run.folds)].sum()),
                      "Not part of this run"))
    lost = [r for k in run.folds for r in run.refused(k)]
    lines += [("Refused", late, int(y.loc[lost].sum()), "Contacted before there was enough history. No value is made up for them"),
              ("Development rows", scored, int(folds.subscribers.sum()), "Scored once each, by the models of their own fold")]
    if every:
        want = known["common_development"]
        check("the training rows", [scored, late], len(pop.X))
        check("the registered development rows", folds.rows, int(want["rows"]))
        check("their registered subscribers", folds.subscribers, int(want["positives"]))
    table = pd.DataFrame(lines, columns=["what", "rows", "subscribers", "why"])
    table["share"] = [f"{a / b:.1%}" if a == a and b else "-" for a, b in zip(table.subscribers, table.rows)]
    head = (("what", ""), ("rows", "Rows", "count"), ("subscribers", "Subscribers", "number"), ("share", "Subscribed"), ("why", ""))
    return Exhibit(
        "population", f"{NAME[run.arm]}: from the source table to the rows that are scored", run.scope("counted from the raw rows and the stored models"),
        dict(
            population=Table(table, head), folds=Table(
                folds, (("fold", "Fold", "count"), ("block", "Rows of the block", "count"), ("refused", "Refused", "count"), ("rows", "Scored", "count"),
                        ("subscribers", "Subscribers", "count"), ("share", "Subscribed", "share"), ("learned", "Models learned on", "count")), "By fold"),
            checks=Table(check.frame(), title="Sums")), shown=["population", "folds"],
        notes=[
            "The registered reader opens the whole table and draws the same partition again from the target of all rows, as it always has. Only training rows "
            "come back from it.", "A dash: not counted, because it would need the outcomes of held-out rows."
        ])


# =========================================================================== history
def history(run, fold: int) -> Exhibit:
    """How much the models of a fold knew on each contact day: the earlier rows behind every scored row, and one as-of feature that follows from them."""
    X, first, arm = run.rows(fold), run.frame(1, fold), run.arm
    parts = {i: run.known(i, fold) for i in (1, 2, 3)}
    need((parts[2] == parts[3]).all(), "Stages 2 and 3 share one history, and these differ")
    same = bool((parts[1] == parts[2]).all())
    frame = pd.DataFrame(
        dict(contact_day=X.contact_day.to_numpy(), stage1=parts[1], others=parts[2], rate=first["subscribe_rate_by_euribor_bin_past"].to_numpy()))
    by = frame.groupby("contact_day")
    need((by.stage1.nunique() == 1).all() and (by.others.nunique() == 1).all(), "rows of one contact day know the same earlier rows")
    days = pd.DataFrame(dict(rows=by.size(), stage1=by.stage1.first(), others=by.others.first(), lowest_rate=by.rate.min(),
                             highest_rate=by.rate.max())).reset_index()
    refused = run.x.lab.rows().X.loc[run.refused(fold), "contact_day"].to_numpy()
    spans = pd.DataFrame([
        dict(what="First contact day that is scored", value=int(days.contact_day.min())),
        dict(what="Earlier rows known on that day", value=int(days.others.iloc[0])),
        dict(what="Last contact day", value=int(days.contact_day.max())),
        dict(what="Earlier rows known on that day", value=int(days.others.iloc[-1])),
        dict(what="Rows refused, all from days before the first one", value=len(refused))
    ])
    need(not len(refused) or refused.max() < days.contact_day.min(), "a refused row is from a day that is scored")
    return Exhibit(
        "history", f"{NAME[arm]}: what was known on each contact day, fold {fold}", run.scope(fold=fold),
        dict(days=Table(days), spans=Table(spans, (("what", ""), ("value", "", "count")))), draw=partial(_history, arm=arm), shown=["spans"], notes=[
            "A row is described by contacts of earlier days alone, whether it is one to learn from or one to score. Contacts of the same day do not count, "
            "and no row of the scored block is ever part of the history.",
            "All three stages learned on the same rows, so they know the same." if same else
            "The network of Stage 1 knows less, because the rows it stops its training with are kept out of its features."
        ])


def _history(f: Mapping[str, pd.DataFrame], arm: str) -> Any:
    d = f["days"]
    fig, (left, right) = style.canvas(2.9, 1, 2)
    if (d.others == d.stage1).all():
        left.plot(d.contact_day, d.others, color=style.STAGES[arm][1], linewidth=1.9, label="Stages 1 to 3")
    else:
        left.plot(d.contact_day, d.others, color=style.STAGES[arm][1], linewidth=1.9, label="Stages 2 and 3")
        left.plot(d.contact_day, d.stage1, color=style.STAGES[arm][2], linewidth=1.6, linestyle=(0, (5, 2)), label="Stage 1")
    style.axis(left, "Contact day", "Earlier rows", "Rows that the features may use")
    style.counts(left.yaxis)
    left.set_ylim(0)
    panels._legend(left, "upper left")
    right.vlines(d.contact_day, d.lowest_rate, d.highest_rate, color=style.STAGES[arm][0], linewidth=1)
    right.plot(d.contact_day, d.highest_rate, color=style.STAGES[arm][1], linewidth=1.3)
    style.axis(right, "Contact day", "Share", "Earlier contacts at a similar interest rate that subscribed")
    style.percent(right.yaxis)
    right.set_ylim(0)
    return fig


# =========================================================================== the forms of a row
#: What Stage 4 reads, before it is there: this is shown when only the features were built.
READ = MappingProxyType(dict(
    opaque=MappingProxyType(dict(columns=6, values="numbers and yes or no", made="the outputs of Stages 1 to 3 (Section 8)")),
    glass=MappingProxyType(dict(columns=5, values="numbers and a route", made="two probabilities, and the route with its score and base rate (Section 8)"))))


def representations(run, fold: int) -> Exhibit:
    """How the raw columns become what each stage reads: the size of each form, what every feature says, and the bins of Stage 2."""
    from shared.features import schemas as F
    raw, reads = run.rows(fold), {i: run.frame(i, fold) for i in (1, 2, 3)}
    need(tuple(reads[1]) == F.STAGE1_FEATURES and tuple(reads[2]) == F.STAGE2_BINS and tuple(reads[3]) == F.STAGE3_FEATURES, "the features are not the "
         "registered ones in their order")
    past = lambda names: sum(FEATURES[n][1] for n in names)
    stages = pd.DataFrame([
        dict(form="Raw row", columns=raw.shape[1], values="numbers and codes",
             made="as the source has it, with the day of the contact. The length of the call is "
             "left out, because nobody knows it before"),
        dict(form="Stage 1", columns=reads[1].shape[1], values="numbers", made=f"{past(F.STAGE1_FEATURES)} of them from what earlier contacts led to"),
        dict(
            form="Stage 2", columns=reads[2].shape[1], values="yes or no",
            made=f"{len(F.STAGE2_SOURCES)} features, {past(F.STAGE2_SOURCES)} of them from earlier contacts. Each is cut into bins, of which one is on, or "
            "is yes or no by itself"),
        dict(form="Stage 3", columns=reads[3].shape[1], values="numbers", made=f"{past(F.STAGE3_FEATURES)} of them from what earlier contacts led to"),
        dict(form="Stage 4", **READ[run.arm])
    ])
    order = list(dict.fromkeys([*F.STAGE1_FEATURES, *F.STAGE2_SOURCES, *F.STAGE3_FEATURES]))
    mark = lambda n, names: "yes" if n in names else ""
    features = pd.DataFrame([
        dict(feature=n, stage1=mark(n, F.STAGE1_FEATURES), stage2=mark(n, F.STAGE2_SOURCES), stage3=mark(n, F.STAGE3_FEATURES),
             past="yes" if FEATURES[n][1] else "", says=FEATURES[n][0]) for n in order
    ])
    limit = lambda v: "" if v is None else f"{v:g}"
    lines = [dict(feature=b.feature, bin=name, above=limit(b.above), up_to=limit(b.up_to), on=float(reads[2][name].mean())) for name, b in bins().items()]
    need([v["bin"] for v in lines] == list(reads[2]), "the router reads other bins than the registered ones")
    return Exhibit(
        "representations", f"{NAME[run.arm]}: the forms in which the stages read a row", run.scope(fold=fold),
        dict(
            stages=Table(stages, (("form", "Form"), ("columns", "Columns", "count"), ("values", "Values"), ("made", "Made from"))), features=Table(
                features, (("feature", "Feature"), ("stage1", "Stage 1"), ("stage2", "Stage 2"), ("stage3", "Stage 3"),
                           ("past", "From earlier contacts"), ("says", "What it says")), "Every feature"), bins=Table(
                               pd.DataFrame(lines),
                               (("feature", "Feature"), ("bin", "Bin"), ("above", "Above"), ("up_to", "Up to"), ("on", "On in this fold", "share")),
                               "The bins of Stage 2")), shown=["stages", "features"],
        notes=["only(\"bins\") lists the bins with their limits. The router reads nothing else, so two customers with the same bins get the same route."])


class Bin(NamedTuple):
    """A bin of Stage 2: the feature it was cut from, and the values it is on for. Without limits it is a feature that is yes or no by itself."""
    feature: str
    above: Optional[float]
    up_to: Optional[float]

    @property
    def where(self) -> str:
        """The values for which it is on, in words. The upper limit belongs to the bin, and the lower one to the bin before."""
        limits = [f"{word} {limit:g}" for word, limit in (("above", self.above), ("up to", self.up_to)) if limit is not None]
        return f"{self.feature} {' and '.join(limits) or 'is 1'}"


def bins() -> Dict[str, Bin]:
    """Every input of the router in its registered order (``shared.stage2.binning``), with the features under the names they have now."""
    from shared.features import schemas as F
    from shared.stage2.binning import BINNING_STRATEGY, RF_FEATURES_BINARY
    out = {}
    for held in BINNING_STRATEGY.values():
        feature = F.RENAMES.get(held["source"], held["source"])
        out.update({name: Bin(feature, low, high) for name, low, high in held.get("bins", ())})
        out.update({held[k]: Bin(feature, None, None) for k in ("passthrough", ) if k in held})
    return {name: out[name] for name in RF_FEATURES_BINARY}


def distributions(run) -> Exhibit:
    """How some features of Stages 1 and 3 are distributed over the scored rows, without any outcome."""
    out, lines = [], []
    for stage, name in DRAWN:
        v = np.concatenate([run.frame(stage, k)[name].to_numpy(float) for k in run.folds])
        few = np.unique(v)
        edges = np.linspace(v.min(), v.max() if v.max() > v.min() else v.min() + 1, 31)
        rows, _ = np.histogram(v, edges)
        out.append(pd.DataFrame(dict(stage=stage, feature=name, low=edges[:-1], high=edges[1:], rows=rows)))
        q = np.quantile(v, (0, .25, .5, .75, 1))
        lines.append(
            dict(stage=f"Stage {stage}", feature=name, distinct=len(few),
                 **dict(zip(("lowest", "quarter", "median", "three_quarters", "highest"), map(float, q)))))
    return Exhibit(
        "distributions", f"{NAME[run.arm]}: how some features are distributed", run.scope(),
        dict(
            quantiles=Table(pd.DataFrame(lines), (("stage", "Read by"), ("feature", "Feature"), ("distinct", "Different values", "count"),
                                                  ("lowest", "Lowest", "value"), ("quarter", "A quarter below", "value"), ("median", "Median", "value"),
                                                  ("three_quarters", "Three quarters below", "value"), ("highest", "Highest", "value"))), bins=Table(
                                                      pd.concat(out))), draw=partial(_distributions, arm=run.arm), shown=[],
        notes=["All scored rows together, whatever they led to. only(\"quantiles\") has the numbers."])


def _distributions(f: Mapping[str, pd.DataFrame], arm: str) -> Any:
    fig, axes = style.canvas(3.7, 2, 3)
    for ax, (name, b) in zip(axes.flat, f["bins"].groupby("feature", sort=False)):
        whole = b.rows.sum()
        ax.stairs(b.rows / whole, np.r_[b.low, b.high.iloc[-1:]], color=style.STAGES[arm][1], fill=True, alpha=.55)
        style.axis(ax, name, "", "", grid="y")
        style.percent(ax.yaxis)
        ax.locator_params(axis="x", nbins=5)
        ax.locator_params(axis="y", nbins=4)
        ax.set_title(f"Read by Stage {b.stage.iloc[0]}", fontsize=8.5)
    return fig
