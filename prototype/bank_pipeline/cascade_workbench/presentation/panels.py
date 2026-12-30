"""The figures. Each function gets the frames of an exhibit and returns a Matplotlib figure. It computes nothing that a reader could take for a result:
every plotted number is in a frame, so it can be read and compared there."""
from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from . import style as S
from .evidence import NO_ACTION

Frames = Mapping[str, pd.DataFrame]


def _legend(ax, where: str = "best", **more) -> None:
    ax.legend(loc=where, handlelength=2.4, borderaxespad=.4, labelspacing=.45, **more)


def _part(ax, y: float, left: float, value: float, colour: str, *labels: str, size: float = 8., hatch: Optional[str] = None) -> None:
    """One part of a stacked bar with a white gap around it. It gets the first label that fits, or none. The table has the number either way."""
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    inch = ax.figure.get_size_inches()[0] * ax.get_position().width / span if span else 0
    ax.barh(y, value, left=left, height=.56, color=colour, edgecolor=S.PAPER, linewidth=1.6, hatch=hatch)
    text = next((t for t in labels if len(t) * size * .0082 <= value * inch - .12), "")
    if text:
        ax.text(left + value / 2, y, text, ha="center", va="center", fontsize=size, color=S.on(colour), bbox=dict(facecolor=colour, edgecolor="none", pad=2)
                if hatch else None)


def _names(ax, names: Sequence[str]) -> None:
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(len(names) - .5, -.5)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


# =========================================================================== ranking
def ranking(f: Frames, arm: str) -> Any:
    fig, (left, right) = S.canvas(3.55, 1, 2)
    known = f["summary"]
    colours = dict(zip(known.channel, _steps(arm, known.stage)))
    for ax, table, x, y in ((left, f["roc"], "false_positive_rate", "true_positive_rate"), (right, f["precision_recall"], "recall", "precision")):
        for i, row in enumerate(known.itertuples()):
            c = table[table.channel == row.channel]
            value = row.roc_auc if ax is left else row.average_precision
            shown = f"{row.name}, {'AUC' if ax is left else 'AP'} " + (f"{value:.3f}" if len(c) else "undefined")
            ax.plot(c[x], c[y], color=colours[row.channel][0], linestyle=colours[row.channel][1], linewidth=1.9, label=shown,
                    drawstyle="default" if ax is left else "steps-pre")
            at = (row.false_positive_rate, row.effective_recall) if ax is left else (row.effective_recall, row.precision)
            if np.isfinite(at).all():
                ax.plot(*at, "o", ms=7.5, color=colours[row.channel][0], mec=S.PAPER, mew=1.4, zorder=5)
    left.plot([0, 1], [0, 1], color=S.REFERENCE, linewidth=1.2, linestyle=(0, (5, 3)), label="no skill, AUC 0.5")
    base = known.base_rate.iloc[0]
    if np.isfinite(base):
        right.axhline(base, color=S.REFERENCE, linewidth=1.2, linestyle=(0, (5, 3)), label=f"base rate {base:.3f}")
    S.axis(S.rate_axis(left), "False positive rate (of rows that did not subscribe)", "True positive rate (of subscribers)", "ROC curve")
    S.axis(S.rate_axis(right), "Recall (of subscribers)", "Precision (of positive calls)", "Precision-recall curve")
    _legend(left, "lower right")
    _legend(right, "upper right")
    return fig


def _steps(arm: str, stages: Sequence[int]) -> List[Tuple[str, Any]]:
    """A colour and dashes for each line. A stage keeps its own whichever others are shown."""
    at, out, seen = {1: 0, 3: 1, 4: 2}, [], {}
    for s in stages:
        seen[s] = seen.get(s, 0) + 1
        out.append((S.STAGES[arm][at[s]], S.DASHES[at[s]] if seen[s] == 1 else (0, (6, 1.6, 1.2, 1.6))))
    return out


# =========================================================================== calibration and scores
def calibration(f: Frames, arm: str) -> Any:
    fig, _ = S.canvas(3.9)
    fig.clear()
    ax = fig.subplot_mosaic([["bins", "scores"], ["rows", "scores"]], height_ratios=[3.2, 1.])
    b, colour = f["bins"], S.ARM[arm]
    ax["bins"].plot([0, 1], [0, 1], color=S.REFERENCE, linewidth=1.2, linestyle=(0, (5, 3)), label="perfect calibration")
    seen = b[b.rows > 0]
    ax["bins"].plot(seen.mean_probability, seen.subscriber_rate, "o-", color=colour, linewidth=1.9, ms=6.5, mec=S.PAPER, mew=1.2, label="observed in each bin")
    S.axis(S.rate_axis(ax["bins"]), "", "Share that subscribed", "Reliability")
    _legend(ax["bins"], "upper left")
    ax["rows"].bar((b.low + b.high) / 2, b.rows, width=(b.high - b.low) * .86, color=colour, alpha=.45)
    S.axis(S.rate_axis(ax["rows"], "x"), "Predicted probability", "Rows", grid="y")
    ax["rows"].set_yscale("symlog", linthresh=10)
    ax["rows"].set_yticks([0, 10, 100, 1000, 10000][:2 + max(0, len(str(int(max(b.rows.max(), 1)))) - 1)])
    _thousands(ax["rows"].yaxis)
    _histogram(ax["scores"], f, "Predicted probability")
    return fig


def _thousands(axis_) -> None:
    from matplotlib.ticker import FuncFormatter, NullLocator
    axis_.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axis_.set_minor_locator(NullLocator())


def scores(f: Frames, name: str) -> Any:
    fig, ax = S.canvas(2.7)
    _histogram(ax, f, name, inside=False)
    S.legend_below(fig, *ax.get_legend_handles_labels())
    h = f["scores"]
    used = [*h.low[h.rows > 0], *h.high[h.rows > 0], *f["cuts"].cut.dropna()]
    if used:
        step = float(h.high.iloc[0] - h.low.iloc[0])
        ax.set_xlim(max(h.low.iloc[0], min(used) - 2 * step), min(h.high.iloc[-1], max(used) + 2 * step))
    return fig


def _histogram(ax, f: Frames, name: str, inside: bool = True) -> None:
    """The scores of each class as shares of that class, so that the smaller one can be seen. Without labels, all rows."""
    h, cuts = f["scores"], f["cuts"]
    edges = np.r_[h.low, h.high.iloc[-1:]]
    if "subscribers" in h:
        for key, colour, said, fill in (("others", S.NEGATIVE, "did not subscribe", .28), ("subscribers", S.POSITIVE, "subscribed", .38)):
            whole = max(int(h[key].sum()), 1)
            ax.stairs(h[key] / whole, edges, color=colour, linewidth=1.5, label=f"{said} ({int(h[key].sum()):,} rows)",
                      linestyle="-" if key == "subscribers" else (0, (4, 1.5)))
            ax.stairs(h[key] / whole, edges, color=colour, alpha=fill, fill=True)
    else:
        ax.stairs(h.rows / max(int(h.rows.sum()), 1), edges, color=S.MUTED, linewidth=1.5, label=f"all {int(h.rows.sum()):,} rows")
        ax.stairs(h.rows / max(int(h.rows.sum()), 1), edges, color=S.MUTED, alpha=.25, fill=True)
    for i, cut in enumerate(sorted(set(cuts.cut.dropna()))):
        ax.axvline(
            cut, color=S.INK, linewidth=1.2, linestyle=(0, (2, 2)),
            label=(f"cut {cut:.3g}" if cuts.cut.nunique() == 1 else f"cuts of the folds, {cuts.cut.min():.3g} to {cuts.cut.max():.3g}") if not i else None)
    S.axis(ax, name, "Share of the class" if "subscribers" in h else "Share of the rows", "Scores by class" if "subscribers" in h else "Scores", grid="y")
    S.percent(ax.yaxis)
    ax.set_xlim(edges[0], edges[-1])
    if inside:                                                       # room for the legend, so that it covers no bar
        ax.set_ylim(0, max(ax.get_ylim()[1], 1e-9) * 1.3)
        _legend(ax, "upper right")


# =========================================================================== the router
def routes(f: Frames, arm: str) -> Any:
    p, r, labelled = f["passes"].set_index("step"), f["routes"].set_index("route"), "subscribers" in f["routes"]
    fig, axes = S.canvas(2.25, 1, 2 if labelled else 1, width_ratios=[2.25, 1] if labelled else [1])
    ax = axes[0] if labelled else axes
    total = int(p.sees["Pass 1"])
    ax.set_xlim(0, total)
    S.axis(ax, "Rows", "", "Each pass sees what the one before it left", grid="x")
    S.counts(ax.xaxis)
    fig.draw_without_rendering()
    share = lambda n, of: f"{n:,} ({n / of:.1%})" if of else f"{n:,}"
    one, two, rest = int(p.routes["Pass 1"]), int(p.routes["Pass 2"]), int(p.sees["Uncertain"])
    seen, left = total - one, one
    _part(ax, 0, 0, one, S.ROUTES["pass1"], f"leans negative: {share(one, total)}", share(one, total), f"{one:,}")
    _part(ax, 0, one, seen, S.SHADE, f"left: {share(seen, total)}", share(seen, total), f"{seen:,}")
    for value, colour, said in ((two, S.ROUTES["pass2"], "leans positive"), (rest, S.ROUTES["uncertain"], "uncertain")):
        if value:
            _part(ax, 1, left, value, colour, f"{said}: {share(value, seen)}", share(value, seen), f"{value:,}")
            left += value
    _names(ax, [f"Pass 1\nsees {total:,}", f"Pass 2\nsees {seen:,}"])
    if labelled:
        side = axes[1]
        for i, key in enumerate(("pass1", "pass2", "uncertain")):
            rate = r.subscriber_rate[key]
            if np.isfinite(rate):
                side.barh(i, rate, height=.5, color=S.ROUTES[key])
                side.text(rate + .004, i, f"{rate:.1%}", va="center", fontsize=8.5, zorder=4, bbox=dict(facecolor=S.PAPER, edgecolor="none", pad=1.2))
            else:
                side.text(0, i, " undefined: no row", va="center", fontsize=8, color=S.MUTED)
        base = r.subscribers.sum() / r.rows.sum() if r.rows.sum() else np.nan
        if np.isfinite(base):
            side.axvline(base, color=S.MUTED, linewidth=1.3, linestyle=(0, (5, 3)))
        S.axis(side, f"Dashed: all rows, {base:.1%}" if np.isfinite(base) else "", "", "Share that subscribed", grid="x")
        _names(side, ["Pass 1", "Pass 2", "Uncertain"])
        side.set_xlim(0, max(.05, np.nanmax([*r.subscriber_rate, 0])) * 1.28)
        S.percent(side.xaxis)
    return fig


# =========================================================================== final actions
def decisions(f: Frames, arm: str) -> Any:
    a = f["by_route"]
    kinds = [k for k in (*S.ACTIONS, NO_ACTION) if k in S.ACTIONS and k != "abstain" or a.rows[a.action == k].sum()]
    looks = {**{k: (c, None) for k, c in S.ACTIONS.items()}, NO_ACTION: (S.NOTHING, "////")}
    fig, ax = S.canvas(2.75)
    ax.set_xlim(0, 1)
    S.axis(ax, "Share of the rows of each line", "", "", grid="x")
    S.percent(ax.xaxis)
    fig.draw_without_rendering()
    names = []
    for i, route in enumerate(("all", "pass1", "pass2", "uncertain")):
        mine = a if route == "all" else a[a.route == route]
        whole = int(mine.rows.sum())
        names.append(f"{'All rows' if route == 'all' else S.ROUTE_NAMES[route]}\n{whole:,} rows")
        left = 0.
        for kind in kinds:
            n = int(mine.rows[mine.action == kind].sum())
            if n and whole:
                _part(ax, i, left, n / whole, looks[kind][0], f"{kind} {n:,} ({n / whole:.1%})", f"{n:,}", hatch=looks[kind][1])
                left += n / whole
        if not whole:
            ax.text(.01, i, "no row takes this route", va="center", fontsize=8, color=S.MUTED)
    _names(ax, names)
    names = {"positive": "positive call", "negative": "negative call", "abstain": "abstain: no call", NO_ACTION: "no final action: no cut met the policy"}
    S.legend_below(fig, [S.swatch(looks[k][0], names[k], dashes=None, **({"hatch": looks[k][1], "edgecolor": S.PAPER} if looks[k][1] else {})) for k in kinds])
    return fig


# =========================================================================== Stage 3 against Stage 4
def changes(f: Frames, arm: str) -> Any:
    c, labelled = f["changes"], "subscribers_found" in f["changes"]
    fig, axes = S.canvas(2.85, 1, 2 if labelled else 1, width_ratios=[1.35, 1] if labelled else [1])
    ax = axes[0] if labelled else axes
    most = max(1, int(c[["to_positive", "to_negative"]].to_numpy().max()))
    parts = (("to_negative", -1, (("subscribers_lost", S.POSITIVE), ("false_positives_removed", S.NEGATIVE))),
             ("to_positive", 1, (("subscribers_found", S.POSITIVE), ("false_positives_added", S.NEGATIVE))))
    for i, row in enumerate(c.itertuples()):
        for key, sign, split in parts:
            left = 0
            for column, colour in split if labelled else ((key, S.MUTED),):
                n = getattr(row, column)
                ax.barh(i, sign * n, left=sign * left, height=.5, color=colour, edgecolor=S.PAPER, linewidth=1.2, hatch=None if sign > 0 or not labelled else
                        "////", alpha=1 if sign > 0 else .72)
                left += n
            ax.text(sign * (left + most * .025), i, f"{getattr(row, key):,}", va="center", ha="left" if sign > 0 else "right", fontsize=8.5)
    ax.axvline(0, color=S.INK, linewidth=1)
    S.axis(ax, "Rows. Left: positive to negative. Right: negative to positive", "", "Calls that Stage 4 changed", grid="x")
    ax.set_xlim(-most * 1.3, most * 1.3)
    S.counts(ax.xaxis)
    ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):,.0f}")
    _names(ax, [S.ROUTE_NAMES[r] for r in c.route])
    if labelled:
        side, m = axes[1], f["measures"]
        for i, row in enumerate(m.itertuples()):
            if not np.isfinite([row.stage3, row.stage4]).all():
                side.text(.02, i, "undefined", va="center", fontsize=8, color=S.MUTED)
            side.plot([row.stage3, row.stage4], [i, i], color=S.REFERENCE, linewidth=1.6, zorder=1)
            side.plot(row.stage3, i, "o", ms=8, color=S.PAPER, mec=S.STAGES[arm][1], mew=2)
            side.plot(row.stage4, i, "o", ms=8, color=S.STAGES[arm][2], mec=S.PAPER, mew=.8)
        S.axis(S.rate_axis(side, "x"), "", "", "Measures of both stages", grid="x")
        _names(side, list(m["what"]))
        S.legend_below(fig, [S.swatch(S.POSITIVE, "subscribed", dashes=None), S.swatch(S.NEGATIVE, "did not subscribe", dashes=None), S.swatch(
            S.PAPER, "Stage 3", "o", None, markeredgecolor=S.STAGES[arm][1], markeredgewidth=2, markersize=7.5), S.swatch(
                S.STAGES[arm][2], "Stage 4", "o", None, markersize=7.5)])
    return fig


# =========================================================================== risk and coverage
def risk_coverage(f: Frames, arm: str) -> Any:
    fig, axes = S.canvas(5.3, 2, 2, sharex=True)
    lines, points = f["curves"], f["points"]
    looks = dict(margin=(S.ARM[arm], "-"), reliability=(S.STAGES[arm][2], (0, (5, 2))), exploratory=(S.ARM[arm], (0, (1, 1.4))),
                 random=(S.REFERENCE, (0, (5, 3))), oracle=(S.REFERENCE, (0, (1, 1.4))))
    marks = dict(native=("o", S.INK), selective=("D", S.INK), preset=("s", S.REFERENCE), own=("*", S.ABSTAIN))
    for ax, (key, title) in zip(axes.flat, (("selective_risk", "Selective risk, (FP + 2 FN) / rows with a call"), ("precision", "Precision of positive calls"),
                                            ("npv", "NPV, precision of negative calls"), ("effective_recall", "Effective recall, of all subscribers"))):
        for name, line in lines.groupby("line", sort=False):
            colour, dashes = looks[line.look.iloc[0]]
            if line[key].notna().any():
                ax.plot(line.coverage, line[key], color=colour, linestyle=dashes, linewidth=1.4 if line.look.iloc[0] in ("random", "oracle") else 1.9,
                        label=name)
        for name, at in points.groupby("point", sort=False):
            m, colour = marks[at.look.iloc[0]]
            several = at.look.iloc[0] == "preset"
            ax.plot(at.coverage, at[key], m, ms=11 if m == "*" else 7, color=colour, mec=S.PAPER, mew=1.1, label="presets, from the left: " + ", ".join(
                str(n).removeprefix("preset ") for n in points.sort_values("coverage").point[points.look == "preset"]) if several else name, zorder=5)
        S.axis(ax, "", "", title)
        ax.margins(y=.12)
        ax.axvspan(0, .5, color=S.SHADE, zorder=0)
        ax.set_xlim(0, 1.03)
        S.percent(ax.xaxis)
    for ax in axes[1]:
        ax.set_xlabel("Coverage: share of rows with a call")
    axes[0, 0].set_ylim(bottom=0)
    named = {n: h for ax in axes.flat for h, n in zip(*ax.get_legend_handles_labels())}
    S.legend_below(fig, list(named.values()), list(named), cols=3)
    return fig


# =========================================================================== configurations and cost
def settings(f: Frames, arm: str) -> Any:
    """One box for each stage: what a change makes necessary."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = S.canvas(1.35)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1)
    ax.axis("off")
    rows = list(f["stages"].itertuples())
    wide = 10 / len(rows)
    for i, r in enumerate(rows):
        busy, out = r.state in ("refit", "score again", "lock"), r.state == "left out"
        ax.add_patch(FancyBboxPatch((i * wide + .08, .1), wide - .3, .8, boxstyle="round,pad=0,rounding_size=.08", mutation_aspect=.4,
                                    facecolor=S.ARM[arm] if r.state == "refit" else S.PAPER, edgecolor=S.ARM[arm] if busy else S.REFERENCE,
                                    linewidth=1.6 if busy else 1.1, linestyle=(0, (3, 2)) if out else "-"))
        ink = S.on(S.ARM[arm]) if r.state == "refit" else S.MUTED if out else S.INK
        lines = [(r.stage, 9.5, "bold"), (r.state, 8.3, "normal")]
        if r.changed:
            lines.append((f"{r.changed} setting{'s' * (r.changed != 1)} changed", 8.3, "normal"))
        for n, (text, size, weight) in enumerate(lines):
            ax.text(i * wide + wide / 2 - .07, .5 + .23 * ((len(lines) - 1) / 2 - n), text, ha="center", va="center", fontsize=size, fontweight=weight,
                    color=ink)
        if i:
            ax.annotate("", (i * wide + .08, .5), (i * wide - .22, .5), arrowprops=dict(arrowstyle="-|>", color=S.MUTED, linewidth=1, shrinkA=0, shrinkB=1))
    return fig


def cost(f: Frames, arm: str) -> Any:
    c = f["stages"]
    fig, (left, right) = S.canvas(.62 + .36 * len(c), 1, 2, width_ratios=[1, 1.3], sharey=True)
    here = "measured_seconds" in c and c.measured_seconds.notna().any()
    series = [("recorded_seconds", S.REFERENCE, "recorded in the sealed run"),
              *([("measured_seconds", S.ARM[arm], "measured in this experiment")] if here else [])]
    longest = max((float(c[k].max()) for k, *_ in series if c[k].notna().any()), default=0.)
    unit, size = next(((u, n) for u, n in (("Hours", 3600), ("Minutes", 60)) if longest >= 3 * n), ("Seconds", 1))
    planned, made = (c[k].fillna(0).to_numpy() for k in ("fits_planned", "fits_made"))
    left.barh(range(len(c)), planned, height=.62, color=S.ARM[arm], alpha=.25)
    left.barh(range(len(c)), made, height=.3, color=S.ARM[arm])
    for n, (key, colour, _) in enumerate(series):
        right.barh(np.arange(len(c)) + (n - (len(series) - 1) / 2) * .34, c[key].fillna(0).to_numpy(float) / size, height=.3, color=colour)
    S.axis(left, "Fits. Light: in the plan. Solid: made" if c.fits_made.notna().any() else "Fits of the whole run", "", "Models fitted", grid="x")
    S.counts(left.xaxis)
    left.set_xlim(0, max(1., planned.max(), made.max()) * 1.05)
    S.axis(right, unit, "", "Time of the steps", grid="x")
    _names(left, list(c.stage))
    right.tick_params(axis="y", length=0)
    right.spines["left"].set_visible(False)
    S.legend_below(fig, [S.swatch(colour, name, dashes=None) for _, colour, name in series])
    return fig


def router(f: Frames, arm: str) -> Any:
    """What each cut of a forest router was chosen from: the share that is right and the share of the subscribers, against the size of the band. Each
    share names its denominator, which the frame ``subscribers`` states."""
    fig, axes = S.canvas(3.5, 1, 2)
    b, chosen, of = (f[k].set_index("step") for k in ("bands", "chosen", "subscribers"))
    whose = {s: f"of all {n:,}" if d == "all" else f"of the {n:,} it learned on" for s, n, d in zip(of.index, of["of"], of.denominator)}
    words = {
        "Pass 1": ("did not subscribe (NPV)", f"subscribers caught, {whose['Pass 1']}", "Share of all fitting rows", "Pass 1 takes the lowest scores"),
        "Pass 2": ("subscribed (precision)", f"subscribers found, {whose['Pass 2']}", "Share of Pass 2's own fitting rows", "Pass 2 takes the highest scores")
    }
    for ax, (step, (right, found, x, title)) in zip(axes, words.items()):
        s = f["sweeps"][f["sweeps"].step == step]
        ax.plot(s.share_routed, s.right, color=S.ARM[arm], linewidth=1.9, label=right)
        ax.plot(s.share_routed, s.subscribers, color=S.STAGES[arm][2], linewidth=1.6, linestyle=(0, (5, 2)), label=found)
        ax.axhline(b.least[step], color=S.REFERENCE, linewidth=1.2, linestyle=(0, (5, 3)), label=f"right: at least {b.least[step]:.0%}")
        ax.axvline(chosen.share_routed[step], color=S.INK, linewidth=1.2, linestyle=(0, (2, 2)), label=f"chosen: {chosen.share_routed[step]:.1%} of them")
        S.axis(S.rate_axis(ax), x, "Share", title)
        S.percent(ax.xaxis)
        S.percent(ax.yaxis)
        _legend(ax, "upper center", fontsize=7.6, ncols=2, bbox_to_anchor=(.5, -.17))
    return fig


# =========================================================================== one customer
def customer(f: Frames, arm: str) -> Any:
    """Each step on a scale of its own. The mark below a scale is the cut of the step. A step without a number is a line of text."""
    p, votes = f["path"], f.get("contributions")
    fig, axes = S.canvas(.5 + .47 * len(p), 1, 2 if votes is not None else 1, width_ratios=[2.15, 1] if votes is not None else [1])
    ax = axes[0] if votes is not None else axes
    ax.set_xlim(-.62, 1.72)
    ax.set_ylim(len(p) - .45, -.75)
    ax.axis("off")
    edge = .12 if votes is None else .2                              # the label of a value stays on its scale
    colours = dict(positive=S.POSITIVE, negative=S.NEGATIVE, uncertain=S.UNCERTAIN, abstain=S.ABSTAIN, none=S.MUTED)
    last = ""
    for i, r in enumerate(p.itertuples()):
        ax.text(-.62, i, r.step if r.step != last else "", va="center", ha="left", fontsize=8.8, fontweight="bold")
        last, final = r.step, r.step == "Policy"
        colour = colours[r.leans]
        if r.kind == "track":
            place = lambda v: (v - r.low) / (r.high - r.low)
            ax.plot([0, 1], [i, i], color=S.GRID, linewidth=5, solid_capstyle="round", zorder=1)
            if r.cut == r.cut and 0 <= place(r.cut) <= 1:
                ax.plot([place(r.cut)] * 2, [i - .07, i + .3], color=S.INK, linewidth=1.5, zorder=2, solid_capstyle="butt")
            ax.plot(place(r.value), i, "o", ms=9.5, color=colour, mec=S.PAPER, mew=1.5, zorder=3, clip_on=False)
            ax.text(-.03, i, f"{r.low:g}", va="center", ha="right", fontsize=6.8, color=S.MUTED)
            ax.text(1.03, i, f"{r.high:g}", va="center", ha="left", fontsize=6.8, color=S.MUTED)
            ax.text(min(max(place(r.value), edge), 1 - edge), i - .3, f"{r.what} {r.value:.3f}", va="center", ha="center", fontsize=7.6)
        else:
            text = r.rule if r.value != r.value else f"{r.what} {r.value:.3g}. {r.rule[0].upper()}{r.rule[1:]}"
            lines = S.textwrap.wrap(text, 62 if votes is None else 36, max_lines=3, placeholder=" ...")    # the table has all of it
            ax.text(0, i, "\n".join(lines), va="center", ha="left", fontsize=7.8)
        if r.outcome:
            ax.plot(1.135, i, "s", ms=8 if final else 6, color=colour, clip_on=False)
            ax.text(1.175, i, r.outcome, va="center", ha="left", fontsize=8.4, fontweight="bold" if final or "native" in r.outcome else "normal")
    if votes is not None:
        side = axes[1]
        side.barh(range(len(votes)), votes.value, height=.42, color=[S.POSITIVE if v > 0 else S.NEGATIVE for v in votes.value])
        for i, v in enumerate(votes.value):
            side.text(v, i, f" {v:+.3f} ", va="center", ha="left" if v >= 0 else "right", fontsize=8)
        side.axvline(0, color=S.INK, linewidth=1)
        most = max(.05, float(np.abs(votes.value).max())) * 1.6
        S.axis(side, f"Together {votes.value.sum():+.3f}, the margin", "", "What each vote adds", grid="x")
        side.set_xlim(-most, most)
        side.locator_params(axis="x", nbins=4)
        _names(side, [t.replace(", ", ",\n") for t in votes.term])
    return fig
