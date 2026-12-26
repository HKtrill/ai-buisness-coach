"""Four figures of the evidence notebook, drawn from the committed records alone (the PR 47 style and arm colours). Each says
what it shows and on which rows; none selects anything.

* ``tradeoff``: selective risk against coverage, with every policy at its own locked point.
* ``axes``: the paired contrasts of the three policies locked in every fold, with their simultaneous intervals.
* ``folds``: coverage, precision, NPV and effective recall in each outer fold.
* ``shift``: the change from the fitting rows to the outer rows, fold by fold."""
from __future__ import annotations

from typing import Any, Mapping

from selective5b.figures import ARM, INK, MUTED, REFERENCE, _plt, _style

from ..model_evidence import dependencies as D

SCOPE = "Development evidence on 32,033 exposed outer rows (3,697 subscribers); descriptive."
NAMES = dict(coverage="Coverage", precision="Precision", npv="NPV", effective_recall="Effective recall",
             selective_risk_fp1_fn2="Selective risk (benefit = lower)")
TITLE = dict(glass="GLASS", opaque="OPAQUE")


def _note(fig, text: str) -> None:
    import textwrap
    w, h = fig.get_size_inches()
    lines = textwrap.wrap(f"{text} {SCOPE}", int(w * 17))
    bottom = (.14 * len(lines) + .10) / h
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))
    fig.text(.01, .012, "\n".join(lines), color=MUTED, fontsize=6.5, ha="left", va="bottom")


def _legend(fig, handles, ncols: int) -> None:
    fig.legend(handles=handles, frameon=False, fontsize=7, loc="outside upper center", ncols=ncols, labelcolor=INK)


#: where each policy's label sits, in points from its marker: the GLASS policies nearly coincide
LABEL = {"GLASS-A0": (-62, -30), "G-1": (-40, -46), "R-1": (-14, -62), "OPAQUE-A0": (4, -34), "A0-L": (-34, -34),
         "OPAQUE-B0": (6, -34)}


def _policies(arm: str):
    return [p for p, v in D.POLICIES.items() if v.arm == arm and p != "G-2"]


def tradeoff(c5: Mapping[str, Any], final: Mapping[str, Any]):
    plt = _plt()
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.6), layout="constrained", sharey=True)
    for ax, arm in zip(axs, ("glass", "opaque")):
        curves = [(name, c5["frontiers"][arm][name]["grid"], style, REFERENCE, f"{name} ordering")
                  for name, style in (("reliability", "-"), ("margin", "--"))]
        curves += [(name, final["panel"]["deferral"][arm][name], ":", "#b5b5b5", f"{name} deferral") for name in ("random", "oracle")]
        for name, grid, style, colour, text in curves:
            pts = sorted((g["coverage"], g["selective_risk"]) for g in grid.values())
            ax.plot(*zip(*pts), style, color=colour, linewidth=1.5)
            x, y = pts[0]
            ax.annotate(text, (x, y), xytext=(0, -9 if name == "random" else 4), textcoords="offset points", fontsize=6.5, color=MUTED)
        kept = c5["references"][arm]["kept"]
        ax.plot(kept["coverage"], kept["selective_risk"], "D", ms=7, color=INK, mec="white", mew=1)
        for c, m in (("C_ref", "s"), ("C_std", "^")):
            x = c5["comparators"][arm][c]["pooled"]
            if x:
                ax.plot(x["coverage"], x["selective_risk"], m, ms=7, color=REFERENCE, mec="white", mew=1)
        for p in _policies(arm):
            v = c5["policies"][p]
            at = (v["pooled"]["coverage"], v["pooled"]["selective_risk"])
            ax.plot(*at, "o", ms=8, color=ARM[arm], mfc=ARM[arm] if v["locked"] else "white", mew=1.4)
            ax.annotate(p, at, xytext=LABEL[p], textcoords="offset points", ha="center", fontsize=7.5, color=INK,
                        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=.6, shrinkB=4))
        _style(ax, "Coverage (share of rows answered)", "Selective risk, (FP + 2 FN) / answered rows" if arm == "glass" else None,
               TITLE[arm])
        ax.set_xlim(.48, 1.02)
        ax.set_ylim(-.012, .41)
    mark = dict(linestyle="", markersize=7)
    _legend(fig, [Line2D([], [], marker="o", color=INK, label="PR 48 policy, locked in every fold", **mark),
                  Line2D([], [], marker="o", color=INK, markerfacecolor="white", label="PR 48 policy, a fold without a lock", **mark),
                  Line2D([], [], marker="D", color=INK, label="kept PR 47 reference", **mark),
                  Line2D([], [], marker="s", color=REFERENCE, label="C_ref", **mark),
                  Line2D([], [], marker="^", color=REFERENCE, label="C_std (OPAQUE only)", **mark)], 5)
    _note(fig, "Lower is better. Each policy sits at the point its own fitting rows locked. The grey curves defer rows of the "
               "corrected cascade, read at every 0.05 of coverage. A low risk can come from answering few subscribers: along the "
               "reliability ordering, effective recall falls towards zero, so read risk together with recall.")
    return fig


def axes(c5: Mapping[str, Any], final: Mapping[str, Any]):
    plt = _plt()
    from matplotlib.lines import Line2D
    shown = [p for p in D.POLICIES if c5["policies"][p]["locked"]]
    fig, axs = plt.subplots(1, len(shown), figsize=(9.2, 3.5), layout="constrained", sharey=True)
    for ax, p in zip(axs, shown):
        arm = D.POLICIES[p].arm
        ax.axvline(0, color=INK, linewidth=1)
        for j, (c, off) in enumerate((("C_ref", -.17), ("C_std", .17))):
            x = c5["policies"][p]["contrasts"]["comparators"][c]["axes"]
            for i, axis in enumerate(NAMES):
                if x is None:
                    continue
                v = x[axis]
                lo, hi = v["interval"]
                colour = ARM[arm] if v["demonstrated"] else REFERENCE
                ax.plot([lo, hi], [i + off] * 2, color=colour, linewidth=2)
                ax.plot(v["benefit"], i + off, "os"[j], ms=6, color=colour, mec="white", mew=.8)
        ax.set_yticks(range(len(NAMES)), list(NAMES.values()))
        ax.set_ylim(len(NAMES) - .5, -.5)
        _style(ax, "Benefit of the policy", None, p)
        ax.locator_params(axis="x", nbins=4)
    _legend(fig, [Line2D([], [], marker="o", color=REFERENCE, linestyle="", label="against C_ref (near-feasible)"),
                  Line2D([], [], marker="s", color=REFERENCE, linestyle="", label="against C_std (near-feasible; unavailable for GLASS)")], 2)
    _note(fig, "Horizontal scales differ. Coloured: the 99.5% paired interval lies above zero. That supports a retention label on that one axis; it is not "
               "a qualification, and no interval is adjusted for the three candidates scored per arm.")
    return fig


def folds(c5: Mapping[str, Any], final: Mapping[str, Any]):
    plt = _plt()
    metrics = ("coverage", "precision", "npv", "effective_recall")
    fig, axs = plt.subplots(2, 4, figsize=(9.2, 4.6), layout="constrained")
    for row, arm in zip(axs, ("glass", "opaque")):
        names = _policies(arm)
        for ax, m in zip(row, metrics):
            floor = c5["floors"][arm].get(m, .5 if m == "coverage" else None)
            ax.axvline(floor, color=INK, linewidth=1, linestyle="--")
            for i, p in enumerate(names):
                v = c5["policies"][p]
                for k, f in v["folds"].items():
                    ok = v["fold_choices"][k]["status"] == "locked"
                    ax.plot(f[m], i, "o", ms=6, color=ARM[arm], mfc=ARM[arm] if ok else "white", mew=1.2, alpha=.9)
                ax.plot([v["pooled"][m]] * 2, [i - .3, i + .3], color=INK, linewidth=2)
            ax.set_yticks(range(len(names)), names if m == "coverage" else [])
            ax.set_ylim(len(names) - .5, -.5)
            _style(ax, None, None, f"{TITLE[arm]}: {NAMES[m].lower() if m != 'npv' else 'NPV'}")
            ax.locator_params(axis="x", nbins=4)
    _note(fig, "One dot per outer fold, open where that fold had no feasible lock; the bar is the pooled value and the dashed "
               "line the arm's registered floor (0.50 for coverage). Scales differ between panels.")
    return fig


def shift(c5: Mapping[str, Any], final: Mapping[str, Any]):
    plt = _plt()
    metrics = ("coverage", "precision", "npv", "effective_recall")
    names = _policies("glass") + _policies("opaque")
    fig, axs = plt.subplots(1, 4, figsize=(9.2, 3.1), layout="constrained", sharey=True, sharex=True)
    for ax, m in zip(axs, metrics):
        ax.axvline(0, color=INK, linewidth=1)
        for i, p in enumerate(names):
            v = final["panel"]["policies"][p]["fitting_to_outer"]
            xs = [f[m] for f in v.values() if f and f[m] is not None]
            ax.plot(xs, [i] * len(xs), "o", ms=6, color=ARM[D.POLICIES[p].arm], mec="white", mew=.6)
        ax.set_yticks(range(len(names)), names)
        ax.set_ylim(len(names) - .5, -.5)
        _style(ax, "Outer minus fitting", None, NAMES[m])
    _note(fig, "One dot per fold that has a fitting point; a GLASS fold without a lock has none. Left of zero, the outer rows were worse than the rows the lock was chosen on. "
               "Post-registration for GLASS-A0, OPAQUE-B0 and OPAQUE-A0.")
    return fig


FIGURES = dict(tradeoff=tradeoff, axes=axes, folds=folds, shift=shift)
