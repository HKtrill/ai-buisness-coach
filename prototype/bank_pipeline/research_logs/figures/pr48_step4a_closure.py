"""PR 48 Commit 4, Step 4A closure figures: the GLASS Pass 2 progression and R-1's symbolic routing (zero fits).

Reads authenticated records only and opens no hypothesis, branch or evaluation. Writes eight files:
``pr48_step4a_progression.{json,md,png,svg}`` and ``pr48_step4a_r1_routing.{json,md,png,svg}``.

Sources (every record authenticated by its sidecar and content digest, and bound to the outcome that names it):
    GLASS-A0, G-1, G-2 and R-1 through ``selective_cascade.corrections.r1_report.collect`` (Commit 2 records; registry
    records 15 and 21; refinement-ledger record 3, verified with ``Ledger.verify``);
    R-1's lock and evaluation records (``step4a_corrections/refinement/<run>/r1_locks.json`` and ``r1_evaluation.json``),
    the ones ledger record 3 names.

Fitting-side values are in-sample fitting rows (Pass 2: the selector's population, the OOF remainder). Outer values are
the descriptive outer development evaluation of the 32,033 common outer rows, whose labels were released at the
comparator release (registry record 8). The two are never pooled or compared as like for like.

Run from prototype/bank_pipeline (no data access, no fit):
    python -B research_logs/figures/pr48_step4a_closure.py --out research_logs/figures
Re-render from the tracked data alone:
    python -B research_logs/figures/pr48_step4a_closure.py --render-dir research_logs/figures --out <dir>"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

NAMES = ("pr48_step4a_progression", "pr48_step4a_r1_routing")
KIND = "pr48_step4a_closure_figures"
VERSION = "1.0.0"
FOLDS = tuple(str(k) for k in range(5))
CONFIGS = ("GLASS-A0", "G-1", "G-2", "R-1")
COLORS = {"GLASS-A0": "#257de0", "G-1": "#f47230", "G-2": "#00b894", "R-1": "#f2a600"}
FITTING, OUTER = "#257de0", "#f47230"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
GOOD, BAD = "#9dc8f7", "#f9c3a6"
Z95 = 1.959963984540054


def require(ok, message):
    if not ok:
        raise SystemExit(f"closure figures stopped: {message}")


def sha256_lf(path):
    """SHA-256 of a text file with CRLF normalised to LF (the same on a CRLF checkout)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def wilson(k, n, z=Z95):
    if not n:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, mid - half), min(1.0, mid + half)]


# =========================================================================== data (authenticated records)
def compute(bank):
    sys.path.insert(0, str(bank))
    from feature_research import research_records as records
    from selective_cascade.corrections import r1_report as RR
    from selective_cascade.corrections import refinement as RF
    rep = RR.collect(bank)
    cfg = rep["configurations"]
    for c in CONFIGS:
        require(cfg[c].get("fitting"), f"{c}: its fitting records are not present")
    require(cfg["R-1"]["outcome"]["outcome"] == "scored", "R-1's outcome is not the recorded 'scored'")
    led = RF.Ledger().verify(inputs=False)
    o = next(r for r in led if r["kind"] == "refinement_outcome")
    run = o["body"]["detail"]["run"]
    base = Path(bank) / "research_logs/pr48/step4a_corrections" / RF.ROOT_NAME
    locks = records.read_run_record(run["run_id"], "r1_locks", root=base)
    ev = records.read_run_record(run["run_id"], "r1_evaluation", root=base)
    require(locks["content_sha256"] == run["locks"] and ev["content_sha256"] == run["evaluation"],
            "R-1's lock or evaluation record is not the one ledger record 3 names")

    # ---- progression: Pass 2 at the selector by fold (fitting) and the symbolic passes' outer decisions
    progression = dict(configurations={})
    for c in CONFIGS:
        folds = {}
        for k in FOLDS:
            f = cfg[c]["fitting"]["folds"][k]
            g = (f.get("gates") or {}).get("totals")
            folds[k] = dict(status=f["status"], candidate=f["candidate"],
                            offered=None if g is None else g["candidates"], eligible=None if g is None else g["eligible"],
                            pass2_rules=f["rules"]["pass2"])
        if c == "R-1":
            for k in FOLDS:
                s = locks["folds"][k]["pass2_selection"]
                folds[k].update(union_rows=s["union_rows"], union_subscribers=s["union_positives"])
        o = cfg[c].get("outer")
        outer = None
        if o:
            p1, p2 = o["paths"]["pass1"], o["paths"]["pass2"]
            outer = dict(status=cfg[c]["outcome"]["outcome"], rows=o["rows"], positives=o["positives"], issued=o["issued"],
                         coverage=o["coverage"], precision=o["precision"], npv=o["npv"],
                         effective_recall=o["effective_recall"], tp=o["tp"], fp=o["fp"], tn=o["tn"], fn=o["fn"],
                         pass1=dict(rows=p1["rows"], correct=p1["tn"], leaked=p1["fn"]),
                         pass2=dict(rows=p2["rows"], tp=p2["tp"], fp=p2["fp"]),
                         abstained=o["paths"]["abstain"]["rows"],
                         folds={k: dict(coverage=v["coverage"]) for k, v in (o.get("folds") or {}).items()})
        progression["configurations"][c] = dict(outcome=cfg[c]["outcome"]["outcome"], folds=folds, outer=outer)

    # ---- R-1 routing: each pass, fitting against outer, by fold
    cands = ev["descriptive"]["candidates"]
    routing = dict(folds={})
    for k in FOLDS:
        lf = locks["folds"][k]
        P = lf["points"]
        s = lf["pass2_selection"]
        o_f, o_1, o_2 = (cands[c]["folds"][k] for c in ("filter", "filter+pass1", "filter+pass1+pass2"))
        p1_rows, p1_fn = o_1["kept"] - o_f["kept"], o_1["fn"] - o_f["fn"]
        p2_rows, p2_tp = o_2["kept"] - o_1["kept"], o_2["tp"] - o_1["tp"]
        require(p2_rows == p2_tp + (o_2["fp"] - o_1["fp"]) and o_2["tn"] == o_1["tn"] and o_2["fn"] == o_1["fn"],
                f"fold {k}: Pass 2 adds rows other than positive calls")
        fp1_rows = P["filter+pass1"]["kept"] - P["filter"]["kept"]
        fp1_fn = P["filter+pass1"]["fn"] - P["filter"]["fn"]
        routing["folds"][k] = dict(
            lock=lf["candidate"], rules=dict(pass1=len(lf["rules"]["pass1"]), pass2=len(lf["rules"]["pass2"])),
            fitting=dict(pass1=dict(rows=fp1_rows, leaked=fp1_fn, npv=1 - fp1_fn / fp1_rows),
                         pass2=dict(rows=s["union_rows"], tp=s["union_positives"],
                                    precision=s["union_positives"] / s["union_rows"]),
                         remainder=dict(rows=lf["remainder"]["rows"], positives=lf["remainder"]["positives"],
                                        rate=lf["remainder"]["positives"] / lf["remainder"]["rows"])),
            outer=dict(pass1=dict(rows=p1_rows, leaked=p1_fn, npv=None if not p1_rows else 1 - p1_fn / p1_rows,
                                  wilson95_npv=None if not p1_rows else wilson(p1_rows - p1_fn, p1_rows)),
                       pass2=dict(rows=p2_rows, tp=p2_tp, fp=p2_rows - p2_tp,
                                  precision=None if not p2_rows else p2_tp / p2_rows,
                                  wilson95=wilson(p2_tp, p2_rows))))
    paths = ev["descriptive"]["paths"]
    routing["outer_locked"] = dict(pass1=dict(rows=paths["pass1"]["rows"], leaked=paths["pass1"]["fn"],
                                              recovered=paths["pass1"]["recovered"],
                                              new_errors=paths["pass1"]["new_errors"]),
                                   pass2=dict(rows=paths["pass2"]["rows"], tp=paths["pass2"]["tp"],
                                              fp=paths["pass2"]["fp"], recovered=paths["pass2"]["recovered"],
                                              new_errors=paths["pass2"]["new_errors"]))
    tot = lambda part, key: sum(routing["folds"][k][part][key] for k in FOLDS)   # noqa: E731
    routing["outer_complete"] = dict(pass1=dict(rows=sum(routing["folds"][k]["outer"]["pass1"]["rows"] for k in FOLDS),
                                                leaked=sum(routing["folds"][k]["outer"]["pass1"]["leaked"] for k in FOLDS)),
                                     pass2=dict(rows=sum(routing["folds"][k]["outer"]["pass2"]["rows"] for k in FOLDS),
                                                tp=sum(routing["folds"][k]["outer"]["pass2"]["tp"] for k in FOLDS)))
    del tot
    return dict(kind=KIND, version=VERSION, estimator_fits=0, outer_labels_read="released at registry record 8; "
                "read from the sealed evaluation records only",
                sources=dict(registry_records=rep["registry_records"], refinement_records=rep["refinement_records"],
                             r1_run=run["run_id"], r1_locks=locks["content_sha256"], r1_evaluation=ev["content_sha256"]),
                progression=progression, routing=routing, script_sha256_lf=sha256_lf(__file__))


# =========================================================================== rendering
def _style(plt):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT,
                         "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})


def _clean(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, plt, out_dir, stem):
    paths = {}
    plt.rcParams["svg.hashsalt"] = stem
    for ext, kw in (("png", dict(metadata={"Software": None}, dpi=150)),
                    ("svg", dict(metadata={"Date": None, "Creator": None}))):
        p = Path(out_dir) / f"{stem}.{ext}"
        fig.savefig(p, format=ext, facecolor="#ffffff", **kw)
        paths[ext] = p
    plt.close(fig)
    return paths


def render_progression(data, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    P = data["progression"]["configurations"]
    fig = plt.figure(figsize=(13.2, 6.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.1, .9], wspace=.42, left=.075, right=.985, top=.80, bottom=.29)

    # A: Pass 2 at the selector, by fold (fitting side)
    ax = fig.add_subplot(gs[0, 0])
    for i, c in enumerate(CONFIGS):
        y = len(CONFIGS) - 1 - i
        for j, k in enumerate(FOLDS):
            f = P[c]["folds"][k]
            sel = f["pass2_rules"] > 0
            ax.add_patch(matplotlib.patches.FancyBboxPatch((j + .06, y + .1), .88, .8, boxstyle="round,pad=0,rounding_size=.06",
                                                           facecolor=GOOD if sel else "#f2f2f2", edgecolor="#ffffff", lw=2))
            if f["eligible"] is None:
                top = "not\nrecorded"
            else:
                top = f"{f['eligible']:,} / {f['offered']:,}"
            bottom = f"{f['pass2_rules']} rule{'s' if f['pass2_rules'] != 1 else ''}" if sel else "no selection"
            ax.text(j + .5, y + .62, top, ha="center", va="center", fontsize=7.6, color=TEXT)
            ax.text(j + .5, y + .3, bottom, ha="center", va="center", fontsize=7.6, color=TEXT if sel else TEXT2,
                    fontweight="bold" if sel else "normal")
    ax.set_xlim(0, 5), ax.set_ylim(0, 4)
    ax.set_xticks([j + .5 for j in range(5)], [f"fold {k}" for k in FOLDS])
    ax.set_yticks([len(CONFIGS) - 1 - i + .5 for i in range(len(CONFIGS))], list(CONFIGS))
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("A  Fitting side: Pass 2 at the selector\neligible / offered candidates, and the rules selected",
                 loc="left", fontsize=10.5, color=TEXT)

    # B: the symbolic passes' outer decisions (locked policy, pooled)
    bx = fig.add_subplot(gs[0, 1])
    shown = [c for c in CONFIGS if P[c]["outer"]]
    ys = list(range(len(shown)))[::-1]
    for y, c in zip(ys, shown):
        o = P[c]["outer"]
        segs = [(o["pass1"]["correct"], "#9dc8f7", "Pass 1 correct (non-subscriber)"),
                (o["pass1"]["leaked"], "#1757ac", "Pass 1 leaked subscriber"),
                (o["pass2"]["tp"], "#00b894", "Pass 2 subscriber (TP)"),
                (o["pass2"]["fp"], "#f9a07a", "Pass 2 false positive")]
        left = 0
        for v, col, lab in segs:
            if v:
                bx.barh(y, v, left=left, height=.56, color=col, edgecolor="#ffffff", lw=.8,
                        label=lab if c == "R-1" else None)
            left += v
        txt = f"P1 {o['pass1']['rows']:,} ({o['pass1']['leaked']} leaked)"
        txt += f";  P2 {o['pass2']['rows']} ({o['pass2']['tp']} TP)" if o["pass2"]["rows"] else ";  P2 0"
        bx.text(left + 12, y, txt, va="center", fontsize=8, color=TEXT)
    bx.set_yticks(ys, shown), bx.set_xlim(0, 1250)
    bx.set_xlabel("outer rows issued by the symbolic passes (locked policy, five outer folds pooled)")
    _clean(bx, "x")
    bx.set_title("B  Outer development: what the symbolic passes issue\n(G-2 was not outer-scored: no_op_S3)",
                 loc="left", fontsize=10.5, color=TEXT)
    bx.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, frameon=False, fontsize=8)

    # C: pooled outer coverage, with fold dots
    cx = fig.add_subplot(gs[0, 2])
    for y, c in zip(ys, shown):
        o = P[c]["outer"]
        fc = [v["coverage"] for v in o["folds"].values() if v.get("coverage") is not None]
        cx.scatter(fc, [y] * len(fc), s=18, color=COLORS[c], alpha=.45, edgecolors="none", zorder=3)
        cx.scatter([o["coverage"]], [y], s=70, color=COLORS[c], edgecolors="#ffffff", linewidths=1.5, zorder=4)
        cx.text(o["coverage"], y + .28, f"{100 * o['coverage']:.1f}%  (prec {o['precision']:.3f})", ha="center",
                fontsize=8, color=TEXT)
    cx.set_yticks(ys, shown), cx.set_ylim(-.6, len(shown) - .3), cx.set_xlim(.6, .8)
    cx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    cx.set_xlabel("outer coverage (large: pooled; small: folds)")
    _clean(cx, "x")
    cx.set_title("C  Outer development: coverage", loc="left", fontsize=10.5, color=TEXT)

    fig.suptitle("PR 48 Step 4A: GLASS Pass 2 from inactive (GLASS-A0, G-1, G-2) to operational (R-1)", x=.075, y=.965,
                 ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.text(.075, .012, "A: fitting side (in-sample selector populations; GLASS-A0's gates were not recorded, and its "
             "Pass 2 configuration is G-1's). B, C: descriptive outer development evaluation of the 32,033 common\n"
             "outer rows (labels released at registry record 8), not a test result. R-1 locked both passes in folds 0, 1 "
             "and 3 and the filter alone in folds 2 and 4. GLASS-A0 is shown with its Commit 2\ntrace (fold 3 infeasible); "
             "its Commit 2 record holds no per-fold outer coverage. "
             "No configuration qualified (no exact comparator); none is an economic finding.", fontsize=7.6,
             color=TEXT2, ha="left", va="bottom")
    return _save(fig, plt, out_dir, NAMES[0])


def render_routing(data, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    R = data["routing"]["folds"]
    fig = plt.figure(figsize=(13.2, 5.8))
    gs = fig.add_gridspec(1, 2, wspace=.2, left=.065, right=.985, top=.83, bottom=.24)
    xs = list(range(5))

    ticks = [f"fold {k}\n" + ("lock: P1 + P2" if R[k]["lock"] == "filter+pass1+pass2" else "lock: filter")
             for k in FOLDS]

    # A: Pass 1 union NPV
    ax = fig.add_subplot(gs[0, 0])
    for yv, ls, lab in ((.957, "--", "integrated NPV floor 0.957"), (.95, "-", "R-1 Pass 1 union NPV 0.95")):
        ax.axhline(yv, color=TEXT2, lw=.9, ls=ls, zorder=1, label=lab)
    for j, k in enumerate(FOLDS):
        fi, ou = R[k]["fitting"]["pass1"], R[k]["outer"]["pass1"]
        if ou["npv"] is not None:
            lo, hi = ou["wilson95_npv"]
            ax.plot([j + .12, j + .12], [lo, hi], color=OUTER, lw=1.2, alpha=.55, zorder=2)
            ax.plot([j - .12, j + .12], [fi["npv"], ou["npv"]], color="#cccccc", lw=1.5, zorder=2)
            ax.scatter([j + .12], [ou["npv"]], s=46, color=OUTER, edgecolors="#ffffff", linewidths=1.2, zorder=4,
                       label="outer development [Wilson 95%]" if j == 0 else None)
            ax.text(j + .2, ou["npv"], f"{ou['rows']} rows\n{ou['leaked']} leaked", fontsize=7.2, va="center",
                    color=TEXT)
        ax.scatter([j - .12], [fi["npv"]], s=46, facecolors="#ffffff", edgecolors=FITTING, linewidths=1.8, zorder=4,
                   label="fitting (in-sample union)" if j == 0 else None)
    ax.set_xticks(xs, ticks), ax.set_xlim(-.5, 4.7), ax.set_ylim(.90, 1.0)
    ax.set_ylabel("Pass 1 NPV (non-subscriber calls)")
    _clean(ax)
    ax.legend(loc="upper left", frameon=False, fontsize=7.8, ncol=2)
    ax.set_title("A  Pass 1 (NOT SUBSCRIBE): union NPV, fitting against outer", loc="left", fontsize=10.5, color=TEXT)

    # B: Pass 2 union precision
    bx = fig.add_subplot(gs[0, 1])
    for yv, ls, lab in ((1 / 3, "--", "GLASS precision floor 0.33"), (.20, "-", "R-1 Pass 2 union precision 0.20")):
        bx.axhline(yv, color=TEXT2, lw=.9, ls=ls, zorder=1, label=lab)
    rates = [R[k]["fitting"]["remainder"]["rate"] for k in FOLDS]
    bx.plot(xs, rates, color=TEXT2, lw=1, ls=":", zorder=1, label="subscriber rate of the fitting remainder")
    for j, k in enumerate(FOLDS):
        fi, ou = R[k]["fitting"]["pass2"], R[k]["outer"]["pass2"]
        bx.scatter([j - .12], [fi["precision"]], s=46, facecolors="#ffffff", edgecolors=FITTING, linewidths=1.8, zorder=4,
                   label="fitting (in-sample selection)" if j == 0 else None)
        if ou["rows"]:
            lo, hi = ou["wilson95"]
            bx.plot([j + .12, j + .12], [lo, hi], color=OUTER, lw=1.2, alpha=.55, zorder=2)
            bx.plot([j - .12, j + .12], [fi["precision"], ou["precision"]], color="#cccccc", lw=1.5, zorder=2)
            bx.scatter([j + .12], [ou["precision"]], s=46, color=OUTER, edgecolors="#ffffff", linewidths=1.2, zorder=4,
                       label="outer development [Wilson 95%]" if j == 0 else None)
            bx.text(j + .2, ou["precision"], f"{ou['rows']} rows\n{ou['tp']} TP", fontsize=7.2, va="center",
                    color=TEXT)
        else:
            bx.text(j + .12, .045, "no outer row\nreached Pass 2", fontsize=7.2, va="bottom", ha="center", color=TEXT)
    bx.set_xticks(xs, ticks), bx.set_xlim(-.5, 4.7), bx.set_ylim(-.02, .62)
    bx.set_ylabel("Pass 2 precision (subscriber calls)")
    _clean(bx)
    bx.legend(loc="upper left", frameon=False, fontsize=7.8, ncol=2)
    bx.set_title("B  Pass 2 (SUBSCRIBE): union precision, fitting against outer", loc="left", fontsize=10.5, color=TEXT)

    L = data["routing"]["outer_locked"]
    fig.suptitle("PR 48 Step 4A: R-1's symbolic routing, fitting side against outer development", x=.065, y=.965,
                 ha="left", fontsize=12.5, fontweight="bold", color=TEXT)
    fig.text(.065, .012, "Fitting (hollow): the selector's in-sample population (Pass 2: the OOF remainder; Pass 1: its union "
             "on fitting rows); counts in the table. Outer: the complete candidate in every fold (descriptive in folds 2 and 4, whose locks\n"
             f"are the filter alone). Locked policy, pooled: Pass 2 issued {L['pass2']['rows']} rows with {L['pass2']['tp']} "
             f"subscribers and {L['pass2']['fp']} false positives; {L['pass2']['recovered']} of those subscribers were "
             f"missed by the native PR 47 cascade. Fold 4's Pass 2 rules use score\npredicates whose edges no outer "
             "row of the band reached (discrete calibrated EBM scores). Selection sat at its 0.20 floor in-sample, so "
             "outer shrinkage is expected.", fontsize=7.6, color=TEXT2, ha="left", va="bottom")
    return _save(fig, plt, out_dir, NAMES[1])


def markdown_progression(data):
    P = data["progression"]["configurations"]
    lines = [f"![GLASS Pass 2 progression](prototype/bank_pipeline/research_logs/figures/{NAMES[0]}.png)", "",
             "**Figure. GLASS Pass 2 from inactive to operational.** A (fitting side): eligible / offered Pass 2 "
             "candidates at the selector and the rules selected, by fold. B, C (outer development, descriptive): the "
             "symbolic passes' issued rows and the locked policy's coverage. Outer values are development evidence on "
             "the 32,033 common outer rows, not test results; none is an economic finding.", "",
             "| Configuration | Outcome | Folds with a Pass 2 selection | Outer coverage | Outer precision | Outer NPV "
             "| Outer eff. recall | Pass 1 rows (leaked) | Pass 2 rows (TP / FP) |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for c in CONFIGS:
        p = P[c]
        n = sum(f["pass2_rules"] > 0 for f in p["folds"].values())
        o = p["outer"]
        if o:
            lines.append(f"| {c} | {p['outcome']} | {n} | {100 * o['coverage']:.1f}% | {o['precision']:.3f} | "
                         f"{o['npv']:.3f} | {o['effective_recall']:.3f} | {o['pass1']['rows']:,} ({o['pass1']['leaked']}) | "
                         f"{o['pass2']['rows']} ({o['pass2']['tp']} / {o['pass2']['fp']}) |")
        else:
            lines.append(f"| {c} | {p['outcome']} | {n} | not outer-scored | | | | | |")
    return "\n".join(lines) + "\n"


def markdown_routing(data):
    R = data["routing"]["folds"]
    f3 = lambda v: "-" if v is None else f"{v:.3f}"     # noqa: E731
    lines = [f"![R-1 symbolic routing](prototype/bank_pipeline/research_logs/figures/{NAMES[1]}.png)", "",
             "**Figure. R-1's symbolic routing, fitting side against outer development.** Pass 1 union NPV (A) and Pass "
             "2 union precision (B) by fold: hollow = fitting (in-sample selection), filled = outer development "
             "(complete candidate in every fold; Wilson 95%). Locks: both passes in folds 0, 1 and 3; the filter alone in "
             "folds 2 and 4.", "",
             "| Fold | Lock | Pass 1 fitting rows (leaked), NPV | Pass 1 outer rows (leaked), NPV | Pass 2 fitting rows "
             "(TP), precision | Pass 2 outer rows (TP), precision | Remainder rate (fitting) |",
             "|---|---|---|---|---|---|---:|"]
    for k in FOLDS:
        r = R[k]
        a, b = r["fitting"]["pass1"], r["outer"]["pass1"]
        c, d = r["fitting"]["pass2"], r["outer"]["pass2"]
        lines.append(f"| {k} | {r['lock']} | {a['rows']:,} ({a['leaked']}), {a['npv']:.3f} | {b['rows']} ({b['leaked']}), "
                     f"{f3(b['npv'])} | {c['rows']} ({c['tp']}), {c['precision']:.3f} | {d['rows']} ({d['tp']}), "
                     f"{f3(d['precision'])} | {r['fitting']['remainder']['rate']:.3f} |")
    L, C = data["routing"]["outer_locked"], data["routing"]["outer_complete"]
    lines += ["", f"Locked policy, pooled: Pass 1 {L['pass1']['rows']} rows ({L['pass1']['leaked']} leaked subscribers); "
              f"Pass 2 {L['pass2']['rows']} rows, {L['pass2']['tp']} subscribers, {L['pass2']['fp']} false positives "
              f"(precision {L['pass2']['tp'] / L['pass2']['rows']:.3f}); {L['pass2']['recovered']} of the Pass 2 "
              f"subscribers were missed by the native PR 47 cascade, and Pass 2 introduced {L['pass2']['new_errors']} "
              f"errors the native cascade did not make. Complete candidate in every fold: Pass 1 {C['pass1']['rows']:,} "
              f"rows ({C['pass1']['leaked']} leaked); Pass 2 {C['pass2']['rows']} rows, {C['pass2']['tp']} subscribers."]
    return "\n".join(lines) + "\n"


def write_new(path, blob, replace):
    p = Path(path)
    if p.exists():
        if p.read_bytes() == blob:
            return "unchanged"
        require(replace, f"{p} exists with different content (rerun with --replace)")
        p.unlink()
    p.write_bytes(blob)
    return "written"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bank", default=".", help="prototype/bank_pipeline (default: the current folder)")
    ap.add_argument("--render-dir", help="re-render from the tracked data JSONs in this folder (no record access)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--replace", action="store_true", help="replace existing outputs that differ")
    a = ap.parse_args()
    out = Path(a.out)
    require(out.is_dir(), f"{out} is not a folder")
    if a.render_dir:
        prog = json.loads((Path(a.render_dir) / f"{NAMES[0]}.json").read_text(encoding="utf-8"))
        rout = json.loads((Path(a.render_dir) / f"{NAMES[1]}.json").read_text(encoding="utf-8"))
        data = dict(prog, routing=rout["routing"])
    else:
        data = compute(Path(a.bank).resolve())
    head = {k: data[k] for k in ("kind", "version", "estimator_fits", "outer_labels_read", "sources", "script_sha256_lf")}
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        pp, rp = render_progression(data, tmp), render_routing(data, tmp)
        files = {f"{NAMES[0]}.json": (json.dumps(dict(head, progression=data["progression"]), indent=1,
                                                 sort_keys=True) + "\n").encode("utf-8"),
                 f"{NAMES[0]}.md": markdown_progression(data).encode("utf-8"),
                 f"{NAMES[0]}.png": pp["png"].read_bytes(), f"{NAMES[0]}.svg": pp["svg"].read_bytes(),
                 f"{NAMES[1]}.json": (json.dumps(dict(head, routing=data["routing"]), indent=1,
                                                 sort_keys=True) + "\n").encode("utf-8"),
                 f"{NAMES[1]}.md": markdown_routing(data).encode("utf-8"),
                 f"{NAMES[1]}.png": rp["png"].read_bytes(), f"{NAMES[1]}.svg": rp["svg"].read_bytes()}
    status = {n: dict(status=write_new(out / n, b, a.replace), sha256=hashlib.sha256(b).hexdigest())
              for n, b in files.items()}
    print(json.dumps(dict(complete=True, estimator_fits=0, files=status), indent=1))


if __name__ == "__main__":
    main()
