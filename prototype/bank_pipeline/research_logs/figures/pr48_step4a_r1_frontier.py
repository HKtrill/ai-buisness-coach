"""PR 48 Commit 4, Step 4A: the Pass 2 precision/support frontier behind R-1 (a descriptive figure, zero fits).

It opens no hypothesis, branch or evaluation and selects nothing. It reads two authenticated inputs and writes four
files, ``pr48_step4a_r1_frontier.{json,png,svg,md}``:

* G-2's zero-fit extraction (``pr48_g2_extract_20261223_123731``, fitting rows only; its SHA256SUMS digest is pinned
  below), from which every admissible Pass 2 rule of the depth-3 language is enumerated on each fold's Commit 2 Pass 2
  population (``selective_cascade.corrections.pass2_frontier``);
* that module's frontier report on the same extraction (``pass2_frontier.json``), for the exact CBC optima.

Top row: every Pass 2 rule admissible at R-1's per-rule floors (precision >= 0.15, support >= 15), support against
precision, depth 2 and depth 3, with the loss break-even (0.33), R-1's union floor (0.20) and rule floor (0.15), and
the union supports (50 for R-1, 75 registered); the rules of the optimum under R-1's obligations are ringed. Bottom
left: the Pass 2 precision-coverage frontier, the fitting rows a Pass 2 selection issues (deployed after the Commit 2
Pass 1) as its union precision floor falls from 0.33 to 0.15. Bottom right: Pass 1's rows routed as its union NPV
floor falls (real generator and selector, in-sample). All values are in-sample fitting-side bounds, not outcomes.

Run (from prototype\\bank_pipeline):
    python -B research_logs\\figures\\pr48_step4a_r1_frontier.py --extract <folder> --frontier <pass2_frontier.json> --out research_logs\\figures
Re-render from the tracked data alone:
    python -B research_logs/figures/pr48_step4a_r1_frontier.py --render research_logs/figures/pr48_step4a_r1_frontier.json --out <dir>
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

NAME = "pr48_step4a_r1_frontier"
KIND = "pr48_step4a_r1_frontier_figure"
VERSION = "1.0.0"
EXTRACT = "pr48_g2_extract_20261223_123731"
EXTRACT_SUMS_SHA256 = "29908908972590bd703e75bfc968235339915c8422ee287c2bf89cbace9f697a"
R1_KEY = "R-1 (diagnostic obligations)"
LOOSE_LEVEL = "rule 0.15/15"
FOLD_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {2: ("#257de0", "o", "depth 2"), 3: ("#f47230", "s", "depth 3")}



def require(ok, message):
    if not ok:
        raise SystemExit(f"figure stopped: {message}")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def compute(extract, frontier):
    bank = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(bank))
    import numpy as np
    from selective_cascade.corrections import pass2_frontier as F
    from selective_cascade.corrections import stage2_dev as D
    extract, frontier = Path(extract), Path(frontier)
    require(extract.name == EXTRACT and sha256_file(extract / "SHA256SUMS.txt") == EXTRACT_SUMS_SHA256,
            f"{extract} is not the pinned G-2 extraction")
    ex = D.load_extract(extract)                                           # every file against its SHA256SUMS
    fr = json.loads(frontier.read_text(encoding="utf-8"))
    require(fr.get("kind") == "pr48_pass2_frontier" and fr.get("estimator_fits") == 0 and fr["r1"] == F.R1,
            "not a pass2_frontier report with R-1's obligations")
    lang, folds = None, []
    for k in range(5):
        f = ex["folds"][k]
        X, y, p2 = f["X"].to_numpy().astype(bool), np.asarray(f["y"], bool), np.asarray(f["pass2"], bool)
        lang = lang or F.Language(list(f["X"].columns))
        pop = F.Population(X[p2], y[p2], int(y.sum()), lang)
        idx = pop.admissible(**F.R1)                                         # R-1's per-rule floors
        rules = [dict(definition=lang.name(i), depth=int(lang.depth[i]), support=int(pop.sup[i]),
                      subscribers=int(pop.tp[i])) for i in idx]
        g = fr["folds"][str(k)]
        p, a = g["pass2_population"], g["arbiter_population"]
        require(p["summary"]["rows"] == pop.n and p["summary"]["subscribers"] == pop.P,
                f"fold {k}: the frontier report is not on this extraction")
        opt = p["frontier"]["grid"][R1_KEY]
        loose = [dict(p_union=e["p_union"], s_union=e["s_union"], status=e["status"],
                      rows=(e.get("integrated") or {}).get("pass2_rows"),
                      subscribers=(e.get("integrated") or {}).get("pass2_subscribers"))
                 for name, e in p.get("loose", {}).items() if name.startswith(LOOSE_LEVEL + " ")]
        p1 = [dict(level=name, pass1_rows=e["filter_pass1"]["pass1_rows"], npv=e["filter_pass1"]["npv"],
                   pass1_npv=e["filter_pass1"]["pass1_npv"], union_npv=e["overrides"].get("min_union_npv_pass1", 0.957))
              for name, e in ((fr.get("pass1_levels") or {}).get("folds", {}).get(str(k)) or {}).items()]
        folds.append(dict(fold=k, pass2_rows=pop.n, pass2_subscribers=pop.P, rules=rules, loose=loose, pass1=p1,
                          registered=p["frontier"]["grid"]["registered"]["status"],
                          r1=dict(status=opt["status"], rows=opt["rows"], subscribers=opt["subscribers"],
                                  rules=[r["definition"] for r in opt["rules"]]),
                          no_pass1=dict(status=a["frontier"]["grid"][R1_KEY]["status"],
                                        rows=a["frontier"]["grid"][R1_KEY]["rows"],
                                        subscribers=a["frontier"]["grid"][R1_KEY]["subscribers"]),
                          best_at_75=p["frontier"]["max_union_precision_at_registered_support"],
                          null=p.get("null")))
    return dict(kind=KIND, version=VERSION, fits=0, extract=dict(folder=EXTRACT, sums_sha256=EXTRACT_SUMS_SHA256),
                frontier_sha256=sha256_file(frontier),
                role="descriptive visualization of fitting-side feasibility bounds: no hypothesis, branch, selection "
                     "or evaluation", folds=folds)


def render(data, out_dir, stem):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, NullLocator
    plt.rcParams.update({"svg.hashsalt": NAME, "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
    fig = plt.figure(figsize=(13.2, 8.2))
    gs = fig.add_gridspec(2, 10, height_ratios=[1.2, 1], hspace=.5, wspace=.9, left=.055, right=.985, top=.87,
                          bottom=.135)
    axes = [fig.add_subplot(gs[0, 2 * k:2 * k + 2]) for k in range(5)]

    def clean(ax):
        ax.grid(axis="y", color=GRID, lw=.7), ax.set_axisbelow(True), ax.tick_params(length=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    for k, (ax, f) in enumerate(zip(axes, data["folds"])):
        chosen = set(f["r1"]["rules"])
        for d in (3, 2):
            color, marker, label = SERIES[d]
            pts = [r for r in f["rules"] if r["depth"] == d]
            ax.scatter([r["support"] for r in pts], [r["subscribers"] / r["support"] for r in pts], s=30 if d == 2 else 24,
                       c=color, marker=marker, edgecolors="#ffffff", linewidths=.7, zorder=5 if d == 2 else 3,
                       label=label if k == 0 else None)
        sel = [r for r in f["rules"] if r["definition"] in chosen]
        ax.scatter([r["support"] for r in sel], [r["subscribers"] / r["support"] for r in sel], s=120,
                   facecolors="none", edgecolors=TEXT, linewidths=1.2, zorder=6,
                   label="R-1 optimum" if k == 0 else None)
        for yv, ls in ((1 / 3, "--"), (.20, "-"), (.15, ":")):
            ax.axhline(yv, color=TEXT2, lw=1 if ls != "-" else .8, ls=ls, zorder=1)
        for xv, ls in ((50, "-."), (75, (0, (1, 3)))):
            ax.axvline(xv, color=TEXT2, lw=.9, ls=ls, zorder=1)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator()), ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(13, 420), ax.set_ylim(.13, .63)
        ax.set_xticks([15, 25, 50, 75, 150, 300]), ax.set_xticklabels(["15", "25", "50", "75", "150", "300"], fontsize=7.5)
        clean(ax)
        if k:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("rule precision (Pass 2 population)", color=TEXT2)
        n2 = sum(r["depth"] == 2 for r in f["rules"])
        ax.set_title(f"Fold {k}: {len(f['rules'])} admissible", fontsize=9.5, loc="left", color=TEXT)
        ax.set_xlabel("support (rows, log scale)", color=TEXT2, fontsize=8)
    axes[4].text(410, 1 / 3 + .006, "0.33 break-even", ha="right", va="bottom", fontsize=7.2, color=TEXT2)
    axes[4].text(410, .20 + .006, "0.20 R-1 union", ha="right", va="bottom", fontsize=7.2, color=TEXT2)
    axes[4].text(410, .15 + .006, "0.15 R-1 rule", ha="right", va="bottom", fontsize=7.2, color=TEXT2)
    axes[0].text(52, .62, "50 / 75\nunion rows", ha="left", va="top", fontsize=7.2, color=TEXT2)
    fig.legend(loc="upper right", bbox_to_anchor=(.985, .955), ncol=3, frameon=False, fontsize=8.5)

    bx = fig.add_subplot(gs[1, :5])
    levels = [.33, .25, .20, .15]
    for f, color in zip(data["folds"], FOLD_COLORS):
        pts = {e["p_union"]: e for e in f["loose"]}
        ys = [pts[p]["rows"] if p in pts and pts[p]["status"] in ("optimal", "feasible") and pts[p]["rows"] is not None
              else None for p in levels]
        grid = [None] * len(levels)                 # R-1's level solved longer in the frontier grid (rows on the
        if ys[2] is None and f["r1"]["status"] in ("optimal", "feasible"):   # Pass 2 population, hollow marker)
            ys[2] = grid[2] = f["r1"]["rows"]
        none = [i for i, v in enumerate(ys) if v is None]
        bx.plot(range(len(levels)), [np.nan if v is None else v for v in ys], color=color, lw=2, marker="o", ms=6,
                label=f"fold {f['fold']}", zorder=3)
        for i, v in enumerate(grid):
            if v is not None:
                bx.plot([i], [v], marker="o", ms=7, mfc="#ffffff", mec=color, mew=2, zorder=4, ls="none")
        bx.plot(none, [0] * len(none), marker="x", ms=7, mew=2, color=color, ls="none", zorder=4)
    bx.set_xticks(range(4)), bx.set_xticklabels([f"{p:.2f}" for p in levels])
    bx.plot([], [], marker="x", ms=7, mew=2, color=TEXT2, ls="none", label="no selection found")
    bx.plot([], [], marker="o", ms=7, mfc="#ffffff", mec=TEXT2, mew=2, ls="none", label="longer grid solve")
    bx.set_xlabel("Pass 2 union precision floor (rule floors 0.15 / 15; union >= 25 rows at 0.33, >= 50 below)",
                  color=TEXT2, fontsize=8)
    bx.set_ylabel("Pass 2 fitting rows issued", color=TEXT2)
    bx.axvline(2, color=TEXT2, lw=.9, ls="-.", zorder=1)
    bx.text(2.04, bx.get_ylim()[1] * .96, "R-1", fontsize=8, color=TEXT2, va="top")
    clean(bx)
    bx.legend(loc="upper left", frameon=False, fontsize=8)
    bx.set_title("Pass 2: rows issued as the union precision floor falls", fontsize=9.5, loc="left", color=TEXT)

    cx = fig.add_subplot(gs[1, 5:])
    for f, color in zip(data["folds"], FOLD_COLORS):
        if not f["pass1"]:
            continue
        seen = {}
        for e in f["pass1"]:                              # one point per union-NPV level: the first (simplest) level
            seen.setdefault(e["union_npv"], e)
        xs = sorted(seen, reverse=True)
        cx.plot(range(len(xs)), [seen[x]["pass1_rows"] for x in xs], color=color, lw=2, marker="o", ms=6, zorder=3,
                label=f"fold {f['fold']}")
        cx.set_xticks(range(len(xs))), cx.set_xticklabels([f"{x:.3f}".rstrip("0") for x in xs])
    cx.set_xlabel("Pass 1 union NPV floor (other Pass 1 gates at GLASS-A0's except at 0.93)", color=TEXT2, fontsize=8)
    cx.set_ylabel("Pass 1 fitting rows routed (in-sample)", color=TEXT2)
    cx.axvline(1, color=TEXT2, lw=.9, ls="-.", zorder=1)
    clean(cx)
    cx.set_title("Pass 1: rows routed as its union NPV floor falls", fontsize=9.5, loc="left", color=TEXT)
    fig.suptitle("GLASS two-pass frontier on fitting rows: what each pass can issue as its floors are loosened "
                 "(zero fits)", x=.055, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(.055, .008, "In-sample feasibility bounds from G-2's zero-fit extraction, not outcomes. Pass 2 optima: CBC "
             "with gapRel 0; x: no selection found (infeasible, or no incumbent within the time limit); hollow (if any): the "
             "longer grid solve.\nPass 1: the real generator and selector, equal feature order. R-1 (amendment 1.2.0): "
             "Pass 2 rules >= 0.15 / 15, union >= 0.20 and >= 50 rows, one rule; Pass 1 union NPV 0.95.\nGLASS floors "
             "(precision 0.33, NPV 0.957, effective recall 0.63) are references. R-1's outer development result (Pass 2 "
             "precision 0.100 against 0.20 in-sample) is in pr48_step4a_r1_routing.", fontsize=7.6,
             color=TEXT2, ha="left", va="bottom")
    out = {}
    for ext, kw in (("png", dict(dpi=160)), ("svg", dict(metadata={"Date": None}))):
        path = Path(out_dir) / f"{stem}.{ext}"
        fig.savefig(path, format=ext, facecolor="#ffffff", **kw)
        out[ext] = path
    plt.close(fig)
    return out


def markdown(data):
    lines = [f"# {NAME} (zero fits; fitting-side bounds)", "",
             "Pass 2 (Commit 2 Pass 2 population; rows issued after the Commit 2 Pass 1, rows / subscribers):", "",
             "| fold | admissible at 0.15 / 15 | union 0.33 | 0.25 | 0.20 (R-1) | 0.15 | R-1 optimum on the population |",
             "|---|---|---|---|---|---|---|"]
    for f in data["folds"]:
        pts = {e["p_union"]: e for e in f["loose"]}
        cell = lambda p: (f"{pts[p]['rows']} / {pts[p]['subscribers']}" if p in pts and pts[p]["status"] in
                          ("optimal", "feasible") and pts[p]["rows"] is not None
                          else (pts[p]["status"] if p in pts else "-"))   # noqa: E731
        r1 = f"{f['r1']['rows']} / {f['r1']['subscribers']}" if f["r1"]["status"] in ("optimal", "feasible") else f["r1"]["status"]
        lines.append(f"| {f['fold']} | {len(f['rules'])} | {cell(.33)} | {cell(.25)} | {cell(.2)} | {cell(.15)} | {r1} |")
    lines += ["", "Pass 1 (in-sample, real generator and selector): rows routed / integrated NPV", "",
              "| fold | " + " | ".join(e["level"] for e in data["folds"][0]["pass1"]) + " |",
              "|---|" + "---|" * len(data["folds"][0]["pass1"])]
    for f in data["folds"]:
        lines.append(f"| {f['fold']} | " + " | ".join(f"{e['pass1_rows']} / {e['npv']:.4f}" for e in f["pass1"]) + " |")
    lines += ["", "These are fitting-side bounds, not outcomes. R-1's outer development result is in "
              "[pr48_step4a_r1_routing](pr48_step4a_r1_routing.md)."]
    return "\n".join(lines) + "\n"


def write_new(path, data):
    p = Path(path)
    if p.exists():
        require(p.read_bytes() == data, f"{p} exists with different content (rerun with --replace)")
        return "unchanged"
    p.write_bytes(data)
    return "written"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract", help="G-2's extraction folder (pinned)")
    ap.add_argument("--frontier", help="pass2_frontier.json on that extraction")
    ap.add_argument("--render", help="re-render from an existing data JSON (no data access)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    require(out.is_dir(), f"{out} is not a folder")
    if a.render:
        data = json.loads(Path(a.render).read_text(encoding="utf-8"))
    else:
        require(a.extract and a.frontier, "--extract and --frontier are required unless --render is given")
        data = compute(a.extract, a.frontier)
        data["script_sha256"] = sha256_file(Path(__file__))
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        paths = render(data, tmp, NAME)
        files = {f"{NAME}.json": (json.dumps(data, indent=1) + "\n").encode("utf-8"),
                 f"{NAME}.md": markdown(data).encode("utf-8"),
                 f"{NAME}.png": paths["png"].read_bytes(), f"{NAME}.svg": paths["svg"].read_bytes()}
    status = {}
    for fname, blob in files.items():
        if a.replace and (out / fname).exists():
            (out / fname).unlink()
        status[fname] = dict(status=write_new(out / fname, blob), sha256=hashlib.sha256(blob).hexdigest())
    print(json.dumps(dict(complete=True, files=status, folds={f["fold"]: f["r1"]["status"] for f in data["folds"]}),
                     indent=1))


if __name__ == "__main__":
    main()
