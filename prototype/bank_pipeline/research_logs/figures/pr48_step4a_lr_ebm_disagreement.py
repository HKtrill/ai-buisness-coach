"""PR 48 Commit 4, Step 4A: LR/EBM prediction disagreement (a descriptive figure of existing findings).

Zero fits. It opens no hypothesis, branch or evaluation, and selects nothing. It reads authenticated records only and
writes four files: ``pr48_step4a_lr_ebm_disagreement.{json,png,svg,md}``.

The two panels use DIFFERENT populations and are labelled so:

Panel A: outer common rows (all 32,033 eligible rows of the five outer blocks).
    The PR 47 corrected GLASS cascade's Stage 1 (LR) and Stage 3 (EBM) binary calls, each at its PR 47 fitting-locked
    cut per outer fold, from the sealed G-1 outcome record (Step 4A registry record 15, arrays ``trace.lr_flag``,
    ``trace.ebm_flag``, ``rows``, ``fold``; authenticated by ``Registry.verify(inputs=True)`` and ``load_arrays``).
    Labels come from the Commit 2 comparator-curve seal (``c2_20261220_004101``, authenticated by ``curves.bind``).
    Those outer labels were already released at the comparator release (record 8). They are read here only for
    descriptive cell counts.
Panel B: fitting pools, per outer fold.
    The E1 (disagreement) cell of the registered PR 46 band screen with EBM as the screened model. It is band 0 of ten
    equal-count bands of the fitting-side EBM score (band 0 holds the highest scores), restricted to EBM positive
    calls, split by whether LR disagrees with EBM. The source is the EBM-reference band diagnostic: registered external
    evidence ``pr48_ebm_reference_band_diagnostic.json`` (SHA-256 below), which read 0 outer labels.

Run on the accepted machine (from prototype\\bank_pipeline):
    python -B research_logs\\figures\\pr48_step4a_lr_ebm_disagreement.py --band <evidence>\\pr48_ebm_reference_band_diagnostic.json --out research_logs\\figures

Re-render from the tracked data alone (no data access):
    python -B research_logs/figures/pr48_step4a_lr_ebm_disagreement.py --render research_logs/figures/pr48_step4a_lr_ebm_disagreement.json --out <dir>

``--preview`` computes panel A's row counts only, without labels. It writes ``*_preview`` files marked incomplete and
is never the figure.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

NAME = "pr48_step4a_lr_ebm_disagreement"
KIND = "pr48_step4a_lr_ebm_disagreement_figure"
VERSION = "1.0.0"
BAND_SHA256 = "deeda2953b0304c08855b541b325a25b26db638d53ae3e9b25e98169e4ff73a5"    # amendment-registered evidence
OUTCOME = dict(seq=15, kind="iteration_outcome", scope="glass.iteration1",
               content_sha256="344f997051b2e488627f4dadbac6d61a063d5b94c2d28736f69ac96805585e79")
COMMIT1 = ("c1_20261219_171459", "reference_comparisons")             # Stage 1/3 disagreement total (3,442)
PREVIOUSLY_REPORTED = {"lr_positive_ebm_negative": dict(rows=2981, rate_percent=7.9),
                       "lr_negative_ebm_positive": dict(rows=461, rate_percent=31.9)}
CELLS = (("lr_positive_ebm_positive", 1, 1), ("lr_positive_ebm_negative", 1, 0),
         ("lr_negative_ebm_positive", 0, 1), ("lr_negative_ebm_negative", 0, 0))
Z95 = 1.959963984540054


def require(ok, message):
    if not ok:
        raise SystemExit(f"figure stopped: {message}")


def wilson(k, n, z=Z95):
    """Wilson score interval for k successes in n trials (as stage_value's wilson)."""
    if n == 0:
        return None
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [mid - half, mid + half]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------- panel B: fitting pools (no data access)
def panel_b(band_path):
    require(sha256_file(band_path) == BAND_SHA256, f"{band_path} is not the registered band diagnostic")
    d = json.loads(Path(band_path).read_text(encoding="utf-8"))
    require(d.get("kind") == "pr48_step4a_ebm_reference_band_diagnostic" and d.get("fits") == 0, "unexpected file")
    require(d["data_access"]["outer_labels_read"] == 0, "the band diagnostic read outer labels")
    folds = []
    for k in "01234":
        f = d["arms"]["glass"]["folds"][k]
        item = f["items"]["E1_disagreement"]
        cells = [c for c in f["cells"]["E1_disagreement"]["cells"] if c["band"] == 0 and c["issued"] == 1]
        require(len(cells) == 1, f"fold {k}: one band-0 issued-positive E1 cell expected")
        c = cells[0]
        strata = {}
        for name, s in (("lr_disagrees", c["first"]), ("lr_agrees", c["second"])):
            lo, hi = wilson(s["errors"], s["rows"])
            require(max(abs(lo - s["wilson95"][0]), abs(hi - s["wilson95"][1])) < 1e-9, f"fold {k}: Wilson differs")
            strata[name] = dict(rows=s["rows"], errors=s["errors"], error_rate=s["errors"] / s["rows"],
                                wilson95=s["wilson95"])
        prof = [b for b in f["profile"]["bands"] if b["band"] == 0][0]
        folds.append(dict(fold=int(k), **strata, delta=c["delta"], supported=c["supported"], strong=c["strong"],
                          band0=dict(rows=prof["rows"], subscribers=prof["subscribers"],
                                     ebm_score_range=[prof["score_min"], prof["score_max"]],
                                     ebm_positive_calls=prof["issued_positive"], a0_regions=prof.get("regions")),
                          screen=dict(E1=item["screen"], strong_cells=item["strong_cells"],
                                      supported_cells=item["supported_cells"],
                                      blocks_same_sign=item["folds_same_sign"])))
    return dict(population="fitting pools of each outer fold (fitting rows and fitting labels only; outer labels "
                           "read: 0)",
                cell="E1 (LR call != EBM call), band 0 of ten equal-count tie-preserving bands of the fitting-side "
                     "EBM score (band 0 holds the highest scores), EBM positive calls; error = non-subscriber",
                rule=d["decision_rule"]["screen"], item_rule=d["decision_rule"]["item_outcome"],
                source=dict(name="pr48_ebm_reference_band_diagnostic.json", sha256=BAND_SHA256,
                            registered_in="decision_contract_amendment_v1_1 exposure ledger "
                                          "(step4a_ebm_reference_band_diagnostic)"),
                strong_folds=[f["fold"] for f in folds if f["strong"]], folds=folds,
                screen_outcome=d["summary"]["glass"]["screens"]["E1_disagreement"])


# --------------------------------------------------------------------------- panel A: outer common rows
def panel_a(preview=False):
    import sys
    bank = Path(__file__).resolve().parents[2]                           # prototype/bank_pipeline
    require((bank / "selective_cascade" / "registry.py").is_file(), f"{bank} is not the bank pipeline")
    sys.path.insert(0, str(bank))
    import numpy as np
    from selective_cascade import comparators as C
    from selective_cascade import contract as K
    from selective_cascade import curves as CV
    from selective_cascade import registry as G
    from feature_research import research_records as records
    reg = G.Registry()
    chain = reg.verify(inputs=True)
    rec = chain.find(OUTCOME["kind"], OUTCOME["scope"])
    require(rec is not None and rec["seq"] == OUTCOME["seq"] and rec["content_sha256"] == OUTCOME["content_sha256"],
            "registry record 15 is not the sealed G-1 outcome")
    a = reg.load_arrays(rec)
    rows, fold = np.asarray(a["rows"], np.int64), np.asarray(a["fold"]).astype(int)
    lr, ebm = np.asarray(a["trace.lr_flag"]).astype(bool), np.asarray(a["trace.ebm_flag"]).astype(bool)
    require(len(rows) == 32033 and len(np.unique(rows)) == len(rows), "unexpected outer rows")
    c1 = records.read_run_record(*COMMIT1, root=K.ROOT)
    total = int(c1["arms"]["glass"]["structure"]["disagreement"]["rows"])
    require(int((lr != ebm).sum()) == total, "the trace calls do not reproduce Commit 1's Stage 1/3 disagreements")
    y = None
    if not preview:
        seal = CV.bind(C.SEAL_RUN, content_sha256=C.SEAL_CONTENT, only=("rows", "y", "fold"))["arrays"]
        require(np.array_equal(np.asarray(seal["rows"], np.int64), rows) and
                np.array_equal(np.asarray(seal["fold"]).astype(int), fold), "label rows differ from the trace rows")
        y = np.asarray(seal["y"]).astype(int)
        require(set(np.unique(y)) <= {0, 1}, "labels are not binary")
    cells = {}
    for name, l, e in CELLS:
        m = (lr == bool(l)) & (ebm == bool(e))
        n = int(m.sum())
        cell = dict(lr_call=l, ebm_call=e, rows=n, rows_by_fold=[int(m[fold == k].sum()) for k in range(5)])
        if y is not None:
            s = int(y[m].sum())
            cell.update(subscribers=s, rate=s / n, wilson95=wilson(s, n),
                        subscribers_by_fold=[int(y[m & (fold == k)].sum()) for k in range(5)])
        cells[name] = cell
    checks = dict(disagreements=dict(rows=int((lr != ebm).sum()), commit1=total))
    if y is not None:
        checks["previously_reported"] = {
            k: dict(reported=v, rows_equal=cells[k]["rows"] == v["rows"],
                    rate_rounds_to_reported=round(100 * cells[k]["rate"], 1) == v["rate_percent"])
            for k, v in PREVIOUSLY_REPORTED.items()}
    cuts = {}
    for name in ("lr", "ebm"):
        p, f = np.asarray(a[f"trace.{name}_p"], float), np.asarray(a[f"trace.{name}_flag"]).astype(bool)
        cuts[name] = [dict(fold=k, highest_negative=float(p[(fold == k) & ~f].max()),
                           lowest_positive=float(p[(fold == k) & f].min())) for k in range(5)]
    return dict(population="outer common rows: all 32,033 eligible rows of the five outer blocks",
                calls="PR 47 corrected GLASS cascade: Stage 1 (LR) and Stage 3 (EBM) binary calls, each at its PR 47 "
                      "fitting-locked cut per outer fold",
                rows=int(len(rows)), subscribers=None if y is None else int(y.sum()),
                base_rate=None if y is None else float(y.mean()), cells=cells, checks=checks,
                observed_boundaries=cuts,
                sources=dict(calls=dict(registry_record=OUTCOME, arrays=["rows", "fold", "trace.lr_flag",
                                                                         "trace.ebm_flag", "trace.lr_p", "trace.ebm_p"]),
                             labels=None if y is None else dict(seal_run=C.SEAL_RUN, seal_content_sha256=C.SEAL_CONTENT,
                                                               exposure="released at the comparator release (record 8)"),
                             disagreement_total=dict(record="/".join(COMMIT1),
                                                     at="arms/glass/structure/disagreement/rows")),
                complete=y is not None)


# --------------------------------------------------------------------------- rendering
SERIES = dict(lr_agrees=("#257de0", "o", "LR agrees with EBM"), lr_disagrees=("#f47230", "s", "LR disagrees with EBM"))
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be",
        "#1757ac", "#0f4a96", "#0e3d7e"]


def render(data, out_dir, stem):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    plt.rcParams.update({"svg.hashsalt": NAME, "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": GRID,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})
    A, B = data["panel_a"], data["panel_b"]
    fig = plt.figure(figsize=(12.6, 6.0), dpi=200)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.28, left=0.07, right=0.97, top=0.80, bottom=0.235)
    ax, bx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    norm = Normalize(0.0, 0.5)
    for i, l in enumerate((1, 0)):
        for j, e in enumerate((1, 0)):
            name = [n for n, ll, ee in CELLS if ll == l and ee == e][0]
            c = A["cells"][name]
            rate = c.get("rate")
            color = cmap(norm(rate)) if rate is not None else "#efefef"
            ax.add_patch(plt.Rectangle((j + 0.012, 1 - i + 0.012), 0.976, 0.976, color=color, lw=0))
            dark = rate is not None and norm(rate) >= 0.62            # white ink only on dark steps
            ink = "#ffffff" if dark else TEXT
            ax.text(j + 0.5, 1 - i + 0.66, f"n = {c['rows']:,}", ha="center", va="center", fontsize=11.5,
                    fontweight="bold", color=ink)
            if rate is None:
                ax.text(j + 0.5, 1 - i + 0.38, "subscribers: pending", ha="center", va="center", fontsize=9,
                        color=ink)
            else:
                lo, hi = c["wilson95"]
                ax.text(j + 0.5, 1 - i + 0.42, f"{c['subscribers']:,} subscribers", ha="center", va="center",
                        fontsize=10, color=ink)
                ax.text(j + 0.5, 1 - i + 0.22, f"{100 * rate:.1f}%  [{100 * lo:.1f}, {100 * hi:.1f}]", ha="center",
                        va="center", fontsize=9, color=ink)
    ax.set_xlim(0, 2), ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5], ["EBM positive", "EBM negative"]), ax.set_yticks([1.5, 0.5], ["LR positive",
                                                                                           "LR negative"])
    ax.tick_params(length=0, labelsize=10, labelcolor=TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Stage 3 (EBM) call", color=TEXT2), ax.set_ylabel("Stage 1 (LR) call", color=TEXT2)
    base = "" if A.get("base_rate") is None else f"; base rate {100 * A['base_rate']:.1f}%"
    ax.set_title(f"A  Outer common rows (n = {A['rows']:,}{base})\nsubscription rate [Wilson 95%] by LR and EBM call",
                 loc="left", fontsize=10.5, color=TEXT)
    if A.get("base_rate") is not None:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = fig.colorbar(sm, ax=ax, fraction=0.045, pad=0.03, ticks=[0, .1, .2, .3, .4, .5])
        cb.ax.set_yticklabels([f"{int(100 * t)}%" for t in (0, .1, .2, .3, .4, .5)], fontsize=8, color=TEXT2)
        cb.outline.set_visible(False)
        cb.set_label("subscription rate", color=TEXT2, fontsize=8.5)
    # panel B
    folds = B["folds"]
    for name, dx in (("lr_agrees", -0.12), ("lr_disagrees", 0.12)):
        color, marker, label = SERIES[name]
        for f in folds:
            s = f[name]
            x, r, (lo, hi) = f["fold"] + dx, s["error_rate"], s["wilson95"]
            bx.plot([x, x], [lo, hi], color=color, lw=2, solid_capstyle="round", zorder=2)
            filled = name == "lr_agrees" or f["strong"]
            bx.plot([x], [r], marker=marker, ms=8, mfc=color if filled else "#ffffff", mec=color, mew=2,
                    zorder=3, ls="none")
        bx.plot([], [], marker=marker, ms=7, color=color, ls="none", label=label)
    last = folds[-1]
    for name in ("lr_agrees", "lr_disagrees"):
        color, _, label = SERIES[name]
        bx.text(4.36, last[name]["error_rate"], label.replace(" with EBM", ""), color=TEXT, fontsize=8.5,
                va="center", ha="left")
    bx.set_xlim(-0.45, 5.2), bx.set_ylim(0.35, 0.92)
    bx.set_xticks(range(5), [f"fold {f['fold']}" + ("" if f["strong"] else " (not strong)") +
                             f"\nn = {f['lr_disagrees']['rows']} / {f['lr_agrees']['rows']:,}" for f in folds],
                  fontsize=8.3)
    bx.set_yticks([.4, .5, .6, .7, .8, .9], ["40%", "50%", "60%", "70%", "80%", "90%"])
    bx.grid(axis="y", color=GRID, lw=0.8), bx.set_axisbelow(True)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    bx.tick_params(length=0)
    bx.set_ylabel("EBM error rate (non-subscriber share)", color=TEXT2)
    bx.set_xlabel("rows: LR disagrees / LR agrees", color=TEXT2, fontsize=8.5)
    bx.set_title("B  Fitting pools: band 0 (highest EBM scores), EBM positive calls\nEBM error [Wilson 95%] by LR "
                 "agreement (filled = strong cell, hollow = not)", loc="left", fontsize=10.5, color=TEXT)
    bx.legend(loc="upper left", frameon=False, fontsize=8.5, ncol=2)
    note = ("A and B use different populations. A: PR 47 Stage 1/3 calls at their fitting-locked cuts, Step 4A registry "
            "record 15; labels from the Commit 2 curve seal (released at record 8).\nB: registered EBM-reference band "
            "diagnostic (fitting rows and labels only; 0 outer labels read). Strong in folds "
            f"{', '.join(str(k) for k in B['strong_folds'])}, but E1 was negative in every fold: a positive fold needs "
            ">= 3 strong cells\nand at most 2 occurred. Fitting pools overlap across folds, so this is not independent "
            "replication. Descriptive only: no hypothesis, branch or evaluation is opened.")
    fig.text(0.07, 0.018, note, fontsize=7.6, color=TEXT2, ha="left", va="bottom")
    fig.suptitle("PR 48 Step 4A: LR/EBM prediction disagreement in the GLASS arm", x=0.07, y=0.965, ha="left",
                 fontsize=12.5, fontweight="bold", color=TEXT)
    if not data["panel_a"]["complete"]:
        fig.text(0.5, 0.5, "PREVIEW: subscriber counts pending", fontsize=30, color="#d0d0d0", ha="center",
                 va="center", rotation=18, alpha=0.6, zorder=10)
    paths = {}
    for ext, kw in (("png", dict(metadata={"Software": None})), ("svg", dict(metadata={"Date": None,
                                                                                         "Creator": None}))):
        p = Path(out_dir) / f"{stem}.{ext}"
        fig.savefig(p, format=ext, facecolor="#ffffff", **kw)
        paths[ext] = p
    plt.close(fig)
    return paths


def markdown(data):
    A, B = data["panel_a"], data["panel_b"]
    lines = [f"![LR/EBM disagreement](prototype/bank_pipeline/research_logs/figures/{NAME}.png)", "",
             "**Figure. LR/EBM prediction disagreement in the GLASS arm (descriptive; different populations per "
             "panel).** A: outer common rows (n = 32,033), PR 47 Stage 1 (LR) by Stage 3 (EBM) calls at their "
             "fitting-locked cuts. B: fitting pools, band 0 (highest EBM scores) of EBM positive calls, EBM error "
             "with and without LR disagreement. E1 was negative in every fold under the registered band screen.", "",
             "| LR call | EBM call | Rows | Subscribers | Rate [Wilson 95%] |", "|---|---|---:|---:|---|"]
    for name, l, e in CELLS:
        c = A["cells"][name]
        rate = "pending" if c.get("rate") is None else (f"{100 * c['rate']:.1f}% [{100 * c['wilson95'][0]:.1f}, "
                                                        f"{100 * c['wilson95'][1]:.1f}]")
        lines.append(f"| {'positive' if l else 'negative'} | {'positive' if e else 'negative'} | {c['rows']:,} | "
                     f"{'pending' if c.get('subscribers') is None else format(c['subscribers'], ',')} | {rate} |")
    lines += ["", "| Fold | LR disagrees: errors / rows | LR agrees: errors / rows | Strong cell |",
              "|---|---:|---:|---|"]
    for f in B["folds"]:
        d, a = f["lr_disagrees"], f["lr_agrees"]
        lines.append(f"| {f['fold']} | {d['errors']} / {d['rows']} ({100 * d['error_rate']:.1f}%) | {a['errors']:,} / "
                     f"{a['rows']:,} ({100 * a['error_rate']:.1f}%) | {'yes' if f['strong'] else 'no'} |")
    return "\n".join(lines) + "\n"


def write_new(path, data):
    """Write ``data`` (bytes) unless a different file already exists there."""
    p = Path(path)
    if p.exists():
        require(p.read_bytes() == data, f"{p} exists with different content (rerun with --replace)")
        return "unchanged"
    p.write_bytes(data)
    return "written"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--band", help="pr48_ebm_reference_band_diagnostic.json (registered external evidence)")
    ap.add_argument("--render", help="re-render from an existing data JSON (no data access)")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--preview", action="store_true", help="panel A row counts only (no labels); *_preview files")
    ap.add_argument("--replace", action="store_true", help="replace existing outputs that differ")
    a = ap.parse_args()
    out = Path(a.out)
    require(out.is_dir(), f"{out} is not a folder")
    if a.render:
        data = json.loads(Path(a.render).read_text(encoding="utf-8"))
    else:
        require(a.band, "--band is required unless --render is given")
        data = dict(kind=KIND, version=VERSION, fits=0, role="descriptive visualization of existing findings: no "
                    "hypothesis, branch, selection or evaluation", panel_a=panel_a(a.preview), panel_b=panel_b(a.band))
        data["script_sha256"] = sha256_file(Path(__file__))
    stem = NAME + ("_preview" if not data["panel_a"]["complete"] else "")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        paths = render(data, tmp, stem)
        files = {f"{stem}.json": (json.dumps(data, indent=1) + "\n").encode("utf-8"),
                 f"{stem}.md": markdown(data).encode("utf-8"),
                 f"{stem}.png": paths["png"].read_bytes(), f"{stem}.svg": paths["svg"].read_bytes()}
    status = {}
    for fname, blob in files.items():
        if a.replace and (out / fname).exists():
            (out / fname).unlink()
        status[fname] = dict(status=write_new(out / fname, blob), sha256=hashlib.sha256(blob).hexdigest())
    print(json.dumps(dict(complete=data["panel_a"]["complete"], files=status,
                          checks=data["panel_a"].get("checks")), indent=1))


if __name__ == "__main__":
    main()
