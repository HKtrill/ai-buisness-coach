"""The exhibits that a fresh clone can show: diagrams, the recorded results of both arms, configurations, fits and time. And what holds for every
exhibit: one look, figures that can be read, numbers that a second run repeats, and no effect on anything."""
from __future__ import annotations

import ast
import importlib
import itertools
import json
import os
import pkgutil
import re
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cascade_workbench import manifest as M
from cascade_workbench import planning as PL
from cascade_workbench import presentation as show
from cascade_workbench import procedures as P
from cascade_workbench.configuration import ConfigurationError
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.presentation import diagrams as A
from cascade_workbench.presentation import evidence as E
from cascade_workbench.presentation import style as S
from cascade_workbench.presentation.exhibit import FORMAT, Exhibit, Scope, Table, cell

from .examples import GUIDE
from .test_configuration_interfaces import _listing, _nothing_may_happen
from .test_isolation import _containers

ARMS = ("glass", "opaque")
RECORDED = ("ranking", "routes", "decisions", "changes", "risk_coverage", "cost")
CHANGED = lambda: W.reference("opaque").override(stage3=dict(max_depth=4), policy=dict(family="coverage", coverage=.9), name="shallow trees")


def fresh(arm):
    """Everything a fresh clone can show of an arm."""
    out = {name: getattr(show, name)(arm) for name in RECORDED}
    out.update({f"stage{n}": show.stage(arm, n) for n in (1, 2, 3, 4)}, architecture=show.architecture(arm))
    out["settings"] = show.settings(CHANGED() if arm == "opaque" else W.reference("glass").bypass_stage2())
    return out


@pytest.fixture(scope="module")
def shown():
    return {arm: fresh(arm) for arm in ARMS}


# =========================================================================== the diagrams
@pytest.mark.parametrize("arm", ARMS)
def test_the_diagram_has_the_dependencies_of_the_code(arm):
    """Not one arrow is taken on trust: scoring from PR 47's inference, fitting from its graph, features from its schemas."""
    from corrected_cascade import graph as G
    from shared.features import schemas as F
    parts, flows = A.describe(W.reference(arm))
    parts, scoring = parts.set_index("part"), flows[flows.when == "scoring"]
    arrows = set(zip(scoring.source, scoring.target))
    assert {t for s, t in arrows if s in ("row", "history")} == {"features1", "features2", "features3"}
    assert {(f"features{n}", f"stage{n}") for n in (1, 2, 3)} | {(f"stage{n}", "stage4") for n in (1, 2, 3)} | {("stage4", "native")} <= arrows
    assert not any(s.startswith("stage") and t in ("stage1", "stage2", "stage3") for s, t in arrows), "no stage waits for another one, and no row leaves"
    assert not any(s in ("stage1", "stage2", "stage3") and t in ("native", "action", "policy") for s, t in zip(flows.source, flows.target))
    # the choice of Stage 3 reads out-of-fold flags and routes of the same context, and nothing else reads another stage
    lock = dict(glass="ebm_lock", opaque="xgb_lock")[arm]
    parents = {p.split(".")[1] for p in G.build("excluded_block").nodes[f"outer_0.{lock}"].parents}
    want = {s for s, kinds in (("stage1", ("lr", "mlp")), ("stage2", ("glass_crossfit", "rf_crossfit"))) if parents & set(kinds)}
    fitting = flows[flows.when == "fitting only"]
    assert set(fitting.source) == want == {"stage1", "stage2"} and set(fitting.target) == {"stage3"}
    assert [parts.name[f"features{n}"] for n in (1, 2, 3)] == [f"{len(F.STAGE1_FEATURES)} features", f"{len(F.STAGE2_BINS)} yes-or-no bins",
                                                              f"{len(F.STAGE3_FEATURES)} features"] == ["3 features", "29 yes-or-no bins", "13 features"]
    assert set(A.PLACES) >= set(parts.index)


def test_the_diagram_follows_the_configuration():
    describe = A.describe
    parts, flows = describe(W.reference("opaque").bypass_stage2())
    assert "features2" not in set(parts.part) and not {"pass1", "pass2", "uncertain"} & set(parts.part)
    assert parts.set_index("part").text["stage2"] == "Left out. Every row counts as uncertain"
    assert flows[flows.source == "stage2"].values.tolist() == [["stage2", "stage4", "uncertain for every row", "scoring"]]
    assert set(flows[flows.when == "fitting only"].source) == {"stage1"}
    _, flows = describe(W.reference("glass").override(stage3=dict(interactions="zero")))
    assert not len(flows[flows.when == "fitting only"]), "a fixed choice reads no other stage"
    native, _ = describe(W.reference("opaque"))
    policy, flows = describe(W.profile("opaque", "balanced"))
    action = lambda parts: parts.set_index("part").text["action"]
    assert (action(native), action(policy)) == ("Positive or negative", "Positive, negative or abstain")
    assert flows[flows.target == "policy"].carries.tolist() == ["call and margin"]
    for other in (W.preserved("R-1"), W.profile("glass", "legacy")):
        with pytest.raises(show.PresentationError, match="another architecture"):
            show.architecture(other)


# =========================================================================== recorded results against other records
#: TP, FP, FN and TN, typed from the final table of PR 48 (``research_logs/pr48/step6_final_validation.md``), which counted these calls with code of
#: its own. *Standalone* is Stage 3 at its own cut, and *selective* is PR 47's kept selective reference.
PR48 = dict(glass=dict(cascade=(2695, 8512, 1002, 19824), standalone=(2278, 3436, 1419, 24900), selective=(2370, 4681, 590, 13371)),
            opaque=dict(cascade=(2269, 3233, 1428, 25103), standalone=(2279, 3304, 1418, 25032), selective=(1987, 2412, 896, 18202)))
ROWS, FOUND = 32033, 3697


def _measures(tp, fp, fn, tn):
    """The registered definitions, written out."""
    kept = tp + fp + fn + tn
    return dict(coverage=kept / ROWS, precision=tp / (tp + fp), npv=tn / (tn + fn), effective_recall=tp / FOUND, selective_accuracy=(tp + tn) / kept,
                selective_risk=(fp + 2 * fn) / kept)


@pytest.mark.parametrize("arm", ARMS)
def test_the_recorded_calls_are_those_that_pr48_published(shown, arm):
    tp, fp, fn, tn = PR48[arm]["cascade"]
    actions = shown[arm]["decisions"].frame("actions").set_index("action")
    assert actions.rows.to_dict() == dict(positive=tp + fp, negative=fn + tn, abstain=0) and (actions.native_calls == actions.rows).all()
    cells = shown[arm]["changes"].frame("cells").set_index("stage")
    assert tuple(cells.loc["Stage 4", ["tp", "fp", "fn", "tn"]]) == PR48[arm]["cascade"]
    assert tuple(cells.loc["Stage 3", ["tp", "fp", "fn", "tn"]]) == PR48[arm]["standalone"]
    assert shown[arm]["decisions"].frame("measures").set_index("measure").final.to_dict() == pytest.approx(_measures(tp, fp, fn, tn), abs=1e-12)
    other = json.loads((M.BANK / "research_logs/pr48/c1_20261219_171459/reference_comparisons.json").read_text(encoding="utf-8"))
    routes = other["arms"][arm]["structure"]["routes"]
    mine = shown[arm]["routes"].frame("routes").set_index("route").rows
    assert mine.to_dict() == {r: routes[r]["rows"] for r in ("pass1", "pass2", "uncertain")} and mine.sum() == ROWS


@pytest.mark.parametrize("arm", ARMS)
def test_every_total_is_the_sum_of_its_parts(shown, arm):
    r, t = (shown[arm]["routes"].frame(k) for k in ("routes", "passes"))
    assert (r.rows.sum(), r.subscribers.sum()) == (ROWS, FOUND) and r.share_of_rows.sum() == pytest.approx(1)
    assert t.sees.tolist() == [ROWS, ROWS - r.rows[0], r.rows[2]] and t.routes.tolist() == [r.rows[0], r.rows[1], 0]
    d = shown[arm]["decisions"].frame("by_route")
    assert d.groupby("route").rows.sum().to_dict() == r.set_index("route").rows.to_dict() and d.subscribers.sum() == FOUND
    c, cells = shown[arm]["changes"].frame("changes"), shown[arm]["changes"].frame("cells").set_index("stage")
    assert (c.unchanged + c.to_positive + c.to_negative == c.rows).all()
    assert (cells.loc["Stage 3"] + cells.loc["Change"] == cells.loc["Stage 4"]).all()
    assert cells.positive_calls["Change"] == c.to_positive.sum() - c.to_negative.sum()
    for k in ("routes", "decisions", "changes"):
        assert len(shown[arm][k].frame("checks")) >= 3


@pytest.mark.parametrize("arm", ARMS)
def test_the_operating_points_are_the_locked_ones_and_say_so(shown, arm):
    e = shown[arm]["risk_coverage"]
    points, curves = e.frame("points").set_index("look"), e.frame("curves")
    for look, system in (("native", "cascade"), ("selective", "selective")):
        want = _measures(*PR48[arm][system])
        assert points.loc[look, list(want)].to_dict() == pytest.approx(want, abs=1e-12), look
    assert points.coverage["native"] == 1 and set(curves.look) == {"margin", "reliability", "random", "oracle"}
    assert e.notes[0].startswith("Locked: cuts chosen on the fitting rows of each fold")
    assert "none of these policies has a cut for new customers" in " ".join(e.notes)
    margin = curves[curves.look == "margin"]
    assert margin.requested.nunique() == len(margin), "one point for each requested share, and no mean over cuts"
    names = P.pinned("step5b_evaluation")["arms"][arm]["policies"]
    assert len(margin) == sum(n.startswith("F.shared.margin@") and v["status"] == "locked" for n, v in names.items())


def test_one_fold_of_the_record_is_that_fold():
    from cascade_workbench.presentation.exhibits import _locked
    record = P.pinned("step5b_evaluation")["arms"]["opaque"]
    lines, points = _locked(record, 2, "opaque")
    assert [p["look"] for p in points] == ["native"] and points[0]["precision"] == record["policies"]["native"]["folds"]["precision"][2]
    assert {x["look"] for x in lines} == {"margin", "reliability"} and all(0 < x["coverage"] <= 1 for x in lines)


@pytest.mark.parametrize("arm", ARMS)
def test_a_recorded_ranking_has_its_interval_and_no_invented_curve(shown, arm):
    e = shown[arm]["ranking"]
    t = e.frame("summary")
    assert e._draw is None and "curves need the scores of single rows" in " ".join(e.notes)
    assert ((t.ap_low < t.average_precision) & (t.average_precision < t.ap_high)).all() and len(e.frame("folds")) == 15
    systems = P.pinned("step5b_evaluation")["systems"]
    assert t.average_precision.tolist() == [systems[f"corrected.{arm}{c}"]["ranking"]["pooled"]["ap"] for c in (".stage1", ".stage3_raw", "")]
    for what in (show.calibration, show.scores):
        with pytest.raises(show.PresentationError, match="needs the scores of single rows"):
            what(arm)


def test_only_what_pr47_registered_as_a_probability_counts_as_one():
    """Its evaluation names the type of every score. The panels follow it."""
    systems = P.pinned("step5b_evaluation")["systems"]
    for arm in ARMS:
        for name, c in show.CHANNELS.items():
            kind = systems[f"corrected.{arm}{E.RECORDED[name]}"]["score_type"]
            assert c.probability == ("probability" in kind and "ranking" not in kind), (arm, name, kind)
    for name in ("stage3_raw", "stage4", 4):
        with pytest.raises(show.PresentationError, match="is no probability"):
            show.calibration("opaque", name)
    for name in (2, "stage2", "margin", "confidence", True):
        with pytest.raises(show.PresentationError, match="no score of the cascade"):
            show.calibration("opaque", name)


def test_the_stage_summary_is_short_and_the_rest_is_one_step_away(shown):
    from shared.features import schemas as F
    for arm, n in itertools.product(ARMS, (1, 2, 3, 4)):
        e = shown[arm][f"stage{n}"]
        lines = e.frame("summary").set_index("what").value
        assert len(lines) <= 6 and max(map(len, lines)) <= 70 and e.shown == ("summary",) and lines["Settings"].endswith("all as in the reference")
        more = e.frame("details").set_index("what").value
        assert {"Model", "Inputs", "Fitted on", "Fits"} <= set(more.index) and not set(more.index) & set(lines.index)
        assert len(e.frame("settings")) == len(W.reference(arm).values(f"stage{n}"))
        assert ("Average precision" in lines["Ranking"]) if n != 2 else ("Pass 1" in lines["Routes"])
        assert "steps" in e.tables or n == 4
    assert all(f in shown["glass"]["stage1"].only("details").text.replace("\n", " ") for f in F.STAGE1_FEATURES)


# =========================================================================== configurations, fits and time
def test_what_a_change_makes_necessary_is_what_the_plan_says(shown):
    config = CHANGED()
    plan, e = PL.resolve(config), shown["opaque"]["settings"]
    t = e.frame("stages").set_index("stage")
    assert t.state.to_dict() == {"Stage 1": "reuse", "Stage 2": "reuse", "Stage 3": "refit", "Stage 4": "refit", "Policy": "lock new cuts"}
    assert t.fits["Stage 3"] == plan.work["xgb_fits"] and t.fits["Stage 4"] == plan.work["stage4_fits"] and t.fits[["Stage 1", "Stage 2"]].sum() == 0
    changed = e.frame("changed").set_index("setting")
    assert changed.loc["stage3.max_depth", ["before", "after"]].tolist() == [str(W.reference("opaque").values("stage3")["max_depth"]), "4"]
    assert e.frame("identities").identity.tolist()[:2] == [config.identity, W.reference("opaque").identity]
    assert len(e.frame("all")) == sum(len(config.values(s)) for s in ("stage1", "stage2", "stage3", "stage4", "policy"))
    assert "authorizes none" in " ".join(e.notes)
    off = shown["glass"]["settings"]
    assert off.frame("stages").set_index("stage").state["Stage 2"] == "left out" and off.frame("changed").setting.tolist()[0] == "architecture"


def test_two_configurations_can_be_compared_for_one_fold_or_one_context():
    a, b = W.profile("opaque", "aggressive"), W.profile("opaque", "balanced")
    one = show.settings(a, b, fold=1)
    assert set(one.frame("changed").setting) == {c["setting"] for c in a.compare(b).data["changed"]} and one.frame("stages").fits.sum() == 0
    assert "fold 1" in one.scope.population and "Stage 4" not in set(show.settings(a, context="outer_0").frame("stages").stage)
    with pytest.raises(show.PresentationError, match="no settings that could be compared"):
        show.settings(W.reference("glass"), W.profile("glass", "legacy"))
    with pytest.raises(ConfigurationError, match="a PR 48 design has its own registration"):
        show.settings(W.preserved("R-1"))
    with pytest.raises(show.PresentationError, match="pass a configuration"):
        show.settings("opaque")


@pytest.mark.parametrize("arm", ARMS)
def test_one_context_one_fold_and_the_whole_run_are_kept_apart(shown, arm):
    t = shown[arm]["cost"].frame("scopes")
    assert t.contexts.tolist() == [1, 5, 15] and (t.fits.diff().dropna() > 0).all() and "never a result of the cascade" in t.supports[0]
    stages = shown[arm]["cost"].frame("stages")
    assert stages.fits_planned.sum() == t.fits[2] and stages.recorded_seconds.sum() == pytest.approx(t.recorded_seconds[2])
    words = shown[arm]["cost"].text.lower()
    assert "recorded" in words and not re.search(r"profit|revenue|savings|\$|euro", words)


# =========================================================================== modes and standing
def test_the_modes_translate_every_word_of_the_engine():
    from cascade_workbench import experiments as X
    from cascade_workbench import results as RS
    assert set(E.ENGINE) == set(X.MODES) and set(E.ENGINE.values()) <= set(show.MODES)
    assert E.ENGINE["replay"] == E.STORED and E.ENGINE["inference"] == E.REPLAY and E.ENGINE["training"] == E.TRAINING
    assert RS.SYNTHETIC in E.STANDINGS and "synthetic" in E.STANDINGS[RS.SYNTHETIC]


def test_every_exhibit_says_what_it_shows_and_what_that_is_worth(shown):
    for arm, name in itertools.product(ARMS, shown["glass"]):
        e = shown[arm][name]
        assert e.scope.subject.startswith(S.NAME[arm]) and e.scope.mode and e.title.startswith(S.NAME[arm])
        assert e.notes or name == "stage4"
        assert e.scope.standing == ("" if name in ("architecture", "settings") else "sealed result"), name
        assert "Numbers: " in e.text and "Standing: sealed result" in e.text or name in ("architecture", "settings")
    assert "nothing was run" in shown["opaque"]["settings"].scope.mode and "no model was opened" in shown["glass"]["architecture"].scope.mode


# =========================================================================== one look
def test_the_colours_are_the_projects_and_each_has_one_meaning():
    from selective5b import figures as F
    assert dict(S.ARM) == F.ARM == dict(glass="#257de0", opaque="#f47230") and S.REFERENCE == F.REFERENCE == "#8c8c8c"
    assert (S.INK, S.MUTED, S.GRID, S.SHADE) == (F.INK, F.MUTED, F.GRID_INK, F.SHADE)
    used = [*S.ARM.values(), S.POSITIVE, S.NEGATIVE, S.UNCERTAIN, S.ABSTAIN, S.REFERENCE]
    assert len(set(used)) == len(used) and S.UNCERTAIN == S.ROUTES["uncertain"] != S.ACTIONS["abstain"] == S.ABSTAIN
    hue = lambda c: [int(c[i:i + 2], 16) for i in (1, 3, 5)]
    r, g, b = hue(S.POSITIVE)
    assert g > r and b > r and hue(S.NEGATIVE)[0] == max(hue(S.NEGATIVE)), "teal and red"
    assert hue(S.ABSTAIN)[2] == max(hue(S.ABSTAIN)) and hue(S.UNCERTAIN)[2] == min(hue(S.UNCERTAIN)), "purple and gold"
    assert set(S.ROUTE_NAMES) == set(S.ROUTES) == set(E.ROUTES) and set(S.ACTIONS) == set(E.ACTIONS.values())


def texts(fig):
    """Every text that can be seen, with its place in pixels. An axis also keeps labels for places outside its range, which it does not draw."""
    from matplotlib.text import Text
    fig.canvas.draw()
    draw, hidden = fig.canvas.get_renderer(), set()
    for axis in (a for ax in fig.axes for a in (ax.xaxis, ax.yaxis)):
        low, high = sorted(axis.get_view_interval())
        room = 1e-9 * (high - low)
        hidden |= {id(t.label1) for t in axis.get_major_ticks() if not low - room <= t.get_loc() <= high + room or not axis.axes.axison}
    return [(t.get_text(), t.get_window_extent(draw)) for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in hidden]


def unreadable(fig):
    """Texts that are cut off at the edge of the figure, and pairs that lie on each other."""
    found, wide, high = texts(fig), *fig.get_size_inches() * fig.dpi
    out = [f"{t!r} is cut off" for t, b in found if b.x0 < -1 or b.y0 < -1 or b.x1 > wide + 1 or b.y1 > high + 1]
    for (t, a), (u, b) in itertools.combinations(found, 2):
        across, down = min(a.x1, b.x1) - max(a.x0, b.x0), min(a.y1, b.y1) - max(a.y0, b.y0)
        if across > 1.5 and down > 2.5:
            out.append(f"{t!r} lies on {u!r}")
    return out


def test_no_figure_cuts_a_text_off_or_puts_one_on_another(shown):
    drawn = 0
    extra = {"bypass": show.architecture(W.reference("glass").bypass_stage2()), "policy": show.architecture(W.profile("opaque", "balanced")),
             "every stage changes": show.settings(W.reference("opaque").override(stage1=dict(threshold_beta=1.5), stage3=dict(max_depth=4)))}
    for name, e in [*((f"{a} {n}", e) for a in ARMS for n, e in shown[a].items()), *extra.items()]:
        if e._draw:
            drawn += 1
            assert not unreadable(e.figure()), name
    assert drawn == 2 * 7 + 3


def test_the_labels_of_an_axis_say_where_their_lines_are():
    for high in (1., .37, .22, .06, .018):
        with S.drawing():
            fig, ax = S.canvas(2.5)
            S.percent(ax.yaxis)
            ax.set_ylim(0, high)
            fig.canvas.draw()
            found = [(t.get_loc(), t.label1.get_text()) for t in ax.yaxis.get_major_ticks()]
        assert len(found) > 2 and all(float(text.rstrip("%")) == pytest.approx(100 * at, rel=1e-3) for at, text in found), high


def test_a_figure_shows_its_scope_and_its_notes(shown):
    fig = shown["opaque"]["routes"].figure()
    said = " ".join(re.sub(r"\s+", " ", t) for t, _ in texts(fig))
    for words in ("OPAQUE: where Stage 2 sends the rows", "32,033 rows, 3,697 subscribers", "Standing: sealed result", "13,323 (41.6%)",
                  "One does not lead to the other"):
        assert words in said


# =========================================================================== no lasting effect
def test_looking_fits_writes_and_opens_nothing():
    """The same guard as for configurations: no fit, no solver, no process, no customer row, no model file and no file for writing."""
    assert show.routes("opaque").png()                               # the first figure on a machine makes Matplotlib write its list of fonts
    before = _listing()
    with _nothing_may_happen():
        for arm in ARMS:
            for name, e in fresh(arm).items():
                assert e.text and e.digest and e.html() and (e._draw is None or e.figure())
                assert not e._draw or e.png()[:4] == b"\x89PNG"
    assert _listing() == before and len(before) > 1000


def test_figures_leave_matplotlib_as_it_was():
    """No pyplot figure, no setting and no backend. The same in a process that has pyplot open, with settings of its own."""
    import matplotlib
    import matplotlib.pyplot as plt
    backend = matplotlib.get_backend()
    with matplotlib.rc_context({"font.size": 21, "axes.facecolor": "black"}):
        before, open_ = dict(matplotlib.rcParams), plt.get_fignums()
        mine = show.routes("opaque").png()
        assert dict(matplotlib.rcParams) == before and plt.get_fignums() == open_ and matplotlib.get_backend() == backend
    assert isinstance(show.changes("glass").figure(), matplotlib.figure.Figure) and mine


def test_importing_the_package_is_light_and_picks_no_backend():
    code = ("import sys, cascade_workbench.presentation as show; "
            "print(sorted({'sklearn','xgboost','interpret','pulp','matplotlib','IPython'} & set(sys.modules)))\n"
            "import matplotlib; before = matplotlib.rcParams._get_backend_or_none() if hasattr(matplotlib.rcParams, '_get_backend_or_none') else None\n"
            "from cascade_workbench.presentation import style; f, ax = style.canvas(2.); style.png(f)\n"
            "print([before, 'matplotlib.pyplot' in sys.modules])")
    out = _python(code).splitlines()
    assert ast.literal_eval(out[0]) == [] and ast.literal_eval(out[1])[1] is False


def _python(code, **env):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(M.BANK), os.environ.get("PYTHONPATH", "")]), **env}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, encoding="utf-8")
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout


def test_no_module_of_the_package_holds_a_table_that_can_be_changed():
    package, found = importlib.import_module("cascade_workbench.presentation"), []
    for info in pkgutil.iter_modules(package.__path__):
        module, seen = importlib.import_module(f"{package.__name__}.{info.name}"), set()
        for name, value in vars(module).items():
            if not name.startswith("__"):
                found += [f"{info.name}.{c}" for c in _containers(value, name, seen)]
            if isinstance(value, types.FunctionType) and value.__module__ == module.__name__:
                for default in (*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values()):
                    found += [f"{info.name}.{c}" for c in _containers(default, f"{name}(...)", seen)]
    assert not found


def test_what_an_exhibit_hands_out_is_the_readers_own():
    e = show.routes("opaque")
    digest, mine = e.digest, e.frame("routes")
    mine.loc[0, "rows"] = -1
    e.figure().axes[0].set_xlim(0, 1)
    assert e.digest == digest == show.routes("opaque").digest and e.frame("routes").rows[0] == 13323


def test_the_package_has_no_way_to_start_or_score_anything():
    """No module calls ``run``, ``evaluate``, ``fit`` or the reader of the held-out rows. The label rule is tested with the experiments."""
    package = Path(importlib.import_module("cascade_workbench.presentation").__file__).parent
    for path in package.glob("*.py"):
        calls = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "") for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                 if isinstance(n, ast.Call)}
        assert not calls & {"run", "evaluate", "review", "fit", "fit_transform", "partial_fit", "solve", "start", "lock", "test_population", "write_text",
                            "write_bytes", "mkdir", "unlink", "use", "to_csv"}, path.name


# =========================================================================== the same numbers again
def test_two_processes_give_the_same_record(tmp_path):
    """Another hash seed, another folder and another number of threads."""
    code = ("import json, sys\nfrom cascade_workbench import presentation as show\nfrom cascade_workbench.configuration import WorkbenchConfig as W\n"
            "made = {f'{a}.{n}': getattr(show, n)(a) for a in ('glass', 'opaque') for n in ('ranking', 'routes', 'decisions', 'changes', "
            "'risk_coverage', 'cost', 'architecture')}\n"
            "made['settings'] = show.settings(W.reference('glass').override(stage2=dict(min_union_precision_pass2=.25)))\n"
            "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(show.collect(made)))")
    records = []
    for i, seed in enumerate(("0", "4711")):
        (tmp_path / str(i)).mkdir()
        at = tmp_path / str(i) / "record.json"
        _python(f"import sys; sys.argv.append({str(at)!r})\n" + code, PYTHONHASHSEED=seed, OMP_NUM_THREADS=str(i + 1))
        records.append(json.loads(at.read_text(encoding="utf-8")))
    one, two = records
    assert show.differences(one, two) == [] and one["sha256"] == two["sha256"] and one == two and one["format"] == FORMAT


def _table(**columns):
    return Table(pd.DataFrame(columns), variable=[c for c in columns if c.startswith("_")])


def _exhibit(**columns):
    return Exhibit("x", "A title", Scope("S", "p", "m", "s"), dict(t=_table(**columns)))


def test_a_comparison_finds_every_difference_and_only_the_named_columns_may_move():
    record = lambda **c: json.loads(json.dumps(show.collect([_exhibit(**c)])))
    base = dict(a=[.1 + .2, 2.], n=[1, 2], _seconds=[1., 2.])
    assert show.differences(record(**base), record(**dict(base, _seconds=[3., 4.]))) == []
    assert record(**base)["metadata"]["x"]["tables"]["t"]["columns"] == {"_seconds": [1., 2.]}
    for change, at in ((dict(a=[.3, 2.]), "columns/a/0"), (dict(a=[2., .1 + .2]), "columns/a/0"), (dict(n=[1., 2.]), "columns/n/0"), (
            dict(a=[.1 + .2, float("nan")]), "columns/a/1"), (dict(b=[0, 0]), "columns/b/length")):
        found = show.differences(record(**base), record(**dict(base, **change)))
        assert found and any(at in f["at"] for f in found), change
    changed = record(**base)
    changed["scientific"]["x"]["title"] = "Another"
    with pytest.raises(show.PresentationError, match="changed after it was made"):
        show.differences(record(**base), changed)
    with pytest.raises(show.PresentationError, match="two exhibits are called x"):
        show.collect([_exhibit(a=[1]), _exhibit(a=[1])])


def test_the_scientific_part_holds_no_time_no_path_and_no_attempt(shown):
    for arm in ARMS:
        body = json.dumps(show.collect(shown[arm])["scientific"])
        for pattern in (r"\d{8}-\d{6}-[0-9a-f]{6}", r"[A-Za-z]:\\\\", re.escape(str(Path.home())), re.escape(str(M.BANK)), r"\d{4}-\d\d-\d\dT\d\d:\d\d"):
            assert not re.search(pattern, body), pattern


# =========================================================================== showing it
def test_cells_say_undefined_where_a_ratio_has_no_denominator():
    nan = float("nan")
    assert [cell(nan, k) for k in ("share", "score", "count", "signed", "time", "text")] == ["undefined"] * 4 + ["-", ""]
    assert [cell(0., k) for k in ("share", "score", "count", "signed")] == ["0.0%", "0.0000", "0", "+0"]
    assert (cell(np.int64(12345), "count"), cell(.12345, "share"), cell(-.0102, "signed"), cell(-81, "signed")) == ("12,345", "12.3%", "-0.0102", "-81")
    assert (cell(.123456, "value"), cell(-.123456, "value"), cell(.5, "value"), cell(nan, "value")) == ("0.1235", "-0.1235", "0.5", "-")


def test_a_figure_is_saved_only_when_asked_and_never_over_another_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    e = show.routes("glass")
    e.figure(), e.png(), e.html(), e.text
    assert not list(tmp_path.iterdir())
    made = [e.save(tmp_path / f"routes.{k}") for k in ("png", "svg", "pdf")]
    assert [p.read_bytes()[:4] for p in made] == [b"\x89PNG", b"<?xm", b"%PDF"] and e.png() == e.png()
    kept = made[0].read_bytes()
    for name, words in (("routes.png", "exists already"), ("routes.jpg", "name a .png")):
        with pytest.raises(show.PresentationError, match=words):
            e.save(name)
    assert made[0].read_bytes() == kept


def test_every_table_of_every_exhibit_can_be_shown_alone(shown):
    """``only("settings")`` used to fail where no setting had changed: a column without a heading and without a word has no width."""
    for arm, name in itertools.product(ARMS, shown["glass"]):
        for table in shown[arm][name].tables:
            alone = shown[arm][name].only(table)
            assert alone.text and alone.html(), (arm, name, table)
    assert "max_depth" in show.stage("opaque", 3).only("settings").text and "changed" not in show.stage("opaque", 3).only("settings").text


def test_parts_of_an_exhibit_can_be_shown_alone():
    e = show.changes("opaque")
    assert "Counts" in e.text and "Counts" not in e.only("figure", "changes").text and e.only("cells")._draw is None
    assert e.only("figure").digest == e.digest, "a choice of parts changes nothing in the numbers"
    table = show.ranking("opaque")
    for wrong in (lambda: e.only("nothing"), lambda: table.only("figure"), table.figure, lambda: e.frame("nothing")):
        with pytest.raises(show.PresentationError):
            wrong()


def test_html_is_escaped_and_has_no_outside_reference():
    e = Exhibit("x", "<b>&", Scope("<i>", "p", "m", "s"), dict(t=Table(pd.DataFrame(dict(a=["<script>"])), title="<t>")), notes=["<n>"])
    page = e.html()
    assert "<script>" not in page and "&lt;script&gt;" in page and "&lt;b&gt;&amp;" in page and "http" not in page


def test_a_wrong_source_gets_an_answer_that_helps():
    for source, words in (("ebm", "name an arm"), (3, "show an experiment"), (W.reference("opaque"), "show an experiment, or an arm by its name")):
        with pytest.raises(show.PresentationError, match=words):
            show.routes(source)
    with pytest.raises(show.PresentationError, match="all five folds together"):
        show.read("opaque", folds=0)
    with pytest.raises(show.PresentationError, match="name a stage, 1 to 4"):
        show.stage("opaque", 5)
    with pytest.raises(show.PresentationError, match="lab.experiment"):
        show.customer("opaque", 1)


def test_a_notebook_shows_the_figure_whatever_happened_to_the_backend(tmp_path):
    """A real kernel. Building a reference loads the sealed code, which switches Matplotlib to a backend that shows nothing. The exhibit does not
    depend on it, and an inline figure of the reader's own still works afterwards with the usual line."""
    nbformat, nbclient = pytest.importorskip("nbformat"), pytest.importorskip("nbclient")
    pytest.importorskip("ipykernel")
    cells = ["import sys; sys.path.insert(0, r'%s')\nfrom cascade_workbench import presentation as show" % M.BANK,
             "from cascade_workbench.configuration import WorkbenchConfig\nc = WorkbenchConfig.reference('glass').describe()\n"
             "import glass_pipeline.glass_arbiter.tracer, matplotlib; matplotlib.get_backend()", "show.routes('opaque')", "show.ranking('opaque')"]
    book = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells])
    nbclient.NotebookClient(book, timeout=300, kernel_name="python3", resources=dict(metadata=dict(path=str(tmp_path)))).execute()
    kinds = lambda i: [set(o.get("data", {})) for o in book.cells[i].outputs]
    assert "agg" in book.cells[1].outputs[-1]["data"]["text/plain"].lower()
    assert "image/png" in kinds(2)[0] and "text/html" in kinds(2)[1] and [k for k in kinds(3) if "text/html" in k]
    assert not list(tmp_path.iterdir())


# =========================================================================== the documentation
def test_the_guide_shows_every_function_and_none_that_does_not_exist():
    text = GUIDE.read_text(encoding="utf-8")
    chapter = text[text.index("## 15. See it as"):text.index("## 16. ")]
    named = set(re.findall(r"\bshow\.(\w+)", chapter))
    functions = {n for n in show.__all__ if callable(getattr(show, n)) and n.islower()}
    assert named <= set(show.__all__) and functions <= named, (functions - named, named - set(show.__all__))
    assert [n for n in functions if f"| `show.{n}" not in chapter] == [n for n in functions if n in ("read", "collect", "differences")]
    readme = (M.BANK / "cascade_workbench" / "README.md").read_text(encoding="utf-8")
    modules = {i.name + ".py" for i in pkgutil.iter_modules(importlib.import_module("cascade_workbench.presentation").__path__)}
    assert not {m for m in modules if f"`{m}`" not in readme}
