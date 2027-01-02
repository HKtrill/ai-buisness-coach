"""Python and the terminal give the same answers, the documentation shows what they say, and none of it has an effect on anything."""
from __future__ import annotations

import ast
import contextlib
import json
import os
import re
import shlex
from pathlib import Path
from unittest import mock

import pytest

from cascade_workbench import __main__ as CLI
from cascade_workbench import manifest as M
from cascade_workbench import planning as PL
from cascade_workbench import procedures as P
from cascade_workbench import schema as S
from cascade_workbench import tables as T
from cascade_workbench.configuration import WorkbenchConfig as W
from cascade_workbench.configuration import ConfigurationError, architectures, profiles
from cascade_workbench.views import duration, short

from . import examples as X
from .test_planning import BOTH, CHANGE

REFERENCE = T.PAGE.read_text(encoding="utf-8")
GUIDE = X.GUIDE.read_text(encoding="utf-8")


def typed(line: str, capsys):
    """A command line, and what it prints. Double quotes work as in PowerShell."""
    code = CLI.main(["config", *shlex.split(line)])
    return code, *capsys.readouterr()


# =========================================================================== one implementation, two ways in
DEEP = "--set stage3.max_depth=7 --name deep"
_deep = lambda: W.reference("opaque").override(stage3=dict(max_depth=7), name="deep")
SAME = {
    "architectures": architectures, "profiles": profiles, "profiles glass": lambda: profiles("glass"),
    "describe glass": lambda: W.reference("glass").describe(),
    "describe glass --stage 2 --detail": lambda: W.reference("glass").describe(stage=2, detail=True),
    "describe opaque --stage policy": lambda: W.reference("opaque").describe(stage="policy"),
    "show opaque:balanced": lambda: W.profile("opaque", "balanced").describe(detail=True),
    "status pr48.R-1": lambda: W.preserved("R-1").status(), "status glass:legacy": lambda: W.profile("glass", "legacy").status(),
    f"validate opaque {DEEP}": lambda: _deep().validate(), f"compare opaque {DEEP}": lambda: _deep().compare(W.reference("opaque")),
    "compare opaque:aggressive opaque:balanced": lambda: W.profile("opaque", "aggressive").compare(W.profile("opaque", "balanced")),
    f"preview opaque {DEEP} --fold 1 --detail": lambda: _deep().preview(fold=1, detail=True),
    "preview glass --bypass-stage2 --context outer_0": lambda: W.reference("glass").bypass_stage2().preview(context="outer_0"),
    "describe opaque --bypass-stage2 --set stage3.weighting=balanced": lambda: W.reference("opaque").bypass_stage2().override(
        stage3=dict(weighting="balanced")).describe(),
    "preview glass --set stage2.min_union_precision_pass2=0.25 --fold 0 --detail": lambda: W.reference("glass").override(
        stage2=dict(min_union_precision_pass2=.25)).preview(fold=0, detail=True),
    "preview glass:balanced": lambda: W.profile("glass", "balanced").preview(),
    "preview pr48.G-1 --fold 3": lambda: W.preserved("G-1").preview(fold=3),
    'preview opaque --set "stage4.class_cuts=[0.3, 0.5]" --set stage2.max_depth=none --set stage3.force_calibration=true': lambda: W.reference(
        "opaque").override(stage4=dict(class_cuts=[.3, .5]), stage2=dict(max_depth=None), stage3=dict(force_calibration=True)).preview()}


@pytest.mark.parametrize("line", SAME)
def test_the_terminal_and_python_give_the_same_answer(line, capsys, tmp_path):
    want = SAME[line]()
    code, out, err = typed(line + " --json", capsys)
    assert (code, err) == (0, "") and json.loads(out) == json.loads(json.dumps(want.data))
    kept = tmp_path / "out.json"
    code, out, _ = typed(f'{line} --out "{kept.as_posix()}"', capsys)
    assert code == 0 and json.loads(kept.read_text(encoding="utf-8")) == json.loads(json.dumps(want.data))
    plain = lambda text: re.sub(r"\s+", " ", text)
    start = plain(want.text).partition("Together")[0][:200]            # the advice after that is worded for the terminal
    assert plain(out).startswith(start)
    code, _, err = typed(f'{line} --out "{kept.as_posix()}"', capsys)
    assert code == 1 and "exists already" in err


def test_a_configuration_saved_by_one_is_read_by_the_other(capsys, tmp_path):
    path = (tmp_path / "deep.json").as_posix()
    code, out, _ = typed(f'export opaque "{path}" {DEEP}', capsys)
    c = W.reference("opaque").override(stage3=dict(max_depth=7), name="deep")
    assert code == 0 and c.identity in out and Path(path).read_bytes() == json.dumps(c.to_dict(), indent=1).encode() + b"\n"
    assert W.load(path).identity == c.identity
    code, out, _ = typed(f'compare "{path}" opaque --json', capsys)
    assert code == 0 and json.loads(out)["changed"][0]["setting"] == "stage3.max_depth"
    code, _, err = typed(f'export opaque "{path}"', capsys)
    assert code == 1 and "exists already" in err


def test_changes_can_come_from_a_file(capsys, tmp_path):
    path = tmp_path / "changes.json"
    path.write_text('{"stage4": {"class_cuts": [0.3]}}', encoding="utf-8-sig")               # PowerShell writes a mark at the start
    code, out, _ = typed(f'compare opaque --changes "{path.as_posix()}" --set stage3.max_depth=4 --json', capsys)
    assert code == 0 and [c["setting"] for c in json.loads(out)["changed"]] == ["stage3.max_depth", "stage4.class_cuts"]
    for text, words in (("[1]", "by stage"), ('{"stage3": 4}', "by stage"), ('{"stage3": {"max_depth": 4, "max_depth": 5}}', "appears twice"),
                        (json.dumps(W.reference("opaque").to_dict()), "exported configuration")):
        path.write_text(text, encoding="utf-8")
        code, _, err = typed(f'compare opaque --changes "{path.as_posix()}"', capsys)
        assert code == 1 and words in err


@pytest.mark.parametrize("line, words", [
    ("describe ebm", ("refused: arm = 'ebm'", "glass, opaque")), ("describe opaque:best", ("unknown",)), ("describe pr48.R-9", ("R-1",)),
    ("describe nothing.json", ("no such file",)), ("describe opaque --stage 7", ("1, 2, 3, 4",)),
    ("preview opaque --set stage3.max_depht=4", ("Did you mean max_depth?", "config describe opaque --stage 3 lists them")),
    ("preview opaque --set max_depth=4", ("write it as stage3.max_depth=4",)), ("preview opaque --set stage3.max_depth", ("write it as",)),
    ("preview opaque --set stage3.max_depth=4 --set stage3.max_depth=5", ("given twice",)), ("preview opaque --set stage7.x=1", ("stage7: unknown",)),
    ("preview glass --fold 9", ("0 to 4",)), ("preview glass --fold 0 --context outer_0", ("--fold 0", "--context outer_0")),
    ("compare glass opaque", ("different settings",)), ("describe pr48.R-1 --set stage1.C=1", ("cannot be changed",)),
    ("describe opaque:custom", ("Use --set",))])
def test_a_refusal_in_the_terminal_is_one_message_and_exit_code_1(line, words, capsys):
    code, out, err = typed(line, capsys)
    assert code == 1 and out == "" and err.startswith("refused: ")
    for w in words:
        assert w in err


@pytest.mark.parametrize("line, words", [
    ("glass --set policy.coverage=0.8", "policy.coverage = 0.8: nothing reads it unless family is"),
    ("glass --set policy.family=coverage", "policy.coverage: needs a value"),
    ("opaque --set policy.family=class_retention --set policy.positive_retention=0.7", "policy.negative_retention: needs a value"),
    ("opaque --set stage3.force_calibration=true --set stage3.ece_bins=5", "unless force_calibration is false"),
    ("glass --set stage1.penalty=l1 --set stage1.l1_ratio=0.5", "unless penalty is elasticnet"),
    ("glass --set stage3.interactions=zero --set stage3.max_interaction_bins=8", "stage3.max_interaction_bins = 8: nothing reads it")])
@pytest.mark.parametrize("way", ("--set", "--changes"))
def test_the_terminal_refuses_the_same_with_and_without_stage_2(line, words, way, capsys, tmp_path):
    if way == "--changes":
        arm, *given = line.split(" --set ")
        asked = {}
        for one in given:
            (section, name), value = one.partition("=")[0].split("."), CLI._value(one.partition("=")[2])
            asked.setdefault(section, {})[name] = value
        (tmp_path / "changes.json").write_text(json.dumps(asked), encoding="utf-8")
        line = f'{arm} --changes "{(tmp_path / "changes.json").as_posix()}"'
    for action in ("validate", "preview"):
        said = [typed(f"{action} {line}{extra}", capsys) for extra in ("", " --bypass-stage2")]
        assert said[0] == said[1] and said[0][0] == 1 and said[0][1] == "" and words in said[0][2]


def test_missing_and_refused_files_have_their_own_exit_codes(capsys, tmp_path):
    code, out, _ = typed(f'preview opaque --set stage3.max_depth=4 --fold 0 --check --store "{tmp_path.as_posix()}"', capsys)
    assert code == 2 and "25 missing" in out
    altered = dict(verified=[], missing=[], refused=dict(x="altered"), store="here", status="refused")
    with mock.patch.object(PL, "availability", lambda plan, stores: altered):
        code, out, _ = typed("preview opaque --set stage3.max_depth=4 --fold 0 --check", capsys)
    assert code == 1 and "1 refused" in out


def _views():
    trial = W.reference("glass").override(stage2=dict(max_pass2_rules=12, min_union_precision_pass2=.25), stage3=dict(interactions="zero"),
                                          policy=dict(family="class_retention", positive_retention=.65, negative_retention=.8))
    yield from (architectures(), profiles())
    both = W.reference("opaque").bypass_stage2().override(stage3=dict(weighting="balanced"))
    for c in (W.reference("glass"), trial, W.reference("opaque").bypass_stage2(), both, W.preserved("R-1"), W.profile("glass", "legacy")):
        yield from (c.describe(), c.status(), c.validate(), c.preview())
        if c.architecture in ("four_stage", "stage2_bypass"):
            yield c.describe(detail=True)
            yield from (c.preview(fold=0, detail=True), *(c.describe(stage=s, detail=d) for s in (1, 2, 3, 4, "policy") for d in (False, True)))


def test_every_view_fits_a_console_and_its_code_page():
    for r in _views():
        assert r.text.isascii(), [c for c in r.text if not c.isascii()]
        wide = [line for line in r.text.splitlines() if len(line) > 120 and not line.startswith(("describe(", "Nothing in it", "Together:"))]
        assert not wide, wide
        json.dumps(r.data)
        assert repr(r) == str(r) == r.text


def test_the_terminal_never_shows_a_python_call_as_advice(capsys):
    calls = re.compile(r"\b(describe|preview|status|validate|compare|override)\(|check=True|detail=True|\bstage=|WorkbenchConfig\.reference\(\.")
    for line in ("describe opaque", "describe opaque --stage 2", "describe opaque --stage policy", "preview opaque", "profiles",
                 "compare opaque:balanced", "describe pr48.R-1", "describe glass:legacy", "describe opaque --set stage3.max_depht=1",
                 "preview glass:legacy --fold 1",
                 "preview pr48.R-1 --context outer_0", "describe opaque:custom", "describe pr48.R-1 --set stage1.C=1"):
        _, out, err = typed(line, capsys)
        assert not calls.search(out + err), calls.search(out + err)


def test_the_advice_of_the_terminal_can_be_typed_as_it_stands(capsys):
    """Every command a view or a refusal suggests works. After a refusal it must not repeat the changes that were refused."""
    advice = re.compile(r"\bconfig ((?:describe|preview|status) .+?) (?:lists|shows|gives|says)\b")
    asked = '--set stage3.max_depth=4 --set "stage4.class_cuts=[0.3, 0.5]"'
    tried = []
    for line in (f"describe opaque {asked}", f"describe opaque {asked} --stage 3", f"compare opaque {asked}", "describe pr48.R-1",
                 "describe glass:legacy", "preview opaque --set stage3.max_depht=4 --set stage3.gamma=1", "describe glass --bypass-stage2"):
        _, out, err = typed(line, capsys)
        found = advice.findall(out + err)
        assert found, line
        tried += found
    for command in tried:
        code, _, err = typed(command, capsys)
        assert code == 0, f"{command}: {err}"
    assert any("--set" in c for c in tried) and any("--bypass-stage2" in c for c in tried)


# =========================================================================== the questions a developer asks
def test_the_questions_of_a_developer_have_an_answer():
    glass = W.reference("glass")
    stage2 = glass.describe(stage=2, detail=True).data["settings"]
    can = {x["name"] for x in stage2 if x["use"] == "refit"}
    assert {"min_union_precision_pass2", "max_complexity"} <= can and "beam_width" not in can                 # which can I change?
    assert all(x["needs"].startswith("refit of Stages 2, 3 and 4") for x in stage2 if x["name"] in can)       # which need a refit?
    assert all(x["reason"] for x in stage2 if x["use"] in ("frozen", "unsupported"))                          # which are frozen, and why?
    assert all(x["reads"] and x["type"] and x["allowed"] and x["reference_from"] and x["nodes"] for x in stage2 if x["name"] in can)
    assert glass.describe(stage=2).data["settings"][0]["value"] == .95                                        # what is the reference value?
    trial = glass.override(stage2=dict(max_pass2_rules=12))
    assert [x["setting"] for x in trial.describe().data["changed"]] == ["stage2.max_pass2_rules"]             # what does this one override?
    xgb = W.reference("opaque").override(stage3=dict(learning_rate=.05)).preview().data["stages"]
    assert (xgb["Stage 1"], xgb["Stage 2"]) == ("reuse", "reuse") and "refit" in xgb["Stage 3"]               # what if I change only XGBoost?
    free = [n for n, p in profiles("glass").data.items() if p["needs_fit"] is False]
    assert free == ["reference", "conservative", "balanced", "aggressive"]                                    # which need no training?


PROPERTIES = ("provenance", "architecture", "operating_range", "outer_exposure", "qualification", "adoption", "transfer", "execution", "restrictions")


def test_status_states_every_property_on_its_own():
    for c in (W.reference("glass"), W.profile("opaque", "aggressive"), W.reference("opaque").override(stage3=dict(max_depth=4)), W.preserved("R-1"),
              W.profile("glass", "legacy")):
        s = c.status().data
        assert not [name for name in PROPERTIES if not s[name]], c.title
    first = W.reference("opaque").override(stage3=dict(max_depth=4))
    second = first.override(stage1=dict(width=8))
    assert [x.status().data["parent"] for x in (first, second)] == [W.reference("opaque").identity, first.identity]
    assert W.reference("opaque").status().data["parent"] is None


# =========================================================================== the documentation
def test_the_settings_tables_are_those_of_the_schema():
    assert T.page(REFERENCE) == REFERENCE, "run python -m cascade_workbench.tables --write"
    assert set(re.findall(r"<!-- settings: (\w+) (\w+) -->", REFERENCE)) == {(a, s) for a in S.ARMS for s in S.SECTIONS[:-1]} | {("glass", "policy")}
    glass, opaque = ([(x.name, x.what, str(x.domain)) for x in S.settings(a, "policy")] for a in S.ARMS)
    assert glass == opaque, "one policy table serves both arms"


def test_the_counts_the_families_and_the_times_on_the_page_are_right():
    for use, title in (("policy", "Editable, no fit"), ("refit", "Editable, needs a refit"), ("frozen", "Frozen"), ("unsupported", "Unsupported")):
        n = [sum(c[use] for c in S.counts(a).values()) for a in S.ARMS]
        assert re.search(rf"^\| {title} \|.*\| {n[0]} \| {n[1]} \|$", REFERENCE, re.M), (title, n)
    for name, (_, needs, what) in S.FAMILIES.items():
        row = next(line for line in REFERENCE.splitlines() if line.startswith(f"| `{name}` |"))
        assert what in row and all(f"`{k}`" in row for k in needs)
    for i, stage in enumerate(("stage4", "stage3", "stage2", "stage1")):
        times = [duration(sum(PL.resolve(W.reference(a).change({stage: CHANGE[a][stage]})).seconds.values())) for a in S.ARMS]
        assert re.search(rf"^\| Stage {4 - i} \|.*\| {times[0]} \| {times[1]} \|$", REFERENCE, re.M), (stage, times)
    kept = profiles().data
    for name in ("reference", "conservative", "balanced", "aggressive"):
        row = next(line for line in REFERENCE.splitlines() if line.startswith(f"| `{name}` |"))
        assert row.endswith("| " + " | ".join(f"{kept[name]['coverage'][a]:.1%}" for a in S.ARMS) + " |")
    assert f"Version {S.VERSION}" in REFERENCE


def test_what_the_page_says_about_the_router_and_its_contracts_is_right():
    known = P.acceptance(W.reference("glass"))["registered"]
    assert f"`{known['contract_id']}` {known['contract_version']}, {known['status']}, fingerprint `{known['fingerprint']}`" in REFERENCE
    for requirement, value in known["requirements"].items():
        glass, opaque = (next((f"`{k}`" for k, v in P.FLOORS[a].items() if v == requirement), "–") for a in S.ARMS)
        assert f"| `{requirement}` | {short(value)} | {glass} | {opaque} |" in REFERENCE
    reused, bypass = [], {a: W.reference(a).bypass_stage2() for a in S.ARMS}
    for arm, option in BOTH:
        p = PL.resolve(bypass[arm].override(stage3={PL.CHOICE[arm][2]: option}))
        reused.append(len(p.at(PL.KEEP, (dict(glass="ebm_producer", opaque="xgb_producer")[arm],))))
    assert "| Fixed choice | " + " | ".join(f"{a.upper()} `{o}`" for a, o in BOTH) + " |" in REFERENCE
    assert "| Stage 3 models reused, of 15 | " + " | ".join(map(str, reused)) + " |" in REFERENCE
    fits = PL.resolve(bypass["glass"]).work["ebm_fits"], PL.resolve(bypass["opaque"]).work["xgb_fits"]
    assert f"| All fitted again: {fits[0]} EBM fits or {fits[1]} XGBoost fits |" in REFERENCE
    for name in (PL.BYPASS_ALONE, PL.BYPASS_AND_FIXED, PL.FIXED_CHOICE):
        assert f"`{name}`" in REFERENCE


def test_every_example_of_the_guide_gives_the_output_it_shows():
    found = X.outputs(GUIDE)
    assert len(found) > 30 and {e.language for e, _ in found} == {"python", "powershell"}
    for example, output in found:
        assert example.agrees(output), f"line {example.line}: {output}. Run python -m cascade_workbench.tests.examples --write"


def test_the_guide_covers_what_a_developer_can_do_and_nothing_that_does_not_exist():
    from cascade_workbench.experiments import Experiment, Experiments
    headings = re.findall(r"^## (.*)$", GUIDE, re.M)
    for words in ("Start", "Choose a cascade", "See what can be changed", "Use a profile", "Change a configuration", "Compare", "Save and load",
                  "Preview", "Run an experiment", "Look at the results", "used again", "what is counted", "refusal", "Troubleshooting"):
        assert any(words in h for h in headings), words
    found = X.examples(GUIDE)
    code, inline = "\n".join(e.code for e in found), " ".join(re.findall(r"`([^`]+)`", re.sub(r"^```.*?^```", "", GUIDE, flags=re.S | re.M)))
    for call in re.findall(r"\bWorkbenchConfig\.(\w+)|\b(?:glass|opaque|trial|both|custom|balanced|loose)\.(\w+)", code + inline):
        assert hasattr(W, call[0] or call[1]), call
    for name in re.findall(r"\blab\.(\w+)", code + inline):
        assert hasattr(Experiments, name), name
    for name in re.findall(r"\b(?:policy|trees|whole)\.(\w+)\(", code):
        assert hasattr(Experiment, name), name
    # whatever fits, starts a solver, reads the accepted results or follows from it says so in its first line, and is left out here
    for e in found:
        solves = e.stages == "workshop" and "starts the solver" in e.code.partition("\n")[0]
        assert e.held or solves or not re.search(r"\.(run|evaluate)\(.*confirm|\.evaluate\(|experiment (run|evaluate)", e.code), f"line {e.line}"
        assert e.code.startswith("# Fits models: ") or solves or "--confirm" not in e.code and "confirm=" not in e.code, f"line {e.line}"
    assert sum(e.code.startswith("# Fits models: ") for e in found) >= 2


def test_the_commands_in_the_reference_exist(capsys, tmp_path):
    table = REFERENCE[REFERENCE.index("### Commands"):REFERENCE.index("### Files and identity")]
    lines = re.findall(r"`config ([^`]+)`", table)
    assert len(lines) >= 9
    trial = tmp_path / "trial.json"
    W.reference("opaque").override(stage3=dict(max_depth=4)).export(trial)
    for line in lines:
        new = line.startswith("export")
        code, _, err = typed(line.replace("trial.json", (tmp_path / "new.json" if new else trial).as_posix()), capsys)
        assert code in (0, 2), f"{line}: {err}"
    for call in re.findall(r"`(?:config|new)\.(\w+)\(", table):
        assert callable(getattr(W, call)), call


def test_the_links_between_the_pages_work():
    slug = lambda h: re.sub(r"[^\w\- ]", "", h.lower()).replace(" ", "-")
    for page in X.PAGES:
        text = page.read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            if target.startswith("http"):
                continue
            name, _, anchor = target.partition("#")
            other = (page.parent / name).resolve() if name else page
            assert other.exists(), f"{page.name}: {target}"
            if anchor and other.suffix == ".md":
                known = {slug(h) for h in re.findall(r"^#+ (.*)$", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", other.read_text(encoding="utf-8")), re.M)}
                assert anchor in known, f"{page.name}: {target}"
    for page in X.PAGES[1:]:
        assert "developer_guide.md" in page.read_text(encoding="utf-8"), f"{page.name} does not lead to the guide"


# =========================================================================== nothing happens
@contextlib.contextmanager
def _nothing_may_happen():
    """Fitting, solving, starting a process, reading customers and writing files all fail here."""
    import pandas as pd
    import subprocess
    from interpret.glassbox import ExplainableBoostingClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    from corrected_cascade import execution as EX
    from glass_pipeline.glass_router.ilp_rule_selector.ilp_builder import ILPBuilder
    from glass_pipeline.glass_router.rule_generator.rule_generator import RuleGenerator
    real = open

    def forbidden(*a, **k):
        raise AssertionError("a configuration operation did something")

    def reading(file, mode="r", *a, **k):
        assert not set(mode) & set("wax+"), f"{file} was opened for writing"
        assert not str(file).endswith((".csv", ".joblib", ".npz", ".pkl")), f"{file} was opened"
        return real(file, mode, *a, **k)
    targets = [(c, "fit") for c in (ExplainableBoostingClassifier, RandomForestClassifier, IsotonicRegression, LogisticRegression, MLPClassifier,
                                    StandardScaler, XGBClassifier)]
    targets += [(MLPClassifier, "partial_fit"), (ILPBuilder, "solve"), (RuleGenerator, "generate_candidates"), (pd, "read_csv"),
                (subprocess, "Popen"), (EX, "training_population"), (Path, "write_text"), (Path, "write_bytes"), (Path, "mkdir")]
    with contextlib.ExitStack() as stack:
        for owner, name in targets:
            stack.enter_context(mock.patch.object(owner, name, forbidden))
        stack.enter_context(mock.patch("builtins.open", reading))
        yield


def _listing():
    """Every file below the evidence folders, by size and time of its last change."""
    out = {}
    for folder in ("research_logs", "models", "cascade_workbench/records", "cascade_workbench/local"):
        for path in (M.BANK / folder).rglob("*") if (M.BANK / folder).is_dir() else ():
            if path.is_file():
                info = path.stat()
                out[path.relative_to(M.BANK).as_posix()] = (info.st_size, info.st_mtime_ns)
    return out


def test_looking_changing_comparing_and_planning_have_no_effect():
    before = _listing()
    with _nothing_may_happen():
        for r in _views():
            assert r.text
        for arm in S.ARMS:
            for section, change in CHANGE[arm].items():
                W.reference(arm).change({section: change}).preview()
        with pytest.raises(ConfigurationError):
            W.reference("glass").override(stage2=dict(beam_width=1))
    assert _listing() == before and len(before) > 1000


def test_no_operation_counts_as_an_attempt_or_an_outer_scoring(monkeypatch):
    """PR 48's counts are read from its records, and a preview creates no run folder and no ledger entry."""
    from feature_research import research_records as records
    for name in ("start_run", "write_run_record"):
        monkeypatch.setattr(records, name, lambda *a, **k: pytest.fail("a record was written"))
    r = W.reference("glass").override(stage4=dict(alpha=.3)).preview()
    assert "attempt" not in r.data and r.data["specification"]["completed_by_an_attempt"] == ["code", "environment"]
    new = W.reference("glass").override(policy=dict(family="coverage", coverage=.777)).preview()
    assert "counted in PR 49's own total" in " ".join(new.data["notes"])


def test_importing_the_layer_loads_no_learner():
    """The first import stays light, and a notebook can use the layer without the solver."""
    import subprocess
    import sys
    code = ("import sys; from cascade_workbench.configuration import WorkbenchConfig; "
            "print(sorted({'sklearn','xgboost','interpret','pulp'} & set(sys.modules)))")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(M.BANK), os.environ.get("PYTHONPATH", "")]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env).stdout
    assert ast.literal_eval(out) == []


def test_the_gate_never_loads_the_new_modules():
    """The gate binds every module its process has loaded. A module of Commit 3 among them would make accepted results stale at each change. So only
    the modules of Commit 2 may be there, and a new one fails here until somebody has thought about it."""
    import subprocess
    import sys
    code = ("import sys, cascade_workbench.__main__ as m, cascade_workbench.gate, cascade_workbench.reproduce, cascade_workbench.environment\n"
            "try: m.main(['gate', 'status', 'glass'])\nexcept SystemExit: pass\n"
            "print('LOADED', sorted(n.partition('.')[2] for n in sys.modules if n.startswith('cascade_workbench.')))")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(M.BANK), os.environ.get("PYTHONPATH", "")]))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env).stdout
    loaded = set(ast.literal_eval(out.partition("LOADED ")[2]))
    assert {"gate", "reproduce", "manifest", "reference"} <= loaded <= {
        "__main__", "contracts", "environment", "gate", "manifest", "phase1", "reference", "reproduce"}
