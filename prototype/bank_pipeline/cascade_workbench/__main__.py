"""Command line of the comparison workbench (run from ``prototype/bank_pipeline``).

    python -m cascade_workbench manifest [--write]       check the published manifest against the sealed records, or publish it
    python -m cascade_workbench list                     every system: role, arm and what it offers
    python -m cascade_workbench show ID                  one entry as JSON
    python -m cascade_workbench verify [ID ...] [--load] [--store DIR] [--out FILE]
                                                         hash every file; with --load, also open every offered reference
    python -m cascade_workbench gate run [glass] [opaque] [--fresh] [--store DIR] [--state DIR]
                                                         reproduce the corrected references with zero fits, in a new process
    python -m cascade_workbench gate status [ARM ...] [--store DIR] [--state DIR] [--out FILE]
                                                         the current state of the gate, and what it permits
    python -m cascade_workbench environment [--write]    this environment against the recorded one; --write publishes the recorded one
    python -m cascade_workbench phase1 [--store DIR] [--notebooks DIR] [--out FILE]
                                                         identity of the accepted Phase 1 reproduction; nothing is executed
    python -m cascade_workbench config ACTION ...        configurations: look at them, change them, check, compare, preview and export them.
                                                         `config --help` lists the actions; nothing is executed
    python -m cascade_workbench experiment ACTION ...    experiments: review one, confirm and run it, look at its results, compare and list them.
                                                         `experiment --help` lists the actions; only `run` can fit models, with a code
    python -m cascade_workbench stage2 ACTION ...        the router of GLASS: PR 48's R-1 made again without a fit, other requirements, and a
                                                         refitted router beside the sealed one. `stage2 --help` lists the actions; none of them fits
                                                         a model or starts a solver

Exit codes: 0 everything holds; 1 a check failed, a request was refused or a gate result is stale; 2 nothing failed, but something is
missing."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional, Sequence

from . import manifest as M
from . import reference as R


def verify(ids: Sequence[str], stores: R.Stores, opened: bool, say=print) -> Dict[str, Any]:
    """The bytes of every file of these systems, and with ``opened`` every request they offer. A file shared by two entries is reported
    for both. The sealed records are authenticated when the command starts, and again when it ends: a record that changed in between
    fails the whole result."""
    trust = R._trust()
    systems = trust.manifest["systems"]
    unknown = sorted(set(ids) - set(systems))
    M.require(not unknown, f"not in the manifest: {unknown}")
    files, loads = [], []
    for name in ids or systems:
        found = R._verify(trust, name, stores)
        files += found
        states = {s: sum(f["status"] == s for f in found) for s in ("verified", "missing", "failed")}
        say(f"{name:34s} files: " + ", ".join(f"{n} {s}" for s, n in states.items() if n or s == "verified"), flush=True)
        for f in found:
            if f["status"] == "failed":
                say(f"    {f['reason']}")
        for q in R.requests(systems[name]) if opened else ():
            start, line = perf_counter(), dict(reference=name, **q)
            try:
                ref = R._load(trust, name, q["scope"], q["fold"], None, stores)
                line.update(status="loaded", artifacts=len(ref.provenance["artifacts"]),
                            provenance={k: v for k, v in ref.provenance.items() if k != "records"})
            except R.MissingArtifact as exc:
                line.update(status="missing", reason=str(exc))
            except Exception as exc:                                    # one failure never hides the next reference
                line.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
            loads.append(dict(line, seconds=round(perf_counter() - start, 2)))
            where = q["scope"] + ("" if q["fold"] is None else f" fold {q['fold']}")
            say(f"    {where:20s} {line['status']}" + (f": {line['reason']}" if line["status"] == "failed" else ""), flush=True)
    try:
        lost = "" if M.current()["content_sha256"] == trust.manifest["content_sha256"] else "the sealed records changed while this command ran"
    except M.ManifestError as exc:
        lost = str(exc)
    if lost:
        say(f"the records no longer authenticate: {lost}")
    return _result(trust.manifest["content_sha256"], stores, opened, files, loads, lost)


def _state(statuses: Sequence[str]) -> str:
    return "failed" if "failed" in statuses else "incomplete" if "missing" in statuses else "passed"


def _result(manifest: str, stores: R.Stores, opened: bool, files, loads, lost: str) -> Dict[str, Any]:
    """Authentication (bytes) and loading (opened by the existing readers) are stated apart. Files are counted once each."""
    once = {f["path"]: f["status"] for f in files}
    count = lambda states, s: sum(x == s for x in states)
    done = [x["status"] for x in loads]
    authentication = dict(status=_state(list(once.values())), files=len(once), **{
        s: count(once.values(), s) for s in ("verified", "missing", "failed")})
    loading = dict(status=_state(done), offered=len(done), missing=count(done, "missing"), failed=count(done, "failed"),
                   opened_from_artifacts=sum(x["status"] == "loaded" and x["artifacts"] > 0 for x in loads),
                   read_from_records_only=sum(x["status"] == "loaded" and x["artifacts"] == 0 for x in loads)) if opened else dict(
                       status="not requested")
    parts = {authentication["status"], loading["status"]} | ({"failed"} if lost else set())
    return dict(kind="pr49.reference_verification/1", manifest=manifest, store=str(stores.root), records_unchanged=not lost, records=lost or
                "authenticated at the start and at the end", authentication=authentication, loading=loading, files=files, loads=loads,
                status="failed" if "failed" in parts else "missing artifacts" if "incomplete" in parts else "passed",
                note="Identity only: nothing was scored. This is not the reproduction gate.")


def _keep(path: Optional[Path], body: Any) -> None:
    if path:
        try:
            with open(path, "x", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(body, indent=1, sort_keys=True) + "\n")
        except OSError as exc:
            raise M.ManifestError(f"the result above was not written to a file: {exc}") from exc


def _gate(a) -> int:
    from . import gate as G
    try:
        arms = a.arms or list(M.ARMS)
        for arm in arms:
            G.folder(arm)
        if a.action == "run":
            return G.run(arms, store=a.store, root=a.state, fresh=a.fresh)
        states = [G.state(arm, stores=R.Stores.find(a.store), root=a.state) for arm in arms]
    except G.GateError as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 1
    for s in states:
        print(f"{s['arm']}: {s['state'].upper()}")
        for reason in s["reasons"][:8]:
            print(f"    {reason}")
        print(f"    permits: {', '.join(s['permits'])}")
    if states[0]["process_settings"]:
        print("this process can read the gate. Producing accepted evidence needs a process started with the registered settings")
    _keep(a.out, states)
    return G.exit_code([s["state"] for s in states])


def _environment(a) -> int:
    from . import environment as V
    if a.write:
        ref = V.write(M.sources())
        print(f"published {V.REFERENCE.name} and {V.CONSTRAINTS.name}, content {ref['content_sha256']}")
        return 0
    M.require(V.derive(M.sources())["content_sha256"] == V.reference()["content_sha256"], f"{V.REFERENCE.name} is not what the records state")
    out = V.report()
    print("\n".join(V.lines(out)))
    _keep(a.out, out)
    return 0


def _phase1(a) -> int:
    from . import phase1 as H
    out = H.verify(R.Stores.find(a.store), a.notebooks)
    print(f"Phase 1 identity: {out['status']}. " + ", ".join(f"{n} {s}" for s, n in out["counts"].items()))
    if out["next_step"]:
        print(out["next_step"])
    _keep(a.out, out)
    return dict(verified=0, failed=1).get(out["status"], 2)


CONFIG = """Configurations of the corrected cascades. Nothing here fits a model, scores a row or writes a record.

    config architectures                 the arms, the architectures and the preserved PR 48 designs
    config profiles [glass|opaque]       the named profiles and what each needs
    config describe SPEC [--stage N]     what a configuration is, or the settings of one stage (1 to 4, or policy)
    config show SPEC                     every effective setting
    config status SPEC                   provenance, exposure, qualification, adoption and uses
    config validate SPEC                 check it against the registrations and the sealed configuration classes
    config compare SPEC [EARLIER]        what differs, and what each difference needs (without EARLIER: from the reference)
    config preview SPEC [--fold K] [--context C] [--again WHAT] [--check]
                                         what would be reused and refitted, and what is known about the time
    config export SPEC FILE              write it to a new JSON file

SPEC is an arm (opaque), an arm and a profile (opaque:balanced), a PR 48 design (pr48.R-1) or an exported file (trial.json). Change it on
the way with --set stage3.max_depth=4 (once per setting), --changes FILE or --bypass-stage2. Quote a value with a comma or a space:
--set "stage4.class_cuts=[0.3, 0.5]"."""


def _request(spec: str, a=None):
    """The configuration a command line asks for. The changes apply to the first one only."""
    from .configuration import ConfigurationError, WorkbenchConfig, changes_file
    arm, _, profile = spec.partition(":")
    if spec.lower().endswith(".json"):
        config = WorkbenchConfig.load(spec)
    elif spec.startswith("pr48."):
        config = WorkbenchConfig.preserved(spec)
    else:
        config = WorkbenchConfig.profile(arm, profile or "reference")
    if a is None:
        return config
    if a.bypass_stage2:
        config = config.bypass_stage2(name=a.name, note=a.note)
    asked: Dict[str, Dict[str, Any]] = changes_file(a.changes) if a.changes else {}
    for given in a.set:
        path, eq, text = given.partition("=")
        section, dot, name = path.strip().partition(".")
        if not (eq and dot and name):
            raise ConfigurationError(f"--set {given}: write it as stage3.max_depth=4")
        if name in asked.setdefault(section, {}):
            raise ConfigurationError(f"{section}.{name} is given twice")
        asked[section][name] = _value(text.strip())
    return config.change(asked, name=a.name, note=a.note) if asked else config


def _value(text: str) -> Any:
    """A value typed on a command line: JSON where it is JSON, otherwise the word itself."""
    words = dict(none=None, true=True, false=False)
    if text.lower() in words:
        return words[text.lower()]
    try:
        return json.loads(text)
    except ValueError:
        return text


EXPERIMENT = """Experiments on the corrected cascades, in a folder of your own outside the repository.

    experiment review SPEC PART [--stage S]              what a run would do now, and the code that confirms its fits. Nothing runs
    experiment run SPEC PART [--stage S] [--confirm CODE]
                                                         do it, in a worker process. It goes on where an interrupted run stopped
    experiment result SPEC PART [--stage S]              the outcome, or one stage as it stands
    experiment evaluate SPEC PART                        score it with the outer labels. This is counted
    experiment compare SPEC PART [--with OTHER]          its settings, actions and measures beside another one (default: the reference)
    experiment agreement SPEC PART                       how close a refit of the reference came to the sealed models
    experiment list | show ATTEMPT | counts              earlier attempts, one of them, and what was tried and scored

PART is --fold K for one fold, --context outer_0 for one diagnostic context, or nothing for all five folds. S is 1 to 4, features, scores or
policy, or router for the one router of Stage 2 that scores new rows. --again WHAT computes again what a sealed result would save: scores,
stage1 to stage4, or everything (once per part). --fresh does so for what an earlier attempt has done. --retry tries a step that failed once
more and keeps everything that was finished.

SPEC is an arm (opaque), an arm and a profile (opaque:balanced), a PR 48 design (pr48.R-1), an exported file (trial.json) or an earlier attempt
(20270104-101500-3f9a1c), which goes on. Change it on the way with --set stage3.max_depth=4 (once per setting), --changes FILE or
--bypass-stage2. The folder is --folder DIR or $CASCADE_WORKBENCH_EXPERIMENTS."""
ATTEMPT = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}")


#: The views and refusals name the Python calls. This is how a command line writes them.
TYPED = ((r'describe\(stage="?(\w+)"?, detail=True\)', r"config describe {spec} --stage \1 --detail"),
         (r'describe\(stage="?(\w+)"?\)', r"config describe {spec} --stage \1"), (r"\b(describe|preview|status)\(\)", r"config \1 {spec}"),
         (r"\bpreview\(fold=(\d)\)", r"config preview {spec} --fold \1"), (r"\bgive fold=(\d)", r"give --fold \1"),
         (r'\bcontext="(\w+)"', r"--context \1"), (r"\bcheck=True\b", "--check"),
         (r"WorkbenchConfig\.reference\(\.\.\.\)", "glass or opaque"), (r"Use override\(\.\.\.\)", "Use --set"),
         (r"\bfresh=True\b", "--fresh"), (r"\bretry=True\b", "--retry"), (r'\bagain="(\w+)"', r"--again \1"), (r"\bstore=\.\.\.", "--store DIR"))
#: The calls of an experiment, each with its arguments.
CALLS = re.compile(r"\b(review|run|evaluate|result|compare|agreement|stage)\(([^()]*)\)")


def _called(m, spec: str) -> str:
    """``run(stage=3, confirm='3f9a1c2b7d10')`` as a command."""
    name, options = m[1], []
    for given in filter(None, (g.strip() for g in m[2].split(","))):
        key, eq, value = given.partition("=")
        key, value = (key, value.strip("\"'")) if eq else ("stage", key.strip("\"'").removeprefix("stage"))
        options.append(f"--{key}" if value == "True" else f"--{key} {'S' if value == '...' else value}")
    return " ".join(["experiment", "result" if name == "stage" else name, spec, *options])


def _typed(text: Any, a, refused: bool = False) -> str:
    """The same words for a command line, with the configuration and the changes that were typed. Advice after a refusal leaves the changes
    out: with them it would be refused as well."""
    quoted = lambda word: f'"{word}"' if re.search(r"[\s,]", word) else word
    words = [str(getattr(a, "spec", "SPEC"))]
    if not refused:
        words += ["--bypass-stage2"] * getattr(a, "bypass_stage2", False)
        words += ["--changes", str(a.changes)] if getattr(a, "changes", None) else []
        words += [w for given in getattr(a, "set", ()) for w in ("--set", given)]
    text, spec = str(text), " ".join(map(quoted, words))
    if a.command == "experiment":
        part = [f"--{k} {getattr(a, k)}" for k in ("fold", "context") if getattr(a, k, None) is not None]
        part += [f"--again {w}" for w in getattr(a, "again", ())]
        text = CALLS.sub(lambda m: _called(m, " ".join([spec, *part])), text)
    for call, command in TYPED:
        text = re.sub(call, lambda m: m.expand(command.replace("{spec}", "\0")).replace("\0", spec), text)
    return text


def _config(a) -> int:
    from .configuration import ConfigurationError, architectures, profiles
    try:
        if a.action == "architectures":
            out = architectures()
        elif a.action == "profiles":
            out = profiles(a.arm)
        else:
            c = _request(a.spec, a)
            if a.action == "export":
                print(f"written: {c.export(a.file)}, identity {c.identity}")
                return 0
            out = (c.describe(stage=a.stage, detail=a.detail) if a.action == "describe" else c.describe(detail=True) if a.action == "show" else
                   c.compare(_request(a.earlier or c.arm)) if a.action == "compare" else c.preview(
                       a.scope, fold=a.fold, context=a.context, check=a.check, detail=a.detail, stores=R.Stores.find(a.store) if a.check else None,
                       again=a.again)
                   if a.action == "preview" else getattr(c, a.action)())
    except ConfigurationError as exc:
        print(f"refused: {_typed(exc, a, refused=True)}", file=sys.stderr)
        return 1
    print(json.dumps(out.data, indent=1, sort_keys=True) if a.json else _typed(out, a))
    _keep(a.out, out.data)
    found = (out.data.get("availability") or {}).get("status") if a.action == "preview" else None
    return dict(refused=1, missing=2).get(found, 0)


def _experiment(a) -> int:
    from .configuration import ConfigurationError
    from .experiments import Experiments, MissingResults
    from .history import COMPLETED, ExperimentError, allowed
    try:
        lab = Experiments(a.folder, store=a.store)
        lab.front_end = "terminal"
        if a.out:
            allowed(a.out, lab.folder.stores)                        # results stay out of the protected places, in this form too
        say = lambda line: print(_typed(line, a), flush=True, file=sys.stderr if a.json else sys.stdout)
        if a.action in ("list", "counts"):
            out = getattr(lab, a.action)()
        elif a.action == "show":
            out = lab.attempt(a.attempt)
        else:
            x = _of(lab, a.spec, a)
            if a.action == "review":
                out = x.review(a.stage, fresh=a.fresh, retry=a.retry)
            elif a.action == "run":
                out = x.run(a.stage, confirm=a.confirm, fresh=a.fresh, retry=a.retry, say=say)
            elif a.action == "evaluate":
                out = x.evaluate(fresh=a.fresh, retry=a.retry, say=say)
            elif a.action == "compare":
                out = x.compare(_of(lab, a.other, a, changed=False) if a.other else "reference")
            else:
                out = x.agreement() if a.action == "agreement" else x.stage(a.stage) if a.stage else x.result()
    except (ConfigurationError, ExperimentError, M.ManifestError, R.AccessError) as exc:
        print(f"refused: {_typed(exc, a)}", file=sys.stderr)
        return 2 if isinstance(exc, (MissingResults, R.MissingArtifact)) else 1
    except KeyboardInterrupt:
        return 130
    print(json.dumps(out.data, indent=1, sort_keys=True) if a.json else _typed(out, a))
    _keep(a.out, out.data)
    return 1 if a.action in ("run", "evaluate") and out.data.get("state", COMPLETED) != COMPLETED else 0


def _of(lab, spec: str, a, changed: bool = True):
    """The experiment a command line names: a configuration on a part of the data, or an earlier attempt."""
    from .configuration import ConfigurationError
    if ATTEMPT.fullmatch(spec):
        if changed and (a.set or a.changes or a.bypass_stage2 or a.again or a.fold is not None or a.context):
            raise ConfigurationError(f"{spec} is an attempt, so its settings and its part of the data are known. Leave the other options out")
        return lab.open(spec)
    return lab.experiment(_request(spec, a if changed else None), a.scope, fold=a.fold, context=a.context, again=a.again if changed else ())


def _changes_options(q) -> None:
    q.add_argument("--set", action="append", default=[], metavar="STAGE.SETTING=VALUE", help="change one setting; repeat for more")
    q.add_argument("--changes", type=Path, metavar="FILE", help='a JSON file of changes, for example {"stage3": {"max_depth": 4}}')
    q.add_argument("--bypass-stage2", action="store_true", help="leave the router out")
    q.add_argument("--name", default="", help="a name for the changed configuration")
    q.add_argument("--note", default="", help="a note to keep with it")


def _part_options(q) -> None:
    q.add_argument("--fold", type=int, help="one complete fold, 0 to 4")
    q.add_argument("--context", help="one diagnostic context, for example outer_0")
    q.add_argument("--again", action="append", default=[], metavar="WHAT", help="compute again what a sealed result would save: scores, stage1 to "
                                                                               "stage4 or everything; repeat for more")


def _experiment_parser(sub) -> None:
    q = sub.add_parser("experiment", help="experiments: review, confirm, run, compare and list them", description=EXPERIMENT,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    action = q.add_subparsers(dest="action", required=True, metavar="ACTION")
    for name, what in (("review", "what a run would do now, and the code that confirms its fits"), ("run", "run it, or go on with it"),
                       ("result", "the outcome, or one stage as it stands"), ("evaluate", "score it with the outer labels, which is counted"),
                       ("compare", "beside another experiment, or beside the reference"),
                       ("agreement", "how close a refit of the reference came to the sealed models"),
                       ("list", "every attempt"), ("show", "one attempt"), ("counts", "what was tried and scored")):
        q = action.add_parser(name, help=what, description=what + ". `experiment --help` explains SPEC and PART")
        if name == "show":
            q.add_argument("attempt", metavar="ATTEMPT", help="its ID, or the start or end of it")
        elif name not in ("list", "counts"):
            q.add_argument("spec", metavar="SPEC", help="glass, opaque:balanced, pr48.R-1, trial.json or an attempt")
            _changes_options(q)
            _part_options(q)
            q.set_defaults(scope="development")
        if name in ("review", "run", "result"):
            q.add_argument("--stage", help="one stage alone: 1 to 4, features, scores or policy, or router for the one router of Stage 2")
        if name in ("review", "run", "evaluate"):
            q.add_argument("--fresh", action="store_true", help="do it again although an earlier attempt has done it")
            q.add_argument("--retry", action="store_true", help="try a step that failed once more")
        if name == "run":
            q.add_argument("--confirm", metavar="CODE", help="the code that review shows. Without it nothing is fitted")
        if name == "compare":
            q.add_argument("--with", dest="other", metavar="OTHER", help="another SPEC on the same part (default: the sealed reference)")
        q.add_argument("--folder", type=Path, help="the folder of the experiments (default: $CASCADE_WORKBENCH_EXPERIMENTS)")
        q.add_argument("--store", type=Path, help=f"the artifact store (default: ${R.STORE_ENV}, else the repository)")
        q.add_argument("--json", action="store_true", help="print the content as JSON")
        q.add_argument("--out", type=Path, help="also write the content to a new JSON file")


STAGE2 = """The router of GLASS under development. None of these commands fits a model or starts a solver.

    stage2 find [--extraction DIR] [--in DIR]            where the rows of PR 48's arbiter are, known by their digests and not by a name
    stage2 replay [R-1] [--extraction DIR]               a recorded arbiter of PR 48 once more: rows, rules, routes, candidates and outer rows
    stage2 interaction [--fold K] [--confirm CODE]       what other requirements for one pass do to the other. Without the code it says what it takes
    stage2 agreement [--context outer_0]                 a router that was fitted again beside PR 47's sealed one

The extraction is --extraction DIR or $CASCADE_WORKBENCH_PR48_EXTRACTION, else it is looked for below $HOME/projects/research_evidence.
A fit of one router is an experiment: experiment review glass --context outer_0 --again stage2 --stage router shows what it takes."""


def _stage2(a) -> int:
    from .stage2 import command
    return command.main(a)


def _stage2_parser(sub) -> None:
    q = sub.add_parser("stage2", help="the router of GLASS: replay R-1, try requirements, compare a refit", description=STAGE2,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    action = q.add_subparsers(dest="action", required=True, metavar="ACTION")
    for name, what in (("find", "where the extraction of PR 48 is"), ("replay", "a recorded arbiter of PR 48 once more"),
                       ("interaction", "what other requirements for one pass do to the other"),
                       ("agreement", "a router that was fitted again beside the sealed one")):
        q = action.add_parser(name, help=what, description=what + ". `stage2 --help` has more")
        if name in ("find", "replay"):
            q.add_argument("--extraction", type=Path, metavar="DIR", help="the folder of the extraction")
        if name == "find":
            q.add_argument("--in", dest="places", type=Path, action="append", default=[], metavar="DIR", help="look below this folder; repeat for more")
        if name == "replay":
            q.add_argument("name", nargs="?", default="R-1", choices=("R-1", "G-2", "GLASS-A0"), help="the configuration (default: R-1)")
        if name == "interaction":
            q.add_argument("--fold", type=int, help="one fold, 0 to 4 (default: all five)")
            q.add_argument("--confirm", metavar="CODE", help="the code that the same command shows without it")
        if name == "agreement":
            q.add_argument("--context", default="outer_0", help="the context of the refit (default: outer_0)")
            q.add_argument("--folder", type=Path, help="the folder of the experiments (default: $CASCADE_WORKBENCH_EXPERIMENTS)")
        if name != "find":
            q.add_argument("--store", type=Path, help=f"the artifact store (default: ${R.STORE_ENV}, else the repository)")
        q.add_argument("--json", action="store_true", help="print the content as JSON")
        q.add_argument("--out", type=Path, help="also write the content to a new JSON file")


def _config_parser(sub) -> None:
    q = sub.add_parser("config", help="configurations: describe, change, compare, preview, export", description=CONFIG,
                       formatter_class=argparse.RawDescriptionHelpFormatter)
    action = q.add_subparsers(dest="action", required=True, metavar="ACTION")
    add = lambda name, what: action.add_parser(name, help=what, description=what + ". `config --help` explains SPEC")
    shown = [add("architectures", "the arms, the architectures and the PR 48 designs"), add("profiles", "the named profiles")]
    shown[1].add_argument("arm", nargs="?", help="glass or opaque (default: both)")
    for name, what in (("describe", "what a configuration is, or one of its stages"), ("show", "every effective setting"),
                       ("status", "provenance, exposure, qualification, adoption and uses"), ("validate", "check a configuration"),
                       ("compare", "what differs between two configurations"), ("preview", "what would be reused and refitted"),
                       ("export", "write a configuration to a new file")):
        q = add(name, what)
        q.add_argument("spec", metavar="SPEC", help="glass, opaque:balanced, pr48.R-1 or trial.json")
        if name == "compare":
            q.add_argument("earlier", nargs="?", metavar="EARLIER", help="another SPEC (default: the reference of the same arm)")
        if name == "export":
            q.add_argument("file", type=Path, metavar="FILE", help="a new .json file")
        _changes_options(q)
        if name == "describe":
            q.add_argument("--stage", help="1, 2, 3, 4 or policy")
        if name in ("describe", "preview"):
            q.add_argument("--detail", action="store_true", help="more technical information")
        if name == "preview":
            q.add_argument("--scope", default="development", help="development (default) or full_population")
            _part_options(q)
            q.add_argument("--check", action="store_true", help="hash the files it would reuse, and read the state of the gate")
            q.add_argument("--store", type=Path, help=f"with --check: the artifact store (default: ${R.STORE_ENV}, else the repository)")
        if name != "export":
            shown.append(q)
    for q in shown:
        q.add_argument("--json", action="store_true", help="print the content as JSON")
        q.add_argument("--out", type=Path, help="also write the content to a new JSON file")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cascade_workbench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    q = sub.add_parser("manifest", help="check or publish the manifest")
    q.add_argument("--write", action="store_true", help="publish the derived manifest over the tracked copy")
    sub.add_parser("list", help="every system and what it offers")
    q = sub.add_parser("show", help="one entry")
    q.add_argument("id")
    q = sub.add_parser("verify", help="hash the files of the systems, and open them with --load")
    q.add_argument("ids", nargs="*")
    q.add_argument("--load", action="store_true", help="also open every offered reference")
    q.add_argument("--store", type=Path, help=f"the artifact store (default: ${R.STORE_ENV}, else the repository)")
    q.add_argument("--out", type=Path, help="the full result as JSON, a new file")
    q = sub.add_parser("gate", help="the reproduction gate")
    q.add_argument("action", choices=("run", "status"))
    q.add_argument("arms", nargs="*", help="glass, opaque or both (default)")
    q.add_argument("--fresh", action="store_true", help="run every unit again, also those an earlier run finished")
    q.add_argument("--store", type=Path, help=f"the artifact store (default: ${R.STORE_ENV}, else the repository)")
    q.add_argument("--state", type=Path, help="where results are kept (default: $CASCADE_WORKBENCH_STATE, else cascade_workbench/local)")
    q.add_argument("--out", type=Path, help="status: the full states as JSON, a new file")
    q = sub.add_parser("environment", help="this environment against the recorded one")
    q.add_argument("--write", action="store_true", help="publish the reference environment and its constraints file from the sealed records")
    q.add_argument("--out", type=Path, help="the full report as JSON, a new file")
    q = sub.add_parser("phase1", help="identity of the accepted Phase 1 reproduction")
    q.add_argument("--store", type=Path, help=f"the artifact store (default: ${R.STORE_ENV}, else the repository)")
    q.add_argument("--notebooks", type=Path, help="the folder of the four recorded notebook copies")
    q.add_argument("--out", type=Path, help="the full result as JSON, a new file")
    _config_parser(sub)
    _experiment_parser(sub)
    _stage2_parser(sub)
    a = ap.parse_args(argv)
    try:
        if getattr(a, "out", None) and a.out.exists():
            raise M.ManifestError(f"{a.out} exists already: a result is never overwritten")
        if getattr(a, "out", None) and not a.out.absolute().parent.is_dir():
            raise M.ManifestError(f"{a.out}: the folder does not exist, so nothing was run")
        if a.command in ("gate", "environment", "phase1", "config", "experiment", "stage2"):
            return dict(gate=_gate, environment=_environment, phase1=_phase1, config=_config, experiment=_experiment, stage2=_stage2)[a.command](a)
        if a.command == "manifest":
            body = M.write() if a.write else M.current()
            print(f"{'published' if a.write else 'up to date'}: {len(body['systems'])} systems, content {body['content_sha256']}")
        elif a.command == "list":
            for name, e in M.current()["systems"].items():
                offers = [s for s, c in e["capabilities"].items() if c["available"]]
                print(f"{name:34s} {e['role']:24s} {e['arm']:7s} {', '.join(offers) or 'verification and records only'}")
        elif a.command == "show":
            print(json.dumps(R._entry(R._trust(), a.id), indent=1, ensure_ascii=False))
        else:
            out = verify(a.ids, R.Stores.find(a.store), a.load)
            for part in ("authentication", "loading"):
                print(f"{part}: " + ", ".join(f"{v}" if k == "status" else f"{v} {k.replace('_', ' ')}" for k, v in out[part].items()))
            print(f"result: {out['status']}")
            _keep(a.out, out)
            return dict(passed=0, failed=1).get(out["status"], 2)
    except (M.ManifestError, R.AccessError) as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, R.MissingArtifact) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
