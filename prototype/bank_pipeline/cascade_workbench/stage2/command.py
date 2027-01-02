"""The commands of ``python -m cascade_workbench stage2`` (``__main__`` has their options). None of them fits a model or starts a solver. The two that search
count that while they run (``work.counting``), and say so if the count is not complete.

``replayed`` is also what a validation calls: every line of an arbiter that can be made again, and what was left out."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import numpy as np

from ..views import Report, bullets, table
from . import archive as Z

NAMES = ("R-1", "G-2", "GLASS-A0")


def find(a: Any) -> Tuple[int, Report]:
    """The folders that hold a list of files like that of the extraction, and which of them is the registered one."""
    kept, places = Z.Archive.tracked(), [Path(p) for p in a.places] or None
    seen = Z.look(places if places is not None else Z.roots(), kept.registered)
    lines = [f"PR 48's extraction, as registered: {kept.registered['folder']}, digest of its list of files {kept.registered['sums'][:12]}", ""]
    if len(seen):
        lines += [table([(r.folder, r.sums[:12], "the registered one" if r.registered else "another one") for r in seen.itertuples()], (
            "Folder", "Digest of its list", "It is")), ""]
    try:
        folder = kept.find(a.extraction, places)
    except (Z.NotFound, Z.RecordError) as exc:
        return 2 if isinstance(exc, Z.NotFound) else 1, Report("\n".join([*lines, str(exc)]),
                                                               dict(status="missing" if isinstance(exc, Z.NotFound) else "refused", found=len(seen)))
    e = kept.open(folder)
    lines += [f"{folder}", f"All {len(e.checks)} checks hold: its files, and its rows against the records that PR 48 tracks. Nothing was written there."]
    return 0, Report("\n".join(lines), dict(status="authenticated", found=len(seen), checks=len(e.checks), sums=kept.registered["sums"]))


def _run(a: Any):
    """An opened replay of the accepted GLASS. It reads the sealed store and fits nothing."""
    from .. import replay
    from ..configuration import WorkbenchConfig
    from ..experiments import Experiments
    folder = tempfile.mkdtemp(prefix="cascade_")
    run = replay.Replay(Experiments(folder, store=a.store).experiment(WorkbenchConfig.reference("glass"), fold=getattr(a, "fold", None)))
    run.open()
    return run


def replayed(kept: Z.Archive, name: str, run: Any = None, extraction: Any = None) -> Dict[str, Any]:
    """Everything that can be made again of an arbiter, as one table of lines, with what was left out and why."""
    import pandas as pd
    from . import replays as R
    parts, left = [], []
    if extraction is not None:
        kept.open(extraction)
        parts += [R.fitting(kept, name), R.searches(kept, name, {}), *([R.frontier(kept)] if name == "R-1" else [])]
    else:
        left.append("the fitting rows, the candidates and the frontier: they need PR 48's extraction")
    if kept.run(name).outer is None:
        left.append("the outer rows: PR 48 never scored them with it")
    elif run is not None:
        parts.append(R.outer(kept, name, run).lines)
    lines = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=R.COLUMNS)
    return dict(lines=lines, summary=R.summed(lines) if len(lines) else pd.DataFrame(), left=left)


def nothing_ran(counted: Mapping[str, Any]) -> str:
    """What the count allows to say about fits and the solver."""
    if not counted["complete"]:
        return f"NOT VERIFIED: whether a model was fitted or a solver ran. {counted['counted']} of {counted['processes']} processes have counted it."
    if counted["fits"] or counted["solver_runs"]:
        return f"{counted['fits']:,} FITS AND {counted['solver_runs']:,} SOLVER RUNS WERE COUNTED. This command must make none."
    return "No model was fitted and no solver ran, counted here and in every process of the searches."


def replay(a: Any) -> Tuple[int, Report]:
    """One arbiter once more, with a table of what was compared and every line that does not agree. Whether it agrees and what was fitted are two questions,
    each with its own answer."""
    from . import replays as R
    from . import work as W
    kept = Z.Archive.tracked()
    folder = kept.find(a.extraction)
    with W.counting() as count:
        out = replayed(kept, a.name, _run(a) if kept.run(a.name).outer is not None else None, folder)
    counted = count.record()
    s, lines = out["summary"], out["lines"]
    off, wrong = lines[~lines.holds], int((~lines.holds & lines.exact).sum())
    text = [f"{a.name} of PR 48 once more, from {Path(folder).name} and PR 47's sealed scores", "", table([(
        r.part, f"{r.compared:,}", f"{r.agree:,}", f"{r.may_differ:,}", f"{r.contradict:,}") for r in s.itertuples()], (
            "Part", "Compared", "Agree", "Differ by ties", "Contradict")), ""]
    if len(off):
        fold = lambda k: "-" if k is None or k != k else str(int(k))
        text += [
            table([(fold(r.fold), r.part, r.what, r.recorded, r.found) for r in off.head(40).itertuples()], ("Fold", "Part", "What", "Recorded", "Found")), ""
        ]
    text += bullets([
        nothing_ran(counted), "No outer label was read.", f"That the sets of {a.name} are the best ones was proved by the solver in its "
        "own run. That is recorded, and was not repeated.", *[f"Left out: {x}." for x in out["left"]],
        *["The rows are made up. Nothing here is a result."] * kept.synthetic
    ])
    text += ["", f"{a.name} is reproduced: nothing contradicts its record." if not wrong else f"{wrong:,} lines contradict the record."]
    return (0 if not wrong and counted["fits"] == counted["solver_runs"] == 0 else 1), Report("\n".join(text), dict(
        name=a.name, run=kept.run(a.name).run, fits=counted["fits"], solver_runs=counted["solver_runs"], counted=counted, compared=len(
            lines), contradict=wrong, may_differ=len(off) - wrong,
        summary=R.summed(lines).to_dict("records"), extraction=kept.registered["sums"], synthetic=kept.synthetic))


def interaction(a: Any) -> Tuple[int, Report]:
    from . import interplay as I
    from . import work as W
    from .desk import Desk
    if a.confirm:
        with W.counting() as count:
            made = _interaction(a, I, Desk)
        counted = count.record()
        zero = counted["fits"] == counted["solver_runs"] == 0
        return (0 if zero else 1), Report(f"{made}\n  - {nothing_ran(counted)}", dict(
            made.data, fits=counted["fits"], solver_runs=counted["solver_runs"], counted=counted))
    return 0, _interaction(a, I, Desk)


def _interaction(a: Any, I: Any, Desk: Any) -> Report:
    run = _run(a)
    desk = Desk(run)
    studies = desk.studies()
    if not a.confirm:
        r = I.review(desk, studies)
        said = str(r).rsplit("Nothing was run.", 1)[0] + f"Nothing was run. To start: the same command with --confirm {r.data['confirmation']}"
        return Report(said, r.data)
    f = I.table(desk, studies, confirm=a.confirm)
    same, of = I.sound(desk, studies)
    held = f"In {same} of the {of} recorded searches that are proved with up to three rules, the best set found here takes as many rows as the recorded one."
    return Report(
        I.text(f) + f"\n  - {held}",
        dict(lines=f.replace({
            np.nan: None
        }).to_dict("records"),
             summary=I.summed(f).replace({
                 np.nan: None
             }).to_dict("records"),
             folds=[int(k) for k in run.folds],
             proved=of,
             proved_equal=same,
             synthetic=made_up(run)))


def made_up(run: Any) -> bool:
    """Whether the rows are synthetic."""
    return run.standing()[0] == "fixture"


def agreement(a: Any) -> Tuple[int, Report]:
    from ..configuration import WorkbenchConfig
    from ..experiments import Experiments
    from . import agreement as Q
    x = Experiments(a.folder, store=a.store).experiment(WorkbenchConfig.reference("glass"), context=a.context, again=["stage2"])
    a.fold = int(a.context[-1])
    return 0, Q.report(x, _run(a))


def main(a: Any) -> int:
    from ..configuration import ConfigurationError
    from ..history import ExperimentError
    from .. import manifest as M
    from .. import reference as R
    from ..rulebook import EvidenceError
    from .populations import OtherRows
    from .trials import NotPossible, Unconfirmed
    from .work import WorkFailed
    try:
        code, out = dict(find=find, replay=replay, interaction=interaction, agreement=agreement)[a.action](a)
    except Z.NotFound as exc:
        print(f"missing: {exc}", file=sys.stderr)
        return 2
    except (Z.RecordError, EvidenceError, ConfigurationError, ExperimentError, M.ManifestError, R.AccessError, Unconfirmed, NotPossible, OtherRows,
            WorkFailed) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2 if isinstance(exc, R.MissingArtifact) else 1
    print(json.dumps(out.data, indent=1, sort_keys=True) if a.json else str(out))
    if a.out:
        with open(a.out, "x", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(out.data, indent=1, sort_keys=True) + "\n")
    return code
