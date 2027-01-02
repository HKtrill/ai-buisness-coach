"""What PR 48 recorded about its symbolic arbiter, and the rows behind it. All of it is read, and nothing of it is changed.

    kept = archive.Archive.tracked()               # the records of GLASS-A0, G-1, G-2 and R-1 in the repository, each authenticated
    kept.generation("R-1")                         # what its searches made, by fold and depth
    kept.open(kept.find())                         # the extraction with the fitting rows, which is kept outside of Git
    kept.study("R-1", 0)                           # the arbiter of a fold with its rows (``populations.Study``)
    kept.outer("R-1", run)                         # its decisions on the outer rows, made again from PR 47's sealed scores

**Records.** The outcome of a run names its lock record by digest, the lock record names the receipt of every fit, and a receipt the ids of the rows that
Pass 2 was chosen on. Each is read through that chain.

**The fold of a record.** A generation record says itself for which fold it was made, and it stands in the lock of a fold. The notebook of PR 48 gave both to
one table line and stopped there (cell ``g2dev-18``). Here both are read and have to be the same. A record without a fold, with something else in its place,
or with another fold than the lock around it is an error that names the two. Neither is dropped, and neither replaces the other.

**The extraction** (``pr48_g2_extract``) has the rows that the EBM filter of GLASS-A0 left open in every fold, with their bins, predicates, scores and fitting
labels. PR 48 registered the digest of its list of files, and by that it is known, and not by its name, its place or its date (``find``). ``open`` holds
every file against that list, and the rows against the tracked locks: their bins, their ids, the decisions of the filter, and the edges of the predicates.

**What belongs to which rows.** GLASS-A0 and G-2 share one group of rows for Pass 2. R-1 has a looser Pass 1, so its Pass 2 has rows of its own. PR 48's
frontier was computed on the rows of GLASS-A0. None of these is the group of the corrected cascade."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import manifest as M
from .. import rulebook as B
from ..failures import attach
from .populations import ARBITER, Checks, Study

NAMES = ("GLASS-A0", "G-1", "G-2", "R-1")
#: How each one's Pass 2 search treats two conditions, by the names of ``generation``.
SEARCH = MappingProxyType({"GLASS-A0": "a0", "G-1": "a0", "G-2": "g2", "R-1": "r1"})
#: PR 48's own names for these settings (``stage2_dev.PROFILES``).
PROFILE = MappingProxyType({"GLASS-A0": "glass_a0", "G-1": "glass_a0", "G-2": "g2", "R-1": "r1"})
#: The extraction as PR 48 registered it (``research_logs/figures/pr48_step4a_r1_frontier.py``). A test holds these against that file.
REGISTERED = MappingProxyType(dict(folder="pr48_g2_extract_20261223_123731", sums="29908908972590bd703e75bfc968235339915c8422ee287c2bf89cbace9f697a",
                                   frontier="5e84196ade72ae207bd701d1bb584019f479f7bd59092a37b92096faa357548a"))
FRONTIER = "research_logs/figures/pr48_step4a_r1_frontier.json"
#: PR 48's replay of R-1 on the rows of GLASS-A0, as ``step4a/glass_r1.md`` states it in section 8: rules with two and three conditions, those that passed the
#: gates, and the rows and subscribers of the set that the solver chose. A test holds these against that table.
REPLAYED = MappingProxyType({0: (1811, 100, 103, 160, 32), 1: (1903, 100, 113, 205, 41), 2: (1816, 100, 105, 158, 32), 3: (1830, 100, 117, 72, 15), 4: (
    1884, 100, 104, 208, 42)})
SUMS, SUMMARY, KIND, PLACE = "SHA256SUMS.txt", "extract.json", "pr48_g2_extract", "CASCADE_WORKBENCH_PR48_EXTRACTION"
FOLDS = range(5)


class RecordError(ValueError):
    """A record of PR 48 is not what it says, or contradicts the record around it."""


class NotFound(FileNotFoundError):
    """The extraction is not here, or nobody can say which one is meant. The message says what to do."""


def need(ok: Any, message: str, kind: type = RecordError, fold: Optional[int] = None) -> None:
    if not ok:
        raise attach(kind(message), step="stage2", fold=fold)


class Sealed(NamedTuple):
    """One configuration of the arbiter as PR 48 recorded it: its locks, the receipts of its fits, its decisions on the outer rows, and their evaluation."""
    name: str
    run: str
    locks: Mapping[str, Any]
    fits: Mapping[int, Mapping[str, Any]]
    outer: Optional[Mapping[str, Any]]
    evaluation: Optional[Mapping[str, Any]]

    def lock(self, fold: int) -> Mapping[str, Any]:
        return self.locks["folds"][str(fold)]


# =========================================================================== the tracked records
def _tracked(name: str) -> Sealed:
    """A run of PR 48 through the chain of its records."""
    from feature_research import research_records as records
    from selective_cascade import a0 as R, registry as G
    from selective_cascade.corrections import glass_g1 as G1, refinement as RF
    root = M.BANK / "research_logs" / "pr48"

    def read(folder: Path, run: str, record: str, digest: Optional[str]) -> Mapping[str, Any]:
        body = records.read_run_record(run, record, root=folder)
        need(digest is None or body["content_sha256"] == digest, f"{name}: {record} of run {run} is not the one that its outcome names")
        return body
    with M._sealed():
        if name == "GLASS-A0":
            folder, run = root, G1.COMMIT2_RUN
            evaluation = read(folder, run, "a0_evaluation", G1.COMMIT2_EVALUATION)
            of, outer = dict(locks=("a0_locks", evaluation["binding"]["a0_locks"])), ("node_outer", evaluation["binding"]["outer"])
        else:
            registry = G.Registry()
            if name == "R-1":
                outcome = next((r for r in RF.Ledger(registry=registry).verify(inputs=False) if r["kind"] == "refinement_outcome"), None)
                folder, short = root / "step4a_corrections" / RF.ROOT_NAME, "r1"
            else:
                outcome = registry.verify(inputs=False).find("iteration_outcome", "glass.iteration" + ("1" if name == "G-1" else "2"))
                folder, short = root / "step4a_corrections" / ("" if name == "G-1" else "iteration2"), "g1" if name == "G-1" else "g2"
            need(outcome is not None, f"{name}: no outcome is recorded")
            said = outcome["body"]["detail"]["run"]
            run, of = said["run_id"], dict(locks=(f"{short}_locks", said["locks"]))
            evaluation = read(folder, run, f"{short}_evaluation", said["evaluation"]) if said.get("evaluation") else None
            outer = (f"node_{short}_outer", said["outer"]) if said.get("outer") else None
        locks = read(folder, run, *of["locks"])
        fits = {k: read(folder, run, f"node_{R.base_node(k)}", locks["folds"][str(k)]["nodes"][R.base_node(k)]["content_sha256"]) for k in FOLDS}
        return Sealed(name, run, locks, fits, None if outer is None else read(folder, run, *outer), evaluation)


# =========================================================================== what the searches made
_COUNTS = ("parents", "considered", "accepted", "distinct", "beam", "meets_union_precision", "meets_union_obligations_alone")


def enclosing(name: str, key: Any, lock: Mapping[str, Any]) -> int:
    """The fold of a lock, from its place in the record and from what it says itself."""
    need(isinstance(key, str) and key in {str(k) for k in FOLDS}, f"{name}: {key!r} is no fold of a lock record")
    inside = lock.get("fold")
    need(type(inside) is int and inside == int(key), f"{name}: the lock in the place of fold {key} says fold {inside!r}", fold=int(key))
    return int(key)


def reasons(search: str) -> Tuple[str, ...]:
    """The reasons for which a Pass 2 search can refuse a rule at any length, in the order of its code. They are the columns of its table, whatever a record
    happens to count."""
    from .generation import refusals
    every = {n: None for d in (3, 2) for n in refusals("pass2", d, search)}
    return tuple(every)


def depth(name: str, fold: int, number: int, record: Any, search: str) -> Dict[str, Any]:
    """One generation record as a line of a table, after its fold was held against the fold of the lock around it (module docstring)."""
    from .generation import refusals

    def hold(ok: Any, said: str) -> None:
        need(ok, f"{name}, generation record {number} in the lock of fold {fold}: {said}", fold=fold)
    hold(isinstance(record, Mapping), "this is no record")
    hold("fold" in record, "it names no fold, and every one has to")
    hold(type(record["fold"]) is int, f"its fold is {record['fold']!r}, and that is no whole number")
    hold(record["fold"] == fold, f"it was recorded for fold {record['fold']}. Both cannot be right, so neither is shown")
    hold(type(record.get("depth")) is int and record["depth"] >= 2, "it names no depth")
    for n in _COUNTS:
        hold(type(record.get(n)) is int and record[n] >= 0, f"{n} is no count")
    refused = record.get("rejected")
    hold(isinstance(refused, Mapping) and all(type(v) is int and v >= 0 for v in refused.values()), "its rejections are no counts")
    known, here = reasons(search), refusals("pass2", record["depth"], search)
    strange = sorted(str(k) for k in refused if k not in known)
    hold(not strange, f"it counts refusals for {', '.join(strange)}, and this search knows no such reason")
    never = [k for k in known if k in refused and k not in here]
    hold(not never, f"a refusal for {', '.join(never)} is recorded at a length where its search never asks for it")
    empty = record["considered"] - record["accepted"] - sum(refused.values())
    hold(empty >= 0 and record["beam"] <= record["distinct"] <= record["accepted"], "its counts do not add up")
    span = lambda what, n: (record.get(what) or {}).get(n, np.nan)
    return dict(fold=fold,
                depth=record["depth"],
                **{n: record[n]
                   for n in _COUNTS[:2]},
                no_row=empty,
                **{
                    f"refused_{k}": float(refused.get(k, 0)) if k in here else np.nan
                    for k in known
                },
                **{n: record[n]
                   for n in _COUNTS[2:]},
                **{f"{w}_{n}": float(span(w, n))
                   for w in ("precision", "support")
                   for n in ("min", "median", "max")})


def generation(run: Sealed) -> pd.DataFrame:
    """What the Pass 2 searches of a run made, one line for each fold and depth, as recorded by its fits. Empty for a run that recorded none.

    ``refused_...`` has 0 where the search asked and refused nobody, and nothing at all where it never asks a rule of this length. The record counts refusals
    alone, and only those that happened. Which questions a search asks is known from its code (``generation.refusals``). So the columns and their order hang
    on the search and not on the record, and a refusal for another reason is an error."""
    out = []
    for key in sorted(run.locks["folds"]):
        lock = run.locks["folds"][key]
        fold, said = enclosing(run.name, key, lock), lock.get("generation")
        need(said is None or isinstance(said, Mapping) and isinstance(said.get("depths"), list),
             f"{run.name}, fold {fold}: the generation record has no list of depths", fold=fold)
        need(said is None or said.get("consistent") is True, f"{run.name}, fold {fold}: its recorder has noted a problem", fold=fold)
        out += [depth(run.name, fold, i, d, SEARCH[run.name]) for i, d in enumerate((said or {}).get("depths", ()), 1)]
    frame = pd.DataFrame(out)
    return frame.sort_values(["fold", "depth"], kind="stable").reset_index(drop=True) if len(frame) else frame


def gates(run: Sealed) -> pd.DataFrame:
    """What the gates of the selector refused, for every search of a run: Pass 1, its inner folds, and Pass 2. One rule can fail several gates."""
    out = []
    for key in sorted(run.locks["folds"]):
        lock = run.locks["folds"][key]
        fold, said = enclosing(run.name, key, lock), lock.get("gate_rejections")
        if not said:
            continue
        need(said.get("consistent") is True, f"{run.name}, fold {fold}: the recorder of its gates has noted a problem", fold=fold)
        for step in B.PASSES:
            for name, a in ((said.get(step) or {}).get("aggregate") or {}).items():
                parts = name.split("|")
                need(len(parts) == 3 and parts[0] == step and parts[1] == f"fold{fold}", f"{run.name}: the gates of {name} stand in the lock of fold {fold}",
                     fold=fold)
                call = int(parts[2].partition("call")[2])
                search = B.NAMES[step] if step == "pass2" or call == 0 else f"Pass 1 without inner fold {call - 1}"
                out.append(dict(fold=fold, step=step, search=search, candidates=int(a["candidates"]), eligible=int(a["eligible"]), **{
                    f"refused_{g}": int(n) for g, n in sorted(a["rejected_by"].items())}))
    return pd.DataFrame(out)


# =========================================================================== finding the extraction
def roots() -> List[Path]:
    """Where the evidence of PR 48 lies on the research machine."""
    home = Path.home() / "projects" / "research_evidence"
    return [home / "pr48", home]


def look(places: Iterable[os.PathLike], registered: Mapping[str, str] = REGISTERED) -> pd.DataFrame:
    """Every extraction below some folders, by what it holds: a list of files beside a summary of the right kind. Nothing is written, and no file of rows is
    opened."""
    out, seen = [], set()
    for place in places:
        for at, folders, files in os.walk(place, onerror=lambda exc: None):
            folders[:] = sorted(f for f in folders if f not in (".git", ".venv", "node_modules", "__pycache__"))
            if SUMS not in files or SUMMARY not in files or os.path.realpath(at) in seen:
                continue
            seen.add(os.path.realpath(at))
            try:
                kind = json.loads(Path(at, SUMMARY).read_text(encoding="utf-8")).get("kind")
                digest = hashlib.sha256(Path(at, SUMS).read_bytes()).hexdigest()
            except (OSError, ValueError, AttributeError):
                kind, digest = None, ""
            if kind == KIND:
                out.append(dict(folder=str(at), name=Path(at).name, sums=digest, registered=digest == registered["sums"]))
    return pd.DataFrame(out, columns=["folder", "name", "sums", "registered"])


def find(given: Optional[os.PathLike] = None, places: Optional[Sequence[os.PathLike]] = None, registered: Mapping[str, str] = REGISTERED) -> Path:
    """The folder of the registered extraction: ``given``, or ``$CASCADE_WORKBENCH_PR48_EXTRACTION``, or what is found below the evidence of PR 48.

    Only the registered digest decides. Copies with that digest hold the same files, so the first of them will do. An extraction with another digest is never
    taken for it, whatever its name says, and is named."""
    asked = given or os.environ.get(PLACE)
    found = look([asked] if asked else [p for p in (places or roots()) if Path(p).is_dir()], registered)
    good = found[found.registered]
    if len(good):
        return Path(sorted(good.folder, key=lambda p: (len(p), p))[0])
    where = str(asked) if asked else ", ".join(str(p) for p in (places or roots()))
    others = "".join(f"\n  {r.folder}: another one ({r.sums[:12] or 'no list of files'})" for r in found.itertuples())
    raise attach(NotFound(
        f"the extraction {registered['folder']} of PR 48 is not below {where}. It is known by the SHA-256 of its {SUMS}, {registered['sums'][:16]}..." + (
            f" These are not it:{others}\n" if others else " No extraction at all is there. ") + "Nothing was made or changed. To look for it in PowerShell:\n"
        "  Get-ChildItem $HOME\\projects -Recurse -Filter extract.json -ErrorAction SilentlyContinue | ForEach-Object { Get-FileHash (Join-Path "
        f"$_.DirectoryName '{SUMS}') }}\nand then name its folder: $env:{PLACE} = 'FOLDER', or EXTRACTION in the notebook"), step="stage2")


class Extraction(NamedTuple):
    """The authenticated rows of the arbiter in every fold, as ``stage2_dev.load_extract`` reads them."""
    folder: Path
    folds: Mapping[int, Mapping[str, Any]]
    checks: pd.DataFrame


# =========================================================================== everything together
class Archive:
    """The runs of PR 48 and, once it was opened, its extraction (module docstring)."""

    def __init__(self, runs: Mapping[str, Sealed], registered: Mapping[str, str] = REGISTERED, *, synthetic: bool = False, frontier: Optional[
            Mapping[str, Any]] = None, replayed: Mapping[int, Tuple[int, ...]] = REPLAYED, floors: Optional[Mapping[str, float]] = None):
        self.runs, self.registered, self.synthetic, self.replayed, self._frontier = dict(runs), dict(registered), synthetic, dict(replayed), frontier
        self._floors = floors
        self.extraction: Optional[Extraction] = None
        self._studies: Dict[Tuple[str, int], Study] = {}

    @classmethod
    def tracked(cls) -> "Archive":
        return cls({n: _tracked(n) for n in NAMES})

    def __repr__(self) -> str:
        return f"<PR 48's records of {', '.join(self.runs)}, {'with' if self.extraction else 'without'} the extraction>"

    def run(self, name: str) -> Sealed:
        need(name in self.runs, f"{name!r}: PR 48 has {', '.join(self.runs)}")
        return self.runs[name]

    def generation(self, name: str) -> pd.DataFrame:
        return generation(self.run(name))

    def gates(self, name: str) -> pd.DataFrame:
        return gates(self.run(name))

    @property
    def frontier(self) -> Mapping[str, Any]:
        """PR 48's frontier on the rows of GLASS-A0, as the data of its figure keep it."""
        if self._frontier is None:
            body = json.loads((M.BANK / FRONTIER).read_text(encoding="utf-8"))
            need(body.get("kind") == "pr48_step4a_r1_frontier_figure" and body["extract"]["sums_sha256"] == self.registered["sums"] and body[
                "frontier_sha256"] == self.registered["frontier"], "the data of PR 48's frontier are not about the registered extraction")
            self._frontier = body
        return self._frontier

    @property
    def floors(self) -> Mapping[str, float]:
        """What PR 48 asked of the whole selective system on the fitting rows of a fold, by its decision contract."""
        if self._floors is None:
            from selective_cascade import contract as K
            self._floors = dict(K.registration()["constraints"]["floors"]["glass"])
        return self._floors

    # ------------------------------------------------------------------------------------------------ the rows
    def find(self, given: Optional[os.PathLike] = None, places: Optional[Sequence[os.PathLike]] = None) -> Path:
        return find(given, places, self.registered)

    def open(self, folder: os.PathLike) -> Extraction:
        """Authenticate the extraction in a folder and hold it against the tracked records (module docstring). Nothing is written."""
        from selective_cascade import a0 as R, glass_a0 as A
        from selective_cascade.corrections import stage2_dev as D
        from stage2_crossfit.inner_features import frame_fingerprint
        folder, found = Path(folder), Checks("The extraction of PR 48")
        need((folder / SUMS).is_file(), f"{folder} has no {SUMS}, so it is no extraction", NotFound)
        found.same(f"The digest of {SUMS}", self.registered["sums"], hashlib.sha256((folder / SUMS).read_bytes()).hexdigest())
        listed = sorted(line.split("  ", 1)[1] for line in (folder / SUMS).read_text(encoding="ascii").splitlines())
        here = {p.name for p in folder.iterdir()} - {SUMS}
        read = {SUMMARY, *(f"fold{k}.npz" for k in FOLDS)}
        found.holds("Every file that is read is in this list, and here", read <= set(listed) <= here,
                    f"{len(listed)} files, and {len(here - set(listed))} others that "
                    "nobody reads")
        rows = D.load_extract(folder)                                # it hashes every file
        found.holds("The bytes of every file", True, f"{len(listed)} files")
        base, first = self.run("GLASS-A0"), rows["summary"]
        found.same("The run behind it", (base.run, base.locks["content_sha256"]), (first["commit2"]["run_id"], first["commit2"]["a0_locks"]))
        for k in FOLDS:
            f, said = rows["folds"][k], base.fits[k]["record"]["prepare"]
            found.same(f"Fold {k}: the rows, the bins and the predicates", said["arbiter_frame"], frame_fingerprint(f["X"]))
            found.same(f"Fold {k}: the decisions of the filter", said["honest_sha256"], R.array_digest(np.asarray(f["filter_honest"], np.int8)))
            found.same(f"Fold {k}: rows and subscribers", (said["remainder"]["rows"], said["remainder"]["positives"], said["fitting_rows"], said[
                "fitting_positives"]), (len(f["X"]), int(f["y"].sum()), f["fitting_rows"], f["fitting_subscribers"]))
            found.same(f"Fold {k}: the edges of the score predicates", {n: list(v) for n, v in said["edges"].items()}, dict(
                lrprob=list(A.tercile_edges(f["lr_p"])), ebmprob=list(A.tercile_edges(f["ebm_p"]))), shown=False)
            again = A.score_predicates(f["lr_p"], f["ebm_p"], np.zeros(len(f["X"])), np.zeros(len(f["X"])), said["edges"], f["X"].index)
            terciles = [c for c in A.SCORE_PREDICATES if "prob_" in c and c in f["X"]]
            found.holds(f"Fold {k}: the score predicates, made again from the scores", all(np.array_equal(again[c], f["X"][c]) for c in terciles),
                        f"{len(terciles)} predicates")
            found.same(f"Fold {k}: the rows of Pass 2 of GLASS-A0",
                       list(base.fits[k]["record"]["evidence"]["remainder"]["index"]),
                       f["X"].index[f["pass2"]].tolist(),
                       shown=False)
        self.extraction, self._studies = Extraction(folder, rows["folds"], found.frame()), {}
        return self.extraction

    def study(self, name: str, fold: int) -> Study:
        """The arbiter of a configuration in a fold, with the rows of the extraction. Its Pass 2 has the rows that its own receipt names."""
        from selective_cascade import a0 as R, glass_a0 as A
        from selective_cascade.corrections import stage2_dev as D
        need(self.extraction is not None, "the rows of the arbiter are in PR 48's extraction. Open it first: open(find())", NotFound)
        need(name != "G-1", "G-1 has another filter, so other rows. The extraction has those of GLASS-A0, G-2 and R-1. The gates that G-1 recorded are in "
             "gates('G-1')")
        if (name, fold) in self._studies:
            return self._studies[name, fold]
        run, f = self.run(name), self.extraction.folds[fold]
        lock, record, X, y = run.lock(fold), run.fits[fold]["record"], f["X"], np.asarray(f["y"], np.int8)
        evidence, found = record["evidence"], Checks(f"{name}, fold {fold}", fold)
        enclosing(name, str(fold), lock)
        config, search = D.config_for(PROFILE[name])
        found.same("The rows that its fit had", record["prepare"]["arbiter_frame"], self.run("GLASS-A0").fits[fold]["record"]["prepare"]["arbiter_frame"])
        ids = np.asarray(evidence["remainder"]["index"], np.int64)
        left = np.isin(X.index, ids)
        found.same("The rows of Pass 2", (int(evidence["remainder"]["rows"]), int(evidence["remainder"]["positives"])), (int(left.sum()), int(y[left].sum())))
        found.holds("Their ids, in their order", np.array_equal(X.index[left], ids), f"{len(ids):,} rows")
        rules = []
        for step in B.PASSES:
            for r in lock["rules"][step]:
                rule = B.Rule(len(rules) + 1, step, tuple(sorted((str(c), int(v)) for c, v in r["conditions"])), float(r["precision"]))
                m = B.matches([rule], X)[:, 0]
                found.same(f"Rule {rule.number}: its rows and subscribers", (int(r["support_rows"]), int(r["support_positives"])),
                           (int(m.sum()), int(y[m].sum())))
                rules.append(rule)
        matched = B.matches(rules, X)
        for step, at in (("pass1", np.ones(len(X), bool)), ("pass2", left)):
            mine, count = [i for i, r in enumerate(rules) if r.step == step], evidence["counts"][step]
            m = matched[:, mine].any(axis=1) & at
            found.same(f"What {B.NAMES[step]} takes", (int(count["routed_rows"]), int(count["routed_positives"])), (int(m.sum()), int(y[m].sum())))
        path = np.array([R.PATH_CODE[d] for d in A.replay(lock["rules"], X)], np.int8)
        found.same("The route of every row", record["arbiter"]["decisions_sha256"], R.array_digest(path))
        status = dict(status="", by_key={k: v for k, v in ((lock.get("selections") or {}).get("selections") or {}).items()})
        study = Study(ARBITER, name, fold, config, SEARCH[name], X, y, left, tuple(rules), evidence, status, found.frame(), "PR 48's extraction and records",
                      "synthetic" if self.synthetic else "a record of PR 48. It qualified nothing", seconds=record.get("seconds"))
        self._studies[name, fold] = study
        return study
