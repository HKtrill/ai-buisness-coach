"""The scientific outputs of a notebook: which there have to be, which there are, and whether two runs agree on every value.

    keep = outputs.Keeper("opaque_cascade")
    keep("stage1.summary", show.stage(run.evidence(), 1))        # gives back what it got, so the cell shows it
    keep.inventory()                                             # what is there, what is missing, and one digest for all of it

**The inventory is a list of its own.** ``notebooks/<name>.outputs.json`` names every output with its section, its tables and columns, its arrays with their
rows, and how it shows itself: with a figure, a text or both. It also says for every cell what is to be seen below it, in order. A name that is not in it is
refused, and an output that is in it and was not made is missing. So nothing passes because it was left out twice.

**What is compared.** Everything that an output holds: every value of every table, those behind a figure included, and every array with its order and
storage type. Nothing is rounded, sorted or left out. What may differ between two runs is a closed list (``DECLARED``): times of day, attempt ids, durations,
paths of this computer and memory readings. They are kept apart, and a value of any other kind cannot be declared as one. A sentence that names an attempt is
no attempt id: only the id in it may differ.

**What a page shows** (``faces``). Beside its values, an output is kept as the notebook shows it, and once more with a word in the place of everything that may
differ, such as ``<duration>``. ``kernels`` compares the pages of two runs with these words in them. So a changed count beside a changed time is found.

**Where it goes.** In a normal session nowhere: a keeper holds digests and shapes. With a folder in ``$CASCADE_WORKBENCH_OUTPUTS`` it also writes every output
there, which is what ``kernels`` compares. These files hold rows, features and calls of single customers, so they stay on this computer. ``agreement`` says
how two folders compare without repeating one of these values."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from . import failures, gate
from .presentation import exhibit as X
from .presentation.exhibit import Exhibit, Scope, Table
from .views import Report, counted, listed

ENV = "CASCADE_WORKBENCH_OUTPUTS"
HERE = Path(__file__).resolve().parent / "notebooks"
FORMAT, INDEX, KERNEL = "cascade_workbench.outputs/1", "outputs.json", "kernel.json"
#: What may differ between two clean runs, by the name it has in an output. The planning record closes this list (section 9).
DECLARED = MappingProxyType(
    dict(seconds="duration", measured_seconds="duration", replay_seconds="duration", began="time of day", ended="time of day", issued="time of day",
         attempt="attempt id", folder="path", destination="path", store="path", peak_memory_mb="memory reading"))
#: Of these, what a report of the engine can hold. Its seconds are those that PR 47 recorded, so they have to be the same.
IN_REPORTS = ("destination", "folder", "store", "attempt", "began", "ended")
#: The id of an attempt, as ``history.Folder.new_attempt`` makes it. Wherever a sentence has one, only the id may differ.
ATTEMPT = re.compile(r"\b\d{8}-\d{6}-[0-9a-f]{6}\b")
#: What a kept thing can show of itself: a picture, and a text or table.
FIGURE, TEXT = "figure", "text"


class OutputError(RuntimeError):
    """An output does not fit the inventory, or two records cannot be compared."""


def need(ok: Any, message: str) -> None:
    if not ok:
        raise OutputError(message)


class Output(NamedTuple):
    """One output: what has to be repeated, what may differ, the arrays beside it, and the parts in which it shows itself."""
    kind: str
    scientific: Any
    metadata: Mapping[str, Any]
    arrays: Mapping[str, np.ndarray]
    display: Tuple[str, ...] = ()

    @property
    def digest(self) -> str:
        body = dict(kind=self.kind, scientific=self.scientific, arrays={n: _array(a) for n, a in self.arrays.items()})
        return hashlib.sha256(json.dumps(body, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()

    def shape(self) -> Dict[str, Any]:
        """How large it is, without a value."""
        return dict(kind=self.kind, digest=self.digest, tables={n: dict(rows=t["rows"], columns=list(t["columns"]))
                                                                for n, t in tables_of(self).items()},
                    arrays={n: list(a.shape)
                            for n, a in self.arrays.items()}, metadata=self.moving(), display=list(self.display))

    def moving(self) -> List[str]:
        """The names of the declared metadata: columns of the tables of an exhibit, and entries of a report."""
        tables = self.metadata.get("tables", {}) if self.kind == "exhibit" else {}
        return sorted({c for t in tables.values() for c in t["columns"]} | (set(self.metadata) - {"tables"}))


def _array(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f"{a.dtype.str}{a.shape}".encode() + a.tobytes()).hexdigest()


def tables_of(o: Output) -> Dict[str, Any]:
    return o.scientific["tables"] if o.kind == "exhibit" else dict(table=o.scientific) if o.kind == "table" else {}


# =========================================================================== what an output holds
def content(thing: Any) -> Output:
    """The values of an exhibit, a table, a report or a plain value, with what may differ taken out by its declared name."""
    shown = tuple(f["part"] for f in faces(thing, words=False))
    if isinstance(thing, Exhibit):
        moving = thing.metadata()
        tables, about = moving.pop("tables", {}), moving             # the rest is a reason in words, and words have to be the same
        _declared([c for t in tables.values() for c in t["columns"]])
        ids = _attempts(about)
        return Output("exhibit", dict(thing.scientific(), about=_nameless(about)), dict(**({"tables": tables} if tables else {}), **(
            {"attempt": ids} if ids else {})), dict(getattr(thing, "arrays", {})), shown)
    if isinstance(thing, pd.DataFrame):
        frame = thing.reset_index() if thing.index.name or not isinstance(thing.index, pd.RangeIndex) else thing
        return Output("table", X._columns(frame), {}, {}, shown)
    if isinstance(thing, Report):
        moving = {k: v for k, v in thing.data.items() if k in IN_REPORTS}
        because = {k: _nameless(X.plain(v)) for k, v in thing.data.items() if k == "because"}
        ids = _attempts({k: thing.data[k] for k in because})
        return Output("report", {**X.plain({k: v for k, v in thing.data.items() if k not in moving}), **because}, {**X.plain(moving), **(
            {"attempt": ids} if ids and "attempt" not in moving else {})}, {}, shown)
    if isinstance(thing, Mapping):
        return Output("value", X.plain(dict(thing)), {}, {}, shown)
    raise OutputError(f"a {type(thing).__name__} is no output that can be kept. Keep an exhibit, a table, a report or a dictionary of plain values")


def _nameless(value: Any) -> Any:
    """The same with a word in the place of every attempt id."""
    if isinstance(value, Mapping):
        return {k: _nameless(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_nameless(v) for v in value]
    return ATTEMPT.sub(f"<{DECLARED['attempt']}>", value) if isinstance(value, str) else value


def _attempts(value: Any) -> List[str]:
    return sorted(set(ATTEMPT.findall(json.dumps(X.plain(value)))))


def _declared(names: Sequence[str]) -> None:
    odd = sorted(set(names) - set(DECLARED))
    need(not odd, f"{listed(odd)} cannot differ between two runs: only {listed(sorted(set(DECLARED.values())))} may, and none of these names is one")


# =========================================================================== how an output shows itself
def faces(thing: Any, words: bool = True) -> List[Dict[str, Any]]:
    """What a cell shows of a kept thing, part by part and in order. A ``figure`` is known by the line that stands for it where there are no pictures
    (``says``). A ``text`` has the plain form (``says``) and, for an exhibit, the one with a table (``html``). If something in it may differ, ``bare`` and
    ``bare_html`` are the same with a word in its place. ``words=False`` gives the parts alone."""
    if not isinstance(thing, (Exhibit, Report, pd.DataFrame)):
        return []
    if not isinstance(thing, Exhibit):
        return [dict(part=TEXT, **(_said(thing) if words else {}))]
    out = [dict(part=FIGURE, **(dict(says=f"{thing.title}. {' '.join(thing.scope.lines())}") if words else {}))] if thing._draw else []
    if thing.shown or not thing._draw:                               # as Exhibit._ipython_display_ does
        out.append(dict(part=TEXT, **(_said(thing) if words else {})))
    return out


def _said(thing: Any) -> Dict[str, Any]:
    lines = lambda text: "\n".join(text.splitlines())                # as a notebook writes down what an object says of itself
    if isinstance(thing, pd.DataFrame):
        return dict(says=lines(repr(thing)))
    if isinstance(thing, Report):
        values = {k: str(v) for k, v in thing.data.items() if k in IN_REPORTS and isinstance(v, (str, os.PathLike))}
        return dict(says=lines(thing.text), **(dict(bare=_without(thing.text, values)) if values or ATTEMPT.search(thing.text) else {}))
    html, empty = thing.html(figure=bool(thing._draw)), _emptied(thing)
    out, bare = dict(says=thing.text, html=html), dict(bare=_nameless(empty.text), bare_html=_nameless(empty.html(figure=bool(thing._draw))))
    return {**out, **bare} if (bare["bare"], bare["bare_html"]) != (thing.text, html) else out


def _emptied(thing: Exhibit) -> Exhibit:
    """The exhibit with a word in every cell of a column that may differ. All other cells, the headings, the title and the notes are as they were."""
    tables = {}
    for name, t in thing.tables.items():
        frame = t.frame().astype({c: object for c in t.variable})
        for c in t.variable:
            frame[c] = f"<{DECLARED[c]}>"
        tables[name] = Table(frame, [X.Column(c.key, c.head, "text") if c.key in t.variable else c for c in t.columns], t.title, t.variable)
    return Exhibit(thing.name, thing.title, thing.scope, tables, shown=thing.shown, notes=thing.notes)


def _without(text: str, values: Mapping[str, str]) -> str:
    """The words of a report with a word in the place of each value that may differ. A report breaks its lines by their length, and a long path wherever a line
    ends. So the value is found with any white space in it, and what is left is taken word by word, without its line breaks."""
    for name, value in sorted(values.items(), key=lambda v: -len(v[1])):
        letters = [re.escape(c) for c in value if not c.isspace()]
        if len(letters) >= 4:                                        # something shorter could stand for anything
            text = re.sub(r"\s*".join(letters), lambda found, name=name: f"<{DECLARED[name]}>", text)
    return " ".join(_nameless(text).split())


# =========================================================================== the inventory
def inventory(notebook: str) -> Dict[str, Any]:
    """Every output that a notebook has to make (``notebooks/<name>.outputs.json``)."""
    path = HERE / f"{notebook}.outputs.json"
    need(path.is_file(), f"{path.name} is not beside the notebook, so nobody can say what its outputs are")
    body = json.loads(path.read_text(encoding="utf-8"))
    names = [o["name"] for o in body["outputs"]]
    need(len(set(names)) == len(names), f"{path.name} names an output twice")
    need(isinstance(body.get("cells"), dict), f"{path.name} does not say what is to be seen below each cell")
    return body


def problems(asked: Mapping[str, Any], found: Mapping[str, Any], folds: Mapping[int, int]) -> List[str]:
    """What an output lacks, from its entry in the inventory and its shape. ``folds``: the registered rows of each fold that the run covers."""
    out = [f"its kind is {found['kind']} and not {asked['kind']}"] * (found["kind"] != asked["kind"])
    want, have = list(asked.get("display", ())), found["display"]
    out += [f"it shows {listed(have) or 'nothing'}, and the inventory has {listed(want) or 'nothing'}"] * (want != have)
    if "tables" in asked:
        lost, more = set(asked["tables"]) - set(found["tables"]), set(found["tables"]) - set(asked["tables"])
        out += [f"without the table {n}" for n in sorted(lost)] + [f"with a table {n} that nobody has registered" for n in sorted(more)]
        for n in sorted(set(asked["tables"]) & set(found["tables"])):
            t, columns = found["tables"][n], asked["tables"][n]
            if t["columns"] != columns:
                out.append(f"the table {n} has the columns {listed(t['columns'])}")
            if not t["rows"] and n not in asked.get("may_be_empty", ()):
                out.append(f"the table {n} is empty")
    names = {f"fold{k}.{a}": k for k in folds for a in asked.get("arrays", ())}
    out += [f"without the array {n}" for n in sorted(set(names) - set(found["arrays"]))]
    out += [f"with an array {n} that nobody has registered" for n in sorted(set(found["arrays"]) - set(names))]
    whole = asked.get("not_by_row", ())
    out += [f"{n} has {found['arrays'][n][0]:,} rows, and fold {k} has {folds[k]:,}" for n, k in names.items() if n in found["arrays"] and n.partition(".")[
        2] not in whole and found["arrays"][n][0] != folds[k]]
    return out


def registered_folds(folds: Sequence[int]) -> Dict[int, int]:
    """How many rows each fold has, as the published manifest states it for the common development rows."""
    from . import manifest as M
    rows = M.current()["populations"]["common_development"]["folds"]
    return {int(k): int(rows[int(k)]) for k in folds}


# =========================================================================== keeping
class Keeper:
    """Keeps the outputs of one run of a notebook (module docstring)."""

    def __init__(self, notebook: str, folds: Sequence[int] = range(5), folder: Optional[os.PathLike] = None, run: Any = None):
        self.notebook, self.folds, self.run = notebook, tuple(int(k) for k in folds), run
        self.asked = {o["name"]: o for o in inventory(notebook)["outputs"]}
        self.found: Dict[str, Dict[str, Any]] = {}
        self._made: Dict[str, Mapping[str, Any]] = {}                # what the steps of the run were when an output was kept
        self._began = datetime.now().isoformat(timespec="microseconds")
        given = folder or os.environ.get(ENV)
        self.folder = Path(given) if given else None
        if self.folder:
            need(not (self.folder / INDEX).exists(), f"{self.folder} holds the outputs of another run already. Every run needs a folder of its own")
            self.folder.mkdir(parents=True, exist_ok=True)
            self._kernel()
            failures.watch(self.folder)                              # a cell that fails leaves the facts of its error there, and not its message

    def __call__(self, name: str, thing: Any) -> Any:
        need(
            name in self.asked,
            f"{name!r} is not in the inventory of {self.notebook} (notebooks/{self.notebook}.outputs.json). Add it there first, with what it "
            "has to hold")
        kept = content(thing)
        self.found[name], self._made[name] = kept.shape(), self.run.state() if self.run is not None else {}
        if self.folder:
            self._write(name, kept, faces(thing))
        return thing

    def _write(self, name: str, kept: Output, shown: Sequence[Mapping[str, Any]]) -> None:
        body = dict(format=FORMAT, name=name, kind=kept.kind, scientific=kept.scientific, metadata=dict(kept.metadata), display=list(shown))
        (self.folder / f"{name}.json").write_text(json.dumps(body, allow_nan=False), encoding="utf-8")
        if kept.arrays:
            np.savez_compressed(self.folder / f"{name}.npz", **{n: np.asarray(a) for n, a in kept.arrays.items()})
        index = dict(format=FORMAT, notebook=self.notebook, folds=list(self.folds), outputs=self.found, sha256=self.sha256)
        part = self.folder / (INDEX + ".partial")
        part.write_text(json.dumps(index, indent=1), encoding="utf-8")
        gate._place(part, self.folder / INDEX)

    def _kernel(self) -> None:
        """What this process is and how much memory it took: a record beside the outputs, and never one of them."""
        from corrected_cascade.execution import peak_memory_bytes
        from . import environment as V
        now, peak = V.current(), peak_memory_bytes()
        body = dict(process=os.getpid(), began=self._began, executable=sys.executable, python=now["python"], settings=now["settings"], peak_memory_mb=None if
                    peak is None else round(peak / 2 ** 20))
        (self.folder / KERNEL).write_text(json.dumps(body, indent=1), encoding="utf-8")

    @property
    def sha256(self) -> str:
        """One digest for all outputs that were kept."""
        return _overall(self.found)

    def missing(self) -> Dict[str, List[str]]:
        """What the inventory asks for and this run has not made, by output. An output counts no longer if a step that was valid when it was kept has failed
        since, or has other values now. Then its cell has to be run again."""
        out, now = _missing(self.asked, self.found, self.folds), self.run.state() if self.run is not None else {}
        for name, was in self._made.items():
            gone = [step for step, v in was.items() if now.get(step) != v]
            if gone:
                out[name] = [*out.get(name, []), f"it was made before {listed(gone)} failed or changed"]
        return out

    def inventory(self) -> Exhibit:
        """The state of the outputs by section."""
        if self.folder:
            self._kernel()
        lost, rows = self.missing(), []
        for n in sorted({o["section"] for o in self.asked.values()}):
            mine = [k for k, o in self.asked.items() if o["section"] == n]
            there = [k for k in mine if k in self.found]
            rows.append(
                dict(section=f"{n:02d}", outputs=len(mine), kept=len(there), tables=sum(len(self.found[k]["tables"]) for k in there), values=sum(
                    _size(self.found[k]) for k in there),
                     state="complete" if not set(mine) & set(lost) else "not complete: " + listed([k for k in mine if k in lost][:4])))
        head = (("section", "Section"), ("outputs", "Outputs", "count"), ("kept", "Made", "count"), ("tables", "Tables", "count"),
                ("values", "Values", "count"), ("state", "State"))
        whole = pd.DataFrame([dict(what="Outputs", value=f"{len(self.found)} of {len(self.asked)}"), dict(what="Scientific digest", value=self.sha256)])
        said = "Two clean runs have to give the same digest. Times, attempt ids, durations, paths and memory readings are not part of it."
        return Exhibit("inventory", "Outputs of this notebook", Scope(self.notebook, "every value that a cell shows or draws", "counted now", ""), dict(
            sections=Table(pd.DataFrame(rows), head), digest=Table(whole, (("what", ""), ("value", "")))), shown=["sections", "digest"], notes=[said])


def _size(shape: Mapping[str, Any]) -> int:
    return sum(t["rows"] * len(t["columns"]) for t in shape["tables"].values()) + sum(int(np.prod(a)) for a in shape["arrays"].values())


def _overall(found: Mapping[str, Mapping[str, Any]]) -> str:
    return hashlib.sha256(json.dumps({n: v["digest"] for n, v in found.items()}, sort_keys=True).encode("utf-8")).hexdigest()


def _missing(asked: Mapping[str, Any], found: Mapping[str, Any], folds: Sequence[int]) -> Dict[str, List[str]]:
    rows, out = registered_folds(folds), {}
    for n, o in asked.items():
        said = problems(o, found[n], rows) if n in found else ["it was not made"]
        if said:
            out[n] = said
    return {**out, **{n: ["it is not in the inventory"] for n in found if n not in asked}}


# =========================================================================== two runs
class Kept(NamedTuple):
    """The outputs of a run as they lie in its folder."""
    folder: Path
    index: Mapping[str, Any]

    def _body(self, name: str) -> Dict[str, Any]:
        return json.loads((self.folder / f"{name}.json").read_text(encoding="utf-8"))

    def faces(self, name: str) -> List[Dict[str, Any]]:
        """How an output showed itself (``faces``)."""
        return self._body(name)["display"] if name in self.index["outputs"] else []

    def output(self, name: str) -> Output:
        body = self._body(name)
        arrays: Dict[str, np.ndarray] = {}
        if (self.folder / f"{name}.npz").is_file():
            with np.load(self.folder / f"{name}.npz", allow_pickle=False) as z:
                arrays = {n: z[n] for n in z.files}
        return Output(body["kind"], body["scientific"], body["metadata"], arrays, tuple(f["part"] for f in body["display"]))


def opened(folder: os.PathLike) -> Kept:
    path = Path(folder)
    need((path / INDEX).is_file(), f"{path} holds no outputs of a notebook")
    return Kept(path, json.loads((path / INDEX).read_text(encoding="utf-8")))


def check(kept: Kept) -> Dict[str, List[str]]:
    """What is wrong with the outputs of one run: something is missing against the inventory, or a file does not hold what its digest says."""
    asked = {o["name"]: o for o in inventory(kept.index["notebook"])["outputs"]}
    out = _missing(asked, kept.index["outputs"], kept.index["folds"])
    for n, stated in kept.index["outputs"].items():
        try:
            found = kept.output(n).shape()
        except (OSError, ValueError, KeyError, BadZipFile) as exc:
            out.setdefault(n, []).append(f"its file cannot be read ({type(exc).__name__})")
            continue
        if found != stated:
            out.setdefault(n, []).append("its file is not what the run has stated")
    return out


def agreement(one: Kept, other: Kept) -> Dict[str, Any]:
    """How two runs compare, output by output: how many values there are, how many differ, and how large the largest difference is, as the next power of ten.
    Nothing is allowed to differ. A complete run is compared with a complete one only. The answer holds counts and digests, and no value of an output."""
    lost = {name: check(k) for name, k in (("first", one), ("second", other))}
    out: Dict[str, Any] = dict(complete={n: not v for n, v in lost.items()}, incomplete={n: v for n, v in lost.items() if v}, outputs={}, sha256={
        "first": one.index["sha256"], "second": other.index["sha256"]})
    asked = {o["name"]: o for o in inventory(one.index["notebook"])["outputs"]}
    for name in [*asked, *(n for n in (*one.index["outputs"], *other.index["outputs"]) if n not in asked)]:
        if name in one.index["outputs"] and name in other.index["outputs"]:
            a, b = one.output(name), other.output(name)
            entry = dict(section=asked.get(name, {}).get("section"), stage=asked.get(name, {}).get("stage", ""), **_compared(a, b),
                         digests=[a.digest, b.digest])
            out["outputs"].setdefault(name, entry)
    out["values"] = sum(v["values"] for v in out["outputs"].values())
    out["differing"] = sum(v["differing"] for v in out["outputs"].values())
    out["agree"] = all(out["complete"].values()) and not out["differing"] and len(set(out["sha256"].values())) == 1 and all(
        len(set(v["digests"])) == 1 for v in out["outputs"].values())
    return out


def _compared(a: Output, b: Output) -> Dict[str, Any]:
    """Two versions of one output, value by value, by the rule of ``presentation.differences``: a type counts, and so does the sign of a zero."""
    record = lambda o: dict(format=X.FORMAT, scientific=dict(kind=o.kind, content=o.scientific), sha256=X._digest(dict(kind=o.kind, content=o.scientific)))
    found, places, largest = X.differences(record(a), record(b)), [], 0.
    values = sum(1 for _ in X._leaves(a.scientific))
    for d in found:
        places.append(_place(d["at"]))
        if all(isinstance(d[k], (int, float)) and not isinstance(d[k], bool) for k in ("one", "other")):
            largest = max(largest, abs(float(d["one"]) - float(d["other"])))
    differing = len(found)
    for n in sorted(set(a.arrays) | set(b.arrays)):
        x, y = a.arrays.get(n), b.arrays.get(n)
        values += 0 if x is None else int(x.size)
        if x is None or y is None or x.shape != y.shape or x.dtype != y.dtype:
            differing, places = differing + 1, [*places, f"array {n}: another shape or type"]
            continue
        bad = ~_bits(x, y)
        if bad.any():
            differing, places = differing + int(bad.sum()), [*places, f"array {n}: {int(bad.sum()):,} of {x.size:,} values"]
            if x.dtype.kind in "fiub":
                gap = np.abs(x.astype(float) - y.astype(float))
                largest = max(largest, float(np.nanmax(np.where(np.isfinite(gap), gap, 0.))))
    return dict(values=values, differing=differing, largest=failures.magnitude(largest), where=list(dict.fromkeys(places))[:8])


def _bits(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Where two arrays of one shape and type hold the same value. NaN equals NaN, and minus zero is not zero."""
    if x.dtype.kind == "f":
        return ((x == y) & (np.signbit(x) == np.signbit(y))) | (np.isnan(x) & np.isnan(y))
    return np.asarray(x == y)


def _place(at: str) -> str:
    """Where a difference lies, by the names of tables, columns and entries, and without the number of the row. What is no such name is not repeated."""
    return "/".join(p if re.fullmatch(r"[A-Za-z_][\w.]{0,40}", p) else "..." for p in at.split("/")[1:] if not p.isdigit())


def shapes(kept: Kept) -> List[Dict[str, Any]]:
    """The inventory of a run for a reader outside: names, sizes and digests, and no value."""
    asked = {o["name"]: o for o in inventory(kept.index["notebook"])["outputs"]}
    return [
        dict(output=n, section=asked.get(n, {}).get("section"), stage=asked.get(n, {}).get("stage", ""), kind=v["kind"], tables=len(v["tables"]),
             arrays=len(v["arrays"]), values=_size(v), digest=v["digest"]) for n, v in kept.index["outputs"].items()
    ]


def by_stage(kept: Kept) -> Dict[str, str]:
    """One digest for the outputs of each stage or section."""
    groups: Dict[str, Dict[str, Any]] = {}
    for o in inventory(kept.index["notebook"])["outputs"]:
        if o["name"] in kept.index["outputs"]:
            groups.setdefault(o.get("stage") or f"Section {o['section']:02d}", {})[o["name"]] = kept.index["outputs"][o["name"]]
    return {g: _overall(v) for g, v in groups.items()}


def summary(result: Mapping[str, Any]) -> str:
    """The outcome of ``agreement`` in a line."""
    if not all(result["complete"].values()):
        return f"not compared as complete: the {listed([n for n, ok in result['complete'].items() if not ok])} run lacks outputs"
    return f"{counted(len(result['outputs']), 'output')}, {counted(result['values'], 'value')}, {result['differing']:,} differ"
