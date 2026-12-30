"""Two clean runs of a notebook, and whether they agree on every value.

    python -m cascade_workbench.kernels opaque_cascade --folder D:/runs/opaque_1         # both runs, then the comparison
    python -m cascade_workbench.kernels opaque_cascade --folder D:/runs/opaque_1 --only first

**A clean run** starts the notebook in a new Python process and goes through its cells once, in order. It has a folder of its own for its outputs and for
experiments, and no start-up file of the user. The two kernels are not set up alike on purpose. The first has the registered settings of a worker. The second
is like one that an editor starts: no cap on threads, and another order of hashing. A result that hangs on either would differ.

**What is compared.** Every output of the inventory, value by value (``outputs.agreement``), and the text that every cell shows, character by character. No
difference is tolerated, however small. What may differ is a closed list: times of day, attempt ids, durations, paths and memory readings. Where an output
shows one of them, the page is compared with a word in its place (``outputs.faces``), and everything around it has to be the same. No cell, report, table
or sentence is left out because it has a time in it.

**Pictures.** A picture counts by the data behind it, which are among the outputs. Whether its bytes are the same as well is reported, and decides nothing.
That it is there does decide. The inventory says for every cell which figures and texts it shows and in which order, and every figure has to stand under the
line of the output that it belongs to. A run in which one is missing, too many or in another place is no finished run (``unlike``), also if both lack it.

How a run compares with the accepted cascade is another matter: the notebook checks that itself, under the registered rules.

The outcome is in ``comparison.json`` beside the two runs. It names every output that differs, and the tables, columns and arrays in it.

**What is kept.** A run that has finished stays valid as long as the notebook, the code, the packages, the manifest and the gate result are what they were. So
an interrupted check goes on where it stopped. A run that broke off is moved aside and starts again from its first cell.

**What stays on this computer.** The executed notebooks and all outputs hold rows of single customers, and the message of an error can hold a value of one,
whatever kind of error it is. The folder has to lie outside the repository. ``outside`` writes what may leave the computer: digests, counts, the outcome of
comparisons, the checked facts of a failure (``failures``), and the tables and pictures that the inventory names for it."""
from __future__ import annotations

import argparse
import ast
import base64
import hashlib
import json
import os
import re
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from . import failures, gate
from . import outputs as O
from .views import duration, listed

FORMAT, REPORT = "cascade_workbench.kernel_run/1", "cascade_workbench.kernel_comparison/1"
RECORD, KERNEL, REPORTED = "run.json", O.KERNEL, "comparison.json"
RUNS = ("first", "second")
KIND = MappingProxyType(dict(first="with the registered settings of a worker", second="as an editor starts it, without caps and with another hash seed"))
SEED = "4711"
PICTURE, PRINTED = "image/png", "print"
PATIENCE = 7200                                                      # seconds for one cell


class KernelError(RuntimeError):
    """A run cannot start, or its folder does not hold what it says."""


def need(ok: Any, message: str) -> None:
    if not ok:
        raise KernelError(message)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lf(path: Path) -> str:
    return _sha(path.read_bytes().replace(b"\r\n", b"\n"))


def _digest(body: Mapping[str, Any]) -> str:
    return _sha(json.dumps({k: v for k, v in body.items() if k != "content_sha256"}, sort_keys=True).encode("utf-8"))


# =========================================================================== the notebook
class Cell(NamedTuple):
    """A code cell: its place, its id, the number and title of its first line, and the outputs it keeps."""
    index: int
    id: str
    number: str
    title: str
    keeps: Tuple[str, ...]


def source(notebook: str) -> Path:
    path = O.HERE / f"{notebook}.ipynb"
    need(path.is_file(), f"{path.name} is not in cascade_workbench/notebooks")
    return path


def cells(nb: Mapping[str, Any]) -> List[Cell]:
    """The code cells of a notebook. Each starts with a comment like ``# 5.3  Stage 1 in every fold``."""
    out = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        text = "".join(c["source"])
        said = re.match(r"#\s*(\d+\.\d+)\s+(.+)", text)
        need(said, f"cell {i + 1} does not start with its number and title")
        out.append(Cell(i, c["id"], said[1], said[2].strip(), kept_in(text)))
    return out


def kept_in(text: str) -> Tuple[str, ...]:
    """The names that a cell passes to ``keep``, from its code."""
    calls = [n for n in ast.walk(ast.parse(text)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "keep"]
    need(all(n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str) for n in calls), "keep(...) gets the name of an output as a "
         "plain text, so that the outputs of a notebook can be listed without running it")
    return tuple(n.args[0].value for n in sorted(calls, key=lambda n: (n.lineno, n.col_offset)))


def binding(notebook: str, before: Sequence[str] = ()) -> Dict[str, Any]:
    """Everything that a finished run depends on. If one of these is another one, the run is no longer about the present state."""
    from corrected_cascade import graph as G
    from . import environment as V
    from . import manifest as M
    from . import steps as T
    here = M.BANK / "cascade_workbench"
    files = sorted(p for p in here.rglob("*.py") if "tests" not in p.relative_to(here).parts)
    state = {arm: gate.state(arm) for arm in M.ARMS}
    return dict(notebook=_lf(source(notebook)), inventory=_lf(O.HERE / f"{notebook}.outputs.json"), workbench=G.digest(
        {p.relative_to(here).as_posix(): _lf(p) for p in files}), code=T.code(), manifest=M.current()["content_sha256"], environment=G.digest(
            V.bound(V.current())), gate={a: dict(state=s["state"], result=s["result"], binding=s["binding"]) for a, s in state.items()}, before=list(before))


# =========================================================================== one run
@contextmanager
def _process(folder: Path, name: str, before: Sequence[str]) -> Iterator[None]:
    """The environment that the kernel inherits. This process has it only for the time of the run."""
    from corrected_cascade.execution import WORKER_ENV
    was, start = dict(os.environ), folder / "ipython" / "profile_default" / "startup"
    start.mkdir(parents=True)
    if before:
        (start / "00_before.py").write_text("\n".join(before) + "\n", encoding="utf-8")
    for k in (*WORKER_ENV, "PYTHONSTARTUP", "MPLBACKEND"):
        os.environ.pop(k, None)
    os.environ.update({O.ENV: str(folder / "outputs"), "CASCADE_WORKBENCH_EXPERIMENTS": str(folder / "experiments"), "PYTHONIOENCODING": "utf-8",
                       "IPYTHONDIR": str(folder / "ipython"), **(WORKER_ENV if name == "first" else {"PYTHONHASHSEED": SEED})})
    try:
        yield
    finally:
        for k in set(os.environ) - set(was):
            del os.environ[k]
        os.environ.update({k: v for k, v in was.items() if os.environ.get(k) != v})


def _place(folder: os.PathLike) -> Path:
    """The folder of a check, outside the repository and outside every store."""
    from . import history, reference
    try:
        stores = (reference.Stores.find().root, )
    except reference.AccessError:
        stores = ()
    path = history.allowed(folder, stores)
    path.mkdir(parents=True, exist_ok=True)
    return path


def run(notebook: str, folder: os.PathLike, name: str, *, before: Sequence[str] = (), say: Callable[[str], None] = print) -> Dict[str, Any]:
    """One clean run in ``<folder>/<name>``, or the finished one that is there already and still valid. ``before``: lines that the kernel runs before the
    first cell. Tests put a made-up store in place with them, and a run that has any is no run on accepted results."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError
    from upstream_regeneration.vehicle import _run_notebook
    from . import history as H
    need(name in RUNS, f"{name!r}: a check has a first and a second run")
    place, bound = _place(folder), binding(notebook, before)
    done = finished(place, name, bound)
    if done:
        say(f"the {name} run is finished and still valid, so it is kept")
        return done
    here = place / name
    if here.exists():
        aside = next(p for n in range(1, 1000) if not (p := place / f"{name}_aside_{n}").exists())
        try:
            gate._place(here, aside)
        except OSError as exc:                                       # Windows moves no folder in which a file is open
            raise KernelError(f"the {name} folder of an earlier run cannot be moved aside ({type(exc).__name__}). Its kernel may still be running: end it, or "
                              "wait until it has ended, and start again") from None
        say(f"an earlier {name} run did not finish, or something it stands on has changed. It is in {aside.name}")
    (here / "outputs").parent.mkdir()
    nb = nbformat.read(source(notebook), as_version=4)
    code = cells(nb)
    need(not any(c.get("outputs") or c.get("execution_count") for c in nb.cells if c.cell_type == "code"), f"{notebook} has saved outputs")
    known, at, seconds = {c.index: (n, c) for n, c in enumerate(code, start=1)}, {}, {}

    def started(cell, cell_index):
        at[cell_index] = time.perf_counter()

    def ended(cell, cell_index, execute_reply):
        if execute_reply["content"]["status"] != "ok":               # so the first cell without a time is the one that failed
            return
        n, c = known[cell_index]
        seconds[c.id] = round(time.perf_counter() - at[cell_index], 3)
        say(f"  [{n:2}/{len(code)}] {c.number} {c.title}: {duration(seconds[c.id])}")
    record = dict(format=FORMAT, notebook=notebook, run=name, kind=KIND[name], binding=bound, began=H.now(), state="started", problem=None)
    problem, whole = None, time.perf_counter()
    say(f"the {name} run of {notebook}, {KIND[name]}")
    try:
        with _process(here, name, before):
            client = NotebookClient(nb, kernel_name="python3", timeout=PATIENCE, startup_timeout=300, iopub_timeout=120, raise_on_iopub_timeout=True,
                                    resources={"metadata": {"path": str(O.HERE)}}, on_cell_execute=started, on_cell_executed=ended)
            _run_notebook(client)
        state = "finished"
    except CellExecutionError as exc:
        state, problem = "failed", dict(error=exc.ename, message=str(exc.evalue), trace=str(exc))
    except BaseException as exc:                                     # a kernel that died, a full disk, Ctrl+C: what there is is written before it goes on
        state, problem = "stopped", dict(error=type(exc).__name__, message=str(exc), trace=traceback.format_exc())
        if not isinstance(exc, Exception):
            _write(here, dict(record, state=state, problem=_outcome(problem, code, seconds, here), ended=H.now()), nb, notebook, problem)
            raise
    kernel, seen = _kernel(here), _seen(here, code)
    if state == "finished":
        problem = _wrong(nb, code, kernel, here, notebook)
        state = "failed" if problem else state
    record.update(state=state, ended=H.now(), seconds=round(time.perf_counter() - whole, 1), kernel=kernel, cells=[dict(
        id=c.id, number=c.number, title=c.title, keeps=list(c.keeps), seconds=seconds.get(c.id), **_looks(nb.cells[c.index], seen[c.id])) for c in code],
                  problem=_outcome(problem, code, seconds, here) if problem else None)
    record = _write(here, record, nb, notebook, problem)
    say(f"the {name} run {'is finished' if state == 'finished' else 'did not finish'} after {duration(record['seconds'])}")
    return record


def _wrong(nb, code: Sequence[Cell], kernel: Mapping[str, Any], here: Path, notebook: str) -> Optional[Dict[str, Any]]:
    """What keeps a run that went through from being a clean one, in words for this computer and as facts for a reader outside."""
    said, facts = "", {}
    if [nb.cells[c.index].execution_count for c in code] != list(range(1, len(code) + 1)):
        said = "the cells did not run once each and in order"
    elif not kernel or Path(kernel["executable"]).resolve() != Path(sys.executable).resolve():
        said = "the kernel is another Python than this one. python -m ipykernel install --sys-prefix registers this one"
    else:
        try:
            kept = O.opened(here / "outputs")
            lost, odd = O.check(kept), unlike(nb, code, kept)
            said = "\n".join([*(f"{n}: {listed(v)}" for n, v in lost.items()), *(f"cell {n}: {listed(v)}" for n, v in odd.items())])
            facts = dict(outputs=[dict(output=n, problems=len(v)) for n, v in lost.items()], cells=[dict(cell=n, problems=len(v)) for n, v in odd.items()])
        except O.OutputError as exc:
            said = str(exc)
    return dict(error="OutputError", message=said, trace=said, facts=facts) if said else None


def _outcome(problem: Optional[Mapping[str, Any]], code: Sequence[Cell], seconds: Mapping[str, float], here: Path) -> Optional[Dict[str, Any]]:
    """What went wrong and where, as facts that may leave this computer (``failures.safe``). The message is not among them, whatever kind of error it is.
    ``local`` names the file beside the run that has it."""
    if not problem:
        return None
    inside = "facts" not in problem                                  # else the cells went through, and what they made is not right
    at = next((c for c in code if c.id not in seconds), None) if inside else None
    noted = failures.noted(here / "outputs") if inside else dict(error=problem["error"], facts=problem["facts"])
    facts = noted.get("facts", {}) if noted.get("error") == problem["error"] else {}
    where = dict(cell=at.id, number=at.number, title=at.title) if at else dict(cell=None, number=None, title="after the last cell")
    checked = failures.safe(problem["error"], facts, [n for c in code for n in c.keeps], [c.number for c in code])
    return dict(where, **checked, local=f"{here.name}/{failures.LOCAL}")


def _write(here: Path, record: Mapping[str, Any], nb, notebook: str, problem: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    """The executed notebook and the record of the run. The record comes last, so that a run without one never counts."""
    import nbformat
    done = record["state"] == "finished"
    copy = here / f"{notebook}_{'executed' if done else 'stopped'}.ipynb"
    data = (nbformat.writes(nb) + "\n").encode("utf-8")
    copy.write_bytes(data)
    if problem:
        (here / failures.LOCAL).write_text(problem["trace"] + "\n", encoding="utf-8")
    index = here / "outputs" / O.INDEX
    body = dict(record, executed=dict(file=copy.name, sha256=_sha(data), bytes=len(data)), outputs=_sha(index.read_bytes()) if index.is_file() else None)
    body = json.loads(json.dumps(body))
    body["content_sha256"] = _digest(body)
    part = here / (RECORD + ".partial")
    part.write_text(json.dumps(body, indent=1), encoding="utf-8")
    gate._place(part, here / RECORD)
    return body


def _kernel(here: Path) -> Dict[str, Any]:
    path = here / "outputs" / KERNEL
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def read(folder: os.PathLike, name: str) -> Optional[Dict[str, Any]]:
    """The record of a run, if there is one and nobody has changed it or what it names."""
    here = Path(folder) / name
    try:
        body = json.loads((here / RECORD).read_text(encoding="utf-8"))
        ok = body["format"] == FORMAT and body["content_sha256"] == _digest(body) and _sha((here / body["executed"]["file"]).read_bytes()) == body[
            "executed"]["sha256"]
        ok = ok and (body["outputs"] is None or _sha((here / "outputs" / O.INDEX).read_bytes()) == body["outputs"])
    except (OSError, ValueError, KeyError):
        return None
    return body if ok else None


def finished(folder: os.PathLike, name: str, bound: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The record of a finished run that still stands on the present state and whose outputs are whole."""
    body = read(folder, name)
    if not body or body["state"] != "finished" or body["binding"] != json.loads(json.dumps(bound)):
        return None
    return None if O.check(O.opened(Path(folder) / name / "outputs")) else body


# =========================================================================== what a cell shows
def _shown(cell) -> List[Tuple[str, str]]:
    """Everything that a cell shows, in order. Printed text is put together first: whether a kernel sends a line in one piece or in two depends on how busy the
    computer is. Warnings are left out: their text can name a place on this computer."""
    out: List[Tuple[str, str]] = []
    for o in cell.get("outputs", ()):
        if o["output_type"] == "stream":
            if o["name"] == "stdout":
                before = out.pop()[1] if out and out[-1][0] == "text" else ""
                out.append(("text", before + "".join(o["text"])))
        elif o["output_type"] in ("display_data", "execute_result"):
            out += [(kind, data if isinstance(data, str) else "".join(data) if isinstance(data, list) else json.dumps(data, sort_keys=True)) for kind, data in
                    sorted(o["data"].items())]
        else:
            out.append((o["output_type"], o.get("ename", "")))
    return out


def parts(cell) -> List[str]:
    """What is to be seen below a cell, in order: printed text as one ``print``, and every display as a ``figure`` or a ``text``."""
    out: List[str] = []
    for o in cell.get("outputs", ()):
        if o["output_type"] == "stream":
            out += [PRINTED] * (o["name"] == "stdout" and out[-1:] != [PRINTED])
        else:
            out.append(O.FIGURE if PICTURE in o.get("data", {}) else O.TEXT if "data" in o else o["output_type"])
    return out


def _bare(text: str, seen: Sequence[Mapping[str, Any]]) -> str:
    """A text of a page with a word in the place of everything that may differ. Only the very words of a kept output are touched, as it showed them itself."""
    for face in seen:
        for form in ("html", "says"):
            bare = face.get("bare_html" if form == "html" else "bare")
            if bare is not None:
                text = text.replace(face[form], bare)
    return text


def _looks(cell, seen: Sequence[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """What a cell shows for the record of its run. ``shown`` is the digest of its text and of the places of its pictures, with a word in the place of what may
    differ, and ``exactly`` the same without that. ``drawn`` is the digest of its pictures. ``seen``: how the outputs that it keeps showed themselves."""
    shown, of = _shown(cell), lambda some: _sha(json.dumps(some).encode("utf-8"))
    drawn = [data for kind, data in shown if kind == PICTURE]
    text = [(kind, "" if kind == PICTURE else data) for kind, data in shown]
    warned = sum(o["output_type"] == "stream" and o["name"] == "stderr" for o in cell.get("outputs", ()))
    return dict(shown=of([(kind, _bare(data, seen)) for kind, data in text]), exactly=of(text), drawn=of(drawn), images=len(drawn), parts=parts(cell),
                warned=warned)


def _seen(here: Path, code: Sequence[Cell]) -> Dict[str, List[Dict[str, Any]]]:
    """How the outputs of every cell showed themselves, by the id of the cell, as far as a run has kept them."""
    try:
        kept = O.opened(here / "outputs")
        return {c.id: [f for n in c.keeps for f in kept.faces(n)] for c in code}
    except (O.OutputError, OSError, ValueError, KeyError):           # it ended before it kept anything, or a file is damaged. Then nothing is replaced
        return {c.id: [] for c in code}


def unlike(nb, code: Sequence[Cell], kept: O.Kept) -> Dict[str, List[str]]:
    """What is to be seen below a cell, against the inventory: by the number of the cell, what is missing, too many or in another place.

    Every cell has to show the parts that the inventory names for it, in their order. Every figure has to stand under the line of the output that it belongs
    to, and a figure that belongs to none is one too many. Every text of a kept output has to be there as the output shows itself, unless the inventory says
    that the cell shows it in another form (``changed``)."""
    body, out = O.inventory(kept.index["notebook"]), {}
    changed = {o["name"] for o in body["outputs"] if o.get("changed")}
    for c in code:
        cell, said, want = nb["cells"][c.index], [], body["cells"].get(c.number)
        found = parts(cell)
        if want is None:
            said.append("it is not in the inventory")
        elif found != want:
            said.append(f"it shows {listed(found) or 'nothing'}, and the inventory has {listed(want) or 'nothing'}")
        shows = [o["data"] for o in cell.get("outputs", ()) if "data" in o]
        lines = [_joined(d.get("text/plain", "")) for d in shows if PICTURE in d]
        faces = [(n, f) for n in c.keeps for f in kept.faces(n)]
        named = [(n, f["says"]) for n, f in faces if f["part"] == O.FIGURE]
        if [says for _, says in named] != lines:
            lost = [n for n, says in named if says not in lines]
            said.append(f"the figure of {listed(lost)} is not there" if lost else "a figure stands there that belongs to no output of this cell, or the "
                        "figures stand in another order")
        texts = [(_joined(d.get("text/plain", "")).strip(), _joined(d.get("text/html", ""))) for d in shows if PICTURE not in d]
        for n, f in faces:
            if f["part"] == O.TEXT and n not in changed and not any(f["says"].strip() == plain and f.get("html", html) == html for plain, html in texts):
                said.append(f"{n} is kept and not shown as it is")
        if said:
            out[c.number] = said
    more = [n for n in body["cells"] if n not in {c.number for c in code}]
    return {**out, **{n: ["it is in the inventory and not in the notebook"] for n in more}}


def _joined(text: Any) -> str:
    return text if isinstance(text, str) else "".join(text)


# =========================================================================== both runs
def compare(folder: os.PathLike) -> Dict[str, Any]:
    """How the two runs of a check compare. The answer holds names, counts and digests, and no value of a row."""
    folder, body = Path(folder), {}
    body = {name: read(folder, name) for name in RUNS}
    lost = [n for n, r in body.items() if not r or r["state"] != "finished"]
    need(not lost, f"the {listed(lost)} run is not finished, or was changed since. There is nothing to compare")
    one, other = (body[n] for n in RUNS)
    need(one["binding"] == other["binding"], "the two runs stand on different states of the notebook, the code or the accepted results")
    need((one["kernel"]["process"], one["kernel"]["began"]) != (other["kernel"]["process"], other["kernel"]["began"]), "both records are of one kernel")
    kept = [O.opened(folder / n / "outputs") for n in RUNS]
    found = O.agreement(*kept)
    moving = {n: sorted(set(v["metadata"])) for n, v in kept[0].index["outputs"].items() if v["metadata"]}
    pages = [json.loads((folder / n / body[n]["executed"]["file"]).read_text(encoding="utf-8")) for n in RUNS]
    odd = {n: unlike(nb, cells(nb), k) for n, nb, k in zip(RUNS, pages, kept)}
    shown = []
    for a, b in zip(one["cells"], other["cells"]):
        same, exactly = a["shown"] == b["shown"] and a["parts"] == b["parts"], a["exactly"] == b["exactly"]
        may = sorted({m for n in a["keeps"] for m in moving.get(n, ())}) if same and not exactly else []
        shown.append(dict(cell=a["id"], number=a["number"], title=a["title"], keeps=a["keeps"], parts=a["parts"], images=a["images"], digest=a["shown"],
                          pictures=a["drawn"], same=same, same_text=exactly, same_pictures=a["drawn"] == b["drawn"], differs_in=may, holds=same and not any(
                              a["number"] in v for v in odd.values())))
    bad = [c["number"] for c in shown if not c["holds"]]
    agree = found["agree"] and not bad and not any(odd.values()) and len(one["cells"]) == len(other["cells"])
    figures = dict(expected=sum(v.count(O.FIGURE) for v in O.inventory(one["notebook"])["cells"].values()), **{n: sum(c["images"] for c in body[n]["cells"])
                                                                                                               for n in RUNS})
    return dict(format=REPORT, notebook=one["notebook"], agree=agree, values=found, cells=shown, cells_that_differ=bad, cells_unlike_the_inventory={
        n: sorted(v) for n, v in odd.items()}, figures=figures, pictures=dict(all=sum(c["images"] for c in shown), other_bytes=[
            c["number"] for c in shown if not c["same_pictures"]]), synthetic=bool(one["binding"]["before"]), binding=_told(one["binding"]), executed={
                n: body[n]["executed"]["sha256"] for n in RUNS}, by_stage=O.by_stage(kept[0]), outputs=O.shapes(kept[0]))


def _told(bound: Mapping[str, Any]) -> Dict[str, Any]:
    """The binding of a run for a reader outside: only how many lines ran before the first cell, because they can name a place on this computer."""
    return dict(bound, before=len(bound["before"]))


def said(result: Mapping[str, Any]) -> str:
    """The outcome in a few lines."""
    pages, bad = result["cells"], result["cells_that_differ"]
    other = {m for c in pages for m in c["differs_in"]}
    kinds = sorted({O.DECLARED[m] for m in other if m in O.DECLARED})
    lines = [f"values: {O.summary(result['values'])}"]
    if bad:
        lines.append(f"cells that show something else: {listed(bad)}")
    else:
        moved = sum(bool(c["differs_in"]) for c in pages)
        beside = f". In {moved} of them a {' or a '.join(kinds)} is another one, and nothing else" * bool(moved)
        lines.append(f"cells: all {len(pages)} show the same{beside}")
    drawn, differ = result["figures"], result["pictures"]["other_bytes"]
    if drawn["expected"] or drawn["first"] or drawn["second"]:
        lines.append(f"figures: {drawn['expected']} expected, {drawn['first']} and {drawn['second']} shown, " + (
            f"with other bytes in {listed(differ)}. The data behind them decide" if differ else "all with the same bytes"))
    lines += [f"cells of the {n} run unlike the inventory: {listed(v)}" for n, v in result["cells_unlike_the_inventory"].items() if v]
    apart = [n for n, v in result["values"]["outputs"].items() if v["differing"]]
    lines += [f"outputs that differ: {listed(apart[:8])}. {REPORTED} says where"] * bool(apart)
    return "\n".join([*lines, "The two runs agree." if result["agree"] else "The two runs do NOT agree."])


# =========================================================================== what may leave this computer
def outside(folder: os.PathLike, to: os.PathLike, result: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Write what may leave this computer into ``to``, and give the names of the files. It holds the state of each run, digests, counts, comparisons, and the
    tables and pictures that the inventory names for it. Everything else is left out, whatever it is."""
    folder, to, written = Path(folder), Path(to), []
    to.mkdir(parents=True, exist_ok=True)

    def put(name: str, body: Any) -> None:
        (to / name).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        written.append(name)
    keep = ("format", "notebook", "run", "kind", "state", "problem", "executed", "outputs")
    for name in RUNS:
        r = read(folder, name)
        if r:
            k = r.get("kernel") or {}
            named = ("id", "number", "title", "keeps", "parts", "shown", "exactly", "drawn", "images", "warned")
            told = dict({n: r[n] for n in keep}, binding=_told(r["binding"]), settings=k.get("settings"), python=k.get("python"))
            put(f"{name}_run.json", dict(told, cells=[{n: c[n] for n in named} for c in r.get("cells", ())]))
            put(f"{name}_metadata.json", dict(began=r["began"], ended=r["ended"], seconds=r.get("seconds"), peak_memory_mb=k.get("peak_memory_mb"),
                                              cells={c["number"]: c["seconds"] for c in r.get("cells", ())}))
    if result:
        values = result["values"]                                    # what an incomplete run lacks is said in words on this computer, and here by name
        put(REPORTED, dict(result, values=dict(values, incomplete={n: sorted(v) for n, v in values["incomplete"].items()})))
        put("tables.json", chosen(folder / RUNS[0]))
        written += pictures(folder / RUNS[0], to)
    return written


def chosen(here: Path) -> Dict[str, Any]:
    """The tables that the inventory names for a reader outside (``outside``), with their values. All of them are sums, counts and comparisons."""
    kept = O.opened(here / "outputs")
    asked = [o for o in O.inventory(kept.index["notebook"])["outputs"] if o.get("outside")]
    return {o["name"]: {t: kept.output(o["name"]).scientific["tables"][t] for t in o["outside"]} for o in asked if o["name"] in kept.index["outputs"]}


def pictures(here: Path, to: Path) -> List[str]:
    """The figures that the inventory names for a reader outside (``picture``), taken from the executed notebook."""
    record = read(here.parent, here.name)
    nb = json.loads((here / record["executed"]["file"]).read_text(encoding="utf-8"))
    by, out = {n: c for c in cells(nb) for n in c.keeps}, []
    for o in O.inventory(record["notebook"])["outputs"]:
        if o.get("picture") and o["name"] in by:
            images = [data for kind, data in _shown(nb["cells"][by[o["name"]].index]) if kind == PICTURE]
            need(len(images) == 1, f"{o['name']}: the cell shows {len(images)} pictures, and one was expected")
            name = f"{o['name'].replace('.', '_')}.png"
            (to / name).write_bytes(base64.b64decode(images[0]))
            out.append(name)
    return out


# =========================================================================== from a terminal
def main(argv: Optional[Sequence[str]] = None) -> int:
    """0: the runs agree, or the one that was asked for is finished. 1: they do not agree, and nothing else ends with 1. 2: a run did not finish. 3: nothing
    could be started, or something went wrong outside the notebook."""
    from .history import ExperimentError
    ask = argparse.ArgumentParser(prog="python -m cascade_workbench.kernels", description="Two clean runs of a notebook, and whether they agree.")
    ask.add_argument("notebook", help="the name of a notebook in cascade_workbench/notebooks, such as opaque_cascade")
    ask.add_argument("--folder", required=True, help="a folder of your own, outside the repository. It will hold rows of single customers")
    ask.add_argument("--only", choices=(*RUNS, "compare"), help="one run, or the comparison alone")
    ask.add_argument("--outside", help="also write what may leave this computer into this folder")
    given = ask.parse_args(argv)
    try:
        for name in RUNS if not given.only else [given.only] if given.only in RUNS else ():
            r = run(given.notebook, given.folder, name)
            if r["state"] != "finished":
                print(f"\nIt stopped at {failures.words(r['problem'])}\nThe whole text is in {Path(given.folder) / name / failures.LOCAL}, and the notebook "
                      "as far as it came beside it.")
                if given.outside:
                    outside(given.folder, given.outside)
                return 2
        if given.only in RUNS:
            if given.outside:
                outside(given.folder, given.outside)
            return 0
        result = compare(given.folder)
        (Path(given.folder) / REPORTED).write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        if given.outside:
            outside(given.folder, given.outside, result)
    except KeyboardInterrupt:
        print("\nStopped. A run that had finished is kept")
        return 2
    except Exception as exc:
        known = isinstance(exc, (KernelError, O.OutputError, ExperimentError))
        if not known:
            traceback.print_exc()
        print(f"Nothing more was done. {'' if known else type(exc).__name__ + ': '}{exc}")
        return 3
    print("\n" + said(result))
    return 0 if result["agree"] else 1


if __name__ == "__main__":
    sys.exit(main())
