"""Does the searches of ``generation`` in processes of their own, and keeps what the solver has found.

    done = work.do([work.Task(...), ...])                            # candidates alone: no fit and no solver
    done = work.do(tasks, shelf=shelf, solve=True)                   # with the solver, one search after the other

**Why a process of its own.** A search adds small penalties in the order in which Python walks through a set, and that order hangs on the hash seed. The
accepted routers were made with seed 0 and one thread, and so is every search here, whatever the notebook around it was started with. The rows go to the
process through a pipe, so no file of customers is written. An interruption ends the process with everything it has started.

**What a result belongs to.** ``Task.contract`` is a digest of everything a search hangs on: its rows, labels and bins, the settings that it reads, the
sealed code, the packages and, where the solver ran, the solver. A changed setting that this search does not read leaves the contract as it is. Every other
change gives another one, so a result can never be taken for that of another question.

**What is kept.** Candidates are made again in seconds and are kept in memory alone. What the solver has found can have taken ten minutes. It is written to
the experiment folder as soon as it is there (``Shelf``), once and with a digest. After an interruption the finished searches are read from it, and only the
rest runs. A file that was changed is named and not used. A search that fails leaves nothing behind.

**What was called.** Inside ``counting()`` this process and every process of a search count the fits of models and the starts of the solver, by the meter with
which PR 47 charged its fits. A count is only complete if every process has given its own (``Count.record``)."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import pickle
import re
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import environment as V
from .. import manifest as M
from ..failures import attach
from ..replay_steps import digest
from . import generation as N

FORMAT = "cascade_workbench.stage2.search/1"
#: The settings of the router that each part of a search reads (``dependencies`` explains them). The evaluator drops rules below half of the smaller of the two
#: supports, so both passes read both of them.
SINGLE = MappingProxyType(dict(
    pass1=("min_support_pass1", "min_support_pass2", "min_precision_not_subscribe", "max_precision_not_subscribe", "max_subscriber_leakage_rate",
           "max_subscriber_leakage_absolute", "max_complexity", "max_leakage_rate_depth2", "max_leakage_fraction_depth2", "diversity_weight"),
    pass2=("min_support_pass1", "min_support_pass2", "min_precision_subscribe", "max_precision_subscribe", "min_recall_subscribe", "max_recall_subscribe",
           "max_complexity", "diversity_weight")))
SET = MappingProxyType(dict(
    pass1=("min_pass1_rules", "max_pass1_rules", "min_union_npv_pass1", "max_union_leakage_rate_pass1", "min_union_support_pass1", "min_novelty_ratio_pass1",
           "enable_novelty_constraints", "lambda_rf_uncertainty", "lambda_rf_misalignment"),
    pass2=("min_pass2_rules", "max_pass2_rules", "min_union_precision_pass2", "min_union_support_pass2", "pass2_union_objective", "min_novelty_ratio_pass2",
           "enable_novelty_constraints", "lambda_rf_uncertainty", "lambda_rf_misalignment")))
#: The sealed code that a search runs, beside this package's own ``generation``.
CODE = ("glass_pipeline/glass_router", "selective_cascade/glass_a0.py", "selective_cascade/corrections/glass_g1.py",
        "selective_cascade/corrections/glass_g2.py", "selective_cascade/corrections/glass_r1.py", "cascade_workbench/stage2/generation.py")


class WorkFailed(RuntimeError):
    """A search ended with an error. It has no result, and nothing earlier takes its place."""


class Damaged(ValueError):
    """A kept result is not what its digest says."""


class Task(NamedTuple):
    """One search of one pass. ``name`` is for the reader and is no part of what the search is."""
    name: str
    step: str
    X: pd.DataFrame
    y: np.ndarray
    config: Any
    search: str = "pr47"
    scales: Tuple[float, float] = (1., 1.)
    solve: bool = False

    def contract(self, code: Optional[Mapping[str, str]] = None) -> str:
        reads = SINGLE[self.step] + (SET[self.step] if self.solve else ("enable_novelty_constraints", "lambda_rf_uncertainty", "lambda_rf_misalignment"))
        said = dict(format=FORMAT,
                    step=self.step,
                    search=self.search,
                    scales=[float(v).hex() for v in self.scales],
                    solve=self.solve,
                    bins=list(self.X),
                    rows=digest(dict(ids=self.X.index.to_numpy(np.int64), y=np.asarray(self.y, np.int8), bins=self.X.to_numpy(np.int8))),
                    settings={k: repr(getattr(self.config, k))
                              for k in sorted(set(reads))},
                    code=dict(code or code_of()))
        if not self.solve:
            said["code"] = {k: v for k, v in said["code"].items() if k != "solver"}
        return hashlib.sha256(json.dumps(said, sort_keys=True).encode()).hexdigest()


def code_of() -> Dict[str, str]:
    """The code, the packages and the solver that a search uses now."""
    from corrected_cascade import graph as G
    from upstream_regeneration.records import file_sha256_lf
    files = [p for c in CODE for p in ([M.BANK / c] if c.endswith(".py") else sorted((M.BANK / c).rglob("*.py")))]
    now = V.current()
    return dict(files=hashlib.sha256("\n".join(f"{p.relative_to(M.BANK).as_posix()} {file_sha256_lf(p)}" for p in files).encode()).hexdigest(),
                packages=json.dumps({k: now["packages"].get(k)
                                     for k in ("numpy", "pandas", "scikit-learn", "pulp", "scipy")}, sort_keys=True),
                python=now["python"],
                solver=str(G.cbc_sha256()))


# =========================================================================== what the solver has found, on disk
class Shelf:
    """The finished searches of a folder of experiments, each under its contract. One file for each, written once."""

    def __init__(self, folder: os.PathLike):
        self.at = Path(folder) / "stage2"
        self.damaged: List[str] = []

    def _files(self, contract: str) -> List[Path]:
        return sorted(self.at.glob(f"{contract[:24]}.*.json")) if self.at.is_dir() else []

    def get(self, contract: str) -> Optional[Dict[str, Any]]:
        """The result of this very search, or None. A file that does not hold what it says is named in ``damaged`` and passed over."""
        for path in self._files(contract):
            try:
                body = json.loads(path.read_text(encoding="utf-8"))
                if body.get("format") != FORMAT or body.get("contract") != contract or body.get("sha256") != _sha(body):
                    raise Damaged(path.name)
                return body
            except (OSError, ValueError, AttributeError):
                if path.name not in self.damaged:
                    self.damaged.append(path.name)
        return None

    def put(self, contract: str, task: Task, chosen: Mapping[str, Any], seconds: float) -> Dict[str, Any]:
        body = dict(format=FORMAT, contract=contract, what=task.name, step=task.step, rows=len(task.X), subscribers=int(np.asarray(task.y).sum()), settings={
            k: getattr(task.config, k) for k in (*SINGLE[task.step], *SET[task.step])}, chosen=dict(chosen), seconds=round(float(seconds), 3))
        body["sha256"] = _sha(body)
        self.at.mkdir(parents=True, exist_ok=True)
        path, part = self.at / f"{contract[:24]}.{len(self._files(contract))}.json", self.at / f"{contract[:24]}.{os.getpid()}.partial"
        part.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        os.replace(part, path)
        return body


def _sha(body: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in body.items() if k != "sha256"}, sort_keys=True).encode()).hexdigest()


# =========================================================================== what was called
COUNT = "cascade_workbench.stage2.count/1"
#: The categories of PR 47's meter that mean a fit, as its gate reads them (``model_evidence.FITS``), without those of the solver.
SOLVER = ("solver_runs", "cbc_phases", "cbc_solves", "rule_selections")
_OPEN: List["Count"] = []


def _meter():
    """PR 47's meter, and beside it every start of a solver through ``pulp``, whoever asks for it."""
    from corrected_cascade import execution as EX
    return EX.Meter((*EX.METERED, ("solver_runs", "pulp", "LpProblem.solve", ())))


class Count:
    """What was called while it was open: in this process (``here``), and in every process of a search (``given``). ``expected`` has the number of searches of
    each process that was started, so that a missing count is noticed."""

    def __init__(self):
        self.began, self.ended, self.here, self.expected, self.given = _now(), None, None, [], []

    def record(self) -> Dict[str, Any]:
        """The counts with what they stand on. ``fits`` and ``solver_runs`` are None if one of the processes is missing or has not counted its searches."""
        from selective_cascade.model_evidence.__main__ import FITS
        calls: Dict[str, int] = dict(self.here or {})
        for g in self.given:
            for k, n in g["calls"].items():
                calls[k] = calls.get(k, 0) + n
        counted = [(g["searches"], g["calls"].get("candidate_generations", 0)) for g in self.given]
        complete = self.ended is not None and self.here is not None and sorted(self.expected) == sorted(n for n, _ in counted) and all(
            made >= n for n, made in counted)
        names = [*(c for c in FITS if c not in SOLVER), *SOLVER]
        return dict(format=COUNT, began=self.began, ended=self.ended, processes=len(self.expected), counted=len(self.given), searches=sum(self.expected),
                    generations=sum(made for _, made in counted), calls={c: calls.get(c, 0) for c in names}, complete=complete,
                    fits=sum(calls.get(c, 0) for c in names if c not in SOLVER) if complete else None,
                    solver_runs=max(calls.get(c, 0) for c in SOLVER) if complete else None)


@contextlib.contextmanager
def counting() -> Iterator[Count]:
    """Counts every fit and every start of the solver until it is left, also in the processes that ``do`` starts."""
    count = Count()
    with _meter() as meter:
        _OPEN.append(count)
        try:
            yield count
            count.ended = _now()
        finally:
            _OPEN.remove(count)
            count.here = dict(meter.calls)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# =========================================================================== doing it
class Done(NamedTuple):
    """The result of a task, and whether it was made now or read from the shelf."""
    result: N.Generated
    seconds: float
    reused: bool
    contract: str


def do(tasks: Sequence[Task], *, shelf: Optional[Shelf] = None, memory: Optional[Dict[str, Done]] = None, at_once: Optional[int] = None,
       say: Callable[[str], None] = lambda text: None) -> Dict[str, Done]:
    """The results of these tasks by their names. A search with the solver runs alone, because its time limit reads a clock. The others share the machine.

    ``memory`` keeps what was made in this process, by contract. ``shelf`` keeps what the solver has found, on disk."""
    code, out, todo, same = code_of(), {}, [], {}
    for t in tasks:
        contract = t.contract(code)
        known = (memory or {}).get(contract)
        if known is not None:
            out[t.name] = known._replace(reused=True)
        elif contract in same:                                       # the very same search under another name is made once
            same[contract].append(t.name)
        else:
            same[contract] = [t.name]
            todo.append((t, contract))
    plain, solving = [x for x in todo if not x[0].solve], [x for x in todo if x[0].solve]

    def keep(contract: str, done: Done) -> None:
        out.update({name: done for name in same[contract]})
        if memory is not None:
            memory[contract] = done

    for (t, contract), (result, seconds) in zip(plain, _parallel([t for t, _ in plain], at_once or max(1, min(4, (os.cpu_count() or 2) // 2)))):
        keep(contract, Done(result, seconds, False, contract))
    for t, contract in solving:
        kept = shelf.get(contract) if shelf is not None else None
        if kept is not None:                                         # the candidates are made again, and only the solver's answer is taken
            (result, seconds), = _parallel([t._replace(solve=False)], 1)
            keep(contract, Done(result._replace(chosen=kept["chosen"]), kept["seconds"], True, contract))
            say(f"{t.name}: this very search was finished before, and is taken from there")
            continue
        say(f"{t.name}: started")
        (result, seconds), = _parallel([t], 1)
        if shelf is not None:
            shelf.put(contract, t, result.chosen, seconds)
        keep(contract, Done(result, seconds, False, contract))
        say(f"{t.name}: done in {seconds:,.0f} s")
    return {t.name: out[t.name] for t in tasks}


def _parallel(tasks: Sequence[Task], many: int) -> List[Tuple[N.Generated, float]]:
    """These tasks in up to ``many`` processes, the ones with the most rows first."""
    if not tasks:
        return []
    order = sorted(range(len(tasks)), key=lambda i: -len(tasks[i].X))
    shares = [order[i::many] for i in range(min(many, len(tasks)))]
    count = bool(_OPEN)
    for c in _OPEN:
        c.expected += [len(share) for share in shares]
    answers: List[Any] = [(None, None)] * len(shares)

    def one(n: int, process) -> None:
        answers[n] = process.communicate(pickle.dumps(([tasks[i] for i in shares[n]], count), protocol=pickle.HIGHEST_PROTOCOL))
    processes = [START() for _ in shares]
    threads = [threading.Thread(target=one, args=(n, p), daemon=True) for n, p in enumerate(processes)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            while t.is_alive():                                      # so that Ctrl+C and the stop button of a notebook are heard
                t.join(.2)
    except BaseException:
        from ..experiments import _end
        for p in processes:
            _end(p)
        raise
    out: Dict[int, Tuple[N.Generated, float]] = {}
    for share, process, (said, trouble) in zip(shares, processes, answers):
        found = pickle.loads(said) if process.returncode == 0 and said else None
        if found is None:
            raise _failed(tasks[share[0]], f"the process of {tasks[share[0]].name} ended without a result (exit code {process.returncode}). Nothing earlier "
                          "takes its place", trouble)
        for c in _OPEN if found["count"] else ():
            c.given.append(found["count"])
        for i, r in zip(share, found["answers"]):
            if isinstance(r, dict):
                raise _failed(tasks[i], f"{tasks[i].name} ended with {r['error']}: {r['said']}. It has no result, and nothing earlier takes its place",
                              cause=r["error"])
            out[i] = r
    return [out[i] for i in range(len(tasks))]


def _failed(task: Task, message: str, trouble: Optional[bytes] = None, cause: Optional[str] = None) -> WorkFailed:
    """The end of a search that has no result. What its process has printed is for this computer alone, like every message."""
    said = (trouble or b"").decode("utf-8", "replace").strip().splitlines()
    fold = re.search(r"fold (\d)", task.name)
    return attach(WorkFailed("\n".join([message, *said[-12:]])), step="stage2", fold=int(fold[1]) if fold else None, cause=cause)


def _process():
    command = [sys.executable, "-u", "-c", "import sys; from cascade_workbench.stage2 import work; sys.exit(work.main())"]
    hidden = dict(creationflags=subprocess.CREATE_NO_WINDOW) if os.name == "nt" else {}
    return subprocess.Popen(command, cwd=M.BANK, env=V.worker_env(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **hidden)


#: Starts a process that answers tasks. Tests put something else here to see what happens when one fails.
START: Callable[[], Any] = _process


def answer(tasks: Iterable[Task]) -> List[Any]:
    """What the process does: every task in its order. A task that fails says so, and the others go on."""
    from corrected_cascade import execution as EX
    out: List[Any] = []
    for t in tasks:
        began = perf_counter()
        try:
            with EX.worker_environment():
                out.append((N.run(t.step, t.X, t.y, t.config, t.search, t.scales, t.solve), perf_counter() - began))
        except Exception as exc:
            out.append(dict(error=type(exc).__name__, said=str(exc).splitlines()[0] if str(exc) else ""))
    return out


def respond(given: bytes) -> bytes:
    """What goes back for the pickled tasks: the answers and, if somebody counts, what this process has called while it made them."""
    tasks, asked = pickle.loads(given)
    with _meter() if asked else contextlib.nullcontext() as meter:
        answers = answer(tasks)
    count = dict(process=os.getpid(), searches=len(tasks), calls=dict(meter.calls)) if asked else None
    return pickle.dumps(dict(answers=answers, count=count), protocol=pickle.HIGHEST_PROTOCOL)


def main() -> int:
    """Reads pickled tasks from the process that started it, and writes what ``respond`` gives. Whatever a library prints goes nowhere."""
    given, back = sys.stdin.buffer.read(), os.dup(1)
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    said = respond(given)
    with contextlib.closing(os.fdopen(back, "wb")) as out:
        out.write(said)
    return 0
