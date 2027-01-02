"""What a failure may say outside this computer.

The message of an error is written for whoever sits in front of the notebook. It can repeat anything: a value of a row, a label, the id of a customer, a path.
That does not depend on the kind of error, so **no kind of error is trusted**. Every message and every traceback stays on this computer: in ``problem.txt``
beside the run, in the executed notebook, and in ``Replay.failed``.

What may leave it is put together from parts that cannot hold such a value, each checked against a closed list (``safe``):

* names: the kind of the error, its category, the cell, the step, the registered field, the comparison, the output of the inventory, the check of the workshop
  that does not hold (``stage2``), and the kind of the error in a helper process;
* counts, how large the largest difference in a field is, and the limit that it has;
* the name of the local file that has the whole text.

A name that is on no list is not repeated. It is called an unknown one, and the local file has it.

**How the facts travel.** The code that fails knows them. It hangs them on the error, beside the message (``attach``). In a clean run of a notebook the kernel
writes them down (``watch``), and ``kernels`` reads the file, checks it and copies what passes. Nothing is ever taken out of a message."""
from __future__ import annotations

import builtins
import json
import math
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence

FILE, LOCAL = "failure.json", "problem.txt"
UNKNOWN = "unknown"
MOST = 12                                                            # so many fields and outputs of one failure are named, and the rest is counted
#: What went wrong, in one word or two, by the kind of the error.
CATEGORIES = MappingProxyType(
    dict(Mismatch="does not repeat the stored result", OutOfOrder="a step is missing or outdated", ReplayError="refused by the replay",
         AttributionError="the contributions do not explain the score", TermsError="the terms do not add up to the score",
         EvidenceError="the stored record of a fit contradicts itself",
         RecordError="a record of PR 48 is not as it should be", NotFound="the extraction of PR 48 was not found", OtherRows="results of different rows",
         WorkFailed="a search ended with an error", Damaged="a kept result is not what it says", NotPossible="this cannot be tried here",
         OutputError="the outputs are not complete", PresentationError="cannot be shown", MissingArtifact="a stored file is missing",
         AuthenticationError="a stored file is not the registered one", ManifestError="a record is not the registered one",
         Unauthorized="access was refused", ExperimentError="refused by the experiments", Unconfirmed="fits were not confirmed",
         ConfigurationError="the configuration was refused", MemoryError="not enough memory", CellTimeoutError="a cell took too long",
         DeadKernelError="the kernel died", KeyboardInterrupt="stopped by the user"))
OTHER = "another error"
#: The steps of a run, with the words of a reader.
STEPS = MappingProxyType(dict(
    models="opening the models", features="the features", stage1="Stage 1", stage2="Stage 2", stage3="Stage 3", inputs="the inputs of Stage 4",
    stage4="Stage 4", verify="the verification", contributions1="the contributions of Stage 1", contributions3="the contributions of Stage 3",
    contributions4="the contributions of Stage 4"))
#: Kinds of errors of the packages below, which nobody defines here.
PACKAGES = frozenset(("XGBoostError", "NotFittedError", "ParserError", "EmptyDataError", "LinAlgError", "UFuncTypeError", "BadZipFile", "JSONDecodeError",
                      "IncompatibleFrequency", "StateError", "KernelError", "CellExecutionError", "CellTimeoutError", "DeadKernelError"))


def attach(error: BaseException, **facts: Any) -> BaseException:
    """Hang facts on an error. What is there already stays: whoever raised it knows best."""
    try:
        error.facts = {**facts, **(getattr(error, "facts", None) or {})}
    except AttributeError:                                           # a kind of error that takes no attribute goes on without
        pass
    return error


# =========================================================================== in the kernel
def note(error: BaseException, folder: Path) -> None:
    """Write down the kind of an error and the facts on it, beside the outputs of the run. The message is not among them."""
    body = dict(error=type(error).__name__, facts=getattr(error, "facts", None) or {})
    try:
        (Path(folder) / FILE).write_text(json.dumps(body, default=lambda v: v.item() if hasattr(v, "item") else UNKNOWN), encoding="utf-8")
    except (OSError, ValueError):                                    # the run has failed already, and says so without this
        pass


def watch(folder: Path) -> bool:
    """From now on every cell that ends with an error leaves such a note. Only in a kernel, and only where a run keeps its outputs."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    here = get_ipython()
    if here is None:
        return False

    def ended(result: Any = None) -> None:
        error = getattr(result, "error_in_exec", None) or getattr(result, "error_before_exec", None)
        if isinstance(error, BaseException):
            note(error, folder)
    here.events.register("post_run_cell", ended)
    return True


def noted(folder: Path) -> Dict[str, Any]:
    """The note of the last cell that ended with an error, as it was written, or nothing."""
    try:
        body = json.loads((Path(folder) / FILE).read_text(encoding="utf-8"))
        return body if isinstance(body, dict) and isinstance(body.get("facts"), dict) else {}
    except (OSError, ValueError):
        return {}


# =========================================================================== what may leave this computer
def kind(name: Any) -> str:
    """The kind of an error, if it is one that Python, the workbench or a package below has. Any other name is not repeated."""
    known = {n for n, v in vars(builtins).items() if isinstance(v, type) and issubclass(v, BaseException)} | set(CATEGORIES) | PACKAGES
    return name if isinstance(name, str) and name in known else UNKNOWN


def fields() -> FrozenSet[str]:
    """Every field that a registered comparison of either cascade has, by its registered name, and those of the checks of GLASS's terms (``exact``)."""
    from . import contracts, exact, reproduce
    channels = [f"policy.{p}.{c}" for p in ("primary", "control", "sensitivity") for c in ("q", "eta", "review")]
    ranking = [f"{part}: {what}" for part in (*(f"fold {k}" for k in range(5)), "all folds") for what in ("average precision", "ROC AUC")]
    return frozenset([*contracts.described()["rules"]["outer"], *channels, *ranking, *reproduce.POINT, *reproduce.CELLS, *reproduce.RESIDUALS, *exact.CHECKS,
                      "refused_rows", "conf.margin", "fold", "actions", "counts", "trace", "rule", "raw margin", "score"])


def comparisons() -> FrozenSet[str]:
    """The comparisons of ``Replay.verify``, by the names that ``replay_checks.facts`` gives them."""
    from . import replay_checks as K
    from .presentation.evidence import CHANNELS
    return frozenset([K.ONE_CALL, K.REQUEST, K.STEP4B, K.STEP4A, K.TRACE, K.TERMS, *(f"ranking of the {c.name}" for c in CHANNELS.values()), "replayed rows",
                      "native calls and margins", "selective actions", "selective counts", "native: counts", "native: operating point", K.SELECTIVE])


def checks() -> FrozenSet[str]:
    """What the workshop looks at before it uses a router and its rows, by the names in ``stage2.populations``."""
    from .stage2.populations import CHECKED
    return CHECKED


def _count(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def magnitude(value: Any) -> Optional[float]:
    """How large a difference is, as the next power of ten. That is enough to tell rounding from a mistake. The difference itself can be the value of one
    customer, where the other side holds a zero."""
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0
    return None if not ok else 0. if value == 0 else float(f"1e{math.ceil(math.log10(value) - 1e-12)}")


def safe(error: Any, facts: Mapping[str, Any], outputs: Sequence[str] = (), cells: Sequence[str] = ()) -> Dict[str, Any]:
    """The facts of a failure that may leave this computer. ``outputs`` and ``cells``: the names of its outputs and the numbers of its cells that the notebook
    has in the repository."""
    known, name = (fields(), comparisons(), frozenset(outputs)), kind(error)
    listed = lambda key: [v for v in facts.get(key) or () if isinstance(v, Mapping)] if isinstance(facts.get(key), (list, tuple)) else []
    said = lambda value, of: value if isinstance(value, str) and value in of else UNKNOWN
    found: List[Dict[str, Any]] = []
    for f in listed("fields")[:MOST]:
        one = dict(field=said(f.get("field"), known[0]), values=_count(f.get("values")), differing=_count(f.get("differing")), largest=magnitude(
            f.get("largest")), limit=magnitude(f.get("limit")))
        found.append(dict(one, comparison=said(f["comparison"], known[1])) if f.get("comparison") else one)
    lacking = [dict(output=said(o.get("output"), known[2]), problems=_count(o.get("problems"))) for o in listed("outputs")[:MOST]]
    unlike = [dict(cell=said(c.get("cell"), frozenset(cells)), problems=_count(c.get("problems"))) for c in listed("cells")[:MOST]]
    step, fold, more = facts.get("step"), _count(facts.get("fold")), {}
    if facts.get("check"):
        more["check"] = said(facts["check"], checks())
    if facts.get("cause"):
        more["cause"] = kind(facts["cause"])
    return dict(more, error=name, category=CATEGORIES.get(name, OTHER), step=step if isinstance(step, str) and step in STEPS else None,
                fold=fold if fold in range(5) else None, fields=found, more_fields=max(0, len(listed("fields")) - MOST), outputs=lacking, more_outputs=max(
            0, len(listed("outputs")) - MOST), cells=unlike, more_cells=max(0, len(listed("cells")) - MOST))


def _size(value: Optional[float]) -> str:
    return "" if value is None else f"{value:,.0f}" if value >= 1 else f"{value:g}"


def words(problem: Mapping[str, Any]) -> str:
    """One line about a failure, made of the checked facts alone."""
    where = " ".join(str(problem[k]) for k in ("number", "title") if problem.get(k))
    at = STEPS.get(problem.get("step") or "", "") + (f" of fold {problem['fold']}" if problem.get("fold") is not None else "")
    said = [f"{where}: {problem['error']}, {problem['category']}" + (f". It was {at}" if at else "")]
    said += [f"{what}: {problem[k]}" for k, what in (("check", "What does not hold"), ("cause", "The error in the helper process")) if problem.get(k)]
    for f in problem.get("fields") or ():
        name = f["field"] + (f" ({f['comparison']})" if f.get("comparison") else "")
        size = f", by {_size(f['largest'])} at most" * (f["largest"] is not None) + f" where {_size(f['limit'])} is allowed" * (
            None not in (f["largest"], f["limit"]))
        many = None not in (f["differing"], f["values"])
        said.append(f"{name}: " + (f"{f['differing']:,} of {f['values']:,} values differ{size}" if many else "not comparable"))
    said += [f"{o['output']}: not as the inventory has it" for o in problem.get("outputs") or ()]
    said += [f"cell {c['cell']}: not what the inventory has for it" for c in problem.get("cells") or ()]
    more = sum(problem.get(n) or 0 for n in ("more_fields", "more_outputs", "more_cells"))
    return ". ".join(said + [f"And {more:,} more"] * bool(more))
