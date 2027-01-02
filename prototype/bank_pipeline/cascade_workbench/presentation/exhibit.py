"""What a presentation function returns: the numbers, what they are, and a way to show them.

    routes = show.routes(x)
    routes                          # in a notebook: the figure, and its table below
    routes.frame("routes")          # the numbers behind it at full precision, as a DataFrame of your own
    routes.figure()                 # the Matplotlib figure, drawn from these numbers and from nothing else
    routes.save("routes.png")       # nothing else writes a file

**The numbers come first.** A figure is drawn from the frames of its exhibit, so what is compared between two runs is what is plotted. Rounding
happens in the text of a cell and never in a frame.

**What may differ between two runs is kept apart.** ``scientific()`` holds everything that two clean runs have to repeat exactly. ``metadata()``
holds the rest, and that is a closed list: times of day, attempt ids, durations, paths and memory readings (planning record, section 9). A column
that holds one of them is named in ``Table.variable``, and it is shown and never compared. ``collect`` puts the exhibits of a notebook into one
record, and ``differences`` compares two such records value by value."""
from __future__ import annotations

import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .. import views
from . import style

FORMAT = "cascade_workbench.exhibits/1"
UNDEFINED = "undefined"


class PresentationError(ValueError):
    """Something cannot be shown as asked. The message says why, and what can be done instead."""


def need(ok: Any, message: str) -> None:
    if not ok:
        raise PresentationError(message)


def numbers(values: Any, what: str) -> np.ndarray:
    """One number for each row, as floats. A text that looks like a number is none."""
    a = np.asarray(values)
    need(a.ndim == 1, f"{what}: one value for each row, and not a table")
    real = a.dtype.kind in "biuf" or a.dtype.kind == "O" and all(isinstance(v, (bool, int, float, np.number, np.bool_)) for v in a)
    need(real or not len(a), f"{what}: these are no numbers")
    return a.astype(float)


def codes(values: Any, allowed: Sequence[int], what: str) -> np.ndarray:
    """The values as integers, if every one is exactly one of ``allowed``. They are looked at before the conversion, which would make 0 of 0.9 and 1 of
    1.8. The message counts the wrong ones and does not repeat them."""
    a = numbers(values, what)
    wrong = int((~np.isin(a, allowed)).sum())
    need(not wrong, f"{what}: {wrong:,} of {len(a):,} are not {' or '.join(map(str, allowed))}")
    return a.astype(int)


def count(value: Any, what: str = "a count") -> int:
    """A count as an integer, if it is one."""
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(value) and float(value).is_integer()
    need(ok, f"{what} is no whole number")
    return int(value)


class Scope(NamedTuple):
    """What the numbers of an exhibit are about, where they come from and what they are worth. Every exhibit shows it."""
    subject: str                                                     # such as ``OPAQUE reference``
    population: str                                                  # such as ``outer rows of fold 0``
    mode: str                                                        # how the numbers came about (``evidence.MODES``)
    standing: str                                                    # what they may be used for (``results.standing``)
    rows: Optional[int] = None
    subscribers: Optional[int] = None

    def lines(self) -> List[str]:
        many = [views.counted(self.rows, "row")] if self.rows is not None else []
        many += [views.counted(self.subscribers, "subscriber")] if self.subscribers is not None else []
        return [", ".join(p for p in (self.subject, self.population, *many) if p) + ".",
                ". ".join(f"{k}: {v}" for k, v in (("Numbers", self.mode), ("Standing", self.standing)) if v) + "."]


class Column(NamedTuple):
    """How a column is shown: its heading, and ``text``, ``count``, ``signed``, ``share``, ``score``, ``value``, ``number``, ``part``, ``mean`` or ``time``
    for its cells. A cell without a content is *undefined* where a ratio or a count has none, and ``-`` where nothing was recorded (``value``, ``time``,
    ``mean``, which is a mean of counts, ``number``, which is a count otherwise, and ``part``, which is a share)."""
    key: str
    head: str
    kind: str = "text"


def cell(value: Any, kind: str) -> str:
    """A value as a reader sees it. A ratio without a denominator is *undefined* and never zero."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or isinstance(value, float) and math.isnan(value):
        return "" if kind == "text" else "-" if kind in ("time", "value", "number", "part", "mean") else UNDEFINED
    if isinstance(value, float) and math.isinf(value):               # the cut at the start of a curve, which lets no row through
        return "infinite" if value > 0 else "minus infinite"
    if kind in ("count", "number"):
        return f"{value:,.0f}"
    if kind == "signed":
        return f"{value:+,.0f}" if float(value).is_integer() else f"{value:+.4f}"
    if kind in ("share", "part"):
        return f"{value:.1%}"
    if kind == "mean":
        return f"{round(value, 1) + 0.:,.1f}"                        # no minus in front of a zero
    if kind == "score":
        return f"{value:.4f}"
    if kind == "time":
        return views.duration(value)
    return views.short(value).lstrip("~") if kind == "value" else str(value)    # in small type "~0.12" looks like a negative number


class Table:
    """Numbers at full precision with the columns a reader sees. ``variable`` names the columns that may differ between two runs."""

    def __init__(self, frame: pd.DataFrame, columns: Sequence[Union[Column, Tuple[str, ...]]] = (), title: str = "", variable: Sequence[str] = ()):
        self._frame = frame.reset_index(drop=True).copy()
        self.columns = tuple(Column(*c) for c in columns) or tuple(Column(str(c), str(c), "value") for c in frame)
        self.title, self.variable = title, tuple(variable)
        lost = [c.key for c in self.columns if c.key not in frame] + [v for v in self.variable if v not in frame]
        need(not lost, f"the table {title!r} has no column {views.listed(lost)}")
        # a column without a heading that says nothing in any row, such as the mark of a changed setting, is not shown
        self.columns = tuple(c for c in self.columns if c.head or any(cell(v, c.kind) for v in self._frame[c.key]))

    def frame(self) -> pd.DataFrame:
        return self._frame.copy()

    def cells(self) -> List[List[str]]:
        return [[cell(v, c.kind) for v, c in zip(row, self.columns)] for row in zip(*(self._frame[c.key] for c in self.columns))]

    def text(self) -> str:
        shown = views.table(self.cells(), [c.head for c in self.columns]).lstrip("\n") if len(self._frame) else "  no rows"
        return "\n\n".join([self.title, shown] if self.title else [shown])

    def html(self) -> str:
        """In the colours of the page around it, so that it can be read on a light and on a dark one."""
        line = "border-bottom:1px solid rgba(128,128,128,.35)"
        side = lambda c: "left" if c.kind in ("text",) else "right"
        style_ = lambda c, more="": (f"padding:3px 14px 3px 2px;text-align:{side(c)};vertical-align:top;background:transparent;"
                                     f"font-variant-numeric:tabular-nums;{line};{more}")
        short = lambda v: "white-space:nowrap;" if len(v) <= 24 else ""   # a name is not broken because a sentence stands beside it
        head = "".join(f'<th style="{style_(c, "font-weight:600;")}">{html.escape(c.head)}</th>' for c in self.columns)
        rows = ("".join(f'<td style="{style_(c, short(v))}">{html.escape(v)}</td>' for c, v in zip(self.columns, r)) for r in self.cells())
        body = "".join(f"<tr>{r}</tr>" for r in rows)
        title = f'<div style="font-weight:600;margin:6px 0 2px">{html.escape(self.title)}</div>' if self.title else ""
        return (f'{title}<table style="border-collapse:collapse;font-size:12.5px;margin:0 0 8px"><thead><tr>{head}</tr></thead>'
                f"<tbody>{body}</tbody></table>")

    def parts(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """The columns that have to be repeated, and those that need not be."""
        return self._frame.drop(columns=list(self.variable)), self._frame[list(self.variable)]


def plain(value: Any) -> Any:
    """The value as JSON holds it, exactly: a float keeps every digit, and NaN and infinity get a name."""
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [plain(v) for v in (value.tolist() if isinstance(value, np.ndarray) else value)]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    need(isinstance(value, (bool, int, float, str)), f"an exhibit cannot hold a {type(value).__name__}")
    return value


def _columns(frame: pd.DataFrame) -> Dict[str, Any]:
    return dict(rows=len(frame), columns={str(c): plain(frame[c].tolist()) for c in frame})


class Exhibit:
    """The result of a presentation function (module docstring).

    ``tables`` are all its numbers, and ``shown`` names those that appear below the figure. ``draw`` gets the frames and returns a figure, so it has
    nothing else to draw from. ``about`` is metadata that belongs to no table."""

    def __init__(self, name: str, title: str, scope: Scope, tables: Mapping[str, Table], *, draw: Optional[Callable[[Dict[str, pd.DataFrame]], Any]] = None,
                 shown: Optional[Sequence[str]] = None, notes: Sequence[str] = (), about: Optional[Mapping[str, Any]] = None):
        self.name, self.title, self.scope, self.tables, self._draw = name, title, scope, dict(tables), draw
        self.shown = tuple(self.tables if shown is None else shown)
        self.notes, self.about = tuple(notes), dict(about or {})
        need(set(self.shown) <= set(self.tables), f"{name}: no table {views.listed(sorted(set(self.shown) - set(self.tables)))}")

    # ------------------------------------------------------------------------------------------------ the numbers
    def frame(self, table: Optional[str] = None) -> pd.DataFrame:
        """A table at full precision. It is a copy: changing it changes nothing here."""
        table = table or (self.shown or tuple(self.tables))[0]
        need(table in self.tables, f"{table!r}: this exhibit has {views.listed(self.tables)}")
        return self.tables[table].frame()

    def scientific(self) -> Dict[str, Any]:
        """Everything that two clean runs have to repeat exactly."""
        return dict(title=self.title, scope=plain(self.scope._asdict()), notes=list(self.notes), tables={k: _columns(t.parts()[0]) for k, t in
                                                                                                        self.tables.items()})

    def metadata(self) -> Dict[str, Any]:
        """What was shown and may differ: times, attempt ids, durations, paths and memory."""
        moving = {k: _columns(t.parts()[1]) for k, t in self.tables.items() if t.variable}
        return dict(plain(self.about), **(dict(tables=moving) if moving else {}))

    @property
    def digest(self) -> str:
        return _digest(self.scientific())

    # ------------------------------------------------------------------------------------------------ showing it
    def only(self, *what: str) -> "Exhibit":
        """The same exhibit with fewer parts, or others: ``only("figure")``, or the names of tables."""
        names = [w for w in what if w != "figure"]
        need(self._draw or "figure" not in what, f"{self.name} has no figure")
        need(set(names) <= set(self.tables), f"{views.listed(names)}: this exhibit has {views.listed(self.tables)}")
        return Exhibit(self.name, self.title, self.scope, self.tables, draw=self._draw if "figure" in what else None, shown=names, notes=self.notes,
                       about=self.about)

    def figure(self) -> Any:
        """A new ``matplotlib.figure.Figure``. It is yours to change, and it is registered nowhere."""
        need(self._draw, f"{self.name} is a table and has no figure")
        with style.drawing():
            return style.finish(self._draw({k: t.frame() for k, t in self.tables.items()}), self.title, self.scope.lines(), self.notes)

    def png(self, dpi: int = style.DPI) -> bytes:
        return style.png(self.figure(), dpi)

    def save(self, path: Union[str, Path], dpi: int = 200) -> Path:
        """Write the figure: PNG, SVG or PDF by the name of the file. An existing file is never replaced."""
        path = Path(path)
        kind = path.suffix.lower().lstrip(".")
        need(kind in ("png", "svg", "pdf"), f"{path.name}: name a .png, .svg or .pdf file")
        need(not path.exists(), f"{path} exists already. Choose another name")
        fig = self.figure()
        quiet = dict(png={"Software": None}, svg={"Date": None, "Creator": None}, pdf={"CreationDate": None, "Creator": None, "Producer": None})[kind]
        with style.drawing(), open(path, "xb") as out:
            fig.savefig(out, format=kind, dpi=dpi, metadata=quiet)
        return path

    @property
    def text(self) -> str:
        head = [self.title, "", *(views.paragraph(line, 2) for line in self.scope.lines()), ""]
        body = [line for k in self.shown for line in (self.tables[k].text().lstrip("\n"), "")]
        return "\n".join([*head, *body, *views.bullets(self.notes)]).rstrip()

    __repr__ = __str__ = lambda self: self.text

    def html(self, figure: bool = False) -> str:
        """The tables with their title, scope and notes. ``figure``: a figure above them says all that already."""
        small = "font-size:11.5px;opacity:.75;margin:0 0 4px"
        head = "" if figure else (f'<div style="font-weight:700;font-size:14px;margin:2px 0">{html.escape(self.title)}</div>'
                                  f'<div style="{small}">' + "<br>".join(html.escape(x) for x in self.scope.lines()) + "</div>")
        notes = "" if figure or not self.notes else f'<div style="{small}">' + "<br>".join(html.escape(n) for n in self.notes) + "</div>"
        return "<div>" + head + "".join(self.tables[k].html() for k in self.shown) + notes + "</div>"

    def _ipython_display_(self) -> None:
        """The figure as an image, then the tables. It needs no plotting backend and no ``%matplotlib`` line."""
        from base64 import b64encode
        from IPython.display import display
        if self._draw:
            display({"image/png": b64encode(self.png()).decode("ascii"), "text/plain": f"{self.title}. {' '.join(self.scope.lines())}"}, raw=True)
        if self.shown or not self._draw:
            display({"text/html": self.html(figure=bool(self._draw)), "text/plain": self.text}, raw=True)


# =========================================================================== the outputs of two runs
def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def collect(exhibits: Union[Mapping[str, Exhibit], Iterable[Exhibit]]) -> Dict[str, Any]:
    """The numbers of several exhibits as one record that JSON can hold. ``scientific`` has to be the same in every clean run, ``sha256`` is its
    digest, and ``metadata`` is everything that may differ."""
    named = dict(exhibits) if isinstance(exhibits, Mapping) else {}
    for e in () if named else exhibits:
        need(e.name not in named, f"two exhibits are called {e.name}. Give each a name: collect(dict(first=..., second=...))")
        named[e.name] = e
    body = {k: e.scientific() for k, e in named.items()}
    return dict(format=FORMAT, sha256=_digest(body), scientific=body, metadata={k: e.metadata() for k, e in named.items()})


def differences(one: Mapping[str, Any], other: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """Every scientific value that two records of ``collect`` do not share, with its place. Nothing is rounded, sorted or left out, and a type
    counts: ``1`` is not ``1.0``. An empty list means that the two runs agree."""
    need(one.get("format") == other.get("format") == FORMAT, "compare two records of collect()")
    for r in (one, other):
        need(_digest(r["scientific"]) == r["sha256"], "a record was changed after it was made: its digest is another one")
    a, b, gone = dict(_leaves(one["scientific"])), dict(_leaves(other["scientific"])), object()
    out = []
    for at in {**a, **b}:
        x, y = a.get(at, gone), b.get(at, gone)
        if type(x) is not type(y) or x != y or (isinstance(x, float) and math.copysign(1, x) != math.copysign(1, y)):
            out.append(dict(at="/".join(at), one="missing" if x is gone else x, other="missing" if y is gone else y))
    return out


def _leaves(value: Any, at: Tuple[str, ...] = ()):
    if isinstance(value, Mapping):
        if not value:
            yield at, "{}"
        for k, v in value.items():
            yield from _leaves(v, (*at, str(k)))
    elif isinstance(value, list):
        yield (*at, "length"), len(value)
        for i, v in enumerate(value):
            yield from _leaves(v, (*at, str(i)))
    else:
        yield at, value
