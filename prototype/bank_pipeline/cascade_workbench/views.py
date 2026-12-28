"""How inspections are shown. Every view is text for a reader, with the same content as plain data in ``data``.

The text is ASCII, so a Windows console, a redirected file and a notebook cell all show it alike."""
from __future__ import annotations

import textwrap
from itertools import zip_longest
from types import MappingProxyType
from typing import Any, List, Mapping, Sequence, Tuple

from .schema import plain

WIDTH = 120


class Report:
    """What an inspection returns. Print it, or let a notebook cell show it. ``data`` holds the same content for a program. It is a copy of
    its own: editing it changes this report and nothing else."""

    def __init__(self, text: str, data: Mapping[str, Any]):
        self.text, self.data = text, plain(data)

    def __repr__(self) -> str:
        return self.text

    __str__ = __repr__


def short(value: Any, full: bool = False) -> str:
    """A value for a table cell. A shortened number starts with ``~``."""
    if value is None:
        return "none"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        near = f"{value:.4g}"
        return repr(value) if full or float(near) == value else "~" + near
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], Mapping):
            return "; ".join(short(v, True) for v in value) if full else f"{len(value)} parameter set{'s' * (len(value) != 1)}"
        said = "[" + ", ".join(short(v, full) for v in value) + "]"
        return said if full or len(said) <= 28 else f"{len(value)} values"
    if isinstance(value, Mapping):
        return ", ".join(f"{k}={short(v, full)}" for k, v in value.items())
    return str(value)


def pair(a: Any, b: Any) -> Tuple[str, str]:
    """Two different values, shown so that the difference is visible."""
    one, two = short(a), short(b)
    if one != two:
        return one, two
    if isinstance(a, list) and isinstance(b, list):
        lost, new = [v for v in a if v not in b], [v for v in b if v not in a]
        if not (lost or new):
            return one, two + ", in another order"
        if not isinstance((lost or new)[0], Mapping):
            return ", ".join(short(v, True) for v in lost) or one, ", ".join(short(v, True) for v in new) or two
        return one, f"{two}, {len(new)} of them new"
    return short(a, True), short(b, True)


def table(rows: Sequence[Sequence[Any]], head: Sequence[str] = (), indent: int = 2,
          most: Mapping[int, int] = MappingProxyType({})) -> str:
    """Aligned columns. The last one wraps at ``WIDTH``, so no line runs off a console, and ``most`` limits others. A row with one cell is a
    heading inside the table."""
    cells = [[str(c) for c in r] for r in ([list(head)] if head else []) + [list(r) for r in rows]]
    full = [r for r in cells if len(r) > 1]
    if not cells:
        return ""
    wide = [min(max(len(r[i]) for r in full), most.get(i, WIDTH)) for i in range(len(full[0]) - 1)] if full else []
    wide.append(max(30, WIDTH - indent - sum(w + 2 for w in wide)))
    out: List[str] = []
    for r in cells:
        if len(r) == 1:
            out += ["", " " * indent + r[0]]
            continue
        parts = [textwrap.wrap(c, w) or [""] for c, w in zip(r, wide)]
        out += [(" " * indent + "  ".join(c.ljust(w) for c, w in zip(line, wide))).rstrip() for line in zip_longest(*parts, fillvalue="")]
    return "\n".join(out)


def paragraph(text: str, indent: int = 0) -> str:
    return textwrap.fill(text, WIDTH, initial_indent=" " * indent, subsequent_indent=" " * indent)


def bullets(points: Sequence[str]) -> List[str]:
    return [textwrap.fill(p, WIDTH, initial_indent="  - ", subsequent_indent="    ") for p in points]


def listed(names: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    names = [str(n) for n in names]
    return " and ".join([", ".join(names[:-1])] * (len(names) > 1) + names[-1:])


def counted(n: int, what: str) -> str:
    """``1 fold``, ``5 folds``."""
    return f"{n:,} {what}{'s' * (n != 1)}"


def duration(seconds: float) -> str:
    return ("under 0.1 s" if seconds < .1 else f"{seconds:.1f} s" if seconds < 10 else f"{seconds:.0f} s" if seconds < 120 else
            f"{seconds / 60:.0f} min" if seconds < 5400 else f"{seconds / 3600:.1f} h")
