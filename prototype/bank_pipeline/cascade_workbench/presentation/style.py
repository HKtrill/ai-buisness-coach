"""One look for every figure: colours, type, axes, and the lines that say what is shown.

The arm colours, inks and grid are those of PR 47 Step 5B (``selective5b.figures``). Three things are different, so that a figure can be drawn in
a notebook, in a test and in a program alike:

* no pyplot. A figure is a ``Figure`` object that belongs to its caller. Nothing is registered, and no backend is chosen. That matters here:
  importing the sealed cascade code switches Matplotlib to ``Agg`` (``glass_pipeline.glass_arbiter.tracer``), after which ``plt.show()`` shows
  nothing;
* no lasting settings. The type sizes hold inside ``drawing()`` and are gone after it;
* no file. ``Exhibit.save`` writes one if somebody asks for it.

Colour never carries a meaning alone. Every state has its name beside the mark, and lines also differ in their dashes."""
from __future__ import annotations

import textwrap
from contextlib import contextmanager
from types import MappingProxyType
from typing import Any, Iterator, Optional, Sequence, Tuple

INK, MUTED, GRID, SHADE, PAPER = "#191919", "#666666", "#e6e6e6", "#f3f3f3", "#ffffff"
ARM = MappingProxyType(dict(glass="#257de0", opaque="#f47230"))
NAME = MappingProxyType(dict(glass="GLASS", opaque="OPAQUE"))
REFERENCE = "#8c8c8c"
#: Light to dark: the stages of an arm where several are in one figure, in their order. The last one is the final stage.
STAGES = MappingProxyType(dict(glass=("#9dc8f7", "#338ced", "#0e3d7e"), opaque=("#fab58f", "#f47230", "#8f3710")))
DASHES = ((0, (1, 1.2)), (0, (5, 2)), "-")
#: What was decided about a row. Checked beside both arm colours for colour-blind readers (CVD delta E 6.9 or more, so names are always shown too).
POSITIVE, NEGATIVE, UNCERTAIN, ABSTAIN = "#1f9e8c", "#b23a48", "#d4b106", "#6c3a96"
ACTIONS = MappingProxyType(dict(positive=POSITIVE, negative=NEGATIVE, abstain=ABSTAIN))
NOTHING = "#d9d9d9"                                                  # a row without a final action. It is hatched too, and no colour of a decision
#: A route is a hint of Stage 2 and not a decision, so it has a lighter step of the decision it leans to.
ROUTES = MappingProxyType(dict(pass1="#dc9aa2", pass2="#8fd0c5", uncertain=UNCERTAIN))
ROUTE_NAMES = MappingProxyType(dict(pass1="Pass 1, leans negative", pass2="Pass 2, leans positive", uncertain="Uncertain"))
WIDTH = 9.
DPI = 120
SETTINGS = MappingProxyType({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 8,
                             "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlelocation": "left", "axes.titlepad": 7., "text.color": INK,
                             "axes.labelcolor": INK, "axes.titlecolor": INK, "legend.frameon": False, "legend.labelcolor": INK,
                             "svg.hashsalt": "cascade_workbench", "text.usetex": False, "axes.formatter.use_locale": False})


@contextmanager
def drawing() -> Iterator[None]:
    """The type sizes of the figures, for as long as one is drawn or written."""
    import matplotlib
    with matplotlib.rc_context():
        matplotlib.rcParams.update(SETTINGS)
        yield


def canvas(height: float, rows: int = 1, cols: int = 1, width: float = WIDTH, **more) -> Tuple[Any, Any]:
    """A figure of its own and its axes. ``height`` is in inches, and ``finish`` adds what the title and the notes need."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(width, height), layout="constrained", facecolor=PAPER)
    FigureCanvasAgg(fig)
    return fig, fig.subplots(rows, cols, **more)


def axis(ax, x: str = "", y: str = "", title: str = "", grid: str = "both") -> Any:
    """Quiet axes: a light grid behind the data, two spines, and units in the labels. ``grid``: ``x``, ``y``, ``both`` or empty."""
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, length=3)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    if title:
        ax.set_title(title)
    return ax


def rate_axis(ax, which: str = "both") -> Any:
    """From 0 to 1, with a little room for a mark on the edge."""
    if which in ("x", "both"):
        ax.set_xlim(-.015, 1.015)
    if which in ("y", "both"):
        ax.set_ylim(-.015, 1.015)
    return ax


def percent(axis_) -> None:
    """Shares as percentages. A label says where its line is: 17.5% does not become 18%."""
    from matplotlib.ticker import FuncFormatter
    axis_.set_major_formatter(FuncFormatter(lambda v, _: f"{100 * v:.3g}%"))


def counts(axis_) -> None:
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    axis_.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axis_.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def on(colour: str) -> str:
    """The ink that can be read on a fill."""
    r, g, b = (int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return "white" if .299 * r + .587 * g + .114 * b < .56 else INK


def _wrapped(text: str, width: float, size: float) -> list:
    return textwrap.wrap(text, max(40, int(width * 138 / size)))


def legend_below(fig, handles: Sequence[Any], names: Optional[Sequence[str]] = None, cols: int = 4) -> None:
    """One legend for the whole figure, in a strip of its own below the axes. ``finish`` makes the room for it."""
    names = [h.get_label() for h in handles] if names is None else names
    legend = fig.legend(handles, names, loc="lower center", ncols=min(cols, len(names)), borderaxespad=0, handlelength=2.2, columnspacing=1.8)
    legend.set_in_layout(False)
    fig.strip = (legend, .24 * -(-len(names) // cols) + .06)


def finish(fig, title: str, said: Sequence[str] = (), notes: Sequence[str] = ()) -> Any:
    """The title and what the figure shows above the axes, and the notes below them. The figure grows by the room they need, so nothing in it is
    squeezed or covered."""
    width, height = fig.get_size_inches()
    above = [line for text in said if text for line in _wrapped(text, width - .3, 7.8)]
    below = [line for text in notes if text for line in _wrapped(text, width - .3, 7.2)]
    legend, strip = getattr(fig, "strip", (None, 0))
    top, notes_ = .38 + .155 * len(above), (.14 * len(below) + .14) if below else .04
    bottom = notes_ + strip
    full = height + top + bottom
    fig.set_size_inches(width, full)
    fig.get_layout_engine().set(rect=(0, bottom / full, 1, height / full), w_pad=.08, h_pad=.06)
    if legend is not None:
        legend.set_bbox_to_anchor((.5, (notes_ + .03) / full), transform=fig.transFigure)
    fig.text(.12 / width, 1 - .11 / full, title, fontsize=11.5, fontweight="bold", va="top", ha="left")
    if above:
        fig.text(.12 / width, 1 - .36 / full, "\n".join(above), fontsize=7.8, color=MUTED, va="top", ha="left", linespacing=1.35)
    if below:
        fig.text(.12 / width, .07 / full, "\n".join(below), fontsize=7.2, color=MUTED, va="bottom", ha="left", linespacing=1.35)
    return fig


def png(fig, dpi: int = DPI) -> bytes:
    """The figure as bytes, without the date and the version of the software in it."""
    from io import BytesIO
    out = BytesIO()
    with drawing():
        fig.savefig(out, format="png", dpi=dpi, metadata={"Software": None}, facecolor=fig.get_facecolor())
    return out.getvalue()


def swatch(colour: str, label: str, marker: Optional[str] = None, dashes: Any = "-", **more) -> Any:
    """One entry of a legend that is put together by hand."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if marker is None and dashes is None:
        return Patch(facecolor=colour, label=label, **more)
    return Line2D([], [], color=colour, marker=marker or "", linestyle="none" if marker and dashes is None else dashes, label=label, **more)
