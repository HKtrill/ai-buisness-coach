"""Runs the examples of the developer guide the way a reader would, and keeps their outputs current.

    python -m cascade_workbench.tests.examples            run the examples and compare their outputs with the page
    python -m cascade_workbench.tests.examples --write    run the examples and write their outputs into the page

A ``python`` block is run like a notebook cell: its last line shows itself. The blocks of a page share their names, from top to bottom. In a
``powershell`` block, the ``config`` and ``experiment`` commands are run and everything else is left alone. The ``text`` block after an
example is its output. Files go to a temporary home folder.

**Checking the page fits nothing.** An example that fits models, reads the accepted results or goes on from such a run says so in its first line
(``HELD``), and is left out. With ``--small`` every example runs on the small sealed OPAQUE run of the tests (``sealed``), and the held ones are
the ones compared or written. That fits small models on synthetic rows and takes some minutes. The numbers there mean nothing, so only the
words of an output are compared.

Some examples run the stages of a cascade one by one (``STAGES``). They need a whole accepted run, and with ``--stages opaque`` or ``--stages glass``
they get the one of ``accepted``, which takes about ten minutes to make. Those of the workshop also need the small arbiter of ``workshop`` (``--stages
workshop``), which takes four more. Its scores decide some words too, such as a route, and another computer can come to other scores. So of these outputs
only the first line is compared, and that there is no error and no refusal."""
from __future__ import annotations

import ast
import contextlib
import io
import os
import re
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional
from unittest import mock

from cascade_workbench import __main__ as CLI
from cascade_workbench import manifest as M

GUIDE = M.BANK / "documentation" / "developer_guide.md"
PAGES = (GUIDE, M.BANK / "documentation" / "developer_configuration.md", M.BANK / "cascade_workbench" / "README.md")
FENCE = re.compile(r"^```(python|powershell)\n(.*?)^```\n(?:\n```text\n(.*?)^```\n)?", re.S | re.M)
COMMAND = re.compile(r"python -m cascade_workbench (config|experiment|stage2) ")
#: The first line of an example that is not run when the page is checked.
HELD = re.compile(r"# (Fits models|Reads the accepted results|Goes on from the run above)")
#: The first line of an example that runs the stages of a cascade. Those of GLASS say so, because each cascade has a small accepted run of its own, and so do
#: those of its workshop, which also reads the rows of PR 48.
STAGES = re.compile(r"# (Runs the stored models|Goes on from the stages)( of GLASS)?( in the workshop)?")
CODE = re.compile(r"(--confirm |confirm=['\"])([0-9a-f]{12})")
#: What differs between two machines or two runs: digests, codes, attempts, times and, on the small run, every number and the space it takes.
VARIES = re.compile(r"\b[0-9a-f]{64}\b|\d{8}-\d{6}-[0-9a-f]{6}|(?<=Continues )[0-9a-f]{6}|" + CODE.pattern)
NUMBERS = re.compile(r"[~+-]?\d[\w.,:%+-]*(?: (?:s|min|h)\b)*|\s+|-{2,}")


REFUSED = re.compile(r"^(refused|stopped|Traceback|\w*Error|Mismatch|OutOfOrder|Unconfirmed)\b", re.M)


class Example(NamedTuple):
    line: int
    language: str
    code: str
    shown: Optional[str]                                               # the output on the page, if it shows one

    @property
    def held(self) -> bool:
        return bool(HELD.match(self.code))

    @property
    def stages(self) -> Optional[str]:
        """The cascade whose stages this example runs, or the workshop of GLASS, if it does."""
        found = STAGES.match(self.code)
        return None if found is None else "workshop" if found[3] else "glass" if found[2] else "opaque"

    def agrees(self, output: str) -> bool:
        """Whether the page shows this output, apart from what differs between two machines, or on the small run between two sets of rows. An example
        without an output on the page must not end in a refusal or an error."""
        loose = lambda said: NUMBERS.sub(" ", VARIES.sub("", said)).split() if self.held or self.stages else VARIES.sub("", said)
        if self.shown is None:
            return not REFUSED.search(output)
        if self.stages:
            return not REFUSED.search(output) and loose(self.shown.partition("\n")[0]) == loose(output.partition("\n")[0])
        return "Traceback" not in output and loose(self.shown) == loose(output)


def examples(text: str) -> List[Example]:
    return [Example(text[:m.start()].count("\n") + 1, *m.groups()) for m in FENCE.finditer(text)]


@contextlib.contextmanager
def home() -> Iterator[Path]:
    """A home folder of its own, so no example touches the reader's files. The experiments go where the guide tells the terminal to put them."""
    with tempfile.TemporaryDirectory() as made:
        folder = Path(made).resolve()
        with mock.patch.dict(os.environ, HOME=str(folder), USERPROFILE=str(folder), CASCADE_WORKBENCH_EXPERIMENTS=str(folder / "cascade_experiments")):
            yield folder


def run(example: Example, names: Dict[str, Any], folder: Path) -> str:
    out = io.StringIO()
    code = CODE.sub(lambda m: m[1] + names.get("last code", m[2]), example.code)           # the page shows some code, and a reader types his own
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        if example.language == "python":
            tree = ast.parse(code)
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            try:
                exec(compile(tree, "<example>", "exec"), names)
                value = eval(compile(ast.Expression(last.value), "<example>", "eval"), names) if last else None
                if value is not None:
                    print(repr(value))
            except Exception as exc:                                    # a refusal is an example too
                print(f"{type(exc).__name__}: {exc}")
        else:
            for command in code.splitlines():
                if COMMAND.match(command):                              # PowerShell passes a path as one word, blanks included
                    words = shlex.split(command.partition(" #")[0].replace("\\", "/"))
                    CLI.main([w.replace("$HOME", folder.as_posix()) for w in words[3:]])
    for m in CODE.finditer(out.getvalue()):
        names["last code"] = m[2]
    home_folder = r"[\\/]".join(map(re.escape, re.split(r"[\\/]", str(folder))))
    said = re.sub(rf'"?{home_folder}([\\/\w.-]*)"?', lambda m: "$HOME" + m[1].replace("/", "\\"), out.getvalue())
    return "".join(line.rstrip() + "\n" for line in said.splitlines())


def outputs(text: str, world=None) -> List[tuple]:
    """The examples of a page with the outputs they give now: those that are not held, or with the small sealed run ``world`` the held ones. What a
    review says about the environment differs between machines, so here it always is the recorded one. ``test_experiments`` looks at that row."""
    from cascade_workbench.experiments import Experiment
    names, found = {}, [e for e in examples(text) if not e.stages]
    with home() as folder, small(world) if world else contextlib.nullcontext(), mock.patch.object(Experiment, "_environment", lambda x, w: "the recorded one"):
        return [(e, said) for e, said in ((e, run(e, names, folder)) for e in found if world or not e.held) if e.held == bool(world)]


def stage_outputs(text: str, arm: str) -> List[tuple]:
    """The examples that run the stages of a cascade, with the outputs they give now. The run of ``accepted`` for this cascade has to be the registered one
    already."""
    names: Dict[str, Any] = {}
    with home() as folder:
        return [(e, said) for e, said in ((e, run(e, names, folder)) for e in examples(text) if not e.held and e.stages in (None, arm)) if e.stages]


@contextlib.contextmanager
def small(world) -> Iterator[None]:
    """Every experiment made meanwhile stands on the small sealed run, and its worker's code runs in this process."""
    from cascade_workbench import experiments as X
    from . import bench, sealed
    real = X.Experiments

    def on_it(folder=None, store=None):
        lab = real(folder, store=world.root, basis=world.basis)
        lab.start = bench.inline
        return lab
    with sealed.in_place(world), mock.patch.object(X, "Experiments", on_it):
        yield


def write(path: Path, found: List[tuple]) -> None:
    text = path.read_text(encoding="utf-8")
    now = {e.line: output for e, output in found}

    def filled(m):
        line = text[:m.start()].count("\n") + 1
        return m[0] if m[3] is None or line not in now else f"```{m[1]}\n{m[2]}```\n\n```text\n{now[line]}```\n"
    path.write_text(FENCE.sub(filled, text), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as made:
        run_of_the_tests, look = None, lambda text: outputs(text, run_of_the_tests)
        if "--stages" in sys.argv:
            from cascade_workbench.tests import accepted, workshop
            which = sys.argv[sys.argv.index("--stages") + 1]
            look = lambda text: stage_outputs(text, which)
            w = accepted.made(Path(made) / "store", "glass" if which == "workshop" else which)
            (workshop if which == "workshop" else accepted).enter(w.root)
        elif "--small" in sys.argv:
            from cascade_workbench.tests import sealed as made_by
            run_of_the_tests = made_by.made(Path(made) / "store", "opaque")
        if "--write" in sys.argv:
            write(GUIDE, look(GUIDE.read_text(encoding="utf-8")))
        wrong = [e.line for e, output in look(GUIDE.read_text(encoding="utf-8")) if not e.agrees(output)]
    print(f"{GUIDE.name}: " + (f"the examples in lines {wrong} give something else than the page shows, or an error. --write brings the outputs up to date"
                               if wrong else "every output is current"))
    sys.exit(bool(wrong))
