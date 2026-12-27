"""The evidence notebook (``research_logs/pr48/final_evidence.ipynb``) and how it is executed.

The committed file has no outputs. It reads the committed records through ``load``, fits nothing (PR 47's guard rejects any
call named fit) and types no result. ``execute`` runs it twice, each time in a new kernel and in order, compares every output
of the two runs byte for byte, and writes the executed copy outside the repository. Comparison-ready notebooks and developer
configuration stay with PR 49."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from .. import contract as K
from . import require

SOURCE = K.ROOT / "final_evidence.ipynb"
CELLS = 13                                   # code cells of the committed notebook
IMAGES = 4


def load() -> Dict[str, Any]:
    """The records the notebook shows, each authenticated by its sidecar and content digest, and bound to one another."""
    from . import record
    c5, replayed, final = record.commit5(), record.read(record.REPLAY), record.read(record.FINAL)
    require(replayed is not None and final is not None, "the Commit 6 records are not here yet: run the replay and the record")
    require((final["sources"]["commit5"], final["sources"]["replay"]) == (c5["content_sha256"], replayed["content_sha256"]),
            "the records do not bind one another")
    return dict(commit5=c5, replay=replayed, final=final)


def show(fig) -> None:
    """Display a figure with a fixed resolution and no software metadata, so equal inputs give equal bytes."""
    from io import BytesIO
    from IPython.display import Image, display
    import matplotlib.pyplot as plt
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130, metadata={"Software": None})
    plt.close(fig)
    display(Image(data=buf.getvalue()))


def _outputs(nb) -> List[Any]:
    """Every output of the code cells as comparable data: text, Markdown, images; without execution times."""
    out = []
    for c in (c for c in nb.cells if c.cell_type == "code"):
        cell = []
        for o in c.outputs:
            require(o.output_type != "error", "the notebook raised an error")
            cell.append((o.output_type, o.get("text") if o.output_type == "stream" else
                         {k: "".join(v) if isinstance(v, list) else v for k, v in o.get("data", {}).items()}))
        out.append(cell)
    return out


def _run(source: Path):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(source, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    require(not any(c.get("outputs") or c.get("execution_count") for c in code), f"{source.name} holds saved outputs")
    NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(K.BANK)}}).execute()
    require([c.execution_count for c in code] == list(range(1, len(code) + 1)), "the cells did not run in order")
    nbformat.validate(nb)
    return nb


def execute(folder: Path, source: Optional[Path] = None) -> Dict[str, Any]:
    """Two clean kernels, equal outputs, and the executed copy in ``folder``."""
    import nbformat
    from ..closeout.backup import write_new
    source, folder = Path(source or SOURCE), Path(folder)
    first, second = _run(source), _run(source)
    a, b = _outputs(first), _outputs(second)
    images = sum("image/png" in d for cell in a for kind, d in cell if isinstance(d, Mapping))
    kernel = "".join(x if isinstance(x, str) else "".join(x) for kind, x in a[0] if kind == "stream").strip().splitlines()[-1]
    require(Path(kernel).resolve() == Path(sys.executable).resolve(), "the python3 kernel is another interpreter")
    data = source.read_bytes().replace(b"\r\n", b"\n")
    out = dict(passed=all(a), deterministic=a == b, fits=0, guard="pr47_validation.guard.no_fits in the first cell",
               code_cells=len(a), images=images, source=source.name, source_lf_digest=hashlib.sha256(data).hexdigest())
    if source == SOURCE:
        require((len(a), images) == (CELLS, IMAGES), f"the notebook has {len(a)} code cells and {images} figures")
    folder.mkdir(parents=True, exist_ok=True)
    write_new(folder / f"{source.stem}_executed.ipynb", (nbformat.writes(first) + "\n").encode("utf-8"))
    write_new(folder / "notebook.json", (json.dumps(out, indent=1) + "\n").encode("utf-8"))
    return out
