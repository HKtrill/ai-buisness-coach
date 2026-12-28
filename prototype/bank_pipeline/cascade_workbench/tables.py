"""The settings tables of ``documentation/developer_configuration.md``, written from the schema.

    python -m cascade_workbench.tables            say whether the tables on that page are current
    python -m cascade_workbench.tables --write    write them again, after a change to the schema

Everything between two markers belongs to this module. The rest of the page is written by hand."""
from __future__ import annotations

import re
import sys
from typing import Dict, List

from . import manifest as M
from . import planning
from . import schema as S
from .configuration import WorkbenchConfig
from .inspection import _fixed_value, _stages
from .views import listed, short

PAGE = M.BANK / "documentation" / "developer_configuration.md"
BLOCK = re.compile(r"(<!-- settings: (\w+) (\w+) -->\n).*?(<!-- end -->)", re.S)


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _row(*cells: str) -> str:
    return "| " + " | ".join(_cell(c) for c in cells) + " |"


def table(config: WorkbenchConfig, section: str) -> str:
    """One stage of the reference: what can be changed, and what cannot and why."""
    known, items = config._known(section), S.CATALOGUE[config.arm][section]
    can = [x for x in items if x.editable]
    out = [_row("Setting", "Reference", "Type and range", "Meaning"), "|---|---|---|---|"]
    group = ""
    for x in can:
        if x.group != group:
            group = x.group
            out.append(_row(f"**{group}**", "", "", ""))
        value = short(known[x.name]) if known.get(x.name) is not None or x.name in known else "-"
        said = x.what + (f". Read only when {x.condition()}" if x.when else "") + (f". {x.note}" if x.note else "")
        out.append(_row(f"`{x.name}`", value, str(x.domain), said + "." * (not said.endswith("."))))
    fit, free = ([f"`{x.name}`" for x in can if x.use == use] for use in ("refit", "policy"))
    origins = [o for o in dict.fromkeys(S.origin(x) for x in can) if o]
    said = [f"{listed(fit) if free else 'A change'} needs a refit of {_stages(planning.follows(config, section))}."] * bool(fit)
    said += [f"{listed(free) if fit else 'A change'} needs no fit."] * bool(free)
    said += [f"Reference values: {', '.join(origins)}.", f"Read by: {', '.join(dict.fromkeys(x.reads.rpartition('.')[0] or x.reads for x in can))}."]
    out += ["", " ".join(said), "", f"<details><summary>What cannot be changed here ({len(items) - len(can)}), and why</summary>", ""]
    for use in ("frozen", "unsupported"):
        for why in dict.fromkeys(x.why for x in items if x.use == use):
            out += [f"**{use.capitalize()}:** {S.REASONS[why]}.", "", _row("Setting", "Value", "What it is"), "|---|---|---|"]
            out += [_row(f"`{x.name}`", _fixed(x, known), f"{x.what}." + (f" {x.note}." if x.note else ""))
                    for x in items if (x.use, x.why) == (use, why)]
            out.append("")
    return "\n".join([*out, "</details>", ""])


def _fixed(x: S.Setting, known) -> str:
    """Library defaults differ between versions, so the page names them without a value."""
    return "library default" if S.library(x) else _fixed_value(x, known)


def page(text: str) -> str:
    """The page with every marked block written again."""
    configs: Dict[str, WorkbenchConfig] = {a: WorkbenchConfig.reference(a) for a in S.ARMS}
    return BLOCK.sub(lambda m: f"{m[1]}\n{table(configs[m[2]], m[3])}\n{m[4]}", text)


def main(argv: List[str]) -> int:
    old = PAGE.read_text(encoding="utf-8")
    new = page(old)
    if "--write" in argv:
        PAGE.write_text(new, encoding="utf-8", newline="\n")
        print(f"written: {PAGE.name}" if new != old else f"unchanged: {PAGE.name}")
        return 0
    print(f"current: {PAGE.name}" if new == old else f"{PAGE.name} is not what the schema says. Run python -m cascade_workbench.tables --write")
    return int(new != old)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
