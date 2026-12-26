"""The notebook manifest with PR 48's two notebooks. The pinned historical test allows exactly two notebooks without an accepted
execution and may not be edited (``regression.KNOWN``); these checks hold before and after the commit that adds the last one."""
import json
import subprocess

import pytest

import notebook_packaging as NP
from notebook_packaging import packaging as P
from selective_cascade import contract as K

REPO = K.BANK.parents[1]
LEGACY = {f"prototype/churn_pipeline/notebooks/{n}.ipynb" for n in ("BestRulesWins_GlassBox_Meta", "churn_distributions")}
PR48 = {f"prototype/bank_pipeline/research_logs/pr48/{n}.ipynb" for n in ("glass_stage2_development", "final_evidence")}


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode("utf-8")


@pytest.fixture(scope="module")
def notebooks():
    """Every notebook Git tracks or would add: the working tree of the patch, and the commit that follows it."""
    return sorted(p for p in git(REPO, "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.ipynb").split("\0") if p)


def test_every_notebook_has_an_accepted_execution_or_a_stated_reason(notebooks):
    man = NP.load_manifest()                                                     # validates the manifest itself
    assert PR48 | LEGACY < set(notebooks) and P.coverage_problems(man, notebooks) == []
    without = {n: s["reason"] for n, s in man["notebooks"].items() if s["current"] is None}
    assert set(without) == PR48 | LEGACY and all("no accepted execution" in r or "Commit 6 evidence archive" in r for r in without.values())
    for name, s in man["notebooks"].items():
        if s["current"]:
            e = man["executions"][s["current"]]
            assert e["notebook"] == name and (REPO / e["acceptance"]["record"]).is_file()


@pytest.mark.parametrize("name", sorted(PR48))
def test_a_notebook_without_an_execution_holds_no_output(name):
    nb = json.loads((REPO / name).read_text(encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and not any(c.get("outputs") or c.get("execution_count") for c in code)


def test_the_tool_stopped_on_the_commit_5_manifest_and_accepts_this_one(notebooks, tmp_path):
    """The packaging tool itself, on a small repository that tracks the same notebooks. With this manifest it gets past the
    listing and asks for the executed copies, which are kept outside the repository."""
    repo = tmp_path / "repo"
    for n in notebooks:
        (repo / n).parent.mkdir(parents=True, exist_ok=True)
        (repo / n).write_text("{}", encoding="utf-8")
    git(tmp_path, "init", "-q", str(repo))
    git(repo, "add", "-A")
    man = json.loads(P.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert P.inventory(man, repo, [])["coverage_problems"] == []
    problems = {}
    for name, drop in (("commit5", PR48), ("now", set())):
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(dict(man, notebooks={n: s for n, s in man["notebooks"].items() if n not in drop})), encoding="utf-8")
        with pytest.raises(P.PackagingError) as stop:
            P.build_project(path, repo, [], tmp_path / "out")
        problems[name] = stop.value.problems
    assert sorted(problems["commit5"]) == sorted(f"tracked notebook {n} is not listed in the manifest" for n in PR48)
    # what is left concerns the five accepted executions: four copies kept elsewhere and one blob of the real repository
    assert len(problems["now"]) == 5 and not any(n in p for p in problems["now"] for n in PR48)
    assert sum("not found in any --executed-dir" in p for p in problems["now"]) == 4
