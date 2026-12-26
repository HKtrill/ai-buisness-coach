"""The audit check on outputs shaped as the pinned tool writes them (the tool itself is external)."""
import copy
import hashlib
import json

import pytest

from selective_cascade import contract as K
from selective_cascade.closeout import audit_check as A
from selective_cascade.closeout.__main__ import main

NEW = "research_logs/pr48/c5_20261224_120000/operating_policies.json"


@pytest.fixture
def audit(tmp_path):
    """A complete, clean audit output and its printed summary, for a repository view with two records per PR."""
    old = [f"research_logs/{p}/c1_x/r{i}.json" for p in A.PRS for i in range(2)]
    seen = dict(untracked=[NEW], all=sorted(old + [NEW]))
    detail = {p: dict(records=2 + (p == "pr48"), unreadable=[], bindings=[dict(status="ok")] * 3,
                      archives=[dict(arrays=4, ok=4, mismatch=0, missing=0)]) for p in A.PRS}
    body = dict(kind=A.KIND, version=A.VERSION, head=A._git("rev-parse", "HEAD").strip(), repository=str(K.BANK.parents[1]),
                script_sha256=A.SHA256, clean=True, data=dict(status="ok"), detail=detail, summary={},
                untracked_records=[NEW], evidence_folders=[str(tmp_path)])

    def write(change=None, *, summarise=True, clean=None, printed=None):
        d = copy.deepcopy(body)
        if change:
            change(d)
        if summarise:
            d["summary"] = {p: A._tallies(x) for p, x in d["detail"].items()}
        d["clean"] = d["clean"] if clean is None else clean
        out, log = tmp_path / "audit.json", tmp_path / "audit.log"
        out.write_text(json.dumps(d, indent=1), encoding="utf-8")
        log.write_text(json.dumps(dict(sha256=printed or hashlib.sha256(out.read_bytes()).hexdigest(), clean=d["clean"])),
                       encoding="utf-8")
        return lambda: A.check(out, log, [tmp_path], records=seen)
    return write


def test_a_clean_audit(audit):
    got = audit()()
    assert got["status"] == "clean" and got["exceptions"] == [] and got["records"] == 13


def test_documented_exceptions_are_reported_and_are_not_a_failure(audit):
    def lose(d):
        d["detail"]["pr47"]["bindings"] = [dict(status="missing"), dict(status="mismatch"), dict(status="ok")]
        d["detail"]["pr45"]["archives"] = [dict(arrays=4, ok=1, mismatch=1, missing=2)]
        d["data"] = dict(status="mismatch")
    got = audit(lose, clean=False)()
    assert got["status"] == "exceptions" and got["exceptions"] == [
        "pr45: 2 archive arrays missing", "pr45: 1 archive arrays altered", "pr47: 1 files missing", "pr47: 1 files altered",
        "the CSV is mismatch"]


@pytest.mark.parametrize("change, options, reason", [
    (lambda d: d.update(script_sha256="0" * 64), {}, "another tool or version"),
    (lambda d: d.update(version="1.1.0"), {}, "another tool or version"),
    (lambda d: d.update(head="0" * 40), {}, "another commit"),
    (lambda d: d.update(repository="/elsewhere"), {}, "another repository"),
    (lambda d: d.update(evidence_folders=[]), {}, "other evidence folders"),
    (lambda d: d.pop("detail"), dict(summarise=False), "lacks \\['detail'\\]"),
    (lambda d: d["detail"].pop("pr44"), {}, "does not cover"),
    (lambda d: d["detail"]["pr46"].update(records=1), {}, "older than the current records"),
    (lambda d: d.update(untracked_records=[]), {}, "older than the current records"),
    (None, dict(printed="0" * 64), "stale or altered"),
    (None, dict(clean=False), "contradicts its findings"),
    (lambda d: d["detail"]["pr47"]["bindings"].append(dict(status="missing")), {}, "contradicts its findings")])
def test_an_output_that_cannot_be_relied_on_is_refused(audit, change, options, reason):
    with pytest.raises(K.ContractError, match=reason):
        audit(change, **options)()


def test_a_summary_that_does_not_follow_from_the_detail_is_refused(audit):
    def edit(d):
        d["summary"] = {p: A._tallies(x) for p, x in d["detail"].items()}
        d["summary"]["pr47"]["file_bindings"]["ok"] = 2
    with pytest.raises(K.ContractError, match="does not follow from its detail"):
        audit(edit, summarise=False)()


def test_missing_and_truncated_outputs_are_refused_by_the_command(audit, tmp_path, capsys):
    audit()
    out, log = tmp_path / "audit.json", tmp_path / "audit.log"
    out.write_bytes(out.read_bytes()[:-40])
    args = ["audit-check", "--output", str(out), "--log", str(log), "--evidence", str(tmp_path)]
    assert main(args) == 1 and "not complete JSON" in capsys.readouterr().err
    out.unlink()
    assert main(args) == 1 and "wrote no output" in capsys.readouterr().err


def test_the_record_list_is_what_git_sees():
    seen = A.visible()
    assert set(seen["untracked"]) <= set(seen["all"]) and "research_logs/pr48/c2_20261220_005121/plan.json" in seen["all"]
