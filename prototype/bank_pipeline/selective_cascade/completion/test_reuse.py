"""Taking over a finished fitting-side replay: only when it is the recorded result of the present code, seal and environment, and
its 15 contexts are the ones it was computed from. The earlier folder is never changed."""
import json

import numpy as np
import pytest

from selective_cascade import contract as K
from selective_cascade.completion import __main__ as M
from selective_cascade.completion import reuse
from selective_cascade.model_evidence import __main__ as ME


@pytest.fixture
def finished(tmp_path):
    """A replay folder as ``replay_all`` leaves it: a record and an archive for each context, and the result made from them."""
    from corrected_stage4 import step4a as S
    folder, rng = tmp_path / "earlier" / "fitting", np.random.default_rng(1)
    folder.mkdir(parents=True)
    identity, bodies = ME._identity(dict(content_sha256=S.SEAL["content_sha256"])), {}
    for i, c in enumerate(reuse.CONTEXTS):
        np.savez_compressed(folder / f"{c}.npz", rows=np.arange(5) + i)
        requests = {f"{c}.{arm}.score_b0": dict(arm=arm, rows=100 + i, passed=True, max_abs_diff=dict(stage3_raw=float(rng.random() * 1e-16)),
                                                mismatches=dict(stage2_decision=0)) for arm in ("glass", "opaque")}
        traces = {n: dict(request=n, passed=True, value=float(rng.random())) for n in requests if ".glass." in n}
        bodies[c] = ME._write(folder / f"{c}.json", dict(
            context=c, identity=identity, replay=requests, traces=traces, fits={}, seconds=round(10 + i / 3, 2),
            arrays=dict(file=f"{c}.npz", sha256=reuse._sha(folder / f"{c}.npz"), names=["rows"])))
    ran = [r for b in bodies.values() for r in b["replay"].values()]
    ME._write(folder / "replay.json", dict(
        kind="pr48_step4b_replay", identity=identity, contexts=len(bodies), fits={}, failed_requests=[], passed=True, replay=reuse._totals(ran),
        requests=sorted((r for b in bodies.values() for r in b["traces"].values()), key=lambda r: r["request"]),
        seconds=round(sum(b["seconds"] for b in bodies.values()), 1),
        archives={c: {k: b["arrays"][k] for k in ("file", "sha256")} for c, b in bodies.items()}))
    return folder


def _files(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_a_valid_replay_is_copied_and_every_context_then_counts_as_finished(finished, tmp_path, capsys):
    from corrected_stage4 import step4a as S
    before, new = _files(finished), tmp_path / "run" / "fitting"
    assert M.main(["reuse", "--from", str(finished), "--digest", reuse._sha(finished / "replay.json"), "--out", str(new)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["status"], out["contexts"], out["requests"], out["reasons"]) == ("reused", 15, 30, [])
    assert _files(finished) == before and _files(new) == {n: b for n, b in before.items() if n != "replay.json"}
    identity = ME._identity(dict(content_sha256=S.SEAL["content_sha256"]))
    assert all(ME._stored(new, c, identity) is not None for c in reuse.CONTEXTS)      # the command's own rule accepts each one
    with pytest.raises(K.ContractError, match="is not empty"):
        reuse.adopt(finished, reuse._sha(finished / "replay.json"), new)


def _edit(path, change):
    body = json.loads(path.read_text(encoding="utf-8"))
    change(body)
    path.write_text(json.dumps(body), encoding="utf-8")


@pytest.mark.parametrize("change, reason", [
    (lambda f: _edit(f / "replay.json", lambda b: b["identity"]["code"].update({"replay.py": "0" * 64})), "another code"),
    (lambda f: _edit(f / "replay.json", lambda b: b["identity"]["environment"]["packages"].update(numpy="1.0")), "another environment"),
    (lambda f: _edit(f / "replay.json", lambda b: b["identity"].update(seal_content_sha256="0" * 64)), "another seal_content_sha256"),
    (lambda f: _edit(f / "replay.json", lambda b: b.update(passed=False)), "it did not pass"),
    (lambda f: _edit(f / "replay.json", lambda b: b.update(failed_requests=["r"])), "it did not pass"),
    (lambda f: _edit(f / "replay.json", lambda b: b.update(fits=dict(ebm_fits=1))), "it recorded an estimator fit"),
    (lambda f: _edit(f / "replay.json", lambda b: b["archives"].pop("outer_3")), "it holds 14 of 15 contexts"),
    (lambda f: (f / "pair_1_2.npz").write_bytes(b"cut"), "context pair_1_2 is missing, altered"),
    (lambda f: (f / "outer_0.json").unlink(), "context outer_0 is missing, altered"),
    (lambda f: _edit(f / "outer_0.json", lambda b: b["replay"]["outer_0.opaque.score_b0"].update(rows=1)), "do not give its numbers"),
    (lambda f: _edit(f / "outer_0.json", lambda b: b["traces"]["outer_0.glass.score_b0"].update(value=2.)), "do not give its numbers"),
    (lambda f: _edit(f / "pair_0_1.json", lambda b: b.update(fits=dict(xgb_fits=1))), "do not give its numbers"),
    (lambda f: (f / "replay.json").unlink(), "is missing")])
def test_anything_else_is_not_reused_and_nothing_is_copied(finished, tmp_path, change, reason, capsys):
    change(finished)
    new, path = tmp_path / "new", finished / "replay.json"
    digest = reuse._sha(path) if path.exists() else "0" * 64                  # the digest agrees: only the content is wrong
    assert M.main(["reuse", "--from", str(finished), "--digest", digest, "--out", str(new)]) == 3
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "not reusable" and any(reason in r for r in out["reasons"]), out
    assert not new.exists()


def test_a_result_the_earlier_run_did_not_record_is_not_reused(finished, tmp_path):
    out = reuse.adopt(finished, "0" * 64, tmp_path / "new")
    assert out["status"] == "not reusable" and out["reasons"] == ["the result is not the file the earlier run recorded"]
