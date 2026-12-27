"""Synthetic tests of the PR 48 Step 4A local registration (selective_cascade.registry). Every test works in a
temporary folder with a fixed Git function; nothing in the repository is written."""
import hashlib
import json

import numpy as np
import pytest

from selective_cascade import registry as R

GIT = dict(head="a" * 40, branch="test", staged_diff_sha256="0" * 64, unstaged_diff_sha256="0" * 64,
           status_sha256="0" * 64)


def clock_from(times):
    it = iter(times)
    return lambda: next(it)


@pytest.fixture
def bank(tmp_path):
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "a.py").write_bytes(b"A = 1\n")
    (tmp_path / "code" / "b.py").write_text("B = 1\n")
    (tmp_path / "docs.md").write_text("notes\n")
    return tmp_path


def make(bank, **kw):
    return R.Registry(bank / "reg", bank=bank, git=lambda _: dict(GIT), **kw)


def full_chain(reg):
    reg.register("methodology", None, dict(x=1), inputs=["code/a.py"])
    reg.register("comparator_implementation", None, dict(x=2), inputs=["code/b.py"])
    for arm in ("glass", "opaque"):
        reg.register("comparator_locks", arm, dict(arm=arm), arrays={"a": np.arange(5)})
    return reg


def test_records_chain_verify_and_list(bank):
    reg = full_chain(make(bank))
    chain = reg.verify()
    assert [r["seq"] for r in chain.records] == [1, 2, 3, 4]
    assert chain.records[1]["previous"] == chain.records[0]["content_sha256"]
    assert chain.records[0]["inputs"] == {"code/a.py": R.file_sha256_lf(bank / "code" / "a.py")}
    assert chain.find("comparator_locks", "opaque")["body"] == dict(arm="opaque")
    assert chain.records[2]["requires"][0]["kind"] == "comparator_implementation"
    assert len({r["id"] for r in chain.records}) == 4
    assert R.main(["--root", str(reg.root), "--verify"]) == 1          # the real bank does not hold code/a.py
    assert reg.load_arrays(chain.records[2])["a"].tolist() == [0, 1, 2, 3, 4]


def test_write_once_refuses_a_second_record_and_any_overwrite(bank):
    reg = full_chain(make(bank))
    with pytest.raises(R.RegistryError, match="already registered"):
        reg.register("comparator_locks", "glass", dict(arm="again"))
    with pytest.raises(R.RegistryError, match="written once"):
        R._create_exclusive(reg.root / "0001_methodology.json", b"{}")
    assert len(reg.verify().records) == 4


def test_order_and_dependencies_are_enforced(bank):
    reg = make(bank)
    with pytest.raises(R.RegistryError, match="no methodology"):
        reg.register("comparator_implementation", None, {})
    reg.register("methodology", None, {})
    with pytest.raises(R.RegistryError, match="requires comparator_locks:glass"):
        reg.register("hypothesis", "glass.iteration1", {})
    with pytest.raises(R.RegistryError, match="scope"):
        reg.register("hypothesis", "glass.iteration3", {})
    with pytest.raises(R.RegistryError, match="unknown record kind"):
        reg.register("results", None, {})
    with pytest.raises(R.RegistryError, match="already registered"):
        reg.register("methodology", None, {})


def test_release_needs_both_hypotheses(bank):
    reg = full_chain(make(bank))
    reg.register("hypothesis", "glass.iteration1", dict(id="G-1"))
    with pytest.raises(R.RegistryError, match="hypothesis:opaque.iteration1"):
        reg.register("comparator_release", None, {})
    reg.register("hypothesis", "opaque.iteration1", dict(id="A0-L"))
    rec = reg.register("comparator_release", None, dict(exposure=dict(what="outer labels")))
    assert [d["kind"] for d in rec["requires"]] == ["comparator_locks", "comparator_locks", "hypothesis", "hypothesis"]
    nxt = reg.register("exposure", "later", dict(exposure=dict(what="x")))
    assert [e["kind"] for e in nxt["exposure"]["appended"]] == ["comparator_release"]


@pytest.mark.parametrize("tamper", ["body", "sidecar", "rename", "delete_middle", "noncanonical"])
def test_tampering_is_detected(bank, tamper):
    reg = full_chain(make(bank))
    p = reg.root / "0002_comparator_implementation.json"
    if tamper == "body":
        p.write_bytes(p.read_bytes().replace(b'"x": 2', b'"x": 3'))
    elif tamper == "sidecar":
        (reg.root / (p.name + ".sha256")).write_text("0" * 64 + "\n")
    elif tamper == "rename":
        p.rename(reg.root / "0002_comparator_locks__glass.json")
        (reg.root / (p.name + ".sha256")).rename(reg.root / "0002_comparator_locks__glass.json.sha256")
    elif tamper == "delete_middle":
        p.unlink()
        (reg.root / (p.name + ".sha256")).unlink()
    else:
        rec = json.loads(p.read_text())
        data = (json.dumps(rec) + "\n").encode()
        p.write_bytes(data)
        (reg.root / (p.name + ".sha256")).write_text(hashlib.sha256(data).hexdigest() + "\n")
    with pytest.raises(R.RegistryError):
        reg.verify()


def test_sealed_input_changes_are_unauthorised_but_additions_are_not(bank):
    reg = full_chain(make(bank))
    (bank / "docs.md").write_text("notes, edited\n")                 # not sealed: fine
    (bank / "code" / "c.py").write_text("C = 1\n")                  # a new file: fine
    reg.verify()
    (bank / "code" / "a.py").write_text("A = 2\n")
    with pytest.raises(R.RegistryError, match="unauthorised"):
        reg.verify()
    with pytest.raises(R.RegistryError, match="unauthorised"):
        reg.register("comparator_locks", "glass", {})
    (bank / "code" / "a.py").write_bytes(b"A = 1\r\n")                # CRLF checkout: LF digest unchanged
    reg.verify()


def test_only_a_correction_implementation_may_reseal_and_only_what_it_lists(bank):
    reg = full_chain(make(bank))
    reg.register("hypothesis", "glass.iteration1", dict(id="G-1"))
    (bank / "code" / "b.py").write_text("B = 2\n")
    with pytest.raises(R.RegistryError, match="unauthorised"):
        reg.register("correction_implementation", "glass.iteration1", dict(modifies=[]), inputs=["code/b.py"])
    with pytest.raises(R.RegistryError, match="unauthorised"):          # another kind may never re-seal
        reg.register("hypothesis", "glass.iteration2", dict(modifies=["code/b.py"]), inputs=["code/b.py"])
    rec = reg.register("correction_implementation", "glass.iteration1", dict(modifies=["code/b.py"], runner="m:f"),
                       inputs=["code/b.py"])
    assert reg.verify().sealed()["code/b.py"] == (R.file_sha256_lf(bank / "code" / "b.py"), rec["seq"])


def test_interrupted_write_is_completed_only_when_self_verifying(bank):
    reg = full_chain(make(bank))
    side = reg.root / "0004_comparator_locks__opaque.json.sha256"
    side.unlink()
    with pytest.raises(R.RegistryError, match="sidecar is missing"):
        reg.verify()
    assert reg.verify(repair=True).report["completed_sidecars"] == ["0004_comparator_locks__opaque.json"]
    (reg.root / ".0005_x.json.tmp-abc").write_bytes(b"partial")
    with pytest.raises(R.RegistryError, match="temporary file"):
        reg.verify()


def test_clock_must_not_run_backwards_and_ids_are_unique(bank):
    reg = make(bank, clock=clock_from(["2026-12-22T10:00:00+00:00", "2026-12-22T09:00:00+00:00"]))
    reg.register("methodology", None, {})
    with pytest.raises(R.RegistryError, match="clock"):
        reg.register("comparator_implementation", None, {})
    reg2 = make(bank, ids=lambda: "f" * 32)
    reg2.register("comparator_implementation", None, {})
    with pytest.raises(R.RegistryError, match="identity"):
        reg2.register("comparator_locks", "glass", {})
    assert len(reg2.verify().records) == 2                             # refused before anything was written


def test_arrays_are_bound_and_tamper_evident(bank):
    reg = full_chain(make(bank))
    rec = reg.verify().find("comparator_locks", "glass")
    path = reg.array_path(rec)
    data = bytearray(path.read_bytes())
    data[-30] ^= 1
    path.write_bytes(bytes(data))
    with pytest.raises(R.RegistryError):
        reg.load_arrays(rec)
    assert reg.verify().records                                        # the chain itself does not need local arrays


def test_record_format_and_digest_convention(bank):
    reg = full_chain(make(bank))
    rec = reg.verify().records[0]
    assert rec["format"] == R.FORMAT and rec["base"] == GIT
    assert rec["content_sha256"] == R.digest_of(rec)
    assert set(rec["software"]) == {"python", "platform", "packages"}
    assert R.parse((reg.root / "0001_methodology.json").read_bytes()) == rec
    with pytest.raises(R.RegistryError, match="duplicate JSON key"):
        R.parse(b'{"a": 1, "a": 2}')


def test_an_implementation_revision_may_reseal_implementation_files_only(bank):
    reg = full_chain(make(bank))
    (bank / "code" / "b.py").write_text("B = 2\n")                        # sealed by comparator_implementation
    rec = reg.register("implementation_revision", "r1", dict(modifies=["code/b.py"], reason="bug"),
                       inputs=["code/b.py"])
    assert reg.verify().sealed()["code/b.py"][1] == rec["seq"]
    (bank / "code" / "a.py").write_text("A = 2\n")                        # sealed by methodology: never revisable
    with pytest.raises(R.RegistryError, match="unauthorised|not registered"):
        reg.register("implementation_revision", "r2", dict(modifies=["code/a.py"], reason="x"), inputs=["code/a.py"])
    with pytest.raises(R.RegistryError, match="scope"):
        reg.register("implementation_revision", "rev", dict(modifies=[]))


def test_registry_records_are_byte_exact_in_git():
    """Records and sidecars are verified as raw bytes, so Git must never convert their line endings (a CRLF checkout
    of Commit 4 would break every sidecar): research_logs/.gitattributes marks them -text."""
    import shutil
    import subprocess
    from selective_cascade import contract as K
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    paths = [f"research_logs/pr48/{R.FOLDER}/0001_methodology.json",
             f"research_logs/pr48/{R.FOLDER}/0001_methodology.json.sha256"]
    out = subprocess.run(["git", "check-attr", "text", "--", *paths], cwd=str(K.BANK), capture_output=True, text=True)
    if out.returncode != 0:
        pytest.skip("not inside a Git work tree")
    assert out.stdout.count("text: unset") == 2, out.stdout
