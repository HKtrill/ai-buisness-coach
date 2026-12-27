"""The fingerprints a resumed script compares, on a small repository."""
import os
import subprocess

import pytest

from selective_cascade import contract as K
from selective_cascade.closeout import inventory as I

FILES = {"research_logs/pr47/c3_x/nodes/a.npz": "stores audited", "research_logs/pr48/c2_x/arrays/x.npz": "stores audited",
         "research_logs/pr45/c4_x/landscape.npz": "audited", "models/run/m.joblib": "audited"}


@pytest.fixture
def world(tmp_path):
    bank, evidence = tmp_path / "bank", tmp_path / "evidence"
    for f in FILES:
        (bank / f).parent.mkdir(parents=True, exist_ok=True)
        (bank / f).write_bytes(b"evidence")
    evidence.mkdir()
    (evidence / "diagnostic.json").write_text("{}", encoding="utf-8")
    (bank / ".gitignore").write_text("*.npz\n*.joblib\n*_session.lock\n__pycache__/\n", encoding="utf-8")
    (bank / "new_module.py").write_text("A = 1\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=bank, check=True)
    return bank, evidence


def changed(world, act):
    bank, evidence = world
    a = I.take([evidence], bank)
    assert I.take([evidence], bank) == a
    act()
    b = I.take([evidence], bank)
    return {k for k in ("stores", "audited", "code") if a[k] != b[k]}


@pytest.mark.parametrize("name", FILES)
@pytest.mark.parametrize("how", ["touched", "removed", "resized"])
def test_a_store_file_that_was_touched_changes_what_reads_it(world, name, how):
    p = world[0] / name
    act = dict(touched=lambda: os.utime(p, (1, 1)), removed=p.unlink, resized=lambda: p.write_bytes(b"evidence!"))[how]
    assert changed(world, act) == set(FILES[name].split())


def test_a_new_store_file_changes_the_stores(world):
    assert changed(world, lambda: (world[0] / "research_logs/pr47/c3_x/b.npz").write_bytes(b"b")) == {"stores", "audited"}


def test_a_new_record_that_is_not_the_scripts_own_changes_the_stores(world):
    def act():
        (world[0] / "research_logs/pr48/step4a_registry").mkdir()
        (world[0] / "research_logs/pr48/step4a_registry/0022_new.json").write_text("{}", encoding="utf-8")
    assert changed(world, act) == {"stores", "audited"}


def test_an_evidence_file_changes_what_the_audit_reads(world):
    assert changed(world, lambda: (world[1] / "diagnostic.json").write_text("{ }", encoding="utf-8")) == {"audited"}


def test_untracked_code_and_package_versions_change_the_code(world, monkeypatch):
    p = world[0] / "new_module.py"
    assert changed(world, lambda: p.write_text("A = 2\n", encoding="utf-8")) == {"code"}
    from upstream_regeneration import records
    env = records.environment()
    other = dict(env, packages=dict(env["packages"], numpy="0.0"))
    assert changed(world, lambda: monkeypatch.setattr(records, "environment", lambda: other)) == {"code"}


def test_what_the_stages_themselves_write_changes_nothing(world):
    def act():
        (world[0] / "research_logs/pr48/c5_x").mkdir()
        (world[0] / "research_logs/pr48/c5_x/operating_policies.json").write_text("{}", encoding="utf-8")
        (world[0] / "research_logs/pr48/step5_operating_policies.md").write_text("x", encoding="utf-8")
        (world[0] / "research_logs/pr48/c6_x").mkdir()
        (world[0] / "research_logs/pr48/c6_x/final_validation.json").write_text("{}", encoding="utf-8")
        (world[0] / "research_logs/pr48/step6_final_validation.md").write_text("x", encoding="utf-8")
        (world[0] / "research_logs/pr48/_session.lock").write_text("1", encoding="utf-8")
        (world[0] / "__pycache__").mkdir()
        (world[0] / "__pycache__/x.npz").write_bytes(b"x")
    assert changed(world, act) == set()


def test_a_missing_evidence_folder_is_an_error(world):
    with pytest.raises(K.ContractError, match="does not exist"):
        I.take([world[1] / "nowhere"], world[0])
