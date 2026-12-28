"""The small sealed runs that several test modules reuse. PR 47's own code makes each of them once per session, in two to three minutes, or once
for all sessions that name the same folder in ``$CASCADE_WORKBENCH_SMALL_RUNS``."""
import pytest

from . import sealed


@pytest.fixture(scope="session")
def opaque_run(tmp_path_factory):
    return sealed.made(tmp_path_factory.mktemp("opaque") / "store", "opaque")


@pytest.fixture(scope="session")
def glass_run(tmp_path_factory):
    return sealed.made(tmp_path_factory.mktemp("glass") / "store", "glass")
