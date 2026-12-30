"""The small sealed runs that several test modules reuse. PR 47's own code makes each of them once per session, in two to three minutes, or once
for all sessions that name the same folder in ``$CASCADE_WORKBENCH_SMALL_RUNS``."""
import pytest

from . import accepted, sealed


@pytest.fixture(scope="session")
def opaque_run(tmp_path_factory):
    return sealed.made(tmp_path_factory.mktemp("opaque") / "store", "opaque")


@pytest.fixture(scope="session")
def glass_run(tmp_path_factory):
    return sealed.made(tmp_path_factory.mktemp("glass") / "store", "glass")


@pytest.fixture(scope="session")
def accepted_run(tmp_path_factory):
    """The run of all five folds and the full population that the notebook is executed on. It takes about ten minutes to make."""
    return accepted.made(tmp_path_factory.mktemp("accepted") / "store")
