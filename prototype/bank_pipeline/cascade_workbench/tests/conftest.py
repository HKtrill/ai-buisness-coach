"""The small sealed runs that several test modules reuse. PR 47's own code makes each of them once per session, in two to three minutes, or once
for all sessions that name the same folder in ``$CASCADE_WORKBENCH_SMALL_RUNS``."""
import sys

import pytest

from . import accepted, sealed


@pytest.fixture(scope="module", autouse=True)
def the_genuine_router_class():
    """Small rule searches exchange the router class of PR 47 in this process (``bench.scripted``, ``bench.narrow``). Every file of tests gives the genuine one
    back, so that the files can run in any order."""
    yield
    genuine = sys.modules.get("glass_pipeline.glass_router.pipeline")
    for name in ("glass_pipeline.glass_router.pipeline.crossfit", "stage2_crossfit.runner"):
        if genuine and name in sys.modules:
            sys.modules[name].GlassRouterPipeline = genuine.GlassRouterPipeline


@pytest.fixture(scope="session")
def opaque_run(tmp_path_factory):
    return sealed.made(tmp_path_factory.mktemp("opaque") / "store", "opaque")


@pytest.fixture(scope="session")
def glass_run(tmp_path_factory):
    return sealed.made(tmp_path_factory.mktemp("glass") / "store", "glass")


@pytest.fixture(scope="session")
def accepted_run(tmp_path_factory):
    """The run of all five folds and the full population that the OPAQUE notebook is executed on. It takes about ten minutes to make."""
    return accepted.made(tmp_path_factory.mktemp("accepted") / "store", "opaque")


@pytest.fixture(scope="session")
def accepted_glass_run(tmp_path_factory):
    """The same for the GLASS notebook, with genuine searches for rules. It takes about twelve minutes to make."""
    return accepted.made(tmp_path_factory.mktemp("accepted_glass") / "store", "glass")
