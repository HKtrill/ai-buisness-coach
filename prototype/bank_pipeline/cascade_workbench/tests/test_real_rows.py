"""The first step of a run on real rows: the as-of features of one outer fold, made from the raw rows alone, against the digests that PR 47 recorded.

No stored model is needed for it, so it also runs on a fresh clone. The three builders get the rows that the fold may learn on, as in PR 47's training.
Whether the models on this computer give the accepted scores is the business of the reproduction gate and of the notebook."""
from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from cascade_workbench import contracts as C
from cascade_workbench import reference as R
from cascade_workbench import replay_steps as S

FOLD = 0


@pytest.fixture(scope="module")
def real():
    from corrected_cascade import registration, stage1
    trust = R._trust()
    pop, pool = R._population(trust), R._pool(trust, f"outer_{FOLD}")
    rule = stage1.stopping_split(registration.procedures()["stage1"]["mlp"])
    one = pool.stage1_engineer(stopping=rule)().fit(pool.X_fit, pool.y_fit).serving_builder
    two = pool.router_engineer().fit(pool.X_fit, pool.y_fit)
    three = pool.stage3_pipeline()().fit(pool.X_fit, pool.y_fit).serving_builder
    block = pop.X.loc[np.asarray(pop.fold) == FOLD]
    allowed = two.encode(block).eligible
    # What the feature step reads of a bundle. There is no network, no forest and no booster in it.
    bundle = dict(upstream=(NS(feature_state_=NS(serving_builder=one), transform_new_rows=one.transform), NS(engineer=two, bins_for_new_rows=two.transform),
                            NS(serving=NS(pipeline=three, engineer=three.transform, features=list(three.contract["features"])))))
    X = block.loc[allowed]
    arrays, views = S.features(bundle, X)
    recorded = {n.split(".", 2)[2]: v["sha256"] for n, v in trust.sources.step4b["outer"]["archive"]["arrays"].items() if n.startswith(f"opaque.fold{FOLD}.")}
    return NS(X=X, refused=block.index[~allowed].to_numpy(np.int64), arrays=arrays, views=views, recorded=recorded)


def test_the_same_rows_are_scored_and_refused_as_in_pr47(real):
    assert (len(real.X), len(real.refused)) == (6406, 184)
    assert C.digest(real.X.index.to_numpy(np.int64)) == real.recorded["rows"] and C.digest(real.refused) == real.recorded["refused"]


def test_the_history_and_the_features_of_stages_1_and_2_repeat_bit_by_bit(real):
    for name in ("features1", "features2", *(f"{n}{i}" for i in (1, 2, 3) for n in ("history", "fallback"))):
        assert C.digest(real.arrays[name]) == real.recorded[name], name


def test_the_features_of_stage_3_repeat_where_they_were_recorded(real):
    """Some of them use exponential functions, whose last digit depends on the mathematics library. PR 47 ran on Windows."""
    three = real.arrays["features3"]
    for i, name in enumerate(real.views[3].columns):
        if name in real.X:
            np.testing.assert_array_equal(three[:, i], real.X[name].to_numpy(float), err_msg=f"{name} is taken over as it is")
    assert three.shape == (6406, 13) and np.isfinite(three).all()
    if sys.platform != "win32":
        pytest.skip("the digest of these features was made on Windows")
    assert C.digest(three) == real.recorded["features3"]
