"""PR 48 Commit 6: what closes the pull request. Zero estimator fits; no new cut, rule, policy or label release.

* ``replay``: the development scoring path of every executed policy and reference, from the raw CSV rows through the
  preserved PR 47 producers and the PR 47 Stage 4 to each PR 48 decision stage, compared with the sealed outputs.
* ``reuse``: the finished fitting-side replay of an earlier run, taken over only while it is still valid.
* ``panel``: the system-level metrics still outstanding after Commit 5, through the functions that wrote the others.
* ``eligibility``: who qualifies for full training (nobody), and the PR 47 full-population artifacts that stay.
* ``comparison``: the downstream comparison amendment 1.2.0 (PR 45 Step 5C specification), registered for PR 51. It is
  not the PR 48 decision-contract amendment 1.2.0, which concerns R-1 only.
* ``exits``: every registered exit requirement of PR 48 against the record, the replay and the final audit.
* ``record``, ``report``, ``figures``: the write-once records, their Markdown and the figures of the evidence notebook.

It is a subpackage for the reason ``model_evidence`` is one, and it changes no sealed file, earlier record or module."""
from .. import contract as K


def require(ok, message: str) -> None:
    K.require(ok, f"completion: {message}")
