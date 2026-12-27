"""PR 48 Commit 4, Step 4A: the iteration-1 correction runners, G-1 (GLASS) and A0-L (OPAQUE).

Each runner is called by workflow stage 8 (``selective_cascade.step4a``) after it is sealed as its arm's
``correction_implementation`` record (``python -m selective_cascade.step4a implement``), which itself needs the arm's
sealed hypothesis record. The runners are Commit 4 modules, governed by amendment 1.1.0.

They form a subpackage on purpose. The methodology record (registry record 1) seals the isolation test that lists
the package's top-level modules (``test_amendment.test_no_existing_module_is_redirected_to_the_amendment``), so a new
top-level module would change the outcome of a sealed test. Nothing here modifies a Commit 1-3 module, a module
under the PR 47 code roots (``corrected_cascade.graph.CODE_ROOTS``) or a sealed Step 4A file.

* ``runs``: the variant registrations at their pinned digests, the correction-run root and duplicate-run guard, the
  iteration-outcome record and the descriptive helpers both arms share.
* ``glass_g1``: G-1, a GLASS-A0 variant whose positive filter's level grid starts at 1 thousandth.
* ``opaque_a0l``: A0-L, OPAQUE-A0 with the subscriber-leakage-rate cap made non-binding and a full nested refit."""
