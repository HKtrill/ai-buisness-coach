"""The preserved PR 47 producers: their node store against the stream seal, and full replays of the scoring requests.

Zero fits, read-only. Two gaps in what earlier checks covered are closed here:

* **Node store.** PR 47's node receipts are Git-ignored, so the preservation audit (which reads tracked records) reaches
  only the 48 output files that PR 47 Step 4B's plan names: the producers of the outer and full contexts. The ten pair
  contexts, which scored every fitting row, and the pools, blocks and locks were last authenticated when the stream seal
  was written. ``node_store`` follows the seal itself: it binds every node's receipt by content digest, and each receipt
  binds its output files by SHA-256.
* **Reproduction.** The seal rescored at most 200 rows per request after reload. ``replay_request`` scores every row of a
  request again with PR 47's own scoring path and comparison (``streams._rescore``, ``streams.fidelity``).

No label is read. Everything goes through PR 47's readers; no PR 47 file is modified."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from . import dependencies as D
from .dependencies import require

ARMS = ("glass", "opaque")


class Preserved:
    """The accepted PR 47 run through its own readers: the authenticated stream seal and archive, the recovery-aware node
    store and the training population. ``accepted`` False is for synthetic runs in tests only."""

    def __init__(self, root: Optional[Path] = None, run_id: str = D.PR47_RUN, *, population=None, accepted: bool = True):
        from corrected_cascade import execution as EX
        from corrected_cascade import recovery, streams
        from corrected_stage4 import step4a as S
        from feature_research import research_records as records
        self.root, self.run_id = Path(root or S.default_root()), run_id
        self.streams = streams.Streams(self.root, run_id)
        self.seal = self.streams.record
        if accepted:
            require((run_id, self.seal["content_sha256"], self.seal["archive"]["sha256"]) ==
                    (S.SEAL["run_id"], S.SEAL["content_sha256"], S.SEAL["npz_sha256"]),
                    "the PR 47 stream seal is not the accepted one")
        saved = records.read_run_record(run_id, "plan", root=self.root)
        recovered = recovery.read_plan(self.root, run_id)
        self.contracts = {**saved["contracts"], **(recovered["contracts"] if recovered else {})}
        self.store = recovery.RecoveryStore(self.root, run_id, recovered["authorized"] if recovered else ())
        self.pop = population if population is not None else EX.training_population()
        require(self.pop.identity == self.seal["plan"]["population"], "the population is not the one the seal was made on")

    def receipt(self, node: str) -> Dict[str, Any]:
        """The node's receipt after every output file matched it; the receipt must be the one the seal binds."""
        rec = self.store.verify(node, self.contracts[node])
        require(rec["content_sha256"] == self.seal["nodes"][node].get("receipt_sha256"),
                f"{node}: the receipt is not the one the stream seal binds")
        return rec

    def load(self, node: str, key: str):
        self.receipt(node)
        return self.store.load_object(node, key, self.contracts[node])

    def producers(self, context: str, arm: str) -> Tuple[Any, Any, Any]:
        """(Stage 1 stage, router, Stage 3 producer) of a context."""
        from corrected_cascade import graph as G
        one, two, three = G.REQUEST_PRODUCERS[arm]
        return (self.load(f"{context}.{one}", "stage"), self.load(f"{context}.{two}", "router"),
                self.load(f"{context}.{three}", "producer"))

    def requests(self, context: Optional[str] = None, arm: Optional[str] = None) -> List[str]:
        """The sealed scoring requests, by context and arm, in the seal's order."""
        return [n for n, s in self.seal["streams"].items() if s.get("usable")
                and (context is None or s["context"] == context) and (arm is None or s["arm"] == arm)]

    def request(self, name: str) -> Tuple[Dict[str, np.ndarray], Any]:
        """(stored columns, raw rows) of a request. The rows' block was never in the producers' fitting context."""
        from corrected_cascade import graph as G
        from corrected_cascade import streams
        table, s = self.streams.request(name), self.seal["streams"][name]
        require(s["block"] not in G.contexts_for(s["context"]).blocks,
                f"{name}: the scored block was in the producers' fitting context")
        X = self.pop.X.loc[table.index]
        where = self.pop.X.index.get_indexer(table.index)
        require(np.all(np.asarray(self.pop.fold)[where] == s["block"]), f"{name}: rows outside block {s['block']}")
        stored = {c: table[c].to_numpy() for c in streams.REQUEST_COLUMNS if c in table.columns}
        return stored, X


def node_store(p: Preserved) -> Dict[str, Any]:
    """Every node of the seal: its receipt (sidecar, content digest, the seal's binding) and its output files' bytes, with
    a manifest of the verified files (path below the PR 47 record root, SHA-256, size)."""
    kinds: Dict[str, Dict[str, int]] = defaultdict(lambda: dict(nodes=0, files=0, bytes=0))
    failing: Dict[str, str] = {}
    manifest: Dict[str, List[Any]] = {}
    for node, n in p.seal["nodes"].items():
        if n["state"] != "completed":
            failing[node] = f"the seal records it as {n['state']}"
            continue
        try:
            outputs = p.receipt(node)["outputs"]
        except Exception as exc:                                        # one bad node never hides another
            failing[node] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        k = kinds[n["kind"]]
        k["nodes"] += 1
        k["files"] += len(outputs)
        k["bytes"] += sum(int(v["bytes"]) for v in outputs.values())
        folder = p.store.node_dir(node).relative_to(p.root).as_posix() + "/outputs"
        manifest.update({f"{folder}/{v['file']}": [v["sha256"], int(v["bytes"])] for v in outputs.values()})
    total = {key: sum(k[key] for k in kinds.values()) for key in ("nodes", "files", "bytes")}
    return dict(run_id=p.run_id, seal_content_sha256=p.seal["content_sha256"], sealed_nodes=len(p.seal["nodes"]),
                verified=total, kinds={k: dict(v) for k, v in sorted(kinds.items())}, failing=failing, files=manifest)


def replay_request(p: Preserved, name: str, objects: Tuple[Any, Any, Any], stored: Mapping[str, np.ndarray], X
                   ) -> Dict[str, Any]:
    """Every scored row of a request through its three producers again. Scores must agree within PR 47's registered
    tolerance, routes and predictions exactly, flags exactly away from their cut."""
    from corrected_cascade import execution as EX
    from corrected_cascade import streams
    arm = p.seal["streams"][name]["arm"]
    stage, _, producer = objects
    with EX.worker_environment():
        again = streams._rescore(*objects, arm, X)
    out = streams.fidelity(stored, again, dict(stage1_flag=float(stage.optimal_threshold), stage3_flag=float(producer.cut)),
                           np.arange(len(X)))
    return dict(arm=arm, tolerance=streams.TOLERANCE, **out)
