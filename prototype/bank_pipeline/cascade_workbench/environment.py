"""The reference environment, the environment of this process, and the boundary between two processes.

* ``reference`` is what the accepted PR 47 records say about the machine that made them. ``records/reference_environment.json`` and
  ``records/reference_constraints.txt`` publish it. Whatever is installed today is never written into them.
* ``current`` is this process. A setting counts as in effect only if it can be observed: numerical libraries read their thread caps
  when they load, and Python reads the hash seed when it starts. A variable that is set later is reported as set too late.
* ``worker_env`` holds the registered execution settings of PR 47 (``corrected_cascade.execution.WORKER_ENV``). ``run_worker`` starts
  a new Python process with them, because they cannot be applied to a running one.

Nothing here installs, removes or changes a package, and nothing sets a variable in this process."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from . import manifest as M

RECORDS = M.BANK / "cascade_workbench" / "records"
REFERENCE, CONSTRAINTS = RECORDS / "reference_environment.json", RECORDS / "reference_constraints.txt"
FORMAT = "pr49.reference_environment/1"
FIELDS = ("python", "os", "platform", "packages")
#: used by the scoring path, but no reference record states a version. The observation is evidence about a later check, not a pin
UNRECORDED = {"threadpoolctl": "applies the registered thread caps (corrected_cascade.execution.worker_environment). No reference record "
                               "states its version. The Windows check of 2026-12-26 found 3.7.0"}
#: imported by the repository and missing from requirements.txt. PR 50 declares them
UNDECLARED = ("nbclient", "nbformat", "threadpoolctl")


# =========================================================================== the recorded reference
def derive(sources) -> Dict[str, Any]:
    """The reference environment from the sealed records, which must all state the same one."""
    from corrected_cascade import execution as EX
    from feature_research.research_records import content_digest
    named = {"step3b_streams": sources.seal, "step4a_locks": sources.parents["step4a_locks"], "step4br_replay": sources.replay,
             **{f"step4b_{n}": r for n, r in sources.step4b.items()}, "step5b_evaluation": sources.parents["step5b_evaluation"]}
    stated = {n: {f: r["environment"][f] for f in FIELDS} for n, r in named.items()}
    first = stated["step3b_streams"]
    odd = sorted(n for n, e in stated.items() if e != first)
    M.require(not odd, f"the sealed records state different environments: {odd}")
    body = dict(format=FORMAT, **first, worker_environment=dict(EX.WORKER_ENV), recorded_by=[
        dict(record=f"{M.PR47}{r['run']['run_id']}/{n}.json", content_sha256=r["content_sha256"]) for n, r in sorted(named.items())],
        not_recorded=dict(UNRECORDED), undeclared=list(UNDECLARED),
        note="The environment that made the accepted PR 47 artifacts. Derived from their records, not from an installed environment.")
    body = json.loads(json.dumps(body, sort_keys=True))
    return dict(body, content_sha256=content_digest(body))


def constraints_text(ref: Mapping[str, Any]) -> str:
    lines = ["# The package versions that made the accepted PR 47 artifacts. Generated from their sealed records:",
             "#     python -m cascade_workbench environment --write",
             "# Provenance: reference_environment.json. Do not edit by hand.",
             "#",
             f"# Python {ref['python']}, {ref['platform']}. pip cannot constrain the interpreter: choose it yourself.",
             "# From the repository root, in a new environment:",
             "#     python -m pip install -r requirements.txt -c prototype/bank_pipeline/cascade_workbench/records/reference_constraints.txt",
             "# requirements.txt does not declare " + ", ".join(ref["undeclared"]) + ". PR 50 adds them. Until then, install them too:",
             "#     python -m pip install " + " ".join(ref["undeclared"]) + " -c <this file>",
             *(f"{name}=={version}" for name, version in sorted(ref["packages"].items())),
             *(f"# {name}: not pinned. It {why}." for name, why in sorted(ref["not_recorded"].items()))]
    return "\n".join(lines) + "\n"


def write(sources) -> Dict[str, Any]:
    ref = derive(sources)
    REFERENCE.write_text(json.dumps(ref, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    CONSTRAINTS.write_text(constraints_text(ref), encoding="utf-8", newline="\n")
    return ref


def reference() -> Dict[str, Any]:
    """The published reference environment, after checking its digest and that the constraints file states it."""
    from feature_research.research_records import content_digest
    try:
        ref = json.loads(REFERENCE.read_text(encoding="utf-8"))
        text = CONSTRAINTS.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        raise M.ManifestError(f"the reference environment is missing or unreadable: {exc}") from exc
    M.require(ref.get("format") == FORMAT and content_digest({k: v for k, v in ref.items() if k != "content_sha256"}) ==
              ref.get("content_sha256"), f"{REFERENCE.name} was altered")
    M.require(text == constraints_text(ref), f"{CONSTRAINTS.name} does not state {REFERENCE.name}")
    return ref


# =========================================================================== this process
def _version(name: str) -> Optional[str]:
    from importlib import metadata
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _pools() -> Optional[List[Dict[str, Any]]]:
    """The native thread pools of the libraries loaded so far, as they are configured now. None: it cannot be observed."""
    import numpy                                                         # noqa: F401  (its BLAS is the pool that matters)
    try:
        from threadpoolctl import threadpool_info
    except ImportError:
        return None
    return [{k: p.get(k) for k in ("user_api", "internal_api", "version", "num_threads")} for p in threadpool_info()]


def _parallel_jobs() -> Optional[int]:
    try:
        from joblib import effective_n_jobs
    except ImportError:
        return None
    return int(effective_n_jobs(-1))


def machine() -> str:
    """A digest that tells this machine from others. The identifier itself is never stored."""
    found = None
    if os.name == "nt":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                                winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
                found = winreg.QueryValueEx(key, "MachineGuid")[0]
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            text = subprocess.run(["ioreg", "-rd1", "-c", "IOPlatformExpertDevice"], capture_output=True, text=True, timeout=20).stdout
            found = next((line.split('"')[-2] for line in text.splitlines() if "IOPlatformUUID" in line), None)
        except (OSError, subprocess.SubprocessError, IndexError):
            pass
    else:
        for path in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                found = Path(path).read_text(encoding="ascii").strip() or None
            except OSError:
                continue
            if found:
                break
    return hashlib.sha256(f"cascade_workbench|{found or 'node:' + platform.node()}".encode("utf-8")).hexdigest()


def current() -> Dict[str, Any]:
    from corrected_cascade.execution import WORKER_ENV
    ref = reference()
    pools, jobs = _pools(), _parallel_jobs()
    return dict(
        python=platform.python_version(), implementation=platform.python_implementation(), os=platform.system(), platform=platform.platform(),
        architecture=platform.machine(), processor=platform.processor(), logical_cpus=os.cpu_count(), machine=machine(),
        packages={n: _version(n) for n in sorted((*ref["packages"], *ref["not_recorded"]))},
        settings=dict(
            requested={k: os.environ.get(k) for k in WORKER_ENV}, native_threads=None if pools is None else max(
                (int(p["num_threads"]) for p in pools), default=None), parallel_jobs=jobs, hash_seed_zero=sys.flags.hash_randomization == 0),
        thread_pools=pools)


def setting_problems(now: Mapping[str, Any]) -> List[str]:
    """Every registered execution setting that is not in effect in this process, and whether it was set too late."""
    from corrected_cascade.execution import WORKER_ENV
    s, out = now["settings"], []
    wrong = {k: s["requested"].get(k) for k, v in WORKER_ENV.items() if k != "PYTHONHASHSEED" and s["requested"].get(k) != v}
    out += [f"{k} is {'not set' if v is None else v}, registered {WORKER_ENV[k]}" for k, v in sorted(wrong.items())]
    if s["native_threads"] is None:
        out.append("the native thread pools cannot be observed: threadpoolctl is not installed")
    elif s["native_threads"] != 1:
        out.append(f"a loaded numerical library uses {s['native_threads']} threads" + (
            "" if wrong else ": its cap was set after the library had loaded"))
    if s["parallel_jobs"] != 1:
        out.append(f"joblib would run {s['parallel_jobs']} parallel jobs, registered 1")
    if not s["hash_seed_zero"]:
        late = s["requested"]["PYTHONHASHSEED"] == WORKER_ENV["PYTHONHASHSEED"]
        out.append("the hash seed is not 0" + (": PYTHONHASHSEED was set after Python had started" if late else ""))
    return out


def bound(now: Mapping[str, Any]) -> Dict[str, Any]:
    """What a gate result is bound to besides its execution settings and the machine."""
    return {k: now[k] for k in ("python", "implementation", "os", "platform", "architecture", "processor", "packages")}


def execution(now: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The registered settings with what was in effect in the process ``now`` describes, or with what has to be in effect."""
    from corrected_cascade.execution import WORKER_ENV
    s = now["settings"] if now else dict(native_threads=1, parallel_jobs=1, hash_seed_zero=True)
    return dict(registered=dict(WORKER_ENV), in_effect={k: s[k] for k in ("native_threads", "parallel_jobs", "hash_seed_zero")})


def differences(ref: Mapping[str, Any], now: Mapping[str, Any]) -> List[Dict[str, Any]]:
    out = [dict(item=f, reference=ref[f], here=now[f]) for f in ("python", "os", "platform") if ref[f] != now[f]]
    out += [dict(item=n, reference=v, here=now["packages"][n]) for n, v in sorted(ref["packages"].items()) if now["packages"][n] != v]
    return out + [dict(item=n, reference="not recorded, but required", here=None) for n in ref["not_recorded"] if now["packages"][n] is None]


def report(now: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """This process against the reference: what differs, which settings are in effect, and what follows from it."""
    ref, now = reference(), now or current()
    differ, settings = differences(ref, now), setting_problems(now)
    says = []
    if any(d["here"] is None for d in differ):
        says.append("A required package is missing: whatever needs it stops with an import error. Nothing is installed for you.")
    if differ:
        says.append("The exact contracts are known to hold only in the reference environment. The gate decides whether they hold here, "
                    "and its result counts for this environment alone. A refit is not expected to repeat the recorded values.")
    if settings:
        says.append("This process can inspect and diagnose. Reproduction and accepted evidence need the registered settings from the "
                    "start of the process: python -m cascade_workbench gate run starts such a worker.")
    return dict(reference={k: ref[k] for k in (*FIELDS, "worker_environment", "content_sha256")}, here=now, differences=differ,
                settings_not_in_effect=settings, consequences=says or ["This process has the reference versions and settings."])


def lines(r: Mapping[str, Any]) -> List[str]:
    now, s = r["here"], r["here"]["settings"]
    out = [f"Python {now['python']} on {now['platform']}, {now['logical_cpus']} logical CPUs",
           "packages: " + ", ".join(f"{n} {v or 'MISSING'}" for n, v in now["packages"].items()),
           f"in effect: {s['native_threads'] or 'unknown'} native thread(s), {s['parallel_jobs'] or 'unknown'} joblib job(s), hash seed "
           f"{'0' if s['hash_seed_zero'] else 'not 0'}"]
    out += [f"differs: {d['item']} is {d['here'] or 'missing'}, reference {d['reference']}" for d in r["differences"]]
    out += [f"not in effect: {p}" for p in r["settings_not_in_effect"]]
    return out + [f"=> {c}" for c in r["consequences"]]


# =========================================================================== the process boundary
def worker_env(base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """The environment of a new worker process: this one's, with the registered settings."""
    from corrected_cascade.execution import WORKER_ENV
    return {**(os.environ if base is None else base), **WORKER_ENV, "PYTHONIOENCODING": "utf-8"}


def run_worker(module: str, args: Sequence[str]) -> int:
    """``module.main(args)`` in a new Python process that starts with the registered settings. Its exit code."""
    code = f"import sys; from {module} import main; sys.exit(main(sys.argv[1:]))"
    return subprocess.run([sys.executable, "-u", "-c", code, *map(str, args)], cwd=M.BANK, env=worker_env()).returncode


def require_worker(now: Mapping[str, Any]) -> None:
    wrong = setting_problems(now)
    M.require(not wrong, "this process does not have the registered execution settings: " + "; ".join(wrong))
