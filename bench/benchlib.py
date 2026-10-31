"""Benchmark bookkeeping (PLAN v2 §6, LEARNINGS P12): every result file is written by the script and records host,
time, git sha, MLX version, load1 before/after, thermal state, AC power and other GPU users, so contended numbers can
be told apart from quiet ones."""
from __future__ import annotations

import json
import os
import platform
import socket
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx

GPU_USERS = ("llama-server", "sushi", "mlx-serve", "ollama", "mlx_lm")


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # recorded, never fatal
        return f"ERR {e!r}"


def load1() -> float:
    return float(os.getloadavg()[0])


def gpu_users() -> list[str]:
    out = []
    for name in GPU_USERS:
        r = _sh(["pgrep", "-fl", name])
        if r and not r.startswith("ERR"):
            out += [ln[:160] for ln in r.splitlines() if "pgrep" not in ln]
    return out


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def provenance(tree: Path) -> dict:
    """git sha (Studio) or the BUILD_STAMP written by tools/sync_to_host.sh (remote Macs), plus sha256 of the running
    script and of every src module (all src/exl3_mlx/*.py); dirty counts include untracked files. Refuses to run without either (results must be tied to code)."""
    import sys
    git = _sh(["git", "-C", str(tree), "rev-parse", "--short", "HEAD"])
    stamp = None
    if not git or git.startswith("ERR") or "fatal" in git:
        sp = Path(tree) / "BUILD_STAMP.json"
        if not sp.exists():
            raise RuntimeError("no git checkout and no BUILD_STAMP.json: sync with tools/sync_to_host.sh")
        stamp = json.loads(sp.read_text())
        git = stamp["git"]
        dirty = stamp.get("dirty_files", -1)
    else:
        dirty = len([ln for ln in _sh(["git", "-C", str(tree), "status", "--porcelain"]).splitlines() if ln.strip()])
    script = Path(sys.argv[0]).resolve()
    return {"git": git, "dirty_files": dirty, "build_stamp": stamp,
            "script": str(script.name), "script_sha256": _sha256(script) if script.exists() else None,
            "src_sha256": {p.name: _sha256(p) for p in sorted((Path(tree) / "src" / "exl3_mlx").glob("*.py"))}}


def environment(tree: Path) -> dict:
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return {**provenance(tree),
        "host": socket.gethostname(), "chip": _sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "device": {k: info.get(k) for k in ("device_name", "architecture", "max_recommended_working_set_size",
                                             "memory_size")},
        "mlx": mx.__version__, "python": platform.python_version(),
        "os_build": _sh(["sw_vers", "-buildVersion"]), "os_version": _sh(["sw_vers", "-productVersion"]),
        "MLX_METAL_GPU_ARCH": os.environ.get("MLX_METAL_GPU_ARCH"), "load1": load1(),
        "thermal": _sh(["pmset", "-g", "therm"]), "power": _sh(["pmset", "-g", "batt"]).splitlines()[:1],
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }


def timed(fn, *, warmup=2, reps=7):
    """Median/min/max seconds of fn() (fn must mx.eval its result), plus load1 around the reps."""
    for _ in range(warmup):
        fn()
    l0, ts = load1(), []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return {"median_s": statistics.median(ts), "min_s": min(ts), "max_s": max(ts), "reps": reps,
            "load1_before": l0, "load1_after": load1()}


def write(path: Path, env: dict, results: dict):
    env = dict(env, finished=time.strftime("%Y-%m-%d %H:%M:%S %Z"), load1_end=load1(), gpu_users_end=gpu_users())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"env": env, "results": results}, indent=1))
    return path
