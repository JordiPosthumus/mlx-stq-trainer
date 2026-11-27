"""tools/r0_cachelimit.py: sets MLX's cache limit, then runs the target as __main__ with its own __file__ and argv,
unchanged (CPU, subprocess). The numerics proof (bitwise F1 through the wrapper) is a GPU run on the host."""
import json
import os
import subprocess
import sys
from pathlib import Path

TOOL = Path(__file__).resolve().parent.parent / "tools" / "r0_cachelimit.py"


def _run(tmp, env_val, args=("a", "--b", "c")):
    tgt = tmp / "target.py"
    tgt.write_text("import json, sys, mlx.core as mx\n"
                   "print('TARGET', json.dumps({'argv': sys.argv, 'file': __file__, 'name': __name__,"
                   " 'limit': mx.set_cache_limit(0)}))\n")
    env = dict(os.environ)
    if env_val is None:
        env.pop("R0_MLX_CACHE_LIMIT_GB", None)
    else:
        env["R0_MLX_CACHE_LIMIT_GB"] = env_val
    return subprocess.run([sys.executable, str(TOOL), str(tgt), *args], capture_output=True, text=True, env=env), tgt


def test_sets_limit_and_runs_target_unchanged(tmp_path):
    r, tgt = _run(tmp_path, "3")
    assert r.returncode == 0, r.stderr
    head = json.loads(r.stdout.splitlines()[0])["r0_cachelimit"]
    assert head["limit_bytes"] == 3 << 30 and head["target"] == str(tgt)
    t = json.loads(next(x for x in r.stdout.splitlines() if x.startswith("TARGET"))[len("TARGET "):])
    assert t["argv"] == [str(tgt), "a", "--b", "c"] and t["file"] == str(tgt) and t["name"] == "__main__"
    assert t["limit"] == 3 << 30  # set_cache_limit returns the previous limit: the wrapper's value was in force


def test_refuses_without_a_valid_limit(tmp_path):
    for bad in (None, "", "4.5", "-1", "four"):
        r, _ = _run(tmp_path, bad)
        assert r.returncode != 0 and "R0_MLX_CACHE_LIMIT_GB" in (r.stderr + r.stdout)


def test_target_exit_code_propagates(tmp_path):
    tgt = tmp_path / "fail.py"
    tgt.write_text("import sys\nsys.exit('stopped: guard')\n")
    r = subprocess.run([sys.executable, str(TOOL), str(tgt)], capture_output=True, text=True,
                       env=dict(os.environ, R0_MLX_CACHE_LIMIT_GB="2"))
    assert r.returncode == 1 and "stopped: guard" in r.stderr
