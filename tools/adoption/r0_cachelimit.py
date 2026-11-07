"""Launch wrapper (coordinator 2026-11-01): cap MLX's free-buffer cache, then run a PINNED script unchanged.

MLX keeps freed GPU buffers for reuse up to a cache limit that defaults to the memory limit (the recommended working
set: ~131 GB on the 128 GB M5 Max, ~19-22.5 GB on the 24 GB M5 Pros). With variable-length rows every row allocates
new sizes, the cache fills the machine, evicts the page cache (the expert banks get re-read) and swaps (round-0 main
run, 2026-11-01 01:2x: trainer MEM 117 GB vs 13.3 GB active). The limit only changes allocation reuse, not math; the
F1 identity smoke through this wrapper is the proof required before a judged run uses it.

  R0_MLX_CACHE_LIMIT_GB=4 python tools/r0_cachelimit.py <pinned tree>/tools/r0_train.py <r0_train args...>

The target runs as __main__ via runpy with its own path as __file__ (so its TREE/sys.path logic is unchanged) and with
sys.argv = [target, args...]. The limit and the target's sha256 are printed first, so the run log records them."""
import hashlib
import json
import os
import runpy
import sys

import mlx.core as mx


def main(argv):
    if len(argv) < 2:
        raise SystemExit("usage: R0_MLX_CACHE_LIMIT_GB=<int> r0_cachelimit.py <script.py> [args...]")
    raw = os.environ.get("R0_MLX_CACHE_LIMIT_GB", "")
    if not raw.isdigit():
        raise SystemExit(f"R0_MLX_CACHE_LIMIT_GB must be a non-negative integer (got {raw!r})")
    target = os.path.abspath(argv[1])
    limit = int(raw) << 30
    prev = mx.set_cache_limit(limit)
    print(json.dumps({"r0_cachelimit": {"limit_bytes": limit, "previous_limit_bytes": prev, "target": target,
                                        "target_sha256": hashlib.sha256(open(target, "rb").read()).hexdigest()}}),
          flush=True)
    sys.argv = [target] + list(argv[2:])
    runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv)
