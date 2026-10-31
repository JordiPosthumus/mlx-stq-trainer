"""B1 kernel benchmark: STQ decode per real matrix shape and the frozen STQ linear fwd+bwd (fp32 and fp16 compute).
  python bench/bench_stq.py --pack <dir with model-layer-36.safetensors + model-trunk-36.safetensors + config.json>
                            --out bench/out/<host>-stq.json
Writes the result file itself (benchlib), with load1 / thermal / GPU users."""
import argparse
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
import benchlib  # noqa: E402
from exl3_mlx import stq  # noqa: E402
from exl3_mlx.stq_linear import stq_linear  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="312,1024,4096")
    a = ap.parse_args()
    pack = Path(a.pack)
    env = benchlib.environment(TREE)
    env["gpu_users_start"] = benchlib.gpu_users()
    exp_dec = stq.quant_from_config(str(pack / "config.json"), "expert_quant")
    trunk_dec = stq.quant_from_config(str(pack / "config.json"), "trunk_quant")
    lshard, tshard = str(pack / "model-layer-36.safetensors"), str(pack / "model-trunk-36.safetensors")
    sizes = stq.layer_group_sizes(lshard, 36)
    mats = {}
    for g in range(len(sizes)):
        for proj in ("gate_proj", "down_proj"):
            tr, su, sv = stq.read_stq_linear(lshard, f"model.layers.36.mlp.switch_mlp.{proj}.g{g}", 0)
            mats[f"routed_{proj}_g{g}_n{tr.shape[-1]}"] = (tr, su, sv, exp_dec)
    for base in ("wq_b", "wo_b", "wq_a"):
        tr, su, sv = stq.read_stq_linear(tshard, f"layers.36.attn.{base}", 0)
        mats[f"trunk_{base}_n{tr.shape[-1]}"] = (tr, su, sv, trunk_dec)
    res = {"decode": {}, "linear": {}}
    for name, (tr, su, sv, dec) in mats.items():
        p = mx.array(tr)
        r = benchlib.timed(lambda: mx.eval(stq.decode(p, dec)))
        r["shape"] = [tr.shape[0] * 16, tr.shape[1] * 16]
        r["gb_per_s_out"] = r["shape"][0] * r["shape"][1] * 2 / r["median_s"] / 1e9
        res["decode"][name] = r
    tr, su, sv, dec = mats[next(k for k in mats if k.startswith("routed_gate_proj"))]
    m = stq.decode(mx.array(tr), dec)
    suh, svh = mx.array(su), mx.array(sv)
    rng = np.random.default_rng(0)
    for rows in [int(x) for x in a.rows.split(",")]:
        for dt, tag in ((mx.float32, "f32"), (mx.float16, "f16")):
            x = mx.array(rng.standard_normal((rows, m.shape[0])).astype(np.float32)).astype(dt)
            g = mx.array(rng.standard_normal((rows, m.shape[1])).astype(np.float32)).astype(dt)
            fwd_bwd = mx.grad(lambda z: (stq_linear(z, m, suh, svh) * g).sum())
            r = benchlib.timed(lambda: mx.eval(fwd_bwd(x)))
            r["tflops_eff"] = 2 * 2 * rows * m.shape[0] * m.shape[1] / r["median_s"] / 1e12
            res["linear"][f"gate_fwd_bwd_{tag}_R{rows}"] = r
    print(benchlib.write(Path(a.out), env, res))


if __name__ == "__main__":
    main()
