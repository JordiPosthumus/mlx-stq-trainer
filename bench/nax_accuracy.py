"""NAX vs non-NAX matmul accuracy against float64 (P1B N1: provenance + the paths that matter).

Run twice on an M5-family host, with and without MLX_METAL_GPU_ARCH=applegpu_g16s (the arch is fixed at MLX import),
under the host gpu-lock:
  python bench/nax_accuracy.py --pack <dir with model-layer-36 + config> --entry <state.safetensors> --out <json>
Cases: plain GEMMs (fp32 and bf16: gemm, gemv, small M, tall, batched), the STQ path (stq_base = Hadamard + fp32 GEMM
on a real L36 routed bank, real-magnitude rows from a 3090 entry), and the sparse core's batched q @ keys^T (M=128
query chunk, 64 heads, 640 keys, D=512). Reference: float64 numpy on the same (already rounded) inputs."""
import argparse
import math
import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "bench"))
import benchlib  # noqa: E402
from exl3_mlx import stq  # noqa: E402
from exl3_mlx.stq_linear import stq_base  # noqa: E402


def err(c, ref):
    c = np.asarray(c, np.float64)
    return {"max_rel": float(np.abs(c - ref).max() / np.abs(ref).max()),
            "rel_l2": float(np.linalg.norm(c - ref) / np.linalg.norm(ref))}


def had64(x):
    h = np.ones((1, 1))
    for _ in range(7):
        h = np.block([[h, h], [h, -h]])
    h = h / math.sqrt(128)
    s = x.shape
    return (x.reshape(*s[:-1], s[-1] // 128, 128) @ h).reshape(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = benchlib.environment(TREE)
    env.update(MLX_METAL_GPU_ARCH=os.environ.get("MLX_METAL_GPU_ARCH"), arch=mx.device_info().get("architecture"),
               gpu_users_start=benchlib.gpu_users())
    rng = np.random.default_rng(0)
    res = {}
    shapes = {"gemm_512x2048x1024": ((512, 2048), (2048, 1024)), "gemv_1x5120x2304": ((1, 5120), (5120, 2304)),
              "small_M_8x5120x2304": ((8, 5120), (5120, 2304)), "tall_4096x1280x4096": ((4096, 1280), (1280, 4096)),
              "batched_8x256x512x512": ((8, 256, 512), (8, 512, 512))}
    for name, (sa, sb) in shapes.items():
        x, y = rng.standard_normal(sa).astype(np.float32), rng.standard_normal(sb).astype(np.float32)
        for dt, tag in ((mx.float32, "fp32"), (mx.bfloat16, "bf16")):
            A, B = mx.array(x).astype(dt), mx.array(y).astype(dt)
            ref = np.array(A.astype(mx.float32), np.float64) @ np.array(B.astype(mx.float32), np.float64)
            res[f"{name}_{tag}"] = err((A @ B).astype(mx.float32), ref)
    # STQ path: real L36 routed gate bank 0 of group 0, real-magnitude rows (first 512 tokens of an entry's h stream 0)
    pack = Path(a.pack)
    dec = stq.quant_from_config(str(pack / "config.json"), "expert_quant")
    tr, su, sv = stq.read_stq_linear(str(pack / "model-layer-36.safetensors"),
                                     "model.layers.36.mlp.switch_mlp.gate_proj.g0", 0)
    m = stq.decode(mx.array(tr), dec)
    st = mx.load(a.entry)
    xr = st["h"][0, :512, 0].astype(mx.float32)  # bf16 values, real magnitudes (massive channels included)
    y = stq_base(xr, m, mx.array(su.astype(np.float32)), mx.array(sv.astype(np.float32)))
    x64 = np.array(xr, np.float64)
    m64 = np.array(m.astype(mx.float32), np.float64)
    ref = had64(had64(x64 * su.astype(np.float64)) @ m64) * sv.astype(np.float64)
    res["stq_path_L36_gate_real_rows_fp32"] = err(y, ref)
    res["stq_path_absmax_input"] = float(np.abs(x64).max())
    # sparse-core batched matmul: q [128, 64, 512] @ keys^T [128, 512, 640]
    q = rng.standard_normal((128, 64, 512)).astype(np.float32)
    kk = rng.standard_normal((128, 640, 512)).astype(np.float32)
    ref = np.einsum("qhd,qkd->qhk", q.astype(np.float64), kk.astype(np.float64))
    res["core_batched_q_keysT_fp32"] = err(mx.array(q) @ mx.array(kk).transpose(0, 2, 1), ref)
    print(benchlib.write(Path(a.out), env, res))


if __name__ == "__main__":
    main()
