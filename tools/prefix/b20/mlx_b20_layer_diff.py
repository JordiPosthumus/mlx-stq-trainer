"""Per-layer CPU-spec vs GPU-port diff of the boundary-20 producer (debug harness; reads only, writes --out).

For one row: run the CPU spec (the producer's exact path: dsv41 StqPrefixProducer + pair-major reader + MLX decode
swap, layer_major_step(batched=False)) layer by layer, and at each layer run the GPU port (prefix_layer_group) on
  tf    the CPU's own input state (teacher-forced: that layer's one-step error), and
  free  the GPU's own running state (free-running: what MlxPrefixProducer produces).
One JSON line per layer: h rel L2 (whole row and per sequence quarter), bit-equal fraction, pre, MoE top-6 rows that
differ, shared_kv / index keys, indexer selection overlap, candidates. At the end the CPU result is checked against
the stored CPU entry (bit-equal = the harness reproduces the producer). Memory: CPU + 2 GPU copies of the row state.

2026-11-27 (mini, pack 2.0, think16k 611 / 3828 tokens): tf errors 0.02-0.4% rel L2 per layer at every layer 0-19,
selection overlap 0.9997 at the index sources; free errors grow to 11-20% rel L2 per sequence quarter by layer 19 -
the same as the CPU spec's own response to a one-ulp perturbation after layer 0 (cpu_noise_control.py), i.e. no
port bug: the boundary-20 state is chaotic in bf16 rounding.

  tools/with_gpu_lock.sh layer-diff -- python tools/prefix/b20/mlx_b20_layer_diff.py --key lp000012 \
      --view <unpadded view> --cpu-root <view-r2> --data <think16k> --spec ~/kforge-prefix/spec --out ld.jsonl
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TREE = Path(__file__).resolve().parents[3]
ap = argparse.ArgumentParser()
ap.add_argument("--key", required=True)
ap.add_argument("--view", required=True, help="GPU view: unpadded aliases model-trunk-{L} / model-layer-{L}")
ap.add_argument("--cpu-root", required=True, help="the CPU producer's view (padded names only)")
ap.add_argument("--data", required=True, help="dir with rows.npz, sidecars/, entries/")
ap.add_argument("--spec", required=True)
ap.add_argument("--threads", type=int, default=12)
ap.add_argument("--layers", type=int, default=20)
ap.add_argument("--out", required=True)
ap.add_argument("--no-free", action="store_true")
a = ap.parse_args()

sys.path.insert(0, a.spec)
sys.path.insert(0, str(TREE / "src"))
sys.path.insert(0, str(TREE / "tools" / "prefix"))
sys.path.insert(0, str(TREE / "tools" / "prefix" / "b20"))
import torch  # noqa: E402

torch.set_num_threads(a.threads)
torch.set_grad_enabled(False)
import mlx.core as mx  # noqa: E402
from dsv41 import prefix_cuda as pc, prefix_stq  # noqa: E402
from dsv41.engram import dequant_rows  # noqa: E402
from exl3_mlx import stq  # noqa: E402
from exl3_mlx.prefix import engram_rows as er  # noqa: E402
from exl3_mlx.prefix.layers import PrefixWeights, prefix_layer_group  # noqa: E402
from exl3_mlx.prefix.producer import MlxPrefixProducer, engram_rows_for  # noqa: E402

root = Path(a.view)
config = json.loads((root / "config.json").read_text())["text_config"]
manifest = json.loads((root / "engram" / "engram-manifest.json").read_text())
token_map = er.load_token_map(root, config)
layout = er.layout_from_manifest(config, manifest)
msha = hashlib.sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
z = np.load(Path(a.data) / "rows.npz")
tok = z[f"row_{a.key}"].reshape(-1).astype(np.int64)
S = len(tok)
side = er.SidecarRows(Path(a.data) / "sidecars" / f"sidecar_{a.key}.npz", tok, token_map, config, layout, msha)

prefix_stq._sp.install()
import pair_major_swap  # noqa: E402

pm = pair_major_swap.install_for_root(a.cpu_root)
import mlx_decode_swap  # noqa: E402

swap = mlx_decode_swap.install("mlx")
prod = prefix_stq.StqPrefixProducer(Path(a.cpu_root), boundary=20, device="cpu")
gp = MlxPrefixProducer(str(root), config, globals_path=str(root / "model-globals.safetensors"),
                       engram_source=side, token_map=token_map, layout=layout, boundary=20)
hashes = er.hash_ids(tok.reshape(1, -1), token_map, config, layout)


def gather_cpu(layer):
    ids = np.asarray(hashes)[:, :, config["engram_layer_ids"].index(layer)]
    unique, inverse = np.unique(ids, return_inverse=True)
    value = dequant_rows(side.read_rows(layer, unique), torch.bfloat16)
    return value[torch.from_numpy(inverse.reshape(-1).astype(np.int64))].reshape(*ids.shape, 256)


def t2m(t):
    """torch -> mx, exact (bf16 via bits)."""
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return mx.array(t.view(torch.int16).numpy().view(np.uint16)).view(mx.bfloat16)
    return mx.array(t.numpy())


def m2n(m):
    """mx -> numpy fp32 (bf16 widened exactly)."""
    if m.dtype == mx.bfloat16:
        return (np.array(m.view(mx.uint16)).astype(np.uint32) << 16).view(np.float32)
    return np.array(m)


def t2n(t):
    t = t.contiguous()
    if t.dtype == torch.bfloat16:
        return (t.view(torch.int16).numpy().view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return t.numpy().astype(np.float32) if t.is_floating_point() else t.numpy()


def rel(a_, b_):
    a_, b_ = np.asarray(a_, np.float64), np.asarray(b_, np.float64)
    return float(np.linalg.norm(a_ - b_) / max(np.linalg.norm(b_), 1e-30))


def rel_by_pos(a_, b_, chunks=4):
    """rel L2 per sequence quarter (does the error grow along the sequence?)."""
    n = a_.shape[0]
    edges = np.linspace(0, n, chunks + 1).astype(int)
    return [round(rel(a_[e0:e1], b_[e0:e1]), 5) for e0, e1 in zip(edges[:-1], edges[1:])]


def cpu_to_gpu_state(st):
    h, pre, kv = st
    return (t2m(h[0]), t2m(pre[0]),
            {"shared_kv": t2m(kv[0][0]), "index_keys": t2m(kv[1][0]), "selected": t2m(kv[2][0]),
             "candidates": t2m(kv[3][0])})


def sel_overlap(sa, sb):
    """mean over queries of |set(a) & set(b)| / max(|a|,|b|) (ignoring -1)."""
    sa, sb = np.asarray(sa), np.asarray(sb)
    if sa.shape != sb.shape:
        return {"shape_a": list(sa.shape), "shape_b": list(sb.shape)}
    if sa.size == 0:
        return {"equal": True, "empty": True}
    eq = np.array_equal(sa, sb)
    if eq:
        return {"equal": True}
    diff = np.any(sa != sb, axis=-1)
    ov = np.ones(len(sa))  # identical rows (incl. rows with nothing visible) overlap fully
    for r in np.nonzero(diff)[0]:
        x, y = set(sa[r][sa[r] >= 0].tolist()), set(sb[r][sb[r] >= 0].tolist())
        ov[r] = len(x & y) / max(len(x), len(y), 1)
    return {"equal": False, "rows_diff": int(diff.sum()), "overlap_mean": float(ov.mean()),
            "overlap_min_differing_rows": float(ov[diff].min()), "first_diff_row": int(np.argmax(diff))}


out = open(a.out, "w")
cpu_state = prod.initial_state(tok)
h0, p0, st0 = gp.initial(tok)
# initial-state check (embedding)
init = {"layer": -1, "S": S, "h_embed_equal": bool(np.array_equal(m2n(h0), t2n(cpu_state[0][0]))),
        "pre_equal": bool(np.array_equal(m2n(p0), t2n(cpu_state[1][0])))}
print(json.dumps(init), flush=True)
out.write(json.dumps(init) + "\n")
free = (h0, p0, st0)
for i in range(a.layers):
    t0 = time.monotonic()
    # teacher-forced GPU input = the CPU's input state (exact copy)
    tf_h, tf_pre, tf_st = cpu_to_gpu_state(cpu_state)
    block = prod.build_layer(i)
    eng_c = [gather_cpu(i)] if i in config["engram_layer_ids"] else None
    cpu_state = pc.layer_major_step(block, [cpu_state], eng_c, device="cpu", state_device="cpu", bank=prod.bank,
                                    depth=prod.depth, consume=True, batched=False)[0]
    cpu_idx = block.moe.moe.gate.last.numpy().copy()
    del block
    prod.bank.discard()
    t1 = time.monotonic()
    W = PrefixWeights(str(root), i, config, gp.trunk_dec, gp.expert_dec)
    eng_g = engram_rows_for(side, i, hashes, config) if i in config["engram_layer_ids"] else None
    if eng_c is not None:
        eng_eq = bool(np.array_equal(m2n(eng_g), t2n(eng_c[0][0])))
    rows_h, rows_p, rows_s = [tf_h], [tf_pre], [tf_st]
    if not a.no_free:
        rows_h.append(free[0]); rows_p.append(free[1]); rows_s.append(free[2])
    hs, pres, idxs = prefix_layer_group(W, rows_h, rows_p, rows_s, None if eng_g is None else [eng_g] * len(rows_h))
    mx.eval(*hs, *pres)
    t2 = time.monotonic()
    ch, cp = t2n(cpu_state[0][0]), t2n(cpu_state[1][0])
    ckv = cpu_state[2]
    rec = {"layer": i, "t_cpu": round(t1 - t0, 1), "t_gpu": round(t2 - t1, 1)}
    if eng_c is not None:
        rec["engram_rows_equal"] = eng_eq
    for tag, r in (("tf", 0), ("free", 1)):
        if r >= len(hs):
            continue
        gh, gpre = m2n(hs[r]), m2n(pres[r])
        st = rows_s[r]
        rec[tag] = {
            "h_rel": round(rel(gh, ch), 6), "h_rel_by_quarter": rel_by_pos(gh, ch),
            "h_bit_equal_frac": round(float(np.mean(gh == ch)), 4),
            "pre_max_abs": float(np.abs(gpre - cp).max()), "pre_rel": round(rel(gpre, cp), 6),
            "moe_idx_rows_diff": int(np.sum(np.any(np.sort(np.array(idxs[r]), -1) != np.sort(cpu_idx, -1), -1))),
            "shared_kv_rel": (round(rel(m2n(st["shared_kv"]), t2n(ckv[0][0])), 6)
                              if tuple(st["shared_kv"].shape) == tuple(ckv[0][0].shape) and st["shared_kv"].size
                              else [list(st["shared_kv"].shape), list(ckv[0][0].shape)]),
            "index_keys_rel": (round(rel(m2n(st["index_keys"]), t2n(ckv[1][0])), 6)
                               if tuple(st["index_keys"].shape) == tuple(ckv[1][0].shape) and st["index_keys"].size
                               else [list(st["index_keys"].shape), list(ckv[1][0].shape)]),
            "selected": sel_overlap(np.array(st["selected"]), ckv[2][0].numpy()),
            "candidates_equal": bool(np.array_equal(np.array(st["candidates"]), ckv[3][0].numpy())),
        }
    print(json.dumps(rec), flush=True)
    out.write(json.dumps(rec) + "\n")
    out.flush()
    if not a.no_free:
        free = (hs[1], pres[1], rows_s[1])
    del W, hs, pres, idxs, rows_h, rows_p, rows_s, tf_h, tf_pre, tf_st
    mx.clear_cache()

# harness check: CPU result vs the stored CPU entry
if a.layers == 20:
    from exl3_mlx.prefix.writer import entry_name

    ed = Path(a.data) / "entries" / entry_name(tok)
    if (ed / "state.safetensors").exists():
        ent = mx.load(str(ed / "state.safetensors"))
        eh = m2n(ent["h"])[0]
        rec = {"layer": "entry", "cpu_vs_entry_h_equal": bool(np.array_equal(eh, t2n(cpu_state[0][0]))),
               "cpu_vs_entry_h_rel": rel(t2n(cpu_state[0][0]), eh),
               "cpu_vs_entry_pre_equal": bool(np.array_equal(np.array(ent["pre"])[0], t2n(cpu_state[1][0])))}
        if not a.no_free:
            rec["gpu_free_vs_entry_h_rel"] = rel(m2n(free[0]), eh)
            rec["gpu_free_vs_entry_pre_max"] = float(np.abs(m2n(free[1]) - np.array(ent["pre"])[0]).max())
        print(json.dumps(rec), flush=True)
        out.write(json.dumps(rec) + "\n")
out.close()
