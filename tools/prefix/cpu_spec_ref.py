"""CPU-spec reference runs for the MLX prefix builder (review M1b/M1c). Runs the SPEC itself (dsv41.prefix_stq's
StqPrefixProducer, device cpu, deterministic) — no MLX — over layers 0..35 for:

  U: layer_major_step(batched=False) over [R1, R1p, R2]  (per-sequence bit-identical to DecoderBlock.forward;
     R1p = R1 with ONE bf16 ulp added to one element of the initial streams)
  B: layer_major_step(batched=True)  over [R1, R2]        (the 3090's default grouped path)

After every layer it records, per pair: R1p vs R1 (chaos growth of a 1-ulp perturbation), B.R1 vs U.R1 and B.R2 vs
U.R2 (grouped vs per-sequence), with h/pre rel-L2 (mean/max per token), fraction of differing h elements, max |dh|,
kv0/kv1 agreement, router top-6 flips per token and indexer selection overlap; plus timings. It dumps U.R1's states
after `--dump-layers` (inputs/outputs for teacher-forced parity) with router scores/indices and indexer scores for
those layers, and at the end compares U.R1/U.R2 with the 3090's entries for the same rows (3-way reference).

Engram rows come from sidecars (exl3_mlx.prefix.engram_rows.SidecarRows: set-equality verified against hashes
recomputed here) dequantized by the SPEC's dequant_rows — the release tables are not on this host.

  python cpu_spec_ref.py --spec ~/kforge-prefix/spec --root VIEW --rows m1_rows.npz --sidecars DIR --out DIR \
      --entries DIR_WITH_3090_ENTRIES [--layers 0-35] [--dump-layers 0,1,2,3,19,20] [--threads 10]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def parse_layers(s):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--prefix-src", required=True, help="dir containing exl3_mlx/prefix/engram_rows.py")
    ap.add_argument("--root", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--sidecars", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--entries", default="")
    ap.add_argument("--layers", default="0-35")
    ap.add_argument("--dump-layers", default="0,1,2,3,19,20")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--perturb", default="1000,0,0", help="token,stream,feature of the 1-ulp perturbation (R1p)")
    a = ap.parse_args()

    sys.path.insert(0, os.path.expanduser(a.spec))
    sys.path.insert(0, os.path.expanduser(a.prefix_src))
    import torch
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    from safetensors.torch import save_file, load_file
    from dsv41 import prefix_cuda as pc, prefix_stq, sparse as sp_mod, moe as moe_mod
    from dsv41.engram import dequant_rows
    from exl3_mlx.prefix import engram_rows as er

    out = Path(os.path.expanduser(a.out))
    out.mkdir(parents=True, exist_ok=True)
    log_f = (out / "run.log").open("a")

    def free_ok(min_gb=16.0):
        st = os.statvfs(str(out))
        return st.f_bavail * st.f_frsize / 1e9 >= min_gb

    def log(msg):
        line = f"{time.strftime('%F %T')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    root = Path(os.path.expanduser(a.root))
    z = np.load(os.path.expanduser(a.rows))
    R1, R2 = z["R1"].reshape(-1), z["R2"].reshape(-1)
    config = json.loads((root / "config.json").read_text())["text_config"]
    manifest = json.loads((root / "engram" / "engram-manifest.json").read_text())
    token_map = er.load_token_map(root, config)
    layout = er.layout_from_manifest(config, manifest)
    msha = __import__("hashlib").sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
    side = {tag: er.SidecarRows(Path(os.path.expanduser(a.sidecars)) / f"sidecar_{tag}.npz", tok, token_map, config,
                                layout, msha) for tag, tok in (("R1", R1), ("R2", R2))}

    class SidecarEngrams:
        """Spec EngramBank surface (hashes / gather_for) over verified sidecars + the spec's dequant_rows."""
        def hashes(self, ids):
            return er.hash_ids(np.asarray(ids, dtype=np.int64).reshape(1, -1), token_map, config, layout)

        def gather_for(self, layer, hashes):
            ids = np.asarray(hashes)[:, :, config["engram_layer_ids"].index(layer)]
            key = "R1" if ids.shape[1] == len(R1) else "R2"
            unique, inverse = np.unique(ids, return_inverse=True)
            value = dequant_rows(side[key].read_rows(layer, unique), torch.bfloat16)
            return value[torch.from_numpy(inverse.reshape(-1).astype(np.int64))].reshape(*ids.shape, 256)

    prefix_stq._sp.install()
    prod = prefix_stq.StqPrefixProducer(root, boundary=36, device="cpu")
    prod._engrams = SidecarEngrams()
    log(f"producer up: compute {prod.compute_dtype}, activation {prod.activation_dtype}, threads {a.threads}, "
        f"torch {torch.__version__}, S R1={len(R1)} R2={len(R2)}")

    # --- recorders --------------------------------------------------------------------------------------------
    rec = {"on": False, "scores": False, "label": None, "gate": [], "index": []}
    # Record at DeepSeekGate.select: block.Layer wraps every gate in dsv41.block.TapedGate, whose __call__ calls the
    # INNER gate's scores()/select() and never DeepSeekGate.__call__ (patching __call__ recorded nothing; the M1c
    # router-flip counts were therefore absent). select(scores) is the routing decision itself (top-k of scores+bias).
    orig_gate_select = moe_mod.DeepSeekGate.select

    def gate_select(self, scores):
        idx = orig_gate_select(self, scores)
        if rec["on"]:
            rec["gate"].append((rec["label"], idx.detach().clone(),
                                scores.detach().clone() if rec["scores"] else None))
        return idx
    moe_mod.DeepSeekGate.select = gate_select
    orig_select = sp_mod.select_index_scores

    def select(scores, visible, **kw):
        res = orig_select(scores, visible, **kw)
        if rec["on"] and rec["scores"]:
            rec["index"].append((rec["label"], scores.detach().clone()))
        return res
    sp_mod.select_index_scores = select

    # --- initial states -----------------------------------------------------------------------------------------
    s1, s2 = prod.initial_state(R1), prod.initial_state(R2)
    t, st, ft = (int(v) for v in a.perturb.split(","))
    h1p = s1[0].clone()
    bits = h1p.view(torch.int16)
    bits[0, t, st, ft] += 1  # one bf16 ulp (same sign magnitude step)
    s1p = (h1p, s1[1].clone(), tuple(x.clone() for x in s1[2]))
    U = [s1, s1p, (s2[0].clone(), s2[1].clone(), tuple(x.clone() for x in s2[2]))]
    B = [(s1[0].clone(), s1[1].clone(), tuple(x.clone() for x in s1[2])),
         (s2[0].clone(), s2[1].clone(), tuple(x.clone() for x in s2[2]))]
    hashes = {"R1": prod.hashes(R1), "R2": prod.hashes(R2)}

    def rel(a_, b_):
        a32, b32 = a_.float(), b_.float()
        num = (a32 - b32).flatten(2).norm(dim=-1) if a32.ndim >= 3 else (a32 - b32).abs()
        den = b32.flatten(2).norm(dim=-1).clamp_min(1e-30) if b32.ndim >= 3 else b32.abs().clamp_min(1e-30)
        r = (num / den)
        return float(r.mean()), float(r.max())

    def compare(x, y, gx, gy):
        hx, hy = x[0], y[0]
        diff = (hx.view(torch.int16) != hy.view(torch.int16))
        m = {"h_frac_diff": float(diff.float().mean()), "h_max_abs": float((hx.float() - hy.float()).abs().max()),
             "h_rel_mean_max": rel(hx.reshape(1, hx.shape[1], -1), hy.reshape(1, hy.shape[1], -1)),
             "pre_rel_mean_max": rel(x[1].reshape(1, x[1].shape[1], -1), y[1].reshape(1, y[1].shape[1], -1))}
        for i, name in ((0, "kv0"), (1, "kv1")):
            a_, b_ = x[2][i], y[2][i]
            if a_.shape == b_.shape and a_.numel():
                m[f"{name}_frac_diff"] = float((a_.view(torch.int16) != b_.view(torch.int16)).float().mean())
        sa, sb = x[2][2], y[2][2]
        if sa.numel() and sa.shape == sb.shape:
            inter = 0
            for q in range(sa.shape[1]):
                A, Bv = set(sa[0, q].tolist()) - {-1}, set(sb[0, q].tolist()) - {-1}
                inter += len(A & Bv) / max(1, len(A | Bv))
            m["sel_jaccard_mean"] = inter / sa.shape[1]
        if gx is not None and gy is not None:
            same = (torch.sort(gx, dim=-1).values == torch.sort(gy, dim=-1).values).all(dim=-1)
            m["route_token_flip_frac"] = float((~same).float().mean())
        return m

    layers = parse_layers(a.layers)
    dumps = set(parse_layers(a.dump_layers))
    metrics_f = (out / "metrics.jsonl").open("a")
    for i in layers:
        t0 = time.monotonic()
        block = prod.build_layer(i)
        tb = time.monotonic() - t0
        rows_u = rows_b = None
        if i in config["engram_layer_ids"]:
            r1, r2 = prod.engram_rows(i, hashes["R1"]), prod.engram_rows(i, hashes["R2"])
            rows_u, rows_b = [r1, r1, r2], [r1, r2]
        rec.update(on=True, scores=i in dumps, label="U", gate=[], index=[])
        if i in dumps and not free_ok():
            log(f"layer {i}: SKIPPING dumps, FastExt below 16 GB free")
            dumps.discard(i)
        if i in dumps:  # dump U.R1's INPUT to this layer (for teacher-forced parity)
            save_file({"h": U[0][0].contiguous(), "pre": U[0][1].contiguous(),
                       **{f"kv{k}": U[0][2][k].contiguous() for k in range(4)}}, str(out / f"R1_in_L{i:02d}.safetensors"))
        t1 = time.monotonic()
        U = pc.layer_major_step(block, U, rows_u, device="cpu", state_device="cpu", bank=prod.bank, depth=prod.depth,
                                consume=True, batched=False)
        tu = time.monotonic() - t1
        gate_u = [g for g in rec["gate"]]
        index_u = [s for s in rec["index"]]
        rec.update(label="B", gate=[], index=[], scores=False)
        t2 = time.monotonic()
        B = pc.layer_major_step(block, B, rows_b, device="cpu", state_device="cpu", bank=prod.bank, depth=prod.depth,
                                consume=True, batched=True)
        tbt = time.monotonic() - t2
        gate_b = [g for g in rec["gate"]]
        rec["on"] = False
        del block
        prod.bank.discard()
        gu = [g[1] for g in gate_u]  # order: R1, R1p, R2
        gb = [g[1] for g in gate_b]  # order: R1, R2
        m = {"layer": i, "t_build": round(tb, 1), "t_unbatched": round(tu, 1), "t_batched": round(tbt, 1),
             "chaos_R1p_vs_R1": compare(U[1], U[0], gu[1] if len(gu) > 2 else None, gu[0] if gu else None),
             "batched_vs_unbatched_R1": compare(B[0], U[0], gb[0] if gb else None, gu[0] if gu else None),
             "batched_vs_unbatched_R2": compare(B[1], U[2], gb[1] if len(gb) > 1 else None,
                                                gu[2] if len(gu) > 2 else None)}
        metrics_f.write(json.dumps(m) + "\n")
        metrics_f.flush()
        try:
            import resource
            m["max_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, 2)  # bytes on macOS
        except Exception:
            pass
        log(f"layer {i}: rss_peak {m.get('max_rss_gb')} GB build {tb:.0f}s U {tu:.0f}s B {tbt:.0f}s | chaos h_frac {m['chaos_R1p_vs_R1']['h_frac_diff']:.4f} "
            f"rel {m['chaos_R1p_vs_R1']['h_rel_mean_max'][0]:.2e} | batched R1 h_frac "
            f"{m['batched_vs_unbatched_R1']['h_frac_diff']:.4f} rel {m['batched_vs_unbatched_R1']['h_rel_mean_max'][0]:.2e}")
        if i in dumps:
            payload = {"h": U[0][0].contiguous(), "pre": U[0][1].contiguous(),
                       **{f"kv{k}": U[0][2][k].contiguous() for k in range(4)}}
            if gate_u and gate_u[0][2] is not None:
                payload["gate_scores"] = gate_u[0][2].contiguous()
                payload["gate_indices"] = gate_u[0][1].contiguous()
            if index_u:  # the R1 query chunks come first in U (sequence order R1, R1p, R2)
                n_r1 = -(-len(R1) // 16)
                chunks = [s for _, s in index_u[:n_r1]]
                width = max(c.shape[-1] for c in chunks)
                payload["index_scores"] = torch.cat(
                    [torch.nn.functional.pad(c, (0, width - c.shape[-1]), value=float("-inf")) for c in chunks],
                    dim=1).contiguous()
            save_file(payload, str(out / f"R1_out_L{i:02d}.safetensors"))

    # --- 3-way: final states vs the 3090's entries --------------------------------------------------------------
    if a.entries:
        from dsv41.prefix import entry_name
        res = {}
        for tag, tok, mine in (("R1", R1, U[0]), ("R2", R2, U[2])):
            d = Path(os.path.expanduser(a.entries)) / entry_name(tok)
            if not (d / "state.safetensors").exists():
                continue
            e = load_file(str(d / "state.safetensors"))
            theirs = (e["h"], e["pre"], (e["kv0"], e["kv1"], e["kv2"], e["kv3"]))
            res[tag] = compare(mine, theirs, None, None)
            res[tag]["kv3_equal"] = bool(torch.equal(mine[2][3], e["kv3"]))
        (out / "threeway_vs_3090.json").write_text(json.dumps(res, indent=1))
        log(f"3-way vs 3090: {json.dumps(res)[:400]}")
    for tag, st_ in (("R1", U[0]), ("R2", U[2]), ("R1p", U[1])):
        save_file({"h": st_[0].contiguous(), "pre": st_[1].contiguous(),
                   **{f"kv{k}": st_[2][k].contiguous() for k in range(4)}}, str(out / f"final_U_{tag}.safetensors"))
    for tag, st_ in (("R1", B[0]), ("R2", B[1])):
        save_file({"h": st_[0].contiguous(), "pre": st_[1].contiguous(),
                   **{f"kv{k}": st_[2][k].contiguous() for k in range(4)}}, str(out / f"final_B_{tag}.safetensors"))
    log("done")


if __name__ == "__main__":
    main()
