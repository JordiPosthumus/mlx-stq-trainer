#!/usr/bin/env python3
"""Native official DeepSeek-V4.1-Flash-1017 MXFP4/MXFP8 boundary-20 prefix producer for Apple Silicon MLX.

Streams layers 0..19 one layer at a time via `qmm_moe.MXFP4PrefixWeights` (fused `mx.gather_qmm`),
reading embeddings from `embed.weight` (BF16), tiny Engram module weights from `engram_modules.safetensors`,
and per-row Engram embeddings from verified `mlx-stq-engram-sidecar-v1` `.npz` files.

Writes crash-safe, SHA-256 verified `exl3-frozen-prefix-disk-v1` boundary-20 entries readable
directly by `tools/loop_sft_gate.py` and `tools/loop_sft_train.py`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

TREE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TREE / "src"))

from exl3_mlx import qmm_moe  # noqa: E402
from exl3_mlx.prefix import engram_rows as er  # noqa: E402
from exl3_mlx.prefix.layers import prefix_layer_group  # noqa: E402
from exl3_mlx.prefix.producer import MlxPrefixProducer, dequant_rows_mlx, engram_rows_for  # noqa: E402
from exl3_mlx.prefix.writer import MlxPrefixWriter  # noqa: E402


def load_engram_modules(path: Path) -> dict[str, mx.array]:
    """Load `engram_modules.safetensors`, dequantizing any block-[32,32] FP8 wkv weight to bf16."""
    import struct

    with path.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        raw = {}
        raw_dt = {
            "F8_E4M3": np.uint8,
            "F8_E8M0": np.uint8,
            "BF16": np.uint16,
            "F16": np.float16,
            "F32": np.float32,
        }
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            o0, o1 = meta["data_offsets"]
            f.seek(base + o0)
            arr = np.frombuffer(f.read(o1 - o0), dtype=raw_dt[meta["dtype"]]).reshape(meta["shape"])
            raw[k] = (arr.copy(), meta["dtype"])
    out: dict[str, mx.array] = {}
    for k, (arr, dt) in raw.items():
        if k.endswith(".scale"):
            continue
        if k.endswith(".weight") and f"{k[:-7]}.scale" in raw:
            s_arr, _ = raw[f"{k[:-7]}.scale"]
            out[k] = qmm_moe.dequant_block_fp8(arr, s_arr, block=(32, 32), dtype=mx.bfloat16)
        elif dt == "BF16":
            out[k] = mx.array(arr).view(mx.bfloat16)
        else:
            out[k] = mx.array(arr.astype(np.float32))
    mx.eval(*out.values())
    return out


class BlobEngramSource:
    """Fast memory-mapped reader over deduplicated global-union `engram_L{lid}.bin` + `plan.json`."""

    def __init__(self, blob_dir: Path, plan_path: Path, config: dict):
        plan = json.loads(plan_path.read_text())
        self.identity = json.loads((blob_dir / "table_identity.json").read_text())
        self.layers = {}
        for lid in config["engram_layer_ids"]:
            ids = np.asarray(plan[str(lid)], dtype=np.int64)
            data = np.memmap(blob_dir / f"engram_L{lid}.bin", dtype=np.uint8, mode="r", shape=(len(ids), 264))
            self.layers[lid] = (ids, data)

    def read_rows(self, layer: int, unique: np.ndarray, workers: int = 1) -> np.ndarray:
        ids, data = self.layers[layer]
        pos = np.searchsorted(ids, unique)
        if np.any(pos >= len(ids)) or not np.array_equal(ids[np.minimum(pos, len(ids) - 1)], unique):
            raise ValueError(f"Requested Engram rows missing from blob for layer {layer}")
        return np.array(data[pos], copy=True)


def make_binding(model_dir: Path, cfg: dict, boundary: int) -> dict:
    idx_sha = hashlib.sha256((model_dir / "model.safetensors.index.json").read_bytes()).hexdigest()
    cfg_sha = hashlib.sha256((model_dir / "config.json").read_bytes()).hexdigest()
    return {
        "producer": "mlx-stq",
        "backend": "official-mxfp4-qmm",
        "boundary": int(boundary),
        "kv2": "empty-boundary20",
        "model_index_sha256": idx_sha,
        "config_sha256": cfg_sha,
        "hidden_size": int(cfg["hidden_size"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Dir with stock model-00001..00043 + config.json + index")
    ap.add_argument("--engram-modules", required=True, help="Path to engram_modules.safetensors")
    ap.add_argument("--token-map", required=True, help="Dir containing engram-token-map.u32 + .json + tokenizer.json")
    ap.add_argument("--sidecars", default=None, help="Dir containing sidecar_<key>.npz + manifest_sha.txt")
    ap.add_argument("--engram-blob", default=None, help="Dir containing engram_L{1,14}.bin + table_identity.json")
    ap.add_argument("--engram-plan", default=None, help="Path to plan.json matching --engram-blob")
    ap.add_argument("--rows", required=True, help="rows.npz from tools/loop_data_build.py")
    ap.add_argument("--keys", default=None, help="Optional keys.txt filter (e.g. clean keys after decontam)")
    ap.add_argument("--out", required=True, help="Output directory for exl3-frozen-prefix-disk-v1 entries")
    ap.add_argument("--group-tokens", type=int, default=8192, help="Max total tokens per layer-major group")
    ap.add_argument("--max-group-rows", type=int, default=8)
    ap.add_argument("--boundary", type=int, default=20)
    ap.add_argument("--start-floor-gb", type=float, default=40.0)
    ap.add_argument("--stop-floor-gb", type=float, default=25.0)
    ap.add_argument("--run-id", default="mxfp4-b20")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=16.0)
    ap.add_argument(
        "--stream-layers",
        action="store_true",
        help="Stream 1 prefix layer at a time (~8 GB) instead of pinning all 20 layers (~145 GB; auto on <220 GB Macs)",
    )
    a = ap.parse_args()

    mx.set_cache_limit(int(a.mlx_cache_limit_gb) << 30)
    model_dir = Path(a.model).expanduser()
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    cfg = raw_cfg.get("text_config", raw_cfg)
    token_map = er.load_token_map(Path(a.token_map).expanduser(), cfg)
    layout = er.hash_layout(cfg)
    blob_source = None
    sidecar_dir = None
    manifest_sha = None
    if a.engram_blob and a.engram_plan:
        blob_source = BlobEngramSource(Path(a.engram_blob).expanduser(), Path(a.engram_plan).expanduser(), cfg)
    elif a.sidecars:
        sidecar_dir = Path(a.sidecars).expanduser()
        manifest_sha = (sidecar_dir / "manifest_sha.txt").read_text().strip()
    else:
        raise SystemExit("Provide either --engram-blob + --engram-plan OR --sidecars")
    engram_mods = load_engram_modules(Path(a.engram_modules).expanduser())

    binding = make_binding(model_dir, cfg, a.boundary)
    writer = MlxPrefixWriter(
        a.out,
        binding,
        run_id=a.run_id,
        host_id=socket.gethostname(),
        start_floor_gb=a.start_floor_gb,
        stop_floor_gb=a.stop_floor_gb,
        allow_studio=True,
        producer="mlx-stq",
        producer_class="mlx-mxfp4-metal",
    )

    z = np.load(a.rows)
    if a.keys:
        want = [k.strip() for k in Path(a.keys).read_text().split() if k.strip()]
        row_items = [(k, np.asarray(z[f"row_{k}"], dtype=np.int64).reshape(-1)) for k in want if f"row_{k}" in z]
    else:
        row_items = [(f[4:] if f.startswith("row_") else f, np.asarray(z[f], dtype=np.int64).reshape(-1))
                     for f in sorted(z.files)]

    # Skip already-valid cached entries
    from exl3_mlx.prefix.writer import entry_name

    todo = []
    skipped = 0
    for k, toks in row_items:
        if writer._valid(writer.dir / entry_name(toks), toks):
            skipped += 1
        else:
            todo.append((k, toks))
    print(f"[b20] total={len(row_items)} skipped={skipped} todo={len(todo)}", flush=True)
    if not todo:
        print("[b20] all entries already cached!", flush=True)
        return

    # Load embed.weight once on CPU/unified memory
    st_idx = qmm_moe._SafetensorIndex(model_dir, max_cached_shards=2)
    embed_w = st_idx.read_bf16("embed.weight")
    mx.eval(embed_w)
    print(f"[b20] loaded embed.weight {embed_w.shape}", flush=True)

    # Form token-budgeted groups
    groups = []
    cur, cur_tok = [], 0
    for item in todo:
        n = len(item[1])
        if cur and (cur_tok + n > a.group_tokens or len(cur) >= a.max_group_rows):
            groups.append(cur)
            cur, cur_tok = [], 0
        cur.append(item)
        cur_tok += n
    if cur:
        groups.append(cur)

    # Auto-detect whether unified RAM holds all 20 prefix layers (~145 GB) or should stream 1 layer at a time
    ram_gb = mx.metal.device_info().get("memory_size", 512 << 30) / (1 << 30) if mx.metal.is_available() else 512.0
    stream_layers = bool(a.stream_layers or ram_gb < 220.0)
    prefix_weights = None
    if not stream_layers:
        t_load = time.perf_counter()
        print(f"[b20] loading layers 0..{a.boundary - 1} into unified RAM (~145 GB on {ram_gb:.0f} GB host)...", flush=True)
        prefix_weights = [
            qmm_moe.MXFP4PrefixWeights(st_idx, L, cfg, pin_gpu=True, engram_modules=engram_mods)
            for L in range(a.boundary)
        ]
        st_idx.close_all()
        print(f"[b20] all {a.boundary} prefix layers resident in {time.perf_counter() - t_load:.1f}s!", flush=True)
    else:
        print(f"[b20] streaming mode active ({ram_gb:.0f} GB RAM): loading 1 prefix layer (~8 GB) at a time.", flush=True)

    t_start = time.perf_counter()
    done_rows = 0
    done_toks = 0
    for gi, grp in enumerate(groups):
        tg0 = time.perf_counter()
        keys_g = [k for k, _ in grp]
        toks_g = [t for _, t in grp]
        g_toks = sum(len(t) for t in toks_g)
        sidecars = (
            [blob_source] * len(grp)
            if blob_source is not None
            else [
                er.SidecarRows(sidecar_dir / f"sidecar_{k}.npz", t, token_map, cfg, layout, manifest_sha)
                for k, t in grp
            ]
        )
        hashes = [er.hash_ids(t.reshape(1, -1), token_map, cfg, layout) for t in toks_g]
        hs, pres, sts = [], [], []
        for t in toks_g:
            emb = embed_w[mx.array(t.astype(np.int32))]
            s = emb.shape[0]
            h = mx.broadcast_to(emb[:, None, :], (s, cfg["hc_mult"], cfg["hidden_size"])) + mx.zeros(
                (s, cfg["hc_mult"], cfg["hidden_size"]), dtype=mx.bfloat16
            )
            pre = mx.broadcast_to(mx.eye(cfg["hc_mult"], dtype=mx.float32)[0], (s, cfg["hc_mult"])) + 0.0
            st = {
                "shared_kv": mx.zeros((0, cfg["head_dim"]), dtype=mx.bfloat16),
                "index_keys": mx.zeros((0, cfg["index_head_dim"]), dtype=mx.bfloat16),
                "selected": mx.zeros((s, 0), dtype=mx.int32),
                "candidates": mx.zeros((s, 0), dtype=mx.uint8),
            }
            mx.eval(h, pre)
            hs.append(h)
            pres.append(pre)
            sts.append(st)

        for L in range(a.boundary):
            W = (
                prefix_weights[L]
                if prefix_weights is not None
                else qmm_moe.MXFP4PrefixWeights(st_idx, L, cfg, pin_gpu=True, engram_modules=engram_mods)
            )
            eng = (
                [engram_rows_for(sidecars[r], L, hashes[r], cfg) for r in range(len(grp))]
                if W.engram
                else None
            )
            hs, pres, _ = prefix_layer_group(W, hs, pres, sts, eng)
            mx.eval(*hs, *pres)
            if prefix_weights is None:
                del W
                qmm_moe.clear_qmm_cache()
                mx.clear_cache()

        for r, (k, t) in enumerate(grp):
            state = MlxPrefixProducer.entry_state(hs[r], pres[r], sts[r])
            writer.put(
                t,
                state,
                group_rows=toks_g,
                engram_source=blob_source.identity if blob_source is not None else sidecars[r].receipt["tables"],
                numerics={"per_sequence": True, "backend": "mxfp4-metal"},
            )
        done_rows += len(grp)
        done_toks += g_toks
        mx.clear_cache()
        elapsed = time.perf_counter() - t_start
        rate = done_toks / max(elapsed, 1e-6)
        print(
            f"[b20] group {gi + 1}/{len(groups)}: {len(grp)} rows / {g_toks} tok in "
            f"{time.perf_counter() - tg0:.1f}s (total {done_rows}/{len(todo)} rows, {rate:.0f} tok/s)",
            flush=True,
        )
    print(f"[b20] DONE: {done_rows} rows ({done_toks} tok) in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
