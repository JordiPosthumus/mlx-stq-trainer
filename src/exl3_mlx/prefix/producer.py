"""MLX prefix producer: layers 0..b-1 (b = 36) for a GROUP of token rows, layer-major, per-row GEMMs, writing
exl3-frozen-prefix-disk-v1 entries (producer "mlx-stq") — Mac-trainer-only, training-only until the review's F1-F4
gates close. Layers 0..20 via prefix.layers (spec port), 21..35 via the trainer core's block.Layer (pinned).

Inputs per row: token ids (= the trainer's input_ids[:-1]); Engram rows from ReleaseTables / SushiContainer (proven
equal) or a verified sidecar. Embedding rows on the CPU stream (byte-exact vs the spec).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from exl3_mlx import stq
from exl3_mlx.block import Layer, LayerWeights  # pinned PROVISIONAL (owner's permission for layers 21-35)

from . import engram_rows as er
from .embed import EmbedTable
from .layers import PrefixWeights, prefix_layer_group

CORE_FROM = 21  # layers >= this use the trainer core's Layer (ratio-1 consumers incl. index sources 24/28/32)


def dequant_rows_mlx(records: np.ndarray) -> mx.array:
    if not mx.metal.is_available():
        return mx.array(er.dequant_records_np(records)).astype(mx.bfloat16)
    w = mx.array(np.ascontiguousarray(records[:, :256]).view(np.uint32))
    s = mx.array(np.ascontiguousarray(records[:, 256:]))
    return mx.dequantize(w, s, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)


def engram_rows_for(source, layer, hashes, config):
    """[S, 24, 256] bf16 rows for one row's hashes [1, S, L, 24] (spec gather: unique, dequant, inverse index)."""
    ids = np.asarray(hashes)[0, :, config["engram_layer_ids"].index(layer)]
    unique, inverse = np.unique(ids, return_inverse=True)
    vals = dequant_rows_mlx(source.read_rows(layer, unique))
    return mx.take(vals, mx.array(inverse.reshape(-1).astype(np.int32)), axis=0).reshape(*ids.shape, 256)


class MlxPrefixProducer:
    def __init__(self, mlx_view, config, *, globals_path, engram_source, token_map, layout, boundary=36):
        self.view, self.config, self.boundary = str(mlx_view), config, boundary
        cfgp = f"{self.view}/config.json"
        self.trunk_dec = stq.quant_from_config(cfgp, "trunk_quant")
        self.expert_dec = stq.quant_from_config(cfgp, "expert_quant")
        self.embed = EmbedTable(globals_path, config["hidden_size"])
        self.engram_source, self.token_map, self.layout = engram_source, token_map, layout
        self.layer_stats = []

    def initial(self, tokens):
        c = self.config
        emb = self.embed.rows(tokens)  # [S, hidden] bf16, CPU stream
        s = emb.shape[0]
        h = mx.broadcast_to(emb[:, None, :], (s, c["hc_mult"], c["hidden_size"])) + mx.zeros(
            (s, c["hc_mult"], c["hidden_size"]), dtype=mx.bfloat16)  # materialized copies
        pre = mx.broadcast_to(mx.eye(c["hc_mult"], dtype=mx.float32)[0], (s, c["hc_mult"])) + 0.0
        st = {"shared_kv": mx.zeros((0, c["head_dim"]), dtype=mx.bfloat16),
              "index_keys": mx.zeros((0, c["index_head_dim"]), dtype=mx.bfloat16),
              "selected": mx.zeros((s, 0), dtype=mx.int32), "candidates": mx.zeros((s, 0), dtype=mx.uint8)}
        mx.eval(h, pre)
        return h, pre, st

    def run(self, token_rows, *, layers=None, on_layer=None, log=print):
        c = self.config
        layers = list(range(self.boundary)) if layers is None else list(layers)
        rows = [np.asarray(t, dtype=np.int64).reshape(-1) for t in token_rows]
        init = [self.initial(t) for t in rows]
        hs, pres, sts = [x[0] for x in init], [x[1] for x in init], [x[2] for x in init]
        hashes = [er.hash_ids(t.reshape(1, -1), self.token_map, c, self.layout) for t in rows]
        tokens = sum(len(t) for t in rows)
        for i in layers:
            t0 = time.monotonic()
            if i < CORE_FROM:
                W = PrefixWeights(self.view, i, c, self.trunk_dec, self.expert_dec)
                eng = ([engram_rows_for(self.engram_source, i, hh, c) for hh in hashes]
                       if i in c["engram_layer_ids"] else None)
                hs, pres, idxs = prefix_layer_group(W, hs, pres, sts, eng)
            else:
                W = LayerWeights(self.view, i, c, self.trunk_dec, self.expert_dec)
                layer = Layer(W, scale=0.0)
                aq = mx.zeros((W.wq_a.m.shape[0], 1), dtype=mx.float32)
                bq = mx.zeros((1, W.wq_a.m.shape[1]), dtype=mx.float32)
                ao = mx.zeros((W.wo_b.m.shape[0], 1), dtype=mx.float32)
                bo = mx.zeros((1, W.wo_b.m.shape[1]), dtype=mx.float32)
                state = {k: [st[k] for st in sts] for k in ("shared_kv", "index_keys", "candidates", "selected")}
                hs, pres, store = layer.forward(hs, pres, (aq, bq, ao, bo), state)
                for r, st in enumerate(sts):
                    st["selected"] = state["selected"][r]
                idxs = store["idx"]
                del store
            mx.eval(*hs, *pres)
            dt = time.monotonic() - t0
            rec = {"layer": i, "seconds": round(dt, 2), "rows": len(rows), "tokens": tokens}
            self.layer_stats.append(rec)
            log(f"layer {i}: {dt:.1f}s ({len(rows)} rows / {tokens} tokens)")
            if on_layer is not None:
                on_layer(i, hs, pres, sts, idxs)
            del W
            mx.clear_cache()
        return hs, pres, sts

    @staticmethod
    def entry_state(h, pre, st):
        """The exl3-frozen-prefix-disk-v1 arrays for one row (batch dim added; bf16 as uint16 bits)."""
        def bits(a):
            return np.array(a.view(mx.uint16))[None]
        return {"h": bits(h), "pre": np.array(pre.astype(mx.float32))[None], "kv0": bits(st["shared_kv"]),
                "kv1": bits(st["index_keys"]), "kv2": np.array(st["selected"]).astype(np.int32)[None],
                "kv3": np.array(st["candidates"]).astype(np.uint8)[None]}
