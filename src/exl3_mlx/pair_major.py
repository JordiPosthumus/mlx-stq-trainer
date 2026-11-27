"""Pair-major routed-expert trellises (sushi pack revision 2.0: `expert_quant.tile_order = "pair_major"`), read in pack order.

sushi stores a routed expert's STQ tiles either in pack order, `<P>[.gN].trellis` U16 [E, IT, OT, n], or pair-major,
`<P>[.gN].trellis_pm` U16 [E, OT/2, IT, 2, n] (IT = in/16, OT = out/16). Expert e's bytes in the second are sushi's
`layout.tileMajor` of its bytes in the first (docs/pack-format.md#tile-order): pm[pair][tk][o] = pack[tk][2*pair + o].
suh, svh and every other tensor keep their names, shapes and bytes.

`normalize_header` presents each `X.trellis_pm` as a virtual `X.trellis` with the pack-order shape, tagged
`tile_order: "pair_major"`, at the SAME data_offsets. An expert's bytes are contiguous and the same size in both
orders, so every shape check and every per-expert byte offset computed from the header stays correct; a reader only
has to call `to_pack_order` on whole experts after the raw read. A pair-major tensor can therefore never be read in the
wrong order by a reader that goes through the header (the `.trellis_pm` key itself is hidden).

Numpy only (no MLX/torch), so the trainer (exl3_mlx.stq) and the producer's spec shim (tools/prefix/pair_major_swap.py)
share it. Checked 2026-11-27 on the published DeepSeek-V4.1-Flash-1017 1.75bpw pack: all 492 routed trellis tensors of
revision 2.0 un-permute byte-identical to revision 1.0's (2.0 re-fits routed suh/svh, attn_sink, q_norm and norm only).
"""
from __future__ import annotations

import numpy as np

PAIR_MAJOR = "pair_major"
PM_SUFFIX = ".trellis_pm"
ROUTED = ".switch_mlp."


def normalize_header(h: dict) -> dict:
    """A safetensors header with each `X.trellis_pm` replaced by a virtual pack-order `X.trellis` (see module doc).
    Returns `h` itself when the shard holds no pair-major tensor. Refuses a shard that mixes the two orders."""
    pm = [k for k in h if k.endswith(PM_SUFFIX)]
    meta = h.get("__metadata__") or {}
    plain_routed = [k for k in h if k.endswith(".trellis") and ROUTED in k]
    if meta.get("tile_order") == PAIR_MAJOR and plain_routed:
        raise ValueError(f"shard stamped tile_order=pair_major still holds pack-order routed trellis {plain_routed[0]}")
    if not pm:
        return h
    if plain_routed:
        raise ValueError(f"shard mixes tile orders: {pm[0]} beside {plain_routed[0]}")
    out = {k: v for k, v in h.items() if not k.endswith(PM_SUFFIX)}
    for k in pm:
        name = k[: -len("_pm")]
        t = h[k]
        s = t["shape"]
        if t["dtype"] != "U16" or len(s) != 5 or s[3] != 2:
            raise ValueError(f"{k}: a pair-major trellis is U16 [E, OT/2, IT, 2, n], got {t['dtype']} {s}")
        e, p, it, _, n = s
        out[name] = {**t, "shape": [e, it, 2 * p, n], "tile_order": PAIR_MAJOR}
    return out


def expert_elems(shape) -> int:
    """Elements per expert of a (virtual, pack-order) routed trellis shape [E, IT, OT, n]."""
    _, it, ot, n = shape
    return it * ot * n


def to_pack_order(raw: np.ndarray, it: int, ot: int, n: int) -> np.ndarray:
    """Whole experts read raw from a pair-major tensor ([k, OT/2, IT, 2, n] flattened) -> the same experts in pack
    order, flattened ([k, IT, OT, n]). sushi layout.tileMajorInverse, vectorized."""
    per = it * ot * n
    if ot % 2 or raw.size % per:
        raise ValueError(f"pair-major read of {raw.size} elements is not whole experts of {it}x{ot}x{n}")
    k = raw.size // per
    return np.ascontiguousarray(raw.reshape(k, ot // 2, it, 2, n).transpose(0, 2, 1, 3, 4)).reshape(-1)


def tile_major(pack: np.ndarray) -> np.ndarray:
    """Pack order [E, IT, OT, n] -> pair-major [E, OT/2, IT, 2, n] (sushi layout.tileMajor). For tests / fixtures."""
    e, it, ot, n = pack.shape
    if ot % 2:
        raise ValueError("pair-major needs an even OT")
    return np.ascontiguousarray(pack.reshape(e, it, ot // 2, 2, n).transpose(0, 2, 1, 3, 4))
