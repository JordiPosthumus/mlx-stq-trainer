"""Exact (bit-level) gates for prefix entries that need no model run (review F7).

kv3_expected(S): layer 20 is the candidate source (compress ratio 1, so entries = S and query t sees t+1 entries;
candidate_topk_blocks 2048 x block 8). For S < 2048*8 every reachable block is kept (spec sparse.select_index_scores:
the query's own block is forced in, reachable = any visible entry), so kv3[t] has block b set iff b <= t // 8,
packed LSB-first (spec pack_candidate_blocks). A pure function of S: any packing/causality bug changes bytes.
"""
from __future__ import annotations

import numpy as np

BLOCK = 8
CANDIDATE_BLOCKS = 2048


def kv3_expected(S: int) -> np.ndarray:
    if S >= CANDIDATE_BLOCKS * BLOCK:
        raise ValueError("kv3 is a pure function of S only for S < 16384 (all reachable blocks kept)")
    nblocks = -(-S // BLOCK)
    t = np.arange(S)[:, None]
    keep = np.arange(nblocks)[None, :] <= (t // BLOCK)
    pad = (-nblocks) % 8
    keep = np.pad(keep, ((0, 0), (0, pad)))
    bits = keep.reshape(S, -1, 8).astype(np.uint8)
    packed = (bits << np.arange(8, dtype=np.uint8)).sum(axis=-1).astype(np.uint8)
    return packed[None]  # [1, S, ceil(nblocks/8)]


def receipt_shapes(S: int, *, boundary_kv2_empty: bool = True) -> dict:
    """The exl3-frozen-prefix-disk-v1 tensor receipt for one row at boundary 36 (kv sources' C = S at layer 20)."""
    return {"h": ("bfloat16", [1, S, 4, 5120]), "pre": ("float32", [1, S, 4]), "kv0": ("bfloat16", [1, S, 512]),
            "kv1": ("bfloat16", [1, S, 128]), "kv2": ("int32", [1, S, 0 if boundary_kv2_empty else 512]),
            "kv3": ("uint8", [1, S, -(-(-(-S // BLOCK)) // 8)])}
