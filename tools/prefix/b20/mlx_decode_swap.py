"""Decode swap for the dsv41-cpu producer: replace the spec's torch elementwise STQ trellis decode
(dsv41.stq.decode_lut, the single entry used by StqArchive trunk linears / head rows and StqExpertBank experts) with
the trainer's bit-exact MLX/Metal decode (exl3_mlx.stq.decode). Everything downstream stays the spec on CPU, so the
entries must be byte-identical; that is what has to be proven (K/runs/prefix-speedup/PREREG_2026-10-31.md, test 1).

  install(mode="mlx")    swap; returns a stats dict
  install(mode="check")  run BOTH decodes on every call and compare fp16 bits (raises on the first mismatch); slow,
                         for the identity proof only
"""
from __future__ import annotations

import threading
import time

import numpy as np

_LOCK = threading.Lock()  # PrefetchBank may decode from worker threads; keep MLX calls serialized


def install(mode: str = "mlx") -> dict:
    if mode not in ("mlx", "check"):
        raise ValueError(mode)
    import mlx.core as mx
    import torch
    from dsv41 import stq as sstq
    from exl3_mlx import stq as mstq

    orig = sstq.decode_lut
    stats = {"mode": mode, "calls": 0, "fallbacks": 0, "compared": 0, "mismatches": 0, "elements": 0, "mlx_s": 0.0, "torch_s": 0.0,
             "shapes": {}, "rates": set(), "codebooks": set()}
    digests_checked = {}

    def mdec_of(dec):
        key = (dec.codebook, dec.window, dec.table)
        if key not in digests_checked:
            st, mt = sstq.TABLES[dec.table], mstq.TABLES[dec.table]
            if sstq.table_digest(st) != mstq.table_digest(mt) or st.codebook != mt.codebook:
                raise RuntimeError(f"STQ table {dec.table}: spec and MLX tables differ")
            digests_checked[key] = mstq.StqDecode(dec.codebook, dec.window, dec.table)
        return digests_checked[key]

    def decode_lut_mlx(packed, dec, dtype=torch.float16, col_tiles=None, out=None):
        if dtype != torch.float16 or packed.device.type != "cpu" or packed.dtype not in (torch.int16,):
            stats["fallbacks"] += 1  # not a case the swap covers: fall back, counted
            return orig(packed, dec, dtype, col_tiles, out)
        t0 = time.monotonic()
        with _LOCK:
            m = mstq.decode(mx.array(packed.contiguous().numpy()), mdec_of(dec))
            mx.eval(m)
            res = torch.from_numpy(np.array(m.view(mx.int16))).view(torch.float16)
        stats["mlx_s"] += time.monotonic() - t0
        stats["calls"] += 1
        stats["elements"] += res.numel()
        stats["rates"].add(int(packed.shape[-1]))
        stats["codebooks"].add(dec.codebook)
        k = tuple(res.shape)
        stats["shapes"][k] = stats["shapes"].get(k, 0) + 1
        if mode == "check":
            t1 = time.monotonic()
            ref = orig(packed, dec, dtype, col_tiles)
            stats["torch_s"] += time.monotonic() - t1
            stats["compared"] += 1
            if ref.shape != res.shape or not torch.equal(ref.view(torch.int16), res.view(torch.int16)):
                stats["mismatches"] += 1
                raise RuntimeError(f"decode mismatch on shape {tuple(ref.shape)} rate {packed.shape[-1]} "
                                   f"codebook {dec.codebook}")
        if out is not None:
            out.copy_(res)
            return out
        return res

    import hashlib
    import inspect
    stats["version"] = {"mlx": mx.__version__,
                        "exl3_mlx_stq_sha256": hashlib.sha256(open(inspect.getsourcefile(mstq), "rb").read()).hexdigest(),
                        "swap_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    sstq.decode_lut = decode_lut_mlx
    stats["fallbacks_note"] = "non-fp16 / non-CPU / non-int16 calls fall back to the torch decode"
    return stats


def summary(stats: dict) -> dict:
    s = dict(stats)
    s["rates"], s["codebooks"] = sorted(s["rates"]), sorted(s["codebooks"])
    s["shapes"] = {f"{a}x{b}": n for (a, b), n in sorted(s["shapes"].items())}
    s["mlx_s"], s["torch_s"] = round(s["mlx_s"], 1), round(s["torch_s"], 1)
    return s
