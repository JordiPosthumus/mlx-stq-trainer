"""Pair-major reader for the pinned dsv41 spec on the producer side (sushi pack revision 2.0, `trellis_pm`).

The spec (pinned by docs/SPEC_PIN_dsv41-wide.sha256) only knows pack-order `<P>.gN.trellis`. install() patches it at
runtime, without editing a pinned file (the same pattern as mlx_decode_swap):
- dsv41.stq.st_header: the header via exl3_mlx.pair_major.normalize_header, so each `X.trellis_pm` reads as a virtual
  pack-order `X.trellis` at the same offsets (every shape check, bank size and per-expert offset is unchanged);
- dsv41.stq.st_read: whole-expert reads of a virtual pair-major trellis are un-permuted (partial reads refused);
- dsv41.stq_pack.StqExpertBank.tensor / read_record: each expert's raw trellis bytes are un-permuted after the pread.
A pack-order pack is untouched (normalize_header returns the header as is), so install() is safe on revision 1.0.
pair_major.py is loaded from this repo's src by path (numpy only), so the trainer and the producer share one layout.
"""
from __future__ import annotations

import functools
import importlib.util
from pathlib import Path

_PM_SRC = Path(__file__).resolve().parents[2] / "src" / "exl3_mlx" / "pair_major.py"
_state: dict = {}


def _pair_major():
    if "pm" not in _state:
        spec = importlib.util.spec_from_file_location("_loop_pair_major", _PM_SRC)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _state["pm"] = mod
    return _state["pm"]


def _unpermute_torch(t, it, ot, n):
    return t.reshape(ot // 2, it, 2, n).permute(1, 0, 2, 3).contiguous().reshape(it, ot, n)


def install_for_root(root) -> dict | None:
    """install() when the pack's config.json says expert_quant.tile_order = pair_major; None (nothing patched) for a
    pack-order pack, so a revision-1.0 producer's binding is unchanged. Any other tile_order is refused."""
    import json

    order = (json.loads((Path(root).expanduser() / "config.json").read_text()).get("expert_quant") or {}).get("tile_order")
    if order is None:
        return None
    if order != "pair_major":
        raise ValueError(f"unsupported expert_quant.tile_order {order!r}")
    return {"expert_tile_order": order, **install()}


def install() -> dict:
    """Patch the imported spec (idempotent). Returns a summary for the producer's binding/log."""
    import numpy as np
    from dsv41 import stq as st, stq_pack as sp

    pm = _pair_major()
    if getattr(st, "_pair_major_swap", False):
        return _state["summary"]
    orig_header = st.st_header

    @functools.lru_cache(maxsize=None)
    def st_header(path):
        base, h = orig_header(path)
        return base, pm.normalize_header(h)

    orig_read = st.st_read

    def st_read(path, name, start_elem=0, count=None):
        base, h = st_header(path)
        t = h[name]
        if t.get("tile_order") != pm.PAIR_MAJOR:
            return orig_read(path, name, start_elem, count)
        per = pm.expert_elems(t["shape"])
        total = (t["data_offsets"][1] - t["data_offsets"][0]) // 2
        count = total - start_elem if count is None else count
        if start_elem < 0 or start_elem + count > total:
            raise ValueError(f"{name}: slice {start_elem}+{count} outside {total}")
        if start_elem % per or count % per:
            raise ValueError(f"{name}: a pair-major trellis is read in whole experts of {per} elements")
        a = np.fromfile(path, dtype=np.uint16, count=count, offset=base + t["data_offsets"][0] + start_elem * 2)
        return pm.to_pack_order(a, *t["shape"][1:])

    st.st_header, st.st_read = st_header, st_read

    bank = sp.StqExpertBank

    def _pm_shape(self, key):
        parts = key.split(".")  # layers L ffn experts E wJ part
        if parts[-1] != "trellis":
            return None
        info = self.layer(int(parts[1]))
        g, _ = st.expert_bank(info["sizes"], int(parts[4]))
        spec = info["header"][f"{info['prefix']}.{sp._PROJ[int(parts[5][1:])]}.g{g}.trellis"]
        return spec["shape"][1:] if spec.get("tile_order") == pm.PAIR_MAJOR else None

    orig_tensor, orig_record = bank.tensor, bank.read_record

    def tensor(self, key):
        t = orig_tensor(self, key)
        s = _pm_shape(self, key)
        return t if s is None else _unpermute_torch(t, *s)

    def read_record(self, layer, expert, *, pin=False):
        out = orig_record(self, layer, expert, pin=pin)
        for key in list(out):
            s = _pm_shape(self, key)
            if s is not None:
                out[key] = _unpermute_torch(out[key], *s)
        return out

    bank.tensor, bank.read_record = tensor, read_record
    st._pair_major_swap = True
    _state["summary"] = {"pair_major_reader": "tools/prefix/pair_major_swap.py",
                         "pair_major_src_sha256": __import__("hashlib").sha256(_PM_SRC.read_bytes()).hexdigest()}
    return _state["summary"]
