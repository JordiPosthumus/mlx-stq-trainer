"""Pair-major routed trellis (sushi pack revision 2.0) reads exactly like pack order (CPU only, synthetic shards)."""
import json
import struct

import numpy as np
import pytest

from exl3_mlx import stq
from exl3_mlx.pair_major import normalize_header, tile_major, to_pack_order

RATES = (24, 32)  # two rate groups, like the real layers' g0..g3


def tile_major_loop(pack):
    """sushi src/exl3/layout.zig tileMajor, element loop: to = ((pair*it + tk)*2 + o)*n <- from = (tk*ot + pair*2 + o)*n."""
    e, it, ot, n = pack.shape
    src = pack.reshape(e, -1)
    dst = np.empty_like(src)
    for x in range(e):
        for pair in range(ot // 2):
            for tk in range(it):
                for o in range(2):
                    f = (tk * ot + pair * 2 + o) * n
                    t = ((pair * it + tk) * 2 + o) * n
                    dst[x, t:t + n] = src[x, f:f + n]
    return dst.reshape(e, ot // 2, it, 2, n)


def write_st(path, tensors, meta=None):
    header, blobs, off = {}, [], 0
    if meta:
        header["__metadata__"] = meta
    for name, (dtype, a) in tensors.items():
        b = np.ascontiguousarray(a).tobytes()
        header[name] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def layer_tensors(rng, layer, sizes, hidden=32, inter=64):
    """Pack-order routed banks of one layer: gate/up [E, hidden/16, inter/16, n], down [E, inter/16, hidden/16, n]."""
    out = {}
    for g, (e, n) in enumerate(zip(sizes, RATES)):
        for proj, (kin, kout) in (("gate_proj", (hidden, inter)), ("up_proj", (hidden, inter)),
                                  ("down_proj", (inter, hidden))):
            b = f"model.layers.{layer}.mlp.switch_mlp.{proj}.g{g}"
            out[b + ".trellis"] = ("U16", rng.integers(0, 65536, (e, kin // 16, kout // 16, n), dtype=np.uint16))
            out[b + ".suh"] = ("F16", rng.standard_normal((e, kin)).astype(np.float16))
            out[b + ".svh"] = ("F16", rng.standard_normal((e, kout)).astype(np.float16))
    out[f"model.layers.{layer}.attn.attn_sink"] = ("F16", rng.standard_normal(8).astype(np.float16))
    return out


def as_pair_major(tensors):
    out = {}
    for k, (dt, a) in tensors.items():
        if k.endswith(".trellis") and ".switch_mlp." in k:
            out[k + "_pm"] = (dt, tile_major_loop(a))
        else:
            out[k] = (dt, a)
    return out


@pytest.mark.parametrize("shape", [(1, 1, 2, 2), (3, 5, 4, 3), (2, 4, 6, 8)])
def test_tile_major_matches_sushi_loop_and_inverts(shape):
    a = np.random.default_rng(0).integers(0, 65536, shape, dtype=np.uint16)
    pm = tile_major(a)
    np.testing.assert_array_equal(pm, tile_major_loop(a))
    e, it, ot, n = shape
    np.testing.assert_array_equal(to_pack_order(pm.reshape(-1), it, ot, n), a.reshape(-1))
    # whole-expert slices un-permute independently (what a bank read does)
    per = it * ot * n
    for x in range(e):
        np.testing.assert_array_equal(to_pack_order(pm.reshape(-1)[x * per:(x + 1) * per], it, ot, n),
                                      a[x].reshape(-1))


def test_stq_reads_identical_from_both_tile_orders(tmp_path):
    rng = np.random.default_rng(1)
    t = layer_tensors(rng, 3, sizes=(2, 3))
    pack, pm = tmp_path / "pack.safetensors", tmp_path / "pm.safetensors"
    write_st(pack, t)
    write_st(pm, as_pair_major(t), meta={"tile_order": "pair_major", "pack_revision": "2.0"})
    p, q = str(pack), str(pm)
    assert stq.layer_group_sizes(p, 3) == stq.layer_group_sizes(q, 3) == [2, 3]
    for g, size in enumerate((2, 3)):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            base = f"model.layers.3.mlp.switch_mlp.{proj}.g{g}"
            assert stq.stq_banks(p, base) == stq.stq_banks(q, base)
            for bank in range(size):
                for x, y in zip(stq.read_stq_linear(p, base, bank), stq.read_stq_linear(q, base, bank)):
                    assert x.dtype == y.dtype
                    np.testing.assert_array_equal(x, y)
            # a multi-expert whole read too
            np.testing.assert_array_equal(stq.st_read(p, base + ".trellis"), stq.st_read(q, base + ".trellis"))
    assert not any(k.endswith("_pm") for k in stq.st_header(q)[1])
    np.testing.assert_array_equal(stq.st_read(p, "model.layers.3.attn.attn_sink"),
                                  stq.st_read(q, "model.layers.3.attn.attn_sink"))


def test_partial_expert_read_is_refused(tmp_path):
    t = layer_tensors(np.random.default_rng(2), 0, sizes=(2, 1))
    pm = tmp_path / "pm.safetensors"
    write_st(pm, as_pair_major(t))
    name = "model.layers.0.mlp.switch_mlp.gate_proj.g0.trellis"
    per = 2 * 4 * RATES[0]
    stq.st_read(str(pm), name, per, per)  # one whole expert: fine
    with pytest.raises(ValueError, match="whole experts"):
        stq.st_read(str(pm), name, 0, per // 2)
    with pytest.raises(ValueError, match="whole experts"):
        stq.st_read(str(pm), name, 3, per)


def test_mixed_or_malformed_pair_major_is_refused():
    pm = {"dtype": "U16", "shape": [2, 2, 3, 2, 8], "data_offsets": [0, 0]}
    plain = {"dtype": "U16", "shape": [2, 3, 4, 8], "data_offsets": [0, 0]}
    with pytest.raises(ValueError, match="mixes tile orders"):
        normalize_header({"a.switch_mlp.gate_proj.g0.trellis_pm": pm, "a.switch_mlp.up_proj.g0.trellis": plain})
    with pytest.raises(ValueError, match="stamped"):
        normalize_header({"__metadata__": {"tile_order": "pair_major"}, "a.switch_mlp.up_proj.g0.trellis": plain})
    with pytest.raises(ValueError, match=r"\[E, OT/2, IT, 2, n\]"):
        normalize_header({"a.switch_mlp.gate_proj.g0.trellis_pm": {**pm, "shape": [2, 2, 3, 3, 8]}})
    h = {"x.trellis": plain, "y.weight": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]}}
    assert normalize_header(h) is h  # pack order untouched


def test_virtual_trellis_keeps_offsets_and_tags_order():
    pm = {"dtype": "U16", "shape": [5, 3, 7, 2, 24], "data_offsets": [100, 100 + 5 * 3 * 7 * 2 * 24 * 2]}
    h = normalize_header({"m.switch_mlp.down_proj.g1.trellis_pm": pm})
    v = h["m.switch_mlp.down_proj.g1.trellis"]
    assert v["shape"] == [5, 7, 6, 24] and v["data_offsets"] == pm["data_offsets"] and v["tile_order"] == "pair_major"
