"""stqtrain.export_adapter == the spec writer's contract (dsv41.adapter.save_adapter): exact key set per target (wo_a
split into g0..g7), F32 sorted keys, adapter_sha256 of the written file, default format for {wq_a, wo_b} only and
wide1 (+ targets, wo_a_groups) otherwise, rank checks, finite checks, no overwrite; and the round trip back to the
trainer's site dict is exact. CPU, small shapes."""
import json

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import stqtrain as T


def _lora(sites, rank=3, layers=(36, 37)):
    g = np.random.default_rng(0)
    d = {}
    for L in layers:
        e = {}
        for s in sites:
            if s == "wo_a":
                e[s] = (mx.array(g.standard_normal((8, 6, rank)).astype(np.float32)),
                        mx.array(g.standard_normal((8, rank, 4)).astype(np.float32)))
            else:
                e[s] = (mx.array(g.standard_normal((5, rank)).astype(np.float32)),
                        mx.array(g.standard_normal((rank, 7)).astype(np.float32)))
        d[L] = e
    return d


def test_wide1_all_sites(tmp_path):
    sites = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w2", "w3")
    lora = _lora(sites)
    cfg = T.export_adapter(lora, tmp_path / "a", rank=3, alpha=6.0, base_identity={"config.json": "x"})
    assert cfg["format"] == T.FORMAT_WIDE and cfg["wo_a_groups"] == 8
    assert cfg["targets"] == sorted(["wq_a", "wq_b", "wkv", "wo_a", "wo_b", "shexp_w1", "shexp_w2", "shexp_w3"])
    assert cfg["adapter_sha256"] == T.file_sha256(tmp_path / "a" / "adapter.safetensors")
    keys = set(T.load_tensors(tmp_path / "a" / "adapter.safetensors"))
    want = {f"blocks.{L}.attn.linears.{s}.lora_{p}" for L in (36, 37) for s in ("wq_a", "wq_b", "wkv", "wo_b") for p in "ab"}
    want |= {f"blocks.{L}.attn.linears.wo_a.g{g}.lora_{p}" for L in (36, 37) for g in range(8) for p in "ab"}
    want |= {f"blocks.{L}.ffn.shared_experts.{w}.lora_{p}" for L in (36, 37) for w in ("w1", "w2", "w3") for p in "ab"}
    assert keys == want
    back = T.tensors_to_lora(T.load_tensors(tmp_path / "a" / "adapter.safetensors"), (36, 37), sites)
    for L in lora:
        for s in sites:
            for x, y in zip(lora[L][s], back[L][s]):
                assert mx.array_equal(x, y)
    assert json.loads((tmp_path / "a" / "adapter_config.json").read_text())["expert_adapter_layers"] == []


def test_default_format_for_wq_a_wo_b(tmp_path):
    cfg = T.export_adapter(_lora(("wq_a", "wo_b")), tmp_path / "a", rank=3, alpha=6.0, base_identity={})
    assert cfg["format"] == T.FORMAT and "targets" not in cfg and "wo_a_groups" not in cfg


def test_refusals(tmp_path):
    with pytest.raises(ValueError):
        T.export_adapter(_lora(("wq_a", "wo_b")), tmp_path / "r", rank=4, alpha=8.0, base_identity={})  # rank mismatch
    bad = _lora(("wq_a", "wo_b"))
    bad[36]["wq_a"] = (bad[36]["wq_a"][0] * float("nan"), bad[36]["wq_a"][1])
    with pytest.raises(ValueError):
        T.export_adapter(bad, tmp_path / "n", rank=3, alpha=6.0, base_identity={})
    T.export_adapter(_lora(("wq_a", "wo_b")), tmp_path / "o", rank=3, alpha=6.0, base_identity={})
    with pytest.raises(FileExistsError):
        T.export_adapter(_lora(("wq_a", "wo_b")), tmp_path / "o", rank=3, alpha=6.0, base_identity={})
