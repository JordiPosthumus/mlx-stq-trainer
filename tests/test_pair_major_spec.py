"""The producer's spec shim (tools/prefix/pair_major_swap.py) makes the pinned dsv41 spec read a pair-major pack
(sushi revision 2.0) exactly like the pack-order one. Needs torch and the pinned spec (the producer venv,
e.g. prefix-work/venv-mlx); skipped elsewhere. Spec dir: $DSV41_SPEC or prefix-work/spec."""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
SPEC = Path(os.environ.get("DSV41_SPEC", "~/experiments/mlx-stq-trainer-cache/prefix-work/spec")).expanduser()
if not (SPEC / "dsv41" / "stq_pack.py").is_file():
    pytest.skip(f"pinned dsv41 spec not at {SPEC}", allow_module_level=True)
sys.path.insert(0, str(SPEC))

from test_pair_major import as_pair_major, layer_tensors, write_st  # noqa: E402

EXPERT_QUANT = {"format": "stq", "k": 2.5, "codebook": "pair1", "window": 16, "codebook_table": "pair1-w16-v1",
                "codebook_digest": "c089b4eb"}
SIZES = (2, 3)
LAYER = 3


def _swap():
    p = Path(__file__).resolve().parents[1] / "tools" / "prefix" / "pair_major_swap.py"
    s = importlib.util.spec_from_file_location("pair_major_swap_t", p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def make_pack(d: Path, tensors, pair_major: bool):
    d.mkdir()
    eq = {**EXPERT_QUANT, **({"tile_order": "pair_major"} if pair_major else {})}
    cfg = {"text_config": {"hidden_size": 32, "moe_intermediate_size": 64, "n_routed_experts": sum(SIZES),
                           "num_hidden_layers": 4}, "expert_quant": eq}
    (d / "config.json").write_text(json.dumps(cfg))
    write_st(d / f"model-layer-{LAYER:02d}.safetensors", as_pair_major(tensors) if pair_major else tensors,
             meta={"tile_order": "pair_major"} if pair_major else None)
    return d


def test_spec_reads_pair_major_like_pack_order(tmp_path):
    from dsv41 import stq as st, stq_pack as sp

    t = layer_tensors(np.random.default_rng(5), LAYER, sizes=SIZES)
    a = make_pack(tmp_path / "pack", t, False)
    b = make_pack(tmp_path / "pm", t, True)
    swap = _swap()
    assert swap.install_for_root(a) is None
    info = swap.install_for_root(b)
    assert info["expert_tile_order"] == "pair_major" and len(info["pair_major_src_sha256"]) == 64

    ba, bb = sp.StqExpertBank(a), sp.StqExpertBank(b)
    assert ba.layer(LAYER)["sizes"] == bb.layer(LAYER)["sizes"] == list(SIZES)
    for e in range(sum(SIZES)):
        ra, rb = ba.read_record(LAYER, e), bb.read_record(LAYER, e)
        assert ra.keys() == rb.keys()
        for k in ba.keys(LAYER, e):
            assert torch.equal(ra[k], rb[k]), k
            assert torch.equal(ba.tensor(k), bb.tensor(k)), k
            assert torch.equal(ba.tensor(k), ra[k]), k
    fa, fb = (str(p / f"model-layer-{LAYER:02d}.safetensors") for p in (a, b))
    for g, size in enumerate(SIZES):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            base = f"model.layers.{LAYER}.mlp.switch_mlp.{proj}.g{g}"
            assert st.stq_banks(fa, base) == st.stq_banks(fb, base)
            for bank in range(size):
                for x, y in zip(st.read_stq_linear(fa, base, bank), st.read_stq_linear(fb, base, bank)):
                    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    # the pack-order bytes really are what the pm pack's reader returns (not two equal wrong reads)
    k = f"layers.{LAYER}.ffn.experts.4.w2.trellis"  # expert 4 = group 1 bank 2, down_proj
    want = t[f"model.layers.{LAYER}.mlp.switch_mlp.down_proj.g1.trellis"][1][2].view(np.int16)
    np.testing.assert_array_equal(bb.tensor(k).numpy(), want)
