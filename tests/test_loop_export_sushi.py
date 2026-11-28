"""CPU tests of tools/loop_export_sushi.py (the looped checkpoint -> sushi --loop export) and tools/loop_v0_dump.py (the
trainer's entry / LoRA arithmetic sushi's Zig tests compare against).

1. An exported stem checkpoint reads back to the same entries and the same core / coda LoRA, bit for bit, through the
   files sushi reads (entry.safetensors and two stqtrain.export_adapter dirs), with alpha / rank = the trained scale.
2. --zero zeroes every gate and LoRA B and records it; a checkpoint of another layout is refused; a corrupted entry file
   fails the read-back.
3. The V0 dump is the trainer's code: entry_apply / lora_apply on its inputs reproduce every stored output, the two
   LoRA roundings differ somewhere (so the dump can tell them apart), and a zero-gate entry is the anchor.
"""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from exl3_mlx import block
from exl3_mlx import loop as LP
from exl3_mlx import stqtrain as T
from test_loop import _model
from test_loop_stem import _open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import loop_export_sushi as X  # noqa: E402
import loop_v0_dump as V0  # noqa: E402
import loop_v2_compare  # noqa: E402,F401


@pytest.fixture(scope="module", autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _ckpt(tmp_path, mode="stem", control=False, scale=2.0):
    m = _model(core=(22, 24), passes=3, mode=mode)
    loop = _open(m.new_loop(), np.random.default_rng(4)) if mode == "stem" else m.new_loop(
        {L: {} for L in m.layers})
    d = tmp_path / "ckpt" / "step-000010"
    d.mkdir(parents=True)
    LP.save_loop(d / "loop", m.spec, loop, training={"step": 10, "cfg": {"scale": scale, "control": control}})
    return d, m.spec, loop


def _np(x):
    return np.asarray(x, np.float32)


def test_export_round_trips_entries_and_both_adapters(tmp_path):
    d, spec, loop = _ckpt(tmp_path, scale=2.0)
    meta = X.export(d, tmp_path / "out")
    assert meta["core"] == [22, 24] and meta["coda"] == [24] and meta["passes"] == 3
    assert meta["lora_round"] == "trainer" and meta["lora_scale"] == 2.0 and not meta["control"]
    assert meta["zero_gates"] == {"p1": False, "p2": False}
    et = T.load_tensors(tmp_path / "out" / "entry.safetensors")
    for q, e in loop["entry"].items():
        for k in LP.ENTRY_NAMES:
            assert np.array_equal(et[f"entry.p{q}.{k}"], _np(e[k]))
    for part, layers in (("core", (22, 23)), ("coda", (24,))):
        cfg = json.loads((tmp_path / "out" / part / "adapter_config.json").read_text())
        assert cfg["adapter_layers"] == list(layers)
        assert np.float32(cfg["alpha"] / cfg["rank"]) == np.float32(2.0) and cfg["rank"] == spec.lora_rank
        assert cfg["wo_a_groups"] == 2  # the synthetic layers' group count, not export_adapter's release 8
        back = T.load_tensors(tmp_path / "out" / part / "adapter.safetensors")
        want = T.lora_to_tensors(loop[f"{part}_lora"])
        assert set(back) == set(want) and all(np.array_equal(back[k], want[k]) for k in want)


def test_zero_export_control_flag_and_refusals(tmp_path):
    d, _, _ = _ckpt(tmp_path, control=True)
    meta = X.export(d / "loop", tmp_path / "z", zero=True)
    assert meta["control"] and meta["zero_gates"] == {"p1": True, "p2": True} and meta["source"]["zeroed"]
    for part in ("core", "coda"):
        t = T.load_tensors(tmp_path / "z" / part / "adapter.safetensors")
        assert all(not v.any() for k, v in t.items() if k.endswith("lora_b"))
        assert any(v.any() for k, v in t.items() if k.endswith("lora_a"))
    p = tmp_path / "z" / "entry.safetensors"
    raw = bytearray(p.read_bytes())
    raw[-1] ^= 1
    p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256"):
        X.check(tmp_path / "z")
    d2, _, _ = _ckpt(tmp_path / "t", mode="separate")
    with pytest.raises(SystemExit, match="stem"):
        X.export(d2, tmp_path / "t" / "out")


def test_v0_dump_is_the_trainer_arithmetic():
    out = V0.dump(seed=3)
    for S in V0.WIDTHS:
        got = LP.entry_apply(out[f"entry.w{S}.anchor"], out[f"entry.w{S}.s"], out["entry.gs"], out["entry.gm"],
                             out["entry.a"], out["entry.b"])
        assert got.dtype == mx.bfloat16 and mx.array_equal(got, out[f"entry.w{S}.out"]).item()
        zero = {k: out[f"entry.{k}"] * 0 if k in ("gs", "gm") else out[f"entry.{k}"] for k in LP.ENTRY_NAMES}
        assert LP.entry_forward(out[f"entry.w{S}.anchor"], out[f"entry.w{S}.s"], zero) is out[f"entry.w{S}.anchor"]
        for mode in block.LORA_ROUNDS:
            ref = V0.lora_site(out[f"lora.w{S}.base"], out[f"lora.w{S}.x"], out["lora.a"], out["lora.b"], 2.0, mode)
            assert mx.array_equal(ref, out[f"lora.w{S}.{mode}"]).item()
    assert block.LORA_ROUND[0] == "trainer"
    wide = [(out[f"lora.w40.{m}"], out[f"lora_g.w40.{m}"]) for m in block.LORA_ROUNDS]
    assert not mx.array_equal(wide[0][0], wide[1][0]).item() and not mx.array_equal(wide[0][1], wide[1][1]).item()


def test_v2_compare_reads_a_sushi_fixture_against_the_trainer_dump(tmp_path):
    import loop_v2_compare as C
    g = np.random.default_rng(0)
    vocab, n = 50, 6
    tr = g.standard_normal((n, vocab)).astype(np.float32)
    (tmp_path / "dump" / "T2").mkdir(parents=True)
    tr.tofile(tmp_path / "dump" / "T2" / "row-a.f32")
    (tmp_path / "dump" / "meta.json").write_text(json.dumps({"vocab": vocab}))
    fx = tmp_path / "fx"
    (fx / "prompts" / "00_row-a").mkdir(parents=True)
    (fx / "baseline.json").write_text(json.dumps({"prompts": [{"id": "row-a", "dir": "prompts/00_row-a"}]}))
    tr.tofile(fx / "prompts" / "00_row-a" / "logits.f32")
    same = C.compare(tmp_path / "dump", 2, fx)
    assert same["positions"] == n and same["top1"] == 1.0 and abs(same["kld_mean"]) < 1e-12
    moved = tr.copy()
    moved[:, 0] += 5.0
    moved.tofile(fx / "prompts" / "00_row-a" / "logits.f32")
    assert C.compare(tmp_path / "dump", 2, fx)["kld_mean"] > 0.01


def test_v2_compare_reads_the_loopcd_dump_under_its_label(tmp_path, capsys):
    import loop_v2_compare as C
    g = np.random.default_rng(1)
    vocab, n = 40, 5
    (tmp_path / "dump" / "T2cd").mkdir(parents=True)
    (tmp_path / "dump" / "meta.json").write_text(json.dumps({"vocab": vocab}))
    tr = g.standard_normal((n, vocab)).astype(np.float32)
    tr.tofile(tmp_path / "dump" / "T2cd" / "row-a.f32")
    fx = tmp_path / "fx"
    (fx / "prompts" / "00_row-a").mkdir(parents=True)
    (fx / "baseline.json").write_text(json.dumps({"prompts": [{"id": "row-a", "dir": "prompts/00_row-a"}]}))
    tr.tofile(fx / "prompts" / "00_row-a" / "logits.f32")
    C.main(["--dump", str(tmp_path / "dump"), "--sushi", f"2cd={fx}", "--json", str(tmp_path / "v2.json")])
    r = json.loads((tmp_path / "v2.json").read_text())[0]
    assert r["T"] == "2cd" and r["positions"] == n and r["top1"] == 1.0
