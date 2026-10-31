"""M1a Engram row exactness: (a) dequantized rows — the numpy port and MLX mx.dequantize(mxfp8, bf16) on both CPU
and GPU streams — are byte-identical to the spec's dequant_rows on 100k sampled records per layer of the rows the
112 sweep36 rows need (golden sha from the spec, fixtures/engram_dequant_golden.json); (b) on a host holding both
the release tables and sushi's container (the M5 Max), records read through ReleaseTables and SushiContainer are
byte-identical (run there; skipped elsewhere); (c) sidecars: set-equality verification and a planted wrong id."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exl3_mlx.prefix import engram_rows as er  # noqa: E402

GOLD = json.loads((Path(__file__).parent / "fixtures" / "engram_dequant_golden.json").read_text())
RECS = Path(os.path.expanduser(GOLD["records_file"]))


def _recs():
    if not RECS.exists():
        pytest.skip(f"missing {RECS}")
    return np.load(RECS)


def _bf16_bits_from_f32(x):
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # RNE; inputs here are finite, no NaN in sample
    return r.view(np.int16)


@pytest.mark.parametrize("layer", [1, 14])
def test_numpy_port_dequant_equals_spec(layer):
    z = _recs()
    rec = z[f"rec_{layer}"]
    assert hashlib.sha256(rec.tobytes()).hexdigest() == GOLD[str(layer)]["rec_sha256"]
    bits = _bf16_bits_from_f32(er.dequant_records_np(rec))
    assert hashlib.sha256(bits.tobytes()).hexdigest() == GOLD[str(layer)]["spec_bf16_sha256"]


@pytest.mark.parametrize("layer", [1, 14])
@pytest.mark.parametrize("stream", ["cpu", "gpu"])
def test_mlx_dequant_equals_spec(layer, stream):
    mx = pytest.importorskip("mlx.core")
    z = _recs()
    rec = z[f"rec_{layer}"]
    w = mx.array(np.ascontiguousarray(rec[:, :256]).view(np.uint32))
    s = mx.array(np.ascontiguousarray(rec[:, 256:]))
    with mx.stream(mx.cpu if stream == "cpu" else mx.gpu):
        y = mx.dequantize(w, s, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
        mx.eval(y)
    assert hashlib.sha256(np.array(y.view(mx.int16)).tobytes()).hexdigest() == GOLD[str(layer)]["spec_bf16_sha256"]


def test_release_equals_container_on_this_host():
    R = Path("/Volumes/Mover/model-work/deepseek-v41-1017.noindex/model")
    E = Path("~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw-engram-internal").expanduser()
    P = Path("~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw").expanduser()
    if not (R.exists() and E.exists() and P.exists()):
        pytest.skip("needs both release tables and sushi's container (M5 Max)")
    cfg = er.text_config(P)
    rel = er.ReleaseTables(R, cfg)
    con = er.SushiContainer({1: E / "engram-model-00047-of-00048.safetensors",
                             14: E / "engram-model-00048-of-00048.safetensors"}, cfg)
    z = _recs()
    for layer in (1, 14):
        ids = z[f"ids_{layer}"]
        assert np.array_equal(rel.read_rows(layer, ids, 16), con.read_rows(layer, ids, 16))


class _FakeTables:
    manifest_sha256 = "m" * 64

    def __init__(self, rec_by_id):
        self.rec = rec_by_id

    def identity(self):
        return {"source": "fake"}

    def read_rows(self, layer, unique, workers=1):
        return np.stack([self.rec(layer, int(i)) for i in unique]).astype(np.uint8)


def test_sidecar_set_equality_and_planted_wrong_id(tmp_path):
    P = Path("~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw").expanduser()
    small = Path("~/experiments/mlx-stq-trainer-cache/prefix-work/release-small").expanduser()
    if not (P.exists() and small.exists()):
        pytest.skip("needs pack config + release token map")
    cfg = er.text_config(P)
    man = json.loads((small / "engram" / "engram-manifest.json").read_text())
    tok = tmp_path / "tok"
    tok.mkdir()
    for n, src in (("engram-token-map.u32", small / "engram-token-map.u32"),
                   ("engram-token-map.u32.json", small / "engram-token-map.u32.json"),
                   ("tokenizer.json", P / "tokenizer.json")):
        (tok / n).symlink_to(src)
    tm, lay = er.load_token_map(tok, cfg), er.layout_from_manifest(cfg, man)
    tables = _FakeTables(lambda layer, i: np.full(264, (i * 7 + layer) % 251))
    tokens = np.arange(100, 400)
    path = tmp_path / "row.npz"
    er.build_sidecar(path, tokens, tm, cfg, lay, tables)
    sc = er.SidecarRows(path, tokens, tm, cfg, lay, tables.manifest_sha256)
    h = er.hash_ids(tokens.reshape(1, -1), tm, cfg, lay)
    u = er.layer_unique(h, cfg, 1)
    assert np.array_equal(sc.read_rows(1, u), tables.read_rows(1, u))
    with pytest.raises(ValueError):  # different tokens: key mismatch
        er.SidecarRows(path, tokens + 1, tm, cfg, lay, tables.manifest_sha256)
    z = dict(np.load(path))
    z["ids_1"] = z["ids_1"].copy()
    z["ids_1"][3] += 1  # planted wrong id
    bad = tmp_path / "bad.npz"
    np.savez(bad, **z)
    with pytest.raises(ValueError, match="id set differs"):
        er.SidecarRows(bad, tokens, tm, cfg, lay, tables.manifest_sha256)
