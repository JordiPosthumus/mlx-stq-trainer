"""M1a Engram exactness: the prefix module's hashing is bit-exact with the SPEC (dsv41/engram.py) on every token of
the 112 real sweep36 rows; the layout is accepted only via the manifest; planted defects go red.

Needs: the spec tree (dsv41-wide) importable with torch (run under a python with torch, e.g. the Studio's anaconda),
the sweep36 cache copy, the STQ pack config/tokenizer and the release token map + manifest. Skips when absent."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from exl3_mlx.prefix import engram_rows as er  # noqa: E402

SPEC = Path(os.environ.get("DSV41_SPEC", "~/experiments/dsv41-wide")).expanduser()
CACHE = Path(os.environ.get("SWEEP36", "~/experiments/mlx-stq-trainer-cache/prefix-stq-sweep36")).expanduser()
PACK = Path(os.environ.get("STQ_PACK", "~/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw")).expanduser()
SMALL = Path(os.environ.get("RELEASE_SMALL",
                            "~/experiments/mlx-stq-trainer-cache/prefix-work/release-small")).expanduser()


def _need(*paths):
    for p in paths:
        if not p.exists():
            pytest.skip(f"missing {p}")


def _spec():
    try:
        sys.path.insert(0, str(SPEC))
        from dsv41 import engram as spec  # noqa: E402
        return spec
    except Exception as exc:  # torch missing on this python
        pytest.skip(f"spec not importable here: {exc!r}")


def _rows():
    out = []
    for d in sorted(CACHE.iterdir()):
        e = d / "entry.json"
        if e.exists():
            k = json.loads(e.read_text())["key"]
            out.append(np.frombuffer(bytes.fromhex(k["tokens_hex"]), dtype="<i8").reshape(k["shape"]))
    return out


def _tokdir(tmp_path):
    """token map + tokenizer side by side, as load_token_map expects."""
    d = tmp_path / "tok"
    d.mkdir()
    for name in ("engram-token-map.u32", "engram-token-map.u32.json"):
        (d / name).symlink_to(SMALL / name)
    (d / "tokenizer.json").symlink_to(PACK / "tokenizer.json")
    return d


def test_layout_accepted_only_via_manifest():
    _need(PACK / "config.json", SMALL / "engram" / "engram-manifest.json")
    config = er.text_config(PACK)
    manifest = json.loads((SMALL / "engram" / "engram-manifest.json").read_text())
    layout = er.layout_from_manifest(config, manifest)
    bad = json.loads(json.dumps(manifest))
    bad["hashing"]["hash_multipliers"][0][0] += 2
    with pytest.raises(ValueError):
        er.check_layout_against_manifest(layout, config, bad)


def test_hash_ids_bit_exact_vs_spec_on_all_sweep_rows(tmp_path):
    _need(CACHE, PACK / "config.json", SMALL / "engram-token-map.u32")
    spec = _spec()
    config = er.text_config(PACK)
    manifest = json.loads((SMALL / "engram" / "engram-manifest.json").read_text())
    token_map = er.load_token_map(_tokdir(tmp_path), config)
    layout = er.layout_from_manifest(config, manifest)
    spec_layout = spec.hash_layout(config)
    for a, b in zip(layout, spec_layout):
        assert np.array_equal(a, b)
    rows = _rows()
    assert len(rows) == 112
    n_tok = 0
    for ids in rows:
        ours = er.hash_ids(ids, token_map, config, layout)
        theirs = spec.hash_ids(ids, token_map, config, spec_layout)
        assert ours.dtype == theirs.dtype == np.int64
        assert np.array_equal(ours, theirs)
        n_tok += ids.size
    assert n_tok > 300_000  # every token of the 112 rows (S = 1490-7030)


def test_planted_pad_history_off_by_one_is_red(tmp_path):
    _need(CACHE, PACK / "config.json", SMALL / "engram-token-map.u32")
    spec = _spec()
    config = er.text_config(PACK)
    token_map = er.load_token_map(_tokdir(tmp_path), config)
    layout = spec.hash_layout(config)
    ids = _rows()[0][:, :64]

    def broken(ids, token_map, config, layout):  # pad history one slot short (end = n_max - 2)
        primes, offsets, multipliers = layout
        n_max = config["engram_max_ngram_size"]
        tokens = token_map[ids].astype(np.int64)
        end = n_max - 1
        past = np.pad(tokens, ((0, 0), (end, 0)), constant_values=int(token_map[config["engram_pad_token_id"]]))
        past[:, end - 1] = tokens[:, 0]  # the defect: one pad slot replaced by the first token
        history = np.stack([past[:, end - i: end - i + tokens.shape[1]] for i in range(end + 1)], axis=-1)
        products = history[:, :, None, :] * multipliers
        rolling, result = products[..., 0], []
        heads = config["engram_n_heads"]
        for n in range(1, n_max):
            rolling = np.bitwise_xor(rolling, products[..., n])
            result.append(rolling[..., None] % primes[:, (n - 1) * heads: n * heads])
        return np.concatenate(result, axis=-1) + offsets

    assert not np.array_equal(broken(ids, token_map, config, layout),
                              spec.hash_ids(ids, token_map, config, layout))
