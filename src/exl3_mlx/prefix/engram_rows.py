"""Engram hashing and row I/O for the MLX prefix builder — a port of the SPEC, dsv41/engram.py (pinned in
docs/SPEC_PIN_dsv41-wide.sha256), not of exl3_mlx/engram.py.

Hashing (numpy-only, bit-exact with the spec; int64 wrap-around arithmetic):
  hash_layout(config) -> (primes [L, 24], offsets [L, 24], multipliers [L, 4]); multipliers come from numpy's
  default_rng stream, which NEP 19 does not promise to keep stable, so layout_from_manifest() takes them from the
  importer's recorded `hashing` block and check_layout_against_manifest() refuses any computed layout that differs.
  hash_ids(ids [B, S], token_map, config, layout) -> int64 [B, S, L, 24] global bank row ids (spec hash_ids).

Rows: 264-byte MXFP8 records (256 E4M3 code bytes + 8 E8M0 group-32 scale bytes).
  ReleaseTables reads the release tables (engram/engram-L{1,14}.bin, the files the 3090 producer reads; the
  manifest's 1017 lean-format fallback applies) with threaded os.pread of the sorted unique rows.
  SushiContainer reads sushi's planar container (engram-model-0004{7,8}-of-00048.safetensors): `embed.weight`
  F8_E4M3 [rows, 256] then `embed.scale` F8_E8M0 [rows, 8]; record r = codes[r] ‖ scales[r]. Use it ONLY after the
  one-pass container proof (tools/prefix/engram_container_proof.py) has recorded equality with the release tables.
  Module weights (wkv, q, k) are NEVER taken from either file: the STQ spec takes them from the trunk shards.

Sidecars (rows shipped to hosts without the tables): key = sha256 over (tokens_hex, layout digest, manifest sha,
table identity, format version); content = per layer the sorted unique row ids + their records. The consumer
recomputes the hashes locally and asserts SET EQUALITY of the unique ids before serving any row.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

RECORD_BYTES = 264
SIDECAR_FORMAT = "mlx-stq-engram-sidecar-v1"
_STD_LAYOUT = {"weight": {"offset": 0, "length": 256, "dtype": "U32", "shape": [64]},
               "scales": {"offset": 256, "length": 8, "dtype": "U8", "shape": [8]}}
_QUANT = {"bits": 8, "group_size": 32, "mode": "mxfp8", "head_dim": 256}


def text_config(root) -> dict:
    cfg = json.loads((Path(root).expanduser() / "config.json").read_text())
    return cfg.get("text_config", cfg)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    return all(n % d for d in range(3, math.isqrt(n) + 1, 2))


def hash_layout(config):
    """Spec hash_layout: primes/offsets from config, multipliers from default_rng (verify against the manifest)."""
    used, primes, multipliers = set(), [], []
    for layer_id in config["engram_layer_ids"]:
        groups = []
        for _ in range(config["engram_max_ngram_size"] - 1):
            current = config["engram_vocab_size"] - 1
            for _ in range(config["engram_n_heads"]):
                current += 1
                while current in used or not is_prime(current):
                    current += 1
                used.add(current)
                groups.append(current)
        primes.append(groups)
        bound = max(1, (np.iinfo(np.int64).max // config["engram_compressed_vocab_size"]) // 2)
        multipliers.append(np.random.default_rng(10007 * layer_id).integers(
            0, bound, size=config["engram_max_ngram_size"], dtype=np.int64) * 2 + 1)
    primes = np.asarray(primes, dtype=np.int64)
    if primes.sum(axis=1).tolist() != config["engram_num_embeddings"]:
        raise ValueError("Engram prime buckets disagree with checkpoint row counts")
    offsets = np.cumsum(np.pad(primes[:, :-1], ((0, 0), (1, 0))), axis=1)
    return primes, offsets, np.asarray(multipliers, dtype=np.int64)


def check_layout_against_manifest(layout, config, manifest):
    """Spec check: refuse unless the layout equals the importer's recorded `hashing` block."""
    primes, offsets, multipliers = layout
    h = manifest.get("hashing")
    if h is None:
        raise ValueError("Engram manifest has no hashing block to verify the hash layout against")
    expect = {"layer_ids": list(config["engram_layer_ids"]), "max_ngram_size": config["engram_max_ngram_size"],
              "n_heads": config["engram_n_heads"], "head_dim": config["engram_head_dim"],
              "compressed_vocab_size": config["engram_compressed_vocab_size"],
              "pad_id": config["engram_pad_token_id"], "n_hash_cols": int(primes.shape[1])}
    for k, v in expect.items():
        if h.get(k) != v:
            raise ValueError(f"Engram hashing parameter {k} = {h.get(k)!r} disagrees with config ({v!r})")
    if np.asarray(h["hash_multipliers"], dtype=np.int64).tolist() != multipliers.tolist():
        raise ValueError("Engram hash multipliers disagree with the manifest (numpy default_rng stream changed?)")
    per = h["per_layer"]
    if [p["layer_id"] for p in per] != list(config["engram_layer_ids"]):
        raise ValueError("Engram manifest per-layer hashing order disagrees with config")
    for i, p in enumerate(per):
        if (np.asarray(p["primes"], dtype=np.int64).reshape(-1).tolist() != primes[i].tolist()
                or list(p["flat_offsets"]) != offsets[i].tolist()
                or p["total_rows"] != int(primes[i].sum())):
            raise ValueError(f"Engram primes/offsets for layer {p['layer_id']} disagree with the manifest")


def layout_from_manifest(config, manifest):
    """The layout to hash with: the computed one, accepted only if it equals the manifest's record."""
    layout = hash_layout(config)
    check_layout_against_manifest(layout, config, manifest)
    return layout


def layout_digest(layout) -> str:
    primes, offsets, multipliers = layout
    h = hashlib.sha256()
    for a in (primes, offsets, multipliers):
        h.update(np.ascontiguousarray(a, dtype="<i8").tobytes())
    return h.hexdigest()


def load_token_map(root, config):
    """Spec token-map checks (sha256 of the map and of tokenizer.json recorded in the .json)."""
    root = Path(root).expanduser()
    raw = (root / "engram-token-map.u32").read_bytes()
    meta = json.loads((root / "engram-token-map.u32.json").read_text())
    if (hashlib.sha256(raw).hexdigest() != meta["map_sha256"]
            or hashlib.sha256((root / "tokenizer.json").read_bytes()).hexdigest() != meta["tokenizer_sha256"]):
        raise ValueError("Engram token map/tokenizer checksum mismatch")
    token_map = np.frombuffer(raw, dtype="<u4")
    if token_map.size != config["vocab_size"] or token_map.max() + 1 != config["engram_compressed_vocab_size"]:
        raise ValueError("Engram token map vocabulary mismatch")
    return token_map


def hash_ids(ids, token_map, config, layout) -> np.ndarray:
    """Spec hash_ids: ids [B, S] -> int64 [B, S, n_engram_layers, (N-1)*H] global bank rows."""
    ids = np.asarray(ids)
    if (ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0)
            or np.any(ids >= len(token_map))):
        raise ValueError("Expected valid token IDs [batch, sequence]")
    if np.any(ids == config.get("image_token_id", 129264)):
        raise ValueError("Image spans are not supported by the text trainer")
    primes, offsets, multipliers = layout
    n_max = config["engram_max_ngram_size"]
    tokens = token_map[ids].astype(np.int64)
    end = n_max - 1
    past = np.pad(tokens, ((0, 0), (end, 0)), constant_values=int(token_map[config["engram_pad_token_id"]]))
    history = np.stack([past[:, end - i: end - i + tokens.shape[1]] for i in range(end + 1)], axis=-1)
    products = history[:, :, None, :] * multipliers
    rolling, result = products[..., 0], []
    heads = config["engram_n_heads"]
    for n in range(1, n_max):
        rolling = np.bitwise_xor(rolling, products[..., n])
        result.append(rolling[..., None] % primes[:, (n - 1) * heads: n * heads])
    return np.concatenate(result, axis=-1) + offsets


def layer_unique(hashes, config, layer: int) -> np.ndarray:
    """Sorted unique bank rows one Engram layer needs, from hash_ids output (the spec's column pick)."""
    return np.unique(hashes[:, :, config["engram_layer_ids"].index(layer)])


def _pread_rows(path: Path, offset_of, unique: np.ndarray, width: int, workers: int) -> np.ndarray:
    data = np.empty((len(unique), width), dtype=np.uint8)
    fd = os.open(path, os.O_RDONLY)
    try:
        def read(chunk):
            for i in chunk:
                raw = os.pread(fd, width, offset_of(int(unique[i])))
                if len(raw) != width:
                    raise ValueError(f"Truncated Engram row in {path}")
                data[i] = np.frombuffer(raw, dtype=np.uint8)
        if workers > 1 and len(unique) > 1:
            with ThreadPoolExecutor(workers) as pool:
                list(pool.map(read, [range(w, len(unique), workers) for w in range(workers)]))
        else:
            read(range(len(unique)))
    finally:
        os.close(fd)
    return data


class ReleaseTables:
    """Release tables (engram/engram-manifest.json + engram-L*.bin): the exact files the 3090 producer reads."""

    def __init__(self, root, config):
        root = Path(root).expanduser()
        self.config = config
        m = json.loads((root / "engram" / "engram-manifest.json").read_text())
        if m["format"] != "mtplx-engram-manifest-v1":
            raise ValueError("Unsupported Engram bank")
        self.manifest = m
        self.manifest_sha256 = hashlib.sha256((root / "engram" / "engram-manifest.json").read_bytes()).hexdigest()
        self.layout = layout_from_manifest(config, m)
        self.layers = {}
        for desc in m["layers"]:
            desc = {"record_layout": _STD_LAYOUT, **desc}  # spec: the 1017 lean manifest omits record_layout
            file = (root / "engram" / desc["file"]).resolve()  # spec _relative_file (link the engram/ DIRECTORY)
            if not file.is_relative_to((root / "engram").resolve()):
                raise ValueError("Manifest file must remain inside the checkpoint directory")
            idx = config["engram_layer_ids"].index(desc["layer_id"])
            size = file.stat().st_size
            if (desc["quant"] != _QUANT or desc["record_bytes"] != RECORD_BYTES
                    or desc["rows"] != config["engram_num_embeddings"][idx] or size != desc["rows"] * RECORD_BYTES
                    or desc["record_layout"]["weight"] != _STD_LAYOUT["weight"]
                    or desc["record_layout"]["scales"] != _STD_LAYOUT["scales"]):
                raise ValueError("Unsupported or incomplete Engram row layout")
            self.layers[desc["layer_id"]] = (file, desc["rows"], size)
        if set(self.layers) != set(config["engram_layer_ids"]):
            raise ValueError("Missing Engram layers")

    def identity(self) -> dict:
        return {"source": "release", "manifest_sha256": self.manifest_sha256,
                "sizes": {str(k): v[2] for k, v in sorted(self.layers.items())}}

    def read_rows(self, layer: int, unique: np.ndarray, workers: int = 8) -> np.ndarray:
        file, rows, _ = self.layers[layer]
        if len(unique) and (unique.min() < 0 or unique.max() >= rows):
            raise ValueError("Engram hash outside bank")
        return _pread_rows(file, lambda r: r * RECORD_BYTES, unique, RECORD_BYTES, workers)


class SushiContainer:
    """sushi's planar Engram container: embed.weight F8_E4M3 [rows, 256] then embed.scale F8_E8M0 [rows, 8]."""

    def __init__(self, files: dict, config):
        """files = {layer_id: path to engram-model-0004N-of-00048.safetensors}."""
        self.config, self.layers = config, {}
        for layer, path in files.items():
            path = Path(path).expanduser()
            with path.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n))
            base = 8 + n
            w = header[f"layers.{layer}.engram.embed.weight"]
            s = header[f"layers.{layer}.engram.embed.scale"]
            rows = config["engram_num_embeddings"][config["engram_layer_ids"].index(layer)]
            if (w["dtype"] != "F8_E4M3" or w["shape"] != [rows, 256] or s["dtype"] != "F8_E8M0"
                    or s["shape"] != [rows, 8]):
                raise ValueError(f"Unexpected Engram container layout for layer {layer}: {w} {s}")
            self.layers[layer] = (path, rows, base + w["data_offsets"][0], base + s["data_offsets"][0])

    def read_rows(self, layer: int, unique: np.ndarray, workers: int = 8) -> np.ndarray:
        path, rows, w0, s0 = self.layers[layer]
        if len(unique) and (unique.min() < 0 or unique.max() >= rows):
            raise ValueError("Engram hash outside bank")
        codes = _pread_rows(path, lambda r: w0 + r * 256, unique, 256, workers)
        scales = _pread_rows(path, lambda r: s0 + r * 8, unique, 8, workers)
        return np.concatenate([codes, scales], axis=1)


def dequant_records_np(data: np.ndarray) -> np.ndarray:
    """[R, 264] records -> [R, 256] float32 values (E4M3 code x 2**(e8m0-127), group 32), exact in fp32.
    The spec casts this product to bf16; values are exactly representable products of an E4M3 value and a power
    of two, so the fp32 result is exact and the bf16 cast is a plain RNE rounding."""
    codes = data[:, :256]
    scales = data[:, 256:].astype(np.int32)
    sign = np.where(codes & 0x80, -1.0, 1.0).astype(np.float32)
    exp = ((codes >> 3) & 0x0F).astype(np.int32)
    man = (codes & 0x07).astype(np.float32)
    normal = exp > 0
    val = np.where(normal, (1.0 + man / 8.0) * np.exp2(exp - 7.0), (man / 8.0) * np.exp2(-6.0)).astype(np.float32)
    val = np.where((exp == 0x0F) & (man == 7), np.float32(np.nan), val)  # E4M3 has no inf; S.1111.111 is NaN
    val = sign * val
    scale = np.exp2(scales.astype(np.float64) - 127.0).astype(np.float32)  # 2**-127 is subnormal in fp32
    return (val.reshape(-1, 8, 32) * scale[:, :, None]).reshape(-1, 256)


def sidecar_key(tokens: np.ndarray, layout, manifest_sha256: str, table_identity: dict) -> str:
    h = hashlib.sha256()
    h.update(SIDECAR_FORMAT.encode())
    h.update(np.asarray(tokens, dtype="<i8").tobytes())
    h.update(layout_digest(layout).encode())
    h.update(manifest_sha256.encode())
    h.update(json.dumps(table_identity, sort_keys=True).encode())
    return h.hexdigest()


def build_sidecar(path, tokens, token_map, config, layout, tables, workers: int = 8) -> dict:
    """Rows one token row needs, for every Engram layer: {receipt, per-layer sorted unique ids + records}."""
    tokens = np.asarray(tokens, dtype=np.int64).reshape(1, -1)
    hashes = hash_ids(tokens, token_map, config, layout)
    out, receipt = {}, {"format": SIDECAR_FORMAT,
                         "key": sidecar_key(tokens, layout, tables.manifest_sha256, tables.identity()),
                         "tokens_sha256": hashlib.sha256(tokens.astype("<i8").tobytes()).hexdigest(),
                         "layout_digest": layout_digest(layout), "manifest_sha256": tables.manifest_sha256,
                         "tables": tables.identity(), "layers": {}}
    for layer in config["engram_layer_ids"]:
        unique = layer_unique(hashes, config, layer)
        rec = tables.read_rows(layer, unique, workers)
        out[f"ids_{layer}"], out[f"rec_{layer}"] = unique.astype("<i8"), rec
        receipt["layers"][str(layer)] = {"rows": int(len(unique)),
                                         "ids_sha256": hashlib.sha256(unique.astype("<i8").tobytes()).hexdigest(),
                                         "rec_sha256": hashlib.sha256(rec.tobytes()).hexdigest()}
    path = Path(path)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, receipt=np.frombuffer(json.dumps(receipt, sort_keys=True).encode(), dtype=np.uint8), **out)
    os.replace(tmp, path)
    return receipt


class SidecarRows:
    """Serve one row's Engram records from a sidecar after proving its id SET equals the locally hashed set."""

    def __init__(self, path, tokens, token_map, config, layout, manifest_sha256: str):
        z = np.load(Path(path), allow_pickle=False)
        receipt = json.loads(bytes(z["receipt"]).decode())
        tokens = np.asarray(tokens, dtype=np.int64).reshape(1, -1)
        if receipt["format"] != SIDECAR_FORMAT:
            raise ValueError("Unknown Engram sidecar format")
        if receipt["key"] != sidecar_key(tokens, layout, manifest_sha256, receipt["tables"]):
            raise ValueError("Engram sidecar key does not match these tokens / layout / manifest / tables")
        hashes = hash_ids(tokens, token_map, config, layout)
        self.rows = {}
        for layer in config["engram_layer_ids"]:
            ids, rec = z[f"ids_{layer}"], z[f"rec_{layer}"]
            want = layer_unique(hashes, config, layer)
            if not np.array_equal(ids, want):
                raise ValueError(f"Engram sidecar id set differs from the locally hashed set (layer {layer})")
            if hashlib.sha256(rec.tobytes()).hexdigest() != receipt["layers"][str(layer)]["rec_sha256"]:
                raise ValueError(f"Engram sidecar records corrupted (layer {layer})")
            self.rows[layer] = (ids, rec)
        self.receipt = receipt

    def read_rows(self, layer: int, unique: np.ndarray, workers: int = 1) -> np.ndarray:
        ids, rec = self.rows[layer]
        pos = np.searchsorted(ids, unique)
        if np.any(pos >= len(ids)) or not np.array_equal(ids[np.minimum(pos, len(ids) - 1)], unique):
            raise ValueError("Requested Engram rows are not in the sidecar")
        return rec[pos]
