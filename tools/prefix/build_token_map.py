#!/usr/bin/env python3
"""Build `engram-token-map.u32` and `engram-token-map.u32.json` directly from stock tokenizer.json.

Matches `spark_ds41/tilelang/engram_hash.py:build_compressed_token_map` and the DeepSeek-V4.1
Engram specification (compressed_vocab_size == config['engram_compressed_vocab_size']).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Regex, Tokenizer, normalizers


def build_compressed_token_map(tokenizer_json: Path, vocab_size: int) -> tuple[np.ndarray, int]:
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = Tokenizer.from_file(str(tokenizer_json))
    keys: dict[str, int] = {}
    lookup = np.empty(vocab_size, dtype="<u4")
    for token_id in range(vocab_size):
        text = backend.decode([token_id], skip_special_tokens=False)
        key = (
            backend.id_to_token(token_id)
            if "\ufffd" in text
            else normalizer.normalize_str(text) or text
        )
        if key not in keys:
            keys[key] = len(keys)
        lookup[token_id] = keys[key]
    return lookup, len(keys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Dir containing config.json and tokenizer.json")
    ap.add_argument("--out", required=True, help="Output directory for engram-token-map.u32 + .json")
    a = ap.parse_args()
    model_dir = Path(a.model).expanduser()
    out_dir = Path(a.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads((model_dir / "config.json").read_text())
    cfg = raw_cfg.get("text_config", raw_cfg)
    tok_path = model_dir / "tokenizer.json"
    vocab_size = int(cfg["vocab_size"])
    expected_compressed = int(cfg["engram_compressed_vocab_size"])
    lookup, compressed_size = build_compressed_token_map(tok_path, vocab_size)
    if compressed_size != expected_compressed:
        raise SystemExit(
            f"compressed_vocab_size mismatch: got {compressed_size}, expected {expected_compressed}"
        )
    raw_bytes = lookup.tobytes()
    map_path = out_dir / "engram-token-map.u32"
    map_path.write_bytes(raw_bytes)
    tok_out = out_dir / "tokenizer.json"
    if tok_out.resolve() != tok_path.resolve():
        tok_out.write_bytes(tok_path.read_bytes())
    meta = {
        "vocab_size": vocab_size,
        "compressed_vocab_size": compressed_size,
        "map_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(),
    }
    (out_dir / "engram-token-map.u32.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
