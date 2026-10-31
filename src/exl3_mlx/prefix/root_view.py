"""STQ root view for the MLX prefix builder (review F12/T0): a directory of symlinks that reproduces the 3090 STQ
root's identity exactly — the sushi STQ pack's model files (config, index, tokenizers, model-globals, model-layer-*,
model-trunk-*) + the release Engram directory (engram-manifest.json, engram-L{1,14}.bin, engram-residents +
residents-0004{7,8}.safetensors) + the release token map. sushi's own engram-model-0004*-of-00048.safetensors are
deliberately NOT linked: the spec's pack_identity globs `*.safetensors`, so linking them would change the identity.

pack_identity / header_sha256 / checkpoint identity mirror the spec (dsv41/prefix_cuda.pack_identity,
_header_sha256, dsv41/adapter.checkpoint_identity with stq_pack.STQ_IDENTITY_FILES)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

STQ_IDENTITY_FILES = ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                      "engram/engram-manifest.json", "engram-token-map.u32.json")
PACK_FILES_GLOBS = ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json",
                    "model-globals.safetensors", "model-layer-*.safetensors", "model-trunk-*.safetensors")
ENGRAM_FILES = ("engram-manifest.json", "engram-L1.bin", "engram-L14.bin", "engram-residents.safetensors",
                "residents-00047.safetensors", "residents-00048.safetensors")
TOKEN_MAP_FILES = ("engram-token-map.u32", "engram-token-map.u32.json")


def header_sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if n > 16 << 20:
            raise ValueError(f"invalid safetensors header in {path}")
        return hashlib.sha256(f.read(n)).hexdigest()


def checkpoint_identity(root) -> dict:
    root = Path(root).expanduser()
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in STQ_IDENTITY_FILES}


def pack_identity(root, *, engram_bins_required=True) -> dict:
    root = Path(root).expanduser()
    shards = {}
    for p in sorted(root.glob("*.safetensors")) + sorted((root / "engram").glob("*.safetensors")):
        shards[str(p.relative_to(root))] = {"bytes": p.stat().st_size, "header_sha256": header_sha256(p)}
    sizes = {str(p.relative_to(root)): p.stat().st_size
             for p in [root / "experts.bin", *sorted((root / "engram").glob("*.bin"))] if p.exists()}
    return {"identity_files": checkpoint_identity(root), "shards": shards, "sizes": sizes}


def build_view(dest, pack_dir, release_model_dir, *, engram_dir=None):
    """dest/ ← symlinks: pack model files, release token map, and engram/ (a DIRECTORY link when engram_dir is the
    release engram dir, so the spec's path-containment check holds)."""
    dest, pack, rel = Path(dest).expanduser(), Path(pack_dir).expanduser(), Path(release_model_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    for pattern in PACK_FILES_GLOBS:
        matches = sorted(pack.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"{pack}/{pattern}")
        for src in matches:
            link = dest / src.name
            if not link.exists():
                link.symlink_to(src)
    for name in TOKEN_MAP_FILES:
        link = dest / name
        if not link.exists():
            link.symlink_to(rel / name)
    eng = Path(engram_dir).expanduser() if engram_dir else rel / "engram"
    link = dest / "engram"
    if not link.exists():
        link.symlink_to(eng, target_is_directory=True)
    return dest


def compare_to_binding(identity: dict, binding: dict, *, skip_missing_shards=False) -> list:
    """Differences between a computed pack_identity and a binding's `model` block (empty list = identical)."""
    want = binding["model"]
    diffs = []
    if identity["identity_files"] != want["identity_files"]:
        diffs.append(("identity_files", identity["identity_files"], want["identity_files"]))
    for k, v in want["shards"].items():
        got = identity["shards"].get(k)
        if got is None:
            if not skip_missing_shards:
                diffs.append(("missing shard", k))
        elif got != v:
            diffs.append(("shard", k, got, v))
    for k in identity["shards"]:
        if k not in want["shards"]:
            diffs.append(("extra shard", k))
    if identity["sizes"] != want["sizes"]:
        diffs.append(("sizes", identity["sizes"], want["sizes"]))
    return diffs


def load_binding(cache_dir) -> dict:
    return json.loads((Path(cache_dir).expanduser() / "binding.json").read_text())["binding"]
