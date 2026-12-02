#!/usr/bin/env python3
"""Pure-stdlib CPU-only Engram extractor for a host holding stock DeepSeek-V4.1-Flash-1017 shards 00047/00048.

Zero external dependencies (no numpy required on the remote host) and zero GPU usage:
  1. `--out-modules`: copies the 6 tiny non-embedding Engram module tensors (~60 MB) from
     shards 00047/00048 into a single `engram_modules.safetensors` file.
  2. `--plan <plan.json> --out-blob <blob.bin>`: reads the exact sorted unique row IDs
     pre-hashed on the training Mac from shards 00047/00048 via threaded `os.pread` and
     writes a compact binary blob (264 bytes/unique row) for transfer back to the Mac!
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def _read_header(path: Path) -> tuple[int, dict]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return 8 + n, hdr


def extract_modules(snapshot_dir: Path, config: dict, out_path: Path) -> None:
    idx = json.loads((snapshot_dir / "model.safetensors.index.json").read_text())["weight_map"]
    want = []
    for lid in config["engram_layer_ids"]:
        pfx = f"layers.{lid}.engram."
        for k in sorted(idx):
            if k.startswith(pfx) and ".embed." not in k:
                want.append((k, snapshot_dir / idx[k]))
    if not want:
        raise RuntimeError("No Engram module tensors found in weight_map")
    hdr_out, offset, blobs = {}, 0, []
    cache: dict[Path, tuple[int, dict]] = {}
    for k, path in want:
        if path not in cache:
            cache[path] = _read_header(path)
        base, hdr = cache[path]
        meta = hdr[k]
        o0, o1 = meta["data_offsets"]
        with path.open("rb") as f:
            f.seek(base + o0)
            raw = f.read(o1 - o0)
        hdr_out[k] = {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
        blobs.append(raw)
    hbytes = json.dumps(hdr_out, separators=(",", ":")).encode()
    hbytes += b" " * ((8 - len(hbytes) % 8) % 8)
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)
    os.replace(tmp, out_path)
    print(f"Wrote {out_path} ({len(want)} tensors, {offset / 1e6:.2f} MB): {[k for k, _ in want]}", flush=True)


def extract_rows_blob(snapshot_dir: Path, config: dict, plan_path: Path, out_dir: Path, workers: int) -> None:
    """Read global unique Engram row IDs per layer from plan.json and write `<out_dir>/engram_L{lid}.bin`."""
    idx = json.loads((snapshot_dir / "model.safetensors.index.json").read_text())["weight_map"]
    plan = json.loads(plan_path.read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    ident_sizes = {}
    for i, lid in enumerate(config["engram_layer_ids"]):
        t0 = time.time()
        unique_ids: list[int] = plan[str(lid)]
        wk = f"layers.{lid}.engram.embed.weight"
        sk = f"layers.{lid}.engram.embed.scale"
        wpath = snapshot_dir / idx[wk]
        spath = snapshot_dir / idx[sk]
        wb, wh = _read_header(wpath)
        sb, sh = _read_header(spath)
        wm, sm = wh[wk], sh[sk]
        nrows = int(config["engram_num_embeddings"][i])
        assert wm["dtype"] == "F8_E4M3" and wm["shape"] == [nrows, 256], wm
        assert sm["dtype"] == "F8_E8M0" and sm["shape"] == [nrows, 8], sm
        w0 = wb + wm["data_offsets"][0]
        s0 = sb + sm["data_offsets"][0]
        ident_sizes[str(lid)] = nrows * 264

        out_bin = out_dir / f"engram_L{lid}.bin"
        tmp = out_dir / f".engram_L{lid}.bin.tmp"
        fd_w = os.open(wpath, os.O_RDONLY)
        fd_s = os.open(spath, os.O_RDONLY)
        chunk_rows = 65536
        total_bytes = 0
        try:
            with tmp.open("wb") as fout:
                fd_out = fout.fileno()
                for c0 in range(0, len(unique_ids), chunk_rows):
                    sub = unique_ids[c0 : c0 + chunk_rows]
                    n_sub = len(sub)
                    buf = bytearray(n_sub * 264)
                    mv = memoryview(buf)

                    def read_slice(indices, _sub=sub, _mv=mv):
                        for pos in indices:
                            rid = _sub[pos]
                            off = pos * 264
                            _mv[off : off + 256] = os.pread(fd_w, 256, w0 + rid * 256)
                            _mv[off + 256 : off + 264] = os.pread(fd_s, 8, s0 + rid * 8)

                    if workers > 1 and n_sub > 1:
                        with ThreadPoolExecutor(workers) as pool:
                            list(pool.map(read_slice, [range(w, n_sub, workers) for w in range(workers)]))
                    else:
                        read_slice(range(n_sub))
                    fout.write(buf)
                    total_bytes += len(buf)
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        fout.flush()
                        os.posix_fadvise(fd_out, 0, 0, os.POSIX_FADV_DONTNEED)
                        os.posix_fadvise(fd_w, 0, 0, os.POSIX_FADV_DONTNEED)
                        os.posix_fadvise(fd_s, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd_w)
            os.close(fd_s)
        os.replace(tmp, out_bin)
        print(f"[engram] L{lid}: {len(unique_ids)} unique rows ({total_bytes / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    (out_dir / "table_identity.json").write_text(json.dumps({"source": "hf-safetensors", "sizes": ident_sizes}, sort_keys=True) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out-modules", default=None)
    ap.add_argument("--plan", default=None, help="JSON mapping str(layer_id) -> sorted list of unique row IDs")
    ap.add_argument("--out-rows-dir", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    snap = Path(a.snapshot).expanduser()
    raw_cfg = json.loads((snap / "config.json").read_text())
    cfg = raw_cfg.get("text_config", raw_cfg)
    if a.out_modules:
        extract_modules(snap, cfg, Path(a.out_modules).expanduser())
    if a.plan and a.out_rows_dir:
        extract_rows_blob(snap, cfg, Path(a.plan).expanduser(), Path(a.out_rows_dir).expanduser(), a.workers)


if __name__ == "__main__":
    main()
