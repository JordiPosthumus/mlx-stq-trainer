"""One-pass proof that sushi's planar Engram container equals the release tables row for row (review F5).

For each Engram layer: stream engram-L{l}.bin (records of 264 B = 256 code bytes ‖ 8 scale bytes) and the
container's `embed.weight` (F8_E4M3 [rows, 256]) and `embed.scale` (F8_E8M0 [rows, 8]) planes in matching row
chunks, rebuild the records from the planes, and compare bytes chunk by chunk. Records sha256 of the release file
and of the reconstructed record stream (they must be equal) plus the container file's own planes' sha256.
Read-only. Run on the host holding both (M5 Max), in an M5 queue hold (it reads ~400 GB).

  python engram_container_proof.py --release DIR/engram --container DIR --out proof.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REC = 264


def header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return 8 + n, json.loads(f.read(n))


def prove(release_bin: Path, container: Path, layer: int, chunk_rows=1 << 20):
    base, h = header(container)
    w = h[f"layers.{layer}.engram.embed.weight"]
    s = h[f"layers.{layer}.engram.embed.scale"]
    rows = w["shape"][0]
    assert w["shape"] == [rows, 256] and s["shape"] == [rows, 8], (w, s)
    assert release_bin.stat().st_size == rows * REC, "release size mismatch"
    w0, s0 = base + w["data_offsets"][0], base + s["data_offsets"][0]
    h_rel, h_rec = hashlib.sha256(), hashlib.sha256()
    t0 = time.time()
    with release_bin.open("rb") as fr, container.open("rb") as fw, container.open("rb") as fs:
        fw.seek(w0)
        fs.seek(s0)
        done = 0
        while done < rows:
            n = min(chunk_rows, rows - done)
            a = fr.read(n * REC)
            codes = fw.read(n * 256)
            scales = fs.read(n * 8)
            if len(a) != n * REC or len(codes) != n * 256 or len(scales) != n * 8:
                raise RuntimeError(f"short read at row {done}")
            rec = np.concatenate([np.frombuffer(codes, np.uint8).reshape(n, 256),
                                  np.frombuffer(scales, np.uint8).reshape(n, 8)], axis=1).tobytes()
            if rec != a:
                ra = np.frombuffer(a, np.uint8).reshape(n, REC)
                rb = np.frombuffer(rec, np.uint8).reshape(n, REC)
                bad = np.where((ra != rb).any(axis=1))[0]
                return {"layer": layer, "equal": False, "first_bad_row": int(done + bad[0]), "rows_checked": done}
            h_rel.update(a)
            h_rec.update(rec)
            done += n
            if done % (32 << 20) < n:
                print(f"layer {layer}: {done}/{rows} rows {time.time() - t0:.0f}s", flush=True)
    return {"layer": layer, "equal": True, "rows": rows, "release_sha256": h_rel.hexdigest(),
            "reconstructed_sha256": h_rec.hexdigest(), "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--container", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rel, con = Path(a.release), Path(a.container)
    res = {"release_dir": str(rel), "container_dir": str(con), "layers": []}
    for layer, cfile in ((1, "engram-model-00047-of-00048.safetensors"), (14, "engram-model-00048-of-00048.safetensors")):
        r = prove(rel / f"engram-L{layer}.bin", con / cfile, layer)
        res["layers"].append(r)
        print(json.dumps(r), flush=True)
        if not r["equal"]:
            break
    res["equal"] = all(r["equal"] for r in res["layers"]) and len(res["layers"]) == 2
    Path(a.out).write_text(json.dumps(res, indent=1))
    sys.exit(0 if res["equal"] else 1)


if __name__ == "__main__":
    main()
