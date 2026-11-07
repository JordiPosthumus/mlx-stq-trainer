"""Pre-GO entry preflight (coordinator): from the SAME launch context as the main run (ssh + HUP ignored, no nohup,
with_gpu_lock), index the raw entries root exactly as the pinned trainer does (stqtrain.index_entries), then for every
frozen row (429 train + 82 val) read entry.json and the WHOLE state.safetensors, and check sha256(state) against both
entry.json's sha256 and the class MANIFEST.sha256 line. Any OSError (EPERM!) or mismatch -> exit 1.
  python r0_entry_preflight.py <entries root> <frozen dir> <out json> [manifest root (default: entries root)]"""
import hashlib, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.home() / "kforge-mlxtrainer/tree-r0pin/src"))
from exl3_mlx import stqtrain as T  # noqa: E402

root, fro, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
mroot = Path(sys.argv[4]) if len(sys.argv) > 4 else root
t0 = time.time()
res = {"root": str(root), "errors": [], "missing": [], "sha_mismatch": [], "manifest_mismatch": [], "read_bytes": 0}
man = {}
for m in mroot.glob("*/MANIFEST.sha256"):
    for line in m.read_text().splitlines():
        if "  " in line:
            sha, rel = line.split("  ", 1)
            man[(m.parent.name, rel.split("/")[0])] = sha
try:
    idx = T.index_entries(str(root))
except OSError as e:
    res["errors"].append(f"index_entries: {e}"); idx = {}
n = 0
for f in ("round0.rows.jsonl", "round0-val.rows.jsonl"):
    for i, l in enumerate((fro / f).read_text().splitlines()):
        if not l.strip():
            continue
        n += 1
        r = json.loads(l)
        d = idx.get(T.tokens_hex(r["input_ids"][:-1]))
        if d is None:
            res["missing"].append(f"{f}:{i}"); continue
        try:
            e = json.loads((Path(d) / "entry.json").read_text())
            h = hashlib.sha256()
            with open(Path(d) / "state.safetensors", "rb") as fh:
                while True:
                    b = fh.read(64 << 20)
                    if not b:
                        break
                    h.update(b); res["read_bytes"] += len(b)
            sha = h.hexdigest()
            if sha != e.get("sha256"):
                res["sha_mismatch"].append(f"{f}:{i} {d}")
            if man.get((Path(d).parent.name, Path(d).name)) != sha:
                res["manifest_mismatch"].append(f"{f}:{i} {d}")
        except OSError as ex:
            res["errors"].append(f"{f}:{i} {d}: errno {ex.errno} {ex.strerror}")
res.update(rows=n, indexed_entries=len(idx), manifest_lines=len(man), seconds=round(time.time() - t0, 1),
           ok=not (res["errors"] or res["missing"] or res["sha_mismatch"] or res["manifest_mismatch"]) and n == 511)
outp.write_text(json.dumps(res, indent=1))
print(json.dumps({k: (v if not isinstance(v, list) else (len(v), v[:3])) for k, v in res.items()}))
sys.exit(0 if res["ok"] else 1)
