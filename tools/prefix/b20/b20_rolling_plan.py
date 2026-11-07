"""Plan one round of the rolling B20 delete (read-only). Prints 'KEEP <reason> <n> <sample>' lines and one
'CAND <dir> <state sha256> <entry.json sha256> <tokens_hex> <bytes>' line per deletable entry dir:
a complete entry dir (entry.json + state.safetensors, no staging), older than 15 min, not in the KEEP lists, whose
state.safetensors sha256 (recomputed here) equals its receipt. A receipt mismatch is never a candidate (KEEP).
  b20_rolling_plan.py <out_studio> <keep list> [<keep list> ...]"""
import hashlib, json, re, sys, time
from pathlib import Path

out = Path(sys.argv[1])
keep = set()
for f in sys.argv[2:]:
    p = Path(f)
    if p.exists():
        keep |= set(p.read_text().split())
now = time.time()
kept = {"keep_list": [], "fresh": [], "incomplete": [], "receipt_mismatch": []}
cands = []


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


for d in sorted(out.iterdir()):
    if not d.is_dir() or not re.fullmatch(r"[0-9a-f]{64}", d.name):
        continue
    e, s = d / "entry.json", d / "state.safetensors"
    if d.name in keep:
        kept["keep_list"].append(d.name); continue
    if not (e.exists() and s.exists()):
        kept["incomplete"].append(d.name); continue
    if now - max(e.stat().st_mtime, s.stat().st_mtime, d.stat().st_mtime) < 900:
        kept["fresh"].append(d.name); continue
    rec = json.loads(e.read_text())
    ss = sha(s)
    if rec.get("sha256") != ss:
        kept["receipt_mismatch"].append(d.name); continue
    by = sum(f.stat().st_size for f in d.iterdir())
    cands.append((d.name, ss, sha(e), rec["key"]["tokens_hex"], by))
for k, v in kept.items():
    print(f"KEEP {k} {len(v)} {' '.join(x[:12] for x in v[:4])}")
for c in cands:
    print("CAND " + " ".join(str(x) for x in c))
