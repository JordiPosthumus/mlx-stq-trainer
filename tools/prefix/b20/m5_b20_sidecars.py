"""B20 Engram sidecars on the M5 (CPU; copy of ct/m5_ct_sidecars.py for rows_b20.npz). Skips rows whose sidecar
exists (CT / round-1 sidecars are reused by key when present in the given extra dirs). Never deletes."""
import sys, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path.home() / "kforge-prefix/src/exl3_mlx/prefix"))
import engram_rows as er
R = Path("/Volumes/Mover/model-work/deepseek-v41-1017.noindex/model")
P = Path.home() / ".sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
cfg = er.text_config(P)
tm = er.load_token_map(Path.home() / "kforge-prefix/work/tok", cfg)
rel = er.ReleaseTables(R, cfg)
out = Path("/Volumes/Mover/model-work/kforge-prefix-b20/sidecars"); out.mkdir(parents=True, exist_ok=True)
z = np.load(Path.home() / "kforge-prefix/b20/rows_b20.npz")
keys = sorted(z.files)
t0 = time.time()
for i, name in enumerate(keys):
    k = name[4:]
    p = out / f"sidecar_{k}.npz"
    if p.exists():
        continue
    tmp = out / f".tmp_sidecar_{k}.npz"
    r = er.build_sidecar(tmp, z[name], tm, cfg, rel.layout, rel, workers=8)
    tmp.rename(p)
    print(i + 1, len(keys), k, r["key"][:16], round(time.time() - t0, 1), flush=True)
print("done", flush=True)
