"""B20 stream smoke: pick 2 groups whose 4 entries exist only in Mover out_studio; copy 3 to <MV>/stream_smoke; write the smoke rows file + the withheld entry name. argv: <H> <MV>"""
import json, os, sys, numpy as np, shutil
from pathlib import Path
sys.path.insert(0, os.path.expanduser('~/experiments/mlx-stq-trainer-cache/prefix-work/merged'))
from exl3_mlx.prefix.writer import entry_name
H = Path(sys.argv[1]); MV = Path(sys.argv[2])
rows = (H / 'b20data/b20.rows.jsonl').read_text().splitlines()
meta = json.loads((H / 'b20data/b20.rows.jsonl.meta.json').read_text()); meta = meta['rows'] if isinstance(meta, dict) else meta
st = {p.name for p in (MV / 'out_studio').iterdir() if (p / 'entry.json').exists()}
m5 = {p.name for p in (MV / 'out_m5').iterdir() if (p / 'entry.json').exists()}
pick = []
for i in range(0, len(rows), 2):
    names = [entry_name(np.asarray(json.loads(rows[j])['input_ids'][:-1], dtype=np.int64)) for j in (i, i + 1)]
    if all(n in st and n not in m5 for n in names) and len(set(names)) == 2:
        pick.append((i, names))
    if len(pick) == 2:
        break
assert len(pick) == 2, 'no two Studio-only groups'
sm = MV / 'stream_smoke'; sm.mkdir(exist_ok=True)
lines, mrows = [], []
for g, (i, names) in enumerate(pick):
    for j in (i, i + 1):
        lines.append(rows[j]); m = dict(meta[j]); m['group'] = g; mrows.append(m)
(H / 'b20data/stream_smoke.rows.jsonl').write_text('\n'.join(lines) + '\n')
(H / 'b20data/stream_smoke.rows.jsonl.meta.json').write_text(json.dumps(mrows))
allnames = [n for _, ns in pick for n in ns]
for n in allnames[:3]:
    if not (sm / n).exists():
        shutil.copytree(MV / 'out_studio' / n, sm / n)
(H / 'b20data/stream_smoke.withheld').write_text(allnames[3])
print('picked', [i for i, _ in pick], 'withheld', allnames[3][:12])
