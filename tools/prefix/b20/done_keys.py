"""print the row keys (from rows npz) that have an entry in any of the given cache dirs."""
import json, sys
from pathlib import Path
import numpy as np
z = np.load(sys.argv[1])
want = {z[k].astype("<i8").tobytes().hex(): k[4:] for k in z.files}
for d in sys.argv[2:]:
    for f in Path(d).glob("*/entry.json"):
        try:
            hx = json.loads(f.read_text())["key"]["tokens_hex"]
        except Exception:
            continue
        if hx in want:
            print(want[hx])
