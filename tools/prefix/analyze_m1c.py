"""M1c analysis: chaos (1-ulp perturbation growth) vs batched-vs-per-sequence divergence, layer by layer, from
cpu_spec_ref.py's metrics.jsonl (+ threeway_vs_3090.json).

Pre-stated reading (written before the run, review F1.3):
- CHAOS: if a single bf16-ulp perturbation of one element grows to an h mean-rel of the same order as O12's
  grouped-vs-alone difference (~0.18 mean-rel, ~98% of elements differing) by layer 35, O12-sized differences are
  explainable as amplified rounding noise.
- BATCHED: batched=True vs batched=False must be bit-identical everywhere EXCEPT through the routed-MoE GEMM shape
  (spec docstring). The first differing layer is reported; if its first difference is NOT confined to last-bit-level
  changes of the MoE output (e.g. a different router choice or values far beyond 1 ulp at the first differing
  layer), that is evidence of a cross-row leak, not rounding.
- If batched divergence by layer 35 is much LARGER than the chaos curve at the same layer, something beyond rounding
  noise is involved; if it is of the same order, grouped entries differ by amplified noise only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main(out_dir):
    out = Path(out_dir)
    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines() if l.strip()]
    print(f"{'L':>3} {'chaos h_frac':>12} {'chaos rel':>10} {'chaos flips':>11} | {'bat R1 h_frac':>13} "
          f"{'bat R1 rel':>10} {'R1 flips':>9} | {'bat R2 h_frac':>13} {'bat R2 rel':>10}")
    first = {}
    for r in rows:
        c, b1, b2 = r["chaos_R1p_vs_R1"], r["batched_vs_unbatched_R1"], r["batched_vs_unbatched_R2"]
        for k, m in (("chaos", c), ("b1", b1), ("b2", b2)):
            if k not in first and m["h_frac_diff"] > 0:
                first[k] = r["layer"]
        print(f"{r['layer']:>3} {c['h_frac_diff']:>12.6f} {c['h_rel_mean_max'][0]:>10.2e} "
              f"{c.get('route_token_flip_frac', float('nan')):>11.5f} | {b1['h_frac_diff']:>13.6f} "
              f"{b1['h_rel_mean_max'][0]:>10.2e} {b1.get('route_token_flip_frac', float('nan')):>9.5f} | "
              f"{b2['h_frac_diff']:>13.6f} {b2['h_rel_mean_max'][0]:>10.2e}")
    print("first layer with any h difference:", first)
    tw = out / "threeway_vs_3090.json"
    if tw.exists():
        print("CPU-spec vs 3090 (final states):", json.dumps(json.loads(tw.read_text()), indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
