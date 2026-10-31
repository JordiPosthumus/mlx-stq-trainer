# Quarantined spike code (P1.2) — do not import from the trainer

These files measured cost, not numerics (REVIEW_MAC_TRAINER_P1 R3). They diverge from the spec (dsv41 at
docs/SPEC_PIN_dsv41-wide.sha256) and must not be imported by `src/` or by any trainer job:
- attention uses the current site's pre (spec: the LAGGED pre from the entry / previous layer);
- the FFN norm uses its own pre (spec: the attention site's pre);
- hc mix uses scale[0] for all three segments (spec: scale[0..2]); no +eps on pre; Sinkhorn order differs (spec: columns
  first, eps in the denominators); hc_post contracts comb untransposed (spec: `jk,jd->kd`);
- rope has no YaRN ramp / f64 table; no fp8/fp4 activation round trips (identity STE);
- the indexer uses argpartition (no tie policy; spec: stable, low index wins);
- routing is sampled iid from the layer's usage marginal; route weights are constants (spec: differentiable through
  gate.combine) — spike_layer2's backward also zeroes the routed output in the ffn_post VJP (d post2 wrong) and drops
  the route-weight gradient (R3 a/b);
- everything is fp32 (spec: fp32 inside ops, bf16 at op boundaries, D13).
Spec-faithful replacements live in src/exl3_mlx (hc.py, gate.py, ...), each with its parity test. The step skeleton
(step_skeleton.py, also here) is the R2/R3 vehicle: spec hc/gate/dtype policy, a corrected manual backward, still
approximate attention internals (rope without YaRN, no fp8/fp4 round trips), documented in its header.
