#!/bin/bash
# c1 (per-expert LoRA, xexp) GPU validation on the M5 Max under ONE gpu-lock hold, inside a held foreground ssh with
# HUP ignored (coordinator 2026-11-01). Tree: tree-c1v (c1-xexp). Fresh output dir; nothing deleted; read-only on the
# frozen data, refs, pins and routing-080512.
#  (0) selection: SUITE-ONLY top-22 (all 134 train groups, counts) for xexp_gpu_check; the A'-config training runs use
#      the pinned S-off (310866d4) and the pinned init (98b3bb4d)
#  (1) xexp_gpu_check.py: zero-B identity on real rows (logprob + routes bitwise) AND vs the dcdd272 r0-ref arrays on 6
#      round-0 rows (2 pos / 2 incorrect / 2 compile; PLAN_C1 6 #2), rpp-2 batch equivalence (6 #4), autodiff (rtol 1e-4) + planted
#      w1/w3 swap caught, fp32 MoE FD (<= 3e-3), one-layer fwd+bwd 2-run bitwise
#  (2)+(3) ipo_code --sites xexp, 2 steps, twice, under the 8 GB cap: coupling on every row + 2-run bitwise determinism
#      (PLAN_C1 6 #4/#5). The soak (6 #7) runs later as a --capacity run once S-off and the init sha are frozen.
#  (4) cache-cap identity: GAW --sites xexp 2 steps with --mlx-cache-limit-gb 8 vs without, compare_r0smoke (bitwise)
set -uo pipefail
H=~/kforge-mlxtrainer; A=$H/adoption; T=$H/tree-c1v; PY=$H/.venv/bin/python; SM=$A/r0smoke
O=$A/c1-gpu-$(date +%H%M%S); mkdir -p $O; SUM=$O/summary.txt
export MLX_METAL_GPU_ARCH=applegpu_g16s PYTHONDONTWRITEBYTECODE=1
note() { echo "$(date '+%F %T') $*" | tee -a $SUM; }
note "tree $(cat $T/BUILD_STAMP.json)"
cd $T
GM=$H/runs/routing-080512/full/gate_mass.json
SEL=$O/select-top22-SUITE-ONLY.json   # all-134 counts: suite-only (identity / gradient / determinism checks)
$PY tools/select_experts.py $GM $SEL --mode topn --n 22 --report $O/select-report.json > $O/select.log 2>&1
note "suite-only select rc=$? sha $(shasum -a 256 $SEL | cut -c1-16)"
SOFF=$H/runs/c1-select/c1-experts-offline.trainer.json   # S-off (pinned CAPACITY_SHA select 310866d4)
INIT=$H/runs/c1-init/c1-xexp-init.safetensors          # pinned CAPACITY_SHA init 98b3bb4d
note "S-off $(shasum -a 256 $SOFF | cut -c1-16) init $(shasum -a 256 $INIT | cut -c1-16)"
COMMON="--pack $H/pack-subset --entries $H/ref-view --base-identity tools/base_identity_stq175.json --producer dsv41-cpu --val-binding d7b4a235b6c32f98851e295068f812573ca912cdbf5ea7b45df1940887ad1640 --train-bindings /Volumes/Mover/model-work/kforge-prefix-cache/round0/train_bindings.json --rank 16 --alpha 32 --lr 1e-4 --groups-per-step 4 --rows-per-pass 2 --sites xexp --expert-select $SOFF --init $INIT"
SMK="--data $SM/r0smoke.rows.jsonl --val $SM/r0smoke-val.rows.jsonl --seed 1031 --displacement-every 8 --max-epochs 1 --max-steps 2 --eval-every 1"
GAWX="--delivery-pos-min 0.02 --delivery-neg-max -0.015 --undosed-max 0.005 --delivery-span trained --delivery-groups 1"
tools/with_gpu_lock.sh c1-gpu -- /bin/bash -c "
  set -uo pipefail
  $PY tools/xexp_gpu_check.py --pack $H/pack-subset --entries $H/ref-view --data $SM/r0smoke.rows.jsonl --select $SEL --pin-data $H/r0data-frozen/round0.rows.jsonl --pin-entries /Volumes/Mover/model-work/kforge-prefix-cache/round0 --pin-ref-dir $H/r0-ref --out $O/xexp_check.json > $O/xexp_check.log 2>&1; echo \"xexp_check rc=\$?\" >> $SUM
  $PY tools/r0_train.py $COMMON $SMK --objective ipo_code --mlx-cache-limit-gb 8 --out $O/ipo-a > $O/ipo-a.log 2>&1; echo \"ipo-a rc=\$?\" >> $SUM
  $PY tools/r0_train.py $COMMON $SMK --objective ipo_code --mlx-cache-limit-gb 8 --out $O/ipo-b > $O/ipo-b.log 2>&1; echo \"ipo-b rc=\$?\" >> $SUM
  $PY tools/r0_train.py $COMMON $SMK $GAWX --mlx-cache-limit-gb 8 --out $O/gaw-cap > $O/gaw-cap.log 2>&1; echo \"gaw-cap rc=\$?\" >> $SUM
  $PY tools/r0_train.py $COMMON $SMK $GAWX --out $O/gaw-nocap > $O/gaw-nocap.log 2>&1; echo \"gaw-nocap rc=\$?\" >> $SUM
  $PY $A/compare_r0smoke.py $O/gaw-cap $O/gaw-nocap > $O/cap-compare.json 2>> $O/gaw-cap.log; echo \"cache-cap compare rc=\$? (0 = IDENTICAL)\" >> $SUM
" >> $SUM 2>&1
$PY - "$O" <<'PYEOF' >> $SUM 2>&1
import json, sys
from pathlib import Path
from safetensors.numpy import load_file
o = Path(sys.argv[1])
try:
    x = json.load(open(o / "xexp_check.json"))
    print("xexp_check:", {k: x[k]["PASS"] for k in ("zero_b", "zero_b_vs_pin", "batch_equiv_rpp2", "autodiff", "fd", "determinism") if k in x},
          "planted_caught", x["autodiff"]["planted_caught"], "autodiff max_rel", x["autodiff"]["max_rel"],
          "fd median/max", x["fd"]["median_rel"], x["fd"]["max_rel"], "PASS", x["PASS"])
except Exception as e:
    print("xexp_check: no verdict", e)
for run in ("ipo-a", "ipo-b"):
    st = [json.loads(l) for l in open(o / run / "log.jsonl") if '"event": "step"' in l]
    print(run, "steps", len(st), "coupled_rows", [e.get("coupled_rows") for e in st], "loss", [e.get("loss") for e in st],
          "xexp_dose_layers", [sorted((e.get("xexp_dose") or {}).keys()) for e in st])
same = True
for s in ("step-000001", "step-000002"):
    for f in ("adapter/adapter.safetensors", "optimizer.safetensors"):  # optimizer = Adam m.* and v.* per tensor
        A, B = load_file(str(o / "ipo-a/ckpt" / s / f)), load_file(str(o / "ipo-b/ckpt" / s / f))
        same &= sorted(A) == sorted(B) and all(A[k].tobytes() == B[k].tobytes() for k in A)
    same &= (o / "ipo-a/ckpt" / s / "state.json").read_bytes() == (o / "ipo-b/ckpt" / s / "state.json").read_bytes()
print("ipo 2-run bitwise determinism (adapter + Adam m/v + state):", same)
st = [json.loads(l) for l in open(o / "ipo-a" / "log.jsonl") if '"event": "step"' in l]
u = [e["update_over_lr"]["median"] for e in st if e.get("step") in (1, 2)]
print("A' suite 2-step median |dtheta|/lr (3'(i) reference):", sum(u) / len(u) if len(u) == 2 else None,
      "step-1 b_step median:", (st[0].get("b_step_mean_over_lr") or {}).get("median") if st else None,
      "grad_norm/clip:", [(e.get("grad_norm"), e.get("clip_fired")) for e in st])
PYEOF
note "C1 GPU SUITE DONE -> $O"
