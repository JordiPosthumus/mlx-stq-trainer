#!/bin/bash
# M5 Max Tier A adoption suite (coordinator 2026-10-31 step 2). Runs INSIDE tools/with_gpu_lock.sh (one lock for all).
# Every step records its rc and continues; nothing is deleted; all outputs go to a fresh dir given as $1.
set -euo pipefail
OUT="${1:?out dir}"
mkdir -p "$OUT"
H="$HOME/kforge-mlxtrainer"
T="$H/tree-r0pin"
PY="$H/.venv/bin/python"
export MLX_METAL_GPU_ARCH=applegpu_g16s
export KFORGE_PACK="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
export KFORGE_REFS="$HOME/kforge-parity/refs"
export PYTHONPATH="$T/src"
SUM="$OUT/summary.txt"
cd "$T"

step() {  # step <name> <cmd...>: run, log, record rc + seconds; never abort the suite
  local name="$1"; shift
  local t0 rc
  t0=$(date +%s)
  echo "$(date '+%F %T') START $name" >> "$SUM"
  rc=0
  "$@" > "$OUT/$name.log" 2>&1 || rc=$?
  echo "$(date '+%F %T') END $name rc=$rc s=$(( $(date +%s) - t0 )) load1=$(sysctl -n vm.loadavg | awk '{print $2}')" >> "$SUM"
}

{
  echo "host $(hostname) $(sw_vers -productVersion) $(sw_vers -buildVersion)"
  cat "$T/BUILD_STAMP.json"
  pmset -g batt | head -2
  pmset -g therm 2>/dev/null | tail -3 || true
  /bin/bash "$HOME/experiments/sushi/scripts/gpu-lock.sh" status || true
  ps -axo pid,command | grep -E 'sushi|gen_only|dev40|m5_step' | grep -v grep || true
} > "$OUT/env.txt" 2>&1

NAXPY='import json,os,mlx.core as mx
from exl3_mlx.precision import fp32_matmul_rel_err
print(json.dumps({"MLX_METAL_GPU_ARCH": os.environ.get("MLX_METAL_GPU_ARCH"), "device": mx.device_info(), "fp32_matmul_rel_err": fp32_matmul_rel_err()}, default=str))'
step nax_native env -u MLX_METAL_GPU_ARCH "$PY" -c "$NAXPY"
step nax_g16s "$PY" -c "$NAXPY"

# s/row at the launch settings (r64, all sites, kept FFN side, rows-per-pass 2), same smoke path Vejas used
step time_rpp2 "$PY" tools/r0_train.py --pack "$H/pack-subset" --entries "$H/entries/sweep-time" --smoke-cache 4 \
  --rank 64 --alpha 128 --groups-per-step 2 --max-epochs 2 --max-steps 2 --rows-per-pass 2 \
  --base-identity tools/base_identity_stq175.json --out "$OUT/time-rpp2"
step batch_equiv_r64 "$PY" tools/batch_equiv.py --pack "$H/pack-subset" --entries "$H/entries/sweep-time" --rank 64 \
  --out "$OUT/batch_equiv_r64.json"
step p16_determinism "$PY" tools/p16_determinism.py --pack "$H/pack-subset" --entries "$H/entries/sweep-time" \
  --adapter "$KFORGE_REFS/adapter-default-init.safetensors" --length 3000 --runs 2 --scatter band \
  --out "$OUT/p16_determinism.json"
step fd_chain "$PY" -m pytest -q -p no:cacheprovider tests/test_block_chain_fd.py
step p13_exit_forced "$PY" tools/p13_exit.py --pack "$KFORGE_PACK" --refs "$KFORGE_REFS" \
  --compare "$HOME/kforge-parity/compare.py" --forced --out "$OUT/p13_forced"
step p13_isolate "$PY" tools/p13_isolate.py --pack "$KFORGE_PACK" --refs "$KFORGE_REFS" \
  --compare "$HOME/kforge-parity/compare.py" --out "$OUT/p13_isolate"
# M5 Max vs Vejas (M5 Pro) reference distance on 3 real round-0 rows (refs are per chip class; this is information)
step xchip_ref "$PY" tools/r0_reference.py --pack "$H/pack-subset" --entries "$H/optB/entries" \
  --data "$H/optB/r0data/round0.rows.jsonl" --ref-dir "$OUT/xchip-ref"
step xchip_cmp "$PY" -c 'import sys,glob,os,json,numpy as np
for f in sorted(glob.glob(os.path.expanduser("~/kforge-mlxtrainer/optB/vejas-ref/*.npy"))):
    g=os.path.join(sys.argv[1],os.path.basename(f)); a=np.load(f)
    if not os.path.exists(g): print("MISSING",os.path.basename(f)); continue
    b=np.load(g); same=a.tobytes()==b.tobytes()
    d=np.abs(a.astype(np.float64)-b) if a.shape==b.shape else None
    print(json.dumps({"row":os.path.basename(f),"byte_identical":same,"n":int(a.size),
      "max_abs":None if d is None else float(d.max()),"mean_abs":None if d is None else float(d.mean()),
      "sum_delta":None if d is None else float(b.astype(np.float64).sum()-a.astype(np.float64).sum())}))' "$OUT/xchip-ref"
step pytest_gpu "$PY" -m pytest -q -p no:cacheprovider -m "gpu and not legacy" tests
step pytest_r0_cpu "$PY" -m pytest -q -p no:cacheprovider tests/test_r0_flags.py tests/test_r0_gaw.py \
  tests/test_r0_producers.py tests/test_r0_refdir.py tests/test_r0_round0.py tests/test_r0_valguard.py tests/test_power.py \
  tests/test_block_synthetic.py tests/test_precision.py
step time_rpp1 "$PY" tools/r0_train.py --pack "$H/pack-subset" --entries "$H/entries/sweep-time" --smoke-cache 4 \
  --rank 64 --alpha 128 --groups-per-step 2 --max-epochs 2 --max-steps 2 --rows-per-pass 1 \
  --base-identity tools/base_identity_stq175.json --out "$OUT/time-rpp1"
echo "$(date '+%F %T') SUITE DONE" >> "$SUM"
