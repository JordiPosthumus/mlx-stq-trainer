#!/bin/bash
# Main 4xH200 run (pod side), unattended. Phases, each logged to /workspace/main.log; DONE gets the exit status on ANY
# exit (EXIT trap). Results under /workspace/main/results (the M5 launcher copies them every few minutes).
#   P0 preflight (driver >= 580, 4 GPUs, disk)      P1 install (uv, vllm 0.34.0 cu130, plugin)
#   P2 download the official checkpoint (pinned revision) to local NVMe, sizes checked against the HF listing
#   P3 stock server (plugin, no export): held-out NLL on pilot-val / evalset-code / evalset-agent
#   P4 until the B export arrives (/workspace/exports/READY): stock LiveCodeBench calibration (hard80, seed 42)
#   P5 loop server (export, T=2, LoopCD 0.25 first): the same NLL sets -> GATE (fail = stop, rc 10)
#   P6 LiveCodeBench hard80 x seeds 42..45, DeepInfra's settings (effort high, 32768, temperature 1, top_p 1)
# Expects (pushed by the launcher): /workspace/main/{plugin,lcb,items/{pilot-val,evalset-code,evalset-agent}},
# /workspace/main/lcb/{lcb_eval.py,hard80.jsonl,hard80.txt}; later /workspace/exports/<name>/ + READY (name inside).
# The PID file is written HERE (the launcher waits for it), after clearing a stale DONE/PID from an earlier attempt.
# MAIN_DIR / MAIN_LOG override the paths (local tests only).
set -uo pipefail
W=${MAIN_DIR:-/workspace/main}
rm -f $W/DONE $W/PID  # a DONE from a previous attempt must not count
echo $$ > $W/PID
R=$W/results; M=/workspace/model; mkdir -p $R; cd $W
exec > >(tee -a ${MAIN_LOG:-/workspace/main.log}) 2>&1
log() { echo "$(date '+%F %T') [main] $*"; }
finish() { echo $1 > $W/DONE; log "done rc=$1"; exit $1; }
# After the job ends, a detached deadline removes the pod if it still exists COLLECT_DEADLINE_S (15 min) later, i.e.
# nobody collected + deleted it (the Mac may be asleep); a normal delete kills it with the pod. Logs either way.
collector_deadline() {
  setsid nohup bash -c '
    L=$1; D=$2
    log() { echo "$(date "+%F %T") [collector-deadline] $*" >> $L; }
    if [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; then  # an ssh-started job may lack the pod env
      while IFS= read -r kv; do case $kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export "$kv" ;; esac
      done < <(tr "\0" "\n" < /proc/1/environ 2>/dev/null)
    fi
    log "armed: remove the pod in $D s unless it is deleted first; runpodctl $(command -v runpodctl || echo MISSING); RUNPOD_POD_ID ${RUNPOD_POD_ID:-MISSING}"
    sleep $D
    if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
      log "the pod still exists $D s after the job ended: runpodctl remove pod $RUNPOD_POD_ID"
      runpodctl remove pod "$RUNPOD_POD_ID" >> $L 2>&1; log "runpodctl rc=$?"
    else
      log "the pod still exists $D s after the job ended, but runpodctl or RUNPOD_POD_ID is missing: cannot remove it"
    fi' collector-deadline $W/collector_deadline.log ${COLLECT_DEADLINE_S:-900} >/dev/null 2>&1 </dev/null &
  log "collector deadline armed: pod removal in ${COLLECT_DEADLINE_S:-900} s unless deleted first ($W/collector_deadline.log)"
}
TICK=
trap 'rc=$?; [ -f $W/DONE ] || { echo ${rc:-99} > $W/DONE; log "exited rc=${rc:-99} without finish"; }; [ -z "$TICK" ] || kill $TICK 2>/dev/null; collector_deadline' EXIT
# progress <label> <path>... -- <cmd...>: run a long, quiet step with a log line every 30 s while <paths> keep changing
# (silent once they stop changing for 10 min, so a hung step still looks stalled to the supervisor)
progress() {
  local label=$1; shift; local paths=(); while [ "$1" != "--" ]; do paths+=("$1"); shift; done; shift
  ( t0=$(date +%s); last=; still=0
    while sleep 30; do
      kb=$(du -sk "${paths[@]}" 2>/dev/null | awk '{s += $1} END {print s + 0}')
      if [ "$kb" != "$last" ]; then last=$kb; still=0; else still=$((still + 30)); fi
      [ $still -lt 600 ] && log "$label: $(( $(date +%s) - t0 )) s, $((kb / 1024)) MB"
    done ) & TICK=$!
  "$@"; local rc=$?
  kill $TICK 2>/dev/null; wait $TICK 2>/dev/null; TICK=
  return $rc
}
REPO=deepseek-ai/DeepSeek-V4.1-Flash-1017; REV=08c8657f02291e11b6f6b63e0e16014f8e748518
GATE_PILOT_REL=${GATE_PILOT_REL:--0.05}; GATE_CODE_REL=${GATE_CODE_REL:-0.01}

log "P0 preflight; $(timeout 20 nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | head -1)"
drv=$(timeout 20 nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[[ $drv =~ ^[0-9]+$ ]] && [ "$drv" -ge 580 ] || { log "driver '$drv' < 580 (or nvidia-smi failed)"; finish 2; }
ng=$(timeout 20 nvidia-smi -L | wc -l); [ "$ng" -ge 4 ] || { log "$ng GPUs < 4"; finish 2; }
free_gb=$(df -BG --output=avail /workspace | tail -1 | tr -dc 0-9); [ "$free_gb" -ge 600 ] || { log "disk ${free_gb}G < 600G"; finish 2; }
log "host RAM $(free -g | awk '/Mem:/ {print $2}') GB, disk ${free_gb} GB, $ng GPUs"

log "P1 install"
UV=
for how in venv uvseed script; do
  case $how in
    venv)   python3 -m venv $W/uvenv >/dev/null 2>&1 && $W/uvenv/bin/pip install -q -U uv && UV=$W/uvenv/bin/uv ;;
    uvseed) command -v uv >/dev/null && uv venv -q --seed $W/uvenv2 && $W/uvenv2/bin/pip install -q -U uv && UV=$W/uvenv2/bin/uv ;;
    script) curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$W/uvbin UV_NO_MODIFY_PATH=1 sh >/dev/null && UV=$W/uvbin/uv ;;
  esac
  [ -n "$UV" ] && $UV --version && break
  log "uv via $how failed"; UV=
done
[ -n "$UV" ] || finish 3
[ -x $W/venv/bin/python ] || $UV venv -q -p 3.12 $W/venv
. $W/venv/bin/activate
UVC=${UV_CACHE_DIR:-$HOME/.cache/uv}
progress "installing vllm" $W/venv $UVC -- $UV pip install "vllm==0.34.0" --torch-backend=cu130 \
  || progress "installing vllm (cu130 index)" $W/venv $UVC -- $UV pip install "vllm==0.34.0" \
       --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple \
       --index-strategy unsafe-best-match || finish 3
progress "installing the plugin" $W/venv $UVC -- $UV pip install -e $W/plugin "huggingface_hub[hf_xet]" || finish 3
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
python -c "from vllm.platforms import current_platform as p; import vllm._C_stable_libtorch; print('platform', p.device_name)" \
  || { log "vLLM CUDA extension does not import"; finish 3; }
# NVRTC: vLLM's JIT kernels dlopen libnvrtc-builtins.so.13.0, which lives in the venv's nvidia/ wheels and is not on the
# loader path (2026-11-28 probe: "nvrtc: error: failed to open libnvrtc-builtins.so.13.0"). Find it (install the
# cu13 NVRTC wheel if absent), export its dir, and dlopen it now so a miss fails here, not at server start.
nvrtc_dir() { python - <<'PYN'
import glob, os, site
for sp in site.getsitepackages():
    hits = sorted(glob.glob(os.path.join(sp, "nvidia", "**", "libnvrtc-builtins.so.13*"), recursive=True))
    if hits:
        print(os.path.dirname(hits[0])); break
PYN
}
NVRTC_DIR=$(nvrtc_dir)
[ -n "$NVRTC_DIR" ] || { $UV pip install "nvidia-cuda-nvrtc>=13.0,<14"; NVRTC_DIR=$(nvrtc_dir); }
[ -n "$NVRTC_DIR" ] || { log "libnvrtc-builtins.so.13 not found in the venv"; finish 3; }
export LD_LIBRARY_PATH=$NVRTC_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
# DeepGEMM / deep_jit JIT-compiles with nvcc and needs >= 12.9 (2026-11-28 probe: "NVCC version must be at least 12.9"
# on the cu12.8 image). The launchers use a CUDA 13.0 image; verify the toolkit before any server starts.
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}; export PATH=$CUDA_HOME/bin:$PATH
nv=$(nvcc --version 2>/dev/null | grep -o 'release [0-9]*\.[0-9]*' | awk '{print $2}')
log "nvcc ${nv:-missing} at $CUDA_HOME"
python3 -c "import sys; v=tuple(int(x) for x in '${nv:-0.0}'.split('.')); sys.exit(0 if v >= (12, 9) else 1)" \
  || { log "nvcc ${nv:-missing} < 12.9: DeepGEMM JIT will fail; wrong image"; finish 3; }
python -c "import ctypes, glob; [ctypes.CDLL(f) for f in sorted(glob.glob('$NVRTC_DIR/libnvrtc*.so*'))]; print('nvrtc ok: $NVRTC_DIR')" \
  || { log "NVRTC libraries do not load"; finish 3; }

log "P2 download $REPO@$REV"
if [ ! -f $M/.complete ]; then
  mkdir -p $M
  progress "downloading $REPO" $M -- env HF_XET_HIGH_PERFORMANCE=1 hf download $REPO --revision $REV --local-dir $M \
    --max-workers 32 || finish 4
  python - <<PY || finish 4
import json, os, urllib.request
api = json.load(urllib.request.urlopen("https://huggingface.co/api/models/$REPO/revision/$REV?blobs=true"))
bad = [(s["rfilename"], s.get("size"), os.path.getsize(os.path.join("$M", s["rfilename"])) if os.path.exists(os.path.join("$M", s["rfilename"])) else None)
       for s in api["siblings"] if s.get("size") is not None]
bad = [b for b in bad if b[1] != b[2]]
print("files", len(api["siblings"]), "size mismatches", bad[:5])
raise SystemExit(1 if bad else 0)
PY
  touch $M/.complete
fi
log "P2 done: $(du -sh $M | cut -f1)"

COMMON=(--tensor-parallel-size 4 --enforce-eager --no-swa-bounded-replay --no-enable-prefix-caching
        --engram-config '{"cpu_offload":true}' --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41
        --kv-cache-dtype fp8 --max-model-len 36864 --max-num-seqs 64 --gpu-memory-utilization 0.90
        --compilation-config '{"fast_moe_cold_start": false}' --served-model-name dsv41 --port 8000)
export VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
SPID=
start_server() {  # name, env...
  local name=$1; shift
  log "server $name: starting"
  env "$@" vllm serve $M "${COMMON[@]}" > $W/serve_$name.log 2>&1 & SPID=$!
  echo $SPID > $W/SERVER_PID
  for i in $(seq 1 3600); do curl -sf localhost:8000/health >/dev/null && { log "server $name: ready after ${i}s"; return 0; }
    kill -0 $SPID 2>/dev/null || { log "server $name died"; tail -30 $W/serve_$name.log; return 1; }; sleep 1; done
  log "server $name: not ready in 1h"; return 1
}
stop_server() { [ -n "$SPID" ] && kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; SPID=; sleep 5; }
NLL="python $W/plugin/tools/vllm_nll.py"
score_sets() {  # arm, spec
  for s in pilot-val evalset-code evalset-agent; do
    c=16; [ $s = evalset-agent ] && c=4
    $NLL score --model dsv41 --items $W/items/$s/items.jsonl --arm $1 --spec "$2" --out $R/nll --concurrency $c \
      || log "nll $1 $s: some items failed (see errors file)"
  done
}
LCB() {  # arm, seed, out
  python $W/lcb/lcb_eval.py --server http://127.0.0.1:8000 --model dsv41 --problems $W/lcb/hard80.jsonl \
    --ids $W/lcb/hard80.txt --arm $1 --seed $2 --effort high --max-tokens 32768 --temperature 1.0 --top-p 1.0 \
    --concurrency 16 --out $3
}

log "P3 stock server + held-out NLL"
start_server stock || finish 5
score_sets stock "official $REPO@$REV via vllm 0.34 plugin, no export (stock), TP4 eager"

log "P4 waiting for the export; stock LiveCodeBench calibration meanwhile"
LCB vllm-stock 42 $R/lcb-stock-s42 > $W/lcb_stock.log 2>&1 & CAL=$!
while [ ! -f /workspace/exports/READY ]; do
  kill -0 $CAL 2>/dev/null || { log "stock calibration finished before the export arrived"; break; }
  sleep 20
done
while [ ! -f /workspace/exports/READY ]; do sleep 20; done   # (the supervisor stalls+deletes this pod if it idles)
kill $CAL 2>/dev/null; wait $CAL 2>/dev/null
EXP=/workspace/exports/$(cat /workspace/exports/READY)
log "export $EXP arrived"
stop_server

log "P5 loop server (T=2, LoopCD off) + held-out NLL + gate"
# LoopCD OFF (2026-11-28 design review: at T=2 ref=first it extrapolates the adapter, not the loop, and hurt thinking)
start_server loop VLLM_LOOPED_DSV41_EXPORT=$EXP VLLM_LOOPED_DSV41_DEPTH=2 || finish 6
grep -m1 "looped DSV4.1" $W/serve_loop.log || { log "loop not installed in the server"; finish 6; }
score_sets loop "$EXP T=2 no LoopCD on official $REPO@$REV, TP4 eager"
for s in pilot-val evalset-code evalset-agent; do
  $NLL compare --out $R/nll --base stock --arm loop --items $W/items/$s/items.jsonl > $R/compare_$s.json || true
done
python - <<PY || finish 10
import json
def g(s):
    return json.load(open("$R/compare_" + s + ".json"))["groups"]["all"]
pv, code = g("pilot-val"), g("evalset-code")
ok = pv["rel"] <= $GATE_PILOT_REL and pv["sign_p"] <= 0.05 and code["rel"] <= $GATE_CODE_REL
print("GATE", "PASS" if ok else "FAIL", "pilot-val rel %.4f (wins %d / losses %d, p %.3g), code rel %.4f"
      % (pv["rel"], pv["wins"], pv["losses"], pv["sign_p"], code["rel"]))
raise SystemExit(0 if ok else 1)
PY

log "P6 LiveCodeBench hard80 x 4 seeds (loop)"
pids=()
for s in 42 43 44 45; do LCB loop-b $s $R/lcb-loop-s$s > $W/lcb_loop_s$s.log 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait $p; done
stop_server
finish 0
