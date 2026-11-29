#!/bin/bash
# Probe on one or two Hopper GPUs (pod side): install vLLM 0.34.0 + the plugin, build a small-expert DeepSeek-V4.1 config with
# random ("dummy") weights, and run the four gates (probe_client.py compare). Everything logs to /workspace/probe.log;
# results land in /workspace/probe/results/tp<N>/; /workspace/probe/DONE holds the exit status (an integer, written
# atomically): 0 gates passed; the gate's rc otherwise; 143/130/129 killed by TERM/INT/HUP; any exit that skipped
# finish() writes its own non-zero status (99 when that status was 0).
#   bash run_probe.sh            (expects /workspace/probe/{plugin,exports/{identity,random,core_only}} pushed first)
# The PID file is written HERE (the launcher waits for it), after clearing a stale DONE/PID from an earlier attempt and
# cancelling an earlier run's collector deadline. On exit every process the job started is killed.
set -uo pipefail
W=${PROBE_DIR:-/workspace/probe}
log() { echo "$(date '+%F %T') [probe] $*"; }
# ---- job lifecycle: BEGIN (identical in probe/run_probe.sh and run/run_main.sh; tested by cloud/harness/t_joblib.sh)
FINISHED=0; TICK=; SPID=; TEE_PID=
mt() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }
write_done() { echo "$1" > $W/DONE.tmp && mv -f $W/DONE.tmp $W/DONE; }
finish() { FINISHED=1; write_done "$1"; log "done rc=$1"; exit "$1"; }
# run a long step in the background and wait for it: a TERM/INT/HUP then interrupts the wait at once (a foreground
# command would hold the trap until it ends), and the EXIT trap kills the step
bgwait() { "$@" & wait $!; }
# every process this job started: descendants of this shell, plus the rest of its process group when it leads one
# (setsid on the pod: catches servers' orphaned workers too); never this shell or its log tee. TERM, KILL after 10 s.
kill_job_tree() {
  local pg pids alive p i
  pg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')
  pids=$(ps -eo pid=,ppid=,pgid= 2>/dev/null | awk -v me=$$ -v pg="$pg" -v tee="${TEE_PID:-0}" '
    { pp[$1] = $2; g[$1] = $3 }
    END { for (p in pp) { if (p == me || p == tee) continue
            x = p; d = 0; while ((x in pp) && x != me && x > 1 && d < 64) { x = pp[x]; d++ }
            if (x == me || (pg == me && g[p] == me)) print p } }')
  [ -n "$pids" ] || return 0
  kill -TERM $pids 2>/dev/null
  for i in 1 2 3 4 5 6 7 8 9 10; do
    alive=; for p in $pids; do kill -0 $p 2>/dev/null && alive="$alive $p"; done
    [ -n "$alive" ] || return 0
    sleep 1
  done
  kill -KILL $alive 2>/dev/null; log "killed leftover job processes:$alive"
}
# After the job ends, a detached deadline removes the pod if it still exists COLLECT_DEADLINE_S (15 min) later, i.e.
# nobody collected + deleted it (the Mac may be asleep); a normal delete kills it with the pod. It removes nothing if a
# NEWER run started on this pod meanwhile (PID or DONE changed), and a newer run cancels it at its start (pid file).
collector_deadline() {
  local pidc sig
  pidc=$(cat $W/PID 2>/dev/null); sig="$(mt $W/DONE):$(cat $W/DONE 2>/dev/null)"
  setsid nohup bash -c '
    L=$1; D=$2; W=$3; PIDC=$4; SIG=$5
    echo $$ > $W/collector_deadline.pid
    log() { echo "$(date "+%F %T") [collector-deadline] $*" >> $L; }
    mt() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }
    if [ -z "${RUNPOD_POD_ID:-}" ] || [ -z "${RUNPOD_API_KEY:-}" ]; then  # an ssh-started job may lack the pod env
      while IFS= read -r kv; do case $kv in RUNPOD_POD_ID=*|RUNPOD_API_KEY=*) export "$kv" ;; esac
      done < <(tr "\0" "\n" < /proc/1/environ 2>/dev/null)
    fi
    log "armed (pid $$): remove the pod in $D s unless it is deleted first or a newer run starts; runpodctl $(command -v runpodctl || echo MISSING); RUNPOD_POD_ID ${RUNPOD_POD_ID:-MISSING}"
    sleep $D
    if [ "$(cat $W/PID 2>/dev/null)" != "$PIDC" ] || [ "$(mt $W/DONE):$(cat $W/DONE 2>/dev/null)" != "$SIG" ]; then
      log "a newer run started on this pod (PID/DONE changed): NOT removing it"; exit 0
    fi
    if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
      log "the pod still exists $D s after the job ended: runpodctl remove pod $RUNPOD_POD_ID"
      runpodctl remove pod "$RUNPOD_POD_ID" >> $L 2>&1; log "runpodctl rc=$?"
    else
      log "the pod still exists $D s after the job ended, but runpodctl or RUNPOD_POD_ID is missing: cannot remove it"
    fi' collector-deadline $W/collector_deadline.log ${COLLECT_DEADLINE_S:-900} $W "$pidc" "$sig" >/dev/null 2>&1 </dev/null &
  log "collector deadline armed: pod removal in ${COLLECT_DEADLINE_S:-900} s unless deleted first ($W/collector_deadline.log)"
}
cancel_previous_deadline() {  # an earlier run's deadline must never remove the pod under this run
  local op; op=$(cat $W/collector_deadline.pid 2>/dev/null)
  if [[ $op =~ ^[0-9]+$ ]] && ps -o command= -p $op 2>/dev/null | grep -q collector-deadline; then
    kill $op 2>/dev/null; sleep 1; kill -0 $op 2>/dev/null && kill -KILL $op 2>/dev/null
    kill -0 $op 2>/dev/null && log "COULD NOT cancel an earlier run's collector deadline (pid $op)" \
      || log "cancelled an earlier run's collector deadline (pid $op)"
  fi
  rm -f $W/collector_deadline.pid
}
# ANY exit writes DONE: finish() its rc; a signal 143/130/129 (via finish); anything else (set -u, a bare exit) its own
# non-zero status, 99 if that was 0. Then the job's processes are killed and the collector deadline armed.
on_exit() {
  local rc=$?
  trap ':' TERM INT HUP  # a no-op handler, not an ignore: the collector deadline forked below must stay killable
  if [ "$FINISHED" != 1 ]; then
    [ "$rc" != 0 ] || rc=99
    write_done $rc; log "exited rc=$rc without finish (DONE=$rc)"
  fi
  [ -z "$TICK" ] || kill $TICK 2>/dev/null
  kill_job_tree
  collector_deadline
}
arm_traps() {
  trap on_exit EXIT
  trap 'log "got SIGTERM"; finish 143' TERM
  trap 'log "got SIGINT"; finish 130' INT
  trap 'log "got SIGHUP"; finish 129' HUP
}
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
  "$@" & local cp=$!; wait $cp; local rc=$?
  kill $TICK 2>/dev/null; wait $TICK 2>/dev/null; TICK=
  return $rc
}
# ---- job lifecycle: END
mkdir -p $W
rm -f $W/DONE $W/DONE.tmp $W/PID  # a DONE from a previous attempt must not count
echo $$ > $W/PID
cd $W
exec > >(tee -a ${PROBE_LOG:-/workspace/probe.log}) 2>&1; TEE_PID=$!
arm_traps
cancel_previous_deadline
log "start; $(timeout 20 nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
drv=$(timeout 20 nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[[ $drv =~ ^[0-9]+$ ]] && [ "$drv" -ge 580 ] || { log "driver '$drv' < 580 (or nvidia-smi failed): vllm 0.34.0 wheels need CUDA 13"; finish 2; }
# a current uv in its own venv: the image's uv is too old for cu130 and its system pip is externally managed (PEP 668)
UV=
for how in venv uvseed script; do
  case $how in
    venv)   python3 -m venv $W/uvenv >/dev/null 2>&1 && bgwait $W/uvenv/bin/pip install -q -U uv && UV=$W/uvenv/bin/uv ;;
    uvseed) command -v uv >/dev/null && uv venv -q --seed $W/uvenv2 && bgwait $W/uvenv2/bin/pip install -q -U uv && UV=$W/uvenv2/bin/uv ;;
    script) curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=$W/uvbin UV_NO_MODIFY_PATH=1 sh >/dev/null && UV=$W/uvbin/uv ;;
  esac
  [ -n "$UV" ] && $UV --version && break
  log "uv via $how failed"; UV=
done
[ -n "$UV" ] || finish 3
[ -x $W/venv/bin/python ] || $UV venv -q -p 3.12 $W/venv
. $W/venv/bin/activate
# vllm 0.34.0 wheels are built for CUDA 13 (libcudart.so.13); --torch-backend=auto picked cu126 on a 595 driver
UVC=${UV_CACHE_DIR:-$HOME/.cache/uv}
progress "installing vllm" $W/venv $UVC -- $UV pip install "vllm==0.34.0" --torch-backend=cu130 \
  || progress "installing vllm (cu130 index)" $W/venv $UVC -- $UV pip install "vllm==0.34.0" \
       --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple \
       --index-strategy unsafe-best-match || finish 3
progress "installing the plugin" $W/venv $UVC -- $UV pip install -e $W/plugin pytest numpy || finish 3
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
(cd $W/plugin && bgwait python -m pytest -q -p no:asyncio tests/ 2>&1 | tail -2)
# small-expert config from the official one (real dims; 16 routed experts, small engram tables)
python - <<'PY' || finish 4
import json, urllib.request
from pathlib import Path
base = "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/08c8657f02291e11b6f6b63e0e16014f8e748518/"
d = Path("/workspace/probe/tiny"); d.mkdir(exist_ok=True)
for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
    try:
        urllib.request.urlretrieve(base + f, d / f)
    except Exception as e:
        print("skip", f, e)
c = json.loads((d / "config.json").read_text())
t = c["text_config"]
t["n_routed_experts"] = 16
t["dspark_n_routed_experts"] = 8
# Engram tables: each layer's table is the sum of (max_ngram-1) x n_heads primes just above engram_vocab_size, so a
# smaller vocab needs num_embeddings recomputed by vLLM's own layout code (sum(head_sizes) <= num_embeddings)
t["engram_vocab_size"] = 1000
from types import SimpleNamespace
from vllm.models.deepseek_v41.common.engram import EngramLayout
t["engram_num_embeddings"] = [1] * len(t["engram_layer_ids"])
lay = EngramLayout(SimpleNamespace(**t))
t["engram_num_embeddings"] = [sum(p for ng in layer for p in ng) for layer in lay.primes]
print("engram tables", t["engram_num_embeddings"])
(d / "config.json").write_text(json.dumps(c, indent=2))
print("tiny config ok")
PY
COMMON=(--load-format dummy --tokenizer-mode deepseek_v41 --enforce-eager --no-swa-bounded-replay
        --no-enable-prefix-caching --max-model-len 4096 --max-num-seqs 8 --gpu-memory-utilization 0.85
        --compilation-config '{"fast_moe_cold_start": false}' --served-model-name tiny --port 8000)
# the plugin registers under the stock architecture name; every arm runs it (stock = no export) with the probe-only
# weight scaling, so all servers share identical weights (vLLM's dummy init is seeded)
TS=VLLM_LOOPED_DSV41_TEST_SCALE_WEIGHTS=1
SX=VLLM_DISABLE_SHARED_EXPERTS_STREAM=1
NGPU=$(timeout 20 nvidia-smi -L | wc -l)
mkdir -p $W/results
serve_and_run() {  # name, env..., -- extra args
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  log "== $name"
  env "${envs[@]}" vllm serve $W/tiny "${COMMON[@]}" "$@" > $W/serve_$name.log 2>&1 & SPID=$!

  for i in $(seq 1 900); do curl -sf localhost:8000/health >/dev/null && break
    kill -0 $SPID 2>/dev/null || { log "$name: server died"; tail -40 $W/serve_$name.log; return 1; }; sleep 1; done
  bgwait python $W/plugin/probe/probe_client.py run --model tiny --out $W/results/$name.json; local rc=$?
  kill $SPID; wait $SPID 2>/dev/null; SPID=; return $rc
}
E=VLLM_LOOPED_DSV41_
gates() {  # suffix, tp: per-arm outputs in results/, then moved into results/tp<N>/ (all under the declared results dir)
  local x=$1 tp=$2; local R=$W/results/tp$tp; mkdir -p $R
  local T=(--tensor-parallel-size $tp)
  local G=CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((tp-1)))
  serve_and_run stock$x $G $TS $SX -- "${T[@]}" || return 5
  serve_and_run loop_T1$x $G $TS $SX ${E}EXPORT=$W/exports/random ${E}DEPTH=1 -- "${T[@]}" || return 6
  serve_and_run mat_T1_identity$x $G $TS $SX ${E}EXPORT=$W/exports/identity ${E}DEPTH=1 ${E}MATERIALIZE_PASS0=1 -- "${T[@]}" || return 7
  serve_and_run mat_T2_identity$x $G $TS $SX ${E}EXPORT=$W/exports/identity ${E}DEPTH=2 ${E}MATERIALIZE_PASS0=1 -- "${T[@]}" || return 8
  serve_and_run loop_T2_identity$x $G $TS $SX ${E}EXPORT=$W/exports/identity ${E}DEPTH=2 -- "${T[@]}" || return 9
  serve_and_run loop_T2_core_only$x $G $TS $SX ${E}EXPORT=$W/exports/core_only ${E}DEPTH=2 -- "${T[@]}" || return 10
  serve_and_run loop_T2_random$x $G $TS $SX ${E}EXPORT=$W/exports/random ${E}DEPTH=2 ${E}CD_OMEGA=0.25 ${E}CD_REF=first -- "${T[@]}" || return 11
  serve_and_run loop_T2_random_chunk$x $G $TS $SX ${E}EXPORT=$W/exports/random ${E}DEPTH=2 ${E}CD_OMEGA=0.25 ${E}CD_REF=first -- "${T[@]}" --max-num-batched-tokens 256 || return 12
  for f in $W/results/*$x.json; do b=$(basename $f .json); mv $f $R/${b%$x}.json; done
  python $W/plugin/probe/probe_client.py compare --dir $R
}
gates _tp1 1; rc=$?; log "TP=1 gates rc=$rc"
if [ $rc -eq 0 ] && [ "$NGPU" -ge 2 ]; then gates _tp2 2; rc=$?; log "TP=2 gates rc=$rc"; fi
finish $rc
