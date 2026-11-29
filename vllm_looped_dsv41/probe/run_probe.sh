#!/bin/bash
# Probe on one or two Hopper GPUs (pod side): install vLLM 0.34.0 + the plugin, build a small-expert DeepSeek-V4.1 config with
# random ("dummy") weights, and run the four gates (probe_client.py compare). Everything logs to /workspace/probe.log;
# results land in /workspace/probe/results; /workspace/probe/DONE holds the exit status.
#   bash run_probe.sh            (expects /workspace/probe/{plugin,exports/{identity,random,core_only}} pushed first)
set -uo pipefail
W=${PROBE_DIR:-/workspace/probe}; cd $W
exec > >(tee -a ${PROBE_LOG:-/workspace/probe.log}) 2>&1
log() { echo "$(date '+%F %T') [probe] $*"; }
finish() { echo $1 > $W/DONE; log "done rc=$1"; exit $1; }
# ANY exit (an unset variable, a failed command under set -e paths, a signal) writes DONE: the launcher and the watchdog
# key on it, and a probe that dies without it must never look busy (2026-11-28: a pip failure left a pod idle 11 min)
trap 'rc=$?; [ -f $W/DONE ] || { echo ${rc:-99} > $W/DONE; log "exited rc=${rc:-99} without finish"; }' EXIT
log "start; $(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader)"
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[ "$drv" -ge 580 ] || { log "driver $drv < 580: vllm 0.34.0 wheels need CUDA 13"; finish 2; }
# a current uv in its own venv: the image's uv is too old for cu130 and its system pip is externally managed (PEP 668)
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
# vllm 0.34.0 wheels are built for CUDA 13 (libcudart.so.13); --torch-backend=auto picked cu126 on a 595 driver
$UV pip install -q "vllm==0.34.0" --torch-backend=cu130 \
  || $UV pip install -q "vllm==0.34.0" --index-url https://download.pytorch.org/whl/cu130 \
       --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match || finish 3
$UV pip install -q -e $W/plugin pytest numpy || finish 3
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda)"
python -c "from vllm.platforms import current_platform as p; import vllm._C_stable_libtorch; print('platform', p.device_name)" \
  || { log "vLLM CUDA extension does not import"; finish 3; }
(cd $W/plugin && python -m pytest -q -p no:asyncio tests/ 2>&1 | tail -2)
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
t["engram_num_embeddings"] = [10007, 10009]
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
NGPU=$(nvidia-smi -L | wc -l)
mkdir -p $W/results
serve_and_run() {  # name, env..., -- extra args
  local name=$1; shift; local envs=(); while [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
  log "== $name"
  env "${envs[@]}" vllm serve $W/tiny "${COMMON[@]}" "$@" > $W/serve_$name.log 2>&1 & local pid=$!

  for i in $(seq 1 900); do curl -sf localhost:8000/health >/dev/null && break
    kill -0 $pid 2>/dev/null || { log "$name: server died"; tail -40 $W/serve_$name.log; return 1; }; sleep 1; done
  python $W/plugin/probe/probe_client.py run --model tiny --out $W/results/$name.json; local rc=$?
  kill $pid; wait $pid 2>/dev/null; return $rc
}
E=VLLM_LOOPED_DSV41_
gates() {  # suffix, tp
  local x=$1 tp=$2; local R=$W/results$x; mkdir -p $R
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
