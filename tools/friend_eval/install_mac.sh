#!/usr/bin/env bash
# One-command Apple Silicon Mac installer & launcher for Looped DeepSeek-V4.1-Flash-1017 (sushi STQ).
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/jasontitus/dsv41-loop-eval/main/install_mac.sh | bash
#
# Options (via env vars):
#   QUANT=1.75bpw|2.7bpw   STQ pack tier (default: auto — reuses existing pack if present, else 1.75bpw)
#   STQ_PACK_DIR=/path     Custom directory for STQ weights (reuses ~/.sushi/models/beamster/... if found!)
#   INSTALL_DIR=/path      Install location for adapter + sushi binary (default: ~/.dsv41-loop)
#   PORT=11434             Local OpenAI-compatible server port (set NO_SERVE=1 to install without starting)
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "ERROR: install_mac.sh requires an Apple Silicon Mac (macOS arm64)." >&2
  echo "       For NVIDIA CUDA / DGX Sparks (vLLM), see: https://github.com/jasontitus/dsv41-loop-eval" >&2
  exit 1
fi

RAM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 68719476736)
RAM_GB=$(( RAM_BYTES / 1073741824 ))
MACOS_VER=$(sw_vers -productVersion 2>/dev/null || echo "0.0")

if [ "$RAM_GB" -lt 48 ]; then
  echo "ERROR: Detected ${RAM_GB} GB unified memory. Looped DeepSeek-V4.1 (552B) via sushi NVMe expert" >&2
  echo "       streaming requires 64 GB+ recommended (or an adventurous 48 GB Mac with apps closed)." >&2
  exit 1
fi

INSTALL_DIR="${INSTALL_DIR:-$HOME/.dsv41-loop}"
BIN_LINK_DIR="${BIN_LINK_DIR:-$HOME/.local/bin}"
KIT_URL="https://github.com/jasontitus/dsv41-loop-eval/releases/latest/download/dsv41-loop-friend-eval-kit.tar.gz"
PACK_175="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
PACK_270="$HOME/.sushi/models/beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw"

# 1. Resolve existing STQ weights FIRST so we NEVER re-download weights the user already has!
QUANT="${QUANT:-auto}"
STQ_PACK="${STQ_PACK_DIR:-}"
if [ -n "$STQ_PACK" ] && [ -d "$STQ_PACK" ] && [ -n "$(ls -A "$STQ_PACK" 2>/dev/null)" ]; then
  echo "[dsv41-loop] Reusing existing STQ pack at $STQ_PACK (0 GB re-downloaded)"
  STQ_REPO=""
elif [ "$QUANT" = "2.7bpw" ] || [ "$QUANT" = "2.7" ]; then
  STQ_REPO="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw"
  STQ_PACK="${STQ_PACK:-$PACK_270}"
elif [ "$QUANT" = "1.75bpw" ] || [ "$QUANT" = "1.75" ]; then
  STQ_REPO="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
  STQ_PACK="${STQ_PACK:-$PACK_175}"
elif [ -d "$PACK_270" ] && [ -n "$(ls -A "$PACK_270" 2>/dev/null)" ] && [ "$RAM_GB" -ge 128 ]; then
  echo "[dsv41-loop] Found existing 2.7-bpw STQ pack at $PACK_270 (0 GB re-downloaded!)"
  STQ_REPO="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-2.7bpw"
  STQ_PACK="$PACK_270"
elif [ -d "$PACK_175" ] && [ -n "$(ls -A "$PACK_175" 2>/dev/null)" ]; then
  echo "[dsv41-loop] Found existing 1.75-bpw STQ pack at $PACK_175 (0 GB re-downloaded!)"
  STQ_REPO="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
  STQ_PACK="$PACK_175"
else
  STQ_REPO="beamster/DeepSeek-V4.1-Flash-1017-Sushi-STQ-1.75bpw"
  STQ_PACK="$PACK_175"
fi

# 2. Auto-tune sushi --ssd-budget-gb for 48GB / 64GB / 96GB / 128GB / 192-512GB Apple Silicon
if [ "$RAM_GB" -ge 380 ]; then
  DEFAULT_BUDGET=260
  [ "$STQ_PACK" = "$PACK_175" ] && DEFAULT_BUDGET=180
elif [ "$RAM_GB" -ge 180 ]; then
  DEFAULT_BUDGET=135
elif [ "$RAM_GB" -ge 120 ]; then
  DEFAULT_BUDGET=68
elif [ "$RAM_GB" -ge 90 ]; then
  DEFAULT_BUDGET=50
elif [ "$RAM_GB" -ge 60 ]; then
  DEFAULT_BUDGET=30
else
  # Adventurous 48 GB Mac: compact expert cache + fast NVMe expert streaming
  DEFAULT_BUDGET=16
  echo "[dsv41-loop] 48 GB Mac mode: setting --ssd-budget-gb 16 (close heavy browsers/IDEs before serving)."
fi

mkdir -p "$INSTALL_DIR" "$BIN_LINK_DIR"

# 3. Download lightweight loop adapter + sushi binary kit (~641 MB) if not already unpacked
KIT_ROOT="$INSTALL_DIR/dsv41-loop-friend-eval-kit"
if [ ! -f "$KIT_ROOT/adapters/r5a-000300/loop.json" ]; then
  echo "[dsv41-loop] Downloading Looped DeepSeek-V4.1 adapter + sushi bundle to $INSTALL_DIR..."
  curl -fL "$KIT_URL" | tar xz -C "$INSTALL_DIR"
fi
xattr -dr com.apple.quarantine "$KIT_ROOT/bin/darwin-arm64" 2>/dev/null || true

# 4. Ensure STQ base pack is present (skip completely if already downloaded!)
if [ -d "$STQ_PACK" ] && [ -f "$STQ_PACK/config.json" -o -n "$(ls "$STQ_PACK"/*.safetensors 2>/dev/null || true)" ]; then
  echo "[dsv41-loop] Verified existing STQ weights at $STQ_PACK — skipping download!"
else
  echo "[dsv41-loop] STQ weights not found at $STQ_PACK; downloading $STQ_REPO via hf_xet..."
  VENV="$INSTALL_DIR/.venv"
  if [ ! -x "$VENV/bin/python" ]; then
    if command -v uv >/dev/null 2>&1; then
      uv venv -q "$VENV" && uv pip install -q --python "$VENV/bin/python" "huggingface_hub[hf_xet]"
    else
      python3 -m venv "$VENV" && "$VENV/bin/pip" install -q --upgrade pip "huggingface_hub[hf_xet]"
    fi
  fi
  mkdir -p "$STQ_PACK"
  "$VENV/bin/python" - "$STQ_REPO" "$STQ_PACK" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], max_workers=8)
PY
fi

# 5. Write reusable `dsv41-loop-serve` CLI wrapper
LAUNCHER="$BIN_LINK_DIR/dsv41-loop-serve"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
set -euo pipefail
SBIN="\${SUSHI_BIN:-$KIT_ROOT/bin/darwin-arm64/sushi/sushi}"
PACK="\${STQ_PACK_DIR:-$STQ_PACK}"
CKPT="\${LOOP_CKPT:-$KIT_ROOT/adapters/r5a-000300}"
DEPTH="\${LOOP_DEPTH:-2}"
OMEGA="\${LOOP_CD_OMEGA:-0.3}"
PORT="\${PORT:-11434}"
BUDGET="\${SSD_BUDGET_GB:-$DEFAULT_BUDGET}"
CTX="\${CTX_SIZE:-36864}"

CD_ARGS=()
if [ "\$OMEGA" != "0" ] && [ "\$OMEGA" != "0.0" ]; then
  CD_ARGS=(--loopcd-omega "\$OMEGA" --loopcd-ref prev)
fi
echo "[dsv41-loop-serve] Serving Looped DeepSeek-V4.1-Flash-1017 on http://127.0.0.1:\$PORT/v1"
echo "  pack=\$PACK | adapter=\$(basename "\$CKPT") | depth=\$DEPTH | loopcd_omega=\$OMEGA | ssd_budget=\${BUDGET}GB"
exec "\$SBIN" --serve --model "\$PACK" --port "\$PORT" --ssd-budget-gb "\$BUDGET" \\
  --ctx-size "\$CTX" --loop "\$CKPT" --loop-depth "\$DEPTH" "\${CD_ARGS[@]}" "\$@"
EOF
chmod +x "$LAUNCHER"

echo ""
echo "========================================================================"
echo " Looped DeepSeek-V4.1-Flash-1017 installed! (${RAM_GB} GB Mac, macOS ${MACOS_VER})"
echo "   Weights : $STQ_PACK"
echo "   Adapter : $KIT_ROOT/adapters/r5a-000300 (R5-A@300)"
echo "   Launcher: $LAUNCHER (--ssd-budget-gb $DEFAULT_BUDGET)"
echo ""
echo " Start local OpenAI-compatible server (Claude Code / Cursor / Chat):"
echo "   $LAUNCHER"
echo " Run LiveCodeBench evaluation:"
echo "   cd $KIT_ROOT && ./run_friend_eval 2 --suite smoke4"
echo "========================================================================"

if [ "${NO_SERVE:-0}" != "1" ]; then
  exec "$LAUNCHER"
fi
