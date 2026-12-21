#!/usr/bin/env bash
# run-gsq-rco.sh - run the GSQ-RCO Qwen4-35B-A3B GGUF releases on CPU (TokenWing qwen4 branch).
#
# Wraps the engine CLI for exactly the ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF layout:
#   <model dir>/Swift-Qwen4-35B-A3B-GSQ-RCO-<TIER>-00001-of-00002.gguf   (GSQ-RCO weights)
#   <model dir>/Swift-Qwen4-35B-A3B-GSQ-RCO-<TIER>-00002-of-00002.gguf   (BF16 n-gram table,
#                                                                  memory-mapped from SSD)
# or shard 1 plus an optional standalone n-gram table (ngram/*.gguf_file) passed via --ple.
#
# Also wires the runtime decensoring port (freeweights --decensor): orthogonal-projection
# refusal-direction removal, zero weight edits, cached maps, works on CPU and quantized models.
#
# Usage examples:
#   ./run-gsq-rco.sh --model ~/models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS -p "Hello"       # one-shot
#   ./run-gsq-rco.sh --model ... --ngram ~/models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file --decensor
#   ./run-gsq-rco.sh --model ... --server --port 8080                                      # serve
#
# Everything can be overridden; --help shows the knobs. Build happens on first use (CPU-only).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$SCRIPT_DIR}"
BUILD_DIR="${BUILD_DIR:-$REPO_DIR/build}"
BIN_DIR="$BUILD_DIR/bin"

MODEL=""
NGRAM=""
SERVER=0
PORT=8080
HOST="127.0.0.1"
CTX=4096
THREADS=""
DECENSOR_OFF=1          # default: --decensor not passed
DECENSOR_SPEC=""
DECENSOR_STRENGTH=""
DECENSOR_DIR=""
MOE_STREAM=""
PROMPT=""
CHAT=1                  # -cnv by default when no -p
NGL=0                   # CPU-only by default
EXTRA_ARGS=()

usage() { sed -n '2,30p' "$0"; exit 0; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)          MODEL="$2"; shift 2 ;;
        --ngram)          NGRAM="$2"; shift 2 ;;
        --server)         SERVER=1; shift ;;
        --host)           HOST="$2"; shift 2 ;;
        --port)           PORT="$2"; shift 2 ;;
        --ctx)            CTX="$2"; shift 2 ;;
        --threads|-t)     THREADS="$2"; shift 2 ;;
        --ngl)            NGL="$2"; shift 2 ;;
        --prompt|-p)      PROMPT="$2"; CHAT=0; shift 2 ;;
        --decensor)       DECENSOR_OFF=0; DECENSOR_SPEC="${2:-}"; [[ $# -ge 2 && "$2" != -* ]] && shift; shift ;;
        --decensor-strength) DECENSOR_STRENGTH="$2"; shift 2 ;;
        --decensor-dir)   DECENSOR_DIR="$2"; shift 2 ;;
        --moe-stream)     MOE_STREAM="$2"; shift 2 ;;
        --no-chat)        CHAT=0; shift ;;
        --help|-h)        usage ;;
        *)                EXTRA_ARGS+=("$1"); shift ;;
    esac
done

find_model() {
    local m="$MODEL"
    if [[ -f "$m" ]]; then
        printf '%s' "$m"; return 0
    fi
    [[ -d "$m" ]] || { echo "error: --model '$m' is not a file or directory" >&2; return 1; }
    local pick
    pick="$(ls "$m"/*-00001-of-00002.gguf 2>/dev/null | head -n1 || true)"
    if [[ -z "$pick" ]]; then
        # single-file tiers
        pick="$(find "$m" -maxdepth 1 -name '*.gguf' ! -name 'mmproj*' ! -name '*-00002-of-*' | head -n1 || true)"
    fi
    [[ -n "$pick" ]] || { echo "error: no GGUF weights shard found under '$m'" >&2; return 1; }
    printf '%s' "$pick"
}

find_ngram() {
    # explicit --ngram wins; else the numbered sibling shard is found by the engine itself;
    # else a standalone ngram/*.gguf_file (or .gguf) table goes via --ple
    if [[ -n "$NGRAM" ]]; then
        printf '%s' "$NGRAM"; return 0
    fi
    local dir="$MODEL"
    [[ -d "$dir" ]] || dir="$(dirname "$MODEL")"
    local pick
    pick="$(find "$dir" -maxdepth 2 -name '*.gguf_file' -o -maxdepth 2 -name '*ngram*.gguf' 2>/dev/null | grep -v "00002-of-00002.gguf$" | head -n1 || true)"
    printf '%s' "$pick"
}

build_if_missing() {
    local want="$1"
    if [[ -x "$BIN_DIR/$want" ]]; then return 0; fi
    echo "== building $want (first run; CPU-only) ==" >&2
    cmake -S "$REPO_DIR" -B "$BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_METAL=OFF -DGGML_BLAS=OFF \
        -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON >&2
    cmake --build "$BUILD_DIR" --target "$want" -j"${BUILD_JOBS:-$(nproc 2>/dev/null || echo 2)}" >&2
}

CMD_ARGS=()
if [[ $SERVER -eq 1 ]]; then
    BIN="llama-server"
    build_if_missing "$BIN"
    CMD_ARGS+=(--host "$HOST" --port "$PORT")
else
    BIN="llama-cli"
    build_if_missing "$BIN"
    if [[ -n "$PROMPT" ]]; then
        CMD_ARGS+=(-p "$PROMPT" -no-cnv)
    elif [[ $CHAT -eq 1 ]]; then
        CMD_ARGS+=(-cnv)
    fi
fi

MODEL_PATH="$(find_model)"
CMD_ARGS+=(-m "$MODEL_PATH" -c "$CTX" -ngl "$NGL")
[[ -n "$THREADS" ]] && CMD_ARGS+=(-t "$THREADS")

# the n-gram (PLE) table: pass only when the engine cannot find it as a numbered split sibling
NGRAM_PATH="$(find_ngram || true)"
if [[ -n "${NGRAM_PATH:-}" ]]; then
    CMD_ARGS+=(--ple "$NGRAM_PATH")
fi

# runtime decensoring (zero-weight-edit refusal-direction projection)
if [[ $DECENSOR_OFF -eq 0 ]]; then
    if [[ -n "$DECENSOR_SPEC" ]]; then
        CMD_ARGS+=(--decensor "$DECENSOR_SPEC")
    else
        CMD_ARGS+=(--decensor)          # bare flag: auto (extract once, cache, reuse)
    fi
    [[ -n "$DECENSOR_STRENGTH" ]] && CMD_ARGS+=(--decensor-strength "$DECENSOR_STRENGTH")
    [[ -n "$DECENSOR_DIR" ]] && CMD_ARGS+=(--decensor-dir "$DECENSOR_DIR")
fi

# SSD expert streaming: a repacked sidecar (tokenwing-tools/experts/expert_repack.py) or "model"
[[ -n "$MOE_STREAM" ]] && CMD_ARGS+=(--moe-stream "$MOE_STREAM")

# vision projector next to the model, if present
MMPROJ="$(find "$(dirname "$MODEL_PATH")" -maxdepth 1 -name 'mmproj*.gguf' 2>/dev/null | head -n1 || true)"
[[ -n "$MMPROJ" ]] && CMD_ARGS+=(--mmproj "$MMPROJ")

echo "== $BIN ${CMD_ARGS[*]} ${EXTRA_ARGS[*]:-} ==" >&2
exec "$BIN_DIR/$BIN" "${CMD_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
