# Shared settings for start.sh, stop.sh and scripts/*.sh. A setting's value comes from the first of these that sets it:
#   1. the environment: `PORT=9000 ./start.sh`, `PREPARE=1 ./start.sh restart`
#   2. ./.env (KEY=value lines, read, never run)
# Settings marked PROVISIONAL follow the engine build in patches/ and change when it is re-measured.
if [[ -f .env ]]; then
  while IFS= read -r _line || [[ -n "$_line" ]]; do
    [[ "$_line" =~ ^[[:space:]]*(export[[:space:]]+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$ ]] || continue
    _key=${BASH_REMATCH[2]}; _value=${BASH_REMATCH[3]}
    if [[ "$_value" =~ ^\"([^\"]*)\"[[:space:]]*(#.*)?$ || "$_value" =~ ^\'([^\']*)\'[[:space:]]*(#.*)?$ ]]; then
      _value=${BASH_REMATCH[1]}
    else
      _value=${_value%%#*}; _value=${_value%"${_value##*[![:space:]]}"}
    fi
    [[ -n "${!_key+set}" ]] || export "$_key=$_value"
  done < .env
fi
unset _line _key _value

# The checkpoint, mounted read-only at /models/ink. Default: upstream thinkingmachines/Inkling-2-Mini at a pinned
# revision, fetched into MODEL_DIR by scripts/fetch.sh when it is missing. RERISKED=1 (alias DERISKED=1): the local
# Inkling-2-Mini-Derisked folder (Blackfrost's derivative, never downloaded). SHARD_SHA256 is the target shard's
# (the hub's LFS SHA-256 upstream, the derivative README's otherwise); both share the byte-identical MTP module.
RERISKED="${RERISKED:-${DERISKED:-0}}"
[[ "$RERISKED" =~ ^[01]$ ]] || { echo "RERISKED is 0 or 1, not $RERISKED" >&2; exit 1; }
if [[ "$RERISKED" == 1 ]]; then
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Mini-Derisked}"
  MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Mini-Derisked}"
  SHARD_SHA256="${SHARD_SHA256:-b1156b5d53ddabf927a8e3f209eebc5da610d2b90ed8c14a6a945b78080bef21}"
  MODEL_FETCH=0
else
  MODEL_DIR="${MODEL_DIR:-$HOME/models/hf/Inkling-2-Mini}"
  MODEL_LABEL="${MODEL_LABEL:-Inkling-2-Mini}"
  SHARD_SHA256="${SHARD_SHA256:-65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1}"
  MODEL_FETCH="${MODEL_FETCH:-1}"   # scripts/prepare.sh runs scripts/fetch.sh when the folder is incomplete
fi
SHARD_NAME="model-00001-of-00001.safetensors"
MTP_NAME="mtp.safetensors"
MTP_SHA256="${MTP_SHA256:-7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2}"
MODEL_MOUNT=/models/ink
QUANT_LABEL="ModelOpt NVFP4 experts, MXFP8 layers 20-23, bf16 MTP"
CKPT_GIB=20

# The engine: TensorFold's Zig engine at Jürgen Schmied's Inkling 2 Mini CUDA head (TensorFold PR #4441, "C4"),
# plus this recipe's patches/*.patch. The commit is reachable as refs/pull/4441/head on ashhart/TensorFold and as
# the branch inkling2-mini-c4 on jschmied/TensorFold; the fork is fetched because a PR ref is not a branch.
TF_REPO="${TF_REPO:-https://github.com/jschmied/TensorFold.git}"
TF_REF="${TF_REF:-dc2ca8a1785df6ee5c8489ee7cd18e29cf7b4568}"   # PR #4441 head (C4), on main 1587c8caee
ZIG_VERSION="${ZIG_VERSION:-0.17.0}"
ZIG_SHA256="${ZIG_SHA256:-9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8}"
BASE_IMAGE="${BASE_IMAGE:-nvcr.io/nvidia/pytorch:26.07-py3}"
# libtfgrammar.so (xgrammar: structured output, required tool calls) is built from the patched tree over xgrammar at
# TensorFold's pinned release, checked by commit. Patch 0013 turns xgrammar's own compile cache off (a v0.2.8 bug).
XGRAMMAR_REPO="${XGRAMMAR_REPO:-https://github.com/mlc-ai/xgrammar}"
XGRAMMAR_TAG=v0.2.8
XGRAMMAR_REF=97787376faee5ed8466cfad57c99855e4ce2f6aa
# -Dnative-fp-decode: the FP4/FP8 expert and projection kernels (qmmf, prompt16, fp8_experts) decode their codes
# with PTX ISA 9.2's native cvt instructions on sm_121a (nvcc 13.2+). NATIVE_FP_DECODE=0 builds the generic decode.
NATIVE_FP_DECODE="${NATIVE_FP_DECODE:-1}"
TF_TAG="c4-${TF_REF:0:7}"
IMAGE="${IMAGE:-tensorfold-inkling2:${TF_TAG}}"
image_hash() {
  ( cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
    cat patches/*.patch 2>/dev/null
    sed -n "/<<'DOCKERFILE'/,/^DOCKERFILE\$/p" scripts/prepare.sh
    echo "$TF_REPO $TF_REF zig-$ZIG_VERSION $ZIG_SHA256 $BASE_IMAGE xgrammar-$XGRAMMAR_TAG-$XGRAMMAR_REF native-fp-$NATIVE_FP_DECODE"
  ) | sha256sum | cut -c1-12
}
CONTAINER_NAME="${CONTAINER_NAME:-inkling2-mini-tf}"

SERVED_NAME="${SERVED_NAME:-$MODEL_LABEL}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8888}"
CONTEXT="${CONTEXT:-262144}"
# WSL2 (Windows hosts such as an RTX Spark N1X): the GPU's memory is a dedicated carve-out that Windows sets aside, not the
# WSL VM's RAM, so MemAvailable says nothing about it. IS_WSL=1 switches the memory defaults below to the GPU's own numbers.
if [[ -z "${IS_WSL:-}" ]]; then
  IS_WSL=0
  if [[ -n "${WSL_DISTRO_NAME:-}" ]] || grep -qi microsoft /proc/sys/kernel/osrelease 2>/dev/null; then IS_WSL=1; fi
fi
# 8 full windows at fp8 KV for both checkpoints (4 under WSL2: the N1X's 64 GB carve-out holds 4 x 262k with a 58 GiB cap). (The Derisked kit's vLLM command leaves its KV cache at "auto", bf16:
# KV_DTYPE=bf16 PARALLEL=4 serves that; fp8 is this deployment's choice.)
if [[ "$IS_WSL" == 1 ]]; then PARALLEL="${PARALLEL:-4}"; else PARALLEL="${PARALLEL:-8}"; fi
MAX_TOKENS="${MAX_TOKENS:-32768}"
# DRAFTS=1 drafts with DRAFTER; 0 passes --no-drafts.
DRAFTS="${DRAFTS:-1}"
# DRAFTER=dflash2 (default): incoai/Inkling-2-Mini-DFlash2 (Apache-2.0), a block-diffusion draft model at a pinned
# revision, fetched into DRAFTER_DIR by scripts/fetch.sh and SHA-256 checked, mounted read-only at /models/draft.
# DRAFTER=dspark: the checkpoint's own DSpark head (mtp.safetensors), as before.
# DRAFTER=temet: plotarmordev/Inkling-2-Mini-Temet-DFlash2 (Apache-2.0), a Semi-AR block-causal DFlash2 draft model that
# patches 0055-0060 serve: five layers, taps 5/23/41/48 and up to three 8-token blocks a pass. Its three files are
# SHA-256 checked, so the revision is free; revision r1 is a second variant of the same repository, tuned for short chat
# instead of long context, with its own default folder (DRAFTER_REV=r1).
DRAFTER="${DRAFTER:-dflash2}"
[[ "$DRAFTER" =~ ^(dflash2|dspark|temet)$ ]] || { echo "DRAFTER is dflash2, dspark or temet, not $DRAFTER" >&2; exit 1; }
DRAFTER_NAME="model.safetensors"
# windows\config.ps1 reads its pins from this file and keeps the last KEY="${KEY:-value}" line of each: the stock
# values must stay the last DRAFTER_REPO, DRAFTER_REV and DRAFTER_SHA256 assignments.
if [[ "$DRAFTER" == temet ]]; then
  DRAFTER_REPO="${DRAFTER_REPO:-plotarmordev/Inkling-2-Mini-Temet-DFlash2}"
  DRAFTER_REV="${DRAFTER_REV:-main}"
  # Each revision gets its own default folder, so switching revisions never reuses the other one's files.
  case "$DRAFTER_REV" in
    main) TEMET_DIR="$HOME/models/hf/Inkling-2-Mini-Temet-DFlash2" ;;
    *) TEMET_DIR="$HOME/models/hf/Inkling-2-Mini-Temet-DFlash2-$DRAFTER_REV" ;;
  esac
  DRAFTER_DIR="${DRAFTER_DIR:-$TEMET_DIR}"
  if [[ -z "${DRAFTER_SHA256:-}" ]]; then
    case "$DRAFTER_REV" in
      main) DRAFTER_SHA256="42e2e6eb1cc7ae4fb3a0258b70fa28c91eb11721a645082f4c088fa481623ad7" ;;
      r1) DRAFTER_SHA256="338004a039e3fd5acdc42773bddccc4df45df6110de45f96164b509231853ebd" ;;
      *) { echo "DRAFTER_SHA256 is model.safetensors's SHA-256 at plotarmordev/Inkling-2-Mini-Temet-DFlash2 revision $DRAFTER_REV; set it" >&2; exit 1; } ;;
    esac
  fi
  # the folder's other two files: the config and the 64K hot-vocabulary list the Metal loaders read
  TEMET_CONFIG_SHA256="${TEMET_CONFIG_SHA256:-5577af64fb1dbf56ab89057f9a9e92d652773fd7d6e683bf39b018088d2b7f8d}"
  TEMET_HOTVOCAB_NAME="hot_vocab_64k_v2.json"
  TEMET_HOTVOCAB_SHA256="${TEMET_HOTVOCAB_SHA256:-662a2e25ca54518fc3dd32d29442effdb1e3eff9d1db9f527b1dac2bfe30fe3a}"
else
  DRAFTER_DIR="${DRAFTER_DIR:-$HOME/models/hf/Inkling-2-Mini-DFlash2}"
  DRAFTER_REPO="${DRAFTER_REPO:-incoai/Inkling-2-Mini-DFlash2}"
  DRAFTER_REV="${DRAFTER_REV:-4f9088ea66c21f2b99ed657d1941c306b03e84d2}"
  DRAFTER_SHA256="${DRAFTER_SHA256:-217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee}"
fi
DRAFTER_MOUNT=/models/draft
DRAFTER_FETCH="${DRAFTER_FETCH:-1}"   # scripts/prepare.sh runs scripts/fetch.sh drafter when the folder is incomplete
DFLASH2=0; [[ "$DRAFTS" == 1 && "$DRAFTER" =~ ^(dflash2|temet)$ ]] && DFLASH2=1
# What loading takes of MemAvailable: the engine reported "model 22.82 GiB" with no drafter (2026-11-22). The DSpark
# drafter adds its 0.6 GiB of weights, a 0.1 GiB folded head and its scratch; DFlash2 1.67 GiB (FP8 layers, an NVFP4 target
# head copy, the selector's codebooks and scratch; "model 26.18 GiB" with 4 streams of 32k and an FP8 head, 2026-11-24); the
# vision tower (VISION=1) 0.6 GiB. PROVISIONAL.
if [[ "$DFLASH2" == 1 ]]; then WEIGHTS_GIB="${WEIGHTS_GIB:-27}"; else WEIGHTS_GIB="${WEIGHTS_GIB:-25}"; fi
drafts_label() { if [[ "$DRAFTS" != 1 ]]; then echo off; elif [[ "$DRAFTER" == temet ]]; then echo Temet; elif [[ "$DRAFTER" == dflash2 ]]; then echo DFlash2; else echo DSpark; fi; }
# VISION=1 loads the checkpoint's inkling2_vision tower (--vision, ~0.6 GiB of bf16 weights) for image inputs (PNG,
# JPEG, WebP). VISION_URLS=1 also lets image_url fetch http(s) URLs (data: URLs always work). VISION_MAX_IMAGES and
# VISION_IMAGE_TOKENS (an image's token budget, engine default 4096) are passed when set.
VISION="${VISION:-1}"
VISION_URLS="${VISION_URLS:-0}"
VISION_MAX_IMAGES="${VISION_MAX_IMAGES:-}"
VISION_IMAGE_TOKENS="${VISION_IMAGE_TOKENS:-}"
# The chat template's reasoning_effort: none, minimal, low, medium, high (its default, 0.9), xhigh, max, or a number in
# [0, 0.99]. "none" still reasons a little (the model card: minimum effort does not fully disable reasoning).
THINKING="${THINKING:-1}"
REASONING_EFFORT="${REASONING_EFFORT:-}"
# generation_config.json: do_sample, temperature 1.0; the card names no top_p or top_k.
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
TOP_K="${TOP_K:-0}"
# (WSL2: 16, the value the RTX Spark N1X numbers in the README were measured with.)
if [[ "$IS_WSL" == 1 ]]; then export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-16}"
else export TENSORFOLD_MEMORY_RESERVE_GIB="${TENSORFOLD_MEMORY_RESERVE_GIB:-9}"; fi
# WSL2: the engine's unified-memory accounting counts host RAM the GPU cannot use there. TENSORFOLD_UNIFIED_HOST_COUNTS=0
# sizes from the device's own free memory, and TENSORFOLD_CUDA_MEMORY_LIMIT_GB (GiB) caps what the engine holds (weights,
# every stream's window and the prompt cache) so the Windows desktop keeps the rest of the carve-out. 58 fits a 64,000 MiB
# carve-out with ~5.8 GiB still free at the peak of a 162k-token prompt (measured, 4 x 262k, v3 build, 4 GiB prompt cache).
if [[ "$IS_WSL" == 1 ]]; then
  export TENSORFOLD_UNIFIED_HOST_COUNTS="${TENSORFOLD_UNIFIED_HOST_COUNTS:-0}"
  export TENSORFOLD_CUDA_MEMORY_LIMIT_GB="${TENSORFOLD_CUDA_MEMORY_LIMIT_GB:-58}"
fi
# --prompt-cache-gib when set. Unset natively (the engine gives the cache what is left); 4 under WSL2, the size the N1X
# numbers were measured with, because whether the cap above also bounds the prompt cache is not confirmed.
if [[ "$IS_WSL" == 1 ]]; then PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-4}"; else PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-}"; fi

# The target's attention caches: bf16 (exact, the default) or fp8 (`--kv-cache fp8`: e4m3 codes with a scale a position and
# key head, about half the bytes; lossy, so a reply can differ from the bf16 one). The drafter's own caches stay bf16.
KV_DTYPE="${KV_DTYPE:-fp8}"
# FP8 attention projections (patch 0012; lossy, the engine's default is off): half the attention weight bytes, decode
# about +22% at one stream. Teacher-forced top-1 agreement with bf16 98.26% (fp8 KV alone 98.52%).
# TF_INKLING2_ATTN_FP8=0 serves the exact bf16 projections.
export TF_INKLING2_ATTN_FP8="${TF_INKLING2_ATTN_FP8:-1}"
# Tensor-core prefill experts (patch 0015; lossy, the engine's default is off): prompt rows are quantized once a layer
# to NVFP4 (layers 0-19) or MXFP8 (20-23) for block-scaled MMA. Prefill +5% at 8k to +41% at 120k tokens; a 734-problem
# accuracy set scored 732 either way, teacher-forced top-1 agreement with the exact path 96.3%.
# TF_INKLING2_PREFILL_TC=0 serves the exact bf16 prefill.
export TF_INKLING2_PREFILL_TC="${TF_INKLING2_PREFILL_TC:-1}"
# FP8 tensor-core prompt attention projections (patch 0023; lossy, the engine's default is off): prompt activations
# are quantized per-row to e4m3 for native FP8 MMA (decode stays BF16). Adds +5-8% prefill; teacher-forced top-1
# agreement with exact bf16 96.18%, qeval easy 240/240 & hard 239/240 parity, 200k needle 3/3 pass.
# TF_INKLING2_ATTN_FP8_TC=0 serves exact BF16-activation prompt attention projections.
export TF_INKLING2_ATTN_FP8_TC="${TF_INKLING2_ATTN_FP8_TC:-1}"
# DRAFTER=temet: the two opt-in switches the Temet drafter is served with, each 0 to turn off: the NVFP4 backbone
# (about 0.87 GB less drafter memory on sm_121) and the low-sync Semi-AR passes. The 64K hot-vocabulary draft head is
# on by default for every drafter. A greedy reply is the same with all of them on or off: the drafter only proposes
# and the target verifies every token. A sampled reply follows the target's distribution exactly, as without a
# drafter; under block verification its tokens depend on the drafter's proposals, as they do for any draft model.
if [[ "$DRAFTER" == temet && "$DRAFTS" == 1 ]]; then
  export TF_INKLING2_DFLASH2_NVFP4="${TF_INKLING2_DFLASH2_NVFP4:-1}"
  export TF_INKLING2_SEMIAR_LOWSYNC="${TF_INKLING2_SEMIAR_LOWSYNC:-1}"
fi
# The kit's vLLM serves reasoning in a `reasoning` field (its inkling reasoning parser); TensorFold names it
# reasoning_content. For Derisked both are sent (TF_REASONING_FIELD: reasoning_content, reasoning or both).
if [[ "$RERISKED" == 1 ]]; then export TF_REASONING_FIELD="${TF_REASONING_FIELD:-both}"; fi

# One stream's cache at a CONTEXT-token window. Per token: the 8 full visits' K and V (bf16: 8 x 1024 x 2 x 2 = 32,768 bytes;
# fp8: 8 x 2 x (1024 + 8 scales x 4) = 16,896 bytes); the 40 sliding visits keep fixed 1,536-row rings and 48 visits keep conv
# states (~0.24 GiB together a stream). The engine reported 1.24 GiB a stream at 32,768 tokens, which this reproduces.
# The DSpark head's global layer adds 4,096 bytes a token; DFlash2 a fixed 40 MiB ring a stream (5 layers' K and V over
# its 2,048-position window), inside the rounding. PROVISIONAL.
kv_gib() {
  local ctx=${1:-$CONTEXT} per=32768
  [[ "$KV_DTYPE" == fp8 ]] && per=16896
  [[ "$ctx" =~ ^[0-9]+$ ]] || ctx=$CONTEXT
  [[ "$DRAFTS" == 1 && "$DRAFTER" == dspark ]] && per=$((per + 4096))
  echo $(( (per * ctx + 268435456 + 1073741823) / 1073741824 ))
}
# MemAvailable a start needs: weights, every stream's window, scratch slack and the floor. PROVISIONAL.
mem_need_gib() {
  local ctx=${1:-$CONTEXT}
  echo $(( WEIGHTS_GIB + PARALLEL * $(kv_gib "$ctx") + 4 + MEM_FLOOR_GIB ))
}
MEM_NEED_GIB="${MEM_NEED_GIB:-}"
# Under WSL2 the floor is GPU memory left free while loading; a loaded 4 x 262k v3 server leaves ~10 GiB of a 64,000 MiB
# carve-out free when idle (~5.8 GiB at a 162k-token prompt), so the floor there is small.
if [[ "$IS_WSL" == 1 ]]; then MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-2}"; else MEM_FLOOR_GIB="${MEM_FLOOR_GIB:-$TENSORFOLD_MEMORY_RESERVE_GIB}"; fi
# Memory a start can use, in GiB: MemAvailable natively; the GPU's free memory (nvidia-smi) under WSL2.
mem_avail_gib() {
  if [[ "$IS_WSL" == 1 ]] && command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | awk 'NR == 1 {print int($1 / 1024)}'
  else
    awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo   # not free(1): its row labels are translated
  fi
}
mem_avail_label() { if [[ "$IS_WSL" == 1 ]]; then echo "GPU free, nvidia-smi"; else echo MemAvailable; fi; }

KERNEL_CACHE="${KERNEL_CACHE:-$HOME/.cache/tensorfold-inkling2}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/inkling2-mini-tf}"
LOG_DIR="${LOG_DIR:-$HOME/.cache/tensorfold-inkling2/logs}"
IMAGE_FREE_GB="${IMAGE_FREE_GB:-40}"
PREPARED_MARKER="$STATE_DIR/prepared"
VERIFIED_MARKER="$STATE_DIR/verified"

_c() { [[ -t "$1" ]] && printf '\033[%sm' "$2" || true; }
log()  { printf '%s[%s]%s %s\n' "$(_c 1 '1;36')" "$(basename "$0")" "$(_c 1 0)" "$*"; }
warn() { printf '%s[%s] WARN:%s %s\n' "$(_c 2 '1;33')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; }
die()  { printf '%s[%s] ERROR:%s %s\n' "$(_c 2 '1;31')" "$(basename "$0")" "$(_c 2 0)" "$*" >&2; exit 1; }

# size and mtime of the weight files (and the DFlash2 draft's): a change makes prepare.sh hash them again
weights_stamp() {
  local f out=""
  # the Temet variants' files differ only in content (same sizes), so the expected revision and hashes are part of the stamp
  [[ "$DRAFTER" == temet ]] && out+="$DRAFTER_REV $DRAFTER_SHA256 $TEMET_CONFIG_SHA256 $TEMET_HOTVOCAB_SHA256 "
  local -a files=("$MODEL_DIR/$SHARD_NAME" "$MODEL_DIR/$MTP_NAME")
  [[ "$DFLASH2" == 1 ]] && files+=("$DRAFTER_DIR/$DRAFTER_NAME")
  [[ "$DRAFTER" == temet ]] && files+=("$DRAFTER_DIR/config.json" "$DRAFTER_DIR/$TEMET_HOTVOCAB_NAME")
  for f in "${files[@]}"; do
    out+="$(stat -c '%s %Y' "$f" 2>/dev/null || echo missing) "
  done
  echo "$out"
}
prepared_state() {
  local label
  label=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null || echo missing)
  echo "model=$MODEL_DIR $(weights_stamp)image=$label patches=$(image_hash)"
}
