#!/usr/bin/env bash
#
# ============================================================================
#  Conv-FinRe+ : run one model over the evaluation sets
# ============================================================================
#
#  ONE script for every model. Hosted models are called directly; local ones
#  get an SGLang server started for them and shut down afterwards. Which of the
#  two happens is decided by the model's entry in configs/eval/models.yaml, so
#  switching models means changing a name and nothing else.
#
# ----------------------------------------------------------------------------
#  QUICK START
# ----------------------------------------------------------------------------
#
#    bash scripts/run_eval.sh --list                 # what can be run
#    bash scripts/run_eval.sh gpt-4o --limit 20      # a 20-record trial
#    bash scripts/run_eval.sh gpt-4o                 # a hosted model, in full
#    sbatch scripts/run_eval.sh qwen3-8b             # a local model, on a GPU
#
#  Hosted models run anywhere, including the login node. Local models need a
#  GPU, so submit them with sbatch AND ask for the GPUs -- the job's header
#  requests none, because how many depends on the model:
#
#    sbatch --gres=gpu:h100:2 scripts/run_eval.sh qwen3.8-27b
#
#  The number is the model's `tp` in configs/eval/models.yaml. The script
#  checks what the job was actually given and refuses up front rather than
#  letting the server fail half a minute in.
#
# ----------------------------------------------------------------------------
#  USAGE
# ----------------------------------------------------------------------------
#
#    bash   scripts/run_eval.sh <model> [options]     # run here and now
#    sbatch scripts/run_eval.sh <model> [options]     # run under the scheduler
#
#  Options:
#    --list                  list the models and conditions, run nothing
#    --limit N               only the first N records of each condition
#    --condition SUBSTRING   run only conditions whose name contains this
#                            (repeatable; overrides the config's list)
#    --hub-dataset OWNER/NAME  read the conditions from this Hub dataset
#                            (repeatable; overrides the config's hub_datasets)
#    --local                 read the local build under dataset_root instead
#                            of the Hub
#    --no-resume             start over instead of continuing a partial run
#    --upload                publish the results to the Hugging Face Hub after
#                            the run; local files are kept either way. Needs
#                            HF_TOKEN (a write token) in .env
#    --upload-only           publish what is already under the output root and
#                            evaluate nothing -- no dataset, no model, no GPU.
#                            For a run that finished but whose upload did not
#    --dry-run-upload        run the publication checks, send nothing
#    --hub-repo OWNER/NAME   the repository to publish to
#    --public / --private    repository visibility (private by default)
#    --config PATH           a different registry (default configs/eval/models.yaml)
#    --output PATH           a different output root
#
#  Environment overrides (all optional):
#    CFP_PYTHON=/path/python  interpreter; defaults to the active environment
#    CFP_MODULES="CUDA/12.8.0 GCC/13.3.0"
#                             modules to load before serving a local model
#    CFP_GPUS=2               GPUs to ask for; defaults to the model's `tp`
#    CFP_READY_MINUTES=90     how long to wait for the server to come up; the
#                             first run of a model downloads its weights first
#
#  Put anything this machine always needs in scripts/site.sh -- see
#  scripts/site.sh.example. That file is gitignored, so each machine keeps its
#  own and the script itself stays portable.
#
# ----------------------------------------------------------------------------
#  EXAMPLES
# ----------------------------------------------------------------------------
#
#    # Try a hosted model on 20 records before committing to a full run
#    bash scripts/run_eval.sh gpt-4o --limit 20
#
#    # A full hosted run over the three default conditions
#    bash scripts/run_eval.sh claude-sonnet-5
#
#    # One condition only
#    bash scripts/run_eval.sh deepseek-v4-flash --condition hist-full
#
#    # A local 8B model on one GPU
#    sbatch scripts/run_eval.sh qwen3-8b
#
#    # A local 32B model; two GPUs are requested automatically from its tp
#    sbatch scripts/run_eval.sh qwen3-32b
#
#    # More GPUs than the model asks for, and a longer wall clock
#    CFP_GPUS=4 CFP_TIME=16:00:00 sbatch scripts/run_eval.sh llama-3.3-70b-instruct
#
#    # Evaluate, then publish the results to a private dataset repository
#    bash scripts/run_eval.sh gpt-4o --upload --hub-repo me/cfp-results
#
#    # Check what would be published without sending it
#    bash scripts/run_eval.sh gpt-4o --dry-run-upload --hub-repo me/cfp-results
#
#    # Several hosted models, one after another
#    for m in gpt-4o claude-sonnet-5 deepseek-v4-flash; do
#      bash scripts/run_eval.sh "$m"
#    done
#
# ----------------------------------------------------------------------------
#  WHERE THE ANSWERS GO
# ----------------------------------------------------------------------------
#
#    outputs/cfp_eval/<condition>/<model>/samples_cfp.jsonl   the responses
#    outputs/cfp_eval/<condition>/<model>/run_meta.json       how they were made
#
#  This is the layout the analysis package reads, so nothing sits between a run
#  and the scoring. No metric is computed here: only the raw response is kept,
#  and every score is derived from it downstream, so redefining a metric never
#  means running the models again.
#
#  A run resumes by default. Re-running after a job hit its time limit, or
#  after a key ran out of credit, asks only for what is still missing.
#
# ----------------------------------------------------------------------------
#  ADDING A MODEL
# ----------------------------------------------------------------------------
#
#  Edit configs/eval/models.yaml. A hosted model:
#
#    my-model:
#      kind: openai_compatible        # or openai / anthropic
#      model: provider/model-name
#      base_url: https://api.provider.com/v1
#      api_key_env: MY_PROVIDER_KEY   # the variable's name; value in .env
#      concurrency: 8
#
#  A local one:
#
#    my-local-model:
#      kind: sglang_served
#      model: org/Model-Name          # a HuggingFace id or a local path
#      concurrency: 16
#      serve: {tp: 2, context_length: 32768, mem_fraction: 0.85}
#
# ============================================================================

#SBATCH --job-name=cfp-eval
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=logs/cfp-eval-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs cache

CONFIG=configs/eval/models.yaml
MODEL=""
UPLOAD_ONLY=0
OUTPUT=""
EXTRA=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --list)        EXTRA+=(--list); shift ;;
    --limit)       EXTRA+=(--limit "$2"); shift 2 ;;
    --condition)   EXTRA+=(--condition "$2"); shift 2 ;;
    --hub-dataset) EXTRA+=(--hub-dataset "$2"); shift 2 ;;
    --local)       EXTRA+=(--local); shift ;;
    --no-resume)   EXTRA+=(--no-resume); shift ;;
    --upload)      EXTRA+=(--upload); shift ;;
    --upload-only) EXTRA+=(--upload-only); UPLOAD_ONLY=1; shift ;;
    --dry-run-upload) EXTRA+=(--dry-run-upload); shift ;;
    --hub-repo)    EXTRA+=(--hub-repo "$2"); shift 2 ;;
    --public)      EXTRA+=(--public); shift ;;
    --private)     EXTRA+=(--private); shift ;;
    --config)      CONFIG="$2"; shift 2 ;;
    --output)      OUTPUT="$2"; shift 2 ;;
    -h|--help)     sed -n '2,120p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    -*)            echo "unknown option: $1" >&2; exit 2 ;;
    *)             MODEL="$1"; shift ;;
  esac
done

# Site settings, if this machine has any. Everything in it has a default.
# Anything already set in the environment wins: `CFP_PYTHON=... sbatch ...` is
# documented to work, and a site file that assigns unconditionally would
# silently ignore it.
_ENV_BEFORE_SITE=$(declare -p CFP_PYTHON CFP_MODULES CFP_GPUS CFP_PORT \
                     CFP_READY_MINUTES 2>/dev/null || true)
[[ -f scripts/site.sh ]] && source scripts/site.sh
eval "$_ENV_BEFORE_SITE"

# The interpreter: whatever was told to us, else the first candidate that can
# actually import what the framework needs. A hardcoded path is correct on
# exactly the machine it was written on; checking is correct everywhere.
export PYTHONPATH=./src
usable() { PYTHONPATH=./src "$1" -c "import yaml, pydantic, cfp_eval" 2>/dev/null; }

PY=""
for candidate in "${CFP_PYTHON:-}" "${CONDA_PREFIX:-}/bin/python" \
                 "${VIRTUAL_ENV:-}/bin/python" \
                 "$(command -v python3 || true)" "$(command -v python || true)"; do
  [[ -x "${candidate:-}" ]] && usable "$candidate" && { PY="$candidate"; break; }
done

if [[ -z "$PY" ]]; then
  echo "ERROR: no python here can import the framework's dependencies." >&2
  echo "       Tried: ${CFP_PYTHON:-(CFP_PYTHON unset)}, \$CONDA_PREFIX," >&2
  echo "       \$VIRTUAL_ENV, python3, python." >&2
  echo "       Activate the environment that has them, or set CFP_PYTHON --" >&2
  echo "       see scripts/site.sh.example." >&2
  [[ -n "${CFP_PYTHON:-}" ]] && {
    echo "       What CFP_PYTHON is missing:" >&2
    PYTHONPATH=./src "$CFP_PYTHON" -c "import yaml, pydantic, cfp_eval" 2>&1 \
      | tail -2 | sed 's/^/         /' >&2; }
  exit 1
fi
export HF_HOME="${HF_HOME:-$PWD/.hf}"
export TOKENIZERS_PARALLELISM=false
[[ -n "$OUTPUT" ]] && export CFP_OUTPUT_ROOT="$OUTPUT"

if [[ " ${EXTRA[*]:-} " == *" --list "* ]]; then
  exec "$PY" -m cfp_eval.cli --config "$CONFIG" --list
fi

if [[ -z "$MODEL" && "$UPLOAD_ONLY" == "0" ]]; then
  echo "usage: $0 <model> [options]     ($0 --list to see the models)" >&2
  exit 2
fi

# Publishing results that already exist reads no dataset, loads no model and
# needs no GPU. A run whose evaluation finished and whose upload did not should
# not have to buy the hardware again to get a second chance at sending it.
if [[ "$UPLOAD_ONLY" == "1" ]]; then
  echo "============================================================"
  echo "  publishing results under ${CFP_OUTPUT_ROOT:-the configured output root}"
  echo "  job        : ${SLURM_JOB_ID:-interactive on $(hostname)}"
  echo "============================================================"
  exec "$PY" -m cfp_eval.cli --config "$CONFIG" ${EXTRA[@]+"${EXTRA[@]}"}
fi

# Ask the config what this model needs. Doing it here rather than duplicating
# the registry in bash keeps one list to maintain.
eval "$("$PY" -m cfp_eval.cli --config "$CONFIG" --describe "$MODEL")"

echo "============================================================"
echo "  model      : $MODEL  ($CFP_KIND)"
echo "  config     : $CONFIG"
echo "  job        : ${SLURM_JOB_ID:-interactive on $(hostname)}"
echo "============================================================"

if [[ "$CFP_NEEDS_SERVER" == "0" ]]; then
  exec "$PY" -m cfp_eval.cli --config "$CONFIG" --model "$MODEL" \
     ${EXTRA[@]+"${EXTRA[@]}"}
fi

# ---- from here on: a local model, which needs a GPU and a server ------------

if [[ -z "${SLURM_JOB_ID:-}" ]] && ! command -v nvidia-smi >/dev/null 2>&1; then
  cat >&2 <<MSG
ERROR: $MODEL is a local model and there is no GPU here.
       Submit it instead:   sbatch scripts/run_eval.sh $MODEL
MSG
  exit 1
fi

GPUS="${CFP_GPUS:-$CFP_TP}"
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  HAVE=$(echo "${CUDA_VISIBLE_DEVICES:-}" | tr ',' '\n' | grep -c . || true)
  if [[ "$HAVE" -lt "$CFP_TP" ]]; then
    echo "ERROR: $MODEL needs tp=$CFP_TP but this job has $HAVE GPU(s)." >&2
    echo "       Resubmit with: sbatch --gres=gpu:$CFP_TP scripts/run_eval.sh $MODEL" >&2
    exit 1
  fi
fi

# SGLang JIT-compiles kernels: nvcc comes from the module, ninja from the conda
# environment, and `module load` rewrites PATH so the environment's bin has to
# be put back or the compile dies with an exit 127 that names nothing.
if [[ -n "${CFP_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
  for m in $CFP_MODULES; do module load "$m" 2>/dev/null || true; done
fi
# Putting the interpreter's bin back on PATH: `module load` rewrites PATH, and
# the environment's own tools (ninja among them) disappear from it.
#
# Asked of the interpreter rather than assumed from its path, because a venv
# built with --system-site-packages has only python and pip in its own bin and
# borrows every console script -- ninja included -- from the environment it was
# built on. Taking just `dirname $PY` there finds no ninja and the run dies two
# seconds in, having reported nothing about the model.
PY_BINS=$("$PY" - <<'PROBE'
import os, sys, sysconfig
seen = [os.path.dirname(os.path.abspath(sys.executable)),
        sysconfig.get_path("scripts"),
        os.path.join(sys.base_prefix, "bin")]
print(os.pathsep.join(dict.fromkeys(d for d in seen if d and os.path.isdir(d))))
PROBE
)
export PATH="${PY_BINS:-$(dirname "$PY")}:$PATH"
for tool in nvcc ninja; do
  command -v "$tool" >/dev/null || {
    echo "ERROR: $tool is not on PATH, and a local model cannot be served" >&2
    echo "       without it (SGLang compiles its kernels at startup)." >&2
    echo "       On a module-based cluster, set CFP_MODULES in scripts/site.sh," >&2
    echo "       e.g. CFP_MODULES=\"CUDA/12.8.0 GCC/13.3.0\"." >&2
    exit 1; }
done

PORT="${CFP_PORT:-$((8000 + RANDOM % 1000))}"
export SGLANG_ENDPOINT="http://127.0.0.1:${PORT}/v1"
export SGLANG_API_KEY="${SGLANG_API_KEY:-not-checked}"
SERVER_LOG="logs/sglang-${MODEL}-${SLURM_JOB_ID:-local}.log"

echo "  serving    : $CFP_MODEL_PATH  tp=$CFP_TP port=$PORT${CFP_EXTRA_ARGS:+  $CFP_EXTRA_ARGS}"
echo "  server log : $SERVER_LOG"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# Word-split on purpose: CFP_EXTRA_ARGS is a model's own server flags, and
# empty expands to nothing.
# shellcheck disable=SC2086
"$PY" -m sglang.launch_server \
  --model-path "$CFP_MODEL_PATH" \
  --port "$PORT" --tp-size "$CFP_TP" \
  --mem-fraction-static "$CFP_MEM_FRACTION" \
  --context-length "$CFP_CONTEXT_LENGTH" \
  ${CFP_EXTRA_ARGS:-} \
  --host 127.0.0.1 > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
# However this script ends -- finished, failed, or scancelled -- the server
# goes with it. A server left running holds a GPU until the job's time limit.
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT INT TERM

# The first run of a model downloads its weights before it loads them, and a
# 27B is an hour of that on a slow day. The old thirty-minute ceiling gave up
# partway through the download and threw the allocation away, so the budget is
# generous and the loop leans on the death check instead: a server that fails
# is noticed in ten seconds, and only a working one is waited for.
READY_MINUTES="${CFP_READY_MINUTES:-90}"
echo "  waiting for the server, up to ${READY_MINUTES} min"
echo "    (a model being downloaded for the first time spends most of it there;"
echo "     $SERVER_LOG shows the progress)"
DEADLINE=$(( SECONDS + READY_MINUTES * 60 ))
while ! curl -sf "$SGLANG_ENDPOINT/models" >/dev/null 2>&1; do
  kill -0 $SERVER_PID 2>/dev/null || {
    echo "ERROR: the server died while starting. Its log ends:" >&2
    tail -30 "$SERVER_LOG" >&2
    exit 1; }
  if (( SECONDS > DEADLINE )); then
    echo "ERROR: the server was still not ready after ${READY_MINUTES} min." >&2
    echo "       If it was downloading, raise CFP_READY_MINUTES or fetch the" >&2
    echo "       weights first; see $SERVER_LOG." >&2
    exit 1
  fi
  sleep 10
done
echo "  server is up after $(( SECONDS / 60 )) min"

"$PY" -m cfp_eval.cli --config "$CONFIG" --model "$MODEL" \
     ${EXTRA[@]+"${EXTRA[@]}"}
