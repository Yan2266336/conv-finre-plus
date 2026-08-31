#!/usr/bin/env bash
# Start an SGLang OpenAI-compatible server on a GPU node, and publish where it
# is so an evaluation run can find it.
#
# Serving rather than an offline engine: one server answers every condition and
# every model comparison against it, where an offline engine reloads the
# weights for each run. It also means local models reach the framework through
# the same OpenAI-compatible backend as the hosted ones, so there is one client
# path to keep working instead of two.
#
#   sbatch scripts/start_sglang.sh                                  # defaults
#   MODEL=Qwen/Qwen3-32B TP=2 sbatch --gres=gpu:2 scripts/start_sglang.sh
#
# Then, from the login node:
#   cat cache/sglang_endpoint     ->  http://<host>:<port>/v1
#   PYTHONPATH=./src python -m cfp_eval.cli --config configs/eval/local_served.yaml
#
#SBATCH --job-name=cfp-sglang
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=logs/sglang-%j.out

# SGLang JIT-compiles kernels, which needs a real compiler. The cluster ships
# the CUDA runtime but not the toolchain; nvcc comes from the module, and
# without it model load dies deep inside kernel compilation with an exit 127
# that says nothing about the cause.
set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs cache

# Site settings, if this machine has any; everything has a default.
[[ -f scripts/site.sh ]] && source scripts/site.sh

# SGLang compiles its kernels at startup and needs a real nvcc. On a cluster
# that is usually a module rather than a system install, named per site.
if [[ -n "${CFP_MODULES:-}" ]] && command -v module >/dev/null 2>&1; then
  for m in $CFP_MODULES; do module load "$m" 2>/dev/null || true; done
fi

export PATH="$(dirname "$PY"):$PATH"
if [[ -z "${CUDA_HOME:-}" ]] || ! command -v nvcc >/dev/null 2>&1; then
  echo "ERROR: CUDA_HOME unset or nvcc not on PATH." >&2
  echo "       On a module-based cluster set CFP_MODULES in scripts/site.sh," >&2
  echo "       e.g. CFP_MODULES=\"CUDA/12.8.0 GCC/13.3.0\"." >&2
  exit 1
fi

MODEL=${MODEL:-Qwen/Qwen3-8B}
PORT=${PORT:-8000}
TP=${TP:-1}                          # must equal the GPU count in --gres
CONTEXT_LENGTH=${CONTEXT_LENGTH:-32768}
MEM_FRACTION=${MEM_FRACTION:-0.85}
EXTRA_SGLANG_ARGS=${EXTRA_SGLANG_ARGS:-}
# Whatever can import sglang: the active environment by default, a hardcoded
# path only where one was configured for this machine.
PY="${CFP_PYTHON:-${PY:-}}"
if [[ -z "$PY" ]] || ! "$PY" -c "import sglang" >/dev/null 2>&1; then
  for candidate in "${CONDA_PREFIX:-}/bin/python" "${VIRTUAL_ENV:-}/bin/python" \
                   "$(command -v python3 || true)"; do
    [[ -x "${candidate:-}" ]] && "$candidate" -c "import sglang" >/dev/null 2>&1 \
      && { PY="$candidate"; break; }
  done
fi
[[ -n "$PY" ]] || { echo "ERROR: no python here can import sglang; set CFP_PYTHON" >&2; exit 1; }

# flashinfer shells out to `ninja` during kernel compilation. It ships with
# the conda environment, but `module load` rewrites PATH, so naming the
# interpreter by full path is not enough -- its bin directory has to be on
# PATH as well.
export PATH="$(dirname "$PY"):$PATH"
command -v ninja >/dev/null || { echo "ERROR: ninja not on PATH" >&2; exit 1; }

export HF_HOME="${HF_HOME:-$PWD/.hf}"
export TOKENIZERS_PARALLELISM=false

ENDPOINT="http://$(hostname):${PORT}/v1"
echo "$ENDPOINT" > cache/sglang_endpoint

echo "============================================================"
echo "  job          : ${SLURM_JOB_ID:-interactive}"
echo "  node         : $(hostname)"
echo "  model        : $MODEL"
echo "  tp / port    : $TP / $PORT"
echo "  context      : $CONTEXT_LENGTH   mem-fraction: $MEM_FRACTION"
echo "  CUDA_HOME    : $CUDA_HOME"
echo "  endpoint     : $ENDPOINT  (also in cache/sglang_endpoint)"
echo "============================================================"

exec "$PY" -m sglang.launch_server \
  --model-path "$MODEL" \
  --port "$PORT" \
  --tp-size "$TP" \
  --mem-fraction-static "$MEM_FRACTION" \
  --context-length "$CONTEXT_LENGTH" \
  --host 0.0.0.0 \
  $EXTRA_SGLANG_ARGS
