#!/usr/bin/env bash
#SBATCH --job-name=cfp-sim
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/cfp-sim-%j.out
#SBATCH --signal=B:TERM@120
#
# Agentic-user episodes for RQ2. Resumable: finished episodes are skipped.
#
#   bash   scripts/run_simulation.sh --pilot            # 2 participants x run 0
#   sbatch scripts/run_simulation.sh                    # everything in run.yaml
#   sbatch scripts/run_simulation.sh --harness codex    # one harness
#
# Interrupts (Ruling R14): `exec` makes python the batch step's process, so
# Ctrl-C, `scancel` (SIGTERM) and --signal (SIGTERM 2 min before the time
# limit) reach the orchestrator, which ends every harness process group, marks
# running episodes "interrupted" and exits 130. Resubmit to resume them.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
if command -v module >/dev/null 2>&1; then module load nodejs/20.13.1-GCCcore-13.3.0 || true; fi
PY="${CFP_PYTHON:-python3}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m conv_finre_plus.simulation.orchestrator "$@"
