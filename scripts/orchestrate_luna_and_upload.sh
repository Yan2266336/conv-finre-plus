#!/usr/bin/env bash
# Waits for a background eval process (PID as $1) to exit, then launches a
# second eval (model as $2, defaults to gpt-5.6-luna-foundry) on the same 18
# conditions, then uploads the results to the hub target in the config. Each
# step logs and continues.
#
# Usage:
#   nohup ./scripts/orchestrate_luna_and_upload.sh <first-run-pid> [model] \
#     > /tmp/orch.out 2>&1 &
#
# The interpreter comes from CFP_PYTHON if set, else python3 -- run_eval.sh
# does its own discovery for the eval step. Environment variables live in
# .env at the project root, so unset any that a launching shell may still
# carry from a different source.
set -uo pipefail
cd "$(dirname "$0")/.."
unset HF_TOKEN ANTHROPIC_FOUNDRY_API_KEY ANTHROPIC_FOUNDRY_RESOURCE
export PYTHONPATH=./src
CFP_PYTHON="${CFP_PYTHON:-$(command -v python3 || command -v python)}"

WAIT_PID="${1:?usage: $0 <first-run-pid> [model]}"
MODEL="${2:-gpt-5.6-luna-foundry}"
STAMP=$(date +%Y%m%d-%H%M%S)
ORCH_LOG="logs/orchestrator-${STAMP}.log"
mkdir -p logs
exec >> "$ORCH_LOG" 2>&1

echo "=== $(date -Iseconds) orchestrator started (PID $$) ==="
echo "orchestrator log: $ORCH_LOG"
echo "waiting for process ${WAIT_PID} to exit..."
while kill -0 "${WAIT_PID}" 2>/dev/null; do sleep 60; done
echo "$(date -Iseconds) process ${WAIT_PID} exited"

echo "$(date -Iseconds) launching eval: ${MODEL}"
EVAL_LOG="logs/${MODEL}-${STAMP}.log"
bash scripts/run_eval.sh "${MODEL}" \
  --hub-dataset YanAdjeNole/conv-finre-plus \
  --hub-dataset YanAdjeNole/conv-finre-plus-single-agent \
  --condition conv-finre-plus \
  > "$EVAL_LOG" 2>&1
EVAL_EXIT=$?
echo "$(date -Iseconds) ${MODEL} eval exited with $EVAL_EXIT (log: $EVAL_LOG)"

if [ "$EVAL_EXIT" -ne 0 ]; then
  echo "${MODEL} failed; skipping upload. Investigate $EVAL_LOG and rerun:"
  echo "  bash scripts/run_eval.sh ${MODEL} \\"
  echo "    --hub-dataset YanAdjeNole/conv-finre-plus \\"
  echo "    --hub-dataset YanAdjeNole/conv-finre-plus-single-agent \\"
  echo "    --condition conv-finre-plus"
  exit 1
fi

echo "$(date -Iseconds) attempting upload"
# The upload requires data/questionnaires/pseudonym_map.json to exist. It is
# a defensive check: prompts on the Hub are already pseudonymised, so the
# model responses cannot contain real names -- but the safety code refuses
# without a map to check against. Put Yan's map at that path before this
# runs, or the upload will fail here and you retry manually.
"${CFP_PYTHON}" <<'PY'
import sys
sys.path.insert(0, 'src')
from cfp_eval.config import load_eval_config
from cfp_eval.hub import target_from_config, upload_results, describe

cfg = load_eval_config('configs/eval/models.yaml')
target = target_from_config(cfg.hub)
if target is None:
    print('no upload target configured; hub.repo_id must be set in models.yaml')
    sys.exit(1)
try:
    report = upload_results(cfg.output_root, target, dry_run=False)
    print(describe(report, dry_run=False))
except Exception as e:
    print(f'upload failed: {type(e).__name__}: {e}')
    print('If this says "pseudonym map not found", put the real map at')
    print('  data/questionnaires/pseudonym_map.json')
    print('then rerun the upload step:')
    print("  PYTHONPATH=./src python -c \"")
    print("  from cfp_eval.config import load_eval_config")
    print("  from cfp_eval.hub import target_from_config, upload_results, describe")
    print("  cfg = load_eval_config('configs/eval/models.yaml')")
    print("  print(describe(upload_results(cfg.output_root, target_from_config(cfg.hub))))\"")
    sys.exit(1)
PY
UPLOAD_EXIT=$?

echo "=== $(date -Iseconds) orchestrator done (upload exit $UPLOAD_EXIT) ==="
