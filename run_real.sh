#!/usr/bin/env bash
set -euo pipefail

# Secrets live in .env (gitignored), not in this file.
#   cp .env.example .env && chmod 600 .env   # then fill in your keys

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${HERE}/.env"

if [[ ! -f "${ENV_FILE}" ]]; then
    echo "error: ${ENV_FILE} not found. Run: cp .env.example .env && chmod 600 .env" >&2
    exit 1
fi

set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

for var in OPENAI_API_KEY GEMINI_API_KEY DEEPSEEK_API_KEY; do
    if [[ -z "${!var:-}" ]]; then
        echo "error: ${var} is empty in ${ENV_FILE}" >&2
        exit 1
    fi
done

export PYTHONPATH="${HERE}/src"

python -m multi_llm_finre.cli \
    --config "${HERE}/configs/uploaded_data_real.yaml" \
    --limit 1
