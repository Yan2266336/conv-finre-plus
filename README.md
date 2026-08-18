# Multi-LLM Conv-FinRe Dialogue Generator

This project turns the single-LLM role-play version of Conv-FinRe into a real multi-agent system:

- Rational Utility advisor
- Market Momentum advisor
- Risk Sensitivity advisor
- User agent

Each role can use a different backend:
- OpenAI
- Anthropic
- Gemini
- OpenAI-compatible servers (vLLM, LM Studio, Ollama gateway, etc.)
- local `transformers` models
- mock provider for dry runs

## What this version supports

- Reads the questionnaire Excel with 10 users
- Reads the per-user `run_summary*.json` trajectory files
- Matches questionnaire rows to trajectory files by `Name`
- Calibrates user-specific utility parameters with inverse optimization
- Generates onboarding dialogue
- Generates step-wise 3-advisor + 1-user conversations
- Saves structured JSON outputs per user and an aggregate manifest

## Important note about market reconstruction

The original notebook used a separate raw stock market file. You have now uploaded that file, `multi_assets_20251017.json`, so the provided configs are already set to **exact mode** and will build the market tape directly from the raw stock JSON.

This project still supports two modes:

1. **Exact mode**: provide `stock_json_path` and use the original raw market file.
2. **Fallback mode**: if `stock_json_path` is missing, reconstruct a shared market tape from the best available `observations` in the run summaries.

Fallback mode remains available for portability, but with your uploaded market JSON you should use exact mode.

## Quick start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set environment variables

Copy `.env.example` to `.env` and fill in the keys you need.

### 3. Edit the config

Use one of the configs in `configs/`.

### 4. Run

```bash
export PYTHONPATH=./src
python -m multi_llm_finre.cli --config configs/uploaded_data_mock.yaml
```

For real APIs:

```bash
export PYTHONPATH=./src
python -m multi_llm_finre.cli --config configs/uploaded_data_real.yaml
```

## Config examples

### A. Full API mix
- utility advisor: GPT-5.2 / GPT-5.4
- momentum advisor: Gemini
- risk advisor: Claude
- user: DeepSeek via OpenAI-compatible endpoint

### B. Local user model
- user provider = `local_transformers`
- model = local or Hugging Face Llama checkpoint

### C. Dry run
- all providers = `mock`

## Output

Each run writes:
- one onboarding file per user
- one step-dialogue file per user
- one merged conversation file per user
- one run manifest JSON

## Suggested project layout for your environment

```text
data/
  questionnaires/
    IR Stock Questionaires (Responses).xlsx
  summaries/
    run_summary_*.json
  raw_market/
    stock_market.json   # optional, preferred if available
```

## Real model notes

### OpenAI
This code distinguishes GPT-5 family from GPT-4o family:
- GPT-5 uses the Responses API
- GPT-4o / GPT-4o-mini use Chat Completions

### OpenAI-compatible servers
Use this for:
- DeepSeek through compatible gateways
- local vLLM
- LM Studio style endpoints

### Local Transformers
Use this when the user role is a local Llama or another local HF model.

## Typical commands

Run only one user:
```bash
python -m multi_llm_finre.cli --config configs/uploaded_data_mock.yaml --user-name "Yan Wang"
```

Run first 3 users:
```bash
python -m multi_llm_finre.cli --config configs/uploaded_data_mock.yaml --limit 3
```

## Main outputs

- `outputs/<run_name>/<user_id>/onboarding.json`
- `outputs/<run_name>/<user_id>/step_dialogues.json`
- `outputs/<run_name>/<user_id>/full_conversation.json`
- `outputs/<run_name>/run_manifest.json`


## Uploaded exact-market config

All three provided configs already point to:

```text
/mnt/data/multi_assets_20251017.json
```

So you can run the exact market pipeline immediately without editing `stock_json_path`.


## Bundled data layout

This self-contained package includes the uploaded source files inside the project:

- `data/questionnaires/IR Stock Questionaires (Responses).xlsx`
- `data/trajectories/run_summary_*.json`
- `data/market/multi_assets_20251017.json`

The config files under `configs/` reference these bundled copies.


## API key configuration

This refactored version resolves API secrets in `src/multi_llm_finre/config.py`, not in provider classes.
You can configure each remote model in any of these ways:

```yaml
api_key_env: OPENAI_API_KEY
```

```yaml
api_key: ${OPENAI_API_KEY}
```

```yaml
api_key: sk-...
```

The first two are recommended. Providers now only consume the resolved `api_key`.
