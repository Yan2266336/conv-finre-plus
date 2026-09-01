# Conv-FinRe+

A benchmark for whether a language model, having read a longitudinal advisory
conversation, recommends what *this* investor would choose — or merely what the
advisors in the transcript said.

Forty-two people each made twenty-three real stock choices over a thirty-day
window. Their behaviour, not their self-report, is what the labels are fitted
to. Around each decision the pipeline generates the conversation that would
have surrounded it, builds evaluation sets that vary one thing at a time, runs
models against them, and scores the results.

```
questionnaire + real choices
        |
        v
 [generation]   conversations, one per participant, 23 steps each
        |         src/conv_finre_plus/generation/   →  outputs/cfp/
        v
 [datasets]     one file per experimental condition
        |         src/conv_finre_plus/datasets/     →  outputs/cfp_datasets/
        v
 [evaluation]   a model's ranking at every decision point
        |         src/cfp_eval/                     →  outputs/cfp_eval/
        v
 [analysis]     uNDCG, identification, ablations, figures
                  src/conv_finre_plus/analysis/     →  outputs/cfp_analysis/
```

Each stage reads what the previous one wrote and nothing else, so any of them
can be re-run alone. No metric is computed before the analysis stage: the
models' raw answers are what is stored, and every score is derived from them,
so changing how uNDCG is defined never means paying for the completions again.

## Quick start

```bash
export PYTHONPATH=./src            # or install the package

# What can be evaluated, and on which conditions
bash scripts/run_eval.sh --list

# A twenty-record trial before committing to a full run
bash scripts/run_eval.sh gpt-4o --limit 20

# A hosted model, in full
bash scripts/run_eval.sh gpt-4o

# An open-weight model, served locally on a GPU
sbatch scripts/run_eval.sh qwen3-8b
```

`bash scripts/run_eval.sh --help` prints the full usage.
**[docs/evaluation.md](docs/evaluation.md)** covers adding a model, choosing
conditions, and what a cluster needs.

## The four stages

### Generation — `docs/` · `src/conv_finre_plus/generation/`

Two architectures over the same evidence, so that a difference in the
conversations is attributable to how they were produced:

| | how a turn is made | models |
|---|---|---|
| `multi_agent` | six roles, one call each | gpt-4o ×4, claude-sonnet-5, deepseek-v4-flash |
| `single_agent` | the whole turn in one call | gpt-5.6-luna |

```bash
PYTHONPATH=./src python -m conv_finre_plus.generation.cli \
  --config configs/generation/real_multi_agent.yaml
bash scripts/progress.sh          # how far a run has got
```

Each role sees only what its own whitelist allows — the advisors never see the
choice the investor is about to make, the investor never sees the fitted
preference parameters — and the guards that enforce this are code, not prompt
wording. Participants appear under pseudonyms; a run refuses to finish if a
real name survives into its output.

### Datasets — `src/conv_finre_plus/datasets/`

One file per condition, each holding the same 42 × 23 decision points with one
thing changed:

```bash
PYTHONPATH=./src python -m conv_finre_plus.datasets.cli \
  --config configs/datasets/cfp_main.yaml
```

Varying the **history** answers how much of the conversation is needed:
`market_only` → `onboarding_only` → `recent_3` → `recent_5` → `full`.
Three more keep the same *quantity* of history and break only its relevance —
`shuffled`, `wrong_user`, `contradictory` — so a model that scores as well on
them was not reading it.

Varying the **labels** leaves the prompts identical and asks whether a finding
survives a different modelling choice: the sign of the fitted risk aversion,
the utility functional form, and whether the preference was estimated causally
(`prefix_only`) or with hindsight (`oracle`).

The step being predicted never appears in its own prompt.

### Evaluation — `src/cfp_eval/` · [docs/evaluation.md](docs/evaluation.md)

One script for every model; hosted ones are called directly and local ones get
a server started and torn down around them. Runs resume, so a job that hits its
time limit is re-submitted rather than restarted. Conditions that differ only
in their labels share a prompt set and are answered once.

### Analysis — `src/conv_finre_plus/analysis/`

```bash
PYTHONPATH=./src python -m conv_finre_plus.analysis.cli \
  --config configs/analysis/rq1_identification.yaml
```

Reads the responses, recomputes every metric, and writes the tables and figures
for each research question.

## Repository layout

```
src/conv_finre_plus/   generation, datasets, analysis
src/cfp_eval/          evaluation: backends, runner, CLI
src/multi_llm_finre/   the provider adapters both use
configs/               one directory per stage
scripts/run_eval.sh    evaluate a model, hosted or local
scripts/progress.sh    watch a generation run
docs/evaluation.md     the evaluation guide
tests/  tests_eval/    639 tests
```

## Setting up

```bash
pip install -r requirements.txt        # or use an existing environment
cp .env.example .env                   # provider keys; .env is gitignored
```

Scripts find a usable interpreter on their own. Where they cannot — a scheduler
whose jobs start from a different environment, or a cluster that puts CUDA
behind modules — copy `scripts/site.sh.example` to `scripts/site.sh` and fill
in what applies. That file is gitignored, so each machine keeps its own.

## What is not in this repository

`data/` and `outputs/` are gitignored. They hold the questionnaire responses,
the participants' real names, and the generated conversations. The pseudonym
map lives beside the real names in `data/`, never beside the outputs, so a
published output directory carries no way back to a person.

The generator's original single-purpose README is kept at
`docs/README_generator_legacy.md`.
