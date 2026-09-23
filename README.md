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
**[docs/new-cluster.md](docs/new-cluster.md)** is what to do to run this
somewhere else: what to bring, what is machine-specific, and what has gone wrong
before. **[docs/running.md](docs/running.md)** is the operating guide: where the data
comes from (Hub or local), how to score a model, what a run writes, and how the
results get published. **[docs/evaluation.md](docs/evaluation.md)** covers the
framework's internals.
**[docs/datasets.md](docs/datasets.md)** says what each evaluation set measures
and which one is the main experiment. The sets are on the Hub, private, under
`YanAdjeNole/conv-finre-plus` and three companions; a run downloads them itself
and `--local` reads the built directories instead.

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

### Evaluation — `src/cfp_eval/`

One script for every model. Whether it is called over an API or served locally
on a GPU is read from its entry in `configs/eval/models.yaml`, so switching
between them is changing a name.

```bash
bash   scripts/run_eval.sh --list                # models and conditions
bash   scripts/run_eval.sh gpt-4o --limit 20     # a trial first
bash   scripts/run_eval.sh gpt-4o                # hosted, in full
sbatch scripts/run_eval.sh qwen3-8b              # local, on one GPU
sbatch scripts/run_eval.sh qwen3-32b             # two GPUs, from its `tp`
```

Options:

| | |
|---|---|
| `--limit N` | the first N records of each condition |
| `--condition SUBSTRING` | only conditions whose name contains it; repeatable |
| `--no-resume` | start over instead of continuing |
| `--config PATH` | a different model registry |
| `--output PATH` | a different output root |

Environment: `CFP_PYTHON` (interpreter), `CFP_MODULES` (modules to load before
serving), `CFP_GPUS` (defaults to the model's `tp`). The `#SBATCH` lines in the
script are defaults for one cluster; override them on the command line rather
than editing the file:

```bash
sbatch --partition=gpu --account=myacct --time=16:00:00 \
       scripts/run_eval.sh llama-3.3-70b-instruct
```

**Registering a model.** Add an entry to `configs/eval/models.yaml` and nothing
else. Hosted:

```yaml
my-model:
  kind: openai_compatible        # or openai / anthropic
  model: provider/model-name
  base_url: https://api.provider.com/v1   # omit for openai and anthropic
  api_key_env: MY_PROVIDER_KEY   # read from .env; no key is written here
  concurrency: 8
```

Claude on Azure AI Foundry:

```yaml
my-foundry-claude:
  kind: azure_foundry_anthropic
  model: claude-sonnet-4-5       # the deployment name in the Foundry resource
  concurrency: 4
  # Reads ANTHROPIC_FOUNDRY_API_KEY and ANTHROPIC_FOUNDRY_RESOURCE from .env;
  # the URL https://<resource>.services.ai.azure.com/anthropic is built from
  # the resource name. Override with base_url / api_key_env / resource_env /
  # api_version when a proxy or a shared resource needs different values.
```

Served locally:

```yaml
my-local-model:
  kind: sglang_served
  model: org/Model-Name          # a HuggingFace id or a local path
  concurrency: 16
  serve: {tp: 2, context_length: 32768, mem_fraction: 0.85}
```

`tp` is the tensor-parallel size and must match the GPUs the job gets; the
script checks this and refuses rather than letting the server fail half a
minute in. `kind: sglang_served` means the script starts a server, waits for
it, runs, and shuts it down — including when the job is cancelled, so a server
never outlives the run holding a GPU.

Give a reasoning model room: it spends the budget on its working before the
answer, which is about sixty tokens. At `max_tokens: 512` every Qwen3 response
was still inside `<think>` when it was cut off and none of twenty parsed. The
default is 4096, and parsing strips reasoning blocks — including any JSON the
model wrote while thinking aloud.

**Publishing to the Hugging Face Hub.** Results stay on disk either way; the
upload is a copy, and it happens only when a run asks for it — an upload cannot
be taken back, so it is never a side effect of evaluating.

```bash
bash scripts/run_eval.sh gpt-4o --upload --hub-repo me/cfp-results
bash scripts/run_eval.sh gpt-4o --upload --hub-repo me/cfp-results --public
bash scripts/run_eval.sh gpt-4o --dry-run-upload --hub-repo me/cfp-results
```

Or set it once in `configs/eval/models.yaml`, so `--upload` alone is enough:

```yaml
hub:
  repo_id: me/cfp-results
  private: true          # `--public` is still needed on the command line
  repo_type: dataset
```

Repositories are private unless both the config and the command line say
otherwise, and the report spells out which it is before the files go. Only
`samples_cfp.jsonl` and `run_meta.json` are sent — not scratch files that
happen to be in the tree.

Before anything leaves the machine, the files are checked against the pseudonym
map for the participants' real names, and a match refuses the upload. So does a
missing map: without it there is no way to know, and no way to know is not a
pass.

The token is read from `HF_TOKEN` in `.env` and nowhere else — the same file as
the API keys, gitignored, one place to look:

```
HF_TOKEN=hf_xxxxxxxxxxxxxxxx          # needs write access
```

`.env` is found by searching upwards from wherever the run started, so a shell
in the project root, a shell three directories down, and an `sbatch` job that
lands somewhere else all read the same file. A token cached by `huggingface-cli
login` is not used: a scheduled job does not run as the person who logged in,
and an upload that works by hand and fails overnight is worse than one that
never worked.

**What a run writes.**

```
outputs/cfp_eval/<condition>/<model>/samples_cfp.jsonl   the raw responses
outputs/cfp_eval/<condition>/<model>/run_meta.json       how they were made
```

This is the layout the analysis stage reads, so nothing sits between them.
Runs resume by default: after a job hits its time limit or a key runs out of
credit, re-submitting asks only for what is missing. Conditions that differ
only in their labels carry identical prompts and are answered once, then
reused — seven inferences saved per model out of the fifteen in `cfp_main`.

**Which conditions.** The three defaults are the ones worth having first:
`hist-full` for the score with the whole conversation, `hist-market_only` for
the floor with none of it, and `hist-wrong_user` for the same quantity of
history belonging to someone else. A model scoring on the third as well as the
first was not reading the history.

[docs/evaluation.md](docs/evaluation.md) has the rest: what a cluster needs,
why vLLM does not run on this one, and how to set a machine up.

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
docs/running.md        how to run an evaluation, end to end
docs/new-cluster.md    moving it to another machine
docs/evaluation.md     the framework's internals
docs/datasets.md       what each evaluation set measures
configs/datasets/publish.yaml   which built set goes to which Hub repository
tests/  tests_eval/    717 tests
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
