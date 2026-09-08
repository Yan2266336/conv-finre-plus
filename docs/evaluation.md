# Running an evaluation

Scoring a model on Conv-FinRe+ is one command. Hosted models are called
directly; local ones get an SGLang server started for them and shut down
afterwards. Which of the two happens is read from the model's entry in
`configs/eval/models.yaml`, so switching models means changing a name.

```bash
bash   scripts/run_eval.sh --list             # what can be run
bash   scripts/run_eval.sh gpt-4o --limit 20  # a trial before committing
bash   scripts/run_eval.sh gpt-4o             # a hosted model, in full
sbatch scripts/run_eval.sh qwen3-8b           # a local model, on a GPU
sbatch scripts/run_eval.sh qwen3-32b          # two GPUs, taken from its tp
```

`bash scripts/run_eval.sh --help` prints the full usage.

## What a run produces

```
outputs/cfp_eval/<condition>/<model>/samples_cfp.jsonl   the raw responses
outputs/cfp_eval/<condition>/<model>/run_meta.json       how they were made
```

No metric is computed at this stage. Only the response is stored, and every
score is derived from it downstream, so redefining uNDCG never means running
the models again. The layout is the one `conv_finre_plus.analysis.loaders`
already reads, so nothing sits between a run and the scoring.

Runs resume by default: re-submitting after a job hits its time limit, or after
a key runs out of credit, asks only for what is missing.

## Publishing results

```bash
bash scripts/run_eval.sh gpt-4o --upload --hub-repo me/cfp-results
bash scripts/run_eval.sh gpt-4o --dry-run-upload --hub-repo me/cfp-results
```

Local files are written and kept regardless; the upload is a copy. It happens
only when asked for, because it cannot be undone — a repository can be deleted,
but not un-downloaded. Repositories are private unless `--public` is given as
well, and the report says which before sending.

What is sent is `samples_cfp.jsonl` and `run_meta.json`: the models' answers,
the labels they are scored against, and how the run was configured. The
conversations themselves are not part of a results upload.

Everything is checked against `data/questionnaires/pseudonym_map.json` first,
and a real name anywhere in it refuses the upload. A missing map refuses it
too: unchecked is not the same as clean. Generation runs merge into that file
rather than replacing it, so a two-participant trial adds two entries instead
of leaving the check looking for two names out of forty-two. A relative path is
read from the project root, so the map is found from whatever directory the run
started in -- a check that quietly finds nothing is a check that passes
everything.

**The token.** Put it in `.env` at the project root, beside the API keys:

```
HF_TOKEN=hf_xxxxxxxxxxxxxxxx
```

It needs **write** access (huggingface.co/settings/tokens -> New token ->
Write). `.env` is gitignored.

That file is located by searching upwards from wherever the process started, so
it is read the same way from the project root, from a subdirectory, or from a
batch job the scheduler starts elsewhere -- the token is written down once and
found however the run is launched. A token cached by `huggingface-cli login` is
deliberately not accepted: a scheduled job does not run as the person who
logged in.

To read a different variable instead, name it in the config:

```yaml
hub:
  token_env: MY_HF_TOKEN     # still read from .env
```

## Where the conditions come from

The Hub, by default. `configs/eval/models.yaml` names the repositories:

```yaml
hub_datasets:
  - YanAdjeNole/conv-finre-plus
hub_cache: .cache/cfp_datasets
```

Each config is downloaded once, written into `hub_cache` as the same jsonl a
local build produces, and read from there afterwards. There is one code path
below that point: grouping, resume, output directories and the analysis stage
cannot tell where the data came from, and a rerun costs no download.

A Hub condition is named `<repo>__<config>` -- `conv-finre-plus__hist-full` --
because both arms have a `hist-full` and one output directory for the two would
merge the comparison they exist to make. That name is what `--condition`
matches and what the results directory is called.

```bash
bash scripts/run_eval.sh gpt-4o                                     # the Hub
bash scripts/run_eval.sh gpt-4o --hub-dataset YanAdjeNole/conv-finre-plus-single-agent
bash scripts/run_eval.sh gpt-4o --local --condition hist-full__src-human__arch-multi_agent
```

`--local` reads the built directories under `dataset_root` instead. The local
file names spell out all eight axes, so a `--condition` for a local run has to
include `arch-multi_agent`: `hist-full` alone would also match the single-agent
arm in the other built directories, and those share file names.

Private repositories need `HF_TOKEN` in `.env`, the same token used for
publishing.

## How the conversation reaches the model

The datasets carry each decision point twice: as chat turns, and as one
flattened string with every speaker named in the text. The flattened form is
what is sent.

```yaml
prompt_form: prompt      # the default: one user turn, identical for every vendor
prompt_form: messages    # chat turns instead
```

The turns label the panel's speaker `advisor`, which is how the author's
original eval files read and how the transcript is meant to be understood --
but no provider accepts that role. OpenAI answers `400 Invalid value:
'advisor'`, and Anthropic takes only user and assistant. Under `messages` the
role is mapped to `assistant` before anything is sent, and an unrecognised
speaker raises rather than being guessed at.

`prompt` is the default for a reason beyond compatibility: it is byte-identical
whatever the vendor. Cross-provider scores are only comparable if the models
were asked the same thing, and each vendor has its own rules about which roles
may appear and in what order, so the chat form is not the same question twice.

## Token budgets are per model

`max_tokens` at the top of the config is the default; a model that needs more
says so beside itself:

```yaml
models:
  qwen3.8-27b:
    kind: sglang_served
    model: Qwen/Qwen3.8-27B
    max_tokens: 2048         # overrides the run's default, for this model only
    extra:                   # anything else the provider takes
      extra_body:
        chat_template_kwargs: {enable_thinking: false}
```

A reasoning model spends its budget on working before it answers, and the
answer itself is about sixty tokens. When the budget runs out first the
response is a truncated sentence, which scores as a failure rather than as an
error -- the run completes, the file is full, and half of it is unusable. That
is what a low `可解析排名 / parseable` figure means: not a model that ranks
badly, a model that never got to the ranking.

Two ways out, and the second is usually better. Raising `max_tokens` pays for
reasoning nobody reads; the task asks for a ranking, not a derivation. Turning
the thinking off through `extra` costs nothing and shortens the run several
times over. `extra` goes to the provider verbatim, so it is also where a
model's own switches live -- SGLang and vLLM take Qwen's through
`chat_template_kwargs`.

`temperature`, `top_p` and `seed` can be overridden the same way.

## Which conditions to run

The default three answer the question the benchmark exists for:

| Condition | What it shows |
|---|---|
| `hist-full` | the score with the whole conversation |
| `hist-market_only` | the floor: market data, no conversation at all |
| `hist-wrong_user` | the same quantity of history, belonging to someone else |

A model that scores on `wrong_user` as well as on `full` was not reading the
history. `shuffled` and `contradictory` are the other two controls of that
kind; `recent_3` and `recent_5` measure how much history is enough.

Eight of the built conditions differ only in how the labels are computed --
the sign of the fitted risk aversion, the utility functional form, whether the
preference was estimated causally or with hindsight. Their prompts are
identical, so the framework runs them once and reuses the answers, which is
seven inferences saved per model.

## Adding a model

Edit `configs/eval/models.yaml`. Hosted:

```yaml
my-model:
  kind: openai_compatible      # or openai / anthropic
  model: provider/model-name
  base_url: https://api.provider.com/v1
  api_key_env: MY_PROVIDER_KEY # read from .env, never written in the config
  concurrency: 8
```

Local:

```yaml
my-local-model:
  kind: sglang_served
  model: org/Model-Name        # a HuggingFace id or a local path
  concurrency: 16
  serve: {tp: 2, context_length: 32768, mem_fraction: 0.85}
```

`tp` must match the GPUs the job gets; the script checks this and refuses
rather than letting the server fail half a minute in.

## First run on a new machine

The script works out the interpreter itself: it takes the first of
`$CFP_PYTHON`, the active conda or virtualenv, then `python3`, that can import
the framework's dependencies. Activating the right environment is usually all
that is needed.

Where that is not enough -- submitting to a scheduler whose jobs start from a
different environment than your shell, or a cluster that puts CUDA behind
modules -- copy the example and fill in what applies:

```bash
cp scripts/site.sh.example scripts/site.sh
```

```bash
CFP_PYTHON=/path/to/env/bin/python
CFP_MODULES="CUDA/12.8.0 GCC/13.3.0"
```

`scripts/site.sh` is gitignored, so each machine keeps its own and the scripts
stay portable.

The `#SBATCH` lines in `scripts/run_eval.sh` are defaults for one cluster.
Override them on the command line rather than editing the file:

```bash
sbatch --partition=gpu --account=myacct --time=16:00:00 \
       scripts/run_eval.sh qwen3-32b
```

## Things a cluster may need

SGLang JIT-compiles its kernels, so a local run needs both:

- `nvcc`, from `module load CUDA/12.8.0` -- the system ships the CUDA runtime
  but not the toolchain, and the pip `nvidia-cuda-nvcc` package contains only
  `ptxas`
- `ninja`, from the conda environment -- `module load` rewrites `PATH`, so the
  environment's `bin` has to be put back or the compile dies with an exit 127
  that names nothing

`scripts/run_eval.sh` loads whatever `CFP_MODULES` names, puts the
interpreter's own `bin` back on `PATH` afterwards, and checks both tools before
starting -- so a missing one is a message naming what to do, not a crash deep
inside model loading.

vLLM is not usable here. Version 0.11.2, which the environment has, needs
`transformers<5` against the installed 5.3.0; 0.26 and later need
`torch 2.13+cu130` against a driver reporting CUDA 12.8. The backend is kept
in the codebase for an environment where it works -- switching is one `kind`.

## Reasoning models

Qwen3, DeepSeek and Claude all write their working before the answer, and it is
billed against the same budget. At `max_tokens: 512` every Qwen3 response was
still inside `<think>` when it was cut off and none of the twenty parsed; the
answer itself is about 60 tokens. The default is 4096. Parsing strips the
reasoning block first, including any JSON the model wrote while thinking aloud.
