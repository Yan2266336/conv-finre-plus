# Running an evaluation

Everything one model needs, start to finish: where the data comes from, how to
score a model on it, and how the results get published. One script does all of
it.

```bash
bash scripts/run_eval.sh --list                # what can be run
bash scripts/run_eval.sh gpt-4o --limit 20     # a 20-record trial
bash scripts/run_eval.sh gpt-4o                # the default conditions, in full
sbatch --gres=gpu:h100:2 scripts/run_eval.sh qwen3.8-27b   # a local model
```

Hosted models run anywhere, the login node included. Local models need GPUs, so
they go through `sbatch` — **and you have to ask for the GPUs yourself**, because
how many depends on the model. The number is the model's `tp` in
`configs/eval/models.yaml`; the script checks what the job was actually given
and refuses up front rather than letting the server fail half a minute in.

---

## 1. Where the data comes from

### From the Hub (the default)

`configs/eval/models.yaml` names the repositories:

```yaml
hub_datasets:
  - YanAdjeNole/conv-finre-plus
hub_cache: .cache/cfp_datasets
```

Each config is downloaded once, written into `hub_cache` as the same jsonl a
local build produces, and read from there afterwards. Below that point there is
one code path: grouping, resume, output directories and the analysis stage
cannot tell where the data came from, and a rerun costs no download.

Override per run, without touching the config:

```bash
bash scripts/run_eval.sh gpt-4o --hub-dataset YanAdjeNole/conv-finre-plus-single-agent
bash scripts/run_eval.sh gpt-4o \
  --hub-dataset YanAdjeNole/conv-finre-plus \
  --hub-dataset YanAdjeNole/conv-finre-plus-single-agent \
  --condition conv-finre-plus        # matches both, being a prefix of both
```

The repositories are private, so `HF_TOKEN` must be in `.env` — the same token
used for publishing. See §5.

| Repository | Configs | Users | |
|---|---|---|---|
| `YanAdjeNole/conv-finre-plus` | 15 | 42 | **the main experiment** |
| `YanAdjeNole/conv-finre-plus-single-agent` | 3 | 42 | the paired comparison arm |
| `YanAdjeNole/conv-finre-plus-history-ablation` | 8 | 10 | superseded |
| `YanAdjeNole/conv-finre-plus-legacy-parity` | 1 | 10 | a parity check, not for reporting |

### From a local build

```bash
bash scripts/run_eval.sh gpt-4o --local \
  --condition hist-full__src-human__arch-multi_agent
```

`--local` reads the built directories under `dataset_root`
(`outputs/cfp_datasets`). Local file names spell out all eight axes, so a
`--condition` for a local run **must include `arch-multi_agent`**: `hist-full`
alone would also match the single-agent arm, and the built directories share
three file names between them.

To build the sets locally in the first place:

```bash
python -m conv_finre_plus.datasets.cli --config configs/datasets/cfp_main.yaml
```

### Naming, and why it differs

| Source | Condition name | Results land in |
|---|---|---|
| Hub | `conv-finre-plus__hist-full` | `outputs/cfp_eval/conv-finre-plus__hist-full/<model>/` |
| local | `hist-full__src-human__arch-multi_agent__pref-…` | the same, under that name |

A Hub condition carries its repository because both 42-participant arms have a
`hist-full`, and one output directory for the two would merge the comparison
they exist to make.

---

## 2. Choosing what to score

`--condition` takes a substring of the condition name, is repeatable, and
replaces the config's list.

```bash
# the three that answer the question the benchmark exists for
bash scripts/run_eval.sh gpt-4o          # this is the default

# everything in the main repository (15 configs, 8 inferences' worth)
bash scripts/run_eval.sh gpt-4o --condition conv-finre-plus__

# one control
bash scripts/run_eval.sh gpt-4o --condition hist-shuffled
```

**Conditions that share prompts are run once.** Eight of the fifteen configs in
`conv-finre-plus` differ only in how the answer is scored — the preference
protocol, the sign constraint, the utility form — and their prompts are
byte-identical. The model is called for one of them and the other seven are
written out from those answers. Running all fifteen costs eight inferences'
worth, and the log says so:

```
15 个条件 -> 8 组提示，省下 7 次重复推理
```

---

## 3. Running a model

### Hosted

```bash
bash scripts/run_eval.sh gpt-4o
bash scripts/run_eval.sh claude-sonnet-5
bash scripts/run_eval.sh deepseek-v4-flash
```

Keys come from `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`).

### Hosted on Azure AI Foundry

```bash
bash scripts/run_eval.sh claude-sonnet-4-5-foundry
```

Foundry uses two env vars shared across every deployment on the resource:
`ANTHROPIC_FOUNDRY_API_KEY` and `ANTHROPIC_FOUNDRY_RESOURCE` (the resource
name — the URL `https://<resource>.services.ai.azure.com/anthropic` is built
from it). A model registered with `kind: azure_foundry_anthropic` in
`configs/eval/models.yaml` uses these by default; a per-model override
(`api_key_env`, `resource_env`, `base_url`, `api_version`) is there for
shared resources or a proxy in front.

### Local

```bash
sbatch --gres=gpu:a40:2  --time=12:00:00 scripts/run_eval.sh qwen3.8-27b
sbatch --gres=gpu:h100:4 --time=16:00:00 scripts/run_eval.sh llama-3.3-70b-instruct
```

The script starts an SGLang server, waits for it, runs the evaluation against
it, and tears the server down however the job ends — finished, failed or
scancelled. A server left running holds its GPUs until the job's time limit.

The first run of a model downloads its weights, which for a 27B is tens of
minutes of a GPU sitting idle. Fetch them first instead:

```bash
python -c "from huggingface_hub import snapshot_download; \
           snapshot_download('Qwen/Qwen3.8-27B', max_workers=8)"
```

### Adding a model

Edit `configs/eval/models.yaml`. Hosted:

```yaml
my-model:
  kind: openai_compatible          # or openai / anthropic
  model: provider/model-name
  base_url: https://api.provider.com/v1
  api_key_env: MY_PROVIDER_KEY     # the variable's name; the value lives in .env
  concurrency: 8
```

Claude on Azure AI Foundry:

```yaml
my-foundry-claude:
  kind: azure_foundry_anthropic
  model: claude-sonnet-4-5         # the deployment name in the Foundry resource
  concurrency: 4
  # api_key_env / resource_env / base_url / api_version are all optional
  # overrides; the defaults read ANTHROPIC_FOUNDRY_API_KEY and
  # ANTHROPIC_FOUNDRY_RESOURCE from .env and build the URL from the resource.
```

Local:

```yaml
my-local-model:
  kind: sglang_served
  model: org/Model-Name            # a HuggingFace id or a local path
  concurrency: 16
  serve: {tp: 2, context_length: 65536, mem_fraction: 0.85}
```

**A reasoning model needs one more line.** Its budget goes on working before it
answers, and if the budget runs out first the response is a truncated sentence
— which scores as a failure rather than as an error, so the run completes, the
file is full, and half of it is unusable. Either turn the thinking off:

```yaml
  max_tokens: 2048
  extra:
    extra_body:
      chat_template_kwargs: {enable_thinking: false}
```

or pay for it with `max_tokens: 16384`. Turning it off is usually right: the
task asks for a ranking, not a derivation, and it cut this benchmark's runtime
from 3h15 to 1h04 while taking the parseable share from 45% to 92%.

`max_tokens`, `temperature`, `top_p`, `seed` and `extra` sit beside a model and
override the run's defaults. `extra` reaches the provider verbatim.

---

## 4. What a run writes

```
outputs/cfp_eval/<condition>/<model>/samples_cfp.jsonl   the answers
outputs/cfp_eval/<condition>/<model>/run_meta.json       what the run was
```

`run_meta.json` says what the experiment was, in English and in its axes, so a
result explains itself months later without the condition matrix to hand:

```json
{
  "model": "qwen3.8-27b",
  "condition": "conv-finre-plus__hist-wrong_user",
  "experiment": {
    "summary": "Prompt: the participant's own onboarding, then another
      participant's decision rounds. The same quantity of history, none of it
      theirs: a model scoring as well here as on `full` was reading a history,
      not this one. Labels: preferences fitted from the choices made before this
      step…",
    "prompt_contains": "…", "preferences": "…", "sign": "…",
    "utility": "…", "conversations": "multi-agent conversations…"
  },
  "condition_axes": {"history": "wrong_user", "gen_arch": "multi_agent", …},
  "dataset": {"kind": "hub", "repo_id": "YanAdjeNole/conv-finre-plus",
              "config": "hist-wrong_user", "tape_id": "sha256:…",
              "n_users": 42, "records": 966},
  "prompt_form": "prompt",
  "records": 966, "json_valid": 921, "perm_valid": 889,
  "params": {"temperature": 0.0, "max_tokens": 2048, "extra": {…}}
}
```

A condition whose answers were reused says so (`answers_reused_from`) and still
describes itself: the answers came from elsewhere, what it measures is its own.

**Reading the parseable share.** `perm_valid` is answers that were a valid
permutation of the ten candidates. A low share is usually not a model that
ranks badly — it is a model that never reached the ranking, because its budget
ran out. Check a response before concluding anything about the score.

**Runs resume by default.** After a job hits its time limit or a key runs out
of credit, running the same command again asks only for what is missing.
`--no-resume` starts over.

> Resume matches on record id. If you change what is *sent* — the token budget,
> the prompt form, a thinking switch — earlier answers are still accepted as
> done and the change has no effect. Move the old results aside first.

---

## 5. Publishing the results

```bash
bash scripts/run_eval.sh qwen3.8-27b --upload --hub-repo YanAdjeNole/cfp-results
bash scripts/run_eval.sh qwen3.8-27b --upload --hub-repo … --public
bash scripts/run_eval.sh qwen3.8-27b --dry-run-upload --hub-repo …   # check only
```

**When the run finished but the upload did not.** An exhausted API balance and
a publication check that was wrong have both cost a completed evaluation its
upload. Re-running the model to get another chance at sending costs hours and
answers nothing, so publishing on its own is its own command:

```bash
bash scripts/run_eval.sh --upload-only --hub-repo OWNER/NAME
bash scripts/run_eval.sh --upload-only --dry-run-upload --hub-repo OWNER/NAME
```

It reads no dataset, loads no model and needs no GPU -- it names no model at
all -- so it runs on the login node however the results were produced. The
publication checks are the same ones.

Or set it once in the config:

```yaml
hub:
  repo_id: YanAdjeNole/conv-finre-plus-results
  private: true
  repo_type: dataset
```

Local files are written and kept either way; the upload is a copy, so a refused
or failed publish costs nothing. It happens only when asked for, because it
cannot be undone — a repository can be deleted, but not un-downloaded.
Repositories are private unless both the config and the command line say
otherwise, and the report says which before the files go.

Only `samples_cfp.jsonl` and `run_meta.json` are sent. Everything is checked
against `data/questionnaires/pseudonym_map.json` first, and a real name
anywhere in it refuses the upload — as does a missing map, because unchecked is
not the same as clean.

**The token.** `HF_TOKEN` in `.env` at the project root, with **write** access
(huggingface.co/settings/tokens → New token → Write):

```
HF_TOKEN=hf_xxxxxxxxxxxxxxxx
```

`.env` is gitignored and is found by searching upwards from wherever the run
started, so a shell at the root, a shell three directories down and an `sbatch`
job that lands elsewhere all read the same file. A token cached by
`huggingface-cli login` is deliberately not accepted: a scheduled job does not
run as the person who logged in.

### Publishing datasets, not results

A different command, for when the built sets themselves change:

```bash
python -m conv_finre_plus.datasets.publish_cli --dry-run
python -m conv_finre_plus.datasets.publish_cli
```

`configs/datasets/publish.yaml` says which built directory goes to which
repository. Every line of every file is read against the pseudonym map first —
these are transcripts of conversations with real people.

---

## 6. Options

| | |
|---|---|
| `--list` | the models the config knows |
| `--limit N` | only the first N records of each condition |
| `--condition SUB` | conditions whose name contains this (repeatable) |
| `--hub-dataset OWNER/NAME` | read from this Hub dataset (repeatable) |
| `--local` | read the local build under `dataset_root` |
| `--no-resume` | start over instead of continuing |
| `--upload` | publish the results afterwards |
| `--upload-only` | publish what is already there; evaluate nothing |
| `--dry-run-upload` | run the publication checks, send nothing |
| `--hub-repo OWNER/NAME` | where to publish |
| `--public` / `--private` | visibility (private by default) |
| `--config PATH` | a different registry |
| `--output PATH` | a different output root |

Environment:

| | |
|---|---|
| `CFP_PYTHON` | interpreter; otherwise the first one that can import the framework |
| `CFP_MODULES` | modules to load before serving (`CUDA/12.8.0 GCC/13.3.0` here) |
| `CFP_GPUS` | GPUs to ask for; defaults to the model's `tp` |
| `CFP_READY_MINUTES` | how long to wait for a server (90) |
| `CFP_PORT` | server port; otherwise random |

Machine-specific values go in `scripts/site.sh` (gitignored; copy
`scripts/site.sh.example`). Anything already set in the environment wins over
it.

---

## 7. A worked example

Score Qwen3.8-27B on both 42-participant arms and publish the results:

```bash
# once: fetch the weights so the GPU is not idle while they download
python -c "from huggingface_hub import snapshot_download; \
           snapshot_download('Qwen/Qwen3.8-27B', max_workers=8)"

sbatch --gres=gpu:a40:2 --time=12:00:00 scripts/run_eval.sh qwen3.8-27b \
  --hub-dataset YanAdjeNole/conv-finre-plus \
  --hub-dataset YanAdjeNole/conv-finre-plus-single-agent \
  --condition conv-finre-plus \
  --upload --hub-repo YanAdjeNole/conv-finre-plus-results --private
```

Watch it:

```bash
squeue -u $USER
tail -f logs/cfp-eval-<jobid>.out              # per-condition progress
tail -f logs/sglang-qwen3.8-27b-<jobid>.log    # the server starting up
```

The first progress line arrives a few minutes in and carries `perm_valid`. If
that number is far below the record count, stop the job rather than let it run
for hours: the budget is wrong, not the model.

---

See also [datasets.md](datasets.md) for what each condition measures and
[evaluation.md](evaluation.md) for the framework's internals.
