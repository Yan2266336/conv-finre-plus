# Running this on a different cluster

Nothing in the code knows where it is. Everything a machine differs by —
interpreter, modules, partitions, GPUs, scratch — is either detected or read
from the environment. This is the list of what to actually do.

The evaluation reads its datasets from the Hugging Face Hub, so **you do not
need to bring the raw participant data to evaluate models.** You need the repo,
a token, and GPUs.

---

## 1. What to bring

| | |
|---|---|
| the repository | `git clone git@github.com:Yan2266336/conv-finre-plus.git` |
| `.env` | copy from `.env.example` and fill in; **never committed** |
| `data/questionnaires/pseudonym_map.json` | only if you will upload results — see §6 |

That is all. The evaluation sets come from the Hub; the model weights come from
the Hub; nothing else is machine-state.

**Do not copy `scripts/site.sh`.** It describes the old machine. Write a new one
(§3).

---

## 2. The environment

```bash
python -m venv .venv && . .venv/bin/activate     # or conda, or an existing env
pip install -r requirements.txt
```

For local (open-weights) models you also need SGLang and a matching torch:

```bash
pip install "sglang[all]"
```

Check it can see what it needs — this is the same check the launcher runs:

```bash
PYTHONPATH=./src python -c "import yaml, pydantic, cfp_eval; print('ok')"
```

Hosted models (`gpt-4o`, `claude-sonnet-5`, `deepseek-v4-flash`) need none of
the GPU stack.

---

## 3. `scripts/site.sh` — the only file that describes the machine

```bash
cp scripts/site.sh.example scripts/site.sh
```

Everything in it has a default the script works out on its own, so set only
what it cannot:

```bash
# The interpreter with the dependencies. Needed when the scheduler starts a job
# from a different environment than your shell -- which is usual.
CFP_PYTHON=/path/to/env/bin/python

# Modules to load before serving a local model. SGLang compiles kernels at
# start-up and needs a real nvcc; on most clusters that is a module. Run
# `module avail cuda` and use what is there -- the names below are an example,
# not a requirement.
CFP_MODULES="CUDA/12.8.0 GCC/13.3.0"

# How long to wait for a server to come up. The first run of a model downloads
# its weights inside that window.
# CFP_READY_MINUTES=90
```

`scripts/site.sh` is gitignored, so each machine keeps its own. Anything already
set in the environment wins over it, so `CFP_PYTHON=... sbatch ...` still works
for a one-off.

---

## 4. Where the weights and datasets land

Both follow `HF_HOME`. Point it at scratch, not at a home directory with a
quota:

```bash
export HF_HOME=/path/to/scratch/huggingface
```

Fetch a model's weights **before** submitting, so a GPU is not held idle for the
download:

```bash
python -c "from huggingface_hub import snapshot_download; \
           snapshot_download('Qwen/Qwen3.8-27B', max_workers=8)"
```

For `openai/gpt-oss-120b`, skip the duplicates — the repo ships the same model
three times and only the root copy is used:

```bash
python -c "from huggingface_hub import snapshot_download; \
           snapshot_download('openai/gpt-oss-120b', max_workers=8, \
                             ignore_patterns=['original/*','metal/*'])"
```

Evaluation sets are downloaded on first use into `.cache/cfp_datasets` (set by
`hub_cache` in `configs/eval/models.yaml`) and reused after.

---

## 5. Submitting

The job header in `scripts/run_eval.sh` requests no GPUs, because how many
depends on the model. **Ask for them at submission**, and override the
partition if yours is not called `gpu`:

```bash
# hosted model: no GPU, any CPU partition
sbatch --partition=<cpu-partition> --cpus-per-task=4 --mem=16G --time=12:00:00 \
  scripts/run_eval.sh deepseek-v4-flash --upload --hub-repo OWNER/NAME --private

# local model: GPUs equal to the model's `tp`
sbatch --partition=<gpu-partition> --gres=gpu:<type>:<tp> --time=12:00:00 \
  scripts/run_eval.sh qwen3.8-27b --upload --hub-repo OWNER/NAME --private
```

`--partition`, `--gres`, `--account`, `--qos` and `--constraint` are all
scheduler business and belong on the `sbatch` line, not in the repo. If your
site needs an account, add `--account=...`.

The script refuses up front if the job has fewer GPUs than the model's `tp`,
rather than letting the server fail half a minute in.

### How many GPUs each model wants

`tp` is in `configs/eval/models.yaml`; these are the weights it has to hold.

| Model | Weights | `tp` | Fits |
|---|---|---|---|
| `qwen3.8-27b` | 56 GB | 2 | 2 × 48 GB and up |
| `gemma-4-26b-a4b-it` | 52 GB | 2 | 2 × 48 GB and up (see §8) |
| `gpt-oss-120b` | 65 GB (mxfp4) | 2 | 2 × 48 GB and up |
| `mistral-small-4-119b` | 242 GB (fp8) | 4 | 4 × 80 GB is tight; 4 × 141 GB comfortable |
| `qwen3.5-122b-a10b` | 250 GB | 4 | same |
| `nemotron-3-super-120b` | 247 GB | 4 | same |
| `step-3.5-flash` | 399 GB | 4 | **needs 4 × 141 GB**; will not fit 4 × 80 GB |

Weights plus the KV cache have to fit. On 4 × 80 GB a 250 GB model leaves 70 GB
of cache across four cards, which works but has no margin at long context; on
4 × 141 GB it leaves 314 GB.

If a model does not fit your cards, lower `serve.context_length` (65536 → 32768
roughly halves the cache) or raise `tp` — and remember `num_key_value_heads`
must divide, or be divisible by, `tp`.

---

## 6. Uploading results

```bash
... scripts/run_eval.sh <model> --upload --hub-repo OWNER/NAME --private
```

`HF_TOKEN` goes in `.env`, with **write** access. `.env` is found by searching
upwards from wherever the run started, so a shell at the root, a shell three
directories down, and an `sbatch` job that lands elsewhere all read the same
file. A token cached by `huggingface-cli login` is deliberately not accepted: a
scheduled job does not run as the person who logged in.

**Before anything is published it is checked against
`data/questionnaires/pseudonym_map.json` for participants' real names, and a
missing map refuses the upload** — unchecked is not the same as clean. So if you
intend to upload from the new cluster, bring that one file. If you do not, drop
`--upload` and copy the results back yourself.

An evaluation that finished but did not publish does not have to be re-run:

```bash
bash scripts/run_eval.sh --upload-only --hub-repo OWNER/NAME
```

That reads no dataset, loads no model and needs no GPU.

---

## 7. Check it works before spending GPU hours

In order, each step cheap:

```bash
# 1. the framework imports, and the registry is readable
PYTHONPATH=./src python -c "import cfp_eval; print('ok')"
bash scripts/run_eval.sh --list

# 2. the tests pass (about 20 minutes; some skip without the raw data)
PYTHONPATH=./src python -m pytest tests/ tests_eval/ -q

# 3. the Hub is reachable and the token works (downloads one condition)
bash scripts/run_eval.sh gpt-4o --limit 2 --condition conv-finre-plus__hist-full

# 4. the publication path works, sending nothing
bash scripts/run_eval.sh --upload-only --dry-run-upload --hub-repo OWNER/NAME

# 5. a local model actually serves — one short job before a long one
sbatch --partition=<gpu> --gres=gpu:<type>:2 --time=1:00:00 \
  scripts/run_eval.sh qwen3.8-27b --limit 20 \
  --condition conv-finre-plus__hist-full
```

Step 5 is the one worth not skipping. The first progress line carries
`perm_valid`; if that number is far below the record count, stop the job — the
token budget is wrong, not the model (§8).

---

## 8. Things that have actually gone wrong

**A reasoning model returns half a sentence.** Its budget goes on working before
it answers; when it runs out the response is truncated, which scores as a
failure rather than an error — the run completes, the file is full, and half of
it is unusable. Either turn the thinking off or pay for it, beside the model in
`configs/eval/models.yaml`:

```yaml
  max_tokens: 2048
  extra:
    extra_body:
      chat_template_kwargs: {enable_thinking: false}
```

Turning it off took one benchmark from 3h15 to 1h04 and its parseable share
from 45% to 92%.

**`ninja is not on PATH`.** SGLang compiles kernels at start-up. `module load`
rewrites PATH; the script puts the interpreter's own script directories back,
including the base environment's when the interpreter is a venv. If it still
fails, `module avail` and set `CFP_MODULES` to what your site actually provides.

**`No accelerator (CUDA …) is available`, while `nvidia-smi` lists the GPUs.**
A broken node, not a configuration problem. Resubmit with
`--exclude=<node>`; if a second node does the same, look at the driver.

**`gemma-4-26b-a4b-it` needs a newer transformers than SGLang pins.** SGLang has
no kernel for it and falls back to the transformers implementation, which has to
know `gemma4`. Rather than upgrade the environment everything else depends on,
give that model its own:

```bash
python -m venv --system-site-packages /path/to/cfp-gemma4
/path/to/cfp-gemma4/bin/pip install -U transformers
CFP_PYTHON=/path/to/cfp-gemma4/bin/python sbatch --export=ALL,CFP_PYTHON \
  --partition=<gpu> --gres=gpu:<type>:2 scripts/run_eval.sh gemma-4-26b-a4b-it
```

**An upload refused for a name that is not there.** Fixed, but the shape is
worth knowing: the check looks for participants' names, and a name part that is
also an ordinary English word used to match prose. It now requires a full name,
or a part that is distinctive.

**A run stopped part-way.** Re-running the same command resumes; only what is
missing is asked for. But resume matches on record id, so if you changed what is
*sent* — the token budget, a thinking switch, the prompt form — earlier answers
are still accepted as done and the change has no effect. Move the old results
aside first.

---

## 9. What is machine-specific, in one list

Nothing else in the repository is.

| | where |
|---|---|
| interpreter | `CFP_PYTHON` (env or `scripts/site.sh`) |
| CUDA / compiler modules | `CFP_MODULES` |
| partition, account, GPUs, time | the `sbatch` command line |
| HF cache location | `HF_HOME` |
| API keys and `HF_TOKEN` | `.env` |
| server readiness budget, port | `CFP_READY_MINUTES`, `CFP_PORT` |
| archived harness output, for the analysis stage only | `CFP_HARNESS_ROOT` |

`docs/superpowers/` holds the original planning documents. They record how the
project was built and contain paths from the machine it was built on; nothing
reads them.

---

See [running.md](running.md) for the full operating guide and
[datasets.md](datasets.md) for what each evaluation set measures.
