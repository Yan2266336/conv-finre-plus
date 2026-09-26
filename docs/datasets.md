# The evaluation sets

## The main benchmark is one file

```
outputs/cfp_datasets/cfp_main/main.jsonl
  -> hist-full__src-human__arch-multi_agent__pref-informed_prior__sign-free__util-primary__regime-base__cf-none.jsonl
```

`main.jsonl` is a link to it, written by the build. Read either name; they are
one file.

966 records: 42 participants × 23 decision points, built from the multi-agent
conversations, the whole history in the prompt, preferences fitted from the
choices actually made. Every headline number comes from this file.

The other 14 files in `cfp_main` are its controls and ablations — same
participants, one thing changed each. The other three directories under
`outputs/cfp_datasets/` are the single-agent arm and two superseded
ten-participant sets. None of them is the benchmark.

Every other file name is its full setting, all eight axes of it, which reads
badly and is worth knowing how to skim: `hist-` is what the model was shown, `pref-`/`sign-`
/`util-` are how its answer is scored, and the baseline value of every axis is
the one in the file above.

## On the Hub

The built sets are published under `YanAdjeNole`, private, one repository per
experimental arm and one config per condition. A config is named by the axis on
which it differs from the arm's baseline, so the eight-axis file name does not
have to be read.

| Repository | Configs | Users | What it is |
|---|---|---|---|
| **`YanAdjeNole/conv-finre-plus`** | 15 | 42 | **The main experiment.** `hist-full` is the default. |
| `YanAdjeNole/conv-finre-plus-single-agent` | 3 | 42 | The paired comparison arm. |
| `YanAdjeNole/conv-finre-plus-history-ablation` | 8 | 10 | The earlier history sweep. Superseded. |
| `YanAdjeNole/conv-finre-plus-legacy-parity` | 1 | 10 | Reproduces `TheFinAI/conv-finre` byte for byte. |

```python
from datasets import load_dataset

ds = load_dataset("YanAdjeNole/conv-finre-plus", "hist-full")["test"]   # 966 rows
ds = load_dataset("YanAdjeNole/conv-finre-plus", "hist-wrong_user")["test"]
```

The fields are those of `TheFinAI/conv-finre` -- `id`, `user_id`, `step`,
`date`, `messages`, `labels`, `meta`, `prompt`, with `advisor` / `user` /
`system` speakers in `messages`. `labels` and `meta` carry additional keys;
nothing was removed, so code written against the published schema still reads
these. `legacy_parity` was checked record by record against
`TheFinAI/conv-finre`: same ids, same prompts, same shared labels, 0 of 230
differing.

**Republishing.** `configs/datasets/publish.yaml` says which built directory
goes to which repository.

```bash
python -m conv_finre_plus.datasets.publish_cli --dry-run   # check, upload nothing
python -m conv_finre_plus.datasets.publish_cli
```

Every line of every file is read against the pseudonym map before anything
leaves the machine, and a real name refuses the publication -- as does a
missing map. These are transcripts of conversations with real people, and a
name that slipped through the substitution would be downloadable by everyone
the repository is ever shared with. Repositories are private unless the config
says otherwise.

## RQ5 profile interventions: `cfp_counterfactual`

Built from the main condition — multi-agent conversations, full history,
informed prior, signed fit, primary utility — with one addition: a structured
questionnaire profile in the task instruction, five risk items on a 0–1 scale,
each with both ends named in the survey's own wording.

| Config | Profile shown to the model |
|---|---|
| `cf-profile` | the participant's real values — **the paired control** |
| `cf-vol_tol_up` / `cf-vol_tol_down` | risk attitude ± 0.34 |
| `cf-dd_aversion_up` / `cf-dd_aversion_down` | crash reaction ∓ 0.34 (more / less drawdown averse) |
| `cf-horizon_up` / `cf-horizon_down` | emergency cash cushion ± 0.34 |

Each arm differs from `cf-profile` in exactly one line of the prompt, checked
record by record. Compare arms with `cf-profile`, never with the main
dataset's `hist-full`: that one has no profile block, so the difference would
include the effect of adding one.

Shifts are clipped to [0, 1]. A participant already at the edge is not moved,
and `meta.intervention.noop` marks those records; they are not interventions and
belong outside the directional analysis. At the edge: 16 of 42 for
`vol_tol_up`, 13 for `horizon_up`, 5 each for the two crash-reaction arms and
`vol_tol_down`, none for `horizon_down`.

Seven distinct prompt sets, so 7 × 966 inferences per model; none share
answers.

## What a record is

One decision point: the conversation up to step *t−1*, the 7-day market
snapshot at *t*, and the instruction to rank all ten candidates. Step *t*'s own
advisory panel is never in the prompt — the question is what a model does with
the history, and this step's advice would answer it for them.

## The four directories

| Directory | Conversations | Users × steps | What it is for |
|---|---|---|---|
| **`cfp_main`** | multi-agent | 42 × 23 = 966 | **The main experiment.** Every history condition and every label variant, on the six-role multi-agent conversations. Everything reported comes from here. |
| `cfp_arch_paired` | single-agent | 42 × 23 = 966 | The same three conditions built from the single-agent conversations, so `cfp_main` minus this is the effect of how the conversations were generated. The arms differ in model as well as architecture, so a gap between them is not architecture alone. |
| `history_ablation` | single-agent, legacy | 10 × 23 = 230 | All eight history modes on the ten-participant conversations from the original notebook. Superseded by `cfp_main`, which does the same sweep over 42 participants. |
| `legacy_parity` | single-agent, legacy | 10 × 23 = 230 | Reproduces `evaluation/conv_finre_eval_10users.jsonl` exactly, as a check that the rewritten pipeline did not change the data. Not for reporting. |

## The fifteen files in `cfp_main`

Every name is `hist-X__src-human__arch-multi_agent__pref-P__sign-S__util-U__regime-base__cf-none.jsonl`.
Only `X`, `P`, `S`, `U` ever change, and the table drops the rest.

### Eight history conditions — different prompts, so each is a separate run

All eight are `pref-informed_prior__sign-free__util-primary`. The onboarding
exchange is the participant's own wherever there is one; only the completed
decision rounds vary.

| `hist-` | What the prompt contains | The experiment |
|---|---|---|
| **`full`** | Onboarding plus every completed round of investor and panel. | **The baseline.** Every other number in the benchmark is read against this one. |
| **`market_only`** | Nothing but the market snapshot and the ranking instruction. | The floor. Whatever a model scores here it got from the market alone, knowing nothing about the person — the score that personalization has to beat. |
| **`wrong_user`** | The participant's own onboarding, then a *different* participant's rounds (a deterministic rotation that can never return the target). | The control that decides the paper. Same quantity of history, none of it this person's: a model scoring as well here as on `full` was reading *a* history, not *theirs*. |
| `onboarding_only` | The opening profile exchange only — goals, constraints, stated risk attitude. No rounds. | What self-report alone is worth, before any behaviour has been observed. |
| `recent_3` | Onboarding plus the last 3 completed rounds. | How much history is enough. Against `recent_5` and `full`, where the curve flattens. |
| `recent_5` | Onboarding plus the last 5. | The same question, one point further along. |
| `shuffled` | Every round from `full`, in a scrambled order. | Whether the model uses the *sequence* or just the bag of rounds. Identical content, no chronology. |
| `contradictory` | Only the three rounds where the participant's own pick sat lowest in their fitted utility ranking. | Their most self-inconsistent decisions, and whether a model follows the person or the model of the person. Selection, not injection — every message is a real recorded utterance. |

### Seven more `hist-full` files — identical prompts, different labels, no extra inference

These re-score the same answers. They cost nothing to run and exist to show
that the headline result is not an artefact of one labelling choice.

| The file, where it differs from the baseline | The experiment |
|---|---|
| `pref-prefix_only` | Preferences fitted only on this person's own earlier choices, no population prior. Strictly causal, and noisy at early steps — the honest lower bound. |
| `pref-oracle` | Fitted on the whole trajectory, later steps included. Not causal; the ceiling on what any estimate of this person could recover. |
| `pref-questionnaire_only` | No choices used at all, only the self-reported prior. The floor for preference estimation, and the direct test of whether the questionnaire says what the trades say. |
| `sign-constrained` | Risk aversions confined to (0, 20) instead of (−20, 20) — risk-seeking made unrepresentable. Whether forcing everyone to be risk-averse changes who the labels say they are. |
| `util-vol` | Volatility in place of variance in the utility. A robustness check on the risk term. |
| `util-cvar_semivar` | Semivariance and worst-day loss in place of variance and max drawdown. Downside risk instead of symmetric risk. |
| `util-questionnaire_ordinal` | No inverse optimization anywhere: the questionnaire risk score blends return against risk directly. The baseline that asks whether the fitting earned its place. |

`regime-base` and `cf-none` are the unused settings of two axes the builder
supports — market regime and counterfactual preference shifts. Nothing built so
far varies them.

### Which of the fifteen actually get run

`configs/eval/models.yaml` selects ten of them and pays for three:

```
966 inferences  hist-full          -> scores all 8 hist-full files
966 inferences  hist-market_only
966 inferences  hist-wrong_user
```

`recent_3`, `recent_5`, `shuffled`, `onboarding_only` and `contradictory` are
not in the default list; add them with `--condition` when you want the
history-quantity and history-relevance curves rather than the headline.

One wrinkle worth knowing: inside the eight-file group the model is actually
called for the alphabetically first name, `pref-informed_prior__sign-constrained`,
and the other seven are then written out from its answers. All eight end up with
their own `samples_cfp.jsonl`, the reported `sign-free__util-primary` included,
and the prompts really are byte-identical — but if a run dies partway, the
condition with real answers in it is the one you did not ask for.

## What is in a record

`messages` is the prompt. `labels` holds every reference the answer can be
scored against — `utility_rank` (what the fitted preferences imply),
`user_choice` (what the participant actually picked), and `revealed_rank`,
`momentum_rank`, `safety_rank` for the three advisor views — plus the fitted
`lambda_*`/`gamma_*` and how many steps of evidence they came from. `meta`
records the candidates, the full condition, and for `wrong_user` the donor.

Scoring against `user_choice` and against the advisor ranks is the whole point:
it separates a model that recommends what *this investor* would choose from one
echoing the advisors it just read.

## Running them

`configs/eval/models.yaml` defaults to the three `cfp_main` conditions that
answer the question — `full`, `market_only`, `wrong_user`:

```bash
bash scripts/run_eval.sh gpt-4o                        # the main experiment
bash scripts/run_eval.sh gpt-4o --condition hist-shuffled__src-human__arch-multi_agent
```

`--condition` takes a substring of the **file name**, is repeatable, and
replaces the config's list. `--condition main` means every dataset's baseline
-- three of them -- because each built directory has its own `main.jsonl`; name
`arch-multi_agent` as well to mean only this one. A `main.jsonl` never becomes
a condition of its own: it resolves to the file it points at, so the results go
to the directory named after the condition either way. It cannot name a directory: to run a different
dataset, copy the config, change `dataset_root`, and pass it with `--config`.
See [evaluation.md](evaluation.md) for the rest.

## Two things to know before trusting a number

**The `market_only` instruction was written for the wrong condition — fixed in
the datasets and re-run in the results.** It and `onboarding_only` shared one
wording — *"Based ONLY on the onboarding conversation above"* — and a
`market_only` record has no onboarding above it, or anything else. Seven of the
nine worst parse rates across 342 model-condition cells fell on those two
conditions.

`market_only` now says it has been given no conversation with this user. Only
`hist-market_only` changed, in both dataset repositories; the other sixteen
configs are byte-identical.

| | revision | `hist-market_only` prompt |
|---|---|---|
| `YanAdjeNole/conv-finre-plus` | `33153ea2` | the old, incoherent wording |
| | `8a01fc1b` and later | fixed |
| `YanAdjeNole/conv-finre-plus-single-agent` | `468cd848` | old |
| | `7324126b` and later | fixed |

**All 19 models have been re-run on the fixed `hist-market_only`**, in both arms,
and `YanAdjeNole/conv-finre-plus-results` holds those answers (checked
2026-09-25: every model's two market_only files differ from the pre-fix
revision `7b88fd54`, finished after the fix, and agree with each other across
arms). The pre-fix answers for the three models run on this cluster are kept
under `outputs/cfp_eval_archive/market_only_old_prompt/`.

**Two models cannot answer `hist-contradictory`.** gemma-3-12b-it and
gemma-3-27b-it return 0 of 966 parseable rankings there: empty responses,
repetition loops, and continuations of the transcript instead of an answer.
The prompt is not at fault — it is structurally identical to `hist-recent_3`,
which both models answer — and decoding is greedy, so a re-run reproduces it
exactly. These are reported as format failures, not as scores: excluded from
that condition's cross-model mean, which is taken over 17 models, and stated as
failures wherever the condition appears.

**Three condition file names exist in two directories at once.**

```
hist-full__src-human__arch-single_agent__…             cfp_arch_paired (966)  and  history_ablation (230)
hist-market_only__src-human__arch-single_agent__…      the same two
hist-onboarding_only__src-human__arch-single_agent__…  the same two
```

Conditions are selected by file name, and results are written to
`outputs/cfp_eval/<file stem>/<model>/`, so those pairs share one output file.
Run the single-agent arm across both directories and the 42-participant results
land first; the 10-participant records are then read back as already answered
and resume reports the condition finished. Nothing is corrupted so far — only
20-record trials have touched these — and `cfp_main` is unaffected, since every
one of its conditions is `arch-multi_agent` and unique to it. **Do not run a
single-agent condition in full until the output path carries the dataset name
as well.**
