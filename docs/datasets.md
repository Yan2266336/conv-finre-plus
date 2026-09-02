# The evaluation sets

Everything under `outputs/cfp_datasets/`. One record is one decision point: the
conversation up to step *t−1*, the 7-day market snapshot at *t*, and the
instruction to rank all ten candidates. Step *t*'s own advisory panel is never
in the prompt — the question is what a model does with the history, and this
step's advice would answer it for them.

**The main experiment is `cfp_main`.** The other three directories are
supporting or superseded; if you are running one model on one thing, run that.

| Directory | Conversations | Users × steps | What it is for |
|---|---|---|---|
| **`cfp_main`** | multi-agent | 42 × 23 = 966 | **The main experiment.** Every history condition and every label variant, on the six-role multi-agent conversations. Everything reported comes from here. |
| `cfp_arch_paired` | single-agent | 42 × 23 = 966 | The same three conditions built from the single-agent conversations, so `cfp_main` minus this is the effect of how the conversations were generated. The arms differ in model as well as architecture, so a gap between them is not architecture alone. |
| `history_ablation` | single-agent, legacy | 10 × 23 = 230 | All eight history modes on the ten-participant conversations from the original notebook. Superseded by `cfp_main`, which does the same sweep over 42 participants. |
| `legacy_parity` | single-agent, legacy | 10 × 23 = 230 | Reproduces `evaluation/conv_finre_eval_10users.jsonl` exactly, as a check that the rewritten pipeline did not change the data. Not for reporting. |

## The conditions inside `cfp_main`

A condition's file name is its full setting, e.g.
`hist-full__src-human__arch-multi_agent__pref-informed_prior__sign-free__util-primary__regime-base__cf-none.jsonl`.
Two axes matter, and they cost very differently.

### History — what the model is shown. Different prompts, so each is a real run.

The onboarding exchange is the participant's own in every mode that has one;
only the decision rounds vary.

| `hist-` | One line | Reads as |
|---|---|---|
| **`full`** | The whole conversation: onboarding plus every completed round of investor and panel. | The baseline every other condition is compared against. |
| **`market_only`** | No conversation at all — the market snapshot and the instruction, nothing else. | The floor. Whatever a model scores here it gets from the market alone, knowing nothing about the person. |
| **`wrong_user`** | The participant's own onboarding, then another participant's decision rounds (a deterministic rotation that can never return the target). | The control that matters. A model scoring as well here as on `full` was not reading the history — it was reading *a* history. |
| `onboarding_only` | Only the opening profile exchange: goals, constraints, stated risk attitude. No decision rounds. | What self-report alone is worth, before any behaviour is observed. |
| `recent_3`, `recent_5` | Onboarding plus the last 3 or 5 completed rounds. | How much history is actually enough — where the curve to `full` flattens. |
| `shuffled` | Every round from `full`, in a scrambled order. | Whether the model uses the *sequence* or just the bag of rounds. Same content, no chronology. |
| `contradictory` | Only the three rounds where the participant's own choice sat lowest in their fitted utility ranking — their most self-inconsistent decisions. | Behaviour against the model's own account of the person. Selection, not injection: every message is a real recorded utterance. |

### Labels — how the answer is scored. Prompts are byte-identical, so these are free.

Eight `hist-full` files differ only here, share one set of prompts, and are
scored from a single run. Running the three history conditions above therefore
costs 3 × 966 inferences, not 10 × 966.

| Axis | Values | One line |
|---|---|---|
| `pref-` | `informed_prior` | Fitted from the choices made before this step, shrunk toward a prior taken from the *other* participants' fitted behaviour. The default, and the only causal one with a usable early-step estimate. |
| | `prefix_only` | The same fit with no prior at all — strictly what this person's own past choices support. |
| | `oracle` | Fitted on the whole trajectory, including steps after this one. Not causal; an upper bound on what any estimate could recover. |
| | `questionnaire_only` | No choices at all, only the self-reported prior. The floor for preference estimation. |
| `sign-` | `free`, `constrained` | Whether the fitted risk aversions may go negative. `constrained` (0, 20) forces risk-averse; `free` (−20, 20) lets the data say otherwise. |
| `util-` | `primary` | Utility is `gain − λ·variance − γ·max-drawdown`, on cross-sectionally z-scored features. |
| | `vol`, `cvar_semivar` | The same shape with volatility, or with semivariance and worst-day loss, standing in for the risk terms — a robustness check on the functional form. |
| | `questionnaire_ordinal` | No inverse optimization anywhere: the questionnaire risk score blends return against risk directly. The baseline that asks whether fitting was worth it. |

`regime-base` and `cf-none` are the unused settings of two axes the builder
supports (market regime, counterfactual preference shifts). Nothing built so
far varies them.

## What a record carries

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
replaces the config's list. It cannot name a directory: to run a different
dataset, copy the config, change `dataset_root`, and pass it with `--config`.
See [evaluation.md](evaluation.md) for the rest.

## Two things to know before trusting a number

**The `market_only` instruction is written for the wrong condition.** It and
`onboarding_only` share one wording — *"Based ONLY on the onboarding
conversation above"* — and in `market_only` there is no onboarding above: the
record is the instruction and nothing else, so the prompt asks for something it
does not supply. The condition is still a floor and every model has met the
same prompt, so the comparisons hold; but the score is a score on a slightly
incoherent prompt. Changing the wording now would break comparability with the
runs already made, so it is left alone and recorded here.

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
