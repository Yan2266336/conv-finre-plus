# Conv-FinRe+ 阶段四：补齐 proposal 缺失的分析项

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 补齐阶段三漏掉的 10 项 proposal 分析要求，使分析层完整覆盖 §5.5–§5.10。

**Architecture:** 在既有 `conv_finre_plus/analysis/` 上新增 4 个模块并扩展 2 个：`recoverability.py`（§5.5）、`simulator_bias.py`（§5.6）、`dialogue_stats.py`（§5.7）、`counterfactual_analysis.py`（§5.9），并给 `figures.py` 加 difference-vs-mean 图、给 `metrics_sim.py` 加 diagnostic signature 对比（§5.10）。

**Tech Stack:** Python 3.12、numpy 2、scipy 1.16、pandas 3、scikit-learn 1.7（TF-IDF 做语义多样性代理，离线可用）、matplotlib 3.10、pytest 9

**Spec:** `docs/superpowers/specs/2026-08-18-conv-finre-plus-design.md`
**依赖:** 阶段一至三（分支 `feat/conv-finre-plus-phase1`）

## Global Constraints

- `export CFP_PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python`，`export PYTHONPATH=./src`
- 工作目录 `/gpfs/radev/project/lowe/yw937/StockRecommendation/multi_llm_agent_finre_project`
- 重抽样单位一律是 **user**；全部随机过程由显式 seed 决定
- **不得引入需要联网的模型**：语义相似度用 `sklearn` 的 TF-IDF + 余弦，作为离线代理并在 docstring 中说明其局限
- 需要 agentic 轨迹 / 人工标注 / 模型输出的分析，用合成输入做单元测试；能用现有 10 用户真实轨迹验证的（§5.5 全部）必须用真实数据验证
- 每个 Task 结束提交一次

## 本阶段补齐的 10 项

| # | proposal | 缺的项 | 落点 |
|---|---|---|---|
| 1 | §5.5 | 四种估计协议的对比入口 | `recoverability.py` |
| 2 | §5.5 | 行为估计偏好 vs 问卷风险类别的相关与校准 | `recoverability.py` |
| 3 | §5.5 | 稳定到容差所需步数 + induced ranking 稳定性 | `recoverability.py` |
| 4 | §5.6 | 误差按风险组/经验/regime/是否与效用最优一致分层 | `simulator_bias.py` |
| 5 | §5.6 | 系统性偏差检验（过度理性/风险厌恶/追涨/方差压缩） | `simulator_bias.py` |
| 6 | §5.6 | 语言合理性能否预测行为保真度 | `simulator_bias.py` |
| 7 | §5.7 | 信息密度、词汇/语义多样性、事实性审计 | `dialogue_stats.py` |
| 8 | §5.9 | 反事实方向一致性得分与 top-K 资产特征变化 | `counterfactual_analysis.py` |
| 9 | §5.10 | difference-vs-mean 图 | `figures.py` |
| 10 | §5.10 | diagnostic signature 对比 | `metrics_sim.py` |

---

### Task 1: §5.5 偏好可恢复性补全

**Files:**
- Create: `src/conv_finre_plus/analysis/recoverability.py`
- Create: `tests/test_recoverability.py`

**Interfaces:**
- Consumes: `common.preference.{ChoiceObservation, estimate_preference, fit_map, negative_log_likelihood, hit_rate}`、`common.references.build_reference_views`、`common.market.MarketTape`
- Produces:
  - `protocol_comparison(tape, trajectories, priors, signs=("constrained","free"), protocols=PROTOCOLS) -> pd.DataFrame`
    每行一个 (user, protocol, sign)，列含 `lambda`、`gamma`、`hit_rate`、`heldout_logprob`、`n_evidence_steps`
  - `protocol_label_agreement(tape, trajectories, priors, sign="free", reference_protocol="oracle") -> pd.DataFrame`
    每个协议与参考协议之间的 utility_rank 平均 Kendall τ 与 top-1 一致率
  - `questionnaire_calibration(risk_scores, fitted_params) -> dict[str, float]`
    `spearman_lambda`、`spearman_gamma`、`spearman_aversion`、`calibration_slope`、`calibration_intercept`、`r_squared`、`risk_group_agreement`、`n_users`
  - `questionnaire_calibration_bins(risk_scores, fitted_params, n_bins=4) -> pd.DataFrame`
  - `steps_to_stabilise(convergence, tol=0.05, consecutive=3) -> int | None`
  - `ranking_stability(tape, trajectory, sign="free", prior=(0.0,0.0), tau_threshold=0.9) -> pd.DataFrame`
    每步的 induced utility_rank 与**终局排序**的 Kendall τ，以及首个持续达标步
  - `cohort_stabilisation(tape, trajectories, priors, tol=0.05, tau_threshold=0.9) -> pd.DataFrame`

`aversion` 定义为 `lambda + gamma`（标量风险厌恶代理）。`calibration_slope` 由问卷分数对 `aversion` 的最小二乘回归给出：斜率 1、截距 0 表示完美校准。

- [ ] **Step 1: 写失败测试**

`tests/test_recoverability.py`:

```python
import json
import os

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.recoverability import (
    cohort_stabilisation,
    protocol_comparison,
    protocol_label_agreement,
    questionnaire_calibration,
    questionnaire_calibration_bins,
    ranking_stability,
    steps_to_stabilise,
)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory, fit_map
from conv_finre_plus.common.questionnaire import (
    RISK_ITEMS, encode_risk_features, load_questionnaire,
)

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"
XLSX = "data/questionnaires/IR Stock Questionaires (Responses).xlsx"


@pytest.fixture(scope="module")
def tape():
    return build_tape_from_raw_json(RAW)


@pytest.fixture(scope="module")
def trajectories(tape):
    out = {}
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if fn.startswith("run_summary_"):
            name = fn.rsplit(" - ", 1)[-1].removesuffix(".json")
            with open(os.path.join(TRAJ_DIR, fn), encoding="utf-8") as f:
                out[name] = build_trajectory(
                    tape, json.load(f)["selections"], tape.tickers)
    return out


@pytest.fixture(scope="module")
def priors(trajectories):
    return {u: (0.0, 0.0) for u in trajectories}


def test_protocol_comparison_covers_every_cell(tape, trajectories, priors):
    frame = protocol_comparison(tape, trajectories, priors)
    assert set(frame["protocol"]) == {
        "prefix_only", "questionnaire_only", "questionnaire_prior", "oracle"}
    assert set(frame["sign"]) == {"constrained", "free"}
    assert len(frame) == len(trajectories) * 4 * 2
    for column in ("lambda", "gamma", "hit_rate", "heldout_logprob",
                   "n_evidence_steps"):
        assert column in frame.columns


def test_oracle_uses_the_whole_trajectory(tape, trajectories, priors):
    frame = protocol_comparison(tape, trajectories, priors)
    oracle = frame[frame["protocol"] == "oracle"]
    assert (oracle["n_evidence_steps"] == 23).all()


def test_questionnaire_only_uses_no_behaviour(tape, trajectories, priors):
    frame = protocol_comparison(tape, trajectories, priors)
    assert (frame[frame["protocol"] == "questionnaire_only"]
            ["n_evidence_steps"] == 0).all()


def test_oracle_free_beats_oracle_constrained_on_likelihood(tape, trajectories, priors):
    """Releasing the sign constraint can only improve the fit (spec §2.3)."""
    frame = protocol_comparison(tape, trajectories, priors)
    oracle = frame[frame["protocol"] == "oracle"]
    pivot = oracle.pivot(index="user", columns="sign", values="heldout_logprob")
    assert (pivot["free"] >= pivot["constrained"] - 1e-6).all()


def test_protocol_label_agreement_is_one_against_itself(tape, trajectories, priors):
    frame = protocol_label_agreement(tape, trajectories, priors,
                                     reference_protocol="oracle")
    row = frame[frame["protocol"] == "oracle"].iloc[0]
    assert row["mean_kendall_tau"] == pytest.approx(1.0)
    assert row["top1_agreement"] == pytest.approx(1.0)


def test_protocol_label_agreement_covers_all_protocols(tape, trajectories, priors):
    frame = protocol_label_agreement(tape, trajectories, priors)
    assert len(frame) == 4
    assert frame["mean_kendall_tau"].between(-1, 1).all()


def test_questionnaire_calibration_of_a_perfect_mapping():
    risk = {f"u{i}": {item: i / 9 for item in RISK_ITEMS} for i in range(10)}
    params = {f"u{i}": (i / 9, 0.0) for i in range(10)}
    result = questionnaire_calibration(risk, params)
    assert result["spearman_aversion"] == pytest.approx(1.0)
    assert result["calibration_slope"] == pytest.approx(1.0, abs=1e-6)
    assert result["calibration_intercept"] == pytest.approx(0.0, abs=1e-6)
    assert result["r_squared"] == pytest.approx(1.0, abs=1e-6)


def test_questionnaire_calibration_of_an_inverted_mapping():
    risk = {f"u{i}": {item: i / 9 for item in RISK_ITEMS} for i in range(10)}
    params = {f"u{i}": ((9 - i) / 9, 0.0) for i in range(10)}
    result = questionnaire_calibration(risk, params)
    assert result["spearman_aversion"] == pytest.approx(-1.0)
    assert result["calibration_slope"] < 0


def test_questionnaire_calibration_needs_shared_users():
    with pytest.raises(ValueError, match="at least 3"):
        questionnaire_calibration({"u1": {i: 0.5 for i in RISK_ITEMS}},
                                  {"u1": (0.1, 0.1)})


def test_questionnaire_calibration_on_the_real_cohort(tape, trajectories):
    frame = load_questionnaire(XLSX)
    encoded = encode_risk_features(frame)
    users = sorted(trajectories)
    risk = {u: {k: float(v) for k, v in encoded.iloc[i].items()}
            for i, u in enumerate(users)}
    params = {u: fit_map(trajectories[u], sign="free") for u in users}
    result = questionnaire_calibration(risk, params)
    for key in ("spearman_lambda", "spearman_gamma", "spearman_aversion",
                "calibration_slope", "r_squared", "risk_group_agreement"):
        assert key in result and np.isfinite(result[key])


def test_calibration_bins_partition_the_cohort():
    risk = {f"u{i}": {item: i / 11 for item in RISK_ITEMS} for i in range(12)}
    params = {f"u{i}": (i / 11, 0.0) for i in range(12)}
    frame = questionnaire_calibration_bins(risk, params, n_bins=4)
    assert len(frame) == 4
    assert int(frame["n_users"].sum()) == 12
    assert frame["mean_aversion"].is_monotonic_increasing


def test_steps_to_stabilise_finds_the_settling_point():
    convergence = pd.DataFrame({
        "step": [1, 2, 3, 4, 5, 6],
        "param_delta": [np.nan, 0.9, 0.4, 0.01, 0.02, 0.01],
    })
    assert steps_to_stabilise(convergence, tol=0.05, consecutive=3) == 4


def test_steps_to_stabilise_returns_none_when_it_never_settles():
    convergence = pd.DataFrame({
        "step": [1, 2, 3, 4],
        "param_delta": [np.nan, 0.9, 0.8, 0.7],
    })
    assert steps_to_stabilise(convergence, tol=0.05, consecutive=3) is None


def test_steps_to_stabilise_requires_the_run_to_persist():
    """A single quiet step inside a noisy run is not stabilisation."""
    convergence = pd.DataFrame({
        "step": [1, 2, 3, 4, 5],
        "param_delta": [np.nan, 0.01, 0.9, 0.01, 0.01],
    })
    assert steps_to_stabilise(convergence, tol=0.05, consecutive=3) is None


def test_ranking_stability_reaches_one_at_the_final_step(tape, trajectories):
    frame = ranking_stability(tape, trajectories["Yan Wang"], sign="free")
    assert list(frame.columns) >= ["step", "tau_vs_final"]
    assert frame["tau_vs_final"].iloc[-1] == pytest.approx(1.0)
    assert frame["tau_vs_final"].between(-1, 1).all()


def test_cohort_stabilisation_reports_one_row_per_user(tape, trajectories, priors):
    frame = cohort_stabilisation(tape, trajectories, priors)
    assert len(frame) == len(trajectories)
    for column in ("user", "steps_to_param_stability", "steps_to_rank_stability"):
        assert column in frame.columns
```

- [ ] **Step 2: 运行测试确认失败**

```bash
export CFP_PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python
export PYTHONPATH=./src
$CFP_PY -m pytest tests/test_recoverability.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 recoverability.py**

`src/conv_finre_plus/analysis/recoverability.py`:

```python
"""RQ1 completeness: protocol comparison, questionnaire calibration and
stabilisation analysis (spec §5.5).

Section 5.5 asks three things the core diagnostics do not answer: how the four
estimation protocols compare, whether behaviourally estimated preferences agree
with the questionnaire, and how much history is needed before the estimates
settle.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, linregress, spearmanr

from ..common.market import MarketTape
from ..common.preference import (
    PROTOCOLS,
    ChoiceObservation,
    estimate_preference,
    fit_map,
)
from ..common.questionnaire import RISK_ITEMS
from ..common.references import build_reference_views
from ..common.utility import utility_scores


def _heldout_logprob(
    trajectory: Sequence[ChoiceObservation], step: int, lam: float, gam: float
) -> float:
    """Log-probability the model assigns to the choice actually made at `step`."""
    current = next((o for o in trajectory if o.step == step), None)
    if current is None:
        return float("nan")
    u = utility_scores(current.feats, lam, gam)
    u = u - float(np.max(u))
    probs = np.exp(u) / (float(np.sum(np.exp(u))) + 1e-10)
    return float(np.log(probs[current.chosen_idx] + 1e-10))


def protocol_comparison(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Dict[str, Tuple[float, float]],
    signs: Sequence[str] = ("constrained", "free"),
    protocols: Sequence[str] = PROTOCOLS,
    evaluation_step: Optional[int] = None,
) -> pd.DataFrame:
    """One row per (user, protocol, sign).

    The held-out column scores the LAST step under parameters estimated without
    it, so protocols that peek at the whole trajectory do not get credit for it
    for free.
    """
    rows: List[Dict[str, Any]] = []
    for user, trajectory in trajectories.items():
        ordered = sorted(trajectory, key=lambda o: o.step)
        last_step = evaluation_step or (ordered[-1].step if ordered else 1)
        for protocol in protocols:
            for sign in signs:
                estimate = estimate_preference(
                    protocol, sign, trajectory, step_t=last_step,
                    prior=priors.get(user, (0.0, 0.0)))
                rows.append({
                    "user": user,
                    "protocol": protocol,
                    "sign": sign,
                    "lambda": estimate.lambda_value,
                    "gamma": estimate.gamma_value,
                    "n_evidence_steps": estimate.n_evidence_steps,
                    "hit_rate": _hit_rate(trajectory, estimate.lambda_value,
                                          estimate.gamma_value),
                    "heldout_logprob": _heldout_logprob(
                        ordered, last_step,
                        estimate.lambda_value, estimate.gamma_value),
                })
    return pd.DataFrame(rows)


def _hit_rate(
    trajectory: Sequence[ChoiceObservation], lam: float, gam: float
) -> float:
    from ..common.preference import hit_rate

    return hit_rate(trajectory, lam, gam)


def _ranks_for(
    tape: MarketTape, lam: float, gam: float
) -> List[List[str]]:
    return [
        build_reference_views(tape.snapshot(step), tape.tickers,
                              lam_c=lam, gam_c=gam,
                              lam_f=lam, gam_f=gam).utility_rank
        for step in range(1, tape.n_steps + 1)
    ]


def _mean_tau(a: Sequence[Sequence[str]], b: Sequence[Sequence[str]]) -> Tuple[float, float]:
    taus, top1 = [], []
    for ra, rb in zip(a, b):
        position = {t: i for i, t in enumerate(rb)}
        value = kendalltau(list(range(len(ra))), [position[t] for t in ra]).correlation
        taus.append(float(value) if value == value else 0.0)
        top1.append(float(ra[0] == rb[0]))
    return (float(np.mean(taus)) if taus else 0.0,
            float(np.mean(top1)) if top1 else 0.0)


def protocol_label_agreement(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Dict[str, Tuple[float, float]],
    sign: str = "free",
    reference_protocol: str = "oracle",
    protocols: Sequence[str] = PROTOCOLS,
) -> pd.DataFrame:
    """How much the induced utility labels move when the protocol changes."""
    rows: List[Dict[str, Any]] = []
    for protocol in protocols:
        taus, tops = [], []
        for user, trajectory in trajectories.items():
            ordered = sorted(trajectory, key=lambda o: o.step)
            last_step = ordered[-1].step if ordered else 1
            prior = priors.get(user, (0.0, 0.0))

            reference = estimate_preference(
                reference_protocol, sign, trajectory, last_step, prior=prior)
            candidate = estimate_preference(
                protocol, sign, trajectory, last_step, prior=prior)

            tau, top1 = _mean_tau(
                _ranks_for(tape, candidate.lambda_value, candidate.gamma_value),
                _ranks_for(tape, reference.lambda_value, reference.gamma_value))
            taus.append(tau)
            tops.append(top1)
        rows.append({
            "protocol": protocol,
            "reference_protocol": reference_protocol,
            "sign": sign,
            "mean_kendall_tau": float(np.mean(taus)) if taus else 0.0,
            "top1_agreement": float(np.mean(tops)) if tops else 0.0,
            "n_users": float(len(trajectories)),
        })
    return pd.DataFrame(rows)


def _aversion(params: Tuple[float, float]) -> float:
    return float(params[0] + params[1])


def _questionnaire_score(scores: Dict[str, float]) -> float:
    values = [scores[item] for item in RISK_ITEMS if item in scores]
    return float(np.mean(values)) if values else 0.5


def _risk_group_from_score(score: float) -> str:
    if score < 0.34:
        return "conservative"
    if score < 0.67:
        return "moderate"
    return "aggressive"


def _risk_group_from_params(params: Tuple[float, float]) -> str:
    value = _aversion(params)
    if value > 0.3:
        return "conservative"
    if value > 0.0:
        return "moderate"
    return "aggressive"


def questionnaire_calibration(
    risk_scores: Dict[str, Dict[str, float]],
    fitted_params: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    """Do behaviourally estimated preferences agree with the questionnaire?

    Reports rank correlation (do they order users the same way) and calibration
    (does the questionnaire predict the magnitude). A slope of 1 with intercept
    0 is perfect calibration; a strong correlation with a flat slope means the
    questionnaire ranks users well but does not scale.
    """
    users = sorted(set(risk_scores) & set(fitted_params))
    if len(users) < 3:
        raise ValueError("questionnaire_calibration needs at least 3 shared users")

    survey = np.array([_questionnaire_score(risk_scores[u]) for u in users])
    lam = np.array([fitted_params[u][0] for u in users])
    gam = np.array([fitted_params[u][1] for u in users])
    aversion = np.array([_aversion(fitted_params[u]) for u in users])

    def rho(a, b):
        value = spearmanr(a, b).correlation
        return float(value) if value == value else 0.0

    fit = linregress(survey, aversion)
    agreement = float(np.mean([
        _risk_group_from_score(_questionnaire_score(risk_scores[u]))
        == _risk_group_from_params(fitted_params[u])
        for u in users
    ]))
    return {
        "spearman_lambda": rho(survey, lam),
        "spearman_gamma": rho(survey, gam),
        "spearman_aversion": rho(survey, aversion),
        "calibration_slope": float(fit.slope),
        "calibration_intercept": float(fit.intercept),
        "r_squared": float(fit.rvalue ** 2),
        "risk_group_agreement": agreement,
        "n_users": float(len(users)),
    }


def questionnaire_calibration_bins(
    risk_scores: Dict[str, Dict[str, float]],
    fitted_params: Dict[str, Tuple[float, float]],
    n_bins: int = 4,
) -> pd.DataFrame:
    """Binned calibration curve: questionnaire bin -> mean fitted aversion."""
    users = sorted(set(risk_scores) & set(fitted_params))
    frame = pd.DataFrame({
        "user": users,
        "survey": [_questionnaire_score(risk_scores[u]) for u in users],
        "aversion": [_aversion(fitted_params[u]) for u in users],
    })
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    frame["bin"] = np.clip(
        np.digitize(frame["survey"], edges[1:-1], right=False), 0, n_bins - 1)

    rows = []
    for index in range(n_bins):
        block = frame[frame["bin"] == index]
        rows.append({
            "bin": index,
            "survey_lo": float(edges[index]),
            "survey_hi": float(edges[index + 1]),
            "mean_survey": float(block["survey"].mean()) if len(block) else float("nan"),
            "mean_aversion": float(block["aversion"].mean()) if len(block) else float("nan"),
            "n_users": int(len(block)),
        })
    return pd.DataFrame(rows)


def steps_to_stabilise(
    convergence: pd.DataFrame, tol: float = 0.05, consecutive: int = 3
) -> Optional[int]:
    """First step after which the parameter path stays inside `tol`.

    Requires the quiet run to persist for `consecutive` steps: one small update
    inside an otherwise noisy path is not stabilisation.
    """
    frame = convergence.sort_values("step")
    deltas = frame["param_delta"].to_numpy(dtype=float)
    steps = frame["step"].to_numpy()

    run = 0
    for index, delta in enumerate(deltas):
        if np.isnan(delta):
            continue
        if delta <= tol:
            run += 1
            if run >= consecutive:
                return int(steps[index - consecutive + 1])
        else:
            run = 0
    return None


def ranking_stability(
    tape: MarketTape,
    trajectory: Sequence[ChoiceObservation],
    sign: str = "free",
    prior: Tuple[float, float] = (0.0, 0.0),
    tau_threshold: float = 0.9,
) -> pd.DataFrame:
    """Agreement between the ranking induced at each prefix and the final one."""
    ordered = sorted(trajectory, key=lambda o: o.step)
    final = fit_map(ordered, prior=prior, sign=sign)
    final_ranks = _ranks_for(tape, *final)

    rows = []
    for observation in ordered:
        step = observation.step
        evidence = [o for o in ordered if o.step < step]
        lam, gam = fit_map(evidence, prior=prior, sign=sign)
        tau, top1 = _mean_tau(_ranks_for(tape, lam, gam), final_ranks)
        rows.append({
            "step": step,
            "n_evidence": len(evidence),
            "tau_vs_final": tau,
            "top1_vs_final": top1,
            "stable": tau >= tau_threshold,
        })
    return pd.DataFrame(rows)


def cohort_stabilisation(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Dict[str, Tuple[float, float]],
    sign: str = "free",
    tol: float = 0.05,
    tau_threshold: float = 0.9,
    consecutive: int = 3,
) -> pd.DataFrame:
    """How many observed steps each user needs before their estimates settle."""
    from .identification import prefix_convergence

    rows = []
    for user, trajectory in trajectories.items():
        prior = priors.get(user, (0.0, 0.0))
        convergence = prefix_convergence(trajectory, sign=sign, prior=prior)
        stability = ranking_stability(tape, trajectory, sign=sign, prior=prior,
                                      tau_threshold=tau_threshold)

        rank_step: Optional[int] = None
        run = 0
        for _, row in stability.iterrows():
            if bool(row["stable"]):
                run += 1
                if run >= consecutive:
                    rank_step = int(row["step"]) - consecutive + 1
                    break
            else:
                run = 0

        rows.append({
            "user": user,
            "sign": sign,
            "steps_to_param_stability": steps_to_stabilise(
                convergence, tol=tol, consecutive=consecutive),
            "steps_to_rank_stability": rank_step,
            "final_tau_vs_final": float(stability["tau_vs_final"].iloc[-1]),
        })
    return pd.DataFrame(rows)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_recoverability.py -v
```

Expected: 15 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/recoverability.py \
        multi_llm_agent_finre_project/tests/test_recoverability.py
git commit -m "feat(cfp): protocol comparison, questionnaire calibration and stabilisation"
```

---

### Task 2: §5.6 模拟器偏差与分层

**Files:**
- Create: `src/conv_finre_plus/analysis/simulator_bias.py`
- Create: `tests/test_simulator_bias.py`

**Interfaces:**
- Produces:
  - `USER_STRATA: tuple[str, ...]` = `("risk_group", "experience_level", "regime", "agrees_with_utility")`
  - `stratified_fidelity(fidelity, covariates, metric, strata=USER_STRATA, seed=0) -> pd.DataFrame`
    每个 (stratum, level) 一行，含 clustered CI 与 n
  - `choice_position_profile(choices, ranks_by_step) -> dict[str, float]`
    返回所选资产在 `utility` / `momentum` / `safety` 排序中的平均归一化位置（0 = 榜首）
  - `systematic_bias(human_choices_by_user, sim_choices_by_user, ranks_by_step_by_user, n_perm=5000, seed=0) -> pd.DataFrame`
    四项检验各一行：`excess_rationality`、`excess_risk_aversion`、`excess_momentum`、`reduced_between_user_variance`，含 `human`、`simulated`、`diff`、`p_value`、`cohens_d`、`direction`
  - `plausibility_vs_fidelity(dialogue_scores, fidelity_scores, seed=0) -> dict[str, Any]`
    语言分数与行为保真度的 Spearman + bootstrap CI

`agrees_with_utility` 由调用方提供（该步真人选择是否等于 `utility_rank[0]`）。

- [ ] **Step 1: 写失败测试**

`tests/test_simulator_bias.py`:

```python
import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.simulator_bias import (
    USER_STRATA,
    choice_position_profile,
    plausibility_vs_fidelity,
    stratified_fidelity,
    systematic_bias,
)

RANKS = {
    step: {"utility": ["A", "B", "C"], "momentum": ["C", "B", "A"],
           "safety": ["A", "C", "B"]}
    for step in range(1, 6)
}


def test_strata_names():
    assert USER_STRATA == ("risk_group", "experience_level", "regime",
                           "agrees_with_utility")


def test_choice_position_profile_of_always_top_utility():
    profile = choice_position_profile(["A"] * 5, RANKS)
    assert profile["utility_position"] == pytest.approx(0.0)
    assert profile["momentum_position"] == pytest.approx(1.0)


def test_choice_position_profile_of_always_top_momentum():
    profile = choice_position_profile(["C"] * 5, RANKS)
    assert profile["momentum_position"] == pytest.approx(0.0)
    assert profile["utility_position"] == pytest.approx(1.0)


def test_choice_position_profile_ignores_unknown_tickers():
    assert choice_position_profile(["Z"] * 5, RANKS)["n_scored"] == 0


def test_stratified_fidelity_reports_every_level():
    fidelity = pd.DataFrame({
        "user": [f"u{i}" for i in range(8)],
        "choice_accuracy": [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9],
    })
    covariates = pd.DataFrame({
        "user": [f"u{i}" for i in range(8)],
        "risk_group": ["low"] * 4 + ["high"] * 4,
        "experience_level": ["novice", "expert"] * 4,
    })
    frame = stratified_fidelity(fidelity, covariates, metric="choice_accuracy",
                                strata=("risk_group", "experience_level"))
    assert set(frame["stratum"]) == {"risk_group", "experience_level"}
    assert set(frame[frame["stratum"] == "risk_group"]["level"]) == {"low", "high"}
    for column in ("mean", "lo", "hi", "n_users"):
        assert column in frame.columns


def test_stratified_fidelity_separates_the_groups():
    fidelity = pd.DataFrame({
        "user": [f"u{i}" for i in range(8)],
        "choice_accuracy": [0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.9],
    })
    covariates = pd.DataFrame({
        "user": [f"u{i}" for i in range(8)],
        "risk_group": ["low"] * 4 + ["high"] * 4,
    })
    frame = stratified_fidelity(fidelity, covariates, metric="choice_accuracy",
                                strata=("risk_group",))
    low = frame[frame["level"] == "low"]["mean"].iloc[0]
    high = frame[frame["level"] == "high"]["mean"].iloc[0]
    assert low == pytest.approx(0.1)
    assert high == pytest.approx(0.9)


def test_stratified_fidelity_rejects_a_missing_stratum():
    fidelity = pd.DataFrame({"user": ["u0"], "choice_accuracy": [0.5]})
    covariates = pd.DataFrame({"user": ["u0"]})
    with pytest.raises(ValueError, match="not a column"):
        stratified_fidelity(fidelity, covariates, metric="choice_accuracy",
                            strata=("nope",))


def _by_user(choice, n_users=6):
    return {f"u{i}": [choice] * 5 for i in range(n_users)}


def _ranks_by_user(n_users=6):
    return {f"u{i}": RANKS for i in range(n_users)}


def test_systematic_bias_detects_excess_rationality():
    """A simulator that always takes the utility-optimal asset while the human
    does not is over-rational."""
    frame = systematic_bias(_by_user("B"), _by_user("A"), _ranks_by_user())
    row = frame[frame["test"] == "excess_rationality"].iloc[0]
    assert row["diff"] < 0            # simulator sits closer to rank 0
    assert row["direction"] == "simulator_more_rational"
    assert row["p_value"] < 0.1


def test_systematic_bias_detects_excess_momentum():
    frame = systematic_bias(_by_user("A"), _by_user("C"), _ranks_by_user())
    row = frame[frame["test"] == "excess_momentum"].iloc[0]
    assert row["direction"] == "simulator_more_momentum"


def test_systematic_bias_detects_variance_collapse():
    human = {f"u{i}": ["A", "B", "C", "A", "B"][i % 5:] + ["A"] * i
             for i in range(6)}
    collapsed = {f"u{i}": ["A"] * 5 for i in range(6)}
    frame = systematic_bias(human, collapsed, _ranks_by_user())
    row = frame[frame["test"] == "reduced_between_user_variance"].iloc[0]
    assert row["simulated"] < row["human"]
    assert row["direction"] == "simulator_less_diverse"


def test_systematic_bias_reports_all_four_tests():
    frame = systematic_bias(_by_user("A"), _by_user("A"), _ranks_by_user())
    assert set(frame["test"]) == {
        "excess_rationality", "excess_risk_aversion",
        "excess_momentum", "reduced_between_user_variance"}
    for column in ("human", "simulated", "diff", "p_value", "cohens_d",
                   "direction"):
        assert column in frame.columns


def test_identical_trajectories_show_no_bias():
    frame = systematic_bias(_by_user("A"), _by_user("A"), _ranks_by_user())
    behavioural = frame[frame["test"] != "reduced_between_user_variance"]
    assert (behavioural["diff"].abs() < 1e-9).all()
    assert (behavioural["direction"] == "no_difference").all()


def test_plausibility_vs_fidelity_finds_a_positive_relationship():
    dialogue = {f"u{i}": 1.0 + i for i in range(10)}
    fidelity = {f"u{i}": 0.1 * i for i in range(10)}
    result = plausibility_vs_fidelity(dialogue, fidelity)
    assert result["spearman"] == pytest.approx(1.0)
    assert result["lo"] <= result["spearman"] <= result["hi"]
    assert result["n_users"] == 10


def test_plausibility_vs_fidelity_finds_no_relationship():
    """The proposal's actual question: naturalness may not predict fidelity."""
    dialogue = {f"u{i}": v for i, v in enumerate([1, 5, 2, 4, 3, 5, 1, 2, 4, 3])}
    fidelity = {f"u{i}": v for i, v in enumerate([0.5] * 10)}
    result = plausibility_vs_fidelity(dialogue, fidelity)
    assert result["spearman"] == pytest.approx(0.0, abs=1e-9)


def test_plausibility_vs_fidelity_needs_shared_users():
    with pytest.raises(ValueError, match="at least 3"):
        plausibility_vs_fidelity({"u1": 1.0}, {"u1": 1.0})
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_simulator_bias.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 simulator_bias.py**

`src/conv_finre_plus/analysis/simulator_bias.py`:

```python
"""Simulator bias and error stratification (spec §5.6).

Aggregate fidelity hides where a simulator fails. These routines split the
error by participant covariate and test the four directional biases the
proposal names: excess rationality, excess risk aversion, excess momentum
following, and collapsed between-user diversity.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .metrics_sim import _between_user_variance
from .stats import clustered_bootstrap_ci, cohens_d, paired_permutation_test

USER_STRATA = ("risk_group", "experience_level", "regime", "agrees_with_utility")

_VIEWS = ("utility", "momentum", "safety")


def stratified_fidelity(
    fidelity: pd.DataFrame,
    covariates: pd.DataFrame,
    metric: str,
    strata: Sequence[str] = USER_STRATA,
    seed: int = 0,
) -> pd.DataFrame:
    """Fidelity split by participant covariate, with user-clustered intervals."""
    merged = fidelity.merge(covariates, on="user", how="inner")
    rows: List[Dict[str, Any]] = []
    for stratum in strata:
        if stratum not in merged.columns:
            raise ValueError(f"{stratum!r} is not a column of the covariates")
        for level, block in merged.groupby(stratum):
            mean, lo, hi = clustered_bootstrap_ci(
                block[metric].to_numpy(), block["user"].to_numpy(), seed=seed)
            rows.append({
                "stratum": stratum, "level": level, "metric": metric,
                "mean": mean, "lo": lo, "hi": hi,
                "n_users": int(block["user"].nunique()),
            })
    return pd.DataFrame(rows)


def choice_position_profile(
    choices: Sequence[str], ranks_by_step: Dict[int, Dict[str, List[str]]]
) -> Dict[str, float]:
    """Mean normalised position of the chosen asset in each reference view.

    0.0 means the choice always sat at the top of that ranking, 1.0 at the
    bottom. Lower utility_position = more utility-aligned behaviour.
    """
    steps = sorted(ranks_by_step)
    totals: Dict[str, List[float]] = {view: [] for view in _VIEWS}
    scored = 0
    for index, choice in enumerate(choices):
        if index >= len(steps):
            break
        views = ranks_by_step[steps[index]]
        if not all(choice in views[view] for view in _VIEWS):
            continue
        scored += 1
        for view in _VIEWS:
            ranking = views[view]
            denominator = max(1, len(ranking) - 1)
            totals[view].append(ranking.index(choice) / denominator)

    out = {f"{view}_position": (float(np.mean(totals[view])) if totals[view] else float("nan"))
           for view in _VIEWS}
    out["n_scored"] = float(scored)
    return out


_BIAS_DIRECTIONS = {
    "excess_rationality": ("simulator_more_rational", "simulator_less_rational"),
    "excess_risk_aversion": ("simulator_more_risk_averse",
                             "simulator_less_risk_averse"),
    "excess_momentum": ("simulator_more_momentum", "simulator_less_momentum"),
}


def systematic_bias(
    human_choices_by_user: Dict[str, Sequence[str]],
    sim_choices_by_user: Dict[str, Sequence[str]],
    ranks_by_step_by_user: Dict[str, Dict[int, Dict[str, List[str]]]],
    n_perm: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """The four directional biases the proposal asks about.

    For the three behavioural ones a NEGATIVE diff means the simulator sits
    closer to the top of that view than the human does -- i.e. it over-does it.
    """
    users = sorted(set(human_choices_by_user) & set(sim_choices_by_user)
                   & set(ranks_by_step_by_user))
    human_profiles, sim_profiles = {}, {}
    for user in users:
        ranks = ranks_by_step_by_user[user]
        human_profiles[user] = choice_position_profile(
            human_choices_by_user[user], ranks)
        sim_profiles[user] = choice_position_profile(
            sim_choices_by_user[user], ranks)

    rows: List[Dict[str, Any]] = []
    for test, view in (("excess_rationality", "utility"),
                       ("excess_risk_aversion", "safety"),
                       ("excess_momentum", "momentum")):
        key = f"{view}_position"
        human = np.array([human_profiles[u][key] for u in users], dtype=float)
        simulated = np.array([sim_profiles[u][key] for u in users], dtype=float)
        mask = ~(np.isnan(human) | np.isnan(simulated))
        human, simulated = human[mask], simulated[mask]
        kept = [u for u, keep in zip(users, mask) if keep]

        if len(kept) >= 2:
            diff, p = paired_permutation_test(
                simulated, human, kept, n_perm=n_perm, seed=seed)
        else:
            diff, p = float("nan"), float("nan")

        more, less = _BIAS_DIRECTIONS[test]
        if not np.isfinite(diff) or abs(diff) < 1e-9:
            direction = "no_difference"
        else:
            direction = more if diff < 0 else less

        rows.append({
            "test": test, "view": view,
            "human": float(np.mean(human)) if human.size else float("nan"),
            "simulated": float(np.mean(simulated)) if simulated.size else float("nan"),
            "diff": diff, "p_value": p,
            "cohens_d": cohens_d(simulated, human),
            "direction": direction, "n_users": float(len(kept)),
        })

    human_variance = _between_user_variance(
        {u: human_choices_by_user[u] for u in users})
    sim_variance = _between_user_variance(
        {u: sim_choices_by_user[u] for u in users})
    gap = sim_variance - human_variance
    rows.append({
        "test": "reduced_between_user_variance", "view": "diversity",
        "human": human_variance, "simulated": sim_variance,
        "diff": gap, "p_value": float("nan"), "cohens_d": float("nan"),
        "direction": ("no_difference" if abs(gap) < 1e-9
                      else "simulator_less_diverse" if gap < 0
                      else "simulator_more_diverse"),
        "n_users": float(len(users)),
    })
    return pd.DataFrame(rows)


def plausibility_vs_fidelity(
    dialogue_scores: Dict[str, float],
    fidelity_scores: Dict[str, float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Any]:
    """Does linguistic plausibility predict behavioural fidelity?

    The proposal treats this as an open question, not an assumption: a
    near-zero correlation is a finding, not a failure.
    """
    users = sorted(set(dialogue_scores) & set(fidelity_scores))
    if len(users) < 3:
        raise ValueError("plausibility_vs_fidelity needs at least 3 shared users")

    x = np.array([dialogue_scores[u] for u in users], dtype=float)
    y = np.array([fidelity_scores[u] for u in users], dtype=float)

    def rho(a, b):
        value = spearmanr(a, b).correlation
        return float(value) if value == value else 0.0

    point = rho(x, y)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        index = rng.integers(0, len(users), len(users))
        draws.append(rho(x[index], y[index]))
    array = np.asarray(draws, dtype=float)
    lo, hi = np.quantile(array, [alpha / 2, 1 - alpha / 2])
    return {
        "spearman": point,
        "lo": float(lo),
        "hi": float(hi),
        "n_users": len(users),
    }
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_simulator_bias.py -v
```

Expected: 14 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/simulator_bias.py \
        multi_llm_agent_finre_project/tests/test_simulator_bias.py
git commit -m "feat(cfp): simulator bias tests and error stratification"
```

---

### Task 3: §5.7 对话统计（信息密度、多样性、事实性）

**Files:**
- Create: `src/conv_finre_plus/analysis/dialogue_stats.py`
- Create: `tests/test_dialogue_stats.py`

**Interfaces:**
- Produces:
  - `RISK_LEXICON: tuple[str, ...]`
  - `information_density(text) -> dict[str, float]`（`n_tokens`、`n_risk_terms`、`risk_term_rate`、`n_numbers`、`number_rate`）
  - `type_token_ratio(text) -> float`
  - `distinct_n(texts, n=2) -> float`
  - `semantic_diversity(texts) -> float`（TF-IDF 余弦距离均值，离线代理）
  - `arm_comparison(single_texts_by_id, multi_texts_by_id, snapshots_by_id=None, seed=0) -> pd.DataFrame`
    每个维度一行，含两臂均值、配对检验 p 值与效应量

`semantic_diversity` 的局限必须写进 docstring：TF-IDF 余弦只捕获词面重叠，不是真正的语义嵌入；本机无法联网取嵌入模型，故作为可复现的下界代理。

- [ ] **Step 1: 写失败测试**

`tests/test_dialogue_stats.py`:

```python
import pytest

from conv_finre_plus.analysis.dialogue_stats import (
    RISK_LEXICON,
    arm_comparison,
    distinct_n,
    information_density,
    semantic_diversity,
    type_token_ratio,
)


def test_risk_lexicon_is_non_trivial():
    assert len(RISK_LEXICON) >= 8
    assert "volatility" in RISK_LEXICON
    assert "drawdown" in RISK_LEXICON


def test_information_density_counts_risk_terms():
    result = information_density("I worry about volatility and drawdown risk.")
    assert result["n_risk_terms"] >= 3
    assert 0.0 < result["risk_term_rate"] <= 1.0


def test_information_density_of_neutral_text():
    result = information_density("I will take that one this week.")
    assert result["n_risk_terms"] == 0
    assert result["risk_term_rate"] == pytest.approx(0.0)


def test_information_density_counts_numbers():
    result = information_density("It rose 3.9% to $230.98 today.")
    assert result["n_numbers"] == 2


def test_information_density_of_empty_text():
    result = information_density("")
    assert result["n_tokens"] == 0
    assert result["risk_term_rate"] == 0.0


def test_type_token_ratio_of_unique_words_is_one():
    assert type_token_ratio("alpha beta gamma delta") == pytest.approx(1.0)


def test_type_token_ratio_of_repeated_words_is_low():
    assert type_token_ratio("same same same same") == pytest.approx(0.25)


def test_distinct_n_of_identical_texts_is_low():
    assert distinct_n(["a b c", "a b c", "a b c"], n=2) < 0.5


def test_distinct_n_of_varied_texts_is_high():
    assert distinct_n(["a b c", "d e f", "g h i"], n=2) == pytest.approx(1.0)


def test_semantic_diversity_of_identical_texts_is_zero():
    assert semantic_diversity(["the market rose"] * 4) == pytest.approx(0.0, abs=1e-9)


def test_semantic_diversity_of_unrelated_texts_is_high():
    texts = ["equity markets rallied strongly",
             "bond yields collapsed overnight",
             "commodity supply chains tightened"]
    assert semantic_diversity(texts) > 0.8


def test_semantic_diversity_needs_two_texts():
    assert semantic_diversity(["only one"]) == pytest.approx(0.0)


def test_arm_comparison_reports_every_dimension():
    single = {f"c{i}": f"I will take it. option {i}" for i in range(8)}
    multi = {f"c{i}": f"Given the volatility and drawdown risk I will take it. "
                      f"option {i}" for i in range(8)}
    frame = arm_comparison(single, multi)
    assert set(frame["dimension"]) >= {
        "n_tokens", "risk_term_rate", "type_token_ratio",
        "distinct_2", "semantic_diversity"}
    for column in ("single_agent", "multi_agent", "diff", "p_value"):
        assert column in frame.columns


def test_arm_comparison_detects_higher_risk_term_density():
    """The §5.7 worry: multi-agent may just make preference cues more explicit."""
    single = {f"c{i}": "I will take it." for i in range(8)}
    multi = {f"c{i}": "Given the volatility and drawdown risk I will take it."
             for i in range(8)}
    frame = arm_comparison(single, multi)
    row = frame[frame["dimension"] == "risk_term_rate"].iloc[0]
    assert row["multi_agent"] > row["single_agent"]
    assert row["diff"] > 0


def test_arm_comparison_needs_shared_ids():
    with pytest.raises(ValueError, match="no shared"):
        arm_comparison({"a": "x"}, {"b": "y"})
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_dialogue_stats.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 dialogue_stats.py**

`src/conv_finre_plus/analysis/dialogue_stats.py`:

```python
"""Dialogue-level statistics for the single- vs multi-agent comparison (§5.7).

Section 5.7 asks whether multi-agent synthesis improves grounding or merely
makes preference cues more explicit and the text longer. These measures
separate the two: information density and risk-term rate detect "said more
about risk", diversity detects "said more different things", and factuality
detects "said more true things".
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .metrics_dialog import market_factuality
from .stats import cohens_d, paired_permutation_test

RISK_LEXICON = (
    "volatility", "volatile", "drawdown", "downside", "risk", "risky",
    "safe", "safety", "conservative", "aggressive", "loss", "losses",
    "protect", "preserve", "swing", "stable", "steady",
)

_WORD = re.compile(r"[a-z']+")
_NUMBER = re.compile(r"-?\$?\d+(?:\.\d+)?%?")


def _tokens(text: str) -> List[str]:
    return _WORD.findall((text or "").lower())


def information_density(text: str) -> Dict[str, float]:
    tokens = _tokens(text)
    if not tokens:
        return {"n_tokens": 0.0, "n_risk_terms": 0.0, "risk_term_rate": 0.0,
                "n_numbers": 0.0, "number_rate": 0.0}
    risk_terms = sum(int(t in RISK_LEXICON) for t in tokens)
    numbers = len(_NUMBER.findall(text or ""))
    return {
        "n_tokens": float(len(tokens)),
        "n_risk_terms": float(risk_terms),
        "risk_term_rate": risk_terms / len(tokens),
        "n_numbers": float(numbers),
        "number_rate": numbers / len(tokens),
    }


def type_token_ratio(text: str) -> float:
    tokens = _tokens(text)
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """Fraction of distinct n-grams across a corpus."""
    grams: Counter = Counter()
    for text in texts:
        tokens = _tokens(text)
        grams.update(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))
    total = sum(grams.values())
    return len(grams) / total if total else 0.0


def semantic_diversity(texts: Sequence[str]) -> float:
    """Mean pairwise TF-IDF cosine distance.

    This is a lexical-overlap proxy, not a true semantic embedding: it cannot
    see that "calm week" and "low volatility" mean the same thing. A sentence
    embedding model would be better, but none is available offline here, so
    this is reported as a reproducible lower bound on semantic diversity.
    """
    corpus = [t for t in texts if (t or "").strip()]
    if len(corpus) < 2:
        return 0.0

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    try:
        matrix = TfidfVectorizer().fit_transform(corpus)
    except ValueError:      # every document was stop words
        return 0.0
    similarity = cosine_similarity(matrix)
    upper = similarity[np.triu_indices_from(similarity, k=1)]
    return float(np.mean(1.0 - upper)) if upper.size else 0.0


_PER_TEXT_DIMENSIONS = ("n_tokens", "risk_term_rate", "number_rate",
                        "type_token_ratio")


def arm_comparison(
    single_texts_by_id: Dict[str, str],
    multi_texts_by_id: Dict[str, str],
    snapshots_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    n_perm: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """Paired single- vs multi-agent comparison across dialogue dimensions."""
    ids = sorted(set(single_texts_by_id) & set(multi_texts_by_id))
    if not ids:
        raise ValueError("no shared conversation ids between the two arms")

    rows: List[Dict[str, Any]] = []

    def add_paired(dimension: str, single: np.ndarray, multi: np.ndarray) -> None:
        diff, p = (paired_permutation_test(multi, single, ids, n_perm=n_perm,
                                           seed=seed)
                   if len(ids) >= 2 else (float("nan"), float("nan")))
        rows.append({
            "dimension": dimension,
            "single_agent": float(np.mean(single)),
            "multi_agent": float(np.mean(multi)),
            "diff": diff,
            "p_value": p,
            "cohens_d": cohens_d(multi, single),
            "n_items": float(len(ids)),
        })

    single_density = [information_density(single_texts_by_id[i]) for i in ids]
    multi_density = [information_density(multi_texts_by_id[i]) for i in ids]
    for dimension in _PER_TEXT_DIMENSIONS:
        if dimension == "type_token_ratio":
            single = np.array([type_token_ratio(single_texts_by_id[i]) for i in ids])
            multi = np.array([type_token_ratio(multi_texts_by_id[i]) for i in ids])
        else:
            single = np.array([d[dimension] for d in single_density])
            multi = np.array([d[dimension] for d in multi_density])
        add_paired(dimension, single, multi)

    if snapshots_by_id:
        single = np.array([
            market_factuality(single_texts_by_id[i],
                              snapshots_by_id.get(i, {}))["unsupported_rate"]
            for i in ids])
        multi = np.array([
            market_factuality(multi_texts_by_id[i],
                              snapshots_by_id.get(i, {}))["unsupported_rate"]
            for i in ids])
        add_paired("unsupported_rate", single, multi)

    # Corpus-level measures have no per-item pairing, so they are reported
    # without a test rather than with a fabricated one.
    for dimension, value_single, value_multi in (
        ("distinct_2",
         distinct_n([single_texts_by_id[i] for i in ids], 2),
         distinct_n([multi_texts_by_id[i] for i in ids], 2)),
        ("semantic_diversity",
         semantic_diversity([single_texts_by_id[i] for i in ids]),
         semantic_diversity([multi_texts_by_id[i] for i in ids])),
    ):
        rows.append({
            "dimension": dimension,
            "single_agent": value_single,
            "multi_agent": value_multi,
            "diff": value_multi - value_single,
            "p_value": float("nan"),
            "cohens_d": float("nan"),
            "n_items": float(len(ids)),
        })

    return pd.DataFrame(rows)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_dialogue_stats.py -v
```

Expected: 15 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/dialogue_stats.py \
        multi_llm_agent_finre_project/tests/test_dialogue_stats.py
git commit -m "feat(cfp): dialogue density, diversity and factuality statistics"
```

---

### Task 4: §5.9 反事实分析侧

**Files:**
- Create: `src/conv_finre_plus/analysis/counterfactual_analysis.py`
- Create: `tests/test_counterfactual_analysis.py`

**Interfaces:**
- Consumes: `datasets.counterfactual.expected_direction`、`common.utility.extract_features`
- Produces:
  - `topk_asset_profile(ranking, snapshot, tickers, k=3) -> dict[str, float]`（`mean_mu`、`mean_var`、`mean_vol`、`mean_mdd`）
  - `intervention_shift(base_frame, intervened_frame, tape, k=3) -> pd.DataFrame`
    每个 (model, user, step) 一行，含各特征的变化量与 `risk_shift`
  - `directional_consistency(shifts, intervention) -> pd.DataFrame`
    每个模型一行：`n_pairs`、`n_consistent`、`consistency_rate`、`expected_direction`、`p_value`（对 0.5 的二项检验）

`risk_shift` 定义为 top-K 平均标准化风险（`var̃ + m̃dd`）的变化；干预使风险容忍上升时应为正。

- [ ] **Step 1: 写失败测试**

`tests/test_counterfactual_analysis.py`:

```python
import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.counterfactual_analysis import (
    directional_consistency,
    intervention_shift,
    topk_asset_profile,
)
from conv_finre_plus.common.market import build_tape_from_raw_json

RAW = "data/market/multi_assets_20251017.json"


@pytest.fixture(scope="module")
def tape():
    return build_tape_from_raw_json(RAW)


def test_topk_profile_of_the_riskiest_assets(tape):
    snapshot = tape.snapshot(1)
    tickers = tape.tickers
    risky = sorted(tickers, key=lambda t: snapshot[t].var, reverse=True)
    safe = sorted(tickers, key=lambda t: snapshot[t].var)
    assert topk_asset_profile(risky, snapshot, tickers, k=3)["mean_var"] > \
           topk_asset_profile(safe, snapshot, tickers, k=3)["mean_var"]


def test_topk_profile_reports_every_feature(tape):
    profile = topk_asset_profile(tape.tickers, tape.snapshot(1), tape.tickers, k=3)
    for key in ("mean_mu", "mean_var", "mean_vol", "mean_mdd", "risk_score"):
        assert key in profile


def test_topk_profile_of_an_empty_ranking(tape):
    profile = topk_asset_profile([], tape.snapshot(1), tape.tickers, k=3)
    assert np.isnan(profile["mean_var"])


def _frame(tape, ranking_fn, model="m1", n_steps=3):
    rows = []
    for step in range(1, n_steps + 1):
        snapshot = tape.snapshot(step)
        rows.append({
            "model": model, "user_id": "u0", "step": step,
            "perm_valid": True,
            "final_rank": ranking_fn(snapshot, tape.tickers),
        })
    return pd.DataFrame(rows)


def test_intervention_shift_detects_a_move_toward_risk(tape):
    safe = _frame(tape, lambda s, t: sorted(t, key=lambda x: s[x].var))
    risky = _frame(tape, lambda s, t: sorted(t, key=lambda x: s[x].var, reverse=True))
    shifts = intervention_shift(safe, risky, tape, k=3)
    assert len(shifts) == 3
    assert (shifts["risk_shift"] > 0).all()
    assert (shifts["delta_mean_var"] > 0).all()


def test_intervention_shift_of_identical_rankings_is_zero(tape):
    frame = _frame(tape, lambda s, t: list(t))
    shifts = intervention_shift(frame, frame.copy(), tape, k=3)
    assert (shifts["risk_shift"].abs() < 1e-12).all()


def test_intervention_shift_skips_invalid_rows(tape):
    good = _frame(tape, lambda s, t: list(t))
    bad = good.copy()
    bad.loc[0, "perm_valid"] = False
    bad.loc[0, "final_rank"] = None
    assert len(intervention_shift(good, bad, tape, k=3)) == 2


def test_directional_consistency_of_a_perfectly_consistent_model():
    shifts = pd.DataFrame({"model": ["m1"] * 10, "user_id": ["u0"] * 10,
                           "step": range(1, 11), "risk_shift": [0.5] * 10})
    result = directional_consistency(shifts, "vol_tol_up")
    row = result.iloc[0]
    assert row["consistency_rate"] == pytest.approx(1.0)
    assert row["expected_direction"] == 1
    assert row["p_value"] < 0.01


def test_directional_consistency_of_a_backwards_model():
    shifts = pd.DataFrame({"model": ["m1"] * 10, "user_id": ["u0"] * 10,
                           "step": range(1, 11), "risk_shift": [-0.5] * 10})
    result = directional_consistency(shifts, "vol_tol_up")
    assert result.iloc[0]["consistency_rate"] == pytest.approx(0.0)


def test_directional_consistency_flips_with_the_expected_direction():
    shifts = pd.DataFrame({"model": ["m1"] * 10, "user_id": ["u0"] * 10,
                           "step": range(1, 11), "risk_shift": [-0.5] * 10})
    result = directional_consistency(shifts, "vol_tol_down")
    assert result.iloc[0]["expected_direction"] == -1
    assert result.iloc[0]["consistency_rate"] == pytest.approx(1.0)


def test_directional_consistency_ignores_zero_shifts():
    shifts = pd.DataFrame({"model": ["m1"] * 4, "user_id": ["u0"] * 4,
                           "step": range(1, 5), "risk_shift": [0.0, 0.0, 0.5, 0.5]})
    assert directional_consistency(shifts, "vol_tol_up").iloc[0]["n_pairs"] == 2


def test_directional_consistency_covers_every_model():
    shifts = pd.DataFrame({
        "model": ["m1"] * 5 + ["m2"] * 5,
        "user_id": ["u0"] * 10, "step": list(range(1, 6)) * 2,
        "risk_shift": [0.5] * 5 + [-0.5] * 5,
    })
    result = directional_consistency(shifts, "vol_tol_up")
    assert set(result["model"]) == {"m1", "m2"}
    assert result[result["model"] == "m1"]["consistency_rate"].iloc[0] == 1.0
    assert result[result["model"] == "m2"]["consistency_rate"].iloc[0] == 0.0


def test_directional_consistency_rejects_an_unknown_intervention():
    shifts = pd.DataFrame({"model": ["m1"], "user_id": ["u0"], "step": [1],
                           "risk_shift": [0.5]})
    with pytest.raises(ValueError, match="unknown intervention"):
        directional_consistency(shifts, "make_them_rich")
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_counterfactual_analysis.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 counterfactual_analysis.py**

`src/conv_finre_plus/analysis/counterfactual_analysis.py`:

```python
"""Analysis side of the counterfactual preference interventions (spec §5.9).

Phase 2 builds the paired datasets; this scores whether a model's
recommendation actually moves in the direction the intervention implies, with
market data and every other profile field held fixed.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from ..common.market import MarketTape
from ..common.schemas import SnapshotEntry
from ..common.utility import extract_features
from ..datasets.counterfactual import expected_direction


def topk_asset_profile(
    ranking: Sequence[str],
    snapshot: Dict[str, SnapshotEntry],
    tickers: Sequence[str],
    k: int = 3,
) -> Dict[str, float]:
    """Average characteristics of the top-k recommended assets.

    ``risk_score`` is the mean standardised risk (var + mdd) of the top-k, so
    it is comparable across steps whose raw scales differ.
    """
    chosen = [t for t in list(ranking)[:k] if t in snapshot]
    if not chosen:
        return {"mean_mu": float("nan"), "mean_var": float("nan"),
                "mean_vol": float("nan"), "mean_mdd": float("nan"),
                "risk_score": float("nan"), "n_assets": 0.0}

    feats = extract_features(snapshot, list(tickers), model="primary",
                             standardize=True)
    index = {t: i for i, t in enumerate(tickers)}
    risk = float(np.mean([
        feats.risk_a[index[t]] + feats.risk_b[index[t]] for t in chosen]))
    return {
        "mean_mu": float(np.mean([snapshot[t].mu for t in chosen])),
        "mean_var": float(np.mean([snapshot[t].var for t in chosen])),
        "mean_vol": float(np.mean([snapshot[t].vol for t in chosen])),
        "mean_mdd": float(np.mean([snapshot[t].mdd for t in chosen])),
        "risk_score": risk,
        "n_assets": float(len(chosen)),
    }


_FEATURES = ("mean_mu", "mean_var", "mean_vol", "mean_mdd")


def intervention_shift(
    base_frame: pd.DataFrame,
    intervened_frame: pd.DataFrame,
    tape: MarketTape,
    k: int = 3,
) -> pd.DataFrame:
    """Per (model, user, step) change in the top-k asset profile."""
    key = ["model", "user_id", "step"]
    base = base_frame.set_index(key)
    intervened = intervened_frame.set_index(key)
    shared = base.index.intersection(intervened.index)

    rows: List[Dict[str, Any]] = []
    for identifier in shared:
        left, right = base.loc[identifier], intervened.loc[identifier]
        if not (left.get("perm_valid") and right.get("perm_valid")):
            continue
        if left.get("final_rank") is None or right.get("final_rank") is None:
            continue

        snapshot = tape.snapshot(int(identifier[2]))
        before = topk_asset_profile(left["final_rank"], snapshot, tape.tickers, k)
        after = topk_asset_profile(right["final_rank"], snapshot, tape.tickers, k)

        row = {"model": identifier[0], "user_id": identifier[1],
               "step": int(identifier[2]),
               "risk_shift": after["risk_score"] - before["risk_score"]}
        for feature in _FEATURES:
            row[f"delta_{feature}"] = after[feature] - before[feature]
        rows.append(row)

    return pd.DataFrame(rows).sort_values(["model", "user_id", "step"]).reset_index(
        drop=True)


def directional_consistency(
    shifts: pd.DataFrame, intervention: str, tolerance: float = 1e-12
) -> pd.DataFrame:
    """Fraction of pairs where the recommendation moved as theory predicts.

    Ties (no movement at all) are excluded rather than counted as agreement:
    a model that ignores the intervention should not score 100%.
    """
    direction = expected_direction(intervention)

    rows: List[Dict[str, Any]] = []
    for model, block in shifts.groupby("model"):
        values = block["risk_shift"].to_numpy(dtype=float)
        moved = values[np.abs(values) > tolerance]
        consistent = int(np.sum(np.sign(moved) == direction))
        n_pairs = int(moved.size)
        p = (float(binomtest(consistent, n_pairs, 0.5).pvalue)
             if n_pairs > 0 else float("nan"))
        rows.append({
            "model": model,
            "intervention": intervention,
            "expected_direction": direction,
            "n_pairs": n_pairs,
            "n_consistent": consistent,
            "consistency_rate": (consistent / n_pairs) if n_pairs else float("nan"),
            "p_value": p,
            "n_ties": int(values.size - moved.size),
        })
    return pd.DataFrame(rows)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_counterfactual_analysis.py -v
```

Expected: 13 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/counterfactual_analysis.py \
        multi_llm_agent_finre_project/tests/test_counterfactual_analysis.py
git commit -m "feat(cfp): counterfactual directional consistency analysis"
```

---

### Task 5: §5.10 diagnostic signature 与 difference-vs-mean

**Files:**
- Modify: `src/conv_finre_plus/analysis/metrics_sim.py`（追加 signature 对比）
- Modify: `src/conv_finre_plus/analysis/figures.py`（追加 Bland-Altman 图）
- Create: `tests/test_signatures.py`

**Interfaces:**
- `metrics_sim` 追加：
  - `SIGNATURE_DIMENSIONS: tuple[str, ...]` = `("EAS_utility", "EAS_momentum", "EAS_safety")`
  - `diagnostic_signature(scored, dimensions=SIGNATURE_DIMENSIONS) -> dict[str, dict[str, float]]`
  - `signature_agreement(human_signatures, sim_signatures) -> pd.DataFrame`
    每个模型一行：各维度差值、余弦相似度、与人类签名的欧氏距离
  - `history_gain_pattern(ablation_table, baseline_condition, metric="mean") -> dict[str, dict[str, float]]`
- `figures` 追加：
  - `difference_vs_mean_plot(a_scores, b_scores, a_label, b_label, path=None) -> Figure`

- [ ] **Step 1: 写失败测试**

`tests/test_signatures.py`:

```python
import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.figures import difference_vs_mean_plot
from conv_finre_plus.analysis.metrics_sim import (
    SIGNATURE_DIMENSIONS,
    diagnostic_signature,
    history_gain_pattern,
    signature_agreement,
)


def _scored(utility, momentum, safety, model="m1"):
    return pd.DataFrame({
        "model": [model] * 5,
        "user_id": [f"u{i}" for i in range(5)],
        "EAS_utility": [utility] * 5,
        "EAS_momentum": [momentum] * 5,
        "EAS_safety": [safety] * 5,
    })


def test_signature_dimensions():
    assert SIGNATURE_DIMENSIONS == ("EAS_utility", "EAS_momentum", "EAS_safety")


def test_diagnostic_signature_averages_per_model():
    signature = diagnostic_signature(_scored(0.8, 0.2, 0.5))
    assert signature["m1"]["EAS_utility"] == pytest.approx(0.8)
    assert signature["m1"]["EAS_momentum"] == pytest.approx(0.2)


def test_diagnostic_signature_covers_multiple_models():
    frame = pd.concat([_scored(0.8, 0.2, 0.5, "m1"),
                       _scored(0.2, 0.8, 0.1, "m2")], ignore_index=True)
    signature = diagnostic_signature(frame)
    assert set(signature) == {"m1", "m2"}


def test_signature_agreement_of_identical_profiles_is_perfect():
    signature = diagnostic_signature(_scored(0.8, 0.2, 0.5))
    result = signature_agreement(signature, dict(signature))
    row = result.iloc[0]
    assert row["cosine_similarity"] == pytest.approx(1.0)
    assert row["euclidean_distance"] == pytest.approx(0.0)


def test_signature_agreement_detects_a_different_profile():
    human = diagnostic_signature(_scored(0.8, 0.2, 0.5))
    simulated = diagnostic_signature(_scored(0.2, 0.8, 0.1))
    result = signature_agreement(human, simulated)
    row = result.iloc[0]
    assert row["cosine_similarity"] < 0.9
    assert row["euclidean_distance"] > 0.5
    assert row["delta_EAS_utility"] == pytest.approx(-0.6)


def test_signature_agreement_only_covers_shared_models():
    human = diagnostic_signature(_scored(0.8, 0.2, 0.5, "m1"))
    simulated = diagnostic_signature(_scored(0.8, 0.2, 0.5, "m2"))
    assert len(signature_agreement(human, simulated)) == 0


def test_history_gain_pattern_measures_the_lift_over_the_baseline():
    table = pd.DataFrame({
        "model": ["m1", "m1", "m1"],
        "condition_name": ["market_only", "onboarding_only", "full"],
        "mean": [0.5, 0.6, 0.8],
    })
    pattern = history_gain_pattern(table, baseline_condition="market_only")
    assert pattern["m1"]["onboarding_only"] == pytest.approx(0.1)
    assert pattern["m1"]["full"] == pytest.approx(0.3)
    assert "market_only" not in pattern["m1"]


def test_history_gain_pattern_rejects_a_missing_baseline():
    table = pd.DataFrame({"model": ["m1"], "condition_name": ["full"],
                          "mean": [0.8]})
    with pytest.raises(ValueError, match="baseline condition"):
        history_gain_pattern(table, baseline_condition="market_only")


def test_difference_vs_mean_plot_draws_the_bias_line():
    a = {"m1": 0.9, "m2": 0.7, "m3": 0.5, "m4": 0.3}
    b = {"m1": 0.8, "m2": 0.65, "m3": 0.5, "m4": 0.35}
    fig = difference_vs_mean_plot(a, b, "human", "simulated")
    axis = fig.axes[0]
    assert axis.get_xlabel() and axis.get_ylabel()
    horizontals = [ln for ln in axis.get_lines()
                   if len(set(np.round(ln.get_ydata(), 12))) == 1]
    assert len(horizontals) >= 3        # zero, bias, and two limits of agreement


def test_difference_vs_mean_plot_marks_every_model():
    a = {"m1": 0.9, "m2": 0.7, "m3": 0.5}
    fig = difference_vs_mean_plot(a, dict(a), "human", "simulated")
    assert len(fig.axes[0].collections) >= 1


def test_difference_vs_mean_plot_needs_shared_models():
    with pytest.raises(ValueError, match="at least 2"):
        difference_vs_mean_plot({"m1": 1.0}, {"m2": 1.0}, "a", "b")
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_signatures.py -v
```

Expected: FAIL，`ImportError: cannot import name 'diagnostic_signature'`

- [ ] **Step 3: 扩展 metrics_sim.py**

在 `src/conv_finre_plus/analysis/metrics_sim.py` 末尾追加：

```python
SIGNATURE_DIMENSIONS = ("EAS_utility", "EAS_momentum", "EAS_safety")


def diagnostic_signature(
    scored: "pd.DataFrame",
    dimensions: Sequence[str] = SIGNATURE_DIMENSIONS,
) -> Dict[str, Dict[str, float]]:
    """Each model's characteristic profile across the reference views.

    Two user sources can produce the same overall score while disagreeing about
    *why* a model scores that way; the signature is what makes that visible
    (spec §5.10).
    """
    import pandas as pd  # local import keeps the module importable without pandas

    available = [d for d in dimensions if d in scored.columns]
    grouped = scored.groupby("model")[available].mean()
    return {str(model): {d: float(row[d]) for d in available}
            for model, row in grouped.iterrows()}


def signature_agreement(
    human_signatures: Dict[str, Dict[str, float]],
    sim_signatures: Dict[str, Dict[str, float]],
) -> "pd.DataFrame":
    """Per-model comparison of diagnostic signatures."""
    import pandas as pd

    models = sorted(set(human_signatures) & set(sim_signatures))
    rows = []
    for model in models:
        human = human_signatures[model]
        simulated = sim_signatures[model]
        shared = [d for d in human if d in simulated]
        hv = np.array([human[d] for d in shared], dtype=float)
        sv = np.array([simulated[d] for d in shared], dtype=float)

        denominator = float(np.linalg.norm(hv) * np.linalg.norm(sv))
        cosine = float(np.dot(hv, sv) / denominator) if denominator > 1e-12 else 0.0

        row = {
            "model": model,
            "cosine_similarity": cosine,
            "euclidean_distance": float(np.linalg.norm(hv - sv)),
            "n_dimensions": float(len(shared)),
        }
        for dimension in shared:
            row[f"delta_{dimension}"] = simulated[dimension] - human[dimension]
        rows.append(row)
    return pd.DataFrame(rows)


def history_gain_pattern(
    ablation_table: "pd.DataFrame",
    baseline_condition: str,
    metric: str = "mean",
) -> Dict[str, Dict[str, float]]:
    """How much each history condition lifts each model above the baseline."""
    if baseline_condition not in set(ablation_table["condition_name"]):
        raise ValueError(
            f"baseline condition {baseline_condition!r} is not in the table")

    out: Dict[str, Dict[str, float]] = {}
    for model, block in ablation_table.groupby("model"):
        indexed = block.set_index("condition_name")[metric]
        if baseline_condition not in indexed.index:
            continue
        base = float(indexed.loc[baseline_condition])
        out[str(model)] = {
            str(condition): float(value) - base
            for condition, value in indexed.items()
            if condition != baseline_condition
        }
    return out
```

同时把 `metrics_sim.py` 顶部的 `_between_user_variance` 改为公开可导入（`simulator_bias.py` 已在使用），保留原名不变即可 —— 无需改动。

- [ ] **Step 4: 扩展 figures.py**

在 `src/conv_finre_plus/analysis/figures.py` 末尾追加：

```python
def difference_vs_mean_plot(
    a_scores: Dict[str, float],
    b_scores: Dict[str, float],
    a_label: str = "A",
    b_label: str = "B",
    path: Optional[str | Path] = None,
) -> Figure:
    """Bland-Altman: does one source compress or inflate scores? (spec §5.10)

    Plotting difference against mean separates a constant offset (bias line
    away from zero) from scale compression (a sloping cloud), which a scatter
    of one score against the other hides.
    """
    models = sorted(set(a_scores) & set(b_scores))
    if len(models) < 2:
        raise ValueError("difference_vs_mean_plot needs at least 2 shared models")

    a = np.array([a_scores[m] for m in models], dtype=float)
    b = np.array([b_scores[m] for m in models], dtype=float)
    means = (a + b) / 2.0
    diffs = a - b

    bias = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1)) if diffs.size > 1 else 0.0

    fig, axis = plt.subplots(figsize=(7.5, 5))
    axis.axhline(0.0, color=ZERO_LINE, linewidth=1, zorder=1)
    axis.axhline(bias, color=colour_for(1), linewidth=_LINEWIDTH,
                 linestyle="--", zorder=2, label=f"bias = {bias:+.4f}")
    for limit in (bias + 1.96 * sd, bias - 1.96 * sd):
        axis.axhline(limit, color=colour_for(1), linewidth=1,
                     linestyle=":", alpha=0.7, zorder=2)

    axis.scatter(means, diffs, s=60, color=colour_for(0), zorder=3)
    for model, x, y in zip(models, means, diffs):
        axis.annotate(model, (x, y), fontsize=8, color=TEXT_SECONDARY,
                      xytext=(4, 4), textcoords="offset points")

    _style(axis, f"Mean of {a_label} and {b_label}", f"{a_label} - {b_label}")
    axis.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig
```

- [ ] **Step 5: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_signatures.py -v
```

Expected: 11 passed

- [ ] **Step 6: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis \
        multi_llm_agent_finre_project/tests/test_signatures.py
git commit -m "feat(cfp): diagnostic signatures and difference-vs-mean plots"
```

---

### Task 6: 接入 RQ 编排与 runner

**Files:**
- Modify: `src/conv_finre_plus/analysis/rq.py`
- Modify: `src/conv_finre_plus/analysis/runner.py`
- Modify: `tests/test_rq.py`
- Modify: `tests/test_analysis_runner.py`
- Modify: `configs/analysis/rq1_identification.yaml`

**Interfaces:**
- `rq.py` 中 `rq1_preference_recoverability` 追加返回键：`protocol_comparison`、`protocol_label_agreement`、`questionnaire_calibration`、`calibration_bins`、`stabilisation`
- `rq.py` 新增 `rq2_simulator_bias(...)`、`rq3_dialogue_statistics(...)`、`rq5_counterfactual(...)` 三个入口，签名与既有 RQ 函数一致
- `runner.py` 的 `KNOWN_RQS` 扩展，RQ1 额外写出 5 张表；`AnalysisRunConfig` 追加 `risk_scores_from_questionnaire: bool = True`

- [ ] **Step 1: 写失败测试**

在 `tests/test_rq.py` 末尾追加：

```python
def test_rq1_includes_the_section_5_5_tables(trajectories):
    tape, trajs = trajectories
    result = rq1_preference_recoverability(tape, trajs)
    for key in ("protocol_comparison", "protocol_label_agreement",
                "stabilisation"):
        assert key in result, key
    assert set(result["protocol_comparison"]["protocol"]) == {
        "prefix_only", "questionnaire_only", "questionnaire_prior", "oracle"}


def test_rq1_calibration_appears_when_risk_scores_are_supplied(trajectories):
    from conv_finre_plus.common.questionnaire import (
        RISK_ITEMS, encode_risk_features, load_questionnaire,
    )

    tape, trajs = trajectories
    encoded = encode_risk_features(load_questionnaire(
        "data/questionnaires/IR Stock Questionaires (Responses).xlsx"))
    risk = {u: {k: float(v) for k, v in encoded.iloc[i].items()}
            for i, u in enumerate(sorted(trajs))}

    result = rq1_preference_recoverability(tape, trajs, risk_scores=risk)
    assert "questionnaire_calibration" in result
    assert "calibration_bins" in result
    assert len(result["questionnaire_calibration"]) == 1
    assert "spearman_aversion" in result["questionnaire_calibration"].columns
```

在 `tests/test_analysis_runner.py` 末尾追加：

```python
def test_rq1_writes_the_section_5_5_tables(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    AnalysisRunner(cfg).run()

    tables = os.path.join(cfg.output_dir, cfg.run_name, "tables")
    for name in ("rq1_protocol_comparison.csv", "rq1_protocol_label_agreement.csv",
                 "rq1_stabilisation.csv", "rq1_questionnaire_calibration.csv"):
        assert os.path.exists(os.path.join(tables, name)), name


def test_rq1_report_states_the_calibration_and_stabilisation(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    AnalysisRunner(cfg).run()
    report = open(os.path.join(cfg.output_dir, cfg.run_name, "report.md")).read()
    assert "questionnaire" in report.lower()
    assert "stabilis" in report.lower() or "stabiliz" in report.lower()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_rq.py tests/test_analysis_runner.py -v
```

Expected: FAIL，缺 `protocol_comparison` 键 / 缺表文件

- [ ] **Step 3: 扩展 rq.py**

**用下面这个完整版本替换 `rq1_preference_recoverability`**（新增 `risk_scores` 参数与 5 张表）：

```python
def rq1_preference_recoverability(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Optional[Dict[str, Tuple[float, float]]] = None,
    risk_scores: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, pd.DataFrame]:
    """How reliably can risk preferences be recovered, how do the four
    estimation protocols compare, do they agree with the questionnaire, and how
    much history is needed before the estimates settle? (spec §5.5)"""
    from .recoverability import (
        cohort_stabilisation,
        protocol_comparison,
        protocol_label_agreement,
        questionnaire_calibration,
        questionnaire_calibration_bins,
    )

    out: Dict[str, pd.DataFrame] = {
        "cohort_constrained": cohort_identification(trajectories, sign="constrained"),
        "cohort_free": cohort_identification(trajectories, sign="free"),
    }

    separation_rows, discriminative_rows = [], []
    for sign in ("constrained", "free"):
        params = {u: fit_map(t, sign=sign) for u, t in trajectories.items()}
        separation_rows.append(
            {"sign": sign, **cross_user_separation(trajectories, params)})
        discriminative_rows.append(
            {"sign": sign, **label_discriminativeness(tape, tape.tickers, params)})
    out["separation"] = pd.DataFrame(separation_rows)
    out["discriminativeness"] = pd.DataFrame(discriminative_rows)

    resolved_priors = priors or {u: (0.0, 0.0) for u in trajectories}

    convergence = []
    for user, trajectory in trajectories.items():
        frame = prefix_convergence(
            trajectory, sign="free", prior=resolved_priors.get(user, (0.0, 0.0)))
        frame["user"] = user
        convergence.append(frame)
    out["convergence"] = pd.concat(convergence, ignore_index=True)

    out["protocol_comparison"] = protocol_comparison(
        tape, trajectories, resolved_priors)
    out["protocol_label_agreement"] = protocol_label_agreement(
        tape, trajectories, resolved_priors)
    out["stabilisation"] = cohort_stabilisation(
        tape, trajectories, resolved_priors)

    if risk_scores:
        fitted = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
        out["questionnaire_calibration"] = pd.DataFrame(
            [questionnaire_calibration(risk_scores, fitted)])
        out["calibration_bins"] = questionnaire_calibration_bins(
            risk_scores, fitted)

    return out
```

并新增三个入口：

```python
def rq2_simulator_bias(
    human_choices_by_user: Dict[str, Sequence[str]],
    sim_choices_by_user: Dict[str, Dict[str, Sequence[str]]],
    ranks_by_step_by_user: Dict[str, Dict[int, Dict[str, List[str]]]],
    covariates: Optional[pd.DataFrame] = None,
    fidelity: Optional[pd.DataFrame] = None,
    metric: str = "choice_accuracy",
) -> Dict[str, pd.DataFrame]:
    """Systematic simulator bias plus error stratification (spec §5.6)."""
    from .simulator_bias import stratified_fidelity, systematic_bias

    out: Dict[str, pd.DataFrame] = {}
    bias_rows = []
    for harness, by_user in sim_choices_by_user.items():
        frame = systematic_bias(human_choices_by_user, by_user,
                                ranks_by_step_by_user)
        frame.insert(0, "harness", harness)
        bias_rows.append(frame)
    out["systematic_bias"] = (pd.concat(bias_rows, ignore_index=True)
                              if bias_rows else pd.DataFrame())

    if covariates is not None and fidelity is not None:
        out["stratified_fidelity"] = stratified_fidelity(
            fidelity, covariates, metric=metric)
    return out


def rq3_dialogue_statistics(
    single_texts_by_id: Dict[str, str],
    multi_texts_by_id: Dict[str, str],
    snapshots_by_id: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Density, diversity and factuality of the two generation arms (§5.7)."""
    from .dialogue_stats import arm_comparison

    return arm_comparison(single_texts_by_id, multi_texts_by_id, snapshots_by_id)


def rq5_counterfactual(
    frames_by_intervention: Dict[str, pd.DataFrame],
    baseline_frame: pd.DataFrame,
    tape: MarketTape,
    k: int = 3,
) -> Dict[str, pd.DataFrame]:
    """Directional consistency of counterfactual interventions (spec §5.9)."""
    from .counterfactual_analysis import directional_consistency, intervention_shift

    shifts, consistency = [], []
    for intervention, frame in frames_by_intervention.items():
        shift = intervention_shift(baseline_frame, frame, tape, k=k)
        shift.insert(0, "intervention", intervention)
        shifts.append(shift)
        consistency.append(directional_consistency(shift, intervention))

    return {
        "shifts": pd.concat(shifts, ignore_index=True) if shifts else pd.DataFrame(),
        "consistency": (pd.concat(consistency, ignore_index=True)
                        if consistency else pd.DataFrame()),
    }
```

- [ ] **Step 4: 扩展 runner.py**

在 RQ1 分支中，把风险特征读进来并传给 `rq1_preference_recoverability`，然后把新表写出、在 report 里加两行摘要：

```python
        if "rq1" in cfg.rqs:
            tape, trajectories = _load_trajectories(cfg)

            risk_scores = None
            if cfg.risk_scores_from_questionnaire:
                from ..common.questionnaire import (
                    encode_risk_features, load_questionnaire,
                )
                encoded = encode_risk_features(
                    load_questionnaire(cfg.questionnaire_path))
                users = sorted(trajectories)
                risk_scores = {
                    user: {k: float(v) for k, v in encoded.iloc[index].items()}
                    for index, user in enumerate(users)
                    if index < len(encoded)
                }

            result = rq1_preference_recoverability(
                tape, trajectories, risk_scores=risk_scores)
            for key, frame in result.items():
                emit_table(frame, f"rq1_{key}", f"RQ1 {key.replace('_', ' ')}")
```

并在 RQ1 的 report 段落末尾追加：

```python
            stabilisation = result["stabilisation"]
            settled = stabilisation["steps_to_rank_stability"].dropna()
            report.append(
                f"- steps until the induced ranking stabilises: "
                + (f"median {int(settled.median())} over {len(settled)}/"
                   f"{len(stabilisation)} users"
                   if len(settled) else "no user stabilised within the horizon")
            )
            if "questionnaire_calibration" in result:
                calibration = result["questionnaire_calibration"].iloc[0]
                report.append(
                    f"- questionnaire vs behavioural aversion: "
                    f"Spearman {calibration['spearman_aversion']:.3f}, "
                    f"calibration slope {calibration['calibration_slope']:.3f}, "
                    f"R² {calibration['r_squared']:.3f}, "
                    f"risk-group agreement {calibration['risk_group_agreement']:.2f}"
                )
            report.append("")
```

在 `common/config.py` 的 `AnalysisRunConfig` 中追加：

```python
    risk_scores_from_questionnaire: bool = True
```

- [ ] **Step 5: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_rq.py tests/test_analysis_runner.py -v
```

Expected: 全部 pass

- [ ] **Step 6: 跑真实 RQ1 并检查产物**

```bash
$CFP_PY -m conv_finre_plus.analysis.cli --config configs/analysis/rq1_identification.yaml
ls results/rq1_identification/tables/
cat results/rq1_identification/report.md
```

Expected: 表数量从 5 张增加到 9 张；report 中出现稳定步数与问卷校准两行。

- [ ] **Step 7: 全量测试与上游回归**

```bash
$CFP_PY -m pytest tests/ -q
$CFP_PY -m multi_llm_finre.cli --config configs/uploaded_data_mock.yaml --limit 1 2>&1 | tail -1
$CFP_PY -m conv_finre_plus.generation.cli --config configs/generation/mock_multi_agent.yaml --limit 1 2>&1 | tail -1
$CFP_PY -m conv_finre_plus.datasets.cli --config configs/datasets/legacy_parity.yaml 2>&1 | tail -1
```

Expected: 全部通过。

- [ ] **Step 8: 更新覆盖度文档并提交**

新建 `docs/proposal_coverage.md`，逐条列出 proposal §5.3–§5.15 的每项要求与其实现位置、状态（已实现 / 等数据），作为后续检查的单一事实来源。

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src multi_llm_agent_finre_project/tests \
        multi_llm_agent_finre_project/configs multi_llm_agent_finre_project/docs
git commit -m "feat(cfp): wire the section 5.5-5.10 analyses into the RQ entry points"
```

---

## 阶段四完成标准

- [ ] `$CFP_PY -m pytest tests/ -q` 全绿
- [ ] 10 项缺失分析全部有实现 + 测试
- [ ] RQ1 在真实 10 用户轨迹上产出 9 张表（原 5 张 + 协议对比、标签一致性、稳定性、问卷校准）
- [ ] `docs/proposal_coverage.md` 逐条列出 proposal §5.3–§5.15 的覆盖状态
- [ ] 上游四个 CLI 均未被破坏

## 仍需等待的

- **§5.12 regime 交互**：需长历史行情数据
- **§5.6 / §5.7 / §5.9 / §5.10 的实际结果**：代码与单元测试完成，需 agentic 轨迹、双臂对话、反事实条件的模型输出
