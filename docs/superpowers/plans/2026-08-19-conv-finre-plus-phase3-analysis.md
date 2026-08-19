# Conv-FinRe+ 阶段三（分析层）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从 lm-evaluation-harness 的 `samples_*.jsonl` 重算 proposal 要求的全部指标，产出 RQ1–RQ6 的分析结果、统计推断与图表。

**Architecture:** 新增 `conv_finre_plus/analysis/`。`loaders` 把 harness 输出解析成长表；`metrics_rec` / `metrics_sim` / `metrics_dialog` / `identification` 各自负责一族指标；`stats` 提供 user-clustered 的不确定性估计；`rq1`–`rq6` 是面向研究问题的编排入口，产出 CSV/LaTeX 表与图。

**Tech Stack:** Python 3.12、numpy 2、scipy 1.16、pandas 3、scikit-learn 1.7、matplotlib 3.10、pytest 9。`statsmodels` 为**可选**依赖（当前环境未装），仅用于 mixed-effects；缺失时降级为 clustered bootstrap 并打印提示。

**Spec:** `docs/superpowers/specs/2026-08-18-conv-finre-plus-design.md`（§7 分析层）

**依赖:** 阶段一、二（分支 `feat/conv-finre-plus-phase1`，已含两阶段）。

## Global Constraints

- `export CFP_PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python`，`export PYTHONPATH=./src`
- 工作目录 `/gpfs/radev/project/lowe/yw937/StockRecommendation/multi_llm_agent_finre_project`
- **全部指标从模型输出的 `final_rank` 重算**，不消费 harness 已算好的字段；harness 字段只用于一致性校验
- 重抽样单位一律是 **user**（跨 regime 分析时是 user-regime block），绝不是单条记录
- 全部随机过程（bootstrap、置换、子采样）由显式 seed 决定，同 seed 同输出
- 无效响应（`perm_valid == 0`）不得静默丢弃：必须在结果中报告有效率，并按预注册规则处理
- 画图前**必须先加载 `dataviz` skill**（Task 9 明确要求）
- 每个 Task 结束提交一次

## 用于打通管线的归档运行（**不是最终结果**）

`/gpfs/radev/home/yw937/inference/FinBen/results/` 下有一次 **2026-02-03 的历史 harness 运行**。
它评的是 2 月发布的 `evaluation/conv_finre_eval_10users.jsonl`，与本工程阶段二产出的数据集无关
（已逐字段核对：harness 里的 `doc` 与那份旧 jsonl 完全相同）。

**这批数据只用于验证分析代码能跑通、口径算得对，绝不用于得出任何关于模型的结论。**
最终结果需要用阶段二的数据集重跑 harness 后再生成。

| 目录 | 条件 | 模型数 | 每模型记录数 |
|---|---|---|---|
| `conv_finre/` | full history | 7（+gpt2 退化样例） | 230 |
| `conv_finre_nohis/` | onboarding only | 7 | 230 |

每条记录含 `doc`（即阶段二产出的完整记录）、`filtered_resps`（模型原始文本）、以及 harness 算的
`json_valid` / `perm_valid` / `uNDCG` / `MRR` / `HR@1` / `HR@3` / `tau_utility` / `tau_momentum` / `tau_safety`。

**harness 的 uNDCG 口径已反推确认**：`gain(t) = n − i`，其中 `i` 是 `t` 在 `utility_rank` 中的 0-indexed 位置，
配 log2 折损。已在 6 条记录上验证 `max_abs_err < 1e-9`。

**该口径高度压缩**（20000 次随机置换实测）：

| gain | 完美 | 随机均值 | 随机 sd | 完全逆序 | 可用区间 |
|---|---|---|---|---|---|
| `legacy_linear`（harness） | 1.000 | 0.834 | 0.066 | 0.668 | 0.332 |
| `exp_k3`（主口径） | 1.000 | 0.723 | 0.098 | 0.521 | 0.479 |
| `exp_k6` | 1.000 | 0.645 | 0.120 | 0.445 | 0.555 |

上表是对 **gain 函数本身**的分析（20000 次随机置换，不涉及任何模型输出），
因此与用哪批评测数据无关。它是 §5.3 要求换用更具判别力口径的定量依据；
`legacy_linear` 保留为对照，以便与既有发布数字衔接。

---

### Task 1: harness 输出加载

**Files:**
- Create: `src/conv_finre_plus/analysis/__init__.py`
- Create: `src/conv_finre_plus/analysis/loaders.py`
- Create: `tests/test_loaders.py`

**Interfaces:**
- Produces:
  - `parse_final_rank(text: str, candidates: list[str]) -> list[str] | None`
  - `SampleRow`（`dataclass`：`model`、`condition_name`、`record_id`、`user_id`、`step`、`final_rank`、`json_valid`、`perm_valid`、`labels`、`condition`、`harness_metrics`）
  - `load_samples(path, model: str, condition_name: str = "") -> list[SampleRow]`
  - `latest_sample_file(directory: str | Path) -> Path`
  - `load_results_tree(root, condition_name, models=None) -> pd.DataFrame`
  - `to_frame(rows: Sequence[SampleRow]) -> pd.DataFrame`

`parse_final_rank` 必须容忍模型输出里的 markdown fence、前后缀文字、单引号；
返回 `None` 表示无法解析或不是候选集的排列（调用方据此置 `perm_valid = 0`）。

`load_results_tree` 在 `root` 下按子目录名当模型名，取每个子目录中**时间戳最新**的 `samples_*.jsonl`。

- [ ] **Step 1: 写失败测试**

`tests/test_loaders.py`:

```python
import json
import os

import pytest

from conv_finre_plus.analysis.loaders import (
    latest_sample_file,
    load_results_tree,
    load_samples,
    parse_final_rank,
    to_frame,
)

CANDS = ["AMZN", "JPM", "LIN", "MMM", "MRK", "PG", "SPG", "TSLA", "VZ", "XOM"]
REAL_ROOT = "/gpfs/radev/home/yw937/inference/FinBen/results/conv_finre"


def test_parse_plain_json():
    text = '{"final_rank": ["AMZN", "JPM", "LIN", "MMM", "MRK", "PG", "SPG", "TSLA", "VZ", "XOM"]}'
    assert parse_final_rank(text, CANDS) == CANDS


def test_parse_strips_markdown_fences():
    text = '```json\n{"final_rank": ' + json.dumps(CANDS) + '}\n```'
    assert parse_final_rank(text, CANDS) == CANDS


def test_parse_tolerates_surrounding_prose():
    text = 'Here is the answer:\n{"final_rank": ' + json.dumps(CANDS) + '}\nHope this helps.'
    assert parse_final_rank(text, CANDS) == CANDS


def test_parse_rejects_a_non_permutation():
    partial = json.dumps(CANDS[:5])
    assert parse_final_rank('{"final_rank": ' + partial + '}', CANDS) is None


def test_parse_rejects_duplicates():
    dup = json.dumps([CANDS[0]] * 10)
    assert parse_final_rank('{"final_rank": ' + dup + '}', CANDS) is None


def test_parse_rejects_unparseable_text():
    assert parse_final_rank("Here is the JSON requested:", CANDS) is None


def test_parse_rejects_empty():
    assert parse_final_rank("", CANDS) is None


@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="harness results not available")
def test_load_real_gpt5_samples():
    path = latest_sample_file(os.path.join(REAL_ROOT, "gpt-5.2"))
    rows = load_samples(path, model="gpt-5.2", condition_name="full")
    assert len(rows) == 230
    row = rows[0]
    assert row.model == "gpt-5.2"
    assert row.user_id == "User_0"
    assert row.step == 1
    assert row.perm_valid is True
    assert sorted(row.final_rank) == sorted(row.labels["utility_rank"])
    assert "uNDCG" in row.harness_metrics


@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="harness results not available")
def test_degenerate_model_is_marked_invalid():
    """gpt2 emits prose, not JSON: it must load with perm_valid False, not crash."""
    path = latest_sample_file(os.path.join(REAL_ROOT, "gpt2"))
    rows = load_samples(path, model="gpt2", condition_name="full")
    assert len(rows) == 230
    assert all(not r.perm_valid for r in rows)
    assert all(r.final_rank is None for r in rows)


@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="harness results not available")
def test_load_results_tree_covers_every_model():
    frame = load_results_tree(REAL_ROOT, condition_name="full")
    assert frame["model"].nunique() >= 7
    assert len(frame) == frame["model"].nunique() * 230
    for column in ("model", "user_id", "step", "final_rank", "perm_valid", "labels"):
        assert column in frame.columns


@pytest.mark.skipif(not os.path.isdir(REAL_ROOT), reason="harness results not available")
def test_model_subset_is_respected():
    frame = load_results_tree(REAL_ROOT, condition_name="full",
                              models=["gpt-5.2", "gpt-4o"])
    assert set(frame["model"]) == {"gpt-5.2", "gpt-4o"}


def test_to_frame_of_an_empty_list_has_the_right_columns():
    frame = to_frame([])
    assert list(frame.columns) == [
        "model", "condition_name", "record_id", "user_id", "step",
        "final_rank", "json_valid", "perm_valid", "labels", "condition",
        "harness_metrics",
    ]
```

- [ ] **Step 2: 运行测试确认失败**

```bash
export CFP_PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python
export PYTHONPATH=./src
$CFP_PY -m pytest tests/test_loaders.py -v
```

Expected: FAIL，`ModuleNotFoundError: No module named 'conv_finre_plus.analysis'`

- [ ] **Step 3: 实现 loaders.py**

```bash
mkdir -p src/conv_finre_plus/analysis
touch src/conv_finre_plus/analysis/__init__.py
```

`src/conv_finre_plus/analysis/loaders.py`:

```python
"""Read lm-evaluation-harness sample files into a tidy frame.

Only `doc` and the model's raw response are consumed. Every metric is
recomputed downstream (spec §7), so the harness's own metric fields are
carried along for consistency checking and nothing else.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

_COLUMNS = [
    "model", "condition_name", "record_id", "user_id", "step",
    "final_rank", "json_valid", "perm_valid", "labels", "condition",
    "harness_metrics",
]

_HARNESS_METRIC_KEYS = (
    "uNDCG", "MRR", "HR@1", "HR@3", "tau_utility", "tau_momentum", "tau_safety",
)


@dataclass
class SampleRow:
    model: str
    condition_name: str
    record_id: str
    user_id: str
    step: int
    final_rank: Optional[List[str]]
    json_valid: bool
    perm_valid: bool
    labels: Dict[str, Any]
    condition: Dict[str, Any]
    harness_metrics: Dict[str, float]


def _strip_fences(text: str) -> str:
    out = (text or "").strip()
    out = re.sub(r"^```(?:json)?\s*", "", out, flags=re.IGNORECASE)
    return re.sub(r"\s*```$", "", out).strip()


def parse_final_rank(text: str, candidates: Sequence[str]) -> Optional[List[str]]:
    """Extract a candidate permutation from a model response, or None."""
    body = _strip_fences(text)
    if not body:
        return None

    obj: Any = None
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", body, re.DOTALL)
        if match:
            try:
                obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                obj = None

    ranking: Optional[List[str]] = None
    if isinstance(obj, dict) and isinstance(obj.get("final_rank"), list):
        ranking = [str(t).strip().upper() for t in obj["final_rank"]]
    elif isinstance(obj, list):
        ranking = [str(t).strip().upper() for t in obj]

    if ranking is None:
        return None
    wanted = [c.upper() for c in candidates]
    if sorted(ranking) != sorted(wanted):
        return None
    return ranking


def load_samples(
    path: str | Path, model: str, condition_name: str = ""
) -> List[SampleRow]:
    rows: List[SampleRow] = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            raw = json.loads(line)
            doc = raw.get("doc", {})
            meta = doc.get("meta", {})
            candidates = meta.get("candidate_tickers", [])
            responses = raw.get("filtered_resps") or [""]
            ranking = parse_final_rank(str(responses[0]), candidates)
            rows.append(
                SampleRow(
                    model=model,
                    condition_name=condition_name,
                    record_id=str(doc.get("id", "")),
                    user_id=str(doc.get("user_id", "")),
                    step=int(doc.get("step", 0)),
                    final_rank=ranking,
                    json_valid=bool(raw.get("json_valid", 0.0)),
                    perm_valid=ranking is not None,
                    labels=doc.get("labels", {}),
                    condition=meta.get("condition", {}),
                    harness_metrics={
                        k: float(raw[k]) for k in _HARNESS_METRIC_KEYS if k in raw
                    },
                )
            )
    return rows


def latest_sample_file(directory: str | Path) -> Path:
    files = sorted(Path(directory).glob("samples_*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no samples_*.jsonl under {directory}")
    return files[-1]


def to_frame(rows: Sequence[SampleRow]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame({c: pd.Series(dtype="object") for c in _COLUMNS})
    return pd.DataFrame([asdict(r) for r in rows])[_COLUMNS]


def load_results_tree(
    root: str | Path,
    condition_name: str,
    models: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    root = Path(root)
    wanted = set(models) if models else None
    collected: List[SampleRow] = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        model = directory.name
        if wanted is not None and model not in wanted:
            continue
        try:
            path = latest_sample_file(directory)
        except FileNotFoundError:
            continue
        collected.extend(load_samples(path, model=model, condition_name=condition_name))
    return to_frame(collected)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_loaders.py -v
```

Expected: 12 passed（若 harness 结果目录不存在，5 条真实数据测试 skip）

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis \
        multi_llm_agent_finre_project/tests/test_loaders.py
git commit -m "feat(cfp): harness sample loader with permutation validation"
```

---

### Task 2: 推荐质量指标

**Files:**
- Create: `src/conv_finre_plus/analysis/metrics_rec.py`
- Create: `tests/test_metrics_rec.py`

**Interfaces:**
- Produces:
  - `GAIN_FUNCTIONS: dict[str, Callable[[list[str], dict | None], dict[str, float]]]`，键为 `legacy_linear`、`exp_k3`、`exp_k6`、`score_minmax`
  - `ndcg(pred, gains) -> float`
  - `undcg(pred, reference_rank, gain="exp_k3", scores=None) -> float`
  - `reciprocal_rank(pred, target) -> float`
  - `hit_at_k(pred, target, k) -> float`
  - `kendall_tau_vs(pred, reference_rank) -> float`
  - `normalized_utility_regret(pred, scores, u_best, u_worst) -> float`
  - `pairwise_utility_accuracy(pred, scores) -> float`
  - `topk_expected_utility(pred, scores, k) -> float`
  - `score_row(row, gain="exp_k3", reference="revealed") -> dict[str, float]`
  - `score_frame(frame, gain="exp_k3", reference="revealed", invalid="zero") -> pd.DataFrame`

`reference` 取 `"revealed"`（RQ4 主表，spec §9-R2）或 `"utility"`。
`invalid` 取 `"zero"`（无效响应记 0 分，预注册默认）或 `"drop"`（剔除，作敏感性）。
两种处理都必须在输出里带上 `perm_valid` 列，便于报告有效率。

- [ ] **Step 1: 写失败测试**

`tests/test_metrics_rec.py`:

```python
import math

import numpy as np
import pytest

from conv_finre_plus.analysis.metrics_rec import (
    GAIN_FUNCTIONS,
    hit_at_k,
    kendall_tau_vs,
    ndcg,
    normalized_utility_regret,
    pairwise_utility_accuracy,
    reciprocal_rank,
    score_row,
    topk_expected_utility,
    undcg,
)

REF = ["A", "B", "C", "D"]
SCORES = {"A": 1.0, "B": 0.5, "C": -0.2, "D": -1.0}


def test_gain_functions_available():
    assert set(GAIN_FUNCTIONS) == {
        "legacy_linear", "exp_k3", "exp_k6", "score_minmax"}


def test_perfect_ranking_scores_one():
    for name in GAIN_FUNCTIONS:
        assert undcg(REF, REF, gain=name, scores=SCORES) == pytest.approx(1.0)


def test_reversed_ranking_scores_below_random_expectation():
    assert undcg(list(reversed(REF)), REF, gain="exp_k3") < 1.0


def test_exponential_gain_is_more_discriminative_than_legacy():
    """The whole point of switching gain functions (spec §5.3)."""
    reversed_rank = list(reversed(REF))
    legacy = undcg(reversed_rank, REF, gain="legacy_linear")
    exp3 = undcg(reversed_rank, REF, gain="exp_k3")
    assert exp3 < legacy


def test_legacy_gain_reproduces_the_harness_formula():
    """gain = n - i with log2 discount, verified against real harness output."""
    n = len(REF)
    gains = {t: n - i for i, t in enumerate(REF)}
    pred = ["C", "A", "D", "B"]
    assert undcg(pred, REF, gain="legacy_linear") == pytest.approx(ndcg(pred, gains))


def test_score_minmax_uses_the_supplied_scores():
    a = undcg(["B", "A", "C", "D"], REF, gain="score_minmax", scores=SCORES)
    assert 0.0 < a < 1.0


def test_score_minmax_requires_scores():
    with pytest.raises(ValueError, match="scores"):
        undcg(REF, REF, gain="score_minmax")


def test_ndcg_of_uniform_gains_is_one():
    assert ndcg(["B", "A"], {"A": 1.0, "B": 1.0}) == pytest.approx(1.0)


def test_reciprocal_rank():
    assert reciprocal_rank(["A", "B", "C"], "A") == pytest.approx(1.0)
    assert reciprocal_rank(["A", "B", "C"], "C") == pytest.approx(1 / 3)
    assert reciprocal_rank(["A", "B"], "Z") == 0.0


def test_hit_at_k():
    assert hit_at_k(["A", "B", "C"], "B", 1) == 0.0
    assert hit_at_k(["A", "B", "C"], "B", 3) == 1.0
    assert hit_at_k(["A", "B", "C"], "Z", 3) == 0.0


def test_kendall_tau_of_identical_rankings_is_one():
    assert kendall_tau_vs(REF, REF) == pytest.approx(1.0)


def test_kendall_tau_of_reversed_rankings_is_minus_one():
    assert kendall_tau_vs(list(reversed(REF)), REF) == pytest.approx(-1.0)


def test_normalized_utility_regret_is_zero_for_the_best_pick():
    nur = normalized_utility_regret(REF, SCORES, u_best=1.0, u_worst=-1.0)
    assert nur == pytest.approx(0.0)


def test_normalized_utility_regret_is_one_for_the_worst_pick():
    nur = normalized_utility_regret(["D", "A", "B", "C"], SCORES,
                                    u_best=1.0, u_worst=-1.0)
    assert nur == pytest.approx(1.0)


def test_normalized_utility_regret_is_bounded():
    for pred in (REF, list(reversed(REF)), ["B", "D", "A", "C"]):
        nur = normalized_utility_regret(pred, SCORES, 1.0, -1.0)
        assert 0.0 <= nur <= 1.0


def test_pairwise_utility_accuracy_of_a_perfect_ranking_is_one():
    assert pairwise_utility_accuracy(REF, SCORES) == pytest.approx(1.0)


def test_pairwise_utility_accuracy_of_a_reversed_ranking_is_zero():
    assert pairwise_utility_accuracy(list(reversed(REF)), SCORES) == pytest.approx(0.0)


def test_topk_expected_utility_averages_the_top_k():
    assert topk_expected_utility(REF, SCORES, 1) == pytest.approx(1.0)
    assert topk_expected_utility(REF, SCORES, 2) == pytest.approx(0.75)


def test_score_row_produces_every_metric():
    row = {
        "final_rank": REF,
        "perm_valid": True,
        "labels": {
            "revealed_rank": REF,
            "utility_rank": REF,
            "momentum_rank": ["B", "A", "C", "D"],
            "safety_rank": ["D", "C", "B", "A"],
            "user_choice": "B",
            "revealed_scores": SCORES,
            "utility_scores": SCORES,
            "u_best": 1.0,
            "u_worst": -1.0,
        },
    }
    scored = score_row(row)
    for key in ("uNDCG", "MRR", "HR@1", "HR@3", "EAS_utility", "EAS_momentum",
                "EAS_safety", "NUR", "PUA", "TopK_EU@1", "TopK_EU@3"):
        assert key in scored, key
    assert scored["uNDCG"] == pytest.approx(1.0)
    assert scored["MRR"] == pytest.approx(0.5)


def test_score_row_of_an_invalid_response_is_all_zero():
    row = {"final_rank": None, "perm_valid": False,
           "labels": {"revealed_rank": REF, "user_choice": "A",
                      "revealed_scores": SCORES, "u_best": 1.0, "u_worst": -1.0}}
    scored = score_row(row)
    assert scored["uNDCG"] == 0.0
    assert scored["NUR"] == 1.0        # worst possible regret, not zero
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_metrics_rec.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 metrics_rec.py**

`src/conv_finre_plus/analysis/metrics_rec.py`:

```python
"""Recommendation quality metrics, recomputed from the model's final_rank.

Gain functions (spec §5.3, §9-R3). The harness historically used a linear
gain derived from rank position; measured against 20k random permutations of
10 items it leaves only a 0.33-wide usable band (random scores 0.834), so the
exponential variant is the primary and the linear one is kept for comparison.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd


def _positional_utility(reference_rank: Sequence[str]) -> Dict[str, float]:
    """Min-max normalised utility implied by a reference ranking."""
    n = len(reference_rank)
    if n <= 1:
        return {t: 1.0 for t in reference_rank}
    return {t: (n - 1 - i) / (n - 1) for i, t in enumerate(reference_rank)}


def _gain_legacy_linear(
    reference_rank: Sequence[str], scores: Optional[Dict[str, float]] = None
) -> Dict[str, float]:
    n = len(reference_rank)
    return {t: float(n - i) for i, t in enumerate(reference_rank)}


def _gain_exponential(k: float) -> Callable[..., Dict[str, float]]:
    def build(
        reference_rank: Sequence[str], scores: Optional[Dict[str, float]] = None
    ) -> Dict[str, float]:
        tilde = _positional_utility(reference_rank)
        return {t: float(2.0 ** (k * v) - 1.0) for t, v in tilde.items()}

    return build


def _gain_score_minmax(
    reference_rank: Sequence[str], scores: Optional[Dict[str, float]] = None
) -> Dict[str, float]:
    if not scores:
        raise ValueError("gain='score_minmax' requires per-ticker scores")
    values = np.array([scores[t] for t in reference_rank], dtype=float)
    lo, hi = float(values.min()), float(values.max())
    span = hi - lo
    if span < 1e-12:
        return {t: 1.0 for t in reference_rank}
    return {t: float(2.0 ** (3.0 * (scores[t] - lo) / span) - 1.0)
            for t in reference_rank}


GAIN_FUNCTIONS: Dict[str, Callable[..., Dict[str, float]]] = {
    "legacy_linear": _gain_legacy_linear,
    "exp_k3": _gain_exponential(3.0),
    "exp_k6": _gain_exponential(6.0),
    "score_minmax": _gain_score_minmax,
}


def ndcg(pred: Sequence[str], gains: Dict[str, float]) -> float:
    dcg = sum(gains.get(t, 0.0) / math.log2(i + 2) for i, t in enumerate(pred))
    ideal = sorted(gains.values(), reverse=True)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return float(dcg / idcg) if idcg > 0 else 0.0


def undcg(
    pred: Sequence[str],
    reference_rank: Sequence[str],
    gain: str = "exp_k3",
    scores: Optional[Dict[str, float]] = None,
) -> float:
    if gain not in GAIN_FUNCTIONS:
        raise ValueError(f"unknown gain {gain!r}; expected {sorted(GAIN_FUNCTIONS)}")
    return ndcg(pred, GAIN_FUNCTIONS[gain](reference_rank, scores))


def reciprocal_rank(pred: Sequence[str], target: str) -> float:
    for index, ticker in enumerate(pred):
        if ticker == target:
            return 1.0 / (index + 1)
    return 0.0


def hit_at_k(pred: Sequence[str], target: str, k: int) -> float:
    return 1.0 if target in list(pred)[:k] else 0.0


def kendall_tau_vs(pred: Sequence[str], reference_rank: Sequence[str]) -> float:
    from scipy.stats import kendalltau

    position = {t: i for i, t in enumerate(reference_rank)}
    if any(t not in position for t in pred):
        return 0.0
    value = kendalltau(list(range(len(pred))), [position[t] for t in pred]).correlation
    return float(value) if value == value else 0.0     # NaN guard


def normalized_utility_regret(
    pred: Sequence[str],
    scores: Dict[str, float],
    u_best: float,
    u_worst: float,
    epsilon: float = 1e-9,
) -> float:
    if not pred:
        return 1.0
    top = scores.get(pred[0], u_worst)
    return float((u_best - top) / (u_best - u_worst + epsilon))


def pairwise_utility_accuracy(
    pred: Sequence[str], scores: Dict[str, float]
) -> float:
    position = {t: i for i, t in enumerate(pred)}
    correct = total = 0
    for a, b in combinations(scores, 2):
        if a not in position or b not in position:
            continue
        if scores[a] == scores[b]:
            continue
        total += 1
        higher_first = (scores[a] > scores[b]) == (position[a] < position[b])
        correct += int(higher_first)
    return float(correct / total) if total else 0.0


def topk_expected_utility(
    pred: Sequence[str], scores: Dict[str, float], k: int
) -> float:
    chosen = [scores.get(t, 0.0) for t in list(pred)[:k]]
    return float(np.mean(chosen)) if chosen else 0.0


_METRIC_KEYS = (
    "uNDCG", "MRR", "HR@1", "HR@3",
    "EAS_utility", "EAS_momentum", "EAS_safety",
    "NUR", "PUA", "TopK_EU@1", "TopK_EU@3",
)


def score_row(
    row: Dict[str, Any], gain: str = "exp_k3", reference: str = "revealed"
) -> Dict[str, float]:
    """Score one record. An invalid response scores 0 on every gain-style
    metric and the worst possible regret -- silently dropping it would flatter
    models that fail to follow the output format."""
    labels = row.get("labels", {})
    rank_key = f"{reference}_rank"
    score_key = f"{reference}_scores"
    reference_rank = labels.get(rank_key) or labels.get("utility_rank") or []
    scores = labels.get(score_key) or labels.get("utility_scores") or {}

    if not row.get("perm_valid") or not row.get("final_rank"):
        out = {k: 0.0 for k in _METRIC_KEYS}
        out["NUR"] = 1.0
        return out

    pred = list(row["final_rank"])
    return {
        "uNDCG": undcg(pred, reference_rank, gain=gain, scores=scores),
        "MRR": reciprocal_rank(pred, labels.get("user_choice", "")),
        "HR@1": hit_at_k(pred, labels.get("user_choice", ""), 1),
        "HR@3": hit_at_k(pred, labels.get("user_choice", ""), 3),
        "EAS_utility": kendall_tau_vs(pred, labels.get("utility_rank") or []),
        "EAS_momentum": kendall_tau_vs(pred, labels.get("momentum_rank") or []),
        "EAS_safety": kendall_tau_vs(pred, labels.get("safety_rank") or []),
        "NUR": normalized_utility_regret(
            pred, scores,
            float(labels.get("u_best", 0.0)), float(labels.get("u_worst", 0.0))),
        "PUA": pairwise_utility_accuracy(pred, scores),
        "TopK_EU@1": topk_expected_utility(pred, scores, 1),
        "TopK_EU@3": topk_expected_utility(pred, scores, 3),
    }


def score_frame(
    frame: pd.DataFrame,
    gain: str = "exp_k3",
    reference: str = "revealed",
    invalid: str = "zero",
) -> pd.DataFrame:
    if invalid not in {"zero", "drop"}:
        raise ValueError(f"unknown invalid policy {invalid!r}")
    working = frame[frame["perm_valid"]] if invalid == "drop" else frame
    scored = pd.DataFrame(
        [score_row(r, gain=gain, reference=reference)
         for r in working.to_dict("records")],
        index=working.index,
    )
    keep = ["model", "condition_name", "user_id", "step", "record_id", "perm_valid"]
    return pd.concat([working[keep], scored], axis=1)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_metrics_rec.py -v
```

Expected: 20 passed

- [ ] **Step 5: 与 harness 做一致性校验（真实数据）**

```bash
$CFP_PY -c "
from conv_finre_plus.analysis.loaders import load_results_tree
from conv_finre_plus.analysis.metrics_rec import score_frame
import numpy as np
R='/gpfs/radev/home/yw937/inference/FinBen/results/conv_finre'
frame = load_results_tree(R, 'full', models=['gpt-5.2','gpt-4o','deepseek-chat'])
mine = score_frame(frame, gain='legacy_linear', reference='utility')
theirs = frame['harness_metrics'].apply(lambda d: d.get('uNDCG', float('nan')))
diff = (mine['uNDCG'].to_numpy() - theirs.to_numpy())
print('max |mine - harness| under legacy_linear:', np.nanmax(np.abs(diff)))
"
```

Expected: 差值 < 1e-9。**这是与 harness 的口径一致性门禁** —— 用归档运行验证重算路径正确，
之后换用 `exp_k3` 的差异才能归因于 gain 函数而非实现 bug。**这一步只看差值，不看模型分数。**

- [ ] **Step 6: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/metrics_rec.py \
        multi_llm_agent_finre_project/tests/test_metrics_rec.py
git commit -m "feat(cfp): recommendation metrics recomputed from final_rank"
```

---

### Task 3: 统计推断

**Files:**
- Create: `src/conv_finre_plus/analysis/stats.py`
- Create: `tests/test_stats.py`

**Interfaces:**
- Produces:
  - `clustered_bootstrap_ci(values, clusters, n_boot=2000, alpha=0.05, seed=0) -> tuple[float, float, float]`（返回 `(mean, lo, hi)`）
  - `paired_permutation_test(a, b, clusters, n_perm=10000, seed=0) -> tuple[float, float]`（返回 `(mean_diff, p_value)`）
  - `benjamini_hochberg(pvalues, alpha=0.05) -> tuple[np.ndarray, np.ndarray]`（返回 `(rejected, qvalues)`）
  - `rank_agreement(a_scores, b_scores) -> dict[str, float]`（Kendall τ + Spearman ρ）
  - `rank_agreement_ci(a_by_user, b_by_user, n_boot=2000, seed=0) -> dict[str, tuple]`
  - `cohens_d(a, b) -> float`
  - `mixed_effects_or_fallback(frame, formula, group_col) -> dict[str, Any]`（`statsmodels` 缺失时降级并在返回值里标 `fallback=True`）

**关键约束**：`clustered_bootstrap_ci` 与 `paired_permutation_test` 都以 **cluster（user）为重抽样单位**，
不是单条记录。置换检验按 cluster 整体翻转符号（sign-flip），这是配对设计的正确做法。

- [ ] **Step 1: 写失败测试**

`tests/test_stats.py`:

```python
import numpy as np
import pytest

from conv_finre_plus.analysis.stats import (
    benjamini_hochberg,
    clustered_bootstrap_ci,
    cohens_d,
    mixed_effects_or_fallback,
    paired_permutation_test,
    rank_agreement,
    rank_agreement_ci,
)


def test_bootstrap_ci_brackets_the_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(0.5, 0.1, 200)
    clusters = np.repeat(np.arange(20), 10)
    mean, lo, hi = clustered_bootstrap_ci(values, clusters, seed=1)
    assert lo < mean < hi
    assert mean == pytest.approx(values.mean())


def test_bootstrap_ci_is_deterministic():
    values = np.linspace(0, 1, 100)
    clusters = np.repeat(np.arange(10), 10)
    assert clustered_bootstrap_ci(values, clusters, seed=3) == \
           clustered_bootstrap_ci(values, clusters, seed=3)


def test_clustered_ci_is_wider_than_naive_when_clusters_are_correlated():
    """The whole reason for clustering: within-user correlation inflates
    the naive interval's confidence."""
    rng = np.random.default_rng(2)
    user_effect = rng.normal(0, 1.0, 20)
    values = np.repeat(user_effect, 10) + rng.normal(0, 0.01, 200)
    clusters = np.repeat(np.arange(20), 10)
    _, lo_c, hi_c = clustered_bootstrap_ci(values, clusters, seed=1)
    _, lo_n, hi_n = clustered_bootstrap_ci(values, np.arange(200), seed=1)
    assert (hi_c - lo_c) > (hi_n - lo_n)


def test_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        clustered_bootstrap_ci([1.0, 2.0], [0], seed=0)


def test_permutation_test_finds_no_effect_when_there_is_none():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 100)
    clusters = np.repeat(np.arange(10), 10)
    diff, p = paired_permutation_test(a, a.copy(), clusters, n_perm=2000, seed=1)
    assert diff == pytest.approx(0.0)
    assert p > 0.5


def test_permutation_test_finds_a_large_effect():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 0.05, 200)
    clusters = np.repeat(np.arange(20), 10)
    b = a + 1.0
    diff, p = paired_permutation_test(a, b, clusters, n_perm=2000, seed=1)
    assert diff == pytest.approx(-1.0, abs=1e-9)
    assert p < 0.01


def test_permutation_test_is_deterministic():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=50), rng.normal(size=50)
    clusters = np.repeat(np.arange(5), 10)
    assert paired_permutation_test(a, b, clusters, n_perm=500, seed=7) == \
           paired_permutation_test(a, b, clusters, n_perm=500, seed=7)


def test_benjamini_hochberg_controls_the_family():
    pvalues = np.array([0.001, 0.01, 0.03, 0.2, 0.9])
    rejected, qvalues = benjamini_hochberg(pvalues, alpha=0.05)
    assert rejected[0] and rejected[1]
    assert not rejected[-1]
    assert np.all(np.diff(np.sort(qvalues)) >= -1e-12)


def test_benjamini_hochberg_rejects_nothing_when_all_are_null():
    rejected, _ = benjamini_hochberg(np.full(10, 0.6), alpha=0.05)
    assert not rejected.any()


def test_rank_agreement_of_identical_orderings_is_one():
    a = {"m1": 0.9, "m2": 0.5, "m3": 0.1}
    result = rank_agreement(a, dict(a))
    assert result["kendall_tau"] == pytest.approx(1.0)
    assert result["spearman_rho"] == pytest.approx(1.0)


def test_rank_agreement_of_reversed_orderings_is_minus_one():
    a = {"m1": 0.9, "m2": 0.5, "m3": 0.1}
    b = {"m1": 0.1, "m2": 0.5, "m3": 0.9}
    assert rank_agreement(a, b)["kendall_tau"] == pytest.approx(-1.0)


def test_rank_agreement_needs_common_models():
    with pytest.raises(ValueError, match="at least 2"):
        rank_agreement({"m1": 1.0}, {"m2": 1.0})


def test_rank_agreement_ci_returns_intervals():
    a = {f"u{i}": {"m1": 0.9 + 0.01 * i, "m2": 0.4, "m3": 0.1} for i in range(10)}
    b = {f"u{i}": {"m1": 0.8, "m2": 0.5, "m3": 0.2} for i in range(10)}
    result = rank_agreement_ci(a, b, n_boot=200, seed=0)
    for key in ("kendall_tau", "spearman_rho"):
        point, lo, hi = result[key]
        assert lo <= point <= hi


def test_cohens_d_of_identical_samples_is_zero():
    x = np.array([1.0, 2.0, 3.0])
    assert cohens_d(x, x) == pytest.approx(0.0)


def test_cohens_d_sign_follows_the_first_argument():
    a, b = np.array([2.0, 3.0, 4.0]), np.array([1.0, 2.0, 3.0])
    assert cohens_d(a, b) > 0


def test_mixed_effects_falls_back_cleanly_without_statsmodels():
    import pandas as pd

    frame = pd.DataFrame({"score": np.linspace(0, 1, 40),
                          "model": ["a", "b"] * 20,
                          "user": np.repeat(np.arange(10), 4)})
    result = mixed_effects_or_fallback(frame, "score ~ model", group_col="user")
    assert "fallback" in result
    if result["fallback"]:
        assert "clustered_ci" in result
        assert "reason" in result
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_stats.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 stats.py**

`src/conv_finre_plus/analysis/stats.py`:

```python
"""Uncertainty estimation with the user as the unit of resampling (spec §5.15).

Longitudinal records are nested inside participants. Treating each decision
step as independent would understate uncertainty, so every routine here
resamples or permutes whole clusters.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd


def _as_arrays(values: Sequence[float], clusters: Sequence[Any]):
    v = np.asarray(values, dtype=float)
    c = np.asarray(clusters)
    if v.shape[0] != c.shape[0]:
        raise ValueError("values and clusters must have the same length")
    if v.size == 0:
        raise ValueError("values must not be empty")
    return v, c


def clustered_bootstrap_ci(
    values: Sequence[float],
    clusters: Sequence[Any],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    v, c = _as_arrays(values, clusters)
    unique = np.unique(c)
    index_by_cluster = {u: np.flatnonzero(c == u) for u in unique}

    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        drawn = rng.choice(unique, size=unique.size, replace=True)
        picked = np.concatenate([index_by_cluster[u] for u in drawn])
        means[b] = v[picked].mean()

    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(v.mean()), float(lo), float(hi)


def paired_permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    clusters: Sequence[Any],
    n_perm: int = 10000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Two-sided sign-flip test. Whole clusters flip together, which is what
    makes the test valid for repeated measures on the same participant."""
    va, c = _as_arrays(a, clusters)
    vb, _ = _as_arrays(b, clusters)
    diff = va - vb

    unique = np.unique(c)
    per_cluster = np.array([diff[c == u].mean() for u in unique])
    observed = float(per_cluster.mean())

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, unique.size))
    null = (signs * per_cluster).mean(axis=1)
    p = float((np.abs(null) >= abs(observed) - 1e-12).mean())
    return observed, p


def benjamini_hochberg(
    pvalues: Sequence[float], alpha: float = 0.05
) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order]

    qs = ranked * n / (np.arange(n) + 1)
    qs = np.minimum.accumulate(qs[::-1])[::-1]
    qs = np.clip(qs, 0.0, 1.0)

    qvalues = np.empty(n, dtype=float)
    qvalues[order] = qs
    return qvalues <= alpha, qvalues


def rank_agreement(
    a_scores: Dict[str, float], b_scores: Dict[str, float]
) -> Dict[str, float]:
    from scipy.stats import kendalltau, spearmanr

    shared = sorted(set(a_scores) & set(b_scores))
    if len(shared) < 2:
        raise ValueError("rank_agreement needs at least 2 shared models")
    x = [a_scores[m] for m in shared]
    y = [b_scores[m] for m in shared]

    tau = kendalltau(x, y).correlation
    rho = spearmanr(x, y).correlation
    return {
        "kendall_tau": float(tau) if tau == tau else 0.0,
        "spearman_rho": float(rho) if rho == rho else 0.0,
        "n_models": float(len(shared)),
    }


def rank_agreement_ci(
    a_by_user: Dict[Any, Dict[str, float]],
    b_by_user: Dict[Any, Dict[str, float]],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, Tuple[float, float, float]]:
    """Bootstrap users, recompute each side's model ranking, compare."""
    users = sorted(set(a_by_user) & set(b_by_user))
    if len(users) < 2:
        raise ValueError("rank_agreement_ci needs at least 2 shared users")

    def aggregate(by_user, chosen):
        totals: Dict[str, list] = {}
        for u in chosen:
            for model, value in by_user[u].items():
                totals.setdefault(model, []).append(value)
        return {m: float(np.mean(v)) for m, v in totals.items()}

    point = rank_agreement(aggregate(a_by_user, users), aggregate(b_by_user, users))

    rng = np.random.default_rng(seed)
    draws = {"kendall_tau": [], "spearman_rho": []}
    for _ in range(n_boot):
        chosen = list(rng.choice(users, size=len(users), replace=True))
        try:
            sample = rank_agreement(
                aggregate(a_by_user, chosen), aggregate(b_by_user, chosen))
        except ValueError:
            continue
        for key in draws:
            draws[key].append(sample[key])

    out: Dict[str, Tuple[float, float, float]] = {}
    for key, values in draws.items():
        array = np.asarray(values, dtype=float)
        lo, hi = (np.quantile(array, [alpha / 2, 1 - alpha / 2])
                  if array.size else (point[key], point[key]))
        out[key] = (point[key], float(lo), float(hi))
    return out


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    nx, ny = x.size, y.size
    if nx < 2 or ny < 2:
        return 0.0
    pooled = ((nx - 1) * x.var(ddof=1) + (ny - 1) * y.var(ddof=1)) / (nx + ny - 2)
    if pooled < 1e-24:
        return 0.0
    return float((x.mean() - y.mean()) / np.sqrt(pooled))


def mixed_effects_or_fallback(
    frame: pd.DataFrame, formula: str, group_col: str
) -> Dict[str, Any]:
    """Mixed-effects model if statsmodels is installed, clustered bootstrap if not.

    statsmodels is an optional dependency: the analysis must still run without it,
    but it must say so rather than silently reporting a different estimator.
    """
    response = formula.split("~")[0].strip()
    try:
        import statsmodels.formula.api as smf
    except ImportError as exc:
        mean, lo, hi = clustered_bootstrap_ci(
            frame[response].to_numpy(), frame[group_col].to_numpy())
        return {
            "fallback": True,
            "reason": f"statsmodels not installed ({exc}); "
                      f"reporting a user-clustered bootstrap CI instead",
            "clustered_ci": {"mean": mean, "lo": lo, "hi": hi},
        }

    model = smf.mixedlm(formula, frame, groups=frame[group_col]).fit()
    return {
        "fallback": False,
        "params": model.params.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "summary": str(model.summary()),
    }
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_stats.py -v
```

Expected: 16 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/stats.py \
        multi_llm_agent_finre_project/tests/test_stats.py
git commit -m "feat(cfp): user-clustered bootstrap, permutation tests and FDR control"
```

---

### Task 4: RQ1 识别性诊断

**Files:**
- Create: `src/conv_finre_plus/analysis/identification.py`
- Create: `tests/test_identification.py`

**Interfaces:**
- Produces:
  - `identification_report(trajectory, sign="constrained") -> dict[str, float]`（`lambda`、`gamma`、`hit_rate`、`nll_fitted`、`nll_zero`、`nll_uniform`、`d_nll`、`lr_pvalue`、`pseudo_r2`、`at_bound`、`degenerate`）
  - `cohort_identification(trajectories, sign="constrained") -> pd.DataFrame`
  - `cross_user_separation(trajectories, params) -> dict[str, float]`（`diagonal_best_rate`、`n_users`）
  - `label_discriminativeness(tape, tickers, params, utility_model="primary") -> dict[str, float]`（`mean_cross_user_tau`、`mean_distinct_top1`）
  - `prefix_convergence(trajectory, sign, prior=(0,0), steps=None) -> pd.DataFrame`（每个前缀长度的 λ/γ、参数变化量、held-out 下一步对数似然）

- [ ] **Step 1: 写失败测试**

`tests/test_identification.py`:

```python
import json
import os

import numpy as np
import pytest

from conv_finre_plus.analysis.identification import (
    cohort_identification,
    cross_user_separation,
    identification_report,
    label_discriminativeness,
    prefix_convergence,
)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory, fit_map

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"


def _selections(fragment):
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if fragment in fn:
            with open(os.path.join(TRAJ_DIR, fn), encoding="utf-8") as f:
                return json.load(f)["selections"]
    raise AssertionError(fragment)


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


def test_report_reproduces_the_spec_findings_for_yan_wang(trajectories):
    report = identification_report(trajectories["Yan Wang"], sign="constrained")
    assert report["lambda"] == pytest.approx(0.2282, abs=0.02)
    assert report["hit_rate"] == pytest.approx(0.5652, abs=0.01)
    assert report["degenerate"] is False


def test_report_flags_the_degenerate_user(trajectories):
    """Zhuohan Xie's constrained MLE sits exactly at the corner (spec §2.2)."""
    report = identification_report(trajectories["Zhuohan Xie"], sign="constrained")
    assert report["degenerate"] is True
    assert report["d_nll"] == pytest.approx(0.0, abs=1e-6)
    assert report["lr_pvalue"] == pytest.approx(1.0, abs=1e-6)
    assert report["pseudo_r2"] < 0


def test_free_sign_rescues_the_degenerate_user(trajectories):
    report = identification_report(trajectories["Zhuohan Xie"], sign="free")
    assert report["degenerate"] is False
    assert report["d_nll"] > 10.0
    assert report["lr_pvalue"] < 0.01


def test_cohort_table_matches_the_spec_degeneracy_count(trajectories):
    frame = cohort_identification(trajectories, sign="constrained")
    assert len(frame) == 10
    assert int(frame["degenerate"].sum()) == 5      # spec §2.2
    free = cohort_identification(trajectories, sign="free")
    assert int(free["degenerate"].sum()) == 0       # spec §2.3


def test_cross_user_separation_improves_under_free_sign(trajectories):
    constrained = {u: fit_map(t, sign="constrained") for u, t in trajectories.items()}
    free = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
    a = cross_user_separation(trajectories, constrained)
    b = cross_user_separation(trajectories, free)
    assert b["diagonal_best_rate"] > a["diagonal_best_rate"]
    assert b["diagonal_best_rate"] == pytest.approx(1.0)


def test_label_discriminativeness_matches_the_spec_numbers(tape, trajectories):
    constrained = {u: fit_map(t, sign="constrained") for u, t in trajectories.items()}
    free = {u: fit_map(t, sign="free") for u, t in trajectories.items()}
    a = label_discriminativeness(tape, tape.tickers, constrained)
    b = label_discriminativeness(tape, tape.tickers, free)
    assert a["mean_cross_user_tau"] == pytest.approx(0.906, abs=0.01)
    assert b["mean_cross_user_tau"] == pytest.approx(0.421, abs=0.01)
    assert a["mean_distinct_top1"] == pytest.approx(1.39, abs=0.05)
    assert b["mean_distinct_top1"] == pytest.approx(2.87, abs=0.05)


def test_prefix_convergence_grows_with_evidence(trajectories):
    frame = prefix_convergence(trajectories["Yan Wang"], sign="free",
                               steps=[1, 5, 10, 23])
    assert list(frame["step"]) == [1, 5, 10, 23]
    assert list(frame["n_evidence"]) == [0, 4, 9, 22]
    for column in ("lambda", "gamma", "param_delta", "heldout_logprob"):
        assert column in frame.columns


def test_prefix_convergence_first_row_has_no_delta(trajectories):
    frame = prefix_convergence(trajectories["Yan Wang"], sign="free", steps=[1, 2, 3])
    assert np.isnan(frame["param_delta"].iloc[0])
    assert not np.isnan(frame["param_delta"].iloc[1])
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_identification.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 identification.py**

`src/conv_finre_plus/analysis/identification.py`:

```python
"""RQ1 preference-recoverability diagnostics (spec §7.3).

These are the checks that produced the spec's §2 findings, made repeatable so
they rerun automatically whenever the data or the utility definition changes.
"""
from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import chi2, kendalltau

from ..common.market import MarketTape
from ..common.preference import (
    ChoiceObservation,
    fit_map,
    hit_rate,
    negative_log_likelihood,
)
from ..common.references import build_reference_views

_BOUND_TOLERANCE = 1e-6


def identification_report(
    trajectory: Sequence[ChoiceObservation],
    sign: str = "constrained",
    precision: float = 0.01,
) -> Dict[str, Any]:
    lam, gam = fit_map(trajectory, precision=precision, sign=sign)

    n_options = len(trajectory[0].feats.gain) if trajectory else 1
    nll_fitted = negative_log_likelihood(trajectory, lam, gam)
    nll_zero = negative_log_likelihood(trajectory, 0.0, 0.0)
    nll_uniform = len(trajectory) * float(np.log(n_options))

    # Likelihood ratio against the risk-neutral null, 2 free parameters.
    unregularised = fit_map(trajectory, precision=0.0, sign=sign)
    d_nll = nll_zero - negative_log_likelihood(trajectory, *unregularised)
    d_nll = max(0.0, d_nll)

    bounds_hit = (
        abs(lam) < _BOUND_TOLERANCE or abs(gam) < _BOUND_TOLERANCE
        or abs(abs(lam) - 20.0) < _BOUND_TOLERANCE
        or abs(abs(gam) - 20.0) < _BOUND_TOLERANCE
    )
    return {
        "lambda": lam,
        "gamma": gam,
        "hit_rate": hit_rate(trajectory, lam, gam),
        "nll_fitted": nll_fitted,
        "nll_zero": nll_zero,
        "nll_uniform": nll_uniform,
        "d_nll": d_nll,
        "lr_pvalue": float(chi2.sf(2 * d_nll, df=2)),
        "pseudo_r2": float(1.0 - nll_fitted / nll_uniform) if nll_uniform else 0.0,
        "at_bound": bool(bounds_hit),
        "degenerate": bool(abs(lam) < _BOUND_TOLERANCE and abs(gam) < _BOUND_TOLERANCE),
        "n_steps": len(trajectory),
    }


def cohort_identification(
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    sign: str = "constrained",
    precision: float = 0.01,
) -> pd.DataFrame:
    rows = []
    for user, trajectory in trajectories.items():
        report = identification_report(trajectory, sign=sign, precision=precision)
        report["user"] = user
        report["sign"] = sign
        rows.append(report)
    frame = pd.DataFrame(rows)
    ordered = ["user", "sign", "lambda", "gamma", "hit_rate", "d_nll",
               "lr_pvalue", "pseudo_r2", "at_bound", "degenerate", "n_steps"]
    return frame[ordered + [c for c in frame.columns if c not in ordered]]


def cross_user_separation(
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    params: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    """Score every user's trajectory under every user's parameters.

    If the parameterisation captures individual differences, each user's own
    parameters should fit their own trajectory best.
    """
    users = sorted(set(trajectories) & set(params))
    diagonal_best = 0
    for user in users:
        values = [negative_log_likelihood(trajectories[user], *params[other])
                  for other in users]
        if users[int(np.argmin(values))] == user:
            diagonal_best += 1
    return {
        "diagonal_best_rate": diagonal_best / len(users) if users else 0.0,
        "n_users": float(len(users)),
        "chance_rate": 1.0 / len(users) if users else 0.0,
    }


def label_discriminativeness(
    tape: MarketTape,
    tickers: List[str],
    params: Dict[str, Tuple[float, float]],
    utility_model: str = "primary",
) -> Dict[str, float]:
    """How different are the utility rankings across users at the same step?

    A mean tau near 1.0 means every user gets essentially the same label, i.e.
    the 'personalised' target carries no personalisation.
    """
    users = sorted(params)
    ranks: Dict[str, List[List[str]]] = {}
    for user in users:
        lam, gam = params[user]
        ranks[user] = [
            build_reference_views(
                tape.snapshot(step), tickers,
                lam_c=lam, gam_c=gam, lam_f=lam, gam_f=gam,
                utility_model=utility_model,
            ).utility_rank
            for step in range(1, tape.n_steps + 1)
        ]

    taus: List[float] = []
    distinct: List[int] = []
    for index in range(tape.n_steps):
        for a, b in combinations(users, 2):
            ra, rb = ranks[a][index], ranks[b][index]
            position = {t: i for i, t in enumerate(rb)}
            value = kendalltau(
                list(range(len(ra))), [position[t] for t in ra]).correlation
            taus.append(float(value) if value == value else 0.0)
        distinct.append(len({ranks[u][index][0] for u in users}))

    return {
        "mean_cross_user_tau": float(np.mean(taus)) if taus else 0.0,
        "mean_distinct_top1": float(np.mean(distinct)) if distinct else 0.0,
        "n_users": float(len(users)),
    }


def prefix_convergence(
    trajectory: Sequence[ChoiceObservation],
    sign: str = "free",
    prior: Tuple[float, float] = (0.0, 0.0),
    precision: float = 0.01,
    steps: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    """Parameter path as behavioural evidence accumulates (spec §5.5)."""
    ordered = sorted(trajectory, key=lambda o: o.step)
    all_steps = [o.step for o in ordered]
    chosen = list(steps) if steps is not None else all_steps

    rows = []
    previous: Optional[Tuple[float, float]] = None
    for step in chosen:
        evidence = [o for o in ordered if o.step < step]
        lam, gam = fit_map(evidence, prior=prior, precision=precision, sign=sign)

        heldout = float("nan")
        current = next((o for o in ordered if o.step == step), None)
        if current is not None:
            from ..common.utility import utility_scores

            u = utility_scores(current.feats, lam, gam)
            u = u - float(np.max(u))
            probs = np.exp(u) / (float(np.sum(np.exp(u))) + 1e-10)
            heldout = float(np.log(probs[current.chosen_idx] + 1e-10))

        delta = (
            float(np.hypot(lam - previous[0], gam - previous[1]))
            if previous is not None else float("nan")
        )
        rows.append({
            "step": step,
            "n_evidence": len(evidence),
            "lambda": lam,
            "gamma": gam,
            "param_delta": delta,
            "heldout_logprob": heldout,
        })
        previous = (lam, gam)
    return pd.DataFrame(rows)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_identification.py -v
```

Expected: 8 passed。这些断言复刻了 spec §2 的全部数字，是「诊断结论可复现」的门禁。

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/identification.py \
        multi_llm_agent_finre_project/tests/test_identification.py
git commit -m "feat(cfp): RQ1 identification diagnostics reproducing the spec findings"
```

---

### Task 5: 模拟器保真度（Table 3 六层）

**Files:**
- Create: `src/conv_finre_plus/analysis/metrics_sim.py`
- Create: `tests/test_metrics_sim.py`

**Interfaces:**
- Produces:
  - `outcome_fidelity(human_choices, sim_choices) -> dict[str, float]`（`choice_accuracy`、`js_divergence`、`n_steps`）
  - `preference_fidelity(human_params, sim_params) -> dict[str, float]`（`lambda_rmse`、`gamma_rmse`、`lambda_mae`、`gamma_mae`、`lambda_spearman`、`gamma_spearman`、`risk_group_agreement`）
  - `temporal_fidelity(human_choices, sim_choices, market_returns) -> dict[str, float]`（`switch_rate_human`、`switch_rate_sim`、`switch_rate_gap`、`drawdown_response_corr`、`dtw_distance`）
  - `diversity_fidelity(human_by_user, sim_by_user) -> dict[str, float]`（`entropy_human`、`entropy_sim`、`entropy_gap`、`between_user_variance_human`、`between_user_variance_sim`、`variance_ratio`）
  - `benchmark_fidelity(human_scores_by_model, sim_scores_by_model) -> dict[str, float]`（Kendall τ、Spearman ρ、`pairwise_winner_agreement`、`effect_size_correlation`）
  - `dtw_distance(a, b) -> float`

- [ ] **Step 1: 写失败测试**

`tests/test_metrics_sim.py`:

```python
import numpy as np
import pytest

from conv_finre_plus.analysis.metrics_sim import (
    benchmark_fidelity,
    diversity_fidelity,
    dtw_distance,
    outcome_fidelity,
    preference_fidelity,
    temporal_fidelity,
)


def test_identical_choices_have_perfect_outcome_fidelity():
    choices = ["A", "B", "A", "C"]
    result = outcome_fidelity(choices, list(choices))
    assert result["choice_accuracy"] == pytest.approx(1.0)
    assert result["js_divergence"] == pytest.approx(0.0, abs=1e-12)


def test_disjoint_choices_have_zero_accuracy_and_max_divergence():
    result = outcome_fidelity(["A", "A", "A"], ["B", "B", "B"])
    assert result["choice_accuracy"] == pytest.approx(0.0)
    assert result["js_divergence"] == pytest.approx(1.0, abs=1e-6)


def test_outcome_fidelity_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        outcome_fidelity(["A"], ["A", "B"])


def test_preference_fidelity_of_identical_parameters_is_perfect():
    params = {"u1": (0.2, 0.1), "u2": (0.5, -0.3), "u3": (1.0, 0.4)}
    result = preference_fidelity(params, dict(params))
    assert result["lambda_rmse"] == pytest.approx(0.0)
    assert result["gamma_rmse"] == pytest.approx(0.0)
    assert result["lambda_spearman"] == pytest.approx(1.0)
    assert result["risk_group_agreement"] == pytest.approx(1.0)


def test_preference_fidelity_detects_a_constant_bias():
    human = {"u1": (0.2, 0.1), "u2": (0.5, 0.2), "u3": (0.8, 0.3)}
    sim = {u: (l + 0.5, g) for u, (l, g) in human.items()}
    result = preference_fidelity(human, sim)
    assert result["lambda_rmse"] == pytest.approx(0.5)
    assert result["lambda_spearman"] == pytest.approx(1.0)   # ordering preserved


def test_preference_fidelity_needs_shared_users():
    with pytest.raises(ValueError, match="at least 2"):
        preference_fidelity({"u1": (0.1, 0.1)}, {"u2": (0.1, 0.1)})


def test_temporal_fidelity_of_identical_trajectories():
    choices = ["A", "A", "B", "B", "C"]
    returns = [0.01, -0.02, 0.03, -0.01, 0.0]
    result = temporal_fidelity(choices, list(choices), returns)
    assert result["switch_rate_gap"] == pytest.approx(0.0)
    assert result["dtw_distance"] == pytest.approx(0.0)


def test_temporal_fidelity_detects_a_stickier_simulator():
    human = ["A", "B", "C", "A", "B"]      # switches every step
    sim = ["A", "A", "A", "A", "A"]        # never switches
    returns = [0.0] * 5
    result = temporal_fidelity(human, sim, returns)
    assert result["switch_rate_human"] == pytest.approx(1.0)
    assert result["switch_rate_sim"] == pytest.approx(0.0)
    assert result["switch_rate_gap"] == pytest.approx(1.0)


def test_dtw_of_identical_sequences_is_zero():
    assert dtw_distance([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == pytest.approx(0.0)


def test_dtw_is_symmetric():
    a, b = [1.0, 3.0, 2.0], [1.0, 2.0, 4.0]
    assert dtw_distance(a, b) == pytest.approx(dtw_distance(b, a))


def test_dtw_tolerates_time_warping():
    straight = dtw_distance([1.0, 2.0, 3.0], [1.0, 1.0, 2.0, 3.0, 3.0])
    assert straight == pytest.approx(0.0)


def test_diversity_fidelity_detects_a_collapsed_simulator():
    """The failure mode the proposal warns about: every synthetic user alike."""
    human = {f"u{i}": ["A", "B", "C"][i % 3:] + ["A"] * i for i in range(1, 4)}
    collapsed = {f"u{i}": ["A", "A", "A"] for i in range(1, 4)}
    result = diversity_fidelity(human, collapsed)
    assert result["entropy_sim"] < result["entropy_human"]
    assert result["variance_ratio"] < 1.0


def test_diversity_fidelity_of_identical_populations():
    population = {"u1": ["A", "B"], "u2": ["B", "C"], "u3": ["C", "A"]}
    result = diversity_fidelity(population, {k: list(v) for k, v in population.items()})
    assert result["entropy_gap"] == pytest.approx(0.0)
    assert result["variance_ratio"] == pytest.approx(1.0)


def test_benchmark_fidelity_of_identical_rankings_is_perfect():
    scores = {"m1": 0.9, "m2": 0.7, "m3": 0.4}
    result = benchmark_fidelity(scores, dict(scores))
    assert result["kendall_tau"] == pytest.approx(1.0)
    assert result["pairwise_winner_agreement"] == pytest.approx(1.0)
    assert result["effect_size_correlation"] == pytest.approx(1.0)


def test_benchmark_fidelity_of_reversed_rankings():
    a = {"m1": 0.9, "m2": 0.7, "m3": 0.4}
    b = {"m1": 0.4, "m2": 0.7, "m3": 0.9}
    result = benchmark_fidelity(a, b)
    assert result["kendall_tau"] == pytest.approx(-1.0)
    assert result["pairwise_winner_agreement"] == pytest.approx(0.0)


def test_benchmark_fidelity_partial_agreement():
    a = {"m1": 0.9, "m2": 0.7, "m3": 0.4}
    b = {"m1": 0.9, "m2": 0.4, "m3": 0.7}     # last two swapped
    result = benchmark_fidelity(a, b)
    assert result["pairwise_winner_agreement"] == pytest.approx(2 / 3)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_metrics_sim.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 metrics_sim.py**

`src/conv_finre_plus/analysis/metrics_sim.py`:

```python
"""Multi-level simulator fidelity (spec Table 3).

No single statistic settles whether a synthetic user substitutes for a real
one, so each level answers a different question and they are reported together.
"""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def _distribution(choices: Sequence[str], support: Sequence[str]) -> np.ndarray:
    counts = Counter(choices)
    total = sum(counts.values()) or 1
    return np.array([counts.get(s, 0) / total for s in support], dtype=float)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Base-2 Jensen-Shannon divergence: 0 identical, 1 disjoint."""
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return float(0.5 * kl(p, m) + 0.5 * kl(q, m))


def outcome_fidelity(
    human_choices: Sequence[str], sim_choices: Sequence[str]
) -> Dict[str, float]:
    if len(human_choices) != len(sim_choices):
        raise ValueError("human and simulated choices must have the same length")
    if not human_choices:
        return {"choice_accuracy": 0.0, "js_divergence": 0.0, "n_steps": 0.0}

    support = sorted(set(human_choices) | set(sim_choices))
    matches = sum(int(a == b) for a, b in zip(human_choices, sim_choices))
    return {
        "choice_accuracy": matches / len(human_choices),
        "js_divergence": _js_divergence(
            _distribution(human_choices, support),
            _distribution(sim_choices, support)),
        "n_steps": float(len(human_choices)),
    }


def _risk_group(lam: float, gam: float) -> str:
    total = lam + gam
    if total <= 0.0:
        return "seeking"
    if total < 0.3:
        return "neutral"
    return "averse"


def preference_fidelity(
    human_params: Dict[str, Tuple[float, float]],
    sim_params: Dict[str, Tuple[float, float]],
) -> Dict[str, float]:
    from scipy.stats import spearmanr

    users = sorted(set(human_params) & set(sim_params))
    if len(users) < 2:
        raise ValueError("preference_fidelity needs at least 2 shared users")

    hl = np.array([human_params[u][0] for u in users], dtype=float)
    hg = np.array([human_params[u][1] for u in users], dtype=float)
    sl = np.array([sim_params[u][0] for u in users], dtype=float)
    sg = np.array([sim_params[u][1] for u in users], dtype=float)

    def rho(a, b):
        value = spearmanr(a, b).correlation
        return float(value) if value == value else 0.0

    agreement = np.mean([
        _risk_group(*human_params[u]) == _risk_group(*sim_params[u]) for u in users
    ])
    return {
        "lambda_rmse": float(np.sqrt(np.mean((hl - sl) ** 2))),
        "gamma_rmse": float(np.sqrt(np.mean((hg - sg) ** 2))),
        "lambda_mae": float(np.mean(np.abs(hl - sl))),
        "gamma_mae": float(np.mean(np.abs(hg - sg))),
        "lambda_spearman": rho(hl, sl),
        "gamma_spearman": rho(hg, sg),
        "risk_group_agreement": float(agreement),
        "n_users": float(len(users)),
    }


def dtw_distance(a: Sequence[float], b: Sequence[float]) -> float:
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n, m = x.size, y.size
    if n == 0 or m == 0:
        return 0.0
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = abs(x[i - 1] - y[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    return float(cost[n, m])


def _switch_rate(choices: Sequence[str]) -> float:
    if len(choices) < 2:
        return 0.0
    return sum(int(a != b) for a, b in zip(choices, choices[1:])) / (len(choices) - 1)


def temporal_fidelity(
    human_choices: Sequence[str],
    sim_choices: Sequence[str],
    market_returns: Sequence[float],
) -> Dict[str, float]:
    if len(human_choices) != len(sim_choices):
        raise ValueError("human and simulated choices must have the same length")

    human_switches = [0.0] + [
        float(a != b) for a, b in zip(human_choices, human_choices[1:])]
    sim_switches = [0.0] + [
        float(a != b) for a, b in zip(sim_choices, sim_choices[1:])]

    corr = 0.0
    returns = np.asarray(market_returns[: len(sim_switches)], dtype=float)
    switches = np.asarray(sim_switches[: returns.size], dtype=float)
    if returns.size >= 2 and returns.std() > 1e-12 and switches.std() > 1e-12:
        corr = float(np.corrcoef(returns, switches)[0, 1])

    return {
        "switch_rate_human": _switch_rate(human_choices),
        "switch_rate_sim": _switch_rate(sim_choices),
        "switch_rate_gap": abs(_switch_rate(human_choices) - _switch_rate(sim_choices)),
        "drawdown_response_corr": corr,
        "dtw_distance": dtw_distance(human_switches, sim_switches),
    }


def _choice_entropy(choices: Sequence[str]) -> float:
    if not choices:
        return 0.0
    counts = np.array(list(Counter(choices).values()), dtype=float)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def _between_user_variance(by_user: Dict[str, Sequence[str]]) -> float:
    """Mean pairwise disagreement rate between users' trajectories."""
    users = sorted(by_user)
    if len(users) < 2:
        return 0.0
    gaps = []
    for a, b in combinations(users, 2):
        pa, pb = by_user[a], by_user[b]
        length = min(len(pa), len(pb))
        if length:
            gaps.append(sum(int(x != y) for x, y in zip(pa[:length], pb[:length]))
                        / length)
    return float(np.mean(gaps)) if gaps else 0.0


def diversity_fidelity(
    human_by_user: Dict[str, Sequence[str]],
    sim_by_user: Dict[str, Sequence[str]],
) -> Dict[str, float]:
    """Does the simulator preserve heterogeneity, or collapse toward one user?"""
    human_entropy = float(np.mean(
        [_choice_entropy(v) for v in human_by_user.values()] or [0.0]))
    sim_entropy = float(np.mean(
        [_choice_entropy(v) for v in sim_by_user.values()] or [0.0]))
    human_var = _between_user_variance(human_by_user)
    sim_var = _between_user_variance(sim_by_user)
    return {
        "entropy_human": human_entropy,
        "entropy_sim": sim_entropy,
        "entropy_gap": human_entropy - sim_entropy,
        "between_user_variance_human": human_var,
        "between_user_variance_sim": sim_var,
        "variance_ratio": (sim_var / human_var) if human_var > 1e-12 else 1.0,
    }


def benchmark_fidelity(
    human_scores_by_model: Dict[str, float],
    sim_scores_by_model: Dict[str, float],
) -> Dict[str, float]:
    """Does synthetic evaluation reach the same scientific conclusions?"""
    from scipy.stats import kendalltau, spearmanr

    models = sorted(set(human_scores_by_model) & set(sim_scores_by_model))
    if len(models) < 2:
        raise ValueError("benchmark_fidelity needs at least 2 shared models")

    x = [human_scores_by_model[m] for m in models]
    y = [sim_scores_by_model[m] for m in models]

    agree = total = 0
    human_gaps, sim_gaps = [], []
    for a, b in combinations(models, 2):
        dh = human_scores_by_model[a] - human_scores_by_model[b]
        ds = sim_scores_by_model[a] - sim_scores_by_model[b]
        human_gaps.append(dh)
        sim_gaps.append(ds)
        if dh == 0 or ds == 0:
            continue
        total += 1
        agree += int((dh > 0) == (ds > 0))

    effect_corr = 0.0
    if len(human_gaps) >= 2:
        hg, sg = np.asarray(human_gaps), np.asarray(sim_gaps)
        if hg.std() > 1e-12 and sg.std() > 1e-12:
            effect_corr = float(np.corrcoef(hg, sg)[0, 1])

    def safe(value):
        return float(value) if value == value else 0.0

    return {
        "kendall_tau": safe(kendalltau(x, y).correlation),
        "spearman_rho": safe(spearmanr(x, y).correlation),
        "pairwise_winner_agreement": (agree / total) if total else 1.0,
        "effect_size_correlation": effect_corr,
        "n_models": float(len(models)),
    }
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_metrics_sim.py -v
```

Expected: 16 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/metrics_sim.py \
        multi_llm_agent_finre_project/tests/test_metrics_sim.py
git commit -m "feat(cfp): six-level simulator fidelity metrics"
```

---

### Task 6: 对话质量、泄露与盲评标注

**Files:**
- Create: `src/conv_finre_plus/analysis/metrics_dialog.py`
- Create: `src/conv_finre_plus/analysis/annotation.py`
- Create: `tests/test_metrics_dialog.py`
- Create: `tests/test_annotation.py`

**Interfaces:**
- `metrics_dialog` 产出：
  - `leakage_scan(text) -> list[str]`
  - `market_factuality(text, snapshot) -> dict[str, float]`（`n_numbers`、`n_supported`、`unsupported_rate`）
  - `action_consistency(user_msg, recorded_choice, candidates) -> float`
  - `profile_faithfulness(text, profile_terms) -> float`
  - `score_conversation(conversation, snapshots) -> dict[str, float]`
- `annotation` 产出：
  - `build_blind_packet(pairs, n_samples=60, seed=0) -> pd.DataFrame`
  - `write_packet(frame, path) -> None`
  - `krippendorff_alpha(ratings) -> float`
  - `icc_two_way(ratings) -> float`
  - `analyse_returned_annotations(frame) -> dict[str, Any]`

`build_blind_packet` 每行一段对话，`arm` 列被打乱且不出现在导出文件里（写到单独的 key 文件）。

- [ ] **Step 1: 写失败测试**

`tests/test_metrics_dialog.py`:

```python
import pytest

from conv_finre_plus.analysis.metrics_dialog import (
    action_consistency,
    leakage_scan,
    market_factuality,
    profile_faithfulness,
)
from conv_finre_plus.common.schemas import SnapshotEntry

CANDS = ["AMZN", "TSLA", "LIN"]


def _snapshot():
    return {
        "AMZN": SnapshotEntry(mu=0.0065, var=0.000136, mdd=0.0082, ret_7d=0.039,
                              vol=0.0117, current_price=230.98,
                              price_trend=[222.31, 230.98]),
        "TSLA": SnapshotEntry(mu=0.0081, var=0.000195, mdd=0.0154, ret_7d=0.049,
                              vol=0.0139, current_price=335.58,
                              price_trend=[319.91, 335.58]),
    }


def test_leakage_scan_finds_forbidden_terms():
    assert "lambda" in leakage_scan("Your lambda is high.")
    assert "z-score" in leakage_scan("The Z-SCORE says so.")


def test_leakage_scan_of_clean_text_is_empty():
    assert leakage_scan("AMZN climbed steadily this week.") == []


def test_market_factuality_accepts_grounded_numbers():
    result = market_factuality("AMZN closed at $230.98 this week.", _snapshot())
    assert result["n_numbers"] >= 1
    assert result["unsupported_rate"] == pytest.approx(0.0)


def test_market_factuality_flags_invented_numbers():
    result = market_factuality("AMZN closed at $999.99 this week.", _snapshot())
    assert result["unsupported_rate"] > 0.0


def test_market_factuality_of_text_without_numbers():
    result = market_factuality("AMZN looks steady.", _snapshot())
    assert result["n_numbers"] == 0
    assert result["unsupported_rate"] == 0.0


def test_action_consistency_rewards_the_recorded_choice():
    assert action_consistency("I'll take AMZN.", "AMZN", CANDS) == pytest.approx(1.0)


def test_action_consistency_punishes_a_different_choice():
    assert action_consistency("I'll take TSLA.", "AMZN", CANDS) == pytest.approx(0.0)


def test_action_consistency_of_an_unnamed_choice():
    assert action_consistency("I need more time.", "AMZN", CANDS) == pytest.approx(0.0)


def test_profile_faithfulness_counts_grounded_terms():
    score = profile_faithfulness("I work in education and rent my home.",
                                 ["education", "rent", "student loans"])
    assert score == pytest.approx(2 / 3)


def test_profile_faithfulness_of_no_terms_is_one():
    assert profile_faithfulness("anything", []) == pytest.approx(1.0)
```

`tests/test_annotation.py`:

```python
import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.annotation import (
    analyse_returned_annotations,
    build_blind_packet,
    icc_two_way,
    krippendorff_alpha,
    write_packet,
)


def _pairs(n=10):
    return [
        {"conversation_id": f"c{i}", "user_id": f"u{i%3}", "step": i,
         "single_agent_text": f"single {i}", "multi_agent_text": f"multi {i}"}
        for i in range(n)
    ]


def test_packet_has_two_rows_per_pair():
    packet = build_blind_packet(_pairs(10), n_samples=5, seed=0)
    assert len(packet) == 10
    assert packet["conversation_id"].nunique() == 5


def test_packet_hides_the_arm_from_the_rater():
    packet = build_blind_packet(_pairs(10), n_samples=5, seed=0)
    assert "arm" not in packet.columns
    assert "blind_id" in packet.columns
    assert packet["blind_id"].is_unique


def test_packet_key_recovers_the_arm():
    packet = build_blind_packet(_pairs(10), n_samples=5, seed=0)
    key = packet.attrs["key"]
    assert set(key["arm"]) == {"single_agent", "multi_agent"}
    assert len(key) == len(packet)


def test_packet_is_deterministic():
    a = build_blind_packet(_pairs(10), n_samples=5, seed=1)
    b = build_blind_packet(_pairs(10), n_samples=5, seed=1)
    pd.testing.assert_frame_equal(a, b)


def test_packet_order_is_shuffled():
    packet = build_blind_packet(_pairs(20), n_samples=20, seed=2)
    arms = packet.attrs["key"].set_index("blind_id").loc[packet["blind_id"], "arm"]
    assert list(arms[:4]) != ["single_agent", "multi_agent"] * 2


def test_packet_caps_at_the_available_pairs():
    assert build_blind_packet(_pairs(3), n_samples=60, seed=0).shape[0] == 6


def test_write_packet_emits_both_files(tmp_path):
    packet = build_blind_packet(_pairs(6), n_samples=3, seed=0)
    write_packet(packet, tmp_path / "packet.csv")
    assert (tmp_path / "packet.csv").exists()
    assert (tmp_path / "packet_key.csv").exists()
    written = pd.read_csv(tmp_path / "packet.csv")
    assert "arm" not in written.columns


def test_krippendorff_alpha_of_perfect_agreement_is_one():
    ratings = np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5]], dtype=float)
    assert krippendorff_alpha(ratings) == pytest.approx(1.0)


def test_krippendorff_alpha_of_no_agreement_is_near_zero_or_below():
    ratings = np.array([[1, 5, 3], [5, 1, 3], [3, 3, 3]], dtype=float)
    assert krippendorff_alpha(ratings) < 0.5


def test_krippendorff_alpha_handles_missing_values():
    ratings = np.array([[1, 1, np.nan], [3, np.nan, 3], [5, 5, 5]], dtype=float)
    assert not np.isnan(krippendorff_alpha(ratings))


def test_icc_of_perfect_agreement_is_one():
    ratings = np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5]], dtype=float)
    assert icc_two_way(ratings) == pytest.approx(1.0, abs=1e-6)


def test_analyse_returned_annotations_reports_agreement_and_the_paired_test():
    rows = []
    for i in range(12):
        for rater in range(3):
            rows.append({"blind_id": f"b{i}", "rater": rater, "user_id": f"u{i%4}",
                         "arm": "multi_agent" if i % 2 else "single_agent",
                         "dimension": "factuality",
                         "score": 4 + (i % 2)})
    result = analyse_returned_annotations(pd.DataFrame(rows))
    assert "factuality" in result
    entry = result["factuality"]
    for key in ("krippendorff_alpha", "icc", "mean_single_agent",
                "mean_multi_agent", "mean_diff", "p_value"):
        assert key in entry
    assert entry["mean_multi_agent"] > entry["mean_single_agent"]
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_metrics_dialog.py tests/test_annotation.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 metrics_dialog.py**

`src/conv_finre_plus/analysis/metrics_dialog.py`:

```python
"""Automatic dialogue grounding and leakage checks (spec §7.7 part 1)."""
from __future__ import annotations

import re
from typing import Dict, List, Sequence

from ..common.schemas import SnapshotEntry
from ..generation.roles import FORBIDDEN_TERMS

_NUMBER = re.compile(r"-?\$?\d+(?:\.\d+)?%?")


def leakage_scan(text: str) -> List[str]:
    lowered = (text or "").lower()
    return [term for term in FORBIDDEN_TERMS if term in lowered]


def _supported_values(snapshot: Dict[str, SnapshotEntry]) -> List[float]:
    values: List[float] = []
    for entry in snapshot.values():
        values.extend([
            entry.current_price, entry.ret_7d * 100.0, entry.vol,
            entry.mdd * 100.0, entry.mu * 100.0,
        ])
        values.extend(entry.price_trend)
    return values


def market_factuality(
    text: str, snapshot: Dict[str, SnapshotEntry], tolerance: float = 0.02
) -> Dict[str, float]:
    """Fraction of numbers in the text with no close match in the snapshot."""
    tokens = _NUMBER.findall(text or "")
    numbers: List[float] = []
    for token in tokens:
        cleaned = token.replace("$", "").replace("%", "")
        try:
            numbers.append(float(cleaned))
        except ValueError:
            continue
    if not numbers:
        return {"n_numbers": 0.0, "n_supported": 0.0, "unsupported_rate": 0.0}

    supported_values = _supported_values(snapshot)
    supported = 0
    for value in numbers:
        if any(abs(value - reference) <= tolerance * max(1.0, abs(reference))
               for reference in supported_values):
            supported += 1
    return {
        "n_numbers": float(len(numbers)),
        "n_supported": float(supported),
        "unsupported_rate": 1.0 - supported / len(numbers),
    }


def action_consistency(
    user_msg: str, recorded_choice: str, candidates: Sequence[str]
) -> float:
    upper = (user_msg or "").upper()
    pattern = r"\b(" + "|".join(re.escape(c.upper()) for c in candidates) + r")\b"
    hits = re.findall(pattern, upper)
    if not hits:
        return 0.0
    return 1.0 if hits[-1] == (recorded_choice or "").upper() else 0.0


def profile_faithfulness(text: str, profile_terms: Sequence[str]) -> float:
    if not profile_terms:
        return 1.0
    lowered = (text or "").lower()
    hits = sum(int(str(term).lower() in lowered) for term in profile_terms)
    return hits / len(profile_terms)


def score_conversation(conversation, snapshots) -> Dict[str, float]:
    """Aggregate the per-turn checks over one canonical conversation."""
    leaks = 0
    unsupported: List[float] = []
    consistency: List[float] = []

    for step in conversation.steps:
        snapshot = snapshots.get(step.step, step.market_snapshot)
        texts = [
            step.advisor_panel.utility_advisor.msg,
            step.advisor_panel.momentum_advisor.msg,
            step.advisor_panel.safety_advisor.msg,
            step.user_turn.msg,
        ]
        for text in texts:
            leaks += len(leakage_scan(text))
            unsupported.append(market_factuality(text, snapshot)["unsupported_rate"])
        consistency.append(
            action_consistency(step.user_turn.msg, step.user_turn.choice,
                               list(step.market_snapshot))
        )

    n = max(1, len(conversation.steps))
    return {
        "leakage_hits": float(leaks),
        "leakage_per_step": leaks / n,
        "unsupported_rate": float(sum(unsupported) / max(1, len(unsupported))),
        "action_consistency": float(sum(consistency) / max(1, len(consistency))),
        "n_steps": float(len(conversation.steps)),
    }
```

- [ ] **Step 4: 实现 annotation.py**

`src/conv_finre_plus/analysis/annotation.py`:

```python
"""Blind annotation packets and inter-rater analysis (spec §4.5, §7.7)."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

RATING_DIMENSIONS = (
    "profile_faithfulness", "market_factuality", "action_consistency",
    "risk_preference_consistency", "cross_turn_coherence", "role_consistency",
    "linguistic_naturalness", "unsupported_information", "hidden_label_leakage",
)


def build_blind_packet(
    pairs: Sequence[Dict[str, Any]], n_samples: int = 60, seed: int = 0
) -> pd.DataFrame:
    """One row per conversation, arm hidden and order shuffled.

    The arm mapping goes to ``result.attrs['key']`` so raters never see it.
    """
    rng = np.random.default_rng(seed)
    chosen = list(pairs)[: max(0, n_samples)]

    rows: List[Dict[str, Any]] = []
    key: List[Dict[str, Any]] = []
    for index, pair in enumerate(chosen):
        for arm, field in (("single_agent", "single_agent_text"),
                           ("multi_agent", "multi_agent_text")):
            blind_id = f"B{index:04d}{'A' if arm == 'single_agent' else 'B'}"
            rows.append({
                "blind_id": blind_id,
                "conversation_id": pair["conversation_id"],
                "user_id": pair.get("user_id", ""),
                "step": pair.get("step", 0),
                "text": pair[field],
            })
            key.append({"blind_id": blind_id,
                        "conversation_id": pair["conversation_id"],
                        "arm": arm})

    frame = pd.DataFrame(rows)
    if not frame.empty:
        order = rng.permutation(len(frame))
        frame = frame.iloc[order].reset_index(drop=True)
    frame.attrs["key"] = pd.DataFrame(key)
    return frame


def write_packet(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=[c for c in ("arm",) if c in frame.columns]).to_csv(
        path, index=False)
    frame.attrs["key"].to_csv(path.with_name(path.stem + "_key.csv"), index=False)


def krippendorff_alpha(ratings: np.ndarray) -> float:
    """Interval-scale alpha. Rows are items, columns are raters; NaN allowed."""
    matrix = np.asarray(ratings, dtype=float)

    observed_pairs: List[float] = []
    for row in matrix:
        values = row[~np.isnan(row)]
        if values.size < 2:
            continue
        for a, b in combinations(values, 2):
            observed_pairs.append((a - b) ** 2)
    if not observed_pairs:
        return float("nan")

    flat = matrix[~np.isnan(matrix)]
    expected_pairs = [(a - b) ** 2 for a, b in combinations(flat, 2)]
    if not expected_pairs:
        return float("nan")

    do = float(np.mean(observed_pairs))
    de = float(np.mean(expected_pairs))
    return 1.0 - do / de if de > 0 else 1.0


def icc_two_way(ratings: np.ndarray) -> float:
    """ICC(2,1): two-way random effects, absolute agreement, single rater."""
    matrix = np.asarray(ratings, dtype=float)
    n, k = matrix.shape
    if n < 2 or k < 2:
        return float("nan")

    grand = np.nanmean(matrix)
    row_means = np.nanmean(matrix, axis=1)
    col_means = np.nanmean(matrix, axis=0)

    ms_rows = k * np.nansum((row_means - grand) ** 2) / (n - 1)
    ms_cols = n * np.nansum((col_means - grand) ** 2) / (k - 1)
    residual = matrix - row_means[:, None] - col_means[None, :] + grand
    ms_error = np.nansum(residual ** 2) / ((n - 1) * (k - 1))

    denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
    if abs(denominator) < 1e-12:
        return float("nan")
    return float((ms_rows - ms_error) / denominator)


def analyse_returned_annotations(frame: pd.DataFrame) -> Dict[str, Any]:
    """Per-dimension agreement plus the paired single-vs-multi comparison."""
    from .stats import paired_permutation_test

    out: Dict[str, Any] = {}
    for dimension, block in frame.groupby("dimension"):
        wide = block.pivot_table(index="blind_id", columns="rater", values="score")
        matrix = wide.to_numpy(dtype=float)

        per_item = block.groupby(["blind_id", "arm", "user_id"])["score"].mean()
        per_item = per_item.reset_index()
        single = per_item[per_item["arm"] == "single_agent"].sort_values("user_id")
        multi = per_item[per_item["arm"] == "multi_agent"].sort_values("user_id")

        length = min(len(single), len(multi))
        if length >= 2:
            diff, p = paired_permutation_test(
                single["score"].to_numpy()[:length],
                multi["score"].to_numpy()[:length],
                single["user_id"].to_numpy()[:length],
                n_perm=5000, seed=0,
            )
        else:
            diff, p = float("nan"), float("nan")

        out[str(dimension)] = {
            "krippendorff_alpha": krippendorff_alpha(matrix),
            "icc": icc_two_way(matrix),
            "mean_single_agent": float(single["score"].mean()) if len(single) else float("nan"),
            "mean_multi_agent": float(multi["score"].mean()) if len(multi) else float("nan"),
            "mean_diff": diff,
            "p_value": p,
            "n_items": float(len(wide)),
            "n_raters": float(wide.shape[1]),
        }
    return out
```

- [ ] **Step 5: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_metrics_dialog.py tests/test_annotation.py -v
```

Expected: 22 passed

- [ ] **Step 6: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/metrics_dialog.py \
        multi_llm_agent_finre_project/src/conv_finre_plus/analysis/annotation.py \
        multi_llm_agent_finre_project/tests/test_metrics_dialog.py \
        multi_llm_agent_finre_project/tests/test_annotation.py
git commit -m "feat(cfp): dialogue grounding checks and blind annotation tooling"
```

---

### Task 7: 闭环组合与样本效率

**Files:**
- Create: `src/conv_finre_plus/analysis/portfolio.py`
- Create: `src/conv_finre_plus/analysis/augmentation.py`
- Create: `tests/test_portfolio.py`
- Create: `tests/test_augmentation.py`

**Interfaces:**
- `portfolio` 产出：
  - `ALLOCATION_POLICIES: dict[str, Callable[[list[str], list[str]], dict[str, float]]]`（`top1`、`rank_weighted`）
  - `simulate_policy(ranks_by_step, returns_by_step, policy="top1") -> dict[str, float]`（`cumulative_return`、`volatility`、`max_drawdown`、`turnover`、`n_steps`）
  - `cumulative_decision_utility(ranks_by_step, scores_by_step, policy="top1") -> float`
- `augmentation` 产出：
  - `model_scores_by_user(scored_frame, metric="uNDCG") -> dict[str, dict[str, float]]`
  - `ranking_from_users(by_user, users) -> dict[str, float]`
  - `augmentation_gain(human_by_user, synth_by_user, h_values, n_synth, n_repeats=200, seed=0) -> pd.DataFrame`

`augmentation_gain` 实现式 (6)：`Gain(h,s,z) = τ(R_{h human + s synth}, R_{all human}) − τ(R_{h human}, R_{all human})`。

- [ ] **Step 1: 写失败测试**

`tests/test_portfolio.py`:

```python
import numpy as np
import pytest

from conv_finre_plus.analysis.portfolio import (
    ALLOCATION_POLICIES,
    cumulative_decision_utility,
    simulate_policy,
)

TICKERS = ["A", "B", "C"]


def test_policies_available():
    assert set(ALLOCATION_POLICIES) == {"top1", "rank_weighted"}


def test_top1_puts_everything_in_the_first_pick():
    weights = ALLOCATION_POLICIES["top1"](["B", "A", "C"], TICKERS)
    assert weights == {"B": 1.0}


def test_rank_weighted_spreads_over_the_top_three():
    weights = ALLOCATION_POLICIES["rank_weighted"](["B", "A", "C"], TICKERS)
    assert set(weights) == {"B", "A", "C"}
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["B"] > weights["A"] > weights["C"]


def test_simulate_policy_compounds_returns():
    ranks = {1: ["A", "B", "C"], 2: ["A", "B", "C"]}
    returns = {1: {"A": 0.10, "B": 0.0, "C": 0.0},
               2: {"A": 0.10, "B": 0.0, "C": 0.0}}
    result = simulate_policy(ranks, returns, policy="top1")
    assert result["cumulative_return"] == pytest.approx(1.10 * 1.10 - 1.0)
    assert result["n_steps"] == 2


def test_simulate_policy_reports_drawdown():
    ranks = {1: ["A"], 2: ["A"], 3: ["A"]}
    returns = {1: {"A": 0.5}, 2: {"A": -0.5}, 3: {"A": 0.1}}
    result = simulate_policy(ranks, returns, policy="top1")
    assert result["max_drawdown"] > 0.4


def test_turnover_is_zero_when_the_pick_never_changes():
    ranks = {1: ["A", "B"], 2: ["A", "B"], 3: ["A", "B"]}
    returns = {s: {"A": 0.0, "B": 0.0} for s in (1, 2, 3)}
    assert simulate_policy(ranks, returns, "top1")["turnover"] == pytest.approx(0.0)


def test_turnover_is_maximal_when_the_pick_always_changes():
    ranks = {1: ["A", "B"], 2: ["B", "A"], 3: ["A", "B"]}
    returns = {s: {"A": 0.0, "B": 0.0} for s in (1, 2, 3)}
    assert simulate_policy(ranks, returns, "top1")["turnover"] == pytest.approx(1.0)


def test_unknown_policy_raises():
    with pytest.raises(ValueError, match="unknown policy"):
        simulate_policy({1: ["A"]}, {1: {"A": 0.0}}, policy="yolo")


def test_cumulative_decision_utility_sums_the_weighted_utility():
    ranks = {1: ["A", "B"], 2: ["B", "A"]}
    scores = {1: {"A": 1.0, "B": 0.0}, 2: {"A": 0.0, "B": 2.0}}
    assert cumulative_decision_utility(ranks, scores, "top1") == pytest.approx(3.0)
```

`tests/test_augmentation.py`:

```python
import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.augmentation import (
    augmentation_gain,
    model_scores_by_user,
    ranking_from_users,
)


def _by_user(n_users=20, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    truth = {"m1": 0.9, "m2": 0.7, "m3": 0.5, "m4": 0.3}
    return {
        f"u{i}": {m: v + rng.normal(0, noise) for m, v in truth.items()}
        for i in range(n_users)
    }


def test_model_scores_by_user_averages_over_steps():
    frame = pd.DataFrame({
        "model": ["m1", "m1", "m2", "m2"],
        "user_id": ["u1", "u1", "u1", "u1"],
        "uNDCG": [0.8, 1.0, 0.4, 0.6],
    })
    result = model_scores_by_user(frame, metric="uNDCG")
    assert result["u1"]["m1"] == pytest.approx(0.9)
    assert result["u1"]["m2"] == pytest.approx(0.5)


def test_ranking_from_users_averages_the_chosen_subset():
    by_user = {"u1": {"m1": 1.0}, "u2": {"m1": 0.0}}
    assert ranking_from_users(by_user, ["u1", "u2"])["m1"] == pytest.approx(0.5)
    assert ranking_from_users(by_user, ["u1"])["m1"] == pytest.approx(1.0)


def test_gain_is_zero_when_synthetic_users_match_the_human_reference():
    human = _by_user(20, noise=0.15, seed=1)
    synthetic = _by_user(20, noise=0.15, seed=2)
    frame = augmentation_gain(human, synthetic, h_values=[5], n_synth=10,
                              n_repeats=40, seed=0)
    assert len(frame) == 1
    assert abs(float(frame["mean_gain"].iloc[0])) < 0.5


def test_biased_synthetic_users_produce_negative_gain():
    """A simulator that inverts the model ordering must show as harmful."""
    human = _by_user(20, noise=0.05, seed=1)
    inverted = {u: {m: -v for m, v in scores.items()} for u, scores in
                _by_user(20, noise=0.05, seed=3).items()}
    frame = augmentation_gain(human, inverted, h_values=[5], n_synth=20,
                              n_repeats=40, seed=0)
    assert float(frame["mean_gain"].iloc[0]) < 0.0


def test_gain_frame_has_one_row_per_h():
    human, synthetic = _by_user(20, 0.1, 1), _by_user(20, 0.1, 2)
    frame = augmentation_gain(human, synthetic, h_values=[5, 10], n_synth=5,
                              n_repeats=20, seed=0)
    assert list(frame["h"]) == [5, 10]
    for column in ("h", "n_synth", "mean_gain", "lo", "hi",
                   "tau_human_only", "tau_augmented"):
        assert column in frame.columns


def test_gain_is_deterministic_given_a_seed():
    human, synthetic = _by_user(20, 0.1, 1), _by_user(20, 0.1, 2)
    a = augmentation_gain(human, synthetic, [5], 5, n_repeats=20, seed=4)
    b = augmentation_gain(human, synthetic, [5], 5, n_repeats=20, seed=4)
    pd.testing.assert_frame_equal(a, b)


def test_h_larger_than_the_cohort_raises():
    human, synthetic = _by_user(5, 0.1, 1), _by_user(5, 0.1, 2)
    with pytest.raises(ValueError, match="exceeds"):
        augmentation_gain(human, synthetic, [50], 5, n_repeats=5, seed=0)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_portfolio.py tests/test_augmentation.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 portfolio.py**

`src/conv_finre_plus/analysis/portfolio.py`:

```python
"""Closed-loop portfolio consequences (spec §5.14).

A ranking is not an allocation policy, so the mapping is fixed in advance and
applied identically to every model and user. Results are a controlled
consequence study, not evidence of deployable investment performance.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Sequence

import numpy as np

_RANK_WEIGHTS = (0.5, 0.3, 0.2)


def _top1(ranking: Sequence[str], candidates: Sequence[str]) -> Dict[str, float]:
    return {ranking[0]: 1.0} if ranking else {}


def _rank_weighted(ranking: Sequence[str], candidates: Sequence[str]) -> Dict[str, float]:
    chosen = list(ranking)[: len(_RANK_WEIGHTS)]
    if not chosen:
        return {}
    weights = _RANK_WEIGHTS[: len(chosen)]
    total = sum(weights)
    return {t: w / total for t, w in zip(chosen, weights)}


ALLOCATION_POLICIES: Dict[str, Callable[[Sequence[str], Sequence[str]], Dict[str, float]]] = {
    "top1": _top1,
    "rank_weighted": _rank_weighted,
}


def _max_drawdown(values: Sequence[float]) -> float:
    array = np.asarray(values, dtype=float)
    if array.size < 2:
        return 0.0
    running_max = np.maximum.accumulate(array)
    return float(np.max((running_max - array) / running_max))


def simulate_policy(
    ranks_by_step: Dict[int, List[str]],
    returns_by_step: Dict[int, Dict[str, float]],
    policy: str = "top1",
) -> Dict[str, float]:
    if policy not in ALLOCATION_POLICIES:
        raise ValueError(
            f"unknown policy {policy!r}; expected one of {sorted(ALLOCATION_POLICIES)}")
    allocate = ALLOCATION_POLICIES[policy]

    steps = sorted(set(ranks_by_step) & set(returns_by_step))
    equity = [1.0]
    step_returns: List[float] = []
    turnovers: List[float] = []
    previous: Dict[str, float] = {}

    for step in steps:
        returns = returns_by_step[step]
        weights = allocate(ranks_by_step[step], list(returns))
        realized = sum(w * returns.get(t, 0.0) for t, w in weights.items())
        step_returns.append(realized)
        equity.append(equity[-1] * (1.0 + realized))

        tickers = set(weights) | set(previous)
        turnovers.append(
            0.5 * sum(abs(weights.get(t, 0.0) - previous.get(t, 0.0)) for t in tickers)
        )
        previous = weights

    return {
        "cumulative_return": float(equity[-1] - 1.0),
        "volatility": float(np.std(step_returns, ddof=1)) if len(step_returns) > 1 else 0.0,
        "max_drawdown": _max_drawdown(equity),
        "turnover": float(np.mean(turnovers[1:])) if len(turnovers) > 1 else 0.0,
        "n_steps": float(len(steps)),
    }


def cumulative_decision_utility(
    ranks_by_step: Dict[int, List[str]],
    scores_by_step: Dict[int, Dict[str, float]],
    policy: str = "top1",
) -> float:
    if policy not in ALLOCATION_POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    allocate = ALLOCATION_POLICIES[policy]
    total = 0.0
    for step in sorted(set(ranks_by_step) & set(scores_by_step)):
        scores = scores_by_step[step]
        weights = allocate(ranks_by_step[step], list(scores))
        total += sum(w * scores.get(t, 0.0) for t, w in weights.items())
    return float(total)
```

- [ ] **Step 4: 实现 augmentation.py**

`src/conv_finre_plus/analysis/augmentation.py`:

```python
"""Synthetic augmentation and evaluation sample efficiency (spec §5.11)."""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from .stats import rank_agreement


def model_scores_by_user(
    scored_frame: pd.DataFrame, metric: str = "uNDCG"
) -> Dict[str, Dict[str, float]]:
    grouped = scored_frame.groupby(["user_id", "model"])[metric].mean()
    out: Dict[str, Dict[str, float]] = {}
    for (user, model), value in grouped.items():
        out.setdefault(str(user), {})[str(model)] = float(value)
    return out


def ranking_from_users(
    by_user: Dict[str, Dict[str, float]], users: Sequence[str]
) -> Dict[str, float]:
    totals: Dict[str, List[float]] = {}
    for user in users:
        for model, value in by_user.get(user, {}).items():
            totals.setdefault(model, []).append(value)
    return {m: float(np.mean(v)) for m, v in totals.items()}


def augmentation_gain(
    human_by_user: Dict[str, Dict[str, float]],
    synth_by_user: Dict[str, Dict[str, float]],
    h_values: Sequence[int],
    n_synth: int,
    n_repeats: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Gain(h, s, z) from spec equation (6).

    Positive gain means synthetic users move the evaluation closer to the
    ranking obtained from the full human cohort; negative means they add bias.
    """
    human_users = sorted(human_by_user)
    synth_users = sorted(synth_by_user)
    reference = ranking_from_users(human_by_user, human_users)

    rows: List[Dict[str, Any]] = []
    for h in h_values:
        if h > len(human_users):
            raise ValueError(
                f"h={h} exceeds the {len(human_users)} available human users")

        rng = np.random.default_rng(seed + h)
        gains, human_taus, augmented_taus = [], [], []
        for _ in range(n_repeats):
            subset = list(rng.choice(human_users, size=h, replace=False))
            human_only = ranking_from_users(human_by_user, subset)

            drawn = list(rng.choice(
                synth_users, size=min(n_synth, len(synth_users)), replace=False))
            merged: Dict[str, List[float]] = {}
            for model, value in human_only.items():
                merged.setdefault(model, []).append(value * h)
            synth_ranking = ranking_from_users(synth_by_user, drawn)
            for model, value in synth_ranking.items():
                merged.setdefault(model, []).append(value * len(drawn))
            denominator = h + len(drawn)
            augmented = {m: sum(v) / denominator for m, v in merged.items()}

            try:
                tau_human = rank_agreement(human_only, reference)["kendall_tau"]
                tau_aug = rank_agreement(augmented, reference)["kendall_tau"]
            except ValueError:
                continue
            human_taus.append(tau_human)
            augmented_taus.append(tau_aug)
            gains.append(tau_aug - tau_human)

        array = np.asarray(gains, dtype=float)
        lo, hi = (np.quantile(array, [alpha / 2, 1 - alpha / 2])
                  if array.size else (float("nan"), float("nan")))
        rows.append({
            "h": h,
            "n_synth": min(n_synth, len(synth_users)),
            "mean_gain": float(array.mean()) if array.size else float("nan"),
            "lo": float(lo),
            "hi": float(hi),
            "tau_human_only": float(np.mean(human_taus)) if human_taus else float("nan"),
            "tau_augmented": float(np.mean(augmented_taus)) if augmented_taus else float("nan"),
            "n_repeats": float(array.size),
        })
    return pd.DataFrame(rows)
```

- [ ] **Step 5: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_portfolio.py tests/test_augmentation.py -v
```

Expected: 16 passed

- [ ] **Step 6: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/portfolio.py \
        multi_llm_agent_finre_project/src/conv_finre_plus/analysis/augmentation.py \
        multi_llm_agent_finre_project/tests/test_portfolio.py \
        multi_llm_agent_finre_project/tests/test_augmentation.py
git commit -m "feat(cfp): closed-loop portfolio policies and augmentation gain curves"
```

---

### Task 8: 表格输出与 RQ 编排

**Files:**
- Create: `src/conv_finre_plus/analysis/tables.py`
- Create: `src/conv_finre_plus/analysis/rq.py`
- Create: `tests/test_tables.py`
- Create: `tests/test_rq.py`

**Interfaces:**
- `tables` 产出：
  - `summarise_by_model(scored, metrics=None, seed=0) -> pd.DataFrame`（含 clustered CI 与有效率）
  - `pairwise_model_tests(scored, metric, alpha=0.05, seed=0) -> pd.DataFrame`（含 BH-FDR 后的 q 值与 Cohen's d）
  - `write_table(frame, path, caption="", label="") -> None`（同时写 CSV 与 LaTeX）
- `rq` 产出：
  - `rq1_preference_recoverability(tape, trajectories, priors=None) -> dict[str, pd.DataFrame]`
  - `rq4_recommender_capability(frames_by_condition, gain="exp_k3", reference="revealed") -> dict[str, pd.DataFrame]`
  - `rq5_history_ablation(frames_by_condition, metric="uNDCG") -> pd.DataFrame`
  - `rq6_synthetic_augmentation(human_scored, synth_scored, h_values, n_synth) -> pd.DataFrame`
  - `robustness_across_conditions(frames_by_variant, baseline_variant, metric="uNDCG") -> pd.DataFrame`（§5.13 效用模型稳健性，也可用于任何单维度扫描）
  - `rq2_simulator_fidelity(...)`、`rq3_generation_arch(...)`：接口与前述保持一致，输入到位后即可运行

- [ ] **Step 1: 写失败测试**

`tests/test_tables.py`:

```python
import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.tables import (
    pairwise_model_tests,
    summarise_by_model,
    write_table,
)


def _scored(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for model, level in (("good", 0.9), ("mid", 0.7), ("bad", 0.4)):
        for user in range(10):
            for step in range(1, 6):
                rows.append({
                    "model": model, "user_id": f"u{user}", "step": step,
                    "perm_valid": True,
                    "uNDCG": level + rng.normal(0, 0.02),
                    "NUR": 1 - level + rng.normal(0, 0.02),
                })
    return pd.DataFrame(rows)


def test_summary_has_one_row_per_model():
    summary = summarise_by_model(_scored(), metrics=["uNDCG", "NUR"])
    assert len(summary) == 3
    assert set(summary["model"]) == {"good", "mid", "bad"}


def test_summary_reports_clustered_intervals():
    summary = summarise_by_model(_scored(), metrics=["uNDCG"])
    for column in ("uNDCG_mean", "uNDCG_lo", "uNDCG_hi", "valid_rate", "n_users"):
        assert column in summary.columns
    row = summary.iloc[0]
    assert row["uNDCG_lo"] <= row["uNDCG_mean"] <= row["uNDCG_hi"]


def test_summary_orders_by_the_first_metric():
    summary = summarise_by_model(_scored(), metrics=["uNDCG"])
    assert list(summary["model"]) == ["good", "mid", "bad"]


def test_summary_reports_the_valid_rate():
    scored = _scored()
    scored.loc[scored.index[:10], "perm_valid"] = False
    summary = summarise_by_model(scored, metrics=["uNDCG"])
    assert summary["valid_rate"].min() < 1.0


def test_pairwise_tests_cover_every_pair():
    result = pairwise_model_tests(_scored(), metric="uNDCG")
    assert len(result) == 3          # 3 models -> 3 pairs
    for column in ("model_a", "model_b", "mean_diff", "p_value",
                   "q_value", "cohens_d", "significant"):
        assert column in result.columns


def test_pairwise_tests_detect_a_real_difference():
    result = pairwise_model_tests(_scored(), metric="uNDCG")
    row = result[(result["model_a"] == "good") & (result["model_b"] == "bad")].iloc[0]
    assert row["p_value"] < 0.05
    assert abs(row["cohens_d"]) > 1.0


def test_q_values_are_at_least_the_p_values():
    result = pairwise_model_tests(_scored(), metric="uNDCG")
    assert (result["q_value"] >= result["p_value"] - 1e-12).all()


def test_write_table_emits_csv_and_latex(tmp_path):
    summary = summarise_by_model(_scored(), metrics=["uNDCG"])
    write_table(summary, tmp_path / "summary.csv", caption="Test", label="tab:test")
    assert (tmp_path / "summary.csv").exists()
    latex = (tmp_path / "summary.tex").read_text()
    assert "\\begin{tabular}" in latex
    assert "tab:test" in latex
```

`tests/test_rq.py`:

```python
import json
import os

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.analysis.loaders import load_results_tree
from conv_finre_plus.analysis.metrics_rec import score_frame
from conv_finre_plus.analysis.rq import (
    robustness_across_conditions,
    rq1_preference_recoverability,
    rq4_recommender_capability,
    rq5_history_ablation,
    rq6_synthetic_augmentation,
)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"
HARNESS = "/gpfs/radev/home/yw937/inference/FinBen/results"

needs_harness = pytest.mark.skipif(
    not os.path.isdir(HARNESS), reason="harness results not available")


@pytest.fixture(scope="module")
def trajectories():
    tape = build_tape_from_raw_json(RAW)
    out = {}
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if fn.startswith("run_summary_"):
            name = fn.rsplit(" - ", 1)[-1].removesuffix(".json")
            with open(os.path.join(TRAJ_DIR, fn), encoding="utf-8") as f:
                out[name] = build_trajectory(
                    tape, json.load(f)["selections"], tape.tickers)
    return tape, out


def test_rq1_produces_every_table(trajectories):
    tape, trajs = trajectories
    result = rq1_preference_recoverability(tape, trajs)
    for key in ("cohort_constrained", "cohort_free", "separation",
                "discriminativeness", "convergence"):
        assert key in result, key
    assert int(result["cohort_constrained"]["degenerate"].sum()) == 5
    assert int(result["cohort_free"]["degenerate"].sum()) == 0


def test_rq1_separation_table_compares_both_signs(trajectories):
    tape, trajs = trajectories
    separation = rq1_preference_recoverability(tape, trajs)["separation"]
    assert set(separation["sign"]) == {"constrained", "free"}
    free_rate = float(separation[separation["sign"] == "free"]
                      ["diagonal_best_rate"].iloc[0])
    assert free_rate == pytest.approx(1.0)


@needs_harness
def test_rq4_on_real_harness_output():
    frame = load_results_tree(os.path.join(HARNESS, "conv_finre"), "full")
    result = rq4_recommender_capability({"full": frame})
    assert "summary" in result and "pairwise" in result
    assert len(result["summary"]) >= 7
    assert result["summary"]["uNDCG_mean"].between(0, 1).all()


@needs_harness
def test_rq4_gain_choice_changes_the_spread():
    """The exponential gain must separate models more than the legacy one."""
    frame = load_results_tree(os.path.join(HARNESS, "conv_finre"), "full")
    legacy = score_frame(frame, gain="legacy_linear", reference="utility")
    exp3 = score_frame(frame, gain="exp_k3", reference="utility")
    spread_legacy = legacy.groupby("model")["uNDCG"].mean().std()
    spread_exp = exp3.groupby("model")["uNDCG"].mean().std()
    assert spread_exp > spread_legacy


@needs_harness
def test_rq5_compares_history_conditions():
    frames = {
        "full": load_results_tree(os.path.join(HARNESS, "conv_finre"), "full"),
        "onboarding_only": load_results_tree(
            os.path.join(HARNESS, "conv_finre_nohis"), "onboarding_only"),
    }
    table = rq5_history_ablation(frames)
    assert set(table["condition_name"]) == {"full", "onboarding_only"}
    for column in ("model", "condition_name", "mean", "lo", "hi"):
        assert column in table.columns


def test_robustness_across_conditions_compares_orderings():
    def frame_for(scale):
        rows = []
        for model, value in (("m1", 0.9), ("m2", 0.6), ("m3", 0.3)):
            for user in range(5):
                rows.append({
                    "model": model, "user_id": f"u{user}", "step": 1,
                    "perm_valid": True, "final_rank": ["A", "B"],
                    "labels": {"utility_rank": ["A", "B"],
                               "revealed_rank": ["A", "B"],
                               "momentum_rank": ["A", "B"],
                               "safety_rank": ["A", "B"],
                               "user_choice": "A",
                               "utility_scores": {"A": value * scale, "B": 0.0},
                               "revealed_scores": {"A": value * scale, "B": 0.0},
                               "u_best": 1.0, "u_worst": 0.0},
                })
        return pd.DataFrame(rows)

    table = robustness_across_conditions(
        {"primary": frame_for(1.0), "vol": frame_for(1.0)}, "primary")
    assert list(table["variant"]) == ["vol"]
    assert float(table["kendall_tau"].iloc[0]) == pytest.approx(1.0)


def test_robustness_rejects_a_missing_baseline():
    with pytest.raises(ValueError, match="baseline variant"):
        robustness_across_conditions({"vol": pd.DataFrame()}, "primary")


def test_rq6_returns_a_gain_curve():
    rng = np.random.default_rng(0)
    truth = {"m1": 0.9, "m2": 0.6, "m3": 0.3}
    def frame_for(seed, shift=0.0):
        r = np.random.default_rng(seed)
        rows = []
        for user in range(20):
            for model, value in truth.items():
                rows.append({"model": model, "user_id": f"u{user}", "step": 1,
                             "perm_valid": True,
                             "uNDCG": value + shift + r.normal(0, 0.1)})
        return pd.DataFrame(rows)

    table = rq6_synthetic_augmentation(frame_for(1), frame_for(2),
                                       h_values=[5, 10], n_synth=10)
    assert list(table["h"]) == [5, 10]
    assert "mean_gain" in table.columns
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_tables.py tests/test_rq.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 tables.py**

`src/conv_finre_plus/analysis/tables.py`:

```python
"""Aggregate scored records into reportable tables (spec §7.6, §7.8)."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from .stats import benjamini_hochberg, clustered_bootstrap_ci, cohens_d, paired_permutation_test

DEFAULT_METRICS = (
    "uNDCG", "MRR", "HR@1", "HR@3", "NUR", "PUA",
    "TopK_EU@1", "TopK_EU@3", "EAS_utility", "EAS_momentum", "EAS_safety",
)


def summarise_by_model(
    scored: pd.DataFrame,
    metrics: Optional[Sequence[str]] = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    chosen = [m for m in (metrics or DEFAULT_METRICS) if m in scored.columns]
    rows: List[dict] = []
    for model, block in scored.groupby("model"):
        row = {
            "model": model,
            "n_records": int(len(block)),
            "n_users": int(block["user_id"].nunique()),
            "valid_rate": float(block["perm_valid"].mean()),
        }
        for metric in chosen:
            mean, lo, hi = clustered_bootstrap_ci(
                block[metric].to_numpy(), block["user_id"].to_numpy(),
                n_boot=n_boot, seed=seed)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_lo"] = lo
            row[f"{metric}_hi"] = hi
        rows.append(row)

    frame = pd.DataFrame(rows)
    if chosen:
        ascending = chosen[0] == "NUR"      # lower is better for regret
        frame = frame.sort_values(f"{chosen[0]}_mean", ascending=ascending)
    return frame.reset_index(drop=True)


def pairwise_model_tests(
    scored: pd.DataFrame,
    metric: str,
    alpha: float = 0.05,
    n_perm: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    per_user = scored.groupby(["model", "user_id"])[metric].mean().unstack("model")
    models = sorted(per_user.columns)

    rows: List[dict] = []
    for a, b in combinations(models, 2):
        block = per_user[[a, b]].dropna()
        if len(block) < 2:
            continue
        diff, p = paired_permutation_test(
            block[a].to_numpy(), block[b].to_numpy(),
            block.index.to_numpy(), n_perm=n_perm, seed=seed)
        rows.append({
            "model_a": a, "model_b": b,
            "mean_a": float(block[a].mean()), "mean_b": float(block[b].mean()),
            "mean_diff": diff, "p_value": p,
            "cohens_d": cohens_d(block[a].to_numpy(), block[b].to_numpy()),
            "n_users": int(len(block)),
        })

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    rejected, qvalues = benjamini_hochberg(frame["p_value"].to_numpy(), alpha=alpha)
    frame["q_value"] = qvalues
    frame["significant"] = rejected
    return frame.sort_values("p_value").reset_index(drop=True)


def write_table(
    frame: pd.DataFrame, path: str | Path, caption: str = "", label: str = ""
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)

    rounded = frame.copy()
    for column in rounded.columns:
        if pd.api.types.is_float_dtype(rounded[column]):
            rounded[column] = rounded[column].round(4)
    body = rounded.to_latex(index=False, escape=True)
    latex = (
        "\\begin{table}[t]\n\\centering\n"
        + (f"\\caption{{{caption}}}\n" if caption else "")
        + (f"\\label{{{label}}}\n" if label else "")
        + body
        + "\\end{table}\n"
    )
    path.with_suffix(".tex").write_text(latex, encoding="utf-8")
```

- [ ] **Step 4: 实现 rq.py**

`src/conv_finre_plus/analysis/rq.py`:

```python
"""Research-question entry points (spec §7.4)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import pandas as pd

from ..common.market import MarketTape
from ..common.preference import ChoiceObservation, fit_map
from .augmentation import augmentation_gain, model_scores_by_user
from .identification import (
    cohort_identification,
    cross_user_separation,
    label_discriminativeness,
    prefix_convergence,
)
from .metrics_rec import score_frame
from .stats import clustered_bootstrap_ci
from .tables import pairwise_model_tests, summarise_by_model


def rq1_preference_recoverability(
    tape: MarketTape,
    trajectories: Dict[str, Sequence[ChoiceObservation]],
    priors: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, pd.DataFrame]:
    """How reliably can risk preferences be recovered, and how much history
    is needed before the estimates stabilise?"""
    out: Dict[str, pd.DataFrame] = {
        "cohort_constrained": cohort_identification(trajectories, sign="constrained"),
        "cohort_free": cohort_identification(trajectories, sign="free"),
    }

    separation_rows, discriminative_rows = [], []
    for sign in ("constrained", "free"):
        params = {u: fit_map(t, sign=sign) for u, t in trajectories.items()}
        separation_rows.append({"sign": sign, **cross_user_separation(trajectories, params)})
        discriminative_rows.append(
            {"sign": sign, **label_discriminativeness(tape, tape.tickers, params)})
    out["separation"] = pd.DataFrame(separation_rows)
    out["discriminativeness"] = pd.DataFrame(discriminative_rows)

    convergence = []
    for user, trajectory in trajectories.items():
        frame = prefix_convergence(
            trajectory, sign="free", prior=(priors or {}).get(user, (0.0, 0.0)))
        frame["user"] = user
        convergence.append(frame)
    out["convergence"] = pd.concat(convergence, ignore_index=True)
    return out


def rq4_recommender_capability(
    frames_by_condition: Dict[str, pd.DataFrame],
    gain: str = "exp_k3",
    reference: str = "revealed",
    metric: str = "uNDCG",
) -> Dict[str, pd.DataFrame]:
    """How do the evaluated LLMs trade off utility alignment, behavioural
    imitation, momentum following and downside sensitivity?"""
    scored = pd.concat(
        [score_frame(f, gain=gain, reference=reference)
         for f in frames_by_condition.values()],
        ignore_index=True,
    )
    return {
        "scored": scored,
        "summary": summarise_by_model(scored),
        "pairwise": pairwise_model_tests(scored, metric=metric),
    }


def rq5_history_ablation(
    frames_by_condition: Dict[str, pd.DataFrame],
    metric: str = "uNDCG",
    gain: str = "exp_k3",
    reference: str = "revealed",
    seed: int = 0,
) -> pd.DataFrame:
    """Do recommenders actually use longitudinal evidence?"""
    rows = []
    for condition, frame in frames_by_condition.items():
        scored = score_frame(frame, gain=gain, reference=reference)
        for model, block in scored.groupby("model"):
            mean, lo, hi = clustered_bootstrap_ci(
                block[metric].to_numpy(), block["user_id"].to_numpy(), seed=seed)
            rows.append({
                "model": model, "condition_name": condition, "metric": metric,
                "mean": mean, "lo": lo, "hi": hi,
                "valid_rate": float(block["perm_valid"].mean()),
                "n_users": int(block["user_id"].nunique()),
            })
    return pd.DataFrame(rows).sort_values(["model", "condition_name"]).reset_index(
        drop=True)


def rq6_synthetic_augmentation(
    human_scored: pd.DataFrame,
    synth_scored: pd.DataFrame,
    h_values: Sequence[int],
    n_synth: int,
    metric: str = "uNDCG",
    n_repeats: int = 200,
    seed: int = 0,
) -> pd.DataFrame:
    """Can synthetic users reduce how much human data a stable conclusion needs?"""
    return augmentation_gain(
        model_scores_by_user(human_scored, metric=metric),
        model_scores_by_user(synth_scored, metric=metric),
        h_values=h_values, n_synth=n_synth, n_repeats=n_repeats, seed=seed,
    )


def rq2_simulator_fidelity(
    human_trajectories: Dict[str, Sequence[str]],
    sim_trajectories: Dict[str, Dict[str, Sequence[str]]],
    human_params: Dict[str, Tuple[float, float]],
    sim_params: Dict[str, Dict[str, Tuple[float, float]]],
    market_returns: Sequence[float],
) -> pd.DataFrame:
    """Table 3 fidelity levels, one row per (harness, user)."""
    from .metrics_sim import diversity_fidelity, outcome_fidelity, temporal_fidelity

    rows = []
    for harness, by_user in sim_trajectories.items():
        for user, sim_choices in by_user.items():
            if user not in human_trajectories:
                continue
            human_choices = human_trajectories[user]
            row = {"harness": harness, "user": user}
            row.update(outcome_fidelity(human_choices, sim_choices))
            row.update(temporal_fidelity(human_choices, sim_choices, market_returns))
            rows.append(row)

        diversity = diversity_fidelity(human_trajectories, by_user)
        for row in rows:
            if row["harness"] == harness:
                row.update(diversity)
    return pd.DataFrame(rows)


def robustness_across_conditions(
    frames_by_variant: Dict[str, pd.DataFrame],
    baseline_variant: str,
    metric: str = "uNDCG",
    gain: str = "exp_k3",
    reference: str = "revealed",
) -> pd.DataFrame:
    """Do the conclusions survive a reasonable change of utility definition?

    Covers spec §5.13 (utility-model robustness) and doubles for any other
    single-dimension sweep: score each variant's dataset, then compare its
    model ordering against the baseline variant's.
    """
    from .metrics_sim import benchmark_fidelity

    scores_by_variant = {
        name: score_frame(frame, gain=gain, reference=reference)
              .groupby("model")[metric].mean().to_dict()
        for name, frame in frames_by_variant.items()
    }
    if baseline_variant not in scores_by_variant:
        raise ValueError(f"baseline variant {baseline_variant!r} not among the inputs")

    rows = []
    for name, scores in scores_by_variant.items():
        if name == baseline_variant:
            continue
        rows.append({
            "variant": name,
            "baseline": baseline_variant,
            **benchmark_fidelity(scores_by_variant[baseline_variant], scores),
        })
    return pd.DataFrame(rows)


def rq3_generation_arch(
    single_agent_frame: pd.DataFrame,
    multi_agent_frame: pd.DataFrame,
    metric: str = "uNDCG",
    gain: str = "exp_k3",
    reference: str = "revealed",
) -> Dict[str, Any]:
    """Does multi-agent synthesis change the relative evaluation of models?"""
    from .metrics_sim import benchmark_fidelity

    single = score_frame(single_agent_frame, gain=gain, reference=reference)
    multi = score_frame(multi_agent_frame, gain=gain, reference=reference)

    single_scores = single.groupby("model")[metric].mean().to_dict()
    multi_scores = multi.groupby("model")[metric].mean().to_dict()
    return {
        "single_summary": summarise_by_model(single),
        "multi_summary": summarise_by_model(multi),
        "ranking_agreement": benchmark_fidelity(single_scores, multi_scores),
    }
```

- [ ] **Step 5: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_tables.py tests/test_rq.py -v
```

Expected: 16 passed（harness 目录缺失时 3 条 skip）

- [ ] **Step 6: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/tables.py \
        multi_llm_agent_finre_project/src/conv_finre_plus/analysis/rq.py \
        multi_llm_agent_finre_project/tests/test_tables.py \
        multi_llm_agent_finre_project/tests/test_rq.py
git commit -m "feat(cfp): reportable tables and RQ1-RQ6 orchestration entry points"
```

---

### Task 9: 图表

**Files:**
- Create: `src/conv_finre_plus/analysis/figures.py`
- Create: `tests/test_figures.py`

**Interfaces:**
- Produces:
  - `learning_curve(scored, metric="uNDCG", title="", path=None) -> Figure`
  - `model_comparison_bars(summary, metric="uNDCG", path=None) -> Figure`
  - `history_ablation_plot(table, path=None) -> Figure`
  - `augmentation_curve(gain_table, path=None) -> Figure`
  - `convergence_plot(convergence, path=None) -> Figure`
  - `save_figure(fig, path) -> None`（同时写 PNG 与 PDF）

- [ ] **Step 1: 确认配色来源**

配色用 dataviz skill 的**默认参考色板，未经改动**（`references/palette.md`）。
该文件已记录其验证结果：相邻配对（折线、柱状 —— 正是本任务的图形）下
CVD ΔE 9.1 light / 8.4 dark（≥8 目标），normal-vision ΔE 19.6 / 19.3（≥15 底线），
两种模式均通过。

**注意**：本机未安装 `node`，因此 `scripts/validate_palette.js` 无法运行。
由于使用的是已记录验证结果的默认色板且未做任何替换，沿用其记录结论；
**若将来换成自有品牌配色，必须先装 node 并重新跑验证器**，不得凭肉眼判断。

浅色模式下 magenta / yellow / aqua 三个槽位对比度低于 3:1，触发 skill 的
"relief rule"：必须同时提供可见直接标签或表格视图。本工程每张图都有同名 CSV 表
（Task 8 的 `write_table`），该条件已满足。

- [ ] **Step 2: 写失败测试**

（测试内容见下方 `tests/test_figures.py`）

- [ ] **Step 3: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_figures.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 4: 实现 figures.py**

`src/conv_finre_plus/analysis/figures.py`:

```python
"""Figures for the Conv-FinRe+ analyses.

Colour follows the dataviz skill's default categorical palette, used unchanged
and assigned in fixed slot order (never cycled). Every figure ships with a
same-named CSV table, which satisfies the relief rule for the low-contrast
slots. Two measures of different scale get two subplots, never two y-axes.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

# dataviz reference palette, light mode, in validated slot order.
PALETTE = [
    "#2a78d6",   # blue
    "#eb6834",   # orange
    "#1baf7a",   # aqua
    "#eda100",   # yellow
    "#e87ba4",   # magenta
    "#008300",   # green
    "#4a3aa7",   # violet
    "#e34948",   # red
]

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID_COLOR = "#c9c8c3"
ZERO_LINE = "#52514e"

_LINEWIDTH = 2.0
_MARKERSIZE = 5.0


def colour_for(index: int) -> str:
    """Fixed-order assignment. A 9th series is a signal to facet, not to cycle."""
    if index >= len(PALETTE):
        raise ValueError(
            f"series {index} exceeds the {len(PALETTE)}-slot palette; "
            "fold the tail into 'Other' or use small multiples"
        )
    return PALETTE[index]


def _style(axis, xlabel: str, ylabel: str, title: str = "") -> None:
    axis.set_xlabel(xlabel, fontsize=11, color=TEXT_PRIMARY)
    axis.set_ylabel(ylabel, fontsize=11, color=TEXT_PRIMARY)
    if title:
        axis.set_title(title, fontsize=12, color=TEXT_PRIMARY)
    axis.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4, color=GRID_COLOR)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=10)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOR)


def save_figure(fig: Figure, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")


def learning_curve(
    scored: pd.DataFrame,
    metric: str = "uNDCG",
    title: str = "",
    path: Optional[str | Path] = None,
) -> Figure:
    """Metric against decision step, one line per model, clustered SE bars."""
    fig, axis = plt.subplots(figsize=(8.5, 5))
    for index, (model, block) in enumerate(scored.groupby("model", sort=True)):
        per_step = block.groupby("step")[metric].agg(["mean", "std", "count"])
        se = per_step["std"] / np.sqrt(per_step["count"].clip(lower=1))
        axis.errorbar(
            per_step.index, per_step["mean"], yerr=se.fillna(0.0),
            marker="o", markersize=_MARKERSIZE, linewidth=_LINEWIDTH,
            elinewidth=1, capsize=3, color=colour_for(index), label=str(model),
        )
    _style(axis, "Decision step $t$", f"Mean {metric}", title)
    axis.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def model_comparison_bars(
    summary: pd.DataFrame,
    metric: str = "uNDCG",
    path: Optional[str | Path] = None,
) -> Figure:
    """Horizontal bars with the clustered interval drawn as the error bar."""
    frame = summary.sort_values(f"{metric}_mean")
    fig, axis = plt.subplots(figsize=(8, 0.5 * len(frame) + 2))

    positions = np.arange(len(frame))
    means = frame[f"{metric}_mean"].to_numpy()
    lows = means - frame[f"{metric}_lo"].to_numpy()
    highs = frame[f"{metric}_hi"].to_numpy() - means

    axis.barh(
        positions, means, height=0.6,
        color=[colour_for(i % len(PALETTE)) for i in range(len(frame))],
        xerr=np.vstack([lows, highs]),
        error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 3},
    )
    axis.set_yticks(positions)
    axis.set_yticklabels(frame["model"], fontsize=10, color=TEXT_PRIMARY)
    _style(axis, f"Mean {metric} (user-clustered 95% CI)", "")
    axis.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.4, color=GRID_COLOR)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def history_ablation_plot(
    table: pd.DataFrame, path: Optional[str | Path] = None
) -> Figure:
    """Grouped bars: one group per model, one bar per history condition."""
    conditions = sorted(table["condition_name"].unique())
    models = sorted(table["model"].unique())
    width = 0.8 / max(1, len(conditions))

    fig, axis = plt.subplots(figsize=(1.6 * len(models) + 3, 5))
    positions = np.arange(len(models))
    for index, condition in enumerate(conditions):
        block = table[table["condition_name"] == condition].set_index("model")
        means = np.array([block["mean"].get(m, np.nan) for m in models])
        lows = means - np.array([block["lo"].get(m, np.nan) for m in models])
        highs = np.array([block["hi"].get(m, np.nan) for m in models]) - means
        axis.bar(
            positions + index * width, means, width * 0.9,
            color=colour_for(index), label=str(condition),
            yerr=np.vstack([lows, highs]),
            error_kw={"ecolor": TEXT_SECONDARY, "elinewidth": 1, "capsize": 2},
        )
    axis.set_xticks(positions + width * (len(conditions) - 1) / 2)
    axis.set_xticklabels(models, rotation=30, ha="right", fontsize=9,
                         color=TEXT_PRIMARY)
    _style(axis, "", "Mean score (user-clustered 95% CI)")
    axis.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def augmentation_curve(
    gain_table: pd.DataFrame, path: Optional[str | Path] = None
) -> Figure:
    """Gain(h, s, z) against human sample size, with the zero line marked."""
    fig, axis = plt.subplots(figsize=(7.5, 4.5))
    axis.axhline(0.0, color=ZERO_LINE, linewidth=1, linestyle="-", zorder=1)

    frame = gain_table.sort_values("h")
    axis.plot(frame["h"], frame["mean_gain"], marker="o",
              markersize=_MARKERSIZE, linewidth=_LINEWIDTH,
              color=colour_for(0), label="mean gain", zorder=3)
    axis.fill_between(frame["h"], frame["lo"], frame["hi"],
                      color=colour_for(0), alpha=0.18, linewidth=0, zorder=2)

    _style(axis, "Human users $h$", r"Gain in Kendall $\tau$ vs full cohort")
    axis.legend(fontsize=9, frameon=False, labelcolor=TEXT_SECONDARY)
    fig.tight_layout()
    if path:
        save_figure(fig, path)
    return fig


def convergence_plot(
    convergence: pd.DataFrame, path: Optional[str | Path] = None
) -> Figure:
    """Two stacked panels rather than one dual-axis plot.

    Top: the lambda/gamma path as evidence accumulates.
    Bottom: held-out next-choice log-probability.
    """
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(8.5, 7), sharex=True, gridspec_kw={"hspace": 0.15})

    users = sorted(convergence["user"].unique())
    for index, user in enumerate(users):
        block = convergence[convergence["user"] == user].sort_values("step")
        colour = colour_for(index % len(PALETTE))
        top.plot(block["step"], block["lambda"], linewidth=_LINEWIDTH,
                 color=colour, label=str(user))
        top.plot(block["step"], block["gamma"], linewidth=_LINEWIDTH,
                 color=colour, linestyle="--", alpha=0.7)
        bottom.plot(block["step"], block["heldout_logprob"],
                    linewidth=_LINEWIDTH, color=colour)

    _style(top, "", r"$\hat\lambda$ (solid), $\hat\gamma$ (dashed)")
    _style(bottom, "Decision step $t$", "Held-out log-probability")
    if len(users) <= len(PALETTE):
        top.legend(fontsize=8, frameon=False, ncol=2, labelcolor=TEXT_SECONDARY)
    if path:
        save_figure(fig, path)
    return fig
```

- [ ] **Step 5: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_figures.py -v
```

Expected: 8 passed

- [ ] **Step 6: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/analysis/figures.py \
        multi_llm_agent_finre_project/tests/test_figures.py
git commit -m "feat(cfp): analysis figures following the dataviz conventions"
```

---

### Task 10: CLI、配置与真实数据端到端

**Files:**
- Create: `src/conv_finre_plus/analysis/runner.py`
- Create: `src/conv_finre_plus/analysis/cli.py`
- Modify: `src/conv_finre_plus/common/config.py`（追加 `AnalysisRunConfig` 与 `load_analysis_config`）
- Create: `configs/analysis/pipeline_smoke.yaml`
- Create: `configs/analysis/rq1_identification.yaml`
- Create: `tests/test_analysis_runner.py`

**Interfaces:**
- `common.config.AnalysisRunConfig`（pydantic：`run_name`、`output_dir`、`harness_roots: dict[str,str]`、`market_json_path`、`trajectories_dir`、`questionnaire_path`、`gain`、`reference`、`metric`、`models`、`rqs: list[str]`、`seed`）
- `common.config.load_analysis_config(path) -> AnalysisRunConfig`
- `runner.AnalysisRunner`（构造 `AnalysisRunner(cfg)`；方法 `run() -> dict[str, Any]`，写出 tables/figures/report.md 并返回 manifest）

- [ ] **Step 1: 写失败测试**

`tests/test_analysis_runner.py`:

```python
import json
import os

import pytest

from conv_finre_plus.common.config import load_analysis_config
from conv_finre_plus.analysis.runner import AnalysisRunner

HARNESS = "/gpfs/radev/home/yw937/inference/FinBen/results"


def test_rq1_config_runs_without_harness_output(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    manifest = AnalysisRunner(cfg).run()

    assert "rq1" in manifest["rqs_run"]
    root = os.path.join(cfg.output_dir, cfg.run_name)
    assert os.path.exists(os.path.join(root, "report.md"))
    assert os.path.exists(os.path.join(root, "tables",
                                       "rq1_cohort_constrained.csv"))


@pytest.mark.skipif(not os.path.isdir(HARNESS), reason="harness results not available")
def test_rq4_rq5_config_runs_on_real_output(tmp_path):
    cfg = load_analysis_config("configs/analysis/pipeline_smoke.yaml")
    cfg.output_dir = str(tmp_path)
    manifest = AnalysisRunner(cfg).run()

    assert {"rq4", "rq5"} <= set(manifest["rqs_run"])
    root = os.path.join(cfg.output_dir, cfg.run_name)
    for name in ("rq4_summary.csv", "rq4_pairwise.csv", "rq5_history_ablation.csv"):
        assert os.path.exists(os.path.join(root, "tables", name)), name
    assert os.path.exists(os.path.join(root, "figures", "rq4_model_comparison.png"))


@pytest.mark.skipif(not os.path.isdir(HARNESS), reason="harness results not available")
def test_manifest_records_validity_rates(tmp_path):
    cfg = load_analysis_config("configs/analysis/pipeline_smoke.yaml")
    cfg.output_dir = str(tmp_path)
    manifest = AnalysisRunner(cfg).run()
    assert "valid_rate_by_model" in manifest
    assert manifest["valid_rate_by_model"]["gpt-5.2"] == pytest.approx(1.0)


def test_unknown_rq_is_rejected(tmp_path):
    cfg = load_analysis_config("configs/analysis/rq1_identification.yaml")
    cfg.output_dir = str(tmp_path)
    cfg.rqs = ["rq99"]
    with pytest.raises(ValueError, match="unknown research question"):
        AnalysisRunner(cfg).run()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_analysis_runner.py -v
```

Expected: FAIL，`ImportError: cannot import name 'load_analysis_config'`

- [ ] **Step 3: 扩展 config.py**

在 `src/conv_finre_plus/common/config.py` 末尾追加：

```python
class AnalysisRunConfig(BaseModel):
    run_name: str
    output_dir: str = "results"

    harness_roots: Dict[str, str] = Field(default_factory=dict)
    market_json_path: str
    trajectories_dir: str
    questionnaire_path: str

    gain: str = "exp_k3"
    reference: str = "revealed"
    metric: str = "uNDCG"
    models: Optional[List[str]] = None
    rqs: List[str] = Field(default_factory=lambda: ["rq1"])
    h_values: List[int] = Field(default_factory=lambda: [5, 10, 20])
    n_synth: int = 10
    seed: int = 0
    max_steps: int = 23


def load_analysis_config(path: str | Path) -> AnalysisRunConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return AnalysisRunConfig.model_validate(data)
```

- [ ] **Step 4: 写配置文件**

`configs/analysis/rq1_identification.yaml`:

```yaml
run_name: rq1_identification
output_dir: results
market_json_path: data/market/multi_assets_20251017.json
trajectories_dir: data/trajectories
questionnaire_path: data/questionnaires/IR Stock Questionaires (Responses).xlsx
rqs: [rq1]
seed: 0
```

`configs/analysis/pipeline_smoke.yaml`:

```yaml
run_name: pipeline_smoke
output_dir: results
market_json_path: data/market/multi_assets_20251017.json
trajectories_dir: data/trajectories
questionnaire_path: data/questionnaires/IR Stock Questionaires (Responses).xlsx

# condition name -> harness results directory
harness_roots:
  full: /gpfs/radev/home/yw937/inference/FinBen/results/conv_finre
  onboarding_only: /gpfs/radev/home/yw937/inference/FinBen/results/conv_finre_nohis

gain: exp_k3
reference: utility      # published labels carry no revealed_rank yet
metric: uNDCG
rqs: [rq4, rq5]
seed: 0
```

> `reference: utility` 是刻意的：既有发布的 eval jsonl 早于五视图 schema，标签里没有
> `revealed_rank`。用阶段二重新构造的数据集时改回 `revealed`。
> `score_row` 已对缺失字段回退到 `utility_rank`，此处显式写出以免误读。

- [ ] **Step 5: 实现 runner.py 与 cli.py**

`runner.py` 按 `cfg.rqs` 分派，把表写到 `<output_dir>/<run_name>/tables/`、图写到 `figures/`，
并生成 `report.md`（含每个 RQ 的关键数字与产出文件清单）与 `manifest.json`（含
`rqs_run`、`valid_rate_by_model`、配置指纹）。遇到未知 RQ 名抛
`ValueError("unknown research question ...")`。

`cli.py` 接受 `--config`，打印写出的文件数与每个模型的有效率。

- [ ] **Step 6: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_analysis_runner.py -v
```

Expected: 4 passed（无 harness 结果时 2 条 skip）

- [ ] **Step 7: 真实数据端到端**

```bash
$CFP_PY -m conv_finre_plus.analysis.cli --config configs/analysis/rq1_identification.yaml
$CFP_PY -m conv_finre_plus.analysis.cli --config configs/analysis/pipeline_smoke.yaml
$CFP_PY -c "
import pandas as pd
s = pd.read_csv('results/pipeline_smoke/tables/rq4_summary.csv')
print(s[['model','uNDCG_mean','uNDCG_lo','uNDCG_hi','valid_rate']].to_string(index=False))
print()
p = pd.read_csv('results/pipeline_smoke/tables/rq4_pairwise.csv')
print('significant pairs after FDR:', int(p['significant'].sum()), '/', len(p))
print()
h = pd.read_csv('results/pipeline_smoke/tables/rq5_history_ablation.csv')
print(h.pivot(index='model', columns='condition_name', values='mean').round(4).to_string())
"
```

Expected: 三张表都有内容；RQ5 的透视表能直接读出「有历史 vs 无历史」的差值。

- [ ] **Step 8: 全量测试与上游回归**

```bash
$CFP_PY -m pytest tests/ -q
$CFP_PY -m multi_llm_finre.cli --config configs/uploaded_data_mock.yaml --limit 1 2>&1 | tail -1
$CFP_PY -m conv_finre_plus.generation.cli --config configs/generation/mock_multi_agent.yaml --limit 1 2>&1 | tail -1
$CFP_PY -m conv_finre_plus.datasets.cli --config configs/datasets/legacy_parity.yaml 2>&1 | tail -2
```

Expected: 全部通过。

- [ ] **Step 9: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src multi_llm_agent_finre_project/tests \
        multi_llm_agent_finre_project/configs
git commit -m "feat(cfp): analysis runner, CLI and real-harness end-to-end run"
```

---

## 阶段三完成标准

- [ ] `$CFP_PY -m pytest tests/ -q` 全绿
- [ ] **口径一致性门禁**：在 `legacy_linear` gain 下，重算的 uNDCG 与 harness 字段差值 < 1e-9
- [ ] **诊断可复现门禁**：RQ1 的表复刻 spec §2 的全部数字（退化 5/10 → 0/10、跨用户 τ 0.906 → 0.421、diagonal-best 6/10 → 10/10）
- [ ] RQ4 在 7 个真实模型上产出带 clustered CI 的汇总表与 FDR 校正后的成对检验
- [ ] RQ5 产出「有历史 vs 无历史」的对比表
- [ ] 图表按 dataviz skill 规范产出 PNG + PDF
- [ ] 上游三个 CLI（`multi_llm_finre`、生成层、数据集层）均未被破坏

## 未覆盖项（等数据）

- **RQ2 模拟器保真度**：代码与单元测试完成，等 `openclaw` / `deepseek_harness` 安装并跑出 agentic 轨迹
- **RQ3 单/多智能体对比**：代码完成，等两条臂各自被 harness 评过
- **RQ6 合成增强**：代码与单元测试完成，等合成用户数据；现在可用人类子采样做占位验证
- **§5.12 regime 交互**：等长历史行情数据
- **§4.5 人工标注**：盲评包导出与回收分析已实现，等实际标注
