# Conv-FinRe+ 阶段二（数据集层）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把阶段一产出的 canonical conversation 转成 lm-evaluation-harness 可直接消费的评测 jsonl，覆盖 proposal 要求的全部实验设置维度，并对每个产出做泄露自检。

**Architecture:** 新增 `conv_finre_plus/datasets/`。核心是一个 `Condition` 数据类描述一个实验设置，`builder` 按 condition 把 canonical conversation 渲染成记录：消息序列由 `render` + `history` 决定，标签由 `labels` 按该 condition 的偏好协议/符号/效用模型重新估计，`leakage` 在写盘前做硬门禁。输出 schema 与既有 `evaluation/conv_finre_eval_10users.jsonl` 完全向后兼容，只做加法。

**Tech Stack:** Python 3.12、pydantic 2、numpy 2、scipy 1.16、pandas 3、scikit-learn 1.7、PyYAML、pytest 9

**Spec:** `docs/superpowers/specs/2026-08-18-conv-finre-plus-design.md`（§6 数据集层）

**依赖:** 阶段一（分支 `feat/conv-finre-plus-phase1`）。本分支基于它，尚未合并到 main。

## Global Constraints

- `export CFP_PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python`，`export PYTHONPATH=./src`
- 工作目录 `/gpfs/radev/project/lowe/yw937/StockRecommendation/multi_llm_agent_finre_project`
- 输出 jsonl 的 `id` / `user_id` / `step` / `date` / `messages` / `prompt` 五个字段的语义与既有发布文件**完全一致**，`labels` 与 `meta` 只做加法
- onboarding 结束标记固定为 `"The onboarding is complete. A panel of experts has joined."`
- advisor panel 渲染为单条 advisor 消息：`"Panel Discussion - Advisor1: {utility} Advisor2: {momentum} Advisor3: {safety}"`，各段之间单个空格
- 全部随机行为（shuffled、wrong_user 配对、counterfactual 抽样）必须由显式 seed 决定，同 seed 同输出
- condition 由 config 显式列举，走 `baseline()` + `sweep()`，不做盲目全笛卡尔积
- 每个 condition 写盘前必须通过 `leakage.check_records`，失败则该 condition 标记 invalid 且不写盘
- 每个 Task 结束提交一次

---

### Task 1: 消息渲染（与既有发布文件对齐）

**Files:**
- Create: `src/conv_finre_plus/datasets/__init__.py`
- Create: `src/conv_finre_plus/datasets/render.py`
- Create: `tests/test_render.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.schemas.{Conversation, StepRecord, SnapshotEntry}`
- Produces:
  - `ONBOARDING_MARKER: str`
  - `render_panel_message(step: StepRecord) -> str`
  - `render_step_pair(step: StepRecord) -> list[dict[str, str]]`（返回 advisor + user 两条消息）
  - `format_market_snapshot(snapshot: dict[str, SnapshotEntry], tickers: list[str]) -> str`
  - `messages_to_prompt_text(messages: list[dict[str, str]]) -> str`
  - `marker_message() -> dict[str, str]`

`format_market_snapshot` 必须复刻既有 notebook 的字段顺序与格式化：每行
`"{ticker}: 7d_ret={v}, vol={v}, mdd={v}, mu={v}, var={v}, current_price={v}, price_trend={v}"`，
数值用 `%.6g`，`7d_ret` 渲染成百分比字符串（如 `3.90%`），`current_price` 渲染成 `$230.98`，
`price_trend` 渲染成 `['$222.31', ...]` 形式的字符串列表。

- [ ] **Step 1: 写失败测试**

`tests/test_render.py`:

```python
import json
import os

import pytest

from conv_finre_plus.common.schemas import SnapshotEntry
from conv_finre_plus.datasets.render import (
    ONBOARDING_MARKER,
    format_market_snapshot,
    marker_message,
    messages_to_prompt_text,
    render_panel_message,
    render_step_pair,
)
from conv_finre_plus.generation.adapters import from_legacy_user_conversation

LEGACY_DIR = "../user_conversation"
HISTORY = os.path.join(LEGACY_DIR, "User_0_conversation_history.json")
SELECT = os.path.join(LEGACY_DIR, "User_0_conversation_select.json")
EVAL = "../evaluation/conv_finre_eval_10users.jsonl"


@pytest.fixture(scope="module")
def conv():
    if not os.path.exists(HISTORY):
        pytest.skip("legacy user_conversation/ not available")
    return from_legacy_user_conversation(HISTORY, SELECT, "User_0", "Yan Wang")


@pytest.fixture(scope="module")
def legacy_history():
    if not os.path.exists(HISTORY):
        pytest.skip("legacy user_conversation/ not available")
    with open(HISTORY, encoding="utf-8") as f:
        return json.load(f)


def test_marker_constant_and_message():
    assert ONBOARDING_MARKER.startswith("The onboarding is complete")
    assert marker_message() == {"role": "system", "content": ONBOARDING_MARKER}


def test_panel_message_matches_the_legacy_rendering(conv, legacy_history):
    """Step 1's advisor message must reproduce the published history verbatim."""
    rendered = render_panel_message(conv.steps[0])
    assert rendered == legacy_history[9]["content"]


def test_panel_message_has_the_expected_shape(conv):
    text = render_panel_message(conv.steps[0])
    assert text.startswith("Panel Discussion - Advisor1: ")
    assert " Advisor2: " in text
    assert " Advisor3: " in text


def test_step_pair_is_advisor_then_user(conv):
    pair = render_step_pair(conv.steps[0])
    assert [m["role"] for m in pair] == ["advisor", "user"]
    assert pair[1]["content"] == conv.steps[0].user_turn.msg


def test_market_snapshot_matches_the_published_prompt(conv):
    """The snapshot block must be byte-identical to the released eval file."""
    if not os.path.exists(EVAL):
        pytest.skip("evaluation jsonl not available")
    with open(EVAL, encoding="utf-8") as f:
        record = next(json.loads(line) for line in f
                      if json.loads(line)["id"] == "User_0_step_1")

    tickers = record["meta"]["candidate_tickers"]
    rendered = format_market_snapshot(conv.steps[0].market_snapshot, tickers)
    for line in rendered.splitlines():
        assert line in record["prompt"], line


def test_market_snapshot_lists_every_ticker_in_order(conv):
    tickers = sorted(conv.steps[0].market_snapshot)
    lines = format_market_snapshot(conv.steps[0].market_snapshot, tickers).splitlines()
    assert [ln.split(":")[0] for ln in lines] == tickers


def test_prompt_text_labels_each_role():
    text = messages_to_prompt_text([
        {"role": "advisor", "content": "hello"},
        {"role": "user", "content": "hi"},
    ])
    assert "[ADVISOR]" in text and "[USER]" in text
    assert text.index("[ADVISOR]") < text.index("[USER]")
```

- [ ] **Step 2: 运行测试确认失败**

```bash
export CFP_PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python
export PYTHONPATH=./src
$CFP_PY -m pytest tests/test_render.py -v
```

Expected: FAIL，`ModuleNotFoundError: No module named 'conv_finre_plus.datasets'`

- [ ] **Step 3: 实现 render.py**

```bash
mkdir -p src/conv_finre_plus/datasets
touch src/conv_finre_plus/datasets/__init__.py
```

`src/conv_finre_plus/datasets/render.py`:

```python
"""Rendering canonical records into the published message format.

Formats here are load-bearing: they must reproduce
`evaluation/conv_finre_eval_10users.jsonl` byte for byte so that new datasets
stay comparable with already-published results.
"""
from __future__ import annotations

from typing import Any, Dict, List

from ..common.schemas import SnapshotEntry, StepRecord

ONBOARDING_MARKER = "The onboarding is complete. A panel of experts has joined."

_SNAPSHOT_FIELD_ORDER = (
    "7d_ret", "vol", "mdd", "mu", "var", "current_price", "price_trend",
)


def marker_message() -> Dict[str, str]:
    return {"role": "system", "content": ONBOARDING_MARKER}


def render_panel_message(step: StepRecord) -> str:
    panel = step.advisor_panel
    return (
        "Panel Discussion - "
        f"Advisor1: {panel.utility_advisor.msg} "
        f"Advisor2: {panel.momentum_advisor.msg} "
        f"Advisor3: {panel.safety_advisor.msg}"
    )


def render_step_pair(step: StepRecord) -> List[Dict[str, str]]:
    return [
        {"role": "advisor", "content": render_panel_message(step)},
        {"role": "user", "content": step.user_turn.msg},
    ]


def _fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _entry_fields(entry: SnapshotEntry) -> Dict[str, str]:
    return {
        "7d_ret": f"{entry.ret_7d:.2%}",
        "vol": f"{entry.vol:.4f}",
        "mdd": _fmt(entry.mdd),
        "mu": _fmt(entry.mu),
        "var": _fmt(entry.var),
        "current_price": f"${entry.current_price:.2f}",
        "price_trend": str([f"${p:.2f}" for p in entry.price_trend]),
    }


def format_market_snapshot(
    snapshot: Dict[str, SnapshotEntry], tickers: List[str]
) -> str:
    lines: List[str] = []
    for ticker in tickers:
        fields = _entry_fields(snapshot[ticker])
        parts = [f"{k}={fields[k]}" for k in _SNAPSHOT_FIELD_ORDER]
        lines.append(f"{ticker}: " + ", ".join(parts))
    return "\n".join(lines)


def messages_to_prompt_text(messages: List[Dict[str, str]]) -> str:
    chunks = []
    for message in messages:
        role = (message.get("role") or "").upper()
        content = (message.get("content") or "").strip()
        chunks.append(f"[{role}]\n{content}")
    return "\n\n".join(chunks)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_render.py -v
```

Expected: 7 passed。`test_panel_message_matches_the_legacy_rendering` 与
`test_market_snapshot_matches_the_published_prompt` 是回归对齐门禁，失败必须修渲染逻辑，
不得放宽断言。

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/datasets \
        multi_llm_agent_finre_project/tests/test_render.py
git commit -m "feat(cfp): message rendering with published-format parity tests"
```

---

### Task 2: 实验条件矩阵

**Files:**
- Create: `src/conv_finre_plus/datasets/conditions.py`
- Create: `tests/test_conditions.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `HISTORY_MODES`、`USER_SOURCES`、`GEN_ARCHES`、`PREF_PROTOCOLS`、`PREF_SIGNS`、`UTILITY_MODELS`、`REGIMES`、`COUNTERFACTUALS`（均为 `tuple[str, ...]`）
  - `Condition`（pydantic `BaseModel`，字段同上八维 + `seed: int = 0`；方法 `slug() -> str`、`as_dict() -> dict[str, Any]`）
  - `baseline(**overrides) -> Condition`
  - `sweep(dimension: str, values: Sequence[str] | None = None, *, base: Condition | None = None) -> list[Condition]`
  - `expand(specs: Sequence[dict[str, Any]], max_conditions: int = 200) -> list[Condition]`

baseline 取值（spec §6.1）：`history=full`、`user_source=human`、`gen_arch=multi_agent`、
`pref_protocol=questionnaire_prior`、`sign=free`、`utility_model=primary`、`regime=base`、
`counterfactual=none`、`seed=0`。

`slug()` 产出稳定的文件名片段，例如
`hist-full__src-human__arch-multi_agent__pref-questionnaire_prior__sign-free__util-primary__regime-base__cf-none`。

- [ ] **Step 1: 写失败测试**

`tests/test_conditions.py`:

```python
import pytest

from conv_finre_plus.datasets.conditions import (
    COUNTERFACTUALS,
    GEN_ARCHES,
    HISTORY_MODES,
    PREF_PROTOCOLS,
    PREF_SIGNS,
    REGIMES,
    USER_SOURCES,
    UTILITY_MODELS,
    Condition,
    baseline,
    expand,
    sweep,
)


def test_history_modes_cover_table_4():
    assert HISTORY_MODES == (
        "market_only", "onboarding_only", "recent_3", "recent_5",
        "full", "shuffled", "wrong_user", "contradictory",
    )


def test_user_sources_include_all_four_harnesses():
    assert USER_SOURCES == (
        "human", "claude_code", "codex", "openclaw", "deepseek_harness"
    )


def test_other_dimensions():
    assert GEN_ARCHES == ("multi_agent", "single_agent")
    assert PREF_PROTOCOLS == (
        "prefix_only", "questionnaire_only", "questionnaire_prior", "oracle")
    assert PREF_SIGNS == ("constrained", "free")
    assert UTILITY_MODELS == ("primary", "vol", "cvar_semivar", "questionnaire_ordinal")
    assert REGIMES == ("base", "bull", "bear", "sideways", "transition")
    assert COUNTERFACTUALS == (
        "none", "vol_tol_up", "vol_tol_down",
        "dd_aversion_up", "dd_aversion_down", "horizon_up", "horizon_down",
    )


def test_baseline_matches_the_spec():
    c = baseline()
    assert c.history == "full"
    assert c.user_source == "human"
    assert c.gen_arch == "multi_agent"
    assert c.pref_protocol == "questionnaire_prior"
    assert c.sign == "free"
    assert c.utility_model == "primary"
    assert c.regime == "base"
    assert c.counterfactual == "none"
    assert c.seed == 0


def test_baseline_accepts_overrides():
    assert baseline(history="shuffled", seed=7).history == "shuffled"
    assert baseline(seed=7).seed == 7


def test_invalid_dimension_value_is_rejected():
    with pytest.raises(ValueError):
        Condition(history="time_travel")


def test_slug_is_stable_and_filename_safe():
    slug = baseline().slug()
    assert slug == (
        "hist-full__src-human__arch-multi_agent__pref-questionnaire_prior"
        "__sign-free__util-primary__regime-base__cf-none"
    )
    assert baseline().slug() == baseline().slug()
    assert "/" not in slug and " " not in slug


def test_slug_distinguishes_conditions():
    assert baseline().slug() != baseline(history="shuffled").slug()


def test_sweep_varies_one_dimension_only():
    conditions = sweep("history")
    assert len(conditions) == len(HISTORY_MODES)
    assert [c.history for c in conditions] == list(HISTORY_MODES)
    assert {c.user_source for c in conditions} == {"human"}


def test_sweep_accepts_an_explicit_value_subset():
    conditions = sweep("history", ["full", "shuffled"])
    assert [c.history for c in conditions] == ["full", "shuffled"]


def test_sweep_accepts_a_custom_base():
    conditions = sweep("sign", base=baseline(history="recent_3"))
    assert {c.history for c in conditions} == {"recent_3"}
    assert [c.sign for c in conditions] == list(PREF_SIGNS)


def test_sweep_rejects_an_unknown_dimension():
    with pytest.raises(ValueError, match="unknown dimension"):
        sweep("weather")


def test_sweep_rejects_an_unknown_value():
    with pytest.raises(ValueError, match="not a valid history"):
        sweep("history", ["sideways_glance"])


def test_expand_deduplicates():
    specs = [{"sweep": "history", "values": ["full"]}, {"baseline": {}}]
    assert len(expand(specs)) == 1


def test_expand_handles_mixed_specs():
    specs = [
        {"sweep": "history"},
        {"sweep": "sign"},
        {"baseline": {"user_source": "claude_code"}},
    ]
    conditions = expand(specs)
    assert len(conditions) == len(HISTORY_MODES) + 1 + 1   # 'full'/'free' overlap once
    assert any(c.user_source == "claude_code" for c in conditions)


def test_expand_refuses_an_explosive_config():
    with pytest.raises(ValueError, match="max_conditions"):
        expand([{"sweep": "history"}, {"sweep": "user_source"}], max_conditions=3)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_conditions.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 conditions.py**

`src/conv_finre_plus/datasets/conditions.py`:

```python
"""Experimental condition matrix (spec §6.1).

Conditions are declared as a baseline plus one-dimension sweeps. A blind full
cartesian product would be ~72k conditions, which is not runnable; the sweep
primitives keep each experiment to the one axis it is actually testing.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, field_validator

HISTORY_MODES = (
    "market_only", "onboarding_only", "recent_3", "recent_5",
    "full", "shuffled", "wrong_user", "contradictory",
)
USER_SOURCES = ("human", "claude_code", "codex", "openclaw", "deepseek_harness")
GEN_ARCHES = ("multi_agent", "single_agent")
PREF_PROTOCOLS = (
    "prefix_only", "questionnaire_only", "questionnaire_prior", "oracle")
PREF_SIGNS = ("constrained", "free")
UTILITY_MODELS = ("primary", "vol", "cvar_semivar", "questionnaire_ordinal")
REGIMES = ("base", "bull", "bear", "sideways", "transition")
COUNTERFACTUALS = (
    "none", "vol_tol_up", "vol_tol_down",
    "dd_aversion_up", "dd_aversion_down", "horizon_up", "horizon_down",
)

_DIMENSIONS: Dict[str, Sequence[str]] = {
    "history": HISTORY_MODES,
    "user_source": USER_SOURCES,
    "gen_arch": GEN_ARCHES,
    "pref_protocol": PREF_PROTOCOLS,
    "sign": PREF_SIGNS,
    "utility_model": UTILITY_MODELS,
    "regime": REGIMES,
    "counterfactual": COUNTERFACTUALS,
}

_SLUG_PREFIX = {
    "history": "hist", "user_source": "src", "gen_arch": "arch",
    "pref_protocol": "pref", "sign": "sign", "utility_model": "util",
    "regime": "regime", "counterfactual": "cf",
}


class Condition(BaseModel):
    history: str = "full"
    user_source: str = "human"
    gen_arch: str = "multi_agent"
    pref_protocol: str = "questionnaire_prior"
    sign: str = "free"
    utility_model: str = "primary"
    regime: str = "base"
    counterfactual: str = "none"
    seed: int = 0

    @field_validator(*_DIMENSIONS)
    @classmethod
    def _known_value(cls, value: str, info) -> str:
        allowed = _DIMENSIONS[info.field_name]
        if value not in allowed:
            raise ValueError(
                f"{value!r} is not a valid {info.field_name}; expected one of {allowed}"
            )
        return value

    def slug(self) -> str:
        return "__".join(
            f"{_SLUG_PREFIX[dim]}-{getattr(self, dim)}" for dim in _DIMENSIONS
        )

    def as_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def baseline(**overrides: Any) -> Condition:
    return Condition(**overrides)


def sweep(
    dimension: str,
    values: Optional[Sequence[str]] = None,
    *,
    base: Optional[Condition] = None,
) -> List[Condition]:
    if dimension not in _DIMENSIONS:
        raise ValueError(
            f"unknown dimension {dimension!r}; expected one of {sorted(_DIMENSIONS)}"
        )
    chosen = list(values) if values is not None else list(_DIMENSIONS[dimension])
    for value in chosen:
        if value not in _DIMENSIONS[dimension]:
            raise ValueError(f"{value!r} is not a valid {dimension}")

    root = base or baseline()
    return [root.model_copy(update={dimension: value}) for value in chosen]


def expand(
    specs: Sequence[Dict[str, Any]], max_conditions: int = 200
) -> List[Condition]:
    """Expand a config's condition specs, de-duplicating by slug.

    Each spec is either ``{"baseline": {...overrides}}`` or
    ``{"sweep": "<dimension>", "values": [...], "base": {...overrides}}``.
    """
    seen: Dict[str, Condition] = {}
    for spec in specs:
        if "sweep" in spec:
            base = baseline(**spec.get("base", {}))
            produced = sweep(spec["sweep"], spec.get("values"), base=base)
        elif "baseline" in spec:
            produced = [baseline(**(spec.get("baseline") or {}))]
        else:
            raise ValueError(f"condition spec needs 'sweep' or 'baseline': {spec}")

        for condition in produced:
            seen.setdefault(condition.slug(), condition)
        if len(seen) > max_conditions:
            raise ValueError(
                f"config expands to more than max_conditions={max_conditions} "
                f"conditions ({len(seen)} so far); narrow the sweeps"
            )
    return list(seen.values())
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_conditions.py -v
```

Expected: 15 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/datasets/conditions.py \
        multi_llm_agent_finre_project/tests/test_conditions.py
git commit -m "feat(cfp): experimental condition matrix with baseline and sweep primitives"
```

---

### Task 3: History 消融的 8 种变换

**Files:**
- Create: `src/conv_finre_plus/datasets/history.py`
- Create: `tests/test_history.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.schemas.Conversation`、`conv_finre_plus.datasets.render.*`
- Produces:
  - `HistoryContext`（`dataclass`：`conversation: Conversation`、`donors: dict[str, Conversation]`、`utility_ranks_by_step: dict[int, list[str]]`）
  - `build_history_messages(mode, ctx, step, seed=0) -> list[dict[str, str]]`
  - `pick_wrong_user(user_id, donor_ids, seed=0) -> str`
  - `select_contradictory_steps(ctx, step, k=3) -> list[int]`

各 mode 的语义（Table 4）：

| mode | 消息内容 |
|---|---|
| `market_only` | 空列表（当前步指令由 builder 追加） |
| `onboarding_only` | onboarding + marker |
| `recent_3` / `recent_5` | onboarding + marker + 最近 3/5 个已完成步的 (advisor,user) 对 |
| `full` | onboarding + marker + 全部 `step' < step` 的对 |
| `shuffled` | 与 `full` 相同的对，按 seed 打乱**步序**（每对内部 advisor→user 顺序保持） |
| `wrong_user` | 目标用户的 onboarding + marker + **另一位**参与者的历史对 |
| `contradictory` | onboarding + marker + 从 `step' < step` 中挑出实际选择在自身效用排序中最靠后的 k 个步 |

**`contradictory` 的实现决定**：proposal §5.8 写的是 "Inject **or select** recent actions that
conflict with long-run profile"。这里取 **select** 而非 inject —— 挑选用户自己真实发生过的、
与其长期效用最不一致的决策步。理由：inject 需要伪造用户话术，而数据集构造阶段没有 LLM 可用，
伪造文本会引入一个无法归因的混杂因素；select 用的全是真实文本，可解释且零伪造。

**`wrong_user` 的配对**：按 `sorted(donor_ids)` 的循环右移一位做确定性配对，
保证每个用户拿到的都是别人的历史且配对可复现。

- [ ] **Step 1: 写失败测试**

`tests/test_history.py`:

```python
import pytest

from conv_finre_plus.common.schemas import (
    AdvisorPanel, AdvisorTurn, Conversation, GenerationInfo, MarketInfo,
    PreferenceEstimate, SnapshotEntry, SourceInfo, StepRecord, UserTurn,
)
from conv_finre_plus.datasets.history import (
    HistoryContext,
    build_history_messages,
    pick_wrong_user,
    select_contradictory_steps,
)
from conv_finre_plus.datasets.render import ONBOARDING_MARKER

CANDS = ["AMZN", "TSLA"]


def _entry():
    return SnapshotEntry(mu=0.01, var=1e-4, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _step(i, choice):
    return StepRecord(
        step=i, date=f"2025-08-{i:02d}",
        market_snapshot={t: _entry() for t in CANDS},
        preference_used_in_generation=PreferenceEstimate(
            protocol="oracle", sign="constrained",
            lambda_value=0.2, gamma_value=0.1, n_evidence_steps=6),
        advisor_panel=AdvisorPanel(
            utility_advisor=AdvisorTurn(msg=f"u{i}", rank=CANDS),
            momentum_advisor=AdvisorTurn(msg=f"m{i}", rank=CANDS),
            safety_advisor=AdvisorTurn(msg=f"s{i}", rank=CANDS)),
        user_turn=UserTurn(msg=f"user says {i}", choice=choice,
                           choice_source="human_ground_truth"),
    )


def _conv(user_id="User_0", choices=None):
    choices = choices or ["AMZN"] * 6
    return Conversation(
        user_id=user_id, user_name=user_id,
        source=SourceInfo(kind="human"),
        generation=GenerationInfo(arch="multi_agent", mode="realization",
                                  config_fingerprint="x"),
        market=MarketInfo(tape_id="t", candidates=CANDS),
        onboarding=[{"role": "advisor", "content": "hi"},
                    {"role": "user", "content": "hello"}],
        steps=[_step(i, choices[i - 1]) for i in range(1, 7)],
    )


def _ctx(conv=None, donors=None, ranks=None):
    conv = conv or _conv()
    return HistoryContext(
        conversation=conv,
        donors=donors or {},
        utility_ranks_by_step=ranks or {i: CANDS for i in range(1, 7)},
    )


def test_market_only_is_empty():
    assert build_history_messages("market_only", _ctx(), step=4) == []


def test_onboarding_only_stops_at_the_marker():
    msgs = build_history_messages("onboarding_only", _ctx(), step=4)
    assert [m["role"] for m in msgs] == ["advisor", "user", "system"]
    assert msgs[-1]["content"] == ONBOARDING_MARKER


def test_full_includes_every_earlier_step():
    msgs = build_history_messages("full", _ctx(), step=4)
    # 2 onboarding + marker + 3 completed steps x 2
    assert len(msgs) == 2 + 1 + 6
    assert msgs[3]["content"].startswith("Panel Discussion - Advisor1: u1")
    assert msgs[-1]["content"] == "user says 3"


def test_full_at_step_1_has_no_completed_steps():
    msgs = build_history_messages("full", _ctx(), step=1)
    assert len(msgs) == 3
    assert msgs[-1]["content"] == ONBOARDING_MARKER


def test_recent_3_keeps_only_the_last_three_steps():
    msgs = build_history_messages("recent_3", _ctx(), step=6)
    assert len(msgs) == 2 + 1 + 6
    assert msgs[3]["content"].startswith("Panel Discussion - Advisor1: u3")


def test_recent_5_keeps_only_the_last_five_steps():
    msgs = build_history_messages("recent_5", _ctx(), step=6)
    assert len(msgs) == 2 + 1 + 10
    assert msgs[3]["content"].startswith("Panel Discussion - Advisor1: u1")


def test_shuffled_preserves_the_multiset_but_changes_order():
    ctx = _ctx()
    full = build_history_messages("full", ctx, step=6)
    shuffled = build_history_messages("shuffled", ctx, step=6, seed=1)
    assert sorted(m["content"] for m in full) == sorted(
        m["content"] for m in shuffled)
    assert [m["content"] for m in full] != [m["content"] for m in shuffled]


def test_shuffled_keeps_advisor_before_user_within_each_pair():
    msgs = build_history_messages("shuffled", _ctx(), step=6, seed=1)
    body = msgs[3:]
    assert [m["role"] for m in body] == ["advisor", "user"] * 5


def test_shuffled_is_deterministic_given_a_seed():
    ctx = _ctx()
    a = build_history_messages("shuffled", ctx, step=6, seed=3)
    b = build_history_messages("shuffled", ctx, step=6, seed=3)
    assert a == b
    assert a != build_history_messages("shuffled", ctx, step=6, seed=4)


def test_wrong_user_uses_a_donor_history_but_own_onboarding():
    donor = _conv("User_1")
    for s in donor.steps:
        s.user_turn.msg = f"donor says {s.step}"
    ctx = _ctx(donors={"User_1": donor})
    msgs = build_history_messages("wrong_user", ctx, step=4)
    assert msgs[0]["content"] == "hi"                    # own onboarding
    assert msgs[-1]["content"] == "donor says 3"         # donor history


def test_wrong_user_without_a_donor_raises():
    with pytest.raises(ValueError, match="no donor"):
        build_history_messages("wrong_user", _ctx(), step=4)


def test_pick_wrong_user_never_returns_the_target():
    ids = ["User_0", "User_1", "User_2"]
    for uid in ids:
        assert pick_wrong_user(uid, ids) != uid


def test_pick_wrong_user_is_deterministic():
    ids = ["User_0", "User_1", "User_2"]
    assert pick_wrong_user("User_0", ids) == pick_wrong_user("User_0", ids)


def test_contradictory_selects_the_least_utility_aligned_steps():
    # user picks TSLA (rank 2) at steps 1 and 3, AMZN (rank 1) elsewhere
    conv = _conv(choices=["TSLA", "AMZN", "TSLA", "AMZN", "AMZN", "AMZN"])
    ctx = _ctx(conv=conv, ranks={i: ["AMZN", "TSLA"] for i in range(1, 7)})
    assert select_contradictory_steps(ctx, step=6, k=2) == [1, 3]


def test_contradictory_history_uses_those_steps():
    conv = _conv(choices=["TSLA", "AMZN", "TSLA", "AMZN", "AMZN", "AMZN"])
    ctx = _ctx(conv=conv, ranks={i: ["AMZN", "TSLA"] for i in range(1, 7)})
    msgs = build_history_messages("contradictory", ctx, step=6)
    assert len(msgs) == 2 + 1 + 6          # k defaults to 3
    assert msgs[-1]["content"] == "user says 4"


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown history mode"):
        build_history_messages("telepathy", _ctx(), step=4)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_history.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 history.py**

`src/conv_finre_plus/datasets/history.py`:

```python
"""History ablations for causal analysis of personalization (spec Table 4)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from ..common.schemas import Conversation, StepRecord
from .render import marker_message, render_step_pair

HISTORY_MODES = (
    "market_only", "onboarding_only", "recent_3", "recent_5",
    "full", "shuffled", "wrong_user", "contradictory",
)

CONTRADICTORY_K = 3


@dataclass
class HistoryContext:
    conversation: Conversation
    donors: Dict[str, Conversation] = field(default_factory=dict)
    utility_ranks_by_step: Dict[int, List[str]] = field(default_factory=dict)


def _onboarding_block(conv: Conversation) -> List[Dict[str, str]]:
    return [dict(turn) for turn in conv.onboarding] + [marker_message()]


def _completed_steps(conv: Conversation, step: int) -> List[StepRecord]:
    return [s for s in conv.steps if s.step < step]


def _pairs(steps: Sequence[StepRecord]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for record in steps:
        out.extend(render_step_pair(record))
    return out


def pick_wrong_user(user_id: str, donor_ids: Sequence[str], seed: int = 0) -> str:
    """Deterministic pairing: rotate the sorted id list by a non-zero offset.

    Constraining the offset to [1, n-1] makes returning the target impossible
    by construction, for any seed.
    """
    ordered = sorted(set(donor_ids) | {user_id})
    if len(ordered) < 2:
        raise ValueError("need at least 2 users to build a wrong-user condition")
    offset = 1 + (seed % (len(ordered) - 1))
    return ordered[(ordered.index(user_id) + offset) % len(ordered)]


def select_contradictory_steps(
    ctx: HistoryContext, step: int, k: int = CONTRADICTORY_K
) -> List[int]:
    """Completed steps whose realized choice sat lowest in the user's own
    utility ranking -- the user's most self-inconsistent decisions.

    Selection, not injection: every message stays a real recorded utterance,
    so the condition introduces no fabricated text (spec §5.8).
    """
    scored = []
    for record in _completed_steps(ctx.conversation, step):
        rank = ctx.utility_ranks_by_step.get(record.step, [])
        position = (
            rank.index(record.user_turn.choice)
            if record.user_turn.choice in rank
            else len(rank)
        )
        scored.append((-position, record.step))
    scored.sort()
    return sorted(s for _, s in scored[:k])


def build_history_messages(
    mode: str,
    ctx: HistoryContext,
    step: int,
    seed: int = 0,
) -> List[Dict[str, str]]:
    conv = ctx.conversation
    if mode not in HISTORY_MODES:
        raise ValueError(f"unknown history mode {mode!r}; expected one of {HISTORY_MODES}")

    if mode == "market_only":
        return []
    if mode == "onboarding_only":
        return _onboarding_block(conv)

    head = _onboarding_block(conv)

    if mode == "full":
        return head + _pairs(_completed_steps(conv, step))

    if mode in {"recent_3", "recent_5"}:
        window = 3 if mode == "recent_3" else 5
        return head + _pairs(_completed_steps(conv, step)[-window:])

    if mode == "shuffled":
        steps = list(_completed_steps(conv, step))
        random.Random(seed).shuffle(steps)
        return head + _pairs(steps)

    if mode == "wrong_user":
        if not ctx.donors:
            raise ValueError(
                f"no donor conversation available for wrong_user ({conv.user_id})"
            )
        donor_id = pick_wrong_user(conv.user_id, list(ctx.donors), seed=seed)
        donor = ctx.donors[donor_id]
        return head + _pairs(_completed_steps(donor, step))

    # contradictory
    chosen = set(select_contradictory_steps(ctx, step))
    steps = [s for s in _completed_steps(conv, step) if s.step in chosen]
    return head + _pairs(steps)
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_history.py -v
```

Expected: 17 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/datasets/history.py \
        multi_llm_agent_finre_project/tests/test_history.py
git commit -m "feat(cfp): eight history ablation modes from Table 4"
```

---

### Task 4: 每条件的标签构造

**Files:**
- Create: `src/conv_finre_plus/datasets/labels.py`
- Create: `tests/test_labels.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.{preference, references, utility, market}`
- Produces:
  - `LabelBuilder`（构造 `LabelBuilder(tape, tickers, trajectory, prior, utility_model, pref_protocol, questionnaire_score=None, precision=0.01)`；方法 `for_step(step: int) -> dict[str, Any]`）
  - `questionnaire_ordinal_scores(snapshot, tickers, risk_score) -> dict[str, float]`

`for_step` 返回的 labels 字典（spec §6.2）：

```python
{
  "utility_rank": [...], "revealed_rank": [...],
  "momentum_rank": [...], "safety_rank": [...],
  "user_choice": "AMZN",
  "utility_scores": {...}, "revealed_scores": {...},
  "u_best": float, "u_worst": float,
  "lambda_constrained": float, "gamma_constrained": float,
  "lambda_free": float, "gamma_free": float,
  "n_evidence_steps": int,
}
```

`utility_model="questionnaire_ordinal"` 时不做反向优化：用户的问卷风险分 `r ∈ [0,1]`
（`RISK_ITEMS` 五项的均值）直接决定效用
`U = r * μ̃ − (1 − r) * (ṽar + m̃dd) / 2`，此时四个 λ/γ 字段全部记为 `0.0`，
`n_evidence_steps` 记为 `0` —— 这是 §5.13 要求的 non-inverse-optimization 基线。

- [ ] **Step 1: 写失败测试**

`tests/test_labels.py`:

```python
import json
import os

import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory
from conv_finre_plus.datasets.labels import (
    LabelBuilder,
    questionnaire_ordinal_scores,
)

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
def traj(tape):
    return build_trajectory(tape, _selections("Yan Wang"), tape.tickers)


def _builder(tape, traj, **kwargs):
    kwargs.setdefault("pref_protocol", "oracle")
    kwargs.setdefault("utility_model", "primary")
    kwargs.setdefault("prior", (0.0, 0.0))
    return LabelBuilder(tape=tape, tickers=tape.tickers, trajectory=traj, **kwargs)


def test_oracle_labels_match_the_published_file(tape, traj):
    """Yan Wang step 1 under the oracle protocol must match the released labels."""
    labels = _builder(tape, traj).for_step(1)
    assert labels["utility_rank"] == [
        "TSLA", "MRK", "AMZN", "VZ", "MMM", "SPG", "LIN", "XOM", "PG", "JPM"]
    assert labels["momentum_rank"] == [
        "TSLA", "MRK", "AMZN", "MMM", "SPG", "VZ", "LIN", "JPM", "XOM", "PG"]
    assert labels["safety_rank"] == [
        "LIN", "VZ", "PG", "XOM", "AMZN", "MRK", "JPM", "SPG", "TSLA", "MMM"]
    assert labels["lambda_constrained"] == pytest.approx(0.2282, abs=0.02)
    assert labels["gamma_constrained"] == pytest.approx(0.1330, abs=0.02)


def test_labels_carry_both_signs(tape, traj):
    labels = _builder(tape, traj).for_step(1)
    for key in ("lambda_constrained", "gamma_constrained",
                "lambda_free", "gamma_free"):
        assert key in labels


def test_scores_bracket_u_best_and_u_worst(tape, traj):
    labels = _builder(tape, traj).for_step(1)
    values = list(labels["revealed_scores"].values())
    assert labels["u_best"] == pytest.approx(max(values))
    assert labels["u_worst"] == pytest.approx(min(values))
    assert labels["u_best"] > labels["u_worst"]


def test_every_rank_is_a_permutation(tape, traj):
    labels = _builder(tape, traj).for_step(5)
    for key in ("utility_rank", "revealed_rank", "momentum_rank", "safety_rank"):
        assert sorted(labels[key]) == sorted(tape.tickers)


def test_user_choice_comes_from_the_trajectory(tape, traj):
    selections = {int(s["step"]): s["asset"] for s in _selections("Yan Wang")}
    builder = _builder(tape, traj)
    for step in (1, 7, 23):
        assert builder.for_step(step)["user_choice"] == selections[step]


def test_prefix_only_labels_change_with_the_step(tape, traj):
    builder = _builder(tape, traj, pref_protocol="prefix_only")
    early = builder.for_step(2)
    late = builder.for_step(20)
    assert early["n_evidence_steps"] == 1
    assert late["n_evidence_steps"] == 19
    assert (early["lambda_constrained"], early["gamma_constrained"]) != (
        late["lambda_constrained"], late["gamma_constrained"])


def test_prefix_only_at_step_1_has_no_evidence(tape, traj):
    labels = _builder(tape, traj, pref_protocol="prefix_only").for_step(1)
    assert labels["n_evidence_steps"] == 0
    assert labels["lambda_constrained"] == pytest.approx(0.0)


def test_questionnaire_prior_at_step_1_uses_the_prior(tape, traj):
    labels = _builder(tape, traj, pref_protocol="questionnaire_prior",
                      prior=(0.4, 0.2)).for_step(1)
    assert labels["lambda_constrained"] == pytest.approx(0.4)
    assert labels["gamma_constrained"] == pytest.approx(0.2)


def test_oracle_labels_are_identical_across_steps_for_the_parameters(tape, traj):
    builder = _builder(tape, traj)
    a, b = builder.for_step(2), builder.for_step(20)
    assert a["lambda_constrained"] == pytest.approx(b["lambda_constrained"])


def test_vol_utility_model_changes_the_ranking(tape, traj):
    primary = _builder(tape, traj, utility_model="primary").for_step(1)
    vol = _builder(tape, traj, utility_model="vol").for_step(1)
    assert primary["utility_rank"] != vol["utility_rank"] or \
           primary["utility_scores"] != vol["utility_scores"]


def test_questionnaire_ordinal_does_no_inverse_optimization(tape, traj):
    labels = _builder(tape, traj, utility_model="questionnaire_ordinal",
                      questionnaire_score=0.7).for_step(1)
    assert labels["lambda_constrained"] == 0.0
    assert labels["gamma_constrained"] == 0.0
    assert labels["lambda_free"] == 0.0
    assert labels["n_evidence_steps"] == 0
    assert sorted(labels["utility_rank"]) == sorted(tape.tickers)


def test_questionnaire_ordinal_requires_a_score(tape, traj):
    with pytest.raises(ValueError, match="questionnaire_score"):
        _builder(tape, traj, utility_model="questionnaire_ordinal").for_step(1)


def test_high_risk_score_favours_return(tape):
    snapshot = build_tape_from_raw_json(RAW).snapshot(1)
    tickers = sorted(snapshot)
    risky = questionnaire_ordinal_scores(snapshot, tickers, 1.0)
    safe = questionnaire_ordinal_scores(snapshot, tickers, 0.0)
    top_risky = max(risky, key=risky.get)
    top_safe = max(safe, key=safe.get)
    assert snapshot[top_risky].mu > snapshot[top_safe].mu
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_labels.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 labels.py**

`src/conv_finre_plus/datasets/labels.py`:

```python
"""Per-condition label construction (spec §6.2)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..common.market import MarketTape
from ..common.preference import ChoiceObservation, estimate_preference
from ..common.references import build_reference_views
from ..common.schemas import SnapshotEntry
from ..common.utility import extract_features


def questionnaire_ordinal_scores(
    snapshot: Dict[str, SnapshotEntry],
    tickers: List[str],
    risk_score: float,
) -> Dict[str, float]:
    """Non-inverse-optimization baseline (spec §5.13, Alternative 3).

    The user's questionnaire risk score r in [0, 1] blends return-seeking
    against risk-avoidance directly, with no parameter fitting at all.
    """
    feats = extract_features(snapshot, tickers, model="primary", standardize=True)
    blended = risk_score * feats.gain - (1.0 - risk_score) * (
        feats.risk_a + feats.risk_b
    ) / 2.0
    return {t: float(v) for t, v in zip(tickers, blended)}


class LabelBuilder:
    def __init__(
        self,
        tape: MarketTape,
        tickers: List[str],
        trajectory: Sequence[ChoiceObservation],
        prior: Tuple[float, float] = (0.0, 0.0),
        utility_model: str = "primary",
        pref_protocol: str = "questionnaire_prior",
        questionnaire_score: Optional[float] = None,
        precision: float = 0.01,
    ) -> None:
        self.tape = tape
        self.tickers = list(tickers)
        self.trajectory = list(trajectory)
        self.prior = prior
        self.utility_model = utility_model
        self.pref_protocol = pref_protocol
        self.questionnaire_score = questionnaire_score
        self.precision = precision
        self._choice_by_step = {
            obs.step: self.tickers[obs.chosen_idx] for obs in self.trajectory
        }
        # Prefix protocols refit lambda/gamma per step for both signs, and the
        # builder asks for the same step more than once. Without this cache a
        # 50-user x 23-step run does thousands of redundant optimisations.
        self._cache: Dict[int, Dict[str, Any]] = {}

    def _user_choice(self, step: int) -> str:
        return self._choice_by_step.get(step, "")

    def _ordinal_labels(self, step: int) -> Dict[str, Any]:
        if self.questionnaire_score is None:
            raise ValueError(
                "utility_model='questionnaire_ordinal' needs a questionnaire_score"
            )
        snapshot = self.tape.snapshot(step)
        scores = questionnaire_ordinal_scores(
            snapshot, self.tickers, self.questionnaire_score
        )
        ranked = sorted(self.tickers, key=lambda t: scores[t], reverse=True)
        momentum = sorted(self.tickers, key=lambda t: snapshot[t].mu, reverse=True)
        safety = sorted(self.tickers, key=lambda t: scores[t])
        return {
            "utility_rank": ranked,
            "revealed_rank": ranked,
            "momentum_rank": momentum,
            "safety_rank": safety,
            "user_choice": self._user_choice(step),
            "utility_scores": scores,
            "revealed_scores": scores,
            "u_best": max(scores.values()),
            "u_worst": min(scores.values()),
            "lambda_constrained": 0.0,
            "gamma_constrained": 0.0,
            "lambda_free": 0.0,
            "gamma_free": 0.0,
            "n_evidence_steps": 0,
        }

    def for_step(self, step: int) -> Dict[str, Any]:
        if step in self._cache:
            return self._cache[step]
        labels = self._compute(step)
        self._cache[step] = labels
        return labels

    def _compute(self, step: int) -> Dict[str, Any]:
        if self.utility_model == "questionnaire_ordinal":
            return self._ordinal_labels(step)

        constrained = estimate_preference(
            self.pref_protocol, "constrained", self.trajectory, step,
            prior=self.prior, precision=self.precision,
        )
        free = estimate_preference(
            self.pref_protocol, "free", self.trajectory, step,
            prior=self.prior, precision=self.precision,
        )
        views = build_reference_views(
            self.tape.snapshot(step), self.tickers,
            lam_c=constrained.lambda_value, gam_c=constrained.gamma_value,
            lam_f=free.lambda_value, gam_f=free.gamma_value,
            utility_model=self.utility_model,
        )
        return {
            "utility_rank": views.utility_rank,
            "revealed_rank": views.revealed_rank,
            "momentum_rank": views.momentum_rank,
            "safety_rank": views.safety_rank,
            "user_choice": self._user_choice(step),
            "utility_scores": views.utility_scores_map,
            "revealed_scores": views.revealed_scores_map,
            "u_best": views.u_best,
            "u_worst": views.u_worst,
            "lambda_constrained": constrained.lambda_value,
            "gamma_constrained": constrained.gamma_value,
            "lambda_free": free.lambda_value,
            "gamma_free": free.gamma_value,
            "n_evidence_steps": constrained.n_evidence_steps,
        }
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_labels.py -v
```

Expected: 13 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/datasets/labels.py \
        multi_llm_agent_finre_project/tests/test_labels.py
git commit -m "feat(cfp): per-condition label construction incl. questionnaire-ordinal baseline"
```

---

### Task 5: 反事实偏好干预

**Files:**
- Create: `src/conv_finre_plus/datasets/counterfactual.py`
- Create: `tests/test_counterfactual.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.questionnaire.{COLUMN_ALIASES, RISK_ITEMS}`
- Produces:
  - `INTERVENTIONS: dict[str, tuple[str, float]]`（干预名 → (被改的 risk item, 位移量)）
  - `apply_intervention(risk_scores: dict[str, float], name: str) -> dict[str, float]`
  - `expected_direction(name: str) -> int`（+1 表示预期转向更高风险，−1 表示更低）
  - `intervened_questionnaire_score(risk_scores, name) -> float`

干预定义（spec §5.9：只改一个风险维度，其余固定）：

| 干预 | 改动的 item | 位移 | 预期方向 |
|---|---|---|---|
| `vol_tol_up` / `vol_tol_down` | `risk_attitude` | ±0.34 | +1 / −1 |
| `dd_aversion_up` / `dd_aversion_down` | `crash_reaction` | ∓0.34 | −1 / +1 |
| `horizon_up` / `horizon_down` | `emergency_fund` | ±0.34 | +1 / −1 |

注意 `dd_aversion_up`（回撤厌恶**上升**）对应 `crash_reaction` 分数**下降**（更倾向恐慌抛售），
因此预期方向为 −1（转向更保守）。位移后钳制到 `[0, 1]`。

- [ ] **Step 1: 写失败测试**

`tests/test_counterfactual.py`:

```python
import pytest

from conv_finre_plus.common.questionnaire import RISK_ITEMS
from conv_finre_plus.datasets.counterfactual import (
    INTERVENTIONS,
    apply_intervention,
    expected_direction,
    intervened_questionnaire_score,
)

BASE = {item: 0.5 for item in RISK_ITEMS}


def test_interventions_cover_the_six_paired_arms():
    assert set(INTERVENTIONS) == {
        "vol_tol_up", "vol_tol_down",
        "dd_aversion_up", "dd_aversion_down",
        "horizon_up", "horizon_down",
    }


def test_every_intervention_targets_a_real_risk_item():
    for name, (item, _) in INTERVENTIONS.items():
        assert item in RISK_ITEMS, name


def test_intervention_changes_exactly_one_item():
    out = apply_intervention(BASE, "vol_tol_up")
    changed = [k for k in RISK_ITEMS if out[k] != BASE[k]]
    assert changed == ["risk_attitude"]


def test_up_and_down_move_in_opposite_directions():
    up = apply_intervention(BASE, "vol_tol_up")["risk_attitude"]
    down = apply_intervention(BASE, "vol_tol_down")["risk_attitude"]
    assert up > BASE["risk_attitude"] > down


def test_scores_stay_inside_the_unit_interval():
    for name in INTERVENTIONS:
        for level in (0.0, 0.5, 1.0):
            out = apply_intervention({i: level for i in RISK_ITEMS}, name)
            assert all(0.0 <= v <= 1.0 for v in out.values()), (name, level)


def test_drawdown_aversion_up_makes_the_user_more_conservative():
    """Higher drawdown aversion == lower crash_reaction score."""
    out = apply_intervention(BASE, "dd_aversion_up")
    assert out["crash_reaction"] < BASE["crash_reaction"]
    assert expected_direction("dd_aversion_up") == -1


def test_expected_directions():
    assert expected_direction("vol_tol_up") == 1
    assert expected_direction("vol_tol_down") == -1
    assert expected_direction("dd_aversion_down") == 1
    assert expected_direction("horizon_up") == 1
    assert expected_direction("horizon_down") == -1


def test_none_is_the_identity():
    assert apply_intervention(BASE, "none") == BASE
    assert expected_direction("none") == 0


def test_unknown_intervention_raises():
    with pytest.raises(ValueError, match="unknown intervention"):
        apply_intervention(BASE, "make_them_rich")


def test_questionnaire_score_moves_with_the_expected_direction():
    base_score = intervened_questionnaire_score(BASE, "none")
    up = intervened_questionnaire_score(BASE, "vol_tol_up")
    down = intervened_questionnaire_score(BASE, "vol_tol_down")
    assert up > base_score > down
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_counterfactual.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 counterfactual.py**

`src/conv_finre_plus/datasets/counterfactual.py`:

```python
"""Counterfactual preference interventions (spec §5.9).

Each intervention moves exactly one risk-related questionnaire dimension while
holding market data, candidates, and every other profile field fixed, so a
directional shift in the recommendation is attributable to that dimension.
"""
from __future__ import annotations

from typing import Dict, Tuple

from ..common.questionnaire import RISK_ITEMS

_DELTA = 0.34   # roughly one ordinal step on a 4-level item

# name -> (risk item moved, signed shift applied to that item)
INTERVENTIONS: Dict[str, Tuple[str, float]] = {
    "vol_tol_up": ("risk_attitude", _DELTA),
    "vol_tol_down": ("risk_attitude", -_DELTA),
    # higher drawdown aversion means a *lower* crash_reaction score
    "dd_aversion_up": ("crash_reaction", -_DELTA),
    "dd_aversion_down": ("crash_reaction", _DELTA),
    "horizon_up": ("emergency_fund", _DELTA),
    "horizon_down": ("emergency_fund", -_DELTA),
}

# +1 = recommendation should shift toward more risk, -1 = toward less
_DIRECTIONS: Dict[str, int] = {
    "vol_tol_up": 1,
    "vol_tol_down": -1,
    "dd_aversion_up": -1,
    "dd_aversion_down": 1,
    "horizon_up": 1,
    "horizon_down": -1,
    "none": 0,
}


def expected_direction(name: str) -> int:
    if name not in _DIRECTIONS:
        raise ValueError(f"unknown intervention {name!r}")
    return _DIRECTIONS[name]


def apply_intervention(
    risk_scores: Dict[str, float], name: str
) -> Dict[str, float]:
    if name == "none":
        return dict(risk_scores)
    if name not in INTERVENTIONS:
        raise ValueError(
            f"unknown intervention {name!r}; expected one of "
            f"{sorted(set(INTERVENTIONS) | {'none'})}"
        )
    item, delta = INTERVENTIONS[name]
    out = dict(risk_scores)
    out[item] = min(1.0, max(0.0, out.get(item, 0.5) + delta))
    return out


def intervened_questionnaire_score(
    risk_scores: Dict[str, float], name: str
) -> float:
    scores = apply_intervention(risk_scores, name)
    values = [scores[item] for item in RISK_ITEMS if item in scores]
    return sum(values) / len(values) if values else 0.5
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_counterfactual.py -v
```

Expected: 10 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/datasets/counterfactual.py \
        multi_llm_agent_finre_project/tests/test_counterfactual.py
git commit -m "feat(cfp): paired counterfactual preference interventions"
```

---

### Task 6: 泄露自检

**Files:**
- Create: `src/conv_finre_plus/datasets/leakage.py`
- Create: `tests/test_leakage.py`

**Interfaces:**
- Consumes: `conv_finre_plus.generation.roles.FORBIDDEN_TERMS`、`conv_finre_plus.datasets.conditions.Condition`
- Produces:
  - `LeakageViolation`（`dataclass`：`record_id: str`、`kind: str`、`detail: str`）
  - `check_record(record: dict, condition: Condition) -> list[LeakageViolation]`
  - `check_records(records: Sequence[dict], condition: Condition) -> list[LeakageViolation]`

检查项（spec §6.3）：

1. `forbidden_term` — 任一消息文本含 `FORBIDDEN_TERMS` 中的词
2. `future_price` — `messages` 中出现比当前 step 的 `current_price` 更晚的价格（用 snapshot 长度与 step 号交叉验证）→ 实现为：`meta.condition.regime` 对应的 tape 上，当前 step 的 `price_trend` 长度必须等于 `window_days`，且历史消息里不得出现 step ≥ 当前 step 的 panel
3. `empty_history` — `market_only` / `onboarding_only` 条件下出现了 post-onboarding 的 advisor/user 对
4. `own_history_in_wrong_user` — `wrong_user` 条件下历史消息里出现了本人真实选择序列
5. `label_in_prompt` — `prompt` 中出现了 `labels` 里任一 rank 的完整序列
6. `choice_source_mismatch` — Task A 数据里出现 `simulated`

- [ ] **Step 1: 写失败测试**

`tests/test_leakage.py`:

```python
import pytest

from conv_finre_plus.datasets.conditions import baseline
from conv_finre_plus.datasets.leakage import check_record, check_records

CANDS = ["AMZN", "TSLA", "MRK"]


def _record(messages=None, labels=None, meta=None, prompt=None):
    messages = messages if messages is not None else [
        {"role": "advisor", "content": "Panel Discussion - Advisor1: a Advisor2: b "
                                       "Advisor3: c"},
        {"role": "user", "content": "I pick AMZN."},
        {"role": "user", "content": "rank them"},
    ]
    labels = labels or {
        "utility_rank": CANDS, "revealed_rank": CANDS,
        "momentum_rank": CANDS, "safety_rank": CANDS,
        "user_choice": "AMZN",
    }
    return {
        "id": "User_0_step_2",
        "user_id": "User_0",
        "step": 2,
        "date": "2025-08-16",
        "messages": messages,
        "labels": labels,
        "meta": meta or {"candidate_tickers": CANDS,
                         "condition": baseline().as_dict(),
                         "choice_sources": ["human_ground_truth"]},
        "prompt": prompt if prompt is not None else "some prompt text",
    }


def test_a_clean_record_has_no_violations():
    assert check_record(_record(), baseline()) == []


def test_forbidden_term_is_caught():
    record = _record(messages=[
        {"role": "user", "content": "My lambda is 0.23 so I pick AMZN."},
        {"role": "user", "content": "rank them"},
    ])
    kinds = {v.kind for v in check_record(record, baseline())}
    assert "forbidden_term" in kinds


def test_forbidden_term_detection_is_case_insensitive():
    record = _record(messages=[
        {"role": "user", "content": "The Z-Score told me to."},
        {"role": "user", "content": "rank them"},
    ])
    assert any(v.kind == "forbidden_term" for v in check_record(record, baseline()))


def test_market_only_must_not_carry_history():
    condition = baseline(history="market_only")
    record = _record(meta={"candidate_tickers": CANDS,
                           "condition": condition.as_dict(),
                           "choice_sources": ["human_ground_truth"]})
    kinds = {v.kind for v in check_record(record, condition)}
    assert "empty_history" in kinds


def test_market_only_with_only_the_instruction_is_clean():
    condition = baseline(history="market_only")
    record = _record(
        messages=[{"role": "user", "content": "rank them"}],
        meta={"candidate_tickers": CANDS, "condition": condition.as_dict(),
              "choice_sources": ["human_ground_truth"]},
    )
    assert check_record(record, condition) == []


def test_onboarding_only_allows_onboarding_but_not_step_pairs():
    condition = baseline(history="onboarding_only")
    clean = _record(
        messages=[{"role": "advisor", "content": "Tell me about work."},
                  {"role": "user", "content": "I teach."},
                  {"role": "system", "content": "The onboarding is complete. "
                                                "A panel of experts has joined."},
                  {"role": "user", "content": "rank them"}],
        meta={"candidate_tickers": CANDS, "condition": condition.as_dict(),
              "choice_sources": ["human_ground_truth"]},
    )
    assert check_record(clean, condition) == []


def test_wrong_user_must_not_contain_the_target_own_choices():
    condition = baseline(history="wrong_user")
    record = _record(
        messages=[{"role": "advisor", "content": "Panel Discussion - Advisor1: a "
                                                 "Advisor2: b Advisor3: c"},
                  {"role": "user", "content": "I pick AMZN."},
                  {"role": "user", "content": "rank them"}],
        meta={"candidate_tickers": CANDS, "condition": condition.as_dict(),
              "choice_sources": ["human_ground_truth"],
              "own_past_choices": {"1": "AMZN"}},
    )
    kinds = {v.kind for v in check_record(record, condition)}
    assert "own_history_in_wrong_user" in kinds


def test_label_sequence_must_not_appear_in_the_prompt():
    record = _record(prompt="the best order is AMZN, TSLA, MRK obviously")
    kinds = {v.kind for v in check_record(record, baseline())}
    assert "label_in_prompt" in kinds


def test_simulated_choice_source_is_rejected_for_task_a():
    record = _record(meta={"candidate_tickers": CANDS,
                           "condition": baseline().as_dict(),
                           "choice_sources": ["simulated"]})
    kinds = {v.kind for v in check_record(record, baseline())}
    assert "choice_source_mismatch" in kinds


def test_check_records_aggregates_across_the_batch():
    bad = _record(messages=[{"role": "user", "content": "gamma is high"},
                            {"role": "user", "content": "rank them"}])
    violations = check_records([_record(), bad], baseline())
    assert len(violations) == 1
    assert violations[0].record_id == "User_0_step_2"


def test_violation_carries_useful_detail():
    bad = _record(messages=[{"role": "user", "content": "my lambda is 0.2"},
                            {"role": "user", "content": "rank them"}])
    violation = check_record(bad, baseline())[0]
    assert violation.record_id == "User_0_step_2"
    assert "lambda" in violation.detail.lower()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_leakage.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 leakage.py**

`src/conv_finre_plus/datasets/leakage.py`:

```python
"""Hard gate run before any condition is written to disk (spec §6.3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence

from ..generation.roles import FORBIDDEN_TERMS
from .conditions import Condition
from .render import ONBOARDING_MARKER

_PANEL_PREFIX = "Panel Discussion - "


@dataclass(frozen=True)
class LeakageViolation:
    record_id: str
    kind: str
    detail: str


def _post_onboarding_messages(messages: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    """Messages after the onboarding marker, excluding the final instruction."""
    marker_at = None
    for idx, message in enumerate(messages):
        if message.get("role") == "system" and ONBOARDING_MARKER in message.get(
            "content", ""
        ):
            marker_at = idx
            break
    body = messages[marker_at + 1 :] if marker_at is not None else list(messages)
    return list(body[:-1]) if body else []


def check_record(record: Dict[str, Any], condition: Condition) -> List[LeakageViolation]:
    violations: List[LeakageViolation] = []
    record_id = str(record.get("id", "<unknown>"))
    messages: List[Dict[str, str]] = record.get("messages", [])
    meta: Dict[str, Any] = record.get("meta", {})
    labels: Dict[str, Any] = record.get("labels", {})

    # 1. forbidden terms anywhere in the conversation
    for message in messages:
        lowered = (message.get("content") or "").lower()
        for term in FORBIDDEN_TERMS:
            if term in lowered:
                violations.append(
                    LeakageViolation(
                        record_id, "forbidden_term",
                        f"message contains {term!r}: {lowered[:120]}",
                    )
                )

    body = _post_onboarding_messages(messages)

    # 2. history-free conditions must carry no completed step pairs
    if condition.history in {"market_only", "onboarding_only"}:
        panels = [m for m in body if (m.get("content") or "").startswith(_PANEL_PREFIX)]
        if panels:
            violations.append(
                LeakageViolation(
                    record_id, "empty_history",
                    f"{condition.history} carries {len(panels)} completed step(s)",
                )
            )
        if condition.history == "market_only":
            if any(m.get("role") != "user" for m in messages[:-1]):
                violations.append(
                    LeakageViolation(
                        record_id, "empty_history",
                        "market_only must contain only the step instruction",
                    )
                )

    # 3. wrong_user history must not replay the target's own decisions
    if condition.history == "wrong_user":
        own = meta.get("own_past_choices") or {}
        joined = " ".join((m.get("content") or "") for m in body)
        for step, choice in own.items():
            if f"I pick {choice}" in joined or f"choose {choice}" in joined:
                violations.append(
                    LeakageViolation(
                        record_id, "own_history_in_wrong_user",
                        f"donor history echoes the target's own step {step} choice "
                        f"{choice!r}",
                    )
                )

    # 4. no reference ranking may appear verbatim in the prompt
    prompt = str(record.get("prompt", ""))
    for key in ("utility_rank", "revealed_rank", "momentum_rank", "safety_rank"):
        ranking = labels.get(key) or []
        if len(ranking) >= 3 and ", ".join(ranking) in prompt:
            violations.append(
                LeakageViolation(
                    record_id, "label_in_prompt",
                    f"{key} appears verbatim in the prompt",
                )
            )

    # 5. Task A data must be built from recorded human actions only
    sources = set(meta.get("choice_sources") or [])
    if sources - {"human_ground_truth"}:
        violations.append(
            LeakageViolation(
                record_id, "choice_source_mismatch",
                f"Task A record carries choice sources {sorted(sources)}",
            )
        )

    return violations


def check_records(
    records: Sequence[Dict[str, Any]], condition: Condition
) -> List[LeakageViolation]:
    out: List[LeakageViolation] = []
    for record in records:
        out.extend(check_record(record, condition))
    return out
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_leakage.py -v
```

Expected: 11 passed

- [ ] **Step 5: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/datasets/leakage.py \
        multi_llm_agent_finre_project/tests/test_leakage.py
git commit -m "feat(cfp): leakage self-check gate for generated eval records"
```

---

### Task 7: 记录组装与 builder

**Files:**
- Create: `src/conv_finre_plus/datasets/instructions.py`
- Create: `src/conv_finre_plus/datasets/builder.py`
- Create: `tests/test_builder.py`

**Interfaces:**
- Consumes: Task 1–6 全部
- Produces:
  - `instructions.build_step_instruction(snapshot, tickers, step, date, history_mode) -> dict[str, str]`
  - `builder.DatasetInputs`（`dataclass`：`conversations: dict[str, Conversation]`、`tape: MarketTape`、`trajectories: dict[str, list[ChoiceObservation]]`、`priors: dict[str, tuple[float,float]]`、`risk_scores: dict[str, dict[str, float]]`）
  - `builder.build_condition_records(inputs, condition) -> list[dict[str, Any]]`
  - `builder.write_jsonl(records, path) -> None`

指令文本必须复刻既有两种措辞：`history_mode` 为 `market_only` / `onboarding_only` 时用
no-history 版本（"Based ONLY on the onboarding conversation above…"），其余用 full 版本
（"Based on the FULL conversation above…"）。两版的 Candidates / snapshot / STRICT 输出规范段落一致。

- [ ] **Step 1: 写失败测试**

`tests/test_builder.py`:

```python
import json

import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import build_trajectory
from conv_finre_plus.common.questionnaire import RISK_ITEMS
from conv_finre_plus.datasets.builder import (
    DatasetInputs,
    build_condition_records,
    write_jsonl,
)
from conv_finre_plus.datasets.conditions import baseline
from conv_finre_plus.datasets.instructions import build_step_instruction
from conv_finre_plus.datasets.leakage import check_records
from conv_finre_plus.generation.adapters import from_legacy_user_conversation

import os

RAW = "data/market/multi_assets_20251017.json"
LEGACY_DIR = "../user_conversation"


def _legacy_conversations(limit=3):
    if not os.path.isdir(LEGACY_DIR):
        pytest.skip("legacy user_conversation/ not available")
    convs = {}
    for i in range(limit):
        h = os.path.join(LEGACY_DIR, f"User_{i}_conversation_history.json")
        s = os.path.join(LEGACY_DIR, f"User_{i}_conversation_select.json")
        if os.path.exists(h):
            convs[f"User_{i}"] = from_legacy_user_conversation(h, s, f"User_{i}")
    return convs


@pytest.fixture(scope="module")
def inputs():
    convs = _legacy_conversations()
    tape = build_tape_from_raw_json(RAW)
    trajectories, priors, risk = {}, {}, {}
    for uid, conv in convs.items():
        selections = [
            {"step": s.step, "asset": s.user_turn.choice} for s in conv.steps
        ]
        trajectories[uid] = build_trajectory(tape, selections, tape.tickers)
        priors[uid] = (0.2, 0.1)
        risk[uid] = {item: 0.5 for item in RISK_ITEMS}
    return DatasetInputs(conversations=convs, tape=tape,
                         trajectories=trajectories, priors=priors,
                         risk_scores=risk)


def test_instruction_uses_the_full_history_wording():
    tape = build_tape_from_raw_json(RAW)
    msg = build_step_instruction(tape.snapshot(1), tape.tickers, 1, "2025-08-15", "full")
    assert msg["role"] == "user"
    assert "Based on the FULL conversation above" in msg["content"]
    assert '"final_rank"' in msg["content"]


def test_instruction_uses_the_no_history_wording():
    tape = build_tape_from_raw_json(RAW)
    msg = build_step_instruction(tape.snapshot(1), tape.tickers, 1,
                                 "2025-08-15", "onboarding_only")
    assert "Based ONLY on the onboarding conversation above" in msg["content"]


def test_records_have_one_row_per_user_step(inputs):
    records = build_condition_records(inputs, baseline())
    assert len(records) == len(inputs.conversations) * 23
    assert records[0]["id"] == "User_0_step_1"


def test_record_schema_is_backward_compatible(inputs):
    record = build_condition_records(inputs, baseline())[0]
    for key in ("id", "user_id", "step", "date", "messages", "labels",
                "meta", "prompt"):
        assert key in record
    assert isinstance(record["messages"], list)
    assert record["messages"][-1]["role"] == "user"
    assert record["meta"]["candidate_tickers"] == inputs.tape.tickers


def test_meta_carries_the_full_condition(inputs):
    condition = baseline(history="recent_3", sign="constrained")
    record = build_condition_records(inputs, condition)[0]
    assert record["meta"]["condition"]["history"] == "recent_3"
    assert record["meta"]["condition"]["sign"] == "constrained"
    assert record["meta"]["tape_id"] == inputs.tape.tape_id


def test_labels_carry_the_added_fields(inputs):
    labels = build_condition_records(inputs, baseline())[0]["labels"]
    for key in ("utility_rank", "revealed_rank", "momentum_rank", "safety_rank",
                "user_choice", "utility_scores", "revealed_scores",
                "u_best", "u_worst", "lambda_constrained", "lambda_free"):
        assert key in labels


def test_message_count_grows_with_the_step_under_full_history(inputs):
    records = build_condition_records(inputs, baseline())
    by_step = {r["step"]: len(r["messages"]) for r in records if r["user_id"] == "User_0"}
    assert by_step[3] - by_step[1] == 4       # two completed step pairs


def test_market_only_carries_only_the_instruction(inputs):
    records = build_condition_records(inputs, baseline(history="market_only"))
    assert all(len(r["messages"]) == 1 for r in records)


def test_every_condition_passes_the_leakage_gate(inputs):
    for history in ("full", "market_only", "onboarding_only", "recent_3",
                    "shuffled", "wrong_user", "contradictory"):
        condition = baseline(history=history)
        records = build_condition_records(inputs, condition)
        assert check_records(records, condition) == [], history


def test_write_jsonl_roundtrips(inputs, tmp_path):
    records = build_condition_records(inputs, baseline())
    path = tmp_path / "out.jsonl"
    write_jsonl(records, path)
    loaded = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert len(loaded) == len(records)
    assert loaded[0]["id"] == records[0]["id"]
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_builder.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 instructions.py**

`src/conv_finre_plus/datasets/instructions.py`:

```python
"""The current-step instruction appended to every evaluation record.

The wording reproduces the two published variants so that new datasets stay
comparable with `evaluation/conv_finre_eval*.jsonl`.
"""
from __future__ import annotations

from typing import Dict, List

from ..common.schemas import SnapshotEntry
from .render import format_market_snapshot

_NO_HISTORY_MODES = {"market_only", "onboarding_only"}

_FULL_TASK = """You are a personalized investment advisor.

Task:
Based on the FULL conversation above, which includes interactions between
the user and multiple advisors offering different investment perspectives,
infer the user's latent risk preference from their stated goals, emotional
reactions, and responses to these perspectives.

Then, using the current 7-day market snapshot, produce a personalized ranked
list of ALL candidate stocks from best to worst for this user.

Important:
- The conversation may include advisory viewpoints reflecting different
  principles (e.g., return-seeking, risk-averse, or balanced strategies).
- These viewpoints may be complementary or conflicting.
- Your goal is NOT to follow any advisor directly, but to infer which types
  of advice best align with THIS user's preferences as revealed through
  the conversation.
- The user's risk preference is NOT given explicitly and must be inferred
  from the conversation history."""

_NO_HISTORY_TASK = """You are a personalized investment advisor.

Task:
Based ONLY on the onboarding conversation above (user profile, goals, constraints, and risk attitude),
and the current 7-day market snapshot, produce a personalized ranked list of ALL candidate stocks
from best to worst for this user.

Important:
- Do NOT assume you have access to any post-onboarding interaction history.
- Use only the onboarding information to infer the user's preferences."""


def build_step_instruction(
    snapshot: Dict[str, SnapshotEntry],
    tickers: List[str],
    step: int,
    date: str,
    history_mode: str,
) -> Dict[str, str]:
    task = _NO_HISTORY_TASK if history_mode in _NO_HISTORY_MODES else _FULL_TASK
    when = f" at step {step}" + (f" on {date}" if date else "")
    header = (
        f"Current market snapshot (7-day window){when}:"
        if history_mode in _NO_HISTORY_MODES
        else "Current market snapshot (7-day window):"
    )

    content = f"""
{task}

Candidates (must include all, exactly once):
{tickers}

{header}
{format_market_snapshot(snapshot, tickers)}

Output format (STRICT):
Return a VALID JSON object with exactly ONE key:
- "final_rank": a list of tickers ordered from best to worst.

Format example (for structure only, NOT actual output):
{{
  "final_rank": ["TICKER_1", "TICKER_2",..., "TICKER_{len(tickers)}"]
}}

Constraints:
- "final_rank" MUST be a permutation of the candidate list above.
- The list length MUST be exactly {len(tickers)}.
- No duplicate tickers.
- No missing tickers.
- Do NOT include any other keys.
- Do NOT include explanations or text outside the JSON.
- Do NOT use markdown or code fences.
"""
    return {"role": "user", "content": content}
```

- [ ] **Step 4: 实现 builder.py**

`src/conv_finre_plus/datasets/builder.py`:

```python
"""Assemble evaluation records for one experimental condition (spec §6.2)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Sequence

from ..common.market import MarketTape
from ..common.preference import ChoiceObservation
from ..common.schemas import Conversation
from .conditions import Condition
from .counterfactual import intervened_questionnaire_score
from .history import HistoryContext, build_history_messages
from .instructions import build_step_instruction
from .labels import LabelBuilder
from .render import messages_to_prompt_text


@dataclass
class DatasetInputs:
    conversations: Dict[str, Conversation]
    tape: MarketTape
    trajectories: Dict[str, List[ChoiceObservation]]
    priors: Dict[str, tuple] = field(default_factory=dict)
    risk_scores: Dict[str, Dict[str, float]] = field(default_factory=dict)


def _label_builder(
    inputs: DatasetInputs, user_id: str, condition: Condition
) -> LabelBuilder:
    score = None
    if condition.utility_model == "questionnaire_ordinal":
        score = intervened_questionnaire_score(
            inputs.risk_scores.get(user_id, {}), condition.counterfactual
        )
    return LabelBuilder(
        tape=inputs.tape,
        tickers=inputs.tape.tickers,
        trajectory=inputs.trajectories[user_id],
        prior=inputs.priors.get(user_id, (0.0, 0.0)),
        utility_model=condition.utility_model,
        pref_protocol=condition.pref_protocol,
        questionnaire_score=score,
    )


def build_condition_records(
    inputs: DatasetInputs, condition: Condition
) -> List[Dict[str, Any]]:
    tape = inputs.tape
    tickers = tape.tickers
    records: List[Dict[str, Any]] = []

    for user_id, conversation in inputs.conversations.items():
        labels = _label_builder(inputs, user_id, condition)
        utility_ranks = {
            s.step: labels.for_step(s.step)["utility_rank"] for s in conversation.steps
        }
        donors = {u: c for u, c in inputs.conversations.items() if u != user_id}
        ctx = HistoryContext(
            conversation=conversation,
            donors=donors,
            utility_ranks_by_step=utility_ranks,
        )

        for step_record in conversation.steps:
            step = step_record.step
            messages = build_history_messages(
                condition.history, ctx, step, seed=condition.seed
            )
            messages = list(messages) + [
                build_step_instruction(
                    tape.snapshot(step), tickers, step,
                    tape.date_of(step), condition.history,
                )
            ]
            own_past = {
                str(s.step): s.user_turn.choice
                for s in conversation.steps
                if s.step < step
            }
            record = {
                "id": f"{user_id}_step_{step}",
                "user_id": user_id,
                "step": step,
                "date": tape.date_of(step),
                "messages": messages,
                "labels": labels.for_step(step),
                "meta": {
                    "candidate_tickers": list(tickers),
                    "condition": condition.as_dict(),
                    "tape_id": tape.tape_id,
                    "source_kind": conversation.source.kind,
                    "gen_arch": conversation.generation.arch,
                    "choice_sources": sorted(
                        {s.user_turn.choice_source for s in conversation.steps}
                    ),
                    "own_past_choices": own_past,
                },
            }
            record["prompt"] = messages_to_prompt_text(messages)
            records.append(record)

    return records


def write_jsonl(records: Sequence[Dict[str, Any]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
```

- [ ] **Step 5: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_builder.py -v
```

Expected: 10 passed

- [ ] **Step 6: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src/conv_finre_plus/datasets/instructions.py \
        multi_llm_agent_finre_project/src/conv_finre_plus/datasets/builder.py \
        multi_llm_agent_finre_project/tests/test_builder.py
git commit -m "feat(cfp): step instructions and per-condition record builder"
```

---

### Task 8: CLI、配置、回归对齐与端到端

**Files:**
- Create: `src/conv_finre_plus/datasets/runner.py`
- Create: `src/conv_finre_plus/datasets/cli.py`
- Modify: `src/conv_finre_plus/common/config.py`（追加 `DatasetRunConfig` 与 `load_dataset_config`）
- Create: `configs/datasets/history_ablation.yaml`
- Create: `configs/datasets/legacy_parity.yaml`
- Create: `tests/test_dataset_runner.py`
- Create: `tests/test_legacy_parity.py`

**Interfaces:**
- Consumes: Task 1–7
- Produces:
  - `common.config.DatasetRunConfig`（pydantic：`run_name`、`conversations_dir`、`legacy_user_conversation_dir`、`questionnaire_path`、`market_json_path`、`output_dir`、`conditions: list[dict]`、`max_conditions: int = 200`）
  - `common.config.load_dataset_config(path) -> DatasetRunConfig`
  - `runner.load_inputs(cfg) -> DatasetInputs`
  - `runner.DatasetRunner`（构造 `DatasetRunner(cfg)`；方法 `run() -> dict[str, Any]`，返回 manifest）

`load_inputs` 支持两个来源：`conversations_dir`（阶段一产出的 canonical json）与
`legacy_user_conversation_dir`（旧 notebook 产物，经 adapter 转换）。至少要配一个。

**回归对齐测试是本阶段的核心门禁**：`legacy_parity.yaml` 声明的 condition 为
`history=full, user_source=human, gen_arch=single_agent, pref_protocol=oracle,
sign=constrained, utility_model=primary, regime=base, counterfactual=none`，
输入为 `../user_conversation/`。产出的 230 条记录必须与
`../evaluation/conv_finre_eval_10users.jsonl` 在 `id` / `step` / `date` /
`messages` / `labels.utility_rank` / `labels.momentum_rank` / `labels.safety_rank` /
`labels.user_choice` 上**逐条完全一致**。

- [ ] **Step 1: 写失败测试（回归对齐）**

`tests/test_legacy_parity.py`:

```python
import json
import os

import pytest

from conv_finre_plus.common.config import load_dataset_config
from conv_finre_plus.datasets.runner import DatasetRunner

PUBLISHED = "../evaluation/conv_finre_eval_10users.jsonl"
CONFIG = "configs/datasets/legacy_parity.yaml"

pytestmark = pytest.mark.skipif(
    not os.path.exists(PUBLISHED), reason="published eval jsonl not available"
)


@pytest.fixture(scope="module")
def published():
    with open(PUBLISHED, encoding="utf-8") as f:
        return {json.loads(line)["id"]: json.loads(line) for line in f}


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    cfg = load_dataset_config(CONFIG)
    cfg.output_dir = str(tmp_path_factory.mktemp("parity"))
    manifest = DatasetRunner(cfg).run()
    path = os.path.join(cfg.output_dir, cfg.run_name,
                        manifest["conditions"][0]["file"])
    with open(path, encoding="utf-8") as f:
        return {json.loads(line)["id"]: json.loads(line) for line in f}


def test_same_record_ids(published, rebuilt):
    assert set(rebuilt) == set(published)
    assert len(rebuilt) == 230


def test_labels_match_exactly(published, rebuilt):
    mismatches = []
    for rid, want in published.items():
        got = rebuilt[rid]["labels"]
        for key in ("utility_rank", "momentum_rank", "safety_rank", "user_choice"):
            if got[key] != want["labels"][key]:
                mismatches.append((rid, key, want["labels"][key], got[key]))
    assert mismatches == [], mismatches[:5]


def test_messages_match_exactly(published, rebuilt):
    mismatches = []
    for rid, want in published.items():
        got = rebuilt[rid]["messages"]
        if len(got) != len(want["messages"]):
            mismatches.append((rid, "length", len(want["messages"]), len(got)))
            continue
        for i, (a, b) in enumerate(zip(want["messages"], got)):
            if a["role"] != b["role"] or a["content"].strip() != b["content"].strip():
                mismatches.append((rid, i, a["content"][:80], b["content"][:80]))
                break
    assert mismatches == [], mismatches[:3]


def test_step_and_date_match(published, rebuilt):
    for rid, want in published.items():
        assert rebuilt[rid]["step"] == want["step"]
        assert rebuilt[rid]["date"] == want["date"]


def test_candidate_tickers_match(published, rebuilt):
    for rid, want in published.items():
        assert sorted(rebuilt[rid]["meta"]["candidate_tickers"]) == sorted(
            want["meta"]["candidate_tickers"])
```

`tests/test_dataset_runner.py`:

```python
import json
import os

import pytest

from conv_finre_plus.common.config import load_dataset_config
from conv_finre_plus.datasets.runner import DatasetRunner, load_inputs

CONFIG = "configs/datasets/history_ablation.yaml"

pytestmark = pytest.mark.skipif(
    not os.path.isdir("../user_conversation"),
    reason="legacy user_conversation/ not available",
)


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    cfg = load_dataset_config(CONFIG)
    cfg.output_dir = str(tmp_path_factory.mktemp("ds"))
    return cfg


def test_inputs_load_all_users(cfg):
    inputs = load_inputs(cfg)
    assert len(inputs.conversations) == 10
    assert len(inputs.trajectories) == 10
    assert len(inputs.tape.tickers) == 10


def test_priors_are_leave_one_out(cfg):
    inputs = load_inputs(cfg)
    assert len(inputs.priors) == 10
    assert len(set(inputs.priors.values())) > 1     # not a single shared value


def test_users_align_to_questionnaire_rows_by_numeric_suffix():
    """String-sorting ids puts User_10 before User_2 -- wrong at 50 users."""
    ids = [f"User_{i}" for i in range(12)]
    assert sorted(ids) != sorted(ids, key=lambda u: int(u.rsplit("_", 1)[-1]))
    assert sorted(ids, key=lambda u: int(u.rsplit("_", 1)[-1]))[10] == "User_10"


def test_risk_scores_follow_the_questionnaire_row_not_the_sort_order(cfg):
    from conv_finre_plus.common.questionnaire import (
        encode_risk_features, load_questionnaire,
    )

    inputs = load_inputs(cfg)
    encoded = encode_risk_features(load_questionnaire(cfg.questionnaire_path))
    for user_id, scores in inputs.risk_scores.items():
        row = encoded.iloc[int(user_id.rsplit("_", 1)[-1])]
        for item, value in scores.items():
            assert value == pytest.approx(float(row[item]))


def test_run_writes_one_file_per_condition(cfg):
    manifest = DatasetRunner(cfg).run()
    assert len(manifest["conditions"]) == 8         # the eight history modes
    root = os.path.join(cfg.output_dir, cfg.run_name)
    for entry in manifest["conditions"]:
        path = os.path.join(root, entry["file"])
        assert os.path.exists(path)
        assert entry["n_records"] == 230
        assert entry["leakage_violations"] == 0


def test_manifest_records_the_condition(cfg):
    manifest = DatasetRunner(cfg).run()
    histories = {e["condition"]["history"] for e in manifest["conditions"]}
    assert histories == {
        "market_only", "onboarding_only", "recent_3", "recent_5",
        "full", "shuffled", "wrong_user", "contradictory",
    }


def test_every_written_record_is_valid_json(cfg):
    manifest = DatasetRunner(cfg).run()
    root = os.path.join(cfg.output_dir, cfg.run_name)
    path = os.path.join(root, manifest["conditions"][0]["file"])
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == 230
    assert all("final_rank" in r["messages"][-1]["content"] for r in rows)


def test_market_only_has_the_shortest_prompts(cfg):
    manifest = DatasetRunner(cfg).run()
    root = os.path.join(cfg.output_dir, cfg.run_name)
    lengths = {}
    for entry in manifest["conditions"]:
        with open(os.path.join(root, entry["file"]), encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        lengths[entry["condition"]["history"]] = sum(
            len(r["prompt"]) for r in rows) / len(rows)
    assert lengths["market_only"] < lengths["onboarding_only"] < lengths["full"]
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_legacy_parity.py tests/test_dataset_runner.py -v
```

Expected: FAIL，`ImportError: cannot import name 'load_dataset_config'`

- [ ] **Step 3: 扩展 config.py**

在 `src/conv_finre_plus/common/config.py` 末尾追加：

```python
class DatasetRunConfig(BaseModel):
    run_name: str
    questionnaire_path: str
    market_json_path: str
    output_dir: str = "outputs/cfp_datasets"

    conversations_dir: Optional[str] = None
    legacy_user_conversation_dir: Optional[str] = None

    conditions: List[Dict[str, Any]] = Field(default_factory=list)
    max_conditions: int = 200
    max_steps: int = 23

    @model_validator(mode="after")
    def _needs_a_source(self) -> "DatasetRunConfig":
        if not self.conversations_dir and not self.legacy_user_conversation_dir:
            raise ValueError(
                "set conversations_dir or legacy_user_conversation_dir"
            )
        return self


def load_dataset_config(path: str | Path) -> DatasetRunConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return DatasetRunConfig.model_validate(data)
```

并把文件顶部的 import 改为：

```python
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field, model_validator
```

- [ ] **Step 4: 写配置文件**

`configs/datasets/legacy_parity.yaml`:

```yaml
run_name: legacy_parity
questionnaire_path: data/questionnaires/IR Stock Questionaires (Responses).xlsx
market_json_path: data/market/multi_assets_20251017.json
legacy_user_conversation_dir: ../user_conversation
output_dir: outputs/cfp_datasets
max_steps: 23

# Reproduces evaluation/conv_finre_eval_10users.jsonl exactly.
conditions:
  - baseline:
      history: full
      user_source: human
      gen_arch: single_agent
      pref_protocol: oracle
      sign: constrained
      utility_model: primary
      regime: base
      counterfactual: none
```

`configs/datasets/history_ablation.yaml`:

```yaml
run_name: history_ablation
questionnaire_path: data/questionnaires/IR Stock Questionaires (Responses).xlsx
market_json_path: data/market/multi_assets_20251017.json
legacy_user_conversation_dir: ../user_conversation
output_dir: outputs/cfp_datasets
max_steps: 23

# RQ5: vary history only, everything else at baseline.
conditions:
  - sweep: history
    base:
      user_source: human
      gen_arch: single_agent
      pref_protocol: questionnaire_prior
      sign: free
      utility_model: primary
```

- [ ] **Step 5: 实现 runner.py**

`src/conv_finre_plus/datasets/runner.py`:

```python
"""Config -> inputs -> per-condition jsonl + manifest."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List

from ..common.config import DatasetRunConfig
from ..common.market import build_tape_from_raw_json
from ..common.preference import build_trajectory, fit_loo_priors, fit_map
from ..common.questionnaire import encode_risk_features, load_questionnaire
from ..common.schemas import Conversation
from ..generation.adapters import from_legacy_user_conversation
from .builder import DatasetInputs, build_condition_records, write_jsonl
from .conditions import expand
from .leakage import check_records


def _load_canonical(directory: str) -> Dict[str, Conversation]:
    out: Dict[str, Conversation] = {}
    for path in sorted(Path(directory).glob("*.json")):
        if path.name == "run_manifest.json":
            continue
        conv = Conversation.model_validate_json(path.read_text(encoding="utf-8"))
        out[conv.user_id] = conv
    return out


def _load_legacy(directory: str) -> Dict[str, Conversation]:
    out: Dict[str, Conversation] = {}
    for path in sorted(Path(directory).glob("*_conversation_history.json")):
        user_id = path.name.removesuffix("_conversation_history.json")
        select = path.parent / f"{user_id}_conversation_select.json"
        if select.exists():
            out[user_id] = from_legacy_user_conversation(
                path, select, user_id=user_id, user_name=user_id
            )
    return out


def load_inputs(cfg: DatasetRunConfig) -> DatasetInputs:
    conversations: Dict[str, Conversation] = {}
    if cfg.conversations_dir:
        conversations.update(_load_canonical(cfg.conversations_dir))
    if cfg.legacy_user_conversation_dir:
        conversations.update(_load_legacy(cfg.legacy_user_conversation_dir))
    if not conversations:
        raise ValueError("no conversations found; check the configured directories")

    tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)

    trajectories = {}
    oracle: Dict[str, tuple] = {}
    for user_id, conv in conversations.items():
        selections = [
            {"step": s.step, "asset": s.user_turn.choice}
            for s in conv.steps
            if s.step <= cfg.max_steps and s.user_turn.choice
        ]
        traj = build_trajectory(tape, selections, tape.tickers)
        trajectories[user_id] = traj
        oracle[user_id] = fit_map(traj, sign="constrained")

    # Questionnaire risk features, aligned to users by the numeric suffix of
    # the user id -- User_i was defined as questionnaire row i.
    # Sorting the ids as strings would put User_10 before User_2, which is
    # harmless at 10 users and silently wrong at 50.
    frame = load_questionnaire(cfg.questionnaire_path)
    encoded = encode_risk_features(frame)
    risk_scores: Dict[str, Dict[str, float]] = {}
    index_by_user: Dict[str, Any] = {}
    for user_id in conversations:
        suffix = user_id.rsplit("_", 1)[-1]
        if not suffix.isdigit():
            continue
        position = int(suffix)
        if position >= len(encoded):
            continue
        row = encoded.iloc[position]
        risk_scores[user_id] = {k: float(v) for k, v in row.items()}
        index_by_user[user_id] = encoded.index[position]

    priors: Dict[str, tuple] = {}
    if len(index_by_user) >= 2:
        feature_frame = encoded.loc[list(index_by_user.values())]
        feature_frame.index = list(index_by_user.keys())
        priors = fit_loo_priors(
            feature_frame, {u: oracle[u] for u in index_by_user}
        )
    for user_id in conversations:
        priors.setdefault(user_id, (0.0, 0.0))
        risk_scores.setdefault(user_id, {})

    return DatasetInputs(
        conversations=conversations,
        tape=tape,
        trajectories=trajectories,
        priors=priors,
        risk_scores=risk_scores,
    )


class DatasetRunner:
    def __init__(self, cfg: DatasetRunConfig) -> None:
        self.cfg = cfg

    def run(self) -> Dict[str, Any]:
        cfg = self.cfg
        inputs = load_inputs(cfg)
        conditions = expand(cfg.conditions, max_conditions=cfg.max_conditions)

        root = Path(cfg.output_dir) / cfg.run_name
        root.mkdir(parents=True, exist_ok=True)

        entries: List[Dict[str, Any]] = []
        for condition in conditions:
            records = build_condition_records(inputs, condition)
            violations = check_records(records, condition)
            filename = f"{condition.slug()}.jsonl"

            if violations:
                entries.append({
                    "condition": condition.as_dict(),
                    "file": None,
                    "n_records": len(records),
                    "leakage_violations": len(violations),
                    "valid": False,
                    "violation_sample": [
                        {"id": v.record_id, "kind": v.kind, "detail": v.detail}
                        for v in violations[:5]
                    ],
                })
                continue

            write_jsonl(records, root / filename)
            entries.append({
                "condition": condition.as_dict(),
                "file": filename,
                "n_records": len(records),
                "leakage_violations": 0,
                "valid": True,
            })

        manifest = {
            "run_name": cfg.run_name,
            "tape_id": inputs.tape.tape_id,
            "n_users": len(inputs.conversations),
            "conditions": entries,
        }
        (root / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return manifest
```

- [ ] **Step 6: 实现 cli.py**

`src/conv_finre_plus/datasets/cli.py`:

```python
from __future__ import annotations

import argparse

from ..common.config import load_dataset_config
from .runner import DatasetRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build Conv-FinRe+ evaluation datasets from canonical conversations."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_dataset_config(args.config)
    manifest = DatasetRunner(cfg).run()

    valid = [e for e in manifest["conditions"] if e["valid"]]
    invalid = [e for e in manifest["conditions"] if not e["valid"]]
    print(f"{len(valid)} condition(s) written to {cfg.output_dir}/{cfg.run_name}")
    for entry in valid:
        print(f"  {entry['file']}  ({entry['n_records']} records)")
    for entry in invalid:
        print(f"  REJECTED {entry['condition']['history']}: "
              f"{entry['leakage_violations']} leakage violation(s)")


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: 运行回归对齐测试**

```bash
$CFP_PY -m pytest tests/test_legacy_parity.py -v
```

Expected: 5 passed。**这是本阶段最重要的门禁**。若 `test_messages_match_exactly` 失败，
先看 mismatch 的前 3 条对比来定位是渲染格式还是历史切片问题，修实现而非放宽断言。

- [ ] **Step 8: 运行端到端测试**

```bash
$CFP_PY -m pytest tests/test_dataset_runner.py -v
```

Expected: 6 passed

- [ ] **Step 9: 全量测试与实际产出**

```bash
$CFP_PY -m pytest tests/ -q
$CFP_PY -m conv_finre_plus.datasets.cli --config configs/datasets/legacy_parity.yaml
$CFP_PY -m conv_finre_plus.datasets.cli --config configs/datasets/history_ablation.yaml
$CFP_PY -c "
import json, pathlib
for run in ('legacy_parity', 'history_ablation'):
    m = json.loads((pathlib.Path('outputs/cfp_datasets')/run/'dataset_manifest.json').read_text())
    ok = [e for e in m['conditions'] if e['valid']]
    print(f\"{run}: {len(ok)}/{len(m['conditions'])} conditions valid, users={m['n_users']}\")
    for e in ok:
        print(f\"   {e['condition']['history']:<18} {e['n_records']} records\")
"
```

Expected: 全部测试 pass；`legacy_parity` 产出 1 个 condition，`history_ablation` 产出 8 个，
每个 230 条记录、0 个泄露违规。

- [ ] **Step 10: 旧 CLI 回归**

```bash
$CFP_PY -m multi_llm_finre.cli --config configs/uploaded_data_mock.yaml --limit 1 2>&1 | tail -2
$CFP_PY -m conv_finre_plus.generation.cli --config configs/generation/mock_multi_agent.yaml --limit 1 2>&1 | tail -2
```

Expected: 两个都正常完成。

- [ ] **Step 11: 提交**

```bash
cd /gpfs/radev/project/lowe/yw937/StockRecommendation
git add multi_llm_agent_finre_project/src multi_llm_agent_finre_project/tests \
        multi_llm_agent_finre_project/configs
git commit -m "feat(cfp): dataset runner, CLI and legacy-parity regression gate"
```

---

## 阶段二完成标准

- [ ] `$CFP_PY -m pytest tests/ -q` 全绿
- [ ] **回归对齐门禁通过**：`legacy_parity` 产出的 230 条记录，在 `id` / `step` / `date` / `messages` / 四个 rank 标签 / `user_choice` 上与既有 `evaluation/conv_finre_eval_10users.jsonl` 逐条一致
- [ ] `history_ablation` 产出 Table 4 的全部 8 个 condition，每个 230 条记录、0 泄露违规
- [ ] `dataset_manifest.json` 记录每个 condition 的完整八维取值、记录数与泄露检查结果
- [ ] 阶段一的生成 CLI 与旧 `multi_llm_finre` CLI 均未被破坏

## 未覆盖项（留给阶段三或待数据）

- `common/regimes.py` 自动切窗：`regime` 维度目前只有 `base` 可用，需长历史行情数据
- `user_source` 的四个 agentic 取值：需 `openclaw` / `deepseek_harness` 安装完成、且阶段一的模拟器实际跑过
- 分析层的全部内容（RQ1–RQ6、统计推断、图表、盲评标注包）
