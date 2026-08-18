# Conv-FinRe+ 阶段一（生成层）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建立 `conv_finre_plus` 的共享底座与生成层，能把问卷 + 真人轨迹 + 市场数据转成统一的 canonical conversation，支持多智能体/单智能体两条配对生成臂与三个 agentic user 模拟器。

**Architecture:** 三层包中的 `common/` + `generation/`。`common/` 提供 market tape、效用族、λ/γ 四协议×二符号估计、五视图参考排序、内容寻址缓存；`generation/` 在其上实现代码层 evidence 白名单、五角色管线、单智能体配对臂、agentic CLI provider 与旧格式适配器。全部生成器输出同一个 canonical schema，下游阶段二只认这个 schema。

**Tech Stack:** Python 3.12、pydantic 2、numpy 2、scipy 1.16、pandas 3、scikit-learn 1.7、PyYAML、pytest 9

**Spec:** `docs/superpowers/specs/2026-08-18-conv-finre-plus-design.md`

## Global Constraints

- Python 解释器一律用 `/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python`。为方便，先在仓库根执行一次 `export CFP_PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python`，后续命令用 `$CFP_PY`。
- 工作目录一律为 `/gpfs/radev/project/lowe/yw937/StockRecommendation/multi_llm_agent_finre_project`。
- `export PYTHONPATH=./src`，包导入路径为 `conv_finre_plus.*`。
- 既有 `src/multi_llm_finre/` **不得改动**（`.env` 相关改动已完成，除此之外保持原样），旧 CLI 必须继续可用。
- λ/γ 标定正式口径（spec §1-D7）：跨截面 z-score 特征 + 高斯先验惩罚 + L-BFGS-B。约束版 bounds `(0, 20)`，符号自由版 bounds `(-20, 20)`。
- 默认先验精度（对应原 L2 系数）`precision = 0.01`。
- 决策步数 `n_steps = 23`，回看窗口 `window_days = 7`，候选资产 10 支。
- 五视图命名固定为：`user_choice`、`utility_rank`（约束版）、`revealed_rank`（符号自由版）、`momentum_rank`、`safety_rank`（用约束版参数）。
- 每个 step 的 `choice_source` 只能是 `human_ground_truth` 或 `simulated`，不得留空。
- 所有新增测试放在 `tests/`，用 pytest。每个 Task 结束时提交一次。
- 不得把 API key 写进任何被 git 跟踪的文件；密钥一律经 `.env` → 环境变量。

---

### Task 1: 包骨架与 canonical schemas

**Files:**
- Create: `src/conv_finre_plus/__init__.py`
- Create: `src/conv_finre_plus/common/__init__.py`
- Create: `src/conv_finre_plus/common/schemas.py`
- Create: `tests/__init__.py`
- Create: `tests/test_schemas.py`

**Interfaces:**
- Consumes: 无
- Produces: `conv_finre_plus.common.schemas` 导出 `SnapshotEntry`、`PreferenceEstimate`、`AdvisorTurn`、`AdvisorPanel`、`UserTurn`、`CriticReport`、`RoleCall`、`StepRecord`、`SourceInfo`、`GenerationInfo`、`MarketInfo`、`Conversation`、常量 `SCHEMA_VERSION = "cfp-1"`

- [ ] **Step 1: 写失败测试**

`tests/test_schemas.py`:

```python
import pytest
from pydantic import ValidationError

from conv_finre_plus.common.schemas import (
    SCHEMA_VERSION,
    AdvisorPanel,
    AdvisorTurn,
    Conversation,
    GenerationInfo,
    MarketInfo,
    PreferenceEstimate,
    SnapshotEntry,
    SourceInfo,
    StepRecord,
    UserTurn,
)


def _snapshot():
    return {
        "AMZN": SnapshotEntry(mu=0.006, var=1.4e-4, mdd=0.008, ret_7d=0.039,
                              vol=0.0117, current_price=230.98,
                              price_trend=[222.31, 223.13, 222.69, 221.30,
                                           221.47, 224.56, 230.98]),
        "TSLA": SnapshotEntry(mu=0.008, var=1.9e-4, mdd=0.015, ret_7d=0.049,
                              vol=0.0139, current_price=335.58,
                              price_trend=[319.91, 322.27, 329.65, 339.03,
                                           340.84, 339.38, 335.58]),
    }


def _step(choice_source="human_ground_truth"):
    return StepRecord(
        step=1,
        date="2025-08-15",
        market_snapshot=_snapshot(),
        preference_used_in_generation=PreferenceEstimate(
            protocol="oracle", sign="constrained",
            lambda_value=0.23, gamma_value=0.13, n_evidence_steps=23),
        advisor_panel=AdvisorPanel(
            utility_advisor=AdvisorTurn(msg="u", rank=["AMZN", "TSLA"]),
            momentum_advisor=AdvisorTurn(msg="m", rank=["TSLA", "AMZN"]),
            safety_advisor=AdvisorTurn(msg="s", rank=["AMZN", "TSLA"]),
        ),
        user_turn=UserTurn(msg="I pick AMZN", choice="AMZN",
                           choice_source=choice_source),
    )


def test_schema_version_is_cfp1():
    assert SCHEMA_VERSION == "cfp-1"


def test_conversation_roundtrips_through_json():
    conv = Conversation(
        user_id="User_0", user_name="Yan Wang",
        source=SourceInfo(kind="human", run_idx=0),
        generation=GenerationInfo(arch="multi_agent", mode="realization",
                                  config_fingerprint="sha256:abc"),
        market=MarketInfo(tape_id="tape-1", regime="base",
                          candidates=["AMZN", "TSLA"]),
        onboarding=[{"role": "advisor", "content": "hi"},
                    {"role": "user", "content": "hello"}],
        steps=[_step()],
    )
    restored = Conversation.model_validate_json(conv.model_dump_json())
    assert restored.schema_version == "cfp-1"
    assert restored.steps[0].user_turn.choice == "AMZN"
    assert restored.steps[0].market_snapshot["TSLA"].mu == pytest.approx(0.008)


def test_choice_source_must_be_a_known_value():
    with pytest.raises(ValidationError):
        _step(choice_source="guessed")


def test_advisor_rank_must_not_contain_duplicates():
    with pytest.raises(ValidationError):
        AdvisorTurn(msg="x", rank=["AMZN", "AMZN"])


def test_price_trend_must_be_non_empty():
    with pytest.raises(ValidationError):
        SnapshotEntry(mu=0.0, var=0.0, mdd=0.0, ret_7d=0.0, vol=0.0,
                      current_price=1.0, price_trend=[])
```

- [ ] **Step 2: 运行测试确认失败**

```bash
export CFP_PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python
export PYTHONPATH=./src
$CFP_PY -m pytest tests/test_schemas.py -v
```

Expected: FAIL，`ModuleNotFoundError: No module named 'conv_finre_plus'`

- [ ] **Step 3: 建包并实现 schemas**

```bash
mkdir -p src/conv_finre_plus/common tests
touch src/conv_finre_plus/__init__.py src/conv_finre_plus/common/__init__.py tests/__init__.py
```

`src/conv_finre_plus/common/schemas.py`:

```python
"""Canonical data contracts shared by every Conv-FinRe+ layer."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = "cfp-1"

SourceKind = Literal["human", "claude_code", "codex", "openclaw"]
GenerationArch = Literal["multi_agent", "single_agent"]
GenerationMode = Literal["realization", "simulation"]
ChoiceSource = Literal["human_ground_truth", "simulated"]
PreferenceProtocol = Literal[
    "prefix_only", "questionnaire_only", "questionnaire_prior", "oracle"
]
PreferenceSign = Literal["constrained", "free"]


class SnapshotEntry(BaseModel):
    """Per-ticker market features for one decision step."""

    mu: float
    var: float
    mdd: float
    ret_7d: float
    vol: float
    current_price: float
    price_trend: List[float]

    @field_validator("price_trend")
    @classmethod
    def _non_empty(cls, v: List[float]) -> List[float]:
        if not v:
            raise ValueError("price_trend must not be empty")
        return v


class PreferenceEstimate(BaseModel):
    protocol: PreferenceProtocol
    sign: PreferenceSign
    lambda_value: float
    gamma_value: float
    n_evidence_steps: int = 0


class AdvisorTurn(BaseModel):
    msg: str
    rank: List[str]

    @field_validator("rank")
    @classmethod
    def _no_duplicates(cls, v: List[str]) -> List[str]:
        if len(set(v)) != len(v):
            raise ValueError("rank must not contain duplicate tickers")
        return v


class AdvisorPanel(BaseModel):
    utility_advisor: AdvisorTurn
    momentum_advisor: AdvisorTurn
    safety_advisor: AdvisorTurn


class UserTurn(BaseModel):
    msg: str
    choice: str
    choice_source: ChoiceSource


class CriticReport(BaseModel):
    violations: List[str] = Field(default_factory=list)
    n_regenerations: int = 0


class RoleCall(BaseModel):
    role: str
    provider: str
    model: str
    evidence_hash: str


class StepRecord(BaseModel):
    step: int
    date: str
    market_snapshot: Dict[str, SnapshotEntry]
    preference_used_in_generation: PreferenceEstimate
    advisor_panel: AdvisorPanel
    user_turn: UserTurn
    critic: CriticReport = Field(default_factory=CriticReport)
    provenance: List[RoleCall] = Field(default_factory=list)


class SourceInfo(BaseModel):
    kind: SourceKind
    run_idx: int = 0


class HarnessInfo(BaseModel):
    name: str
    version: Optional[str] = None
    model: Optional[str] = None
    settings: Dict[str, Any] = Field(default_factory=dict)
    executed_at: Optional[str] = None


class GenerationInfo(BaseModel):
    arch: GenerationArch
    mode: GenerationMode
    config_fingerprint: str
    harness: Optional[HarnessInfo] = None


class MarketInfo(BaseModel):
    tape_id: str
    regime: str = "base"
    candidates: List[str]


class Conversation(BaseModel):
    schema_version: str = SCHEMA_VERSION
    user_id: str
    user_name: str
    source: SourceInfo
    generation: GenerationInfo
    market: MarketInfo
    onboarding: List[Dict[str, str]]
    steps: List[StepRecord]
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_schemas.py -v
```

Expected: 5 passed

- [ ] **Step 5: 确认旧 CLI 未被破坏**

```bash
$CFP_PY -c "import multi_llm_finre.cli; print('legacy import OK')"
```

Expected: `legacy import OK`

- [ ] **Step 6: 提交**

```bash
git add src/conv_finre_plus tests/__init__.py tests/test_schemas.py
git commit -m "feat(cfp): canonical conversation schemas"
```

---

### Task 2: market tape 构建

**Files:**
- Create: `src/conv_finre_plus/common/market.py`
- Create: `tests/test_market.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.schemas.SnapshotEntry`
- Produces: `max_drawdown(prices: Sequence[float]) -> float`、`cross_sectional_zscore(x: np.ndarray) -> np.ndarray`、`MarketTape` 数据类（属性 `tape_id: str`、`tickers: list[str]`、`dates: list[str]`、`n_steps: int`；方法 `snapshot(step: int) -> dict[str, SnapshotEntry]`、`date_of(step: int) -> str`）、`build_tape_from_raw_json(path: str | Path, window_days: int = 7, n_steps: int = 23) -> MarketTape`

- [ ] **Step 1: 写失败测试**

`tests/test_market.py`:

```python
import math

import numpy as np
import pytest

from conv_finre_plus.common.market import (
    MarketTape,
    build_tape_from_raw_json,
    cross_sectional_zscore,
    max_drawdown,
)

RAW = "data/market/multi_assets_20251017.json"


def test_max_drawdown_of_monotonic_rise_is_zero():
    assert max_drawdown([1.0, 2.0, 3.0]) == pytest.approx(0.0)


def test_max_drawdown_uses_peak_to_trough():
    # peak 10 -> trough 6  =>  0.4
    assert max_drawdown([5.0, 10.0, 6.0, 8.0]) == pytest.approx(0.4)


def test_max_drawdown_of_short_series_is_zero():
    assert max_drawdown([]) == 0.0
    assert max_drawdown([3.0]) == 0.0


def test_cross_sectional_zscore_is_standardised():
    z = cross_sectional_zscore(np.array([1.0, 2.0, 3.0, 4.0]))
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std() == pytest.approx(1.0)


def test_cross_sectional_zscore_handles_constant_input():
    z = cross_sectional_zscore(np.array([2.0, 2.0, 2.0]))
    assert np.allclose(z, 0.0)


def test_tape_has_expected_shape():
    tape = build_tape_from_raw_json(RAW)
    assert tape.n_steps == 23
    assert len(tape.tickers) == 10
    assert tape.tickers == sorted(tape.tickers)
    assert tape.tape_id.startswith("sha256:")


def test_snapshot_matches_legacy_reference_values():
    """Step 1 AMZN values must reproduce the numbers already published in
    evaluation/conv_finre_eval_10users.jsonl."""
    tape = build_tape_from_raw_json(RAW)
    snap = tape.snapshot(1)
    amzn = snap["AMZN"]
    assert len(amzn.price_trend) == 7
    assert amzn.mu == pytest.approx(0.00646406, rel=1e-5)
    assert amzn.var == pytest.approx(0.000136391, rel=1e-5)
    assert amzn.mdd == pytest.approx(0.0082015, rel=1e-5)
    assert amzn.ret_7d == pytest.approx(0.0390, abs=1e-4)
    assert amzn.current_price == pytest.approx(230.98, abs=0.01)
    assert tape.date_of(1) == "2025-08-15"


def test_snapshot_rejects_out_of_range_step():
    tape = build_tape_from_raw_json(RAW)
    with pytest.raises(KeyError):
        tape.snapshot(24)


def test_tape_id_is_deterministic():
    a = build_tape_from_raw_json(RAW)
    b = build_tape_from_raw_json(RAW)
    assert a.tape_id == b.tape_id
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_market.py -v
```

Expected: FAIL，`ModuleNotFoundError: No module named 'conv_finre_plus.common.market'`

- [ ] **Step 3: 实现 market.py**

`src/conv_finre_plus/common/market.py`:

```python
"""Market tape construction.

Reproduces the windowing used by the original notebook so that labels stay
comparable with already-published evaluation files: step t uses closes
[t-1 .. t+5] (7 days) and is dated at index t+6.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .schemas import SnapshotEntry


def max_drawdown(prices: Sequence[float]) -> float:
    """Largest peak-to-trough decline within the window, as a fraction."""
    arr = np.asarray(prices, dtype=float)
    if arr.size < 2:
        return 0.0
    running_max = np.maximum.accumulate(arr)
    return float(np.max((running_max - arr) / running_max))


def cross_sectional_zscore(x: np.ndarray) -> np.ndarray:
    """Standardise across assets. Constant input maps to all zeros."""
    arr = np.asarray(x, dtype=float)
    std = float(np.std(arr))
    if std < 1e-12:
        return arr - float(np.mean(arr))
    return (arr - float(np.mean(arr))) / std


@dataclass(frozen=True)
class MarketTape:
    tape_id: str
    tickers: List[str]
    dates: List[str]
    _snapshots: Dict[int, Dict[str, SnapshotEntry]] = field(repr=False)
    _step_dates: Dict[int, str] = field(repr=False)

    @property
    def n_steps(self) -> int:
        return len(self._snapshots)

    def snapshot(self, step: int) -> Dict[str, SnapshotEntry]:
        if step not in self._snapshots:
            raise KeyError(f"step {step} not in tape (1..{self.n_steps})")
        return self._snapshots[step]

    def date_of(self, step: int) -> str:
        if step not in self._step_dates:
            raise KeyError(f"step {step} not in tape (1..{self.n_steps})")
        return self._step_dates[step]


def _snapshot_from_prices(prices: Sequence[float]) -> SnapshotEntry:
    arr = np.asarray(prices, dtype=float)
    rets = np.diff(arr) / arr[:-1] if arr.size > 1 else np.array([0.0])
    return SnapshotEntry(
        mu=float(np.mean(rets)),
        var=float(np.var(rets)),
        mdd=max_drawdown(arr),
        ret_7d=float(arr[-1] / arr[0] - 1.0) if arr[0] else 0.0,
        vol=float(np.std(rets)),
        current_price=float(arr[-1]),
        price_trend=[float(p) for p in arr],
    )


def build_tape_from_raw_json(
    path: str | Path,
    window_days: int = 7,
    n_steps: int = 23,
) -> MarketTape:
    """Build a tape from the raw `*_DAILY_LAST30D` stock JSON."""
    raw_bytes = Path(path).read_bytes()
    raw = json.loads(raw_bytes)

    closes = {
        key.replace("_DAILY_LAST30D", ""): [e["close"] for e in series]
        for key, series in raw.items()
    }
    tickers = sorted(closes)
    first_key = next(iter(raw))
    dates = [e["date"] for e in raw[first_key]]

    snapshots: Dict[int, Dict[str, SnapshotEntry]] = {}
    step_dates: Dict[int, str] = {}
    for step in range(1, n_steps + 1):
        start = step - 1
        end = start + window_days - 1          # inclusive
        snapshots[step] = {
            tk: _snapshot_from_prices(closes[tk][start : end + 1]) for tk in tickers
        }
        step_dates[step] = dates[min(end + 1, len(dates) - 1)]

    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    return MarketTape(
        tape_id=f"sha256:{digest}",
        tickers=tickers,
        dates=dates,
        _snapshots=snapshots,
        _step_dates=step_dates,
    )
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_market.py -v
```

Expected: 9 passed。若 `test_snapshot_matches_legacy_reference_values` 失败，说明窗口切法与既有发布数据不一致 —— 这是硬门禁，必须修正 `build_tape_from_raw_json` 的索引，不得放宽断言。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/common/market.py tests/test_market.py
git commit -m "feat(cfp): market tape construction with legacy-parity test"
```

---

### Task 3: 效用族

**Files:**
- Create: `src/conv_finre_plus/common/utility.py`
- Create: `tests/test_utility.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.market.cross_sectional_zscore`、`conv_finre_plus.common.schemas.SnapshotEntry`
- Produces: `UtilityFeatures`（`NamedTuple`，字段 `gain: np.ndarray`、`risk_a: np.ndarray`、`risk_b: np.ndarray`）、`UTILITY_MODEL_NAMES: tuple[str, ...]`、`extract_features(snapshot: dict[str, SnapshotEntry], tickers: list[str], model: str = "primary", standardize: bool = True) -> UtilityFeatures`、`utility_scores(feats: UtilityFeatures, lam: float, gam: float) -> np.ndarray`

`risk_a` 对应 λ 的惩罚项，`risk_b` 对应 γ 的惩罚项。三个 model 的定义：

| model | gain | risk_a (λ) | risk_b (γ) |
|---|---|---|---|
| `primary` | mu | var | mdd |
| `vol` | mu | vol（标准差） | mdd |
| `cvar_semivar` | mu | 下半方差 | 窗口内最差单日收益的绝对值（单窗口 CVaR 代理） |

`questionnaire_ordinal` 不走反向优化，不在本模块实现（阶段二由 datasets 层直接用问卷序数分构造排序）。

- [ ] **Step 1: 写失败测试**

`tests/test_utility.py`:

```python
import numpy as np
import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.utility import (
    UTILITY_MODEL_NAMES,
    extract_features,
    utility_scores,
)

RAW = "data/market/multi_assets_20251017.json"


@pytest.fixture(scope="module")
def snap_and_tickers():
    tape = build_tape_from_raw_json(RAW)
    return tape.snapshot(1), tape.tickers


def test_model_names():
    assert UTILITY_MODEL_NAMES == ("primary", "vol", "cvar_semivar")


def test_primary_features_are_standardised(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="primary")
    for arr in (f.gain, f.risk_a, f.risk_b):
        assert arr.shape == (len(tickers),)
        assert arr.mean() == pytest.approx(0.0, abs=1e-9)
        assert arr.std() == pytest.approx(1.0)


def test_unstandardised_primary_matches_raw_snapshot(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="primary", standardize=False)
    assert f.gain[tickers.index("AMZN")] == pytest.approx(snap["AMZN"].mu)
    assert f.risk_a[tickers.index("AMZN")] == pytest.approx(snap["AMZN"].var)
    assert f.risk_b[tickers.index("AMZN")] == pytest.approx(snap["AMZN"].mdd)


def test_vol_model_uses_standard_deviation(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="vol", standardize=False)
    assert f.risk_a[tickers.index("AMZN")] == pytest.approx(snap["AMZN"].vol)


def test_cvar_semivar_risks_are_non_negative(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="cvar_semivar", standardize=False)
    assert np.all(f.risk_a >= 0.0)
    assert np.all(f.risk_b >= 0.0)


def test_unknown_model_raises(snap_and_tickers):
    snap, tickers = snap_and_tickers
    with pytest.raises(ValueError, match="unknown utility model"):
        extract_features(snap, tickers, model="nope")


def test_utility_scores_penalise_risk(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="primary")
    neutral = utility_scores(f, 0.0, 0.0)
    averse = utility_scores(f, 1.0, 1.0)
    assert np.allclose(neutral, f.gain)
    assert np.allclose(averse, f.gain - f.risk_a - f.risk_b)


def test_negative_lambda_rewards_variance(snap_and_tickers):
    snap, tickers = snap_and_tickers
    f = extract_features(snap, tickers, model="primary")
    seeking = utility_scores(f, -1.0, 0.0)
    assert np.allclose(seeking, f.gain + f.risk_a)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_utility.py -v
```

Expected: FAIL，`ModuleNotFoundError: No module named 'conv_finre_plus.common.utility'`

- [ ] **Step 3: 实现 utility.py**

`src/conv_finre_plus/common/utility.py`:

```python
"""Utility feature families (spec §5.13)."""
from __future__ import annotations

from typing import Dict, List, NamedTuple

import numpy as np

from .market import cross_sectional_zscore
from .schemas import SnapshotEntry

UTILITY_MODEL_NAMES = ("primary", "vol", "cvar_semivar")


class UtilityFeatures(NamedTuple):
    """gain rewarded, risk_a penalised by lambda, risk_b penalised by gamma."""

    gain: np.ndarray
    risk_a: np.ndarray
    risk_b: np.ndarray


def _daily_returns(entry: SnapshotEntry) -> np.ndarray:
    prices = np.asarray(entry.price_trend, dtype=float)
    if prices.size < 2:
        return np.array([0.0])
    return np.diff(prices) / prices[:-1]


def _semivariance(entry: SnapshotEntry) -> float:
    rets = _daily_returns(entry)
    downside = rets[rets < 0.0]
    if downside.size == 0:
        return 0.0
    return float(np.mean(downside**2))


def _worst_day_loss(entry: SnapshotEntry) -> float:
    """Single-window CVaR proxy: magnitude of the worst daily return."""
    rets = _daily_returns(entry)
    return float(max(0.0, -np.min(rets)))


def extract_features(
    snapshot: Dict[str, SnapshotEntry],
    tickers: List[str],
    model: str = "primary",
    standardize: bool = True,
) -> UtilityFeatures:
    if model not in UTILITY_MODEL_NAMES:
        raise ValueError(
            f"unknown utility model {model!r}; expected one of {UTILITY_MODEL_NAMES}"
        )

    gain = np.array([snapshot[t].mu for t in tickers], dtype=float)
    if model == "primary":
        risk_a = np.array([snapshot[t].var for t in tickers], dtype=float)
        risk_b = np.array([snapshot[t].mdd for t in tickers], dtype=float)
    elif model == "vol":
        risk_a = np.array([snapshot[t].vol for t in tickers], dtype=float)
        risk_b = np.array([snapshot[t].mdd for t in tickers], dtype=float)
    else:  # cvar_semivar
        risk_a = np.array([_semivariance(snapshot[t]) for t in tickers], dtype=float)
        risk_b = np.array([_worst_day_loss(snapshot[t]) for t in tickers], dtype=float)

    if standardize:
        gain = cross_sectional_zscore(gain)
        risk_a = cross_sectional_zscore(risk_a)
        risk_b = cross_sectional_zscore(risk_b)
    return UtilityFeatures(gain=gain, risk_a=risk_a, risk_b=risk_b)


def utility_scores(feats: UtilityFeatures, lam: float, gam: float) -> np.ndarray:
    """U = gain - lambda * risk_a - gamma * risk_b."""
    return feats.gain - lam * feats.risk_a - gam * feats.risk_b
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_utility.py -v
```

Expected: 8 passed

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/common/utility.py tests/test_utility.py
git commit -m "feat(cfp): utility feature families"
```

---

### Task 4: 问卷解析与序数编码

**Files:**
- Create: `src/conv_finre_plus/common/questionnaire.py`
- Create: `tests/test_questionnaire.py`

**Interfaces:**
- Consumes: 无
- Produces: `COLUMN_ALIASES: dict[str, str]`、`RISK_ITEMS: tuple[str, ...]`、`load_questionnaire(path: str | Path) -> pd.DataFrame`、`normalize_name(value: str) -> str`、`encode_risk_features(df: pd.DataFrame) -> pd.DataFrame`（index 为原 df 的 index，列为 `RISK_ITEMS`，值为 0..1 的浮点序数分）、`profile_dict(row: pd.Series) -> dict[str, Any]`

`RISK_ITEMS = ("risk_attitude", "crash_reaction", "emergency_fund", "financial_literacy", "investment_experience")`

编码规则：每个题项按语义从「最保守/最低」到「最激进/最高」建立一个有序关键词列表，用**子串匹配**定位答案所在档位，再线性映射到 `[0, 1]`。匹配不到时填该列的中位数（缺失稳健），并在返回的 DataFrame 的 `attrs["unmatched"]` 中记录 `(index, item, raw_value)` 以便审计。

- [ ] **Step 1: 写失败测试**

`tests/test_questionnaire.py`:

```python
import pandas as pd
import pytest

from conv_finre_plus.common.questionnaire import (
    COLUMN_ALIASES,
    RISK_ITEMS,
    encode_risk_features,
    load_questionnaire,
    normalize_name,
    profile_dict,
)

XLSX = "data/questionnaires/IR Stock Questionaires (Responses).xlsx"


@pytest.fixture(scope="module")
def df():
    return load_questionnaire(XLSX)


def test_risk_items_are_the_five_spec_items():
    assert RISK_ITEMS == (
        "risk_attitude",
        "crash_reaction",
        "emergency_fund",
        "financial_literacy",
        "investment_experience",
    )


def test_questionnaire_loads_with_a_name_column(df):
    assert "Name" in df.columns
    assert len(df) >= 10


def test_every_risk_item_alias_resolves_to_a_real_column(df):
    for item in RISK_ITEMS:
        assert COLUMN_ALIASES[item] in df.columns, item


def test_normalize_name_collapses_whitespace_and_case():
    assert normalize_name("  Yan   WANG ") == "yan wang"


def test_encode_risk_features_is_in_unit_interval(df):
    feats = encode_risk_features(df)
    assert list(feats.columns) == list(RISK_ITEMS)
    assert len(feats) == len(df)
    assert feats.min().min() >= 0.0
    assert feats.max().max() <= 1.0
    assert not feats.isna().any().any()


def test_encode_risk_features_records_unmatched_answers(df):
    feats = encode_risk_features(df)
    assert isinstance(feats.attrs["unmatched"], list)


def test_encode_risk_features_orders_known_answers():
    frame = pd.DataFrame(
        {
            COLUMN_ALIASES["risk_attitude"]: [
                "I am not willing to take any risk",
                "I am willing to take substantial risk",
            ]
        }
    )
    feats = encode_risk_features(frame)
    assert feats["risk_attitude"].iloc[0] < feats["risk_attitude"].iloc[1]


def test_profile_dict_returns_plain_python_types(df):
    profile = profile_dict(df.iloc[0])
    assert isinstance(profile, dict)
    assert all(isinstance(k, str) for k in profile)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_questionnaire.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 questionnaire.py**

先看一眼实际选项文本，确认关键词覆盖：

```bash
$CFP_PY -c "
import pandas as pd
df = pd.read_excel('data/questionnaires/IR Stock Questionaires (Responses).xlsx')
for i, c in enumerate(df.columns):
    print(i, repr(c)[:100])
    print('   values:', sorted(set(str(v)[:60] for v in df[c].dropna())))
"
```

`src/conv_finre_plus/common/questionnaire.py`:

```python
"""Questionnaire parsing and ordinal risk encoding (spec §9-R1)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

RISK_ITEMS: Tuple[str, ...] = (
    "risk_attitude",
    "crash_reaction",
    "emergency_fund",
    "financial_literacy",
    "investment_experience",
)

COLUMN_ALIASES: Dict[str, str] = {
    "risk_attitude": "Which of the following statements most closely fits your attitude towards risk?",
    "crash_reaction": (
        "If your investment portfolio experienced a sudden and significant decline "
        "(e.g., -15% in a week), what would be your most likely immediate reaction?"
    ),
    "emergency_fund": (
        "Without selling long-term investments, how many months of living expenses "
        "could you cover with readily available cash or cash equivalents?"
    ),
    "financial_literacy": (
        "How would you rate your understanding of professional financial concepts "
        "and metrics (e.g., P/E ratio, Volatility, Sharpe Ratio)?"
    ),
    "investment_experience": (
        "[Investment Experience] How many years of investment experience do you have?"
    ),
}

# Ordered low -> high. Matching is case-insensitive substring matching, first hit wins.
_ORDINAL_KEYWORDS: Dict[str, List[str]] = {
    "risk_attitude": [
        "not willing to take any risk",
        "small risk",
        "moderate risk",
        "substantial risk",
    ],
    # low = panic sell (least risk tolerant), high = buy more
    "crash_reaction": ["sell all", "sell some", "do nothing", "hold", "buy more"],
    "emergency_fund": ["less than 1", "1 to 3", "3 to 6", "6 to 12", "more than 12"],
    "financial_literacy": ["none", "beginner", "intermediate", "advanced", "expert"],
    "investment_experience": ["less than 1", "1-3", "3-5", "5-10", "more than 10"],
}


def normalize_name(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip().lower())


def load_questionnaire(path: str | Path) -> pd.DataFrame:
    return pd.read_excel(path)


def profile_dict(row: pd.Series) -> Dict[str, Any]:
    return {str(k): v for k, v in row.to_dict().items()}


def _ordinal_score(raw: Any, keywords: List[str]) -> float | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    text = str(raw).strip().lower()
    if not text or text == "nan":
        return None
    for idx, kw in enumerate(keywords):
        if kw in text:
            return idx / (len(keywords) - 1)
    return None


def encode_risk_features(df: pd.DataFrame) -> pd.DataFrame:
    """Map the five risk items onto [0, 1]. Unmatched answers fall back to the
    column median and are recorded in ``result.attrs['unmatched']``."""
    unmatched: List[Tuple[Any, str, Any]] = []
    columns: Dict[str, pd.Series] = {}

    for item in RISK_ITEMS:
        col = COLUMN_ALIASES[item]
        keywords = _ORDINAL_KEYWORDS[item]
        if col not in df.columns:
            columns[item] = pd.Series(0.5, index=df.index, dtype=float)
            continue
        scores: List[float | None] = []
        for idx, raw in df[col].items():
            score = _ordinal_score(raw, keywords)
            if score is None:
                unmatched.append((idx, item, raw))
            scores.append(score)
        series = pd.Series(scores, index=df.index, dtype="float64")
        fill = series.median()
        columns[item] = series.fillna(0.5 if pd.isna(fill) else fill)

    out = pd.DataFrame(columns, index=df.index)[list(RISK_ITEMS)]
    out.attrs["unmatched"] = unmatched
    return out
```

- [ ] **Step 4: 运行测试确认通过，并审计未匹配率**

```bash
$CFP_PY -m pytest tests/test_questionnaire.py -v
$CFP_PY -c "
from conv_finre_plus.common.questionnaire import load_questionnaire, encode_risk_features
df = load_questionnaire('data/questionnaires/IR Stock Questionaires (Responses).xlsx')
f = encode_risk_features(df)
print(f.round(2).to_string())
print('unmatched:', f.attrs['unmatched'])
"
```

Expected: 8 passed。**若 unmatched 列表非空，必须回到 `_ORDINAL_KEYWORDS` 补关键词直到清空** —— 中位数兜底只用于未来数据里的意外取值，不能用来掩盖当前数据的编码缺口。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/common/questionnaire.py tests/test_questionnaire.py
git commit -m "feat(cfp): questionnaire parsing and ordinal risk encoding"
```

---

### Task 5: λ/γ 偏好估计（4 协议 × 2 符号）

**Files:**
- Create: `src/conv_finre_plus/common/preference.py`
- Create: `tests/test_preference.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.market.MarketTape`、`conv_finre_plus.common.utility.{extract_features, utility_scores, UtilityFeatures}`、`conv_finre_plus.common.schemas.PreferenceEstimate`
- Produces:
  - `ChoiceObservation`（`NamedTuple`：`step: int`、`feats: UtilityFeatures`、`chosen_idx: int`）
  - `build_trajectory(tape, selections, tickers, utility_model="primary") -> list[ChoiceObservation]`
  - `negative_log_likelihood(traj, lam, gam) -> float`
  - `fit_map(traj, prior=(0.0, 0.0), precision=0.01, sign="constrained") -> tuple[float, float]`
  - `hit_rate(traj, lam, gam) -> float`
  - `SIGN_BOUNDS: dict[str, tuple[tuple[float, float], tuple[float, float]]]`
  - `estimate_preference(protocol, sign, traj, step_t, prior=(0.0,0.0), precision=0.01) -> PreferenceEstimate`
  - `fit_loo_priors(risk_features: pd.DataFrame, oracle_params: dict[Any, tuple[float,float]], alpha: float = 1.0) -> dict[Any, tuple[float, float]]`

协议语义：

| protocol | 用到的证据 | prior |
|---|---|---|
| `prefix_only` | steps < t | `(0, 0)` |
| `questionnaire_only` | 不用行为 | LOO 先验，直接返回 |
| `questionnaire_prior` | steps < t | LOO 先验 |
| `oracle` | 全部 steps | `(0, 0)` |

- [ ] **Step 1: 写失败测试**

`tests/test_preference.py`:

```python
import json
import os

import numpy as np
import pandas as pd
import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.preference import (
    SIGN_BOUNDS,
    build_trajectory,
    estimate_preference,
    fit_loo_priors,
    fit_map,
    hit_rate,
    negative_log_likelihood,
)

RAW = "data/market/multi_assets_20251017.json"
TRAJ_DIR = "data/trajectories"


def _load_selections(name_fragment):
    for fn in sorted(os.listdir(TRAJ_DIR)):
        if name_fragment in fn:
            with open(os.path.join(TRAJ_DIR, fn)) as f:
                return json.load(f)["selections"]
    raise AssertionError(f"no trajectory for {name_fragment}")


@pytest.fixture(scope="module")
def tape():
    return build_tape_from_raw_json(RAW)


@pytest.fixture(scope="module")
def yan(tape):
    return build_trajectory(tape, _load_selections("Yan Wang"), tape.tickers)


@pytest.fixture(scope="module")
def zhuohan(tape):
    return build_trajectory(tape, _load_selections("Zhuohan Xie"), tape.tickers)


def test_sign_bounds():
    assert SIGN_BOUNDS["constrained"] == ((0.0, 20.0), (0.0, 20.0))
    assert SIGN_BOUNDS["free"] == ((-20.0, 20.0), (-20.0, 20.0))


def test_trajectory_has_one_observation_per_step(yan):
    assert len(yan) == 23
    assert [o.step for o in yan] == list(range(1, 24))
    assert all(0 <= o.chosen_idx < 10 for o in yan)


def test_nll_of_uniform_params_matches_analytic_value(yan):
    # lambda = gamma = 0 is not uniform, but a zero-feature trajectory would be;
    # here we only assert the value is finite and positive.
    value = negative_log_likelihood(yan, 0.0, 0.0)
    assert np.isfinite(value) and value > 0


def test_oracle_constrained_reproduces_known_values(yan):
    """Yan Wang's published DNA is lambda~0.228, gamma~0.133."""
    lam, gam = fit_map(yan, prior=(0.0, 0.0), precision=0.01, sign="constrained")
    assert lam == pytest.approx(0.228, abs=0.02)
    assert gam == pytest.approx(0.133, abs=0.02)
    assert hit_rate(yan, lam, gam) == pytest.approx(0.5652, abs=0.01)


def test_constrained_fit_collapses_for_degenerate_user(zhuohan):
    lam, gam = fit_map(zhuohan, sign="constrained")
    assert lam == pytest.approx(0.0, abs=1e-6)
    assert gam == pytest.approx(0.0, abs=1e-6)


def test_free_fit_escapes_the_corner_for_degenerate_user(zhuohan):
    lam, gam = fit_map(zhuohan, sign="free")
    assert not (abs(lam) < 1e-6 and abs(gam) < 1e-6)
    assert gam < 0.0
    assert negative_log_likelihood(zhuohan, lam, gam) < negative_log_likelihood(
        zhuohan, 0.0, 0.0
    )


def test_prefix_only_at_step_1_uses_prior(yan):
    est = estimate_preference("prefix_only", "constrained", yan, step_t=1)
    assert est.n_evidence_steps == 0
    assert est.lambda_value == pytest.approx(0.0)
    assert est.gamma_value == pytest.approx(0.0)


def test_questionnaire_prior_at_step_1_returns_the_prior(yan):
    est = estimate_preference(
        "questionnaire_prior", "constrained", yan, step_t=1, prior=(0.4, 0.2)
    )
    assert est.n_evidence_steps == 0
    assert est.lambda_value == pytest.approx(0.4)
    assert est.gamma_value == pytest.approx(0.2)


def test_questionnaire_only_ignores_behaviour(yan):
    est = estimate_preference(
        "questionnaire_only", "constrained", yan, step_t=20, prior=(0.4, 0.2)
    )
    assert est.n_evidence_steps == 0
    assert (est.lambda_value, est.gamma_value) == pytest.approx((0.4, 0.2))


def test_prefix_only_uses_only_earlier_steps(yan):
    est = estimate_preference("prefix_only", "constrained", yan, step_t=5)
    assert est.n_evidence_steps == 4


def test_oracle_uses_all_steps(yan):
    est = estimate_preference("oracle", "constrained", yan, step_t=3)
    assert est.n_evidence_steps == 23


def test_unknown_protocol_raises(yan):
    with pytest.raises(ValueError, match="unknown protocol"):
        estimate_preference("magic", "constrained", yan, step_t=1)


def test_loo_priors_exclude_the_target_user():
    feats = pd.DataFrame(
        {"risk_attitude": [0.0, 0.5, 1.0, 0.25], "crash_reaction": [0.0, 0.5, 1.0, 0.75]},
        index=["a", "b", "c", "d"],
    )
    oracle = {"a": (0.0, 0.0), "b": (0.5, 0.5), "c": (1.0, 1.0), "d": (0.25, 0.75)}
    priors = fit_loo_priors(feats, oracle)
    assert set(priors) == {"a", "b", "c", "d"}
    for lam, gam in priors.values():
        assert np.isfinite(lam) and np.isfinite(gam)
    # an outlier user must not be able to fit itself perfectly
    assert priors["c"][0] != pytest.approx(1.0, abs=1e-9)


def test_loo_priors_need_at_least_two_users():
    feats = pd.DataFrame({"risk_attitude": [0.5]}, index=["only"])
    with pytest.raises(ValueError, match="at least 2 users"):
        fit_loo_priors(feats, {"only": (0.1, 0.1)})
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_preference.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 preference.py**

`src/conv_finre_plus/common/preference.py`:

```python
"""Temporally causal lambda/gamma estimation (spec §3.3, §9-R1)."""
from __future__ import annotations

from typing import Any, Dict, List, NamedTuple, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .market import MarketTape
from .schemas import PreferenceEstimate
from .utility import UtilityFeatures, extract_features, utility_scores

SIGN_BOUNDS: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
    "constrained": ((0.0, 20.0), (0.0, 20.0)),
    "free": ((-20.0, 20.0), (-20.0, 20.0)),
}

PROTOCOLS = ("prefix_only", "questionnaire_only", "questionnaire_prior", "oracle")


class ChoiceObservation(NamedTuple):
    step: int
    feats: UtilityFeatures
    chosen_idx: int


def build_trajectory(
    tape: MarketTape,
    selections: Sequence[Dict[str, Any]],
    tickers: List[str],
    utility_model: str = "primary",
) -> List[ChoiceObservation]:
    index = {t: i for i, t in enumerate(tickers)}
    out: List[ChoiceObservation] = []
    for sel in selections:
        step = int(sel["step"])
        if step > tape.n_steps:
            continue
        feats = extract_features(
            tape.snapshot(step), tickers, model=utility_model, standardize=True
        )
        out.append(
            ChoiceObservation(step=step, feats=feats, chosen_idx=index[sel["asset"]])
        )
    return sorted(out, key=lambda o: o.step)


def negative_log_likelihood(
    traj: Sequence[ChoiceObservation], lam: float, gam: float
) -> float:
    total = 0.0
    for obs in traj:
        u = utility_scores(obs.feats, lam, gam)
        u = u - float(np.max(u))
        probs = np.exp(u) / (float(np.sum(np.exp(u))) + 1e-10)
        total -= float(np.log(probs[obs.chosen_idx] + 1e-10))
    return total


def hit_rate(traj: Sequence[ChoiceObservation], lam: float, gam: float) -> float:
    if not traj:
        return 0.0
    hits = sum(
        int(np.argmax(utility_scores(o.feats, lam, gam)) == o.chosen_idx) for o in traj
    )
    return hits / len(traj)


def fit_map(
    traj: Sequence[ChoiceObservation],
    prior: Tuple[float, float] = (0.0, 0.0),
    precision: float = 0.01,
    sign: str = "constrained",
) -> Tuple[float, float]:
    """MAP estimate under a Gaussian prior centred on ``prior``.

    With prior=(0,0) the penalty reduces to the original L2 term, so the
    published full-horizon numbers are reproduced exactly.
    """
    if sign not in SIGN_BOUNDS:
        raise ValueError(f"unknown sign {sign!r}; expected one of {tuple(SIGN_BOUNDS)}")
    bounds = SIGN_BOUNDS[sign]

    if not traj:
        lam0 = float(np.clip(prior[0], *bounds[0]))
        gam0 = float(np.clip(prior[1], *bounds[1]))
        return lam0, gam0

    def objective(p: np.ndarray) -> float:
        lam, gam = float(p[0]), float(p[1])
        penalty = precision * ((lam - prior[0]) ** 2 + (gam - prior[1]) ** 2)
        return negative_log_likelihood(traj, lam, gam) + penalty

    # Deterministic multi-start. The origin is a stationary-looking point for
    # sign-constrained fits and a poor start for sign-free ones, so we always
    # try the published production start plus a small fixed grid and keep the
    # best objective. No randomness: results are reproducible.
    centre = (float(np.clip(prior[0], *bounds[0])),
              float(np.clip(prior[1], *bounds[1])))
    starts = [centre, (1.0, 1.0)]
    if sign == "free":
        starts += [(1.0, -1.0), (-1.0, -1.0), (0.5, 0.5)]

    best: Tuple[float, float] | None = None
    best_value = float("inf")
    for start in starts:
        x0 = [float(np.clip(start[0], *bounds[0])),
              float(np.clip(start[1], *bounds[1]))]
        res = minimize(objective, x0=x0, bounds=list(bounds), method="L-BFGS-B")
        value = float(res.fun)
        if value < best_value - 1e-12:
            best_value = value
            best = (float(res.x[0]), float(res.x[1]))
    assert best is not None
    return best


def estimate_preference(
    protocol: str,
    sign: str,
    traj: Sequence[ChoiceObservation],
    step_t: int,
    prior: Tuple[float, float] = (0.0, 0.0),
    precision: float = 0.01,
) -> PreferenceEstimate:
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}; expected one of {PROTOCOLS}")

    if protocol == "questionnaire_only":
        evidence: List[ChoiceObservation] = []
        centre = prior
    elif protocol == "oracle":
        evidence = list(traj)
        centre = (0.0, 0.0)
    elif protocol == "prefix_only":
        evidence = [o for o in traj if o.step < step_t]
        centre = (0.0, 0.0)
    else:  # questionnaire_prior
        evidence = [o for o in traj if o.step < step_t]
        centre = prior

    lam, gam = fit_map(evidence, prior=centre, precision=precision, sign=sign)
    return PreferenceEstimate(
        protocol=protocol,
        sign=sign,
        lambda_value=lam,
        gamma_value=gam,
        n_evidence_steps=len(evidence),
    )


def fit_loo_priors(
    risk_features: pd.DataFrame,
    oracle_params: Dict[Any, Tuple[float, float]],
    alpha: float = 1.0,
) -> Dict[Any, Tuple[float, float]]:
    """Leave-one-user-out ridge mapping questionnaire features -> (lambda, gamma).

    The prior for user i never sees user i's own trajectory, so it does not
    break temporal causality (spec §9-R1).
    """
    from sklearn.linear_model import Ridge

    users = [u for u in risk_features.index if u in oracle_params]
    if len(users) < 2:
        raise ValueError("fit_loo_priors needs at least 2 users")

    X = risk_features.loc[users].to_numpy(dtype=float)
    Y = np.array([oracle_params[u] for u in users], dtype=float)

    priors: Dict[Any, Tuple[float, float]] = {}
    for pos, user in enumerate(users):
        mask = np.ones(len(users), dtype=bool)
        mask[pos] = False
        model = Ridge(alpha=alpha).fit(X[mask], Y[mask])
        pred = model.predict(X[pos : pos + 1])[0]
        priors[user] = (float(pred[0]), float(pred[1]))
    return priors
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_preference.py -v
```

Expected: 14 passed。`test_oracle_constrained_reproduces_known_values` 与 `test_free_fit_escapes_the_corner_for_degenerate_user` 是与 spec §2 诊断结论的一致性门禁，失败即说明实现偏离既有口径。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/common/preference.py tests/test_preference.py
git commit -m "feat(cfp): lambda/gamma estimation across 4 protocols and 2 sign settings"
```

---

### Task 6: 五视图参考排序

**Files:**
- Create: `src/conv_finre_plus/common/references.py`
- Create: `tests/test_references.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.utility.{extract_features, utility_scores}`、`conv_finre_plus.common.schemas.SnapshotEntry`
- Produces: `ReferenceViews`（`dataclass`：`utility_rank: list[str]`、`revealed_rank: list[str]`、`momentum_rank: list[str]`、`safety_rank: list[str]`、`utility_scores_map: dict[str,float]`、`revealed_scores_map: dict[str,float]`、`u_best: float`、`u_worst: float`）、`build_reference_views(snapshot, tickers, lam_c, gam_c, lam_f, gam_f, utility_model="primary") -> ReferenceViews`

定义（spec §6.2）：
- `utility_rank`：约束版 (lam_c, gam_c) 的效用降序
- `revealed_rank`：符号自由版 (lam_f, gam_f) 的效用降序
- `momentum_rank`：`mu` 降序（原始值，不标准化）
- `safety_rank`：约束版风险惩罚 `lam_c * risk_a + gam_c * risk_b` 升序
- `u_best` / `u_worst`：**符号自由版**效用的最大/最小值（RQ4 主表口径为 `y_revealed`，spec §9-R2）

- [ ] **Step 1: 写失败测试**

`tests/test_references.py`:

```python
import pytest

from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.common.references import build_reference_views

RAW = "data/market/multi_assets_20251017.json"


@pytest.fixture(scope="module")
def views():
    tape = build_tape_from_raw_json(RAW)
    return tape, build_reference_views(
        tape.snapshot(1), tape.tickers,
        lam_c=0.2282, gam_c=0.1330, lam_f=0.2282, gam_f=0.1330,
    )


def test_every_view_is_a_permutation_of_the_candidates(views):
    tape, v = views
    for rank in (v.utility_rank, v.revealed_rank, v.momentum_rank, v.safety_rank):
        assert sorted(rank) == sorted(tape.tickers)


def test_utility_rank_matches_published_labels(views):
    """Yan Wang step 1 in evaluation/conv_finre_eval_10users.jsonl."""
    _, v = views
    assert v.utility_rank == [
        "TSLA", "MRK", "AMZN", "VZ", "MMM", "SPG", "LIN", "XOM", "PG", "JPM"
    ]


def test_momentum_rank_matches_published_labels(views):
    _, v = views
    assert v.momentum_rank == [
        "TSLA", "MRK", "AMZN", "MMM", "SPG", "VZ", "LIN", "JPM", "XOM", "PG"
    ]


def test_safety_rank_matches_published_labels(views):
    _, v = views
    assert v.safety_rank == [
        "LIN", "VZ", "PG", "XOM", "AMZN", "MRK", "JPM", "SPG", "TSLA", "MMM"
    ]


def test_scores_are_consistent_with_ranks(views):
    _, v = views
    ordered = sorted(v.utility_scores_map, key=v.utility_scores_map.get, reverse=True)
    assert ordered == v.utility_rank


def test_u_best_and_u_worst_bracket_the_revealed_scores(views):
    _, v = views
    values = list(v.revealed_scores_map.values())
    assert v.u_best == pytest.approx(max(values))
    assert v.u_worst == pytest.approx(min(values))


def test_free_params_can_reorder_relative_to_constrained():
    tape = build_tape_from_raw_json(RAW)
    v = build_reference_views(
        tape.snapshot(1), tape.tickers,
        lam_c=0.23, gam_c=0.13, lam_f=1.05, gam_f=-2.30,
    )
    assert v.revealed_rank != v.utility_rank
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_references.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 references.py**

`src/conv_finre_plus/common/references.py`:

```python
"""Five reference views used as evaluation targets (spec §3.4, §6.2)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from .schemas import SnapshotEntry
from .utility import extract_features, utility_scores


@dataclass(frozen=True)
class ReferenceViews:
    utility_rank: List[str]
    revealed_rank: List[str]
    momentum_rank: List[str]
    safety_rank: List[str]
    utility_scores_map: Dict[str, float]
    revealed_scores_map: Dict[str, float]
    u_best: float
    u_worst: float


def build_reference_views(
    snapshot: Dict[str, SnapshotEntry],
    tickers: List[str],
    lam_c: float,
    gam_c: float,
    lam_f: float,
    gam_f: float,
    utility_model: str = "primary",
) -> ReferenceViews:
    feats = extract_features(snapshot, tickers, model=utility_model, standardize=True)

    util = {t: float(v) for t, v in zip(tickers, utility_scores(feats, lam_c, gam_c))}
    revealed = {t: float(v) for t, v in zip(tickers, utility_scores(feats, lam_f, gam_f))}
    risk = {
        t: float(lam_c * a + gam_c * b)
        for t, a, b in zip(tickers, feats.risk_a, feats.risk_b)
    }
    momentum = {t: snapshot[t].mu for t in tickers}

    return ReferenceViews(
        utility_rank=sorted(tickers, key=lambda t: util[t], reverse=True),
        revealed_rank=sorted(tickers, key=lambda t: revealed[t], reverse=True),
        momentum_rank=sorted(tickers, key=lambda t: momentum[t], reverse=True),
        safety_rank=sorted(tickers, key=lambda t: risk[t]),
        utility_scores_map=util,
        revealed_scores_map=revealed,
        u_best=max(revealed.values()),
        u_worst=min(revealed.values()),
    )
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_references.py -v
```

Expected: 7 passed。三个 `matches_published_labels` 测试是与既有 `evaluation/conv_finre_eval_10users.jsonl` 的回归对齐门禁。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/common/references.py tests/test_references.py
git commit -m "feat(cfp): five reference views with published-label parity tests"
```

---

### Task 7: 内容寻址缓存

**Files:**
- Create: `src/conv_finre_plus/common/cache.py`
- Create: `tests/test_cache.py`

**Interfaces:**
- Consumes: 无
- Produces: `content_hash(payload: Any) -> str`（返回 `sha256:` 前缀的 16 位摘要）、`ContentCache`（构造 `ContentCache(root: str | Path)`；方法 `get_or_compute(key_parts: dict[str, Any], compute: Callable[[], str]) -> str`、`stats() -> dict[str, int]`）

- [ ] **Step 1: 写失败测试**

`tests/test_cache.py`:

```python
import pytest

from conv_finre_plus.common.cache import ContentCache, content_hash


def test_content_hash_is_stable_and_order_insensitive():
    a = content_hash({"role": "critic", "step": 3})
    b = content_hash({"step": 3, "role": "critic"})
    assert a == b
    assert a.startswith("sha256:")


def test_content_hash_differs_on_different_payloads():
    assert content_hash({"x": 1}) != content_hash({"x": 2})


def test_cache_computes_once_then_replays(tmp_path):
    cache = ContentCache(tmp_path)
    calls = []

    def compute():
        calls.append(1)
        return "generated text"

    first = cache.get_or_compute({"role": "user", "step": 1}, compute)
    second = cache.get_or_compute({"role": "user", "step": 1}, compute)

    assert first == second == "generated text"
    assert len(calls) == 1
    assert cache.stats() == {"hits": 1, "misses": 1}


def test_cache_distinguishes_keys(tmp_path):
    cache = ContentCache(tmp_path)
    a = cache.get_or_compute({"step": 1}, lambda: "one")
    b = cache.get_or_compute({"step": 2}, lambda: "two")
    assert (a, b) == ("one", "two")
    assert cache.stats()["misses"] == 2


def test_cache_survives_a_new_instance(tmp_path):
    ContentCache(tmp_path).get_or_compute({"step": 1}, lambda: "persisted")
    fresh = ContentCache(tmp_path)
    value = fresh.get_or_compute({"step": 1}, lambda: pytest.fail("should not recompute"))
    assert value == "persisted"
    assert fresh.stats() == {"hits": 1, "misses": 0}
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_cache.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 cache.py**

`src/conv_finre_plus/common/cache.py`:

```python
"""Content-addressed cache so long generation runs can resume (spec §5.5)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict


def content_hash(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return "sha256:" + hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class ContentCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._hits = 0
        self._misses = 0

    def _path_for(self, key: str) -> Path:
        return self.root / f"{key.replace(':', '_')}.json"

    def get_or_compute(
        self, key_parts: Dict[str, Any], compute: Callable[[], str]
    ) -> str:
        key = content_hash(key_parts)
        path = self._path_for(key)
        if path.is_file():
            self._hits += 1
            return json.loads(path.read_text(encoding="utf-8"))["value"]

        value = compute()
        self._misses += 1
        path.write_text(
            json.dumps({"key_parts": key_parts, "value": value},
                       ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        return value

    def stats(self) -> Dict[str, int]:
        return {"hits": self._hits, "misses": self._misses}
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_cache.py -v
```

Expected: 5 passed

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/common/cache.py tests/test_cache.py
git commit -m "feat(cfp): content-addressed cache for resumable generation runs"
```

---

### Task 8: evidence 白名单（代码层强制）

**Files:**
- Create: `src/conv_finre_plus/generation/__init__.py`
- Create: `src/conv_finre_plus/generation/evidence.py`
- Create: `tests/test_evidence.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.schemas.SnapshotEntry`、`conv_finre_plus.common.cache.content_hash`
- Produces:
  - `EvidenceViolation(Exception)`
  - `GenerationContext`（`dataclass`：`user_id`、`user_name`、`profile: dict`、`tape_tickers: list[str]`、`snapshots_by_step: dict[int, dict[str, SnapshotEntry]]`、`observed_choices: dict[int, str]`、`preference: PreferenceEstimate`、`onboarding: list[dict[str,str]]`、`step_history: list[dict[str, Any]]`）
  - `EvidenceBundle`（`dataclass`：`role: str`、`payload: dict[str, Any]`；属性 `hash: str`）
  - `for_profile_interpreter(ctx) -> EvidenceBundle`
  - `for_market_narrator(ctx, step) -> EvidenceBundle`
  - `for_advisors(ctx, step) -> EvidenceBundle`
  - `for_user_realizer(ctx, step, mode) -> EvidenceBundle`
  - `for_consistency_critic(ctx, step, draft) -> EvidenceBundle`
  - `for_coordinator(ctx, step, draft, critique) -> EvidenceBundle`

硬性规则（违反即抛 `EvidenceViolation`）：
1. `for_market_narrator(ctx, step)` 只放入 `step' <= step` 的快照。
2. `for_user_realizer` 在 `mode="realization"` 时放入 `observed_choices[step]`；在 `mode="simulation"` 时**不得**放入 `observed_choices` 中任何 `step' >= step` 的项。
3. `for_profile_interpreter`、`for_market_narrator`、`for_user_realizer` 的 payload 中**不得**出现 `preference`、`lambda`、`gamma`、任何参考排序 —— 只有 `for_advisors` 允许拿到 `preference` 与参考排序（advisor 的内部指引）。

- [ ] **Step 1: 写失败测试**

`tests/test_evidence.py`:

```python
import pytest

from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.generation.evidence import (
    EvidenceViolation,
    GenerationContext,
    for_advisors,
    for_consistency_critic,
    for_coordinator,
    for_market_narrator,
    for_profile_interpreter,
    for_user_realizer,
)


def _entry(mu):
    return SnapshotEntry(mu=mu, var=1e-4, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _ctx():
    return GenerationContext(
        user_id="User_0",
        user_name="Yan Wang",
        profile={"Risk": "moderate"},
        tape_tickers=["AMZN", "TSLA"],
        snapshots_by_step={s: {"AMZN": _entry(0.01 * s), "TSLA": _entry(0.02 * s)}
                           for s in range(1, 6)},
        observed_choices={1: "AMZN", 2: "TSLA", 3: "AMZN", 4: "TSLA", 5: "AMZN"},
        preference=PreferenceEstimate(protocol="oracle", sign="constrained",
                                      lambda_value=0.23, gamma_value=0.13,
                                      n_evidence_steps=5),
        onboarding=[{"role": "advisor", "content": "hi"}],
        step_history=[],
    )


def _flat(payload):
    import json
    return json.dumps(payload, default=str).lower()


def test_market_narrator_never_sees_future_snapshots():
    bundle = for_market_narrator(_ctx(), step=3)
    assert sorted(bundle.payload["snapshots"]) == [1, 2, 3]


def test_market_narrator_never_sees_preference():
    text = _flat(for_market_narrator(_ctx(), step=3).payload)
    assert "lambda" not in text and "gamma" not in text


def test_profile_interpreter_sees_only_the_profile():
    payload = for_profile_interpreter(_ctx()).payload
    assert set(payload) == {"user_id", "profile"}


def test_user_realizer_in_realization_mode_gets_the_recorded_choice():
    bundle = for_user_realizer(_ctx(), step=3, mode="realization")
    assert bundle.payload["recorded_choice"] == "AMZN"


def test_user_realizer_in_simulation_mode_hides_current_and_future_choices():
    bundle = for_user_realizer(_ctx(), step=3, mode="simulation")
    assert "recorded_choice" not in bundle.payload
    assert sorted(bundle.payload["past_choices"]) == [1, 2]


def test_user_realizer_never_sees_preference():
    text = _flat(for_user_realizer(_ctx(), step=3, mode="realization").payload)
    assert "lambda" not in text and "gamma" not in text


def test_advisors_do_see_preference_and_reference_ranks():
    bundle = for_advisors(_ctx(), step=3)
    assert bundle.payload["preference"]["lambda_value"] == pytest.approx(0.23)


def test_unknown_mode_raises():
    with pytest.raises(EvidenceViolation, match="unknown mode"):
        for_user_realizer(_ctx(), step=3, mode="peeking")


def test_step_out_of_range_raises():
    with pytest.raises(EvidenceViolation, match="step 9 not available"):
        for_market_narrator(_ctx(), step=9)


def test_bundle_hash_is_stable_and_distinguishes_steps():
    a = for_market_narrator(_ctx(), step=3)
    b = for_market_narrator(_ctx(), step=3)
    c = for_market_narrator(_ctx(), step=4)
    assert a.hash == b.hash != c.hash


def test_critic_and_coordinator_carry_the_draft():
    ctx = _ctx()
    critic = for_consistency_critic(ctx, step=3, draft={"user_msg": "I pick AMZN"})
    assert critic.payload["draft"]["user_msg"] == "I pick AMZN"
    coord = for_coordinator(ctx, step=3, draft={"user_msg": "x"},
                            critique={"violations": ["bad"]})
    assert coord.payload["critique"]["violations"] == ["bad"]
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_evidence.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 evidence.py**

```bash
mkdir -p src/conv_finre_plus/generation
touch src/conv_finre_plus/generation/__init__.py
```

`src/conv_finre_plus/generation/evidence.py`:

```python
"""Role-scoped evidence bundles.

The whitelist is enforced here in code, not in prompt wording, so a role
physically cannot receive data it is forbidden to see (spec §5.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from ..common.cache import content_hash
from ..common.schemas import PreferenceEstimate, SnapshotEntry


class EvidenceViolation(Exception):
    """Raised when a caller asks for evidence a role must not receive."""


@dataclass
class GenerationContext:
    user_id: str
    user_name: str
    profile: Dict[str, Any]
    tape_tickers: List[str]
    snapshots_by_step: Dict[int, Dict[str, SnapshotEntry]]
    observed_choices: Dict[int, str]
    preference: PreferenceEstimate
    onboarding: List[Dict[str, str]] = field(default_factory=list)
    step_history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class EvidenceBundle:
    role: str
    payload: Dict[str, Any]

    @property
    def hash(self) -> str:
        return content_hash({"role": self.role, "payload": self.payload})


def _require_step(ctx: GenerationContext, step: int) -> None:
    if step not in ctx.snapshots_by_step:
        raise EvidenceViolation(f"step {step} not available in this context")


def _snapshots_up_to(ctx: GenerationContext, step: int) -> Dict[int, Dict[str, Any]]:
    return {
        s: {t: e.model_dump() for t, e in snap.items()}
        for s, snap in sorted(ctx.snapshots_by_step.items())
        if s <= step
    }


def for_profile_interpreter(ctx: GenerationContext) -> EvidenceBundle:
    return EvidenceBundle(
        role="profile_interpreter",
        payload={"user_id": ctx.user_id, "profile": ctx.profile},
    )


def for_market_narrator(ctx: GenerationContext, step: int) -> EvidenceBundle:
    _require_step(ctx, step)
    return EvidenceBundle(
        role="market_narrator",
        payload={
            "step": step,
            "candidates": list(ctx.tape_tickers),
            "snapshots": _snapshots_up_to(ctx, step),
        },
    )


def for_advisors(ctx: GenerationContext, step: int) -> EvidenceBundle:
    """Advisors are the only role allowed to see the latent preference."""
    _require_step(ctx, step)
    return EvidenceBundle(
        role="advisors",
        payload={
            "step": step,
            "candidates": list(ctx.tape_tickers),
            "snapshot": {t: e.model_dump()
                         for t, e in ctx.snapshots_by_step[step].items()},
            "preference": ctx.preference.model_dump(),
            "history": list(ctx.step_history),
        },
    )


def for_user_realizer(
    ctx: GenerationContext, step: int, mode: str
) -> EvidenceBundle:
    _require_step(ctx, step)
    if mode not in {"realization", "simulation"}:
        raise EvidenceViolation(
            f"unknown mode {mode!r}; expected 'realization' or 'simulation'"
        )

    payload: Dict[str, Any] = {
        "step": step,
        "user_id": ctx.user_id,
        "profile": ctx.profile,
        "onboarding": list(ctx.onboarding),
        "candidates": list(ctx.tape_tickers),
        "snapshot": {t: e.model_dump()
                     for t, e in ctx.snapshots_by_step[step].items()},
        "history": list(ctx.step_history),
        "past_choices": {s: a for s, a in ctx.observed_choices.items() if s < step},
    }
    if mode == "realization":
        if step not in ctx.observed_choices:
            raise EvidenceViolation(
                f"realization mode needs a recorded choice for step {step}"
            )
        payload["recorded_choice"] = ctx.observed_choices[step]
    return EvidenceBundle(role="user_realizer", payload=payload)


def for_consistency_critic(
    ctx: GenerationContext, step: int, draft: Dict[str, Any]
) -> EvidenceBundle:
    _require_step(ctx, step)
    return EvidenceBundle(
        role="consistency_critic",
        payload={
            "step": step,
            "draft": draft,
            "profile": ctx.profile,
            "snapshot": {t: e.model_dump()
                         for t, e in ctx.snapshots_by_step[step].items()},
            "recorded_choice": ctx.observed_choices.get(step),
        },
    )


def for_coordinator(
    ctx: GenerationContext,
    step: int,
    draft: Dict[str, Any],
    critique: Dict[str, Any],
) -> EvidenceBundle:
    _require_step(ctx, step)
    return EvidenceBundle(
        role="coordinator",
        payload={"step": step, "draft": draft, "critique": critique},
    )
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_evidence.py -v
```

Expected: 11 passed

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/generation tests/test_evidence.py
git commit -m "feat(cfp): code-enforced role evidence whitelist"
```

---

### Task 9: agentic CLI provider

**Files:**
- Create: `src/conv_finre_plus/generation/providers/__init__.py`
- Create: `src/conv_finre_plus/generation/providers/agentic_cli.py`
- Create: `tests/test_agentic_cli.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `HarnessUnavailable(Exception)`
  - `AgenticCLISpec`（`dataclass`：`name: str`、`command: list[str]`、`version_command: list[str] | None = None`、`timeout_seconds: int = 300`、`env: dict[str,str] = {}`）
  - `HARNESS_SPECS: dict[str, AgenticCLISpec]`（`claude_code`、`codex`、`openclaw` 三个预设）
  - `AgenticCLIProvider`（构造 `AgenticCLIProvider(spec: AgenticCLISpec, runner: Callable[..., subprocess.CompletedProcess] | None = None)`；属性 `available: bool`、`version: str | None`；方法 `generate(prompt: str) -> str`、`describe() -> dict[str, Any]`）

`command` 中的 `"{prompt}"` 占位符会被替换成实际 prompt。`runner` 参数用于测试注入，默认走 `subprocess.run`。

- [ ] **Step 1: 写失败测试**

`tests/test_agentic_cli.py`:

```python
import subprocess

import pytest

from conv_finre_plus.generation.providers.agentic_cli import (
    HARNESS_SPECS,
    AgenticCLIProvider,
    AgenticCLISpec,
    HarnessUnavailable,
)


def _fake_runner(stdout="", returncode=0, stderr=""):
    def run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)
    return run


def test_preset_specs_cover_the_three_harnesses():
    assert set(HARNESS_SPECS) == {"claude_code", "codex", "openclaw"}


def test_prompt_placeholder_is_substituted():
    seen = {}

    def run(cmd, **kwargs):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, "ok", "")

    spec = AgenticCLISpec(name="t", command=["mytool", "-p", "{prompt}"])
    provider = AgenticCLIProvider(spec, runner=run)
    assert provider.generate("hello world") == "ok"
    assert seen["cmd"] == ["mytool", "-p", "hello world"]


def test_non_zero_exit_raises_with_stderr():
    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"])
    provider = AgenticCLIProvider(spec, runner=_fake_runner("", 2, "boom"))
    with pytest.raises(RuntimeError, match="boom"):
        provider.generate("x")


def test_timeout_is_reported_as_runtime_error():
    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"], timeout_seconds=1)
    provider = AgenticCLIProvider(spec, runner=run)
    with pytest.raises(RuntimeError, match="timed out"):
        provider.generate("x")


def test_missing_binary_marks_provider_unavailable():
    def run(cmd, **kwargs):
        raise FileNotFoundError(cmd[0])

    spec = AgenticCLISpec(name="ghost", command=["definitely-not-installed", "{prompt}"])
    provider = AgenticCLIProvider(spec, runner=run)
    assert provider.available is False
    with pytest.raises(HarnessUnavailable, match="ghost"):
        provider.generate("x")


def test_describe_records_provenance():
    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"],
                          version_command=["mytool", "--version"])
    provider = AgenticCLIProvider(spec, runner=_fake_runner("1.2.3"))
    info = provider.describe()
    assert info["name"] == "t"
    assert info["version"] == "1.2.3"
    assert "command" in info


def test_json_output_is_unwrapped_when_present():
    spec = AgenticCLISpec(name="t", command=["mytool", "{prompt}"])
    provider = AgenticCLIProvider(
        spec, runner=_fake_runner('{"result": "the answer"}')
    )
    assert provider.generate("x") == "the answer"
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_agentic_cli.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 agentic_cli.py**

```bash
mkdir -p src/conv_finre_plus/generation/providers
touch src/conv_finre_plus/generation/providers/__init__.py
```

`src/conv_finre_plus/generation/providers/agentic_cli.py`:

```python
"""Subprocess providers for system-level agentic harnesses (spec §5.4)."""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

Runner = Callable[..., subprocess.CompletedProcess]


class HarnessUnavailable(Exception):
    """The harness binary is not installed on this machine."""


@dataclass(frozen=True)
class AgenticCLISpec:
    name: str
    command: List[str]
    version_command: Optional[List[str]] = None
    timeout_seconds: int = 300
    env: Dict[str, str] = field(default_factory=dict)


HARNESS_SPECS: Dict[str, AgenticCLISpec] = {
    "claude_code": AgenticCLISpec(
        name="claude_code",
        command=["claude", "-p", "{prompt}", "--output-format", "json"],
        version_command=["claude", "--version"],
    ),
    "codex": AgenticCLISpec(
        name="codex",
        command=["codex", "exec", "{prompt}"],
        version_command=["codex", "--version"],
    ),
    "openclaw": AgenticCLISpec(
        name="openclaw",
        command=["openclaw", "run", "{prompt}"],
        version_command=["openclaw", "--version"],
    ),
}


def _unwrap(stdout: str) -> str:
    """Harnesses that emit JSON wrap the answer; plain-text ones do not."""
    text = stdout.strip()
    if not text.startswith("{"):
        return text
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return text
    for key in ("result", "response", "output", "text", "content"):
        if isinstance(obj.get(key), str):
            return obj[key]
    return text


class AgenticCLIProvider:
    def __init__(self, spec: AgenticCLISpec, runner: Optional[Runner] = None) -> None:
        self.spec = spec
        self._runner: Runner = runner or subprocess.run
        self._available: Optional[bool] = None
        self._version: Optional[str] = None

    def _run(self, cmd: List[str]) -> subprocess.CompletedProcess:
        env = {**os.environ, **self.spec.env}
        return self._runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=self.spec.timeout_seconds,
            env=env,
        )

    @property
    def available(self) -> bool:
        if self._available is None:
            probe = self.spec.version_command or self.spec.command
            probe = [p for p in probe if p != "{prompt}"]
            try:
                result = self._run(probe)
                self._available = True
                self._version = (result.stdout or "").strip() or None
            except FileNotFoundError:
                self._available = False
            except subprocess.TimeoutExpired:
                self._available = True
        return bool(self._available)

    @property
    def version(self) -> Optional[str]:
        self.available  # populates _version as a side effect
        return self._version

    def generate(self, prompt: str) -> str:
        if not self.available:
            raise HarnessUnavailable(
                f"harness {self.spec.name!r} is not installed "
                f"(missing {self.spec.command[0]!r})"
            )
        cmd = [prompt if part == "{prompt}" else part for part in self.spec.command]
        try:
            result = self._run(cmd)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"harness {self.spec.name!r} timed out after "
                f"{self.spec.timeout_seconds}s"
            ) from exc
        except FileNotFoundError as exc:
            raise HarnessUnavailable(
                f"harness {self.spec.name!r} is not installed"
            ) from exc

        if result.returncode != 0:
            raise RuntimeError(
                f"harness {self.spec.name!r} exited {result.returncode}: "
                f"{(result.stderr or '').strip()}"
            )
        return _unwrap(result.stdout or "")

    def describe(self) -> Dict[str, Any]:
        return {
            "name": self.spec.name,
            "version": self.version,
            "command": list(self.spec.command),
            "timeout_seconds": self.spec.timeout_seconds,
        }
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_agentic_cli.py -v
```

Expected: 7 passed

- [ ] **Step 5: 探测本机实际可用的 harness**

```bash
$CFP_PY -c "
from conv_finre_plus.generation.providers.agentic_cli import HARNESS_SPECS, AgenticCLIProvider
for name, spec in HARNESS_SPECS.items():
    p = AgenticCLIProvider(spec)
    print(f'{name:<12} available={p.available}  version={p.version!r}')
"
```

Expected: `claude_code` 与 `codex` 为 `available=True`，`openclaw` 为 `available=False`。把实际输出记进 `docs/` 的运行说明，供论文 §4.3 的 harness 配置表引用。

- [ ] **Step 6: 提交**

```bash
git add src/conv_finre_plus/generation/providers tests/test_agentic_cli.py
git commit -m "feat(cfp): agentic CLI subprocess provider with availability probing"
```

---

### Task 10: 五角色定义与解析

**Files:**
- Create: `src/conv_finre_plus/generation/roles.py`
- Create: `tests/test_roles.py`

**Interfaces:**
- Consumes: `conv_finre_plus.generation.evidence.EvidenceBundle`
- Produces:
  - `ROLE_NAMES: tuple[str, ...]` = `("profile_interpreter", "market_narrator", "advisors", "user_realizer", "consistency_critic", "coordinator")`
  - `system_prompt(role: str) -> str`
  - `render_user_prompt(bundle: EvidenceBundle) -> str`
  - `parse_advisor_panel(text: str, candidates: list[str]) -> dict[str, dict[str, str]]`（返回 `{"utility_advisor": {"msg": ...}, ...}`）
  - `parse_user_turn(text: str, candidates: list[str]) -> dict[str, str]`（返回 `{"msg": ..., "choice": ...}`；解析不到 ticker 时 `choice` 为 `""`）
  - `parse_critique(text: str) -> dict[str, Any]`（返回 `{"violations": [...], "ok": bool}`）
  - `parse_onboarding(text: str) -> list[dict[str, str]]`
  - `parse_coordinator(text: str) -> dict[str, Any]`（返回 `{"accept": bool, "reason": str}`；解析失败时 `accept=False`）
  - `extract_ticker(text: str, candidates: list[str]) -> str | None`
  - `strip_fences(text: str) -> str`
  - `ONBOARDING_SYSTEM: str`（onboarding 专用 system prompt，两条管线共用，使后端可据此区分 onboarding 与常规 step）

- [ ] **Step 1: 写失败测试**

`tests/test_roles.py`:

```python
import pytest

from conv_finre_plus.generation.roles import (
    ROLE_NAMES,
    extract_ticker,
    parse_advisor_panel,
    parse_coordinator,
    parse_critique,
    parse_onboarding,
    parse_user_turn,
    render_user_prompt,
    strip_fences,
    system_prompt,
)
from conv_finre_plus.generation.evidence import EvidenceBundle

CANDS = ["AMZN", "JPM", "LIN", "MMM", "MRK", "PG", "SPG", "TSLA", "VZ", "XOM"]


def test_role_names():
    assert ROLE_NAMES == (
        "profile_interpreter", "market_narrator", "advisors",
        "user_realizer", "consistency_critic", "coordinator",
    )


def test_every_role_has_a_system_prompt():
    for role in ROLE_NAMES:
        assert len(system_prompt(role)) > 50


def test_unknown_role_raises():
    with pytest.raises(ValueError, match="unknown role"):
        system_prompt("nope")


def test_forbidden_terms_are_banned_in_user_facing_roles():
    for role in ("market_narrator", "user_realizer"):
        text = system_prompt(role).lower()
        assert "never" in text or "do not" in text


def test_strip_fences_removes_markdown():
    assert strip_fences("```json\n{\"a\": 1}\n```") == '{"a": 1}'
    assert strip_fences("plain") == "plain"


def test_extract_ticker_picks_a_candidate():
    assert extract_ticker("I will go with (MRK) this week.", CANDS) == "MRK"
    assert extract_ticker("no ticker here", CANDS) is None


def test_extract_ticker_ignores_non_candidates():
    assert extract_ticker("I like NVDA", CANDS) is None


def test_parse_advisor_panel_reads_three_labelled_sections():
    text = (
        "utility: TSLA balances growth and control (TSLA).\n"
        "momentum: TSLA has the strongest run (TSLA).\n"
        "risk: LIN is the calmest name here (LIN).\n"
    )
    panel = parse_advisor_panel(text, CANDS)
    assert set(panel) == {"utility_advisor", "momentum_advisor", "safety_advisor"}
    assert "TSLA" in panel["utility_advisor"]["msg"]
    assert "LIN" in panel["safety_advisor"]["msg"]


def test_parse_advisor_panel_rejects_missing_sections():
    with pytest.raises(ValueError, match="missing advisor section"):
        parse_advisor_panel("utility: only one line", CANDS)


def test_parse_user_turn_extracts_choice():
    turn = parse_user_turn("I'm going with AMZN this time.", CANDS)
    assert turn["choice"] == "AMZN"
    assert turn["msg"].startswith("I'm going")


def test_parse_user_turn_without_ticker_returns_empty_choice():
    turn = parse_user_turn("I need to think about it.", CANDS)
    assert turn["choice"] == ""


def test_parse_critique_accepts_ok():
    assert parse_critique('{"ok": true, "violations": []}') == {
        "ok": True, "violations": []
    }


def test_parse_critique_collects_violations():
    result = parse_critique('{"ok": false, "violations": ["future price used"]}')
    assert result["ok"] is False
    assert result["violations"] == ["future price used"]


def test_parse_critique_of_unparseable_text_is_a_violation():
    result = parse_critique("the model rambled")
    assert result["ok"] is False
    assert result["violations"]


def test_parse_onboarding_reads_alternating_turns():
    turns = parse_onboarding(
        "advisor: What do you do?\nuser: I teach.\n"
        "advisor: And risk?\nuser: I get nervous.\n"
    )
    assert [t["role"] for t in turns] == ["advisor", "user", "advisor", "user"]
    assert turns[1]["content"] == "I teach."


def test_parse_onboarding_rejects_empty_text():
    with pytest.raises(ValueError, match="could not parse onboarding"):
        parse_onboarding("   ")


def test_onboarding_system_is_distinctive():
    from conv_finre_plus.generation.roles import ONBOARDING_SYSTEM
    assert "onboarding interview" in ONBOARDING_SYSTEM.lower()
    for role in ROLE_NAMES:
        assert "onboarding interview" not in system_prompt(role).lower()


def test_parse_coordinator_reads_accept():
    assert parse_coordinator('{"accept": true, "reason": "ok"}') == {
        "accept": True, "reason": "ok"
    }


def test_parse_coordinator_rejects_on_unparseable_output():
    result = parse_coordinator("blah")
    assert result["accept"] is False
    assert result["reason"]


def test_render_user_prompt_includes_the_payload():
    bundle = EvidenceBundle(role="market_narrator", payload={"step": 3})
    text = render_user_prompt(bundle)
    assert "step" in text and "3" in text
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_roles.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 roles.py**

`src/conv_finre_plus/generation/roles.py`:

```python
"""Five functional roles of the multi-agent synthesis pipeline (spec §5.2)."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from .evidence import EvidenceBundle

ROLE_NAMES = (
    "profile_interpreter",
    "market_narrator",
    "advisors",
    "user_realizer",
    "consistency_critic",
    "coordinator",
)

_NO_LEAK = (
    "Never mention utility functions, lambda, gamma, z-scores, inverse "
    "optimization, rankings, or any hidden benchmark label. "
)

_SYSTEM_PROMPTS: Dict[str, str] = {
    "profile_interpreter": (
        "You convert structured onboarding questionnaire fields into bounded "
        "persona cues and constraints for a financial advisory simulation. "
        "Do not invent demographics, goals, or financial facts that are absent "
        "from the fields you are given. " + _NO_LEAK +
        "Return plain text only, at most 6 short bullet-free sentences."
    ),
    "market_narrator": (
        "You turn observed market numbers into faithful natural language. "
        "You may only describe the figures you are given. Never use future "
        "prices, and never speculate about prices beyond the current step. "
        + _NO_LEAK +
        "Return plain text only, 2 to 4 sentences."
    ),
    "advisors": (
        "You simulate a panel of three financial advisors for one decision step. "
        "Advisor 1 (Rational Utility) argues for the most balanced risk-adjusted "
        "choice for this investor. Advisor 2 (Market Momentum) argues for the "
        "strongest recent trend. Advisor 3 (Risk Sensitivity) argues for capital "
        "preservation. " + _NO_LEAK +
        "Translate quantitative evidence into natural financial advice. "
        "Each advisor must name exactly one ticker in parentheses. "
        "Return exactly three lines, prefixed 'utility:', 'momentum:', 'risk:'. "
        "Plain text only, no JSON, no markdown fences."
    ),
    "user_realizer": (
        "You are the investor in a longitudinal advisory conversation. "
        "Your reasoning can be subjective, emotional, pragmatic, or inconsistent. "
        "You must stay consistent with your recorded behaviour and profile. "
        + _NO_LEAK +
        "Return plain text only, 1 to 2 sentences, naming the ticker you choose."
    ),
    "consistency_critic": (
        "You audit a draft advisory turn against its source evidence. "
        "Check factual grounding against the market snapshot, temporal order, "
        "role consistency, whether the recorded action was altered, and whether "
        "any hidden benchmark variable leaked. Do not introduce new content. "
        'Return a JSON object exactly like {"ok": true, "violations": []}. '
        "No markdown fences."
    ),
    "coordinator": (
        "You decide whether a drafted advisory turn is acceptable given the "
        "critic's findings. You must never override the gold structured evidence. "
        'Return a JSON object exactly like {"accept": true, "reason": "..."}. '
        "No markdown fences."
    ),
}


ONBOARDING_SYSTEM = (
    "Simulate a four-line onboarding interview between a financial advisor and "
    "a client, alternating 'advisor:' and 'user:'. Ground every client answer in "
    "the questionnaire fields you are given, and invent nothing else. "
    + _NO_LEAK +
    "Plain text only, exactly four lines, each prefixed 'advisor:' or 'user:'."
)


def system_prompt(role: str) -> str:
    if role not in _SYSTEM_PROMPTS:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLE_NAMES}")
    return _SYSTEM_PROMPTS[role]


def render_user_prompt(bundle: EvidenceBundle) -> str:
    return json.dumps(bundle.payload, indent=2, ensure_ascii=False, default=str)


def strip_fences(text: Optional[str]) -> str:
    if not text:
        return ""
    out = text.strip()
    out = re.sub(r"^```(?:json|text)?\s*", "", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*```$", "", out)
    return out.strip()


def extract_ticker(text: str, candidates: List[str]) -> Optional[str]:
    upper = strip_fences(text).upper()
    pattern = r"\b(" + "|".join(re.escape(c) for c in candidates) + r")\b"
    hits = re.findall(pattern, upper)
    return hits[-1] if hits else None


def parse_advisor_panel(text: str, candidates: List[str]) -> Dict[str, Dict[str, str]]:
    body = strip_fences(text)
    wanted = {
        "utility": "utility_advisor",
        "momentum": "momentum_advisor",
        "risk": "safety_advisor",
    }
    found: Dict[str, Dict[str, str]] = {}
    for line in body.splitlines():
        match = re.match(r"^\s*(utility|momentum|risk)\s*:\s*(.+)$", line, re.IGNORECASE)
        if match:
            key = wanted[match.group(1).lower()]
            found.setdefault(key, {"msg": match.group(2).strip()})
    missing = set(wanted.values()) - set(found)
    if missing:
        raise ValueError(
            f"missing advisor section(s): {sorted(missing)} in output:\n{body[:500]}"
        )
    return found


def parse_user_turn(text: str, candidates: List[str]) -> Dict[str, str]:
    body = strip_fences(text)
    if not body:
        raise ValueError("user turn was empty")
    return {"msg": body, "choice": extract_ticker(body, candidates) or ""}


def parse_critique(text: str) -> Dict[str, Any]:
    body = strip_fences(text)
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return {"ok": False, "violations": [f"critic output was not JSON: {body[:200]}"]}
    if not isinstance(obj, dict) or "ok" not in obj:
        return {"ok": False, "violations": [f"critic output missing 'ok': {body[:200]}"]}
    return {"ok": bool(obj["ok"]), "violations": list(obj.get("violations", []))}


def parse_coordinator(text: str) -> Dict[str, Any]:
    body = strip_fences(text)
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return {"accept": False, "reason": f"coordinator output was not JSON: {body[:200]}"}
    if not isinstance(obj, dict) or "accept" not in obj:
        return {"accept": False, "reason": f"coordinator output missing 'accept': {body[:200]}"}
    return {"accept": bool(obj["accept"]), "reason": str(obj.get("reason", ""))}


def parse_onboarding(text: str) -> List[Dict[str, str]]:
    body = strip_fences(text)
    turns: List[Dict[str, str]] = []
    role: Optional[str] = None
    buffer: List[str] = []

    def flush() -> None:
        if role and buffer:
            turns.append({"role": role, "content": " ".join(buffer).strip()})

    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = re.match(r"^(advisor|user)\s*:\s*(.*)$", line, re.IGNORECASE)
        if match:
            flush()
            role = match.group(1).lower()
            buffer = [match.group(2).strip()] if match.group(2).strip() else []
        elif role:
            buffer.append(line)
    flush()

    if not turns:
        raise ValueError(f"could not parse onboarding from:\n{body[:500]}")
    return turns
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_roles.py -v
```

Expected: 21 passed

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/generation/roles.py tests/test_roles.py
git commit -m "feat(cfp): five-role prompts and output parsers"
```

---

### Task 11: 多智能体管线

**Files:**
- Create: `src/conv_finre_plus/generation/pipeline_multi.py`
- Create: `tests/test_pipeline_multi.py`

**Interfaces:**
- Consumes: Task 1–10 全部
- Produces:
  - `LLMBackend`（`Protocol`，方法 `generate(system_prompt: str, user_prompt: str) -> str`）
  - `ScriptedBackend`（测试用：构造 `ScriptedBackend(responses: dict[str, list[str]])`，按 role 依次返回）
  - `MultiAgentPipeline`（构造 `MultiAgentPipeline(backends: dict[str, LLMBackend], max_regenerations: int = 2, cache: ContentCache | None = None)`；方法 `run_onboarding(ctx) -> list[dict[str,str]]`、`run_step(ctx, step, mode, references) -> StepRecord`）

`backends` 的 key 为 `ROLE_NAMES` 中的角色名。`run_step` 流程：advisors → user_realizer → consistency_critic → coordinator，被拒则重生成 user_realizer，最多 `max_regenerations` 次。

- [ ] **Step 1: 写失败测试**

`tests/test_pipeline_multi.py`:

```python
import pytest

from conv_finre_plus.common.references import build_reference_views
from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.generation.evidence import GenerationContext
from conv_finre_plus.generation.pipeline_multi import (
    MultiAgentPipeline,
    ScriptedBackend,
)

CANDS = ["AMZN", "TSLA"]

ADVISORS_OK = (
    "utility: A steady pick for you (AMZN).\n"
    "momentum: Strongest recent run (TSLA).\n"
    "risk: Calmest name here (AMZN).\n"
)


def _entry(mu, var):
    return SnapshotEntry(mu=mu, var=var, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _ctx():
    return GenerationContext(
        user_id="User_0", user_name="Yan Wang", profile={"Risk": "moderate"},
        tape_tickers=CANDS,
        snapshots_by_step={1: {"AMZN": _entry(0.01, 1e-4),
                               "TSLA": _entry(0.02, 4e-4)}},
        observed_choices={1: "AMZN"},
        preference=PreferenceEstimate(protocol="oracle", sign="constrained",
                                      lambda_value=0.2, gamma_value=0.1,
                                      n_evidence_steps=23),
        onboarding=[], step_history=[],
    )


def _views(ctx):
    return build_reference_views(ctx.snapshots_by_step[1], CANDS,
                                 lam_c=0.2, gam_c=0.1, lam_f=0.2, gam_f=0.1)


def _pipeline(user_msgs, critiques, coord=None):
    return MultiAgentPipeline(
        backends={
            "profile_interpreter": ScriptedBackend({"profile_interpreter": ["cues"]}),
            "market_narrator": ScriptedBackend({"market_narrator": ["narration"]}),
            "advisors": ScriptedBackend({"advisors": [ADVISORS_OK] * 5}),
            "user_realizer": ScriptedBackend({"user_realizer": user_msgs}),
            "consistency_critic": ScriptedBackend({"consistency_critic": critiques}),
            "coordinator": ScriptedBackend(
                {"coordinator": coord or ['{"accept": true, "reason": "ok"}'] * 5}
            ),
        }
    )


def test_clean_step_produces_a_valid_record():
    ctx = _ctx()
    pipe = _pipeline(["I'll take AMZN."], ['{"ok": true, "violations": []}'])
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))

    assert rec.step == 1
    assert rec.user_turn.choice == "AMZN"
    assert rec.user_turn.choice_source == "human_ground_truth"
    assert rec.critic.violations == []
    assert rec.critic.n_regenerations == 0
    assert sorted(rec.advisor_panel.utility_advisor.rank) == sorted(CANDS)


def test_advisor_ranks_come_from_the_reference_views():
    ctx = _ctx()
    views = _views(ctx)
    pipe = _pipeline(["I'll take AMZN."], ['{"ok": true, "violations": []}'])
    rec = pipe.run_step(ctx, step=1, mode="realization", references=views)
    assert rec.advisor_panel.utility_advisor.rank == views.utility_rank
    assert rec.advisor_panel.momentum_advisor.rank == views.momentum_rank
    assert rec.advisor_panel.safety_advisor.rank == views.safety_rank


def test_realization_mode_forces_the_recorded_choice():
    ctx = _ctx()
    pipe = _pipeline(["Actually I want TSLA."], ['{"ok": true, "violations": []}'])
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.user_turn.choice == "AMZN"


def test_simulation_mode_keeps_the_model_choice():
    ctx = _ctx()
    pipe = _pipeline(["I want TSLA."], ['{"ok": true, "violations": []}'])
    rec = pipe.run_step(ctx, step=1, mode="simulation", references=_views(ctx))
    assert rec.user_turn.choice == "TSLA"
    assert rec.user_turn.choice_source == "simulated"


def test_critic_rejection_triggers_regeneration():
    ctx = _ctx()
    pipe = _pipeline(
        user_msgs=["My lambda is 0.2 so AMZN.", "I'll take AMZN."],
        critiques=['{"ok": false, "violations": ["hidden parameter leaked"]}',
                   '{"ok": true, "violations": []}'],
    )
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.critic.n_regenerations == 1
    assert rec.user_turn.msg == "I'll take AMZN."


def test_regeneration_is_capped_and_violations_are_kept():
    ctx = _ctx()
    pipe = MultiAgentPipeline(
        backends={
            "profile_interpreter": ScriptedBackend({"profile_interpreter": ["cues"]}),
            "market_narrator": ScriptedBackend({"market_narrator": ["n"]}),
            "advisors": ScriptedBackend({"advisors": [ADVISORS_OK] * 5}),
            "user_realizer": ScriptedBackend({"user_realizer": ["bad AMZN"] * 5}),
            "consistency_critic": ScriptedBackend(
                {"consistency_critic": ['{"ok": false, "violations": ["nope"]}'] * 5}
            ),
            "coordinator": ScriptedBackend(
                {"coordinator": ['{"accept": false, "reason": "retry"}'] * 5}
            ),
        },
        max_regenerations=2,
    )
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    assert rec.critic.n_regenerations == 2
    assert "nope" in rec.critic.violations


def test_onboarding_is_parsed_into_turns():
    ctx = _ctx()
    pipe = MultiAgentPipeline(
        backends={
            "profile_interpreter": ScriptedBackend({"profile_interpreter": ["cues"]}),
            "market_narrator": ScriptedBackend({"market_narrator": ["n"]}),
            "advisors": ScriptedBackend({"advisors": [ADVISORS_OK]}),
            "user_realizer": ScriptedBackend(
                {"user_realizer": ["advisor: Tell me about work.\n"
                                   "user: I teach.\n"
                                   "advisor: And risk?\n"
                                   "user: I worry."]}
            ),
            "consistency_critic": ScriptedBackend({"consistency_critic": ["{}"]}),
            "coordinator": ScriptedBackend({"coordinator": ["{}"]}),
        }
    )
    turns = pipe.run_onboarding(ctx)
    assert [t["role"] for t in turns] == ["advisor", "user", "advisor", "user"]


def test_provenance_records_every_role_call():
    ctx = _ctx()
    pipe = _pipeline(["I'll take AMZN."], ['{"ok": true, "violations": []}'])
    rec = pipe.run_step(ctx, step=1, mode="realization", references=_views(ctx))
    roles = {call.role for call in rec.provenance}
    assert {"advisors", "user_realizer", "consistency_critic"} <= roles
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_pipeline_multi.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 pipeline_multi.py**

`src/conv_finre_plus/generation/pipeline_multi.py`:

```python
"""Multi-agent conversation synthesis (spec §5.2)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol

from ..common.cache import ContentCache
from ..common.references import ReferenceViews
from ..common.schemas import (
    AdvisorPanel,
    AdvisorTurn,
    CriticReport,
    RoleCall,
    StepRecord,
    UserTurn,
)
from . import evidence as ev
from . import roles


class LLMBackend(Protocol):
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class ScriptedBackend:
    """Deterministic backend for tests: replays canned responses per role."""

    def __init__(self, responses: Dict[str, List[str]]) -> None:
        self._responses = {k: list(v) for k, v in responses.items()}
        self._cursor: Dict[str, int] = {k: 0 for k in responses}
        self.name = "scripted"
        self.model = "scripted"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        role = next(iter(self._responses))
        queue = self._responses[role]
        idx = min(self._cursor[role], len(queue) - 1)
        self._cursor[role] += 1
        return queue[idx]


class MultiAgentPipeline:
    def __init__(
        self,
        backends: Dict[str, LLMBackend],
        max_regenerations: int = 2,
        cache: Optional[ContentCache] = None,
    ) -> None:
        missing = set(roles.ROLE_NAMES) - set(backends)
        if missing:
            raise ValueError(f"missing backends for roles: {sorted(missing)}")
        self.backends = backends
        self.max_regenerations = max_regenerations
        self.cache = cache

    def _call(
        self,
        role: str,
        bundle: ev.EvidenceBundle,
        provenance: List[RoleCall],
        salt: str = "",
        system_override: Optional[str] = None,
    ) -> str:
        backend = self.backends[role]
        system = system_override or roles.system_prompt(role)
        user = roles.render_user_prompt(bundle)

        def compute() -> str:
            return backend.generate(system_prompt=system, user_prompt=user)

        if self.cache is None:
            text = compute()
        else:
            text = self.cache.get_or_compute(
                {
                    "role": role,
                    "evidence": bundle.hash,
                    "model": getattr(backend, "model", "unknown"),
                    "salt": salt,
                },
                compute,
            )

        provenance.append(
            RoleCall(
                role=role,
                provider=getattr(backend, "name", "unknown"),
                model=getattr(backend, "model", "unknown"),
                evidence_hash=bundle.hash,
            )
        )
        return text

    def run_onboarding(self, ctx: ev.GenerationContext) -> List[Dict[str, str]]:
        provenance: List[RoleCall] = []
        bundle = ev.for_profile_interpreter(ctx)
        self._call("profile_interpreter", bundle, provenance)
        text = self._call(
            "user_realizer", bundle, provenance,
            salt="onboarding", system_override=roles.ONBOARDING_SYSTEM,
        )
        return roles.parse_onboarding(text)

    def run_step(
        self,
        ctx: ev.GenerationContext,
        step: int,
        mode: str,
        references: ReferenceViews,
    ) -> StepRecord:
        provenance: List[RoleCall] = []

        narrator_bundle = ev.for_market_narrator(ctx, step)
        self._call("market_narrator", narrator_bundle, provenance)

        advisor_bundle = ev.for_advisors(ctx, step)
        advisor_text = self._call("advisors", advisor_bundle, provenance)
        parsed = roles.parse_advisor_panel(advisor_text, ctx.tape_tickers)
        panel = AdvisorPanel(
            utility_advisor=AdvisorTurn(
                msg=parsed["utility_advisor"]["msg"], rank=references.utility_rank),
            momentum_advisor=AdvisorTurn(
                msg=parsed["momentum_advisor"]["msg"], rank=references.momentum_rank),
            safety_advisor=AdvisorTurn(
                msg=parsed["safety_advisor"]["msg"], rank=references.safety_rank),
        )

        violations: List[str] = []
        n_regen = 0
        user_bundle = ev.for_user_realizer(ctx, step, mode)
        user_parsed: Dict[str, str] = {}

        while True:
            text = self._call(
                "user_realizer", user_bundle, provenance, salt=f"step{step}#{n_regen}"
            )
            user_parsed = roles.parse_user_turn(text, ctx.tape_tickers)

            critic_bundle = ev.for_consistency_critic(ctx, step, draft=user_parsed)
            critique = roles.parse_critique(
                self._call("consistency_critic", critic_bundle, provenance,
                           salt=f"step{step}#{n_regen}")
            )

            coord_bundle = ev.for_coordinator(ctx, step, user_parsed, critique)
            decision = roles.parse_coordinator(
                self._call("coordinator", coord_bundle, provenance,
                           salt=f"step{step}#{n_regen}")
            )

            if decision["accept"] and critique["ok"]:
                break
            violations.extend(critique["violations"])
            if n_regen >= self.max_regenerations:
                break
            n_regen += 1

        if mode == "realization":
            choice = ctx.observed_choices[step]
            choice_source = "human_ground_truth"
        else:
            choice = user_parsed["choice"] or references.revealed_rank[0]
            choice_source = "simulated"

        return StepRecord(
            step=step,
            date=ctx.step_history[-1].get("date", "") if ctx.step_history else "",
            market_snapshot=ctx.snapshots_by_step[step],
            preference_used_in_generation=ctx.preference,
            advisor_panel=panel,
            user_turn=UserTurn(
                msg=user_parsed["msg"], choice=choice, choice_source=choice_source
            ),
            critic=CriticReport(violations=violations, n_regenerations=n_regen),
            provenance=provenance,
        )
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_pipeline_multi.py -v
```

Expected: 8 passed

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/generation/pipeline_multi.py tests/test_pipeline_multi.py
git commit -m "feat(cfp): multi-agent synthesis pipeline with critic/coordinator loop"
```

---

### Task 12: 单智能体配对臂

**Files:**
- Create: `src/conv_finre_plus/generation/pipeline_single.py`
- Create: `tests/test_pipeline_single.py`

**Interfaces:**
- Consumes: Task 1–11
- Produces: `SingleAgentPipeline`（构造 `SingleAgentPipeline(backend: LLMBackend, cache: ContentCache | None = None)`；方法 `run_onboarding(ctx) -> list[dict[str,str]]`、`run_step(ctx, step, mode, references) -> StepRecord`），签名与 `MultiAgentPipeline` 完全一致，便于配对实验直接替换。

单智能体臂用**一次**调用同时产出三条 advisor 发言与用户回应，不做 critic/coordinator 检查（`critic.n_regenerations` 恒为 0，`violations` 恒为空）。它消费的 evidence bundle 与多智能体臂的 advisor bundle + user bundle 合并后完全一致 —— 保证 §5.7 的配对设计。

- [ ] **Step 1: 写失败测试**

`tests/test_pipeline_single.py`:

```python
import pytest

from conv_finre_plus.common.references import build_reference_views
from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.generation.evidence import GenerationContext
from conv_finre_plus.generation.pipeline_single import SingleAgentPipeline

CANDS = ["AMZN", "TSLA"]

COMBINED = (
    "utility: A steady pick for you (AMZN).\n"
    "momentum: Strongest recent run (TSLA).\n"
    "risk: Calmest name here (AMZN).\n"
    "user: I'll take AMZN, it feels safer.\n"
)


class OneShotBackend:
    name = "oneshot"
    model = "oneshot"

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def generate(self, system_prompt, user_prompt):
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


def _entry(mu, var):
    return SnapshotEntry(mu=mu, var=var, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _ctx():
    return GenerationContext(
        user_id="User_0", user_name="Yan Wang", profile={"Risk": "moderate"},
        tape_tickers=CANDS,
        snapshots_by_step={1: {"AMZN": _entry(0.01, 1e-4),
                               "TSLA": _entry(0.02, 4e-4)}},
        observed_choices={1: "AMZN"},
        preference=PreferenceEstimate(protocol="oracle", sign="constrained",
                                      lambda_value=0.2, gamma_value=0.1,
                                      n_evidence_steps=23),
        onboarding=[], step_history=[],
    )


def _views(ctx):
    return build_reference_views(ctx.snapshots_by_step[1], CANDS,
                                 lam_c=0.2, gam_c=0.1, lam_f=0.2, gam_f=0.1)


def test_single_call_produces_the_whole_turn():
    ctx = _ctx()
    backend = OneShotBackend([COMBINED])
    rec = SingleAgentPipeline(backend).run_step(
        ctx, step=1, mode="realization", references=_views(ctx))

    assert backend.calls == 1
    assert rec.user_turn.choice == "AMZN"
    assert "steady" in rec.advisor_panel.utility_advisor.msg
    assert rec.critic.n_regenerations == 0
    assert rec.critic.violations == []


def test_ranks_match_the_reference_views():
    ctx = _ctx()
    views = _views(ctx)
    rec = SingleAgentPipeline(OneShotBackend([COMBINED])).run_step(
        ctx, step=1, mode="realization", references=views)
    assert rec.advisor_panel.momentum_advisor.rank == views.momentum_rank


def test_simulation_mode_keeps_the_model_choice():
    ctx = _ctx()
    text = COMBINED.replace("I'll take AMZN, it feels safer.", "I want TSLA.")
    rec = SingleAgentPipeline(OneShotBackend([text])).run_step(
        ctx, step=1, mode="simulation", references=_views(ctx))
    assert rec.user_turn.choice == "TSLA"
    assert rec.user_turn.choice_source == "simulated"


def test_missing_user_line_raises():
    ctx = _ctx()
    text = "utility: a (AMZN).\nmomentum: b (TSLA).\nrisk: c (AMZN).\n"
    with pytest.raises(ValueError, match="missing user line"):
        SingleAgentPipeline(OneShotBackend([text])).run_step(
            ctx, step=1, mode="realization", references=_views(ctx))


def test_signature_matches_the_multi_agent_pipeline():
    import inspect
    from conv_finre_plus.generation.pipeline_multi import MultiAgentPipeline

    a = inspect.signature(SingleAgentPipeline.run_step).parameters
    b = inspect.signature(MultiAgentPipeline.run_step).parameters
    assert list(a) == list(b)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_pipeline_single.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 pipeline_single.py**

`src/conv_finre_plus/generation/pipeline_single.py`:

```python
"""Single-agent paired control arm (spec §5.3).

Consumes exactly the same evidence as the multi-agent arm but produces the
whole turn in one call, with no critic or coordinator stage.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from ..common.cache import ContentCache
from ..common.references import ReferenceViews
from ..common.schemas import (
    AdvisorPanel,
    AdvisorTurn,
    CriticReport,
    RoleCall,
    StepRecord,
    UserTurn,
)
from . import evidence as ev
from . import roles
from .pipeline_multi import LLMBackend

_SYSTEM = (
    "You simulate one step of a longitudinal financial advisory conversation. "
    "Produce a three-advisor panel and the investor's reply in a single answer. "
    "Advisor 1 (Rational Utility) argues for the most balanced risk-adjusted "
    "choice, Advisor 2 (Market Momentum) for the strongest recent trend, "
    "Advisor 3 (Risk Sensitivity) for capital preservation. "
    "Never mention utility functions, lambda, gamma, z-scores, inverse "
    "optimization, rankings, or any hidden benchmark label. "
    "Return exactly four lines prefixed 'utility:', 'momentum:', 'risk:', "
    "'user:'. Each advisor names one ticker in parentheses. "
    "Plain text only, no JSON, no markdown fences."
)

class SingleAgentPipeline:
    def __init__(
        self, backend: LLMBackend, cache: Optional[ContentCache] = None
    ) -> None:
        self.backend = backend
        self.cache = cache

    def _call(
        self, system: str, bundle: ev.EvidenceBundle,
        provenance: List[RoleCall], salt: str = "",
    ) -> str:
        user = roles.render_user_prompt(bundle)

        def compute() -> str:
            return self.backend.generate(system_prompt=system, user_prompt=user)

        if self.cache is None:
            text = compute()
        else:
            text = self.cache.get_or_compute(
                {
                    "role": "single_agent",
                    "evidence": bundle.hash,
                    "model": getattr(self.backend, "model", "unknown"),
                    "salt": salt,
                },
                compute,
            )
        provenance.append(
            RoleCall(
                role="single_agent",
                provider=getattr(self.backend, "name", "unknown"),
                model=getattr(self.backend, "model", "unknown"),
                evidence_hash=bundle.hash,
            )
        )
        return text

    def run_onboarding(self, ctx: ev.GenerationContext) -> List[Dict[str, str]]:
        provenance: List[RoleCall] = []
        bundle = ev.for_profile_interpreter(ctx)
        return roles.parse_onboarding(
            self._call(roles.ONBOARDING_SYSTEM, bundle, provenance, salt="onboarding")
        )

    def run_step(
        self,
        ctx: ev.GenerationContext,
        step: int,
        mode: str,
        references: ReferenceViews,
    ) -> StepRecord:
        provenance: List[RoleCall] = []

        # Same evidence as the multi-agent arm: advisor view plus user view.
        advisor_payload = ev.for_advisors(ctx, step).payload
        user_payload = ev.for_user_realizer(ctx, step, mode).payload
        bundle = ev.EvidenceBundle(
            role="single_agent",
            payload={"advisor_view": advisor_payload, "user_view": user_payload},
        )

        text = roles.strip_fences(
            self._call(_SYSTEM, bundle, provenance, salt=f"step{step}")
        )
        panel_parsed = roles.parse_advisor_panel(text, ctx.tape_tickers)

        user_match = re.search(r"^\s*user\s*:\s*(.+)$", text, re.IGNORECASE | re.MULTILINE)
        if not user_match:
            raise ValueError(f"missing user line in single-agent output:\n{text[:500]}")
        user_msg = user_match.group(1).strip()

        if mode == "realization":
            choice = ctx.observed_choices[step]
            choice_source = "human_ground_truth"
        else:
            choice = (
                roles.extract_ticker(user_msg, ctx.tape_tickers)
                or references.revealed_rank[0]
            )
            choice_source = "simulated"

        return StepRecord(
            step=step,
            date=ctx.step_history[-1].get("date", "") if ctx.step_history else "",
            market_snapshot=ctx.snapshots_by_step[step],
            preference_used_in_generation=ctx.preference,
            advisor_panel=AdvisorPanel(
                utility_advisor=AdvisorTurn(
                    msg=panel_parsed["utility_advisor"]["msg"],
                    rank=references.utility_rank),
                momentum_advisor=AdvisorTurn(
                    msg=panel_parsed["momentum_advisor"]["msg"],
                    rank=references.momentum_rank),
                safety_advisor=AdvisorTurn(
                    msg=panel_parsed["safety_advisor"]["msg"],
                    rank=references.safety_rank),
            ),
            user_turn=UserTurn(
                msg=user_msg, choice=choice, choice_source=choice_source),
            critic=CriticReport(violations=[], n_regenerations=0),
            provenance=provenance,
        )
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_pipeline_single.py -v
```

Expected: 5 passed

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/generation/pipeline_single.py tests/test_pipeline_single.py
git commit -m "feat(cfp): single-agent paired control arm"
```

---

### Task 13: agentic user 模拟器（Task B）

**Files:**
- Create: `src/conv_finre_plus/generation/user_sim.py`
- Create: `tests/test_user_sim.py`

**Interfaces:**
- Consumes: Task 8、9、10
- Produces:
  - `SimulatorLeakage(Exception)`
  - `build_simulator_prompt(ctx, step) -> str`
  - `parse_simulator_output(text: str, candidates: list[str]) -> dict[str, Any]`（返回 `{"choice": str, "rationale": str, "confidence": float | None}`）
  - `AgenticUserSimulator`（构造 `AgenticUserSimulator(provider, harness_name, run_idx=0, cache=None)`；方法 `simulate_step(ctx, step) -> dict[str, Any]`）

硬性约束：`build_simulator_prompt` 必须调用 `ev.for_user_realizer(ctx, step, mode="simulation")`，因此当前步及未来的真人选择在数据层就拿不到。另加一道显式断言：若渲染出的 prompt 文本中出现了 `ctx.observed_choices[step]` 作为独立 token 且该 ticker 不在候选清单的正常上下文里，则抛 `SimulatorLeakage` —— 这是纵深防御，防止将来有人改坏 evidence 层。

> 说明：候选清单本身必然包含该 ticker，所以泄露检查针对的是 `recorded_choice` 键与「本步已选」字样，不是 ticker 出现本身。

- [ ] **Step 1: 写失败测试**

`tests/test_user_sim.py`:

```python
import pytest

from conv_finre_plus.common.schemas import PreferenceEstimate, SnapshotEntry
from conv_finre_plus.generation.evidence import GenerationContext
from conv_finre_plus.generation.user_sim import (
    AgenticUserSimulator,
    SimulatorLeakage,
    build_simulator_prompt,
    parse_simulator_output,
)

CANDS = ["AMZN", "TSLA"]


class StubProvider:
    def __init__(self, text):
        self.text = text
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        return self.text

    def describe(self):
        return {"name": "stub", "version": "0.1"}


def _entry(mu):
    return SnapshotEntry(mu=mu, var=1e-4, mdd=0.01, ret_7d=0.03, vol=0.01,
                         current_price=100.0, price_trend=[99.0, 100.0])


def _ctx():
    return GenerationContext(
        user_id="User_0", user_name="Yan Wang", profile={"Risk": "moderate"},
        tape_tickers=CANDS,
        snapshots_by_step={s: {"AMZN": _entry(0.01), "TSLA": _entry(0.02)}
                           for s in (1, 2, 3)},
        observed_choices={1: "AMZN", 2: "TSLA", 3: "AMZN"},
        preference=PreferenceEstimate(protocol="oracle", sign="constrained",
                                      lambda_value=0.2, gamma_value=0.1,
                                      n_evidence_steps=3),
        onboarding=[{"role": "advisor", "content": "hi"}], step_history=[],
    )


def test_prompt_never_contains_the_recorded_choice_key():
    prompt = build_simulator_prompt(_ctx(), step=3)
    assert "recorded_choice" not in prompt


def test_prompt_contains_only_past_choices():
    prompt = build_simulator_prompt(_ctx(), step=3)
    assert "past_choices" in prompt
    assert '"3"' not in prompt.split("past_choices")[1][:200]


def test_prompt_never_leaks_the_preference():
    prompt = build_simulator_prompt(_ctx(), step=3).lower()
    assert "lambda_value" not in prompt and "gamma_value" not in prompt


def test_parse_simulator_output_reads_json():
    out = parse_simulator_output(
        '{"choice": "TSLA", "rationale": "momentum", "confidence": 0.7}', CANDS)
    assert out == {"choice": "TSLA", "rationale": "momentum", "confidence": 0.7}


def test_parse_simulator_output_falls_back_to_ticker_extraction():
    out = parse_simulator_output("I would pick TSLA this week.", CANDS)
    assert out["choice"] == "TSLA"
    assert out["rationale"].startswith("I would pick")
    assert out["confidence"] is None


def test_parse_simulator_output_rejects_unknown_ticker():
    with pytest.raises(ValueError, match="not in the candidate set"):
        parse_simulator_output('{"choice": "NVDA", "rationale": "x"}', CANDS)


def test_parse_simulator_output_rejects_empty_text():
    with pytest.raises(ValueError, match="empty"):
        parse_simulator_output("   ", CANDS)


def test_simulate_step_marks_the_choice_as_simulated():
    provider = StubProvider('{"choice": "TSLA", "rationale": "trend"}')
    sim = AgenticUserSimulator(provider, harness_name="claude_code")
    result = sim.simulate_step(_ctx(), step=3)
    assert result["choice"] == "TSLA"
    assert result["choice_source"] == "simulated"
    assert result["harness"]["name"] == "stub"


def test_simulate_step_disagreeing_with_the_human_is_allowed():
    provider = StubProvider('{"choice": "TSLA", "rationale": "trend"}')
    result = AgenticUserSimulator(provider, "codex").simulate_step(_ctx(), step=3)
    assert result["choice"] != _ctx().observed_choices[3]


def test_leakage_guard_fires_if_evidence_layer_is_bypassed():
    ctx = _ctx()
    ctx.step_history = [{"note": "the user already picked AMZN at this step"}]
    with pytest.raises(SimulatorLeakage):
        build_simulator_prompt(ctx, step=3)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_user_sim.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 user_sim.py**

`src/conv_finre_plus/generation/user_sim.py`:

```python
"""Task B: agentic users choose freely, with no access to the human action."""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from ..common.cache import ContentCache
from . import evidence as ev
from . import roles

_INSTRUCTION = (
    "You are simulating an individual retail investor making one weekly stock "
    "decision. Use only the profile, onboarding conversation, market snapshot, "
    "and your own past choices shown below. Decide which single stock to buy "
    "this step, as this person would decide -- not as an optimal agent would.\n"
    'Return a JSON object exactly like {"choice": "TICKER", "rationale": '
    '"one or two sentences", "confidence": 0.0} and nothing else.'
)

_LEAK_PATTERNS = (
    r"already\s+picked",
    r"already\s+chose",
    r"recorded[_\s]choice",
    r"this\s+step['’]?s\s+choice",
    r"actual\s+choice\s+at\s+this\s+step",
)


class SimulatorLeakage(Exception):
    """The prompt would have revealed the human action for the current step."""


def build_simulator_prompt(ev_ctx: ev.GenerationContext, step: int) -> str:
    bundle = ev.for_user_realizer(ev_ctx, step, mode="simulation")
    payload = dict(bundle.payload)
    payload.pop("preference", None)
    body = json.dumps(payload, indent=2, ensure_ascii=False, default=str)

    for pattern in _LEAK_PATTERNS:
        if re.search(pattern, body, re.IGNORECASE):
            raise SimulatorLeakage(
                f"simulator prompt for step {step} matched leakage pattern {pattern!r}"
            )
    return f"{_INSTRUCTION}\n\n{body}"


def parse_simulator_output(text: str, candidates: List[str]) -> Dict[str, Any]:
    body = roles.strip_fences(text)
    if not body:
        raise ValueError("simulator output was empty")

    choice: Optional[str] = None
    rationale = body
    confidence: Optional[float] = None

    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        obj = None

    if isinstance(obj, dict):
        choice = str(obj.get("choice", "")).strip().upper() or None
        rationale = str(obj.get("rationale", "")).strip() or body
        raw_conf = obj.get("confidence")
        confidence = float(raw_conf) if isinstance(raw_conf, (int, float)) else None
        if choice is not None and choice not in candidates:
            raise ValueError(
                f"simulator chose {choice!r}, which is not in the candidate set"
            )
    else:
        choice = roles.extract_ticker(body, candidates)

    if not choice:
        raise ValueError(f"could not read a candidate ticker from: {body[:200]}")
    return {"choice": choice, "rationale": rationale, "confidence": confidence}


class AgenticUserSimulator:
    def __init__(
        self,
        provider: Any,
        harness_name: str,
        run_idx: int = 0,
        cache: Optional[ContentCache] = None,
    ) -> None:
        self.provider = provider
        self.harness_name = harness_name
        self.run_idx = run_idx
        self.cache = cache

    def simulate_step(self, ctx: ev.GenerationContext, step: int) -> Dict[str, Any]:
        prompt = build_simulator_prompt(ctx, step)

        def compute() -> str:
            return self.provider.generate(prompt)

        if self.cache is None:
            text = compute()
        else:
            text = self.cache.get_or_compute(
                {
                    "harness": self.harness_name,
                    "run_idx": self.run_idx,
                    "user": ctx.user_id,
                    "step": step,
                    "prompt": prompt,
                },
                compute,
            )

        parsed = parse_simulator_output(text, ctx.tape_tickers)
        return {
            "step": step,
            "choice": parsed["choice"],
            "rationale": parsed["rationale"],
            "confidence": parsed["confidence"],
            "choice_source": "simulated",
            "harness": self.provider.describe(),
            "run_idx": self.run_idx,
        }
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_user_sim.py -v
```

Expected: 10 passed

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/generation/user_sim.py tests/test_user_sim.py
git commit -m "feat(cfp): agentic user simulator with leakage guard"
```

---

### Task 14: 旧格式适配器

**Files:**
- Create: `src/conv_finre_plus/generation/adapters.py`
- Create: `tests/test_adapters.py`

**Interfaces:**
- Consumes: `conv_finre_plus.common.schemas.*`
- Produces:
  - `ONBOARDING_MARKER: str` = `"The onboarding is complete. A panel of experts has joined."`
  - `from_legacy_user_conversation(history_path, select_path, user_id, user_name="", tape_id="legacy", arch="single_agent") -> Conversation`
  - `from_multi_llm_finre_output(full_conversation_path, user_name_to_id=None) -> Conversation`

- [ ] **Step 1: 写失败测试**

`tests/test_adapters.py`:

```python
import os

import pytest

from conv_finre_plus.generation.adapters import (
    ONBOARDING_MARKER,
    from_legacy_user_conversation,
)

LEGACY_DIR = "../user_conversation"
HISTORY = os.path.join(LEGACY_DIR, "User_0_conversation_history.json")
SELECT = os.path.join(LEGACY_DIR, "User_0_conversation_select.json")

pytestmark = pytest.mark.skipif(
    not os.path.exists(HISTORY), reason="legacy user_conversation/ not available"
)


@pytest.fixture(scope="module")
def conv():
    return from_legacy_user_conversation(HISTORY, SELECT, user_id="User_0",
                                         user_name="Yan Wang")


def test_marker_constant():
    assert ONBOARDING_MARKER.startswith("The onboarding is complete")


def test_conversation_has_23_steps(conv):
    assert len(conv.steps) == 23
    assert [s.step for s in conv.steps] == list(range(1, 24))


def test_onboarding_is_split_off_before_the_marker(conv):
    assert len(conv.onboarding) >= 2
    assert all(t["role"] in {"advisor", "user"} for t in conv.onboarding)
    assert all(ONBOARDING_MARKER not in t["content"] for t in conv.onboarding)


def test_choices_are_marked_as_human_ground_truth(conv):
    assert all(s.user_turn.choice_source == "human_ground_truth" for s in conv.steps)


def test_first_step_matches_the_published_labels(conv):
    step = conv.steps[0]
    assert step.user_turn.choice == "AMZN"
    assert step.advisor_panel.utility_advisor.rank[0] == "TSLA"
    assert step.advisor_panel.safety_advisor.rank[0] == "LIN"
    assert step.date == "2025-08-15"


def test_snapshot_numbers_survive_the_conversion(conv):
    amzn = conv.steps[0].market_snapshot["AMZN"]
    assert amzn.mu == pytest.approx(0.00646406, rel=1e-5)
    assert amzn.ret_7d == pytest.approx(0.039, abs=1e-3)
    assert len(amzn.price_trend) == 7


def test_source_is_human_and_arch_is_recorded(conv):
    assert conv.source.kind == "human"
    assert conv.generation.arch == "single_agent"
    assert conv.generation.mode == "realization"
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_adapters.py -v
```

Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现 adapters.py**

`src/conv_finre_plus/generation/adapters.py`:

```python
"""Adapters from pre-existing output formats to the canonical schema."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..common.schemas import (
    AdvisorPanel,
    AdvisorTurn,
    Conversation,
    GenerationInfo,
    MarketInfo,
    PreferenceEstimate,
    SnapshotEntry,
    SourceInfo,
    StepRecord,
    UserTurn,
)

ONBOARDING_MARKER = "The onboarding is complete. A panel of experts has joined."


def _load(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _money(value: Any) -> float:
    return float(re.sub(r"[^0-9.\-]", "", str(value)))


def _percent(value: Any) -> float:
    return float(str(value).strip().rstrip("%")) / 100.0


def _snapshot_entry(raw: Dict[str, Any]) -> SnapshotEntry:
    return SnapshotEntry(
        mu=float(raw["mu"]),
        var=float(raw["var"]),
        mdd=float(raw["mdd"]),
        ret_7d=_percent(raw["7d_ret"]),
        vol=float(raw["vol"]),
        current_price=_money(raw["current_price"]),
        price_trend=[_money(p) for p in raw["price_trend"]],
    )


def _split_onboarding(history: List[Dict[str, Any]]) -> Tuple[List[Dict[str, str]], int]:
    for idx, msg in enumerate(history):
        if msg.get("role") == "system" and ONBOARDING_MARKER in msg.get("content", ""):
            onboarding = [
                {"role": str(m["role"]), "content": str(m["content"])}
                for m in history[:idx]
            ]
            return onboarding, idx
    raise ValueError("onboarding marker not found in legacy history")


def from_legacy_user_conversation(
    history_path: str | Path,
    select_path: str | Path,
    user_id: str,
    user_name: str = "",
    tape_id: str = "legacy",
    arch: str = "single_agent",
) -> Conversation:
    history = _load(history_path)
    selections = _load(select_path)
    onboarding, _ = _split_onboarding(history)

    steps: List[StepRecord] = []
    candidates: List[str] = []
    for item in selections:
        snapshot = {t: _snapshot_entry(v) for t, v in item["market_snapshot"].items()}
        candidates = sorted(snapshot)
        dna = item.get("calibrated_dna", {})
        panel = item["advisor_panel"]
        steps.append(
            StepRecord(
                step=int(item["step"]),
                date=str(item.get("date", "")),
                market_snapshot=snapshot,
                preference_used_in_generation=PreferenceEstimate(
                    protocol="oracle",
                    sign="constrained",
                    lambda_value=float(dna.get("lambda", 0.0)),
                    gamma_value=float(dna.get("gamma", 0.0)),
                    n_evidence_steps=len(selections),
                ),
                advisor_panel=AdvisorPanel(
                    utility_advisor=AdvisorTurn(
                        msg=panel["utility_advisor"]["msg"],
                        rank=list(panel["utility_advisor"]["rank"])),
                    momentum_advisor=AdvisorTurn(
                        msg=panel["momentum_advisor"]["msg"],
                        rank=list(panel["momentum_advisor"]["rank"])),
                    safety_advisor=AdvisorTurn(
                        msg=panel["safety_advisor"]["msg"],
                        rank=list(panel["safety_advisor"]["rank"])),
                ),
                user_turn=UserTurn(
                    msg=item["user_turn"]["msg"],
                    choice=item["user_turn"]["choice"],
                    choice_source="human_ground_truth",
                ),
            )
        )

    return Conversation(
        user_id=user_id,
        user_name=user_name or user_id,
        source=SourceInfo(kind="human", run_idx=0),
        generation=GenerationInfo(
            arch=arch, mode="realization", config_fingerprint="legacy:notebook"
        ),
        market=MarketInfo(tape_id=tape_id, regime="base", candidates=candidates),
        onboarding=onboarding,
        steps=steps,
    )


def from_multi_llm_finre_output(
    full_conversation_path: str | Path,
    user_name_to_id: Optional[Dict[str, str]] = None,
) -> Conversation:
    """Convert `outputs/<run>/<user>/full_conversation.json` to canonical form."""
    raw = _load(full_conversation_path)
    dna = raw.get("calibrated_dna", {})
    name = raw.get("user_name", "")
    user_id = (user_name_to_id or {}).get(name, raw.get("user_id", "user_00"))

    steps: List[StepRecord] = []
    candidates: List[str] = []
    for item in raw.get("step_dialogues", []):
        snapshot = {t: _snapshot_entry(v) for t, v in item["market_snapshot"].items()}
        candidates = sorted(snapshot)
        ranks = item.get("internal_ground_truth_rankings", {})
        panel = item["advisor_panel"]
        steps.append(
            StepRecord(
                step=int(item["step"]),
                date=str(item.get("date", "")),
                market_snapshot=snapshot,
                preference_used_in_generation=PreferenceEstimate(
                    protocol="oracle",
                    sign="constrained",
                    lambda_value=float(dna.get("lambda_value", 0.0)),
                    gamma_value=float(dna.get("gamma_value", 0.0)),
                    n_evidence_steps=len(raw.get("step_dialogues", [])),
                ),
                advisor_panel=AdvisorPanel(
                    utility_advisor=AdvisorTurn(
                        msg=panel["utility"]["advisor_message"],
                        rank=list(ranks.get("utility", candidates))),
                    momentum_advisor=AdvisorTurn(
                        msg=panel["momentum"]["advisor_message"],
                        rank=list(ranks.get("return", candidates))),
                    safety_advisor=AdvisorTurn(
                        msg=panel["risk"]["advisor_message"],
                        rank=list(ranks.get("volatility", candidates))),
                ),
                user_turn=UserTurn(
                    msg=item["user_turn"]["user_message"],
                    choice=item["user_turn"].get("chosen_asset") or "",
                    choice_source="human_ground_truth",
                ),
            )
        )

    return Conversation(
        user_id=user_id,
        user_name=name or user_id,
        source=SourceInfo(kind="human", run_idx=0),
        generation=GenerationInfo(
            arch="multi_agent", mode="realization",
            config_fingerprint="legacy:multi_llm_finre",
        ),
        market=MarketInfo(tape_id="legacy", regime="base", candidates=candidates),
        onboarding=[
            {"role": str(t.get("role", "user")), "content": str(t.get("content", ""))}
            for t in raw.get("onboarding_history", [])
        ],
        steps=steps,
    )
```

- [ ] **Step 4: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_adapters.py -v
```

Expected: 7 passed（若 `../user_conversation` 不存在则整体 skip）

- [ ] **Step 5: 顺带验证 multi_llm_finre 产物也能转换**

```bash
$CFP_PY -c "
from conv_finre_plus.generation.adapters import from_multi_llm_finre_output
c = from_multi_llm_finre_output('outputs/uploaded_data_real_run/user_00/full_conversation.json')
print(c.user_id, c.user_name, 'steps =', len(c.steps), 'candidates =', len(c.market.candidates))
"
```

Expected: 打印出用户与步数，无异常。

- [ ] **Step 6: 提交**

```bash
git add src/conv_finre_plus/generation/adapters.py tests/test_adapters.py
git commit -m "feat(cfp): adapters from legacy notebook and multi_llm_finre outputs"
```

---

### Task 15: 生成层 runner、配置与端到端验证

**Files:**
- Create: `src/conv_finre_plus/generation/runner.py`
- Create: `src/conv_finre_plus/generation/cli.py`
- Create: `src/conv_finre_plus/common/config.py`
- Create: `configs/generation/mock_multi_agent.yaml`
- Create: `configs/generation/mock_single_agent.yaml`
- Create: `tests/test_runner_e2e.py`

**Interfaces:**
- Consumes: Task 1–14
- Produces:
  - `common.config.GenerationRunConfig`（pydantic：`run_name`、`questionnaire_path`、`trajectories_dir`、`market_json_path`、`output_dir`、`arch`、`mode`、`pref_protocol`、`pref_sign`、`utility_model`、`max_steps`、`cache_dir`、`backends: dict[str, dict]`）
  - `common.config.load_generation_config(path) -> GenerationRunConfig`
  - `runner.build_contexts(cfg) -> list[tuple[UserCase, GenerationContext]]`（`UserCase` 为 `dataclass`：`user_id`、`name`、`profile`、`selections`）
  - `runner.GenerationRunner`（构造 `GenerationRunner(cfg, backend_factory)`；方法 `run(limit: int | None = None, user_name: str | None = None) -> list[Conversation]`）
  - `runner.MockBackend`（`name="mock"`、`model="mock"`，按角色返回确定性合法输出）

- [ ] **Step 1: 写失败测试**

`tests/test_runner_e2e.py`:

```python
import json

import pytest

from conv_finre_plus.common.config import load_generation_config
from conv_finre_plus.common.schemas import Conversation
from conv_finre_plus.generation.runner import GenerationRunner, build_contexts


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    cfg = load_generation_config("configs/generation/mock_multi_agent.yaml")
    cfg.output_dir = str(tmp_path_factory.mktemp("out"))
    cfg.cache_dir = str(tmp_path_factory.mktemp("cache"))
    return cfg


def test_contexts_are_built_for_matched_users(cfg):
    pairs = build_contexts(cfg)
    assert len(pairs) >= 10
    case, ctx = pairs[0]
    assert ctx.user_id == case.user_id
    assert len(ctx.tape_tickers) == 10
    assert len(ctx.observed_choices) == 23


def test_end_to_end_mock_run_writes_valid_conversations(cfg):
    runner = GenerationRunner(cfg)
    convs = runner.run(limit=2)

    assert len(convs) == 2
    for conv in convs:
        assert isinstance(conv, Conversation)
        assert len(conv.steps) == cfg.max_steps
        assert conv.generation.arch == "multi_agent"
        assert conv.generation.mode == "realization"
        for step in conv.steps:
            assert step.user_turn.choice_source == "human_ground_truth"
            assert step.user_turn.choice in conv.market.candidates
            assert sorted(step.advisor_panel.utility_advisor.rank) == sorted(
                conv.market.candidates)


def test_realization_choices_equal_the_human_trajectory(cfg):
    pairs = build_contexts(cfg)
    case, _ = pairs[0]
    conv = GenerationRunner(cfg).run(limit=1)[0]
    human = {int(s["step"]): s["asset"] for s in case.selections}
    for step in conv.steps:
        assert step.user_turn.choice == human[step.step]


def test_output_files_are_written_and_reloadable(cfg):
    from pathlib import Path

    GenerationRunner(cfg).run(limit=1)
    root = Path(cfg.output_dir) / cfg.run_name
    manifest = json.loads((root / "run_manifest.json").read_text())
    assert manifest["run_name"] == cfg.run_name
    assert manifest["records"]

    path = root / manifest["records"][0]["file"]
    Conversation.model_validate_json(path.read_text(encoding="utf-8"))


def test_cache_makes_a_second_run_cheaper(cfg):
    runner = GenerationRunner(cfg)
    runner.run(limit=1)
    first = runner.cache.stats()["misses"]
    again = GenerationRunner(cfg)
    again.run(limit=1)
    assert again.cache.stats()["hits"] > 0
    assert again.cache.stats()["misses"] < first


def test_single_agent_config_runs_and_uses_one_call_per_step(tmp_path):
    cfg = load_generation_config("configs/generation/mock_single_agent.yaml")
    cfg.output_dir = str(tmp_path / "out")
    cfg.cache_dir = str(tmp_path / "cache")
    conv = GenerationRunner(cfg).run(limit=1)[0]
    assert conv.generation.arch == "single_agent"
    assert all(s.critic.n_regenerations == 0 for s in conv.steps)
```

- [ ] **Step 2: 运行测试确认失败**

```bash
$CFP_PY -m pytest tests/test_runner_e2e.py -v
```

Expected: FAIL，`ModuleNotFoundError: No module named 'conv_finre_plus.common.config'`

- [ ] **Step 3: 写配置文件**

`configs/generation/mock_multi_agent.yaml`:

```yaml
run_name: mock_multi_agent
questionnaire_path: data/questionnaires/IR Stock Questionaires (Responses).xlsx
trajectories_dir: data/trajectories
market_json_path: data/market/multi_assets_20251017.json
output_dir: outputs/cfp
cache_dir: .cache/cfp/mock_multi_agent

arch: multi_agent
mode: realization
pref_protocol: oracle
pref_sign: constrained
utility_model: primary
max_steps: 23

backends:
  profile_interpreter: {provider: mock}
  market_narrator:     {provider: mock}
  advisors:            {provider: mock}
  user_realizer:       {provider: mock}
  consistency_critic:  {provider: mock}
  coordinator:         {provider: mock}
```

`configs/generation/mock_single_agent.yaml`:

```yaml
run_name: mock_single_agent
questionnaire_path: data/questionnaires/IR Stock Questionaires (Responses).xlsx
trajectories_dir: data/trajectories
market_json_path: data/market/multi_assets_20251017.json
output_dir: outputs/cfp
cache_dir: .cache/cfp/mock_single_agent

arch: single_agent
mode: realization
pref_protocol: oracle
pref_sign: constrained
utility_model: primary
max_steps: 23

backends:
  single_agent: {provider: mock}
```

- [ ] **Step 4: 实现 config.py**

`src/conv_finre_plus/common/config.py`:

```python
"""YAML configuration for Conv-FinRe+ runs."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import BaseModel, Field


class GenerationRunConfig(BaseModel):
    run_name: str
    questionnaire_path: str
    trajectories_dir: str
    market_json_path: str
    output_dir: str = "outputs/cfp"
    cache_dir: str = ".cache/cfp"

    arch: str = "multi_agent"
    mode: str = "realization"
    pref_protocol: str = "oracle"
    pref_sign: str = "constrained"
    utility_model: str = "primary"
    max_steps: int = 23
    max_regenerations: int = 2

    backends: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


def load_generation_config(path: str | Path) -> GenerationRunConfig:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return GenerationRunConfig.model_validate(data)
```

- [ ] **Step 5: 实现 runner.py**

`src/conv_finre_plus/generation/runner.py`:

```python
"""Wires config -> contexts -> pipeline -> canonical conversations."""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..common.cache import ContentCache, content_hash
from ..common.config import GenerationRunConfig
from ..common.market import build_tape_from_raw_json
from ..common.preference import build_trajectory, estimate_preference, fit_map
from ..common.questionnaire import (
    load_questionnaire,
    normalize_name,
    profile_dict,
)
from ..common.references import build_reference_views
from ..common.schemas import (
    Conversation,
    GenerationInfo,
    MarketInfo,
    SourceInfo,
)
from .evidence import GenerationContext
from .pipeline_multi import MultiAgentPipeline
from .pipeline_single import SingleAgentPipeline
from .roles import ROLE_NAMES

_MOCK_ADVISORS = (
    "utility: This looks like the most balanced option for you ({u}).\n"
    "momentum: This name has the strongest recent run ({m}).\n"
    "risk: This is the steadiest choice available ({s}).\n"
)
_MOCK_ONBOARDING = (
    "advisor: Tell me about your work and your situation.\n"
    "user: I have a steady job and I am cautious with money.\n"
    "advisor: How would you react to a sharp drop?\n"
    "user: I would hold, but I would be anxious about it.\n"
)


class MockBackend:
    """Deterministic offline backend so the whole pipeline is testable."""

    name = "mock"
    model = "mock"

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload = json.loads(user_prompt) if user_prompt.startswith("{") else {}
        view = payload.get("advisor_view", payload)
        candidates = view.get("candidates") or payload.get("candidates") or ["AMZN"]

        if "onboarding interview" in system_prompt or "profile_interpreter" in system_prompt:
            return _MOCK_ONBOARDING
        if '"ok": true' in system_prompt or "You audit a draft" in system_prompt:
            return '{"ok": true, "violations": []}'
        if "whether a drafted advisory turn is acceptable" in system_prompt:
            return '{"accept": true, "reason": "ok"}'
        if "panel of three financial advisors" in system_prompt:
            return _MOCK_ADVISORS.format(
                u=candidates[0], m=candidates[-1], s=candidates[0])
        if "single answer" in system_prompt:
            return _MOCK_ADVISORS.format(
                u=candidates[0], m=candidates[-1], s=candidates[0]
            ) + f"user: I will go with {candidates[0]} this week.\n"
        if "bounded persona cues" in system_prompt:
            return "A cautious investor with steady income and limited experience."
        if "faithful natural language" in system_prompt:
            return "Prices drifted modestly higher across the week."
        # user_realizer
        user_view = payload.get("user_view", payload)
        choice = user_view.get("recorded_choice") or candidates[0]
        return f"I will go with {choice} this week."


def _default_backend_factory(spec: Dict[str, Any]) -> Any:
    provider = (spec or {}).get("provider", "mock")
    if provider == "mock":
        return MockBackend()
    raise ValueError(
        f"provider {provider!r} is not wired yet; only 'mock' is available in phase 1"
    )


@dataclass
class UserCase:
    user_id: str
    name: str
    profile: Dict[str, Any]
    selections: List[Dict[str, Any]]


def _discover_trajectories(directory: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(directory, "run_summary_*.json"))):
        base = os.path.basename(path)
        if " - " in base:
            person = base.rsplit(" - ", 1)[-1].removesuffix(".json")
            mapping[normalize_name(person)] = path
    return mapping


def build_contexts(
    cfg: GenerationRunConfig,
) -> List[Tuple[UserCase, GenerationContext]]:
    tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
    df = load_questionnaire(cfg.questionnaire_path)
    traj_map = _discover_trajectories(cfg.trajectories_dir)

    pairs: List[Tuple[UserCase, GenerationContext]] = []
    for idx, row in df.iterrows():
        name = str(row.get("Name", "")).strip()
        key = normalize_name(name)
        if key not in traj_map:
            continue
        summary = json.loads(Path(traj_map[key]).read_text(encoding="utf-8"))
        selections = [s for s in summary["selections"] if int(s["step"]) <= cfg.max_steps]

        case = UserCase(
            user_id=f"User_{idx}",
            name=name,
            profile=profile_dict(row),
            selections=selections,
        )
        traj = build_trajectory(tape, selections, tape.tickers, cfg.utility_model)
        preference = estimate_preference(
            cfg.pref_protocol, cfg.pref_sign, traj, step_t=cfg.max_steps + 1
        )
        pairs.append(
            (
                case,
                GenerationContext(
                    user_id=case.user_id,
                    user_name=case.name,
                    profile=case.profile,
                    tape_tickers=tape.tickers,
                    snapshots_by_step={
                        s: tape.snapshot(s) for s in range(1, cfg.max_steps + 1)
                    },
                    observed_choices={
                        int(s["step"]): s["asset"] for s in selections
                    },
                    preference=preference,
                    onboarding=[],
                    step_history=[],
                ),
            )
        )
    return pairs


class GenerationRunner:
    def __init__(
        self,
        cfg: GenerationRunConfig,
        backend_factory: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> None:
        self.cfg = cfg
        self.cache = ContentCache(cfg.cache_dir)
        factory = backend_factory or _default_backend_factory
        if cfg.arch == "multi_agent":
            backends = {
                role: factory(cfg.backends.get(role, {"provider": "mock"}))
                for role in ROLE_NAMES
            }
            self.pipeline: Any = MultiAgentPipeline(
                backends, max_regenerations=cfg.max_regenerations, cache=self.cache
            )
        elif cfg.arch == "single_agent":
            backend = factory(cfg.backends.get("single_agent", {"provider": "mock"}))
            self.pipeline = SingleAgentPipeline(backend, cache=self.cache)
        else:
            raise ValueError(f"unknown arch {cfg.arch!r}")

    def run(
        self, limit: Optional[int] = None, user_name: Optional[str] = None
    ) -> List[Conversation]:
        cfg = self.cfg
        tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
        pairs = build_contexts(cfg)
        if user_name:
            pairs = [p for p in pairs if p[0].name == user_name]
        if limit is not None:
            pairs = pairs[:limit]

        root = Path(cfg.output_dir) / cfg.run_name
        root.mkdir(parents=True, exist_ok=True)
        fingerprint = content_hash(cfg.model_dump())

        conversations: List[Conversation] = []
        records: List[Dict[str, str]] = []

        for case, ctx in pairs:
            traj = build_trajectory(
                tape, case.selections, tape.tickers, cfg.utility_model
            )
            lam_c, gam_c = fit_map(traj, sign="constrained")
            lam_f, gam_f = fit_map(traj, sign="free")

            ctx.onboarding = self.pipeline.run_onboarding(ctx)
            steps = []
            for step in range(1, cfg.max_steps + 1):
                views = build_reference_views(
                    tape.snapshot(step), tape.tickers,
                    lam_c=lam_c, gam_c=gam_c, lam_f=lam_f, gam_f=gam_f,
                    utility_model=cfg.utility_model,
                )
                ctx.step_history.append({"step": step, "date": tape.date_of(step)})
                record = self.pipeline.run_step(ctx, step, cfg.mode, views)
                record.date = tape.date_of(step)
                steps.append(record)

            conv = Conversation(
                user_id=case.user_id,
                user_name=case.name,
                source=SourceInfo(kind="human", run_idx=0),
                generation=GenerationInfo(
                    arch=cfg.arch, mode=cfg.mode, config_fingerprint=fingerprint
                ),
                market=MarketInfo(
                    tape_id=tape.tape_id, regime="base", candidates=tape.tickers
                ),
                onboarding=ctx.onboarding,
                steps=steps,
            )
            path = root / f"{case.user_id}.json"
            path.write_text(conv.model_dump_json(indent=2), encoding="utf-8")
            conversations.append(conv)
            records.append({"user_id": case.user_id, "file": path.name})
            ctx.step_history.clear()

        (root / "run_manifest.json").write_text(
            json.dumps(
                {
                    "run_name": cfg.run_name,
                    "config_fingerprint": fingerprint,
                    "tape_id": tape.tape_id,
                    "arch": cfg.arch,
                    "mode": cfg.mode,
                    "records": records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return conversations
```

- [ ] **Step 6: 实现 cli.py**

`src/conv_finre_plus/generation/cli.py`:

```python
from __future__ import annotations

import argparse

from ..common.config import load_generation_config
from .runner import GenerationRunner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Conv-FinRe+ canonical conversations."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--user-name", default=None)
    args = parser.parse_args()

    cfg = load_generation_config(args.config)
    runner = GenerationRunner(cfg)
    convs = runner.run(limit=args.limit, user_name=args.user_name)
    print(f"generated {len(convs)} conversations -> {cfg.output_dir}/{cfg.run_name}")
    print(f"cache: {runner.cache.stats()}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 7: 运行测试确认通过**

```bash
$CFP_PY -m pytest tests/test_runner_e2e.py -v
```

Expected: 6 passed

- [ ] **Step 8: 跑完整 10 用户，确认端到端**

```bash
$CFP_PY -m conv_finre_plus.generation.cli --config configs/generation/mock_multi_agent.yaml
$CFP_PY -m conv_finre_plus.generation.cli --config configs/generation/mock_single_agent.yaml
$CFP_PY -c "
import json, pathlib
from conv_finre_plus.common.schemas import Conversation
for run in ('mock_multi_agent', 'mock_single_agent'):
    root = pathlib.Path('outputs/cfp')/run
    m = json.loads((root/'run_manifest.json').read_text())
    convs = [Conversation.model_validate_json((root/r['file']).read_text()) for r in m['records']]
    print(run, 'users =', len(convs), 'steps/user =', {len(c.steps) for c in convs})
    print('  choice_source:', {s.user_turn.choice_source for c in convs for s in c.steps})
"
```

Expected: 两个 run 各 10 个用户、每人 23 步、`choice_source` 只有 `human_ground_truth`。

- [ ] **Step 9: 全量测试与旧 CLI 回归**

```bash
$CFP_PY -m pytest tests/ -v
$CFP_PY -m multi_llm_finre.cli --config configs/uploaded_data_mock.yaml --limit 1 2>&1 | tail -3
```

Expected: 全部 pass；旧 CLI 仍打印 `Generated conversations for 1 users.`

- [ ] **Step 10: 提交**

```bash
git add src/conv_finre_plus tests configs/generation
git commit -m "feat(cfp): generation runner, config and CLI with mock end-to-end run"
```

---

## 阶段一完成标准

- [ ] `$CFP_PY -m pytest tests/ -v` 全绿
- [ ] `outputs/cfp/mock_multi_agent/` 与 `outputs/cfp/mock_single_agent/` 各含 10 个 canonical conversation + manifest
- [ ] Task 2 / 5 / 6 的三组「与既有发布数据一致」门禁测试通过（market tape 数值、Yan Wang 的 λ/γ、三个参考排序）
- [ ] `AgenticCLIProvider` 对本机 harness 的探测结果已记录
- [ ] 旧 `multi_llm_finre` CLI 未被破坏

## 阶段二、三的边界

`common/regimes.py`（spec §3 包结构中列出的自动切窗模块）**推迟到阶段二**：它只在 `regime` 维度取 `base` 以外的值时才被消费，而这需要用户提供的长历史行情数据。阶段一的 market tape 固定为 `regime="base"`。

阶段二（数据集层）与阶段三（分析层）各自单独出计划文档。阶段二依赖本阶段产出的 canonical conversation 与 `common/` 的 `references`、`preference`、`utility`；阶段三依赖阶段二的 jsonl 与 harness 的推理输出。
