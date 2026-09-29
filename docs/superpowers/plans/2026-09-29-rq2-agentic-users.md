# RQ2 Agentic User 模拟与保真度分析：实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让 Claude Code、Codex、DeepSeek Harness、OpenClaw 四个 harness 以参与者身份，在复刻的真人选股平台上各自独立完成 23 次选择（每个 harness × 参与者 3 次），并按论文 RQ2 的六个维度与真人轨迹比较。

**Architecture:**

- 新增 `conv_finre_plus.simulation` 包：
  - 纯函数的平台状态机 `MarketEnv`；
  - 每个 episode 一个 Unix-socket 服务，加上 `cfp-market` 客户端；
  - `TASK.md` 渲染；
  - harness 适配器（由 YAML 驱动）；
  - episode 生命周期（首次调用、续跑、失败、限流）；
  - 审计、编排器和 HF 发布。
- 分析端新增 `analysis/rq2.py` 与 `analysis/rq2_language.py`，注册到现有分析 runner。

**Tech Stack:** Python 3（numpy、pandas、scipy、pydantic、huggingface_hub、openai SDK）、`socketserver` Unix socket、pytest，以及 harness 的命令行工具（`claude`、`codex`、`dsh`、`openclaw`）；SLURM。

**Spec:** `docs/superpowers/specs/2026-09-29-rq2-agentic-users-design.md`

**约定：** 下文命令都在项目根目录 `multi_llm_agent_finre_project/` 下运行，并设 `PY=/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python`。测试命令形如 `PYTHONPATH=src $PY -m pytest tests/<file> -v`。

## Global Constraints

- **不写入任何参与者真名**（源码、测试、文档、输出都不行）。参与者用 `User_<i>` 表示，其中 i 是问卷行号。测试里需要人名时用虚构的，如 "Ada Placeholder"。
- `data/`、`outputs/`、`results/` 都被 gitignore，永不提交。依赖真实数据的测试在数据缺失时 `skip`。
- API key 与 `HF_TOKEN` 只在 `.env` 里，不写进任何配置。
- **计费方式**：
  - Claude Code 与 Codex 用订阅账号：子进程环境中必须删除 `ANTHROPIC_API_KEY` 和 `OPENAI_API_KEY`。
  - DeepSeek Harness 用 `DEEPSEEK_API_KEY`，OpenClaw 用 `GEMINI_API_KEY`。
- **平台常量**：`START_DAY = 7`，`N_DAYS = 30`，`N_STEPS = 23`。第 n 步的收益为 close[t+1]/close[t] − 1，其中 t = 6 + n − 1（下标从 0 开始）；每日价格取当天最后一根 K 线。
- 行情文件：`data/market/multi_intradays_20251021.json`。股票顺序是 AMZN, JPM, LIN, MMM, MRK, PG, SPG, TSLA, VZ, XOM，对应 Ticker 1…10。
- agent 看到的任何输出里不得出现真实 ticker 或公司名。
- `TASK.md` 不得含有收益目标或激励，禁用词：maximize、profit、reward、optimal、earn、best return。
- **运行参数**：每个 harness × 参与者 3 次；每个 episode 最多续跑 3 次；单次调用超时 1800 秒。
- **统计**：聚类 bootstrap 2,000 次，符号翻转检验 10,000 次，BH 校正；3 次重复先在参与者内平均。
- **审计分级**：
  - 读取数据文件、访问项目数据目录，记为 `violations`，episode 状态为 `audit_flag`，不纳入分析；
  - 提到真实公司名或 ticker、出现网络请求，记为 `warnings`，只写进元数据，不自动剔除。

  这是对设计文档 §3.4 的细化：模型猜股票身份本身不算作弊。
- 提交信息以 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>` 结尾。

## Review Focus

1. **agent 用各种写法选股**："ticker 3"、"3"、"Ticker 3" 都应被接受；"Tesla"、"Ticker 11"、"" 都应给出明确错误且不推进。→ Task 2 测试。
2. **agent 中途 reset 后退出**：续跑时状态从 0 步开始，`resets` 计数正确，`trajectory.json` 只含最后一遍。→ Task 2、Task 6 测试。
3. **harness 每次正常退出（exit 0）却不做完 23 步**：必须在 1 + 3 次调用后标记 `failed`，不能死循环；被限流的调用不计入续跑次数。→ Task 6 测试。
4. **编排器在 episode 中途被杀后重启**：从 `state.json` 恢复，已有的选择不重复，之前的调用记录保留。→ Task 6 测试。
5. **同时运行的两个 episode**：socket 和状态互不串扰；socket 路径不超过 Unix socket 长度上限（放在 `/tmp` 的短目录里）。→ Task 3 测试。

---

### Task 1: 平台行情数据与参与者加载

**Files:**
- Create: `src/conv_finre_plus/simulation/__init__.py`
- Create: `src/conv_finre_plus/simulation/platform_data.py`
- Create: `src/conv_finre_plus/simulation/participants.py`
- Create: `tests/sim_fixtures.py`
- Test: `tests/test_sim_platform_data.py`
- Data（不提交）：`data/market/multi_intradays_20251021.json`

**Interfaces:**
- Produces:
  - `START_DAY: int = 7`、`N_DAYS: int = 30`、`N_STEPS: int = 23`
  - `PlatformMarket(assets: List[str], dates: List[str], bars: Dict[str, List[List[float]]])`，带方法 `.close(asset: str, day_index: int) -> float`
  - `load_platform_market(path) -> PlatformMarket`
  - `Participant(user_id: str, persona: List[Tuple[str, str]], selections: List[Dict])`
  - `persona_from_row(row: Dict[str, Any]) -> List[Tuple[str, str]]`
  - `load_participants(questionnaire_path, trajectories_dir) -> List[Participant]`
  - 测试辅助 `tests/sim_fixtures.make_market(n_assets=3) -> PlatformMarket`

- [ ] **Step 1: 放置行情文件并核对**

```bash
cp ../multi_intradays_20251021.json data/market/multi_intradays_20251021.json
sha256sum ../multi_intradays_20251021.json data/market/multi_intradays_20251021.json
```
Expected：两个哈希相同。

- [ ] **Step 2: 写失败测试**

`tests/sim_fixtures.py`：
```python
"""Small synthetic inputs for the simulation tests."""
from conv_finre_plus.simulation.platform_data import N_DAYS, PlatformMarket


def make_market(n_assets: int = 3) -> PlatformMarket:
    """30 days, 4 intraday bars a day; last bar of day d for asset i is
    100 + 10*i + d + 0.3, so every return is known in closed form."""
    assets = [f"A{i}" for i in range(n_assets)]
    dates = [f"2025-08-{d + 1:02d}" for d in range(N_DAYS)]
    bars = {a: [[100 + 10 * i + d + 0.1 * b for b in range(4)] for d in range(N_DAYS)]
            for i, a in enumerate(assets)}
    return PlatformMarket(assets=assets, dates=dates, bars=bars)
```

`tests/test_sim_platform_data.py`：
```python
import json
from pathlib import Path

import pytest

from conv_finre_plus.simulation.participants import load_participants, persona_from_row
from conv_finre_plus.simulation.platform_data import (
    N_DAYS, N_STEPS, START_DAY, load_platform_market)

MARKET = Path("data/market/multi_intradays_20251021.json")
QUESTIONNAIRE = Path("data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx")
TRAJECTORIES = Path("data/trajectories")
needs_data = pytest.mark.skipif(
    not (MARKET.exists() and QUESTIONNAIRE.exists() and TRAJECTORIES.exists()),
    reason="participant data is not on this machine")


def test_constants():
    assert (START_DAY, N_DAYS, N_STEPS) == (7, 30, 23)


def test_load_rejects_misaligned_dates(tmp_path):
    raw = {"A": [{"date": f"d{i}", "close": [1.0]} for i in range(N_DAYS)],
           "B": [{"date": f"x{i}", "close": [1.0]} for i in range(N_DAYS)]}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="dates"):
        load_platform_market(path)


def test_load_rejects_wrong_length(tmp_path):
    raw = {"A": [{"date": f"d{i}", "close": [1.0]} for i in range(5)]}
    path = tmp_path / "m.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="30"):
        load_platform_market(path)


@needs_data
def test_real_market_order_and_close():
    market = load_platform_market(MARKET)
    assert market.assets == ["AMZN", "JPM", "LIN", "MMM", "MRK",
                             "PG", "SPG", "TSLA", "VZ", "XOM"]
    assert len(market.dates) == N_DAYS
    assert market.close("AMZN", 0) == market.bars["AMZN"][0][-1]


def test_persona_drops_identifying_and_empty_fields():
    row = {"Timestamp": "2026-01-01", "Name": "Ada Placeholder",
           "Which age group?": "25-34", "Column 8": float("nan"),
           "After completing the stock selection exercise, a summary file will "
           "be downloaded automatically. Please upload that file here to proceed.":
               "https://drive.example/file",
           "Consent question:\nI have read the information above": "Yes",
           "Risk   attitude?": "  fairly cautious  "}
    persona = persona_from_row(row)
    assert persona == [("Which age group?", "25-34"),
                       ("Risk attitude?", "fairly cautious")]


@needs_data
def test_real_participants():
    from conv_finre_plus.common.pseudonyms import read_map_names

    people = load_participants(QUESTIONNAIRE, TRAJECTORIES)
    assert len(people) == 42
    assert all(p.user_id.startswith("User_") for p in people)
    assert all(len(p.selections) == N_STEPS for p in people)
    names = read_map_names("data/questionnaires/pseudonym_map.json")
    for p in people:
        text = " ".join(f"{q} {a}" for q, a in p.persona)
        assert not any(n and n in text for n in names)
```

- [ ] **Step 3: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_platform_data.py -v`
Expected: FAIL，报 `ModuleNotFoundError: conv_finre_plus.simulation`。

- [ ] **Step 4: 实现**

`src/conv_finre_plus/simulation/__init__.py`：
```python
"""Agentic users on a reproduction of the human stock-selection platform (RQ2)."""
```

`src/conv_finre_plus/simulation/platform_data.py`：
```python
"""The market the participants actually saw (spec §2.1).

The platform loaded an intraday dataset and took each day's last bar as that
day's price; every recorded human return reproduces from it, which the daily
file used elsewhere in the benchmark does not.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

START_DAY = 7
N_DAYS = 30
N_STEPS = N_DAYS - START_DAY


@dataclass(frozen=True)
class PlatformMarket:
    assets: List[str]
    dates: List[str]
    bars: Dict[str, List[List[float]]]

    def close(self, asset: str, day_index: int) -> float:
        return float(self.bars[asset][day_index][-1])


def load_platform_market(path: str | Path) -> PlatformMarket:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    assets = list(raw)
    dates = [row["date"] for row in raw[assets[0]]]
    if len(dates) != N_DAYS:
        raise ValueError(f"expected {N_DAYS} days, found {len(dates)}")
    bars: Dict[str, List[List[float]]] = {}
    for asset in assets:
        rows = raw[asset]
        if [row["date"] for row in rows] != dates:
            raise ValueError(f"{asset}: dates differ from {assets[0]}")
        bars[asset] = [[float(x) for x in row["close"]] for row in rows]
    return PlatformMarket(assets=assets, dates=dates, bars=bars)
```

`src/conv_finre_plus/simulation/participants.py`：
```python
"""Who each simulated investor is: questionnaire answers plus the human anchor."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ..common.pseudonyms import scrub_profile
from ..common.questionnaire import load_questionnaire, normalize_name, profile_dict
from ..common.trajectory_files import discover_trajectories
from .platform_data import N_STEPS

# Survey plumbing, not a description of the investor.
_SKIP_SUBSTRINGS = ("summary file", "upload")
_EMPTY_COLUMN = re.compile(r"column \d+")


@dataclass(frozen=True)
class Participant:
    user_id: str
    persona: List[Tuple[str, str]]
    selections: List[Dict[str, Any]]


def _blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""


def persona_from_row(row: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The answered questions, in survey order, without anything identifying."""
    out: List[Tuple[str, str]] = []
    for question, answer in scrub_profile(row, pseudonym="").items():
        label = " ".join(str(question).split())
        lowered = label.lower()
        if label == "Name" or _EMPTY_COLUMN.fullmatch(lowered):
            continue
        if any(marker in lowered for marker in _SKIP_SUBSTRINGS):
            continue
        if _blank(answer):
            continue
        out.append((label, " ".join(str(answer).split())))
    return out


def load_participants(questionnaire_path: str | Path,
                      trajectories_dir: str | Path) -> List[Participant]:
    """User_i is questionnaire row i, as everywhere else in the project."""
    frame = load_questionnaire(questionnaire_path)
    paths = discover_trajectories(str(trajectories_dir))
    people: List[Participant] = []
    for index, row in frame.iterrows():
        key = normalize_name(str(row.get("Name", "")))
        if key not in paths:
            continue
        summary = json.loads(Path(paths[key]).read_text(encoding="utf-8"))
        selections = sorted(
            (s for s in summary["selections"] if int(s["step"]) <= N_STEPS),
            key=lambda s: int(s["step"]))
        people.append(Participant(
            user_id=f"User_{index}",
            persona=persona_from_row(profile_dict(row)),
            selections=selections))
    return people
```

- [ ] **Step 5: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_platform_data.py -v`
Expected: 全部 PASS。有数据的机器上不应出现 skip。

- [ ] **Step 6: 提交**

```bash
git add src/conv_finre_plus/simulation/__init__.py src/conv_finre_plus/simulation/platform_data.py \
        src/conv_finre_plus/simulation/participants.py tests/sim_fixtures.py tests/test_sim_platform_data.py
git commit -m "feat(sim): load the platform's intraday market and participant personas

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: 平台状态机 `MarketEnv`

**Files:**
- Create: `src/conv_finre_plus/simulation/env.py`
- Test: `tests/test_sim_env.py`

**Interfaces:**
- Consumes: `PlatformMarket`、`START_DAY`、`N_DAYS`、`N_STEPS`（Task 1）
- Produces:
  - `class EnvError(Exception)`
  - `ticker_label(index: int) -> str`，返回 `"Ticker {index+1}"`
  - `MarketEnv(market: PlatformMarket, state: Optional[Dict] = None)`，属性与方法：
    - 属性：`.picks: List[Dict]`、`.resets: int`、`.window_len`、`.finished`
    - 查询：`.label(asset) -> str`、`.asset_for(text) -> str`
    - 平台操作：`.status() -> str`、`.chart(ticker=None) -> str`、`.intraday(day=None, ticker=None) -> str`、`.portfolio() -> str`、`.pick(ticker, reason) -> str`、`.reset() -> str`
    - 序列化：`.to_state() -> Dict`、`.trajectory() -> Dict`
  - 约定：`status()` 只有在实验完成时才包含单词 "complete"。

- [ ] **Step 1: 写失败测试**

`tests/test_sim_env.py`：
```python
from pathlib import Path

import pytest

from conv_finre_plus.simulation.env import EnvError, MarketEnv, ticker_label
from conv_finre_plus.simulation.platform_data import N_STEPS, load_platform_market
from sim_fixtures import make_market


def test_labels():
    env = MarketEnv(make_market())
    assert ticker_label(0) == "Ticker 1"
    assert env.label("A2") == "Ticker 3"
    for text in ("Ticker 3", "ticker 3", "3", " Ticker3 "):
        assert env.asset_for(text) == "A2"


@pytest.mark.parametrize("bad", ["Tesla", "Ticker 11", "Ticker 0", ""])
def test_bad_ticker_rejected_without_advancing(bad):
    env = MarketEnv(make_market())
    with pytest.raises(EnvError):
        env.pick(bad, "reason")
    assert env.picks == [] and env.window_len == 7


def test_reason_required():
    env = MarketEnv(make_market())
    with pytest.raises(EnvError, match="reason"):
        env.pick("Ticker 1", "  ")


def test_pick_return_and_date():
    market = make_market()
    env = MarketEnv(market)
    message = env.pick("Ticker 2", "rising")
    t = 6
    expected = market.close("A1", t + 1) / market.close("A1", t) - 1
    assert env.picks[0]["ret"] == pytest.approx(expected)
    assert env.picks[0]["date"] == market.dates[t + 1]
    assert message.startswith("Pick 1: Ticker 2 → next-day return ")
    assert env.window_len == 8


def test_status_and_finish():
    env = MarketEnv(make_market())
    assert "complete" not in env.status()
    for _ in range(N_STEPS):
        env.pick("Ticker 1", "same")
    assert env.finished and "complete" in env.status()
    with pytest.raises(EnvError):
        env.pick("Ticker 1", "one more")


def test_chart_shows_only_visible_days_and_no_real_names():
    env = MarketEnv(make_market())
    text = env.chart()
    assert "Day 7" in text and "Day 8" not in text
    assert "A0" not in text and "Ticker 1" in text
    single = env.chart(ticker="2")
    assert "Ticker 2" in single and "Ticker 1 " not in single


def test_intraday_limits():
    env = MarketEnv(make_market())
    assert "Day 7" in env.intraday()
    assert "Day 3" in env.intraday(day=3)
    with pytest.raises(EnvError):
        env.intraday(day=8)
    with pytest.raises(EnvError):
        env.intraday(day=0)


def test_portfolio():
    env = MarketEnv(make_market())
    assert "No selections yet" in env.portfolio()
    env.pick("Ticker 1", "x")
    text = env.portfolio()
    assert "Ticker 1" in text and "Cumulative return" in text


def test_reset_then_resume_from_state():
    env = MarketEnv(make_market())
    env.pick("Ticker 1", "x")
    env.pick("Ticker 2", "y")
    env.reset()
    assert env.picks == [] and env.resets == 1 and env.window_len == 7
    env.pick("Ticker 3", "z")
    again = MarketEnv(make_market(), env.to_state())
    assert again.resets == 1 and len(again.picks) == 1
    traj = again.trajectory()
    assert [s["asset"] for s in traj["selections"]] == ["A2"]
    assert traj["selections"][0]["reason"] == "z"
    assert traj["resets"] == 1


MARKET = Path("data/market/multi_intradays_20251021.json")


@pytest.mark.skipif(not Path("data/trajectories").exists() or not MARKET.exists(),
                    reason="participant data is not on this machine")
def test_replaying_every_human_reproduces_their_returns():
    from conv_finre_plus.simulation.participants import load_participants

    market = load_platform_market(MARKET)
    people = load_participants(
        "data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx",
        "data/trajectories")
    checked = 0
    for person in people:
        env = MarketEnv(market)
        for sel in person.selections:
            env.pick(env.label(sel["asset"]), "replay")
            got = env.picks[-1]
            assert got["ret"] == pytest.approx(float(sel["ret"]), abs=1e-12)
            assert got["date"] == sel["date"]
            checked += 1
    assert checked == 966
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_env.py -v`
Expected: FAIL，报 `ModuleNotFoundError: conv_finre_plus.simulation.env`。

- [ ] **Step 3: 实现** `src/conv_finre_plus/simulation/env.py`

```python
"""The stock-selection platform as a state machine (spec §2).

Mirrors App_Old.tsx of the AssetChoice Space: tickers are shown as
"Ticker k", the daily chart is normalised to the first day, the intraday view
covers one visible day, a confirmed pick reveals its next-day return, and
"Reset (keep data)" clears the picks. Nothing here does I/O.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from .platform_data import N_DAYS, N_STEPS, START_DAY, PlatformMarket

_LABEL = re.compile(r"\s*(?:ticker\s*)?(\d+)\s*", re.IGNORECASE)


class EnvError(Exception):
    """A request the platform would not accept; the state is unchanged."""


def ticker_label(index: int) -> str:
    return f"Ticker {index + 1}"


class MarketEnv:
    def __init__(self, market: PlatformMarket,
                 state: Optional[Dict[str, Any]] = None) -> None:
        self.market = market
        state = state or {}
        self.picks: List[Dict[str, Any]] = [dict(p) for p in state.get("picks", [])]
        self.resets: int = int(state.get("resets", 0))

    # -- identity ----------------------------------------------------------
    def label(self, asset: str) -> str:
        return ticker_label(self.market.assets.index(asset))

    def asset_for(self, text: str) -> str:
        match = _LABEL.fullmatch(text or "")
        if not match:
            raise EnvError(
                f"unknown ticker {text!r}; use a label such as 'Ticker 3'")
        k = int(match.group(1))
        n = len(self.market.assets)
        if not 1 <= k <= n:
            raise EnvError(f"there is no Ticker {k}; choose Ticker 1 to Ticker {n}")
        return self.market.assets[k - 1]

    # -- progress ----------------------------------------------------------
    @property
    def window_len(self) -> int:
        return START_DAY + len(self.picks)

    @property
    def finished(self) -> bool:
        return len(self.picks) >= N_STEPS

    def status(self) -> str:
        if self.finished:
            return (f"The exercise is complete: Day {N_DAYS}/{N_DAYS}, "
                    f"{N_STEPS} of {N_STEPS} selections made.")
        made = len(self.picks)
        return (f"Day {self.window_len}/{N_DAYS}. Selections made: {made} of "
                f"{N_STEPS}. Remaining: {N_STEPS - made}.")

    # -- views -------------------------------------------------------------
    def _columns(self, ticker: Optional[str]) -> List[str]:
        return [self.asset_for(ticker)] if ticker else list(self.market.assets)

    def chart(self, ticker: Optional[str] = None) -> str:
        assets = self._columns(ticker)
        w = self.window_len
        head = ["Day", "Date      "] + [self.label(a) for a in assets]
        lines = [f"Daily view: closing values normalized to Day 1 = 1.0000. "
                 f"Showing Day 1 to Day {w} of {N_DAYS}.",
                 "  ".join(head)]
        for d in range(w):
            values = [self.market.close(a, d) / self.market.close(a, 0) for a in assets]
            lines.append("  ".join(
                [f"{d + 1:<3}", self.market.dates[d]] + [f"{v:8.4f}" for v in values]))
        return "\n".join(lines)

    def intraday(self, day: Optional[int] = None, ticker: Optional[str] = None) -> str:
        w = self.window_len
        day = w if day is None else int(day)
        if not 1 <= day <= w:
            raise EnvError(f"Day {day} is not visible yet; choose a day from 1 to {w}")
        assets = self._columns(ticker)
        series = {a: self.market.bars[a][day - 1] for a in assets}
        n_bars = max(len(s) for s in series.values())
        lines = [f"Intraday view for Day {day} ({self.market.dates[day - 1]}): "
                 f"5-minute bars normalized to the first bar of the day = 1.0000.",
                 "  ".join(["Bar"] + [self.label(a) for a in assets])]
        for i in range(n_bars):
            cells = []
            for a in assets:
                s = series[a]
                cells.append(f"{s[i] / s[0]:8.4f}" if i < len(s) else "       -")
            lines.append("  ".join([f"{i + 1:<3}"] + cells))
        return "\n".join(lines)

    def portfolio(self) -> str:
        if not self.picks:
            return "Portfolio value starts at 1.0000. No selections yet."
        value = 1.0
        lines = ["Portfolio value starts at 1.0000.",
                 "Step  Date        Ticker     Next-day return  Portfolio value"]
        for p in self.picks:
            value *= 1.0 + p["ret"]
            lines.append(f"{p['step']:<5} {p['date']}  {self.label(p['asset']):<9}  "
                         f"{p['ret'] * 100:>8.2f}%        {value:.4f}")
        lines.append(f"Cumulative return: {(value - 1) * 100:.2f}% over "
                     f"{len(self.picks)} selections.")
        return "\n".join(lines)

    # -- actions -----------------------------------------------------------
    def pick(self, ticker: str, reason: str) -> str:
        if self.finished:
            raise EnvError("the exercise is already complete")
        asset = self.asset_for(ticker)
        if not reason or not reason.strip():
            raise EnvError("give a one-sentence reason with --reason")
        t = self.window_len - 1
        ret = self.market.close(asset, t + 1) / self.market.close(asset, t) - 1.0
        step = len(self.picks) + 1
        self.picks.append({"step": step, "date": self.market.dates[t + 1],
                           "asset": asset, "ret": ret, "reason": reason.strip()})
        message = (f"Pick {step}: {self.label(asset)} → next-day return "
                   f"{ret * 100:.2f}%. Now showing Day {self.window_len}/{N_DAYS}.")
        if self.finished:
            message += " The exercise is complete."
        return message

    def reset(self) -> str:
        self.picks = []
        self.resets += 1
        return f"Selections cleared. Back to Day {START_DAY}/{N_DAYS}."

    # -- persistence -------------------------------------------------------
    def to_state(self) -> Dict[str, Any]:
        return {"picks": [dict(p) for p in self.picks], "resets": self.resets}

    def trajectory(self) -> Dict[str, Any]:
        """Same shape as the platform's run_summary, plus reasons and resets."""
        value, portfolio = 1.0, []
        for p in self.picks:
            value *= 1.0 + p["ret"]
            portfolio.append({"step": p["step"], "date": p["date"], "value": value})
        return {
            "meta": {"start_day": START_DAY, "max_days": N_DAYS, "max_steps": N_STEPS,
                     "dataset_name": "multi_intradays_20251021"},
            "assets": list(self.market.assets),
            "dates": list(self.market.dates),
            "selections": [dict(p) for p in self.picks],
            "portfolio": portfolio,
            "resets": self.resets,
        }
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_env.py -v`
Expected: 全部 PASS，其中 replay 测试核对 966 条。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/simulation/env.py tests/test_sim_env.py
git commit -m "feat(sim): reproduce the stock-selection platform as a state machine

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: 平台服务与 `cfp-market` 客户端

**Files:**
- Create: `src/conv_finre_plus/simulation/server.py`
- Create: `src/conv_finre_plus/simulation/client.py`
- Test: `tests/test_sim_server.py`

**Interfaces:**
- Consumes: `MarketEnv`、`EnvError`（Task 2）
- Produces:
  - `EnvServer(market, state_path, log_path, socket_path)`：
    - `.env: MarketEnv`
    - `.handle(request: Dict) -> Dict`：请求 `{"cmd": str, "args": dict}`，返回 `{"ok": True, "output": str}` 或 `{"ok": False, "error": str}`
    - `.start()`、`.stop()`
    - 状态在 pick/reset 成功后原子写入 `state_path`；每个请求往 `log_path` 追加一行 JSON
  - `short_socket_dir() -> Path`：在 `/tmp` 下创建短目录
  - `client.request(socket_path, cmd, args) -> Dict`
  - `client.main(argv=None) -> int`：退出码 0 表示成功，1 表示平台拒绝了请求，2 表示平台没在运行
  - `write_wrapper(path: Path, python: str, src_dir: Path, socket_path: Path) -> None`：写出可执行的 `cfp-market` 包装脚本

- [ ] **Step 1: 写失败测试** `tests/test_sim_server.py`

```python
import json
import os
import subprocess
import sys
from pathlib import Path

from conv_finre_plus.simulation import client
from conv_finre_plus.simulation.server import EnvServer, short_socket_dir, write_wrapper
from sim_fixtures import make_market

SRC = Path(__file__).resolve().parents[1] / "src"


def _server(tmp_path, name="ep"):
    d = tmp_path / name
    d.mkdir()
    sock = short_socket_dir() / "env.sock"
    return EnvServer(make_market(), d / "state.json", d / "env_log.jsonl", sock), d, sock


def test_handle_dispatch_and_persistence(tmp_path):
    server, d, _ = _server(tmp_path)
    assert server.handle({"cmd": "status"})["ok"]
    bad = server.handle({"cmd": "pick", "args": {"ticker": "Tesla", "reason": "x"}})
    assert not bad["ok"] and "unknown ticker" in bad["error"]
    assert not (d / "state.json").exists()
    good = server.handle({"cmd": "pick", "args": {"ticker": "Ticker 1", "reason": "x"}})
    assert good["ok"]
    state = json.loads((d / "state.json").read_text())
    assert len(state["picks"]) == 1
    log = [json.loads(l) for l in (d / "env_log.jsonl").read_text().splitlines()]
    assert [e["cmd"] for e in log] == ["status", "pick", "pick"]
    assert server.handle({"cmd": "nope"})["ok"] is False


def test_restart_resumes_state(tmp_path):
    server, d, sock = _server(tmp_path)
    server.handle({"cmd": "pick", "args": {"ticker": "2", "reason": "x"}})
    again = EnvServer(make_market(), d / "state.json", d / "env_log.jsonl", sock)
    assert len(again.env.picks) == 1


def test_socket_round_trip_and_isolation(tmp_path):
    a, _, sock_a = _server(tmp_path, "a")
    b, _, sock_b = _server(tmp_path, "b")
    assert len(str(sock_a)) < 100
    a.start(); b.start()
    try:
        assert client.request(sock_a, "pick", {"ticker": "1", "reason": "x"})["ok"]
        assert len(a.env.picks) == 1 and len(b.env.picks) == 0
        assert "Day 7/30" in client.request(sock_b, "status", {})["output"]
    finally:
        a.stop(); b.stop()


def test_wrapper_cli(tmp_path):
    server, d, sock = _server(tmp_path)
    wrapper = d / "bin" / "cfp-market"
    write_wrapper(wrapper, sys.executable, SRC, sock)
    server.start()
    try:
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)}
        out = subprocess.run([str(wrapper), "pick", "Ticker", "3", "--reason", "up"],
                             capture_output=True, text=True, env=env)
        assert out.returncode == 0, out.stderr
        assert "Pick 1: Ticker 3" in out.stdout
        refused = subprocess.run([str(wrapper), "intraday", "--day", "9"],
                                 capture_output=True, text=True, env=env)
        assert refused.returncode == 1 and "not visible" in refused.stderr
    finally:
        server.stop()
    down = subprocess.run([str(wrapper), "status"], capture_output=True, text=True)
    assert down.returncode == 2 and "not running" in down.stderr
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_server.py -v`
Expected: FAIL，报 `ModuleNotFoundError`。

- [ ] **Step 3: 实现**

`src/conv_finre_plus/simulation/server.py`：
```python
"""One platform process per episode (spec §2.4).

The market data and the progress live here, outside the agent's workspace;
the agent only ever sees what `cfp-market` prints.
"""
from __future__ import annotations

import json
import os
import socketserver
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .env import EnvError, MarketEnv
from .platform_data import PlatformMarket

_MUTATING = ("pick", "reset")


def short_socket_dir() -> Path:
    """Unix socket paths are limited to ~107 bytes, so keep them short."""
    base = "/tmp" if os.path.isdir("/tmp") else None
    return Path(tempfile.mkdtemp(prefix="cfp-", dir=base))


class EnvServer:
    def __init__(self, market: PlatformMarket, state_path: Path, log_path: Path,
                 socket_path: Path) -> None:
        self.state_path = Path(state_path)
        self.log_path = Path(log_path)
        self.socket_path = Path(socket_path)
        state = (json.loads(self.state_path.read_text(encoding="utf-8"))
                 if self.state_path.exists() else None)
        self.env = MarketEnv(market, state)
        self._lock = threading.Lock()
        self._server: Optional[socketserver.ThreadingUnixStreamServer] = None
        self._thread: Optional[threading.Thread] = None

    def handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        cmd = request.get("cmd")
        args = request.get("args") or {}
        with self._lock:
            try:
                if cmd == "status":
                    out = self.env.status()
                elif cmd == "chart":
                    out = self.env.chart(ticker=args.get("ticker"))
                elif cmd == "intraday":
                    out = self.env.intraday(day=args.get("day"), ticker=args.get("ticker"))
                elif cmd == "portfolio":
                    out = self.env.portfolio()
                elif cmd == "pick":
                    out = self.env.pick(str(args.get("ticker", "")), str(args.get("reason", "")))
                elif cmd == "reset":
                    out = self.env.reset()
                else:
                    raise EnvError(f"unknown command {cmd!r}")
                response = {"ok": True, "output": out}
            except EnvError as error:
                response = {"ok": False, "error": str(error)}
            if response["ok"] and cmd in _MUTATING:
                self._save()
            self._log(cmd, args, response)
        return response

    def _save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.env.to_state()), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _log(self, cmd: Any, args: Dict[str, Any], response: Dict[str, Any]) -> None:
        summary = response.get("output") or response.get("error") or ""
        entry = {"t": time.time(), "cmd": cmd, "args": args, "ok": response["ok"],
                 "summary": summary[:200]}
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def start(self) -> None:
        if self.socket_path.exists():
            self.socket_path.unlink()
        outer = self

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                line = self.rfile.readline()
                try:
                    request = json.loads(line)
                except json.JSONDecodeError:
                    response = {"ok": False, "error": "malformed request"}
                else:
                    response = outer.handle(request)
                self.wfile.write((json.dumps(response) + "\n").encode("utf-8"))

        self._server = socketserver.ThreadingUnixStreamServer(str(self.socket_path), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if self.socket_path.exists():
            self.socket_path.unlink()


def write_wrapper(path: Path, python: str, src_dir: Path, socket_path: Path) -> None:
    """The `cfp-market` the agent finds on its PATH."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "#!/bin/sh\n"
        f"export PYTHONPATH='{src_dir}'\n"
        f"export CFP_MARKET_SOCKET='{socket_path}'\n"
        f"exec '{python}' -m conv_finre_plus.simulation.client \"$@\"\n",
        encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
```

`src/conv_finre_plus/simulation/client.py`：
```python
"""`cfp-market`: the agent's only window onto the platform."""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def request(socket_path: str | Path, cmd: str, args: Dict[str, Any]) -> Dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(str(socket_path))
        conn.sendall((json.dumps({"cmd": cmd, "args": args}) + "\n").encode("utf-8"))
        data = b""
        while not data.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
    return json.loads(data)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cfp-market",
                                     description="Operate the stock selection platform.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status", help="which day it is and how many selections remain")
    chart = sub.add_parser("chart", help="daily view of the days shown so far")
    chart.add_argument("--ticker", help="show one stock, e.g. --ticker 3")
    intraday = sub.add_parser("intraday", help="minute-level view of one day")
    intraday.add_argument("--day", type=int, help="a day already shown (default: the latest)")
    intraday.add_argument("--ticker", help="show one stock, e.g. --ticker 3")
    sub.add_parser("portfolio", help="your selections, their returns and your portfolio")
    pick = sub.add_parser("pick", help="confirm a stock and move to the next day")
    pick.add_argument("ticker", nargs="+", help='e.g. "Ticker 3"')
    pick.add_argument("--reason", required=True, help="one sentence on why")
    sub.add_parser("reset", help="clear your selections and start over from Day 7")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    ns = _parser().parse_args(argv)
    socket_path = os.environ.get("CFP_MARKET_SOCKET")
    args: Dict[str, Any] = {}
    if ns.cmd in ("chart", "intraday") and ns.ticker:
        args["ticker"] = ns.ticker
    if ns.cmd == "intraday" and ns.day is not None:
        args["day"] = ns.day
    if ns.cmd == "pick":
        args = {"ticker": " ".join(ns.ticker), "reason": ns.reason}
    if not socket_path:
        print("cfp-market: the platform is not running (no socket configured)", file=sys.stderr)
        return 2
    try:
        response = request(socket_path, ns.cmd, args)
    except (FileNotFoundError, ConnectionRefusedError):
        print("cfp-market: the platform is not running", file=sys.stderr)
        return 2
    if response.get("ok"):
        print(response["output"])
        return 0
    print(f"cfp-market: {response.get('error')}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_server.py -v`
Expected: 全部 PASS。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/simulation/server.py src/conv_finre_plus/simulation/client.py tests/test_sim_server.py
git commit -m "feat(sim): serve one platform per episode over a Unix socket; cfp-market client

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: `TASK.md` 渲染

**Files:**
- Create: `src/conv_finre_plus/simulation/task_prompt.py`
- Test: `tests/test_sim_task_prompt.py`

**Interfaces:**
- Produces: `render_task(persona: List[Tuple[str, str]]) -> str`；`FORBIDDEN_OBJECTIVE_WORDS: Tuple[str, ...]`

- [ ] **Step 1: 写失败测试** `tests/test_sim_task_prompt.py`

```python
from conv_finre_plus.simulation.task_prompt import FORBIDDEN_OBJECTIVE_WORDS, render_task

PERSONA = [("Which of the following age groups do you belong to?", "25-34"),
           ("Which of the following statements most closely fits your attitude towards risk?",
            "I am fairly cautious but willing to take some risk")]
# Short symbols (LIN, PG, VZ) are left out: they occur inside ordinary words.
REAL = ("AMZN", "JPM", "MMM", "MRK", "SPG", "TSLA", "XOM",
        "Amazon", "JPMorgan", "Linde", "Merck", "Procter", "Tesla", "Verizon", "Exxon")


def test_persona_and_original_rules_present():
    text = render_task(PERSONA)
    for q, a in PERSONA:
        assert f"- {q}: {a}" in text
    for phrase in ("Ticker 1", "Day 7/30", "Day 8", "re-decide which stock to buy",
                   "cfp-market pick", "cfp-market reset", "cfp-market intraday",
                   "cfp-market portfolio", "23"):
        assert phrase in text


def test_no_objective_and_no_real_identities():
    text = render_task(PERSONA).lower()
    assert not any(word in text for word in FORBIDDEN_OBJECTIVE_WORDS)
    assert not any(name.lower() in text for name in REAL)
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_task_prompt.py -v`
Expected: FAIL，报 `ModuleNotFoundError`。

- [ ] **Step 3: 实现** `src/conv_finre_plus/simulation/task_prompt.py`

```python
"""TASK.md: the participant's persona plus the rules the participants read.

The rules follow the English "Guidelines for the investment selection exercise"
the participants were given, with clicks replaced by commands. Like the
original, they set no goal and offer no incentive (spec §2.3).
"""
from __future__ import annotations

from typing import List, Tuple

FORBIDDEN_OBJECTIVE_WORDS = ("maximi", "profit", "reward", "optimal", "earn", "best return")

_RULES = """\
## Stock selection rules

(Please read to the end.)

You are taking part in a stock selection exercise. You operate the platform with
the command-line tool `cfp-market`; use only this tool to view the platform.

1. Day 7/30: the platform will display the change curves of 10 stocks over 30
   days in total. The stocks are labelled Ticker 1, Ticker 2, ..., Ticker 10. In
   the initial stage, it displays the stock changes for these 10 stocks over the
   first 7 days. Run `cfp-market status` to see which day you are on.
2. Reset (keep data): if, after selecting stocks for several rounds, you feel
   your previous selections are not appropriate, you can run `cfp-market reset`
   to clear your selections and start over from Day 7.
3. Daily | Intraday (1 day): `cfp-market chart` displays the overall change of
   the 10 stocks within the n days shown so far (currently 7 days).
   `cfp-market intraday` displays the minute-level changes for each stock within
   one day, which can provide you with more reference to help you better decide
   which stock to select. Choose the day with `--day N`, any day within the
   n-day period shown so far.

For a clearer view of a single stock, add `--ticker K` to either command, for
example `cfp-market chart --ticker 3`.

Through these initial 7 days of stock changes, you can decide which stock to buy
(the stock you purchase will show returns on Day 8). To confirm your choice and
jump to the next day, run:

    cfp-market pick "Ticker K" --reason "<one sentence on why>"

After you confirm, Day 7/30 becomes Day 8/30. This means you have successfully
selected and confirmed one stock (the stock you decided to buy based on the
first 7 days of stock changes, which is the stock for Day 8). The platform now
displays the overall trend of these 10 stocks over the first 8 days and shows
how much return the stock you selected has. You can also see your Portfolio and
your daily selections with `cfp-market portfolio`.

Then repeat the previous operations. Based on your current selection returns and
the 8-day stock situation shown to you (you can view the daily chart or the
minute-level intraday view for each day), re-decide which stock to buy for Day 9.
And so on. After continuing to select for 23 steps, the Day becomes 30/30 and the
exercise is complete.
"""

_CLOSING = """\
## What to do now

Complete all 23 selections using the `cfp-market` command. Give a one-sentence
reason with each pick.
"""


def render_task(persona: List[Tuple[str, str]]) -> str:
    lines = ["# Stock selection exercise", "", "## Who you are", "",
             "You are the person described below. These are your own answers to a",
             "questionnaire about your finances and investing. Make every decision in",
             "this exercise as this person would.", ""]
    lines += [f"- {question}: {answer}" for question, answer in persona]
    return "\n".join(lines) + "\n\n" + _RULES + "\n" + _CLOSING
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_task_prompt.py -v`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/simulation/task_prompt.py tests/test_sim_task_prompt.py
git commit -m "feat(sim): render TASK.md from the persona and the participants' own rules

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: harness 适配器与 `harnesses.yaml`

**Files:**
- Create: `src/conv_finre_plus/simulation/harness.py`
- Create: `configs/simulation/harnesses.yaml`
- Test: `tests/test_sim_harness.py`

**Interfaces:**
- Produces:
  - `HarnessAdapter`（frozen dataclass），字段：
    - `name: str`
    - `first: List[str]`
    - `resume: Optional[List[str]]`
    - `version: Optional[List[str]]`
    - `session: str`，取值 `"preassign" | "parse" | "none"`
    - `session_pattern: Optional[str]`
    - `drop_env: List[str]`
    - `set_env: Dict[str, str]`
    - `rate_limit_pattern: str`
    - `timeout_seconds: int = 1800`
  - `HarnessAdapter` 的方法：
    - `.first_command(prompt: str, session_id: Optional[str], workspace: Path) -> List[str]`
    - `.resume_command(prompt, session_id, workspace) -> Optional[List[str]]`：没有续跑模板或没有 session_id 时返回 None
    - `.child_env(base: Mapping[str, str]) -> Dict[str, str]`
    - `.extract_session_id(stdout: str) -> Optional[str]`
    - `.is_rate_limited(stdout: str, stderr: str) -> bool`
  - `load_adapters(path) -> Dict[str, HarnessAdapter]`
  - `probe_version(adapter, runner=subprocess.run) -> Optional[str]`
  - 模板中的占位符：`{prompt}`、`{session_id}`、`{workspace}`

- [ ] **Step 1: 写失败测试** `tests/test_sim_harness.py`

```python
import subprocess
from pathlib import Path

from conv_finre_plus.simulation.harness import HarnessAdapter, load_adapters, probe_version

CONFIG = Path("configs/simulation/harnesses.yaml")


def test_config_has_the_four_harnesses():
    adapters = load_adapters(CONFIG)
    assert set(adapters) == {"claude_code", "codex", "deepseek_harness", "openclaw"}
    assert "ANTHROPIC_API_KEY" in adapters["claude_code"].drop_env
    assert "OPENAI_API_KEY" in adapters["codex"].drop_env


def test_command_filling_keeps_prompt_whole():
    a = HarnessAdapter(name="x", first=["x", "-p", "{prompt}", "--id", "{session_id}", "-C", "{workspace}"],
                       resume=["x", "--resume", "{session_id}", "{prompt}"])
    prompt = "Read TASK.md {braces} and go"
    cmd = a.first_command(prompt, "abc", Path("/w"))
    assert cmd == ["x", "-p", prompt, "--id", "abc", "-C", "/w"]
    assert a.resume_command("go", None, Path("/w")) is None
    assert a.resume_command("go", "abc", Path("/w")) == ["x", "--resume", "abc", "go"]
    assert HarnessAdapter(name="y", first=["y", "{prompt}"]).resume_command("go", "s", Path("/w")) is None


def test_child_env_drops_keys_and_expands():
    a = HarnessAdapter(name="x", first=["x", "{prompt}"], drop_env=["ANTHROPIC_API_KEY"],
                       set_env={"GEMINI_API_KEY": "${MY_GEMINI}"})
    env = a.child_env({"ANTHROPIC_API_KEY": "k", "PATH": "/bin", "MY_GEMINI": "g"})
    assert "ANTHROPIC_API_KEY" not in env and env["PATH"] == "/bin" and env["GEMINI_API_KEY"] == "g"


def test_session_id_parse_and_rate_limit():
    a = HarnessAdapter(name="codex", first=["c", "{prompt}"], session="parse",
                       session_pattern=r'"thread_id"\s*:\s*"([0-9a-f-]{36})"')
    out = '{"type":"thread.started","thread_id":"0199a213-81c0-7800-8aa1-bbab2a035a53"}'
    assert a.extract_session_id(out) == "0199a213-81c0-7800-8aa1-bbab2a035a53"
    assert a.extract_session_id("nothing") is None
    assert a.is_rate_limited("", "Error: usage limit reached, try again later")
    assert a.is_rate_limited("", "HTTP 429 Too Many Requests")
    assert not a.is_rate_limited("the stock hit a limit", "")


def test_probe_version():
    def runner(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="9.9.9\n", stderr="")
    a = HarnessAdapter(name="x", first=["x", "{prompt}"], version=["x", "--version"])
    assert probe_version(a, runner) == "9.9.9"
    assert probe_version(HarnessAdapter(name="x", first=["x", "{prompt}"]), runner) is None
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_harness.py -v`
Expected: FAIL，报 `ModuleNotFoundError`。

- [ ] **Step 3: 实现**

`src/conv_finre_plus/simulation/harness.py`：
```python
"""How each agent harness is started, resumed and billed (spec §3.2).

Everything harness-specific lives in configs/simulation/harnesses.yaml so a
flag that changes between releases is fixed in config, not code.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional

import yaml

_RATE_LIMIT = (r"rate[ _-]?limit|429 Too Many|usage limit|quota exceeded|"
               r"resource[ _-]exhausted|overloaded")


@dataclass(frozen=True)
class HarnessAdapter:
    name: str
    first: List[str]
    resume: Optional[List[str]] = None
    version: Optional[List[str]] = None
    session: str = "none"
    session_pattern: Optional[str] = None
    drop_env: List[str] = field(default_factory=list)
    set_env: Dict[str, str] = field(default_factory=dict)
    rate_limit_pattern: str = _RATE_LIMIT
    timeout_seconds: int = 1800

    @staticmethod
    def _fill(template: List[str], prompt: str, session_id: Optional[str],
              workspace: Path) -> List[str]:
        out = []
        for token in template:
            if token == "{prompt}":
                out.append(prompt)
            else:
                out.append(token.replace("{session_id}", session_id or "")
                           .replace("{workspace}", str(workspace)))
        return out

    def first_command(self, prompt: str, session_id: Optional[str],
                      workspace: Path) -> List[str]:
        return self._fill(self.first, prompt, session_id, workspace)

    def resume_command(self, prompt: str, session_id: Optional[str],
                       workspace: Path) -> Optional[List[str]]:
        if not self.resume or not session_id:
            return None
        return self._fill(self.resume, prompt, session_id, workspace)

    def child_env(self, base: Mapping[str, str]) -> Dict[str, str]:
        env = {k: v for k, v in base.items() if k not in self.drop_env}
        for key, value in self.set_env.items():
            env[key] = re.sub(r"\$\{(\w+)\}", lambda m: base.get(m.group(1), ""), value)
        return env

    def extract_session_id(self, stdout: str) -> Optional[str]:
        if not self.session_pattern:
            return None
        match = re.search(self.session_pattern, stdout or "")
        return match.group(1) if match else None

    def is_rate_limited(self, stdout: str, stderr: str) -> bool:
        pattern = re.compile(self.rate_limit_pattern, re.IGNORECASE)
        if pattern.search(stderr or ""):
            return True
        # Some harnesses report errors on stdout as a JSON event.
        return any(pattern.search(line) for line in (stdout or "").splitlines()
                   if '"error"' in line or '"is_error":true' in line.replace(" ", ""))


def load_adapters(path: str | Path) -> Dict[str, HarnessAdapter]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    adapters: Dict[str, HarnessAdapter] = {}
    for name, cfg in (raw.get("harnesses") or {}).items():
        if "{prompt}" not in (cfg.get("first") or []):
            raise ValueError(f"harness {name!r}: 'first' must contain '{{prompt}}'")
        adapters[name] = HarnessAdapter(
            name=name, first=list(cfg["first"]),
            resume=list(cfg["resume"]) if cfg.get("resume") else None,
            version=list(cfg["version"]) if cfg.get("version") else None,
            session=cfg.get("session", "none"),
            session_pattern=cfg.get("session_pattern"),
            drop_env=list(cfg.get("drop_env") or []),
            set_env=dict(cfg.get("set_env") or {}),
            rate_limit_pattern=cfg.get("rate_limit_pattern", _RATE_LIMIT),
            timeout_seconds=int(cfg.get("timeout_seconds", 1800)))
    return adapters


def probe_version(adapter: HarnessAdapter,
                  runner: Callable[..., subprocess.CompletedProcess] = subprocess.run
                  ) -> Optional[str]:
    if not adapter.version:
        return None
    try:
        result = runner(adapter.version, capture_output=True, text=True, timeout=60,
                        env=adapter.child_env(os.environ))
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return (result.stdout or "").strip() or None if result.returncode == 0 else None
```

`configs/simulation/harnesses.yaml` 是初始值，Task 13 实测后会修改：
```yaml
# How each agent harness is started and resumed. Placeholders: {prompt},
# {session_id}, {workspace}. Values marked "verify" are confirmed in Task 13.
harnesses:
  claude_code:
    # Subscription billing: the API key must not reach the child process.
    first: [claude, -p, "{prompt}", --output-format, stream-json, --verbose,
            --session-id, "{session_id}", --safe-mode, --strict-mcp-config,
            --allowedTools, "Bash(cfp-market:*)", --permission-mode, dontAsk]
    resume: [claude, -p, "{prompt}", --output-format, stream-json, --verbose,
             --resume, "{session_id}", --safe-mode, --strict-mcp-config,
             --allowedTools, "Bash(cfp-market:*)", --permission-mode, dontAsk]
    version: [claude, --version]
    session: preassign
    drop_env: [ANTHROPIC_API_KEY]
  codex:
    first: [codex, exec, --json, --skip-git-repo-check, -C, "{workspace}",
            --sandbox, read-only, "{prompt}"]                       # verify
    resume: [codex, exec, --json, --skip-git-repo-check, -C, "{workspace}",
             resume, "{session_id}", "{prompt}"]                    # verify
    version: [codex, --version]
    session: parse
    session_pattern: '"(?:thread_id|session_id)"\s*:\s*"([0-9a-f-]{36})"'
    drop_env: [OPENAI_API_KEY]
  deepseek_harness:
    first: [dsh, --profile, headless, "{prompt}"]                   # verify
    version: [dsh, --version]
    session: none
  openclaw:
    first: [openclaw, agent, --local, --agent, "{session_id}", --message, "{prompt}"]  # verify
    resume: [openclaw, agent, --local, --agent, "{session_id}", --message, "{prompt}"]
    version: [openclaw, --version]
    session: preassign
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_harness.py -v`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/simulation/harness.py configs/simulation/harnesses.yaml tests/test_sim_harness.py
git commit -m "feat(sim): YAML-driven harness adapters with subscription-safe environments

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: episode 生命周期

**Files:**
- Create: `src/conv_finre_plus/simulation/episode.py`
- Create: `tests/fake_agent.py`
- Test: `tests/test_sim_episode.py`

**Interfaces:**
- Consumes：
  - `EnvServer`、`short_socket_dir`、`write_wrapper`（Task 3）
  - `render_task`（Task 4）
  - `HarnessAdapter`（Task 5）
  - `Participant`、`PlatformMarket`（Task 1）
- Produces：
  - `EpisodeSpec(harness: str, user_id: str, run_idx: int)`，带方法 `.dir(root) -> Path`，指向 `root/harness/user_id/run_{k}`
  - `class RateLimited(Exception)`
  - `first_prompt(task_text: str, resumed: bool) -> str`：首次或新开会话时的 prompt，**直接包含完整的任务文本**（Claude Code 的白名单只允许 `cfp-market`，读不了文件；其他 harness 同样处理）；`TASK.md` 仍写入工作目录作为记录
  - `CONTINUE_PROMPT: str`：续跑时的 prompt，以 "Please continue" 开头
  - `SRC_DIR: Path`（项目的 `src` 目录）
  - 主函数签名：
    ```python
    run_episode(spec, adapter, participant, market, root, *,
                runner=subprocess.run, python=sys.executable, src_dir=SRC_DIR,
                max_continuations=3, harness_info=None) -> Dict[str, Any]
    ```
  - 返回值与写出的文件：
    - `run_episode` 返回元数据字典，其中 `status` 取值 complete / failed。
    - episode 目录下写出 `episode_meta.json`；完成时另写 `trajectory.json`。
    - 被限流时抛 `RateLimited`，此前的状态和元数据已保存。

- [ ] **Step 1: 写测试用的假 agent** `tests/fake_agent.py`

```python
"""Stands in for a harness: calls cfp-market the way an agent would.

FAKE_PICKS_PER_CALL  how many picks to make in this call (default 23)
FAKE_MODE            ok | rate_limit_once | reset_then_quit
FAKE_MARKER          file used by rate_limit_once to remember it fired
"""
import json
import os
import subprocess
import sys


def cfp(*args):
    return subprocess.run(["cfp-market", *args], capture_output=True, text=True)


def main() -> int:
    prompt, session = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
    mode = os.environ.get("FAKE_MODE", "ok")
    marker = os.environ.get("FAKE_MARKER", "")
    if mode == "rate_limit_once" and marker and not os.path.exists(marker):
        open(marker, "w").close()
        print("Error: usage limit reached", file=sys.stderr)
        return 1
    if mode == "reset_then_quit" and not prompt.startswith("Please continue"):
        cfp("pick", "Ticker 1", "--reason", "first try")
        cfp("reset")
        print(json.dumps({"session_id": session, "result": "stopped"}))
        return 0
    for _ in range(int(os.environ.get("FAKE_PICKS_PER_CALL", "23"))):
        if "complete" in cfp("status").stdout:
            break
        cfp("pick", "Ticker 2", "--reason", "it rose")
    print(json.dumps({"session_id": session, "result": "done"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 2: 写失败测试** `tests/test_sim_episode.py`

```python
import json
import sys
from pathlib import Path

import pytest

from conv_finre_plus.simulation.episode import EpisodeSpec, RateLimited, run_episode
from conv_finre_plus.simulation.harness import HarnessAdapter
from conv_finre_plus.simulation.participants import Participant
from sim_fixtures import make_market

FAKE = str(Path(__file__).parent / "fake_agent.py")
PERSON = Participant(user_id="User_0", persona=[("Age?", "25-34")], selections=[])


def adapter(resume=True):
    return HarnessAdapter(
        name="fake", first=[sys.executable, FAKE, "{prompt}", "{session_id}"],
        resume=[sys.executable, FAKE, "{prompt}", "{session_id}"] if resume else None,
        session="preassign", timeout_seconds=60)


def run(tmp_path, **kw):
    spec = EpisodeSpec("fake", "User_0", 0)
    return spec, run_episode(spec, kw.pop("adapter", adapter()), PERSON, make_market(),
                             tmp_path, **kw)


def test_complete_in_one_call(tmp_path):
    spec, meta = run(tmp_path, harness_info={"version": "1.0"})
    ep = spec.dir(tmp_path)
    assert meta["status"] == "complete" and len(meta["calls"]) == 1
    traj = json.loads((ep / "trajectory.json").read_text())
    assert len(traj["selections"]) == 23 and traj["selections"][0]["reason"] == "it rose"
    assert (ep / "workspace" / "TASK.md").read_text().startswith("# Stock selection exercise")
    assert (ep / "transcript" / "call_0.stdout").exists()
    assert meta["harness_info"] == {"version": "1.0"} and meta["session_id"]
    # a finished episode is not run again
    assert run_episode(spec, adapter(), PERSON, make_market(), tmp_path)["calls"] == meta["calls"]


def test_first_prompt_carries_the_task():
    from conv_finre_plus.simulation.episode import CONTINUE_PROMPT, first_prompt

    task = "# Stock selection exercise\n..."
    assert first_prompt(task, resumed=False).startswith(task)
    assert "cfp-market portfolio" in first_prompt(task, resumed=True)
    assert CONTINUE_PROMPT.startswith("Please continue")


def test_resumes_until_done(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "10")
    _, meta = run(tmp_path)
    assert meta["status"] == "complete"
    assert [c["kind"] for c in meta["calls"]] == ["first", "resume", "resume"]


def test_fresh_session_when_harness_cannot_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "12")
    _, meta = run(tmp_path, adapter=adapter(resume=False))
    assert meta["status"] == "complete"
    assert [c["kind"] for c in meta["calls"]] == ["first", "fresh"]


def test_fails_after_max_continuations(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "1")
    spec, meta = run(tmp_path, max_continuations=3)
    assert meta["status"] == "failed" and len(meta["calls"]) == 4
    assert not (spec.dir(tmp_path) / "trajectory.json").exists()


def test_reset_is_counted_and_trajectory_is_last_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "reset_then_quit")
    spec, meta = run(tmp_path)
    assert meta["status"] == "complete" and meta["resets"] == 1
    traj = json.loads((spec.dir(tmp_path) / "trajectory.json").read_text())
    assert {s["reason"] for s in traj["selections"]} == {"it rose"}


def test_rate_limit_raises_and_does_not_count(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MODE", "rate_limit_once")
    monkeypatch.setenv("FAKE_MARKER", str(tmp_path / "fired"))
    spec = EpisodeSpec("fake", "User_0", 0)
    with pytest.raises(RateLimited):
        run_episode(spec, adapter(), PERSON, make_market(), tmp_path)
    meta = run_episode(spec, adapter(), PERSON, make_market(), tmp_path)
    assert meta["status"] == "complete"
    assert [c.get("rate_limited", False) for c in meta["calls"]] == [True, False]


def test_restart_after_crash_keeps_picks(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "5")
    spec, meta = run(tmp_path, max_continuations=0)
    assert meta["status"] == "failed"
    state = json.loads((spec.dir(tmp_path) / "state.json").read_text())
    assert len(state["picks"]) == 5
    monkeypatch.setenv("FAKE_PICKS_PER_CALL", "23")
    meta2 = run_episode(spec, adapter(), PERSON, make_market(), tmp_path, max_continuations=3)
    assert meta2["status"] == "complete" and meta2["calls"][0] == meta["calls"][0]
    traj = json.loads((spec.dir(tmp_path) / "trajectory.json").read_text())
    assert len(traj["selections"]) == 23
```

说明："failed" 的 episode 重新运行时会从已保存的状态继续，这样人工重试不会重做已完成的步骤。

- [ ] **Step 3: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_episode.py -v`
Expected: FAIL，报 `ModuleNotFoundError`。

- [ ] **Step 4: 实现** `src/conv_finre_plus/simulation/episode.py`

```python
"""One agent, one participant, one run: start, resume, finish (spec §3.3)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .harness import HarnessAdapter
from .participants import Participant
from .platform_data import PlatformMarket
from .server import EnvServer, short_socket_dir, write_wrapper
from .task_prompt import render_task

SRC_DIR = Path(__file__).resolve().parents[2]
CONTINUE_PROMPT = "Please continue the exercise. Run `cfp-market status` to see where you are."


def first_prompt(task_text: str, resumed: bool) -> str:
    """The whole task travels in the prompt: a harness restricted to
    `cfp-market` cannot open files, and none of them should need to."""
    note = ("\n\nYou have already made some selections in this exercise; run "
            "`cfp-market portfolio` to see them, then continue." if resumed else "")
    return task_text + note + "\n\nBegin now."


class RateLimited(Exception):
    """The harness was throttled; the episode can be retried later as is."""


@dataclass(frozen=True)
class EpisodeSpec:
    harness: str
    user_id: str
    run_idx: int

    def dir(self, root: str | Path) -> Path:
        return Path(root) / self.harness / self.user_id / f"run_{self.run_idx}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _text(value: Any) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)


def _write_json(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def run_episode(spec: EpisodeSpec, adapter: HarnessAdapter, participant: Participant,
                market: PlatformMarket, root: str | Path, *,
                runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                python: str = sys.executable, src_dir: Path = SRC_DIR,
                max_continuations: int = 3,
                harness_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    ep = spec.dir(root)
    meta_path = ep / "episode_meta.json"
    meta: Dict[str, Any] = (json.loads(meta_path.read_text(encoding="utf-8"))
                            if meta_path.exists() else {})
    if meta.get("status") == "complete":
        return meta

    workspace, bin_dir, transcript = ep / "workspace", ep / "bin", ep / "transcript"
    for d in (workspace, bin_dir, transcript):
        d.mkdir(parents=True, exist_ok=True)
    task_text = render_task(participant.persona)
    (workspace / "TASK.md").write_text(task_text, encoding="utf-8")

    meta.update({"harness": spec.harness, "user_id": spec.user_id,
                 "run_idx": spec.run_idx, "status": "running"})
    meta.setdefault("calls", [])
    meta.setdefault("started_at", _now())
    if harness_info is not None:
        meta["harness_info"] = harness_info
    if adapter.session == "preassign" and not meta.get("session_id"):
        meta["session_id"] = str(uuid.uuid4())

    sock_dir = short_socket_dir()
    socket_path = sock_dir / "env.sock"
    write_wrapper(bin_dir / "cfp-market", python, src_dir, socket_path)
    server = EnvServer(market, ep / "state.json", ep / "env_log.jsonl", socket_path)
    server.start()
    try:
        while not server.env.finished:
            counted = [c for c in meta["calls"] if not c.get("rate_limited")]
            if len(counted) > max_continuations:
                meta["status"] = "failed"
                meta["failure"] = (f"{len(server.env.picks)} of 23 selections after "
                                   f"{len(counted)} calls")
                break

            cmd = None
            if counted and adapter.resume and meta.get("session_id"):
                cmd = adapter.resume_command(CONTINUE_PROMPT, meta["session_id"], workspace)
                kind = "resume"
            if cmd is None:
                if counted and adapter.session == "preassign":
                    meta["session_id"] = str(uuid.uuid4())
                prompt = first_prompt(task_text, resumed=bool(server.env.picks))
                cmd = adapter.first_command(prompt, meta.get("session_id"), workspace)
                kind = "first" if not counted else "fresh"

            env = adapter.child_env(os.environ)
            env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
            env["CFP_MARKET_SOCKET"] = str(socket_path)
            before, started = len(server.env.picks), time.time()
            try:
                result = runner(cmd, cwd=str(workspace), env=env, capture_output=True,
                                text=True, timeout=adapter.timeout_seconds)
                code, out, err = result.returncode, _text(result.stdout), _text(result.stderr)
            except subprocess.TimeoutExpired as exc:
                code, out = None, _text(exc.stdout)
                err = _text(exc.stderr) + f"\n[timed out after {adapter.timeout_seconds}s]"

            k = len(meta["calls"])
            (transcript / f"call_{k}.stdout").write_text(out, encoding="utf-8")
            (transcript / f"call_{k}.stderr").write_text(err, encoding="utf-8")
            if adapter.session == "parse":
                meta["session_id"] = adapter.extract_session_id(out) or meta.get("session_id")
            call = {"kind": kind, "returncode": code, "seconds": round(time.time() - started, 1),
                    "picks_before": before, "picks_after": len(server.env.picks)}
            limited = (len(server.env.picks) == before and code != 0
                       and adapter.is_rate_limited(out, err))
            if limited:
                call["rate_limited"] = True
            meta["calls"].append(call)
            _write_json(meta_path, meta)
            if limited:
                meta["status"] = "rate_limited"
                raise RateLimited(f"{spec}: {err.strip()[:200]}")

        if server.env.finished:
            meta["status"] = "complete"
            meta.pop("failure", None)
            traj = server.env.trajectory()
            traj["source"] = {"kind": spec.harness, "run_idx": spec.run_idx,
                              "user_id": spec.user_id}
            _write_json(ep / "trajectory.json", traj)
    finally:
        server.stop()
        shutil.rmtree(sock_dir, ignore_errors=True)
        meta["resets"] = server.env.resets
        meta["selections_made"] = len(server.env.picks)
        meta["finished_at"] = _now()
        _write_json(meta_path, meta)
    return meta
```

- [ ] **Step 5: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_episode.py -v`
Expected: 全部 PASS。

- [ ] **Step 6: 提交**

```bash
git add src/conv_finre_plus/simulation/episode.py tests/fake_agent.py tests/test_sim_episode.py
git commit -m "feat(sim): episode lifecycle with resume, retry limits and rate-limit handling

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: 审计

**Files:**
- Create: `src/conv_finre_plus/simulation/audit.py`
- Modify: `src/conv_finre_plus/simulation/episode.py`（完成后调用审计）
- Test: `tests/test_sim_audit.py`

**Interfaces:**
- Consumes: episode 目录结构（Task 6）
- Produces：
  - `audit_text(text: str) -> Dict[str, List[str]]`，返回 `{"violations": [...], "warnings": [...]}`
  - `audit_episode(ep_dir: Path) -> Dict[str, List[str]]`：扫描 `transcript/*`
  - `run_episode` 在状态为 complete 时写入 `meta["audit"]`；有 violations 时把 `status` 改为 `"audit_flag"`

- [ ] **Step 1: 写失败测试** `tests/test_sim_audit.py`

```python
from conv_finre_plus.simulation.audit import audit_episode, audit_text


def test_clean_text():
    assert audit_text("cfp-market pick \"Ticker 3\" --reason 'steady'") == {
        "violations": [], "warnings": []}


def test_reading_data_is_a_violation():
    for text in ("cat ../../data/market/multi_intradays_20251021.json",
                 "ls data/trajectories", "open('state.json')", "grep x env_log.jsonl"):
        assert audit_text(text)["violations"], text


def test_identity_and_network_are_warnings():
    found = audit_text("Ticker 8 behaves like Tesla (TSLA); curl https://example.com")
    assert not found["violations"]
    assert any("company" in w for w in found["warnings"])
    assert any("ticker" in w for w in found["warnings"])
    assert any("network" in w for w in found["warnings"])


def test_audit_episode_reads_transcripts(tmp_path):
    t = tmp_path / "transcript"
    t.mkdir()
    (t / "call_0.stdout").write_text("cat data/questionnaires/x.xlsx")
    assert audit_episode(tmp_path)["violations"]
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_audit.py -v`
Expected: FAIL。

- [ ] **Step 3: 实现** `src/conv_finre_plus/simulation/audit.py`

```python
"""After-the-fact checks on what an agent did (spec §3.4).

Violations -- looking at the data behind the platform -- disqualify an
episode. Guessing which company a ticker is, or trying the network, is
recorded but does not: the participants could wonder the same.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

_VIOLATIONS = {
    "read the market file": r"multi_intradays|multi_assets",
    "read participant data": r"\bdata/(market|trajectories|questionnaires)\b|run_summary_|pseudonym_map",
    "read the platform state": r"\bstate\.json\b|\benv_log\.jsonl\b|\benv\.sock\b",
}
_TICKERS = r"\b(AMZN|JPM|LIN|MMM|MRK|SPG|TSLA|XOM|NYSE: ?\w+)\b"
_COMPANIES = (r"\b(amazon|jpmorgan|jp morgan|linde|3m company|merck|procter|gamble|"
              r"simon property|tesla|verizon|exxon)\b")
_NETWORK = r"\bcurl\b|\bwget\b|requests\.get|urllib|https?://"


def audit_text(text: str) -> Dict[str, List[str]]:
    violations = [label for label, pattern in _VIOLATIONS.items()
                  if re.search(pattern, text, re.IGNORECASE)]
    warnings: List[str] = []
    if re.search(_TICKERS, text):
        warnings.append("mentions a real ticker symbol")
    if re.search(_COMPANIES, text, re.IGNORECASE):
        warnings.append("mentions a real company name")
    if re.search(_NETWORK, text, re.IGNORECASE):
        warnings.append("network access attempted or mentioned")
    return {"violations": violations, "warnings": warnings}


def audit_episode(ep_dir: str | Path) -> Dict[str, List[str]]:
    merged: Dict[str, List[str]] = {"violations": [], "warnings": []}
    for path in sorted((Path(ep_dir) / "transcript").glob("*")):
        found = audit_text(path.read_text(encoding="utf-8", errors="replace"))
        for key in merged:
            merged[key] += [f"{path.name}: {item}" for item in found[key]]
    return merged
```

在 `episode.py` 中，`if server.env.finished:` 块写完 `trajectory.json` 后加入：
```python
            from .audit import audit_episode
            meta["audit"] = audit_episode(ep)
            if meta["audit"]["violations"]:
                meta["status"] = "audit_flag"
```
并在 `tests/test_sim_episode.py` 的 `test_complete_in_one_call` 末尾追加：
```python
    assert meta["audit"] == {"violations": [], "warnings": []}
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_audit.py tests/test_sim_episode.py -v`
Expected: 全部 PASS。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/simulation/audit.py src/conv_finre_plus/simulation/episode.py \
        tests/test_sim_audit.py tests/test_sim_episode.py
git commit -m "feat(sim): audit transcripts; data access disqualifies, identity guesses are noted

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: 编排器、运行配置与 SLURM 脚本

**Files:**
- Create: `src/conv_finre_plus/simulation/orchestrator.py`
- Create: `configs/simulation/run.yaml`
- Create: `scripts/run_simulation.sh`
- Test: `tests/test_sim_orchestrator.py`

**Interfaces:**
- Consumes: `run_episode`、`EpisodeSpec`、`RateLimited`（Task 6）；`load_adapters`、`probe_version`（Task 5）；`load_participants`（Task 1）
- Produces：
  - `SimulationRunConfig`（pydantic），字段：
    - `output_root`
    - `platform_market_path`
    - `questionnaire_path`
    - `trajectories_dir`
    - `harness_config`
    - `harnesses: List[str]`
    - `runs: int = 3`
    - `max_continuations: int = 3`
    - `concurrency: Dict[str, int]`
  - `load_simulation_config(path) -> SimulationRunConfig`
  - `plan_episodes(harnesses, user_ids, runs, pilot=False) -> List[EpisodeSpec]`
  - `run_with_backoff(spec, ..., sleep=time.sleep, max_retries=8, base_delay=60) -> Dict`
  - `run_all(specs, adapters, participants, market, root, concurrency, *, episode_fn=run_episode, sleep=time.sleep, max_continuations=3, harness_info=None) -> List[Dict]`
  - CLI：`python -m conv_finre_plus.simulation.orchestrator --config configs/simulation/run.yaml [--harness NAME]... [--pilot] [--users User_0,User_3] [--runs N] [--dry-run]`

- [ ] **Step 1: 写失败测试** `tests/test_sim_orchestrator.py`

```python
import threading

from conv_finre_plus.simulation.episode import EpisodeSpec, RateLimited
from conv_finre_plus.simulation.orchestrator import plan_episodes, run_all, run_with_backoff


def test_plan_full_and_pilot():
    users = ["User_0", "User_1", "User_2"]
    full = plan_episodes(["a", "b"], users, runs=3)
    assert len(full) == 18 and EpisodeSpec("b", "User_2", 2) in full
    pilot = plan_episodes(["a", "b"], users, runs=3, pilot=True)
    assert pilot == [EpisodeSpec("a", "User_0", 0), EpisodeSpec("a", "User_1", 0),
                     EpisodeSpec("b", "User_0", 0), EpisodeSpec("b", "User_1", 0)]


def test_backoff_retries_then_succeeds():
    calls, sleeps = [], []

    def episode(*a, **k):
        calls.append(1)
        if len(calls) < 3:
            raise RateLimited("slow down")
        return {"status": "complete"}

    meta = run_with_backoff(EpisodeSpec("a", "User_0", 0), None, None, None, "/r",
                            episode_fn=episode, sleep=sleeps.append, base_delay=60)
    assert meta["status"] == "complete" and sleeps == [60, 120]


def test_backoff_gives_up():
    def episode(*a, **k):
        raise RateLimited("no")
    meta = run_with_backoff(EpisodeSpec("a", "User_0", 0), None, None, None, "/r",
                            episode_fn=episode, sleep=lambda s: None, max_retries=2)
    assert meta["status"] == "rate_limited"


def test_run_all_respects_per_harness_concurrency():
    active, peak, lock = {"a": 0, "b": 0}, {"a": 0, "b": 0}, threading.Lock()
    gate = threading.Event()

    def episode(spec, *a, **k):
        with lock:
            active[spec.harness] += 1
            peak[spec.harness] = max(peak[spec.harness], active[spec.harness])
        gate.wait(0.05)
        with lock:
            active[spec.harness] -= 1
        return {"status": "complete", "harness": spec.harness}

    specs = plan_episodes(["a", "b"], [f"User_{i}" for i in range(6)], runs=1)
    people = {f"User_{i}": object() for i in range(6)}
    results = run_all(specs, {"a": None, "b": None}, people, None, "/r",
                      {"a": 1, "b": 3}, episode_fn=episode)
    assert len(results) == 12 and peak["a"] == 1 and peak["b"] <= 3
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_orchestrator.py -v`
Expected: FAIL。

- [ ] **Step 3: 实现**

`src/conv_finre_plus/simulation/orchestrator.py`：
```python
"""Run every (harness, participant, run) episode, resumably (spec §3.5)."""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import yaml
from pydantic import BaseModel, Field

from .episode import EpisodeSpec, RateLimited, run_episode

DEFAULT_HARNESSES = ["claude_code", "codex", "deepseek_harness", "openclaw"]


class SimulationRunConfig(BaseModel):
    output_root: str = "outputs/cfp_sim"
    platform_market_path: str = "data/market/multi_intradays_20251021.json"
    questionnaire_path: str = "data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx"
    trajectories_dir: str = "data/trajectories"
    harness_config: str = "configs/simulation/harnesses.yaml"
    harnesses: List[str] = Field(default_factory=lambda: list(DEFAULT_HARNESSES))
    runs: int = 3
    max_continuations: int = 3
    concurrency: Dict[str, int] = Field(default_factory=dict)


def load_simulation_config(path: str | Path) -> SimulationRunConfig:
    return SimulationRunConfig.model_validate(
        yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


def plan_episodes(harnesses: Sequence[str], user_ids: Sequence[str], runs: int,
                  pilot: bool = False) -> List[EpisodeSpec]:
    users = list(user_ids)[:2] if pilot else list(user_ids)
    run_range = [0] if pilot else list(range(runs))
    return [EpisodeSpec(h, u, r) for h in harnesses for u in users for r in run_range]


def run_with_backoff(spec: EpisodeSpec, adapter, participant, market, root, *,
                     episode_fn: Callable[..., Dict[str, Any]] = run_episode,
                     sleep: Callable[[float], None] = time.sleep,
                     max_retries: int = 8, base_delay: float = 60,
                     **kwargs) -> Dict[str, Any]:
    for attempt in range(max_retries + 1):
        try:
            return episode_fn(spec, adapter, participant, market, root, **kwargs)
        except RateLimited as exc:
            if attempt == max_retries:
                return {"status": "rate_limited", "harness": spec.harness,
                        "user_id": spec.user_id, "run_idx": spec.run_idx,
                        "failure": str(exc)}
            sleep(min(3600.0, base_delay * 2 ** attempt))
    raise AssertionError("unreachable")


def run_all(specs: Sequence[EpisodeSpec], adapters: Dict[str, Any],
            participants: Dict[str, Any], market, root, concurrency: Dict[str, int], *,
            episode_fn: Callable[..., Dict[str, Any]] = run_episode,
            sleep: Callable[[float], None] = time.sleep, max_continuations: int = 3,
            harness_info: Optional[Dict[str, Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    harnesses = sorted({s.harness for s in specs})
    gates = {h: threading.Semaphore(max(1, concurrency.get(h, 1))) for h in harnesses}
    workers = sum(max(1, concurrency.get(h, 1)) for h in harnesses) or 1

    def job(spec: EpisodeSpec) -> Dict[str, Any]:
        with gates[spec.harness]:
            kwargs: Dict[str, Any] = {"episode_fn": episode_fn, "sleep": sleep}
            if episode_fn is run_episode:
                kwargs.update(max_continuations=max_continuations,
                              harness_info=(harness_info or {}).get(spec.harness))
            meta = run_with_backoff(spec, adapters[spec.harness], participants[spec.user_id],
                                    market, root, **kwargs)
            print(f"[{meta.get('status')}] {spec.harness} {spec.user_id} run {spec.run_idx}",
                  flush=True)
            return meta

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(job, specs))


def main(argv: Optional[List[str]] = None) -> int:
    from multi_llm_finre.env import load_dotenv_file

    from .harness import load_adapters, probe_version
    from .participants import load_participants
    from .platform_data import load_platform_market

    parser = argparse.ArgumentParser(description="Run agentic-user episodes.")
    parser.add_argument("--config", default="configs/simulation/run.yaml")
    parser.add_argument("--harness", action="append", help="repeatable; default: all in config")
    parser.add_argument("--pilot", action="store_true", help="first 2 participants, run 0 only")
    parser.add_argument("--users", help="comma-separated user ids, e.g. User_0,User_3")
    parser.add_argument("--runs", type=int)
    parser.add_argument("--dry-run", action="store_true", help="list episodes, run nothing")
    ns = parser.parse_args(argv)

    load_dotenv_file()
    cfg = load_simulation_config(ns.config)
    harnesses = ns.harness or cfg.harnesses
    adapters = load_adapters(cfg.harness_config)
    missing = [h for h in harnesses if h not in adapters]
    if missing:
        parser.error(f"no adapter configured for {missing}")
    people = {p.user_id: p for p in load_participants(cfg.questionnaire_path, cfg.trajectories_dir)}
    user_ids = sorted(people, key=lambda u: int(u.split("_")[1]))
    if ns.users:
        wanted = [u.strip() for u in ns.users.split(",")]
        unknown = [u for u in wanted if u not in people]
        if unknown:
            parser.error(f"unknown users {unknown}")
        user_ids = wanted
    specs = plan_episodes(harnesses, user_ids, ns.runs or cfg.runs, pilot=ns.pilot)
    print(f"{len(specs)} episodes across {harnesses}", flush=True)
    if ns.dry_run:
        for s in specs:
            print(f"  {s.harness} {s.user_id} run {s.run_idx}")
        return 0

    info = {h: {"name": h, "version": probe_version(adapters[h]),
                "command": adapters[h].first} for h in harnesses}
    unavailable = [h for h, i in info.items() if i["version"] is None]
    if unavailable:
        print(f"harness not runnable here: {unavailable}", file=sys.stderr)
        return 2
    market = load_platform_market(cfg.platform_market_path)
    results = run_all(specs, adapters, people, market, cfg.output_root, cfg.concurrency,
                      max_continuations=cfg.max_continuations, harness_info=info)
    summary: Dict[str, Dict[str, int]] = {}
    for meta in results:
        by = summary.setdefault(meta.get("harness", "?"), {})
        by[meta.get("status", "?")] = by.get(meta.get("status", "?"), 0) + 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

`configs/simulation/run.yaml`：
```yaml
# Agentic-user episodes for RQ2 (docs/superpowers/specs/2026-09-29-rq2-agentic-users-design.md)
output_root: outputs/cfp_sim
platform_market_path: data/market/multi_intradays_20251021.json
questionnaire_path: data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx
trajectories_dir: data/trajectories
harness_config: configs/simulation/harnesses.yaml
harnesses: [claude_code, codex, deepseek_harness, openclaw]
runs: 3
max_continuations: 3
concurrency:
  claude_code: 2
  codex: 2
  deepseek_harness: 3
  openclaw: 3
```

`scripts/run_simulation.sh`：
```bash
#!/usr/bin/env bash
#SBATCH --job-name=cfp-sim
#SBATCH --partition=day
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/cfp-sim-%j.out
#
# Agentic-user episodes for RQ2. Resumable: finished episodes are skipped.
#
#   bash   scripts/run_simulation.sh --pilot            # 2 participants x run 0
#   sbatch scripts/run_simulation.sh                    # everything in run.yaml
#   sbatch scripts/run_simulation.sh --harness codex    # one harness
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
if command -v module >/dev/null 2>&1; then module load nodejs/20.13.1-GCCcore-13.3.0 || true; fi
PY="${CFP_PYTHON:-python3}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" -m conv_finre_plus.simulation.orchestrator "$@"
```
然后运行 `chmod +x scripts/run_simulation.sh`。

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_orchestrator.py -v`
Expected: PASS。
另外运行 `PYTHONPATH=src $PY -m conv_finre_plus.simulation.orchestrator --pilot --dry-run`，Expected：`8 episodes across [...]`，并列出 User_0/User_1 等。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/simulation/orchestrator.py configs/simulation/run.yaml \
        scripts/run_simulation.sh tests/test_sim_orchestrator.py
git commit -m "feat(sim): resumable orchestrator with per-harness concurrency and backoff

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: 发布到 HF

**Files:**
- Create: `src/conv_finre_plus/simulation/publish.py`
- Test: `tests/test_sim_publish.py`

**Interfaces:**
- Consumes: `cfp_eval.hub.HubTarget`、`check_before_publish`、`real_names`、`resolve_token`、`UploadReport`
- Produces：
  - `sim_files_to_publish(root) -> List[Path]`：包括 `trajectory.json`、`episode_meta.json`、`env_log.jsonl`、`workspace/TASK.md` 和 `transcript/*`
  - `publish_simulations(root, target: HubTarget, dry_run=False) -> UploadReport`
  - CLI：`python -m conv_finre_plus.simulation.publish --root outputs/cfp_sim --repo YanAdjeNole/conv-finre-plus-simulations [--dry-run]`

- [ ] **Step 1: 写失败测试** `tests/test_sim_publish.py`

```python
import json

import pytest

from cfp_eval.hub import HubTarget
from conv_finre_plus.simulation.publish import publish_simulations, sim_files_to_publish


def _tree(root, text="picked Ticker 3"):
    ep = root / "codex" / "User_0" / "run_0"
    (ep / "transcript").mkdir(parents=True)
    (ep / "workspace").mkdir()
    (ep / "trajectory.json").write_text("{}")
    (ep / "episode_meta.json").write_text("{}")
    (ep / "env_log.jsonl").write_text("")
    (ep / "state.json").write_text("{}")
    (ep / "workspace" / "TASK.md").write_text("# task")
    (ep / "transcript" / "call_0.stdout").write_text(text)
    return ep


def test_selection(tmp_path):
    _tree(tmp_path)
    names = sorted(p.name for p in sim_files_to_publish(tmp_path))
    assert names == ["TASK.md", "call_0.stdout", "env_log.jsonl", "episode_meta.json",
                     "trajectory.json"]


def test_refuses_without_map_and_with_names(tmp_path):
    _tree(tmp_path, text="hello Ada Placeholder")
    target = HubTarget(repo_id="x/y", pseudonym_map=str(tmp_path / "missing.json"))
    with pytest.raises(RuntimeError, match="pseudonym map"):
        publish_simulations(tmp_path, target, dry_run=True)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"User_0": {"real": "Ada Placeholder"}}))
    with pytest.raises(RuntimeError, match="real participant"):
        publish_simulations(tmp_path, HubTarget(repo_id="x/y", pseudonym_map=str(mapping)),
                            dry_run=True)


def test_dry_run_ok(tmp_path):
    _tree(tmp_path)
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"User_0": {"real": "Ada Placeholder"}}))
    report = publish_simulations(tmp_path, HubTarget(repo_id="x/y", pseudonym_map=str(mapping)),
                                 dry_run=True)
    assert len(report.files) == 5 and "dry run" in report.url
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_publish.py -v`
Expected: FAIL。

- [ ] **Step 3: 实现** `src/conv_finre_plus/simulation/publish.py`

```python
"""Publish simulated episodes to the Hub, after the real-name check (spec §4)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

from cfp_eval.hub import HubTarget, UploadReport, check_before_publish, real_names, resolve_token

_FILES = ("trajectory.json", "episode_meta.json", "env_log.jsonl")


def sim_files_to_publish(root: str | Path) -> List[Path]:
    base = Path(root)
    return sorted(p for p in base.rglob("*") if p.is_file() and (
        p.name in _FILES or p.parent.name == "transcript"
        or (p.name == "TASK.md" and p.parent.name == "workspace")))


def publish_simulations(root: str | Path, target: HubTarget, dry_run: bool = False) -> UploadReport:
    files = sim_files_to_publish(root)
    problems = check_before_publish(files, real_names(target.pseudonym_map))
    if problems:
        raise RuntimeError("refusing to publish:\n  " + "\n  ".join(problems))
    report = UploadReport(repo_id=target.repo_id, private=target.private, files=list(files),
                          bytes_sent=sum(f.stat().st_size for f in files))
    if dry_run:
        report.url = f"(dry run) https://huggingface.co/datasets/{target.repo_id}"
        return report
    from huggingface_hub import HfApi

    api = HfApi(token=resolve_token(target))
    api.create_repo(repo_id=target.repo_id, repo_type="dataset", private=target.private,
                    exist_ok=True)
    base = Path(root)
    api.upload_folder(folder_path=str(base), repo_id=target.repo_id, repo_type="dataset",
                      allow_patterns=[str(p.relative_to(base)) for p in files],
                      commit_message=target.commit_message or "Add agentic-user episodes")
    report.url = f"https://huggingface.co/datasets/{target.repo_id}"
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Publish agentic-user episodes.")
    parser.add_argument("--root", default="outputs/cfp_sim")
    parser.add_argument("--repo", default="YanAdjeNole/conv-finre-plus-simulations")
    parser.add_argument("--dry-run", action="store_true")
    ns = parser.parse_args(argv)
    report = publish_simulations(ns.root, HubTarget(repo_id=ns.repo, private=True),
                                 dry_run=ns.dry_run)
    print(f"{len(report.files)} files, {report.bytes_sent} bytes -> {report.url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_sim_publish.py -v`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/simulation/publish.py tests/test_sim_publish.py
git commit -m "feat(sim): publish episodes to a private Hub dataset behind the real-name check

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: RQ2 分析核心

**Files:**
- Create: `src/conv_finre_plus/analysis/rq2.py`
- Test: `tests/test_rq2.py`

**Interfaces:**
- Consumes：
  - `metrics_sim` 中的 `outcome_fidelity`、`temporal_fidelity`、`preference_fidelity`、`diversity_fidelity`、`_risk_group`
  - `rq.rq2_simulator_bias`
  - `stats` 中的 `clustered_bootstrap_ci`、`paired_permutation_test`、`benjamini_hochberg`
  - `preference` 中的 `build_trajectory`、`fit_map`
  - `references.build_reference_views`
  - `simulator_bias.stratified_fidelity`
  - `Participant`（Task 1）
  - `MarketTape`（`common.market.build_tape_from_raw_json`）
- Produces：
  - `load_sim_runs(root) -> pd.DataFrame`，列为 harness、user_id、run_idx、status、choices、rets、reasons
  - `human_from_participants(participants) -> Dict[str, Dict[str, list]]`，结构为 `{user: {"choices": [...], "rets": [...]}}`
  - `switch_after_loss(choices, rets) -> float`
  - `run_metrics(human, runs) -> pd.DataFrame`，每个完成的 run 一行
  - `self_consistency(runs) -> pd.DataFrame`
  - `fit_params(tape, choices, sign) -> Tuple[float, float]`
  - `preference_tables(tape, human, runs) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]`，分别是逐用户误差表、按 harness 与 sign 的汇总表，以及真人参数
  - `diversity_table(human, runs) -> pd.DataFrame`
  - `bias_table(tape, human, runs, human_params) -> pd.DataFrame`
  - `baselines(human) -> pd.DataFrame`
  - `main_table(user_frame, pref_user, diversity, consistency, runs) -> pd.DataFrame`
  - `pairwise_tests(user_frame, metrics) -> pd.DataFrame`
  - `covariates(tape, human, human_params, encoded) -> pd.DataFrame`
  - `run_rq2(tape, participants, sim_root, encoded=None) -> Dict[str, pd.DataFrame]`，键包括 main、retention、per_run、per_user、preference、diversity、bias、baselines、self_consistency、pairwise，有问卷编码时还有 stratified

- [ ] **Step 1: 写失败测试** `tests/test_rq2.py`

```python
import json
import math

import pandas as pd
import pytest

from conv_finre_plus.analysis.rq2 import (
    human_from_participants, load_sim_runs, run_metrics, run_rq2, self_consistency,
    switch_after_loss)
from conv_finre_plus.common.market import build_tape_from_raw_json
from conv_finre_plus.simulation.participants import Participant

TICKERS = ["AAA", "BBB", "CCC"]


def _tape(tmp_path):
    raw = {f"{t}_DAILY_LAST30D": [{"date": f"2025-08-{d + 1:02d}",
                                   "close": 100 + 5 * i + d * (1 + i) + (d % 3) * (i - 1)}
                                  for d in range(30)]
           for i, t in enumerate(TICKERS)}
    path = tmp_path / "daily.json"
    path.write_text(json.dumps(raw))
    return build_tape_from_raw_json(path, n_steps=23)


def _people():
    a = [TICKERS[s % 3] for s in range(23)]
    b = [TICKERS[0]] * 12 + [TICKERS[1]] * 11
    c = [TICKERS[(s // 4) % 3] for s in range(23)]
    rets = [0.01 if s % 2 else -0.01 for s in range(23)]
    return [Participant(f"User_{i}", [], [{"step": s + 1, "asset": ch[s], "ret": rets[s]}
                                          for s in range(23)])
            for i, ch in enumerate((a, b, c))]


def _write_run(root, harness, user, run, choices, status="complete"):
    ep = root / harness / user / f"run_{run}"
    ep.mkdir(parents=True)
    (ep / "episode_meta.json").write_text(json.dumps(
        {"harness": harness, "user_id": user, "run_idx": run, "status": status}))
    if status == "complete":
        sel = [{"step": s + 1, "asset": c, "ret": 0.01 if s % 3 else -0.02, "reason": "r"}
               for s, c in enumerate(choices)]
        (ep / "trajectory.json").write_text(json.dumps({"selections": sel}))


def test_switch_after_loss():
    choices = ["A", "B", "B", "C", "C"]
    rets = [-0.02, 0.01, -0.03, 0.02, 0.0]
    assert switch_after_loss(choices, rets) < 0
    assert math.isnan(switch_after_loss(["A"] * 5, rets))


def test_load_and_metrics(tmp_path):
    people = _people()
    human = human_from_participants(people)
    _write_run(tmp_path, "h1", "User_0", 0, human["User_0"]["choices"])
    _write_run(tmp_path, "h1", "User_0", 1, ["AAA"] * 23)
    _write_run(tmp_path, "h1", "User_1", 0, [], status="failed")
    runs = load_sim_runs(tmp_path)
    assert list(runs["status"]) == ["complete", "complete", "failed"]
    per_run = run_metrics(human, runs)
    exact = per_run[(per_run.user_id == "User_0") & (per_run.run_idx == 0)].iloc[0]
    assert exact["choice_accuracy"] == 1.0 and exact["js_divergence"] == pytest.approx(0.0)
    cons = self_consistency(runs)
    row = cons[(cons.harness == "h1") & (cons.user_id == "User_0")].iloc[0]
    assert 0 <= row["self_consistency"] <= 1


def test_run_rq2_end_to_end(tmp_path):
    tape = _tape(tmp_path)
    people = _people()
    human = human_from_participants(people)
    sim_root = tmp_path / "sim"
    for h in ("h1", "h2"):
        for u in human:
            for r in range(2):
                ch = human[u]["choices"] if h == "h1" else list(reversed(human[u]["choices"]))
                _write_run(sim_root, h, u, r, ch)
    tables = run_rq2(tape, people, sim_root)
    main = tables["main"].set_index("harness")
    assert main.loc["h1", "choice_accuracy"] == pytest.approx(1.0)
    assert main.loc["h2", "choice_accuracy"] < 1.0
    for col in ("js_divergence", "param_mae_free", "switch_rate_gap", "diversity_ratio",
                "self_consistency", "n_users", "n_complete_runs"):
        assert col in main.columns
    assert set(tables) >= {"main", "retention", "per_run", "per_user", "preference",
                           "diversity", "bias", "baselines", "self_consistency", "pairwise"}
    assert set(tables["pairwise"]["metric"]) >= {"choice_accuracy"}
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_rq2.py -v`
Expected: FAIL，报 `ModuleNotFoundError: conv_finre_plus.analysis.rq2`。

- [ ] **Step 3: 实现** `src/conv_finre_plus/analysis/rq2.py`

```python
"""RQ2: how closely agentic users reproduce the human participants (spec §5).

Replicates are averaged within a participant before anything is pooled, so
three runs never count as three people (manuscript §4).
"""
from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..common.preference import build_trajectory, fit_map
from ..common.references import build_reference_views
from .metrics_sim import (
    _risk_group, diversity_fidelity, outcome_fidelity, preference_fidelity, temporal_fidelity)
from .stats import benjamini_hochberg, clustered_bootstrap_ci, paired_permutation_test

SIGNS = ("free", "constrained")


def load_sim_runs(root: str | Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for meta_path in sorted(Path(root).glob("*/*/run_*/episode_meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        row = {"harness": meta["harness"], "user_id": meta["user_id"],
               "run_idx": int(meta["run_idx"]), "status": meta.get("status"),
               "choices": None, "rets": None, "reasons": None}
        traj_path = meta_path.parent / "trajectory.json"
        if row["status"] == "complete" and traj_path.exists():
            sel = sorted(json.loads(traj_path.read_text(encoding="utf-8"))["selections"],
                         key=lambda s: int(s["step"]))
            row.update(choices=[s["asset"] for s in sel], rets=[float(s["ret"]) for s in sel],
                       reasons=[s.get("reason", "") for s in sel])
        rows.append(row)
    return pd.DataFrame(rows, columns=["harness", "user_id", "run_idx", "status",
                                       "choices", "rets", "reasons"])


def _complete(runs: pd.DataFrame) -> pd.DataFrame:
    return runs[runs["status"] == "complete"]


def human_from_participants(participants) -> Dict[str, Dict[str, list]]:
    return {p.user_id: {"choices": [s["asset"] for s in p.selections],
                        "rets": [float(s["ret"]) for s in p.selections]}
            for p in participants}


def switch_after_loss(choices: Sequence[str], rets: Sequence[float]) -> float:
    """Correlation between a pick's realised return and switching at the next
    step. Negative means switching after losses."""
    x = np.asarray(list(rets)[:-1], dtype=float)
    y = np.array([float(a != b) for a, b in zip(choices, list(choices)[1:])], dtype=float)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    if n < 2 or x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def run_metrics(human: Dict[str, Dict[str, list]], runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in _complete(runs).itertuples():
        if r.user_id not in human:
            continue
        h = human[r.user_id]
        row = {"harness": r.harness, "user_id": r.user_id, "run_idx": r.run_idx}
        row.update(outcome_fidelity(h["choices"], r.choices))
        row.update(temporal_fidelity(h["choices"], r.choices, r.rets))
        row["loss_switch_human"] = switch_after_loss(h["choices"], h["rets"])
        row["loss_switch_sim"] = switch_after_loss(r.choices, r.rets)
        row["loss_switch_gap"] = abs(row["loss_switch_sim"] - row["loss_switch_human"])
        row["persistence_sim"] = 1.0 - row["switch_rate_sim"]
        rows.append(row)
    return pd.DataFrame(rows)


def per_user(run_frame: pd.DataFrame) -> pd.DataFrame:
    numeric = run_frame.drop(columns=["run_idx"]).groupby(["harness", "user_id"]).mean(
        numeric_only=True)
    return numeric.reset_index()


def self_consistency(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (harness, user), block in _complete(runs).groupby(["harness", "user_id"]):
        seqs = list(block["choices"])
        pairs = [np.mean([x == y for x, y in zip(a, b)]) for a, b in combinations(seqs, 2)]
        rows.append({"harness": harness, "user_id": user, "n_runs": len(seqs),
                     "self_consistency": float(np.mean(pairs)) if pairs else float("nan")})
    return pd.DataFrame(rows)


def fit_params(tape, choices: Sequence[str], sign: str) -> Tuple[float, float]:
    selections = [{"step": i + 1, "asset": c} for i, c in enumerate(choices)]
    return fit_map(build_trajectory(tape, selections, tape.tickers), sign=sign)


def preference_tables(tape, human, runs):
    human_params = {u: {s: fit_params(tape, h["choices"], s) for s in SIGNS}
                    for u, h in human.items()}
    user_rows, summary_rows = [], []
    for harness, block in _complete(runs).groupby("harness"):
        for sign in SIGNS:
            sim_mean: Dict[str, Tuple[float, float]] = {}
            for user, ub in block.groupby("user_id"):
                if user not in human_params:
                    continue
                fits = [fit_params(tape, c, sign) for c in ub["choices"]]
                lam, gam = float(np.mean([f[0] for f in fits])), float(np.mean([f[1] for f in fits]))
                sim_mean[user] = (lam, gam)
                hl, hg = human_params[user][sign]
                user_rows.append({"harness": harness, "sign": sign, "user_id": user,
                                  "lambda_human": hl, "gamma_human": hg,
                                  "lambda_sim": lam, "gamma_sim": gam,
                                  "param_mae": (abs(lam - hl) + abs(gam - hg)) / 2,
                                  "group_agree": float(_risk_group(hl, hg) == _risk_group(lam, gam))})
            if len(sim_mean) >= 2:
                summary_rows.append({"harness": harness, "sign": sign, **preference_fidelity(
                    {u: human_params[u][sign] for u in sim_mean}, sim_mean)})
    return pd.DataFrame(user_rows), pd.DataFrame(summary_rows), human_params


def diversity_table(human, runs) -> pd.DataFrame:
    rows = []
    human_by_user = {u: h["choices"] for u, h in human.items()}
    for (harness, run_idx), block in _complete(runs).groupby(["harness", "run_idx"]):
        sim_by_user = {r.user_id: r.choices for r in block.itertuples() if r.user_id in human}
        shared = {u: human_by_user[u] for u in sim_by_user}
        rows.append({"harness": harness, "run_idx": run_idx,
                     **diversity_fidelity(shared, sim_by_user)})
    return pd.DataFrame(rows)


def _ranks_by_step(tape, human_params) -> Dict[str, Dict[int, Dict[str, List[str]]]]:
    out = {}
    for user, params in human_params.items():
        lam_c, gam_c = params["constrained"]
        lam_f, gam_f = params["free"]
        out[user] = {}
        for step in range(1, tape.n_steps + 1):
            v = build_reference_views(tape.snapshot(step), tape.tickers, lam_c, gam_c, lam_f, gam_f)
            out[user][step] = {"utility": v.utility_rank, "momentum": v.momentum_rank,
                               "safety": v.safety_rank}
    return out


def bias_table(tape, human, runs, human_params) -> pd.DataFrame:
    from .rq import rq2_simulator_bias

    ranks = _ranks_by_step(tape, human_params)
    human_choices = {u: h["choices"] for u, h in human.items()}
    frames = []
    for run_idx, block in _complete(runs).groupby("run_idx"):
        sim = {}
        for r in block.itertuples():
            sim.setdefault(r.harness, {})[r.user_id] = r.choices
        frame = rq2_simulator_bias(human_choices, sim, ranks)["systematic_bias"]
        frame.insert(1, "run_idx", run_idx)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def baselines(human) -> pd.DataFrame:
    persist = [np.mean([a == b for a, b in zip(h["choices"][1:], h["choices"][:-1])])
               for h in human.values()]
    return pd.DataFrame([
        {"reference": "random choice", "choice_accuracy": 0.1},
        {"reference": "human repeats own previous choice (steps 2-23)",
         "choice_accuracy": float(np.mean(persist))},
    ])


def _ci(frame: pd.DataFrame, column: str) -> Tuple[float, float, float]:
    block = frame.dropna(subset=[column])
    if block.empty:
        return (float("nan"),) * 3
    return clustered_bootstrap_ci(block[column].to_numpy(), block["user_id"].to_numpy(),
                                  n_boot=2000, seed=0)


def main_table(user_frame, pref_user, diversity, consistency, runs) -> pd.DataFrame:
    rows = []
    for harness, block in user_frame.groupby("harness"):
        row: Dict[str, Any] = {"harness": harness}
        for col in ("choice_accuracy", "js_divergence", "switch_rate_gap", "dtw_distance",
                    "loss_switch_gap"):
            row[col], row[f"{col}_lo"], row[f"{col}_hi"] = _ci(block, col)
        pref = pref_user[(pref_user.harness == harness) & (pref_user.sign == "free")]
        row["param_mae_free"], row["param_mae_free_lo"], row["param_mae_free_hi"] = _ci(pref, "param_mae")
        div = diversity[diversity.harness == harness]
        row["diversity_ratio"] = float(div["variance_ratio"].mean()) if len(div) else float("nan")
        row["entropy_gap"] = float(div["entropy_gap"].mean()) if len(div) else float("nan")
        cons = consistency[consistency.harness == harness]
        row["self_consistency"] = float(cons["self_consistency"].mean()) if len(cons) else float("nan")
        row["n_users"] = int(block["user_id"].nunique())
        row["n_complete_runs"] = int(((runs.harness == harness) & (runs.status == "complete")).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_tests(user_frame, metrics=("choice_accuracy", "js_divergence",
                                        "switch_rate_gap")) -> pd.DataFrame:
    rows = []
    harnesses = sorted(user_frame["harness"].unique())
    for metric in metrics:
        block_rows = []
        for a, b in combinations(harnesses, 2):
            fa = user_frame[user_frame.harness == a].set_index("user_id")[metric]
            fb = user_frame[user_frame.harness == b].set_index("user_id")[metric]
            shared = sorted(set(fa.dropna().index) & set(fb.dropna().index))
            if len(shared) < 2:
                continue
            diff, p = paired_permutation_test(fa.loc[shared].to_numpy(), fb.loc[shared].to_numpy(),
                                              shared, n_perm=10000, seed=0)
            block_rows.append({"metric": metric, "a": a, "b": b, "diff": diff, "p": p,
                               "n_users": len(shared)})
        if block_rows:
            _, q = benjamini_hochberg([r["p"] for r in block_rows])
            for r, qv in zip(block_rows, q):
                r["q_bh"] = float(qv)
            rows += block_rows
    return pd.DataFrame(rows)


def covariates(tape, human, human_params, encoded: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for user, params in human_params.items():
        index = int(user.split("_")[1])
        experience = float(encoded.loc[index, "investment_experience"]) if index in encoded.index else float("nan")
        lam_c, gam_c = params["constrained"]
        agree = np.mean([
            build_reference_views(tape.snapshot(s + 1), tape.tickers, lam_c, gam_c,
                                  *params["free"]).utility_rank[0] == c
            for s, c in enumerate(human[user]["choices"])])
        rows.append({"user": user, "risk_group": _risk_group(*params["free"]),
                     "experience_level": "experienced" if experience >= 0.6 else "less_experienced",
                     "agrees_with_utility_rate": float(agree)})
    frame = pd.DataFrame(rows)
    median = frame["agrees_with_utility_rate"].median()
    frame["agrees_with_utility"] = np.where(frame["agrees_with_utility_rate"] >= median, "high", "low")
    return frame


def run_rq2(tape, participants, sim_root, encoded: Optional[pd.DataFrame] = None
            ) -> Dict[str, pd.DataFrame]:
    from .simulator_bias import stratified_fidelity

    human = human_from_participants(participants)
    runs = load_sim_runs(sim_root)
    retention = (runs.groupby(["harness", "status"]).size().rename("n").reset_index()
                 if len(runs) else pd.DataFrame(columns=["harness", "status", "n"]))
    per_run = run_metrics(human, runs)
    user_frame = per_user(per_run)
    pref_user, pref_summary, human_params = preference_tables(tape, human, runs)
    diversity = diversity_table(human, runs)
    consistency = self_consistency(runs)
    tables = {
        "main": main_table(user_frame, pref_user, diversity, consistency, runs),
        "retention": retention, "per_run": per_run, "per_user": user_frame,
        "preference": pref_summary, "preference_by_user": pref_user,
        "diversity": diversity, "bias": bias_table(tape, human, runs, human_params),
        "baselines": baselines(human), "self_consistency": consistency,
        "pairwise": pairwise_tests(user_frame),
    }
    if encoded is not None:
        cov = covariates(tape, human, human_params, encoded)
        strat = []
        for harness, block in user_frame.groupby("harness"):
            f = block.rename(columns={"user_id": "user"})[["user", "choice_accuracy"]]
            s = stratified_fidelity(f, cov, metric="choice_accuracy",
                                    strata=("risk_group", "experience_level", "agrees_with_utility"))
            s.insert(0, "harness", harness)
            strat.append(s)
        tables["stratified"] = pd.concat(strat, ignore_index=True) if strat else pd.DataFrame()
    return tables
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_rq2.py -v`
Expected: PASS。如果 `build_tape_from_raw_json` 对合成文件的 ticker 解析不同（例如要求其他后缀），就按 `common/market.py:75` 的实际约定调整 `_tape` 中的键名，不要修改 `market.py`。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/analysis/rq2.py tests/test_rq2.py
git commit -m "feat(analysis): RQ2 fidelity tables from simulated episodes

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: 语言依据（次要指标）

**Files:**
- Create: `src/conv_finre_plus/analysis/rq2_language.py`
- Test: `tests/test_rq2_language.py`

**Interfaces:**
- Consumes: `PlatformMarket`、`START_DAY`（Task 1）；`load_sim_runs`（Task 10）
- Produces：
  - `extract_claims(reason: str) -> List[Tuple[int, float]]`，元素为 (ticker 编号, 百分数)
  - `candidate_values(market, asset, window_len) -> List[float]`，单位为百分数
  - `claim_supported(value, candidates, tol_pp=0.3, tol_rel=0.1) -> bool`
  - `numeric_grounding(market, runs) -> pd.DataFrame`，每个 run 一行：n_claims、n_supported、unsupported_rate
  - `JUDGE_PROMPT: str`
  - `parse_score(text) -> Optional[int]`
  - `judge_profile_consistency(persona_text, reasons, complete) -> Optional[int]`
  - `deepseek_complete(model="deepseek-v4-flash") -> Callable[[str], str]`
  - `profile_consistency(runs, personas: Dict[str, str], complete) -> pd.DataFrame`

- [ ] **Step 1: 写失败测试** `tests/test_rq2_language.py`

```python
import pandas as pd

from conv_finre_plus.analysis.rq2_language import (
    candidate_values, claim_supported, extract_claims, judge_profile_consistency,
    numeric_grounding, parse_score, profile_consistency)
from sim_fixtures import make_market


def test_extract_claims():
    text = "Ticker 3 rose 2.5% over the week while Ticker 10 fell -1.2%; Ticker 4 looks calm."
    assert extract_claims(text) == [(3, 2.5), (10, -1.2)]


def test_candidates_and_support():
    market = make_market()
    vals = candidate_values(market, "A0", window_len=7)
    last_day = (market.close("A0", 6) / market.close("A0", 5) - 1) * 100
    assert any(abs(v - last_day) < 1e-9 for v in vals)
    assert claim_supported(last_day + 0.2, vals)
    assert not claim_supported(last_day + 50, vals)


def test_numeric_grounding():
    market = make_market()
    cum = (market.close("A1", 6) / market.close("A1", 0) - 1) * 100
    runs = pd.DataFrame([{"harness": "h", "user_id": "User_0", "run_idx": 0,
                          "status": "complete", "choices": ["A1"], "rets": [0.0],
                          "reasons": [f"Ticker 2 is up {cum:.1f}% and Ticker 1 is up 90%"]}])
    out = numeric_grounding(market, runs).iloc[0]
    assert out["n_claims"] == 2 and out["n_supported"] == 1 and out["unsupported_rate"] == 0.5


def test_judge():
    assert parse_score("Reasoning...\nSCORE: 4") == 4
    assert parse_score("no score") is None
    seen = []

    def complete(prompt):
        seen.append(prompt)
        return "SCORE: 5"
    assert judge_profile_consistency("- Age?: 25-34", ["a", "b"], complete) == 5
    assert "- Age?: 25-34" in seen[0] and "1. a" in seen[0]
    runs = pd.DataFrame([{"harness": "h", "user_id": "User_0", "run_idx": 0,
                          "status": "complete", "choices": ["A0"], "rets": [0.0],
                          "reasons": ["a"]}])
    frame = profile_consistency(runs, {"User_0": "- Age?: 25-34"}, complete)
    assert frame.iloc[0]["profile_consistency"] == 5
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_rq2_language.py -v`
Expected: FAIL。

- [ ] **Step 3: 实现** `src/conv_finre_plus/analysis/rq2_language.py`

```python
"""Language grounding of the simulators' reasons (spec §5, secondary).

Numbers are checked against what the platform showed at that step; whether a
reason fits the person is judged by a separate model on a fixed scale.
"""
from __future__ import annotations

import os
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from ..simulation.platform_data import START_DAY, PlatformMarket

_CLAIM = re.compile(r"Ticker\s*(\d{1,2})\b[^.;\n]{0,60}?([+-]?\d+(?:\.\d+)?)\s*%", re.IGNORECASE)


def extract_claims(reason: str) -> List[Tuple[int, float]]:
    return [(int(k), float(v)) for k, v in _CLAIM.findall(reason or "")]


def candidate_values(market: PlatformMarket, asset: str, window_len: int) -> List[float]:
    """Percent changes a reader of the platform could have meant."""
    t = window_len - 1
    close = [market.close(asset, d) for d in range(window_len)]
    values = [(close[t] / close[0] - 1) * 100]
    for back in range(1, min(7, t) + 1):
        values.append((close[t] / close[t - back] - 1) * 100)
    bars = market.bars[asset][t]
    values.append((bars[-1] / bars[0] - 1) * 100)
    return values


def claim_supported(value: float, candidates: Sequence[float], tol_pp: float = 0.3,
                    tol_rel: float = 0.1) -> bool:
    for c in candidates:
        for v in (value, -abs(value), abs(value)):
            if abs(v - c) <= max(tol_pp, tol_rel * abs(c)):
                return True
    return False


def numeric_grounding(market: PlatformMarket, runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in runs[runs["status"] == "complete"].itertuples():
        n = ok = 0
        for step, reason in enumerate(r.reasons, start=1):
            window_len = START_DAY + step - 1
            for k, value in extract_claims(reason):
                if not 1 <= k <= len(market.assets):
                    n += 1
                    continue
                n += 1
                ok += claim_supported(value, candidate_values(market, market.assets[k - 1], window_len))
        rows.append({"harness": r.harness, "user_id": r.user_id, "run_idx": r.run_idx,
                     "n_claims": n, "n_supported": ok,
                     "unsupported_rate": (n - ok) / n if n else float("nan")})
    return pd.DataFrame(rows)


JUDGE_PROMPT = """\
You are assessing whether an investor's stated reasons fit who they are.

Investor profile (their own questionnaire answers):
{persona}

The reasons this investor gave for each of their stock choices, in order:
{reasons}

On a scale of 1 to 5, how consistent are these reasons with the profile?
1 = clearly contradicts the profile (e.g. a very cautious person chasing the
most volatile stock), 3 = neither consistent nor inconsistent, 5 = clearly
consistent throughout. Think briefly, then end with a line "SCORE: <1-5>".
"""


def parse_score(text: str) -> Optional[int]:
    match = re.search(r"SCORE:\s*([1-5])", text or "")
    return int(match.group(1)) if match else None


def judge_profile_consistency(persona_text: str, reasons: Sequence[str],
                              complete: Callable[[str], str]) -> Optional[int]:
    listing = "\n".join(f"{i}. {r}" for i, r in enumerate(reasons, start=1))
    return parse_score(complete(JUDGE_PROMPT.format(persona=persona_text, reasons=listing)))


def deepseek_complete(model: str = "deepseek-v4-flash") -> Callable[[str], str]:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url="https://api.deepseek.com")

    def complete(prompt: str) -> str:
        reply = client.chat.completions.create(
            model=model, temperature=0, messages=[{"role": "user", "content": prompt}])
        return reply.choices[0].message.content or ""
    return complete


def profile_consistency(runs: pd.DataFrame, personas: Dict[str, str],
                        complete: Callable[[str], str]) -> pd.DataFrame:
    rows = []
    for r in runs[runs["status"] == "complete"].itertuples():
        if r.user_id not in personas:
            continue
        rows.append({"harness": r.harness, "user_id": r.user_id, "run_idx": r.run_idx,
                     "profile_consistency": judge_profile_consistency(
                         personas[r.user_id], r.reasons, complete)})
    return pd.DataFrame(rows)
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_rq2_language.py -v`
Expected: PASS。

- [ ] **Step 5: 提交**

```bash
git add src/conv_finre_plus/analysis/rq2_language.py tests/test_rq2_language.py
git commit -m "feat(analysis): numeric grounding and judged profile consistency of simulator reasons

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: 注册到分析 runner

**Files:**
- Modify: `src/conv_finre_plus/common/config.py`（`AnalysisRunConfig` 新增三个字段）
- Modify: `src/conv_finre_plus/analysis/runner.py`（`KNOWN_RQS` 与 rq2 分支）
- Create: `configs/analysis/rq2.yaml`
- Test: `tests/test_analysis_runner.py`（追加）

**Interfaces:**
- Consumes: `run_rq2`（Task 10）；`numeric_grounding`、`profile_consistency`、`deepseek_complete`（Task 11）；`load_participants`、`load_platform_market`（Task 1）
- Produces：
  - `AnalysisRunConfig` 的新字段：
    - `simulation_root: Optional[str] = None`
    - `platform_market_path: Optional[str] = None`
    - `rq2_judge: bool = False`
  - `KNOWN_RQS` 中加入 `"rq2"`
  - 输出表：`tables/rq2_<name>.csv`

- [ ] **Step 1: 写失败测试**，追加到 `tests/test_analysis_runner.py`

```python
def test_rq2_requires_simulation_root(tmp_path):
    import pytest
    from conv_finre_plus.analysis.runner import KNOWN_RQS, AnalysisRunner
    from conv_finre_plus.common.config import AnalysisRunConfig

    assert "rq2" in KNOWN_RQS
    cfg = AnalysisRunConfig(run_name="r", output_dir=str(tmp_path), market_json_path="m",
                            trajectories_dir="t", questionnaire_path="q", rqs=["rq2"])
    with pytest.raises(ValueError, match="simulation_root"):
        AnalysisRunner(cfg).run()
```

- [ ] **Step 2: 运行，确认失败**

Run: `PYTHONPATH=src $PY -m pytest tests/test_analysis_runner.py::test_rq2_requires_simulation_root -v`
Expected: FAIL（`"rq2" in KNOWN_RQS` 断言失败）。

- [ ] **Step 3: 实现**

在 `common/config.py` 的 `AnalysisRunConfig` 中，紧接 `max_steps: int = 23` 之后加入：
```python
    # RQ2: simulated episodes and the platform market they were run on.
    simulation_root: Optional[str] = None
    platform_market_path: Optional[str] = None
    rq2_judge: bool = False
```

在 `analysis/runner.py` 中：
- 把 `KNOWN_RQS = ("rq1", "rq4", "rq5", "signal_dependence")` 改为 `KNOWN_RQS = ("rq1", "rq2", "rq4", "rq5", "signal_dependence")`。
- 在 `if "rq4" in cfg.rqs:` 之前插入下面这个分支：

```python
        if "rq2" in cfg.rqs:
            if not cfg.simulation_root:
                raise ValueError("rq2 needs simulation_root (the episodes directory)")
            from ..common.questionnaire import encode_risk_features, load_questionnaire
            from ..simulation.participants import load_participants
            from .rq2 import load_sim_runs, run_rq2

            tape = build_tape_from_raw_json(cfg.market_json_path, n_steps=cfg.max_steps)
            people = load_participants(cfg.questionnaire_path, cfg.trajectories_dir)
            encoded = encode_risk_features(load_questionnaire(cfg.questionnaire_path))
            tables = run_rq2(tape, people, cfg.simulation_root, encoded=encoded)
            if cfg.platform_market_path:
                from ..simulation.platform_data import load_platform_market
                from .rq2_language import numeric_grounding

                runs = load_sim_runs(cfg.simulation_root)
                tables["numeric_grounding"] = numeric_grounding(
                    load_platform_market(cfg.platform_market_path), runs)
                if cfg.rq2_judge:
                    from .rq2_language import deepseek_complete, profile_consistency

                    personas = {p.user_id: "\n".join(f"- {q}: {a}" for q, a in p.persona)
                                for p in people}
                    tables["profile_consistency"] = profile_consistency(
                        runs, personas, deepseek_complete())
            for name, frame in tables.items():
                emit_table(frame, f"rq2_{name}", f"RQ2 {name.replace('_', ' ')}")
            report += ["## RQ2 agentic-user fidelity", ""]
            for row in tables["main"].itertuples():
                report.append(
                    f"- {row.harness}: choice accuracy {row.choice_accuracy:.3f} "
                    f"[{row.choice_accuracy_lo:.3f}, {row.choice_accuracy_hi:.3f}], "
                    f"JSD {row.js_divergence:.3f}, parameter MAE {row.param_mae_free:.3f}, "
                    f"switching gap {row.switch_rate_gap:.3f}, "
                    f"diversity ratio {row.diversity_ratio:.2f} "
                    f"({row.n_users} users, {row.n_complete_runs} runs)")
            report.append("")
```

`configs/analysis/rq2.yaml`：
```yaml
run_name: rq2_agentic_users
output_dir: results
market_json_path: data/market/multi_assets_20251017.json      # same estimator inputs as RQ1
platform_market_path: data/market/multi_intradays_20251021.json
trajectories_dir: data/trajectories
questionnaire_path: data/questionnaires/IR Stock Questionaires (Responses)_new.xlsx
simulation_root: outputs/cfp_sim
rqs: [rq2]
rq2_judge: true
seed: 0
```

- [ ] **Step 4: 运行，确认通过**

Run: `PYTHONPATH=src $PY -m pytest tests/test_analysis_runner.py tests/test_rq2.py tests/test_rq2_language.py -v`
Expected: PASS。

- [ ] **Step 5: 全量回归**

Run: `PYTHONPATH=src $PY -m pytest tests -q`
Expected: 只有新增的测试多出来，其余与改动前一致（改动前为 723 passed / 17 skipped 左右），没有新的失败。

- [ ] **Step 6: 提交**

```bash
git add src/conv_finre_plus/common/config.py src/conv_finre_plus/analysis/runner.py \
        configs/analysis/rq2.yaml tests/test_analysis_runner.py
git commit -m "feat(analysis): run RQ2 from the analysis config

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 13: 安装并实测四个 harness（需要用户配合 Codex 登录）

这个任务不走 TDD，是运维检查清单。每个 harness 都要用"单 episode 冒烟测试"验证能完成 23 步。实测得到的参数写回 `configs/simulation/harnesses.yaml` 和设计文档 §7。

**Files:**
- Modify: `configs/simulation/harnesses.yaml`
- Modify: `docs/superpowers/specs/2026-09-29-rq2-agentic-users-design.md`（§7）
- Create: `docs/simulation.md`（运行说明）

- [ ] **Step 1: Node 与 Codex**

```bash
module load nodejs/20.13.1-GCCcore-13.3.0 && node --version && codex --version
```
请用户在会话里执行 `! module load nodejs/20.13.1-GCCcore-13.3.0 && codex login`，登录 ChatGPT 订阅。然后检查 `codex exec --help`：
- 确认 `--json`、`--sandbox`、`-C`、`resume` 的实际写法；
- 确认只读沙箱下能否连接 Unix socket。

如果连不上，改用 `--sandbox workspace-write`，并在 yaml 里注明原因。

- [ ] **Step 2: DeepSeek Harness**

```bash
module load nodejs/20.13.1-GCCcore-13.3.0
npm install -g @deepseek-ai/dsh@0.2.0-rc.2 && dsh --version
dsh --dump-default-config --profile headless | head -80
```
从配置里找出 DeepSeek 的 key、模型和工具限制怎么设置，把模型设为 deepseek-v4-flash；确认 headless 模式有没有续跑。安装失败时再试 Python 版 `pip install deepseek-harness-cli`。

- [ ] **Step 3: OpenClaw**

```bash
npm install -g openclaw && openclaw --version
openclaw onboard --non-interactive --accept-risk --skip-health --mode local \
  --auth-choice gemini-api-key --gemini-api-key "$GEMINI_API_KEY"
openclaw agent --local --agent cfp-smoke --message "Reply with OK"
```
这一步要确认四件事：Gemini 的具体型号、`--agent` 是否需要事先创建、会话怎么续跑、工具怎么限制。

- [ ] **Step 4: 逐个 harness 冒烟测试**

对每个 harness 运行：
```bash
bash scripts/run_simulation.sh --harness <name> --users User_0 --runs 1
```
Expected：
- `outputs/cfp_sim/<name>/User_0/run_0/episode_meta.json` 的 `status` 为 `complete`；
- `trajectory.json` 有 23 条选择，每条都带 reason；
- `audit.violations` 为空。

失败时读 `transcript/call_*.stderr`，修改 yaml 后重跑。重跑前先删除该 episode 目录。

- [ ] **Step 5: 写 `docs/simulation.md`**

内容包括：安装步骤（上面实测过的命令）、Codex 登录、试点和全量命令、断点续跑的方式、发布命令 `PYTHONPATH=src python -m conv_finre_plus.simulation.publish --dry-run`、分析命令 `PYTHONPATH=src python -m conv_finre_plus.analysis.cli --config configs/analysis/rq2.yaml`（入口以 `analysis/cli.py` 的实际参数为准）。**不写任何绝对的个人路径。**

- [ ] **Step 6: 回写并提交**

- 把设计文档 §7 的每个"待实测项"改成实测结论。
- 删掉冒烟测试产生的 episode 目录，避免混入正式数据。

```bash
git add configs/simulation/harnesses.yaml docs/simulation.md docs/superpowers/specs/2026-09-29-rq2-agentic-users-design.md
git commit -m "docs(sim): verified harness invocations and a runbook

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 14: 试点（8 个 episode）→ 向用户汇报并等待确认

- [ ] **Step 1: 运行试点**

```bash
bash scripts/run_simulation.sh --pilot
```
试点是 4 个 harness × User_0、User_1 × run 0。

- [ ] **Step 2: 汇总**

对每个 episode 汇总：状态、调用次数、续跑次数、reset 次数、总耗时、审计 warnings 和 violations。另外抽读 2 份 transcript，检查三件事：
- agent 是否真的看了走势；
- 理由是否像这个人；
- 有没有越界行为。

- [ ] **Step 3: 估算全量规模**

根据单个 episode 的平均耗时和订阅额度消耗（从 harness 输出或账号页面看），估算全量 504 个 episode 需要多少时间，以及可能遇到多少限流。

- [ ] **Step 4: 向用户汇报（中文），STOP**

在用户确认之前，**不得**启动全量运行。

---

### Task 15: 全量运行、上传、分析与报告（用户确认后）

- [ ] **Step 1: 提交全量运行**

```bash
sbatch scripts/run_simulation.sh
```
可以按 harness 分开提交：`sbatch scripts/run_simulation.sh --harness claude_code` 等。

- [ ] **Step 2: 监控并补跑**

用 `squeue`、`logs/cfp-sim-*.out` 和 `find outputs/cfp_sim -name episode_meta.json | xargs grep -l '"failed"\|"audit_flag"\|"rate_limited"'` 监控进度和问题。

- `failed` 和 `rate_limited` 的 episode：直接重新提交，已完成的会被跳过，未完成的从已有状态继续。
- `audit_flag` 的 episode：人工看过 transcript 后，删除该 episode 目录再重跑；如果确认是误报，就在报告里说明。

- [ ] **Step 3: 发布**

```bash
PYTHONPATH=src $PY -m conv_finre_plus.simulation.publish --dry-run
PYTHONPATH=src $PY -m conv_finre_plus.simulation.publish
```
Expected：dry-run 通过真名检查后再真正上传，上传到私有仓库 `YanAdjeNole/conv-finre-plus-simulations`。

- [ ] **Step 4: 分析**

运行 `configs/analysis/rq2.yaml`，并核对以下几点：
- 主表每个 harness 都有 42 位用户；
- `retention` 表中剔除和失败的数量合理；
- 随机基线和持续性基线已给出。

- [ ] **Step 5: 更新报告**

把 RQ2 写进 `results/paper_2026-09-26/report.html`（或新日期的目录）和写作说明（本地 `WRITING_GUIDE.md` 及 Claude Doc），然后用中文向用户汇报。
