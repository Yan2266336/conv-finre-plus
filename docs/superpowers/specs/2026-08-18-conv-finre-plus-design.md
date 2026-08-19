# Conv-FinRe+ 工程设计文档

日期：2026-08-18
对应 proposal：`proposal/Conv-FinRe_TOIS_Manuscript_Draft_Revised.docx`
状态：已定稿（2026-08-18 用户确认全部开放问题）

---

## 0. 范围

本工程**只负责构造数据与分析结果**，不负责评估 LLM recommender —— 模型推理在 `lm-evaluation-harness` 中完成。

三项交付：

1. **生成层**：完善 multi-LLM-agent 的 conversation 生成
2. **数据集层**：由生成的对话构造不同实验设置的评测数据集（jsonl，喂给 harness）
3. **分析层**：读 harness 的输出，产出 proposal RQ1–RQ6 的全部实验分析

现阶段用 `data/` 下 10 个用户的实例数据打通全部代码路径；后续用户提供完整 50 人数据时，直接换 config 即可跑出全部实验结果。

---

## 1. 已确认的决策

| # | 决策点 | 结论 |
|---|---|---|
| D1 | 四个 agentic harness 接入方式 | CLI subprocess provider；harness 命令行可在 YAML 中声明（2026-08-18 追加 `deepseek_harness`，共 4 个） |
| D2 | 代码组织 | 新建 `conv_finre_plus` 三层包，复用并统一 `multi_llm_finre` 底座；旧 CLI 保留可用 |
| D3 | 分析层输入口径 | 从 harness 输出的 `final_rank` 重算全部指标 |
| D4 | 交付节奏 | 全量实现，分三阶段交付（生成 → 数据集 → 分析） |
| D5 | market regime | 实现自动切窗模块，等长历史数据到位后直接出结果 |
| D6 | 对话质量验证 | 三项全要：自动检查（规则 + LLM judge）、盲评标注包导出、标注回收后的统计分析 |
| D7 | λ/γ 标定正式口径 | V2：跨截面 z-score 特征 + `0.01(λ²+γ²)` + bounds |
| D8 | 非负约束 λ,γ ≥ 0 | **两个视图都保留**：约束版 `y_util`（规范性）+ 符号自由版 `y_revealed`（描述性） |
| D9 | 识别性诊断 | 沉淀为 RQ1 的标准产出模块 |
| D10 | 早期步骤先验 | 主口径 = questionnaire 先验（LOO ridge 拟合）+ prefix 更新；L2 收缩到 0 作敏感性。见 §9-R1 |

---

## 2. 关键前置发现（10 用户实例数据）

这些发现决定了 D7/D8/D9，记录在此以便论文写作引用。诊断脚本将沉淀为 `analysis/identification.py`。

### 2.1 四个标定变体对比

| 变体 | 来源 | mean λ | sd λ | mean γ | mean hit | 顶边界用户 | 塌成 (0,0) 用户 |
|---|---|---|---|---|---|---|---|
| V1 raw 无正则 | notebook cell 15 | 118.3 | 355.0 | 21.0 | 0.209 | 9/10 | 5 |
| **V2 z-score + L2** | notebook cell 16（生产在用） | 0.126 | 0.187 | 0.039 | **0.309** | 8/10 | 5 |
| V3 raw 非对称正则 | notebook cell 17 | 0.056 | 0.167 | 0.336 | 0.265 | 9/10 | 5 |
| V4 z-score + 非对称正则 | `multi_llm_finre/market.py` | 0.126 | 0.187 | 0.038 | **0.309** | 8/10 | 5 |

- V1 在原始尺度下不可识别（var ~ 1e-5 使 λ 量纲失控），弃用。
- **V2 与 V4 数值等价**：`utility_rank` 的 Kendall τ = 0.9996，top-1 一致率 = 1.000。因此 `market.py` 的混合正则在实践中无后果，**改用 V2 不会造成已有结果的回归风险**。

### 2.2 非负约束导致一半用户的标签退化

无正则 MLE 下，5/10 用户的 `dNLL = NLL(0,0) − NLL(mle)` **精确为 0**（Lingfei Qian、Xueqing Peng、Vincent Jim Zhang、Rosie Guo、Zhuohan Xie）。即 λ 或 γ 从 0 往正方向移动只会降低似然，非负约束顶在边界。

正则强度扫描（0 → 0.1）对退化用户数、跨用户 τ、hit rate **完全无影响** —— 退化的原因是符号约束，不是惩罚项强度。

模型整体拟合弱：LR 检验仅 Yi Han 显著（p = 0.019），其余 p ≥ 0.34；4 个用户的 pseudo-R² 为负（拟合劣于均匀随机），Zhuohan Xie 达 −0.582、hit rate = 0.00。

对这 5 个退化用户，`U = μ̃`，即 **`y_util` 与 `y_mom` 完全重合** —— 直接冲击 §3.4 多视图设计的前提。

### 2.3 松开符号约束后的效果

| 指标 | λ,γ ≥ 0 | 符号自由 |
|---|---|---|
| 退化用户 | 5/10 | **0/10** |
| 跨用户 `utility_rank` 平均 Kendall τ（越低越个性化） | 0.906 | **0.421** |
| 每步跨 10 用户的不同 top-1 数 | 1.39 | **2.87** |
| 自己参数最拟合自己轨迹 | 6/10（含 4 个并列） | **10/10** |
| LR 检验显著 (p<0.05) 用户数 | 1/10 | **6/10** |
| mean hit rate | 0.309 | 0.339 |

代价：7/10 用户 γ < 0，2/10 用户 λ < 0。(λ>0, γ<0) 组合出现在 5 个用户上，语义为**"回避高波动、但偏好近期出现过回撤的标的"= 抄底行为**，LR p < 0.002，不是数值噪声。

**论文影响**：proposal §3.3 式 (5) 写的是 `arg min_{λ,γ ≥ 0}`，需要改写以容纳符号自由版；`Rational Utility` 的表述需按 §6 第一段的口径明确为描述性偏好表征。

**注意**：以上均基于 10 用户样本。50 人数据到位后需重跑，负 γ 的普遍性需重新确认。

---

## 3. 包结构

```
multi_llm_agent_finre_project/
├── src/
│   ├── multi_llm_finre/            # 原样保留，旧 CLI 不破坏
│   └── conv_finre_plus/
│       ├── common/                 # 共享底座
│       │   ├── schemas.py          # pydantic 数据契约
│       │   ├── market.py           # market tape 构建 + 指标
│       │   ├── regimes.py          # 自动切窗 bull/bear/sideways/transition
│       │   ├── utility.py          # 效用族：primary / vol / cvar_semivar / questionnaire_ordinal
│       │   ├── preference.py       # λ/γ 估计：4 协议 × 2 符号设定
│       │   ├── questionnaire.py    # 问卷解析 + LOO 先验拟合
│       │   ├── references.py       # 五视图参考排序 + per-ticker 效用值
│       │   ├── cache.py            # 内容寻址缓存
│       │   └── io.py, ids.py
│       ├── generation/             # 交付 (1)
│       │   ├── providers/
│       │   │   └── agentic_cli.py  # claude / codex / openclaw subprocess
│       │   ├── evidence.py         # allowed-evidence 白名单过滤
│       │   ├── roles.py            # 五角色
│       │   ├── advisors.py         # 3 advisor panel
│       │   ├── pipeline_multi.py   # 多智能体合成
│       │   ├── pipeline_single.py  # 单智能体配对臂
│       │   ├── user_sim.py         # Task B：agentic user 自由决策
│       │   ├── adapters.py         # 旧格式 → canonical
│       │   └── cli.py
│       ├── datasets/               # 交付 (2)
│       │   ├── conditions.py       # 条件矩阵
│       │   ├── history.py          # Table 4 的 8 种 history 变换
│       │   ├── counterfactual.py   # §5.9 配对 profile 干预
│       │   ├── builder.py          # → lm-eval-harness jsonl
│       │   ├── leakage.py          # 泄露自检
│       │   └── cli.py
│       └── analysis/               # 交付 (3)
│           ├── loaders.py          # 读 harness samples_*.jsonl
│           ├── metrics_rec.py      # 推荐质量指标
│           ├── metrics_sim.py      # Table 3 六层保真度
│           ├── metrics_dialog.py   # 语言 grounding + 泄露
│           ├── identification.py   # §2 的诊断，RQ1 标准产出
│           ├── annotation.py       # 盲评包导出 + α/ICC
│           ├── portfolio.py        # §5.14 闭环
│           ├── stats.py            # clustered bootstrap / 置换 / FDR
│           ├── rq1.py … rq6.py
│           ├── figures.py, tables.py
│           └── cli.py
├── configs/{generation,datasets,analysis}/*.yaml
├── scripts/                        # SLURM 提交模板
├── docs/superpowers/specs/
└── tests/
```

---

## 4. Canonical conversation 格式

全部生成器（多智能体、单智能体、3 个 agentic harness、以及既有 `user_conversation/*.json`）统一产出此格式；datasets 层只认它。

```jsonc
{
  "schema_version": "cfp-1",
  "user_id": "User_0",
  "user_name": "...",
  "source":     { "kind": "human|claude_code|codex|openclaw|deepseek_harness",
                  "run_idx": 0 },
  "generation": { "arch": "multi_agent|single_agent",
                  "mode": "realization|simulation",
                  "config_fingerprint": "sha256:...",
                  "harness": { "name":"claude_code", "version":"...", "model":"...",
                               "settings":{...}, "executed_at":"..." } },
  "market":     { "tape_id": "...", "regime": "base", "candidates": ["AMZN", ...] },
  "onboarding": [ { "role": "advisor|user", "content": "..." } ],
  "steps": [ {
      "step": 1, "date": "2025-08-15",
      "market_snapshot": { "AMZN": {"mu":…,"var":…,"mdd":…,"7d_ret":…,"vol":…,
                                    "current_price":…,"price_trend":[…]}, … },
      // 生成期实际使用的偏好估计，仅作 provenance。
      // datasets 层不消费它，而是按 condition 指定的协议/符号重新估计标签。
      "preference_used_in_generation": {
          "protocol": "prefix_only|questionnaire_only|informed_prior|oracle",
          "sign": "constrained|free",
          "lambda": …, "gamma": …, "n_evidence_steps": 0 },
      "advisor_panel": { "utility_advisor":  {"msg":…, "rank":[…]},
                         "momentum_advisor": {"msg":…, "rank":[…]},
                         "safety_advisor":   {"msg":…, "rank":[…]} },
      "user_turn": { "msg": "...", "choice": "AMZN",
                     "choice_source": "human_ground_truth|simulated" },
      "critic": { "violations": [...], "n_regenerations": 0 },
      "provenance": { "role_calls": [ {"role":…, "provider":…, "model":…, "evidence_hash":…} ] }
  } ]
}
```

向后兼容：`adapters.py` 负责把 `user_conversation/*_conversation_{history,select}.json` 与 `outputs/*/full_conversation.json` 转成上述格式。

---

## 5. 生成层（交付 1）

### 5.1 两种模式严格分离

proposal §3.2 末段的核心要求，现有代码未区分：

- **realization**：给定真人已发生的 action → 语言化。用于造 Task A 的评测数据。
- **simulation**：**不提供**当前及未来 action，agent 自由决策 → Task B 保真度。

每 step 打 `choice_source` 标记；datasets 层在构造 Task A 数据时拒绝 `simulated`，构造 Task B 分析时拒绝 `human_ground_truth`。混用直接报错，不做静默兜底。

### 5.2 五角色管线（Table 1）

| 角色 | allowed evidence | 职责 | 禁止 |
|---|---|---|---|
| Profile Interpreter | 结构化问卷字段 | 产出有界的 persona 线索与约束 | 编造人口学、目标或财务事实 |
| Market Narrator | 当前/过去步的可观测市场特征 | 把数值信号转成忠实语言 | 使用未来价格或隐藏效用标签 |
| User Realizer | profile + 过去/当前已观测 action | 生成与记录行为一致的用户回应 | 改变记录的 action、泄露 benchmark 参数 |
| Consistency Critic | 全部生成文本 + 源证据 | 检查事实性、时序、角色一致性、标签泄露 | 在批评时引入新内容 |
| Coordinator | 候选对话 + critic 反馈 | 定稿或重生成 | 覆盖 gold 结构化证据 |

**关键实现原则**：allowed evidence 在**代码层做白名单过滤**（`evidence.py` 构造每个角色专属的 evidence bundle），不依赖 prompt 自觉。Market Narrator 在函数签名层面就拿不到未来价格；User Realizer 拿不到 λ/γ。

Critic 输出结构化 violation 列表；Coordinator 决定 accept / 重生成，上限 K 轮（默认 2），超限则标记并保留最后一版 + violation 记录。

3 个 advisor panel 沿用现有实现。

### 5.3 single-agent 配对臂

冻结同一份 evidence bundle（profile / market / action 完全一致）+ 同一 seed，一次 LLM 调用产出整轮对话。保证 §5.7 是严格的 paired design：两臂之间唯一的差异是生成架构。

### 5.4 agentic CLI provider

subprocess 调用 `claude -p --output-format json` / `codex exec` / OpenClaw CLI。

- 记录 harness 名称、版本、底座模型、配置、工具权限、温度、执行时间戳（§4.3 可复现要求）
- 每个 participant × harness 跑 N 次独立 run（默认 3，可配）
- 超时、重试、失败降级策略；缺失的 harness 在 config 中声明后跳过并在 manifest 中标注
- 输出必须匹配共享 action schema，解析失败进重试队列

### 5.5 缓存与断点续跑

按 `(user, step, role, evidence_hash, model_fingerprint)` 做内容寻址缓存。50 用户 × 23 步 × 多条件 × 多 harness × N runs 的调用量很大，中断续跑是必需能力。

---

## 6. 数据集层（交付 2）

### 6.1 条件矩阵

每个 condition 产出一个 jsonl。

**condition 由 config 显式列举，不做盲目全笛卡尔积** —— 全积为 8×4×2×4×2×4×5×7 ≈ 71,680 个 condition，不可行。config 采用「基线 + 单维度扫描」的写法：先定义一个 baseline condition，每个实验只沿一个（或明确指定的少数几个）维度变化。例如 RQ5 固定 `user_source=human, gen_arch=multi_agent, pref_protocol=questionnaire_prior, sign=free, utility_model=primary, regime=base, counterfactual=none`，只扫 `history` 的 8 个取值。`conditions.py` 提供 `baseline()` 与 `sweep(dim, values)` 两个原语，并对展开后的 condition 数量设上限告警。

| 维度 | 取值 | 出处 | baseline |
|---|---|---|---|
| `history` | market_only / onboarding_only / recent_3 / recent_5 / full / shuffled / wrong_user / contradictory | Table 4 | `full` |
| `user_source` | human / claude_code / codex / openclaw / deepseek_harness | §4.3 | `human` |
| `gen_arch` | multi_agent / single_agent | §5.7 | `multi_agent` |
| `pref_protocol` | prefix_only / questionnaire_only / informed_prior / oracle | §3.3, §5.5 | `informed_prior`（先验来自 `prior_source`，默认 `population_loo`） |
| `sign` | constrained / free | §2.3（本文档新增） | `free` |
| `utility_model` | primary / vol / cvar_semivar / questionnaire_ordinal | §5.13 | `primary` |
| `regime` | base / bull / bear / sideways / transition | §5.12 | `base` |
| `counterfactual` | none / vol_tol± / dd_aversion± / horizon± | §5.9 | `none` |

### 6.2 输出格式

**完全向后兼容**既有 `evaluation/conv_finre_eval_10users.jsonl` 的 schema，只做加法：

```jsonc
{
  "id": "User_0_step_1", "user_id": "User_0", "step": 1, "date": "2025-08-15",
  "messages": [ … ],          // 不变
  "prompt": "…",              // 不变
  "labels": {
    "utility_rank":  [...],   // y_util   —— λ,γ ≥ 0，规范性
    "revealed_rank": [...],   // y_revealed —— 符号自由，描述性   [新增]
    "momentum_rank": [...],   // y_mom
    "safety_rank":   [...],   // y_safe   —— 用约束版参数
    "user_choice":   "AMZN",  // y_user
    "utility_scores":  {"AMZN": …, …},   // [新增] uNDCG gain / PUA / Top-K EU
    "revealed_scores": {"AMZN": …, …},   // [新增]
    "u_best": …, "u_worst": …,           // [新增] NUR
    "lambda_constrained": …, "gamma_constrained": …,   // [新增]
    "lambda_free": …,        "gamma_free": …           // [新增]
  },
  "meta": {
    "candidate_tickers": [...],          // 不变
    "condition": { …§6.1 全部维度… },     // [新增]
    "tape_id": "…", "provenance": {…}    // [新增]
  }
}
```

另出 `dataset_manifest.json`：每个 condition → 文件路径、记录数、配置指纹、生成时间。

### 6.3 泄露自检（`leakage.py`）

构造后强制运行，任一失败则该 condition 标记为 invalid：

- `wrong_user` / `shuffled` 条件下不得混入目标用户的真实历史
- `messages` 中不得出现 λ / γ / z-score / "utility rank" / "ground truth" 等泄露词
- 当前 snapshot 不得包含决策日之后的价格
- `market_only` / `onboarding_only` 条件下 post-onboarding 消息数必须为 0
- Task A 数据中 `choice_source` 必须全为 `human_ground_truth`

---

## 7. 分析层（交付 3）

从 harness 输出的 `final_rank` 重算全部指标；harness 只需吐出 `doc` + 模型输出。

### 7.1 推荐质量指标（§5.3）

- **uNDCG**：效用做跨截面 min-max 归一 → 指数增益 `2^(K·ũ) − 1`（主）；linear / rank-based 两个备选做稳健性
- **行为恢复**：MRR、HR@1、HR@3
- **EAS**：模型排序与 Utility / Momentum / Risk 三个参考排序的 Kendall τ
- **NUR**：`[U* − U(π[1])] / [U* − U_worst + ε]`
- **Pairwise Utility Accuracy**：全部资产对上的偏序正确率
- **Top-K Expected Utility**：K = 1, 3
- **Cumulative Decision Utility**：见 §7.5

主表参考视图：`y_revealed`（个性化信号强），`y_util` 并列报告。见 §9-R2。

### 7.2 模拟器保真度（Table 3 六层）

| 层 | 指标 |
|---|---|
| Outcome | choice accuracy、MRR、top-k agreement、ranking τ、动作分布的 JS 散度 |
| Preference | λ/γ 的 RMSE/MAE、Spearman、风险分组一致性、held-out 对数似然 |
| Temporal | 事件响应曲线、变点一致性、对回撤/收益的滞后响应、轨迹 DTW |
| Diversity | 选择熵、用户间方差、成对轨迹距离、persona 可分性 |
| Language | profile 忠实度、事实性、动作一致性、无据信息率、标签泄露率 |
| Benchmark | 模型排名的 Kendall/Spearman、成对胜者一致率、效应量相关 |

### 7.3 识别性诊断（`identification.py`，RQ1 标准产出）

沉淀 §2 的全部诊断，每次换数据 / 换效用定义自动重跑：

- 无正则 MLE 相对 (0,0) 的 LR 检验与 p 值
- pseudo-R² 相对均匀随机基线
- 边界命中率、退化率（塌成 (0,0) 的用户比例）
- 跨用户分离度：同 step 上跨用户的平均 Kendall τ、不同 top-1 数
- 交叉拟合矩阵：每个用户轨迹在全部用户参数下的 NLL，报告 diagonal-is-best 比例
- prefix 长度 → λ/γ 轨迹、参数变化量 ‖θ_t − θ_{t−1}‖、held-out 下一步对数似然

### 7.4 各 RQ 入口

- **RQ1**：§7.3 全部诊断 + 四种估计协议 × 两种符号设定的对比 + 问卷派生风险类别的相关与校准
- **RQ2**：§7.2 六层保真度，按风险组 / 经验水平 / regime / 人选是否与效用最优一致分层；系统性偏差检验（过度理性、过度风险厌恶、过度追涨、用户间方差压缩）；语言分数与行为保真度的相关
- **RQ3**：single vs multi 配对对比（盲评 + 自动检查 + 模型排名相关）；信息密度与泄露变化检验
- **RQ4**：§7.1 全部指标 × 模型分组
- **RQ5**：8 种 history 条件的效用对齐与行为恢复对比
- **RQ6**：`Gain(h,s,z) = τ(R_{h+s(z)}, R_50) − τ(R_h, R_50)`，h ∈ {5,10,20,30,40}，完整增强曲线
- **§5.12**：Model × Regime、Simulator × Regime 交互；各 regime 内 y_util 与 y_mom 的相关
- **§5.13**：4 种效用定义 + 2 种符号设定下主结论的稳定性

### 7.5 闭环组合（§5.14）

两个预定义的 ranking → allocation 映射：Top-1（等额增持首位）与 Rank-Weighted（固定预算按确定权重分配给前三）。全部模型与用户使用同一策略。报告累计收益、波动、最大回撤、换手率、累计用户效用。明确表述为受控后果研究，非可部署投资表现。

### 7.6 统计推断（§5.15）

- user-clustered bootstrap 置信区间（聚合指标）
- 配对置换检验（human vs simulator、single vs multi）
- BH-FDR 控制（成对模型比较族）
- rank agreement 的 bootstrap 区间
- mixed-effects `Score ~ Model + Source + Regime + History + interactions + (1|User)`：依赖 `statsmodels`，当前环境未安装，**作为可选依赖**；缺失时降级为 clustered bootstrap 并打印明确提示
- 重抽样单位为 user（跨 regime 分析时为 user-regime block），非单条对话前缀

### 7.7 对话质量与标注（§4.5，D6）

三部分全做：

1. **自动检查**：规则层查 λ / γ / z-score / rank 等泄露词、数值与 snapshot 的一致性、action 与记录的一致性；语义层用 LLM judge 打 profile 忠实度、市场事实性、无据信息率
2. **盲评包导出**：single / multi 配对对话随机抽样、匿名、打乱顺序，导出 xlsx/CSV 标注表 + 标注指南
3. **回收后分析**：Krippendorff α / ICC、配对置换检验、user-level clustered CI，并与行为保真度做相关（§5.6 末段）

### 7.8 产物

```
results/<analysis_name>/
  tables/*.csv, *.tex
  figures/*.pdf, *.png
  report.md
```

---

## 8. 环境、验证与运行

### 8.1 Python 环境

`/gpfs/radev/project/lowe/yw937/conda_env/jupyter/bin/python`（3.12.11）

已具备：pandas 3.0.2、numpy 2.4.4、scipy 1.16.1、openpyxl 3.1.5、pydantic 2.12.5、PyYAML 6.0.3、matplotlib 3.10.6、scikit-learn 1.7.1、openai 2.36.0、anthropic 0.71.0
缺失：`statsmodels`（可选依赖，见 §7.6）

### 8.2 验证策略

- 每层用 `data/` 的 10 用户 + mock provider 端到端跑通
- **回归对齐测试**：在 `oracle + full_history + human + single_agent + constrained` 条件下，新 builder 产出的 labels 必须与现有 `evaluation/conv_finre_eval_10users.jsonl` **逐条一致**，保证不破坏已跑出的实验结果
- 泄露自检作为 CI 级别的硬门禁
- 单元测试覆盖：market tape 构建、λ/γ 四协议、五视图排序、8 种 history 变换、指标计算

### 8.3 批处理

`scripts/` 提供 SLURM 提交模板，按 user 或 condition 切分并行。

---

## 9. 已决议事项（2026-08-18 用户确认）

**R1（早期先验，§1-D10）** —— **2026-08-19 修订**。

原定「questionnaire 先验（LOO ridge）+ prefix 更新」为主口径，**已废弃**。

用户指出的设计理由：问卷是自我报告，而很多人并不清楚自己真实的投资性格，填写未必准确；
Conv-FinRe 的设计初衷就是**通过实际股票选择来拟合参数**，而非依赖自述。把问卷注入先验，
等于让不可靠的自述污染标签 —— 尤其在早期步骤先验占主导时，标签几乎完全由问卷决定。

10 用户样本上的实测支持这一判断：自报风险分与行为拟合的风险厌恶 Spearman = **−0.673**
（方向相反），校准斜率 −2.41。

**现行主口径**：`informed_prior` 协议 + `prior_source = population_loo`。
先验取**其他用户行为拟合结果的留一均值**：

- 不含任何自我报告
- 不含目标用户自己的轨迹（不破坏时序因果）
- 把早期步骤从 (0,0) 退化角点上移开（`prefix_only` 在 t=1 时 10/10 用户退化，本方案 0/10）

**关于早期个性化的立场**：人群先验在 t=1 的个性化程度依然极低（跨用户 τ 0.927 vs oracle 的 0.612）。
这是**正确且应当如实呈现的** —— 在观察到任何行为之前，关于该个体本就没有信息，
用不可靠的问卷伪造个性化只会更糟。RQ1 的收敛曲线（个性化随行为证据累积而涌现）本身即是结论。

**问卷的定位**：不进入主口径，改为
1. §5.5 要求的独立效度检验（行为估计 vs 问卷类别的相关与校准，`analysis/recoverability.py`）
2. `questionnaire_only` 协议与 §5.13 Alternative 3 的非反向优化基线
3. `prior_source = questionnaire_loo` 仍保留，作为敏感性分析的一路

**R2（RQ4 主表参考视图，§7.1）**：主表用 **`y_revealed`**（符号自由，10 用户样本上跨用户 τ = 0.42），`y_util`（约束版，τ = 0.91）并列报告。两者差距本身作为发现呈现。

**R3（其余 [TBD] 默认值）**：

| 位置 | [TBD] | 定稿 |
|---|---|---|
| §5.3 | uNDCG gain 变换 | 效用跨截面 min-max 归一 → `2^(K·ũ) − 1`，K 默认 3 可配；另出 linear / rank-based 两种做稳健性 |
| §4.3 | 每个 participant × harness 的独立 run 数 | 3 |
| §4.5 | 标注样本数 / 标注者数 | 每臂 60 段对话 / 3 名标注者 |
| §4.6 | dev/eval split | 前 2 个用户作 dev（冻结 prompt 用），其余作 eval |
| §5.2 | 20 个 recommender 清单 | 不在本工程范围；analysis 层读 `configs/models.yaml` 做分组与绘图 |

## 10. 安全事项

`run_real.sh` 中明文写死了 OpenAI / Gemini / Anthropic / DeepSeek 的真实 API key，且已提交进 git 历史。**建议立即 rotate 这四个 key**，并改为从 `.env` 读取（`config.py` 已支持 `api_key_env` 与 `${VAR}` 两种方式）。本次实现不会主动改动该文件，等待用户处置。

---

## 11. 交付顺序

| 阶段 | 内容 | 完成标志 |
|---|---|---|
| 1 | 生成层：canonical schema、五角色管线、single-agent 配对臂、agentic CLI provider、缓存、adapters | 10 用户 mock 端到端跑通，产出 canonical 文件 |
| 2 | 数据集层：条件矩阵、8 种 history 变换、反事实、builder、泄露自检 | 全部 condition 产出 jsonl + manifest；回归对齐测试通过 |
| 3 | 分析层：全部指标、识别性诊断、RQ1–RQ6、统计、标注工具、图表 | 用现有 harness 输出跑出全套 RQ 结果与图表 |
