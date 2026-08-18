## 阶段一：Conv-FinRe+ 生成层

实现 `docs/superpowers/specs/2026-08-18-conv-finre-plus-design.md` 的第一阶段，按 `docs/superpowers/plans/2026-08-18-conv-finre-plus-phase1-generation.md` 的 15 个 task 执行。

新增 `conv_finre_plus` 包的 `common/` 底座与 `generation/` 生成层。既有 `multi_llm_finre` 保持可用，未做破坏性改动。

### 主要内容

**`common/`** — canonical conversation schema、market tape 构建、效用族（primary / vol / cvar_semivar）、λ/γ 估计（4 协议 × 2 符号设定）、五视图参考排序、问卷序数编码与 LOO ridge 先验、内容寻址缓存。

**`generation/`** — 代码层强制的 role evidence 白名单、五角色多智能体管线（含 critic/coordinator 重生成循环）、单智能体配对臂、agentic CLI provider、agentic user 模拟器（Task B）、旧格式适配器、runner 与 CLI。

### 与 proposal 的对应

- §3.2 realization / simulation 两种模式严格分离，每步用 `choice_source` 标记
- §3.4 五视图：`y_user` / `y_util`（λ,γ≥0）/ `y_revealed`（符号自由）/ `y_mom` / `y_safe`
- §4.4 / Table 1 五角色管线，allowed evidence 在代码层做白名单，不依赖 prompt 自觉
- §5.3 单智能体配对臂消费完全相同的 evidence bundle
- §4.3 harness 版本、配置、时间戳记录在 provenance 中

### 前置发现（写在 spec §2）

在 10 用户实例数据上做的标定诊断，决定了两个设计选择：

1. **非负约束 λ,γ ≥ 0 导致半数用户标签退化。** 5/10 用户的无正则 MLE 精确落在 (0,0)，`y_util` 与 `y_mom` 完全重合。正则强度（0 → 0.1）对此毫无影响 —— 原因是符号约束，不是惩罚项。
2. **松开符号约束后退化归零。** 跨用户 Kendall τ 从 0.906 降到 0.421，"自己的参数最拟合自己的轨迹" 从 6/10 升到 10/10。因此保留两个视图并列。

### 验证

- **146 个测试全绿**
- **回归对齐门禁**：market tape 数值、Yan Wang 的 (λ, γ) = (0.2282, 0.1330) 与 hit rate 0.5652、三个参考排序，均与既有 `evaluation/conv_finre_eval_10users.jsonl` 逐条一致
- 两条生成臂各产出 10 用户 × 23 步的 canonical conversation
- 泄露审计：全部 user-facing 文本中 9 个禁用词命中数为 0
- 旧 `multi_llm_finre` CLI 回归通过

### 安全

- API key 从 `run_real.sh` 迁到 gitignored 的 `.env`；`multi_llm_finre/env.py` 负责加载
- 修复 `AgenticCLIProvider` 的可用性探测：`codex` 在本机 PATH 上但缺 `node`，原实现会误报可用并在长跑中途才失败
- **未包含** `data/`（含参与者真实姓名与问卷回答）与 `proposal/`，需要发布时请单独确认

### 尚未实现（后续阶段）

- 阶段二：数据集层（条件矩阵 → lm-evaluation-harness jsonl）
- 阶段三：分析层（RQ1–RQ6、统计推断、图表）
- `common/regimes.py` 自动切窗：待长历史行情数据到位

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_0114c4j95cVmbRL7XrRQaG7M
