## Conv-FinRe+ 阶段一（生成层）+ 阶段二（数据集层）

实现 `docs/superpowers/specs/2026-08-18-conv-finre-plus-design.md`，按两份计划执行：

- `docs/superpowers/plans/2026-08-18-conv-finre-plus-phase1-generation.md`（15 tasks）
- `docs/superpowers/plans/2026-08-18-conv-finre-plus-phase2-datasets.md`（8 tasks）

新增 `conv_finre_plus` 包的 `common/` / `generation/` / `datasets/` 三层。既有 `multi_llm_finre` 保持可用，无破坏性改动。

### 阶段一：生成层

**`common/`** — canonical conversation schema、market tape、效用族（primary / vol / cvar_semivar）、λ/γ 估计（4 协议 × 2 符号）、五视图参考排序、问卷序数编码与 LOO ridge 先验、内容寻址缓存。

**`generation/`** — 代码层强制的 role evidence 白名单、五角色多智能体管线（含 critic/coordinator 重生成循环）、单智能体配对臂、agentic CLI provider、agentic user 模拟器（Task B）、旧格式适配器、runner 与 CLI。

### 阶段二：数据集层

**`datasets/`** — 八维条件矩阵（baseline + sweep，不做盲目笛卡尔积）、Table 4 的 8 种 history 变换、§5.9 的 6 个配对反事实干预、按条件重估的标签（含 questionnaire-ordinal 非反向优化基线）、5 类泄露硬门禁、指令渲染、runner 与 CLI。

产出 jsonl 直接喂 lm-evaluation-harness，schema 与既有 `evaluation/conv_finre_eval_10users.jsonl` 完全向后兼容，只做加法。

### 与 proposal 的对应

- §3.2 realization / simulation 两种模式严格分离，每步用 `choice_source` 标记
- §3.4 五视图：`y_user` / `y_util`（λ,γ≥0）/ `y_revealed`（符号自由）/ `y_mom` / `y_safe`
- §4.4 / Table 1 五角色管线，allowed evidence 在代码层做白名单，不依赖 prompt 自觉
- §5.3 / §5.7 单智能体配对臂消费完全相同的 evidence bundle
- Table 4 的 8 种 history 消融
- §5.9 反事实偏好干预，含预期方向
- §5.13 四种效用模型

### 前置发现（写在 spec §2）

在 10 用户实例数据上做的标定诊断，决定了两个设计选择：

1. **非负约束 λ,γ ≥ 0 导致半数用户标签退化。** 5/10 用户的无正则 MLE 精确落在 (0,0)，`y_util` 与 `y_mom` 完全重合。正则强度（0 → 0.1）对此毫无影响 —— 原因是符号约束，不是惩罚项。
2. **松开符号约束后退化归零。** 跨用户 Kendall τ 从 0.906 降到 0.421，"自己的参数最拟合自己的轨迹" 从 6/10 升到 10/10。因此保留两个视图并列。

### 验证

- **259 个测试全绿**
- **回归对齐门禁（阶段二核心）**：`legacy_parity` 条件产出的 230 条记录，在 `id` / `step` / `date` / `messages` / 四个 rank 标签 / `user_choice` 上与既有 `evaluation/conv_finre_eval_10users.jsonl` **逐条完全一致**
- **渲染对齐门禁**：panel 消息与 snapshot 块与发布文件逐字匹配
- **标定对齐门禁**：Yan Wang 的 (λ, γ) = (0.2282, 0.1330)、hit rate 0.5652、三个参考排序
- 两条生成臂各产出 10 用户 × 23 步的 canonical conversation
- 8 个 history condition 各 230 条记录、**0 泄露违规**
- 控制设计验证：`full` / `shuffled` / `wrong_user` 的 prompt 长度完全相同（17128 字符），`shuffled` 与 `full` 消息多重集相同但顺序不同，三者标签一致 —— 消融只变上下文，不引入长度混杂
- 泄露审计：生成文本中 9 个禁用词命中数为 0
- 旧 `multi_llm_finre` CLI 回归通过

### 安全

- API key 从 `run_real.sh` 迁到 gitignored 的 `.env`；`multi_llm_finre/env.py` 负责加载
- 修复 `AgenticCLIProvider` 的可用性探测：`codex` 在本机 PATH 上但缺 `node`，原实现会误报可用并在长跑中途才失败
- 修复 `wrong_user` 泄露检查：原本比对股票代码，10 个候选下必然误报；改为比对消息文本与 donor id
- **未包含** `data/`（含参与者真实姓名与问卷回答）与 `proposal/`，需要发布时请单独确认

### 尚未实现

- 阶段三：分析层（RQ1–RQ6、统计推断、图表、盲评标注包）
- `common/regimes.py` 自动切窗：`regime` 维度目前只有 `base`，待长历史行情数据
- `user_source` 的四个 agentic 取值：待 `openclaw` / `deepseek_harness` 安装（`codex` 需装 Node）。harness 命令行已可在 YAML 中声明，装完无需改代码

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_0114c4j95cVmbRL7XrRQaG7M
