## Conv-FinRe+ 阶段一（生成层）+ 阶段二（数据集层）+ 阶段三（分析层）

实现 `docs/superpowers/specs/2026-08-18-conv-finre-plus-design.md`，按两份计划执行：

- `docs/superpowers/plans/2026-08-18-conv-finre-plus-phase1-generation.md`（15 tasks）
- `docs/superpowers/plans/2026-08-18-conv-finre-plus-phase2-datasets.md`（8 tasks）
- `docs/superpowers/plans/2026-08-19-conv-finre-plus-phase3-analysis.md`（10 tasks）

新增 `conv_finre_plus` 包的 `common/` / `generation/` / `datasets/` / `analysis/` 四层。既有 `multi_llm_finre` 保持可用，无破坏性改动。

### 阶段一：生成层

**`common/`** — canonical conversation schema、market tape、效用族（primary / vol / cvar_semivar）、λ/γ 估计（4 协议 × 2 符号）、五视图参考排序、问卷序数编码与 LOO ridge 先验、内容寻址缓存。

**`generation/`** — 代码层强制的 role evidence 白名单、五角色多智能体管线（含 critic/coordinator 重生成循环）、单智能体配对臂、agentic CLI provider、agentic user 模拟器（Task B）、旧格式适配器、runner 与 CLI。

### 阶段二：数据集层

**`datasets/`** — 八维条件矩阵（baseline + sweep，不做盲目笛卡尔积）、Table 4 的 8 种 history 变换、§5.9 的 6 个配对反事实干预、按条件重估的标签（含 questionnaire-ordinal 非反向优化基线）、5 类泄露硬门禁、指令渲染、runner 与 CLI。

产出 jsonl 直接喂 lm-evaluation-harness，schema 与既有 `evaluation/conv_finre_eval_10users.jsonl` 完全向后兼容，只做加法。

### 阶段三：分析层

**`analysis/`** — harness 输出加载与排列校验、从 `final_rank` 重算的全部推荐指标（4 种 gain 变换）、Table 3 六层模拟器保真度、RQ1 识别性诊断、对话 grounding 与泄露检查、盲评标注包与 α/ICC、闭环组合策略、Gain(h,s,z) 样本效率、user-clustered 统计推断、表格/图表产出与 RQ1–RQ6 编排入口。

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

### 分析层的验证方式（**未产出任何模型结论**）

分析代码尚未在本工程产出的数据集上运行过 —— 那需要先用阶段二的 builder 重建数据集、再重跑
lm-evaluation-harness。当前只做了两类**代码正确性**验证：

**1. 口径一致性门禁。** 用一次 2026-02-03 的归档 harness 运行（评的是 2 月发布的
`conv_finre_eval_10users.jsonl`，与本工程产出的数据集无关）做交叉验证：在 `legacy_linear` gain 下，
重算的 uNDCG 与 harness 自带字段在 1840 条记录上差值 **3.3e-16**，MRR / HR@1 / HR@3 完全相同。
这只证明重算路径写对了，**不构成任何关于模型的结论**，本 PR 也不报告该运行的模型分数。

**2. uNDCG gain 函数的判别力分析。** 这一项不涉及任何模型输出 —— 对 10 个候选做 20000 次随机置换：

| gain 函数 | 完美排序 | 随机排序均值 | 完全逆序 | 可用区间 |
|---|---|---|---|---|
| `legacy_linear`（harness 现用，已反推确认为 `n − i`） | 1.000 | **0.834** | 0.668 | 0.332 |
| `exp_k3`（主口径） | 1.000 | 0.723 | 0.521 | **0.479** |
| `exp_k6` | 1.000 | 0.645 | 0.445 | **0.555** |

随机排序在现用口径下就能拿 0.834，可用区间只有 0.332。指数 gain 把区间拉大 44%–67%。
这是 §5.3 换用更具判别力口径的定量依据，`legacy_linear` 保留为对照以便与既有数字衔接。

真正的 RQ 结果等新数据跑完后再生成。

### 验证

- **418 个测试全绿**
- **回归对齐门禁（阶段二核心）**：`legacy_parity` 条件产出的 230 条记录，在 `id` / `step` / `date` / `messages` / 四个 rank 标签 / `user_choice` 上与既有 `evaluation/conv_finre_eval_10users.jsonl` **逐条完全一致**
- **渲染对齐门禁**：panel 消息与 snapshot 块与发布文件逐字匹配
- **标定对齐门禁**：Yan Wang 的 (λ, γ) = (0.2282, 0.1330)、hit rate 0.5652、三个参考排序
- 两条生成臂各产出 10 用户 × 23 步的 canonical conversation
- 8 个 history condition 各 230 条记录、**0 泄露违规**
- 控制设计验证：`full` / `shuffled` / `wrong_user` 的 prompt 长度完全相同（17128 字符），`shuffled` 与 `full` 消息多重集相同但顺序不同，三者标签一致 —— 消融只变上下文，不引入长度混杂
- 泄露审计：生成文本中 9 个禁用词命中数为 0
- **诊断可复现门禁**：RQ1 的表由代码自动复现 spec §2 的全部数字（退化 5/10 → 0/10、跨用户 τ 0.906 → 0.421、每步不同 top-1 数 1.39 → 2.87、diagonal-best 6/10 → 10/10）
- 旧 `multi_llm_finre` CLI 与三个上游 CLI 回归通过

### 安全

- API key 从 `run_real.sh` 迁到 gitignored 的 `.env`；`multi_llm_finre/env.py` 负责加载
- 修复 `AgenticCLIProvider` 的可用性探测：`codex` 在本机 PATH 上但缺 `node`，原实现会误报可用并在长跑中途才失败
- 修复 `wrong_user` 泄露检查：原本比对股票代码，10 个候选下必然误报；改为比对消息文本与 donor id
- 修复 RQ4 池化条件：原本把多个评测条件平均成一个数，等于把 RQ5 的问题折进 RQ4 的答案；现在必须指定主条件
- 修复退化指标静默上报：NUR/PUA/TopK_EU 在缺少 per-ticker 分数的标签上会退化成常数，现在显式标为不可用而非输出 0
- 修复配色按排名分配：单序列柱状图改为单色，折线图用跨图稳定的模型→颜色映射（dataviz 硬性规则「颜色跟随实体，绝不跟随排名」）
- **未包含** `data/`（含参与者真实姓名与问卷回答）与 `proposal/`，需要发布时请单独确认

### 尚未实现 / 等数据

- **全部 RQ 的实际结果**：分析代码已打通，但需要先用阶段二 builder 重建数据集、再重跑 harness，才能产出可报告的结果
- **RQ2 模拟器保真度**、**RQ3 单/多智能体对比**、**RQ6 合成增强**：代码与单元测试完成，另需 agentic 轨迹数据
- **NUR / PUA / Top-K EU**：需要阶段二 builder 产出的带 per-ticker 分数的标签（既有发布的 eval jsonl 早于五视图 schema）
- `mixed_effects`：`statsmodels` 未安装，当前降级为 clustered bootstrap 并显式提示
- `common/regimes.py` 自动切窗：`regime` 维度目前只有 `base`，待长历史行情数据
- `user_source` 的四个 agentic 取值：待 `openclaw` / `deepseek_harness` 安装（`codex` 需装 Node）。harness 命令行已可在 YAML 中声明，装完无需改代码

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_0114c4j95cVmbRL7XrRQaG7M
