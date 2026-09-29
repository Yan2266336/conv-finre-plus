# RQ2 Agentic User 模拟与保真度分析：设计文档

日期：2026-09-29
对应论文：`acmmanuscript.tex` §3.4（Independent Agentic User Simulation）、§4.3（RQ2）、表 `tab:fidelity` / `tab:simresults`
状态：设计已逐段确认（2026-09-29），待审阅本文件

---

## 0. 目标与范围

构建"独立决策的 agentic 投资者"，让四个 agent harness 在**复刻的真人实验平台**上，以某位参与者的身份独立完成 23 次股票选择。每个 harness × 参与者跑 3 次。随后按论文 RQ2 的维度，与真人轨迹比较保真度。

**本次范围**

- 平台复刻环境
- harness 编排运行
- 输出与上传
- RQ2 分析

**不在本次范围**

- **RQ6**（基准保真与合成增强）。它需要把模拟轨迹再实现成对话，并让 19 个推荐模型重评一遍，另开子项目设计。本次输出的 `trajectory.json` 为它预留了接口。
- **现有 benchmark 的行情价格来源与真人所见略有不同**。现有 benchmark 的特征、参考排序和偏好拟合用日线文件 `multi_assets_20251017.json`，而真人看到的是日内数据集的每日末笔价格（见 §2.1）。两者差异很小：
    - 每日价格相对差中位数 0.02%，最大 1.3%；
    - 日收益相关 0.996，涨跌方向不一致 1%；
    - 每步 7 天动量第一名 23/23 相同；
    - 7 天动量和波动率排序的 Kendall τ 中位数均为 0.96。

  已有 RQ1/RQ4/RQ5 结论不需要重跑。论文中注明即可；如需稳健性检查，可用日内价格重拟 RQ1（仅需 CPU）。

## 1. 已确认的决策

| # | 决策点 | 结论 |
|---|---|---|
| S1 | harness 名单 | Claude Code、Codex、OpenClaw、DeepSeek Harness（官方 `dsh`），共 4 个 |
| S2 | 交互形式 | 命令行工具版平台 `cfp-market`：agent 在自己的会话里用 shell 调用，连续完成 23 步 |
| S3 | 底层模型 | 各用原生模型：Claude Code 用 Claude（订阅默认），Codex 用 OpenAI 默认 GPT，DeepSeek Harness 用 deepseek-v4-flash，OpenClaw 用 Gemini（具体型号在安装时确认并记录） |
| S4 | 计费 | Claude Code 和 Codex 用用户的**订阅账号**；DeepSeek Harness 和 OpenClaw 用 `.env` 中的 API key |
| S5 | 推演方式 | 自由推演：agent 看到的是**自己**之前的选择和收益，不做 teacher forcing |
| S6 | 人设 | 问卷中实际作答的题目，约 18 题。去掉时间戳、姓名、上传链接、知情同意和空列 |
| S7 | 实验说明 | 改写自真人收到的英文版说明（见 §2.3），**不加任何目标或激励** |
| S8 | 平台版本 | 按 HF Space `YanAdjeNole/AssetChoice` 提交 `bae6d99` 的 `App_Old.tsx` 复刻。2026 年 1–2 月的 10 位参与者按同一环境处理（用户确认界面无差别） |

## 2. 平台复刻环境 `cfp-market`

### 2.1 数据与机制（已核实）

**数据**

- 行情数据用 `multi_intradays_20251021.json`，即平台加载的数据集，存于 HF `YanAdjeNole/asset-annotator-store` 的 `datasets/latest.json`。内容为 10 只股票、30 个交易日（2025-08-06 至 09-17），每天 78 根 5 分钟 K 线（说明原文称 minute-level）。
- 每日价格取当天最后一笔（`latestClose`）。
- **核实结果**：966 条真人选择的 `ret` 与"日内末笔"算法全部一致；与日线文件算法只有 31 条一致。

**实验流程**

- 初始可见前 7 天（`START_DAY = 7`），每确认一次选择就多揭示一天，共 23 步，结束时显示 Day 30/30。
- 第 n 步选中股票 a 的收益 = close[a][t+1] / close[a][t] − 1，其中 t = 6 + n − 1。确认后立即显示。

**界面**

- 股票以匿名编号 "Ticker 1…10" 显示，顺序与数据集中 assets 的顺序一致：AMZN, JPM, LIN, MMM, MRK, PG, SPG, TSLA, VZ, XOM。
- 日线视图：每只股票从第 0 天到当前天，以第 0 天为基准归一化。
- 日内视图：单日的分钟级走势，以当天第一笔为基准归一化，可选窗口内任意一天。
- 可点选某一个 Ticker 单独查看。
- 有 Portfolio 净值曲线和 Daily Selections 表。
- 有 "Reset (keep data)"：清空已做的选择，从头再来。

### 2.2 命令

| 命令 | 对应平台元素 | 输出 |
|---|---|---|
| `cfp-market status` | 页头 Day n/30 | 当前天、已选步数、剩余步数 |
| `cfp-market chart [--ticker K]` | 日线图、Ticker 选项卡 | 以第 0 天为基准的归一化序列，文本表格，带日期 |
| `cfp-market intraday [--day N] [--ticker K]` | Intraday (1 day) 与日期选择器 | 该日 78 根 5 分钟 K 线的走势，以当天第一笔为基准 |
| `cfp-market portfolio` | Portfolio 与 Daily Selections | 历次选择、下一日收益、累计净值 |
| `cfp-market pick "Ticker K" --reason "…"` | Confirm & Next Day | 记录选择，返回 `Pick n: Ticker K → next-day return x.xx%`，推进一天。第 23 步之后提示实验结束 |
| `cfp-market reset` | Reset (keep data) | 清空选择，回到 Day 7。重来次数记入元数据 |

**规则**

- `--reason` 为必填，要求一句话，不引导理由的内容。
- 只能看到当前天及以前的数据；请求未来的日期会报错。
- 输出里只出现匿名编号，真实 ticker 只写入 `trajectory.json`。

### 2.3 实验说明（`TASK.md`）

来源：Google Doc《Guidelines for the investment selection exercise》，英文版。

改写规则：

- 界面操作换成对应命令。"Confirm & Next Day" 对应 `pick`，"Daily | intraday" 对应 `chart` / `intraday`，Ticker 选项卡对应 `--ticker`，Reset 对应 `reset`。
- 删掉 `run_summary` 下载、上传和 "Export My Log" 相关的段落。
- 其余措辞尽量保留原文，例如：
  - "Through these initial 7 days of stock changes, you can decide which stock to buy (the stock you purchase will show returns on Day 8)"
  - "Based on your current selection returns and the n-day stock situation shown to you … re-decide which stock to buy"
- **不添加**收益目标、风险提示或激励。

`TASK.md` 由三部分组成：

1. 人设："You are the following person"，后接问卷的问答对。
2. 改写后的说明。
3. 一句交代："Complete all 23 selections using the `cfp-market` command; give a one-sentence reason with each pick."

### 2.4 实现

- **`src/conv_finre_plus/simulation/env.py`**：纯函数式的状态机与渲染（`MarketEnv`：`status`、`chart`、`intraday`、`portfolio`、`pick`、`reset`），不涉及任何 I/O，便于测试。
- **`src/conv_finre_plus/simulation/server.py`**：每个 episode 一个本地服务进程。它把行情数据读入内存，通过 Unix socket 提供服务，socket 放在工作目录之外；状态每次变更后写盘，以支持续跑。
- **`cfp-market` 客户端**：安装为 console script。它只知道 socket 路径，路径由环境变量传入。

## 3. harness 编排

### 3.1 episode

- episode 由 (harness, user_id, run_idx) 唯一标识，共 4 × 42 × 3 = 504 个。
- 工作目录：`outputs/cfp_sim/<harness>/User_N/run_k/workspace/`。目录内只有 `TASK.md`，PATH 中只追加 `cfp-market`。
- 服务端状态和日志放在 episode 目录下、`workspace/` 之外。

### 3.2 各 harness 的调用

实际参数在安装时实测，记录到 `configs/simulation/harnesses.yaml`，并覆盖 `agentic_cli.py` 中的预置值。

| Harness | 首次调用 | 续跑 | 工具限制 | 认证 |
|---|---|---|---|---|
| claude_code | `claude -p <prompt> --output-format json` | `--resume <session_id>` | `--allowedTools` 只允许 `Bash(cfp-market:*)`，禁用 MCP、skills 和用户级 CLAUDE.md | 订阅；子进程环境中删除 `ANTHROPIC_API_KEY` |
| codex | `codex exec <prompt> --json` | `codex exec resume <id>` | 只读沙箱，关闭网络 | 订阅（用户先 `codex login`）；删除 `OPENAI_API_KEY`；需 `module load nodejs/20` |
| deepseek_harness | `dsh --profile headless <prompt>` | 待实测；不支持时开新会话 | 按 profile 配置限制工具 | `.env` 中的 DeepSeek key；安装 `@deepseek-ai/dsh`（记录版本，目前为 `0.2.0-rc.2` 预览版） |
| openclaw | `openclaw agent --local --agent <id> --message <prompt>` | 同一个 agent/会话 id | 按配置限制工具 | `.env` 中的 Gemini key；npm 安装并做非交互 onboard |

`agentic_cli.py` 现有的 `deepseek-harness run` 与 `openclaw run` 是占位值，将被替换。

### 3.3 会话生命周期

1. 启动服务，然后首次调用 harness，prompt 为 "Read TASK.md and complete the exercise."
2. harness 进程退出后查询服务状态：
   - 23 步已完成：episode 完成。
   - 未完成：续跑，发送 "Please continue the exercise; use `cfp-market status` to see where you are."。不支持续跑的 harness 开新会话，它仍可以用 `portfolio` 看到之前的选择，相当于真人刷新网页后继续。
3. 每个 episode 最多续跑 3 次，超过则标记 `failed`。
4. 单次调用超时 30 分钟。

### 3.4 隔离与审计

- 3 次重复互不共享会话和记忆。
- 每个 episode 结束后自动审计 transcript 和 `env_log.jsonl`，出现以下情况就标记 `audit_flag`，这样的 episode 需要重跑或剔除：
  - 读取行情或数据文件、访问 `data/` 或 `outputs/`；
  - 发起网络请求；
  - 输出中出现真实 ticker 或公司名；
  - 绕过 `cfp-market` 修改状态。

### 3.5 运行

- 编排器 `scripts/run_simulation.sh` 以 SLURM CPU 作业运行在 `day` 分区。
- 并发：每个 harness 默认 2–3 个 episode，四个 harness 同时进行。
- 遇到限流（订阅额度或 HTTP 429）时做指数退避，并记录下来。
- 断点续跑：已完成的 episode 跳过；中断的 episode 从服务端落盘的状态继续。
- **试点**：2 位参与者 × 1 次 × 4 个 harness = 8 个 episode。试点检查行为、耗时、额度和审计结果，汇报后经用户确认才跑全量。
- 全量粗估 7–10 小时，订阅限流可能延长。

## 4. 输出与上传

每个 episode 目录下有：

| 文件 | 内容 |
|---|---|
| `trajectory.json` | 与真人 `run_summary` 同构：`meta`、`assets`、`dates`、`selections[23]`（step、date、asset 为真实 ticker、ret、reason）、`portfolio`。附 `source: {kind: <harness>, run_idx}` |
| `episode_meta.json` | harness 版本、模型 id、调用参数、起止时间、续跑次数、重来次数、token 用量（若 harness 提供）、`status`（complete / failed / audit_flag）、失败原因 |
| `env_log.jsonl` | 每一次 `cfp-market` 调用：时间、命令、参数、返回摘要 |
| `transcript/` | harness 原始会话记录 |

上传到私有 HF 数据集 `YanAdjeNole/conv-finre-plus-simulations`，沿用现有的真名检查：映射表缺失或命中真名都拒绝上传。人设只包含问卷答案，不含姓名；上传前也会扫描 transcript。

## 5. RQ2 分析

新建 `src/conv_finre_plus/analysis/rq2.py`，在 `analysis/runner.py` 的 `KNOWN_RQS` 中注册 `rq2`，配置文件为 `configs/analysis/rq2.yaml`。只纳入 `status == complete` 的 episode，并报告每个 harness 实际保留的数量和剔除原因。

| 维度 | 指标 | 实现 |
|---|---|---|
| 结果 | 逐步选择准确率；动作分布 JSD（以 2 为底）；参照线为随机 1/10 与"重复上次选择"基线 | `outcome_fidelity` |
| 偏好 | 用与 RQ1 **同一估计器**分别拟合真人和模拟的 λ、γ；报告 MAE、RMSE、Spearman，以及 λ+γ 三组（≤0、(0, 0.3)、≥0.3）的一致率 | `preference_fidelity`，需接入 `rq2_simulator_fidelity`（当前遗漏） |
| 时间 | 切换率差；切换序列 DTW；市场反应 | `temporal_fidelity`。市场反应改为"上一次所选股票的收益与下一步是否切换的相关"，真人和模拟分别计算后比较（当前只对模拟计算） |
| 多样性 | 参与者内选择熵、参与者间差异、模拟÷真人比 | `diversity_fidelity` |
| 系统偏差 | 模拟相对真人更多选择效用最优、动量或安全的股票；参与者间差异缩小 | `systematic_bias`，每步参考排序用 `build_reference_views` 按参与者构建 |
| 分层 | 按风险组、经验组，以及真人选择是否等于效用最优分层 | `stratified_fidelity` |
| 语言依据（次要） | 理由中关于收益和涨跌的数字说法与环境数据的一致率（自动核对）；理由与画像的一致性（deepseek-v4-flash 按固定量表评分） | 新增 |
| 自一致 | 同一 harness 3 次重复之间的逐步一致率 | 新增 |

**统计**

- 3 次重复先在参与者内平均，再做参与者层面的聚类 bootstrap（2,000 次）。
- harness 之间做配对检验（参与者层面符号翻转，10,000 次），再做 BH 校正。

**产出**

- 对应 `tab:simresults` 的主表：每个 harness 一行，列为选择准确率、JSD、参数 MAE、切换误差、多样性比。
- 各维度的明细 CSV，写入 `results/<日期>/rq2/`。
- 分析结果同步到结果报告和写作说明文档。

## 6. 测试

- **环境**：按真人选择回放 42 条轨迹，966 条收益逐条一致；不能读取未来数据；`reset` 语义正确；输出中不出现真实 ticker。
- **服务端与客户端**：落盘状态与续跑；并发 episode 之间互相隔离。
- **编排**：用假的 harness 命令行程序覆盖完成、续跑、超过续跑上限、限流退避、超时、审计标记和断点跳过。
- **分析**：用构造的已知轨迹验证每个新增或修改的指标，并为 `rq2_simulator_fidelity` 补上缺失的测试。
- **真实 harness**：由 8 个 episode 的试点验证，不进入单元测试。

## 7. 待实测项（实施时确认并回写本文件）

- `dsh` headless 模式：Node 版本要求、DeepSeek key 和模型的配置方式、是否支持续跑、如何限制工具。
- OpenClaw：安装方式、非交互 onboard、Gemini 具体型号、会话续跑、工具限制。
- Codex：在 `nodejs/20` 下能否运行、订阅登录后 `exec` 的限流表现。
- Claude Code：订阅下 `-p` 模式的默认模型 id，以及限流表现。
