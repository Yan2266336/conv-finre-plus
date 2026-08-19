# Proposal 覆盖度

逐条对照 `proposal/Conv-FinRe_TOIS_Manuscript_Draft_Revised.docx` 的每项要求与其实现位置。
这是检查「还差什么」的单一事实来源；改动实现时同步更新此表。

状态含义：
- **已实现** —— 代码 + 测试完成，且能用现有数据验证
- **已实现（待数据）** —— 代码 + 单元测试完成，运行需要尚未产生的数据
- **未实现** —— 尚未动工

最后更新：2026-08-19（信号依赖性分析接入 runner）

---

## §4 基准构造

| 条目 | 状态 | 位置 |
|---|---|---|
| §4.1 人类队列与纵向交互数据 | 已实现 | `common/questionnaire.py`、`generation/runner.py` |
| §4.2 市场环境与候选资产 | 已实现 | `common/market.py` |
| §4.2 市场 regime 切窗 | **未实现** | 待长历史行情数据 |
| §4.3 agentic 用户模拟（4 个 harness） | 已实现（待数据） | `generation/providers/agentic_cli.py`、`generation/user_sim.py` |
| §4.3 记录 harness 版本/配置/时间戳 | 已实现 | `AgenticCLIProvider.describe`、canonical schema 的 `harness` 字段 |
| §4.4 / Table 1 五角色对话合成 | 已实现 | `generation/roles.py`、`generation/pipeline_multi.py`、`generation/evidence.py` |
| §4.4 evidence 白名单（代码层强制） | 已实现 | `generation/evidence.py` |
| §4.5 对话质量与泄露验证 | 已实现（待数据） | `analysis/metrics_dialog.py`、`analysis/annotation.py` |
| §4.6 数据切分与可复现性 | 已实现 | 配置中的 dev/eval split、`ContentCache`、config fingerprint |

## §5.3 核心推荐指标

| 指标 | 状态 | 位置 |
|---|---|---|
| uNDCG（4 种 gain 变换） | 已实现 | `analysis/metrics_rec.py:undcg` |
| 行为恢复 MRR / HR@1 / HR@3 | 已实现 | `analysis/metrics_rec.py` |
| EAS（Kendall τ × 3 视图） | 已实现 | `analysis/metrics_rec.py:kendall_tau_vs` |
| Normalized Utility Regret | 已实现 | `analysis/metrics_rec.py:normalized_utility_regret` |
| Pairwise Utility Accuracy | 已实现 | `analysis/metrics_rec.py:pairwise_utility_accuracy` |
| Top-K Expected Utility (K=1,3) | 已实现 | `analysis/metrics_rec.py:topk_expected_utility` |
| Cumulative Decision Utility | 已实现 | `analysis/portfolio.py:cumulative_decision_utility` |

## §5.4 / Table 3 模拟器保真度六层

| 层 | 状态 | 位置 |
|---|---|---|
| Outcome fidelity | 已实现 | `analysis/metrics_sim.py:outcome_fidelity` |
| Preference fidelity | 已实现 | `analysis/metrics_sim.py:preference_fidelity` |
| Temporal fidelity（含 DTW） | 已实现 | `analysis/metrics_sim.py:temporal_fidelity` |
| Diversity fidelity | 已实现 | `analysis/metrics_sim.py:diversity_fidelity` |
| Language grounding | 已实现 | `analysis/metrics_dialog.py` |
| Benchmark fidelity | 已实现 | `analysis/metrics_sim.py:benchmark_fidelity` |

## §5.5 人类偏好可恢复性

| 条目 | 状态 | 位置 |
|---|---|---|
| 前缀长度 → λ/γ 轨迹 | 已实现 | `analysis/identification.py:prefix_convergence` |
| 参数变化量 ‖θ_t − θ_{t−1}‖ | 已实现 | 同上，`param_delta` 列 |
| held-out 下一步对数似然 | 已实现 | 同上，`heldout_logprob` 列 |
| 识别性诊断（LR 检验、pseudo-R²、退化率、边界命中） | 已实现 | `analysis/identification.py:identification_report` |
| 跨用户分离度 | 已实现 | `analysis/identification.py:cross_user_separation` |
| 标签个性化程度 | 已实现 | `analysis/identification.py:label_discriminativeness` |
| **四种估计协议对比** | 已实现 | `analysis/recoverability.py:protocol_comparison` |
| **协议间标签一致性** | 已实现 | `analysis/recoverability.py:protocol_label_agreement` |
| **问卷风险类别 vs 行为估计的相关与校准** | 已实现 | `analysis/recoverability.py:questionnaire_calibration` —— 作为独立效度检验，**不进入主口径**（见 spec §9-R1 修订） |
| 人群 LOO 行为先验（主口径的先验来源） | 已实现 | `common/preference.py:fit_loo_population_priors` |
| **校准分箱曲线** | 已实现 | `analysis/recoverability.py:questionnaire_calibration_bins` |
| **稳定到容差所需步数** | 已实现 | `analysis/recoverability.py:steps_to_stabilise` |
| **induced ranking 稳定性** | 已实现 | `analysis/recoverability.py:ranking_stability` |
| 用户级置信区间 | 已实现 | `analysis/stats.py:clustered_bootstrap_ci` |

## §5.6 人类-Agent 匹配保真度

| 条目 | 状态 | 位置 |
|---|---|---|
| 匹配轨迹的 outcome / preference / temporal / diversity 指标 | 已实现（待数据） | `analysis/metrics_sim.py` |
| 对人类与合成轨迹独立拟合反向优化 | 已实现 | `common/preference.py:fit_map` |
| **误差按风险组/经验/regime/是否与效用最优一致分层** | 已实现（待数据） | `analysis/simulator_bias.py:stratified_fidelity` |
| **系统性偏差：过度理性** | 已实现（待数据） | `analysis/simulator_bias.py:systematic_bias` |
| **系统性偏差：过度风险厌恶** | 已实现（待数据） | 同上 |
| **系统性偏差：过度追涨** | 已实现（待数据） | 同上 |
| **系统性偏差：用户间方差压缩** | 已实现（待数据） | 同上 |
| **语言合理性能否预测行为保真度** | 已实现（待数据） | `analysis/simulator_bias.py:plausibility_vs_fidelity` |

## §5.7 单智能体 vs 多智能体

| 条目 | 状态 | 位置 |
|---|---|---|
| 同一结构化证据的配对生成 | 已实现 | `generation/pipeline_single.py`（与多智能体臂消费相同 evidence bundle） |
| 盲评专家打分（导出 + 回收分析） | 已实现（待数据） | `analysis/annotation.py` |
| 两版上跑同一批 recommender 并比较排名 | 已实现（待数据） | `analysis/rq.py:rq3_generation_arch` |
| **信息密度变化（是否只是把偏好线索说得更明白）** | 已实现（待数据） | `analysis/dialogue_stats.py:information_density` |
| **词汇多样性（TTR、distinct-n）** | 已实现（待数据） | `analysis/dialogue_stats.py` |
| **语义多样性** | 已实现（待数据） | `analysis/dialogue_stats.py:semantic_diversity`（TF-IDF 代理，局限见 docstring） |
| **事实性审计** | 已实现（待数据） | `analysis/dialogue_stats.py:arm_comparison` 的 `unsupported_rate` |

## §5.8 纵向语境与因果个性化

| 条目 | 状态 | 位置 |
|---|---|---|
| Table 4 的 8 种 history 条件 | 已实现 | `datasets/history.py` |
| 每个条件同时报效用对齐与行为恢复 | 已实现 | `analysis/rq.py:rq5_history_ablation`（`metric` 参数切换） |
| 个性化随行为证据涌现 | 已实现 | `analysis/signal_dependence.py:personalisation_curve` |

## §5.9 反事实偏好干预

| 条目 | 状态 | 位置 |
|---|---|---|
| 只改一个风险维度的配对 profile | 已实现 | `datasets/counterfactual.py` |
| 固定市场数据与其他字段 | 已实现 | 同上（干预只作用于问卷风险分） |
| **top-K 资产的 beta/波动/回撤/效用惩罚变化** | 已实现（待数据） | `analysis/counterfactual_analysis.py:topk_asset_profile` |
| **方向一致性得分** | 已实现（待数据） | `analysis/counterfactual_analysis.py:directional_consistency` |

## §5.10 人类-合成基准一致性

| 条目 | 状态 | 位置 |
|---|---|---|
| 每个来源的模型表现向量 | 已实现（待数据） | `analysis/metrics_rec.py:score_frame` |
| Kendall / Spearman 排名一致性 | 已实现 | `analysis/stats.py:rank_agreement`、`rank_agreement_ci` |
| 成对胜者与统计结论一致性 | 已实现 | `analysis/metrics_sim.py:benchmark_fidelity` |
| **diagnostic signature 对比（EAS profile）** | 已实现（待数据） | `analysis/metrics_sim.py:diagnostic_signature`、`signature_agreement` |
| **history-gain pattern 对比** | 已实现（待数据） | `analysis/metrics_sim.py:history_gain_pattern` |
| **difference-vs-mean 图（分数压缩/膨胀）** | 已实现（待数据） | `analysis/figures.py:difference_vs_mean_plot` |

## §5.11 合成增强与样本效率

| 条目 | 状态 | 位置 |
|---|---|---|
| Gain(h,s,z)（式 6） | 已实现（待数据） | `analysis/augmentation.py:augmentation_gain` |
| 完整增强曲线 | 已实现（待数据） | `analysis/figures.py:augmentation_curve` |

## §4.2 / §5.12 市场信号依赖性与 regime 稳健性

proposal 关心的机制是：**趋势市中 y_util 与 y_mom 高度相关，模型只要追涨就能拿到高的效用对齐分**。
这个问题不必靠切分 regime 来回答 —— 只要参考视图与动量视图的一致度有变异即可，
而单一窗口内部就有（实测跨 23 步从 0.102 变到 0.720）。因此拆成两块：

| 条目 | 状态 | 位置 |
|---|---|---|
| 每步 corr(参考视图, 动量) | 已实现 | `analysis/signal_dependence.py:utility_momentum_agreement` |
| 每步市场特征剖面 | 已实现 | `analysis/signal_dependence.py:step_market_profile` |
| **模型分数对该一致度的依赖检验**（斜率 + user-clustered CI） | 已实现 | `analysis/signal_dependence.py:signal_dependence` |
| 合成参照排序器（完美跟随 / 纯动量 / 纯安全 / 随机） | 已实现 | `analysis/signal_dependence.py:reference_ranker_scores` |
| 个性化随证据涌现的曲线 | 已实现 | `analysis/signal_dependence.py:personalisation_curve` |
| RQ 编排入口与图表 | 已实现 | `analysis/rq.py:robustness_signal_dependence`、`figures.signal_dependence_plot`、`figures.personalisation_curve_plot` |
| 多 regime 重放 | **未实现** | 需长历史行情数据。**注意**：replay 只能配 `onboarding_only` 历史（step 对话含 164 处股票代码，与新窗口自相矛盾），且没有真人选择故无行为恢复指标 |
| Model × Regime / Simulator × Regime 交互 | **未实现** | 同上；`stats.mixed_effects_or_fallback` 已可用 |

**为什么单窗口分析是有效的**：合成控制组把量表锚住了 —— 完美跟随者斜率为 0，
纯动量追涨者斜率显著为正。真实模型落在两者之间的位置就是可读的诊断，
而且这是 `mean` 列看不出来的（平均分相同的两个模型可以有完全不同的动量依赖）。

## §5.13 效用模型稳健性

| 条目 | 状态 | 位置 |
|---|---|---|
| primary（return − λ·var − γ·mdd） | 已实现 | `common/utility.py` |
| Alternative 1（vol 替代 var） | 已实现 | 同上，`model="vol"` |
| Alternative 2（半方差 / CVaR 代理） | 已实现 | 同上，`model="cvar_semivar"` |
| Alternative 3（问卷序数评分，非反向优化） | 已实现 | `datasets/labels.py:questionnaire_ordinal_scores` |
| 跨效用定义的排名与结论稳定性 | 已实现（待数据） | `analysis/rq.py:robustness_across_conditions` |

## §5.14 闭环组合后果

| 条目 | 状态 | 位置 |
|---|---|---|
| Top-1 与 Rank-Weighted 两个映射 | 已实现 | `analysis/portfolio.py:ALLOCATION_POLICIES` |
| 累计收益 / 波动 / 最大回撤 / 换手率 | 已实现 | `analysis/portfolio.py:simulate_policy` |
| 累计用户效用 | 已实现 | `analysis/portfolio.py:cumulative_decision_utility` |

## §5.15 统计分析

| 条目 | 状态 | 位置 |
|---|---|---|
| user-clustered bootstrap 置信区间 | 已实现 | `analysis/stats.py:clustered_bootstrap_ci` |
| 配对置换检验（整簇翻转） | 已实现 | `analysis/stats.py:paired_permutation_test` |
| 效应量与 FDR 控制 | 已实现 | `analysis/stats.py:cohens_d`、`benjamini_hochberg` |
| 排名一致性的 bootstrap 区间 | 已实现 | `analysis/stats.py:rank_agreement_ci` |
| mixed-effects 回归 | 已实现（可选依赖） | `analysis/stats.py:mixed_effects_or_fallback`；`statsmodels` 未装时降级为 clustered bootstrap 并显式提示 |

---

## 仍未实现的清单

1. **多 regime 重放**（切窗、Model×Regime 与 Simulator×Regime 交互）—— 需要长历史行情数据。
   §4.2 关心的核心机制（动量捷径混淆）已由单窗口的信号依赖性分析覆盖；多 regime 只是把
   一致度的变异范围拉得更开，属于加分项而非必需。

以上是唯一一条完全未动工的。其余全部有代码与测试；标为「待数据」的需要以下输入才能产出实际结果：

| 需要的输入 | 阻塞的分析 |
|---|---|
| agentic 用户轨迹（`openclaw` / `deepseek_harness` 待装，`codex` 需 Node） | §5.6 全部、§5.10 的来源对比、§5.11 |
| 两条生成臂各自被 harness 评过 | §5.7 全部 |
| 反事实条件下的模型输出 | §5.9 分析侧 |
| 人工盲评回收 | §4.5 的一致性系数 |
| 用阶段二 builder 重建的数据集（带 per-ticker 分数的标签） | NUR / PUA / Top-K EU |
