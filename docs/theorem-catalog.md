# 定理与实际调用点

| 定理 | 精确结论与前提 | 工程调用点 | 单独核验的部分 |
| --- | --- | --- | --- |
| `MarketPrice.collect_append`、`expanded_eq_direct` | 分片残差矩可合并。给定同一量化输入和权重网格，汇总式与逐行平方误差相等 | 两个既有预测器的校准，精确 Python 整数摘要 | 区域权重与标签来源、量化、绑定差分回放 |
| `MarketPrice.objective_order_iff_distance` | 正曲率二次式的最小点按到顶点距离排序 | 在网格中检查相邻两个点，平局取较小权重 | 曲率为零、边界点、目标分母为正 |
| `MarketPrice.NetLoad.revisions_correct`、`keyed_correct` | 按键替换旧像和新像，净负荷与当前快照重算相同 | DuckDB 在区域与时点键上更新可再生机组摘要 | 单机组唯一键、旧像真实性、版本、SQL 整数范围、缺失值 |
| `MarketPrice.NetLoad.summary_perm`、`ledger_correct` | 分片列表顺序不改变摘要。具有正确旧像分解的任意长度修订序列保持结果 | 对得到的数据累积执行事务，可按任意输入顺序重放同一批次 | 重试 ID、事务失败恢复和批次来源由引擎记录 |
| `MarketPrice.NetLoad.KeyedRevision.matching_replace`、`replacement_net_correct`、`batch_summary_correct`、`batch_row_count_correct` | 直接对带机组键的行列表作替换。批次的旧像可任意排列，但须恰好是被触及的当前行。物理行数包含现存 NULL，另一个计数只含已知值 | 同一个已核验的仿射候选维护出力、已知值数和物理行数，完整快照直接导出这些摘要 | SQL 主键、新像唯一性及版本检查由适配器实施，数据库执行结果由差分回放核对 |
| `MarketPrice.NetLoad.KeyedLedger.ledger_correct` | 对任意经验证的带键修订序列，以前一批结果核对当前旧像，逐批摘要与最终源关系摘要相等 | 当前发布证明记录检查该定理。引擎用相同契约执行 320 个连续的事务 | 实际事务、恢复、版本检查和无效批次由 DuckDB 执行并另行测试 |
| `MarketPrice.BoundedArithmetic.duckdb_aggregate_fits`、`duckdb_expr_fits` | 在单元定点数和分组行数界内，分组和有一个统一上界。有限语法树的每个中间值均落在 38 位十进制定点范围，包括最终相消的表达式 | 候选从同一个语法树生成 Lean 表达式和 DuckDB 整数运算，SQL 常数也显式使用 `HUGEINT` | 转成微兆瓦的舍入与 DuckDB 输入范围检查在数据边界执行 |
| `MarketPrice.NetLoad.demand_shift` | 一个有观测组的需求从旧值调整为新值时，净负荷的变化等于需求差 | 需求可用值和机组修订可同批提交。需求单独修订时复用原机组摘要 | NULL 需求、混合批次 rollback 和同期版本 |
| `MarketPrice.RegionalLoss.dominates_common` | 同一个校准折，若每区网格选择最小化该区损失，则非负加权总损失不超过任何共用权重 | 用全局、独立分区、收缩三种策略比较模型混合 | 留出期是否受益。固定旧折预测和正区域能量是必要输入 |
| `MarketPrice.RegionalLoss.row_weights_reassociate` | 清分母后，区级比例乘平方误差和等于将该比例乘到每一行再加总 | LightGBM 与 CatBoost 共享课程损失对应的逐行训练权重 | 训练用历史标签能量，测试标签能量未知。模型拟合仍由各引擎执行 |
| `MarketPrice.RegionalLoss.normalizing_target_preserves_loss` | 一个区域内标签及残差同时乘同一非零倍数，该区归一化风险保持不变 | 用历史区域价 RMS 生成无量纲训练目标，在预测后恢复原价单位 | 各区域尺度为有限正数。树模型共享结构变化的实际预测效果需要回测 |
| `MarketPrice.RegionalLoss.penalized_quadratic` | 向全局权重收缩的二次惩罚可并入矩系数 | 对高方差的区域校准候选构造收缩权重 | 收缩强度在验证折按课程损失选择 |
| `MarketPrice.RegionalLoss.blend_variance_bound` | 两个误差的非负凸混合的平方，不超过对应加权平均的平方误差 | 用相似日与树模型及两种树引擎的等权预测作为候选 | 混合依然可能比最好的单模型差。部署按历史配对课程指标评估 |
| `MarketPrice.SimplexLoss.eval_eq_direct`、`minimum_dominates_vertices` | 三模型校准的协方差矩与逐行平方损失精确相等。网格最小值在同折上不劣于三个顶点 | 多个月的离线预测保留各折归一化分母，在有理数网格中选共同或区域混合系数 | 混合权重由更早折得到。当前评估月的标签只用于评分 |
| `MarketPrice.DaySetLoss.split_moments`、`factor_normalized_risk` | 对某个日期集合分别合并分区误差平方和与标签能量，再相除。对所有子集取平均时，每日分区误差可乘一个与预测器无关的合成系数 | 以两半日期的选取数量枚举所有 12 日组合，多个模型共用从历史标签计算的系数。训练也可用同一系数加权过去样本 | 组合覆盖、分母范围、浮点误差和测试日期抽样假设需要独立说明 |
| `MarketPrice.DaySetLoss.factored_blend_is_quadratic` | 日期子集系数进入比较后，共用混合权重下的目标仍是由残差矩、交叉矩及曲率组成的二次式 | 通过严格早于预测日的若干评估窗，检验按日期子集损失校准的模型混合 | 估计来自历史折，混合的发布收益由守住时间边界的回测评价 |
| `MarketPrice.SupplyShape.energy_le_total_sq` | 非负容量时，平方和不超过总和的平方。正总和确保比值定义 | 用 SQL 计算预测时供给容量集中度，并验证比值定义域 | 容量出现负值时保留质量特征并将集中度标记缺失。是否喂给模型取决于损失消融 |
| `MarketPrice.OfferEnvelope.cumulativeSupply_monotone`、`adequate_at_higher_threshold` | 对非负报价电量按价格阈值累加，再按每台机组容量截断。提高价格阈值不会减少累计电量 | 历史投标辅助目标对累积供给曲线做单调性域检查，再求第一个满足净负荷的阈值 | 对照只使用历史报价。忽略跨区输电与机组约束的代理价格仍需做预测消融 |
| `MarketPrice.Reserve.compatible_routes` | 完整分区的备用容量可按区域差求和，也可先合并供需再相减。任何必需区域缺值时，两条路都返回缺失 | 计算区域及五区合计的可用容量减净负荷特征 | 运行时检查数据完整，预测价值由留出窗口决定 |
| `MarketPrice.Chronology.prior_membership`、`append_future_irrelevant` | 过滤保留严格早于截止日的记录。追加在截止日及之后的记录对过滤结果无影响 | 发布预测入口按截止日裁剪历史训练，逐折复用相同时间切分 | 源日期语义和测试输入可见列由数据契约给出。实际推理用变更未来标签的实验交叉核对 |
| `MarketPrice.CompetitionScore.score_reverses_loss_order`、`overall_mono`、`mean_order_can_disagree` | 给定非负损失平方根，固定集合上的分数和损失反向排序。逐周损失支配可传递到课程的加权三周分数。存在按平均损失和三周分数排序不同的例子 | 用课程损失选择发布候选，按每个集合实际变换再汇总三周分数 | Lean 检查有理数上的代数顺序。程序的开平方使用浮点数，多个集合的平均损失与平均分数分别评估 |

原型的证明对象是代码库版本的一部分。生成的 proof receipt 绑定具体候选、Lean 版本、核心源文件和适配器。CI 在干净环境重建两条规则，并核对技术边界。预测精度单独由有日期切分的标签证据评估，工程耗时用于定位执行代价。

[事务复审和实测证据](overnight-audit.md)
