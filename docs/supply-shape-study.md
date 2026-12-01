# 可用容量集中度消融

这个实验检验一个可审计的物理特征能否降低预测损失。对每个时点和区域的非负机组容量，定义集中度为容量平方和除以容量总和的平方。Lean 证明平方和、总和都支持合并，且平方和不超过总和平方。DuckDB 在求比值前检查输入非负、总和为正和整数不变量。负值组的集中度保留为缺失，观测缺失和负值比例独立输出。

比较使用完全相同的 120 天窗口、时间切分、区域样本权重和 LightGBM 参数。唯一候选差异是增加常规与可再生两类机组的集中度、最大份额、零值比例、缺失比例和负值比例。3、5、7、9 月用于开发，10–12 月作为冻结方案后的历史评估。每个时间窗均使用课程加权归一化平方误差。

| 路径 | 开发平均损失 | 10 月 | 11 月 | 12 月 | 三个月平均损失 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 120 天净负荷日内形状 | 0.6111 | 0.4505 | 0.1448 | 0.5236 | **0.3730** |
| 增加供给形状 | **0.5937** | 0.4625 | 0.1549 | **0.5203** | 0.3793 |

开发均值选出的集中度方案改善了 12 月的损失，但在两个更早的评估窗走弱，评估均值上升约 1.7%。供给形状研究保留为可选路径。当前目标是降低测试损失，只有有利的留出证据才能支持改变预测基线。 [定理](../MarketPrice/SupplyShape.lean) · [各区评估](supply-shape-results.json)

```sh
python -m net_load.supply_study context data/train_data.db --out runs/train-supply.parquet
python -m net_load.supply_study loss-study runs/train_features.parquet runs/train-net.parquet runs/train-supply.parquet --out runs/supply-loss.json
```
