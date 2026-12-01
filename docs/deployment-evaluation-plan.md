# 最终预测方案的比较口径

预测选型使用课程加权归一化平方误差 `R`。同一固定测试集合上，降低 `R` 会提高课程分数 `S`。跨不同日期集合时，平均 `R` 和加权平均 `S` 可能给出不同排序，所以发布记录同时核对这两项。Lean 的等式和状态保证构成工程条件。

候选来自已经完成开发选择的训练窗口、树参数、模型结构、训练权重和可用特征消融。候选清单读取各研究的开发选择和必要配置。历史确认窗口的标签只参与最终评价。各研究若选择了自己的对照模型，统一比较沿用既有对照。

如果树引擎多样性实验和相似日实验都选出了替代方案，统一比较还包含两者的简单等权预测。另一类候选用多个此前月份的离线预测拟合三模型权重，仍逐月保留课程指标分母。

`deployment select` 的统一比较使用 1997 年 3、5、7、9 月的第一个 28 日窗口。训练目标和截尾实验使用 2–9 月八个开发窗口。在每个窗口的完整日期里抽取 256 组 12 日子集，各模型使用同一批集合，按集合重算分母。训练和校准均按相关实验规定的截止日使用更早的数据。各候选在确认前冻结。

冻结后报告 10、11、12 月的 12 日固定抽样损失和配对子集风险。抽样分布检验同历史月份内对不连续预测日的敏感性，跨月份变化单独报告。正式竞争盲测标签不在本研究中。

部署使用同一课程指标门槛。只有开发胜者在三个月评估窗口的平均子集损失严格低于 120 天净负荷基线时才切换。开发胜者、确认均值、实际部署选择都写入记录。这个门槛会使用评估证据，所以该记录是历史部署决策的证据，竞赛测试仍独立。

```sh
python -m net_load.deployment select runs/train_features.parquet runs/train-net.parquet --reports runs --supply-context runs/train-supply.parquet --out runs/deployment.json
python -m net_load append-last-day data/test_input_demo.db --receipt examples/receipts/net-load.json --state-values --out runs/demo-net.parquet
python -m net_load.deployment predict runs/train_features.parquet runs/train-net.parquet data/test_input_demo.db --train-before 1997-01-15 --selection examples/forecast_selection.json --test-context runs/demo-net.parquet --coherent-context --template data/test_output_demo.csv --out runs/test_output.csv
```

若选中的产线方案包含额外的供给特征，预测也需要传入 `--supply-context`。CatBoost 候选使用 `requirements-catboost.txt` 的可选依赖。示例预测只验证给定输入、特征快照和模板顺序。

发布配置使用历史开发胜者和三个确认月的课程损失。三周合成分数按作业定义，将各子集的 `S` 先在所属历史月平均，再按 `0.2/0.3/0.5` 加权。 [历史穷举和三周模拟](exact-day-risk.md)
