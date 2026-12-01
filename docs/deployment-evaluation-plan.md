# 最终预测方案的比较口径

所有预测安排的唯一选型指标为课程加权归一化平方误差。Lean 保证的等价、状态更新和评分推导构成工程条件。特征与模型是否使用依赖历史预测证据。

候选来源限定为已经完成开发选择的树参数、区域模型与校准、连续历史衰减、区域目标尺度、不同提升树引擎，以及容量形状消融。候选清单读取每个研究的开发选择和必要配置。任何既有评估结果都不进入候选配置。各研究若选择了同一个 120 天净负荷基线，只保留一条基线。

统一比较使用 1997 年 3、5、7、9 月的第一个 28 日窗口。在每个窗口的完整日期里抽取 256 组 12 日子集。同一日期集合在所有模型间配对，分母按每个子集重算。训练数据早于各起点。调用校准规则时，权重从起点前 28 日得到，并使用更早的模型训练数据预测该校准折。四个历史窗口的平均子集课程损失最小者在评估前冻结。

冻结后报告 10、11、12 月的 12 日固定抽样损失和配对子集风险。抽样分布检验同历史月份内对不连续预测日的敏感性，跨月份变化单独报告。正式竞争盲测标签不在本研究中。

```sh
python -m net_load.deployment select runs/train_features.parquet runs/train-net.parquet --reports runs --supply-context runs/train-supply.parquet --out runs/deployment.json
python -m net_load.deployment predict runs/train_features.parquet runs/train-net.parquet data/test_input_demo.db --train-before 1997-01-15 --selection runs/deployment.json --test-context runs/demo-net.parquet --template data/test_output_demo.csv --out runs/test_output.csv
```

若选中的产线方案包含额外的供给特征，预测也需要传入 `--supply-context`。CatBoost 候选使用 `requirements-catboost.txt` 的可选依赖。示例预测只验证给定输入、特征快照和模板顺序。
