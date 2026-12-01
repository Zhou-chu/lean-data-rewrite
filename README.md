# Lean Data Rewrite

用 Lean 核验数据计算变换，由传统数据系统执行，最后在同一工作负载上测量收益。五区域电力现货价格预测是第一个工作负载。规则把重复逐行计算的混合权重搜索，化成一次分区域汇总和一个顶点计算。

| 环节 | 实现 |
| --- | --- |
| 提案与修正 | `rewrite_lab` 通过 JSON 调用本地模型或可重放的提案器，回传具体反例 |
| 证明与运行绑定 | Lean 4 核验整数语义、分片合并和目标函数排序。Python 重放数值对照，输出带源码指纹的证明记录 |
| 数据与预测 | DuckDB 读取 SQLite、聚合分组，LightGBM 和时段均值产生预测。Python 按契约选择汇总路径或逐行扫描 |

[工程报告与复用证据](docs/engineering-report.md) · [研究综述](docs/research.md) · [净负荷增量规则](docs/net-load.md) · [定理与调用点](docs/theorem-catalog.md) · [损失定理进入训练](docs/metric-training.md)

## 运行证明闭环

需要 Python 3.12 和 [Elan](https://github.com/leanprover/elan#installation)。仓库固定 Lean 4.28.0，证明仅依赖 Lean 自带库。

```sh
python -m rewrite_lab search --replay examples/candidates.json --out runs/replay
python -m rewrite_lab verify runs/replay/receipt.json
```

第一条候选遗漏交叉项，会在 `runs/replay/trace.json` 里留下具体反例。第二条结果应为 `kernel_checked`。重新核验会重编译证明义务、复查公理并重跑 Python 对照。没有外部模型凭据也能重现。

仓库同时保存了两个可独立重放的 [发布证明记录](examples/receipts)。运行 `python -m rewrite_lab verify examples/receipts/price-calibration.json`，或运行 `python -m rewrite_lab verify --binding net-load.revision-v1 examples/receipts/net-load.json`，可直接核对当前代码、Lean 定理和适配器。

提案器采用一轮一进程。每次从 stdin 读取 `binding`、`interface` 和 `history`，向 stdout 写一个候选 JSON 对象，或写 `null` 表示结束。下面的提案器读取上轮反例中的数值并即时修复。命令使用 POSIX shell 或 PowerShell 引号。

```sh
python -m rewrite_lab search --agent-command '["python","examples/repair_agent.py"]' --out runs/repair
python -m rewrite_lab search --agent-command '["python","examples/codex_proposer.py"]' --out runs/codex
```

第二条命令可接入已登录的 Codex CLI。传给提案器的工作负载是抽象数学契约和反例。命令由运行者配置。新规则家族实现 `RuleFamily`，声明候选语法、语义、证明依赖、反例检查和适配器回放，再把它加入 CLI 和对应数据系统的绑定。

## 在课程数据库上复现

请通过课程渠道取得原始 SQLite 和示例文件。数据库、逐行特征和预测留在本机。首次运行 DuckDB 需要加载其官方 SQLite 扩展。

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m market_price features data/train_data.db --labels --out runs/train_features.parquet
python -m market_price backtest runs/train_features.parquet --holdout-start 1997-12-01 --sample-days 12 --receipt runs/replay/receipt.json --benchmark --out runs/holdout.json
python -m market_price forecast runs/train_features.parquet data/test_input_demo.db --train-before 1997-01-15 --template data/test_output_demo.csv --receipt runs/replay/receipt.json --out runs/test_output.csv
```

在正式测试文件上，若其最早日严格晚于训练集，可省略 `--train-before`。用与该批次匹配的模板或省略 `--template`。程序检查每天每区域的 288 个时点。省略 `--receipt` 或传入与当前代码不匹配的记录，校准走逐候选重扫。生产使用前可运行 `verify` 重验本地记录。

历史开发和评估后冻结的净负荷方案见 [发布预测配置](examples/forecast_selection.json)。它使用 `python -m net_load.deployment predict` 运行，可以消费增量快照。 [运行命令与时间切分](docs/deployment-evaluation-plan.md)

## 实测摘要

真实训练库的 5,626 万余条机组记录聚合成 701,280 条区域时点样本。12 月的留出实验中，五条校准路径都选中 0.42。对 40,320 条缓存预测评估 101 个混合权重，包含证明记录匹配与数据域检查的实际调度路径用时 **46.4 ms**，精确整数逐候选重扫 **2.533 s**，用同一解析公式的 NumPy 基线 **35.8 ms**。模型拟合及数据抽取单独计量。12 月留出集上，容量特征模型的评分为 **0.5641**，校准混合为 **0.5495**。
