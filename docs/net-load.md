# 净负荷增量汇总

本实验检验原有证明记录框架能否适用于数据库修订。第一条规则在固定样本上改写评分计算。第二条规则在版本化的可变数据上维护按区域和时点分组的摘要。候选接入复用了共同的提案、反例、Lean、公理审计、运行绑定与重放流程。

## 瓶颈和可运行契约

基线每次读入一个修订批次，更新机组事实表，按区域和时点重算所有可再生出力分组，再连接需求。强基线只重新汇总变更键下的机组。增量路径只读取批次内的旧值和新值，再更新相应分组。机组唯一键为区域、五分钟时点和机组编号。需求键作为固定骨架。

观察值为整数微 MW，SQL NULL 表示没有有效观测。已知零依然贡献一个有效观测，正负抵消也可能得到总和零。组内没有有效观测或需求缺失时，净负荷为缺失。需求与原始出力按同一个 DuckDB 舍入定义量化到有界整数，随后用 HUGEINT 聚合。最后进入模型时才转浮点。

批次包含实际旧像和目标新像。数据库核对键是否存在、NULL 是否一致、批次版本和旧像是否相符，再在同一事务内更新事实表、摘要和批次记录。相同批次 ID 与相同内容重放时返回原版本；不同内容复用同一 ID、过期版本和错误旧像均被拒绝。历史 SQLite 快照的固定分组是证明的数学输入，事务、唯一键和算术边界由 DuckDB 约束与测试覆盖。

需求键固定，需求的可用值也可以修订。调用者用 `DemandChange` 提交需求旧值和新值。需求和机组都可以在同一事务提交，任一旧像失败都回滚。只改需求时直接复用已验证的可再生摘要。Lean 的 `demand_shift` 描述两个已知需求值之间的等价变换，NULL 与旧像失败由 DuckDB 对照覆盖。

修订后的快照可以使用 `state_values=True` 导出最新需求和机组有效计数。预测入口传入这个文件和 `--coherent-context` 时，会核对净负荷恒等式，并用同一版本重建原始需求、机组总量、净负荷比例和系统汇总。旧的三列摘要仍可复现此前回测。供给集中度需要额外的逐机组形状信息，因此使用供给形状的预测器单独维持其源上下文。

## 从真实提案到核验

Agent 只看到工作负载摘要、数据契约和受限候选语言。候选可以用旧值、新值和当前状态写和与差，还能选择何时输出缺失。同一表达式语法树生成 Lean 证明义务和实际 DuckDB SQL。这比首条规则只消费一个固定计算实现更接近一次可执行改写。

- 分阶段压力测试先只给追加契约。真实 Codex 选择把新值与观测数累加。系统删除唯一一条已知零值，参考摘要变为观测数 0，提案仍为 1。
- 给出完整修订契约和反例后，Agent 在金额和观测数两条通道中都扣除旧贡献并加入新贡献。它的一次候选暴露了 Lean 模板 lint 对冗余非负假设的处理问题。修正模板后，重新用完整契约独立提案也通过了核验。
- `revisions_correct` 验证把不变部分与旧像拼成的摘要替换为不变部分与新像的摘要。 `keyed_correct` 先按键投影，再将等式提升到含缺失值的净负荷。LSP 的公理审核只报告 `propext`，源文件扫描无警告。候选绑定还要执行真实 DuckDB 修订回放才能获得记录。

这和增量视图维护的传统做法一致。DBToaster 将查询及其高阶差分物化，DBSP 为更广的流查询给出增量化方法。本原型集中在一类分组量与计数规则，研究如何把 Agent 候选、证明对象和外部 SQL 的实际数据契约连起来。 [DBToaster](https://arxiv.org/abs/1207.0137) · [DBSP](https://arxiv.org/abs/2203.16684)

## 工程实测与准确度

在 1997 年 11 月的 28 日切片上，初始状态含 **1,563,840 条**可再生机组观测和 **40,320 个**需求键。各规模做三个模拟修订批次，所有三条路径的全部输出在每个版本都与独立全量重算相符。下表是本机事务中位数，包含旧像核对和写入。不同计时受同时运行的实验影响，适合比较本次执行路径量级。准确度选择只看下面的损失。

| 修订行数 | 全量重算 | 变更键回扫 | 增量摘要 |
| ---: | ---: | ---: | ---: |
| 1 | 23,749 ms | 66 ms | 71 ms |
| 32 | 10,064 ms | 188 ms | 168 ms |
| 256 | 16,372 ms | 349 ms | 277 ms |
| 1,024 | 20,700 ms | 989 ms | 430 ms |

单行修订中变更键回扫略快。任一路径在契约内都会产生相同净负荷。另用官方示例确实追加了最后一个日期的 **56,160 条**源观测，导出的 **17,280 个**特征键与同数据库全量重算一致，并被损失研究的预测入口直接消费。示例仅用于接口验证。

课程损失为各区归一化平方误差的加权和，越低越好。对 9、10、11 月三个开发折，使用此前标签训练八个容量与净负荷特征方案，按开发折平均损失选出“近 120 天训练 + 净负荷同日形状”。12 月评估在选择冻结后执行，使用 12 个完整日期、17,280 个目标。两条模型使用同一份合法的预测时输入，日内变化率仅查找同一日实际存在的前置时间键。

| 方案 | 开发折平均损失 | 12 月留出损失 | 12 月课程分数 |
| --- | ---: | ---: | ---: |
| 完整历史容量基线 | 0.9977 | 0.5733 | 0.5691 |
| 近 120 天净负荷日内形状 | **0.2723** | **0.5236** | **0.5802** |

12 月总体损失降低约 **8.7%**。R3 归一化 RMSE 从 0.6408 降到 0.3874，R1 和 R2 则上升。当前结果支持检验近窗及日内形状假设，也显示需要跨月份验证。精确增量路径属于计算基础，预测结果来自选定的特征和训练窗口。统一权重与区域权重的经验选择不等式已经形式化，跨月部署选择由扩展损失研究决定。 [汇总数据和 Agent 轨迹](net-load-results.json)

## 最小复现

```sh
python -m rewrite_lab search --binding net-load.revision-v1 --replay examples/net_load_candidates.json --out runs/net-load
python -m rewrite_lab verify --binding net-load.revision-v1 runs/net-load/receipt.json
python -m net_load benchmark data/train_data.db --start 1997-11-01 --end 1997-11-29 --receipt runs/net-load/receipt.json --out runs/net-benchmark.json
python -m net_load profile runs/net-benchmark.json --out runs/net-profile.json
python -m rewrite_lab search --binding net-load.revision-v1 --profile runs/net-profile.json --agent-command '["python","examples/net_load_proposer.py"]' --out runs/net-agent
```

```sh
python -m net_load context data/train_data.db --out runs/train-net.parquet
python -m net_load loss-study runs/train_features.parquet runs/train-net.parquet --out runs/net-selection.json
python -m net_load append-last-day data/test_input_demo.db --receipt runs/net-load/receipt.json --out runs/demo-net.parquet
python -m net_load predict runs/train_features.parquet runs/train-net.parquet data/test_input_demo.db --train-before 1997-01-15 --selection runs/net-selection.json --test-context runs/demo-net.parquet --template data/test_output_demo.csv --out runs/test_output.csv
```

[进一步的损失优化计划](loss-study-plan.md)

完整快照也维护物理机组行数。纯 NULL 组保留正物理行数和零观测数，净负荷保持缺失。`append-last-day --state-values` 可以直接导出当期需求、可再生汇总与两个计数。旧持久表会在一个事务中从源观测重建派生摘要，保留状态版本与批次记录。`context --state-values` 提供独立静态对照。发布的证明直接组合候选生成式与机组键的旧像约束，并证明已知计数不超过物理行数。

导出在同一个读事务中校验版本和构造 Parquet，并以一次文件替换发布。并发事务测试在两个 DuckDB 连接各自更新源表后触发同一版本竞争，只有一个提交。单独的回归测试确认请求已经过时的版本时，已有的文件内容不会改变。 [追加、反例与事务重放证据](physical-count-audit.json)

进程级恢复测试覆盖两个退出点。摘要已写入但事务尚未提交时强制退出，重开后仍是原版本。事务提交后立即退出，重开后数据与批次记录都可见，重试同一个请求返回已提交版本。

证明记录失效时，读取和导出直接从权威机组行重算。回归测试将派生摘要改为过期值，确认全量读取仍产生正确的 NULL 及物理行数。

连续修订的证明把每批旧像约束连接到前一批产生的源关系。状态只沿修订前进，证明覆盖已知值计数、出力总和和物理行数。三次完整契约提案均在第一轮通过。另一次分阶段提案重现了删除已知零值的反例和随后修订。

证明记录还检查数值域。机组容量限制在正负 `10^14` 微兆瓦，分组大小受有符号 64 位计数的范围约束，因此汇总值落入可核验的整数范围。候选语句最多含 100 个叶节点。从同一棵语法树生成 Lean 和 DuckDB 表达式，Lean 证明所有中间值也在 `DECIMAL(38,0)` 的范围内，运行端的运算类型为 `HUGEINT`。

在官方示例的真实最后一天数据上又模拟了 20 次需求改值和 20 次机组改值，覆盖 20 个时点区域键。增量状态与全量重算一致。导出后运行轻度截尾模型，79 条预测随输入改变，所有改变都落在时点本身或同日的变化率依赖范围内。此处检验特征传递和回滚，使用的是控制输入。

```sh
python -m net_load.snapshot_audit data/test_input_demo.db examples/receipts/net-load.json --context runs/demo-simulated.parquet --out runs/demo-revision-audit.json
```

对完整历史训练数据库，另用 SQLite 原引擎直接聚合并核对了 701,280 个键的需求、两个计数、新能源总量和净负荷，逐行差异为零。独立查询对原训练库使用只读连接。给定支持的分组大小，SQLite 整数求和可作为第二个引擎的对照。

```sh
python -m net_load context data/train_data.db --state-values --out runs/train-authoritative.parquet
python -m net_load.source_audit data/train_data.db runs/train-authoritative.parquet --out runs/source-audit.json
```
