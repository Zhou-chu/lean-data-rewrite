# 相关开源实现与本项目的接点

| 实现 | 已有能力 | 对本项目的启发 |
| --- | --- | --- |
| LeanDojo-v2 / Pantograph | 可追踪 Lean 仓库、生成整段证明，或用 Pantograph 与逐步策略状态交互 | 适合接入有复杂证明义务的规则。当前两个规则族可以复用受版本控制的证明模板，提案器探索候选算法，定理类型和公理审计由家族控制。 [实现与证明搜索接口](https://github.com/lean-dojo/LeanDojo-v2#proof-methods) |
| lean4-skills / lean-lsp-mcp | 前者组织证明审查与推导流程，后者经 Lean Language Server 提供交互式目标与诊断工具 | 本地用它们检查新引理和公理依赖。发布路径在独立进程中用固定 Lean 版本重验，没有交互环境依赖。 [lean4-skills](https://github.com/cameronfreer/lean4-skills) · [lean-lsp-mcp](https://github.com/oOo0oOo/lean-lsp-mcp) |
| Feldera / DBSP | 增量编译输出的流式电路接收插入、删除并产出视图变化。项目把数据格式、执行电路与持久化状态分别建模 | 净负荷采用同类带符号变化语义，额外记录受影响机组的旧像和预期快照版本。本项目可在课题数据中观察这一条窄规则的等价与工程表现。 [SQL 到 DBSP 的示例](https://github.com/feldera/feldera/blob/main/sql-to-dbsp-compiler/using.md) · [持久化设计](https://github.com/feldera/storage-design) |
| VeriEQL | 支持给定完整性约束和有限实例的 SQL 等价核验，可生成可执行的反例；其仓库区分反驳与有界核验 | 本项目将 NULL 与存在标记放进具体反例，随后用普遍量化的 Lean 等式核验候选。SQL 语义由结构化适配器、有限域检查和实际引擎对照连接。 [工件与实验](https://github.com/VeriEQL/VeriEQL) · [OOPSLA 论文](https://web.eecs.umich.edu/~xwangsd/pubs/oopsla24.pdf) |
| ProvSQL 查询溯源形式化 | 形式化普通查询与注释查询的对应，以及查询求值与代数同态交换的条件 | 可用类似的证明接口描述适配器保留哪些信息。对于当前净负荷，保留已知值数和物理行数的证明，比只比较总量更容易说明 NULL 的语义。 [Lean 实现与定理索引](https://github.com/PierreSenellart/provenance-lean) |

这些实现对应一条可复用的检查链。模型可以探索受限语言中的候选，Lean 负责等式及前提，数据库负责实际事务和可见快照，预测验证使用相同的历史时间切分。若将来扩展到更多 SQL 算子，最有信息量的独立证据是把解析后的查询子集和运行数据库的建立、比较步骤都纳入对照，再在此处使用与新算子匹配的语义证明。

[本项目的实现与结果](engineering-report.md)
