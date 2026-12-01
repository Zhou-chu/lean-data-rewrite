# 净负荷规则的 Lean 推导练习

## 从有歧义的输入开始

先用三个最小值写出参考语义。整行缺席是 `none`，现存 NULL 是 `some none`，已知零是 `some (some 0)`。用 `KeyedRevision.imageRows` 将三个例子转成列表，可以看到行存在性与值存在性各自位于哪一层。`replay_adapter` 覆盖新增零和已有值转 NULL。运行下面的实验后，在删除唯一零值的反例里比较总和与观测计数。

```sh
python -m rewrite_lab search --binding net-load.revision-v1 --replay examples/net_load_candidates.json --out runs/net-load
```

## 先证明可重复使用的等式

从 `MarketPrice.NetLoad.summary_perm` 开始。用 Lean 诊断检查置换的 `swap` 构造器。在该处加法已经有结合律，余下恰好是状态两个字段的交换律。把这个引理应用到 `KeyedRevision.batch_summary_correct` 时，先按 touched 谓词将列表分成保留行与旧像，再对一个区域时点过滤，最后求总和。旧像可以具有不同顺序，前提直接写成 `List.Perm`。

`KeyedLedger.ValidLedger` 的索引记录初始源关系和最终源关系。构造下一步时，旧像证据指向前一批产生的源关系。因此在证明中只需归纳一次，`patch_state_correct` 已经承担了每一批的整数部分。 [键与批次定义](../MarketPrice/KeyedRevision.lean) · [跨批次证明](../MarketPrice/KeyedLedger.lean)

## 把数学域写进运行绑定

从两个表达式中间结果的界开始，优先证明叶节点个数和输入界可推出加减法中每层的结果界。对一个具体候选，先化简 `leafCount` 对应的树，再用 `decide` 检查具体节点数量。绑定生成的小定理随后检查 `eval` 与同一语法树生成的算式一致。SQL 中的字面量显式转换为 `HUGEINT`。后一条决定了具体引擎使用的算术类型。 [通用范围证明](../MarketPrice/BoundedArithmetic.lean) · [候选生成与适配器](../net_load/rule.py)

```sh
lake env lean MarketPrice/BoundedArithmetic.lean
python -m rewrite_lab verify --binding net-load.revision-v1 runs/net-load/receipt.json
```

本地的 `lean-lsp-mcp` 可在归纳或重写后检查目标，也可对完整声明执行公理核验。仓库的 `lake build` 开启警告即错误，最终发布由独立进程重验。验证过的另一个候选保留了 `16 - 16` 的中间项，适合观察最终相等与中间值范围为何各有证明义务。

## 用同一个方法思考损失

定义“单个子集系数”时，用输入是否入选决定当天是否贡献，区域标签能量放在分母。先用分配律处理一个子集，再对所有子集归纳得到可交换的有限和。日系数就可以重用在评分和训练上。训练中的所有系数从历史标签计算，课程示例只进入预测。 [有限和与二次校准](../MarketPrice/DaySetLoss.lean) · [实际损失与适配器](metric-training.md)
