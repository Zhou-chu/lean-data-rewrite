# 评分函数与预测组合

本研究使用原始价格单位上的课程损失比较模型。不同历史月份的实际价格能量可能相差很大，所以先按各月、各区域能量形成比值，再对月份取平均。合并原始标签后仅除以一个长区间总能量会改变月份的相对权重。

## 多模型精确改写

设基准预测为 $p_0$，另两个预测与它的差为 $d_1=p_1-p_0$、$d_2=p_2-p_0$。以 $r=y-p_0$ 表示基准残差。混合系数写作 $(1-(k+l)/g,k/g,l/g)$，其中 $0\le k,l$ 且 $k+l\le g$。在量化整数域中，乘以 $g^2$ 的逐行平方损失等于

$$g^2r^2-2gk\,rd_1-2gl\,rd_2+k^2d_1^2+2kl\,d_1d_2+l^2d_2^2.$$

因此每个区域、每一折只保存六个矩和一个标签能量。Lean 证明逐行等价，并将其提升到列表汇总。Python 枚举整数权重网格时用有理数比较各折归一化损失。三顶点对应单模型输出，所以共同权重的网格最小值在同一折上的经验损失不会高于任一顶点。

分地区允许不同权重时，非负区域权重保证经验最小值不高于共用权重。收缩到共同权重会改变优化目标，用留出数据检验它是否减少采样误差。历史多个折的离线预测只用于拟合权重，当前折的标签只进入评分。交叉拟合方案还能将组成模型重新拟合到当前截止日，避免为校准长期搁置最新的训练标签。

## 为什么比较简单混合

总误差包含组成模型误差的交叉项。相关误差使参数化混合可能受训练月份影响。Lean 中的 `blend_variance_bound` 给出一个逐行上界。非负混合的平方误差不超过组成模型按同样权重加权的平方误差，但最小单模型仍可能更好。比较对象涵盖简单等权、单月精确校准和三个月折外校准。

这一设计沿用预测组合的统计动机，也把电价文献的约束最小二乘和基准比较落到课程评分上。相似日候选仅对预先可知的净负荷、需求和可用容量做匹配，取更早历史日的价格曲线。它的信号来源与树模型不同，可借助独立留出检验误差协方差带来的收益。 [Bates 与 Granger](https://doi.org/10.1057/jors.1969.103) · [电价组合研究](https://www.sciencedirect.com/science/article/pii/S0140988314001716) · [Lago 等的电价基准](https://doi.org/10.1016/j.apenergy.2021.116983) · [相似日的电价研究](https://www.sciencedirect.com/science/article/pii/S0306261924012467)

## 复现

```sh
python -m net_load.boosting_study loss-study runs/train_features.parquet runs/train-net.parquet --out runs/boosting_loss.json
python -m net_load.analog_study loss-study runs/train_features.parquet runs/train-net.parquet --out runs/analog_loss.json
python -m net_load.simplex_study loss-study runs/train_features.parquet runs/train-net.parquet --out runs/simplex_loss.json
python -m net_load.crossfit loss-study runs/train_features.parquet runs/train-net.parquet --out runs/crossfit_loss.json
```

上述模型比较使用 256 组 12 日子集。把这组随机抽样用作同一历史月的敏感性分析，配对每个候选的日期。各次抽样有日期重叠，报告的分位数描述历史子集风险，不当作独立试验的统计置信区间。
