# A0 Shared-L1 梯度冲突审计

三个 A0 原始训练 checkpoint（epoch 24），仅训练数据。64 个共同 batch，train 三组 dropout + eval 对照。
没有优化步骤，没有 Refit/TC，没有验证或测试数据访问。统计仅描述末轮固定批次的局部几何，不证明历史负迁移或 PCGrad 收益。

| 重点任务对 | train 平均 cosine | train 负值比例 | eval 平均 cosine | 稳定局部冲突 |
|---|---:|---:|---:|---|
| event_player | +0.1077 | 12.3% | +0.1275 | False |
| position_player | +0.1016 | 7.8% | +0.1034 | False |
| event_time | +0.0449 | 26.7% | +0.0495 | False |

稳定标记要求至少两个种子中：三个 train 重复均中位数<0且负值比例>50%，eval 同样满足；它不是方法成功门槛。

| 任务 | train 加权范数占比 | 加入 Player 后方向翻转比例 | Player / 自身下降贡献（均值） |
|---|---:|---:|---:|
| event | 8.3% | 1.6% | +1.0534 |
| time | 4.3% | 15.8% | +0.0952 |
| position | 4.8% | 0.9% | +1.8482 |

![Cosine](cosine_heatmaps.png)

![Weighted norms](weighted_norms.png)

![Direction flips](direction_flips.png)

汇总先平均种子内重复，再对三个种子等权平均。*_by_seed_repeat.csv 保留全部 seed/dropout/eval 方向；总体 median/P10/P90 是这些分组统计的等权平均，不是独立样本总体分位数。
范数占比不是方差解释量；去掉 Player 是同一点的代数对照，不是重新训练消融。D=g·H 的解释只针对足够小的普通梯度下降方向，不等同于 AdamW。
N/A 表示整组梯度或比较方向范数≤1e-12；未将其记作零 cosine。没有将重复 dropout、种子或 batch 当成独立比赛计算显著性区间。
没有自动启动梯度干预实验；后续需结合逐种子冲突、幅度及方向抵消决定是否另行设计。
