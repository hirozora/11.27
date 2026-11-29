# Unified-LEM 的十三类事件实验

已知球队、半场和查询时刻，预测下一次开放比赛有球动作。A 使用三条历史，B 使用 32 条。C 在 B 的信息上增加球员和区域资料，先加权汇总 196 维候选表示再解码。D 在每个候选分支解码并归一化十三类概率，再按相同权重求和。C、D 的事件网络结构、参数量、初始化、抽样、监督和搜索预算相同。四组均使用三层 196 单元、ReLU、0.3 dropout。公开数据的任务适配采用原作的逐字段遮蔽、统一词表和 sigmoid 类别权重。[会议原文](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/preprints/2025/ads/preprint_ecml_pkdd_2025_ads_1275.pdf) · [作者代码](https://github.com/nvsclub/LargeEventsModel/tree/7c09ef8d10afd3883fefb616f0e09981e47fa614)

## 输入与预训练

| 表格位置 | 内容及可见条件 |
|---|---|
| 当前六字段 h、e、x、y、t、a | 正式预测只填查询队主客场指示 h，其余填 −1。训练按 e、x、y 的顺序开放此前的真值，仅对有效起点计坐标损失。 |
| 上条记录的半场、分、秒 | 从最近可见记录的半场和半场内时间计算。空窗口填 −1。 |
| 双方比分、红牌、黄牌累计 | 六个位置均填 −1。 |
| 查询条件 | 查询半场、半场内秒数除以 3600。 |
| 历史六字段，最近在前 | 主客场、公开子类固定编号、原记录方坐标系中的有效起点、同半场相邻可见记录的秒差（取整并截断到 100）、未知结果。缺失位置和填充用 −1。动作编码使用仓库的公开子事件词表；普通传球保留其可见子类。A 将第 4 至 32 项整体遮蔽。 |
| 候选人 × 九区 | 八维位置组、九区指示、向位置组平滑 50 次的十三类中心化对数档案、22 维当场可见履历和联合参与概率。球员编号用于对齐，候选顺序同步置换不影响预测。 |

原始历史先按 main 或 lag 的两秒规则截取。比分、结果标签及目标动作终点均不进入正式预测表。目标端点只用于构造十三类标签。冻结参与模型中较早传球方向遵循已有确认规则。跨比赛角色和档案按 88、199、266 场完整训练前缀冻结。归档中的来源编号与已有审计的 32 步历史逐行核对。

## 时间切分及训练

最早 70 场拟合、随后 18 场选轮，再用前 88 场的 99,031 个目标重新预训练。多字段模型对每个有效字段使用 101 输出独热 BCE，各动作内平均。后续 111 场用于事件目标拟合，67 场用于选轮及拟合温度，选定配置从同一预训练权重在 178 场重训。训练只优化边际十三类 NLL。B、C、D 使用同一 32 步起点，候选投影从零初始化。分支维共享 dropout 掩码，参与模型全程独立冻结。

Adam 预训练学习率 0.001，首个种子分组比较事件学习率 0.0003 与 0.001，另外两个种子沿用所选学习率并独立选轮。种子 20260715 至 20260717。每轮每场抽取 128 个目标，批量 256，梯度范数上限 5。最多 120 轮，每四轮用自然频率事件 NLL 选轮。温度在 2 的 k/32 次幂上按内部 NLL 选择，k 从 −32 到 32，作用于最终混合概率。

## 评分与复算

主样本为开发期 57 场的 65,133 个已标注动作，同时报告名单内样本。主比较为 C 减 D 的 NLL。先平均配对种子差值，再按比赛配对重抽 10,000 次。主视图 95% 区间下界大于零且 lag 点估计同向时，判为开发集支持。报告准确率、Macro-F1、折叠十类 NLL、普通传球条件方向 NLL。C、D 另做同队同位置组内的长期档案轮换，保留候选履历和参与概率。

从 onball_participation 运行。全流程使用新的输出目录。train 阶段接已完成的建表，confirm 阶段接已完成的两个首种子训练目录。

```bash
python -B -m unittest test_lem_transfer
python -Bu run_lem_transfer.py --model-root ../scene_regularity_release/data/processed/England_nontest \
  --raw-root ../scene_regularity_release/data/raw --runs results --out results/lem_transfer_replay --devices 0 1 2 3
```

每组保存预训练与事件权重、选轮曲线、温度搜索、按事件编号排列的原始和校准概率。评分生成 RESULTS.md、summary.json 和逐比赛统计，封存测试不参与此流程。

## 从 GitHub 归档准备训练输入

按仓库首页合并两个主视图，并解包 Seq2Event 的 scoring 和 training 分片。将 Wyscout 的 matches/matches_England.json 和 entities/players.json 放在 scene_regularity_release/data/raw 下对应的位置。三个时间前缀的参与模型权重随仓库保存。266 场的核对表来自 scoring 分片，88 和 199 场的核对表可从 training 分片恢复。以下命令从 onball_participation 目录运行。

```python
from pathlib import Path
import numpy as np

root = Path("results")
for view in ("main", "lag"):
    with np.load(root / f"{view}.npz") as data:
        matches = data["match"]
    for seed in (20260715, 20260716, 20260717):
        for n in (88, 199):
            rel = Path(f"{view}_{seed}") / str(n) / "inputs.npz"
            with np.load(root / "action_ownership" / rel) as src:
                dest = root / "seq2event_transfer" / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez(dest, match=matches[src["rows"]], **dict(src))
```
