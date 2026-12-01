# 普通传球长短、局面与个人方向选择

使用第 1–199 场建档，第 200–266 场冻结回放。日期、场次顺序、候选球员序号和角色分组均沿用 equal 轨道。主视图与两秒延迟视图单独建档。事件时间窗由原模型的函数重建，逐条核对动作 token。两秒是对原始拦截标记交付时间的实验约定，Wyscout 数据未提供独立交付时间。

普通传球按各自端点在 105 × 68 米球场上的距离分为不超过 12 米和超过 12 米。原地另计。只有每个目标最早一次查询进入建档与描述统计，回放使用全部可评分查询各自的观测前缀。连续传递以相邻两个可见时间组各含一条本队传球为准。刚夺回要求最后可见的单条记录为含 1401 标记的本方开放有球动作。两组均要求最新记录严格早于查询两秒，连续传递的两脚都须无拦截标记。

对每个位置、角色或球员，分别估计长短概率、给定长度的三种移动方向概率，以及直接预测方向的对照表。总体区域表各格加一。各层沿用 50 个伪观测，个人局面表的先验为本人的常态分布乘以角色在该局面的相对变化，再归一化。各档案先对两种可能距离求和，然后用该局面方向分布除以同一档案的常态方向分布。这个比值只修正冻结模型各时间、人、区分支内的三个移动方向。未知局面、名单外候选人使用原判断，个人在该局面和区域没有记录时使用角色修正。两种直接预测方向的模型使用相同的修正规则。

## 复现

在 onball_participation 下运行，out 取新建的空目录。每个视图会读取三个现有检查点并分别回放，没有模型拟合步骤。

```bash
out=results/pass_phase_length_repeat
mkdir "$out"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for view in main lag; do
    python pass_phase_length.py --view "$view" --device cuda:0 \
        --formal results/formal --relations results/structured_relation_internal \
        --events ../scene_regularity_release/data/processed/England_nontest/model/events_in.parquet \
        --raw ../paper_1/Phase_1/data/whyscout/raw/events/events_England.json --out "$out"
done
python score_pass_phase_length.py --out "$out"
python -m pytest -q test_pass_phase_length.py
```

逐查询归档依次保留原模型、角色、个人长短、完整个人、直接方向角色、直接方向个人的十三类概率。summary.json 包含两种视图和各局面的配对区间，by_match.npz 保留逐场逐种子统计。内部结果见 [结果报告](results/pass_phase_length_internal/RESULTS.md)。
