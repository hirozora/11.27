# 上一脚方向与球员参与历史实验

本轮使用英超开发划分。所有查询在目标动作发生前给出球队与时刻。主视图只使用严格早于目标的记录，最近两秒限于本方可见有球动作。两秒延迟视图只使用距目标严格超过两秒的记录。

## 输入与评分口径

历史窗口按原规则取最近 32 条记录，与已有建表的逐行 token 核对。为每条可见记录保存其执行人在当前球队候选名单中的槽位，其他情况记为 -1。方向码 1、2、3、4 分别表示前向、后向、横传、原地。0 表示未提供方向。原始动作子类和填充掩码另外保留。四方向复用十三类标签的 105 × 68 米球场、45° 边界及有效端点规则，坐标始终来自传球本身。给球员模型使用较早传球方向时，要求同半场内已经出现时间严格更晚、且对该查询可见的传球、射门或 Touch。这是对动作已完成的操作性假设。最后一条记录的严格方向始终未知。

**事件对照。** 仅选择真实执行者可达，且最后一条可见记录是同半场本方普通传球、其执行者仍在当前候选名单的目标。两组均假定该脚完整记录已交付。遮蔽组输入普通传球 token，开放组将该 token 细分成四个方向，起点区域、时间、球队信息及其他历史记录完全相同。两个模型使用同一扩展词表，按相同种子初始化，四个新 token 的初始嵌入复制自普通传球。其余结构、冻结的球员与区域概率、训练日之前的个人倾向、条件事件头训练方式沿用[十三类事件协议](EVENT_PROTOCOL.md)。用相同样本重新训练两组，验证混合分布按下一目标的十三类 NLL 选轮。主视图训练／验证为 160,237／33,594，延迟视图为 142,116／29,678。主比较为遮蔽减开放。已有严格模型对同一子集另作参考。将四种普通传球概率合并计算粗类损失，在实际普通传球上归一化计算条件方向损失。

**球员对照。** 三个二元开关依次为 A 历史动作归属、D 较早传球方向、S 下一动作类型损失回传。各候选人使用共享的单层 32 维 GRU。每一步编码原始子类及球队归属、起点九宫格、时间间隔、四维方向指示和一位执行者标记。隐藏未开放的字段时置零。跳过左填充，空历史输出零向量。将 GRU 输出与原有 64 维局面、22 维本场履历和八维位置组拼接得到候选人表示。执行者与条件区域头均训练，十三类辅助头在 S 关闭时对共享表示停止梯度。三项交叉熵等权，区域与动作监督仅作用于实际执行者分支。GRU 使用 CUDA bfloat16 自动混合精度，其余计算使用 float32。

所有运行沿用三个种子及同一视图内的逐场轮转抽样，每场每轮 128 个动作，批大小 256，120 轮，每四轮验证。使用原 AdamW 日程和梯度裁剪。球员模型按执行者 NLL 选轮。主比较为 000 与 100，另计算各因素在其余开关上的平均配对改善与交互。正的二阶交互表示同时开启两项时的改善超过各自单独改善之和。换执行者分项限于上述可见普通传球之后实际换人的动作，去掉原执行者再归一化候选概率。原地组单报支持数。下游事件评分将各组概率送入同一个已冻结的个人事件头。所有区间按比赛配对重抽 10,000 次，反映开发验证比赛间波动。

## 复算

从本目录运行，训练命令的输出位置须为新的运行目录。先准备既有两个视图和六个十三类实验上游归档。以下命令依次生成输入、训练、评分。

```bash
model=../scene_regularity_release/data/processed/England_nontest/model
raw=../scene_regularity_release/data/raw/events/events_England.json
runs=results/direction
python -B -m unittest test_direction test_event_inputs
python build_direction.py --model "$model" --raw "$raw" --views results --out "$runs/inputs"
for view in main lag; do
  for seed in 20260715 20260716 20260717; do
    python train_direction.py --data "results/$view.npz" --history "$runs/inputs/$view.npz" \
      --participants "results/event13/${view}_${seed}/participants.npz" --matches "$model/matches.parquet" \
      --out "$runs/event/${view}_${seed}" --device cuda:0 --seed "$seed"
    for arm in 000 001 010 011 100 101 110 111; do
      python train_marked.py --data "results/$view.npz" --history "$runs/inputs/$view.npz" \
        --out "$runs/player/${view}_${seed}/$arm" --device cuda:0 --seed "$seed" --arm "$arm"
    done
  done
done
for experiment in event player; do
  python score_direction.py "$experiment" --data results --runs "$runs" --matches "$model/matches.parquet"
done
```

事件运行保存配对事件 ID、输入方向、真实十三类、逐动作概率、曲线和权重。球员运行保存候选顺序、球员与区域联合分布、曲线和权重，评分时再输出冻结事件头的逐动作概率。每个实验的汇总目录包含 RESULTS.md 与逐种子差值及区间的 summary.json。

## 历史动作归属如何影响下游事件

在 000 和 100 的六对归档上，可将球员－区域联合概率拆为执行者概率和给定执行者的条件区域概率。固定同一个个人事件头，分别只更换执行者概率、只更换区域概率，或两者都更换。对两种替换顺序取平均得到两项可加的 NLL 变化。另外固定 000 的区域头，按每次查询上两组概率差的绝对值之和除以二，分别度量执行者和动作类型分布移动了多少。原来的 `personal` 归档用于核对预测并单列比较。[执行者、区域与事件的配对诊断](results/direction/player/marker_transfer.json)

```bash
python -B score_marker_transfer.py --data results --runs results/direction \
  --matches ../scene_regularity_release/data/processed/England_nontest/model/matches.parquet \
  --out results/direction/player/marker_transfer.json
```
