# 足球事件流中的球员有球参与预测

用预测时刻已可见的 Wyscout 记录，预测指定球队下一次有球动作。当前正式实验同时估计等待时间、执行者、起点九区和动作十三类。当前结果来自英超 2017/18 赛季的 266 场训练和 57 场开发验证比赛。

## 球员感知联合模型与细粒度动作

在相同的 32 条可见历史下，使用精细历史起点的联合模型在 57 场开发集主视图上取得 NLL 1.90663、准确率 31.60%、Macro-F1 10.09%。同条件的球员增强 Seq2Event 分别为 1.91901、31.46%、9.26%。这些数值来自按 Top-1 选型的开发比较。最终 57 场仍封存。[联合与分步打分](onball_participation/results/structured_dev/RESULTS.md) · [精细坐标与六个基线](onball_participation/results/structured_space_dev/RESULTS.md)

随后的研究限于内部 67 场，检查了个人空间档案、传球长短、夺回球权与连续传递，以及历史事件间的空间关系。个人空间档案改善了有球位置判断，但冻结模型后的十三类 NLL 仅降低 0.000026，按比赛配对的 95% 区间跨零。[空间关系](onball_participation/results/structured_relation_internal/RESULTS.md) · [方向信号](onball_participation/results/pass_signal_internal/RESULTS.md) · [冻结回放](onball_participation/results/pass_space_replay_internal/RESULTS.md) · [球权局面与长短](onball_participation/results/pass_phase_length_internal/RESULTS.md)

十九类实验把传球方向与长短等细类直接作为预测目标，保存了两种可见条件下的成绩、混淆矩阵和旧错误流向。主视图中，从粗历史换为细历史，Macro-F1 从 7.03% 升至 7.18%，NLL 从 2.38585 升至 2.39199。后续拟探索用 LLM 根据可见历史与球员参与顺序提出动作子类，再用真实传球方向和有球起点检验预测价值。LLM 标注尚处于研究设想阶段。[十九类词表和结果](onball_participation/results/fine_targets_internal) · [原生标签诊断](onball_participation/results/event_marks_internal)

发布内容包括训练与评分脚本、选型记录、汇总表和已有的逐场配对统计。复算十九类实验需先按实验计划生成正式输入和空间关系回放的逐查询概率，然后建立空输出目录，在 `onball_participation` 中运行 `probe_fine_targets.py --help` 查看五个路径参数。[实验计划](onball_participation/EXPERIMENT_PLAN.md) · [传球局面复算命令](onball_participation/PASS_PHASE_LENGTH.md)

## 未知下一动作时刻的早期开发实验

在本队一次有球动作发生两秒后发起预测，给定球队和查询时刻。57 场开发比赛产生 61,803 条可评分查询。原生历史主视图上，当前球员感知组合的 NLL 为 1.92436、准确率为 31.52%、Macro-F1 为 8.00%。球员增强版 Seq2Event 的对应成绩为 1.91737、31.54%、9.42%。正式运行在开发集评分后结束，最后 57 场留给定型版本。[正式协议与复现入口](onball_participation/FORMAL_PLAYER_PROTOCOL.md) · [六个基线及机制对照](onball_participation/results/formal/development.json) · [时间和参与预测](onball_participation/results/formal/participation_time.json) · [输入可见性审计](onball_participation/results/formal/audit.json)

固定当前模型，在开发集回放中先把各候选球员和区域的动作分数转成概率再加权，Macro-F1 升至 9.25%，NLL 升至 1.93365。此结果来自同一检查点上改变汇总顺序。序列与图编码器的小规模选型另有独立结果。[传中、突破、解围的分支诊断](onball_participation/results/formal/BRANCH_POOLING.md) · [编码器选型结果](onball_participation/results/encoder_pilot/RESULTS.md)

本次发布包含实验脚本、测试与汇总结果。重放逐候选打分需要正式协议生成的检查点、参与概率和开发输入。

## 已知下一动作时刻的开发实验

Unified-LEM 已在 57 场、65,133 个开发动作上完成两种可见条件、三个种子的四组比较。先汇总候选表示再预测的 C 组在主视图的十三类 NLL 为 1.82813，准确率为 34.00%，Macro-F1 为 16.33%。逐候选预测再汇总的 D 组 NLL 为 1.85642。两秒延迟视图也支持 C 组，NLL 较 D 组低 0.01591。[实验协议](onball_participation/LEM_PROTOCOL.md) · [成绩与比赛配对区间](onball_participation/results/lem_transfer/RESULTS.md)

NMSTPP 修正了历史位置组读取对整场候选名单的依赖。重训后，完整模型相对纯基线在全部开发目标上的主视图 NLL 降低 0.12361，两秒延迟视图降低 0.10518。[泄露审计](onball_participation/results/nmstpp_leakage_audit/REPORT.md) · [修正后成绩](onball_participation/results/nmstpp_leakage_audit/refit/RESULTS.md) · [传球方向实验](onball_participation/results/pass_direction_heads/RESULTS.md)

## Seq2Event 开发结果

在 Seq2Event 上，利用预测的球员与区域、个人长期档案和全队共享的近期片段，主视图十三类准确率达到 **36.00%**，两秒延迟视图达到 **34.25%**。表中为三个随机种子的平均值，NLL 越低越好。[完整结果与逐比赛配对区间](onball_participation/results/seq2event_transfer/RESULTS.md) · [预测时点、训练和预定判据](onball_participation/SEQ2EVENT_PROTOCOL.md)

| 模型 | 主视图 NLL | 主视图准确率 | 两秒延迟 NLL | 两秒延迟准确率 |
|---|---:|---:|---:|---:|
| Seq2Event 十三类基线 | 1.8623 | 32.90% | 1.9119 | 31.62% |
| 加长期个人档案及球员与区域预测 | 1.8220 | 33.94% | 1.8734 | 32.33% |
| 长期档案＋全队共享近期片段 | 1.7640 | 36.00% | 1.8304 | 34.25% |
| 长期档案＋按候选人位置组读取近期片段 | 1.7622 | 36.11% | 1.8312 | 34.22% |

共享片段在两个视图都有收益。改为按位置组读取后，主视图 NLL 再下降 0.00186，延迟视图上升 0.00079。后续实验以共享片段版为基线，研究候选球员在不同区域的传球习惯能否改善前传、回传、横传、原地的区分，并检验它对全部动作预测的影响。[方向诊断与下一轮计划](onball_participation/EXPERIMENT_PLAN.md#普通传球方向的下一轮实验)

## 当前实验

- [研究概要](onball_participation/RESEARCH_OVERVIEW.md)与[实验计划](onball_participation/EXPERIMENT_PLAN.md)说明候选名单、历史可见性、比赛切分和评估方法。
- [个人区域历史的四组对照](onball_participation/results/RESULTS.md)显示，本场个人历史贡献了联合预测改善的大部分。
- [位置监督与执行者联合训练](onball_participation/results/joint_training/RESULTS.md)在主视图将执行者 Top-1 从 31.70% 提高到 32.21%。[训练协议](onball_participation/JOINT_PROTOCOL.md)描述共享表示、梯度对照和三种子的复算方法。
- 第三轮把普通传球细分为前向、后向、横传和原地。主视图上，以个人动作倾向替换位置组倾向，十三类事件 NLL 从 1.8044 降至 1.7981，约 85% 的改善来自区分动作大类。两种视图共训练 30 组模型，报告包含方向召回率、事件混淆及组内交换对照。[十三类事件结果](onball_participation/results/event13/RESULTS.md) · [实验协议](onball_participation/EVENT_PROTOCOL.md)
- 上一脚传球的完整记录已交付时，开放其方向可改善下一事件预测。严格实时协议单独保留“方向未知”。[已交付传球对照](onball_participation/results/direction/event/RESULTS.md) · [球员历史与参与预测](onball_participation/results/direction/player/RESULTS.md)
- 球队和本场状态的实验比较了参与区域与同区域内的动作选择，并检验谁执行了可见历史动作。[球队与比赛的位置效应](onball_participation/results/team_match_position/study/RESULTS.md) · [候选人的动作修正](onball_participation/results/residual_actions/RESULTS.md) · [历史动作归属](onball_participation/results/action_ownership/RESULTS.md) · [近期动作片段](onball_participation/results/player_fragments/RESULTS.md)

## 历史结果

- [五任务 HGT 对照与消融](historical_results/five_task_hgt/tables.md)和[早期训练曲线](historical_results/five_task_hgt/early_training.md)记录了图与顺序模型的比较。
- [起点未知的事件预测](historical_results/type_unknown_start.md)、[已知起点对照](historical_results/type_known_start.md)及[球员模型结构比较](historical_results/england_structures.md)保留了早期任务定义下的开发结果。旧视图曾用目标起点筛选重合记录，其成绩与当前视图单列。
- [十类动作混淆矩阵](event_type_diagnostics/confusion.png)、[逐格计数](event_type_diagnostics/confusion.csv)及[技术标签诊断](event_type_diagnostics/tag_granularity.json)支持动作细分与球员信息的分析。早期诊断的详细数值见[结果表](event_type_diagnostics/results.json)。

## 使用方法

复算 Unified-LEM 的开发成绩只需要已归档的 24 份逐动作概率。从仓库根目录运行以下命令。归档中的概率、标签、动作编号和名单覆盖标记均保留原精度。训练入口与数据准备见[实验协议](onball_participation/LEM_PROTOCOL.md)。

```bash
cat archive_parts/lem_scoring/predictions.tar.xz.part-* | tar -xJf -
(cd onball_participation && OPENBLAS_NUM_THREADS=1 python -B score_lem_transfer.py --out results/lem_transfer)
```

在仓库根目录安装 `scene_regularity_release/requirements.txt` 的依赖和与运行环境匹配的 PyTorch 2.6。复算 Seq2Event 开发结果只需 CPU。从仓库根目录解包评分输入后，评分脚本读取 24 份逐动作预测、起点坐标及每个种子的选轮校准记录，生成结果表、逐场统计和配对区间。

```bash
cat archive_parts/seq2event_scoring/inputs.tar.part-* | tar -xf -
cd onball_participation
OPENBLAS_NUM_THREADS=1 python score_seq2event_transfer.py --out results/seq2event_transfer
```

在同一目录执行以下命令可复算最初三轮实验，并准备参与模型使用的两个输入视图。分片包含逐动作十三类标签，第三轮的输入目录另附比赛日期与验证动作子类。

```bash
cat results/view_parts/main.npz.part-* > results/main.npz
cat results/view_parts/lag.npz.part-* > results/lag.npz
python evaluate.py --results results
python evaluate_joint.py --runs results/joint_training --first-round results
python evaluate_events.py --data results --runs results/event13 --events results/event13/inputs/events_in.parquet
```

重训 Seq2Event 四组模型时，在已合并上述两种视图的基础上，再解包训练期参与概率、近期片段和非测试比赛表。以下命令从 `onball_participation` 目录运行，在一个新目录中保存单 GPU 重训结果。

```bash
cat ../archive_parts/seq2event_training/inputs.tar.part-* | tar -xf - -C ..
model_root=../scene_regularity_release/data/processed/England_nontest
python build_seq2event.py --model "$model_root/model" --runs results --out results/seq2event_replay
python run_seq2event_transfer.py --model-root "$model_root" --runs results --out results/seq2event_replay --devices 0
```

各模型的训练期分支打分矩阵由重训生成。仓库保留了最新实验的权重、开发预测和复算所需输入，前序研究以结果表、汇总统计和训练记录为主。

如需从原始记录重新建表，把 Wyscout 数据放入 `scene_regularity_release/data/raw/`，保持 `events/events_England.json`、`matches/matches_England.json` 和 `entities/{teams,players}.json` 的目录结构。从仓库根目录执行以下命令，再按实验计划建表并检验输入扰动。

```bash
cd scene_regularity_release
python src/build_actions.py --config configs/data/England_nontest.json
python src/build_model_data.py --config configs/model/England_nontest.json
```
