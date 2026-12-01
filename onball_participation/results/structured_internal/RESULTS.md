# 内部 67 场的球员感知实验

三个种子，固定第 120 轮，未校准。

| 模型 | NLL | Top-1 | Macro-F1 |
|---|---:|---:|---:|
| anchor | 1.93588 | 30.96% | 9.16% |
| team_factor | 1.93042 | 31.17% | 8.21% |
| person_factor | 1.93032 | 31.19% | 8.21% |
| team_joint | 1.93032 | 31.27% | 8.91% |
| person_joint | 1.93014 | 31.25% | 8.93% |

按预定规则入围的结构为 **team_joint**。

| 参与权重与条件动作来源 | 查询数 | NLL | Top-1 |
|---|---:|---:|---:|
| team_factor/known_person | 71486 | 1.83099 | 34.32% |
| team_factor/known_zone | 71486 | 1.81351 | 33.22% |
| team_factor/known_both | 71486 | 1.76784 | 35.27% |
| team_factor/official | 72232 | 1.93042 | 31.17% |
| team_factor/comparable | 71486 | 1.92972 | 31.33% |
| team_factor/seen | 54405 | 1.90955 | 32.35% |
| team_factor/unseen | 17081 | 1.99398 | 28.09% |
| person_factor/known_person | 71486 | 1.83016 | 34.32% |
| person_factor/known_zone | 71486 | 1.81477 | 33.19% |
| person_factor/known_both | 71486 | 1.76769 | 35.29% |
| person_factor/official | 72232 | 1.93032 | 31.19% |
| person_factor/comparable | 71486 | 1.92964 | 31.35% |
| person_factor/seen | 54405 | 1.90913 | 32.36% |
| person_factor/unseen | 17081 | 1.99495 | 28.12% |
| team_joint/known_person | 71486 | 1.82943 | 34.31% |
| team_joint/known_zone | 71486 | 1.81292 | 33.17% |
| team_joint/known_both | 71486 | 1.76972 | 35.15% |
| team_joint/official | 72232 | 1.93032 | 31.27% |
| team_joint/comparable | 71486 | 1.92953 | 31.43% |
| team_joint/seen | 54405 | 1.90973 | 32.39% |
| team_joint/unseen | 17081 | 1.99259 | 28.37% |
| person_joint/known_person | 71486 | 1.82849 | 34.38% |
| person_joint/known_zone | 71486 | 1.81563 | 33.09% |
| person_joint/known_both | 71486 | 1.77102 | 35.14% |
| person_joint/official | 72232 | 1.93014 | 31.25% |
| person_joint/comparable | 71486 | 1.92934 | 31.40% |
| person_joint/seen | 54405 | 1.90921 | 32.37% |
| person_joint/unseen | 17081 | 1.99345 | 28.32% |
| weights=team_factor/actions=person_factor | 72232 | 1.93029 | 31.20% |
| weights=person_factor/actions=team_factor | 72232 | 1.93045 | 31.17% |
| weights=team_joint/actions=person_joint | 72232 | 1.93027 | 31.23% |
| weights=person_joint/actions=team_joint | 72232 | 1.93014 | 31.26% |
| weights=team_factor/actions=team_joint | 72232 | 1.93008 | 31.23% |
| weights=team_joint/actions=team_factor | 72232 | 1.93056 | 31.19% |
| weights=person_factor/actions=person_joint | 72232 | 1.93009 | 31.19% |
| weights=person_joint/actions=person_factor | 72232 | 1.93029 | 31.23% |

逐场配对差值及区间、逐类精确率与召回率、横传混淆和梯度结果见 [完整数据](internal_report.json)。
