# 面向多实例寻物的 JEPA 选路与观察位选择

## 当前开发入口

[研究边界、模型与训练设计](research/rgb_frontier/README.md) · [RGB 选路接口](research/rgb_frontier/route.py) · [离线接口测试](research/rgb_frontier/test_route.py)

新实验固定 Qwen3.8-Flash，文本 ManyON 使用论文 800 步口径。新主线只在原版决定探索并给出多条可行路线时进行排序。定位和地图从 RGB 估计，继续由原系统处理识别、分割、去重和上报。当前阶段完成了候选接口的离线检查。目标条件预测训练与独立复看消融尚未完成。

## 历史整机冻结版

[冻结版代码与复现入口](paper/README.md) · [任务配置](paper/configs/) · [评测清单与验收](paper/evaluation/) · [开发任务记录](paper/results/) · [原始材料许可](NOTICE.md)

系统根据语言要求，在有限动作预算内寻找多个不同的物体。上层模型和地图安排区域探索，JEPA 预测绕行或换位后的新视野。Sol 与 SAM 核验真实观测，系统将图像和几何证据绑定到同一实例，再接近并上报。

![原版与改进系统示意](paper/figures/architecture_en.svg)

### 复现冻结实现

1. 从 [代码索引](paper/src/) 了解地图、主动复看、可达性与上报模块，训练方法见 [training](paper/training/)。
2. 在仓库根目录执行 `python -B paper/tests/check.py`，可核对源文件散列和评测清单逻辑，无需连接模型服务或载入场景。
3. 完整导航使用授权环境。先核对[冻结环境](paper/ops/REPRODUCIBILITY.md)与[原版预检](paper/ops/NATIVE_PREFLIGHT.md)，再按方法和回合检查缺口。已有完整结果均复用，任务得分不参与调度。

冻结范围为 MOST-Bench 文本 ManyON 的 300 个回合。开发案例、局部离线验证和新版本冷启动结果分别记录。开发对照的上层模型不同，不能从中单独估计 JEPA 的作用。

## 历史研究记录

以下材料记录了历次路线选择实验、先验研究和原始配置。历史结果与各自冻结的模型、传感输入和协议绑定。

[多路线 JEPA 选路与仿真验收](experiments/jepa_object_search/jepa_variable_v16/README.md)

[环境先验、长程 JEPA 选路与本屋记忆](experiments/jepa_object_search/environment_prior_v13/README.md)。在 HSSD 隐藏目标寻物中，通过预测候选路线的未来环境安排探索，报告同等步数下发现第一和第二个实例的表现。

机器人按文本要求在同一栋房屋中寻找多个不同实例，例如找到三把黑色的椅子。系统以 MOST-Nav 为基线。VLM 决定何时探索、访问目标、上报或结束。研究聚焦它决定探索的时刻：给定相同的移动预算，预测哪个可达前沿更可能让机器人看清一个尚未确认、且符合查询的实例。

| 阅读入口 | 内容 |
|---|---|
| [目标条件选路训练](experiments/jepa_object_search/goal_conditioned_v12/README.md) | 目标条件 JEPA、实走后的在线改选、未用房屋表现与接管条件 |
| [首轮训练与后续研究路线](experiments/jepa_object_search/TRAINING_ROADMAP.md) | 同起点采集与训练、跨物体类别泛化、RSI 经验修正和服务器自动启动入口 |
| [研究问题与训练设计](experiments/jepa_object_search/RESEARCH_PLAN.md) | JEPA 接在哪一步、如何取得同一起点的多个未来，以及如何与直接打分模型比较 |
| [MOST-Nav 基线的前 16 个回合](experiments/jepa_object_search/pipeline/baseline_snapshot_16.md) | 路线覆盖、相机曝光、有效报告和重复报告的实测区别 |
| [仿真链路与对照方法](experiments/jepa_object_search/pipeline/README.md) | Habitat、VGGT-SLAM、原版导航、方向接口与评分器的验收范围 |
| [训练与开发材料](experiments/jepa_object_search/README.md) | HSSD 配对分支、Blender 受控场景、视觉预测先导实验 |
| [冻结评测与离线诊断代码](experiments/jepa_object_search/mapping_runtime/README.md) | 原版基线批量执行、按回合配对、轨迹核验和指标汇总 |

早期工程评测选用 MOST-Bench 的 300 个文本 ManyON 回合，类别、属性各 150 个，当时每回合最多执行 300 个动作。该批次的数据不并入新口径。基线和方向模块共用冻结清单、建图、动作和裁判。首批统计覆盖两栋房屋。完整批次的结果以实验分支中通过验收的报告为准。[实验分支结果目录](https://github.com/ZhuShanzhe/JEPA-VLN/tree/jepa-image-nav-datasets-20261014/experiments/jepa_object_search/pipeline)
