# 训练与运行时分工

| 部件 | 训练输入和监督 | 部署环节 |
|---|---|---|
| [局部绕行](../../experiments/jepa_object_search/detour_jepa_20261130/) | 12 栋 HSSD 训练房屋中的 257 个遮挡起点，每点实走 71 条路线。冻结 CLIP RN50，预测末帧特征变化、是否受阻、新可见区域和动作成本。 | 在已观察地图内比较可通行路线。 |
| [复看短路线](../../experiments/jepa_object_search/verification_view_20261130c/) | 目标区域和背景分别编码，预测未来特征及到达且能看清的联合质量。 | 仅用于观察位附近的可行动作序列。 |
| [机位、朝向和俯仰](joint_pose/train.py) | 12 栋 HSSD 房屋的 10,420 个候选位姿中，2,280 个原地转动，8,140 个换位。冻结 DINOv2，以实际渲染获得的特征、位置、可见性与观察质量训练。 | [联合评分](joint_pose/score_menu.py)给候选机位排序，最终区域以真实观察与分割为准。 |

机位模块保留[采样](joint_pose/collect.py)、[网络](joint_pose/joint_pose.py)、训练和推理四个入口。文件按原始哈希保存，实际运行时由授权环境提供图像预测模块、特征编码器、仿真器与模型权重。部署版本不在评测集上更新参数。

[房间摆放先验](../../experiments/jepa_object_search/environment_prior_v13/)与[低纹理跨视角匹配](../../experiments/jepa_object_search/door_training_20261202/)保留为研究记录。当前全局选房由上层模型与地图调度，在线去重由 Sol 判断与几何核验共同完成。
