# 多实例寻物中的前沿选择

[目标接近、画作探索与跨房屋验证](registered_approach_20261213/README.md) · [同起点统计](registered_approach_20261213/results.json)

[固定 300 步的搜索和结束规则](claim_fixed_budget_20261201/README.md) · [同一起点的观察位对照](claim_verification_turn_20261201/README.md)

[共享上报流程与复看策略](claim_control_20261130e/README.md) · [跨视角身份核查](claim_control_identity_20261130e/README.md) · [来源图像复核](claim_control_vision_20261130e/README.md) · [候选视角配对评估](claim_control_eval_20261130e/README.md)

[时钟与镜子整屋实测对照](integrated_navigation_20261130d/README.md) · [配对计分与实际动作](integrated_navigation_20261130d/paired_scores.json)

[上报前复核](report_reverify_20261130c/README.md) · [门洞记忆与探索](opening_memory_20261130c/README.md) · [HSSD 复看视角训练](verification_view_20261130c/README.md) · [HM3D 复看位迁移及执行](verify_pose_transfer_20261130c/README.md)

本轮新增可选的上报复核、门洞记忆和复看视角策略。原版 MOST-Nav 上报和结束流程保留独立入口。HSSD 的复看位训练、HM3D 中的动作执行和历史上报重放各有独立指标。

[HSSD 候选排序与单位动作收益](detour_efficiency_20261130b/README.md) · [HM3D 候选排序迁移](route_ranking_transfer_20261130b/README.md) · [镜子分叉与可见区域](mirror_branch_20261130b/README.md) · [原版 MOST-Nav 上报与结束接口](report_rollback_20261130/README.md)

当前入口使用原生 MOST-Nav 的实例登记、上报、配额和结束判定，已通过兼容入口核对。新绕行头仍作为可选评分器。

[HSSD 绕行头训练及留出结果](detour_jepa_20261130/README.md) · [HM3D 跨域路线检验](detour_transfer_20261130/README.md) · [继续探索的执行与限制](explore_continue_20261130/README.md) · [上报证据与重复实例检查](report_evidence_20261130/README.md)


[探索路径、遮挡与视角覆盖](explore_camera_audit_20261130/README.md) · [时钟与镜子选路](clock_mirror_choice_20261130/README.md) · [画作可见性](painting_visibility_20261130/README.md) · [可选相机覆盖控制](explore_camera_20261130/README.md)

[四例剩余缺口与灯具截断诊断](most_remaining_20261130/README.md) · [镜子观察位与可见性](most_resume_analysis_20261130/README.md)

[断点续接](most_resume_20261130/README.md) · [补看与回正](most_resume_align_20261130/README.md) · [真实运动与平移对照](most_resume_check_20261130/README.md) · [原地转向图像核验](most_resume_yaw_20261130/README.md)

[MOST-Nav 四例整屋配对结果与问题记录](most_live_comparison/README.md)

[位置与朝向联合去重对照](revisit_pose_20261129/README.md)

[联合选择观察位置与朝向的闭环对照](joint_audit_20261129/README.md)

[受阻绕行的失败归因与可改进范围](failure_scope_20261129/README.md)

[原路线受阻后的 JEPA 观察位重选](blocked_audit_20261129/README.md)

[探索中的低处障碍记忆、主动补看与路线判定](low_obstacle_audit_20261129/README.md)

[按房间布局绕行与清晰度确认](layout_audit_20261129/README.md)

[目标可见面积与清晰度评分的原因诊断](clarity_causes_20261129/README.md)

[清晰度估计与二次观察后建立实例记忆](refined_confirmation_20261129/README.md)

[实际受阻后的换位与沿途实例确认](reactive_view_20261129/README.md)

[原观察位受阻后的同实例换位复看](new_view_20261129/README.md)

[JEPA 局部复看导航：轨迹通行检查与受阻改道](path_feedback_20261128/README.md)

[长轨迹 JEPA 和联合观察位预测](pose_horizon_20261128/README.md)

[观察路线生成与 JEPA 选路](observation_route_20261128/README.md)

[三视图线索定位与局部导航](multiview_nav_20261128/README.md)

[复看执行、目标可见性与模块分工](committed_inspect_20261128/README.md)

[固定区域路线、GPT-4o 判断细查的对照](gpt_inspect_only_20261128/README.md)

[GPT-4o 选区域与 JEPA 局部选位的八屋配对实验](gpt_region_20261128/README.md)

[未见建筑上的持久观察位与 300 步多实例靠近结果](local_target_20261128/README.md)

[记住实例观察位置与探索新视角：两例完整评测](instance_view_confirmation/README.md)

[相同预算下的实例发现与任务完成](fixed_budget_completion/README.md)

[可变数量的路线选择与执行验收](jepa_variable_v16/README.md)

[缺线索时的路线选择与新证据预测](route_evidence_v15/README.md)

[JEPA 选路与 MOST 跟随器的离线执行验收](most_execution_v14/README.md)

[MOST-Nav 上的五例整机测试与失败原因](most_environment_panel_v13/README.md)

[环境先验、长程 JEPA 选路与本屋记忆](environment_prior_v13/README.md)。在 HSSD 隐藏目标寻物中，通过预测候选路线的未来环境安排探索，报告同等步数下发现第一和第二个实例的表现。

[上一阶段选路训练与结果](goal_conditioned_v12/README.md) · [系统开发路线](goal_conditioned_v12/route.md)

MOST-Nav 由 VLM 决定当前要探索、访问已知实例、报告还是结束。探索时，对同一组合法前沿预测在短程移动后可能获得的视觉证据，再根据查询和已报告实例选方向。原系统决定其他动作并执行移动。SCOPE、3D-Mem 和 MTU3D 作为外部整机对照。

| 资源 | 验证范围 |
|---|---|
| HSSD | 官方 ObjectNav v0.2.5 有 122 个训练场景、120,552 回合，验证集有 42 个场景、1,248 回合。分支先导集另取 12 个训练房屋、4 个开发房屋，共 765 条 24 步分支。 |
| MOST-Bench | 作者加载器读通 36 个房屋的 750 条任务。公开条件名 `category_many`、`attribute_many` 各 150 条构成主评测子集。清单 SHA-256 为 `48f0f21020b3038121efd48e4f6dc880e47d3d1420c3a54745b3b55301d5cd3d`。环境采用 Habitat-Lab 和 Habitat-Sim 0.3.3。 |
| Blender / Habitat | 两个同类实例位于遮挡两侧。两个等预算分支从相同视角出发，各用 19 个动作取得不同的目标证据。报告图像与相机位置来自实际往返轨迹，报告事件由受控实验构造。 |
| SCOPE | 真实 HSSD 图像通过共享感知前端；结构化潜力图在给定评分与前沿下运行。 |
| 3D-Mem | 真实 HSSD RGB-D 帧通过原版 TSDF 融合，更新 7,211 个体素。公开 MOST 适配器提供多次报告的回合协议。 |
| MTU3D | 在一个 HSSD 训练房屋输入 12 帧实际 RGB-D、相机位姿和两个可达前沿。两阶段分别完整载入 565、392 项状态，对“电视”目标的 10 个候选打分，输出一个移动路点。这是一次原版决策的工程验收。 |

## 模块

在自建房间，原版 MOST 评测入口已运行两个脚本控制的完整回合，各移动 5 米。两次正确报告均获认可；增加一次重复报告和一次距离过远的报告后，原评分器记为 2 个真阳性、2 个假阳性和 1 次重复。作者公开包 177 个文件的内容与下载包一致。

HSSD 的 144 个训练起点中有 36 个起点可观察到两个同类实例，3 个起点满足两个方向分别显露不同实例、可真实到达且无碰撞的采样条件。在其中两栋训练房屋记录了 6 段往返历史，共得到 28 个候选与历史配对标签。观察及移动来自仿真，报告记账是受控构造。另有 Blender 颜色交叉场景，保持四条路线的几何和动作一致，通过更换查询或可见线索翻转正确方向。纯距离规则答对 2/4，同色提示规则答对 4/4。

| 文件 | 用途 |
|---|---|
| `ops/frontier_routing.py`、`ops/check_frontier_routing.py` | 回传原控制器的前沿编号、旁路与接管检查 |
| `frontier_jepa/policy.py`、`frontier_jepa/vision.py` | 读取过去 RGB、候选动作和位置，预测并打分 |
| `frontier_jepa/run_pilot.py`、`frontier_jepa/ablate_readout.py` | HSSD 成对先导训练与三种子四组消融 |
| `frontier_jepa/memory.py`、`frontier_jepa/fit_report_fixture.py` | 仅凭已观测的视觉报告与位置比较路线，在受控单房验证接口 |
| `frontier_scenes/tools/` | 生成 Blender 几何，导入 Habitat，记录相同起点的两条路线和报告历史 |

实验运行目录按本目录结构布置。`a_exploration/paired_branches_v2/` 为本地 HSSD 分支缓存，`models/vjepa2/` 为主干权重，`src/vjepa2/` 为官方模型源码。训练和验收命令见各目录 README。

## 判读

SCOPE 使用源码提交 `46f1e1f`，其潜力图预检使用两个固定的 VLM 测试响应。MTU3D 使用提交 `c10335c` 和作者 GOAT 权重；同一 HSSD 起点按该模型的导航网格吸附约 0.11 米。MTU3D 的 42° 视场、1.31 米相机和 12 次离散转向用于跨环境工程验收。两阶段校验使用的 SHA-256 分别为 `8d064237059b673eb0d93594fcc9d1f927afa4e8bd4fbb9ec0199c87bef42de0` 和 `7cee579a00f85b802ddaafc4c649f56228b6eb8090b6ff5e06c3ff9470500162`。

HSSD 的代理目标是新增可见性。开发集 48 个起点中只有 2 个起点的不同候选产生不同的二元收益，均在同一栋房屋。三个种子中，加入未来监督后，无论决策时从当前条件还是预测未来读取，均在 48 个起点中选中 1 次正收益分支。单房双实例任务在调换报告历史时会改变方向，纯距离规则也能解出。两类数据是工程验收和消融流程的验证材料。


## 研究方案与基线

[研究方案](RESEARCH_PLAN.md)给出以动作条件预测未来视觉特征的设计。[冻结 ManyON 基线的首批诊断](pipeline/baseline_snapshot_16.md)按回合区分未接近、已曝光和已上报。原版采用 GPT-4o 的固定快照和 300 动作预算，论文报告与这里的评测各自列示。该路线在 ManyON 完整冻结集上的改进幅度仍待验证。

| 代码与数据说明 | 用途 |
|---|---|
| [训练房屋划分](simulation/README.md) · [HSSD 分支采集](a_exploration/README.md) | 同起点、多候选、等步数的观测与监督 |
| [先导模型](frontier_jepa/README.md) · [Blender 与仿真场景](frontier_scenes/README.md) | 未来特征预测、实例记忆与受控对照 |
| [前沿选择与运行配置](ops/README.md) · [评测入口](mapping_runtime/README.md) | 回传原控制器可执行的方向、冻结接口并计算指标 |
| [整条链路与对照方法](pipeline/README.md) | 建图、控制、裁判与外部方法的工程验收 |

[MOST-Nav 五回合 JEPA 选路评测](five_case_pilot/README.md)

[HSSD 可报告实例路线预测](reportable_route_pilot/README.md)

[MOST-Nav 中的目标条件选路与报告复核](goal_conditioned_routes_v8/README.md)

[MOST-Nav 主动补看与上报复核](active_review_v9/README.md)

[MOST-Nav 在线记忆与探索选路](online_memory_v10/README.md)

[隐藏目标的 JEPA 与直接监督选路](hidden_route_v11/README.md)

[多实例寻物的报告记忆与探索避重](report_memory/README.md)

[首次观察记忆与跨视角实例去重](cross_view_memory/README.md)

[候选补框、位姿条件 JEPA 与近邻实例区分](pose_instance_memory/README.md)

[地图引导的主动验证与弱候选复看](learned_verification/README.md)

[候选框同图对比与时钟跨视角核对](region_proposals/README.md)

[MOST-Nav 与 JEPA 的代码链路和失败案例](system_comparison/README.md)

[跨视角实例记忆与身份确认](identity_diagnostics/README.md)

[位姿条件 JEPA 实例身份核验与独立房屋评测](identity_stage3_model/README.md)

[复看时的关键帧、几何就绪与实例核验](identity_stage4_geometry/README.md)

[静止核验、可信参考与上报回执](identity_stage5_confirmation/README.md)

[从发现实例到靠近、复看与上报](identity_stage6_approach/README.md)

[MOST-Nav 的靠近与实例上报](identity_stage7_transfer/README.md)

[弱实例线索的主动复看与寻钟评测](identity_stage8_relook/README.md)

[用地图位置辨认实例，用 JEPA 选择复核视角](identity_stage9_spatial/README.md)

[多实例目标的观察位执行与先验选路](approach_search_20261128/README.md)

[原版 MOST-Nav 与固定 300 步 JEPA 的五任务对照](native_jepa_five_report_20261201/README.md)

[实例线索保留与证据复看](persistent_revisit_20261201/README.md)

[寻物任务的断点对照](revisit_breakpoints_20261201/README.md)

[复看定位与观察位续走](relocalization_revisit_20261201/README.md)

[实例深度与复看证据](instance_depth_revisit_20261201/README.md)

[白门跨视角 JEPA 复用](door_jepa_identity_20261202/README.md)

[白门跨视角认回闭环评测](door_jepa_closed_loop_20261202/README.md)

[白门颜色冲突复看](door_color_revisit_20261202/README.md)

[白门登记去重复核](door_duplicate_review_20261202/README.md)

[白门有效上报验证](door_positive_report_20261202/README.md)

[白门外接框面积上限对照](door_box_area_20261202/README.md)

[白门定向第二视角测试](door_second_view_20261202/README.md)

[低纹理匹配与拉开距离观察](door_training_20261202/README.md)

[白门空间联合预测与跨视角匹配](door_spatial_jepa_20261202/README.md)

[白门三档置信度与多视角复核](door_confidence_20261202/README.md)

[白门候选修复与闭环评测](door_mask_candidates_20261202/README.md)

[白门候选复核与断点对照](door_cue_schedule_20261202/README.md)

[跨视角实例位置预测与复核](instance_view_prediction_20261202/README.md)

[原版全图选框与 JEPA 观察位选路](native_selection_route_20261203/README.md)

[沿途全图选框与延迟登记](native_cue_queue_20261203/README.md)

[原色复核与观察位交接](native_color_hold_20261203/README.md)

[目标导航中的相近颜色复核](appearance_consensus_20261203/README.md)

[不同照明下的颜色复判与导航回归](color_diversity_20261203/README.md)

[同层探索分支与寻镜回归](level_branch_navigation_20261212/README.md)

[跨阶段疑点复看、出口优先级与断点回归](repeated_review_20261212/README.md)
