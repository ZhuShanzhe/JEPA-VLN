# 线上决策链路

| 阶段 | 入口 | 决策边界 |
|---|---|---|
| 地图与探索 | [出口记忆](planning/exit_memory.py)、[路线比对](planning/trail_guard.py)、[恢复路线](planning/floor_resume.py) | 依据已观测的通行空间和出口几何安排区域。弱线索若要沿旧路逆行，保留正在执行的探索分支。 |
| 受阻绕行 | [绕行调度](motion/obstacle_detour.py)、[低处记忆](motion/low_memory.py) | 先检查通行性，再比较未来视野和动作成本。模型预测不能放行明确受阻的动作。 |
| 主动复看 | [复看队列](review/queued_relook.py)、[视角预算](review/bounded_view.py)、[短路线预测](review/route_worker.py) | 保留原帧。对有歧义的候选比较新视角，选择位置、朝向和俯仰。实际图像由 Sol 和 SAM 复核。 |
| 几何定位 | [帧与几何绑定](geometry/capture_geometry.py)、[多点补救](geometry/surface_support.py) | 在掩膜中心和原有提示点均不能定位且原帧绑定通过时，尝试在同一物面上采样。缺少可靠证据仍保持未定位。 |
| 登记与上报 | [接近](motion/visual_approach.py)、[身份核验](identity/identity_guard.py)、[归档](identity/report_archive.py) | 比对当前选区、相机几何和上报历史，保留同帧互异实例。已登记目标优先，新疑点排队。 |

代码按阅读顺序分组。实际导入使用冻结目录中的文件名与运行时相对路径。任一源文件能通过 [散列清单](../configs/source.sha256) 核对。复看代码中的历史输出目录名由准备器绑定为本回合的独立输出目录，不参与模型评分。控制器不接收评测器的目标标注、误报反馈或合格观察点坐标。
