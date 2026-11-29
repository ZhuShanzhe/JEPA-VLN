# 低处障碍记忆

每个回合创建一个 `MostLowExplorer`，让探索和局部观察共用同一份低处地图。地图保存已观察到的格子，以及已尝试低头但仍未看清的观察位置和方向。缓存只在本回合有效。

## 接入探索与局部执行器

```python
from most_low_memory import MostLowExplorer

memory = MostLowExplorer()
explore = memory.bind_exploration(agent, observe_exploration, floor=0, epoch=0)
observation, frame = explore()

local = memory.bind_inspection(inspection)
result = local.run(agent, observe_local, move, source_box, forward_steps,
                   budget, directory, floor=0, epoch=0)
```

`observe_exploration`、`observe_local` 和 `move(action)` 各返回同一仿真步的 `(MOST observation, frame)`。每次正常探索取帧都经过 `explore()`。已有探索循环也可在取得本步地图和传感器后调用 `memory.record_exploration(agent, observation, frame, floor=..., epoch=...)`。原生上游提供当前地图、时间戳、相机方向和尺度。下游收到 `layout_patch` 和 `low_map`。局部动作由宿主执行并计入步数；低头帧携带实际 `pitch_deg`，恢复平视后再做目标确认。

帧必填 `x, z, yaw`，单位为米和弧度，本地坐标向右为正 x，向前为正 z，左转为正 yaw。可以省略深度。提供深度时须与观察同步，使用 192×192、水平视场角 90°、安装高度 1.31 m、单位为米的光轴深度；`pitch_deg` 正值表示抬头。宿主负责将执行器的相对俯仰量换成相对于水平的真实俯仰角。上游重定位后传入新的 `epoch`；重复使用相同回合编号时，显式调用 `restart_episode()`。新楼层需要上游提供对应楼层地图。地图不可用时，本地 RGB-D 仅在该次请求连续、相同的坐标段内复用。

| 输入 | 能给执行器什么证据 |
|---|---|
| 校准 RGB-D | 在 10 cm 网格上检查距地 15、40 cm 的射线，两层净空证据齐备才标空。7.5–52 cm 高的实测表面可标障碍。同一格刚收到障碍时有优先权，随后需两帧完整净空观测才清除。 |
| 原生 MOST RGB → VGGT 几何 | 从原生地图本已读取的关键帧事务中取有效三维点。只使用与地图版本一致的快照，要求地面与尺度通过检查、局部有地面点、两个相距至少 18 cm 的视点在同格观测到 13–46 cm 高的点。这样仅补充障碍；稀疏点云中的空白保持未知。 |
| 普通二维可达格、未注册数据、空响应 | 不能证明低处净空。缺少有效证据时返回未知。 |

`low_map.sweep(x,z,yaw)` 检查前方 9 个位置（沿行进方向 12.5、25、35 cm，左右各 15 cm），返回 `state`、`coverage` 和地图坐标下的 `key`。返回 `clear` 或 `blocked` 可以直接复用。`unknown` 且未尝试时，执行器可在预算内低头补看，实际执行后调用 `mark_attempt(key)`。下次同位置、同方向即使仍未知，`attempted(key)` 也会返回真。新的正常观测仍可补齐该区域；同地点换路线或方向时，已知格自动复用。

## 验证

- `check_low_bridge.py` 在 3 座 Habitat 房屋、24 个起点读取实际低头深度，用可控的原生地图元数据验证探索→局部跨请求坐标转换、重复尝试、旧版本、回合和楼层隔离。另用可控墙面验证新增障碍和移除后的净空更新。汇总见 `low_bridge_audit.json`。
- `check_rgb_only.py` 只读现有映射服务的一次 keyframe 事务，使用原生 NavAgent 重建与之匹配的地图，然后验证纯 RGB 的障碍转入、无净空推断、重复读取和旧版本处理。汇总见 `rgb_only_audit.json`。障碍格数描述模块输出；该测试没有障碍真值标注。
