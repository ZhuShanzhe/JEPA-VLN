# 导航中的低处障碍检查

每次准备前进 0.25 米时，控制器先查询机器人底盘即将扫过的区域。已有深度证据表明可通行时，直接执行前进。已有低处障碍时，清除当前路线，交给原路线规划器重选。缺少证据时采用下表中的策略。水平观察帧继续由原 JEPA 规划器和实例确认器处理。

| 模式 | 即将前进的区域缺少低处信息时 | 相机协议 |
| --- | --- | --- |
| `cached_pitch` | 原地下俯取得深度，回正后复核地图，再决定前进或重选。相同空间区块上次已尝试但仍不清楚时，跳过重复下俯 | 五动作 |
| `cost_aware` | 优先搜索通往原观察位的短绕路。每一步要有低处通行证据，整条路还需通过原通行检查器。找不到合适路线时按 `cached_pitch` 处理 | 五动作 |
| `no_cache_pitch` | 每次要前进都重新下俯检查，可用于测量重复采集的动作成本。已知障碍仍会拦截 | 五动作 |
| `passive` | 将已观察的低障碍加入原路线规划器，其余地段由原规则判断 | 三动作 |
| `level_only` | 原地水平转向查看替代路线。仍缺少低处证据时改选路线或终止局部检查 | 三动作 |

## 动作和观测

动作 1 为前进 0.25 米，2 和 3 分别为向左和向右转 30°。动作 4 为原地下俯 65°，5 为恢复水平。五种动作均计 1 步。剩余动作数至少为 3 时才启动下俯，为回正和后续移动各留 1 步。执行端应在对应动作完成后返回真实观测。下俯、回正必须保持底盘位姿，返回帧必须显式给出实际的 `pitch_deg`。

每帧包含 `rgb`、光轴方向的米制 `depth` 及局部里程计 `x, z, yaw`。位置以米计，水平航向以弧度计，左转为正；俯仰以度计，向下为负。当前深度标定为 192 × 192 像素、水平视场角 90°、相机高度 1.31 米。局部检查的初始位姿为 `(0, 0, 0)`，相机水平。初始框采用像素坐标 `[left, top, right, bottom]`；`forward_steps` 接受 4、8 或 12，为原规划器的输入，`budget` 是局部检查可实际执行的动作总数。

## 接入 MOST-Nav 的探索记忆

同一回合由上游持有一个 `MostLowExplorer`。日常探索的 `observe_exploration` 和局部检查的 `observe_local`、`move_local` 均返回 `(MOST 观测, 米制局部帧)`。探索回调需在上游建图结果就绪后调用。以下对象来自 [地图桥接器](../low_memory_20261129/most_low_memory.py) 和 [控制器](low_inspection.py)。

```python
from low_inspection import load_low_inspection
from most_low_memory import MostLowExplorer

episode_memory = MostLowExplorer()
observe_exploration = episode_memory.bind_exploration(agent, observe_exploration)
inspection = episode_memory.bind_inspection(load_low_inspection(mode="cached_pitch"))
result = inspection.run(agent, observe_local, move_local, source_box, forward_steps,
                        budget, evidence_dir, floor=floor_id, epoch=map_epoch)
```

同层、同回合且配准有效时，各次局部检查可直接查到探索与前次检查积累的证据。上游主动重定位后应更新 `epoch`。下俯和回正之间若对应地图丢失或切换，控制器返回 `map_changed_replan_required`，由上游在新位姿和有效地图中重新发起检查。如果上游从未提供可配准地图，证据只在当前局部检查内复用。

## 输出与验收

结果包含 `status`、`actions_used`、`low_counts`。状态包括 `confirmed`、`budget_exhausted`、`no_supported_view` 和 `map_changed_replan_required`。确认时另带 `evidence_directory`。只有水平帧可进入实例确认和证据登记。

| 诊断计数 | 含义 |
| --- | --- |
| `cached_clear_forwards`、`known_obstacle_vetoes` | 已有证据允许的前进次数、已知低障碍拦截次数 |
| `new_probe_pairs`、`probes_on_known_clear` | 实际执行的下俯回正对数、对已知可通区域再下俯的次数 |
| `probe_clear`、`probe_blocked`、`probe_unknown` | 下俯后可通、受阻或仍不能判断的次数 |
| `previous_inconclusive_probe_skipped` | 先前已补看仍不明确，本次直接跳过的次数 |
| `known_detour_queries`、`known_detours_selected` | 搜索和采用已知可通绕路的次数 |
| `forward_attempts`、`forward_stalls` | 实际前进尝试、发生碰撞或位移不足 0.23 米的次数 |

绕路最多比原动作序列多两步，末端位置误差最多 0.14 米，末端航向保持一致。几何位置相近仍需由原实例确认器验证能否看清目标。相机看不到的地面和深度无效区可能一直缺少通行证据。静态场景下复用同一地图；设备标定、楼层或坐标系改变后须建立有效的新地图。

动作和地图生命周期的测试见 [契约测试](check_action_contract.py) 与 [通过记录](action_contract.json)。在带有同级项目依赖的服务器目录运行 `python check_action_contract.py` 即可复核。初次与重复访问、真实低墙、无深度、预算不足、地图掉线与重定位、临时禁行解除和有界绕路均有单独断言。
