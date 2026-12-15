# 2026-12-15 上午运行版本

| 项目 | 归档值 |
| --- | --- |
| 任务 | MOST-Bench 文本 ManyON，冻结面板 300 回合 |
| 上层模型 | `gpt-6.2-sol` |
| 协议 | `MostBench-paper-800-v1`，总上限 800 步，随机种子 0 |
| 运行版本 | `eea3e4f09537`，包括 `links_v1` 链路修复和 `detour_v2` 绕行修复 |
| 取证范围 | 停止时的 010、013、016、019 四个运行目录 |
| 任务状态 | 中断，保留断点。此归档没有产生新的评测结果 |

## 从哪里读起

- [启动脚本](stage/start.sh) 和 [调度入口](stage/run_case.py) 连接建图、上层判断与导航策略。文件内保留了早期命名，实际模型由运行入口和版本记录确定。
- [出口记忆](stage/exit_memory.py)、[障碍绕行](stage/obstacle_detour.py)、[复看队列](stage/queued_relook.py) 和 [视角排序](stage/view_rank.py) 负责探索和复看。
- [接近控制](stage/view_margin.py)、[实例核对](stage/identity_guard.py) 和 [上报记录](stage/report_archive.py) 衔接登记、接近与上报。
- [评测适配](stage/protocol800.py) 和 [指标统计](assembly/campaign_sol_20261214/metrics.py) 保存当时对论文评测规则的实现。适配器核对评测器源码哈希，按合法观察点的水平距离 0.25 米判断范围。没有新增目标的上报计为误报。
- [构建脚本](assembly/campaign_sol_20261214/build.py) 和 [链路补丁](assembly/campaign_sol_20261214/patch_links.py) 记录如何从先前版本构建这套代码。构建时使用的 `obstacle_detour_v2.py` 和 `protocol800.py` 分别对应 [obstacle_detour.py](stage/obstacle_detour.py) 和 [protocol800.py](stage/protocol800.py)，内容已逐字节核对。

## 快照范围

四个目录的 `policy.sha256` 各有 167 项。155 项相同，12 项只涉及任务编号、变量和输出路径。[stage](stage/) 保存 019 的 82 个原始文件，包含运行入口、策略与四个随任务编号变化的辅助脚本。核验程序只在清单指定的 12 个文件中替换编号，并与每个任务各自的 SHA-256 比较。

| 任务 | 原始 policy.sha256 文件的 SHA-256 前缀 |
| --- | --- |
| 010 | `c1c8b13b42fb` |
| 013 | `1eabd14c368e` |
| 016 | `28c72d70e045` |
| 019 | `680f3ef4c630` |

其余 85 项包含 84 个旧版辅助、诊断和备份文件及一份带主机路径的配置，公开清单只记录文件名和哈希。原件可在授权主机还原。[index.json](index.json) 还记录了任务面板、评测器、源包哈希和脱敏协议参数。

[deps](deps/) 保存按入口导入和文件引用查得的 123 个项目依赖文件。45 个文件还与 12 月 13 日的冻结清单交叉核对，其余以取档时的文件为准。依赖清单不代表每个任务均调用了全部文件。[assembly](assembly/) 保存 6 个构建与核验脚本。

以下三个依赖的公开副本移除了绝对路径或开发回合标识。`transfer` 记录公开文件哈希，`dependency_hashes` 记录授权主机原件哈希。

| 文件 | 公开副本的处理 |
| --- | --- |
| [clip_views.py](deps/jepa_five_20261123/clip_v5/clip_views.py) | 项目根目录相对定位，权重路径读取 `ARCHIVED_CLIP_WEIGHTS` |
| [semantic_channel.py](deps/report_evidence_20261130/semantic_channel.py) | 解释器路径读取 `REPORT_CLIP_PYTHON` |
| [episode.py](deps/native_pending_dispatch_20261203/full/episode.py) | 旧开发回合标识读取 `ARCHIVED_DEVELOPMENT_EPISODE` |

## 校验与恢复

在仓库根目录使用 Python 3.10 或更高版本，校验程序仅使用标准库。

```sh
python -B sol800/verify_archive.py
```

公开校验读取 211 个归档源码文件。对四个任务分别核对 82 份文件内容及完整清单哈希。其余 85 项只核对清单。换行符按原件保留。

在有原项目的授权主机设置 `PROJECT_ROOT` 后，可逐字节核对全部 167 项和项目依赖。校验器只读原项目的 `paper_20261213/release/policy`、`campaign_sol_20261214/protocol.json` 及清单所列依赖。

```sh
python -B sol800/verify_archive.py --project-root "$PROJECT_ROOT"
```

如需提取某个任务的策略文件，在仓库外指定一个尚不存在的目录。下面以 010 为例。

```sh
python -B sol800/verify_archive.py --project-root "$PROJECT_ROOT" --case 010 --export "$HOME/sol800-010-restored"
```

导出目录包含 167 个策略包文件及 `policy.sha256`。程序拒绝覆盖已有目录，不启动任务。继续实测还需授权环境的 MOST-Nav、评测器、数据、权重、私有服务适配及相应断点。任务地图、实例记忆、轨迹、密钥和付费服务配置均留在授权环境。参见[来源与许可](../NOTICE.md)。
