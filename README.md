# MOST-Nav + JEPA · Sol 800 步版

本分支归档 2026 年 12 月 15 日上午停止评测时使用的多实例目标导航代码。适用于 MOST-Bench 文本 ManyON，使用 `gpt-6.2-sol`，每回合最多 800 步。四个中断任务的编号为 010、013、016、019。

**[运行版源码、版本校验和恢复说明](sol800/README.md)** · [策略入口](sol800/stage/run_case.py) · [评测适配](sol800/stage/protocol800.py) · [校验清单](sol800/index.json)

```sh
python -B sol800/verify_archive.py
```

该命令只读取本地文件，不启动仿真或付费请求。中断任务的进度、地图、实例记忆和原始输出仍保存在授权主机。

## 历史资料

分支从 [12 月 13 日研究快照](https://github.com/ZhuShanzhe/JEPA-VLN/commit/7113c6847b0472f9bd853ae779458982fe7b1213) 分出。原有 [研究说明](paper/README.md)、[训练记录](paper/training/)、[开发结果](paper/results/) 和 [实验材料](experiments/) 保持原样。查阅本次 800 步版时以 [sol800](sol800/) 为准，历史结果沿用各自记录的预算和设置。

[代码、数据与模型来源](NOTICE.md)
