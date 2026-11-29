# 低处障碍检查的初始对照实现

控制器在每次前进前查询底盘前方扫过的空间。水平相机继续用于目标确认；有标定的下俯深度只用于检查障碍。三动作模式使用前进和左右转，五动作模式增加原地下俯和回正，各计一步。

| 文件 | 用途 |
| --- | --- |
| [low_inspection.py](low_inspection.py) | 用探索地图、按需补看、强制补看或只用水平相机进行局部路径检查 |
| [check_action_contract.py](check_action_contract.py) | 验证动作预算、重复区域复用、低墙拦截及观测不足时的行为 |
| [action_contract.json](action_contract.json) | 控制器在合成平面和低墙上的测试结果 |

支持地图失效检测与等成本绕路的版本及上游接入方式见[低处障碍检查接口](../low_route_v2_20261129/README.md)。
