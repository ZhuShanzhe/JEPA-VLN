# 离线测试

在 `paper` 目录运行 `python -B tests/check.py`，核对源文件、回合清单、通过条件、登记冲突和重复运行保护。添加 `--components` 同时执行历史路线和多点几何测试。Python 3.9 及以上，后者使用 NumPy 和 OpenCV。

`test_identity_guard.py` 依赖授权的上游实例记忆实现。该组在授权归档中由 `bash ops/check_archive.sh --deep` 与其他运行模块共同验证。实验机上的源文件指纹和本目录的阅读版源文件指纹分别保留。
