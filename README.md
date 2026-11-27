# pairwise-video-logo-temporal

## 领域

游戏、图形与多媒体

## 主题

视频台标去除与时域修补

## 说明

半透明掩码估计、时域掩码稳定、运动补偿修补。

初始状态下 `av/logo_removal.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
