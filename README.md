# pairwise-video-logo-temporal

## 领域

游戏、图形与多媒体

## 主题

视频台标去除与时域修补

## 说明

`av/logo_removal.py` 实现一条可端到端运行的视频台标去除管线，仅依赖
numpy 与 OpenCV。针对旧实现的六类缺陷分别给出修复：

| 旧缺陷 | 修复入口 | 核心手段 |
| --- | --- | --- |
| 单帧亮度阈值，半透明台标在亮背景漏检、暗场过擦 | `alpha_logo_mask` | 最大帧间差分“静态度”+ 方差平稳度融合，固定阈值取种子、连通域锚定，输出软 alpha，不使用全局亮度阈值 |
| 逐帧独立掩码，压缩块闪烁、修补呼吸 | `temporal_mask_stabilize` | 时域中值去抖 + 时域形态学闭/开 + 窗口多数投票滞后 |
| 同帧空间补全，镜头运动时参考块方向错误、涂抹 | `motion_comp_inpaint` | 相位相关初始化 + ECC 仿射配准，多参考帧 warp 后跨帧中值聚合（固定台标作为离群层被抑制），空间 inpaint 仅兜底 |
| 台标与字幕重叠，字幕被抹掉、OCR 时间轴断裂 | `subtitle_layer_split` | 时域中值背景差分 + 字幕带 Otsu/文本形态学，台标区显式排除，返回字幕掩码与去字幕基础帧 |
| 分块并行膨胀半径不一致，接缝矩形色块 | `block_boundary_consistent` | 分块拼回后全局统一膨胀，距离变换生成连续软 alpha，附接缝跳变诊断 |
| 缓存键无时间戳，前后帧串用 | `cache_key_timestamp` / `FrameCache` | 键强制 `t=` 时间戳字段并参与哈希，缓存读写拒绝无时间戳键 |

端到端编排见 `remove_logo`，其余入口提供检测（`detect_logo`）、可视化
（`present_logo`）、校验（`validate_logo`）、指标（`metrics_logo`）、审计
（`audit_logo`）、降级（`fallback_logo`）与确定性验证（`determinism_logo`）。
所有入口传入单个整数时会切换到内置合成视频演示路径，无需外部素材。

## 运行测试

```bash
python -m pytest -q
```

期望 15 个契约测试全部通过。
