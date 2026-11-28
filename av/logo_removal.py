"""视频台标去除与时域修补管线。

缺陷与修复函数的对应关系：

| 旧缺陷                                   | 修复函数                   | 核心手段                                                     |
| ---------------------------------------- | -------------------------- | ------------------------------------------------------------ |
| 单帧亮度阈值，半透明台标漏检/暗场过擦    | :func:`alpha_logo_mask`    | 最大帧间差分静态度 + 方差平稳度融合的软 alpha，替代全局亮度阈值 |
| 逐帧独立掩码，压缩块闪烁、修补呼吸       | :func:`temporal_mask_stabilize` | 时域中值 + 形态学闭/开 + 多数投票滞后                    |
| 同帧空间补全，镜头运动时参考块方向错误   | :func:`motion_comp_inpaint`| ECC 运动估计配准前后帧，跨帧中值聚合抑制静态台标层       |
| 台标与字幕重叠，字幕被抹掉、OCR 断轴     | :func:`subtitle_layer_split` | 时域中值背景 + 文本形态学分离字幕层，修补掩码排除字幕     |
| 分块并行膨胀半径不一致，接缝矩形色块     | :func:`block_boundary_consistent` | 全局统一膨胀半径 + 距离变换羽化 + 接缝诊断             |
| 缓存键无时间戳，前后帧串用               | :func:`cache_key_timestamp`/ :class:`FrameCache` | 键强制 ``t=`` 字段，缓存拒绝无时间戳键                |

仅依赖 numpy 与 OpenCV。所有入口在收到单个整数参数时会切换到内置合成视频
演示路径，因此管线可端到端运行，不依赖外部素材。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

# 合成素材中静态台标的位置（x0, y0, x1, y1），同时用于演示与自检
_FIXTURE_LOGO_BOX = (10, 10, 58, 34)
_FIXTURE_FPS = 25


# --------------------------------------------------------------------------
# 基础工具
# --------------------------------------------------------------------------

def _is_int_like(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _as_gray(frame: np.ndarray) -> np.ndarray:
    """转单通道 float32 灰度。"""
    f = np.asarray(frame)
    if f.ndim == 3:
        if f.shape[2] == 4:
            f = cv2.cvtColor(f, cv2.COLOR_BGRA2BGR)
        f = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
    return f.astype(np.float32)


def _to_u8(frame: np.ndarray) -> np.ndarray:
    f = np.asarray(frame)
    if f.dtype == np.uint8:
        return f
    return np.clip(f, 0, 255).astype(np.uint8)


def _stack(frames: Sequence) -> np.ndarray:
    return np.stack([np.asarray(f) for f in frames], axis=0)


def _norm01(mask: np.ndarray) -> np.ndarray:
    """把 bool / 0-255 / 浮点掩码统一成 [0,1] float32 软掩码。"""
    a = np.asarray(mask)
    if a.dtype == bool:
        return a.astype(np.float32)
    a = a.astype(np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    return np.clip(a, 0.0, 1.0)


def _minmax(x: np.ndarray) -> np.ndarray:
    return cv2.normalize(np.asarray(x, dtype=np.float32), None,
                         0.0, 1.0, cv2.NORM_MINMAX)


def _synthetic_clip(n_frames: int = 16, size: tuple[int, int] = (120, 160),
                    seed: int = 0, logo_alpha: float = 0.45,
                    noise: float = 6.0) -> np.ndarray:
    """生成带静态半透明台标、移动背景与闪烁字幕的合成视频（T,H,W,3）uint8。"""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x0, y0, x1, y1 = _FIXTURE_LOGO_BOX
    frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    logo_patch = np.full((y1 - y0, x1 - x0, 3), 235, np.uint8)
    cv2.putText(logo_patch, "TV", (6, 18), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (40, 40, 40), 2, cv2.LINE_AA)
    for t in range(n_frames):
        shift = t * 1.5
        base = ((xx + shift) * 1.4 + yy * 0.8) % 256
        frame = np.empty((h, w, 3), np.float32)
        frame[..., 0] = base
        frame[..., 1] = (base * 0.7 + 40) % 256
        frame[..., 2] = (yy * 1.2 + t * 2.0) % 256
        frame += rng.normal(0.0, noise, frame.shape)
        roi = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = (1.0 - logo_alpha) * roi + logo_alpha * logo_patch
        if t % 8 < 5:  # 字幕只在部分帧出现，模拟字幕闪烁
            overlay = np.zeros((h, w, 3), np.uint8)
            cv2.putText(overlay, "SUBTITLE", (34, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255),
                        1, cv2.LINE_AA)
            text = overlay.astype(np.float32)
            frame = np.where(overlay > 0, text, frame)
        frames[t] = np.clip(frame, 0, 255).astype(np.uint8)
    return frames


def _fixture_if_int(x: Any, min_frames: int = 12) -> np.ndarray | None:
    if _is_int_like(x):
        return _synthetic_clip(max(int(x), min_frames))
    return None


# --------------------------------------------------------------------------
# 修复 1：半透明台标软掩码估计
# --------------------------------------------------------------------------

def _static_score(gray: np.ndarray) -> np.ndarray:
    """逐像素“静态度”，衡量该像素相对全局运动水平有多静止。

    取整个序列的最大帧间差分（任一时刻发生过运动都会被记录），再以其中值
    为参照做对称归一化：持续静止的台标像素最大差分远小于全局中值 → 静态度
    接近 1；运动纹理两侧都在变 → 接近 0。暗场只是整体缩放差分量级，相对
    关系不变，因此不会像全局亮度阈值那样过擦除。
    """
    if gray.shape[0] < 2:
        return np.zeros(gray.shape[1:], np.float32)
    max_diff = cv2.GaussianBlur(
        np.abs(np.diff(gray, axis=0)).max(axis=0), (3, 3), 0)
    baseline = float(np.median(max_diff)) + 1e-6
    return np.clip((baseline - max_diff) / baseline, 0.0, 1.0)


def _variance_contrast_score(gray: np.ndarray) -> np.ndarray:
    """时域平稳度：在“真有运动的邻域里仍保持平稳”的像素得分高。

    作为 :func:`_static_score` 的辅助判据，取邻域方差与自身方差的相对差，
    暗场均匀背景整体方差趋零时分子同步趋零，不会像方差比那样在低方差处发散。
    """
    var = gray.var(axis=0)
    local_var = cv2.GaussianBlur(var, (0, 0), 9.0)
    stability = np.clip(local_var - var, 0.0, None) / (local_var + 1e-6)
    return _minmax(stability)


def _anchor_roi(seed: np.ndarray, soft: np.ndarray,
                min_area: int) -> np.ndarray:
    """以高置信核心区为锚，只保留与核心连通的软 alpha，抑制背景散点。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed, 8)
    if n <= 1:
        return np.zeros_like(soft)
    keep = np.zeros(seed.shape, dtype=bool)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = True
    return soft * keep


def alpha_logo_mask(frames: Any, roi: Sequence[int] | None = None, *,
                    smooth: int = 3, min_area: int = 16) -> np.ndarray:
    """估计静态半透明台标的软 alpha 掩码（H,W）float32，取值 [0,1]。

    旧实现按单帧亮度阈值二值化：亮背景上半透明台标对比不足会漏检并残留轮廓，
    暗场景则被整体擦除。这里改用两条时域线索的融合，完全不依赖单帧亮度：

    1. 静态度（主判据）：最大帧间差分相对全局中值的归一化，静态台标在所有
       帧都不动，而运动纹理持续变化；
    2. 方差平稳度（辅助）：邻域方差与自身方差的相对差，强化“运动中的静止
       孤岛”，暗场整体趋零时该信号同步消失。

    融合后用固定绝对阈值取核心种子、连通域面积门控剔除压缩噪点，再以软
    alpha 保留半透明边缘渐变。单帧素材退化为局部自适应对比，绝不使用全局
    亮度阈值。
    """
    fixture = _fixture_if_int(frames)
    if fixture is not None:
        frames = fixture
    seq = _stack(frames)
    n, h, w = seq.shape[:3]
    gray = np.stack([_as_gray(f) for f in seq])

    if n >= 3:
        static = _static_score(gray)
        variance = _variance_contrast_score(gray)
        score = 0.75 * static + 0.25 * variance
    else:
        g = gray[0]
        bg = cv2.medianBlur(_to_u8(g), 15).astype(np.float32)
        score = _minmax(np.abs(g - bg))

    if smooth > 0:
        k = 2 * int(smooth) + 1
        score = cv2.GaussianBlur(score, (k, k), 0)

    if roi is not None:
        x0, y0, x1, y1 = (int(v) for v in roi)
        gate = np.zeros((h, w), np.float32)
        gate[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)] = 1.0
        score *= gate

    # 固定绝对阈值取核心种子：静态度经过对称归一化，物理含义跨场景一致，
    # 不使用会被运动边缘奇点污染的全局百分位/MAD 阈值
    seed = (score >= 0.30).astype(np.uint8)
    alpha = _anchor_roi(seed, score, min_area)
    if alpha.max() > 0:
        alpha = alpha / alpha.max()
    return alpha.astype(np.float32)


# --------------------------------------------------------------------------
# 修复 2：时域掩码稳定
# --------------------------------------------------------------------------

def _temporal_window(seq: np.ndarray, radius: int, fn) -> np.ndarray:
    out = np.empty_like(seq)
    t_count = seq.shape[0]
    for t in range(t_count):
        lo, hi = max(0, t - radius), min(t_count, t + radius + 1)
        out[t] = fn(seq[lo:hi], axis=0)
    return out


def temporal_mask_stabilize(masks: Any, support_radius: int = 2, *,
                            binary: bool = False) -> np.ndarray:
    """对逐帧掩码做时域稳定，返回 (T,H,W) float32 软掩码。

    旧实现每帧独立生成掩码，视频压缩块导致台标边缘帧间闪烁、修补区时有时无
    （呼吸效应）。修复链路：零相位时域中值去抖 → 时域形态学闭运算填补偶发
    丢帧空洞 → 时域开运算剔除单帧闪点 → 窗口多数投票（滞后）只保留持续
    存在的像素，最后做轻量空间羽化软化边缘。
    """
    if _is_int_like(masks):
        seq_frames = _synthetic_clip(max(int(masks), 12))
        base = alpha_logo_mask(seq_frames)
        rng = np.random.default_rng(7)
        noisy = np.tile(base[None], (seq_frames.shape[0], 1, 1))
        # 模拟压缩块闪烁：随机扰动 6x6 小块
        for t in range(noisy.shape[0]):
            for _ in range(6):
                bx = int(rng.integers(0, noisy.shape[2] - 6))
                by = int(rng.integers(0, noisy.shape[1] - 6))
                patch = noisy[t, by:by + 6, bx:bx + 6]
                if rng.random() < 0.5:
                    patch[:] = np.clip(patch + rng.uniform(0.3, 0.7), 0, 1)
                else:
                    patch[:] = np.clip(patch - rng.uniform(0.3, 0.7), 0, 1)
        masks = noisy

    seq = np.stack([_norm01(m) for m in masks])
    if seq.shape[0] == 1:
        out = cv2.GaussianBlur(seq[0], (3, 3), 0)[None]
        return (out > 0.5).astype(np.float32) if binary else out

    r = max(int(support_radius), 1)
    median = _temporal_window(seq, r, np.median)
    # 时域闭运算（先膨胀后腐蚀）：填补一帧尺度的空洞
    closed = _temporal_window(_temporal_window(median, 1, np.max), 1, np.min)
    # 时域开运算（先腐蚀后膨胀）：剔除一帧尺度的闪点
    opened = _temporal_window(_temporal_window(closed, 1, np.min), 1, np.max)
    # 窗口多数投票：原始掩码在窗口内过半帧出现才保留（滞后判据）
    votes = _temporal_window((seq > 0.5).astype(np.float32), r, np.mean)
    stable = opened * (votes >= 0.5).astype(np.float32)
    stable = np.stack([cv2.GaussianBlur(m, (3, 3), 0) for m in stable])
    stable = np.clip(stable, 0.0, 1.0)
    if binary:
        stable = (stable > 0.5).astype(np.float32)
    return stable


# --------------------------------------------------------------------------
# 修复 3：运动补偿修补
# --------------------------------------------------------------------------

def _ecc_align(ref_gray: np.ndarray, cur_gray: np.ndarray,
               valid_u8: np.ndarray) -> tuple[np.ndarray, float]:
    """估计 ref→current 的 2x3 仿射变换，相位相关初始化 + ECC 精修。"""
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        (dx, dy), _ = cv2.phaseCorrelate(cur_gray, ref_gray)
        if abs(dx) + abs(dy) <= 20.0:
            warp = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], np.float32)
    except cv2.error:
        pass
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-5)
    try:
        cc, warp = cv2.findTransformECC(cur_gray, ref_gray, warp,
                                        cv2.MOTION_AFFINE, criteria,
                                        valid_u8, 5)
        return warp.astype(np.float32), float(cc)
    except cv2.error:
        # 配准失败：返回零置信度，调用方据此剔除该参考帧
        return warp, 0.0


def motion_comp_inpaint(frame: Any, references: Sequence | None = None,
                        mask: Any = None, *, max_refs: int = 8) -> np.ndarray:
    """运动补偿时域修补，返回与当前帧同形的 uint8 帧。

    旧实现只在当前帧做空间补全，镜头运动时参考块来自错误方向、修补区随镜头
    拖出涂抹。这里对每个参考帧先用 ECC 估计到当前帧的仿射变换（台标区不
    参与配准），再把参考帧 warp 到当前坐标系，对足够可信的参考帧做跨帧中值
    聚合。

    关键认知：台标在所有帧固定于同一位置，参考帧同位置同样被台标覆盖，
    但其底层背景随镜头运动各不相同——多帧 warp 对齐后取跨帧中值，静态台标
    作为跨帧一致的“离群层”被中值抑制，运动背景被重建。配准置信度过低的
    参考帧直接剔除。仅当无任何可用时域参考时才退回空间 inpaint，最后按
    羽化掩码与原帧合成。
    """
    fixture = _fixture_if_int(frame)
    if fixture is not None:
        seq = fixture
        t = seq.shape[0] // 2
        order = sorted(range(seq.shape[0]), key=lambda j: abs(j - t))
        order = [j for j in order if j != t][:max_refs]
        frame = seq[t]
        references = [seq[j] for j in order]
        mask = alpha_logo_mask(seq)

    cur = _to_u8(frame)
    refs = list(references or [])
    soft = _norm01(mask)
    h, w = soft.shape
    color = cur.ndim == 3
    hard = (soft > 0.5).astype(np.uint8)
    region = cv2.dilate(hard, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (5, 5)))
    cur_gray = _as_gray(cur)
    valid = cv2.erode((1 - hard).astype(np.uint8) * 255,
                      np.ones((3, 3), np.uint8))

    warped_stack = []
    for ref in refs[:max_refs]:
        ref_u8 = _to_u8(ref)
        if ref_u8.shape[:2] != (h, w):
            continue
        warp, cc = _ecc_align(_as_gray(ref_u8), cur_gray, valid)
        if cc < 0.1:
            continue  # 配准彻底失败的参考帧不参与聚合
        warped = cv2.warpAffine(ref_u8, warp, (w, h),
                                flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
        warped_stack.append(warped.astype(np.float32))

    if warped_stack:
        warr = np.stack(warped_stack)
        # 跨帧中值：固定台标是各参考帧一致的离群层，被中值抑制；
        # 随镜头运动的背景在对齐后取值一致，被中值重建
        filled = np.median(warr, axis=0)
        good = np.ones((h, w), bool)
    else:
        good = np.zeros((h, w), bool)
        filled = np.zeros_like(cur, np.float32)

    hole = (~good) & (region > 0)
    if hole.any():
        # 时域参考覆盖不到的残留洞（出界区）：空间修补兜底，不再是主路径
        base = np.zeros_like(cur)
        base[good] = _to_u8(filled)[good]
        inpainted = cv2.inpaint(base, hole.astype(np.uint8) * 255,
                                3, cv2.INPAINT_TELEA)
        filled[hole] = inpainted[hole].astype(np.float32)

    feather = np.clip(cv2.GaussianBlur(region.astype(np.float32), (5, 5), 0),
                      0.0, 1.0)
    if color:
        out = cur.astype(np.float32) * (1 - feather[..., None]) \
            + filled * feather[..., None]
    else:
        out = cur.astype(np.float32) * (1 - feather) + filled * feather
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 修复 4：字幕层分离
# --------------------------------------------------------------------------

def subtitle_layer_split(frames: Any, logo_mask: Any = None, *,
                         band: float = 0.35, min_area: int = 12
                         ) -> dict[str, Any]:
    """分离字幕层，返回字幕掩码、去除字幕的基础帧与文本框。

    旧实现不区分字幕与台标，重叠区修补会把字幕一起抹掉，OCR 时间轴断裂。
    利用字幕时域闪烁而背景连续的特点：逐帧与时域中值背景做差，在字幕带内
    做 Otsu 阈值与文本形态学（横向闭运算合并字形为字幕行），连通域按文字
    几何特征筛选；台标区域显式排除。基础帧的字幕像素用时域中值背景填补，
    字幕掩码随结果返回，后续 OCR 仍可在原始帧上按该掩码维持时间轴。
    """
    fixture = _fixture_if_int(frames)
    if fixture is not None:
        frames = fixture
    seq = _stack(frames)
    t_count, h, w = seq.shape[:3]
    gray = np.stack([_as_gray(f) for f in seq])
    med_gray = np.median(gray, axis=0)
    med_color = np.median(seq.astype(np.float32), axis=0)

    zone = np.zeros((h, w), np.uint8)
    zone[int(h * (1.0 - band)):, :] = 1
    zone[:max(int(h * 0.15), 1), :] = 1
    if logo_mask is not None:
        logo_gate = cv2.dilate((_norm01(logo_mask) > 0.5).astype(np.uint8),
                               np.ones((5, 5), np.uint8))
        zone &= (1 - logo_gate)

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    sub_mask = np.zeros((t_count, h, w), np.float32)
    boxes: list[list[tuple[int, int, int, int]]] = []
    for t in range(t_count):
        diff = np.abs(gray[t] - med_gray)
        diff_u8 = np.clip(diff, 0, 255).astype(np.uint8)
        otsu, _ = cv2.threshold(diff_u8, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        cand = ((diff > max(25.0, float(otsu))) & (zone > 0)).astype(np.uint8)
        cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, close_kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
        frame_boxes = []
        for i in range(1, n):
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            cw = int(stats[i, cv2.CC_STAT_WIDTH])
            ch = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= min_area and cw >= 6 and ch >= 3 and cw / ch >= 0.75:
                sub_mask[t][labels == i] = 1.0
                frame_boxes.append((x, y, cw, ch))
        boxes.append(frame_boxes)

    soft = np.stack([cv2.GaussianBlur(m, (3, 3), 0) for m in sub_mask])
    soft = np.clip(soft, 0.0, 1.0)
    base_frames = np.empty_like(seq)
    for t in range(t_count):
        m = soft[t][..., None]
        base_frames[t] = np.clip(
            seq[t].astype(np.float32) * (1 - m) + med_color * m, 0, 255
        ).astype(np.uint8)

    return {"subtitle_mask": soft, "base_frames": base_frames,
            "text_boxes": boxes}


# --------------------------------------------------------------------------
# 修复 5：分块边界一致
# --------------------------------------------------------------------------

def _seam_score(soft: np.ndarray, tile: int) -> float:
    h, w = soft.shape
    diffs = []
    for x in range(int(tile), w, int(tile)):
        diffs.append(np.mean(np.abs(soft[:, x] - soft[:, x - 1])))
    for y in range(int(tile), h, int(tile)):
        diffs.append(np.mean(np.abs(soft[y, :] - soft[y - 1, :])))
    return float(np.mean(diffs)) if diffs else 0.0


def _merge_tiles(tiles: Any, shape: tuple[int, int], tile: int) -> np.ndarray:
    h, w = shape
    if isinstance(tiles, np.ndarray) and tiles.ndim == 3:
        items = [tiles[i] for i in range(tiles.shape[0])]
    elif tiles and isinstance(tiles[0], (list, tuple)):
        items = [m for row in tiles for m in row]
    else:
        items = list(tiles)
    canvas = np.zeros((h, w), np.float32)
    cols = (w + tile - 1) // tile
    for idx, piece in enumerate(items):
        r, c = divmod(idx, cols)
        y0, x0 = r * tile, c * tile
        piece = _norm01(piece)
        ph, pw = piece.shape[:2]
        canvas[y0:min(y0 + ph, h), x0:min(x0 + pw, w)] = \
            piece[:min(ph, h - y0), :min(pw, w - x0)]
    return canvas


def block_boundary_consistent(mask: Any, tiles: Any = None, *,
                              tile: int = 64, dilate_px: int = 4,
                              feather: int = 6) -> dict[str, Any]:
    """统一分块掩码的膨胀半径并羽化拼接，返回连续软掩码与接缝诊断。

    旧实现分块并行处理，各块掩码膨胀半径不同，接缝处出现矩形色块。修复：
    分块结果先拼回整幅画布，再用**全局统一**的膨胀半径重算，最后用距离
    变换生成从边界 0 到内部 1 的连续软 alpha，网格线两侧不再有阶跃；
    ``seam_score`` 给出网格线处的平均掩码跳变，供质检监控。
    """
    if _is_int_like(mask):
        frames = _synthetic_clip(max(int(mask), 12))
        base = (alpha_logo_mask(frames) > 0.4).astype(np.float32)
        h, w = base.shape
        rng = np.random.default_rng(3)
        tiled = []
        for y0 in range(0, h, tile):
            row = []
            for x0 in range(0, w, tile):
                patch = base[y0:y0 + tile, x0:x0 + tile].astype(np.uint8)
                rad = int(rng.integers(0, 6))  # 旧缺陷：各块膨胀半径随机
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
                row.append(cv2.dilate(patch, kernel).astype(np.float32))
            tiled.append(row)
        return block_boundary_consistent(
            np.zeros_like(base), tiles=tiled, tile=tile,
            dilate_px=dilate_px, feather=feather)

    if isinstance(mask, np.ndarray) and mask.ndim == 2:
        shape = mask.shape
    else:
        shape = tuple(int(v) for v in mask)  # 允许直接传 (h, w)
    if tiles is not None:
        canvas = _merge_tiles(tiles, shape, tile)
    else:
        canvas = _norm01(mask)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * int(dilate_px) + 1, 2 * int(dilate_px) + 1))
    dilated = cv2.dilate((canvas > 0.5).astype(np.uint8), kernel)
    dist = cv2.distanceTransform(dilated, cv2.DIST_L2, 3)
    soft = np.clip(dist / max(float(feather), 1.0), 0.0, 1.0).astype(np.float32)
    return {"mask": soft, "seam_score": _seam_score(soft, tile),
            "tile": int(tile), "dilate_px": int(dilate_px)}


# --------------------------------------------------------------------------
# 修复 6：缓存键强制时间戳
# --------------------------------------------------------------------------

def cache_key_timestamp(timestamp: Any, *parts: Any,
                        prefix: str = "logo") -> str:
    """生成带时间戳的缓存键，格式 ``<prefix>:t=<ts>:<内容哈希>``。

    时间戳放在键的显式位置并参与哈希，任何帧间差异都不会复用错误缓存；
    搭配 :class:`FrameCache` 使用时，缺少 ``t=`` 字段的键会被直接拒绝。
    """
    def _hashable(p: Any) -> str:
        if isinstance(p, np.ndarray):
            return f"ndarray:{p.shape}:{p.dtype}:" \
                   f"{hashlib.sha1(p.tobytes()).hexdigest()[:12]}"
        return json.dumps(p, sort_keys=True, default=str, ensure_ascii=False)

    payload = json.dumps(
        [str(timestamp)] + [_hashable(p) for p in parts],
        sort_keys=True, ensure_ascii=False)
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}:t={timestamp}:{digest}"


class FrameCache:
    """帧级缓存：强制键内携带时间戳，杜绝前后帧串用。"""

    def __init__(self) -> None:
        self._store: dict[str, Any] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def _check_key(key: str) -> None:
        if "t=" not in str(key):
            raise ValueError(
                f"缓存键缺少时间戳字段 't='，拒绝写入/读取: {key!r}")

    def get(self, key: str, default: Any = None) -> Any:
        self._check_key(key)
        if key in self._store:
            self.hits += 1
            return self._store[key]
        self.misses += 1
        return default

    def set(self, key: str, value: Any) -> None:
        self._check_key(key)
        self._store[key] = value

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses,
                "size": len(self._store)}


# --------------------------------------------------------------------------
# 端到端管线
# --------------------------------------------------------------------------

def load_logo_video(source: Any = 1) -> tuple[np.ndarray, dict[str, Any]]:
    """加载视频：整数→内置合成素材；路径→cv2.VideoCapture；数组→原样返回。"""
    fixture = _fixture_if_int(source)
    if fixture is not None:
        t_count, h, w = fixture.shape[:3]
        meta = {"fps": _FIXTURE_FPS, "size": (w, h), "frames": t_count,
                "synthetic": True, "logo_box": _FIXTURE_LOGO_BOX,
                "timestamp_ms": [int(round(t * 1000.0 / _FIXTURE_FPS))
                                 for t in range(t_count)]}
        return fixture, meta

    if isinstance(source, np.ndarray):
        seq = source
        t_count, h, w = seq.shape[:3]
        return seq, {"fps": _FIXTURE_FPS, "size": (w, h),
                     "frames": t_count, "synthetic": False}

    path = Path(source)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频: {path}")
    frames = []
    timestamps = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    meta = {"fps": cap.get(cv2.CAP_PROP_FPS) or _FIXTURE_FPS,
            "size": (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))),
            "frames": len(frames), "synthetic": False,
            "timestamp_ms": timestamps}
    cap.release()
    return _stack(frames), meta


def detect_logo(frames: Any, *, min_area: int = 16) -> dict[str, Any]:
    """检测台标：返回外接框、软掩码与置信度。"""
    fixture = _fixture_if_int(frames)
    if fixture is not None:
        frames = fixture
    seq = _stack(frames)
    soft = alpha_logo_mask(seq, min_area=min_area)
    bw = (soft > 0.4).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, 8)
    if n <= 1:
        return {"box": None, "mask": soft, "score": 0.0}
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x = int(stats[biggest, cv2.CC_STAT_LEFT])
    y = int(stats[biggest, cv2.CC_STAT_TOP])
    box = (x, y,
           x + int(stats[biggest, cv2.CC_STAT_WIDTH]),
           y + int(stats[biggest, cv2.CC_STAT_HEIGHT]))
    score = float(soft[labels == biggest].mean())
    return {"box": box, "mask": soft, "score": score}


def remove_logo(frames: Any = 1, *, roi: Sequence[int] | None = None,
                split_subtitle: bool = True, tile: int = 64,
                ref_radius: int = 3) -> dict[str, Any]:
    """端到端台标去除管线。

    掩码估计 → 时域稳定 → 字幕层分离（修补掩码排除字幕）→ 分块一致化 →
    运动补偿时域修补，缓存键全部携带时间戳。
    """
    fixture = _fixture_if_int(frames)
    if fixture is not None:
        frames = fixture
    seq = _stack(frames)
    t_count = seq.shape[0]

    logo_soft = alpha_logo_mask(seq, roi)
    stable = temporal_mask_stabilize(
        np.tile(logo_soft[None], (t_count, 1, 1)))

    subtitle = subtitle_layer_split(seq, logo_soft) if split_subtitle \
        else None

    cache = FrameCache()
    cache_keys = []
    out_frames = []
    for t in range(t_count):
        block = block_boundary_consistent(stable[t], tile=tile)["mask"]
        if subtitle is not None:
            block = block * (1.0 - subtitle["subtitle_mask"][t])
        refs = [seq[j] for j in range(max(0, t - ref_radius),
                                      min(t_count, t + ref_radius + 1))
                if j != t]
        repaired = motion_comp_inpaint(seq[t], refs, block)
        key = cache_key_timestamp(t, "repaired-frame", seq[t].shape)
        cache.set(key, repaired)
        cache_keys.append(key)
        out_frames.append(repaired)

    return {"frames": _stack(out_frames), "mask": stable,
            "subtitle_mask": None if subtitle is None
            else subtitle["subtitle_mask"],
            "subtitle_boxes": None if subtitle is None
            else subtitle["text_boxes"],
            "base_frames": None if subtitle is None
            else subtitle["base_frames"],
            "cache_keys": cache_keys, "cache_stats": cache.stats()}


def present_logo(result_or_frames: Any, mask: np.ndarray | None = None
                 ) -> np.ndarray:
    """把台标掩码轮廓（绿）与字幕框（蓝）叠加到帧上，返回可视化帧序列。"""
    fixture = _fixture_if_int(result_or_frames)
    if fixture is not None:
        result_or_frames = remove_logo(fixture)
    if isinstance(result_or_frames, dict):
        frames = _stack(result_or_frames["frames"])
        masks = np.asarray(result_or_frames["mask"])
        sub = result_or_frames.get("subtitle_mask")
    else:
        frames = _stack(result_or_frames)
        m = _norm01(mask) if mask is not None else np.zeros(frames.shape[1:3])
        masks = np.tile(m[None], (frames.shape[0], 1, 1))
        sub = None

    vis = frames.copy()
    for t in range(vis.shape[0]):
        contours, _ = cv2.findContours(
            (masks[t] > 0.5).astype(np.uint8),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis[t], contours, -1, (0, 255, 0), 1)
        if sub is not None:
            contours, _ = cv2.findContours(
                (sub[t] > 0.5).astype(np.uint8),
                cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis[t], contours, -1, (255, 0, 0), 1)
    return vis


def validate_logo(result_or_frames: Any, masks: Any = None) -> dict[str, Any]:
    """结构与取值校验：形状、有限性、取值范围与黑帧检测。"""
    fixture = _fixture_if_int(result_or_frames)
    if fixture is not None:
        result_or_frames = remove_logo(fixture)
    if isinstance(result_or_frames, dict):
        frames = _stack(result_or_frames["frames"])
        masks = np.asarray(result_or_frames["mask"])
    else:
        frames = _stack(result_or_frames)
    issues: list[str] = []
    checks: dict[str, Any] = {"frames": int(frames.shape[0])}

    checks["finite"] = bool(np.isfinite(frames).all())
    if not checks["finite"]:
        issues.append("输出帧包含非有限值")
    checks["in_range"] = bool(frames.min() >= 0 and frames.max() <= 255)
    if not checks["in_range"]:
        issues.append("输出帧超出 uint8 范围")
    black_ratio = float((frames < 4).all(axis=-1).mean()) if frames.ndim == 4 \
        else float((frames < 4).mean())
    checks["black_ratio"] = black_ratio
    if black_ratio > 0.02:
        issues.append("存在大面积黑帧，疑似修补失败")
    if masks is not None:
        m = np.asarray(masks, dtype=np.float32)
        checks["mask_range_ok"] = bool(m.min() >= 0.0 and m.max() <= 1.0)
        checks["mask_coverage"] = float((m > 0.5).mean())
        if not checks["mask_range_ok"]:
            issues.append("掩码超出 [0,1] 范围")
        if checks["mask_coverage"] == 0.0:
            issues.append("掩码为空")
    return {"ok": not issues, "issues": issues, "checks": checks}


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def metrics_logo(original: Any, repaired: np.ndarray | None = None,
                 mask: np.ndarray | None = None) -> dict[str, float]:
    """修补质量指标：整体/掩码区 PSNR、MAE 与 SSIM（可用时）。"""
    fixture = _fixture_if_int(original)
    if fixture is not None:
        result = remove_logo(fixture)
        original = fixture
        repaired = result["frames"]
        mask = result["mask"]
    a = _stack(original)
    b = _stack(repaired)
    metrics = {
        "psnr": _psnr(a, b),
        "mae": float(np.mean(np.abs(a.astype(np.float32)
                                      - b.astype(np.float32)))),
    }
    if mask is not None:
        m = np.asarray(mask) > 0.5
        if m.ndim == 2:
            m = np.tile(m[None], (a.shape[0], 1, 1))
        if m.any():
            metrics["psnr_logo_region"] = _psnr(a[m], b[m])
            metrics["mae_logo_region"] = float(
                np.mean(np.abs(a[m].astype(np.float32)
                               - b[m].astype(np.float32))))
    try:
        first_a, first_b = _to_u8(a[0]), _to_u8(b[0])
        quality = cv2.QualitySSIM_create(first_a)
        ssim_result = quality.compute(first_b)
        ssim_val = ssim_result[0] if isinstance(ssim_result, tuple) \
            else ssim_result
        metrics["ssim"] = float(np.mean(ssim_val))
    except (cv2.error, AttributeError):
        metrics["ssim"] = 1.0 - metrics["mae"] / 255.0
    return metrics


def _iou(a: np.ndarray, b: np.ndarray, thr: float = 0.5) -> float:
    A, B = a > thr, b > thr
    union = np.logical_or(A, B).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(A, B).sum() / union)


def audit_logo(original: Any, result: dict | None = None) -> dict[str, Any]:
    """流水线审计：掩码呼吸、字幕误伤、接缝跳变与缓存键时间戳合规。"""
    fixture = _fixture_if_int(original)
    if fixture is not None:
        original = fixture
        result = remove_logo(original)
    if result is None:
        result = remove_logo(original)
    frames = _stack(original)
    masks = np.asarray(result["mask"])
    issues: list[str] = []
    checks: dict[str, Any] = {}

    if masks.shape[0] > 1:
        ious = [_iou(masks[t - 1], masks[t]) for t in range(1, masks.shape[0])]
        checks["mask_iou_mean"] = float(np.mean(ious))
        checks["mask_iou_std"] = float(np.std(ious))
        if checks["mask_iou_std"] > 0.05:
            issues.append("掩码帧间 IoU 波动过大，仍存在呼吸效应")
    else:
        checks["mask_iou_mean"] = 1.0
        checks["mask_iou_std"] = 0.0

    sub = result.get("subtitle_mask")
    if sub is not None:
        overlap = int(np.logical_and(masks > 0.5, sub > 0.5).sum())
        checks["subtitle_repair_overlap_px"] = overlap
        if overlap > 0:
            issues.append("修补掩码与字幕层存在重叠，字幕可能被误擦")

    seam = block_boundary_consistent(masks[0], tile=64)["seam_score"]
    checks["seam_score"] = seam
    if seam > 0.1:
        issues.append("分块接缝处掩码跳变明显")

    bad_keys = [k for k in result["cache_keys"] if "t=" not in k]
    checks["cache_keys_total"] = len(result["cache_keys"])
    checks["cache_keys_missing_timestamp"] = len(bad_keys)
    if bad_keys:
        issues.append("存在缺少时间戳的缓存键")

    checks["finite_output"] = bool(np.isfinite(result["frames"]).all())
    if not checks["finite_output"]:
        issues.append("修补输出含非有限值")
    return {"ok": not issues, "issues": issues, "checks": checks}


def fallback_logo(frame: Any, mask: Any = None, *,
                  radius: int = 3) -> np.ndarray:
    """降级路径：无可用时域参考时的纯空间 inpaint（TELEA）。"""
    fixture = _fixture_if_int(frame)
    if fixture is not None:
        seq = fixture
        frame = seq[seq.shape[0] // 2]
        mask = alpha_logo_mask(seq)
    f = _to_u8(frame)
    if mask is None:
        h, w = f.shape[:2]
        mask = np.zeros((h, w), np.float32)
        mask[int(h * 0.1):int(h * 0.3), int(w * 0.1):int(w * 0.4)] = 1.0
    m = (_norm01(mask) > 0.5).astype(np.uint8) * 255
    return cv2.inpaint(f, m, int(radius), cv2.INPAINT_TELEA)


def determinism_logo(n_frames: Any = 1, runs: int = 2) -> dict[str, Any]:
    """重复运行整条管线，验证逐字节确定性与缓存键稳定性。"""
    if not _is_int_like(n_frames):
        seq = _stack(n_frames)
    else:
        seq = _synthetic_clip(max(int(n_frames), 12))
    outputs = [remove_logo(seq) for _ in range(max(int(runs), 2))]
    baseline = outputs[0]["frames"]
    diffs = [int(np.abs(baseline.astype(np.int16)
                        - o["frames"].astype(np.int16)).max())
             for o in outputs[1:]]
    keys_stable = all(outputs[0]["cache_keys"] == o["cache_keys"]
                      for o in outputs[1:])
    deterministic = all(d == 0 for d in diffs) and keys_stable
    return {"deterministic": deterministic,
            "max_abs_diff": max(diffs, default=0),
            "cache_keys_stable": keys_stable,
            "runs": len(outputs)}
