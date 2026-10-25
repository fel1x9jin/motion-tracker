#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
motion_tracker.py —— 视频里"会动的东西"：自动框出 → 编号计数 → 画运动轨迹 → 算速度和方向

三种检测方式
  motion（默认）  任何会动的东西都能抓（人、车、球、动物……），不需要模型，纯 OpenCV
  face            人脸（自带模型，适合电脑摄像头实时）
  yolo            按类别识别（person / car / sports ball …），需要 pip install ultralytics

固定机位、手持拍摄都支持：会自动估计镜头的晃动/平移并抵消掉，
所以手持视频里的速度和轨迹是"相对场景"的，而不是相对画面的。

命令行
  python motion_tracker.py video.mp4
  python motion_tracker.py video.mp4 --detector yolo --classes person,car
  python motion_tracker.py video.mp4 --line 0,600,1920,600            # 越线计数（进/出）
  python motion_tracker.py video.mp4 --calib 200,900,1700,900,10       # 两点实际相距 10 米 → 输出 km/h
  python motion_tracker.py video.mp4 --grid                            # 导出带坐标网格的首帧，方便量坐标
  python motion_tracker.py video.mp4 --small                           # 俯拍人群 / 远处的小物体
  python motion_tracker.py 0                                           # 电脑摄像头实时（运动物体）
  python motion_tracker.py 0 --detector face                           # 电脑摄像头实时（人脸）

在你自己的代码里调用
  from motion_tracker import track_video
  summary = track_video("video.mp4", out_dir="output")          # 整段视频 → 文件 + 汇总 dict

  from motion_tracker import MotionTrackingPipeline, TrackerConfig
  pipe = MotionTrackingPipeline(TrackerConfig(), fps=30)
  objects = pipe.update(frame)      # 逐帧：返回当前画面里每个物体的 id/框/速度/方向
  annotated = pipe.draw(frame)      # 画好框和轨迹的帧

给网站/App 用：python server.py  →  HTTP 接口（见 server.py / README.md）
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

__version__ = "1.0.0"

DIRS_ZH = ["右", "右上", "上", "左上", "左", "左下", "下", "右下"]


# ============================================================================
# 配置
# ============================================================================
@dataclass
class TrackerConfig:
    # ---- 检测 ----
    detector: str = "motion"          # "motion" 任何运动物体 | "person" 人（YOLOX，可商用，不用装 PyTorch）
                                      # | "face" 人脸 | "yolo" 按类别识别（ultralytics）
    camera: str = "auto"              # "auto" 自动判断 | "fixed" 固定机位 | "moving" 手持/会晃
    min_area: float = 0.0004          # motion: 运动区域最小面积（占画面比例），更小的当噪点
    max_area: float = 0.6             # motion: 最大面积（防止整屏闪光被当成一个物体）
    sensitivity: float = 1.0          # motion: 灵敏度倍数，>1 更灵敏（小物体/慢物体），<1 更保守（少误检）
    small_objects: bool = False       # 物体很小很密（俯拍人群、远处的球）：用原分辨率处理、更细地切分
    yolo_model: str = "yolov8n.pt"    # yolo: 模型文件，首次运行自动下载
    yolo_classes: Optional[List[str]] = None   # yolo: 只要这些类别，例 ["person", "car"]；None = 全部
    yolo_conf: float = 0.35           # yolo: 置信度阈值
    yolo_imgsz: int = 640
    yolox_model: str = "yolox_nano.onnx"   # person: models/ 里的 YOLOX 模型（nano 快 / tiny 更准）
    yolox_imgsz: int = 416                 # person: 输入尺寸（416 快，640 对远处小人更准）
    # ---- 追踪 / 计数 ----
    min_hits: int = 3                 # 连续检测到几次才确认是一个目标（防闪烁误检）
    max_lost_s: float = 1.0           # 目标被挡住/消失多少秒内回来，还算同一个编号
    min_move: float = 0.5             # 至少移动 0.5 倍自身尺寸才算"会动的物体"并计数
    min_track_s: float = 0.3          # 至少持续出现这么多秒才计数（过滤一闪而过的碎片/噪点）
    count_static: bool = False        # True = 不动的也编号计数（例如 yolo 模式数画面里总人数）
    # ---- 速度 ----
    speed_window_s: float = 0.5       # 用最近多少秒的位移算速度（越大越平滑，越小越灵敏）
    meters_per_pixel: Optional[float] = None   # 标定后输出 m/s、km/h（见 --calib）
    # ---- 越线计数 ----
    line: Optional[Tuple[float, float, float, float]] = None   # (x1,y1,x2,y2) 原视频首帧像素坐标
    # ---- 输出 / 性能 ----
    trail_s: float = 3.0              # 视频上轨迹尾巴保留几秒
    show_static: bool = False         # 视频上也用灰框画出不动的目标
    process_max_side: int = 960       # 内部处理分辨率（长边像素），越小越快
    output_max_side: int = 1920       # 输出视频分辨率上限（长边像素）
    stride: int = 1                   # 每隔几帧处理一次（2 = 快一倍，精度略降）

    def validate(self) -> "TrackerConfig":
        if self.detector not in ("motion", "yolo", "face", "person"):
            raise ValueError("detector 只能是 motion / person / face / yolo")
        if self.camera not in ("auto", "fixed", "moving"):
            raise ValueError("camera 只能是 auto / fixed / moving")
        if self.stride < 1:
            raise ValueError("stride 至少为 1")
        return self


# ============================================================================
# 小工具
# ============================================================================
def _h(a23: np.ndarray) -> np.ndarray:
    m = np.eye(3)
    m[:2, :] = a23
    return m


def _apply(m: np.ndarray, pts) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    return p @ m[:2, :2].T + m[:2, 2]


def _scale(m: np.ndarray) -> float:
    s = math.sqrt(abs(float(np.linalg.det(m[:2, :2]))))
    return s if s > 1e-6 else 1.0


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def _color(i: int) -> Tuple[int, int, int]:
    hue = (i * 0.618033988749895) % 1.0
    hsv = np.uint8([[[int(hue * 179), 210, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def _deg(angle: float) -> float:
    """角度保留 1 位小数并落在 [0, 360)（避免 359.97 四舍五入成 360.0）。"""
    return round(angle, 1) % 360.0


def _dir_zh(angle_deg: float) -> str:
    return DIRS_ZH[int(((angle_deg % 360) + 22.5) // 45) % 8]


def _xywh_to_xyxy(b: np.ndarray) -> np.ndarray:
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], axis=1)


def _iou_matrix(a_xywh: np.ndarray, b_xywh: np.ndarray) -> np.ndarray:
    a, b = _xywh_to_xyxy(a_xywh), _xywh_to_xyxy(b_xywh)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def _merge_boxes(boxes: List[List[float]], margin: float) -> List[List[float]]:
    """把彼此挨着/重叠的框合并（一个人被拆成头、腿几块时拼回去）。"""
    boxes = [list(map(float, b)) for b in boxes]
    merged = True
    while merged and len(boxes) > 1:
        merged = False
        out = []
        while boxes:
            a = boxes.pop()
            i = 0
            while i < len(boxes):
                b = boxes[i]
                if (a[0] - margin <= b[2] and b[0] - margin <= a[2]
                        and a[1] - margin <= b[3] and b[1] - margin <= a[3]):
                    a = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    boxes.pop(i)
                    merged = True
                    i = 0
                else:
                    i += 1
            out.append(a)
        boxes = out
    return boxes


def _merge_overlapping(boxes: List[List[float]], thr: float = 0.35) -> List[List[float]]:
    """只合并"大部分重叠"的框（重叠面积 ≥ 较小框的 thr），挨着但不重叠的不合并——人群里不会连锁合成大框。"""
    boxes = sorted((list(map(float, b)) for b in boxes), key=lambda b: -(b[2] - b[0]) * (b[3] - b[1]))
    out: List[List[float]] = []
    for b in boxes:
        ab = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        for a in out:
            iw = min(a[2], b[2]) - max(a[0], b[0])
            ih = min(a[3], b[3]) - max(a[1], b[1])
            if iw > 0 and ih > 0 and iw * ih / ab >= thr:
                a[:] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                break
        else:
            out.append(b)
    return out


def _cross_side(p0, p1, a, b) -> int:
    """轨迹段 p0→p1 是否穿过线段 a-b。返回 +1 / -1（穿越方向），0 = 没穿过。"""
    def cr(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    s0, s1 = cr(a, b, p0), cr(a, b, p1)
    if s0 * s1 >= 0:
        return 0
    if cr(p0, p1, a) * cr(p0, p1, b) > 0:
        return 0
    return 1 if s1 > 0 else -1


def _color_hist(img_bgr: np.ndarray, box) -> np.ndarray:
    """框内的颜色直方图（H×S），用来区分交错走过的两个人。"""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    # 只取框中间 80%，少混进背景
    dx, dy = (x2 - x1) // 10, (y2 - y1) // 10
    x1, y1, x2, y2 = max(0, x1 + dx), max(0, y1 + dy), min(w, x2 - dx), min(h, y2 - dy)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return np.full(12 * 6, 1.0 / 72, np.float32)
    hsv = cv2.cvtColor(img_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [12, 6], [0, 180, 0, 256]).flatten()
    return (hist / max(float(hist.sum()), 1e-6)).astype(np.float32)


def _bhattacharyya(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """直方图距离矩阵：0 = 颜色完全一样，1 = 完全不同。"""
    bc = np.sqrt(a) @ np.sqrt(b).T
    return np.sqrt(np.clip(1.0 - bc, 0.0, 1.0))


@dataclass
class Detection:
    box: np.ndarray           # x1, y1, x2, y2（处理分辨率下的画面坐标）
    label: str = "object"
    conf: float = 1.0


# ============================================================================
# 镜头运动估计（手持拍摄时抵消晃动/平移）
# ============================================================================
class CameraMotionEstimator:
    """用背景上的特征点光流估计"上一帧 → 当前帧"的相似变换（平移+旋转+缩放）。"""

    def __init__(self, max_side: int = 640):
        self.max_side = max_side
        self.prev = None
        self.f = 1.0

    def estimate(self, gray: np.ndarray, exclude_boxes=None) -> Tuple[np.ndarray, float]:
        h, w = gray.shape[:2]
        f = min(1.0, self.max_side / max(h, w))
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
        prev, self.prev = self.prev, small
        eye = np.eye(3)
        if prev is None or prev.shape != small.shape:
            return eye, 0.0

        mask = None
        if exclude_boxes:   # 在运动物体上取的特征点会干扰镜头运动估计，挖掉
            mask = np.full(prev.shape, 255, np.uint8)
            for x1, y1, x2, y2 in exclude_boxes:
                pw, ph = (x2 - x1) * 0.1, (y2 - y1) * 0.1
                mask[max(0, int((y1 - ph) * f)):int((y2 + ph) * f) + 1,
                     max(0, int((x1 - pw) * f)):int((x2 + pw) * f) + 1] = 0
            if mask.mean() < 255 * 0.3:
                mask = None

        # 分格取特征点：保证点均匀铺满画面（否则会只挑到运动物体的强角点，把物体运动误当成镜头运动）
        sh, sw = prev.shape[:2]
        gy, gx = 4, 4
        found = []
        for r in range(gy):
            for c in range(gx):
                y0, y1, x0, x1 = r * sh // gy, (r + 1) * sh // gy, c * sw // gx, (c + 1) * sw // gx
                cell_mask = None if mask is None else mask[y0:y1, x0:x1]
                if cell_mask is not None and cell_mask.max() == 0:
                    continue
                p = cv2.goodFeaturesToTrack(prev[y0:y1, x0:x1], maxCorners=25, qualityLevel=0.02,
                                            minDistance=8, blockSize=7, mask=cell_mask)
                if p is not None:
                    found.append(p.reshape(-1, 2) + np.array([x0, y0], np.float32))
        if not found:
            return eye, 0.0
        pts = np.concatenate(found).astype(np.float32).reshape(-1, 1, 2)
        if len(pts) < 15:
            return eye, 0.0
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev, small, pts, None, winSize=(21, 21), maxLevel=3)
        if nxt is None:
            return eye, 0.0
        ok = st.reshape(-1) == 1
        p0, p1 = pts.reshape(-1, 2)[ok], nxt.reshape(-1, 2)[ok]
        if len(p0) < 15:
            return eye, 0.0
        a, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                             maxIters=1000, confidence=0.99)
        if a is None or inl is None or int(inl.sum()) < 12:
            return eye, 0.0
        m = _h(a)
        if f < 1:   # 换算回处理分辨率
            s = np.diag([f, f, 1.0])
            m = np.linalg.inv(s) @ m @ s
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
        mag = float(np.linalg.norm(_apply(m, corners) - corners, axis=1).mean())
        if mag < 0.15:      # 亚像素噪声，当作没动
            return eye, mag
        return m, mag


# ============================================================================
# 检测器
# ============================================================================
class MotionDetector:
    """不认类别，只看"哪里在动"。
    主力：背景建模 MOG2（能抠出完整轮廓，慢速物体也行）。镜头在动时，先把每一帧"稳像"
          对齐回一个锚定画面再建模；镜头移得太远就换锚点重建背景。
    后备：背景模型刚建/重建的头一秒，用对齐后的三帧差分。
    """

    def __init__(self, cfg: TrackerConfig, shape: Tuple[int, int], fps: float):
        h, w = shape
        long_side = max(h, w)
        sens = max(cfg.sensitivity, 1e-3)
        self.shape = (h, w)
        self.fps = fps
        small = cfg.small_objects
        self.min_px = cfg.min_area * h * w / sens * (0.15 if small else 1.0)
        self.max_px = cfg.max_area * h * w
        self.diff_thr = 18.0 / sens
        self.var_thr = (20.0 if small else 25.0) / sens
        k = lambda n: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
        self.k_open = k(3)
        if small:   # 小而密的物体（俯拍人群）：拼接要轻，不然挨着的人会粘成一团
            self.k_close, self.k_close_diff, self.dil, self.margin = k(5), k(5), 3, 1
        else:
            self.k_close = k(max(5, long_side // 64) | 1)
            self.k_close_diff = k(max(7, long_side // 40) | 1)   # 帧差只抠出边缘，更碎，要更强地拼接
            self.dil = max(3, long_side // 192) | 1
            self.margin = max(2, long_side // 160)
        self.k_dilate = k(self.dil)
        self.small = small
        self.anchor = None                                    # 背景模型对应的锚定画面（场景坐标 → 锚定画面）
        self.valid_age = None
        self.reset_dev = 0.06 * long_side                     # 镜头离锚点超过画面 6% 就换锚点重建背景
        self.recent: deque = deque(maxlen=max(8, int(fps * 0.6)))   # 最近 0.6 秒的帧，重建背景时用来"预热"
        self.gap = max(1, int(round(fps / 8.0)))          # 差分间隔约 1/8 秒
        self.hist: deque = deque(maxlen=2 * self.gap + 1)
        self.mog = None
        self.mog_n = 0
        self.warm = max(5, int(fps * 0.8))
        self.last_mask = None

    def _new_mog(self):
        return cv2.createBackgroundSubtractorMOG2(history=int(max(200, self.fps * 15)),
                                                  varThreshold=self.var_thr, detectShadows=True)

    def _reset_background(self, C: np.ndarray):
        h, w = self.shape
        self.mog, self.mog_n = self._new_mog(), 0
        self.anchor = C.copy()
        self.valid_age = np.zeros(self.shape, np.uint16)
        if len(self.recent) < 8:
            return
        # 预热：把最近几帧对齐到新锚点喂给背景模型，换锚点后马上就能用，不用等一秒
        ones = np.full((h, w), 255, np.uint8)
        valid_all = np.ones((h, w), bool)
        for img, ck in self.recent:
            m = self.anchor @ np.linalg.inv(ck)
            if np.allclose(m, np.eye(3), atol=1e-3):
                self.mog.apply(img)
                continue
            self.mog.apply(cv2.warpAffine(img, m[:2], (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
            valid_all &= cv2.warpAffine(ones, m[:2], (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0
        self.mog_n = max(len(self.recent), self.warm)
        self.valid_age[valid_all] = self.mog_n

    def detect(self, blur_bgr: np.ndarray, gray: np.ndarray, C: np.ndarray, camera_moving: bool) -> List[Detection]:
        self.hist.append((gray, C.copy()))
        self.recent.append((blur_bgr, C.copy()))
        h, w = self.shape
        if camera_moving and not self.small:
            # 普通模式下镜头在明显晃动：用对齐后的帧差（对剧烈抖动更稳）；镜头稳下来后再重建背景
            self.mog = None
            mask = self._diff_mask()
            if mask is None:
                return []
            self.last_mask = mask
            return self._boxes(mask, True)
        if self.mog is None:
            self._reset_background(C)
        m_a = self.anchor @ np.linalg.inv(C)             # 当前画面 → 锚定画面
        corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
        if np.linalg.norm(_apply(m_a, corners) - corners, axis=1).mean() > self.reset_dev:
            self._reset_background(C)                    # 镜头走远了，换个锚点重新学背景
            m_a = np.eye(3)
        ident = np.allclose(m_a, np.eye(3), atol=1e-3)
        if ident:
            frame_a, valid = blur_bgr, None
        else:                                            # 稳像：把当前帧对齐回锚定画面
            frame_a = cv2.warpAffine(blur_bgr, m_a[:2], (w, h), flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
            valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), m_a[:2], (w, h),
                                   flags=cv2.INTER_NEAREST, borderValue=0) > 0
        fg = self.mog.apply(frame_a)
        self.mog_n += 1
        # 只用"自建模以来一直在画面里"的区域：边缘新露出来的地方背景还没学过
        self.valid_age = np.minimum(self.valid_age + 1, 60000).astype(np.uint16)
        if valid is not None:
            self.valid_age[~valid] = 0
        mask = None
        if self.mog_n > self.warm:
            m = (fg >= 200) & (self.valid_age >= min(self.mog_n, 60000))   # 127 是阴影，去掉
            if m.mean() < 0.45:                          # 整屏都变 = 光线突变，这帧不用
                if not ident:                            # 掩码转回当前画面坐标
                    m = cv2.warpAffine(m.astype(np.uint8), np.linalg.inv(m_a)[:2], (w, h),
                                       flags=cv2.INTER_NEAREST, borderValue=0) > 0
                mask = m
        diff_mode = mask is None
        if diff_mode:
            mask = self._diff_mask()
        if mask is None:
            return []
        self.last_mask = mask
        return self._boxes(mask, diff_mode)

    def _diff_mask(self) -> Optional[np.ndarray]:
        if len(self.hist) < 2 * self.gap + 1:
            return None
        g0, c0 = self.hist[-1]
        h, w = g0.shape
        out = None
        for k in (self.gap, 2 * self.gap):
            gk, ck = self.hist[-1 - k]
            m = c0 @ np.linalg.inv(ck)           # 第 k 帧之前的画面 → 当前画面坐标
            if np.allclose(m, np.eye(3), atol=1e-3):
                aligned, valid = gk, None
            else:
                aligned = cv2.warpAffine(gk, m[:2], (w, h), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REPLICATE)
                valid = cv2.warpAffine(np.full((h, w), 255, np.uint8), m[:2], (w, h),
                                       flags=cv2.INTER_NEAREST, borderValue=0)
                valid = cv2.erode(valid, self.k_open, iterations=2) > 0
            d = cv2.absdiff(g0, aligned) > self.diff_thr
            if valid is not None:
                d &= valid
            out = d if out is None else (out & d)   # 两次差分取交集：只留"现在"的位置，去掉残影
        return out

    def _boxes(self, mask: np.ndarray, diff_mode: bool = False) -> List[Detection]:
        m = mask.astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.k_open)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.k_close_diff if diff_mode else self.k_close)
        m = cv2.dilate(m, self.k_dilate)
        n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        boxes = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area >= self.min_px:
                boxes.append([x, y, x + bw, y + bh, area])
        if len(boxes) > 150:                     # 噪声帧保护
            boxes = sorted(boxes, key=lambda b: -b[4])[:150]
        if self.small:      # 人挤人时"合并相邻框"会连锁合成一个大框，小物体模式只合并大部分重叠的碎块
            boxes = _merge_overlapping([b[:4] for b in boxes])
        else:
            boxes = _merge_boxes([b[:4] for b in boxes], self.margin * (2 if diff_mode else 1))
        shrink = self.dil // 2                   # 抵消膨胀造成的外扩
        H, W = self.shape
        dets = []
        for x1, y1, x2, y2 in boxes:
            x1, y1 = min(x1 + shrink, x2 - 1), min(y1 + shrink, y2 - 1)
            x2, y2 = max(x2 - shrink, x1 + 1), max(y2 - shrink, y1 + 1)
            if (x2 - x1) * (y2 - y1) <= self.max_px:
                dets.append(Detection(np.array([x1, y1, min(x2, W), min(y2, H)], float)))
        return dets


YUNET_FILE = "face_detection_yunet_2023mar.onnx"
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/" + YUNET_FILE
HAAR_FILE = "haarcascade_frontalface_default.xml"
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


class FaceDetector:
    """人脸检测。
    优先用 YuNet（深度学习，侧脸/暗光/戴眼镜都更稳）：models/ 里有 face_detection_yunet_2023mar.onnx 就用它，
    没有会尝试自动下载一次（约 0.2MB）；下载不了就用程序自带的 Haar 模型（正脸效果好，侧脸较弱）。
    """

    def __init__(self, cfg: TrackerConfig):
        self.yunet = None
        self.cascade = None
        self.kind = ""
        yn = os.path.join(MODELS_DIR, YUNET_FILE)
        if not os.path.isfile(yn):
            self._try_download(yn)
        if os.path.isfile(yn) and hasattr(cv2, "FaceDetectorYN"):
            try:
                self.yunet = cv2.FaceDetectorYN.create(yn, "", (320, 320), 0.7, 0.3, 500)
                self.kind = "YuNet"
            except Exception as e:                        # noqa: BLE001 —— 模型不兼容就退回 Haar
                sys.stderr.write(f"YuNet 人脸模型加载失败，改用 Haar：{e}\n")
                self.yunet = None
        if self.yunet is None:
            self._load_haar()

    @staticmethod
    def _try_download(path: str):
        marker = path + ".failed"                         # 下载失败过：7 天内不再尝试，免得每次启动都卡住
        try:
            if os.path.isfile(marker) and time.time() - os.path.getmtime(marker) < 7 * 86400:
                return
        except OSError:
            pass
        sys.stderr.write("正在尝试下载更准的人脸模型 YuNet（约 0.2MB，最多等 15 秒）…\n")
        tmp = path + ".part"
        try:
            import urllib.request
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with urllib.request.urlopen(YUNET_URL, timeout=15) as r, open(tmp, "wb") as fh:
                fh.write(r.read())
            if os.path.getsize(tmp) > 100_000:            # 正常约 230KB；太小说明下载到的不是模型
                os.replace(tmp, path)
                sys.stderr.write("YuNet 下载完成\n")
                return
        except Exception:                                 # noqa: BLE001 —— 下载失败就用自带的 Haar
            pass
        for f in (tmp,):
            try:
                os.remove(f)
            except OSError:
                pass
        try:
            open(marker, "w").close()
        except OSError:
            pass
        sys.stderr.write("下载不了，先用自带的人脸模型（正脸效果好）\n")

    def _load_haar(self):
        paths = [os.path.join(MODELS_DIR, HAAR_FILE)]
        if hasattr(cv2, "data") and getattr(cv2.data, "haarcascades", None):
            paths.append(os.path.join(cv2.data.haarcascades, HAAR_FILE))
        for p in paths:
            if os.path.isfile(p):
                c = cv2.CascadeClassifier(p)
                if not c.empty():
                    self.cascade, self.kind = c, "Haar"
                    return
        raise RuntimeError(f"找不到人脸模型：请确认 models/{HAAR_FILE} 和 motion_tracker.py 在同一个文件夹里")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        if self.yunet is not None:
            try:
                self.yunet.setInputSize((w, h))
                _, faces = self.yunet.detect(frame)
                if faces is None:
                    return []
                return [Detection(np.array([f[0], f[1], f[0] + f[2], f[1] + f[3]], float), "face", float(f[-1]))
                        for f in faces]
            except cv2.error as e:
                sys.stderr.write(f"YuNet 运行出错，改用 Haar：{e}\n")
                self.yunet = None
                self._load_haar()
        # Haar：在 ≤360 的小图上找脸（快 3~4 倍，摄像头前的人脸足够大），再换算回来
        f = min(1.0, 360 / max(h, w))
        small = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else frame
        gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        m = max(16, int(0.07 * min(gray.shape)))
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(m, m))
        return [Detection(np.array([x, y, x + fw, y + fh], float) / f, "face", 1.0) for (x, y, fw, fh) in faces]


COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"]
YOLOX_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"


class YoloxDetector:
    """YOLOX（旷视开源，Apache-2.0 协议，可以商用）+ OpenCV 自带的 DNN 推理：不需要装 PyTorch。
    能识别 80 类常见物体（COCO），默认只要 person。所有类别的结果另外放在 last_all 里（比如找手机、桌子）。
    """

    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.size = int(cfg.yolox_imgsz)
        path = cfg.yolox_model if os.path.isfile(cfg.yolox_model) else os.path.join(MODELS_DIR, cfg.yolox_model)
        if not os.path.isfile(path):
            self._download(path)
        self.net = cv2.dnn.readNetFromONNX(path)
        names = [c.lower() for c in (cfg.yolo_classes or ["person"])]
        bad = [c for c in names if c not in COCO_NAMES]
        if bad:
            raise ValueError(f"模型里没有这些类别：{bad}\n可用类别：{', '.join(COCO_NAMES)}")
        self.want = {COCO_NAMES.index(c) for c in names}
        grids, strides = [], []
        for st in (8, 16, 32):
            g = self.size // st
            yv, xv = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
            grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
            strides.append(np.full((g * g, 1), st))
        self.grids = np.concatenate(grids).astype(np.float32)
        self.strides = np.concatenate(strides).astype(np.float32)
        self.last_all: List[Detection] = []

    @staticmethod
    def _download(path: str):
        name = os.path.basename(path)
        sys.stderr.write(f"正在下载人体识别模型 {name}（只需要一次）…\n")
        try:
            import urllib.request
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with urllib.request.urlopen(YOLOX_URL + name, timeout=60) as r, open(path + ".part", "wb") as fh:
                fh.write(r.read())
            os.replace(path + ".part", path)
        except Exception as e:                            # noqa: BLE001
            raise RuntimeError(f"找不到模型 {path}，自动下载也失败了（{e}）。\n"
                               f"可以手动下载 {YOLOX_URL + name} 放进 models 文件夹") from e

    def detect(self, frame: np.ndarray) -> List[Detection]:
        h, w = frame.shape[:2]
        size = self.size
        r = min(size / h, size / w)
        nw, nh = max(1, int(round(w * r))), max(1, int(round(h * r)))
        pad = np.full((size, size, 3), 114, np.uint8)
        pad[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        self.net.setInput(pad.astype(np.float32).transpose(2, 0, 1)[None])
        out = self.net.forward().reshape(-1, 85)
        xy = (out[:, :2] + self.grids) * self.strides
        wh = np.exp(np.clip(out[:, 2:4], -10, 10)) * self.strides
        scores = out[:, 4:5] * out[:, 5:]
        cls = scores.argmax(1)
        conf = scores[np.arange(len(cls)), cls]
        keep = conf >= min(self.cfg.yolo_conf, 0.3)
        if not keep.any():
            self.last_all = []
            return []
        xy, wh, cls, conf = xy[keep], wh[keep], cls[keep], conf[keep]
        boxes = np.concatenate([xy - wh / 2, wh], 1) / r          # x, y, w, h（原图坐标）
        idx = np.array(cv2.dnn.NMSBoxesBatched(boxes.tolist(), conf.tolist(), cls.tolist(),
                                               min(self.cfg.yolo_conf, 0.3), 0.45)).flatten()
        allr, out_d = [], []
        for i in idx:
            x, y, bw, bh = boxes[i]
            b = np.array([max(0, x), max(0, y), min(w, x + bw), min(h, y + bh)], float)
            d = Detection(b, COCO_NAMES[int(cls[i])], float(conf[i]))
            allr.append(d)
            if int(cls[i]) in self.want and conf[i] >= self.cfg.yolo_conf:
                out_d.append(d)
        self.last_all = allr
        return out_d


class YoloDetector:
    """按类别识别（ultralytics YOLO）。"""

    def __init__(self, cfg: TrackerConfig):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise RuntimeError("YOLO 模式需要先安装：pip install ultralytics") from e
        self.cfg = cfg
        self.model = YOLO(cfg.yolo_model)
        names = self.model.names
        self.names = dict(names) if isinstance(names, dict) else dict(enumerate(names))
        self.classes = None
        if cfg.yolo_classes:
            lookup = {str(v).lower(): int(k) for k, v in self.names.items()}
            bad = [c for c in cfg.yolo_classes if c.lower() not in lookup]
            if bad:
                raise ValueError(f"模型里没有这些类别：{bad}\n可用类别：{', '.join(map(str, self.names.values()))}")
            self.classes = [lookup[c.lower()] for c in cfg.yolo_classes]

    def detect(self, frame: np.ndarray) -> List[Detection]:
        r = self.model.predict(frame, conf=self.cfg.yolo_conf, classes=self.classes,
                               imgsz=self.cfg.yolo_imgsz, verbose=False)[0]
        if r.boxes is None or len(r.boxes) == 0:
            return []
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        return [Detection(b.astype(float), str(self.names.get(int(c), c)), float(p))
                for b, c, p in zip(xyxy, cls, conf)]


# ============================================================================
# 卡尔曼滤波 + 多目标追踪（SORT 思路：预测 → 匈牙利匹配 → 更新）
# ============================================================================
class KalmanBox:
    """恒速模型，状态 [cx, cy, w, h, vx, vy, vw, vh]，单位：参考坐标像素 / 处理帧。"""

    F = np.eye(8)
    for _i in range(4):
        F[_i, _i + 4] = 1.0
    H = np.eye(4, 8)

    def __init__(self, cx, cy, w, h, sp, sv, sm, v0, sm_size=None):
        self.sp, self.sv, self.sm = sp, sv, sm
        self.sm_size = sm if sm_size is None else sm_size   # 尺寸测量噪声更大 → 框大小更稳，不被碎片带着跳
        self.x = np.array([cx, cy, w, h, 0, 0, 0, 0], float)
        std = np.array([2 * sp * w, 2 * sp * h, 2 * sp * w, 2 * sp * h, v0, v0, 10 * sv * w, 10 * sv * h])
        self.P = np.diag(np.maximum(std, 1e-3) ** 2)

    def predict(self):
        w, h = max(self.x[2], 1.0), max(self.x[3], 1.0)
        q = np.array([self.sp * w, self.sp * h, self.sp * w, self.sp * h,
                      self.sv * w, self.sv * h, self.sv * w, self.sv * h]) ** 2
        self.x[6:8] *= 0.6        # 尺寸变化速度衰减：框忽大忽小时不要外推到"缩没了"
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + np.diag(q)
        self.x[2] = float(np.clip(self.x[2], max(2.0, 0.7 * w), 1.4 * w))
        self.x[3] = float(np.clip(self.x[3], max(2.0, 0.7 * h), 1.4 * h))

    def update(self, z):
        z = np.asarray(z, float)
        w, h = max(self.x[2], 1.0), max(self.x[3], 1.0)
        r = np.array([self.sm * w, self.sm * h, self.sm_size * w, self.sm_size * h]) ** 2
        R = np.diag(np.maximum(r, 1e-3))
        s = self.H @ self.P @ self.H.T + R
        y = z - self.H @ self.x
        nis = float(y @ np.linalg.solve(s, y))
        fast = math.hypot(self.x[4], self.x[5]) > 0.25 * max(w, h)   # 每帧移动超过自身 1/4（球之类）
        if fast and nis > 13.3:   # 快速物体观测和预测差太多 = 突然转向/反弹 → 放大不确定度，快速重新学速度
            self.P *= min(nis / 13.3, 25.0)
            s = self.H @ self.P @ self.H.T + R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.P = (np.eye(8) - k @ self.H) @ self.P

    def pos_std(self) -> float:
        return math.sqrt(max(0.5 * (self.P[0, 0] + self.P[1, 1]), 0.0))


class Track:
    def __init__(self, z, label, conf, kfp, feat=None):
        kfp = dict(kfp)
        # 初始速度不确定度按物体自身大小定（小物体不会一下子"跳"很远），上限是画面的 1/30
        kfp["v0"] = float(np.clip(1.5 * math.hypot(z[2], z[3]), kfp["v0"] / 4, kfp["v0"]))
        self.kf = KalmanBox(*z, **kfp)
        self.feat = feat                             # 颜色直方图（外观特征）
        self.label, self.conf = label, conf
        self.hits, self.tsu, self.age = 1, 0, 1      # tsu = 距上次被检测到的帧数
        self.confirmed = False
        self.id: Optional[int] = None                # 计数编号（确认是"会动的物体"后才分配）
        self.start = (float(z[0]), float(z[1]))
        self.last_z = tuple(float(v) for v in z)     # 最近一次实际检测到的框（场景坐标）
        self.size_ema = (float(z[2]), float(z[3]))   # 物体的"典型尺寸"（平滑后，不被碎片/粘连带偏）
        self.max_disp = 0.0
        self.hist: List[Tuple] = []                  # (frame_no, t, cx, cy, w, h) 参考坐标
        self.times: List[float] = []
        self.rec: List[Tuple] = []                   # 导出 CSV 用
        self.speed: Optional[float] = None           # 原视频像素/秒（平滑后）
        self.angle = 0.0
        self.crossed: set = set()
        self.group = False                           # 几个物体粘成的一团（暂不计数，等它分开）
        self.held = 0                                # 当前连续被粘连团"托管"的帧数（期间跟着团走，不删除）
        self.held_total = 0                          # 自上次被检测到以来，被托管的总帧数

    @property
    def diag_ema(self) -> float:
        return math.hypot(*self.size_ema)


class MultiObjectTracker:
    def __init__(self, cfg: TrackerConfig, fps_eff: float, long_side: int):
        self.cfg = cfg
        self.tracks: List[Track] = []
        self.max_age = max(2, int(round(cfg.max_lost_s * fps_eff)))
        self.L = long_side
        # motion 模式的框来自运动块，比 YOLO 的框更"抖"，测量噪声给大一些
        sm, sm_size = (1 / 8, 1 / 3) if cfg.detector == "motion" else (1 / 20, 1 / 10)
        self.kfp = dict(sp=1 / 20, sv=(1 / 100) * max(1.0, 30.0 / fps_eff), sm=sm, sm_size=sm_size,
                        v0=long_side / 30)
        self.class_aware = cfg.detector != "motion"     # yolo/face：按类别匹配，不用"粘连团"逻辑
        self.min_hits = cfg.min_hits + (2 if cfg.detector == "face" else 0)   # 人脸检测偶尔误报，多确认两次
        self.covered_thr = 0.2 if cfg.detector == "face" else 0.5

    def step(self, dets: List[Tuple[float, float, float, float]], labels: List[str], confs: List[float],
             feats: Optional[List[np.ndarray]] = None):
        if feats is None:
            feats = [None] * len(dets)
        self._feats = feats
        for t in self.tracks:
            t.kf.predict()
            t.age += 1
            t.tsu += 1
        self._merged = self._merged_flags(dets)
        matches, um_dets = self._associate(dets, labels)
        matches += self._associate_relaxed(dets, labels, matches, um_dets)
        used = {d for _, d in matches}
        um_dets = [d for d in um_dets if d not in used]
        for ti, di in matches:
            tr = self.tracks[ti]
            tr.kf.update(dets[di])
            tr.last_z = tuple(float(v) for v in dets[di])
            tr.size_ema = (0.7 * tr.size_ema[0] + 0.3 * dets[di][2], 0.7 * tr.size_ema[1] + 0.3 * dets[di][3])
            if feats[di] is not None:
                tr.feat = feats[di] if tr.feat is None else 0.85 * tr.feat + 0.15 * feats[di]
            tr.hits += 1
            tr.tsu = 0
            tr.conf = confs[di]
            if not tr.confirmed and tr.hits >= self.min_hits:
                tr.confirmed = True
        for di in um_dets:
            if not self._covered(dets[di]):
                nt = Track(dets[di], labels[di], confs[di], self.kfp, feats[di])
                nt.group = bool(self._merged[di]) or self._is_group(dets[di])
                self.tracks.append(nt)
        self._hold_in_groups()
        self.tracks = [t for t in self.tracks
                       if (t.group and t.tsu <= 1)
                       or (not t.group and t.confirmed and (t.tsu - t.held_total <= self.max_age or t.held))
                       or (not t.group and not t.confirmed and t.tsu <= 1)]
        # 还没确认的目标如果大部分落在一个已确认目标里（同一个物体的碎片），直接丢掉
        self.tracks = [t for t in self.tracks if t.confirmed or not self._covered(t.kf.x[:4])]

    def _appearance(self, track_idx, det_idx) -> np.ndarray:
        """外观距离矩阵（没有特征时为 0，不影响匹配）。"""
        out = np.zeros((len(track_idx), len(det_idx)))
        ti = [k for k, i in enumerate(track_idx) if self.tracks[i].feat is not None]
        di = [k for k, j in enumerate(det_idx) if self._feats[j] is not None]
        if ti and di:
            a = np.stack([self.tracks[track_idx[k]].feat for k in ti])
            b = np.stack([self._feats[det_idx[k]] for k in di])
            out[np.ix_(ti, di)] = _bhattacharyya(a, b)
        return out

    def _associate(self, dets, labels):
        T = self.tracks
        if not T or not dets:
            return [], list(range(len(dets)))
        tb = np.array([t.kf.x[:4] for t in T])
        db = np.array(dets, float)
        iou = _iou_matrix(tb, db)
        dist = np.linalg.norm(tb[:, None, :2] - db[None, :, :2], axis=2)
        diag_d = np.hypot(db[:, 2], db[:, 3])
        typical = np.array([t.diag_ema for t in T])[:, None]      # 物体自己的典型尺寸（不受粘连大框影响）
        pos_std = np.array([t.kf.pos_std() for t in T])[:, None]
        young = np.array([t.hits < 2 for t in T])[:, None]       # 还没有速度估计（快速物体靠不确定度放宽）
        # 在粘连团里"被托管"的帧不算真正丢失（位置是知道的），匹配范围不因此放大
        tsu = np.array([max(1, t.tsu - t.held_total) for t in T], float)[:, None]
        # 匹配范围：
        #  已有速度的目标 = 0.6 倍自身尺寸，消失后每帧 +0.08 倍，最多 1.2 倍（防止跳到别人/远处噪点上）
        #  刚出现的目标 = 按不确定度放宽（追得上快速物体），最多 0.15 倍画面
        young_cap = np.minimum(np.maximum(4.0 * typical, 0.03 * self.L), 0.15 * self.L)
        young_gate = np.maximum(0.6 * (typical + diag_d[None, :]) / 2, np.minimum(3.0 * pos_std, young_cap))
        old_gate = typical * np.minimum(0.6 + 0.08 * (tsu - 1), 1.2)
        # 快速物体（球）：突然变向/反弹时预测会偏，偏差和速度成正比 → 匹配范围也按速度放宽
        spd = np.array([math.hypot(t.kf.x[4], t.kf.x[5]) for t in T])[:, None]
        old_gate = np.maximum(old_gate, np.minimum(3.0 * spd * np.sqrt(tsu), 0.15 * self.L))
        gate = np.maximum(np.where(young, young_gate, old_gate), 0.01 * self.L)
        ratio = (db[:, 2] * db[:, 3])[None, :] / np.maximum((tb[:, 2] * tb[:, 3])[:, None], 1.0)
        # 面积一下子变 3 倍以上 = 多半是和别人粘成一团了，不认
        ok = ((iou > 0.3) | (dist < gate)) & (ratio > 0.25) & (ratio < 3.0)
        if self.class_aware:
            ok &= np.array([[t.label == l for l in labels] for t in T])
        # 粘连团只能给"团"，不能被其中某一个人单独认领；
        # "团"也只认差不多大的框——分开后的小块要还给原来的人
        is_group = np.array([t.group for t in T])
        ok &= ~(~is_group[:, None] & self._merged[None, :])
        g_area = np.array([t.size_ema[0] * t.size_ema[1] for t in T])
        ok &= ~(is_group[:, None] & ((db[:, 2] * db[:, 3])[None, :] < 0.5 * g_area[:, None]))
        app = self._appearance(list(range(len(T))), list(range(len(dets))))
        ok &= app < 0.75
        cost = (1.0 - iou) + dist / gate + 0.6 * app
        cost -= 0.2 * np.array([t.confirmed and not t.group for t in T], float)[:, None]
        cost += 0.3 * np.array([t.group for t in T], float)[:, None]      # 分开后优先还给原来的人
        cost[~ok] = 1e6
        rows, cols = linear_sum_assignment(cost)
        matches = [(r, c) for r, c in zip(rows, cols) if cost[r, c] < 1e5]
        used = {c for _, c in matches}
        return matches, [i for i in range(len(dets)) if i not in used]

    def _associate_relaxed(self, dets, labels, matches, um_dets):
        """第二轮：没配上的"已确认目标"和剩下的检测框，按"最后一次出现的位置"再配一次，
        不管框的大小变化（遮挡一半、和别人短暂粘连时框会突然变大变小）。"""
        mt = {t for t, _ in matches}
        cand = [i for i, t in enumerate(self.tracks) if t.confirmed and not t.group and i not in mt]
        if not cand or not um_dets:
            return []
        lz = np.array([self.tracks[i].last_z for i in cand])
        pz = np.array([self.tracks[i].kf.x[:4] for i in cand])
        db = np.array([dets[j] for j in um_dets], float)
        d_last = np.linalg.norm(lz[:, None, :2] - db[None, :, :2], axis=2)
        d_pred = np.linalg.norm(pz[:, None, :2] - db[None, :, :2], axis=2)
        dist = np.minimum(d_last, d_pred)
        typical = np.array([self.tracks[i].diag_ema for i in cand])[:, None]
        tsu = np.array([max(1, self.tracks[i].tsu - self.tracks[i].held_total) for i in cand], float)[:, None]
        # 范围只按物体自身的典型尺寸算，最多 0.8 倍，防止"抢"走旁边新出现的人
        gate = np.maximum(np.minimum(0.5 * typical * (1.0 + 0.15 * tsu), 0.8 * typical), 0.01 * self.L)
        typ_area = np.array([self.tracks[i].size_ema[0] * self.tracks[i].size_ema[1] for i in cand])[:, None]
        ratio = (db[:, 2] * db[:, 3])[None, :] / np.maximum(typ_area, 1.0)
        app = self._appearance(cand, um_dets)
        ok = (dist < gate) & (ratio > 0.08) & (ratio < 2.5) & (app < 0.5)
        ok &= ~self._merged[um_dets][None, :]
        if self.class_aware:
            ok &= np.array([[self.tracks[i].label == labels[j] for j in um_dets] for i in cand])
        cost = np.where(ok, dist / gate + app, 1e6)
        rows, cols = linear_sum_assignment(cost)
        return [(cand[r], um_dets[c]) for r, c in zip(rows, cols) if cost[r, c] < 1e5]

    def _merged_flags(self, dets) -> np.ndarray:
        """一个检测框里同时包含 ≥2 个已有目标的中心 → 是几个物体粘成的一团。"""
        flags = np.zeros(len(dets), bool)
        if self.class_aware or not dets:
            return flags
        centers = np.array([t.kf.x[:2] for t in self.tracks
                            if t.confirmed and not t.group and t.tsu - t.held_total <= 2]).reshape(-1, 2)
        if len(centers) < 2:
            return flags
        bx = _xywh_to_xyxy(np.array(dets, float))
        inside = ((centers[None, :, 0] >= bx[:, None, 0]) & (centers[None, :, 0] <= bx[:, None, 2]) &
                  (centers[None, :, 1] >= bx[:, None, 1]) & (centers[None, :, 1] <= bx[:, None, 3]))
        return inside.sum(axis=1) >= 2

    def _hold_in_groups(self):
        """没检测到、但位置在某个粘连团里的已确认目标：跟着团一起移动，先不删（最多 3 倍 max_lost）。"""
        groups = [g for g in self.tracks if g.group and g.tsu == 0]
        limit = 3 * self.max_age
        for t in self.tracks:
            t.in_group = None
            if not t.confirmed or t.group or t.tsu == 0:
                t.held = t.held_total = 0
                continue
            cx, cy = t.kf.x[:2]
            for g in groups:
                gx = _xywh_to_xyxy(g.kf.x[None, :4])[0]
                if gx[0] <= cx <= gx[2] and gx[1] <= cy <= gx[3] and t.held < limit:
                    if t.held == 0 or getattr(t, "_held_by", None) is not g:
                        t._held_by, t._offset = g, (cx - g.kf.x[0], cy - g.kf.x[1])
                    t.held += 1
                    t.held_total += 1
                    t.in_group = g
                    # 保持进团时在团里的相对位置，跟着团一起走
                    t.kf.x[0] = float(np.clip(g.kf.x[0] + t._offset[0], gx[0], gx[2]))
                    t.kf.x[1] = float(np.clip(g.kf.x[1] + t._offset[1], gx[1], gx[3]))
                    t.kf.x[4:6] = g.kf.x[4:6]
                    break
            else:
                t.held = 0
        for g in groups:                             # 团里还有人 → 继续当"团"，不计数
            g.has_members = any(getattr(t, "in_group", None) is g for t in self.tracks)

    def _is_group(self, z) -> bool:
        """新框把一个已有目标整个包进去、而且大很多 → 多半是几个物体粘在一起了。"""
        if self.class_aware:
            return False
        zx = _xywh_to_xyxy(np.array([z], float))[0]
        area = z[2] * z[3]
        for t in self.tracks:
            if not t.confirmed or t.group or t.tsu > 2:
                continue
            cx, cy = t.kf.x[:2]
            if zx[0] <= cx <= zx[2] and zx[1] <= cy <= zx[3] and area >= 1.8 * t.size_ema[0] * t.size_ema[1]:
                return True
        return False

    def _covered(self, z) -> bool:
        """新检测框大部分落在已有目标里（同一物体被拆成两块）→ 不新建目标。"""
        zx = _xywh_to_xyxy(np.array([z], float))[0]
        za = max((zx[2] - zx[0]) * (zx[3] - zx[1]), 1e-6)
        for t in self.tracks:
            if not t.confirmed or t.tsu > 1:
                continue
            tx = _xywh_to_xyxy(t.kf.x[None, :4])[0]
            iw = min(zx[2], tx[2]) - max(zx[0], tx[0])
            ih = min(zx[3], tx[3]) - max(zx[1], tx[1])
            if iw > 0 and ih > 0 and iw * ih / za > self.covered_thr:
                return True
        return False


# ============================================================================
# 主流程
# ============================================================================
class MotionTrackingPipeline:
    """逐帧：镜头运动估计 → 检测 → 换到"场景坐标" → 追踪 → 计数/速度/方向/越线。

    坐标说明：内部追踪在"场景坐标"里进行（= 第一帧画面坐标；手持拍摄时已抵消镜头运动），
    对外输出的框/中心点是"当前画面坐标"，单位都是原视频像素。
    """

    def __init__(self, config: Optional[TrackerConfig] = None, fps: float = 30.0, **overrides):
        cfg = config or TrackerConfig()
        if overrides:
            cfg = replace(cfg, **overrides)
        self.cfg = cfg.validate()
        self.fps = float(fps)
        self.fps_eff = self.fps / cfg.stride
        self.yolo = YoloDetector(cfg) if cfg.detector == "yolo" else (
            YoloxDetector(cfg) if cfg.detector == "person" else None)
        self.face = FaceDetector(cfg) if cfg.detector == "face" else None
        self.count_static = cfg.count_static or cfg.detector in ("face", "person")   # 人脸/人：不动也显示/计数
        self.live_fps: Optional[float] = None
        self._ready = False
        self.n = 0
        self.t = 0.0
        self.frame_no = 0

    # ------------------------------------------------------------------ setup
    def _setup(self, frame: np.ndarray):
        cfg = self.cfg
        H, W = frame.shape[:2]
        self.orig_size = (W, H)
        side = max(cfg.process_max_side, 1600) if cfg.small_objects else cfg.process_max_side
        s = min(1.0, side / max(W, H))
        self.pw, self.ph = _even(W * s), _even(H * s)
        self.to_orig = W / self.pw
        so = min(1.0, cfg.output_max_side / max(W, H))
        self.ow, self.oh = _even(W * so), _even(H * so)
        self.L = max(self.pw, self.ph)
        self.cam = CameraMotionEstimator() if cfg.camera != "fixed" else None
        self.motion = MotionDetector(cfg, (self.ph, self.pw), self.fps_eff) if cfg.detector == "motion" else None
        self.mot = MultiObjectTracker(cfg, self.fps_eff, self.L)
        self.C = np.eye(3)                    # 场景坐标 → 当前画面坐标
        self.cam_ema = 0.0
        self.cam_moving = cfg.camera == "moving"
        self.max_cam_dev = 0.0
        self.next_id = 1
        self.counted: List[Track] = []
        self.max_on_screen = 0
        self._prev_boxes: List = []
        self._frame_objs: List[Tuple[Track, Tuple[float, float, float, float]]] = []
        self._last_proc = None
        self.line_ref = None
        self.cross = {1: 0, -1: 0}
        if cfg.line:
            self.line_ref = np.array(cfg.line, float).reshape(2, 2) / self.to_orig
            d = self.line_ref[1] - self.line_ref[0]
            nrm = np.array([-d[1], d[0]])     # 穿越 +1 = 沿这个法向移动
            if abs(nrm[1]) >= abs(nrm[0]):
                pos = ("down", "向下") if nrm[1] > 0 else ("up", "向上")
            else:
                pos = ("right", "向右") if nrm[0] > 0 else ("left", "向左")
            opp = {"down": ("up", "向上"), "up": ("down", "向下"), "right": ("left", "向左"), "left": ("right", "向右")}
            self.line_names = {1: pos, -1: opp[pos[0]]}
            self.line_normal = nrm / (np.linalg.norm(nrm) + 1e-9)
        self._ready = True

    # ----------------------------------------------------------------- update
    def update(self, frame: np.ndarray, t: Optional[float] = None, frame_no: Optional[int] = None) -> List[Dict]:
        """处理一帧，返回当前画面里的物体列表（dict，可直接 json.dumps）。"""
        if not self._ready:
            self._setup(frame)
        cfg = self.cfg
        self.frame_no = self.n * cfg.stride if frame_no is None else frame_no
        self.t = self.frame_no / self.fps if t is None else t
        self.n += 1

        proc = frame
        if (frame.shape[1], frame.shape[0]) != (self.pw, self.ph):
            proc = cv2.resize(frame, (self.pw, self.ph), interpolation=cv2.INTER_AREA)
        self._last_proc = proc
        blur = cv2.GaussianBlur(proc, (5, 5), 0)
        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)

        # 1) 镜头运动
        if self.cam is not None:
            m, mag = self.cam.estimate(gray, self._prev_boxes)
            self.C = m @ self.C
            self.cam_ema = 0.7 * self.cam_ema + 0.3 * mag
            if cfg.camera == "auto":
                if not self.cam_moving and self.cam_ema > 1.0:
                    self.cam_moving = True
                elif self.cam_moving and self.cam_ema < 0.3:
                    self.cam_moving = False
            corners = np.array([[0, 0], [self.pw, 0], [0, self.ph], [self.pw, self.ph]], float)
            dev = float(np.linalg.norm(_apply(self.C, corners) - corners, axis=1).mean())
            self.max_cam_dev = max(self.max_cam_dev, dev)

        # 2) 检测
        if self.motion:
            dets = self.motion.detect(blur, gray, self.C, self.cam_moving)
        elif self.face:
            dets = self.face.detect(proc)
        else:
            dets = self.yolo.detect(proc)

        # 3) 画面坐标 → 场景坐标
        ci, s = np.linalg.inv(self.C), _scale(self.C)
        zs, labels, confs, feats = [], [], [], []
        for d in dets:
            # 太小的框颜色统计不可靠，不用外观特征
            area = (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])
            feats.append(_color_hist(proc, d.box) if area >= 600 else None)
            x1, y1, x2, y2 = d.box
            c = _apply(ci, [((x1 + x2) / 2, (y1 + y2) / 2)])[0]
            zs.append((c[0], c[1], max(x2 - x1, 1.0) / s, max(y2 - y1, 1.0) / s))
            labels.append(d.label)
            confs.append(d.conf)

        # 4) 追踪 + 每个目标的统计
        self.mot.step(zs, labels, confs, feats)
        for tr in self.mot.tracks:
            if tr.tsu == 0:
                self._observe(tr)
        return self._collect()

    def _observe(self, tr: Track):
        cfg, t = self.cfg, self.t
        cx, cy, w, h = (float(v) for v in tr.kf.x[:4])
        tr.hist.append((self.frame_no, t, cx, cy, w, h))
        tr.times.append(t)
        tr.max_disp = max(tr.max_disp, math.hypot(cx - tr.start[0], cy - tr.start[1]))

        # 速度：最近 speed_window_s 秒的位移 / 时间（场景坐标，已抵消镜头运动）
        j = min(bisect.bisect_left(tr.times, t - cfg.speed_window_s), len(tr.hist) - 1)
        dt = t - tr.hist[j][1]
        if dt > 0 and dt >= min(cfg.speed_window_s * 0.5, 2.5 / self.fps_eff):
            vx, vy = (cx - tr.hist[j][2]) / dt, (cy - tr.hist[j][3]) / dt
        else:
            vx, vy = tr.kf.x[4] * self.fps_eff, tr.kf.x[5] * self.fps_eff
        sp = math.hypot(vx, vy) * self.to_orig
        tr.speed = sp if tr.speed is None else 0.6 * tr.speed + 0.4 * sp
        if sp > 1e-6:
            tr.angle = math.degrees(math.atan2(-vy, vx)) % 360   # 0°=向右，90°=向上

        # 越线
        if self.line_ref is not None and len(tr.hist) >= 2:
            side = _cross_side(tr.hist[-2][2:4], (cx, cy), self.line_ref[0], self.line_ref[1])
            if side and side not in tr.crossed:
                tr.crossed.add(side)
                if tr.id is not None:
                    self.cross[side] += 1

        # 粘连团里已经没有被"吞掉"的目标了（都分开或都放弃了）→ 当成一个普通目标
        if tr.group and not getattr(tr, "has_members", False) and t - tr.hist[0][1] > cfg.max_lost_s:
            tr.group = False
        # 计数：确认 + 真的移动过
        if tr.id is None and tr.confirmed and not tr.group and t - tr.hist[0][1] >= cfg.min_track_s - 1e-6:
            size = math.sqrt(max(w * h, 1.0))
            moving = tr.max_disp >= cfg.min_move * size and tr.max_disp >= 0.01 * self.L
            if moving or self.count_static:
                tr.id = self.next_id
                self.next_id += 1
                self.counted.append(tr)
                for sd in tr.crossed:
                    self.cross[sd] += 1

        # 导出记录（画面坐标，原视频像素）
        s = _scale(self.C)
        fc = _apply(self.C, [(cx, cy)])[0]
        fw, fh = w * s, h * s
        k = self.to_orig
        tr.rec.append((self.frame_no, t,
                       (fc[0] - fw / 2) * k, (fc[1] - fh / 2) * k, (fc[0] + fw / 2) * k, (fc[1] + fh / 2) * k,
                       fc[0] * k, fc[1] * k, cx * k, cy * k, tr.speed, tr.angle))

    def _collect(self) -> List[Dict]:
        cfg = self.cfg
        vis_age = max(1, int(round(0.3 * self.fps_eff)))
        s = _scale(self.C)
        k = self.to_orig
        mpp = cfg.meters_per_pixel
        self._frame_objs, out, prev_boxes = [], [], []
        groups = [_xywh_to_xyxy(g.kf.x[None, :4])[0] for g in self.mot.tracks if g.group and g.tsu == 0]
        for tr in self.mot.tracks:
            if tr.tsu > vis_age:
                # 被粘连团"吞掉"的目标：还在团里就继续显示（位置是预测的）
                cx, cy = tr.kf.x[:2]
                if tr.id is None or not any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in groups):
                    continue
            cx, cy, w, h = tr.kf.x[:4]
            c = _apply(self.C, [(cx, cy)])[0]
            box = (c[0] - w * s / 2, c[1] - h * s / 2, c[0] + w * s / 2, c[1] + h * s / 2)
            prev_boxes.append(box)
            if tr.id is None and not (cfg.show_static and tr.confirmed):
                continue
            self._frame_objs.append((tr, box))
            sp = tr.speed or 0.0
            out.append({
                "id": tr.id,
                "label": tr.label,
                "moving": tr.id is not None and tr.max_disp >= cfg.min_move * math.sqrt(max(w * h, 1.0)),
                "box": [round(v * k, 1) for v in box],
                "center": [round(c[0] * k, 1), round(c[1] * k, 1)],
                "speed_px_s": round(sp, 1),
                "speed_m_s": round(sp * mpp, 2) if mpp else None,
                "speed_km_h": round(sp * mpp * 3.6, 1) if mpp else None,
                "direction_deg": _deg(tr.angle),
                "direction": _dir_zh(tr.angle),
                "occluded": tr.tsu > 0,
            })
        self._prev_boxes = prev_boxes
        self.max_on_screen = max(self.max_on_screen, sum(1 for o in out if o["id"] is not None))
        return out

    @property
    def total_count(self) -> int:
        return self.next_id - 1 if self._ready else 0

    # ------------------------------------------------------------------- draw
    def _speed_text(self, sp: float) -> str:
        if self.cfg.meters_per_pixel:
            return f"{sp * self.cfg.meters_per_pixel * 3.6:.1f} km/h"
        return f"{sp:.0f} px/s"

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """在帧上画：框 + 编号 + 速度 + 方向箭头 + 轨迹尾巴 + 计数面板。"""
        out = frame.copy() if (frame.shape[1], frame.shape[0]) == (self.ow, self.oh) else \
            cv2.resize(frame, (self.ow, self.oh), interpolation=cv2.INTER_AREA)
        f = self.ow / self.pw
        lo = max(self.ow, self.oh)
        th = max(1, int(round(lo / 640)))
        fs = max(0.4, lo / 1500)
        C = self.C
        aa = cv2.LINE_AA

        if self.line_ref is not None:
            a, b = (_apply(C, self.line_ref) * f).astype(int)
            cv2.line(out, tuple(a), tuple(b), (0, 255, 255), th + 1, aa)
            mid = (a + b) / 2
            arrow = lo * 0.035
            for sd in (1, -1):
                n = self.line_normal * sd * (_scale(C))
                tip = mid + n * arrow
                cv2.arrowedLine(out, tuple(mid.astype(int)), tuple(tip.astype(int)), (0, 255, 255), th + 1, aa, tipLength=0.35)
                txt = f"{self.line_names[sd][0]} {self.cross[sd]}"
                pos = (mid + n * arrow * 1.6).astype(int)
                _put_label(out, txt, (int(pos[0]) + 4, int(pos[1]) + 4), (0, 255, 255), fs * 0.9, th)

        # 物体很多/很小时用精简样式：细框 + 只标编号 + 短尾巴，不然标签会糊成一片
        vis = [(tr, b) for tr, b in self._frame_objs if tr.id is not None]
        heights = sorted((b[3] - b[1]) * f for _, b in vis)
        text_h = cv2.getTextSize("8", cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][1]
        compact = len(vis) > 15 or (heights and heights[len(heights) // 2] < 4 * text_h)
        trail_s = min(self.cfg.trail_s, 0.8) if compact else self.cfg.trail_s

        for tr, _ in self._frame_objs:            # 轨迹尾巴
            if tr.id is None:
                continue
            pts = [(hh[2], hh[3]) for hh in tr.hist if hh[1] >= self.t - trail_s]
            if len(pts) < 2:
                continue
            p = (_apply(C, pts) * f).astype(int)
            col = _color(tr.id)
            n = len(p)
            jump = (1.2 if compact else 2.5) * tr.diag_ema * _scale(C) * f   # 一帧跳太远的段不画（多半是匹配错了）
            for i in range(1, n):
                if np.hypot(*(p[i] - p[i - 1])) > jump:
                    continue
                w_line = th if compact else max(1, int(round(th * (0.4 + 1.8 * i / n))))
                cv2.line(out, tuple(p[i - 1]), tuple(p[i]), col, w_line, aa)

        for tr, box in self._frame_objs:          # 框 + 标签 + 方向箭头
            x1, y1, x2, y2 = (int(round(v * f)) for v in box)
            if tr.id is None:
                cv2.rectangle(out, (x1, y1), (x2, y2), (150, 150, 150), th, aa)
                continue
            col = _color(tr.id)
            if compact:
                cv2.rectangle(out, (x1, y1), (x2, y2), col, th, aa)
                _put_label(out, str(tr.id), (x1, y1), col, fs * 0.55, max(1, th - 1), above=True)
                continue
            cv2.rectangle(out, (x1, y1), (x2, y2), col, th + 1, aa)
            name = f"#{tr.id}" + (f" {tr.label}" if tr.label != "object" else "")
            _put_label(out, f"{name}  {self._speed_text(tr.speed or 0)}", (x1, y1), col, fs, th, above=True)
            sp_out = (tr.speed or 0) * self.ow / self.orig_size[0]
            length = min(sp_out * 0.5, lo * 0.15)
            if length > 6 * th:
                c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
                rad = math.radians(tr.angle)
                tip = c + length * np.array([math.cos(rad), -math.sin(rad)])
                cv2.arrowedLine(out, tuple(c.astype(int)), tuple(tip.astype(int)), col, th + 1, aa, tipLength=0.3)

        title = {"face": "FACES", "person": "PEOPLE"}.get(self.cfg.detector,
                                                          "OBJECTS" if self.count_static else "MOVING OBJECTS")
        lines = [f"{title}: {self.total_count}",
                 f"ON SCREEN: {sum(1 for tr, _ in self._frame_objs if tr.id is not None)}"]
        if self.line_ref is not None:
            lines.append(f"LINE  {self.line_names[1][0]}: {self.cross[1]}   {self.line_names[-1][0]}: {self.cross[-1]}")
        if self.cam_moving:
            lines.append("CAMERA MOVING (compensated)")
        lines.append(f"t = {self.t:.1f}s" + (f"   {self.live_fps:.0f} FPS" if self.live_fps else ""))
        _hud(out, lines, fs, th)
        return out

    # ---------------------------------------------------------------- results
    def summary(self) -> Dict:
        cfg = self.cfg
        mpp = cfg.meters_per_pixel
        k = self.to_orig if self._ready else 1.0
        objects = []
        for tr in self.counted:
            h = tr.hist
            t0, t1 = h[0][1], h[-1][1]
            # 路程：约 0.2 秒取一个点再累加，减少抖动带来的虚增
            step_t, pts, last_t = 0.2, [h[0]], h[0][1]
            for row in h[1:]:
                if row[1] - last_t >= step_t:
                    pts.append(row)
                    last_t = row[1]
            if pts[-1] is not h[-1]:
                pts.append(h[-1])
            path = sum(math.hypot(b[2] - a[2], b[3] - a[3]) for a, b in zip(pts, pts[1:])) * k
            dx, dy = (h[-1][2] - h[0][2]) * k, (h[-1][3] - h[0][3]) * k
            ang = math.degrees(math.atan2(-dy, dx)) % 360
            speeds = [r[10] for r in tr.rec if r[10] is not None]
            dur = t1 - t0
            avg = path / dur if dur > 0 else 0.0
            peak = float(np.percentile(speeds, 95)) if speeds else 0.0
            every = max(1, len(h) // 200)
            traj = [[round(r[1], 3), round(r[2] * k, 1), round(r[3] * k, 1)] for r in h[::every]]
            if traj[-1][0] != round(h[-1][1], 3):
                traj.append([round(h[-1][1], 3), round(h[-1][2] * k, 1), round(h[-1][3] * k, 1)])
            o = {
                "id": tr.id, "label": tr.label,
                "first_seen_s": round(t0, 2), "last_seen_s": round(t1, 2), "duration_s": round(dur, 2),
                "distance_px": round(path, 1), "net_displacement_px": round(math.hypot(dx, dy), 1),
                "avg_speed_px_s": round(avg, 1), "peak_speed_px_s": round(peak, 1),
                "main_direction": _dir_zh(ang), "main_direction_deg": _deg(ang),
                "start_xy": [round(h[0][2] * k, 1), round(h[0][3] * k, 1)],
                "end_xy": [round(h[-1][2] * k, 1), round(h[-1][3] * k, 1)],
            }
            if mpp:
                o.update(distance_m=round(path * mpp, 2), avg_speed_m_s=round(avg * mpp, 2),
                         avg_speed_km_h=round(avg * mpp * 3.6, 1), peak_speed_km_h=round(peak * mpp * 3.6, 1))
            if self.line_ref is not None:
                o["line_crossed"] = [self.line_names[sd][1] for sd in sorted(tr.crossed, reverse=True)]
            o["trajectory"] = traj
            objects.append(o)

        res = {
            "total_moving_objects": len(self.counted),
            "max_on_screen": self.max_on_screen if self._ready else 0,
            "by_label": dict(Counter(o["label"] for o in objects)),
            "camera_moved": bool(self._ready and self.max_cam_dev > 0.01 * self.L),
            "line_crossing": None,
            "units": {
                "position": "原视频像素；trajectory/start_xy/end_xy 为场景坐标（=第一帧画面坐标，手持时已抵消镜头运动）",
                "speed": "px/s（原视频像素/秒）" + ("，另附 m/s、km/h（按标定）" if mpp else ""),
                "direction_deg": "0°=向右，90°=向上，180°=向左，270°=向下",
                "peak_speed": "该物体速度的 95 分位数（去掉偶发跳变）",
            },
            "objects": objects,
        }
        if self._ready and self.line_ref is not None:
            res["line_crossing"] = {
                "line": list(cfg.line),
                self.line_names[1][1]: self.cross[1],
                self.line_names[-1][1]: self.cross[-1],
            }
        return res

    def write_csv(self, path: str):
        mpp = self.cfg.meters_per_pixel
        rows = []
        for tr in self.counted:
            for r in tr.rec:
                rows.append((r[0], tr.id, tr.label, r))
        rows.sort(key=lambda x: (x[0], x[1]))
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["frame", "time_s", "id", "label", "x1", "y1", "x2", "y2", "center_x", "center_y",
                        "scene_x", "scene_y", "speed_px_s", "speed_m_s", "speed_km_h", "direction_deg", "direction"])
            for _, tid, label, r in rows:
                sp = r[10] or 0.0
                w.writerow([r[0], f"{r[1]:.3f}", tid, label] + [f"{v:.1f}" for v in r[2:10]] +
                           [f"{sp:.1f}", f"{sp * mpp:.2f}" if mpp else "", f"{sp * mpp * 3.6:.1f}" if mpp else "",
                            f"{_deg(r[11]):.1f}", _dir_zh(r[11])])

    def draw_overview(self, background: np.ndarray) -> np.ndarray:
        """所有物体完整轨迹的总览图（起点圆圈 → 终点箭头）。"""
        img = cv2.resize(background, (self.ow, self.oh), interpolation=cv2.INTER_AREA)
        img = cv2.addWeighted(img, 0.55, np.zeros_like(img), 0.45, 0)
        f = self.ow / self.pw
        lo = max(self.ow, self.oh)
        th = max(1, int(round(lo / 640)))
        fs = max(0.4, lo / 1500)
        aa = cv2.LINE_AA
        if self.line_ref is not None:
            a, b = (_apply(self.C, self.line_ref) * f).astype(int)
            cv2.line(img, tuple(a), tuple(b), (0, 255, 255), th + 1, aa)
        for tr in self.counted:
            p = (_apply(self.C, [(r[2], r[3]) for r in tr.hist]) * f).astype(int)
            col = _color(tr.id)
            cv2.polylines(img, [p.reshape(-1, 1, 2)], False, col, th + 1, aa)
            cv2.circle(img, tuple(p[0]), th * 4, col, th + 1, aa)
            back = max(0, len(p) - max(2, int(self.fps_eff * 0.3)))
            if np.linalg.norm(p[-1] - p[back]) > 3:
                cv2.arrowedLine(img, tuple(p[back]), tuple(p[-1]), col, th + 2, aa, tipLength=0.5)
            _put_label(img, f"#{tr.id}", (int(p[-1][0]) + 6, int(p[-1][1]) - 6), col, fs * 0.9, th)
        lines = [f"TRAJECTORIES  |  moving objects: {len(self.counted)}"]
        if self.line_ref is not None:
            lines.append(f"LINE  {self.line_names[1][0]}: {self.cross[1]}   {self.line_names[-1][0]}: {self.cross[-1]}")
        _hud(img, lines, fs, th)
        return img

    # ------------------------------------------------------------ whole video
    def process_video(self, source, out_dir: str = "output", save_video: bool = True, show: bool = False,
                      progress: Optional[Callable[[int, int, float], None]] = None,
                      max_seconds: Optional[float] = None, mirror: Optional[bool] = None) -> Dict:
        """处理整段视频（或摄像头），输出到 out_dir：
        annotated.mp4 标注视频 / tracks.csv 逐帧数据 / summary.json 汇总 / trajectories.png 轨迹总览
        摄像头（source = 0、1…）：默认镜像显示（像照镜子），时间按真实时钟算，速度才准。
        """
        if self._ready:
            raise RuntimeError("这个 pipeline 已经处理过画面了，处理新视频请新建一个")
        os.makedirs(out_dir, exist_ok=True)
        is_cam = isinstance(source, int) or (isinstance(source, str) and source.isdigit())
        mirror = is_cam if mirror is None else mirror
        cap = _open_capture(source, is_cam)
        if not cap.isOpened():
            if is_cam:
                raise FileNotFoundError(f"打不开摄像头 {source}：确认摄像头没被微信/腾讯会议/浏览器等程序占用，"
                                        f"或者换个编号试试（比如 1）")
            raise FileNotFoundError(f"打不开视频：{source}")
        if is_cam and self.cfg.camera == "auto":
            self.cfg = replace(self.cfg, camera="fixed")     # 电脑摄像头是固定的，不用估计镜头运动
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or math.isnan(fps) or fps < 1 or fps > 240:
            fps = 30.0
        self.fps, self.fps_eff = float(fps), float(fps) / self.cfg.stride
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if not is_cam else 0
        stride = self.cfg.stride
        sample_every = max(1, (total // stride) // 30) if total > 0 else 15
        video_path = os.path.join(out_dir, "annotated.mp4")
        writer, bg, last = None, [], None
        frame_no, t_start = -1, time.time()
        win = "motion tracker  (q / Esc = quit)"
        cam_buf: List[np.ndarray] = []         # 摄像头：先录 1 秒测出真实帧率，再开始写视频
        live_t0 = prev_now = None
        if show:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)

        def open_writer(rec_fps):
            return VideoOut(video_path, rec_fps, (self.ow, self.oh), audio_src=None if is_cam else source)

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1
                if frame_no % stride:
                    continue
                if mirror:
                    frame = cv2.flip(frame, 1)
                if is_cam:                     # 实时：用真实时间（摄像头实际帧率常常和标称的不一样）
                    now = time.time()
                    live_t0 = now if live_t0 is None else live_t0
                    if prev_now is not None and now > prev_now:
                        inst = 1.0 / (now - prev_now)
                        self.live_fps = inst if self.live_fps is None else 0.9 * self.live_fps + 0.1 * inst
                    prev_now = now
                    t = now - live_t0
                else:
                    t = frame_no / self.fps
                if max_seconds is not None and t > max_seconds:
                    break
                self.update(frame, t=t, frame_no=frame_no)
                vis = self.draw(frame) if (save_video or show) else None
                if save_video:
                    if writer is None and is_cam and t < 1.0:
                        cam_buf.append(vis)
                    else:
                        if writer is None:
                            rec_fps = len(cam_buf) / max(t, 1e-3) if is_cam else self.fps_eff
                            writer = open_writer(max(rec_fps, 1.0))
                            for b in cam_buf:
                                writer.write(b)
                            cam_buf = []
                        writer.write(vis)
                if (self.n - 1) % sample_every == 0 and len(bg) < 40:
                    bg.append(self._last_proc.copy())
                last = frame
                if show:
                    cv2.imshow(win, vis)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), ord("Q"), 27):
                        break
                    try:                       # 点了窗口右上角的 × 也算退出
                        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
                if progress:
                    progress(frame_no + 1, total, time.time() - t_start)
        finally:
            cap.release()
            if writer is None and cam_buf:     # 摄像头开了不到 1 秒就退出
                writer = open_writer(max(len(cam_buf) / max(self.t, 1e-3), 1.0))
                for b in cam_buf:
                    writer.write(b)
            if writer is not None:
                writer.close()
            if show:
                cv2.destroyAllWindows()
        if last is None:
            raise RuntimeError(f"视频里读不到画面：{source}")

        files = {}
        if save_video and writer is not None:
            files["video"] = writer.path
        files["csv"] = os.path.join(out_dir, "tracks.csv")
        self.write_csv(files["csv"])
        if self.max_cam_dev < 0.01 * self.L and len(bg) >= 5:
            background = np.median(np.stack(bg), axis=0).astype(np.uint8)   # 中值 = 干净的背景
        else:
            background = last
        files["trajectories"] = os.path.join(out_dir, "trajectories.png")
        cv2.imwrite(files["trajectories"], self.draw_overview(background))

        res = self.summary()
        res = {
            "video": {"source": str(source), "fps": round(self.fps, 3), "width": self.orig_size[0],
                      "height": self.orig_size[1], "frames_read": frame_no + 1,
                      "duration_s": round((frame_no + 1) / self.fps, 2),
                      "processing_time_s": round(time.time() - t_start, 1)},
            **res,
            "settings": asdict(self.cfg),
        }
        files["summary"] = os.path.join(out_dir, "summary.json")
        res["files"] = {k: os.path.basename(v) for k, v in files.items()}
        with open(files["summary"], "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=2)
        return res


# ============================================================================
# 绘图辅助
# ============================================================================
def _put_label(img, text, org, color, fs, th, above=False):
    font = cv2.FONT_HERSHEY_SIMPLEX
    t = max(1, th)
    (tw, tht), base = cv2.getTextSize(text, font, fs, t)
    x, y = int(org[0]), int(org[1])
    pad = max(2, th * 2)
    if above:
        y0 = y - tht - base - 2 * pad
        if y0 < 0:
            y0 = y
        y1 = y0 + tht + base + 2 * pad
    else:
        y0, y1 = y - tht - pad, y + base + pad
    x = max(0, min(x, img.shape[1] - tw - 2 * pad))
    cv2.rectangle(img, (x, y0), (x + tw + 2 * pad, y1), color, -1)
    dark = (0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]) > 140
    cv2.putText(img, text, (x + pad, y1 - base - pad), font, fs, (0, 0, 0) if dark else (255, 255, 255), t, cv2.LINE_AA)


def _hud(img, lines, fs, th):
    font = cv2.FONT_HERSHEY_SIMPLEX
    t = max(1, th)
    sizes = [cv2.getTextSize(s, font, fs, t)[0] for s in lines]
    lh = int(max(s[1] for s in sizes) * 1.9)
    pad = int(lh * 0.5)
    w = max(s[0] for s in sizes) + 2 * pad
    h = lh * len(lines) + pad
    x0, y0 = pad, pad
    roi = img[y0:y0 + h, x0:x0 + w]
    if roi.size:
        img[y0:y0 + h, x0:x0 + w] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
    for i, s in enumerate(lines):
        col = (80, 255, 120) if i == 0 else (255, 255, 255)
        cv2.putText(img, s, (x0 + pad, y0 + lh * (i + 1)), font, fs, col, t, cv2.LINE_AA)


def _open_capture(source, is_cam: bool):
    if not is_cam:
        return cv2.VideoCapture(source)
    idx = int(source)
    if sys.platform.startswith("win"):        # Windows 上 DirectShow 打开摄像头快很多
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(idx)


class VideoOut:
    """输出标注视频：有 ffmpeg 就直接编码成 H.264（浏览器/手机都能播，并带上原视频的声音），
    没有 ffmpeg 就用 OpenCV 写 mp4v。"""

    _x264: Optional[bool] = None

    def __init__(self, path: str, fps: float, size: Tuple[int, int], audio_src: Optional[str] = None):
        self.path, self.fps, self.size, self.audio_src = path, fps, size, audio_src
        self.proc = self.cv = None
        ff = shutil.which("ffmpeg")
        if ff and self._has_x264(ff):
            self.proc = self._start(ff, with_audio=bool(audio_src))
        if self.proc is None:
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    @classmethod
    def _has_x264(cls, ff: str) -> bool:
        if cls._x264 is None:
            try:
                out = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20)
                cls._x264 = "libx264" in out.stdout
            except Exception:
                cls._x264 = False
        return cls._x264

    def _start(self, ff: str, with_audio: bool):
        w, h = self.size
        cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", f"{self.fps:.6f}", "-i", "-"]
        if with_audio:
            cmd += ["-i", self.audio_src, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "128k", "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", self.path]
        try:
            return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError:
            return None

    def write(self, frame: np.ndarray):
        if self.proc is not None:
            try:
                self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
                return
            except (BrokenPipeError, OSError):          # ffmpeg 中途失败 → 改用 OpenCV 继续写
                self.proc = None
                self.cv = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self.size)
        self.cv.write(frame)

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except OSError:
                pass
            self.proc.wait()
        if self.cv is not None:
            self.cv.release()


# ============================================================================
# 对外的简单接口
# ============================================================================
def track_video(video, out_dir: str = "output", config: Optional[TrackerConfig] = None,
                progress: Optional[Callable[[int, int, float], None]] = None, save_video: bool = True,
                show: bool = False, max_seconds: Optional[float] = None, mirror: Optional[bool] = None,
                **kwargs) -> Dict:
    """一行调用：处理整段视频，返回汇总 dict（同 summary.json）。kwargs 可覆盖 TrackerConfig 的任意字段。"""
    cfg = config or TrackerConfig()
    if kwargs:
        cfg = replace(cfg, **kwargs)
    pipe = MotionTrackingPipeline(cfg)
    return pipe.process_video(video, out_dir=out_dir, save_video=save_video, show=show,
                              progress=progress, max_seconds=max_seconds, mirror=mirror)


def parse_line(s: str) -> Tuple[float, float, float, float]:
    v = [float(x) for x in s.replace(" ", "").split(",")]
    if len(v) != 4:
        raise ValueError("--line 格式：x1,y1,x2,y2")
    return tuple(v)


def parse_calib(s: str) -> float:
    """"x1,y1,x2,y2,米数" → 每像素多少米。"""
    v = [float(x) for x in s.replace(" ", "").split(",")]
    if len(v) != 5 or v[4] <= 0:
        raise ValueError("--calib 格式：x1,y1,x2,y2,实际距离(米)")
    d = math.hypot(v[2] - v[0], v[3] - v[1])
    if d < 1:
        raise ValueError("--calib 两个点不能重合")
    return v[4] / d


def save_grid_frame(source, path: str, at_seconds: float = 0.0) -> str:
    """导出一帧带坐标网格的图，用来读 --line / --calib 需要的像素坐标。"""
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if at_seconds > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, at_seconds * 1000)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise FileNotFoundError(f"读不到画面：{source}")
    h, w = img.shape[:2]
    step = 100 if max(w, h) <= 2000 else 200
    fs = max(0.4, max(w, h) / 2400)
    th = max(1, max(w, h) // 1200)
    for x in range(0, w, step):
        cv2.line(img, (x, 0), (x, h), (0, 255, 255) if x % (step * 5) == 0 else (0, 200, 255), th)
        cv2.putText(img, str(x), (x + 3, int(22 * fs / 0.5)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), th, cv2.LINE_AA)
    for y in range(0, h, step):
        cv2.line(img, (0, y), (w, y), (0, 255, 255) if y % (step * 5) == 0 else (0, 200, 255), th)
        cv2.putText(img, str(y), (3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), th, cv2.LINE_AA)
    cv2.putText(img, f"{w} x {h}", (w - int(260 * fs / 0.5), h - 12), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.2,
                (0, 255, 255), th + 1, cv2.LINE_AA)
    cv2.imwrite(path, img)
    return path


def _cli():
    ap = argparse.ArgumentParser(
        description="视频运动物体：框出 + 计数 + 轨迹 + 速度 + 方向",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n"
               "  python motion_tracker.py video.mp4\n"
               "  python motion_tracker.py video.mp4 --small                 # 俯拍人群 / 很小的物体\n"
               "  python motion_tracker.py 0 --detector face                 # 电脑摄像头 + 人脸\n"
               "  python motion_tracker.py video.mp4 --detector yolo --classes person\n"
               "  python motion_tracker.py video.mp4 --line 0,600,1920,600 --calib 200,900,1700,900,10\n"
               "  python motion_tracker.py video.mp4 --grid")
    ap.add_argument("video", help="视频文件路径，或摄像头编号（0）")
    ap.add_argument("-o", "--out", default=None, help="输出文件夹（默认 output/<视频名>）")
    ap.add_argument("--detector", choices=["motion", "person", "face", "yolo"], default="motion",
                    help="motion=任何会动的东西（默认）；person=人（不动也能识别）；face=人脸；yolo=按类别识别，需 pip install ultralytics")
    ap.add_argument("--camera", choices=["auto", "fixed", "moving"], default="auto",
                    help="镜头：auto 自动判断（默认）/ fixed 三脚架 / moving 手持")
    ap.add_argument("--classes", default=None, help="yolo 只要这些类别，逗号分隔，如 person,car,sports ball")
    ap.add_argument("--model", default="yolov8n.pt", help="yolo 模型（默认 yolov8n.pt，首次自动下载）")
    ap.add_argument("--conf", type=float, default=0.35, help="yolo 置信度阈值")
    ap.add_argument("--line", default=None, help="越线计数的线：x1,y1,x2,y2（原视频像素坐标，用 --grid 量）")
    ap.add_argument("--calib", default=None,
                    help="速度标定：x1,y1,x2,y2,米 —— 画面上两个点之间的真实距离，之后速度输出 km/h")
    ap.add_argument("--mpp", type=float, default=None, help="直接给每像素多少米（和 --calib 二选一）")
    ap.add_argument("--sensitivity", type=float, default=1.0, help="motion 灵敏度，>1 更灵敏，<1 更少误检")
    ap.add_argument("--min-area", type=float, default=0.0004, help="motion 最小物体面积（占画面比例）")
    ap.add_argument("--small", action="store_true", help="物体很小很密（俯拍人群、远处的球）：原分辨率处理、更细切分")
    ap.add_argument("--min-move", type=float, default=0.5, help="移动超过自身尺寸的多少倍才计数")
    ap.add_argument("--min-duration", type=float, default=0.3, help="至少出现多少秒才计数（过滤一闪而过的噪点）")
    ap.add_argument("--count-static", action="store_true", help="不动的物体也计数")
    ap.add_argument("--show-static", action="store_true", help="视频上用灰框画出不动的物体")
    ap.add_argument("--max-lost", type=float, default=1.0, help="消失多少秒内回来算同一个编号")
    ap.add_argument("--trail", type=float, default=3.0, help="轨迹尾巴保留秒数")
    ap.add_argument("--stride", type=int, default=1, help="每隔几帧处理一次（加速）")
    ap.add_argument("--max-seconds", type=float, default=None, help="只处理前 N 秒")
    ap.add_argument("--no-video", action="store_true", help="不输出标注视频（只要数据，更快）")
    ap.add_argument("--show", action="store_true", help="边处理边弹窗显示（按 q 退出）；用摄像头时自动打开")
    ap.add_argument("--record", action="store_true", help="用摄像头时把标注画面录成视频（默认不录）")
    ap.add_argument("--no-mirror", action="store_true", help="摄像头画面不做镜像（默认像照镜子一样左右翻转）")
    ap.add_argument("--grid", action="store_true", help="只导出带坐标网格的首帧，用来量 --line / --calib 坐标")
    a = ap.parse_args()

    name = "camera" if a.video.isdigit() else os.path.splitext(os.path.basename(a.video))[0]
    out_dir = a.out or os.path.join("output", name)
    os.makedirs(out_dir, exist_ok=True)

    if a.grid:
        p = save_grid_frame(a.video, os.path.join(out_dir, "grid_first_frame.png"))
        print(f"已导出带坐标网格的首帧：{p}")
        return

    try:
        mpp = parse_calib(a.calib) if a.calib else a.mpp
        line = parse_line(a.line) if a.line else None
    except ValueError as e:
        ap.error(str(e))
    cfg = TrackerConfig(
        detector=a.detector, camera=a.camera, min_area=a.min_area, sensitivity=a.sensitivity,
        small_objects=a.small,
        yolo_model=a.model, yolo_classes=[c.strip() for c in a.classes.split(",")] if a.classes else None,
        yolo_conf=a.conf, min_move=a.min_move, min_track_s=a.min_duration, count_static=a.count_static, show_static=a.show_static,
        max_lost_s=a.max_lost, trail_s=a.trail, stride=a.stride, meters_per_pixel=mpp,
        line=line)

    last_print = [0.0]

    def prog(done, total, elapsed):
        if time.time() - last_print[0] < 0.5:
            return
        last_print[0] = time.time()
        speed = done / max(elapsed, 1e-6)
        if total:
            sys.stderr.write(f"\r处理中 {done / total * 100:5.1f}%  ({done}/{total} 帧, {speed:.1f} 帧/秒)   ")
        else:
            sys.stderr.write(f"\r已处理 {done} 帧 ({speed:.1f} 帧/秒)   ")
        sys.stderr.flush()

    try:
        is_cam = a.video.isdigit()
        if is_cam:
            print("摄像头已打开，在弹出的窗口里看实时画面；按 q 或 Esc（或点窗口右上角 ×）结束")
        res = track_video(a.video, out_dir=out_dir, config=cfg, progress=None if is_cam else prog,
                          save_video=(a.record if is_cam else not a.no_video), show=a.show or is_cam,
                          max_seconds=a.max_seconds, mirror=False if a.no_mirror else None)
    except (ValueError, RuntimeError, FileNotFoundError) as e:
        sys.stderr.write(f"\n❌ {e}\n")
        sys.exit(1)
    sys.stderr.write("\n")
    what = {"face": "张人脸", "person": "个人"}.get(a.detector, "个物体" if a.count_static else "个运动物体")
    print(f"\n✅ 完成：共检测到 {res['total_moving_objects']} {what}（同一画面最多 {res['max_on_screen']} 个）")
    if res["by_label"] and list(res["by_label"]) != ["object"]:
        print("   按类别：" + "，".join(f"{k} {v}" for k, v in res["by_label"].items()))
    if res["line_crossing"]:
        lc = {k: v for k, v in res["line_crossing"].items() if k != "line"}
        print("   越线：" + "，".join(f"{k} {v} 个" for k, v in lc.items()))
    if res["camera_moved"]:
        print("   检测到镜头在动，已自动抵消镜头运动")
    unit = "km/h" if mpp else "px/s"
    for o in res["objects"][:15]:
        sp = o.get("avg_speed_km_h", o["avg_speed_px_s"])
        print(f"   #{o['id']:<3} {o['label']:<10} {o['first_seen_s']:>6.1f}s → {o['last_seen_s']:>6.1f}s  "
              f"平均 {sp} {unit}  主方向 {o['main_direction']}")
    if len(res["objects"]) > 15:
        print(f"   …… 其余 {len(res['objects']) - 15} 个见 summary.json")
    print(f"\n输出文件夹：{os.path.abspath(out_dir)}")
    for k, v in res["files"].items():
        print(f"   {v}")


if __name__ == "__main__":
    _cli()
