#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
cafe_monitor.py —— 门店运营分析（咖啡店 / 奶茶店 / 餐厅）

摄像头或录像 → 自动识别画面里的人，分成「员工」（蓝框）和「顾客」（绿框）：
  · 员工：在岗（在吧台/柜台工作区）、去桌边服务、在其他区域、长时间未走动 各多久；去桌边服务了几次
  · 顾客：每张桌子现在坐了几人、这一桌坐了多久、一天翻台几次、平均停留多久
  · 吧台没人、店里又有顾客超过 N 秒 → 画面提醒 + 记录
  · 输出：标注视频、report.html（中文日报，老板直接看）、seats.csv / staff.csv / events.csv、summary.json

怎么区分员工和顾客（两种方式同时生效，满足任意一种就算员工）：
  1. 工服颜色：员工穿统一颜色的围裙/上衣（--uniform orange，或在 setup 里点一下员工的衣服取色）
  2. 区域：在「员工专属区」（吧台/柜台后面）待满几秒的人
  不做人脸识别，不知道"是谁"，只知道"是员工还是顾客"。

用法
  1) 先在画面上划区域（只需一次，存成 zones.json）：
       python cafe_monitor.py setup 录像.mp4            （或摄像头：setup 0；网络摄像头：setup "rtsp://..."）
  2) 分析录像 / 实时看摄像头：
       python cafe_monitor.py run 录像.mp4 --zones zones.json
       python cafe_monitor.py run 0 --zones zones.json                （电脑摄像头，实时）
       python cafe_monitor.py run "rtsp://用户名:密码@192.168.1.64:554/stream1" --zones zones.json

注意：员工相关数据是"摄像头看到的客观时长"，不是对员工表现的评价；
在欧盟/西班牙使用要提前告知员工、店内张贴监控提示，详见 README。
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import motion_tracker as mt

__version__ = "1.0.0"

# 颜色（OpenCV 是 BGR）
C_STAFF = (235, 135, 25)        # 蓝：员工
C_GUEST = (70, 190, 60)         # 绿：顾客
C_UNKNOWN = (170, 170, 170)     # 灰：还没判断出来
C_ALERT = (40, 40, 230)         # 红：提醒
C_WARN = (0, 190, 255)          # 黄

# 工服颜色预设：HSV 范围（OpenCV 的 H 是 0~180）
UNIFORM_PRESETS: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "orange": [((5, 120, 110), (22, 255, 255))],
    "red": [((0, 120, 80), (6, 255, 255)), ((170, 120, 80), (180, 255, 255))],
    "yellow": [((22, 110, 120), (35, 255, 255))],
    "green": [((36, 70, 50), (85, 255, 255))],
    "blue": [((95, 90, 40), (130, 255, 255))],
    "black": [((0, 0, 0), (180, 255, 55))],
    "white": [((0, 0, 185), (180, 40, 255))],
    "brown": [((8, 70, 40), (20, 200, 160))],
}


# ============================================================================
# 配置
# ============================================================================
@dataclass
class Zone:
    name: str
    type: str                       # "work" 吧台/柜台工作区（员工在岗）| "seat" 座位/桌子
    points: List[List[float]]       # 原视频像素坐标
    staff_only: bool = True         # work 区是否只有员工能进（吧台后面一般是）

    def __post_init__(self):
        if self.type not in ("work", "seat"):
            raise ValueError(f"区域 {self.name} 的 type 只能是 work 或 seat")
        if len(self.points) < 3:
            raise ValueError(f"区域 {self.name} 至少要 3 个点")
        self._poly = np.array(self.points, np.float32).reshape(-1, 1, 2)
        p = np.array(self.points, float)
        self.center = p.mean(0)

    def contains(self, pt) -> bool:
        return cv2.pointPolygonTest(self._poly, (float(pt[0]), float(pt[1])), False) >= 0

    def to_dict(self):
        d = {"name": self.name, "type": self.type, "points": [[round(x, 1), round(y, 1)] for x, y in self.points]}
        if self.type == "work":
            d["staff_only"] = self.staff_only
        return d


@dataclass
class CafeConfig:
    zones: List[Zone] = field(default_factory=list)
    uniform: Optional[List] = None          # [[lo, hi], ...] HSV 范围；None = 不按工服判断
    uniform_name: str = ""
    uniform_min_frac: float = 0.25          # 上半身至少这么多比例的像素是工服颜色，才算"穿着工服"
    staff_zone_s: float = 4.0               # 在员工专属区待满几秒 → 算员工
    idle_s: float = 120.0                   # 员工原地不动超过几秒 → 标"长时间未走动"
    alert_s: float = 60.0                   # 吧台没人、店里有顾客，持续几秒 → 提醒
    seat_grace_s: float = 30.0              # 座位空了多久才算这桌结束（顾客去洗手间、被挡住）
    seat_min_s: float = 10.0                # 坐满几秒才算一桌（路过不算）
    visit_min_s: float = 1.5                # 员工在桌边待满几秒算一次服务
    seat_warn_min: Tuple[float, float] = (30.0, 60.0)   # 座位计时变黄 / 变红（分钟）
    phone: bool = False                     # 实验：员工手里疑似拿手机（准确度有限，默认关）
    blur_faces: bool = False                # 输出视频里给所有人脸打码（隐私）
    analysis_fps: float = 10.0              # 每秒分析几帧（录像）；越低越快
    model: str = "yolox_nano.onnx"
    imgsz: int = 416
    conf: float = 0.35

    @staticmethod
    def load(path: str, **overrides) -> "CafeConfig":
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        cfg = CafeConfig(zones=[Zone(**z) for z in data.get("zones", [])])
        if data.get("uniform"):
            u = data["uniform"]
            cfg.uniform_name = u.get("name", "")
            cfg.uniform = u.get("hsv") or UNIFORM_PRESETS.get(cfg.uniform_name)
        for k, v in data.get("settings", {}).items():
            if hasattr(cfg, k) and k not in ("zones", "uniform"):
                setattr(cfg, k, tuple(v) if isinstance(getattr(cfg, k), tuple) else v)
        for k, v in overrides.items():
            if v is not None:
                setattr(cfg, k, v)
        return cfg

    def set_uniform(self, name_or_hsv):
        if not name_or_hsv:
            return
        if isinstance(name_or_hsv, str):
            key = name_or_hsv.lower()
            if key not in UNIFORM_PRESETS:
                raise ValueError(f"工服颜色只支持：{', '.join(UNIFORM_PRESETS)}（或在 setup 里点衣服取色）")
            self.uniform, self.uniform_name = UNIFORM_PRESETS[key], key
        else:
            self.uniform, self.uniform_name = name_or_hsv, "custom"


def save_zones(path: str, zones: List[Zone], uniform_name: str = "", uniform_hsv=None, frame_size=None):
    data = {"zones": [z.to_dict() for z in zones]}
    if uniform_name or uniform_hsv:
        data["uniform"] = {"name": uniform_name or "custom"}
        if uniform_hsv:
            data["uniform"]["hsv"] = [[list(map(int, lo)), list(map(int, hi))] for lo, hi in uniform_hsv]
    if frame_size:
        data["frame_size"] = list(frame_size)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


# ============================================================================
# 小工具
# ============================================================================
def fmt_dur(s: float) -> str:
    s = int(round(max(0.0, s)))
    h, r = divmod(s, 3600)
    m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def uniform_fraction(frame: np.ndarray, box, ranges) -> float:
    """上半身（框的 15%~55% 高度、中间 60% 宽度）里，工服颜色像素占多少。"""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    H, W = frame.shape[:2]
    a, b = int(max(0, x1 + 0.2 * w)), int(min(W, x2 - 0.2 * w))
    c, d = int(max(0, y1 + 0.15 * h)), int(min(H, y1 + 0.55 * h))
    if b - a < 3 or d - c < 3:
        return 0.0
    hsv = cv2.cvtColor(frame[c:d, a:b], cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], bool)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)) > 0
    return float(m.mean())


def hsv_range_from_sample(hsv_pixel) -> Tuple[str, list]:
    """在 setup 里点了员工衣服 → 生成颜色范围。"""
    h, s, v = (int(x) for x in hsv_pixel)
    if v < 60:
        return "black", UNIFORM_PRESETS["black"]
    if s < 45 and v > 170:
        return "white", UNIFORM_PRESETS["white"]
    lo_s, lo_v = max(60, s - 70), max(40, v - 80)
    if h - 10 < 0:
        return "custom", [((0, lo_s, lo_v), (h + 10, 255, 255)), ((180 + h - 10, lo_s, lo_v), (180, 255, 255))]
    if h + 10 > 180:
        return "custom", [((h - 10, lo_s, lo_v), (180, 255, 255)), ((0, lo_s, lo_v), (h + 10 - 180, 255, 255))]
    return "custom", [((h - 10, lo_s, lo_v), (h + 10, 255, 255))]


def blur_heads(img: np.ndarray, boxes, scale: float = 1.0):
    H, W = img.shape[:2]
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = x1 * scale, y1 * scale, x2 * scale, y2 * scale
        w, h = x2 - x1, y2 - y1
        a, b = int(max(0, x1 + 0.12 * w)), int(min(W, x2 - 0.12 * w))
        c, d = int(max(0, y1)), int(min(H, y1 + 0.24 * h))
        if b - a < 4 or d - c < 4:
            continue
        k = max(9, ((b - a) // 3) | 1)
        img[c:d, a:b] = cv2.GaussianBlur(img[c:d, a:b], (k, k), 0)


# ============================================================================
# 每个人 / 每张桌子的状态
# ============================================================================
@dataclass
class Person:
    id: int
    first_t: float
    last_t: float = 0.0
    role: str = "unknown"           # staff / guest / unknown
    role_by: str = ""               # uniform / zone
    staff_zone_time: float = 0.0
    # 员工统计（秒）
    t_post: float = 0.0
    t_serving: float = 0.0
    t_floor: float = 0.0
    t_still: float = 0.0
    t_phone: float = 0.0
    visits: int = 0
    # 顾客统计（秒）
    t_visible: float = 0.0
    t_seated: float = 0.0
    seat: Optional[str] = None
    status: str = ""
    still: bool = False
    still_since: Optional[float] = None
    still_end: float = -1e9
    phone: bool = False
    _votes: deque = field(default_factory=lambda: deque(maxlen=20), repr=False)
    _feet: deque = field(default_factory=lambda: deque(maxlen=4000), repr=False)
    _visit_zone: Optional[str] = field(default=None, repr=False)
    _visit_since: float = field(default=0.0, repr=False)
    _visit_counted: bool = field(default=False, repr=False)
    _phone_since: Optional[float] = field(default=None, repr=False)


@dataclass
class SeatState:
    zone: Zone
    active: bool = False
    start: float = 0.0
    last_occ: float = -1e9
    people: int = 0
    max_people: int = 0
    sessions: List[dict] = field(default_factory=list)


# ============================================================================
# 主逻辑
# ============================================================================
class CafeMonitor:
    def __init__(self, cfg: CafeConfig, fps: float, clock0: Optional[dt.datetime] = None):
        self.cfg = cfg
        self.work = [z for z in cfg.zones if z.type == "work"]
        self.seats = {z.name: SeatState(z) for z in cfg.zones if z.type == "seat"}
        tcfg = mt.TrackerConfig(detector="person", camera="fixed", count_static=True, min_hits=2,
                                max_lost_s=2.0, min_track_s=0.3, yolox_model=cfg.model,
                                yolox_imgsz=cfg.imgsz, yolo_conf=cfg.conf, trail_s=0)
        self.pipe = mt.MotionTrackingPipeline(tcfg, fps=fps)
        self.people: Dict[int, Person] = {}
        self.t = 0.0
        self.prev_t: Optional[float] = None
        self.clock0 = clock0
        self.objs: List[dict] = []
        self.bar_empty_since: Optional[float] = None
        self.alert_on = False
        self.alerts: List[dict] = []
        self.events: List[dict] = []
        self.samples: List[dict] = []
        self.peak_guests = 0
        self.frames = 0

    # ---------------------------------------------------------------- helpers
    def clock(self, t: float) -> str:
        if self.clock0 is None:
            return fmt_dur(t)
        return (self.clock0 + dt.timedelta(seconds=t)).strftime("%H:%M:%S")

    def _zone_of(self, pts, zones) -> Optional[Zone]:
        hit = [z for z in zones if any(z.contains(p) for p in pts)]
        if not hit:
            return None
        c = np.mean(pts, 0)
        return min(hit, key=lambda z: float(np.hypot(*(z.center - c))))

    def _event(self, kind: str, t: float, **kw):
        e = {"time": self.clock(t), "t": round(t, 2), "event": kind}
        e.update(kw)
        self.events.append(e)

    # ----------------------------------------------------------------- update
    def update(self, frame: np.ndarray, t: float, frame_no: Optional[int] = None) -> List[dict]:
        cfg = self.cfg
        self.t = t
        dts = 0.0 if self.prev_t is None else min(max(t - self.prev_t, 0.0), 1.0)
        self.prev_t = t
        self.frames += 1
        objs = self.pipe.update(frame, t=t, frame_no=frame_no)
        phones = []
        if cfg.phone and isinstance(self.pipe.yolo, mt.YoloxDetector):
            k = self.pipe.to_orig
            phones = [((d.box[0] + d.box[2]) / 2 * k, (d.box[1] + d.box[3]) / 2 * k)
                      for d in self.pipe.yolo.last_all if d.label == "cell phone"]

        for o in objs:
            if o["id"] is None:
                continue
            p = self.people.get(o["id"])
            if p is None:
                p = self.people[o["id"]] = Person(o["id"], first_t=t)
            p.last_t = t
            x1, y1, x2, y2 = o["box"]
            foot, center = ((x1 + x2) / 2, y2), ((x1 + x2) / 2, (y1 + y2) / 2)
            pts = [foot, center]
            work = self._zone_of(pts, self.work)
            seat = self._zone_of(pts, list(z.zone for z in self.seats.values()))
            o["_work"], o["_seat"] = work, seat

            # ---- 角色：工服颜色 / 员工专属区
            if not o["occluded"]:
                if cfg.uniform:
                    p._votes.append(uniform_fraction(frame, o["box"], cfg.uniform) >= cfg.uniform_min_frac)
                if work is not None and work.staff_only:
                    p.staff_zone_time += dts
            self._decide_role(p, t)

            # ---- 员工
            if p.role == "staff":
                p.status = "post" if work else ("serving" if seat else "floor")
                if p.status == "post":
                    p.t_post += dts
                elif p.status == "serving":
                    p.t_serving += dts
                else:
                    p.t_floor += dts
                self._visit(p, seat.name if seat else None, t)
                self._still(p, t, foot, y2 - y1, dts)
                if cfg.phone:
                    self._phone(p, t, o["box"], phones, dts)
            # ---- 顾客（还没判断出来的也先算顾客：座位计时不受影响）
            else:
                p.t_visible += dts
                p.seat = seat.name if seat else None
                if seat:
                    p.t_seated += dts
                p.status = "seated" if seat else "standing"
            o["_person"] = p

        self.objs = [o for o in objs if o["id"] is not None]
        self._update_seats(t)
        self._update_bar(t)
        guests = sum(1 for o in self.objs if o["_person"].role == "guest")
        self.peak_guests = max(self.peak_guests, guests)
        if not self.samples or t - self.samples[-1]["t"] >= 1.0:
            self.samples.append({"t": round(t, 1), "guests": guests,
                                 "staff": sum(1 for o in self.objs if o["_person"].role == "staff"),
                                 "staff_at_post": sum(1 for o in self.objs if o["_person"].status == "post"),
                                 "seats_occupied": sum(1 for s in self.seats.values() if s.active),
                                 "alert": self.alert_on})
        return self.objs

    def _decide_role(self, p: Person, t: float):
        cfg = self.cfg
        if p.role != "staff" and p.staff_zone_time >= cfg.staff_zone_s:
            p.role, p.role_by = "staff", "zone"
            return
        if cfg.uniform and len(p._votes) >= 3:
            r = sum(p._votes) / len(p._votes)
            if p.role != "staff" and r >= 0.5:
                p.role, p.role_by = "staff", "uniform"
            elif p.role == "staff" and p.role_by == "uniform" and len(p._votes) >= 10 and r <= 0.1:
                p.role, p.role_by = "guest", ""                    # 误判纠正
            elif p.role == "unknown" and len(p._votes) >= 6 and r <= 0.15:
                p.role = "guest"
        elif not cfg.uniform and p.role == "unknown" and t - p.first_t >= 1.0 and p.staff_zone_time <= 0:
            p.role = "guest"

    def _visit(self, p: Person, seat: Optional[str], t: float):
        if seat != p._visit_zone:
            p._visit_zone, p._visit_since, p._visit_counted = seat, t, False
        elif seat and not p._visit_counted and t - p._visit_since >= self.cfg.visit_min_s:
            p._visit_counted = True
            p.visits += 1
            self._event("员工到桌边服务", p._visit_since, staff_id=p.id, table=seat)

    def _still(self, p: Person, t: float, foot, h: float, dts: float):
        cfg = self.cfg
        p._feet.append((t, foot[0], foot[1]))
        while p._feet and t - p._feet[0][0] > cfg.idle_s + 2.0:
            p._feet.popleft()
        span = t - p._feet[0][0] if p._feet else 0.0
        still = False
        if span >= cfg.idle_s * 0.98:
            pts = np.array([(x, y) for tt, x, y in p._feet if t - tt <= cfg.idle_s])
            still = bool(np.max(np.hypot(*(pts - pts.mean(0)).T)) < max(0.25 * h, 8.0))
        if still and not p.still:
            p.still_since = max(t - cfg.idle_s, p.still_end, p.first_t)
            p.t_still += t - p.still_since
            self._event("员工长时间未走动（开始）", p.still_since, staff_id=p.id,
                        where={"post": "在岗", "serving": "桌边", "floor": "其他区域"}.get(p.status, ""))
        elif still:
            p.t_still += dts
        elif p.still:
            p.still_end = t
            self._event("员工长时间未走动（结束）", t, staff_id=p.id, duration_s=round(t - (p.still_since or t), 1))
        p.still = still

    def _phone(self, p: Person, t: float, box, phones, dts: float):
        x1, y1, x2, y2 = box
        hit = any(x1 <= px <= x2 and y1 <= py <= y1 + 0.8 * (y2 - y1) for px, py in phones)
        if hit:
            p._phone_since = p._phone_since if p._phone_since is not None else t
        else:
            p._phone_since = None
        p.phone = p._phone_since is not None and t - p._phone_since >= 2.0
        if p.phone:
            p.t_phone += dts

    def _update_seats(self, t: float):
        occ: Dict[str, int] = {}
        for o in self.objs:
            if o["_person"].role != "staff" and o["_seat"] is not None:
                occ[o["_seat"].name] = occ.get(o["_seat"].name, 0) + 1
        for name, s in self.seats.items():
            n = occ.get(name, 0)
            s.people = n
            if n:
                if not s.active and t - s.last_occ > self.cfg.seat_grace_s:
                    s.start, s.max_people = t, 0
                s.active = True
                s.last_occ = t
                s.max_people = max(s.max_people, n)
            elif s.active and t - s.last_occ > self.cfg.seat_grace_s:
                self._close_seat(s)

    def _close_seat(self, s: SeatState):
        s.active = False
        dur = s.last_occ - s.start
        if dur >= self.cfg.seat_min_s:
            s.sessions.append({"table": s.zone.name, "start": self.clock(s.start), "end": self.clock(s.last_occ),
                               "start_t": round(s.start, 1), "end_t": round(s.last_occ, 1),
                               "duration_s": round(dur, 1), "max_people": s.max_people})

    def _update_bar(self, t: float):
        if not self.work:
            return
        at_post = any(o["_person"].status == "post" for o in self.objs)
        guests = sum(1 for o in self.objs if o["_person"].role == "guest")
        if at_post:
            if self.alert_on:
                self._end_alert(t)
            self.bar_empty_since = None
            return
        if self.bar_empty_since is None:
            self.bar_empty_since = t
        if not self.alert_on and guests > 0 and t - self.bar_empty_since >= self.cfg.alert_s:
            self.alert_on = True
            self._event("提醒：吧台无人（开始）", self.bar_empty_since, guests=guests)
        if self.alert_on and guests > 0:
            self._alert_guests = max(getattr(self, "_alert_guests", 0), guests)

    def _end_alert(self, t: float):
        self.alert_on = False
        start = self.bar_empty_since if self.bar_empty_since is not None else t
        self.alerts.append({"start": self.clock(start), "end": self.clock(t), "start_t": round(start, 1),
                            "end_t": round(t, 1), "duration_s": round(t - start, 1),
                            "max_guests": getattr(self, "_alert_guests", 0)})
        self._alert_guests = 0
        self._event("提醒：吧台无人（结束）", t, duration_s=round(t - start, 1))

    def finish(self):
        """视频结束：把还没结束的座位/提醒收尾。"""
        for s in self.seats.values():
            if s.active:
                self._close_seat(s)
        if self.alert_on:
            self._end_alert(self.t)

    # ------------------------------------------------------------------- draw
    def draw(self, frame: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        pipe = self.pipe
        out = cv2.resize(frame, (pipe.ow, pipe.oh), interpolation=cv2.INTER_AREA) \
            if (frame.shape[1], frame.shape[0]) != (pipe.ow, pipe.oh) else frame.copy()
        f = pipe.ow / pipe.orig_size[0]
        lo = max(pipe.ow, pipe.oh)
        th = max(1, int(round(lo / 700)))
        fs = max(0.42, lo / 1600)
        aa = cv2.LINE_AA
        if cfg.blur_faces:
            blur_heads(out, [o["box"] for o in self.objs], f)

        # 区域
        overlay = out.copy()
        for z in self.work:
            pts = (np.array(z.points) * f).astype(np.int32)
            cv2.fillPoly(overlay, [pts], C_STAFF)
        for s in self.seats.values():
            if s.active:
                cv2.fillPoly(overlay, [(np.array(s.zone.points) * f).astype(np.int32)], self._seat_color(s))
        out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
        for z in self.work:
            pts = (np.array(z.points) * f).astype(np.int32)
            cv2.polylines(out, [pts], True, C_STAFF, th + 1, aa)
            empty = not any(o["_person"].status == "post" for o in self.objs)
            if empty and self.bar_empty_since is not None:
                txt, col = f"{z.name}  EMPTY {fmt_dur(self.t - self.bar_empty_since)}", (C_ALERT if self.alert_on else C_WARN)
            else:
                txt, col = f"{z.name}  STAFFED", C_STAFF
            p0 = pts.min(0)
            mt._put_label(out, txt, (int(p0[0]), int(p0[1])), col, fs * 0.85, th, above=True)
        for s in self.seats.values():
            pts = (np.array(s.zone.points) * f).astype(np.int32)
            p0 = pts.min(0)
            if s.active:
                col = self._seat_color(s)
                cv2.polylines(out, [pts], True, col, th + 1, aa)
                txt = f"{s.zone.name}  {fmt_dur(self.t - s.start)}" + (f"  x{s.people}" if s.people else "  (away)")
                mt._put_label(out, txt, (int(p0[0]), int(p0[1])), col, fs * 0.85, th, above=True)
            else:
                cv2.polylines(out, [pts], True, (200, 200, 200), th, aa)
                mt._put_label(out, s.zone.name, (int(p0[0]), int(p0[1])), (200, 200, 200), fs * 0.75, th, above=True)

        # 左上角面板（先画，人物标签盖在它上面，不会被挡住）
        guests = sum(1 for o in self.objs if o["_person"].role == "guest")
        staff = [o for o in self.objs if o["_person"].role == "staff"]
        sessions = self.all_sessions()
        avg = (sum(x["duration_s"] for x in sessions) / len(sessions)) if sessions else 0
        lines = [f"{self.clock(self.t)}",
                 f"GUESTS {guests}" + (f"   TABLES {sum(1 for s in self.seats.values() if s.active)}/{len(self.seats)}"
                                       if self.seats else ""),
                 f"STAFF {len(staff)}" + (f"   AT POST {sum(1 for o in staff if o['_person'].status == 'post')}"
                                          if self.work else ""),
                 f"TODAY  TABLES {len(sessions)}  AVG STAY {fmt_dur(avg)}  PEAK {self.peak_guests}"]
        mt._hud(out, lines, fs, th)
        # 人
        for o in self.objs:
            p: Person = o["_person"]
            x1, y1, x2, y2 = (int(round(v * f)) for v in o["box"])
            if p.role == "staff":
                col = C_STAFF
                st = {"post": f"AT {o['_work'].name if o['_work'] else 'POST'}",
                      "serving": f"SERVING {o['_seat'].name if o['_seat'] else ''}", "floor": "FLOOR"}[p.status]
                txt = f"STAFF #{p.id}  {st}"
                if p.still:
                    txt += f"  STILL {fmt_dur(self.t - (p.still_since or self.t))}"
                if p.phone:
                    txt += "  PHONE?"
                lab_col = C_ALERT if (p.still or p.phone) else col
            elif p.role == "guest":
                col = lab_col = C_GUEST
                txt = f"GUEST #{p.id}  {fmt_dur(self.t - p.first_t)}"
            else:
                col = lab_col = C_UNKNOWN
                txt = f"#{p.id}"
            cv2.rectangle(out, (x1, y1), (x2, y2), col, th + 1, aa)
            mt._put_label(out, txt, (x1, y1), lab_col, fs * 0.8, th, above=True)

        if self.alert_on:
            msg = f"BAR EMPTY {fmt_dur(self.t - self.bar_empty_since)}  -  {guests} GUESTS IN STORE"
            (tw, tht), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, th + 1)
            x = (out.shape[1] - tw) // 2
            cv2.rectangle(out, (x - 12, 8), (x + tw + 12, 8 + tht + 20), C_ALERT, -1)
            cv2.putText(out, msg, (x, 8 + tht + 10), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, (255, 255, 255), th + 1, aa)
        return out

    def _seat_color(self, s: SeatState):
        mins = (self.t - s.start) / 60.0
        a, b = self.cfg.seat_warn_min
        return C_GUEST if mins < a else (C_WARN if mins < b else C_ALERT)

    # ---------------------------------------------------------------- reports
    def all_sessions(self) -> List[dict]:
        out = []
        for s in self.seats.values():
            out.extend(s.sessions)
        return sorted(out, key=lambda x: x["start_t"])

    def staff_list(self) -> List[Person]:
        return [p for p in self.people.values() if p.role == "staff" and (p.last_t - p.first_t) >= 1.0]

    def summary(self) -> dict:
        sessions = self.all_sessions()
        staff = self.staff_list()
        guests = [p for p in self.people.values() if p.role == "guest" and p.t_visible >= 2.0]
        tot = lambda k: round(sum(getattr(p, k) for p in staff), 1)
        span = max(self.t, 1e-6)
        n = max(1, len(self.samples))
        return {
            "duration_s": round(self.t, 1),
            "guests": {"peak_at_once": self.peak_guests, "seen_estimate": len(guests),
                       "avg_in_store": round(sum(s["guests"] for s in self.samples) / n, 2)},
            "tables": {"sessions": len(sessions),
                       "avg_stay_s": round(sum(x["duration_s"] for x in sessions) / len(sessions), 1) if sessions else 0,
                       "per_table": [{"table": name, "sessions": len(s.sessions),
                                      "occupied_s": round(sum(x["duration_s"] for x in s.sessions), 1),
                                      "occupied_pct": round(100 * sum(x["duration_s"] for x in s.sessions) / span, 1)}
                                     for name, s in self.seats.items()],
                       "list": sessions},
            "staff": {"at_post_s": tot("t_post"), "serving_s": tot("t_serving"), "floor_s": tot("t_floor"),
                      "still_s": tot("t_still"), "phone_s": tot("t_phone") if self.cfg.phone else None,
                      "table_visits": sum(p.visits for p in staff),
                      "bar_staffed_pct": round(100 * sum(1 for s in self.samples if s["staff_at_post"] > 0) / n, 1)
                      if self.work else None,
                      "tracks": [{"id": p.id, "role_by": p.role_by, "first_seen": self.clock(p.first_t),
                                  "last_seen": self.clock(p.last_t), "visible_s": round(p.last_t - p.first_t, 1),
                                  "at_post_s": round(p.t_post, 1), "serving_s": round(p.t_serving, 1),
                                  "floor_s": round(p.t_floor, 1), "still_s": round(p.t_still, 1),
                                  "phone_s": round(p.t_phone, 1) if self.cfg.phone else None,
                                  "table_visits": p.visits} for p in staff]},
            "alerts": self.alerts,
            "events": self.events,
            "timeline": self.samples,
        }

    def write_reports(self, out_dir: str, meta: dict) -> Dict[str, str]:
        os.makedirs(out_dir, exist_ok=True)
        s = self.summary()
        s = {"meta": meta, **s, "settings": self._settings()}
        files = {}
        files["summary"] = os.path.join(out_dir, "summary.json")
        with open(files["summary"], "w", encoding="utf-8") as fh:
            json.dump(s, fh, ensure_ascii=False, indent=2)
        files["seats"] = os.path.join(out_dir, "seats.csv")
        with open(files["seats"], "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["桌位", "开始", "结束", "时长(分钟)", "最多人数"])
            for x in s["tables"]["list"]:
                w.writerow([x["table"], x["start"], x["end"], round(x["duration_s"] / 60, 1), x["max_people"]])
        files["staff"] = os.path.join(out_dir, "staff.csv")
        with open(files["staff"], "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["员工编号", "识别依据", "首次出现", "最后出现", "在画面(分钟)", "在岗(分钟)", "桌边服务(分钟)",
                        "其他区域(分钟)", "长时间未走动(分钟)", "桌边服务次数"] + (["疑似看手机(分钟)"] if self.cfg.phone else []))
            for x in s["staff"]["tracks"]:
                w.writerow([x["id"], {"uniform": "工服颜色", "zone": "员工区"}.get(x["role_by"], ""), x["first_seen"],
                            x["last_seen"]] + [round(x[k] / 60, 1) for k in
                                               ("visible_s", "at_post_s", "serving_s", "floor_s", "still_s")]
                           + [x["table_visits"]] + ([round(x["phone_s"] / 60, 1)] if self.cfg.phone else []))
        files["events"] = os.path.join(out_dir, "events.csv")
        with open(files["events"], "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["时间", "事件", "详情"])
            for e in s["events"]:
                extra = {k: v for k, v in e.items() if k not in ("time", "t", "event")}
                w.writerow([e["time"], e["event"], json.dumps(extra, ensure_ascii=False) if extra else ""])
        files["report"] = os.path.join(out_dir, "report.html")
        with open(files["report"], "w", encoding="utf-8") as fh:
            fh.write(self._html(s))
        return files

    def _settings(self) -> dict:
        c = self.cfg
        return {"zones": [z.to_dict() for z in c.zones], "uniform": c.uniform_name or None,
                "staff_zone_s": c.staff_zone_s, "idle_s": c.idle_s, "alert_s": c.alert_s,
                "seat_grace_s": c.seat_grace_s, "seat_min_s": c.seat_min_s, "phone": c.phone,
                "blur_faces": c.blur_faces, "model": c.model}

    def _html(self, s: dict) -> str:
        e = html.escape
        meta = s["meta"]
        st, tb, gs = s["staff"], s["tables"], s["guests"]
        dur = max(s["duration_s"], 1e-6)

        def pct(x):
            return f"{100 * x / dur:.0f}%"

        def card(v, label):
            return f'<div class="card"><b>{e(str(v))}</b><span>{e(label)}</span></div>'

        cards = [card(tb["sessions"], "桌次（翻台）"), card(fmt_dur(tb["avg_stay_s"]), "平均每桌停留"),
                 card(gs["peak_at_once"], "同时在店最多顾客")]
        if st["bar_staffed_pct"] is not None:
            cards.append(card(f"{st['bar_staffed_pct']:.0f}%", "吧台有人的时间"))
        cards.append(card(len(s["alerts"]), "吧台无人提醒"))

        # 时间轴：按时间分段的平均顾客数 + 吧台有人比例
        tl = s["timeline"]
        bars = ""
        if tl:
            buckets = [5, 10, 30, 60, 300, 600, 900, 1800, 3600]
            bsz = next((b for b in buckets if dur / b <= 30), 3600)
            groups: Dict[int, List[dict]] = {}
            for x in tl:
                groups.setdefault(int(x["t"] // bsz), []).append(x)
            mx = max(1.0, max(max(sum(y["guests"] for y in g), sum(y["staff"] for y in g)) / len(g)
                              for g in groups.values()))
            W, H, n = 640, 170, max(groups) + 1
            bw = W / n
            gap = min(4.0, bw * 0.15)
            half = (bw - 2 * gap) / 2
            rects = []
            for i in range(n):
                g = groups.get(i)
                if not g:
                    continue
                avg = sum(y["guests"] for y in g) / len(g)
                avs = sum(y["staff"] for y in g) / len(g)
                staffed = sum(1 for y in g if y["staff_at_post"] > 0) / len(g)
                tip = (f'{e(self.clock(i * bsz))}：平均 {avg:.1f} 位顾客、{avs:.1f} 位员工'
                       + (f'，吧台有人 {staffed * 100:.0f}%' if self.work else ''))
                for k, (v, col) in enumerate(((avg, "var(--guest)"), (avs, "var(--staff)"))):
                    hgt = (H - 30) * v / mx
                    if hgt > 0:
                        rects.append(f'<rect x="{i * bw + gap + k * half:.1f}" y="{H - 20 - hgt:.1f}" '
                                     f'width="{max(half - 1, 1):.1f}" height="{hgt:.1f}" rx="2" fill="{col}">'
                                     f'<title>{tip}</title></rect>')
                if self.work:
                    c2 = "var(--staff)" if staffed >= 0.8 else ("var(--warn)" if staffed >= 0.4 else "var(--alert)")
                    rects.append(f'<rect x="{i * bw + 2:.1f}" y="{H - 12}" width="{bw - 4:.1f}" height="6" rx="2" fill="{c2}"/>')
                if n <= 12 or i % max(1, n // 8) == 0:
                    rects.append(f'<text x="{i * bw + bw / 2:.1f}" y="{H + 6}" text-anchor="middle">{e(self.clock(i * bsz))}</text>')
            bars = (f'<svg viewBox="0 -4 {W} {H + 14}" class="chart" role="img" aria-label="顾客人数时间分布">{"".join(rects)}</svg>'
                    f'<p class="note"><span class="dot" style="background:var(--guest)"></span>顾客　'
                    f'<span class="dot" style="background:var(--staff)"></span>员工　柱子 = 每 {fmt_dur(bsz)} 的平均人数' +
                    ('；下面细条 = 吧台有人的比例（蓝：基本一直有人，黄：一半时间，红：大多没人）' if self.work else '') + '</p>')

        rows_t = "".join(f"<tr><td>{e(x['table'])}</td><td>{x['sessions']}</td><td>{fmt_dur(x['occupied_s'])}</td>"
                         f"<td>{x['occupied_pct']:.0f}%</td></tr>" for x in tb["per_table"])
        rows_s = "".join(f"<tr><td>{e(x['table'])}</td><td>{e(x['start'])} – {e(x['end'])}</td>"
                         f"<td>{fmt_dur(x['duration_s'])}</td><td>{x['max_people']}</td></tr>" for x in tb["list"])
        rows_staff = "".join(
            f"<tr><td>#{x['id']}</td><td>{e(x['first_seen'])} – {e(x['last_seen'])}</td>"
            f"<td>{fmt_dur(x['at_post_s'])}</td><td>{fmt_dur(x['serving_s'])}</td><td>{fmt_dur(x['floor_s'])}</td>"
            f"<td>{fmt_dur(x['still_s'])}</td><td>{x['table_visits']}</td>"
            + (f"<td>{fmt_dur(x['phone_s'])}</td>" if self.cfg.phone else "") + "</tr>"
            for x in st["tracks"])
        rows_alert = "".join(f"<tr><td>{e(a['start'])} – {e(a['end'])}</td><td>{fmt_dur(a['duration_s'])}</td>"
                             f"<td>{a['max_guests']}</td></tr>" for a in s["alerts"])
        staff_total = st["at_post_s"] + st["serving_s"] + st["floor_s"]
        mix = ""
        if staff_total > 0:
            parts = [("在岗", st["at_post_s"], "var(--staff)"), ("桌边服务", st["serving_s"], "var(--guest)"),
                     ("其他区域", st["floor_s"], "var(--muted)")]
            mix = '<div class="mix">' + "".join(
                f'<i style="width:{100 * v / staff_total:.1f}%;background:{c}" title="{k} {fmt_dur(v)}"></i>'
                for k, v, c in parts if v > 0) + '</div><p class="note">' + "　".join(
                f'<span class="dot" style="background:{c}"></span>{k} {fmt_dur(v)}（{100 * v / staff_total:.0f}%）'
                for k, v, c in parts) + f'　·　桌边服务 {st["table_visits"]} 次　·　长时间未走动累计 {fmt_dur(st["still_s"])}</p>'
        phone_th = "<th>疑似看手机</th>" if self.cfg.phone else ""
        when = meta.get("generated", "")
        return f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>门店日报</title>
<style>
:root{{--bg:#f7f6f3;--card:#fff;--fg:#1f1f1c;--mut:#6d6b66;--line:#e6e4df;--staff:#1f87eb;--guest:#3cbe46;--warn:#f0b400;--alert:#e2443a;--muted:#b9b6ae}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#151513;--card:#1f1f1d;--fg:#ecebe6;--mut:#a3a19a;--line:#30302c;--muted:#5d5b55}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif}}
main{{max-width:880px;margin:0 auto;padding:28px 16px 60px}}h1{{font-size:24px;margin:0}}h2{{font-size:17px;margin:30px 0 10px}}
.sub{{color:var(--mut);margin:4px 0 18px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}}.card b{{display:block;font-size:26px;font-variant-numeric:tabular-nums}}.card span{{color:var(--mut);font-size:13px}}
.box{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}th{{color:var(--mut);font-weight:500}}
.chart{{width:100%;height:auto}}.chart text{{font-size:10px;fill:var(--mut)}}.note{{color:var(--mut);font-size:13px;margin:8px 0 0}}
.mix{{display:flex;height:16px;border-radius:8px;overflow:hidden;background:var(--line)}}.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}}
.foot{{color:var(--mut);font-size:12px;margin-top:34px;border-top:1px solid var(--line);padding-top:12px}}.empty{{color:var(--mut)}}
</style></head><body><main>
<h1>门店日报</h1>
<p class="sub">{e(os.path.basename(str(meta.get("source", ""))) or meta.get("source", ""))} · 时长 {fmt_dur(s["duration_s"])} · 生成于 {e(when)}</p>
<div class="cards">{"".join(cards)}</div>
<h2>人数时间分布</h2><div class="box">{bars or '<p class="empty">没有数据</p>'}</div>
<h2>座位</h2><div class="box">{('<table><tr><th>桌位</th><th>桌次</th><th>累计有人</th><th>使用率</th></tr>' + rows_t + '</table>') if rows_t else '<p class="empty">没有划座位区</p>'}</div>
{('<h2>每一桌明细</h2><div class="box"><table><tr><th>桌位</th><th>时间</th><th>停留</th><th>最多人数</th></tr>' + rows_s + '</table></div>') if rows_s else ''}
<h2>员工</h2><div class="box">{mix or '<p class="empty">画面里没有识别到员工</p>'}
{('<table style="margin-top:14px"><tr><th>编号</th><th>出现时间</th><th>在岗</th><th>桌边服务</th><th>其他区域</th><th>长时间未走动</th><th>服务次数</th>' + phone_th + '</tr>' + rows_staff + '</table>') if rows_staff else ''}
<p class="note">编号是系统临时分配的：同一个员工被挡住或离开画面后再出现，可能会换一个编号，所以请看总时长，而不是按编号对应具体的人。</p></div>
{('<h2>吧台无人提醒</h2><div class="box"><table><tr><th>时间</th><th>持续</th><th>当时在店顾客</th></tr>' + rows_alert + '</table></div>') if rows_alert else ''}
<p class="foot">以上数据由摄像头画面自动统计，可能有误差（遮挡、光线、人挤在一起时尤其如此），仅供门店运营参考。
"长时间未走动"只表示人在原地没有移动（可能在做咖啡、看单、等机器），不代表偷懒或违规，请结合实际情况判断，不要单凭此数据评价或处罚员工。
在欧盟/西班牙使用：需提前书面告知员工、在店内张贴监控提示、录像一般 1 个月内删除。</p>
</main></body></html>"""


# ============================================================================
# 运行：录像 / 摄像头 / 网络摄像头
# ============================================================================
def _is_live(source: str) -> bool:
    return source.isdigit() or source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://"))


def run(source: str, cfg: CafeConfig, out_dir: str, save_video: bool = True, show: bool = False,
        start_clock: Optional[str] = None, max_seconds: Optional[float] = None, report_every_s: float = 60.0,
        progress=None) -> dict:
    live = _is_live(source)
    cap = mt._open_capture(source, source.isdigit()) if source.isdigit() else cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"打不开：{source}" + ("（摄像头被别的程序占用？网络摄像头地址/密码对吗？）" if live else ""))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps < 1 or fps > 240:
        fps = 25.0
    total = 0 if live else int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    stride = 1 if live else max(1, int(round(fps / cfg.analysis_fps)))
    eff_fps = cfg.analysis_fps if live else fps / stride
    clock0 = None
    if start_clock:
        hh, mm = (int(x) for x in start_clock.split(":")[:2])
        clock0 = dt.datetime.combine(dt.date.today(), dt.time(hh, mm))
    elif live:
        clock0 = dt.datetime.now()
    mon = CafeMonitor(cfg, fps=eff_fps, clock0=clock0)
    os.makedirs(out_dir, exist_ok=True)
    meta = {"source": str(source), "fps": round(fps, 2), "analysis_fps": round(eff_fps, 2), "version": __version__}
    writer = None
    win = "cafe monitor  (q / Esc = quit)"
    if show:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t0, frame_no, last_report, t_start = None, -1, 0.0, time.time()
    fails = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if live and fails < 30:              # 网络摄像头偶尔掉线：等一下重连
                    fails += 1
                    time.sleep(1.0)
                    if fails % 5 == 0:
                        cap.release()
                        cap = cv2.VideoCapture(source) if not source.isdigit() else mt._open_capture(source, True)
                    continue
                break
            fails = 0
            frame_no += 1
            if frame_no % stride:
                continue
            if live:
                now = time.time()
                t0 = now if t0 is None else t0
                t = now - t0
            else:
                t = frame_no / fps
            if max_seconds is not None and t > max_seconds:
                break
            mon.update(frame, t, frame_no)
            if save_video or show:
                vis = mon.draw(frame)
                if save_video:
                    if writer is None:
                        writer = mt.VideoOut(os.path.join(out_dir, "annotated.mp4"), eff_fps,
                                             (mon.pipe.ow, mon.pipe.oh), audio_src=None)
                    writer.write(vis)
                if show:
                    cv2.imshow(win, vis)
                    k = cv2.waitKey(1) & 0xFF
                    if k in (ord("q"), ord("Q"), 27):
                        break
                    try:
                        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                            break
                    except cv2.error:
                        break
            if live and t - last_report >= report_every_s:      # 实时：每分钟更新一次报告
                last_report = t
                meta["generated"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
                mon.write_reports(out_dir, meta)
            if progress:
                progress(frame_no + 1, total, time.time() - t_start)
    finally:
        cap.release()
        if writer is not None:
            writer.close()
        if show:
            cv2.destroyAllWindows()
    if mon.frames == 0:
        raise RuntimeError(f"读不到画面：{source}")
    mon.finish()
    meta["generated"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    meta["processing_time_s"] = round(time.time() - t_start, 1)
    files = mon.write_reports(out_dir, meta)
    if writer is not None:
        files["video"] = writer.path
    res = mon.summary()
    res["files"] = files
    return res


# ============================================================================
# setup：在画面上点几下，划出吧台和座位
# ============================================================================
class ZoneEditor:
    """鼠标划区域。所有坐标存成原视频像素。"""
    HELP = ["W: new BAR/work zone   S: new SEAT zone   click: add point   ENTER: finish zone",
            "U then click a staff uniform: pick uniform color   Z: undo   C: clear all   Q: save & quit"]

    def __init__(self, frame: np.ndarray, zones: Optional[List[Zone]] = None, uniform_name: str = "", uniform=None):
        self.frame = frame
        self.H, self.W = frame.shape[:2]
        self.scale = min(1.0, 1280 / self.W, 760 / self.H)
        self.zones: List[Zone] = list(zones or [])
        self.mode: Optional[str] = None       # "work" / "seat" / "uniform"
        self.points: List[List[float]] = []
        self.uniform_name, self.uniform = uniform_name, uniform
        self.msg = "Press W (bar) or S (seat) to start drawing"

    def _next_name(self, typ: str) -> str:
        n = sum(1 for z in self.zones if z.type == typ) + 1
        return ("BAR" if n == 1 else f"BAR{n}") if typ == "work" else f"T{n}"

    def on_mouse(self, event, x, y, flags=None, param=None):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        X, Y = x / self.scale, y / self.scale
        if self.mode == "uniform":
            hsv = cv2.cvtColor(self.frame, cv2.COLOR_BGR2HSV)
            y0, y1 = int(max(0, Y - 4)), int(min(self.H, Y + 5))
            x0, x1 = int(max(0, X - 4)), int(min(self.W, X + 5))
            px = np.median(hsv[y0:y1, x0:x1].reshape(-1, 3), 0)
            self.uniform_name, self.uniform = hsv_range_from_sample(px)
            self.mode = None
            self.msg = f"Uniform color set: {self.uniform_name} (H{int(px[0])} S{int(px[1])} V{int(px[2])})"
        elif self.mode in ("work", "seat"):
            self.points.append([X, Y])
            self.msg = f"{len(self.points)} points - ENTER to finish"

    def on_key(self, k: int) -> bool:
        """返回 False = 退出。"""
        c = chr(k).lower() if 0 <= k < 256 else ""
        if c == "w" or c == "s":
            self.mode, self.points = ("work" if c == "w" else "seat"), []
            self.msg = f"Drawing {'BAR' if c == 'w' else 'SEAT'} zone: click the corners, then ENTER"
        elif c == "u":
            self.mode = "uniform"
            self.msg = "Click on a staff member's uniform / apron"
        elif k in (13, 10):
            if self.mode in ("work", "seat") and len(self.points) >= 3:
                z = Zone(self._next_name(self.mode), self.mode, self.points)
                self.zones.append(z)
                self.msg = f"Added {z.name}"
            elif self.mode in ("work", "seat"):
                self.msg = "Need at least 3 points"
                return True
            self.mode, self.points = None, []
        elif c == "z":
            if self.points:
                self.points.pop()
            elif self.zones:
                self.msg = f"Removed {self.zones.pop().name}"
        elif c == "c":
            self.zones, self.points, self.mode = [], [], None
            self.msg = "Cleared"
        elif c == "q" or k == 27:
            return False
        return True

    def render(self) -> np.ndarray:
        img = cv2.resize(self.frame, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        ov = img.copy()
        for z in self.zones:
            pts = (np.array(z.points) * self.scale).astype(np.int32)
            col = C_STAFF if z.type == "work" else C_GUEST
            cv2.fillPoly(ov, [pts], col)
        img = cv2.addWeighted(ov, 0.25, img, 0.75, 0)
        for z in self.zones:
            pts = (np.array(z.points) * self.scale).astype(np.int32)
            col = C_STAFF if z.type == "work" else C_GUEST
            cv2.polylines(img, [pts], True, col, 2, cv2.LINE_AA)
            mt._put_label(img, z.name, tuple(pts.min(0)), col, 0.5, 1, above=True)
        if self.points:
            pts = (np.array(self.points) * self.scale).astype(np.int32)
            col = C_STAFF if self.mode == "work" else C_GUEST
            cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, tuple(p), 4, col, -1, cv2.LINE_AA)
        lines = self.HELP + [self.msg] + ([f"Uniform: {self.uniform_name}"] if self.uniform else [])
        mt._hud(img, lines, 0.45, 1)
        return img


def setup(source: str, out_path: str, at_seconds: float = 0.0):
    cap = mt._open_capture(source, True) if source.isdigit() else cv2.VideoCapture(source)
    if at_seconds and not _is_live(source):
        cap.set(cv2.CAP_PROP_POS_MSEC, at_seconds * 1000)
    frame = None
    for _ in range(15 if _is_live(source) else 1):      # 摄像头前几帧常常偏暗，多读几帧
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        raise FileNotFoundError(f"读不到画面：{source}")
    old = []
    uname, uhsv = "", None
    if os.path.isfile(out_path):
        try:
            c = CafeConfig.load(out_path)
            old, uname, uhsv = c.zones, c.uniform_name, c.uniform
        except Exception:                                  # noqa: BLE001
            pass
    ed = ZoneEditor(frame, old, uname, uhsv)
    win = "setup zones  (Q = save & quit)"
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, ed.on_mouse)
    while True:
        cv2.imshow(win, ed.render())
        k = cv2.waitKey(30)
        if k != -1 and not ed.on_key(k & 0xFF):
            break
        try:
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    cv2.destroyAllWindows()
    save_zones(out_path, ed.zones, ed.uniform_name, ed.uniform if ed.uniform_name == "custom" else None,
               frame_size=(frame.shape[1], frame.shape[0]))
    cv2.imwrite(os.path.splitext(out_path)[0] + "_preview.jpg", ed.render())
    return ed.zones


# ============================================================================
# 命令行
# ============================================================================
def _cli():
    ap = argparse.ArgumentParser(description="门店运营分析：员工在岗 / 顾客座位时长 / 吧台无人提醒",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="示例：\n"
                                        "  python cafe_monitor.py setup test.mp4                  # 划吧台和座位\n"
                                        "  python cafe_monitor.py run test.mp4 --zones zones.json\n"
                                        "  python cafe_monitor.py run 0 --zones zones.json         # 电脑摄像头实时\n")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("setup", help="在画面上划出吧台（工作区）和座位，存成 zones.json")
    s1.add_argument("source", help="录像文件 / 摄像头编号 0 / 网络摄像头地址")
    s1.add_argument("-o", "--out", default="zones.json")
    s1.add_argument("--at", type=float, default=0.0, help="用录像第几秒的画面来划（默认第 0 秒）")

    s2 = sub.add_parser("run", help="分析录像或实时看摄像头")
    s2.add_argument("source", help="录像文件 / 摄像头编号 0 / 网络摄像头地址 rtsp://...")
    s2.add_argument("--zones", default="zones.json", help="setup 生成的区域文件")
    s2.add_argument("-o", "--out", default=None, help="输出文件夹（默认 output/cafe_<名字>）")
    s2.add_argument("--uniform", default=None, help=f"工服颜色：{', '.join(UNIFORM_PRESETS)}（覆盖 zones.json 里的）")
    s2.add_argument("--idle", type=float, default=None, help="员工原地不动多少秒算'长时间未走动'（默认 120）")
    s2.add_argument("--alert", type=float, default=None, help="吧台没人多少秒提醒（默认 60）")
    s2.add_argument("--seat-grace", type=float, default=None, help="座位空多久才算这桌结束（默认 30 秒）")
    s2.add_argument("--seat-min", type=float, default=None, help="坐满多久才算一桌（默认 10 秒）")
    s2.add_argument("--staff-zone", type=float, default=None, help="在吧台后面待几秒算员工（默认 4）")
    s2.add_argument("--phone", action="store_true", help="实验：标出疑似看手机的员工（准确度有限）")
    s2.add_argument("--blur-faces", action="store_true", help="输出视频给所有人脸打码")
    s2.add_argument("--fps", type=float, default=None, help="每秒分析几帧（默认 10，越低越快）")
    s2.add_argument("--model", default=None, help="yolox_nano.onnx（默认，快）/ yolox_tiny.onnx（更准，首次自动下载）")
    s2.add_argument("--imgsz", type=int, default=None, help="识别尺寸：416（默认）/ 640（远处的人更准，慢一些）")
    s2.add_argument("--start-time", default=None, help="录像开始的钟点，如 08:30（报告里显示真实时间）")
    s2.add_argument("--max-seconds", type=float, default=None, help="只分析前 N 秒")
    s2.add_argument("--show", action="store_true", help="边分析边弹窗看（摄像头时自动打开）")
    s2.add_argument("--no-video", action="store_true", help="不输出标注视频（更快）")
    a = ap.parse_args()

    if a.cmd == "setup":
        zones = setup(a.source, a.out, a.at)
        print(f"已保存 {len(zones)} 个区域到 {os.path.abspath(a.out)}")
        return

    if not os.path.isfile(a.zones):
        sys.exit(f"❌ 找不到 {a.zones}：先运行  python cafe_monitor.py setup {a.source}  划区域")
    try:
        cfg = CafeConfig.load(a.zones, idle_s=a.idle, alert_s=a.alert, seat_grace_s=a.seat_grace,
                              seat_min_s=a.seat_min, staff_zone_s=a.staff_zone, analysis_fps=a.fps,
                              model=a.model, imgsz=a.imgsz)
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        sys.exit(f"❌ zones 文件有问题：{e}")
    try:
        cfg.set_uniform(a.uniform)
    except ValueError as e:
        sys.exit(f"❌ {e}")
    cfg.phone = cfg.phone or a.phone
    cfg.blur_faces = cfg.blur_faces or a.blur_faces
    live = _is_live(a.source)
    name = "camera" if live else os.path.splitext(os.path.basename(a.source))[0]
    out = a.out or os.path.join("output", f"cafe_{name}")
    if live:
        print("实时分析中：按 q 或 Esc 结束；报告每分钟更新一次 →", os.path.abspath(out))
    last = [0.0]

    def prog(done, total, elapsed):
        if time.time() - last[0] < 0.5 or not total:
            return
        last[0] = time.time()
        sys.stderr.write(f"\r分析中 {done / total * 100:5.1f}%   ")
        sys.stderr.flush()

    try:
        res = run(a.source, cfg, out, save_video=not a.no_video, show=a.show or live, start_clock=a.start_time,
                  max_seconds=a.max_seconds, progress=None if live else prog)
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        sys.exit(f"\n❌ {e}")
    tb, st, gs = res["tables"], res["staff"], res["guests"]
    print(f"\n✅ 完成（{fmt_dur(res['duration_s'])}）")
    print(f"   桌次 {tb['sessions']}，平均每桌停留 {fmt_dur(tb['avg_stay_s'])}，同时在店最多 {gs['peak_at_once']} 位顾客")
    if st["tracks"]:
        print(f"   员工：在岗 {fmt_dur(st['at_post_s'])}，桌边服务 {fmt_dur(st['serving_s'])}（{st['table_visits']} 次），"
              f"其他区域 {fmt_dur(st['floor_s'])}，长时间未走动 {fmt_dur(st['still_s'])}")
    if st["bar_staffed_pct"] is not None:
        print(f"   吧台有人的时间 {st['bar_staffed_pct']:.0f}%，吧台无人提醒 {len(res['alerts'])} 次")
    print(f"\n打开这个看日报：{os.path.abspath(res['files']['report'])}")


if __name__ == "__main__":
    _cli()
