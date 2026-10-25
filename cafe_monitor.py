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
    lang: str = "zh"                        # 画面和日报的语言：zh 中文 / es 西班牙语 / en 英语
    font: Optional[str] = None              # 字体文件（不填自动找系统字体）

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
# 多语言（画面 + 日报）
# ============================================================================
TEXT = {
    "zh": {
        "staff": "员工", "guest": "顾客", "post": "在{z}", "serving": "服务 {t}", "floor": "走动中",
        "still": "未走动 {d}", "phone": "疑似看手机", "empty": "{z} 无人 {d}", "staffed": "{z} 有人",
        "away": "暂离", "people": "{n}人",
        "hud_guests": "顾客 {n}", "hud_tables": "在用桌 {a}/{b}", "hud_staff": "员工 {n}", "hud_post": "在岗 {n}",
        "hud_today": "今日 {n} 桌 · 平均停留 {avg} · 最多 {peak} 人",
        "alert": "{z}无人 {d} · 店内 {n} 位顾客",
        "zone_bar": "吧台", "zone_table": "{n}号桌",
        # 日报
        "title": "门店日报", "duration": "时长", "generated": "生成于",
        "c_sessions": "桌次（翻台）", "c_avg": "平均每桌停留", "c_peak": "同时在店最多顾客",
        "c_staffed": "吧台有人的时间", "c_alerts": "吧台无人提醒",
        "h_chart": "人数时间分布", "h_tables": "座位", "h_detail": "每一桌明细", "h_staff": "员工", "h_alerts": "吧台无人提醒",
        "legend": "柱子 = 每 {b} 的平均人数", "legend_bar": "；下面细条 = 吧台有人的比例（蓝：基本一直有人，黄：一半时间，红：大多没人）",
        "tip": "{t}：平均 {g:.1f} 位顾客、{s:.1f} 位员工", "tip_bar": "，吧台有人 {p:.0f}%",
        "no_data": "没有数据", "no_seats": "没有划座位区", "no_staff": "画面里没有识别到员工",
        "th_table": "桌位", "th_sessions": "桌次", "th_occupied": "累计有人", "th_usage": "使用率",
        "th_time": "时间", "th_stay": "停留", "th_maxp": "最多人数",
        "th_id": "编号", "th_seen": "出现时间", "th_post": "在岗", "th_serving": "桌边服务", "th_floor": "其他区域",
        "th_still": "长时间未走动", "th_visits": "服务次数", "th_phone": "疑似看手机",
        "th_last": "持续", "th_guests_then": "当时在店顾客",
        "mix_post": "在岗", "mix_serving": "桌边服务", "mix_floor": "其他区域",
        "mix_tail": "桌边服务 {v} 次　·　长时间未走动累计 {d}",
        "id_note": "编号是系统临时分配的：同一个员工被挡住或离开画面后再出现，可能会换一个编号，所以请看总时长，而不是按编号对应具体的人。",
        "foot": "以上数据由摄像头画面自动统计，可能有误差（遮挡、光线、人挤在一起时尤其如此），仅供门店运营参考。"
                "“长时间未走动”只表示人在原地没有移动（可能在做茶饮、看单、等机器），不代表偷懒或违规，"
                "请结合实际情况判断，不要单凭此数据评价或处罚员工。使用前请告知员工、在店内张贴监控提示。",
        "csv_seats": ["桌位", "开始", "结束", "时长(分钟)", "最多人数"],
        "csv_staff": ["员工编号", "识别依据", "首次出现", "最后出现", "在画面(分钟)", "在岗(分钟)", "桌边服务(分钟)",
                      "其他区域(分钟)", "长时间未走动(分钟)", "桌边服务次数", "疑似看手机(分钟)"],
        "csv_events": ["时间", "事件", "详情"],
        "by": {"uniform": "工服颜色", "zone": "员工区"},
        "where": {"post": "在岗", "serving": "桌边", "floor": "其他区域"},
        "ev": {"visit": "员工到桌边服务", "still_start": "员工长时间未走动（开始）", "still_end": "员工长时间未走动（结束）",
               "alert_start": "提醒：吧台无人（开始）", "alert_end": "提醒：吧台无人（结束）"},
    },
    "es": {
        "staff": "PERSONAL", "guest": "CLIENTE", "post": "EN {z}", "serving": "ATENDIENDO {t}", "floor": "EN SALA",
        "still": "QUIETO {d}", "phone": "¿MÓVIL?", "empty": "{z} VACÍA {d}", "staffed": "{z} ATENDIDA",
        "away": "ausente", "people": "{n} pers.",
        "hud_guests": "CLIENTES {n}", "hud_tables": "MESAS {a}/{b}", "hud_staff": "PERSONAL {n}", "hud_post": "EN PUESTO {n}",
        "hud_today": "HOY {n} mesas · media {avg} · máx. {peak}",
        "alert": "{z} SIN PERSONAL {d} · {n} CLIENTES EN EL LOCAL",
        "zone_bar": "BARRA", "zone_table": "MESA {n}",
        "title": "Informe diario del local", "duration": "Duración", "generated": "Generado",
        "c_sessions": "Mesas ocupadas (rotación)", "c_avg": "Estancia media por mesa", "c_peak": "Máx. clientes a la vez",
        "c_staffed": "Tiempo con barra atendida", "c_alerts": "Avisos de barra vacía",
        "h_chart": "Personas a lo largo del tiempo", "h_tables": "Mesas", "h_detail": "Detalle por mesa", "h_staff": "Personal",
        "h_alerts": "Avisos de barra vacía",
        "legend": "barras = media de personas cada {b}",
        "legend_bar": "; franja inferior = barra atendida (azul: casi siempre, amarillo: la mitad, rojo: casi nunca)",
        "tip": "{t}: media {g:.1f} clientes, {s:.1f} empleados", "tip_bar": ", barra atendida {p:.0f}%",
        "no_data": "Sin datos", "no_seats": "No hay mesas definidas", "no_staff": "No se ha detectado personal en la imagen",
        "th_table": "Mesa", "th_sessions": "Ocupaciones", "th_occupied": "Tiempo ocupada", "th_usage": "Uso",
        "th_time": "Horario", "th_stay": "Estancia", "th_maxp": "Máx. personas",
        "th_id": "N.º", "th_seen": "Visto", "th_post": "En puesto", "th_serving": "En mesas", "th_floor": "Otras zonas",
        "th_still": "Sin moverse", "th_visits": "Visitas a mesas", "th_phone": "¿Móvil?",
        "th_last": "Duración", "th_guests_then": "Clientes en el local",
        "mix_post": "En puesto", "mix_serving": "Atendiendo mesas", "mix_floor": "Otras zonas",
        "mix_tail": "{v} visitas a mesas · sin moverse en total {d}",
        "id_note": "Los números son temporales: si un empleado queda tapado o sale de la imagen, al volver puede recibir otro número. "
                   "Fíjese en los tiempos totales, no en un número concreto.",
        "foot": "Datos calculados automáticamente a partir de la cámara; pueden contener errores (oclusiones, luz, grupos de personas). "
                "Solo como referencia operativa. «Sin moverse» indica únicamente que la persona no se ha desplazado "
                "(puede estar preparando bebidas o esperando una máquina); no significa falta de trabajo ni incumplimiento. "
                "No utilice estos datos por sí solos para evaluar o sancionar a nadie. Antes de usarlo informe por escrito a los "
                "trabajadores y coloque el cartel de zona videovigilada; conserve las grabaciones un máximo de 1 mes.",
        "csv_seats": ["Mesa", "Inicio", "Fin", "Duración (min)", "Máx. personas"],
        "csv_staff": ["N.º", "Detectado por", "Primera vez", "Última vez", "Visible (min)", "En puesto (min)", "En mesas (min)",
                      "Otras zonas (min)", "Sin moverse (min)", "Visitas a mesas", "¿Móvil? (min)"],
        "csv_events": ["Hora", "Evento", "Detalle"],
        "by": {"uniform": "uniforme", "zone": "zona de personal"},
        "where": {"post": "en puesto", "serving": "en mesa", "floor": "otras zonas"},
        "ev": {"visit": "Empleado atiende mesa", "still_start": "Empleado sin moverse (inicio)",
               "still_end": "Empleado sin moverse (fin)", "alert_start": "Aviso: barra vacía (inicio)",
               "alert_end": "Aviso: barra vacía (fin)"},
    },
    "en": {
        "staff": "STAFF", "guest": "GUEST", "post": "AT {z}", "serving": "SERVING {t}", "floor": "FLOOR",
        "still": "STILL {d}", "phone": "PHONE?", "empty": "{z} EMPTY {d}", "staffed": "{z} STAFFED",
        "away": "away", "people": "x{n}",
        "hud_guests": "GUESTS {n}", "hud_tables": "TABLES {a}/{b}", "hud_staff": "STAFF {n}", "hud_post": "AT POST {n}",
        "hud_today": "TODAY {n} tables · avg stay {avg} · peak {peak}",
        "alert": "{z} EMPTY {d} · {n} GUESTS IN STORE",
        "zone_bar": "BAR", "zone_table": "T{n}",
        "title": "Store daily report", "duration": "Duration", "generated": "Generated",
        "c_sessions": "Table sessions", "c_avg": "Avg stay per table", "c_peak": "Peak guests at once",
        "c_staffed": "Bar staffed time", "c_alerts": "Bar-empty alerts",
        "h_chart": "People over time", "h_tables": "Tables", "h_detail": "Table sessions", "h_staff": "Staff",
        "h_alerts": "Bar-empty alerts",
        "legend": "bars = average people per {b}", "legend_bar": "; thin strip = bar staffed share (blue: mostly, yellow: half, red: rarely)",
        "tip": "{t}: avg {g:.1f} guests, {s:.1f} staff", "tip_bar": ", bar staffed {p:.0f}%",
        "no_data": "No data", "no_seats": "No table zones defined", "no_staff": "No staff detected",
        "th_table": "Table", "th_sessions": "Sessions", "th_occupied": "Occupied", "th_usage": "Usage",
        "th_time": "Time", "th_stay": "Stay", "th_maxp": "Max people",
        "th_id": "ID", "th_seen": "Seen", "th_post": "At post", "th_serving": "At tables", "th_floor": "Elsewhere",
        "th_still": "Still", "th_visits": "Table visits", "th_phone": "Phone?",
        "th_last": "Duration", "th_guests_then": "Guests in store",
        "mix_post": "At post", "mix_serving": "At tables", "mix_floor": "Elsewhere",
        "mix_tail": "{v} table visits · still in total {d}",
        "id_note": "IDs are temporary: the same person may get a new ID after being hidden or leaving the frame. Look at totals.",
        "foot": "Generated automatically from camera images and may contain errors. For operational reference only. "
                "'Still' only means the person did not move; it does not mean idleness or misconduct. "
                "Do not evaluate or discipline anyone based on this data alone. Inform staff and display camera signage before use.",
        "csv_seats": ["Table", "Start", "End", "Minutes", "Max people"],
        "csv_staff": ["ID", "Detected by", "First seen", "Last seen", "Visible (min)", "At post (min)", "At tables (min)",
                      "Elsewhere (min)", "Still (min)", "Table visits", "Phone? (min)"],
        "csv_events": ["Time", "Event", "Details"],
        "by": {"uniform": "uniform", "zone": "staff zone"},
        "where": {"post": "at post", "serving": "at table", "floor": "elsewhere"},
        "ev": {"visit": "Staff visits table", "still_start": "Staff still (start)", "still_end": "Staff still (end)",
               "alert_start": "Alert: bar empty (start)", "alert_end": "Alert: bar empty (end)"},
    },
}

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc", r"C:\Windows\Fonts\arial.ttf",
    "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc", "/Library/Fonts/Arial Unicode.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


class TextDraw:
    """用 Pillow + 系统字体画文字（中文、西班牙语重音都能显示）。没有 Pillow / 字体时退回 OpenCV（只能显示英文）。"""

    def __init__(self, font_path: Optional[str] = None, lang: str = "zh"):
        self.ok = False
        self._fonts = {}
        try:
            from PIL import Image, ImageDraw, ImageFont          # noqa: F401
            self._Image, self._ImageDraw, self._ImageFont = Image, ImageDraw, ImageFont
        except ImportError:
            sys.stderr.write("提示：没装 Pillow，画面文字只能显示英文。安装：pip install pillow\n")
            return
        cands = ([font_path] if font_path else []) + FONT_CANDIDATES
        if lang != "zh":       # 西语/英语优先用不带中文的常规字体也可以，这里统一用支持最全的
            pass
        for c in cands:
            if c and os.path.isfile(c):
                try:
                    ImageFont.truetype(c, 20)
                    self.path = c
                    self.ok = True
                    break
                except OSError:
                    continue
        if not self.ok:
            sys.stderr.write("提示：没找到中文字体，画面文字只能显示英文（可用 --font 指定字体文件）\n")

    def font(self, px: int):
        px = max(8, int(px))
        f = self._fonts.get(px)
        if f is None:
            f = self._fonts[px] = self._ImageFont.truetype(self.path, px)
        return f

    def size(self, text: str, px: int) -> Tuple[int, int]:
        x0, y0, x1, y1 = self.font(px).getbbox(text)
        return x1 - x0, y1 - y0

    def render(self, img: np.ndarray, ops: list) -> np.ndarray:
        """ops: ("label", text, x, y, color_bgr, px, above) / ("text", text, x, y, color_bgr, px) / ("box", x0,y0,x1,y1,color_bgr)"""
        rgb = self._Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        d = self._ImageDraw.Draw(rgb)
        W, H = rgb.size
        for op in ops:
            if op[0] == "box":
                _, x0, y0, x1, y1, col = op
                d.rectangle([x0, y0, x1, y1], fill=tuple(int(c) for c in col[::-1]))
            elif op[0] == "text":
                _, text, x, y, col, px = op
                f = self.font(px)
                bx = f.getbbox(text)
                d.text((x - bx[0], y - bx[1]), text, font=f, fill=tuple(int(c) for c in col[::-1]))
            else:
                _, text, x, y, col, px, above = op
                f = self.font(px)
                bx = f.getbbox(text)
                tw, th = bx[2] - bx[0], bx[3] - bx[1]
                pad = max(2, px // 5)
                bw, bh = tw + 2 * pad, th + 2 * pad
                x0 = int(min(max(0, x), W - bw))
                y0 = int(y - bh if above else y)
                if y0 < 0:
                    y0 = int(y)
                y0 = int(min(max(0, y0), H - bh))
                d.rectangle([x0, y0, x0 + bw, y0 + bh], fill=tuple(int(c) for c in col[::-1]))
                lum = 0.114 * col[0] + 0.587 * col[1] + 0.299 * col[2]
                d.text((x0 + pad - bx[0], y0 + pad - bx[1]), text, font=f,
                       fill=(0, 0, 0) if lum > 150 else (255, 255, 255))
        return cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR)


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
        if cfg.lang not in TEXT:
            raise ValueError(f"语言只支持：{', '.join(TEXT)}")
        self.T = TEXT[cfg.lang]                       # 日报用的语言
        self.td = TextDraw(cfg.font, cfg.lang)
        self.TV = self.T if (self.td.ok or cfg.lang == "en") else TEXT["en"]   # 画面用的语言（没字体时退回英文）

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
        if self.frames == 1 and max(self.pipe.ow, self.pipe.oh) < 1280:
            # 小画面（比如 640×360）输出时放大到 1280 宽，标签才看得清
            k = 1280 / max(self.pipe.ow, self.pipe.oh)
            self.pipe.ow, self.pipe.oh = mt._even(self.pipe.ow * k), mt._even(self.pipe.oh * k)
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
            # 吧台只看脚的位置：在吧台前排队点单的顾客，脚在台面外面，不会被当成员工
            work = self._zone_of([foot], self.work)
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
            self._event("visit", p._visit_since, staff_id=p.id, table=seat)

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
            self._event("still_start", p.still_since, staff_id=p.id, where=p.status)
        elif still:
            p.t_still += dts
        elif p.still:
            p.still_end = t
            self._event("still_end", t, staff_id=p.id, duration_s=round(t - (p.still_since or t), 1))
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
            self._event("alert_start", self.bar_empty_since, guests=guests)
        if self.alert_on and guests > 0:
            self._alert_guests = max(getattr(self, "_alert_guests", 0), guests)

    def _end_alert(self, t: float):
        self.alert_on = False
        start = self.bar_empty_since if self.bar_empty_since is not None else t
        self.alerts.append({"start": self.clock(start), "end": self.clock(t), "start_t": round(start, 1),
                            "end_t": round(t, 1), "duration_s": round(t - start, 1),
                            "max_guests": getattr(self, "_alert_guests", 0)})
        self._alert_guests = 0
        self._event("alert_end", t, duration_s=round(t - start, 1))

    def finish(self):
        """视频结束：把还没结束的座位/提醒收尾。"""
        for s in self.seats.values():
            if s.active:
                self._close_seat(s)
        if self.alert_on:
            self._end_alert(self.t)

    # ------------------------------------------------------------------- draw
    def zname(self, name: str, T: Optional[dict] = None) -> str:
        """默认区域名 BAR / T1 显示成当前语言：吧台 / 1号桌、BARRA / MESA 1。自己起的名字原样显示。"""
        import re
        T = T or self.T
        m = re.fullmatch(r"BAR(\d*)", name)
        if m:
            return T["zone_bar"] + (m.group(1) or "")
        m = re.fullmatch(r"T(\d+)", name)
        if m:
            return T["zone_table"].format(n=m.group(1))
        return name

    def _measure(self, text: str, px: int) -> Tuple[int, int]:
        if self.td.ok:
            return self.td.size(text, px)
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, px / 24, max(1, px // 14))
        return w, h

    def draw(self, frame: np.ndarray) -> np.ndarray:
        cfg, pipe, V = self.cfg, self.pipe, self.TV
        out = cv2.resize(frame, (pipe.ow, pipe.oh), interpolation=cv2.INTER_AREA) \
            if (frame.shape[1], frame.shape[0]) != (pipe.ow, pipe.oh) else frame.copy()
        f = pipe.ow / pipe.orig_size[0]
        lo = max(pipe.ow, pipe.oh)
        th = max(1, int(round(lo / 700)))
        aa = cv2.LINE_AA
        px_lab, px_zone, px_hud, px_ban = (max(12, int(lo / 80)), max(12, int(lo / 85)),
                                           max(13, int(lo / 62)), max(14, int(lo / 50)))
        ops: list = []
        zn = lambda n: self.zname(n, V)
        if cfg.blur_faces:
            blur_heads(out, [o["box"] for o in self.objs], f)

        # 区域
        overlay = out.copy()
        for z in self.work:
            cv2.fillPoly(overlay, [(np.array(z.points) * f).astype(np.int32)], C_STAFF)
        for st in self.seats.values():
            if st.active:
                cv2.fillPoly(overlay, [(np.array(st.zone.points) * f).astype(np.int32)], self._seat_color(st))
        out = cv2.addWeighted(overlay, 0.18, out, 0.82, 0)
        bar_empty = not any(o["_person"].status == "post" for o in self.objs)
        for z in self.work:
            pts = (np.array(z.points) * f).astype(np.int32)
            cv2.polylines(out, [pts], True, C_STAFF, th + 1, aa)
            if bar_empty and self.bar_empty_since is not None:
                txt = V["empty"].format(z=zn(z.name), d=fmt_dur(self.t - self.bar_empty_since))
                col = C_ALERT if self.alert_on else C_WARN
            else:
                txt, col = V["staffed"].format(z=zn(z.name)), C_STAFF
            p0 = pts.min(0)
            ops.append(("label", txt, int(p0[0]), int(p0[1]), col, px_zone, True))
        for st in self.seats.values():
            pts = (np.array(st.zone.points) * f).astype(np.int32)
            p0 = pts.min(0)
            if st.active:
                col = self._seat_color(st)
                cv2.polylines(out, [pts], True, col, th + 1, aa)
                txt = f"{zn(st.zone.name)}  {fmt_dur(self.t - st.start)}  " + \
                      (V["people"].format(n=st.people) if st.people else V["away"])
                ops.append(("label", txt, int(p0[0]), int(p0[1]), col, px_zone, True))
            else:
                cv2.polylines(out, [pts], True, (200, 200, 200), th, aa)
                ops.append(("label", zn(st.zone.name), int(p0[0]), int(p0[1]), (200, 200, 200), int(px_zone * 0.9), True))

        # 左上角面板（先画底板，文字最后统一画）
        guests = sum(1 for o in self.objs if o["_person"].role == "guest")
        staff = [o for o in self.objs if o["_person"].role == "staff"]
        sessions = self.all_sessions()
        avg = (sum(x["duration_s"] for x in sessions) / len(sessions)) if sessions else 0
        l2 = V["hud_guests"].format(n=guests)
        if self.seats:
            l2 += "    " + V["hud_tables"].format(a=sum(1 for x in self.seats.values() if x.active), b=len(self.seats))
        l3 = V["hud_staff"].format(n=len(staff))
        if self.work:
            l3 += "    " + V["hud_post"].format(n=sum(1 for o in staff if o["_person"].status == "post"))
        lines = [self.clock(self.t), l2, l3,
                 V["hud_today"].format(n=len(sessions), avg=fmt_dur(avg), peak=self.peak_guests)]
        sizes = [self._measure(x, px_hud) for x in lines]
        lh = int(max(h for _, h in sizes) * 1.65)
        pad = lh // 2
        bw, bh = max(w for w, _ in sizes) + 2 * pad, lh * len(lines) + pad
        x0, y0 = pad, pad
        roi = out[y0:y0 + bh, x0:x0 + bw]
        if roi.size:
            out[y0:y0 + bh, x0:x0 + bw] = cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0)
        for i, x in enumerate(lines):
            ops.append(("text", x, x0 + pad, y0 + pad // 2 + lh * i + (lh - sizes[i][1]) // 2,
                        (80, 255, 120) if i == 0 else (255, 255, 255), px_hud))

        # 人
        compact = len(self.objs) > 15
        for o in self.objs:
            p: Person = o["_person"]
            x1, y1, x2, y2 = (int(round(v * f)) for v in o["box"])
            if p.role == "staff":
                col = C_STAFF
                stt = {"post": V["post"].format(z=zn(o["_work"].name) if o["_work"] else ""),
                       "serving": V["serving"].format(t=zn(o["_seat"].name) if o["_seat"] else ""),
                       "floor": V["floor"]}[p.status]
                txt = f"{V['staff']} #{p.id}  {stt}"
                if p.still:
                    txt += "  " + V["still"].format(d=fmt_dur(self.t - (p.still_since or self.t)))
                if p.phone:
                    txt += "  " + V["phone"]
                lab_col = C_ALERT if (p.still or p.phone) else col
            elif p.role == "guest":
                col = lab_col = C_GUEST
                txt = f"{V['guest']} #{p.id}  {fmt_dur(self.t - p.first_t)}"
            else:
                col = lab_col = C_UNKNOWN
                txt = f"#{p.id}"
            if compact:
                txt = f"#{p.id}"
            cv2.rectangle(out, (x1, y1), (x2, y2), col, th + 1, aa)
            ops.append(("label", txt, x1, y1, lab_col, int(px_lab * (0.8 if compact else 1)), True))

        # 提醒横幅
        if self.alert_on:
            msg = V["alert"].format(z=zn(self.work[0].name) if self.work else "", d=fmt_dur(self.t - self.bar_empty_since),
                                    n=guests)
            tw, tht = self._measure(msg, px_ban)
            bx0 = max(0, (out.shape[1] - tw) // 2 - 14)
            ops.append(("box", bx0, 8, bx0 + tw + 28, 8 + tht + 22, C_ALERT))
            ops.append(("text", msg, bx0 + 14, 8 + 11, (255, 255, 255), px_ban))

        if self.td.ok:
            return self.td.render(out, ops)
        for op in ops:                                     # 没有 Pillow：用 OpenCV 画（英文）
            if op[0] == "label":
                _, txt, x, y, col, px, above = op
                mt._put_label(out, txt, (x, y), col, px / 24, max(1, px // 14), above=above)
            elif op[0] == "text":
                _, txt, x, y, col, px = op
                h = self._measure(txt, px)[1]
                cv2.putText(out, txt, (x, y + h), cv2.FONT_HERSHEY_SIMPLEX, px / 24, col, max(1, px // 14), aa)
            else:
                _, a, b, c, d, col = op
                cv2.rectangle(out, (a, b), (c, d), col, -1)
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
        T = self.T
        s = self.summary()
        for e in s["events"]:
            e["event_text"] = T["ev"].get(e["event"], e["event"])
        s = {"meta": meta, **s, "settings": self._settings()}
        files = {}
        files["summary"] = os.path.join(out_dir, "summary.json")
        with open(files["summary"], "w", encoding="utf-8") as fh:
            json.dump(s, fh, ensure_ascii=False, indent=2)
        files["seats"] = os.path.join(out_dir, "seats.csv")
        with open(files["seats"], "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(T["csv_seats"])
            for x in s["tables"]["list"]:
                w.writerow([self.zname(x["table"]), x["start"], x["end"], round(x["duration_s"] / 60, 1), x["max_people"]])
        files["staff"] = os.path.join(out_dir, "staff.csv")
        with open(files["staff"], "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(T["csv_staff"] if self.cfg.phone else T["csv_staff"][:-1])
            for x in s["staff"]["tracks"]:
                w.writerow([x["id"], T["by"].get(x["role_by"], ""), x["first_seen"], x["last_seen"]]
                           + [round(x[k] / 60, 1) for k in ("visible_s", "at_post_s", "serving_s", "floor_s", "still_s")]
                           + [x["table_visits"]] + ([round(x["phone_s"] / 60, 1)] if self.cfg.phone else []))
        files["events"] = os.path.join(out_dir, "events.csv")
        with open(files["events"], "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(T["csv_events"])
            for e in s["events"]:
                extra = {k: v for k, v in e.items() if k not in ("time", "t", "event", "event_text")}
                if "where" in extra:
                    extra["where"] = T["where"].get(extra["where"], extra["where"])
                if "table" in extra:
                    extra["table"] = self.zname(extra["table"])
                w.writerow([e["time"], e["event_text"], json.dumps(extra, ensure_ascii=False) if extra else ""])
        files["report"] = os.path.join(out_dir, "report.html")
        with open(files["report"], "w", encoding="utf-8") as fh:
            fh.write(self._html(s))
        return files

    def _settings(self) -> dict:
        c = self.cfg
        return {"zones": [z.to_dict() for z in c.zones], "uniform": c.uniform_name or None,
                "staff_zone_s": c.staff_zone_s, "idle_s": c.idle_s, "alert_s": c.alert_s,
                "seat_grace_s": c.seat_grace_s, "seat_min_s": c.seat_min_s, "phone": c.phone,
                "blur_faces": c.blur_faces, "model": c.model, "lang": c.lang}

    def _html(self, s: dict) -> str:
        e = html.escape
        T = self.T
        meta = s["meta"]
        st, tb, gs = s["staff"], s["tables"], s["guests"]
        dur = max(s["duration_s"], 1e-6)
        sep = "　" if self.cfg.lang == "zh" else "  "

        def card(v, label):
            return f'<div class="card"><b>{e(str(v))}</b><span>{e(label)}</span></div>'

        cards = [card(tb["sessions"], T["c_sessions"]), card(fmt_dur(tb["avg_stay_s"]), T["c_avg"]),
                 card(gs["peak_at_once"], T["c_peak"])]
        if st["bar_staffed_pct"] is not None:
            cards.append(card(f"{st['bar_staffed_pct']:.0f}%", T["c_staffed"]))
        cards.append(card(len(s["alerts"]), T["c_alerts"]))

        # 时间轴：按时间分段的平均人数 + 吧台有人比例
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
                tip = T["tip"].format(t=self.clock(i * bsz), g=avg, s=avs) + \
                    (T["tip_bar"].format(p=staffed * 100) if self.work else "")
                for k, (v, col) in enumerate(((avg, "var(--guest)"), (avs, "var(--staff)"))):
                    hgt = (H - 30) * v / mx
                    if hgt > 0:
                        rects.append(f'<rect x="{i * bw + gap + k * half:.1f}" y="{H - 20 - hgt:.1f}" '
                                     f'width="{max(half - 1, 1):.1f}" height="{hgt:.1f}" rx="2" fill="{col}">'
                                     f'<title>{e(tip)}</title></rect>')
                if self.work:
                    c2 = "var(--staff)" if staffed >= 0.8 else ("var(--warn)" if staffed >= 0.4 else "var(--alert)")
                    rects.append(f'<rect x="{i * bw + 2:.1f}" y="{H - 12}" width="{bw - 4:.1f}" height="6" rx="2" fill="{c2}"/>')
                if n <= 12 or i % max(1, n // 8) == 0:
                    rects.append(f'<text x="{i * bw + bw / 2:.1f}" y="{H + 6}" text-anchor="middle">{e(self.clock(i * bsz))}</text>')
            bars = (f'<svg viewBox="0 -4 {W} {H + 14}" class="chart" role="img" aria-label="{e(T["h_chart"])}">{"".join(rects)}</svg>'
                    f'<p class="note"><span class="dot" style="background:var(--guest)"></span>{e(T["guest"].capitalize() if self.cfg.lang != "zh" else T["guest"])}{sep}'
                    f'<span class="dot" style="background:var(--staff)"></span>{e(T["staff"].capitalize() if self.cfg.lang != "zh" else T["staff"])}{sep}'
                    f'{e(T["legend"].format(b=fmt_dur(bsz)))}' + (e(T["legend_bar"]) if self.work else '') + '</p>')

        zn = self.zname
        rows_t = "".join(f"<tr><td>{e(zn(x['table']))}</td><td>{x['sessions']}</td><td>{fmt_dur(x['occupied_s'])}</td>"
                         f"<td>{x['occupied_pct']:.0f}%</td></tr>" for x in tb["per_table"])
        rows_s = "".join(f"<tr><td>{e(zn(x['table']))}</td><td>{e(x['start'])} – {e(x['end'])}</td>"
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
            parts = [(T["mix_post"], st["at_post_s"], "var(--staff)"), (T["mix_serving"], st["serving_s"], "var(--guest)"),
                     (T["mix_floor"], st["floor_s"], "var(--muted)")]
            mix = '<div class="mix">' + "".join(
                f'<i style="width:{100 * v / staff_total:.1f}%;background:{c}" title="{e(k)} {fmt_dur(v)}"></i>'
                for k, v, c in parts if v > 0) + '</div><p class="note">' + sep.join(
                f'<span class="dot" style="background:{c}"></span>{e(k)} {fmt_dur(v)} ({100 * v / staff_total:.0f}%)'
                for k, v, c in parts) + sep + "·" + sep + e(T["mix_tail"].format(v=st["table_visits"], d=fmt_dur(st["still_s"]))) + '</p>'
        th = lambda k: f"<th>{e(T[k])}</th>"
        phone_th = th("th_phone") if self.cfg.phone else ""
        when = meta.get("generated", "")
        src = os.path.basename(str(meta.get("source", ""))) or str(meta.get("source", ""))
        lang_attr = {"zh": "zh-CN", "es": "es", "en": "en"}[self.cfg.lang]
        empty = lambda k: f'<p class="empty">{e(T[k])}</p>'
        return f"""<!doctype html><html lang="{lang_attr}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(T["title"])}</title>
<style>
:root{{--bg:#f7f6f3;--card:#fff;--fg:#1f1f1c;--mut:#6d6b66;--line:#e6e4df;--staff:#1f87eb;--guest:#3cbe46;--warn:#f0b400;--alert:#e2443a;--muted:#b9b6ae}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#151513;--card:#1f1f1d;--fg:#ecebe6;--mut:#a3a19a;--line:#30302c;--muted:#5d5b55}}}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif}}
main{{max-width:880px;margin:0 auto;padding:28px 16px 60px}}h1{{font-size:24px;margin:0}}h2{{font-size:17px;margin:30px 0 10px}}
.sub{{color:var(--mut);margin:4px 0 18px}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}}.card b{{display:block;font-size:26px;font-variant-numeric:tabular-nums}}.card span{{color:var(--mut);font-size:13px}}
.box{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}}th{{color:var(--mut);font-weight:500}}
.chart{{width:100%;height:auto}}.chart text{{font-size:10px;fill:var(--mut)}}.note{{color:var(--mut);font-size:13px;margin:8px 0 0}}
.mix{{display:flex;height:16px;border-radius:8px;overflow:hidden;background:var(--line)}}.dot{{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}}
.foot{{color:var(--mut);font-size:12px;margin-top:34px;border-top:1px solid var(--line);padding-top:12px}}.empty{{color:var(--mut)}}
</style></head><body><main>
<h1>{e(T["title"])}</h1>
<p class="sub">{e(src)} · {e(T["duration"])} {fmt_dur(s["duration_s"])} · {e(T["generated"])} {e(when)}</p>
<div class="cards">{"".join(cards)}</div>
<h2>{e(T["h_chart"])}</h2><div class="box">{bars or empty("no_data")}</div>
<h2>{e(T["h_tables"])}</h2><div class="box">{('<table><tr>' + th("th_table") + th("th_sessions") + th("th_occupied") + th("th_usage") + '</tr>' + rows_t + '</table>') if rows_t else empty("no_seats")}</div>
{('<h2>' + e(T["h_detail"]) + '</h2><div class="box"><table><tr>' + th("th_table") + th("th_time") + th("th_stay") + th("th_maxp") + '</tr>' + rows_s + '</table></div>') if rows_s else ''}
<h2>{e(T["h_staff"])}</h2><div class="box">{mix or empty("no_staff")}
{('<table style="margin-top:14px"><tr>' + th("th_id") + th("th_seen") + th("th_post") + th("th_serving") + th("th_floor") + th("th_still") + th("th_visits") + phone_th + '</tr>' + rows_staff + '</table>') if rows_staff else ''}
<p class="note">{e(T["id_note"])}</p></div>
{('<h2>' + e(T["h_alerts"]) + '</h2><div class="box"><table><tr>' + th("th_time") + th("th_last") + th("th_guests_then") + '</tr>' + rows_alert + '</table></div>') if rows_alert else ''}
<p class="foot">{e(T["foot"])}</p>
</main></body></html>"""


# ============================================================================
# 准确率检查：人工记录 vs 系统结果（试点实验用）
# ============================================================================
TRUTH_HEADER = ["桌位", "入座时间", "离开时间", "人数", "备注"]
TRUTH_EXAMPLE = [
    ["1号桌", "0:05:10", "0:42:30", "2", "示例：照着录像填，填完把这两行示例删掉"],
    ["吧台无人", "0:15:00", "0:16:20", "", "示例：吧台没有员工的时间段也可以记（桌位写“吧台无人”）"],
]


def make_truth_template(path: str):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(TRUTH_HEADER)
        w.writerows(TRUTH_EXAMPLE)
    return path


def _parse_time(v: str) -> Optional[float]:
    v = (v or "").strip().replace("：", ":")
    if not v:
        return None
    parts = v.split(":")
    try:
        nums = [float(x) for x in parts]
    except ValueError:
        return None
    if len(nums) == 3:
        return nums[0] * 3600 + nums[1] * 60 + nums[2]
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0]


def _read_csv_any(path: str) -> List[List[str]]:
    for enc in ("utf-8-sig", "gbk", "latin-1"):          # Excel 在中文 Windows 上另存的 CSV 是 GBK
        try:
            with open(path, newline="", encoding=enc) as fh:
                return [r for r in csv.reader(fh)]
        except UnicodeDecodeError:
            continue
    raise ValueError(f"读不了 {path}")


def _norm_table(name: str, zones: List[str]) -> Optional[str]:
    import re
    n = (name or "").strip()
    if not n:
        return None
    low = n.lower()
    if any(k in low for k in ("吧台无人", "bar empty", "barra vac", "barra sin")):
        return "__BAR_EMPTY__"
    if n in zones:
        return n
    m = re.search(r"\d+", n)
    if m and f"T{int(m.group())}" in zones:
        return f"T{int(m.group())}"
    for z in zones:
        if z.lower() == low:
            return z
    return None


def check_accuracy(out_dir: str, truth_path: str, clock: bool = False) -> dict:
    """把人工记录（每桌入座/离开时间、吧台无人时间段）和系统结果对比，算识别率和时长误差。
    clock=False：表里填的是录像播放器上的时间（从 0 开始）；clock=True：填的是画面上的钟点（需分析时用 --start-time）。"""
    with open(os.path.join(out_dir, "summary.json"), encoding="utf-8") as fh:
        S = json.load(fh)
    zones = [z["name"] for z in S["settings"]["zones"] if z["type"] == "seat"]
    off = 0.0
    if clock:
        sc = S["meta"].get("start_clock")
        if not sc:
            raise ValueError("用钟点对比需要分析时加 --start-time（例如 --start-time 14:00）")
        hh, mm = (int(x) for x in sc.split(":")[:2])
        off = hh * 3600 + mm * 60
    rows = _read_csv_any(truth_path)
    truth: Dict[str, List[Tuple[float, float]]] = {}
    bar_empty: List[Tuple[float, float]] = []
    skipped = []
    for i, r in enumerate(rows[1:], start=2):
        r = (r + [""] * 5)[:5]
        if not any(x.strip() for x in r) or "示例" in r[4]:
            continue
        tname = _norm_table(r[0], zones)
        a, b = _parse_time(r[1]), _parse_time(r[2])
        if tname is None or a is None or b is None or b <= a:
            skipped.append(i)
            continue
        a, b = a - off, b - off
        if tname == "__BAR_EMPTY__":
            bar_empty.append((a, b))
        else:
            truth.setdefault(tname, []).append((a, b))
    sysd: Dict[str, List[Tuple[float, float]]] = {}
    for x in S["tables"]["list"]:
        sysd.setdefault(x["table"], []).append((x["start_t"], x["end_t"]))

    def ov(p, q):
        return max(0.0, min(p[1], q[1]) - max(p[0], q[0]))

    lang = S["meta"].get("lang", "zh") if S["meta"].get("lang") in TEXT else "zh"

    def disp(n):
        import re
        m = re.fullmatch(r"T(\d+)", n)
        return TEXT[lang]["zone_table"].format(n=m.group(1)) if m else n

    pairs, miss, extra = [], [], []
    for tname in sorted(set(truth) | set(sysd)):
        T_, Y = truth.get(tname, []), list(sysd.get(tname, []))
        used = set()
        for tr in T_:
            best, bi = 0.0, None
            for j, sy in enumerate(Y):
                if j in used:
                    continue
                o = ov(tr, sy)
                if o > best:
                    best, bi = o, j
            if bi is not None and best >= 0.3 * min(tr[1] - tr[0], Y[bi][1] - Y[bi][0]):
                used.add(bi)
                pairs.append((tname, tr, Y[bi]))
            else:
                miss.append((tname, tr))
        extra += [(tname, Y[j]) for j in range(len(Y)) if j not in used]
    n_truth = sum(len(v) for v in truth.values())
    n_sys = sum(len(v) for v in sysd.values())
    dur_err = [abs((sy[1] - sy[0]) - (tr[1] - tr[0])) for _, tr, sy in pairs]
    rel_err = [abs((sy[1] - sy[0]) - (tr[1] - tr[0])) / max(tr[1] - tr[0], 1.0) for _, tr, sy in pairs]
    res = {
        "tables": {"truth_sessions": n_truth, "system_sessions": n_sys, "matched": len(pairs),
                   "recall_pct": round(100 * len(pairs) / n_truth, 1) if n_truth else None,
                   "precision_pct": round(100 * len(pairs) / n_sys, 1) if n_sys else None,
                   "stay_abs_error_s": round(sum(dur_err) / len(dur_err), 1) if dur_err else None,
                   "stay_rel_error_pct": round(100 * sum(rel_err) / len(rel_err), 1) if rel_err else None,
                   "start_abs_error_s": round(sum(abs(sy[0] - tr[0]) for _, tr, sy in pairs) / len(pairs), 1) if pairs else None,
                   "end_abs_error_s": round(sum(abs(sy[1] - tr[1]) for _, tr, sy in pairs) / len(pairs), 1) if pairs else None},
        "skipped_rows": skipped,
    }
    if bar_empty and S["settings"]["zones"] and any(z["type"] == "work" for z in S["settings"]["zones"]):
        tl = S["timeline"]
        agree = sum(1 for x in tl if (x["staff_at_post"] == 0) == any(a <= x["t"] <= b for a, b in bar_empty))
        res["bar"] = {"truth_empty_s": round(sum(b - a for a, b in bar_empty), 1),
                      "system_empty_s": round(sum(1 for x in tl if x["staff_at_post"] == 0) * 1.0, 1),
                      "agreement_pct": round(100 * agree / max(1, len(tl)), 1)}
    with open(os.path.join(out_dir, "accuracy.csv"), "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["桌位", "结果", "人工 入座", "人工 离开", "人工 停留(秒)", "系统 入座", "系统 离开", "系统 停留(秒)", "停留误差(秒)"])
        for tname, tr, sy in pairs:
            w.writerow([disp(tname), "对上", fmt_dur(tr[0]), fmt_dur(tr[1]), round(tr[1] - tr[0]), fmt_dur(sy[0]), fmt_dur(sy[1]),
                        round(sy[1] - sy[0]), round((sy[1] - sy[0]) - (tr[1] - tr[0]))])
        for tname, tr in miss:
            w.writerow([disp(tname), "系统漏了", fmt_dur(tr[0]), fmt_dur(tr[1]), round(tr[1] - tr[0]), "", "", "", ""])
        for tname, sy in extra:
            w.writerow([disp(tname), "系统多报", "", "", "", fmt_dur(sy[0]), fmt_dur(sy[1]), round(sy[1] - sy[0]), ""])
    with open(os.path.join(out_dir, "accuracy.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    return res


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
    meta = {"source": str(source), "fps": round(fps, 2), "analysis_fps": round(eff_fps, 2), "version": __version__,
            "lang": cfg.lang}
    if start_clock:
        meta["start_clock"] = start_clock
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
    s2.add_argument("--lang", choices=sorted(TEXT), default=None, help="画面和日报的语言：zh 中文（默认）/ es 西班牙语 / en 英语")
    s2.add_argument("--font", default=None, help="字体文件路径（一般不用填，会自动找系统字体）")
    s3 = sub.add_parser("check", help="试点实验：把人工记录和系统结果对比，算准确率")
    s3.add_argument("result", help="run 输出的文件夹，例如 output/cafe_test")
    s3.add_argument("--truth", default=None, help="人工记录表（CSV）；不填则在结果文件夹里生成一个空模板")
    s3.add_argument("--clock", action="store_true", help="表里填的是画面上的钟点（分析时要用 --start-time）")
    a = ap.parse_args()

    if a.cmd == "check":
        if not os.path.isfile(os.path.join(a.result, "summary.json")):
            sys.exit(f"❌ {a.result} 里没有 summary.json：先用 run 分析录像")
        if not a.truth:
            path = make_truth_template(os.path.join(a.result, "人工记录.csv"))
            print(f"已生成人工记录模板：{os.path.abspath(path)}")
            print("用 Excel 打开，一边看录像一边填每桌的入座、离开时间（录像播放器上的时间），保存后运行：")
            print(f"  python cafe_monitor.py check {a.result} --truth \"{path}\"")
            return
        try:
            r = check_accuracy(a.result, a.truth, clock=a.clock)
        except (ValueError, KeyError) as e:
            sys.exit(f"❌ {e}")
        t = r["tables"]
        print(f"\n座位（桌次）：人工记了 {t['truth_sessions']} 桌，系统识别 {t['system_sessions']} 桌，对上 {t['matched']} 桌")
        if t["recall_pct"] is not None:
            print(f"   识别率 {t['recall_pct']}%（人工记的桌被系统找到的比例）")
        if t["precision_pct"] is not None:
            print(f"   准确率 {t['precision_pct']}%（系统报的桌是真的比例）")
        if t["stay_abs_error_s"] is not None:
            print(f"   停留时长平均误差 {fmt_dur(t['stay_abs_error_s'])}（约 {t['stay_rel_error_pct']}%）；"
                  f"入座时间误差 {fmt_dur(t['start_abs_error_s'])}，离开时间误差 {fmt_dur(t['end_abs_error_s'])}")
        if "bar" in r:
            b = r["bar"]
            print(f"吧台无人：人工记 {fmt_dur(b['truth_empty_s'])}，系统算 {fmt_dur(b['system_empty_s'])}，"
                  f"逐秒一致率 {b['agreement_pct']}%")
        if r["skipped_rows"]:
            print(f"⚠️ 这些行没看懂，跳过了（桌名或时间格式不对）：第 {r['skipped_rows']} 行")
        print(f"\n逐桌对比明细：{os.path.abspath(os.path.join(a.result, 'accuracy.csv'))}")
        return

    if a.cmd == "setup":
        zones = setup(a.source, a.out, a.at)
        print(f"已保存 {len(zones)} 个区域到 {os.path.abspath(a.out)}")
        return

    if not os.path.isfile(a.zones):
        sys.exit(f"❌ 找不到 {a.zones}：先运行  python cafe_monitor.py setup {a.source}  划区域")
    try:
        cfg = CafeConfig.load(a.zones, idle_s=a.idle, alert_s=a.alert, seat_grace_s=a.seat_grace,
                              seat_min_s=a.seat_min, staff_zone_s=a.staff_zone, analysis_fps=a.fps,
                              model=a.model, imgsz=a.imgsz, lang=a.lang, font=a.font)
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
