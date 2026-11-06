"""合成测试数据。

只用于界面演示和单元测试里的算术核对。每一帧和报告都标明「合成测试」。
不能拿来说明真实网球视频上的准确率。默认空白会话不会加载这里的内容。
"""
from __future__ import annotations

import os
from typing import List, Tuple

import cv2
import numpy as np

from tennis_style.court import court_to_pixel, calibrate
from tennis_style.fonts import truetype
from tennis_style.tracking import probe_video

WIDTH = 640
HEIGHT = 360
FPS = 8
SECONDS = 12
# 近端宽、远端窄，符合底线后方看全场的透视。
IMAGE_CORNERS = [(160, 300), (480, 300), (410, 50), (230, 50)]


def build_synthetic(directory: str) -> dict:
    os.makedirs(directory, exist_ok=True)
    video_path = os.path.join(directory, "synthetic_test.avi")
    _write_video(video_path)
    info = probe_video(video_path)
    calibration = calibrate(IMAGE_CORNERS, (info["width"], info["height"]))
    if not calibration["ok"] or not calibration["reliable"]:
        raise RuntimeError("合成场地标定自检失败：" + calibration["message"])
    calibration["confirmed"] = True
    calibration["override_warning"] = False
    samples = _samples(calibration["homography"])
    return {
        "schema": 1,
        "synthetic": True,
        "video": info,
        "calibration": calibration,
        "calibration_draft": [list(point) for point in IMAGE_CORNERS],
        "tracking": {
            "status": "done",
            "progress": 1.0,
            "message": "这是合成测试轨迹，不是检测器从比赛里认出来的。",
            "error": "",
            "sample_fps": 4.0,
            "frame_step": 2,
            "actual_dt_s": 0.25,
            "source": "synthetic",
            "model": "",
            "warning": "",
            "note": "脚点是按图纸算出来的测试点，用来核对间隔、超速和报告文字。不是 YOLOX 的识别结果，也不能说明真实准确率。",
            "tracks": [{
                "id": 1,
                "t_first": samples[0]["t"],
                "t_last": samples[-1]["t"],
                "sample_count": len(samples),
                "low_conf_count": 0,
                "median_conf": 0.9,
                "miss_count": 4,
                "miss_examples": [7.75, 8.25, 8.5, 8.75],
                "samples": samples,
            }],
        },
        "player": {
            "label": "合成球员",
            "track_ids": [1],
            "exclusions": [],
            "manual_points": [],
            "confirmed": True,
        },
        "events": _events(),
    }


def _samples(homography) -> List[dict]:
    points: List[Tuple[float, float, float]] = []
    t = 0.0
    while t <= 7.5 + 1e-9:
        court_y = 1.0 + (t / 7.5) * 1.5
        points.append((round(t, 3), 2.0, court_y))
        t += 0.25
    points.append((9.0, 2.0, 15.0))
    points.append((9.2, 2.0, 15.05))
    points.append((10.0, 2.0, 1.0))
    points.append((10.2, 2.0, 11.5))
    samples = []
    for time_s, court_x, court_y in points:
        pixel = court_to_pixel(homography, court_x, court_y)
        if pixel is None:
            raise RuntimeError("合成脚点无法映回画面")
        x, y = pixel
        samples.append({
            "t": round(time_s, 3),
            "frame": int(round(time_s * FPS)),
            "track_id": 1,
            "conf": 0.9,
            "x": round(x, 1),
            "y": round(y, 1),
            "box": [round(x - 18, 1), round(y - 70, 1), round(x + 18, 1), round(y, 1)],
            "low_conf": False,
        })
    return samples


def _events() -> List[dict]:
    """8 次已确认正手、2 次已确认反手。未确认的反手和未闭合回合不能进入统计。"""
    plan = [
        ("fh1", 1.0, "正手", True, "r1", "开始", {"x": 2.0, "y": 18.0}),
        ("fh2", 2.0, "正手", True, "r1", "", {"x": 3.0, "y": 17.0}),
        ("fh3", 3.0, "正手", True, "r1", "", None),
        ("fh4", 4.0, "正手", True, "r1", "结束", None),
        ("fh5", 4.5, "正手", True, "r2", "开始", None),
        ("fh6", 6.0, "正手", True, "r2", "", None),
        ("fh7", 7.0, "正手", True, "r2", "", None),
        ("fh8", 8.5, "正手", True, "r2", "结束", None),
        ("bh1", 1.5, "反手", True, "r1", "", None),
        ("bh2", 2.5, "反手", True, "r1", "", None),
        ("bh3", 3.5, "反手", False, "r1", "结束", None),
        ("bh4", 4.2, "反手", False, "r9", "", None),
        ("sv", 6.0, "发球", True, "r3", "开始", None),
        ("vol", 11.0, "截击", True, "r3", "结束", None),
        ("slice", 2.2, "切削", True, "r4", "开始", None),
    ]
    return [
        _event(event_id, time_s, stroke, confirmed, rally_id, rally_mark, landing)
        for event_id, time_s, stroke, confirmed, rally_id, rally_mark, landing in plan
    ]


def _event(event_id, time_s, stroke, confirmed, rally_id, rally_mark="", landing=None):
    return {
        "id": event_id,
        "time_s": time_s,
        "stroke": stroke,
        "player_label": "合成球员",
        "landing": landing,
        "rally_id": rally_id,
        "rally_mark": rally_mark,
        "confirmed": confirmed,
        "note": "合成测试记录",
    }


def _write_video(path: str) -> None:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError("写不出合成测试视频。")
    try:
        calibration = calibrate(IMAGE_CORNERS, (WIDTH, HEIGHT))
        homography = calibration.get("homography")
        total = FPS * SECONDS
        for index in range(total):
            time_s = index / FPS
            frame = np.full((HEIGHT, WIDTH, 3), 214, np.uint8)
            pts = np.array(IMAGE_CORNERS, np.int32)
            cv2.fillPoly(frame, [pts], (90, 150, 90))
            cv2.polylines(frame, [pts], True, (255, 255, 255), 2, cv2.LINE_AA)
            foot = _display_foot(time_s, homography)
            if foot is not None:
                x, y = int(foot[0]), int(foot[1])
                cv2.rectangle(frame, (x - 16, y - 64), (x + 16, y), (40, 40, 180), -1)
            frame = _banner(frame)
            writer.write(frame)
    finally:
        writer.release()


def _display_foot(time_s: float, homography):
    if homography is None:
        return None
    if time_s <= 7.5:
        court_y = 1.0 + (time_s / 7.5) * 1.5
        court_x = 2.0
    elif 9.0 <= time_s <= 9.25:
        court_x, court_y = 2.0, 15.0
    elif 10.0 <= time_s < 10.15:
        court_x, court_y = 2.0, 1.0
    elif 10.15 <= time_s <= 10.35:
        court_x, court_y = 2.0, 11.5
    else:
        return None
    return court_to_pixel(homography, court_x, court_y)


def _banner(frame):
    font = truetype(22)
    if font is None:
        cv2.putText(frame, "SYNTHETIC TEST - NOT A MATCH", (16, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 180), 2, cv2.LINE_AA)
        return frame
    from PIL import Image, ImageDraw
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, WIDTH - 8, 44), fill=(180, 30, 30))
    draw.text((16, 12), "合成测试  不是真实比赛", font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
