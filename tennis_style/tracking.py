"""用仓库里已有的 YOLOX-nano 和多目标追踪找人。

只在真正检测到人的采样帧上记录脚底（检测框底边中点）。
遮挡、丢失和卡尔曼预测都不写成位置，避免补出一条假轨迹。
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import cv2

from motion_tracker import MultiObjectTracker, TrackerConfig, YoloxDetector, _color_hist

from tennis_style.analysis import LOW_CONF, SAMPLE_FPS

Progress = Optional[Callable[[float, str], None]]


class VideoError(ValueError):
    pass


def _forbidden(path: str) -> bool:
    name = path.replace("\\", "/").rstrip("/").split("/")[-1].lower()
    return name == ".env" or name.startswith(".env")


def probe_video(path: str) -> dict:
    if path is None or not str(path).strip():
        raise VideoError("没有选择视频。请先导入一个视频文件。")
    text = str(path).strip().strip('"')
    if _forbidden(text):
        raise VideoError("这个文件名不能读取。")
    import os
    if not os.path.isfile(text):
        raise VideoError("找不到这个文件。请确认路径，或用「导入视频」重新选择。")
    if os.path.getsize(text) <= 0:
        raise VideoError("这个文件是空的（0 字节），里面没有画面。")
    capture = cv2.VideoCapture(text)
    if not capture.isOpened():
        capture.release()
        raise VideoError("打不开这个视频。请换成本机可以播放的文件，常见的是 mp4。")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise VideoError("视频能打开，但读不出画面。文件可能已损坏，或当前环境不支持这种编码。")
    if width < 16 or height < 16:
        raise VideoError("画面太小或尺寸读不出来，不能用于标定。")
    if fps <= 1 or frame_count < 1:
        raise VideoError("读不出可用的帧率或长度，无法按时间定位。请换一个视频文件。")
    return {
        "path": os.path.abspath(text),
        "basename": os.path.basename(text),
        "width": width,
        "height": height,
        "fps": round(fps, 5),
        "frame_count": frame_count,
        "duration_s": round(frame_count / fps, 3),
        "missing": False,
    }


def track_players(path: str, sample_fps: float = SAMPLE_FPS, progress: Progress = None) -> dict:
    info = probe_video(path)
    step = max(1, int(round(info["fps"] / sample_fps)))
    actual_dt = step / info["fps"]
    config = TrackerConfig(
        detector="person",
        camera="fixed",
        count_static=True,
        min_hits=3,
        max_lost_s=0.8,
        min_move=0.0,
        min_track_s=0.0,
        yolo_conf=0.35,
        yolox_imgsz=640,
    ).validate()
    try:
        detector = YoloxDetector(config)
    except Exception as exc:  # noqa: BLE001 — 转成用户能看懂的话
        raise VideoError(f"人体检测模型不可用，已停止。不会用猜测填轨迹。（{exc}）") from exc
    tracker = MultiObjectTracker(config, fps_eff=info["fps"] / step, long_side=max(info["width"], info["height"]))
    capture = cv2.VideoCapture(info["path"])
    if not capture.isOpened():
        raise VideoError("检测开始时视频却打不开了。请重新导入。")

    samples: Dict[int, List[dict]] = {}
    misses: Dict[int, dict] = {}
    pending: Dict[int, List[dict]] = {}
    next_id = 1
    frame_index = 0
    processed = 0
    total_steps = max(1, (info["frame_count"] + step - 1) // step)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % step == 0:
                time_s = frame_index / info["fps"]
                detections = detector.detect(frame)
                centers, labels, confs, feats = [], [], [], []
                for detection in detections:
                    x1, y1, x2, y2 = [float(v) for v in detection.box]
                    width = max(x2 - x1, 1.0)
                    height = max(y2 - y1, 1.0)
                    centers.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height))
                    labels.append(detection.label)
                    confs.append(float(detection.conf))
                    area = width * height
                    feats.append(_color_hist(frame, detection.box) if area >= 600 else None)
                tracker.step(centers, labels, confs, feats)
                alive = set()
                for track in tracker.tracks:
                    key = id(track)
                    alive.add(key)
                    if track.tsu == 0:
                        cx, cy, box_w, box_h = [float(v) for v in track.last_z]
                        sample = {
                            "t": round(time_s, 3),
                            "frame": int(frame_index),
                            "conf": round(float(track.conf), 3),
                            "x": round(cx, 1),
                            "y": round(cy + box_h / 2.0, 1),
                            "box": [round(cx - box_w / 2.0, 1), round(cy - box_h / 2.0, 1),
                                    round(cx + box_w / 2.0, 1), round(cy + box_h / 2.0, 1)],
                            "low_conf": float(track.conf) < LOW_CONF,
                        }
                        if track.id is None and track.confirmed:
                            track.id = next_id
                            next_id += 1
                        if track.id is None:
                            pending.setdefault(key, []).append(sample)
                        else:
                            bucket = samples.setdefault(int(track.id), [])
                            misses.setdefault(int(track.id), {"count": 0, "examples": []})
                            for old in pending.pop(key, []):
                                copied = dict(old)
                                copied["track_id"] = int(track.id)
                                bucket.append(copied)
                            sample["track_id"] = int(track.id)
                            bucket.append(sample)
                    elif track.id is not None and track.tsu > 0:
                        slot = misses.setdefault(int(track.id), {"count": 0, "examples": []})
                        slot["count"] += 1
                        if len(slot["examples"]) < 12:
                            slot["examples"].append(round(time_s, 3))
                for key in list(pending):
                    if key not in alive:
                        pending.pop(key, None)
                processed += 1
                if progress and (processed % 5 == 0 or processed == total_steps):
                    progress(min(0.99, processed / total_steps), f"正在检测球员，大约 {processed / total_steps:.0%}")
            frame_index += 1
            if frame_index > info["frame_count"] + step:
                break
    finally:
        capture.release()
    if frame_index < 1:
        raise VideoError("视频中途读不出画面，已丢弃不完整的追踪，避免用残缺轨迹做判断。")

    tracks = []
    for track_id, bucket in sorted(samples.items()):
        confs = [item["conf"] for item in bucket if item.get("conf") is not None]
        confs_sorted = sorted(confs)
        median = confs_sorted[len(confs_sorted) // 2] if confs_sorted else None
        miss = misses.get(track_id) or {"count": 0, "examples": []}
        tracks.append({
            "id": track_id,
            "t_first": bucket[0]["t"],
            "t_last": bucket[-1]["t"],
            "sample_count": len(bucket),
            "low_conf_count": sum(1 for item in bucket if item["low_conf"]),
            "median_conf": median,
            "miss_count": miss["count"],
            "miss_examples": miss["examples"],
            "samples": bucket,
        })
    note = (
        "只在检测器真正框到人的采样帧记录脚底（框的底边中点）。"
        "漏检、遮挡和编号还没稳定的帧没有位置，不会用预测把轨迹连上。"
        "编号在人被挡住较久后可能更换，需要你把属于同一人的编号都选上，或排除认错的时间段。"
        "这里不识别真实身份。"
    )
    if not tracks:
        note = "检测结束，但没有连续出现、可以给编号的人。没有编造轨迹。可以换一段人更清楚的画面再试。"
    warning = ""
    if actual_dt > 0.30:
        warning = "视频帧率很低，相邻采样已经超过允许连线的 0.30 秒，停留时间和移动距离不会被连起来。"
    if progress:
        progress(1.0, "检测结束")
    return {
        "status": "done",
        "progress": 1.0,
        "message": "检测结束。" if tracks else "检测结束，没有可用编号。",
        "error": "",
        "sample_fps": sample_fps,
        "frame_step": step,
        "actual_dt_s": round(actual_dt, 3),
        "source": "yolox",
        "model": "yolox_nano.onnx",
        "warning": warning,
        "note": note,
        "tracks": tracks,
    }
