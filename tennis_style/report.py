"""中文 HTML 报告、JSON 和 CSV。没有画像时不编造统计表。"""
from __future__ import annotations

import base64
import csv
import html
import io
import json
from typing import List, Optional

import cv2
import numpy as np

from tennis_style.analysis import build_profile, classify_points
from tennis_style.court import COURT_LENGTH_M, HALF_LENGTH_M, SERVICE_LINE_FROM_BASELINE_M, SINGLES_WIDTH_M
from tennis_style.fonts import truetype

_ZONES = ("底线", "中场", "网前")


def summary_document(state: dict) -> dict:
    profile = build_profile(state)
    video = state.get("video") or {}
    calibration = state.get("calibration") or None
    safe_calibration = None
    if calibration:
        safe_calibration = {
            "ok": calibration.get("ok"),
            "reliable": calibration.get("reliable"),
            "confirmed": calibration.get("confirmed"),
            "override_warning": calibration.get("override_warning"),
            "message": calibration.get("message"),
            "warnings": calibration.get("warnings") or [],
            "points": calibration.get("points") or [],
            "point_names": calibration.get("point_names") or [],
            "frame_size": calibration.get("frame_size"),
        }
    return {
        "kind": "tennis_style_summary",
        "synthetic": bool(state.get("synthetic")),
        "disclaimer": profile["disclaimer"],
        "video_basename": video.get("basename") or "",
        "duration_s": video.get("duration_s"),
        "width": video.get("width"),
        "height": video.get("height"),
        "fps": video.get("fps"),
        "calibration": safe_calibration,
        "player_label": (state.get("player") or {}).get("label") or "指定球员",
        "profile": profile,
    }


def samples_csv(state: dict) -> str:
    classified = classify_points(state)
    profile = build_profile(state)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "t_s", "frame", "track_id", "source", "conf", "foot_x_px", "foot_y_px",
        "court_x_m", "court_y_m", "zone", "side", "low_conf", "off_court", "overlap",
        "in_exclusion", "segment_kept", "in_profile", "synthetic",
    ])
    for row in classified["rows"]:
        writer.writerow([
            row["t"],
            "" if row["frame"] is None else row["frame"],
            "" if row["track_id"] is None else row["track_id"],
            row["source"],
            "" if row["conf"] is None else row["conf"],
            round(row["foot_x"], 1),
            round(row["foot_y"], 1),
            "" if row["court_x"] is None else row["court_x"],
            "" if row["court_y"] is None else row["court_y"],
            row["zone"],
            row["side"],
            int(bool(row["low_conf"])),
            int(bool(row["off_court"])),
            int(bool(row.get("overlap"))),
            int(bool(row["in_exclusion"])),
            int(bool(row["segment_kept"])),
            int(bool(profile["generated"] and row["segment_kept"])),
            int(bool(state.get("synthetic"))),
        ])
    return buffer.getvalue()


def events_csv(state: dict) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow([
        "id", "time_s", "player_label", "stroke", "landing_known", "landing_x_m", "landing_y_m",
        "rally_id", "rally_mark", "confirmed", "note", "synthetic",
    ])
    for event in state.get("events") or []:
        landing = event.get("landing") or {}
        writer.writerow([
            event.get("id"),
            event.get("time_s"),
            event.get("player_label"),
            event.get("stroke"),
            int(bool(event.get("landing"))),
            landing.get("x", ""),
            landing.get("y", ""),
            event.get("rally_id") or "",
            event.get("rally_mark") or "",
            int(bool(event.get("confirmed"))),
            event.get("note") or "",
            int(bool(state.get("synthetic"))),
        ])
    return buffer.getvalue()


def render_heatmap(profile: dict) -> Optional[bytes]:
    movement = profile.get("movement") or {}
    mode = movement.get("heatmap") or "none"
    points = movement.get("map_points") or []
    if mode == "none" or not points:
        return None
    plot_w, plot_h = 280, int(round(280 * COURT_LENGTH_M / SINGLES_WIDTH_M))
    margin_x, margin_top, margin_bottom = 36, 48, 28
    width = margin_x * 2 + plot_w
    height = margin_top + plot_h + margin_bottom
    image = np.full((height, width, 3), 244, np.uint8)
    origin_x, origin_y = margin_x, margin_top

    def to_px(court_x, court_y):
        px = origin_x + (court_x / SINGLES_WIDTH_M) * plot_w
        py = origin_y + (1.0 - court_y / COURT_LENGTH_M) * plot_h
        return int(round(px)), int(round(py))

    cv2.rectangle(image, (origin_x, origin_y), (origin_x + plot_w, origin_y + plot_h), (61, 143, 98), -1)
    if mode == "time":
        grid_w, grid_h = 40, 100
        heat = np.zeros((grid_h, grid_w), np.float32)
        for point in points:
            weight = float(point.get("weight") or 0)
            if weight <= 0:
                continue
            gx = int(np.clip(point["x"] / SINGLES_WIDTH_M * (grid_w - 1), 0, grid_w - 1))
            gy = int(np.clip((1.0 - point["y"] / COURT_LENGTH_M) * (grid_h - 1), 0, grid_h - 1))
            heat[gy, gx] += weight
        heat = cv2.GaussianBlur(heat, (0, 0), 1.2)
        peak = float(heat.max())
        if peak > 0:
            colored = np.zeros((grid_h, grid_w, 3), np.uint8)
            normal = heat / peak
            colored[:, :, 2] = np.clip(40 + normal * 215, 0, 255)
            colored[:, :, 1] = np.clip(180 - normal * 140, 0, 255)
            colored[:, :, 0] = np.clip(40 - normal * 20, 0, 255)
            resized = cv2.resize(colored, (plot_w, plot_h), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(normal, (plot_w, plot_h), interpolation=cv2.INTER_LINEAR)
            court = image[origin_y:origin_y + plot_h, origin_x:origin_x + plot_w].astype(np.float32)
            a = (alpha * 0.72)[:, :, None]
            image[origin_y:origin_y + plot_h, origin_x:origin_x + plot_w] = np.clip(
                court * (1 - a) + resized.astype(np.float32) * a, 0, 255
            ).astype(np.uint8)
    for y_m in (0.0, SERVICE_LINE_FROM_BASELINE_M, HALF_LENGTH_M,
                COURT_LENGTH_M - SERVICE_LINE_FROM_BASELINE_M, COURT_LENGTH_M):
        x1, y1 = to_px(0, y_m)
        x2, y2 = to_px(SINGLES_WIDTH_M, y_m)
        thickness = 2 if abs(y_m - HALF_LENGTH_M) < 0.01 or y_m in (0.0, COURT_LENGTH_M) else 1
        cv2.line(image, (x1, y1), (x2, y2), (255, 255, 255), thickness, cv2.LINE_AA)
    for x_m in (0.0, SINGLES_WIDTH_M):
        cv2.line(image, to_px(x_m, 0), to_px(x_m, COURT_LENGTH_M), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(image, to_px(SINGLES_WIDTH_M / 2, SERVICE_LINE_FROM_BASELINE_M),
             to_px(SINGLES_WIDTH_M / 2, COURT_LENGTH_M - SERVICE_LINE_FROM_BASELINE_M),
             (255, 255, 255), 1, cv2.LINE_AA)
    if mode == "scatter":
        for point in points:
            cv2.circle(image, to_px(point["x"], point["y"]), 4, (20, 20, 180), -1, cv2.LINE_AA)
    elif mode == "time":
        for point in points:
            if float(point.get("weight") or 0) <= 0:
                cv2.circle(image, to_px(point["x"], point["y"]), 3, (30, 30, 30), 1, cv2.LINE_AA)
    title = "合成测试 · 停留权重" if profile.get("synthetic") and mode == "time" else (
        "停留权重（估计）" if mode == "time" else "零散落脚点（不是热区）"
    )
    if profile.get("synthetic") and mode != "time":
        title = "合成测试 · 零散落脚点"
    _draw_title(image, title)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        return None
    return encoded.tobytes()


def _draw_title(image: np.ndarray, title: str) -> None:
    font = truetype(18)
    if font is None:
        cv2.putText(image, "court", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 1, cv2.LINE_AA)
        return
    from PIL import Image, ImageDraw
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(rgb)
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), title, font=font, fill=(20, 20, 20))
    image[:, :, :] = cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def render_html(state: dict) -> str:
    profile = build_profile(state)
    parts: List[str] = []
    parts.append("<!DOCTYPE html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">")
    parts.append("<title>网球打法记录</title>")
    parts.append("<style>")
    parts.append(
        "body{font-family:'Segoe UI','PingFang SC','Microsoft YaHei',sans-serif;"
        "background:#f6f3ec;color:#1c1915;margin:0;line-height:1.55}"
        "main{max-width:880px;margin:0 auto;padding:28px 20px 64px}"
        "h1{font-size:28px;margin:0 0 8px}h2{font-size:20px;margin:28px 0 8px}"
        ".banner{background:#8f1d1d;color:#fff;padding:12px 14px;border-radius:10px;font-weight:700}"
        ".box{background:#fff;border:1px solid #e4dccb;border-radius:12px;padding:14px 16px;margin:12px 0}"
        ".muted{color:#5c564c}ul{padding-left:1.2em}img{max-width:100%;height:auto}"
    )
    parts.append("</style></head><body><main>")
    parts.append("<h1>网球单打打法记录</h1>")
    if profile["synthetic"]:
        parts.append("<p class=\"banner\">合成测试数据，不是真实比赛。不能用来说明识别或统计的准确率。</p>")
    parts.append(f"<p class=\"box\">{html.escape(profile['disclaimer'])}</p>")
    if not profile["generated"]:
        parts.append("<h2>没有生成球员画像</h2>")
        parts.append(f"<p class=\"box\">{html.escape(profile['reason'])}</p>")
    else:
        parts.append("<h2>画像</h2>")
        for paragraph in profile["paragraphs"]:
            parts.append(f"<p>{html.escape(paragraph)}</p>")
        image = render_heatmap(profile)
        movement = profile.get("movement") or {}
        if image and movement.get("heatmap") == "time":
            encoded = base64.b64encode(image).decode("ascii")
            parts.append("<h2>活动热区</h2>")
            parts.append("<p class=\"muted\">颜色深浅表示可计入停留的时间，记在每一小段的起点上，没有在两点之间补线。没有颜色的小点是没能连进停留时间的脚点。</p>")
            parts.append(f"<img alt=\"活动热区\" src=\"data:image/png;base64,{encoded}\">")
        elif image and movement.get("heatmap") == "scatter":
            encoded = base64.b64encode(image).decode("ascii")
            parts.append("<h2>零散落脚点</h2>")
            parts.append("<p class=\"muted\">点的数量或连续时间不够，这不是活动热区，也不能当成停留分布。</p>")
            parts.append(f"<img alt=\"零散落脚点\" src=\"data:image/png;base64,{encoded}\">")
        landings = (profile.get("strokes") or {}).get("landings") or []
        if landings:
            parts.append("<h2>人工标注的落点</h2>")
            parts.append("<table><tr><th>时间（秒）</th><th>类型</th><th>横坐标（米）</th><th>纵坐标（米）</th></tr>")
            for item in landings:
                parts.append(
                    "<tr><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>".format(
                        html.escape(str(item["time_s"])),
                        html.escape(str(item["stroke"])),
                        html.escape(str(item["x"])),
                        html.escape(str(item["y"])),
                    )
                )
            parts.append("</table>")
    parts.append("<h2>规则和门槛</h2><ul>")
    for rule in profile["rules"]:
        parts.append(f"<li>{html.escape(rule)}</li>")
    parts.append("</ul><h2>做不到和不会做的事</h2><ul>")
    for item in profile["limitations"]:
        parts.append(f"<li>{html.escape(item)}</li>")
    parts.append("</ul>")
    parts.append("<p class=\"muted\">真实网球场景的准确性尚未用用户视频验证。本报告没有声称球速、旋转、自动落点或动作识别。</p>")
    parts.append("</main></body></html>")
    text = "".join(parts)
    if "<table>" in text and "</style>" in text:
        text = text.replace(
            "</style>",
            "table{border-collapse:collapse;width:100%}td,th{border:1px solid #e4dccb;padding:6px 8px;text-align:left}"
            "</style>",
        )
    return text


def dumps_summary(state: dict) -> str:
    return json.dumps(summary_document(state), ensure_ascii=False, indent=2)
