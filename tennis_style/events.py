"""人工击球记录。第一版不自动识别击球，未确认的记录不进统计。"""
from __future__ import annotations

import uuid
from typing import Optional

from tennis_style.court import landing_plausible

STROKES = ("正手", "反手", "发球", "截击", "高压", "切削", "其他")
RALLY_MARKS = ("", "开始", "结束")


class RecordError(ValueError):
    pass


def normalize_event(data: dict, duration_s: Optional[float], existing_id: Optional[str] = None) -> dict:
    if not isinstance(data, dict):
        raise RecordError("击球记录格式不对。")
    if data.get("time_s") in (None, ""):
        raise RecordError("请填写击球时间。可以先把画面停在那个时刻，再点「用当前时间」。")
    try:
        time_s = float(data["time_s"])
    except (TypeError, ValueError):
        raise RecordError("击球时间必须是数字（秒）。")
    if time_s < 0:
        raise RecordError("击球时间不能是负数。")
    if duration_s is not None and time_s > float(duration_s) + 0.05:
        raise RecordError("击球时间超过了视频长度。")
    stroke = str(data.get("stroke") or "").strip()
    if stroke not in STROKES:
        raise RecordError("请选择击球类型：正手、反手、发球、截击、高压、切削或其他。")
    rally_mark = str(data.get("rally_mark") or "").strip()
    if rally_mark not in RALLY_MARKS:
        raise RecordError("回合标记只能是空、开始或结束。")
    rally_id = str(data.get("rally_id") or "").strip()
    if len(rally_id) > 40:
        raise RecordError("回合编号太长。")
    label = str(data.get("player_label") or "指定球员").strip() or "指定球员"
    if len(label) > 40:
        raise RecordError("球员称呼太长。这只是你起的名字，程序不识别真实身份。")
    note = str(data.get("note") or "").strip()
    if len(note) > 200:
        raise RecordError("备注请控制在 200 字以内。")
    landing = _landing(data.get("landing"))
    return {
        "id": existing_id or uuid.uuid4().hex[:12],
        "time_s": round(time_s, 3),
        "stroke": stroke,
        "player_label": label,
        "landing": landing,
        "rally_id": rally_id,
        "rally_mark": rally_mark,
        "confirmed": bool(data.get("confirmed", False)),
        "note": note,
    }


def _landing(value):
    if value in (None, "", "unknown"):
        return None
    if not isinstance(value, dict):
        raise RecordError("落点格式不对。可以留空，表示未知。")
    try:
        x = float(value["x"])
        y = float(value["y"])
    except (KeyError, TypeError, ValueError):
        raise RecordError("落点需要横坐标和纵坐标，或者标成未知。")
    if not landing_plausible(x, y):
        raise RecordError("这个落点离单打场地太远。请重标，或改成未知。")
    return {"x": round(x, 3), "y": round(y, 3)}
