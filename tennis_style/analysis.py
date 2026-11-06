"""从已确认的标定、落脚点和人工击球里做可解释统计。

没有足够证据的项目只写「证据不足」和实际数字，不补一种打法结论。
不输出进攻/防守标签，不估计球速、旋转或自动落点。
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

from tennis_style.court import (
    COURT_LENGTH_M,
    HALF_LENGTH_M,
    SERVICE_LINE_FROM_BASELINE_M,
    SERVICE_LINE_FROM_NET_M,
    SINGLES_WIDTH_M,
    homography_of,
    in_valid_region,
    meters_allowed,
    pixel_to_court,
    side_of,
    zone_of,
)

# 探索性门槛。改动时报告里的规则说明会跟着变。
SAMPLE_FPS = 5.0
MAX_GAP_S = 0.30
MAX_SPEED_M_S = 10.0
LOW_CONF = 0.45
OVERLAP_S = 0.15
MANUAL_REPLACES_S = 0.05
MIN_SAMPLES_SCATTER = 15
MIN_SAMPLES_ZONE = 30
MIN_DWELL_S = 5.0
MIN_SEGMENT_POINTS = 20
MIN_DISTANCE_S = 8.0
MIN_COVERAGE = 0.60
MIN_FH_BH = 8
MIN_RALLIES = 3
SIDE_SHARE = 0.65
BASELINE_SHARE = 0.65
NET_SHARE = 0.25
NET_ZONE_M = 3.0

DISCLAIMER = (
    "这是探索性描述，不是专业测评，也不是训练或战术建议。"
    "数字只来自你确认过的标定、落脚点和击球记录；证据不够的地方会直接写证据不足。"
    "真实网球视频上的准确性还没有验证过，不能把合成示例当成准确率。"
)

LIMITATIONS = [
    "不识别球员的真实身份，也不做人脸或其他生物识别。编号只是这段视频里的临时编号。",
    "不自动识别击球动作。击球类型、回合和落点都是人工填写；未确认的记录不进入统计。",
    "不估计球速、旋转，也不自动判断落点或输赢。",
    "不给进攻型、防守型之类的标签。只能看到底线/网前停留、左右分布、正反手次数这些有分子分母的现象。",
    "脚点用检测框的底边中点近似脚底，再透视到场地平面。脚被挡住、人跳起来、站得离标定平面很远、镜头切换时，这个点会不准，程序会把超速跳变和场外点丢掉，而不是补一条光滑轨迹。",
    "遮挡或漏检的采样没有位置。相邻有效点间隔超过 0.30 秒，或推算速度超过 10 米/秒，这一小段不计入停留和移动距离。",
    "移动距离只有在标定可用、参与连线的点够多、有效时间够长、覆盖率够高时才输出，并且明确标成估计值。",
    "机位假定是固定在一侧底线后方、单打全场入镜。点到双打边线、中途换机位或画面里没有全场时，映射会错。",
    "同一时间如果选中的两个编号都有检测，这一小段视为编号冲突，两边都不计入。",
]


def rules_text() -> List[str]:
    return [
        f"单打映射目标：宽 {SINGLES_WIDTH_M:.2f} 米，长 {COURT_LENGTH_M:.2f} 米。"
        f"发球线距球网 {SERVICE_LINE_FROM_NET_M:.2f} 米，距底线 {SERVICE_LINE_FROM_BASELINE_M:.3f} 米。"
        "这是标准尺寸，不是把你的球场重新丈量了一遍。",
        "四个点的顺序：1 近端底线左角，2 近端底线右角，3 远端底线右角，4 远端底线左角。"
        "左和右指这个标定坐标（点 1 一侧为左），不是击球手的正手侧。",
        f"脚点有效范围：左右各超出边线 {1.5:.1f} 米以内，底线外 {3.5:.1f} 米以内。再外面的点视为无效位置。",
        f"分区（按点所在的那半场单独算，换边不会被当成上网）："
        f"离本方底线不超过 {SERVICE_LINE_FROM_BASELINE_M:.3f} 米（含底线后面）记为底线；"
        f"离球网不超过 {NET_ZONE_M:.1f} 米记为网前；中间记为中场。",
        f"左右分布：场地中线两侧各 0.5 米记为中路，再往点 1 一侧为左，另一侧为右。",
        f"采样大约每秒 {SAMPLE_FPS:.0f} 次。只有检测框真实出现的帧才有脚点；追踪器预测的位置不记录。",
        f"置信度低于 {LOW_CONF:.2f} 的检测只展示，不进入停留、热区和距离。",
        f"两个有效脚点间隔超过 {MAX_GAP_S:.2f} 秒就不连线（漏检、遮挡或镜头断了）。",
        f"连线速度超过 {MAX_SPEED_M_S:.0f} 米/秒，视为镜头切换、编号跳变或点错了，这一段丢掉。",
        f"同一时间 {OVERLAP_S:.2f} 秒内出现两个选中编号，视为编号冲突，这两个点都不计入。",
        f"停留时间和热区：至少 {MIN_SAMPLES_ZONE} 个有效脚点，且可连线时间至少 {MIN_DWELL_S:.0f} 秒，才给出停留比例。"
        f"停留秒数记在每一小段起点上，不在两点之间插值。"
        f"有效点达到 {MIN_SAMPLES_SCATTER} 个但时间不够时，只画零散点，不叫活动热区。",
        f"底线倾向：底线停留占可计入时间的 {BASELINE_SHARE:.0%} 及以上，才写「底线一带停留更多」。"
        f"网前倾向：网前停留占 {NET_SHARE:.0%} 及以上，才写「网前停留占比不低」。两条可以同时出现。",
        f"左右倾向：某一侧（左、右或中路）的停留占 {SIDE_SHARE:.0%} 及以上，才写分布偏向。",
        f"移动距离：参与连线的脚点至少 {MIN_SEGMENT_POINTS} 个，可连线时间至少 {MIN_DISTANCE_S:.0f} 秒，"
        f"且可连线时间达到首尾跨度的 {MIN_COVERAGE:.0%}，才输出近似距离，并标成估计值。",
        f"正反手倾向：只统计已确认记录。正手加反手至少 {MIN_FH_BH} 次，且一侧达到 {SIDE_SHARE:.0%}，才写使用次数更多。"
        "发球、截击、高压、切削和其他不进入这个分母。",
        f"回合长度：同一个回合编号下，已确认的「开始」和「结束」各一条，且结束更晚，才计算时长。"
        f"这样的完整回合少于 {MIN_RALLIES} 个时只列出时长，不描述长短倾向。没有标记的时间不会被当成回合长度。",
        "人工落点只按你点的坐标列出。少于 5 个已知落点时不做分布描述。落点不是自动识别。",
    ]


def _duration(state: dict) -> Optional[float]:
    video = state.get("video") or {}
    if video.get("missing") or not video.get("path"):
        return None
    try:
        return float(video.get("duration_s") or 0)
    except (TypeError, ValueError):
        return None


def video_ready(state: dict) -> bool:
    return (_duration(state) or 0) > 0


def _excluded(time_s: float, exclusions: List[dict]) -> bool:
    for item in exclusions:
        if float(item["t0"]) - 1e-9 <= time_s <= float(item["t1"]) + 1e-9:
            return True
    return False


def _collect_raw(state: dict) -> List[dict]:
    player = state.get("player") or {}
    chosen = {int(i) for i in player.get("track_ids") or []}
    exclusions = player.get("exclusions") or []
    rows = []
    for track in (state.get("tracking") or {}).get("tracks") or []:
        if int(track["id"]) not in chosen:
            continue
        for sample in track.get("samples") or []:
            time_s = float(sample["t"])
            rows.append({
                "t": time_s,
                "frame": sample.get("frame"),
                "track_id": int(track["id"]),
                "source": "detect",
                "conf": None if sample.get("conf") is None else float(sample["conf"]),
                "foot_x": float(sample["x"]),
                "foot_y": float(sample["y"]),
                "in_exclusion": _excluded(time_s, exclusions),
                "low_conf": bool(sample.get("low_conf")),
            })
    for index, point in enumerate(player.get("manual_points") or []):
        time_s = float(point["t"])
        rows.append({
            "t": time_s,
            "frame": None,
            "track_id": None,
            "source": "manual",
            "conf": None,
            "foot_x": float(point["x"]),
            "foot_y": float(point["y"]),
            "in_exclusion": _excluded(time_s, exclusions),
            "low_conf": False,
            "manual_index": index,
        })
    rows.sort(key=lambda row: (row["t"], 0 if row["source"] == "manual" else 1))
    return rows


def _drop_replaced_detections(rows: List[dict]) -> List[dict]:
    manual_times = [row["t"] for row in rows if row["source"] == "manual" and not row["in_exclusion"]]
    kept = []
    for row in rows:
        if row["source"] == "detect" and not row["in_exclusion"]:
            if any(abs(row["t"] - manual_t) <= MANUAL_REPLACES_S for manual_t in manual_times):
                row = dict(row)
                row["replaced_by_manual"] = True
                row["in_exclusion"] = True
        kept.append(row)
    return kept


def _mark_overlaps(rows: List[dict]) -> None:
    usable = [row for row in rows if not row["in_exclusion"]]
    for row in usable:
        row["overlap"] = False
    for i, left in enumerate(usable):
        for right in usable[i + 1:]:
            gap = right["t"] - left["t"]
            if gap > OVERLAP_S:
                break
            same_track = left["track_id"] is not None and left["track_id"] == right["track_id"]
            if same_track:
                continue
            left["overlap"] = True
            right["overlap"] = True


def classify_points(state: dict) -> dict:
    """把选中的脚点分成可审计的行。内部距离和仅供测试核对，画像里不一定发布。"""
    calibration = state.get("calibration")
    allowed = meters_allowed(calibration)
    matrix = homography_of(calibration) if allowed else None
    rows = _drop_replaced_detections(_collect_raw(state))
    for row in rows:
        row["overlap"] = False
    _mark_overlaps(rows)
    candidates = []
    for row in rows:
        row["court_x"] = None
        row["court_y"] = None
        row["zone"] = ""
        row["side"] = ""
        row["off_court"] = False
        row["segment_kept"] = False
        row["candidate"] = False
        if row["in_exclusion"] or not allowed or matrix is None:
            continue
        court = pixel_to_court(matrix, row["foot_x"], row["foot_y"])
        if court is None:
            row["off_court"] = True
            continue
        row["court_x"] = round(court[0], 3)
        row["court_y"] = round(court[1], 3)
        if not in_valid_region(court[0], court[1]):
            row["off_court"] = True
            continue
        row["zone"] = zone_of(court[0], court[1])
        row["side"] = side_of(court[0])
        if row["low_conf"] or row["overlap"]:
            continue
        row["candidate"] = True
        candidates.append(row)

    breaks = []
    zone_seconds = {"底线": 0.0, "中场": 0.0, "网前": 0.0}
    side_seconds = {"左": 0.0, "右": 0.0, "中路": 0.0}
    distance = 0.0
    valid_time = 0.0
    for prev, nxt in zip(candidates, candidates[1:]):
        gap = nxt["t"] - prev["t"]
        if gap <= 1e-9:
            continue
        if gap > MAX_GAP_S:
            breaks.append({"t0": round(prev["t"], 3), "t1": round(nxt["t"], 3), "reason": "gap"})
            continue
        step = math.hypot(nxt["court_x"] - prev["court_x"], nxt["court_y"] - prev["court_y"])
        speed = step / gap
        if speed > MAX_SPEED_M_S:
            breaks.append({
                "t0": round(prev["t"], 3), "t1": round(nxt["t"], 3), "reason": "speed",
                "speed_m_s": round(speed, 2),
            })
            continue
        prev["segment_kept"] = True
        nxt["segment_kept"] = True
        valid_time += gap
        distance += step
        if prev["zone"] == nxt["zone"]:
            zone_seconds[prev["zone"]] += gap
        else:
            zone_seconds[prev["zone"]] += gap / 2.0
            zone_seconds[nxt["zone"]] += gap / 2.0
        if prev["side"] == nxt["side"]:
            side_seconds[prev["side"]] += gap
        else:
            side_seconds[prev["side"]] += gap / 2.0
            side_seconds[nxt["side"]] += gap / 2.0

    zone_counts = {"底线": 0, "中场": 0, "网前": 0}
    side_counts = {"左": 0, "右": 0, "中路": 0}
    for row in candidates:
        zone_counts[row["zone"]] += 1
        side_counts[row["side"]] += 1
    span = (candidates[-1]["t"] - candidates[0]["t"]) if len(candidates) >= 2 else 0.0
    coverage = (valid_time / span) if span > 1e-6 else 0.0
    segment_points = sum(1 for row in candidates if row["segment_kept"])
    reason = _meters_block_reason(state, allowed)
    return {
        "meters_allowed": allowed,
        "block_reason": reason,
        "rows": rows,
        "breaks": breaks[:24],
        "break_count": len(breaks),
        "valid_time_s": valid_time,
        "span_s": span,
        "coverage": coverage,
        "court_valid_count": len(candidates),
        "segment_point_count": segment_points,
        "zone_counts": zone_counts,
        "zone_seconds": zone_seconds,
        "side_counts": side_counts,
        "side_seconds": side_seconds,
        "distance_m_internal": distance,
        "candidates": candidates,
    }


def _meters_block_reason(state: dict, allowed: bool) -> str:
    if allowed:
        return ""
    calibration = state.get("calibration")
    if not calibration:
        return "还没有标定场地，所以没有热区、分区和移动距离。"
    if not calibration.get("ok"):
        return calibration.get("message") or "标定不成功，所以没有场地坐标。"
    if not calibration.get("confirmed"):
        return "四个点还没有确认，所以不会把像素换算成场地位置。"
    if not calibration.get("reliable") and not calibration.get("override_warning"):
        return "标定有机位或点序警告。在你勾选确认之前，不计算热区、停留和移动距离。"
    return "当前标定不能用于场地坐标。"


def _fmt_s(value: float) -> str:
    return f"{value:.1f}"


def _fmt_pct(part: float, whole: float) -> str:
    if whole <= 1e-9:
        return "0%"
    return f"{100.0 * part / whole:.1f}%"


def _review_times(candidates: List[dict], key: str, value: str) -> List[float]:
    times = [row["t"] for row in candidates if row.get(key) == value and row.get("segment_kept")]
    if not times:
        times = [row["t"] for row in candidates if row.get(key) == value]
    if not times:
        return []
    if len(times) == 1:
        return [round(times[0], 3)]
    mid = times[len(times) // 2]
    picked = [times[0], mid, times[-1]]
    out = []
    for item in picked:
        rounded = round(item, 3)
        if rounded not in out:
            out.append(rounded)
    return out


def _movement_section(state: dict, classified: dict) -> dict:
    candidates = classified["candidates"]
    count = classified["court_valid_count"]
    valid_time = classified["valid_time_s"]
    span = classified["span_s"]
    coverage = classified["coverage"]
    heat = "none"
    if classified["meters_allowed"] and count >= MIN_SAMPLES_ZONE and valid_time >= MIN_DWELL_S:
        heat = "time"
    elif classified["meters_allowed"] and count >= MIN_SAMPLES_SCATTER:
        heat = "scatter"
    time_ok = heat == "time"
    zone_seconds = classified["zone_seconds"] if time_ok else None
    side_seconds = classified["side_seconds"] if time_ok else None
    distance_ok = (
        classified["meters_allowed"]
        and classified["segment_point_count"] >= MIN_SEGMENT_POINTS
        and valid_time + 1e-9 >= MIN_DISTANCE_S
        and coverage + 1e-9 >= MIN_COVERAGE
        and span > 1e-6
    )
    paragraphs = []
    if not classified["meters_allowed"]:
        paragraphs.append(classified["block_reason"])
    elif count == 0:
        paragraphs.append("已确认的选择里没有落在可用场地范围内的脚点，所以没有热区、停留比例和移动距离。")
    else:
        paragraphs.append(
            f"有效脚点 {count} 次（分母是通过置信度、编号冲突和场地范围检查的点）。"
            f"其中能连成小段的有 {classified['segment_point_count']} 个。"
            f"可计入的时间 {_fmt_s(valid_time)} 秒，首尾跨度 {_fmt_s(span)} 秒，"
            f"覆盖率 {_fmt_pct(valid_time, span)}。"
            f"间隔断开或超速跳变 {classified['break_count']} 处，这些地方没有补轨迹。"
        )
        counts = classified["zone_counts"]
        paragraphs.append(
            "分区次数（分母是上面的有效脚点，不是停留秒数）："
            f"底线 {counts['底线']}，中场 {counts['中场']}，网前 {counts['网前']}。"
        )
        sides = classified["side_counts"]
        paragraphs.append(
            "左右次数（标定坐标，点 1 一侧为左；分母仍是有效脚点）："
            f"左 {sides['左']}，中路 {sides['中路']}，右 {sides['右']}。"
        )
    baseline_note = "证据不足，不描述底线或上网倾向。"
    side_note = "证据不足，不描述左右活动倾向。"
    if time_ok:
        paragraphs.append(
            "可计入停留的时间（分母 "
            f"{_fmt_s(valid_time)} 秒；一小段两端分区不同时各记一半，没有在中间插点）："
            f"底线 {_fmt_s(zone_seconds['底线'])} 秒（{_fmt_pct(zone_seconds['底线'], valid_time)}），"
            f"中场 {_fmt_s(zone_seconds['中场'])} 秒（{_fmt_pct(zone_seconds['中场'], valid_time)}），"
            f"网前 {_fmt_s(zone_seconds['网前'])} 秒（{_fmt_pct(zone_seconds['网前'], valid_time)}）。"
        )
        paragraphs.append(
            "同一分母下的左右停留："
            f"左 {_fmt_s(side_seconds['左'])} 秒（{_fmt_pct(side_seconds['左'], valid_time)}），"
            f"中路 {_fmt_s(side_seconds['中路'])} 秒（{_fmt_pct(side_seconds['中路'], valid_time)}），"
            f"右 {_fmt_s(side_seconds['右'])} 秒（{_fmt_pct(side_seconds['右'], valid_time)}）。"
        )
        base_share = zone_seconds["底线"] / valid_time
        net_share = zone_seconds["网前"] / valid_time
        notes = []
        if base_share + 1e-9 >= BASELINE_SHARE:
            notes.append(
                f"底线停留占 {_fmt_pct(zone_seconds['底线'], valid_time)}，"
                f"达到本工具 {BASELINE_SHARE:.0%} 的门槛，可观察到停留更集中在底线一带。"
            )
        if net_share + 1e-9 >= NET_SHARE:
            notes.append(
                f"网前停留占 {_fmt_pct(zone_seconds['网前'], valid_time)}，"
                f"达到本工具 {NET_SHARE:.0%} 的门槛，可观察到网前停留占比不低。"
            )
        if not notes:
            notes.append(
                "底线和网前的停留比例都没有达到设定门槛。上面的秒数就是全部结果，不把它说成某种固定打法。"
            )
        baseline_note = "".join(notes)
        paragraphs.append(baseline_note)
        best_side, best_seconds = max(side_seconds.items(), key=lambda item: item[1])
        if valid_time > 0 and best_seconds / valid_time + 1e-9 >= SIDE_SHARE:
            side_note = (
                f"{best_side}侧停留占 {_fmt_pct(best_seconds, valid_time)}，"
                f"达到 {SIDE_SHARE:.0%} 的门槛。这里的左右是标定坐标，不是持拍手。"
            )
        else:
            side_note = "没有任何一侧达到 65% 的停留比例，不描述左右偏向。"
        paragraphs.append(side_note)
        review = {name: _review_times(candidates, "zone", name) for name in ("底线", "中场", "网前")}
        paragraphs.append("可回看的视频时间（秒）：" + "；".join(
            f"{name} {'、'.join(str(t) for t in times) if times else '无'}" for name, times in review.items()
        ) + "。")
    elif classified["meters_allowed"] and count > 0:
        paragraphs.append(
            f"停留比例和活动热区需要至少 {MIN_SAMPLES_ZONE} 个有效脚点、以及 {MIN_DWELL_S:.0f} 秒可连线时间。"
            f"现在是 {count} 个点、{_fmt_s(valid_time)} 秒，证据不足，不计算停留比例，也不把零散点叫作热区。"
        )
        if heat == "scatter":
            paragraphs.append("点够画出位置，但时间不够，图上只是零散落脚点。")

    if classified["meters_allowed"] and count > 0:
        if distance_ok:
            meters = classified["distance_m_internal"]
            paragraphs.append(
                f"近似移动距离估计为 {meters:.1f} 米。这是估计值，不是仪器测出来的路程。"
                f"只用了可连上的小段，合计 {_fmt_s(valid_time)} 秒，"
                f"占首尾跨度 {_fmt_s(span)} 秒的 {_fmt_pct(valid_time, span)}。"
                "漏检空隙、超速跳变、编号冲突和场地外的点都没有算进去，也没有沿空隙补线。"
            )
        else:
            paragraphs.append(
                "不输出移动距离。要同时满足："
                f"参与连线的脚点至少 {MIN_SEGMENT_POINTS} 个（现在 {classified['segment_point_count']}），"
                f"可连线时间至少 {MIN_DISTANCE_S:.0f} 秒（现在 {_fmt_s(valid_time)}），"
                f"覆盖率至少 {MIN_COVERAGE:.0%}（现在 {_fmt_pct(valid_time, span)}）。"
                "未达到，所以不给一个看起来很精确的米数。"
            )
    review = {}
    if classified["meters_allowed"]:
        review = {name: _review_times(candidates, "zone", name) for name in ("底线", "中场", "网前")}
        review.update({name: _review_times(candidates, "side", name) for name in ("左", "右", "中路")})
    return {
        "heatmap": heat,
        "court_valid_count": count,
        "segment_point_count": classified["segment_point_count"],
        "valid_time_s": round(valid_time, 3),
        "span_s": round(span, 3),
        "coverage": round(coverage, 4),
        "zone_counts": classified["zone_counts"],
        "zone_seconds": None if zone_seconds is None else {k: round(v, 3) for k, v in zone_seconds.items()},
        "side_counts": classified["side_counts"],
        "side_seconds": None if side_seconds is None else {k: round(v, 3) for k, v in side_seconds.items()},
        "distance_published": bool(distance_ok),
        "distance_m": round(classified["distance_m_internal"], 3) if distance_ok else None,
        "baseline_note": baseline_note,
        "side_note": side_note,
        "breaks": classified["breaks"],
        "break_count": classified["break_count"],
        "review_times": review,
        "paragraphs": paragraphs,
        "map_points": [
            {"x": row["court_x"], "y": row["court_y"], "t": row["t"],
             "weight": 0.0, "zone": row["zone"]}
            for row in candidates
        ],
    }


def _attach_weights(movement: dict, classified: dict) -> None:
    """停留热区的权重只来自已保留小段，不给孤立点编时间。"""
    if movement["heatmap"] != "time":
        return
    weights: Dict[int, float] = {}
    candidates = classified["candidates"]
    zone_seconds_check = 0.0
    for prev, nxt in zip(candidates, candidates[1:]):
        if not (prev["segment_kept"] and nxt["segment_kept"]):
            continue
        gap = nxt["t"] - prev["t"]
        if gap <= 1e-9 or gap > MAX_GAP_S:
            continue
        step = math.hypot(nxt["court_x"] - prev["court_x"], nxt["court_y"] - prev["court_y"])
        if step / gap > MAX_SPEED_M_S:
            continue
        weights[id(prev)] = weights.get(id(prev), 0.0) + gap
        zone_seconds_check += gap
    del zone_seconds_check
    for point, row in zip(movement["map_points"], candidates):
        point["weight"] = round(weights.get(id(row), 0.0), 4)


def _stroke_section(events: List[dict]) -> dict:
    confirmed = [event for event in events if event.get("confirmed")]
    counts = {name: 0 for name in ("正手", "反手", "发球", "截击", "高压", "切削", "其他")}
    times = {name: [] for name in counts}
    landings = []
    unknown = 0
    for event in confirmed:
        stroke = event["stroke"]
        counts[stroke] = counts.get(stroke, 0) + 1
        times.setdefault(stroke, []).append(event["time_s"])
        if event.get("landing"):
            landings.append({
                "time_s": event["time_s"],
                "x": event["landing"]["x"],
                "y": event["landing"]["y"],
                "stroke": stroke,
            })
        else:
            unknown += 1
    denominator = counts["正手"] + counts["反手"]
    paragraphs = [
        "击球全部来自人工记录。下面只统计已确认的条目。"
        f"已确认 {len(confirmed)} 条，未确认的不在这些数字里。"
    ]
    paragraphs.append(
        "已确认次数：" + "，".join(f"{name} {counts[name]}" for name in counts) + "。"
    )
    if denominator == 0:
        note = "没有已确认的正手或反手，不描述正反手倾向。"
    elif denominator < MIN_FH_BH:
        note = (
            f"正手 {counts['正手']} 次，反手 {counts['反手']} 次，分母 {denominator}。"
            f"分母少于 {MIN_FH_BH}，证据不足，不描述正反手倾向。"
        )
    else:
        fh_share = counts["正手"] / denominator
        bh_share = counts["反手"] / denominator
        note = (
            f"正手 {counts['正手']} 次，反手 {counts['反手']} 次，分母 {denominator} "
            f"（发球、截击、高压、切削和其他共 {len(confirmed) - denominator} 次，不在这个分母里）。"
        )
        if fh_share + 1e-9 >= SIDE_SHARE:
            note += f"正手占 {_fmt_pct(counts['正手'], denominator)}，达到 {SIDE_SHARE:.0%} ，可观察到正手使用次数更多。"
        elif bh_share + 1e-9 >= SIDE_SHARE:
            note += f"反手占 {_fmt_pct(counts['反手'], denominator)}，达到 {SIDE_SHARE:.0%} ，可观察到反手使用次数更多。"
        else:
            note += "两侧都没有达到 65%，不描述为正手或反手倾向。"
    paragraphs.append(note)
    time_bits = []
    for name in ("正手", "反手", "发球", "截击"):
        if times.get(name):
            shown = "、".join(str(item) for item in times[name][:8])
            extra = "" if len(times[name]) <= 8 else f" 等 {len(times[name])} 次"
            time_bits.append(f"{name} {shown}{extra}")
    if time_bits:
        paragraphs.append("可回看的击球时间（秒）：" + "；".join(time_bits) + "。")
    if len(landings) < 5:
        landing_note = (
            f"已确认记录里，人工标了落点的有 {len(landings)} 条，未知 {unknown} 条。"
            "已知落点少于 5 个，只保留坐标，不做落点分布描述。"
        )
    else:
        landing_note = (
            f"已确认记录里，人工标了落点的有 {len(landings)} 条，未知 {unknown} 条。"
            "这些坐标是人手点的，下面只列表，不推断线路或输赢。"
        )
    paragraphs.append(landing_note)
    return {
        "computed": True,
        "confirmed_total": len(confirmed),
        "counts": counts,
        "fh_bh_denominator": denominator,
        "fh_bh_note": note,
        "times": {name: values[:12] for name, values in times.items()},
        "landings_known": len(landings),
        "landings_unknown": unknown,
        "landing_note": landing_note,
        "landings": landings[:80],
        "paragraphs": paragraphs,
    }


def _rally_section(events: List[dict]) -> dict:
    confirmed = [event for event in events if event.get("confirmed")]
    grouped: Dict[str, List[dict]] = {}
    for event in confirmed:
        rally_id = (event.get("rally_id") or "").strip()
        if not rally_id:
            continue
        grouped.setdefault(rally_id, []).append(event)
    complete = []
    skipped = []
    stroke_counts = []
    for rally_id, items in grouped.items():
        stroke_counts.append({"rally_id": rally_id, "confirmed_strokes": len(items)})
        starts = [item for item in items if item.get("rally_mark") == "开始"]
        ends = [item for item in items if item.get("rally_mark") == "结束"]
        if len(starts) != 1 or len(ends) != 1:
            skipped.append({
                "rally_id": rally_id,
                "reason": "已确认的开始和结束需要各有一条，缺少或重复都不计算时长。",
            })
            continue
        if ends[0]["time_s"] <= starts[0]["time_s"]:
            skipped.append({"rally_id": rally_id, "reason": "结束时间不晚于开始，不算时长。"})
            continue
        complete.append({
            "rally_id": rally_id,
            "start_s": starts[0]["time_s"],
            "end_s": ends[0]["time_s"],
            "duration_s": round(ends[0]["time_s"] - starts[0]["time_s"], 3),
            "confirmed_strokes": len(items),
        })
    paragraphs = []
    if not grouped:
        paragraphs.append("没有带回合编号的已确认击球，不算回合长度，也不统计每回合击球数。")
        return {
            "computed": False,
            "complete": [],
            "complete_count": 0,
            "median_s": None,
            "mean_s": None,
            "tendency": None,
            "skipped": [],
            "stroke_counts_by_rally": [],
            "paragraphs": paragraphs,
        }
    paragraphs.append(
        "同一回合编号下的已确认击球条数（这是条数，不是回合秒数）："
        + "，".join(f"{item['rally_id']} 有 {item['confirmed_strokes']} 条" for item in stroke_counts)
        + "。"
    )
    if not complete:
        paragraphs.append("没有同时具备一条已确认开始和一条已确认结束的回合，所以没有回合时长。")
        if skipped:
            paragraphs.append("未计算时长的回合：" + "；".join(
                f"{item['rally_id']}（{item['reason']}）" for item in skipped[:8]
            ) + "。")
        return {
            "computed": False,
            "complete": [],
            "complete_count": 0,
            "median_s": None,
            "mean_s": None,
            "tendency": None,
            "skipped": skipped,
            "stroke_counts_by_rally": stroke_counts,
            "paragraphs": paragraphs,
        }
    durations = [item["duration_s"] for item in complete]
    median = _median(durations)
    mean = sum(durations) / len(durations)
    listed = "；".join(
        f"{item['rally_id']} 从 {item['start_s']} 秒到 {item['end_s']} 秒，时长 {item['duration_s']} 秒"
        for item in complete[:12]
    )
    paragraphs.append(f"完整回合 {len(complete)} 个：{listed}。")
    tendency = None
    if len(complete) < MIN_RALLIES:
        paragraphs.append(
            f"完整回合少于 {MIN_RALLIES} 个，只列出上面的时长，不描述回合偏长或偏短。"
        )
    else:
        tendency = (
            f"这 {len(complete)} 个已确认完整回合的中位时长 {median:.1f} 秒，平均 {mean:.1f} 秒。"
            "只描述这些被你标了开始和结束的回合，不是整场比赛的回合水平。"
        )
        paragraphs.append(tendency)
    return {
        "computed": True,
        "complete": complete,
        "complete_count": len(complete),
        "median_s": round(median, 3),
        "mean_s": round(mean, 3),
        "tendency": tendency,
        "skipped": skipped,
        "stroke_counts_by_rally": stroke_counts,
        "paragraphs": paragraphs,
    }


def _median(values: List[float]) -> float:
    ordered = sorted(values)
    count = len(ordered)
    mid = count // 2
    if count % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _quality(state: dict, classified: dict) -> dict:
    player = state.get("player") or {}
    chosen = {int(i) for i in player.get("track_ids") or []}
    miss_count = 0
    miss_examples = []
    for track in (state.get("tracking") or {}).get("tracks") or []:
        if int(track["id"]) not in chosen:
            continue
        miss_count += int(track.get("miss_count") or 0)
        for item in track.get("miss_examples") or []:
            if len(miss_examples) < 12:
                miss_examples.append(item)
    rows = classified["rows"]
    return {
        "selected_detections": sum(1 for row in rows if row["source"] == "detect"),
        "manual_points": sum(1 for row in rows if row["source"] == "manual"),
        "low_conf": sum(1 for row in rows if row["low_conf"] and not row["in_exclusion"]),
        "off_court": sum(1 for row in rows if row["off_court"] and not row["in_exclusion"] and not row["low_conf"]),
        "overlap": sum(1 for row in rows if row.get("overlap") and not row["in_exclusion"]),
        "excluded": sum(1 for row in rows if row["in_exclusion"]),
        "miss_count": miss_count,
        "miss_examples": miss_examples,
    }


def _status(state: dict) -> dict:
    events = state.get("events") or []
    video = state.get("video") or {}
    calibration = state.get("calibration") or {}
    player = state.get("player") or {}
    return {
        "has_video": video_ready(state),
        "video_basename": video.get("basename") or "",
        "video_missing": bool(video.get("missing")),
        "calibration_ok": bool(calibration.get("ok")),
        "calibration_confirmed": bool(calibration.get("confirmed")),
        "calibration_reliable": bool(calibration.get("reliable")),
        "player_confirmed": bool(player.get("confirmed")),
        "confirmed_events": sum(1 for event in events if event.get("confirmed")),
        "unconfirmed_events": sum(1 for event in events if not event.get("confirmed")),
        "synthetic": bool(state.get("synthetic")),
    }


def build_profile(state: dict) -> dict:
    status = _status(state)
    classified = classify_points(state)
    quality = _quality(state, classified)
    base = {
        "generated": False,
        "reason": "",
        "synthetic": status["synthetic"],
        "disclaimer": DISCLAIMER,
        "status": status,
        "quality": quality,
        "movement": None,
        "strokes": None,
        "rallies": None,
        "rules": rules_text(),
        "limitations": LIMITATIONS,
        "paragraphs": [],
    }
    if not status["has_video"]:
        if status["video_missing"]:
            base["reason"] = "会话里的视频文件已经找不到，不生成球员画像。请重新指到原来的视频。"
        else:
            base["reason"] = "没有导入视频，不生成球员画像。"
        if status["unconfirmed_events"]:
            base["reason"] += f" 另外有 {status['unconfirmed_events']} 条未确认击球，它们不会被写成画像。"
        base["paragraphs"] = [base["reason"]]
        return base

    confirmed_events = [event for event in (state.get("events") or []) if event.get("confirmed")]
    player_ok = status["player_confirmed"]
    movement_usable = player_ok and classified["meters_allowed"] and classified["court_valid_count"] > 0
    if not player_ok and not confirmed_events:
        base["reason"] = "还没有确认指定球员，也没有已确认的击球记录，不生成球员画像。"
        if status["unconfirmed_events"]:
            base["reason"] += f" 目前有 {status['unconfirmed_events']} 条未确认击球，确认后才会进入统计。"
        base["paragraphs"] = [base["reason"]]
        return base
    if not movement_usable and not confirmed_events:
        base["reason"] = (
            "已经确认了指定球员，但没有可用的场地脚点，也没有已确认的击球，所以不生成球员画像。"
            + ((" " + classified["block_reason"]) if classified["block_reason"] else "")
        )
        base["paragraphs"] = [base["reason"]]
        return base

    movement = _movement_section(state, classified) if player_ok else {
        "heatmap": "none",
        "court_valid_count": 0,
        "segment_point_count": 0,
        "valid_time_s": 0,
        "span_s": 0,
        "coverage": 0,
        "zone_counts": {"底线": 0, "中场": 0, "网前": 0},
        "zone_seconds": None,
        "side_counts": {"左": 0, "右": 0, "中路": 0},
        "side_seconds": None,
        "distance_published": False,
        "distance_m": None,
        "baseline_note": "还没有确认指定球员，不根据检测框描述跑动。",
        "side_note": "",
        "breaks": [],
        "break_count": 0,
        "review_times": {},
        "paragraphs": ["还没有确认指定球员，跑动部分不写入画像。"],
        "map_points": [],
    }
    if player_ok:
        _attach_weights(movement, classified)
    strokes = _stroke_section(confirmed_events) if confirmed_events else {
        "computed": False,
        "confirmed_total": 0,
        "counts": {},
        "fh_bh_denominator": 0,
        "fh_bh_note": "没有已确认的击球记录，不描述正反手或其他击球倾向。",
        "times": {},
        "landings_known": 0,
        "landings_unknown": 0,
        "landing_note": "",
        "landings": [],
        "paragraphs": ["没有已确认的击球记录，不描述击球倾向。未确认的记录不会被算进来。"],
    }
    rallies = _rally_section(state.get("events") or [])
    paragraphs = []
    if status["synthetic"]:
        paragraphs.append("这份结果使用的是合成测试数据，只为演示界面和核对计算，不能说明真实比赛的准确率。")
    paragraphs.append(
        f"球员称呼「{((state.get('player') or {}).get('label') or '指定球员')}」只是你起的名字，不是身份识别。"
    )
    if status["unconfirmed_events"]:
        paragraphs.append(f"另有 {status['unconfirmed_events']} 条未确认击球，没有进入上面的统计。")
    quality_bits = (
        f"选中编号上的检测 {quality['selected_detections']} 个，人工脚点 {quality['manual_points']} 个，"
        f"低置信度 {quality['low_conf']} 个，场地外或无法映射 {quality['off_court']} 个，"
        f"编号冲突 {quality['overlap']} 个，被你排除 {quality['excluded']} 个，"
        f"漏检或遮挡采样约 {quality['miss_count']} 次。"
    )
    if quality["miss_examples"]:
        quality_bits += "漏检示例时间（秒）：" + "、".join(str(item) for item in quality["miss_examples"]) + "。"
    paragraphs.append(quality_bits)
    paragraphs.extend(movement["paragraphs"])
    paragraphs.extend(strokes["paragraphs"])
    paragraphs.extend(rallies["paragraphs"])
    calibration = state.get("calibration") or {}
    if calibration.get("warnings"):
        paragraphs.append("标定警告：" + " ".join(calibration["warnings"]))
        if calibration.get("override_warning"):
            paragraphs.append("你选择在警告仍在时继续计算。下面的场地坐标可能不可靠，仍然只是估计。")
    base.update({
        "generated": True,
        "reason": "",
        "movement": movement,
        "strokes": strokes,
        "rallies": rallies,
        "paragraphs": paragraphs,
    })
    return base


def build_preview(state: dict) -> dict:
    """未确认时给界面看的跑动预览。导出报告不会调用这里。"""
    player = state.get("player") or {}
    if not player.get("track_ids") and not player.get("manual_points"):
        return {
            "available": False,
            "message": "还没有选定球员编号或人工脚点，没有预览。",
        }
    ghost = {
        "synthetic": state.get("synthetic"),
        "video": state.get("video"),
        "calibration": state.get("calibration"),
        "tracking": state.get("tracking"),
        "player": dict(player),
        "events": [],
    }
    ghost["player"]["confirmed"] = True
    profile = build_profile(ghost)
    movement = profile.get("movement") or {}
    paragraphs = movement.get("paragraphs") or [profile["reason"]]
    return {
        "available": True,
        "preview": True,
        "preview_message": "这是未确认预览，不会写入球员画像，也不会出现在导出的报告里。",
        "generated_if_confirmed": bool(profile["generated"]),
        "paragraphs": paragraphs,
    }
