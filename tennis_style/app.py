"""本地会话：导入视频、标定、指定球员、人工击球、导出。一次只处理一段视频。"""
from __future__ import annotations

import json
import os
import threading
import uuid
from typing import Optional

import cv2

from tennis_style.analysis import build_preview, build_profile
from tennis_style.court import calibrate, landing_plausible, meters_allowed, pixel_to_court
from tennis_style.events import RecordError, normalize_event
from tennis_style.report import dumps_summary, events_csv, render_heatmap, render_html, samples_csv
from tennis_style.synthetic import build_synthetic
from tennis_style.tracking import VideoError, probe_video, track_players


class UserError(Exception):
    pass


def blank_state() -> dict:
    return {
        "schema": 1,
        "synthetic": False,
        "video": None,
        "calibration": None,
        "calibration_draft": [],
        "tracking": _idle_tracking(),
        "player": {
            "label": "指定球员",
            "track_ids": [],
            "exclusions": [],
            "manual_points": [],
            "confirmed": False,
        },
        "events": [],
    }


def _idle_tracking() -> dict:
    return {
        "status": "idle",
        "progress": 0,
        "message": "还没有检测。导入视频并标定后，可以让程序找出画面里的人。",
        "error": "",
        "sample_fps": None,
        "frame_step": None,
        "actual_dt_s": None,
        "source": "",
        "model": "",
        "warning": "",
        "note": "",
        "tracks": [],
    }


def _forbidden(path: str) -> bool:
    name = os.path.basename(str(path)).lower()
    return name == ".env" or name.startswith(".env")


class TennisApp:
    def __init__(self):
        self.state = blank_state()
        self.lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._capture = None
        self._capture_path = None
        self._capture_lock = threading.Lock()

    def reset(self) -> dict:
        with self.lock:
            self.state = blank_state()
        self._close_capture()
        return self.snapshot()

    def snapshot(self) -> dict:
        with self.lock:
            return json.loads(json.dumps(self.state, ensure_ascii=False))

    def set_video_path(self, path: str) -> dict:
        info = self._probe(path)
        with self.lock:
            self.state = blank_state()
            self.state["video"] = info
            self.state["synthetic"] = False
        self._close_capture()
        return self.snapshot()

    def save_upload(self, filename: str, stream, length: int, directory: str) -> dict:
        if length <= 0:
            raise UserError("没有收到文件内容。请重新选择一个视频。")
        if length > 2 * 1024 * 1024 * 1024:
            raise UserError("文件超过 2GB，请先剪短，或改用「填写本机路径」。")
        os.makedirs(directory, exist_ok=True)
        safe = _safe_filename(filename)
        folder = os.path.join(directory, uuid.uuid4().hex[:10])
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, safe)
        remaining = length
        try:
            with open(target, "wb") as handle:
                while remaining:
                    chunk = stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise UserError("文件传输中断了。请再试一次。")
                    handle.write(chunk)
                    remaining -= len(chunk)
        except UserError:
            if os.path.exists(target):
                os.remove(target)
            raise
        except Exception as exc:  # noqa: BLE001
            if os.path.exists(target):
                os.remove(target)
            raise UserError("保存视频时出错，没有导入。") from exc
        return self.set_video_path(target)

    def relink_video(self, path: str) -> dict:
        info = self._probe(path)
        with self.lock:
            old = self.state.get("video")
            if not old:
                self.state["video"] = info
            else:
                if old.get("basename") and info["basename"] != old["basename"]:
                    raise UserError("文件名和会话里保存的不一致。请选回原来的文件，或清空后重新开始。")
                if int(info["width"]) != int(old.get("width") or 0) or int(info["height"]) != int(old.get("height") or 0):
                    raise UserError("这个视频的画面尺寸和会话里的不一致，没有替换，以免标定对不上。")
                if abs(float(info["duration_s"]) - float(old.get("duration_s") or 0)) > 0.25:
                    raise UserError("这个视频的时长和会话里的不一致，没有替换。")
                old["path"] = info["path"]
                old["missing"] = False
                old["basename"] = info["basename"]
        self._close_capture()
        return self.snapshot()

    def add_calibration_point(self, x: float, y: float) -> dict:
        with self.lock:
            video = self._require_video()
            calibration = self.state.get("calibration")
            if calibration and calibration.get("confirmed"):
                raise UserError("标定已经确认。要重来，请先点「清除标定」。")
            try:
                px, py = float(x), float(y)
            except (TypeError, ValueError):
                raise UserError("点的坐标无效。请直接点在画面上。")
            if not (0 <= px <= video["width"] and 0 <= py <= video["height"]):
                raise UserError("请点在画面里面。")
            if calibration and calibration.get("points"):
                draft = [list(point) for point in calibration["points"]]
            else:
                draft = [list(point) for point in self.state.get("calibration_draft") or []]
            if len(draft) >= 4:
                raise UserError("已经有四个点。请核对后确认，或先撤销。")
            draft.append([round(px, 1), round(py, 1)])
            self.state["calibration_draft"] = draft
            if len(draft) == 4:
                result = calibrate(draft, (video["width"], video["height"]))
                result["confirmed"] = False
                result["override_warning"] = False
                self.state["calibration"] = result
            else:
                self.state["calibration"] = None
            self.state["player"]["confirmed"] = False
        return self.snapshot()

    def undo_calibration_point(self) -> dict:
        with self.lock:
            calibration = self.state.get("calibration") or {}
            if calibration.get("points"):
                points = [list(point) for point in calibration["points"]]
            else:
                points = [list(point) for point in self.state.get("calibration_draft") or []]
            if not points:
                raise UserError("没有可撤销的点。")
            points.pop()
            self.state["calibration"] = None
            self.state["calibration_draft"] = points
            self.state["player"]["confirmed"] = False
        return self.snapshot()

    def confirm_calibration(self, override_warning: bool = False) -> dict:
        with self.lock:
            calibration = self.state.get("calibration")
            if not calibration or not calibration.get("ok"):
                message = (calibration or {}).get("message") or "请先按顺序点完四个单打场角。"
                raise UserError(message)
            if not calibration.get("reliable") and not override_warning:
                raise UserError("标定有警告。请重新点选，或勾选「我确认点位和机位无误，仍要继续」。")
            calibration["confirmed"] = True
            calibration["override_warning"] = bool(override_warning and not calibration.get("reliable"))
        return self.snapshot()

    def clear_calibration(self) -> dict:
        with self.lock:
            self.state["calibration"] = None
            self.state["calibration_draft"] = []
            self.state["player"]["confirmed"] = False
        return self.snapshot()

    def start_tracking(self) -> dict:
        with self.lock:
            if self._thread and self._thread.is_alive():
                raise UserError("正在检测，请等这一次结束。")
            if self.state.get("synthetic"):
                raise UserError("当前是合成示例，不能拿它做检测。请先清空，再导入你自己的视频。")
            video = self._require_video()
            path = video["path"]
            self.state["tracking"] = {
                "status": "running",
                "progress": 0.01,
                "message": "正在检测画面里的人。遮挡的时候不会补轨迹。",
                "error": "",
                "sample_fps": 5,
                "frame_step": None,
                "actual_dt_s": None,
                "source": "yolox",
                "model": "yolox_nano.onnx",
                "warning": "",
                "note": "",
                "tracks": [],
            }
            self.state["player"]["track_ids"] = []
            self.state["player"]["confirmed"] = False

        def work():
            try:
                result = track_players(path, progress=self._on_progress)
                with self.lock:
                    current = self.state.get("video") or {}
                    if current.get("path") == path:
                        self.state["tracking"] = result
            except (VideoError, UserError) as exc:
                self._fail_tracking(path, str(exc))
            except Exception:  # noqa: BLE001
                self._fail_tracking(path, "检测中断，没有采用不完整的轨迹。")

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()
        return self.track_status()

    def track_status(self) -> dict:
        with self.lock:
            tracking = self.state.get("tracking") or {}
            return {
                "status": tracking.get("status"),
                "progress": tracking.get("progress"),
                "message": tracking.get("message"),
                "error": tracking.get("error"),
                "track_count": len(tracking.get("tracks") or []),
            }

    def set_player(self, track_ids, label: Optional[str] = None) -> dict:
        with self.lock:
            known = {int(track["id"]) for track in self.state["tracking"].get("tracks") or []}
            chosen = []
            for raw in track_ids or []:
                try:
                    value = int(raw)
                except (TypeError, ValueError):
                    raise UserError("编号必须是整数。")
                if value not in known:
                    raise UserError(f"没有编号 {value}。请先完成检测，再从列表里选。")
                if value not in chosen:
                    chosen.append(value)
            if label is not None:
                text = str(label).strip() or "指定球员"
                if len(text) > 40:
                    raise UserError("称呼请控制在 40 字以内。这只是你起的名字，程序不识别真实身份。")
                self.state["player"]["label"] = text
            if chosen != self.state["player"]["track_ids"]:
                self.state["player"]["confirmed"] = False
            self.state["player"]["track_ids"] = chosen
        return self.snapshot()

    def confirm_player(self) -> dict:
        with self.lock:
            player = self.state["player"]
            if not player["track_ids"] and not player["manual_points"]:
                raise UserError("还没有选定编号或人工脚点，不能确认。")
            player["confirmed"] = True
        return self.snapshot()

    def clear_player(self) -> dict:
        with self.lock:
            label = self.state["player"]["label"]
            self.state["player"] = {
                "label": label,
                "track_ids": [],
                "exclusions": [],
                "manual_points": [],
                "confirmed": False,
            }
        return self.snapshot()

    def add_exclusion(self, t0, t1, note: str = "") -> dict:
        with self.lock:
            start, end = self._time_span(t0, t1)
            text = str(note or "").strip()
            if len(text) > 80:
                raise UserError("排除原因请短一些。")
            self.state["player"]["exclusions"].append({"t0": start, "t1": end, "note": text})
            self.state["player"]["confirmed"] = False
        return self.snapshot()

    def delete_exclusion(self, index: int) -> dict:
        with self.lock:
            self._pop(self.state["player"]["exclusions"], index, "没有这段排除记录。")
            self.state["player"]["confirmed"] = False
        return self.snapshot()

    def add_manual_point(self, time_s, x, y) -> dict:
        with self.lock:
            video = self._require_video()
            try:
                moment = float(time_s)
                px, py = float(x), float(y)
            except (TypeError, ValueError):
                raise UserError("脚点的时间或位置无效。")
            self._check_time(moment, video)
            if not (0 <= px <= video["width"] and 0 <= py <= video["height"]):
                raise UserError("脚点要点在画面里面。")
            self.state["player"]["manual_points"].append({
                "t": round(moment, 3), "x": round(px, 1), "y": round(py, 1),
            })
            self.state["player"]["confirmed"] = False
        return self.snapshot()

    def delete_manual_point(self, index: int) -> dict:
        with self.lock:
            self._pop(self.state["player"]["manual_points"], index, "没有这个人工脚点。")
            self.state["player"]["confirmed"] = False
        return self.snapshot()

    def add_event(self, payload: dict) -> dict:
        with self.lock:
            self._require_video()
            event = self._normalize(payload, None)
            self.state["events"].append(event)
        return self.snapshot()

    def update_event(self, event_id: str, payload: dict) -> dict:
        with self.lock:
            event = self._find_event(event_id)
            updated = self._normalize(payload, event["id"])
            event.clear()
            event.update(updated)
        return self.snapshot()

    def delete_event(self, event_id: str) -> dict:
        with self.lock:
            events = self.state["events"]
            for index, event in enumerate(events):
                if event["id"] == event_id:
                    del events[index]
                    break
            else:
                raise UserError("没有这条击球记录。")
        return self.snapshot()

    def set_event_confirmed(self, event_id: str, confirmed: bool) -> dict:
        with self.lock:
            event = self._find_event(event_id)
            event["confirmed"] = bool(confirmed)
        return self.snapshot()

    def project_point(self, x: float, y: float) -> dict:
        with self.lock:
            calibration = self.state.get("calibration")
            if not calibration or not calibration.get("ok") or not calibration.get("confirmed"):
                raise UserError("请先确认场地标定，再把画面上的点换成场地坐标。未知落点可以不标。")
            try:
                px, py = float(x), float(y)
            except (TypeError, ValueError):
                raise UserError("画面坐标无效。")
            matrix = calibration.get("homography")
            court = pixel_to_court(matrix, px, py)
            if court is None or not landing_plausible(*court):
                raise UserError("这个点映不到单打场地附近。请改点，或把落点留成未知。")
            warning = ""
            if not meters_allowed(calibration):
                warning = "标定仍有警告。这个坐标只是按你确认的四个点换算的，可能不准。"
            return {
                "x": round(court[0], 3),
                "y": round(court[1], 3),
                "warning": warning,
            }

    def analysis(self) -> dict:
        return build_profile(self.snapshot())

    def preview(self) -> dict:
        return build_preview(self.snapshot())

    def frame_jpeg(self, time_s: float) -> bytes:
        with self.lock:
            video = self._require_video()
            path = video["path"]
            fps = float(video["fps"])
            frame_count = int(video["frame_count"])
            try:
                moment = float(time_s)
            except (TypeError, ValueError):
                raise UserError("时间无效。")
            if moment < 0 or moment > float(video["duration_s"]) + 1e-3:
                raise UserError("这个时间超出了视频范围。")
            index = int(round(moment * fps))
            index = max(0, min(frame_count - 1, index))
        frame = self._read_frame(path, index)
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            raise UserError("这一帧无法显示。")
        return encoded.tobytes()

    def export_parts(self) -> dict:
        state = self.snapshot()
        profile = build_profile(state)
        heatmap = render_heatmap(profile)
        return {
            "report.html": render_html(state).encode("utf-8"),
            "summary.json": dumps_summary(state).encode("utf-8"),
            "samples.csv": samples_csv(state).encode("utf-8-sig"),
            "events.csv": events_csv(state).encode("utf-8-sig"),
            "heatmap.png": heatmap,
        }

    def export_to(self, directory: str) -> dict:
        if not directory or not str(directory).strip():
            raise UserError("请填写要保存到的文件夹。")
        if _forbidden(directory):
            raise UserError("不能写到这个位置。")
        directory = os.path.abspath(str(directory).strip().strip('"'))
        os.makedirs(directory, exist_ok=True)
        if not os.path.isdir(directory):
            raise UserError("保存位置不是文件夹。")
        written = []
        for name, content in self.export_parts().items():
            if content is None:
                continue
            target = os.path.join(directory, name)
            with open(target, "wb") as handle:
                handle.write(content)
            written.append(target)
        return {"directory": directory, "files": written}

    def save_session(self, path: str) -> dict:
        if not path or not str(path).strip():
            path = os.path.join("output", "tennis_sessions", "session.json")
        if _forbidden(path):
            raise UserError("不能把会话写到这个文件。")
        path = os.path.abspath(str(path).strip().strip('"'))
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.snapshot(), handle, ensure_ascii=False, indent=2)
        return {"path": path, "message": "会话已保存。下次可以用这个文件继续。视频本身还在原来的位置。"}

    def load_session(self, path: str) -> dict:
        if not path or not str(path).strip():
            raise UserError("请选择会话文件。")
        if _forbidden(path):
            raise UserError("不能读取这个文件。")
        path = str(path).strip().strip('"')
        if not os.path.isfile(path):
            raise UserError("找不到这个会话文件。")
        try:
            with open(path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise UserError("这个文件不是能打开的会话。") from exc
        return self.replace_session(data)

    def replace_session(self, data: dict) -> dict:
        state = _sanitize_session(data)
        with self.lock:
            self.state = state
        self._close_capture()
        return self.snapshot()

    def load_synthetic(self, directory: str) -> dict:
        try:
            state = build_synthetic(directory)
        except VideoError as exc:
            raise UserError(str(exc)) from exc
        return self.replace_session(state)

    def _on_progress(self, fraction: float, message: str) -> None:
        with self.lock:
            tracking = self.state.get("tracking") or {}
            if tracking.get("status") == "running":
                tracking["progress"] = round(float(fraction), 3)
                tracking["message"] = message

    def _fail_tracking(self, path: str, message: str) -> None:
        with self.lock:
            current = self.state.get("video") or {}
            if current.get("path") != path:
                return
            self.state["tracking"] = _idle_tracking()
            self.state["tracking"]["status"] = "error"
            self.state["tracking"]["error"] = message
            self.state["tracking"]["message"] = message

    def _require_video(self) -> dict:
        video = self.state.get("video")
        if not video or video.get("missing") or not video.get("path"):
            raise UserError("请先导入一个能打开的视频。没有视频时不会生成球员画像。")
        if not os.path.isfile(video["path"]):
            video["missing"] = True
            raise UserError("视频文件已经不在原来的位置。请用「重新连接视频」指回去，或重新导入。")
        return video

    def _probe(self, path: str) -> dict:
        if _forbidden(path or ""):
            raise UserError("这个文件名不能读取。")
        try:
            return probe_video(path)
        except VideoError as exc:
            raise UserError(str(exc)) from exc

    def _normalize(self, payload: dict, existing_id: Optional[str]) -> dict:
        video = self.state.get("video") or {}
        duration = None
        if video and not video.get("missing") and video.get("duration_s"):
            duration = float(video["duration_s"])
        if not payload.get("player_label"):
            payload = dict(payload)
            payload["player_label"] = self.state["player"]["label"]
        try:
            return normalize_event(payload, duration, existing_id)
        except RecordError as exc:
            raise UserError(str(exc)) from exc

    def _find_event(self, event_id: str) -> dict:
        for event in self.state["events"]:
            if event["id"] == event_id:
                return event
        raise UserError("没有这条击球记录。")

    def _time_span(self, t0, t1):
        video = self._require_video()
        try:
            start, end = float(t0), float(t1)
        except (TypeError, ValueError):
            raise UserError("开始和结束时间都要填数字（秒）。")
        if end <= start:
            raise UserError("结束时间要晚于开始时间。")
        self._check_time(start, video)
        self._check_time(end, video)
        return round(start, 3), round(end, 3)

    def _check_time(self, moment: float, video: dict) -> None:
        if moment < 0 or moment > float(video["duration_s"]) + 0.05:
            raise UserError("时间超出了视频范围。")

    def _pop(self, items: list, index: int, message: str) -> None:
        try:
            index = int(index)
        except (TypeError, ValueError):
            raise UserError(message)
        if index < 0 or index >= len(items):
            raise UserError(message)
        items.pop(index)

    def _read_frame(self, path: str, index: int):
        with self._capture_lock:
            if self._capture is None or self._capture_path != path or not self._capture.isOpened():
                if self._capture is not None:
                    self._capture.release()
                self._capture = cv2.VideoCapture(path)
                self._capture_path = path
            self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = self._capture.read()
            if not ok or frame is None:
                self._capture.release()
                self._capture = cv2.VideoCapture(path)
                self._capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = self._capture.read()
            if not ok or frame is None:
                raise UserError("这个时间点读不出画面。可以换一个时间，或确认视频没有损坏。")
            return frame

    def _close_capture(self) -> None:
        with self._capture_lock:
            if self._capture is not None:
                self._capture.release()
            self._capture = None
            self._capture_path = None


def _safe_filename(name: str) -> str:
    base = os.path.basename(str(name or "")).replace("\x00", "")
    if not base or _forbidden(base):
        return "video.mp4"
    cleaned = "".join(ch if ch.isalnum() or ch in "._- " else "_" for ch in base)
    return cleaned[:80] or "video.mp4"


def _sanitize_session(data: dict) -> dict:
    if not isinstance(data, dict) or data.get("schema") != 1:
        raise UserError("这个会话文件不是本工具能打开的格式。")
    state = blank_state()
    state["synthetic"] = bool(data.get("synthetic"))
    video = data.get("video")
    if isinstance(video, dict) and video.get("path"):
        path = str(video["path"])
        if _forbidden(path):
            raise UserError("会话里的视频路径不能读取。")
        if os.path.isfile(path):
            try:
                probed = probe_video(path)
            except VideoError as exc:
                raise UserError(str(exc)) from exc
            if video.get("width") and int(probed["width"]) != int(video["width"]):
                raise UserError("会话里的视频尺寸和磁盘上的文件不一致，没有打开。")
            if video.get("duration_s") and abs(float(probed["duration_s"]) - float(video["duration_s"])) > 0.25:
                raise UserError("会话里的视频时长和磁盘上的文件不一致，没有打开。")
            state["video"] = probed
        else:
            state["video"] = {
                "path": path,
                "basename": video.get("basename") or os.path.basename(path),
                "width": video.get("width"),
                "height": video.get("height"),
                "fps": video.get("fps"),
                "frame_count": video.get("frame_count"),
                "duration_s": video.get("duration_s"),
                "missing": True,
            }
    calibration = data.get("calibration")
    if isinstance(calibration, dict):
        state["calibration"] = calibration
    draft = data.get("calibration_draft")
    if isinstance(draft, list):
        state["calibration_draft"] = draft
    tracking = data.get("tracking")
    if isinstance(tracking, dict) and tracking.get("status") in ("idle", "done", "error"):
        tracking = dict(tracking)
        tracking["tracks"] = tracking.get("tracks") or []
        state["tracking"] = tracking
    player = data.get("player") if isinstance(data.get("player"), dict) else {}
    state["player"]["label"] = str(player.get("label") or "指定球员")[:40] or "指定球员"
    state["player"]["track_ids"] = []
    known = {int(track["id"]) for track in state["tracking"].get("tracks") or []}
    for raw in player.get("track_ids") or []:
        try:
            value = int(raw)
        except (TypeError, ValueError):
            continue
        if value in known and value not in state["player"]["track_ids"]:
            state["player"]["track_ids"].append(value)
    state["player"]["exclusions"] = []
    for item in player.get("exclusions") or []:
        try:
            start, end = float(item["t0"]), float(item["t1"])
        except (TypeError, ValueError, KeyError):
            continue
        if end > start:
            state["player"]["exclusions"].append({
                "t0": round(start, 3), "t1": round(end, 3), "note": str(item.get("note") or "")[:80],
            })
    state["player"]["manual_points"] = []
    for item in player.get("manual_points") or []:
        try:
            state["player"]["manual_points"].append({
                "t": round(float(item["t"]), 3),
                "x": round(float(item["x"]), 1),
                "y": round(float(item["y"]), 1),
            })
        except (TypeError, ValueError, KeyError):
            continue
    state["player"]["confirmed"] = bool(player.get("confirmed")) and (
        bool(state["player"]["track_ids"]) or bool(state["player"]["manual_points"])
    )
    duration = None
    if state["video"] and not state["video"].get("missing") and state["video"].get("duration_s"):
        duration = float(state["video"]["duration_s"])
    for raw in data.get("events") or []:
        try:
            state["events"].append(normalize_event(raw, duration, raw.get("id")))
        except RecordError as exc:
            raise UserError(f"会话里有一条击球记录无法读取：{exc}") from exc
    return state
