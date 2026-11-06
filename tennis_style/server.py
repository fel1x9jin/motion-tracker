"""本地中文页面。只监听本机，视频和会话不出这台电脑。"""
from __future__ import annotations

import argparse
import json
import os
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from tennis_style import __version__
from tennis_style.app import TennisApp, UserError

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(PACKAGE_DIR, "static")
UPLOAD_DIR = os.path.join("output", "tennis_uploads")


def main():
    parser = argparse.ArgumentParser(description="网球单打打法画像（本地）")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        raise SystemExit("为避免视频被局域网访问，只允许绑定 127.0.0.1。")
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.app = TennisApp()
    url = f"http://{args.host}:{args.port}/"
    print(f"网球打法画像 {__version__} 已在本机打开：{url}")
    print("关掉这个窗口就会停止。视频不会上传到网上。")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.server_close()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def do_DELETE(self):
        self._route("DELETE")

    def _route(self, method: str):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        app = self.server.app
        try:
            if method == "GET" and path == "/":
                self._file(os.path.join(STATIC_DIR, "index.html"), "text/html; charset=utf-8")
                return
            if method == "GET" and path.startswith("/static/"):
                name = os.path.basename(path)
                kind = "text/css; charset=utf-8" if name.endswith(".css") else "text/javascript; charset=utf-8"
                target = os.path.join(STATIC_DIR, name)
                if not os.path.isfile(target):
                    raise UserError("找不到页面文件。")
                self._file(target, kind)
                return
            if method == "GET" and path == "/api/state":
                self._json(app.snapshot())
                return
            if method == "GET" and path == "/api/track/status":
                self._json(app.track_status())
                return
            if method == "GET" and path == "/api/analysis":
                self._json(app.analysis())
                return
            if method == "GET" and path == "/api/preview":
                self._json(app.preview())
                return
            if method == "GET" and path == "/api/frame":
                moment = float(query.get("t", ["0"])[0])
                body = app.frame_jpeg(moment)
                self._bytes(body, "image/jpeg")
                return
            if method == "GET" and path.startswith("/api/export/"):
                name = path.split("/")[-1]
                parts = app.export_parts()
                if name not in parts or parts[name] is None:
                    raise UserError("现在没有这个文件。没有足够数据时不会另造一张图。")
                types = {
                    "report.html": "text/html; charset=utf-8",
                    "summary.json": "application/json; charset=utf-8",
                    "samples.csv": "text/csv; charset=utf-8",
                    "events.csv": "text/csv; charset=utf-8",
                    "heatmap.png": "image/png",
                }
                self._bytes(parts[name], types[name], download=name)
                return
            if method == "POST" and path == "/api/reset":
                self._json(app.reset())
                return
            if method == "POST" and path == "/api/video":
                length = int(self.headers.get("Content-Length") or 0)
                filename = unquote(query.get("name", ["video.mp4"])[0])
                self._json(app.save_upload(filename, self.rfile, length, UPLOAD_DIR))
                return
            if method == "POST" and path == "/api/video/path":
                self._json(app.set_video_path(self._body().get("path", "")))
                return
            if method == "POST" and path == "/api/video/relink":
                self._json(app.relink_video(self._body().get("path", "")))
                return
            if method == "POST" and path == "/api/calibration/point":
                body = self._body()
                self._json(app.add_calibration_point(body.get("x"), body.get("y")))
                return
            if method == "POST" and path == "/api/calibration/undo":
                self._json(app.undo_calibration_point())
                return
            if method == "POST" and path == "/api/calibration/confirm":
                self._json(app.confirm_calibration(bool(self._body().get("override_warning"))))
                return
            if method == "POST" and path == "/api/calibration/clear":
                self._json(app.clear_calibration())
                return
            if method == "POST" and path == "/api/track/start":
                self._json(app.start_tracking())
                return
            if method == "POST" and path == "/api/player":
                body = self._body()
                self._json(app.set_player(body.get("track_ids") or [], body.get("label")))
                return
            if method == "POST" and path == "/api/player/confirm":
                self._json(app.confirm_player())
                return
            if method == "POST" and path == "/api/player/clear":
                self._json(app.clear_player())
                return
            if method == "POST" and path == "/api/player/exclusion":
                body = self._body()
                self._json(app.add_exclusion(body.get("t0"), body.get("t1"), body.get("note") or ""))
                return
            if method == "DELETE" and path == "/api/player/exclusion":
                self._json(app.delete_exclusion(query.get("index", ["-1"])[0]))
                return
            if method == "POST" and path == "/api/player/manual":
                body = self._body()
                self._json(app.add_manual_point(body.get("t"), body.get("x"), body.get("y")))
                return
            if method == "DELETE" and path == "/api/player/manual":
                self._json(app.delete_manual_point(query.get("index", ["-1"])[0]))
                return
            if method == "POST" and path == "/api/events":
                self._json(app.add_event(self._body()))
                return
            if method == "POST" and path.startswith("/api/events/") and path.endswith("/confirm"):
                event_id = path.split("/")[3]
                self._json(app.set_event_confirmed(event_id, bool(self._body().get("confirmed"))))
                return
            if method == "POST" and path.startswith("/api/events/"):
                event_id = path.split("/")[3]
                self._json(app.update_event(event_id, self._body()))
                return
            if method == "DELETE" and path.startswith("/api/events/"):
                event_id = path.split("/")[3]
                self._json(app.delete_event(event_id))
                return
            if method == "POST" and path == "/api/project":
                body = self._body()
                self._json(app.project_point(body.get("x"), body.get("y")))
                return
            if method == "POST" and path == "/api/export/save":
                self._json(app.export_to(self._body().get("directory") or ""))
                return
            if method == "POST" and path == "/api/session/save":
                self._json(app.save_session((self._body() or {}).get("path") or ""))
                return
            if method == "POST" and path == "/api/session/load":
                self._json(app.load_session(self._body().get("path") or ""))
                return
            if method == "POST" and path == "/api/session/upload":
                self._json(app.replace_session(self._body()))
                return
            if method == "POST" and path == "/api/synthetic":
                directory = os.path.join("output", "tennis_synthetic")
                self._json(app.load_synthetic(directory))
                return
            raise UserError("没有这个功能。")
        except UserError as exc:
            self._json({"error": str(exc)}, 400)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            self._json({"error": "程序内部出错，没有生成分析结果。"}, 500)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise UserError("没有填写内容。")
        if length > 8 * 1024 * 1024:
            raise UserError("提交的内容太大。")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise UserError("提交的内容无法识别。") from exc
        if not isinstance(data, dict):
            raise UserError("提交的内容格式不对。")
        return data

    def _json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._bytes(body, "application/json; charset=utf-8", status=status)

    def _bytes(self, body: bytes, content_type: str, status: int = 200, download: str = ""):
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", f"attachment; filename=\"{download}\"")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: str, content_type: str):
        with open(path, "rb") as handle:
            body = handle.read()
        self._bytes(body, content_type)
