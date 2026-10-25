#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
server.py —— 把 motion_tracker 包成一个 HTTP 接口，方便你的网站 / App / 其他程序对接。
只用 Python 标准库，不需要额外安装。

启动
  python server.py                 # 默认 http://localhost:8000 ，浏览器打开就是测试页
  python server.py --port 9000 --host 0.0.0.0

接口
  POST /api/track?detector=motion|face|yolo&camera=auto&small=false&line=x1,y1,x2,y2&calib=x1,y1,x2,y2,米&classes=person,car&stride=1
       请求体 = 视频文件本身（二进制）。返回 {"job_id": "...", "status_url": "/api/jobs/<id>"}
  GET  /api/jobs/<id>                   → 状态 / 进度 / 结果汇总 / 结果文件链接
  GET  /api/jobs/<id>/files/<文件名>      → 下载结果（annotated.mp4 / tracks.csv / summary.json / trajectories.png）

前端调用示例（JavaScript）
  const r = await fetch("http://localhost:8000/api/track?detector=motion", { method: "POST", body: file });
  const { status_url } = await r.json();
  // 每秒查一次 status_url，status 变成 "done" 后读取 summary 和 files
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from motion_tracker import TrackerConfig, parse_calib, parse_line, track_video

JOBS_DIR = os.path.abspath("jobs")
MAX_UPLOAD_MB = 1024
RESULT_FILES = {"annotated.mp4", "tracks.csv", "summary.json", "trajectories.png"}

JOBS: dict = {}
LOCK = threading.Lock()
WORKER = ThreadPoolExecutor(max_workers=1)      # 一次处理一个视频，避免把 CPU 占满


def _config_from_query(q: dict) -> TrackerConfig:
    g = lambda k, d=None: q.get(k, [d])[0]
    cfg = TrackerConfig(
        detector=g("detector", "motion"),
        camera=g("camera", "auto"),
        stride=int(g("stride", 1)),
        sensitivity=float(g("sensitivity", 1.0)),
        min_move=float(g("min_move", 0.5)),
        count_static=g("count_static", "false").lower() in ("1", "true", "yes"),
        small_objects=g("small", "false").lower() in ("1", "true", "yes"),
        yolo_classes=[c.strip() for c in g("classes").split(",")] if g("classes") else None,
        line=parse_line(g("line")) if g("line") else None,
        meters_per_pixel=parse_calib(g("calib")) if g("calib") else (float(g("mpp")) if g("mpp") else None),
    )
    return cfg.validate()


def _run_job(job_id: str, video_path: str, cfg: TrackerConfig, max_seconds):
    job = JOBS[job_id]
    job["status"] = "running"
    out_dir = os.path.dirname(video_path)

    def prog(done, total, elapsed):
        job["progress"] = round(done / total, 3) if total else None
        job["elapsed_s"] = round(elapsed, 1)

    try:
        summary = track_video(video_path, out_dir=out_dir, config=cfg, progress=prog, max_seconds=max_seconds)
        job.update(status="done", progress=1.0, summary=summary,
                   files={k: f"/api/jobs/{job_id}/files/{v}" for k, v in summary["files"].items()})
    except Exception as e:                      # noqa: BLE001 —— 任何错误都返回给调用方
        job.update(status="error", error=str(e))
        traceback.print_exc()
    finally:
        try:
            os.remove(video_path)               # 原视频处理完就删，只留结果
        except OSError:
            pass


class Handler(BaseHTTPRequestHandler):
    server_version = "MotionTracker/1.0"

    # ---- 小工具 ----
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Range")
        self.send_header("Access-Control-Expose-Headers", "Content-Range, Content-Length")

    def _json(self, code: int, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):         # 安静一点：只打印错误
        if args and str(args[1]).startswith(("4", "5")):
            super().log_message(fmt, *args)

    # ---- 路由 ----
    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            body = TEST_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})", path)
        if m:
            job = JOBS.get(m.group(1))
            return self._json(200, job) if job else self._json(404, {"error": "没有这个任务"})
        m = re.fullmatch(r"/api/jobs/([0-9a-f]{12})/files/([\w.]+)", path)
        if m:
            return self._send_file(m.group(1), m.group(2))
        if path == "/api/health":
            return self._json(200, {"ok": True})
        self._json(404, {"error": "接口不存在"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/api/track":
            return self._json(404, {"error": "接口不存在"})
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return self._json(400, {"error": "请求体是空的：把视频文件作为 POST 的 body 发送"})
        if length > MAX_UPLOAD_MB * 1024 * 1024:
            return self._json(413, {"error": f"视频太大（上限 {MAX_UPLOAD_MB} MB）"})
        q = parse_qs(u.query)
        try:
            cfg = _config_from_query(q)
            max_seconds = float(q["max_seconds"][0]) if "max_seconds" in q else None
        except (ValueError, TypeError) as e:
            return self._json(400, {"error": f"参数错误：{e}"})

        job_id = uuid.uuid4().hex[:12]
        job_dir = os.path.join(JOBS_DIR, job_id)
        os.makedirs(job_dir, exist_ok=True)
        ext = os.path.splitext(q.get("filename", ["video.mp4"])[0])[1] or ".mp4"
        video_path = os.path.join(job_dir, "input" + re.sub(r"[^\w.]", "", ext)[:8])
        remaining = length
        with open(video_path, "wb") as fh:
            while remaining > 0:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                fh.write(chunk)
                remaining -= len(chunk)
        if remaining:
            shutil.rmtree(job_dir, ignore_errors=True)
            return self._json(400, {"error": "上传中断"})

        with LOCK:
            JOBS[job_id] = {"job_id": job_id, "status": "queued", "progress": 0.0, "created": time.time()}
        WORKER.submit(_run_job, job_id, video_path, cfg, max_seconds)
        self._json(202, {"job_id": job_id, "status_url": f"/api/jobs/{job_id}"})

    def _send_file(self, job_id: str, name: str):
        if name not in RESULT_FILES:
            return self._json(404, {"error": "没有这个文件"})
        fp = os.path.join(JOBS_DIR, job_id, name)
        if not os.path.isfile(fp):
            return self._json(404, {"error": "文件还没生成"})
        size = os.path.getsize(fp)
        ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
        if name.endswith(".csv"):
            ctype = "text/csv; charset=utf-8"
        start, end = 0, size - 1
        rng = self.headers.get("Range")        # 支持 Range：<video> 可以拖动进度条
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else size - 1
            else:
                start = max(0, size - int(m.group(2)))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        else:
            self.send_response(200)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        with open(fp, "rb") as fh:
            fh.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = fh.read(min(1 << 20, left))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)


TEST_PAGE = r"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Motion Tracker</title>
<style>
:root{--bg:#f6f6f4;--card:#fff;--fg:#1d1d1b;--mut:#6b6b66;--acc:#1f7a5a;--line:#e3e3df}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--card:#1e1e1c;--fg:#ecece8;--mut:#9a9a94;--acc:#4cc38a;--line:#2e2e2b}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 -apple-system,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:860px;margin:0 auto;padding:28px 16px 60px}h1{font-size:22px;margin:0 0 4px}p.sub{color:var(--mut);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;margin-bottom:16px}
label{display:block;font-size:13px;color:var(--mut);margin:10px 0 4px}input,select{width:100%;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:600px){.row{grid-template-columns:1fr}}
button{margin-top:16px;background:var(--acc);color:#fff;border:0;border-radius:8px;padding:10px 18px;font:inherit;font-weight:600;cursor:pointer}button:disabled{opacity:.5}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:12px}.bar i{display:block;height:100%;width:0;background:var(--acc);transition:width .3s}
video,img{width:100%;border-radius:8px;margin-top:10px}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:8px}
.stat{border:1px solid var(--line);border-radius:8px;padding:10px}.stat b{display:block;font-size:22px}.stat span{color:var(--mut);font-size:12px}
table{width:100%;border-collapse:collapse;font-size:13px;margin-top:10px}td,th{text-align:left;padding:6px;border-bottom:1px solid var(--line)}
a{color:var(--acc)}#msg{color:var(--mut);margin-top:8px;font-size:13px}
</style></head><body><main>
<h1>运动物体追踪</h1><p class="sub">上传视频 → 自动框出会动的物体、编号计数、画轨迹、算速度和方向</p>
<div class="card">
  <label>视频文件</label><input type="file" id="f" accept="video/*">
  <div class="row">
    <div><label>检测方式</label><select id="detector"><option value="motion">motion：任何会动的东西</option><option value="face">face：人脸</option><option value="yolo">yolo：按类别识别（需装 ultralytics）</option></select></div>
    <div><label>镜头</label><select id="camera"><option value="auto">自动判断</option><option value="fixed">固定机位（三脚架）</option><option value="moving">手持 / 会晃</option></select></div>
  </div>
  <div class="row">
    <div><label>越线计数的线 x1,y1,x2,y2（可空）</label><input id="line" placeholder="例如 0,600,1920,600"></div>
    <div><label>速度标定 x1,y1,x2,y2,米（可空）</label><input id="calib" placeholder="例如 200,900,1700,900,10"></div>
  </div>
  <div class="row">
    <div><label>yolo 类别（可空）</label><input id="classes" placeholder="例如 person,car,sports ball"></div>
    <div><label>每隔几帧处理一次</label><select id="stride"><option>1</option><option>2</option><option>3</option></select></div>
  </div>
  <label style="display:flex;gap:8px;align-items:center;margin-top:12px"><input type="checkbox" id="small" style="width:auto"> 物体很小很密（俯拍人群、远处的球）</label>
  <button id="go">开始分析</button>
  <div class="bar"><i id="bar"></i></div><div id="msg"></div>
</div>
<div class="card" id="res" hidden>
  <div class="stats" id="stats"></div>
  <video id="vid" controls playsinline></video>
  <img id="traj" alt="轨迹总览">
  <table id="tbl"></table>
  <p id="links"></p>
</div>
<script>
const $ = id => document.getElementById(id);
$("go").onclick = async () => {
  const file = $("f").files[0]; if (!file) { $("msg").textContent = "先选一个视频"; return; }
  const p = new URLSearchParams({detector:$("detector").value, camera:$("camera").value, stride:$("stride").value, filename:file.name, small:$("small").checked});
  for (const k of ["line","calib","classes"]) if ($(k).value.trim()) p.set(k, $(k).value.trim());
  $("go").disabled = true; $("res").hidden = true; $("msg").textContent = "上传中…"; $("bar").style.width = "0";
  try {
    const r = await fetch("/api/track?" + p, {method:"POST", body:file});
    const j = await r.json(); if (!r.ok) throw new Error(j.error);
    while (true) {
      await new Promise(s => setTimeout(s, 1000));
      const s = await (await fetch(j.status_url)).json();
      if (s.status === "error") throw new Error(s.error);
      $("bar").style.width = ((s.progress || 0) * 100) + "%";
      $("msg").textContent = s.status === "queued" ? "排队中…" : `处理中 ${Math.round((s.progress||0)*100)}%`;
      if (s.status === "done") { show(s); break; }
    }
  } catch (e) { $("msg").textContent = "出错了：" + e.message; }
  $("go").disabled = false;
};
function show(s) {
  const r = s.summary, kmh = r.objects.length && r.objects[0].avg_speed_km_h !== undefined;
  const st = [["运动物体总数", r.total_moving_objects], ["同一画面最多", r.max_on_screen], ["视频时长", r.video.duration_s + " s"]];
  if (r.line_crossing) for (const [k,v] of Object.entries(r.line_crossing)) if (k !== "line") st.push(["越线 " + k, v]);
  $("stats").innerHTML = st.map(([a,b]) => `<div class="stat"><b>${b}</b><span>${a}</span></div>`).join("");
  $("vid").src = s.files.video; $("traj").src = s.files.trajectories;
  $("tbl").innerHTML = "<tr><th>#</th><th>类别</th><th>出现</th><th>平均速度</th><th>主方向</th></tr>" + r.objects.map(o =>
    `<tr><td>${o.id}</td><td>${o.label}</td><td>${o.first_seen_s}s → ${o.last_seen_s}s</td><td>${kmh ? o.avg_speed_km_h + " km/h" : o.avg_speed_px_s + " px/s"}</td><td>${o.main_direction}</td></tr>`).join("");
  $("links").innerHTML = Object.entries(s.files).map(([k,u]) => `<a href="${u}" download>${u.split("/").pop()}</a>`).join(" · ");
  $("res").hidden = false; $("msg").textContent = `完成（用时 ${r.video.processing_time_s}s）`;
}
</script></main></body></html>"""


def main():
    global JOBS_DIR
    ap = argparse.ArgumentParser(description="motion_tracker HTTP 接口")
    ap.add_argument("--host", default="127.0.0.1", help="监听地址（局域网访问用 0.0.0.0）")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--jobs-dir", default="jobs", help="结果保存目录")
    a = ap.parse_args()
    JOBS_DIR = os.path.abspath(a.jobs_dir)
    os.makedirs(JOBS_DIR, exist_ok=True)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"运动追踪服务已启动：http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}")
    print("浏览器打开上面的地址可以直接上传视频测试；Ctrl+C 停止")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
