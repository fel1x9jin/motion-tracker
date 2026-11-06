import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from tennis_style.app import TennisApp, UserError
from tennis_style.events import RecordError, normalize_event
from tennis_style.server import Handler
from http.server import ThreadingHTTPServer


class EventTests(unittest.TestCase):
    def test_rejects_empty_and_unknown_stroke(self):
        with self.assertRaises(RecordError):
            normalize_event({"time_s": "", "stroke": "正手"}, 10)
        with self.assertRaises(RecordError):
            normalize_event({"time_s": 1, "stroke": "扣杀"}, 10)
        with self.assertRaises(RecordError):
            normalize_event({"time_s": 30, "stroke": "正手"}, 10)
        event = normalize_event({"time_s": 1.2, "stroke": "发球", "landing": None}, 10)
        self.assertFalse(event["confirmed"])
        self.assertIsNone(event["landing"])


class AppFlowTests(unittest.TestCase):
    def test_blank_then_bad_video_then_edit_save(self):
        app = TennisApp()
        profile = app.analysis()
        self.assertFalse(profile["generated"])
        with self.assertRaises(UserError):
            app.set_video_path("")
        with self.assertRaises(UserError):
            app.set_video_path(os.path.join(tempfile.gettempdir(), "missing-tennis.mp4"))
        empty = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        empty.close()
        try:
            with self.assertRaises(UserError) as raised:
                app.set_video_path(empty.name)
            self.assertIn("空", str(raised.exception))
        finally:
            os.remove(empty.name)

    def test_synthetic_flow_is_labeled_and_gaps_are_excluded(self):
        app = TennisApp()
        with tempfile.TemporaryDirectory() as directory:
            state = app.load_synthetic(directory)
            self.assertTrue(state["synthetic"])
            self.assertEqual(state["tracking"]["source"], "synthetic")
            profile = app.analysis()
            self.assertTrue(profile["generated"])
            self.assertTrue(profile["synthetic"])
            self.assertIsNone(profile["movement"]["distance_m"])
            self.assertEqual(profile["strokes"]["counts"]["正手"], 8)
            self.assertEqual(profile["strokes"]["counts"]["反手"], 2)
            self.assertEqual(profile["rallies"]["complete_count"], 3)
            self.assertEqual(profile["rallies"]["median_s"], 4)
            from tennis_style.analysis import classify_points
            classified = classify_points(app.snapshot())
            self.assertLess(classified["distance_m_internal"], 2.0)
            self.assertGreater(classified["distance_m_internal"], 1.2)
            self.assertLess(classified["valid_time_s"], 8)
            page = app.export_parts()["report.html"].decode("utf-8")
            self.assertIn("合成测试", page)
            self.assertIn("不输出移动距离", page)
            self.assertNotIn("近似移动距离估计为", page)
            self.assertIn("不给进攻型", page)
            self.assertNotIn("进攻型球员", page)
            self.assertNotIn("防守型球员", page)

            # 取消确认后，报告不再把这些数字当成画像。
            app.state["player"]["confirmed"] = False
            for event in app.state["events"]:
                event["confirmed"] = False
            hidden = app.export_parts()["report.html"].decode("utf-8")
            self.assertIn("没有生成球员画像", hidden)
            self.assertNotIn("可计入停留的时间", hidden)

            app.state["player"]["confirmed"] = True
            for event in app.state["events"]:
                if event["id"] in ("fh1", "bh1"):
                    event["confirmed"] = True
            updated = app.update_event("fh1", {
                "time_s": 1.25, "stroke": "切削", "rally_id": "r1", "rally_mark": "开始",
                "confirmed": True, "landing": None, "note": "改过",
            })
            changed = next(item for item in updated["events"] if item["id"] == "fh1")
            self.assertEqual(changed["stroke"], "切削")
            self.assertEqual(changed["note"], "改过")
            app.delete_event("bh1")
            self.assertFalse(any(item["id"] == "bh1" for item in app.snapshot()["events"]))
            path = os.path.join(directory, "session.json")
            app.save_session(path)
            other = TennisApp()
            loaded = other.load_session(path)
            self.assertTrue(loaded["synthetic"])
            self.assertFalse(any(item["id"] == "bh1" for item in loaded["events"]))
            self.assertEqual(next(item["stroke"] for item in loaded["events"] if item["id"] == "fh1"), "切削")
            with self.assertRaises(UserError):
                other.start_tracking()

    def test_http_empty_state_and_empty_upload(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.app = TennisApp()
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/") as response:
                page = response.read().decode("utf-8")
            self.assertIn("还没有视频", page)
            self.assertIn("合成示例", page)
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/video/path",
                data=json.dumps({"path": ""}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with self.assertRaises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(request)
            body = json.loads(raised.exception.read().decode("utf-8"))
            self.assertIn("视频", body["error"])
            empty = urllib.request.Request(f"http://127.0.0.1:{port}/api/video?name=empty.mp4", data=b"")
            # data=b"" may omit the body; send an explicit zero-length header via urlopen of empty bytes.
            empty = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/video?name=empty.mp4",
                data=b"",
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as raised:
                urllib.request.urlopen(empty)
            body = json.loads(raised.exception.read().decode("utf-8"))
            self.assertTrue(body["error"])
        finally:
            server.shutdown()


if __name__ == "__main__":
    unittest.main()
