import os
import tempfile
import unittest

import cv2

from tennis_style.analysis import build_profile, classify_points
from tennis_style.court import calibrate, court_to_pixel
from tennis_style.report import render_html, samples_csv
from tennis_style.tracking import probe_video


CORNERS = [(20, 200), (300, 200), (300, 30), (20, 30)]


def write_video(directory, frames=8, fps=8, size=(320, 240)):
    path = os.path.join(directory, "blank.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("无法写出测试视频")
    for _ in range(frames):
        writer.write(__import__("numpy").zeros((size[1], size[0], 3), dtype="uint8"))
    writer.release()
    return probe_video(path)


def calibrated(video, confirmed=True, reliable_override=False):
    result = calibrate(CORNERS, (video["width"], video["height"]))
    if not result["ok"]:
        raise AssertionError(result["message"])
    result["confirmed"] = confirmed
    result["override_warning"] = reliable_override
    return result


def foot(calibration, court_x, court_y, time_s, track_id=1, low=False):
    pixel = court_to_pixel(calibration["homography"], court_x, court_y)
    return {
        "t": time_s,
        "frame": int(time_s * 8),
        "track_id": track_id,
        "conf": 0.2 if low else 0.9,
        "x": pixel[0],
        "y": pixel[1],
        "box": [pixel[0] - 8, pixel[1] - 30, pixel[0] + 8, pixel[1]],
        "low_conf": low,
    }


def state_with(video, calibration, samples, events=None, confirmed=True, track_ids=None, exclusions=None):
    by_track = {}
    for sample in samples:
        by_track.setdefault(sample["track_id"], []).append(sample)
    tracks = []
    for track_id, bucket in by_track.items():
        bucket.sort(key=lambda item: item["t"])
        tracks.append({
            "id": track_id,
            "t_first": bucket[0]["t"],
            "t_last": bucket[-1]["t"],
            "sample_count": len(bucket),
            "low_conf_count": sum(1 for item in bucket if item["low_conf"]),
            "median_conf": 0.9,
            "miss_count": 0,
            "miss_examples": [],
            "samples": bucket,
        })
    return {
        "schema": 1,
        "synthetic": False,
        "video": video,
        "calibration": calibration,
        "tracking": {"status": "done", "tracks": tracks},
        "player": {
            "label": "测试球员",
            "track_ids": list(by_track if track_ids is None else track_ids),
            "exclusions": exclusions or [],
            "manual_points": [],
            "confirmed": confirmed,
        },
        "events": events or [],
    }


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.video = write_video(self.tmp.name, frames=16, fps=8)
        self.calibration = calibrated(self.video)

    def tearDown(self):
        self.tmp.cleanup()

    def test_gap_and_speed_do_not_add_distance_or_dwell(self):
        samples = [
            foot(self.calibration, 2, 1.0, 0.0),
            foot(self.calibration, 2, 1.2, 0.2),
            foot(self.calibration, 2, 8.0, 2.0),
            foot(self.calibration, 2, 1.0, 3.0),
            foot(self.calibration, 2, 6.0, 3.2),
        ]
        classified = classify_points(state_with(self.video, self.calibration, samples))
        self.assertLess(classified["distance_m_internal"], 0.35)
        self.assertAlmostEqual(classified["valid_time_s"], 0.2, delta=0.05)
        self.assertTrue(any(item["reason"] == "gap" for item in classified["breaks"]))
        self.assertTrue(any(item["reason"] == "speed" for item in classified["breaks"]))
        profile = build_profile(state_with(self.video, self.calibration, samples))
        self.assertTrue(profile["generated"])
        self.assertIsNone(profile["movement"]["distance_m"])
        self.assertFalse(profile["movement"]["distance_published"])
        text = "\n".join(profile["paragraphs"])
        self.assertIn("不输出移动距离", text)
        self.assertNotIn("近似移动距离估计为", text)

    def test_enough_samples_publish_distance_as_estimate(self):
        samples = []
        for index in range(51):
            time_s = round(index * 0.2, 3)
            samples.append(foot(self.calibration, 3, 1 + time_s * 0.2, time_s))
        profile = build_profile(state_with(self.video, self.calibration, samples))
        self.assertTrue(profile["movement"]["distance_published"])
        self.assertAlmostEqual(profile["movement"]["distance_m"], 2.0, delta=0.15)
        text = "\n".join(profile["paragraphs"])
        self.assertIn("近似移动距离估计为", text)
        self.assertIn("估计值", text)
        self.assertGreaterEqual(profile["movement"]["valid_time_s"], 8)

    def test_low_conf_off_court_overlap_and_exclusion_are_not_counted(self):
        samples = [
            foot(self.calibration, 2, 1, 0.0, low=True),
            foot(self.calibration, 2, 1.2, 0.2, low=True),
            foot(self.calibration, 4, -10, 1.0),
            foot(self.calibration, 2, 1, 2.0, track_id=1),
            foot(self.calibration, 6, 10, 2.05, track_id=2),
            foot(self.calibration, 2, 1, 4.0),
            foot(self.calibration, 2, 1.2, 4.2),
        ]
        data = state_with(
            self.video, self.calibration, samples,
            exclusions=[{"t0": 3.9, "t1": 4.3, "note": "认错"}],
        )
        classified = classify_points(data)
        self.assertEqual(classified["court_valid_count"], 0)
        self.assertEqual(classified["distance_m_internal"], 0)
        self.assertGreater(classified["rows"] and sum(1 for row in classified["rows"] if row["low_conf"]), 0)
        self.assertTrue(any(row["off_court"] for row in classified["rows"]))
        self.assertTrue(any(row["overlap"] for row in classified["rows"]))
        self.assertTrue(any(row["in_exclusion"] for row in classified["rows"]))

    def test_unconfirmed_events_and_open_rallies_do_not_create_style(self):
        events = [
            {"id": "a", "time_s": 1, "stroke": "正手", "player_label": "测试球员",
             "landing": None, "rally_id": "1", "rally_mark": "开始", "confirmed": False, "note": ""},
            {"id": "b", "time_s": 2, "stroke": "反手", "player_label": "测试球员",
             "landing": None, "rally_id": "1", "rally_mark": "结束", "confirmed": True, "note": ""},
        ]
        # 只有未确认时，连球员都没确认，不能出画像。
        bare = {
            "synthetic": False,
            "video": self.video,
            "calibration": None,
            "tracking": {"tracks": []},
            "player": {"label": "测试球员", "track_ids": [], "exclusions": [], "manual_points": [], "confirmed": False},
            "events": [events[0]],
        }
        refused = build_profile(bare)
        self.assertFalse(refused["generated"])
        self.assertIn("未确认", refused["reason"])
        html = render_html(bare)
        self.assertIn("没有生成球员画像", html)
        self.assertNotIn("近似移动距离估计为", html)
        self.assertIn("不给进攻型", html)
        self.assertNotIn("进攻型球员", html)

        # 已确认的结束如果没有已确认的开始，不算回合时长。反手 1 次，正手仍是 0。
        confirmed = dict(bare)
        confirmed["events"] = events
        profile = build_profile(confirmed)
        self.assertTrue(profile["generated"])
        self.assertEqual(profile["strokes"]["counts"]["正手"], 0)
        self.assertEqual(profile["strokes"]["counts"]["反手"], 1)
        self.assertEqual(profile["rallies"]["complete_count"], 0)
        self.assertIsNone(profile["rallies"]["median_s"])

    def test_three_rallies_report_duration_without_attack_labels(self):
        events = []
        for index, (start, end) in enumerate(((1, 4), (5, 9), (10, 15)), start=1):
            events.append({
                "id": f"s{index}", "time_s": start, "stroke": "发球", "player_label": "测试球员",
                "landing": None, "rally_id": str(index), "rally_mark": "开始", "confirmed": True, "note": "",
            })
            events.append({
                "id": f"e{index}", "time_s": end, "stroke": "正手", "player_label": "测试球员",
                "landing": None, "rally_id": str(index), "rally_mark": "结束", "confirmed": True, "note": "",
            })
        events.append({
            "id": "open", "time_s": 2, "stroke": "切削", "player_label": "测试球员",
            "landing": None, "rally_id": "9", "rally_mark": "开始", "confirmed": True, "note": "",
        })
        data = {
            "synthetic": False,
            "video": self.video,
            "calibration": None,
            "tracking": {"tracks": []},
            "player": {"label": "<b>", "track_ids": [], "exclusions": [], "manual_points": [], "confirmed": False},
            "events": events,
        }
        profile = build_profile(data)
        self.assertEqual(profile["rallies"]["complete_count"], 3)
        self.assertEqual(profile["rallies"]["median_s"], 4)
        self.assertIn("中位时长", profile["rallies"]["tendency"])
        text = "\n".join(profile["paragraphs"])
        self.assertNotIn("进攻型", text)
        self.assertNotIn("防守型", text)
        page = render_html(data)
        self.assertIn("&lt;b&gt;", page)
        self.assertNotIn("<b>", page)
        self.assertNotIn("球速为", page)

    def test_no_video_never_builds_profile(self):
        profile = build_profile({
            "synthetic": False, "video": None, "calibration": None,
            "tracking": {"tracks": []},
            "player": {"label": "测试球员", "track_ids": [1], "confirmed": True, "exclusions": [], "manual_points": []},
            "events": [{"id": "a", "time_s": 1, "stroke": "正手", "player_label": "测试球员",
                        "landing": None, "rally_id": "", "rally_mark": "", "confirmed": True, "note": ""}],
        })
        self.assertFalse(profile["generated"])
        self.assertIn("没有导入视频", profile["reason"])

    def test_unconfirmed_calibration_exports_no_court_meters(self):
        samples = [foot(self.calibration, 2, 1, 0), foot(self.calibration, 2, 1.2, 0.2)]
        hidden = calibrated(self.video, confirmed=False)
        data = state_with(self.video, hidden, samples)
        csv_text = samples_csv(data)
        import csv
        import io
        rows = list(csv.DictReader(io.StringIO(csv_text)))
        self.assertTrue(rows)
        self.assertTrue(all(row["court_x_m"] == "" and row["court_y_m"] == "" for row in rows))
        profile = build_profile(data)
        self.assertFalse(profile["generated"])


if __name__ == "__main__":
    unittest.main()
