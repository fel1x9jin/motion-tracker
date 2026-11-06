"""确认网球模块没有改坏原来的运动追踪、门店分析和上传服务入口。"""
import os
import tempfile
import unittest

import cafe_monitor
import motion_tracker
import server
from motion_tracker import TrackerConfig, track_video
from tennis_style.tracking import track_players


class ExistingToolsTests(unittest.TestCase):
    def test_public_entry_points_still_exist(self):
        self.assertTrue(hasattr(cafe_monitor, "CafeMonitor"))
        self.assertTrue(hasattr(cafe_monitor, "run"))
        self.assertTrue(hasattr(server, "JOBS"))
        config = TrackerConfig(detector="motion")
        self.assertEqual(config.validate().detector, "motion")
        self.assertTrue(callable(motion_tracker.parse_calib))
        self.assertAlmostEqual(motion_tracker.parse_calib("0,0,100,0,10"), 0.1)

    def test_motion_tracker_still_summarizes_demo_clip(self):
        demo = os.path.join(os.path.dirname(__file__), "..", "demo", "demo_fixed_camera.mp4")
        with tempfile.TemporaryDirectory() as directory:
            summary = track_video(
                demo, out_dir=directory, save_video=False, show=False, max_seconds=0.6,
                config=TrackerConfig(detector="motion"),
            )
        self.assertIn("total_moving_objects", summary)
        self.assertIn("objects", summary)
        self.assertGreaterEqual(summary["total_moving_objects"], 0)

    def test_person_detector_does_not_invent_tracks_on_blank_frames(self):
        import cv2
        path = os.path.join(tempfile.mkdtemp(), "blank.avi")
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 8, (320, 240))
        frame = __import__("numpy").zeros((240, 320, 3), dtype="uint8")
        for _ in range(8):
            writer.write(frame)
        writer.release()
        result = track_players(path, sample_fps=4)
        self.assertEqual(result["status"], "done")
        self.assertEqual(result["tracks"], [])
        self.assertIn("没有编造", result["note"])


if __name__ == "__main__":
    unittest.main()
