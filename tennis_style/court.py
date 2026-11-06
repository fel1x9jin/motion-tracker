"""单打场地标定：四个像素点 → 场地平面坐标（米）。

点的顺序固定为（站在拍摄这侧底线后方看过去）：
  1 近端底线与单打边线的左角
  2 近端底线与单打边线的右角
  3 远端底线与单打边线的右角
  4 远端底线与单打边线的左角

场地尺寸用国际网联单打标准尺寸当作映射目标，不是去丈量用户的球场。
分区门槛是本工具自己的探索性规则，写在 analysis.py 里并会写进报告。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np

# 标准单打尺寸（米）
SINGLES_WIDTH_M = 8.23
COURT_LENGTH_M = 23.77
HALF_LENGTH_M = COURT_LENGTH_M / 2.0
SERVICE_LINE_FROM_NET_M = 6.40
SERVICE_LINE_FROM_BASELINE_M = HALF_LENGTH_M - SERVICE_LINE_FROM_NET_M  # 5.485

# 脚点允许落在场地外的一圈（底线后站位、略出边线）。超出则视为无效位置，不编造轨迹。
VALID_X_MARGIN_M = 1.5
VALID_Y_MARGIN_M = 3.5
# 人工落点可以出界，但不能是明显点飞了的坐标。
LANDING_MARGIN_M = 5.0

# 画面上远端底线比近端还长，就不像「底线后方」机位。
FAR_LONGER_THAN_NEAR = 1.15
MIN_QUAD_FRAME_FRACTION = 0.02

COURT_CORNERS_M = np.array([
    [0.0, 0.0],
    [SINGLES_WIDTH_M, 0.0],
    [SINGLES_WIDTH_M, COURT_LENGTH_M],
    [0.0, COURT_LENGTH_M],
], dtype=np.float32)

POINT_NAMES = (
    "近端底线左角",
    "近端底线右角",
    "远端底线右角",
    "远端底线左角",
)


def _as_points(points: Sequence) -> Optional[np.ndarray]:
    try:
        arr = np.array(points, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.shape != (4, 2) or not np.isfinite(arr).all():
        return None
    return arr


def _turn(pts: np.ndarray, index: int) -> float:
    a = pts[(index - 1) % 4]
    b = pts[index]
    c = pts[(index + 1) % 4]
    return float((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))


def _shoelace(pts: np.ndarray) -> float:
    area = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def _dist(a, b) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def calibrate(points: Sequence, frame_size: Tuple[int, int]) -> dict:
    """返回可序列化的标定结果。ok=False 时不能拿来做场地坐标。"""
    width, height = int(frame_size[0]), int(frame_size[1])
    base = {
        "ok": False,
        "reliable": False,
        "confirmed": False,
        "override_warning": False,
        "message": "",
        "warnings": [],
        "points": [],
        "point_names": list(POINT_NAMES),
        "homography": None,
        "frame_size": [width, height],
        "court_m": {"width": SINGLES_WIDTH_M, "length": COURT_LENGTH_M},
    }
    pts = _as_points(points)
    if pts is None:
        base["message"] = "需要正好四个点，每个点有横坐标和纵坐标。"
        return base
    base["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
    if width < 16 or height < 16:
        base["message"] = "视频画面尺寸无效，不能标定。"
        return base
    if np.any(pts[:, 0] < -2) or np.any(pts[:, 0] > width + 1) or np.any(pts[:, 1] < -2) or np.any(pts[:, 1] > height + 1):
        base["message"] = "四个点都要点在画面里面。"
        return base
    min_sep = 0.02 * max(width, height)
    for i in range(4):
        for j in range(i + 1, 4):
            if _dist(pts[i], pts[j]) < min_sep:
                base["message"] = "有两个点靠得太近。请点单打场地的四个角，不要点在同一处。"
                return base
    turns = [_turn(pts, i) for i in range(4)]
    if all(t > 0 for t in turns):
        base["message"] = (
            "四个点的顺序反了。请按这个顺序重点："
            "1 近端底线左角，2 近端底线右角，3 远端底线右角，4 远端底线左角。"
        )
        return base
    if any(t >= -1e-6 for t in turns):
        base["message"] = (
            "四个点没有组成向外凸的四边形（可能交叉或几乎在一条线上）。"
            "请按近左、近右、远右、远左的顺序，点单打边线与两条底线的交点。"
        )
        return base
    area = abs(_shoelace(pts))
    if area < MIN_QUAD_FRAME_FRACTION * width * height:
        base["message"] = "四个点围住的区域太小。请确认全场都在画面里，并点在四个场角上。"
        return base

    homography = cv2.getPerspectiveTransform(pts.astype(np.float32), COURT_CORNERS_M)
    if not np.isfinite(homography).all():
        base["message"] = "这四个点算不出稳定的透视关系。请重选更分开的四个角。"
        return base
    back = cv2.perspectiveTransform(pts.astype(np.float32).reshape(-1, 1, 2), homography).reshape(-1, 2)
    if not np.isfinite(back).all() or float(np.max(np.abs(back - COURT_CORNERS_M))) > 0.05:
        base["message"] = "标定自检没有通过（四个角映射不回场地角）。请重新点选。"
        return base
    center_px = pts.mean(axis=0)
    center_court = pixel_to_court(homography, float(center_px[0]), float(center_px[1]))
    if center_court is None or not (-2 <= center_court[0] <= SINGLES_WIDTH_M + 2 and -2 <= center_court[1] <= COURT_LENGTH_M + 2):
        base["message"] = "标定不稳定：四边形中心没有落在场地附近。请重新点选。"
        return base

    warnings: List[str] = []
    near = _dist(pts[0], pts[1])
    far = _dist(pts[3], pts[2])
    reliable = True
    if near < 1 or far > near * FAR_LONGER_THAN_NEAR:
        reliable = False
        warnings.append(
            "画面上远端底线比近端底线还长，不太像固定在底线后方、看向全场的机位，"
            "也可能把近端和远端点反了。在你明确确认之前，不会用它计算热区、停留和移动距离。"
        )
    base.update({
        "ok": True,
        "reliable": reliable,
        "message": "四个点已记下。请核对顺序后再确认。确认后才用于场地坐标。" if reliable else warnings[0],
        "warnings": warnings,
        "homography": [[float(v) for v in row] for row in homography.tolist()],
    })
    return base


def homography_of(calibration: Optional[dict]) -> Optional[np.ndarray]:
    if not calibration or not calibration.get("homography"):
        return None
    matrix = np.array(calibration["homography"], dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return None
    return matrix


def meters_allowed(calibration: Optional[dict]) -> bool:
    """只有几何有效、用户确认，且没有未处理的机位警告时，才输出米制结果。"""
    if not calibration or not calibration.get("ok") or not calibration.get("confirmed"):
        return False
    if calibration.get("reliable"):
        return True
    return bool(calibration.get("override_warning"))


def pixel_to_court(homography, x: float, y: float) -> Optional[Tuple[float, float]]:
    matrix = homography if isinstance(homography, np.ndarray) else homography_of({"homography": homography})
    if matrix is None:
        return None
    try:
        out = cv2.perspectiveTransform(np.array([[[float(x), float(y)]]], dtype=np.float64), matrix)
    except cv2.error:
        return None
    court_x, court_y = float(out[0, 0, 0]), float(out[0, 0, 1])
    if not np.isfinite(court_x) or not np.isfinite(court_y):
        return None
    return court_x, court_y


def court_to_pixel(homography, court_x: float, court_y: float) -> Optional[Tuple[float, float]]:
    matrix = homography if isinstance(homography, np.ndarray) else homography_of({"homography": homography})
    if matrix is None:
        return None
    try:
        inverse = np.linalg.inv(matrix)
        out = cv2.perspectiveTransform(np.array([[[float(court_x), float(court_y)]]], dtype=np.float64), inverse)
    except (np.linalg.LinAlgError, cv2.error):
        return None
    px, py = float(out[0, 0, 0]), float(out[0, 0, 1])
    if not np.isfinite(px) or not np.isfinite(py):
        return None
    return px, py


def in_valid_region(court_x: float, court_y: float) -> bool:
    return (-VALID_X_MARGIN_M <= court_x <= SINGLES_WIDTH_M + VALID_X_MARGIN_M and
            -VALID_Y_MARGIN_M <= court_y <= COURT_LENGTH_M + VALID_Y_MARGIN_M)


def landing_plausible(court_x: float, court_y: float) -> bool:
    return (-LANDING_MARGIN_M <= court_x <= SINGLES_WIDTH_M + LANDING_MARGIN_M and
            -LANDING_MARGIN_M <= court_y <= COURT_LENGTH_M + LANDING_MARGIN_M)


def zone_of(court_x: float, court_y: float) -> str:
    """按该点所在的半场，分成底线 / 中场 / 网前。门槛见模块常量。"""
    del court_x  # 分区只看纵向；左右另算
    if court_y <= HALF_LENGTH_M:
        depth_from_baseline = court_y
        distance_to_net = HALF_LENGTH_M - court_y
    else:
        depth_from_baseline = COURT_LENGTH_M - court_y
        distance_to_net = court_y - HALF_LENGTH_M
    if depth_from_baseline <= SERVICE_LINE_FROM_BASELINE_M:
        return "底线"
    if distance_to_net <= 3.0:
        return "网前"
    return "中场"


def side_of(court_x: float) -> str:
    """左右是标定坐标：点 1 那一侧为左，不是击球手的正手侧。"""
    center = SINGLES_WIDTH_M / 2.0
    if court_x < center - 0.5:
        return "左"
    if court_x > center + 0.5:
        return "右"
    return "中路"
