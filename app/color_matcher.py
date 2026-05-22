from __future__ import annotations
from typing import Dict, List, Tuple
import cv2
import numpy as np
HSVRange = Tuple[Tuple[int, int, int], Tuple[int, int, int]]
COLOR_RANGES: Dict[str, List[HSVRange]] = {
    "red": [((0, 70, 50), (10, 255, 255)), ((170, 70, 50), (180, 255, 255))],
    "orange": [((11, 80, 50), (25, 255, 255))],
    "yellow": [((26, 80, 50), (35, 255, 255))],
    "green": [((36, 60, 50), (85, 255, 255))],
    "blue": [((86, 70, 50), (130, 255, 255))],
    "purple": [((131, 60, 50), (160, 255, 255))],
    "pink": [((145, 60, 70), (170, 255, 255))],
    "brown": [((10, 90, 20), (25, 255, 160))],
}
def _mask_ratio(hsv: np.ndarray, ranges: List[HSVRange]) -> float:
    mask = None
    for lower, upper in ranges:
        current = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = current if mask is None else cv2.bitwise_or(mask, current)
    if mask is None:
        return 0.0
    return float(cv2.countNonZero(mask)) / float(mask.size)
def _neutral_ratios(hsv: np.ndarray) -> Dict[str, float]:
    h, s, v = cv2.split(hsv)
    total = float(h.size)
    if total <= 0:
        return {"black": 0.0, "white": 0.0, "gray": 0.0}
    black = (v < 50)
    white = (s < 30) & (v > 200)
    gray = (s < 30) & (v >= 50) & (v <= 200)
    return {
        "black": float(np.count_nonzero(black)) / total,
        "white": float(np.count_nonzero(white)) / total,
        "gray": float(np.count_nonzero(gray)) / total,
    }

def dominant_color(bgr_roi: np.ndarray, min_ratio: float = 0.08) -> Tuple[str, float]:
    if bgr_roi is None or bgr_roi.size == 0:
        return "unknown", 0.0
    height, width = bgr_roi.shape[:2]
    if height > 60 or width > 60:
        bgr_roi = cv2.resize(bgr_roi, (60, 60), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
    ratios = _neutral_ratios(hsv)
    for name, ranges in COLOR_RANGES.items():
        ratios[name] = _mask_ratio(hsv, ranges)
    best_color = max(ratios, key=ratios.get)
    best_ratio = ratios[best_color]
    if best_ratio < min_ratio:
        return "unknown", best_ratio
    return best_color, best_ratio