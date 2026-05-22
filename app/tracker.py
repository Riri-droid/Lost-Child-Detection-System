from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import time
import cv2
from color_matcher import dominant_color
from utils import (
    OperatorProfile,
    TargetState,
    clamp,
    color_similarity,
    size_similarity,
)


@dataclass
class DetectionInfo:
    track_id: int
    bbox: Tuple[int, int, int, int]
    conf: float
    center: Tuple[int, int]
    upper_color: str
    lower_color: str
    backpack_color: str
    height_ratio: float
    bbox_height: int


class LostChildTracker:
    def __init__(
        self,
        model,
        conf: float = 0.4,
        iou: float = 0.5,
        tracker_config: Optional[str] = None,
        reacquire_after_frames: int = 15,
        reacquire_distance_threshold: float = 120.0,
        reacquire_score_threshold: float = 0.6,
        snapshot_after_frames: int = 45,
        alert_after_frames: int = 60,
        max_track_history: int = 50,
    ) -> None:
        self.model = model
        self.conf = conf
        self.iou = iou
        self.tracker_config = tracker_config
        self.reacquire_after_frames = reacquire_after_frames
        self.reacquire_distance_threshold = reacquire_distance_threshold
        self.reacquire_score_threshold = reacquire_score_threshold
        self.snapshot_after_frames = snapshot_after_frames
        self.alert_after_frames = alert_after_frames
        self.max_track_history = max_track_history

        self.profile = OperatorProfile()
        self.state = TargetState(last_seen_colors={"upper": None, "lower": None, "backpack": None})
        self.track_history: List[Tuple[int, int]] = []

    def update_profile(self, profile: OperatorProfile) -> None:
        self.profile = profile
        self.reset_tracking()

    def reset_tracking(self) -> None:
        self.state = TargetState(last_seen_colors={"upper": None, "lower": None, "backpack": None})
        self.track_history.clear()

    def _track(self, frame):
        kwargs = {
            "persist": True,
            "classes": [0],
            "conf": self.conf,
            "iou": self.iou,
        }
        if self.tracker_config:
            kwargs["tracker"] = self.tracker_config
        return self.model.track(frame, **kwargs)

    def _clip_box(self, x1: int, y1: int, x2: int, y2: int, frame) -> Tuple[int, int, int, int]:
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))
        return x1, y1, x2, y2

    def _extract_regions(self, frame, bbox: Tuple[int, int, int, int]):
        x1, y1, x2, y2 = bbox
        height = max(1, y2 - y1)
        width = max(1, x2 - x1)

        upper_end = y1 + int(height * 0.45)
        lower_start = y1 + int(height * 0.55)

        upper_roi = frame[y1:upper_end, x1:x2]
        lower_roi = frame[lower_start:y2, x1:x2]

        backpack_y1 = y1 + int(height * 0.2)
        backpack_y2 = y1 + int(height * 0.65)
        backpack_x1 = x1 + int(width * 0.2)
        backpack_x2 = x1 + int(width * 0.8)
        backpack_roi = frame[backpack_y1:backpack_y2, backpack_x1:backpack_x2]

        return upper_roi, lower_roi, backpack_roi

    def _extract_detections(self, frame, result) -> List[DetectionInfo]:
        detections: List[DetectionInfo] = []
        if result.boxes is None:
            return detections

        for box in result.boxes:
            if box.id is None:
                continue

            track_id = int(box.id[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            x1, y1, x2, y2 = self._clip_box(x1, y1, x2, y2, frame)
            conf = float(box.conf[0])

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            height = max(1, y2 - y1)
            height_ratio = height / float(frame.shape[0])

            upper_roi, lower_roi, backpack_roi = self._extract_regions(frame, (x1, y1, x2, y2))
            upper_color, _ = dominant_color(upper_roi)
            lower_color, _ = dominant_color(lower_roi)
            backpack_color, _ = dominant_color(backpack_roi)

            detections.append(
                DetectionInfo(
                    track_id=track_id,
                    bbox=(x1, y1, x2, y2),
                    conf=conf,
                    center=(cx, cy),
                    upper_color=upper_color,
                    lower_color=lower_color,
                    backpack_color=backpack_color,
                    height_ratio=height_ratio,
                    bbox_height=height,
                )
            )

        return detections

    def _description_score(self, det: DetectionInfo) -> float:
        total = 0.0
        score = 0.0

        if self.profile.upper_color:
            total += 1.0
            score += color_similarity(self.profile.upper_color, det.upper_color)
        if self.profile.lower_color:
            total += 1.0
            score += color_similarity(self.profile.lower_color, det.lower_color)
        if self.profile.backpack_color:
            total += 0.7
            score += 0.7 * color_similarity(self.profile.backpack_color, det.backpack_color)
        if self.profile.size_label:
            total += 0.6
            score += 0.6 * size_similarity(self.profile.size_label, det.height_ratio)

        if self.profile.text_upper_color and self.profile.text_upper_color != self.profile.upper_color:
            total += 0.4
            score += 0.4 * color_similarity(self.profile.text_upper_color, det.upper_color)
        if self.profile.text_lower_color and self.profile.text_lower_color != self.profile.lower_color:
            total += 0.4
            score += 0.4 * color_similarity(self.profile.text_lower_color, det.lower_color)
        if self.profile.text_backpack_color and self.profile.text_backpack_color != self.profile.backpack_color:
            total += 0.25
            score += 0.25 * color_similarity(self.profile.text_backpack_color, det.backpack_color)
        if self.profile.text_size_label and self.profile.text_size_label != self.profile.size_label:
            total += 0.3
            score += 0.3 * size_similarity(self.profile.text_size_label, det.height_ratio)

        if total == 0:
            return 0.0
        return clamp(score / total, 0.0, 1.0)

    def _select_candidate_by_description(self, detections: List[DetectionInfo]) -> Tuple[Optional[DetectionInfo], float]:
        best = None
        best_score = 0.0
        for det in detections:
            score = self._description_score(det)
            if score > best_score:
                best_score = score
                best = det
        return best, best_score

    def _motion_score(self, det: DetectionInfo) -> float:
        if not self.state.last_seen_position:
            return 0.0
        if len(self.track_history) >= 2:
            vx = self.track_history[-1][0] - self.track_history[-2][0]
            vy = self.track_history[-1][1] - self.track_history[-2][1]
            pred = (self.state.last_seen_position[0] + vx, self.state.last_seen_position[1] + vy)
        else:
            pred = self.state.last_seen_position

        dx = det.center[0] - pred[0]
        dy = det.center[1] - pred[1]
        dist = (dx * dx + dy * dy) ** 0.5
        return clamp(1.0 - (dist / float(self.reacquire_distance_threshold)), 0.0, 1.0)

    def _size_consistency(self, det: DetectionInfo) -> float:
        if not self.state.last_bbox_height:
            return 0.0
        diff = abs(det.bbox_height - self.state.last_bbox_height) / float(self.state.last_bbox_height)
        return clamp(1.0 - (diff / 0.6), 0.0, 1.0)

    def _reacquire_score(self, det: DetectionInfo) -> float:
        desc_score = self._description_score(det)
        motion_score = self._motion_score(det)
        size_score = self._size_consistency(det)
        return 0.5 * desc_score + 0.3 * motion_score + 0.2 * size_score

    def _select_reacquire_candidate(self, detections: List[DetectionInfo]) -> Tuple[Optional[DetectionInfo], float]:
        best = None
        best_score = 0.0
        for det in detections:
            score = self._reacquire_score(det)
            if score > best_score:
                best_score = score
                best = det
        return best, best_score

    def _lock_target(self, det: DetectionInfo, confidence: float) -> None:
        self.state.target_id = det.track_id
        self.state.tracking_confidence = confidence
        self.state.missing_frames = 0
        self.state.last_seen_position = det.center
        self.state.last_seen_time = time.time()
        self.state.last_bbox_height = det.bbox_height
        self.state.state = "TRACKING"
        self.state.last_seen_colors = {
            "upper": det.upper_color,
            "lower": det.lower_color,
            "backpack": det.backpack_color,
        }
        self.track_history.append(det.center)
        if len(self.track_history) > self.max_track_history:
            self.track_history.pop(0)

    def process_frame(self, frame, frame_index: int, alert_manager, zone_label: str, description_text: str):
        results = self._track(frame)
        result = results[0]
        detections = self._extract_detections(frame, result)

        target_found = False
        target_det: Optional[DetectionInfo] = None

        if self.state.target_id is not None:
            for det in detections:
                if det.track_id == self.state.target_id:
                    target_found = True
                    target_det = det
                    break

        if target_found and target_det is not None:
            was_missing = self.state.missing_frames > 0
            desc_conf = self._description_score(target_det)
            combined_conf = clamp((0.7 * desc_conf) + (0.3 * target_det.conf), 0.0, 1.0)
            self._lock_target(target_det, combined_conf)
            if was_missing:
                alert_manager.reset_incident()
            self.state.message = "Target tracking stable"
        else:
            if self.state.target_id is None:
                if self.profile.has_description():
                    candidate, score = self._select_candidate_by_description(detections)
                    if candidate and score >= 0.55:
                        self._lock_target(candidate, score)
                        self.state.message = "Target acquired from description"
                        target_found = True
                    else:
                        self.state.state = "ACQUIRING"
                        self.state.message = "Awaiting description match"
            else:
                self.state.missing_frames += 1
                if self.state.missing_frames > self.reacquire_after_frames:
                    candidate, score = self._select_reacquire_candidate(detections)
                    if candidate and score >= self.reacquire_score_threshold:
                        self._lock_target(candidate, score)
                        alert_manager.reset_incident()
                        self.state.message = "Target reacquired"
                        target_found = True
                    else:
                        self.state.state = "REACQUIRING"
                        self.state.message = "Reacquiring target"
                else:
                    self.state.state = "REACQUIRING"
                    self.state.message = "Target temporarily occluded"

        if not target_found and self.state.target_id is not None:
            if self.state.missing_frames >= self.alert_after_frames:
                self.state.state = "LOST"
                self.state.message = "Target lost"
            alert_manager.handle_missing(
                frame,
                self.state.missing_frames,
                self.snapshot_after_frames,
                self.alert_after_frames,
                description_text,
                zone_label,
            )
            status = alert_manager.status()
            self.state.alert_sent = status.alert_sent
            self.state.alert_error = status.last_error
            if status.last_snapshot_path:
                self.state.last_snapshot_path = status.last_snapshot_path

        annotated = self._annotate(frame, detections)
        return annotated, self.state

    def _annotate(self, frame, detections: List[DetectionInfo]):
        for det in detections:
            is_target = det.track_id == self.state.target_id
            color = (0, 0, 255) if is_target else (0, 255, 0)
            x1, y1, x2, y2 = det.bbox
            label = f"ID {det.track_id} {det.conf:.2f}"
            if is_target:
                label = f"TARGET {det.track_id} {det.conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
            )

        if self.state.state in {"REACQUIRING", "LOST"}:
            cv2.putText(
                frame,
                self.state.message.upper(),
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                frame,
                f"MISSING FRAMES: {self.state.missing_frames}",
                (30, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
            )

        if self.state.last_seen_position and self.state.state == "LOST":
            cv2.circle(frame, self.state.last_seen_position, 10, (0, 255, 255), -1)
            cv2.putText(
                frame,
                "LAST SEEN",
                (self.state.last_seen_position[0] + 12, self.state.last_seen_position[1]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        for i in range(1, len(self.track_history)):
            cv2.line(frame, self.track_history[i - 1], self.track_history[i], (255, 0, 255), 3)

        return frame