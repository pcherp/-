"""Video processing and pose-based candidate jump detection.

The detector proposes possible airborne intervals. It does not certify a jump,
its edge, rotation count, or landing call.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "pose_landmarker_lite.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# MediaPipe Pose landmark indices.
LS, RS = 11, 12
LH, RH = 23, 24
LK, RK = 25, 26
LA, RA = 27, 28


def ensure_pose_model() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if not MODEL_PATH.exists():
        try:
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        except Exception as exc:  # noqa: BLE001 - surfaced to UI
            raise RuntimeError(
                "Не удалось скачать модель MediaPipe Pose. Проверьте подключение "
                "к интернету или положите pose_landmarker_lite.task в папку models/."
            ) from exc
    return MODEL_PATH


def _landmarks_to_array(landmarks: Any) -> np.ndarray:
    return np.asarray(
        [[lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0)] for lm in landmarks],
        dtype=np.float32,
    )


def analyze_video(video_path: str, sample_fps: float = 24.0, max_seconds: float = 120.0):
    """Run MediaPipe Pose on a video and return sampled pose records + metadata."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "MediaPipe не установлен. Установите зависимости из requirements.txt."
        ) from exc

    model_path = ensure_pose_model()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Не удалось открыть видео. Проверьте формат файла.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = frame_count / fps if frame_count and fps else 0.0
    duration = min(duration, max_seconds) if duration else max_seconds
    stride = max(1, int(round(fps / sample_fps)))

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )

    records: list[dict] = []
    try:
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % stride == 0:
                    timestamp_ms = int(frame_idx * 1000.0 / fps)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)
                    if result.pose_landmarks:
                        landmarks = _landmarks_to_array(result.pose_landmarks[0])
                    else:
                        landmarks = None
                    records.append({
                        "time": frame_idx / fps,
                        "landmarks": landmarks,
                    })
                frame_idx += 1
                if frame_idx / fps > duration:
                    break
    finally:
        cap.release()

    return records, {"fps": fps, "duration": duration, "sample_fps": fps / stride}


def _valid_pose(lm: np.ndarray | None) -> bool:
    if lm is None or lm.shape[0] < 33:
        return False
    confidence = np.mean(lm[[LS, RS, LH, RH, LA, RA], 3])
    return bool(confidence >= 0.25)


def _body_scale(lm: np.ndarray) -> float:
    shoulder_y = (lm[LS, 1] + lm[RS, 1]) / 2
    ankle_y = (lm[LA, 1] + lm[RA, 1]) / 2
    return max(abs(ankle_y - shoulder_y), 0.15)


def _merge_active(mask: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    if not len(mask) or not np.any(mask):
        return []
    # Fill short gaps so one event is not split by a missed pose frame.
    filled = mask.copy()
    active = np.where(mask)[0]
    for a, b in zip(active[:-1], active[1:]):
        if 0 < b - a - 1 <= max_gap:
            filled[a:b + 1] = True
    edges = np.diff(np.r_[False, filled, False].astype(int))
    starts = np.where(edges == 1)[0]
    ends = np.where(edges == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def detect_candidate_jumps(records: list[dict], threshold: float = 0.075,
                           min_duration: float = 0.16, max_duration: float = 1.25):
    """Recall-oriented candidate proposal from hip lift + ankle motion.

    This is deliberately a proposal generator, not a certified flight detector.
    Requiring BOTH ankles to leave the ice misses many real jumps because the
    free leg and supporting leg behave differently during take-off/landing.
    """
    times = np.asarray([r["time"] for r in records], dtype=float)
    valid_idx = [i for i, r in enumerate(records) if _valid_pose(r["landmarks"])]
    if len(valid_idx) < 8:
        return [], {"reason": "Недостаточно кадров с уверенно распознанной позой.",
                    "valid_pose_frames": len(valid_idx)}

    # Use the hip centre as the main signal: it moves upward during flight.
    # Normalise by torso length to reduce dependence on camera zoom.
    hip_y = np.full(len(records), np.nan, dtype=float)
    ankle_y = np.full(len(records), np.nan, dtype=float)
    scale = np.full(len(records), np.nan, dtype=float)
    for i in valid_idx:
        lm = records[i]["landmarks"]
        hip_y[i] = (lm[LH, 1] + lm[RH, 1]) / 2.0
        ankle_y[i] = (lm[LA, 1] + lm[RA, 1]) / 2.0
        scale[i] = max(abs((lm[LS, 1] + lm[RS, 1]) / 2.0 - hip_y[i]), 0.06)

    idx = np.arange(len(records))
    for arr in (hip_y, ankle_y, scale):
        good = np.isfinite(arr)
        arr[:] = np.interp(idx, idx[good], arr[good])

    # Low-pass smooth noisy pose estimates. Image y grows downwards.
    kernel = np.ones(5, dtype=float) / 5.0
    hip_smooth = np.convolve(hip_y, kernel, mode="same")
    ankle_smooth = np.convolve(ankle_y, kernel, mode="same")
    scale_smooth = np.maximum(np.convolve(scale, kernel, mode="same"), 0.06)

    # A local high-hip baseline is too sensitive to skating posture; use a
    # rolling lower-body position proxy and look for short upward excursions.
    # The ankle term is intentionally weak and does not require both feet airborne.
    window = max(7, int(round(1.6 / max(np.median(np.diff(times)), 1 / 30))))
    half = window // 2
    lift = np.zeros(len(records), dtype=float)
    for i in range(len(records)):
        lo, hi = max(0, i-half), min(len(records), i+half+1)
        local_hip_floor = float(np.percentile(hip_smooth[lo:hi], 85))
        local_ankle_floor = float(np.percentile(ankle_smooth[lo:hi], 85))
        hip_lift = (local_hip_floor - hip_smooth[i]) / scale_smooth[i]
        ankle_lift = (local_ankle_floor - ankle_smooth[i]) / scale_smooth[i]
        lift[i] = max(hip_lift, 0.35 * ankle_lift)

    if len(lift) >= 3:
        lift = np.convolve(lift, np.ones(3) / 3.0, mode="same")
    # Low threshold favours recall; the operator reviews false positives.
    mask = lift > threshold
    intervals = _merge_active(mask, max_gap=max(2, int(round(0.18 / max(np.median(np.diff(times)), 1/30)))))
    step = float(np.median(np.diff(times))) if len(times) > 1 else 1 / 24

    candidates = []
    for start_i, end_i in intervals:
        duration = max(step, float(times[end_i] - times[start_i] + step))
        if duration < min_duration or duration > max_duration:
            continue
        peak = float(np.max(lift[start_i:end_i+1]))
        # Expand around the detected airborne-like motion to include the
        # approach/landing context used by the classifier and human reviewer.
        candidates.append({
            "start_sec": round(max(0.0, float(times[start_i]) - 0.08), 2),
            "end_sec": round(float(times[end_i]) + 0.08, 2),
            "flight_time_s": round(duration, 2),
            "peak_clearance": round(peak, 3),
            "start_idx": int(start_i),
            "end_idx": int(end_i),
        })
    return candidates, {
        "method": "hip_lift_plus_weak_ankle_motion",
        "threshold": threshold,
        "valid_pose_frames": len(valid_idx),
        "total_frames": len(records),
        "candidate_count": len(candidates),
        "note": "Предложение эпизодов с приоритетом полноты; ложные срабатывания ожидаемы.",
    }


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a[:2] - b[:2]
    bc = c[:2] - b[:2]
    denom = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denom < 1e-6:
        return 0.0
    cosine = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def segment_pose_records(records: list[dict], start_sec: float, end_sec: float,
                         sequence_len: int = 32) -> list[np.ndarray]:
    selected = [r for r in records if start_sec <= r["time"] <= end_sec
                and _valid_pose(r["landmarks"])]
    if not selected:
        return []
    indices = np.linspace(0, len(selected) - 1, num=sequence_len).round().astype(int)
    return [selected[i]["landmarks"] for i in indices]


def extract_feature_vector(pose_sequence: list[np.ndarray]) -> tuple[np.ndarray, dict]:
    """Create fixed-length interpretable motion features for ML / risk prediction."""
    if len(pose_sequence) < 3:
        raise ValueError("Недостаточно кадров внутри прыжка для расчёта признаков")

    hips, shoulders, ankles, trunk_angles, knee_angles = [], [], [], [], []
    shoulder_widths, hip_widths, leg_separations = [], [], []
    for lm in pose_sequence:
        hip = (lm[LH, :2] + lm[RH, :2]) / 2
        shoulder = (lm[LS, :2] + lm[RS, :2]) / 2
        ankle = (lm[LA, :2] + lm[RA, :2]) / 2
        hips.append(hip)
        shoulders.append(shoulder)
        ankles.append(ankle)
        trunk_angles.append(abs(float(np.degrees(np.arctan2(
            shoulder[0] - hip[0], hip[1] - shoulder[1] + 1e-6
        )))))
        knee_angles.append((
            _angle(lm[LH], lm[LK], lm[LA]),
            _angle(lm[RH], lm[RK], lm[RA]),
        ))
        shoulder_widths.append(float(np.linalg.norm(lm[LS, :2] - lm[RS, :2])))
        hip_widths.append(float(np.linalg.norm(lm[LH, :2] - lm[RH, :2])))
        leg_separations.append(float(np.linalg.norm(lm[LA, :2] - lm[RA, :2])))

    hips = np.asarray(hips)
    shoulders = np.asarray(shoulders)
    ankles = np.asarray(ankles)
    knees = np.asarray(knee_angles)
    scale = max(float(np.median(np.linalg.norm(shoulders - hips, axis=1))), 0.04)

    def velocity_std(points: np.ndarray) -> float:
        speed = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return float(np.std(speed) / scale)

    # Compact feature vector to reduce overfitting on small clip datasets.
    feature_dict = {
        "hip_x_range": float(np.ptp(hips[:, 0]) / scale),
        "hip_y_range": float(np.ptp(hips[:, 1]) / scale),
        "hip_x_velocity_std": velocity_std(hips),
        "hip_y_velocity_std": float(np.std(np.diff(hips[:, 1])) / scale),
        "shoulder_x_range": float(np.ptp(shoulders[:, 0]) / scale),
        "shoulder_y_range": float(np.ptp(shoulders[:, 1]) / scale),
        "shoulder_velocity_std": velocity_std(shoulders),
        "ankle_x_range": float(np.ptp(ankles[:, 0]) / scale),
        "ankle_y_range": float(np.ptp(ankles[:, 1]) / scale),
        "ankle_velocity_std": velocity_std(ankles),
        "mean_trunk_tilt_deg": float(np.mean(trunk_angles)),
        "std_trunk_tilt_deg": float(np.std(trunk_angles)),
        "mean_left_knee_angle": float(np.mean(knees[:, 0])),
        "mean_right_knee_angle": float(np.mean(knees[:, 1])),
        "knee_asymmetry_deg": float(np.mean(np.abs(knees[:, 0] - knees[:, 1]))),
        "mean_shoulder_hip_width_ratio": float(np.mean(shoulder_widths) / max(np.mean(hip_widths), 1e-4)),
        "mean_leg_separation": float(np.mean(leg_separations) / scale),
    }
    feature_names = list(feature_dict.keys())
    return np.asarray([feature_dict[k] for k in feature_names], dtype=np.float32), feature_dict


def predict_landing_risk(features: dict) -> dict:
    """Transparent heuristic risk index (not a calibrated probability)."""
    tilt = min(abs(features.get("mean_trunk_tilt_deg", 0.0)) / 45.0, 1.0)
    asym = min(abs(features.get("knee_asymmetry_deg", 0.0)) / 65.0, 1.0)
    hip_instability = min(features.get("hip_y_velocity_std", 0.0) / 0.08, 1.0)
    ankle_instability = min(features.get("ankle_velocity_std", 0.0) / 0.25, 1.0)
    score = 100.0 * (0.30 * tilt + 0.25 * asym + 0.20 * hip_instability + 0.25 * ankle_instability)
    score = float(np.clip(score, 0, 100))
    if score < 33:
        label = "Низкий индикатор риска"
    elif score < 66:
        label = "Средний индикатор риска"
    else:
        label = "Высокий индикатор риска"
    return {"risk_index": round(score, 1), "risk_label": label,
            "stable_landing_index": round(100 - score, 1)}
