"""Rank detections by confidence and metric distance from the camera."""
import math


def select_detection(detections, confidence_weight_percent=50.0, distance_scale_m=1.0):
    if not math.isfinite(confidence_weight_percent) or not 0 <= confidence_weight_percent <= 100:
        raise ValueError('confidence_weight_percent must be in [0, 100]')
    if not math.isfinite(distance_scale_m) or distance_scale_m <= 0:
        raise ValueError('distance_scale_m must be positive')
    weight = confidence_weight_percent / 100.0
    candidates = []
    for index, detection in enumerate(detections):
        if (not all(math.isfinite(v) for v in (detection.x, detection.y, detection.z, detection.score))
                or detection.z <= 0 or not 0 <= detection.score <= 1):
            continue
        distance = math.hypot(detection.x, detection.y, detection.z)
        proximity = 1.0 / (1.0 + distance / distance_scale_m)
        score = weight * detection.score + (1.0 - weight) * proximity
        candidates.append((score, detection.score, -distance, -index, index))
    return max(candidates)[-1] if candidates else None
