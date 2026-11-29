"""
Scene Scale & Visual Hazard Magnitude Analysis Module
Evaluates whether a visual hazard (fire, water, debris) is a genuine large-scale
disaster or a micro/contained event (e.g., matchstick, candle flame, garden pond, puddle).
"""
import cv2
import numpy as np
from PIL import Image
from typing import Dict, Any, List, Optional
from src.utils.logging_config import get_logger

logger = get_logger("vision.scene_scale")

# COCO classes representing domestic / indoor / desktop objects
INDOOR_DOMESTIC_CLASSES = {
    "cup", "bottle", "wine glass", "fork", "knife", "spoon", "bowl",
    "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
    "dining table", "desk"
}


def analyze_scene_scale(
    image: Image.Image,
    detected_objects: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Analyzes physical scale, surface context, and flame/water area.
    
    Returns:
        Dict containing:
        - scale_type: "normal_scale", "contained_flame", "calm_water_body", "micro_incident"
        - is_micro_incident: bool
        - flame_coverage_ratio: float
        - water_coverage_ratio: float
        - has_indoor_context: bool
        - scale_notes: str
    """
    result = {
        "scale_type": "normal_scale",
        "is_micro_incident": False,
        "flame_coverage_ratio": 0.0,
        "water_coverage_ratio": 0.0,
        "has_indoor_context": False,
        "scale_notes": "",
    }

    try:
        # Check detected objects for indoor / desktop items
        indoor_items = []
        if detected_objects:
            for obj in detected_objects:
                label = obj.get("label", "").lower()
                if label in INDOOR_DOMESTIC_CLASSES:
                    indoor_items.append(label)

        has_indoor_context = len(indoor_items) > 0
        result["has_indoor_context"] = has_indoor_context

        # Convert PIL image to OpenCV BGR array
        rgb_array = np.array(image.convert("RGB"))
        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        hsv_array = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2HSV)
        total_pixels = float(rgb_array.shape[0] * rgb_array.shape[1])

        # ── 1. Fire / Flame Segmentation ─────────────────────────
        # Flame in HSV: H in [5, 35], S in [100, 255], V in [160, 255]
        lower_fire = np.array([5, 100, 160])
        upper_fire = np.array([35, 255, 255])
        fire_mask = cv2.inRange(hsv_array, lower_fire, upper_fire)
        fire_pixel_count = np.count_nonzero(fire_mask)
        flame_ratio = fire_pixel_count / total_pixels
        result["flame_coverage_ratio"] = round(float(flame_ratio), 5)

        # ── 2. Smoke Detection ──────────────────────────────────
        # Dense smoke covers large area with low saturation and mid-high value
        lower_smoke = np.array([0, 0, 80])
        upper_smoke = np.array([180, 45, 220])
        smoke_mask = cv2.inRange(hsv_array, lower_smoke, upper_smoke)
        smoke_ratio = np.count_nonzero(smoke_mask) / total_pixels

        # ── 3. Water Segmentation & Texture Analysis ─────────────
        # Water in HSV: H in [85, 135], S in [35, 255], V in [40, 255]
        lower_water = np.array([85, 35, 40])
        upper_water = np.array([135, 255, 255])
        water_mask = cv2.inRange(hsv_array, lower_water, upper_water)
        water_pixel_count = np.count_nonzero(water_mask)
        water_ratio = water_pixel_count / total_pixels
        result["water_coverage_ratio"] = round(float(water_ratio), 5)

        # ── Evaluate Micro-Flame (Matchstick / Candle / Lighter) ──
        if flame_ratio > 0.0005:  # At least some flame detected
            # If flame occupies less than 6% of the frame and no vast smoke (>25%)
            if flame_ratio < 0.06 and smoke_ratio < 0.25:
                result["scale_type"] = "contained_flame"
                result["is_micro_incident"] = True
                context_str = f" Near indoor items: {', '.join(set(indoor_items))}." if indoor_items else ""
                result["scale_notes"] = (
                    f"Micro/contained flame detected (occupies {flame_ratio*100:.2f}% of frame). "
                    f"Does not exhibit wildfire-scale spread or smoke columns.{context_str}"
                )
                logger.info(f"SceneScale: Contained flame detected (flame_ratio={flame_ratio:.4f})")
                return result

        # ── Evaluate Calm Water / Pond / Puddle ──────────────────
        # A pond or puddle is a localized water body occupying a moderate fraction
        # of the image (< 50%) surrounded by ground, grass, or pavement.
        if 0.01 < water_ratio < 0.50:
            gray = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2GRAY)
            water_pixels = gray[water_mask > 0]
            if len(water_pixels) > 100:
                laplacian = cv2.Laplacian(gray, cv2.CV_64F)
                water_laplacian = np.abs(laplacian[water_mask > 0])
                mean_roughness = float(np.mean(water_laplacian))
                
                # A calm pond/puddle/pool has low roughness (< 28) and no submerged vehicles/boats
                has_vehicles = any(o in ["boat", "car", "truck", "bus"] for o in [d.get("label") for d in (detected_objects or [])])
                if mean_roughness < 28.0 and not has_vehicles:
                    result["scale_type"] = "calm_water_body"
                    result["is_micro_incident"] = True
                    result["scale_notes"] = (
                        f"Calm, localized water surface detected (roughness: {mean_roughness:.1f}, coverage: {water_ratio*100:.1f}%). "
                        "No submerged infrastructure, vehicles, or turbulent flood currents detected. "
                        "Represents a pond, puddle, pool, or localized water feature."
                    )
                    logger.info(f"SceneScale: Calm water body detected (coverage={water_ratio*100:.1f}%, roughness={mean_roughness:.2f})")
                    return result

        # ── Indoor Domestic Context ──────────────────────────────
        if has_indoor_context and flame_ratio < 0.15:
            result["scale_type"] = "micro_incident"
            result["is_micro_incident"] = True
            result["scale_notes"] = (
                f"Indoor domestic items detected ({', '.join(set(indoor_items))}). "
                "Context represents a controlled indoor setting rather than an open disaster zone."
            )
            return result

    except Exception as e:
        logger.warning(f"Scene scale analysis error: {e}")

    return result
