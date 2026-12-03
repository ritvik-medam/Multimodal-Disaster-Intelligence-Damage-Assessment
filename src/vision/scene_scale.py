"""
Scene Scale & Visual Hazard Magnitude Analysis Module
Evaluates whether a visual hazard (fire, water, debris) is a genuine large-scale
disaster or a micro/contained event (e.g., matchstick, candle flame, garden pond, puddle),
and quantifies visual hazard intensity (moderate vs. severe active fire / structural disruption).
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
    "desk",
}


def analyze_scene_scale(
    image: Image.Image,
    detected_objects: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Analyzes physical scale, surface context, flame/water spread, and structural complexity.

    Returns:
        Dict containing:
        - scale_type: "normal_scale", "contained_flame", "calm_water_body",
                      "micro_incident", "active_fire_hazard", "major_fire_hazard"
        - hazard_magnitude: "none", "micro", "moderate", "severe"
        - is_micro_incident: bool
        - flame_coverage_ratio: float
        - fire_glow_ratio: float
        - smoke_coverage_ratio: float
        - water_coverage_ratio: float
        - structural_complexity: str ("low", "medium", "high")
        - has_indoor_context: bool
        - scale_notes: str
    """
    result = {
        "scale_type": "normal_scale",
        "hazard_magnitude": "none",
        "is_micro_incident": False,
        "flame_coverage_ratio": 0.0,
        "fire_glow_ratio": 0.0,
        "smoke_coverage_ratio": 0.0,
        "water_coverage_ratio": 0.0,
        "structural_complexity": "low",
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

        # Downsample very large images for fast, consistent spatial ratio analysis
        work_img = image.convert("RGB")
        if max(work_img.size) > 512:
            work_img = work_img.copy()
            work_img.thumbnail((512, 512))

        # Convert PIL image to OpenCV BGR / HSV / Grayscale
        rgb_array = np.array(work_img)
        bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
        hsv_array = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2GRAY)
        total_pixels = float(rgb_array.shape[0] * rgb_array.shape[1])

        # ── 1. Fire / Flame & Thermal Glow Segmentation ─────────
        # Include full warm flame spectrum: H in [0, 35] or [168, 180]
        fire_m1 = cv2.inRange(hsv_array, np.array([0, 100, 150]), np.array([35, 255, 255]))
        fire_m2 = cv2.inRange(hsv_array, np.array([168, 100, 150]), np.array([180, 255, 255]))
        fire_mask = cv2.bitwise_or(fire_m1, fire_m2)
        flame_ratio = np.count_nonzero(fire_mask) / total_pixels
        result["flame_coverage_ratio"] = round(float(flame_ratio), 5)

        # High-luminance glowing core fire (distinguishes real flames from koi fish / mud / walls)
        hot_m1 = cv2.inRange(hsv_array, np.array([0, 80, 205]), np.array([35, 255, 255]))
        hot_m2 = cv2.inRange(hsv_array, np.array([168, 80, 205]), np.array([180, 255, 255]))
        hot_flame_ratio = np.count_nonzero(cv2.bitwise_or(hot_m1, hot_m2)) / total_pixels

        # Broader thermal fire glow (intense orange/crimson smoke-lit flames)
        glow_m1 = cv2.inRange(hsv_array, np.array([0, 80, 80]), np.array([30, 255, 255]))
        glow_m2 = cv2.inRange(hsv_array, np.array([165, 80, 80]), np.array([180, 255, 255]))
        glow_mask = cv2.bitwise_or(glow_m1, glow_m2)
        glow_ratio = np.count_nonzero(glow_mask) / total_pixels
        result["fire_glow_ratio"] = round(float(glow_ratio), 5)

        # Lush green vegetation (parks / garden ponds)
        green_mask = cv2.inRange(hsv_array, np.array([35, 35, 35]), np.array([85, 255, 255]))
        green_ratio = np.count_nonzero(green_mask) / total_pixels

        # ── 2. Smoke Detection ──────────────────────────────────
        # Low saturation, mid-to-dark gray smoke
        smoke_mask = cv2.inRange(hsv_array, np.array([0, 0, 40]), np.array([180, 50, 210]))
        smoke_ratio = np.count_nonzero(smoke_mask) / total_pixels
        result["smoke_coverage_ratio"] = round(float(smoke_ratio), 5)

        # ── 3. Water Segmentation & Texture Analysis ─────────────
        water_mask = cv2.inRange(hsv_array, np.array([85, 35, 40]), np.array([135, 255, 255]))
        water_ratio = np.count_nonzero(water_mask) / total_pixels
        result["water_coverage_ratio"] = round(float(water_ratio), 5)

        # Ground-plane water mask (ignores blue sky at top 35% of frame)
        sky_cutoff = int(rgb_array.shape[0] * 0.35)
        ground_water_mask = water_mask.copy()
        ground_water_mask[:sky_cutoff, :] = 0
        ground_water_ratio = np.count_nonzero(ground_water_mask) / total_pixels

        # ── 4. Structural Edge / Rubble Complexity ──────────────
        edges = cv2.Canny(gray, 100, 200)
        edge_density = np.count_nonzero(edges) / total_pixels
        lap_var = float(np.var(cv2.Laplacian(gray, cv2.CV_64F)))
        if edge_density >= 0.10 or lap_var >= 2000.0:
            result["structural_complexity"] = "high"
        elif edge_density >= 0.04 or lap_var >= 500.0:
            result["structural_complexity"] = "medium"

        has_vehicles = any(
            d.get("label") in ["boat", "car", "truck", "bus"]
            for d in (detected_objects or [])
        )

        # ── Evaluate Lush Garden Pond / Park Water First ────────
        if green_ratio >= 0.25 and hot_flame_ratio < 0.03 and not has_vehicles and ground_water_ratio > 0.01:
            result["scale_type"] = "calm_water_body"
            result["hazard_magnitude"] = "micro"
            result["is_micro_incident"] = True
            result["scale_notes"] = (
                f"Lush garden/park water setting detected (vegetation: {green_ratio*100:.0f}%, "
                f"ground water: {ground_water_ratio*100:.1f}%, no submerged vehicles). Represents a calm pond or garden feature."
            )
            logger.info(f"SceneScale: Garden/park calm water body detected (green={green_ratio:.2f})")
            return result

        # ── Evaluate Micro-Flame vs Large-Scale Fire ─────────────
        if flame_ratio > 0.0003:
            # Isolated / close-up flame on a pitch-black void or solid studio backdrop
            # (e.g., candle/lighter/stock flame closeup with no smoke plume or outdoor scene)
            dark_bg_mask = hsv_array[:, :, 2] < 30
            dark_bg_ratio = np.count_nonzero(dark_bg_mask) / total_pixels
            dark_or_fire_ratio = np.count_nonzero(dark_bg_mask | (glow_mask > 0)) / total_pixels

            bright_bg_mask = cv2.inRange(hsv_array, np.array([0, 0, 220]), np.array([180, 25, 255]))
            bright_bg_ratio = np.count_nonzero(bright_bg_mask) / total_pixels
            bright_or_fire_ratio = np.count_nonzero((bright_bg_mask > 0) | (glow_mask > 0)) / total_pixels

            is_isolated_studio_flame = (
                (dark_bg_ratio >= 0.40 and dark_or_fire_ratio >= 0.82 and smoke_ratio < 0.04)
                or (bright_bg_ratio >= 0.45 and bright_or_fire_ratio >= 0.82 and smoke_ratio < 0.05)
            )

            # Contained/micro flame: small flame footprint OR isolated close-up flame against uniform backdrop
            if is_isolated_studio_flame or (hot_flame_ratio < 0.03 and flame_ratio < 0.05 and glow_ratio < 0.10 and smoke_ratio < 0.22):
                result["scale_type"] = "contained_flame"
                result["hazard_magnitude"] = "micro"
                result["is_micro_incident"] = True
                context_str = f" Near indoor items: {', '.join(set(indoor_items))}." if indoor_items else ""
                if is_isolated_studio_flame:
                    result["scale_notes"] = (
                        f"Isolated/close-up flame detected on uniform backdrop "
                        f"(flame coverage: {flame_ratio*100:.1f}%, background void: {max(dark_bg_ratio, bright_bg_ratio)*100:.0f}%, smoke: {smoke_ratio*100:.1f}%). "
                        f"Does not show wildfire/structural destruction context.{context_str}"
                    )
                else:
                    result["scale_notes"] = (
                        f"Micro/contained flame detected (occupies {flame_ratio*100:.2f}% of frame). "
                        f"Does not exhibit wildfire-scale spread or smoke columns.{context_str}"
                    )
                logger.info(f"SceneScale: Contained/isolated flame detected (flame_ratio={flame_ratio:.4f}, isolated={is_isolated_studio_flame})")
                return result

            # Severe / Major active fire (requires genuine bright luminous flames, not dark brown soil/orange koi)
            if hot_flame_ratio >= 0.06 and (flame_ratio >= 0.12 or glow_ratio >= 0.20 or (flame_ratio >= 0.06 and smoke_ratio >= 0.15)):
                result["scale_type"] = "major_fire_hazard"
                result["hazard_magnitude"] = "severe"
                result["is_micro_incident"] = False
                result["scale_notes"] = (
                    f"Large-scale active fire detected (flame coverage: {flame_ratio*100:.1f}%, "
                    f"luminous core: {hot_flame_ratio*100:.1f}%, thermal glow: {glow_ratio*100:.1f}%, smoke: {smoke_ratio*100:.1f}%). "
                    "Indicates widespread structural/wildfire hazard."
                )
                logger.info(f"SceneScale: Major fire hazard (flame={flame_ratio:.4f}, hot={hot_flame_ratio:.4f})")
                return result

            # Moderate active fire
            if hot_flame_ratio >= 0.03 and (flame_ratio >= 0.05 or glow_ratio >= 0.10):
                result["scale_type"] = "active_fire_hazard"
                result["hazard_magnitude"] = "moderate"
                result["is_micro_incident"] = False
                result["scale_notes"] = (
                    f"Active fire spread detected (flame coverage: {flame_ratio*100:.1f}%, "
                    f"luminous core: {hot_flame_ratio*100:.1f}%)."
                )
                logger.info(f"SceneScale: Active fire hazard (flame={flame_ratio:.4f}, hot={hot_flame_ratio:.4f})")
                return result

        # ── Evaluate Calm Water / Pond / Puddle ──────────────────
        # Localized water body on ground plane (< 50% coverage) with calm surface & no submerged vehicles
        if 0.01 < ground_water_ratio < 0.50 and smoke_ratio < 0.25:
            water_pixels = gray[ground_water_mask > 0]
            if len(water_pixels) > 100:
                laplacian = cv2.Laplacian(gray, cv2.CV_64F)
                water_laplacian = np.abs(laplacian[ground_water_mask > 0])
                mean_roughness = float(np.mean(water_laplacian))

                if mean_roughness < 28.0 and not has_vehicles:
                    result["scale_type"] = "calm_water_body"
                    result["hazard_magnitude"] = "micro"
                    result["is_micro_incident"] = True
                    result["scale_notes"] = (
                        f"Calm, localized water surface detected (roughness: {mean_roughness:.1f}, coverage: {ground_water_ratio*100:.1f}%). "
                        "No submerged infrastructure, vehicles, or turbulent flood currents detected. "
                        "Represents a pond, puddle, pool, or localized water feature."
                    )
                    logger.info(
                        f"SceneScale: Calm water body detected (coverage={ground_water_ratio*100:.1f}%, roughness={mean_roughness:.2f})"
                    )
                    return result

        # ── Indoor Domestic Context Guard ────────────────────────
        if has_indoor_context and flame_ratio < 0.12 and glow_ratio < 0.20:
            result["scale_type"] = "micro_incident"
            result["hazard_magnitude"] = "micro"
            result["is_micro_incident"] = True
            result["scale_notes"] = (
                f"Indoor domestic items detected ({', '.join(set(indoor_items))}). "
                "Context represents a controlled indoor setting rather than an open disaster zone."
            )
            return result

        # Non-micro widespread water or high structural disruption
        if water_ratio >= 0.50:
            result["hazard_magnitude"] = "severe"
        elif result["structural_complexity"] == "high":
            result["hazard_magnitude"] = "severe"

    except Exception as e:
        logger.warning(f"Scene scale analysis error: {e}")

    return result
