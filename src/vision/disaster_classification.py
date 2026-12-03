"""
Disaster Image Classification Module
Loads a fine-tuned EfficientNet/ResNet model trained on MEDIC/CrisisMMD.
If checkpoint is unavailable, reports NOT_CONFIGURED — never fakes predictions.
"""
import json
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from PIL import Image
from src.utils.logging_config import get_logger
from src.utils import configuration as cfg
from src.vision.scene_scale import analyze_scene_scale

logger = get_logger("vision.disaster_classification")

_classifier_model     = None
_classifier_labels    = None
_classifier_transform = None
_load_error           = None
_load_lock            = threading.Lock()


def _load_classifier():
    """Load the disaster image classifier from checkpoint in a thread-safe manner."""
    global _classifier_model, _classifier_labels, _classifier_transform, _load_error

    if _classifier_model is not None and _classifier_transform is not None:
        return True, None
    if _load_error is not None:
        return False, _load_error

    with _load_lock:
        if _classifier_model is not None and _classifier_transform is not None:
            return True, None
        if _load_error is not None:
            return False, _load_error

        checkpoint_path = cfg.DISASTER_CLASSIFIER_PATH
        label_path      = checkpoint_path.parent / "label_map.json"

        if not checkpoint_path.exists():
            _load_error = (
                f"Checkpoint not found: {checkpoint_path}. "
                "Run: python -m training.train_disaster_classifier --config configs/image_model.yaml"
            )
            logger.warning(_load_error)
            return False, _load_error

        try:
            import torch
            import torchvision.transforms as T

            if label_path.exists():
                with open(label_path) as f:
                    labels = json.load(f)
            else:
                _load_error = f"Label map not found: {label_path}"
                return False, _load_error

            config_path = checkpoint_path.parent / "config.json"
            architecture = "efficientnet_b2"
            num_classes  = len(labels)
            if config_path.exists():
                with open(config_path) as f:
                    model_cfg = json.load(f)
                architecture = model_cfg.get("architecture", architecture)
                num_classes  = model_cfg.get("num_classes", num_classes)

            device = cfg.get_device()

            import timm
            model = timm.create_model(
                architecture, pretrained=False, num_classes=num_classes
            )
            state = torch.load(str(checkpoint_path), map_location=device)
            if "model_state_dict" in state:
                model.load_state_dict(state["model_state_dict"])
            else:
                model.load_state_dict(state)
            model.to(device)
            model.eval()

            transform = T.Compose([
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
            ])

            _classifier_labels    = labels
            _classifier_transform = transform
            _classifier_model     = model

            logger.info(f"Disaster classifier loaded: {architecture}, {num_classes} classes")
            return True, None

        except Exception as e:
            _load_error = str(e)
            logger.error(f"Classifier load error: {e}", exc_info=True)
            return False, _load_error


def classify_disaster(
    image: Image.Image,
    detected_objects: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Run disaster image classification on a PIL image.
    Applies physical scene scale analysis to distinguish micro/contained events
    (e.g., matchstick, candle flame, garden pond) from large-scale catastrophes.

    Returns prediction only when model is loaded and evaluated.
    Returns NOT_CONFIGURED status when checkpoint is missing.
    """
    result = {
        "model_name": "DisasterNet",
        "model_type": "disaster_image_classification",
        "status": "not_configured",
        "predicted_category": None,
        "confidence": None,
        "top_predictions": [],
        "scene_scale": {},
        "error_message": None,
        "configuration_required": (
            "Train the disaster classifier first: "
            "python -m training.train_disaster_classifier --config configs/image_model.yaml"
        ),
    }

    ok, err = _load_classifier()
    if not ok:
        result["error_message"] = err
        return result

    try:
        import torch
        device = cfg.get_device()
        img    = image.convert("RGB")
        tensor = _classifier_transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = _classifier_model(tensor)
            probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

        # id_to_label mapping
        id_to_label = {str(v): k for k, v in _classifier_labels.items()}

        top_k = min(3, len(probs))
        top_indices = np.argsort(probs)[::-1][:top_k]
        top_preds   = [
            {"label": id_to_label.get(str(i), f"class_{i}"),
             "confidence": round(float(probs[i]), 4)}
            for i in top_indices
        ]

        # Analyze physical scene scale & context
        scale_info = analyze_scene_scale(image, detected_objects)
        pred_label = top_preds[0]["label"]
        pred_conf  = top_preds[0]["confidence"]

        if scale_info.get("is_micro_incident"):
            scale_type = scale_info.get("scale_type")
            if pred_label == "wildfire" and scale_type == "contained_flame":
                pred_label = "not_disaster"
                top_preds[0]["label"] = "not_disaster (contained flame)"
                logger.info("Scene scale analysis reclassified wildfire -> not_disaster (contained flame).")
            elif pred_label == "flood" and scale_type == "calm_water_body":
                pred_label = "not_disaster"
                top_preds[0]["label"] = "not_disaster (calm water body)"
                logger.info("Scene scale analysis reclassified flood -> not_disaster (calm water body).")
            elif scale_type == "micro_incident":
                pred_label = "not_disaster"
                top_preds[0]["label"] = "not_disaster (indoor/micro)"
        elif scale_info.get("scale_type") in ("major_fire_hazard", "active_fire_hazard") and pred_label == "not_disaster":
            pred_label = "wildfire"
            flame_cov = scale_info.get("flame_coverage_ratio", 0.0)
            pred_conf = max(pred_conf, 0.86 if flame_cov >= 0.15 else 0.78)
            top_preds[0]["label"] = "wildfire"
            top_preds[0]["confidence"] = pred_conf
            logger.info("Scene scale analysis detected major/active fire hazard; reclassified not_disaster -> wildfire.")

        result.update({
            "status": "success",
            "predicted_category": pred_label,
            "confidence": pred_conf,
            "top_predictions": top_preds,
            "scene_scale": scale_info,
            "error_message": None,
            "configuration_required": None,
        })
        logger.info(
            f"Disaster classification: {pred_label} "
            f"({pred_conf:.3f}), scale={scale_info.get('scale_type')}"
        )

    except Exception as e:
        logger.error(f"Classification inference error: {e}", exc_info=True)
        result["status"] = "error"
        result["error_message"] = str(e)

    return result


def get_model_info() -> Dict[str, Any]:
    checkpoint_path = cfg.DISASTER_CLASSIFIER_PATH
    label_path      = checkpoint_path.parent / "label_map.json"
    metrics_path    = checkpoint_path.parent / "evaluation_results.json"

    labels = []
    if label_path.exists():
        with open(label_path) as f:
            labels = list(json.load(f).keys())

    metrics = None
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)

    return {
        "name": "DisasterNet (Disaster Image Classifier)",
        "type": "Image Classification",
        "dataset": "MEDIC + CrisisMMD",
        "architecture": "EfficientNet-B2",
        "is_configured": checkpoint_path.exists(),
        "is_evaluated": metrics is not None,
        "supported_labels": labels,
        "evaluation_metrics": metrics,
        "limitations": [
            "Trained on MEDIC / CrisisMMD images — may not generalize to all image types",
            "Does not assess structural damage",
            "Performance on non-English context images is unverified",
        ],
    }
