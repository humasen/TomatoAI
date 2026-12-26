import argparse
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from ml_pipeline.train_cnn import TomatoScratchCNN


@dataclass
class HybridDecision:
    station_id: int
    cnn_label: str
    cnn_confidence: float
    rf_label: str
    rf_confidence: float
    harvest_window: str
    recommended_action: str
    risk_score: float


def load_rf_bundle(rf_path: Path) -> Dict:
    with rf_path.open("rb") as f:
        return pickle.load(f)


def load_cnn_model(cnn_ckpt_path: Path, device: torch.device):
    ckpt = torch.load(cnn_ckpt_path, map_location=device)
    classes: List[str] = ckpt["classes"]
    img_size: int = int(ckpt.get("img_size", 224))

    model = TomatoScratchCNN(num_classes=len(classes)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, classes, img_size


def predict_cnn(
    model: TomatoScratchCNN,
    classes: List[str],
    img_size: int,
    image_path: Path,
    device: torch.device,
) -> tuple[str, float]:
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    with Image.open(image_path) as img:
        tensor = tf(img.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).cpu().numpy()

    idx = int(np.argmax(probs))
    return classes[idx], float(probs[idx])


def predict_rf(rf_bundle: Dict, features: List[float]) -> tuple[str, float]:
    model = rf_bundle["model"]
    classes: List[str] = rf_bundle["classes"]
    x = np.array([features], dtype=np.float32)

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)[0]
        idx = int(np.argmax(probs))
        return classes[idx], float(probs[idx])

    pred = model.predict(x)[0]
    return classes[int(pred)], 1.0


def fuse_predictions(
    station_id: int,
    cnn_label: str,
    cnn_conf: float,
    rf_label: str,
    rf_conf: float,
    temperature_c: float,
    humidity_pct: float,
    soil_moisture_pct: float,
    cnn_weight: float = 0.65,
) -> HybridDecision:
    cnn_lower = cnn_label.lower()
    rf_lower = rf_label.lower()

    is_disease_or_pest = any(
        token in cnn_lower or token in rf_lower
        for token in ("blight", "mildew", "rot", "virus", "pest", "aphid", "mite", "worm", "stress")
    )
    is_ripe = any(token in cnn_lower for token in ("ripe", "red", "harvest", "breaker", "turning"))

    env_stress = 0.0
    if humidity_pct > 85.0 and temperature_c > 24.0:
        env_stress += 0.25
    if soil_moisture_pct < 30.0 or soil_moisture_pct > 85.0:
        env_stress += 0.15

    visual_risk = (1.0 - cnn_conf) if not is_ripe else 0.15
    if is_disease_or_pest:
        visual_risk = max(visual_risk, cnn_conf)

    rf_risk = rf_conf if is_disease_or_pest else (1.0 - rf_conf) * 0.4
    risk_score = min(1.0, cnn_weight * visual_risk + (1.0 - cnn_weight) * rf_risk + env_stress)

    if is_disease_or_pest and cnn_conf >= 0.70:
        harvest_window = "HOLD_QUARANTINE"
        action = "Isolate station, inspect for disease/pest symptoms, and apply targeted treatment before harvest."
    elif is_ripe and risk_score < 0.45:
        harvest_window = "OPTIMAL_NOW"
        action = "Harvest this station immediately; fruit ripeness and microclimate conditions align."
    elif risk_score >= 0.65:
        harvest_window = "EARLY_PICK_RISK"
        action = "Consider early selective picking to prevent spoilage under elevated environmental risk."
    else:
        harvest_window = "WAIT_MONITOR"
        action = "Keep rail monitoring active; re-evaluate on next scheduled scan cycle."

    return HybridDecision(
        station_id=station_id,
        cnn_label=cnn_label,
        cnn_confidence=round(cnn_conf, 4),
        rf_label=rf_label,
        rf_confidence=round(rf_conf, 4),
        harvest_window=harvest_window,
        recommended_action=action,
        risk_score=round(float(risk_score), 4),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid CNN + Random Forest harvest predictor.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--cnn-ckpt", type=Path, required=True)
    parser.add_argument("--rf-bundle", type=Path, required=True)
    parser.add_argument("--station-id", type=int, default=0)
    parser.add_argument("--temperature-c", type=float, required=True)
    parser.add_argument("--humidity-pct", type=float, required=True)
    parser.add_argument("--soil-moisture-pct", type=float, required=True)
    parser.add_argument("--soil-raw", type=float, required=True)
    parser.add_argument("--cnn-weight", type=float, default=0.65)
    parser.add_argument("--output-json", type=Optional[Path], default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cnn_model, cnn_classes, img_size = load_cnn_model(args.cnn_ckpt, device)
    rf_bundle = load_rf_bundle(args.rf_bundle)

    cnn_label, cnn_conf = predict_cnn(cnn_model, cnn_classes, img_size, args.image, device)
    rf_label, rf_conf = predict_rf(
        rf_bundle,
        [
            float(args.station_id),
            args.temperature_c,
            args.humidity_pct,
            args.soil_moisture_pct,
            args.soil_raw,
        ],
    )

    decision = fuse_predictions(
        station_id=args.station_id,
        cnn_label=cnn_label,
        cnn_conf=cnn_conf,
        rf_label=rf_label,
        rf_conf=rf_conf,
        temperature_c=args.temperature_c,
        humidity_pct=args.humidity_pct,
        soil_moisture_pct=args.soil_moisture_pct,
        cnn_weight=args.cnn_weight,
    )

    payload = decision.__dict__
    print(json.dumps(payload, indent=2))
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
