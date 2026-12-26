import argparse
import json
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

from grape_adaptation.training.train_grape_cnn import build_grape_model, load_class_config


def get_id_to_label(cfg: dict) -> dict[int, dict]:
    mapping = {}
    for item in cfg["pests"]:
        mapping[item["id"]] = {
            "category": "pest",
            "name": item["name"],
            "status": item["status"],
        }
    for item in cfg["diseases"]:
        mapping[item["id"]] = {
            "category": "disease",
            "name": item["name"],
            "status": item["status"],
        }
    return mapping


def predict_image(image_path: str, weights_path: str, top_k: int = 3) -> dict:
    if not Path(image_path).exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if not Path(weights_path).exists():
        raise FileNotFoundError(f"Weights file not found: {weights_path}")

    cfg = load_class_config()
    id_to_label = get_id_to_label(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_grape_model(num_classes=cfg["total_classes"], freeze_backbone=False)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.to(device).eval()

    tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    img = Image.open(image_path).convert("RGB")
    tensor = tfm(img).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        k = min(top_k, cfg["total_classes"])
        top_confs, top_ids = torch.topk(probs, k=k)

    predictions = []
    for conf, pred_id in zip(top_confs, top_ids):
        cid = int(pred_id.item())
        info = id_to_label[cid]
        predictions.append({
            "class_id": cid,
            "category": info["category"],
            "label": info["name"],
            "status": info["status"],
            "confidence": round(float(conf.item()) * 100, 2),
        })

    return {
        "crop": "grape",
        "top_prediction": predictions[0],
        "top_k": predictions,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run grape pest/disease inference on a single image.")
    parser.add_argument("--image", type=str, required=True, help="Path to input leaf/fruit image")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained grape_cnn.pt weights")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to return")
    args = parser.parse_args()

    result = predict_image(args.image, args.weights, top_k=args.top_k)
    print(json.dumps(result, indent=2))
