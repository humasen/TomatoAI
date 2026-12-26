import torch
from grape_adaptation.training.train_grape_cnn import build_grape_model, load_class_config


def run_smoke_test():
    cfg = load_class_config()
    pests = cfg["pests"]
    diseases = cfg["diseases"]
    total = cfg["total_classes"]

    assert len(pests) == cfg["num_pests"], "Pest count mismatch in grape_classes.json"
    assert len(diseases) == cfg["num_diseases"], "Disease count mismatch in grape_classes.json"
    assert len(pests) + len(diseases) == total, "Total class count mismatch in grape_classes.json"

    all_ids = [item["id"] for item in pests + diseases]
    assert len(all_ids) == len(set(all_ids)), "Duplicate class IDs found in grape_classes.json"

    model = build_grape_model(num_classes=total)
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)

    assert output.shape == (2, total), f"Expected output shape (2, {total}), got {output.shape}"
    print(f"[PASS] Smoke test passed! Verified {len(pests)} pests, {len(diseases)} diseases, output shape {tuple(output.shape)}.")


if __name__ == "__main__":
    run_smoke_test()
