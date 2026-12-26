import argparse
import csv
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score

FEATURE_COLUMNS = [
    "station_id",
    "temperature_c",
    "humidity_pct",
    "soil_moisture_pct",
    "soil_raw",
]


def load_split_rows(manifest_path: Path, split_name: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    x_rows: List[List[float]] = []
    y_labels: List[str] = []

    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split", "").strip() != split_name:
                continue
            try:
                feats = [float(row[col]) for col in FEATURE_COLUMNS]
                label = row["label"].strip()
            except (KeyError, ValueError):
                continue
            x_rows.append(feats)
            y_labels.append(label)

    if not x_rows:
        raise ValueError(f"No rows found for split='{split_name}' in {manifest_path}")

    classes = sorted(set(y_labels))
    label_to_idx: Dict[str, int] = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([label_to_idx[lbl] for lbl in y_labels], dtype=np.int64)
    return np.array(x_rows, dtype=np.float32), y_idx, classes


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest on TomatoAI sensor data.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to synced_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/rf"))
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    x_train, y_train, classes = load_split_rows(args.manifest, "train")
    x_val, y_val, _ = load_split_rows(args.manifest, "val")

    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=args.seed,
    )
    model.fit(x_train, y_train)

    val_preds = model.predict(x_val)
    val_acc = accuracy_score(y_val, val_preds)
    val_f1 = f1_score(y_val, val_preds, average="macro", zero_division=0)

    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Validation Macro F1: {val_f1:.4f}")
    print(
        classification_report(
            y_val,
            val_preds,
            target_names=classes,
            zero_division=0,
        )
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = args.output_dir / "random_forest_model.pkl"
    with bundle_path.open("wb") as f:
        pickle.dump(
            {
                "model": model,
                "classes": classes,
                "feature_columns": FEATURE_COLUMNS,
            },
            f,
        )
    print(f"Saved Random Forest bundle to {bundle_path}")


if __name__ == "__main__":
    main()
