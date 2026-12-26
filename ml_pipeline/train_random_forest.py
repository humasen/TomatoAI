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

def load_manifest_classes(manifest_path: Path) -> List[str]:
    classes = set()
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "").strip()
            if label:
                classes.add(label)
    if not classes:
        raise ValueError(f"No labels found in {manifest_path}")
    return sorted(classes)


def load_split_rows(
    manifest_path: Path,
    split_name: str,
    classes: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    label_to_idx: Dict[str, int] = {c: i for i, c in enumerate(classes)}
    x_rows: List[List[float]] = []
    y_idx: List[int] = []

    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("split", "").strip() != split_name:
                continue
            label = row.get("label", "").strip()
            if label not in label_to_idx:
                continue
            try:
                feats = [float(row[col]) for col in FEATURE_COLUMNS]
            except (KeyError, ValueError):
                continue
            x_rows.append(feats)
            y_idx.append(label_to_idx[label])

    if not x_rows:
        raise ValueError(f"No valid rows found for split='{split_name}' in {manifest_path}")

    return np.array(x_rows, dtype=np.float32), np.array(y_idx, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Random Forest on TomatoAI sensor data.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to synced_manifest.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/rf"))
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    classes = load_manifest_classes(args.manifest)
    labels_all = list(range(len(classes)))

    x_train, y_train = load_split_rows(args.manifest, "train", classes)
    x_val, y_val = load_split_rows(args.manifest, "val", classes)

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
            labels=labels_all,
            target_names=classes,
            zero_division=0,
        )
    )

    importances = sorted(
        zip(FEATURE_COLUMNS, model.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    print("Feature importances:", {k: round(float(v), 4) for k, v in importances})

    try:
        x_test, y_test = load_split_rows(args.manifest, "test", classes)
        test_preds = model.predict(x_test)
        print(f"Test Accuracy: {accuracy_score(y_test, test_preds):.4f}")
        print(f"Test Macro F1: {f1_score(y_test, test_preds, average='macro', zero_division=0):.4f}")
    except ValueError:
        pass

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
