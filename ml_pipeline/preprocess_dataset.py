import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

SENSOR_COLUMNS = [
    "station_id",
    "temperature_c",
    "humidity_pct",
    "soil_moisture_pct",
    "soil_raw",
]


def load_sensor_log(csv_path: Path) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                rows.append({
                    "timestamp_s": float(row["timestamp_s"]),
                    "station_id": float(row["station_id"]),
                    "temperature_c": float(row["temperature_c"]),
                    "humidity_pct": float(row["humidity_pct"]),
                    "soil_moisture_pct": float(row["soil_moisture_pct"]),
                    "soil_raw": float(row["soil_raw"]),
                })
            except (KeyError, ValueError):
                continue
    rows.sort(key=lambda r: r["timestamp_s"])
    return rows


def match_nearest_sensor(
    timestamp_s: float,
    sensor_rows: List[Dict[str, float]],
    max_tolerance_s: float = 30.0,
) -> Optional[Dict[str, float]]:
    if not sensor_rows:
        return None
    best = min(sensor_rows, key=lambda r: abs(r["timestamp_s"] - timestamp_s))
    if abs(best["timestamp_s"] - timestamp_s) > max_tolerance_s:
        return None
    return best


def preprocess_image(src_path: Path, dst_path: Path, size: Tuple[int, int] = (224, 224)) -> bool:
    img = cv2.imread(str(src_path))
    if img is None:
        return False

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_norm = clahe.apply(l_channel)
    normalized = cv2.merge((l_norm, a_channel, b_channel))
    rgb = cv2.cvtColor(normalized, cv2.COLOR_LAB2BGR)

    resized = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(dst_path), resized))


def build_manifest(
    images_root: Path,
    sensor_csv: Path,
    output_dir: Path,
    img_size: int = 224,
    tolerance_s: float = 30.0,
) -> None:
    sensor_rows = load_sensor_log(sensor_csv)
    manifest_rows: List[Dict[str, str]] = []
    class_counts: Counter = Counter()

    extensions = {".jpg", ".jpeg", ".png"}
    image_files = [
        p for p in images_root.rglob("*")
        if p.is_file() and p.suffix.lower() in extensions
    ]

    for img_path in sorted(image_files):
        # Expected layout: <images_root>/<split>/<class_label>/<timestamp_s>_img.jpg
        rel_parts = img_path.relative_to(images_root).parts
        if len(rel_parts) < 3:
            continue
        split, label = rel_parts[0], rel_parts[1]

        stem_prefix = img_path.stem.split("_")[0]
        try:
            ts_s = float(stem_prefix)
        except ValueError:
            continue

        sensor = match_nearest_sensor(ts_s, sensor_rows, max_tolerance_s=tolerance_s)
        if sensor is None:
            continue

        out_img = output_dir / "images" / split / label / f"{img_path.stem}.jpg"
        if not preprocess_image(img_path, out_img, (img_size, img_size)):
            continue

        class_counts[label] += 1
        manifest_rows.append({
            "split": split,
            "label": label,
            "image_path": str(out_img.relative_to(output_dir)),
            "timestamp_s": f"{ts_s:.2f}",
            "station_id": f"{int(sensor['station_id'])}",
            "temperature_c": f"{sensor['temperature_c']:.2f}",
            "humidity_pct": f"{sensor['humidity_pct']:.2f}",
            "soil_moisture_pct": f"{sensor['soil_moisture_pct']:.2f}",
            "soil_raw": f"{sensor['soil_raw']:.1f}",
        })

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "synced_manifest.csv"
    fieldnames = [
        "split",
        "label",
        "image_path",
        "timestamp_s",
        *SENSOR_COLUMNS,
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Saved {len(manifest_rows)} synchronized records to {manifest_path}")
    print("Class distribution:", dict(class_counts))


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and sync TomatoAI dataset.")
    parser.add_argument("--images-root", type=Path, required=True)
    parser.add_argument("--sensor-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--tolerance-s", type=float, default=30.0)
    args = parser.parse_args()

    build_manifest(
        images_root=args.images_root,
        sensor_csv=args.sensor_csv,
        output_dir=args.output_dir,
        img_size=args.img_size,
        tolerance_s=args.tolerance_s,
    )


if __name__ == "__main__":
    main()

