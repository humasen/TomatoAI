import csv
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    root = Path("data/sample_raw")
    classes = ["ripe_tomato", "late_blight"]
    splits = ["train", "val"]

    rng = np.random.default_rng(42)
    sensor_rows = []
    ts = 1700000000.0

    for split in splits:
        for label in classes:
            out_dir = root / split / label
            out_dir.mkdir(parents=True, exist_ok=True)
            for i in range(4):
                img_arr = rng.integers(40, 220, size=(224, 224, 3), dtype=np.uint8)
                if label == "ripe_tomato":
                    img_arr[:, :, 0] = np.clip(img_arr[:, :, 0] + 35, 0, 255)
                img_name = f"{int(ts)}_img.jpg"
                Image.fromarray(img_arr).save(out_dir / img_name)

                sensor_rows.append({
                    "timestamp_s": f"{ts:.2f}",
                    "station_id": str(i % 4),
                    "temperature_c": f"{rng.uniform(20.0, 29.0):.2f}",
                    "humidity_pct": f"{rng.uniform(55.0, 82.0):.2f}",
                    "soil_moisture_pct": f"{rng.uniform(35.0, 75.0):.2f}",
                    "soil_raw": f"{rng.uniform(380, 720):.1f}",
                })
                ts += 10.0

    csv_path = Path("data/sample_sensors.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp_s",
                "station_id",
                "temperature_c",
                "humidity_pct",
                "soil_moisture_pct",
                "soil_raw",
            ],
        )
        writer.writeheader()
        writer.writerows(sensor_rows)

    print(f"Generated sample dataset under {root} and {csv_path}")


if __name__ == "__main__":
    main()
