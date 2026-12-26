import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_pipeline.hybrid_harvest_predictor import fuse_predictions


@dataclass
class TelemetryFrame:
    station_id: int
    temperature_c: float
    humidity_pct: float
    soil_moisture_pct: float
    soil_raw: float


def parse_arduino_data_line(line: str) -> TelemetryFrame:
    """Parses 'DATA,station,temp,hum,soil_pct,soil_raw' from main_controller.ino."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 6 or parts[0] != "DATA":
        raise ValueError(f"Unsupported telemetry line: {line}")
    return TelemetryFrame(
        station_id=int(parts[1]),
        temperature_c=float(parts[2]),
        humidity_pct=float(parts[3]),
        soil_moisture_pct=float(parts[4]),
        soil_raw=float(parts[5]),
    )


def build_mobile_summary(
    frame: TelemetryFrame,
    cnn_label: str,
    cnn_conf: float,
    rf_label: str,
    rf_conf: float,
) -> Dict[str, Any]:
    decision = fuse_predictions(
        station_id=frame.station_id,
        cnn_label=cnn_label,
        cnn_conf=cnn_conf,
        rf_label=rf_label,
        rf_conf=rf_conf,
        temperature_c=frame.temperature_c,
        humidity_pct=frame.humidity_pct,
        soil_moisture_pct=frame.soil_moisture_pct,
    )
    return {
        "telemetry": asdict(frame),
        "decision": asdict(decision),
    }


if __name__ == "__main__":
    sample_line = "DATA,2,24.5,68.0,54,520"
    frame = parse_arduino_data_line(sample_line)
    summary = build_mobile_summary(
        frame=frame,
        cnn_label="ripe_tomato",
        cnn_conf=0.96,
        rf_label="optimal_microclimate",
        rf_conf=0.90,
    )
    print(json.dumps(summary, indent=2))
