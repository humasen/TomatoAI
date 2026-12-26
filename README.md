# TomatoAI
Agricultural mechatronics &amp; computer vision system for tomato ripeness, disease/pest detection, and harvest timing optimization.

## Overview
- **Hardware & Mechanics:** Fusion 360 rail-mounted camera rig, TB6560 stepper motor driver, Arduino Mega/Uno nodes, DHT11 (temperature/humidity), YL-69 (soil moisture), HC-06 (Bluetooth telemetry).
- **Dataset:** 24,000+ greenhouse tomato images collected in Salihli, Manisa, synchronized with environmental readings and balanced across classes (ripeness, 8 pest types, 12 diseases).
- **Models:** Custom CNN (visual feature extraction & classification) + Random Forest (environmental pattern analysis) combined in a hybrid harvest-window predictor.
- **Interfaces:** Streamlit web dashboard and Python client/mobile integration layer.

## Repository Layout
- `hardware_arduino/` — C/C++ firmware for rail motion, hybrid sensing, and main control.
- `ml_pipeline/` — Dataset preprocessing, CNN training, Random Forest training, and hybrid decision logic.
- `web_dashboard/` — Monitoring and harvest-prediction web UI.
- `mobile_app/` — Client/payload formatting layer for mobile telemetry.
- Raw greenhouse imagery (24,000+ captures) is excluded from version control via `.gitignore`.


## Notes on Authorship & Verification
- No pretrained external vision backbones were used; models were trained on independently gathered greenhouse data.
- Update pin assignments, class maps, and calibration constants to match your bench/field wiring before deployment.
