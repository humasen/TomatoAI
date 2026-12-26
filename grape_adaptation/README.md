## Crop Adaptation: Grapes
The `grape_adaptation/` module extends the TomatoAI pipeline to vineyard monitoring across **7 pest types** and **8 grape diseases** (15 total classes), including shared and crop-specific mappings (`config/grape_classes.json`), training/fine-tuning (`training/train_grape_cnn.py`), inference (`inference/predict_grape.py`), and smoke testing (`tests/smoke_test_grape.py`).
