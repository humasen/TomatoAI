# Grape Cultivation Adaptation (TomatoAI Extension)

This module extends the **TomatoAI** architecture to support vineyard monitoring across **7 pest types** and **8 grape diseases** (**15 total classes**).

## Class Distribution
- **Pests (7 total):** 5 shared with tomato (`aphids`, `spider_mites`, `whitefly`, `thrips`, `leafminer`) + 2 grape-specific (`grape_berry_moth`, `grape_leafhopper`)
- **Diseases (8 total):** 2 shared with tomato (`powdery_mildew`, `gray_mold_botrytis`) + 6 grape-specific (`black_rot`, `downy_mildew`, `esca_black_measles`, `leaf_blight_isariopsis`, `anthracnose`, `phomopsis_cane_and_leaf_spot`)

Full class mappings are stored in `config/grape_classes.json`.

## Usage

### 1. Run Smoke Test (No Dataset Required)
```bash
python -m grape_adaptation.tests.smoke_test_grape
