# ML Challenge 2025: Smart Product Pricing Solution

**Team Name:** Anti Gravity  
**Team Members:** Abhishek Kapoor, Ishan Sharma, Ishaan Malhotra, Gurpreet Kaur  
**Submission Date:** 13-10-2025

---

## 1. Executive Summary
We built a multimodal hybrid regressor that fuses three signals: images via a lightweight CNN, structured/tabular features via a scikit-learn pipeline + MLP, and catalog text via frozen sentence embeddings (BAAI/bge-small-en-v1.5) processed by a small MLP. The hybrid model is trained in PyTorch and validated on a 60k/15k split. Final predictions are produced directly by the hybrid model and saved to `results/predictions_fc_hybrid.csv`. A simple blend with XGBoost remains optional.

---

## 2. Methodology Overview

### 2.1 Problem Analysis
The goal is to predict product price from catalog content and product images. We explored data integrity for images and text fields and standardized feature extraction from catalog text (e.g., item name, numeric value, unit) and links.

**Key Observations:**
- Many rows had missing or sparse free-text descriptions; numeric/unit fields were more reliable.
- Some images were missing on disk; we enforced existence checks and substituted a default fallback image when required.
- Price distribution was skewed with long tails; we favored robust training, BN/Dropout regularization, and hold-out validation.

### 2.2 Solution Strategy
**Approach Type:** Hybrid multimodal model (image + tabular + text embeddings), optional blending  
**Core Innovation:** Concatenation-based fusion of CNN image embeddings, engineered tabular features, and frozen text embeddings, followed (optionally) by blending with XGBoost for additional stability.

---

## 3. Model Architecture

### 3.1 Architecture Overview
The model processes images through a compact CNN to obtain image embeddings, processes tabular features (derived from catalog text and metadata) through a scikit-learn `ColumnTransformer` and a PyTorch MLP, and encodes raw catalog text into frozen sentence embeddings using `BAAI/bge-small-en-v1.5`. All three representations are concatenated and passed through fully connected layers to output the final price.

### 3.2 Model Components

**Tabular/Text Feature Pipeline (scikit-learn):**
- Preprocessing: `ColumnTransformer` with dedicated pipelines for numeric and categorical/text-derived columns (imputation, scaling/encoding as applicable).
- Output: Approximately 60 engineered features used by the MLP and fusion layers.

**Image Processing Pipeline:**
- Preprocessing steps: Ensure image presence via file existence check; use fallback image when unavailable; standard resize/normalize assumed by the CNN input.
- Model type: Custom CNN with sequential Conv-BN-ReLU-MaxPool stacks, ending with `AdaptiveAvgPool2d((1,1))` and flatten.
- Key parameters: 4 conv blocks (32→64→128→256 channels), global average pooling; image embedding dimension 256.

**Text Embedding Pipeline:**
- Encoder: `BAAI/bge-small-en-v1.5` sentence transformer (frozen) with 384-dim normalized embeddings; cached to `checkpoints/*_text_embeds.npy` for train/val/test.
- MLP head: Linear(384→128) + BN + ReLU + Dropout(0.3).

**Fusion and Regressor (PyTorch):**
- Tabular MLP: Linear(60→64) + BN + ReLU + Dropout(0.2), then Linear(64→128) + BN + ReLU + Dropout(0.3).
- Fusion: Concatenate image (256), tabular (128), and text (128) embeddings → 512-d.
- Dense head: Linear(512→128) + BN + ReLU + Dropout(0.4) → Linear(128→64) + BN + ReLU + Dropout(0.3) → Linear(64→1).

**Training Config (core):**
- Optimizer: AdamW (lr=1e-4); Loss: MSE; Metrics monitored: MSE (normalized), SMAPE and R² (on inverse-transformed prices).
- Schedule: 30 epochs, batch size 24, checkpointing best val MSE to `checkpoints/best_model_fc.pt`.

---

## 4. Model Performance

### 4.1 Validation Results
- Split: Train 60,000 / Validation 15,000 samples (hold-out) as used in `Upload/train_functional_hybrid.ipynb`.
- Best epoch (by val MSE): ~29/30.
- Normalized-scale validation: MSE ≈ 0.551–0.555, R² ≈ 0.42 (normalized).
- Real-scale metrics (after inverse transform): **SMAPE ≈ 0.535**, **R² ≈ 0.33**.

Predictions: The hybrid model’s test predictions are saved to `results/predictions_fc_hybrid.csv`.

Optional blending: A simple average with XGBoost can be applied if desired, e.g., `avg_price = 0.45 * price_xgb + 0.55 * price_hybrid`, producing `results/hybrid_predictions_avg.csv` (not enabled by default in the final run).

## 5. Conclusion
A multimodal fusion of image and structured features, followed by a lightweight blending with XGBoost, yielded robust price predictions. The approach handles missing images/text gracefully and benefits from regularization and simple ensembling to reduce variance.

---

## Appendix

### A. Code artefacts
- Primary training notebook: `Upload/train_functional_hybrid.ipynb`  
- Model definition: Defined in-notebook (see `ViTPricePredictor`); optional reference: `src/modal.py`  
- Feature and label pipelines: exported to `exports/pipeline_functional_hybrid.pkl` and `exports/label_num_pipeline_functional_hybrid.pkl`  
- Text embeddings cache: `checkpoints/train_text_embeds.npy`, `checkpoints/val_text_embeds.npy`, `checkpoints/test_text_embeds.npy`  
- Checkpoints: `checkpoints/best_model_fc.pt`, `checkpoints/final_checkpoint_fc.pt`

### B. Additional Results
- Hybrid predictions (saved): `results/predictions_fc_hybrid.csv`  
- Optional blended predictions (if enabled): `results/hybrid_predictions_avg.csv`  
- Intermediate XGBoost predictions for blending (optional): `results/xgb_predictions_2.csv`

---

