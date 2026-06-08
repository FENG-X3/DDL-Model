# DDL-Model

PyTorch implementation of Dynamic Discard Deep Learning (DDL) for mixed-accuracy crop yield prediction (KDD 2026).

## Setup

```bash
pip install -r requirements.txt
```

## Data files (user-provided)

Training reads two Excel tables only. Place them before running:

| File | Location |
|------|----------|
| High-accuracy observations | `data/HA_Data.xlsx` |
| Low-accuracy simulations | `data/LA_Data.xlsx` |

Both files must contain the 14 input columns used in the paper (Longitude, Latitude, Province, Tem, Pre, rate, SOC, TN, Clay, pH, BD, CEC, n_control, irrigation) plus target column `Yield`. The HA workbook uses sheet `Yield` by default (see `config.json`).

`docs/List of References.docx` documents literature sources for the high-accuracy dataset. It is **not** loaded by the training code.

## Train

```bash
python run.py
```

Optional: `python run.py --config config.json --seed 43`

Outputs under `outputs/rice/`: `model.pt`, `metrics.json`, `history.json`, `y_pred.npy`.

## Method

- Feature Attention Gating + modified residual blocks (512/256) + multi-task heads (yield + HA/LA classification)
- Soft dynamic discard on low-accuracy samples, phased HA warmup, bounded LA introduction, adaptive task weights
- Preprocessing: Province one-hot; `n_control` binary; other continuous features robust-scaled with degree-2 interaction-only polynomials

Hyperparameters are in `config.json`.

## Layout

| File | Role |
|------|------|
| `model.py` | DDL network |
| `trainer.py` | Training loop, soft discard, early stopping |
| `schedules.py` | LA usage and gamma schedules |
| `data.py` | Preprocessing and splits |
| `config.json` | Default experiment settings |
