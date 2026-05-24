# MedAttnAID: Temporal Attention Autoencoder for ECG Anomaly Detection

A deep learning pipeline for detecting cardiac anomalies in ECG data using a Temporal Attention Autoencoder (TAAE) with Clinical Pattern Loss.

## Overview

MedAttnAID implements **Algorithm 1-4** from the sprint:
- **Algorithm 1**: TAAE architecture (BiLSTM encoder-decoder with attention)
- **Algorithm 2**: Clinical Pattern Loss (fidelity + pattern + trend)
- **Algorithm 3**: Training procedure (AdamW + ReduceLROnPlateau + early stopping)
- **Algorithm 4**: Anomaly detection with attention saliency maps

## Project Structure

```
.
├── extract_data_from_postgres.py    # Data extraction from Supabase/TimescaleDB
├── train.py                         # Model training script
├── anomaly_detection.py             # Anomaly detection & inference
├── model.py                         # TAAE architecture (library)
├── loss.py                          # Clinical Pattern Loss (library)
├── data/                            # Data directory (created by extraction)
│   ├── train/                       # Training windows (.npy)
│   ├── val/                         # Validation windows (.npy)
│   └── test/                        # Test windows (.npy)
└── outputs/                         # Model checkpoints & logs (created by training)
```

## Quickstart

### 1. Extract Data from Database

Choose **one or both** sources:

```bash
# Extract from Supabase
python extract_data_from_postgres.py --supabase

# Extract from TimescaleDB
python extract_data_from_postgres.py --timescale

# Attempt Supabase first, fallback to TimescaleDB
python extract_data_from_postgres.py
```

**Output**: Creates `data/train/`, `data/val/`, `data/test/` directories with `.npy` files

### 2. Train the Model

```bash
python train.py --train_dir data/train --val_dir data/val --output_dir outputs
```

**Key hyperparameters** (all optional, defaults provided):
- `--batch_size` (default: 80)
- `--learning_rate` (default: 1e-3)
- `--max_epochs` (default: 1000)
- `--patience` (default: 50 for early stopping)
- `--lambda_fidelity` (default: 0.3)
- `--lambda_pattern` (default: 0.3)
- `--lambda_trend` (default: 0.4)

**Output**: Saves `outputs/best_model.pt` (trained TAAE) and training logs

### 3. Run Anomaly Detection

```bash
python anomaly_detection.py \
  --model_path outputs/best_model.pt \
  --val_data_path data/val \
  --test_data_path data/test \
  --output_dir anomaly_results
```

**Output**: 
- Anomaly scores per window
- Saliency maps (attention heatmaps)
- Patient-level predictions (NORMAL vs PATHOLOGICAL)
- Summary JSON with statistics

## Module Dependencies

| Module | Type | Purpose | Used by |
|--------|------|---------|---------|
| `model.py` | Library | TAAE architecture | train.py, anomaly_detection.py |
| `loss.py` | Library | Clinical Pattern Loss | train.py, anomaly_detection.py |
| `extract_data_from_postgres.py` | Executable | Data pipeline | Standalone |
| `train.py` | Executable | Training pipeline | Standalone |
| `anomaly_detection.py` | Executable | Inference pipeline | Standalone |

## Execution Order

```
1. extract_data_from_postgres.py  →  Creates: data/{train,val,test}/*.npy
                                  ↓
2. train.py                       →  Creates: outputs/best_model.pt
                                  ↓
3. anomaly_detection.py           →  Creates: anomaly_results/
```

## Installation

```bash
pip install numpy torch psycopg2-binary
```

## Data Format

- **Input**: ECG signal windows (shape: `(N_windows, L, f)`)
  - `N_windows`: number of windows
  - `L`: window length (default 100 samples)
  - `f`: number of features/channels (default 2: lead_1, lead_2)

- **Output**: Reconstructed windows + anomaly scores + attention maps

## Architecture Details

### TAAE (Temporal Attention AutoEncoder)
- **Encoder**: BiLSTM(64) → BiLSTM(32) → Attention → Bottleneck(16)
- **Decoder**: Linear projection → BiLSTM(32) → BiLSTM(64) → Output
- **Attention**: Bahdanau-style additive attention

### Clinical Pattern Loss
Combines three normalized components:
- **Fidelity**: Point-wise MSE reconstruction error
- **Pattern**: Gradient sign mismatch rate
- **Trend**: Sliding-window slope MAE

## Database Configuration

### Supabase (European ST-T Database)
- Host: `aws-0-eu-west-1.pooler.supabase.com`
- Port: 6543
- Database: `postgres`

### TimescaleDB
- Host: `ptcr198v53.x2rzbxcsip.tsdb.cloud.timescale.com`
- Port: 39409
- Database: `tsdb`

## Notes

- **Do we need to extract from both databases?** Only if we want data from both sources. Supabase and TimescaleDB may contain different data.
- **Which database should we use?** We Start with Supabase (faster). Use TimescaleDB if we need additional data or have issues with Supabase.
- **Training time**: Depends on data size and hardware. Typical: 10-60 minutes on GPU.
- **Anomaly threshold**: Default 85th percentile of validation losses (configurable via `--percentile`).

## Output Files

After running all pipelines:

```
outputs/
├── best_model.pt              # Best model checkpoint
├── train_losses.json          # Training loss history
└── cploss_stats.json               # CPLoss normalization statistics (fidelity, pattern, trend)

anomaly_results/
├── window_results.json        # Per-window anomaly scores & saliency
├── aggregation.json           # Patient-level predictions
└── summary.json               # Statistics & summary
```

## References

- Sprint 3 documentation
- Algorithm 1-4 implementations
- European ST-T ECG Database
