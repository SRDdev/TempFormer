# TempFormer : A Long Time Series Transformer for Sea Surface Temperature

**TempFormer** forecasts hourly **Sea Surface Temperature (`WTMP`, °C)** across NOAA NDBC buoys (`24hr`–`96hr` horizons).

This branch (`feat/modern-architecture`) introduces **TempformerV2.1** alongside the original Informer-based **Tempformer (V1)** baseline:
- **Last-value anchoring + Moving-Average Trend/Seasonal decomposition** (eliminates multi-day mean lag)
- **Channel-independent 16h Patching** + **Pre-LN `RMSNorm` / `RoPE` / PyTorch `SDPA` / `SwiGLU`**
- **Regularized bottleneck head + future timestamp conditioning (`x_mark_dec`)**
- **`SlopeHuberLoss`** + **`AdamW` + Cosine Annealing** (~0.55M parameters vs. 22.88M in V1)

---

## Benchmark Highlights (`41013` 2025 Out-of-Sample & Multi-Buoy Suite)

| Horizon (Buoy `41013`, 2025) | V1 (`Tempformer`, 22.88M) | **V2.1 (`TempformerV2`, ~0.55M)** | Improvement |
| :--- | :---: | :---: | :--- |
| **24hr** | `0.4329 °C` MAE / `0.7175 °C` RMSE | **`0.4143 °C` MAE** / `0.7354 °C` RMSE | **-4.3% MAE** |
| **48hr** | `0.6908 °C` MAE / `1.0770 °C` RMSE | **`0.5810 °C` MAE** / **`0.9409 °C` RMSE** | **-15.9% MAE, -12.6% RMSE** |
| **72hr** | `0.8127 °C` MAE / `1.2137 °C` RMSE | **`0.7031 °C` MAE** / **`1.0801 °C` RMSE** | **-13.5% MAE, -11.0% RMSE** |

- **Best overall test-set accuracy**: Buoy `41008` (`24hr`) — **`0.1879 °C` MAE**, **`0.2735 °C` RMSE**, **`0.9946` CORR**.
- **Full 12-experiment analysis, plots, and architecture breakdown**: see **[`RESULTS.md`](RESULTS.md)**.

---

## Data (NOAA NDBC Historical `stdmet` Archives)
5-year hourly `WTMP` datasets are included under `data/<buoy>/data1.csv` (normalized) and `<buoy>_5Y.csv` (raw °C):
- **41004** (Edisto, SC — `2020–2024`)
- **41008** (Grays Reef, GA — `2020–2024`)
- **41013** (Frying Pan Shoals, NC — `2020–2024`)
- **42036** (West Tampa, FL — `2020–2024`)
- **42039** (Pensacola, FL — `2019–2023`)

To re-download and preprocess the NDBC data:
```bash
python3 scripts/download_ndbc_sst.py
```

## Installation
```bash
pip install -r requirements.txt
```

## Usage

### Training (`TempformerV2` or `Tempformer` V1)
```bash
# Train TempformerV2.1 (default)
python3 train.py --model tempformerv2 --buoy 41013 --pred_len 72 --epochs 10

# Train V1 Informer baseline
python3 train.py --model tempformer --buoy 41013 --pred_len 72 --epochs 10
```

### Real-Time / Latest-Year Evaluation (2025)
```bash
python3 realtime_inference.py --model tempformerv2 --buoy 41013 --pred_len 72 --year 2025
```

### Google Colab Pro
Open `TempFormer.ipynb` in Google Colab Pro (GPU runtime) to run both the V1 suite (`./tempformer_checkpoints/`, `./results/`) and the V2 suite (`./tempformerv2_checkpoints/`, `./results_v2/`).