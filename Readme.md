# TempFormer : A Long Time Series Transformer for Sea Surface Temperature

This repository is a direct adaptation of **WaveFormer** for **Sea Surface Temperature (`WTMP`, °C)** forecasting using the same Informer-based Transformer architecture (`ProbAttention` / `FullAttention`, distilling encoder, generative decoder) and identical model/training configurations.

## Data (NOAA NDBC Historical `stdmet` Archives)
5-year hourly `WTMP` datasets are included under `data/<buoy>/data1.csv` (normalized) and `<buoy>_5Y.csv` (raw °C):
- **41004** (Edisto, SC — `2020–2024`)
- **41013** (Frying Pan Shoals, NC — `2020–2024`)
- **41008** (Grays Reef, GA — `2020–2024`)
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

### Command Line
```bash
python3 train.py --buoy 42039 --pred_len 72 --epochs 10
```

### Google Colab Pro
Open `TempFormer.ipynb` in Google Colab Pro (with GPU runtime enabled) to run experiments across buoys (`41004`, `41013`, `41008`, `42036`, `42039`) and forecast horizons (`24hr`, `48hr`, `72hr`, `96hr`).