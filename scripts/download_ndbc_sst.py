"""
Download and preprocess 5 years of hourly Sea Surface Temperature (WTMP, degC)
from NOAA NDBC historical standard meteorological (stdmet) archives.

Usage:
    python3 scripts/download_ndbc_sst.py
"""

import gzip
import io
import os
import sys
import urllib.request
import pandas as pd
import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from Tempformer.databuilder.preprocessor import preprocessor


BUOY_YEARS = {
    '41004': [2020, 2021, 2022, 2023, 2024],
    '41013': [2020, 2021, 2022, 2023, 2024],
    '41008': [2020, 2021, 2022, 2023, 2024],
    '42036': [2020, 2021, 2022, 2023, 2024],
    '42039': [2019, 2020, 2021, 2022, 2023],
}


FEATURE_COLS = ['ATMP', 'WSPD', 'WTMP']


def fetch_ndbc_year(station: str, year: int, cols: list[str] = None) -> pd.DataFrame:
    cols = cols or FEATURE_COLS
    url = f'https://www.ndbc.noaa.gov/data/historical/stdmet/{station}h{year}.txt.gz'
    req = urllib.request.Request(url, headers={'User-Agent': 'TempFormer/1.0'})
    with urllib.request.urlopen(req, timeout=30) as resp:
        compressed = resp.read()

    raw_text = gzip.decompress(compressed).decode('utf-8', errors='ignore')
    lines = raw_text.splitlines()
    if not lines:
        return pd.DataFrame(columns=['date'] + cols)

    header_tokens = lines[0].lstrip('#').split()
    data_start = 2 if len(lines) > 1 and lines[1].startswith('#') else 1

    df = pd.read_csv(
        io.StringIO('\n'.join(lines[data_start:])),
        sep=r'\s+',
        names=header_tokens,
        na_values=['MM', '999', '999.0', '99.0', '99.00', '9999.0'],
        on_bad_lines='skip',
    )

    year_col = 'YY' if 'YY' in df.columns else 'YYYY'
    time_cols = [year_col, 'MM', 'DD', 'hh']
    if 'mm' in df.columns:
        time_cols.append('mm')

    for c in time_cols:
        if c not in df.columns:
            return pd.DataFrame(columns=['date'] + cols)
        df[c] = pd.to_numeric(df[c], errors='coerce')

    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        else:
            df[c] = np.nan

    # Filter out NDBC sentinel / physically invalid values
    if 'WTMP' in df.columns:
        df.loc[(df['WTMP'] >= 99.0) | (df['WTMP'] <= -5.0), 'WTMP'] = np.nan
    if 'ATMP' in df.columns:
        df.loc[(df['ATMP'] >= 99.0) | (df['ATMP'] <= -40.0), 'ATMP'] = np.nan
    if 'WSPD' in df.columns:
        df.loc[(df['WSPD'] >= 99.0) | (df['WSPD'] < 0.0), 'WSPD'] = np.nan

    dt_dict = {
        'year': df[year_col],
        'month': df['MM'],
        'day': df['DD'],
        'hour': df['hh'],
        'minute': df['mm'] if 'mm' in df.columns else 0,
    }
    df['date'] = pd.to_datetime(dt_dict, errors='coerce')
    df = df[['date'] + cols].dropna(subset=['date', 'WTMP'])
    return df


def process_buoy(station: str, years: list[int]) -> dict:
    frames = []
    loaded_years = []
    for yr in years:
        try:
            df_yr = fetch_ndbc_year(station, yr, cols=FEATURE_COLS)
            if not df_yr.empty:
                frames.append(df_yr)
                loaded_years.append(yr)
                print(f'  [{station}] {yr}: {len(df_yr)} valid obs (ATMP, WSPD, WTMP)')
            else:
                print(f'  [{station}] {yr}: WARNING no valid obs')
        except Exception as exc:
            print(f'  [{station}] {yr}: ERROR {exc}')

    if not frames:
        raise RuntimeError(f'No data downloaded for station {station}')

    df_all = pd.concat(frames, ignore_index=True)
    df_all = df_all.sort_values('date').set_index('date')

    # Resample to uniform hourly grid and interpolate gaps across all 3 channels
    df_hourly = df_all.resample('1h').mean()
    missing_before = int(df_hourly['WTMP'].isna().sum())
    for c in FEATURE_COLS:
        df_hourly[c] = df_hourly[c].interpolate(method='linear').bfill().ffill()
    df_hourly = df_hourly.reset_index()
    df_hourly['date'] = df_hourly['date'].dt.strftime('%Y-%m-%d %H:%M:%S')

    raw_csv_path = os.path.join(REPO_ROOT, f'{station}_5Y.csv')
    df_hourly.to_csv(raw_csv_path, index=False)

    # Also generate normalized data/{station}/data1.csv
    cwd = os.getcwd()
    try:
        os.chdir(REPO_ROOT)
        max_val = preprocessor(data_path=f'{station}_5Y.csv', buoy=station)
    finally:
        os.chdir(cwd)

    return {
        'buoy': station,
        'years': f'{min(loaded_years)}-{max(loaded_years)}',
        'rows': len(df_hourly),
        'missing_interpolated': missing_before,
        'min_wtmp': float(df_hourly['WTMP'].min()),
        'max_wtmp': float(df_hourly['WTMP'].max()),
        'mean_wtmp': float(df_hourly['WTMP'].mean()),
        'scale_max': max_val,
    }


def main():
    summaries = []
    for station, years in BUOY_YEARS.items():
        print(f'Downloading NDBC WTMP data for buoy {station} ({years[0]}-{years[-1]})...')
        summary = process_buoy(station, years)
        summaries.append(summary)

    summary_df = pd.DataFrame(summaries)
    print('\n=== NDBC Sea Surface Temperature (WTMP) Dataset Summary ===')
    print(summary_df.to_string(index=False))
    summary_df.to_csv(os.path.join(REPO_ROOT, 'data', 'dataset_summary.csv'), index=False)


if __name__ == '__main__':
    main()
