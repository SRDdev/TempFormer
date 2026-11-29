"""
Real-time / Latest-Year Inference & Accuracy Evaluation for TempFormer.

Loads a saved TempFormer checkpoint from ./tempformer_checkpoints/<setting>/checkpoint.pth,
fetches the latest year of NDBC stdmet WTMP data for a buoy (e.g. 2025), runs sliding-window
forecasts across the latest year, and reports accuracy metrics in degrees Celsius (degC).

Usage:
    python3 realtime_inference.py --buoy 41013 --pred_len 72 --year 2025
    python3 realtime_inference.py --buoy 41013 --pred_len 72 --checkpoint ./tempformer_checkpoints/<setting>/checkpoint.pth
"""

import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from Tempformer.config import TempformerConfig, TempformerV2Config
from Tempformer.models.model import Tempformer, TempformerStack
from Tempformer.models.v2 import TempformerV2
from Tempformer.utils.metrics import metric, CORR
from Tempformer.utils.timefeatures import time_features
from Tempformer.utils.tools import StandardScaler
from scripts.download_ndbc_sst import fetch_ndbc_year


def find_checkpoint(buoy: str, pred_len: int, model: str = 'tempformerv2', attn: str = None, explicit_path: str = None) -> str:
    if explicit_path:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(f'Checkpoint not found: {explicit_path}')
        return explicit_path

    if attn:
        pattern = os.path.join(
            'tempformer_checkpoints',
            f'{model}_*_pl{pred_len}_*at{attn}_*buoy{buoy}',
            'checkpoint.pth',
        )
        matches = sorted(glob.glob(pattern))
    else:
        matches = []
    if not matches:
        pattern_any = os.path.join('tempformer_checkpoints', f'{model}_*_pl{pred_len}_*buoy{buoy}', 'checkpoint.pth')
        matches = sorted(glob.glob(pattern_any))
    if not matches:
        raise FileNotFoundError(
            f'No checkpoint found for model={model}, buoy={buoy}, pred_len={pred_len} under ./tempformer_checkpoints/. '
            f'Pass --checkpoint explicitly.'
        )
    return matches[0]


FEATURE_COLS = ['ATMP', 'WSPD', 'WTMP']


def load_training_scaler(buoy: str, features: str = 'MS'):
    raw_csv = f'{buoy}_5Y.csv'
    norm_csv = os.path.join('data', buoy, 'data1.csv')
    if not os.path.exists(raw_csv) or not os.path.exists(norm_csv):
        raise FileNotFoundError(f'Missing {raw_csv} or {norm_csv}. Run scripts/download_ndbc_sst.py first.')

    raw_df = pd.read_csv(raw_csv)
    max_val = float(raw_df['WTMP'].max())
    cols = FEATURE_COLS if features in ('M', 'MS') and all(c in raw_df.columns for c in FEATURE_COLS) else ['WTMP']
    col_max = np.array([max(float(raw_df[c].max()), 1e-6) for c in cols], dtype=np.float32)

    norm_df = pd.read_csv(norm_csv)
    num_train = int(len(norm_df) * 0.7)
    train_vals = norm_df[cols].values[:num_train]

    scaler = StandardScaler()
    scaler.fit(train_vals)
    return scaler, max_val, cols, col_max


def fetch_latest_year_hourly(buoy: str, year: int, cols: list[str] = None) -> pd.DataFrame:
    cols = cols or FEATURE_COLS
    print(f'Fetching latest NDBC stdmet data ({", ".join(cols)}) for buoy {buoy}, year {year}...')
    df = fetch_ndbc_year(station=buoy, year=year, cols=cols)
    if df.empty:
        raise RuntimeError(f'No valid WTMP observations found for buoy {buoy} in {year}.')

    df = df.sort_values('date').set_index('date')
    df_hourly = df.resample('1h').mean()
    missing_count = int(df_hourly['WTMP'].isna().sum())
    for c in cols:
        df_hourly[c] = df_hourly[c].interpolate(method='linear').bfill().ffill()
    df_hourly = df_hourly.reset_index()
    print(
        f'Loaded {len(df_hourly)} hourly rows for {year} '
        f'({missing_count} missing hours interpolated) | '
        f'WTMP Range: [{df_hourly["WTMP"].min():.2f}, {df_hourly["WTMP"].max():.2f}] degC'
    )
    return df_hourly


def build_model_from_args(args, device):
    if args.model == 'tempformerv2':
        model = TempformerV2(
            enc_in=args.enc_in,
            c_out=args.c_out,
            seq_len=args.seq_len,
            out_len=args.pred_len,
            d_model=args.d_model,
            n_heads=args.n_heads,
            e_layers=args.e_layers,
            d_ff=args.d_ff,
            dropout=args.dropout,
            head_dropout=getattr(args, 'head_dropout', None) or 0.25,
            patch_len=getattr(args, 'patch_len', None) or 16,
            stride=getattr(args, 'stride', None) or 8,
            freq=args.freq,
            embed=args.embed,
        ).float().to(device)
        return model

    model_dict = {'tempformer': Tempformer, 'tempformerstack': TempformerStack}
    e_layers = args.e_layers if args.model == 'tempformer' else args.s_layers
    model = model_dict[args.model](
        args.enc_in,
        args.dec_in,
        args.c_out,
        args.seq_len,
        args.label_len,
        args.pred_len,
        args.factor,
        args.d_model,
        args.n_heads,
        e_layers,
        args.d_layers,
        args.d_ff,
        args.dropout,
        args.attn,
        args.embed,
        args.freq,
        args.activation,
        args.output_attention,
        args.distil,
        args.mix,
        device,
    ).float().to(device)
    return model


def evaluate_realtime(args, model, scaler, max_val, cols, col_max, df_hourly, device, batch_size=64, stride=1):
    norm_vals = df_hourly[cols].values / col_max
    scaled_vals = scaler.transform(norm_vals)
    raw_vals = df_hourly[['WTMP']].values

    df_stamp = pd.DataFrame({'date': pd.to_datetime(df_hourly['date'])})
    data_stamp = time_features(df_stamp, timeenc=1 if args.embed == 'timeF' else 0, freq=args.freq)

    total_len = len(df_hourly)
    window_len = args.seq_len + args.pred_len
    if total_len < window_len:
        raise ValueError(f'Not enough hourly rows ({total_len}) for seq_len+pred_len ({window_len}).')

    indices = list(range(0, total_len - window_len + 1, stride))
    preds_list, trues_list = [], []

    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start:start + batch_size]
            bx, by, bxm, bym = [], [], [], []
            for idx in batch_idx:
                s_begin = idx
                s_end = s_begin + args.seq_len
                r_begin = s_end - args.label_len
                r_end = r_begin + args.label_len + args.pred_len

                bx.append(scaled_vals[s_begin:s_end])
                label_part = scaled_vals[r_begin:r_begin + args.label_len]
                zero_pad = np.zeros((args.pred_len, scaled_vals.shape[-1]), dtype=np.float32)
                by.append(np.concatenate([label_part, zero_pad], axis=0))
                bxm.append(data_stamp[s_begin:s_end])
                bym.append(data_stamp[r_begin:r_end])

            batch_x = torch.tensor(np.array(bx), dtype=torch.float32, device=device)
            dec_inp = torch.tensor(np.array(by), dtype=torch.float32, device=device)
            batch_x_mark = torch.tensor(np.array(bxm), dtype=torch.float32, device=device)
            batch_y_mark = torch.tensor(np.array(bym), dtype=torch.float32, device=device)

            out = model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
            if args.output_attention:
                out = out[0]
            out_inv = scaler.inverse_transform(out).cpu().numpy() * max_val

            for k, idx in enumerate(batch_idx):
                s_end = idx + args.seq_len
                trues_list.append(raw_vals[s_end:s_end + args.pred_len])
                preds_list.append(out_inv[k])

    preds = np.array(preds_list)
    trues = np.array(trues_list)
    return preds, trues


def main():
    parser = argparse.ArgumentParser(description='Real-time / Latest-Year TempFormer Inference & Accuracy Check')
    parser.add_argument('--model', type=str, default='tempformerv2', choices=['tempformerv2', 'tempformer'],
                        help='Model architecture (tempformerv2 or tempformer)')
    parser.add_argument('--buoy', type=str, default='41013', help='NDBC buoy ID')
    parser.add_argument('--year', type=int, default=2025, help='Latest year to fetch from NDBC for evaluation')
    parser.add_argument('--pred_len', type=int, default=72, help='Forecast horizon in hours')
    parser.add_argument('--seq_len', type=int, default=0, help='Lookback length in hours (default: 2 * pred_len)')
    parser.add_argument('--attn', type=str, default=None, choices=['prob', 'full', 'sdpa'])
    parser.add_argument('--d_model', type=int, default=None)
    parser.add_argument('--n_heads', type=int, default=None)
    parser.add_argument('--e_layers', type=int, default=None)
    parser.add_argument('--d_layers', type=int, default=None)
    parser.add_argument('--d_ff', type=int, default=None)
    parser.add_argument('--stride', type=int, default=6, help='Sliding window stride in hours (1 = every hour)')
    parser.add_argument('--checkpoint', type=str, default=None, help='Explicit path to checkpoint.pth')
    args_cli = parser.parse_args()

    ckpt_path = find_checkpoint(args_cli.buoy, args_cli.pred_len, args_cli.model, args_cli.attn, args_cli.checkpoint)
    print(f'Using checkpoint: {ckpt_path}')

    seq_len = args_cli.seq_len if args_cli.seq_len > 0 else int(args_cli.pred_len * 2)
    config_fn = TempformerV2Config if args_cli.model == 'tempformerv2' else TempformerConfig
    args = config_fn(
        sequence=seq_len,
        label=args_cli.pred_len,
        pred=args_cli.pred_len,
        buoy=args_cli.buoy,
    )
    for key in ('attn', 'd_model', 'n_heads', 'e_layers', 'd_layers', 'd_ff'):
        val = getattr(args_cli, key)
        if val is not None:
            setattr(args, key, val)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'Running inference on: {device}')

    scaler, max_val, cols, col_max = load_training_scaler(args_cli.buoy, features=args.features)
    args.enc_in = len(cols)
    args.dec_in = len(cols)
    df_latest = fetch_latest_year_hourly(args_cli.buoy, args_cli.year, cols=cols)

    model = build_model_from_args(args, device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))

    preds, trues = evaluate_realtime(args, model, scaler, max_val, cols, col_max, df_latest, device, stride=args_cli.stride)
    mae, mse, rmse, mape, mspe = metric(preds, trues)
    corr = float(CORR(preds.reshape(-1, 1), trues.reshape(-1, 1)))

    print('\n=== Real-Time / Latest-Year Accuracy (degC) ===')
    print(f'Model: {args_cli.model} | Buoy: {args_cli.buoy} | Year: {args_cli.year} | Horizon: {args_cli.pred_len}hr | Windows: {len(preds)}')
    print(f'MAE : {mae:.4f} degC')
    print(f'RMSE: {rmse:.4f} degC')
    print(f'MSE : {mse:.4f}')
    print(f'MAPE: {mape * 100:.2f}%')
    print(f'CORR: {corr:.4f}')

    os.makedirs('results', exist_ok=True)
    summary_path = f'results/realtime_{args_cli.model}_{args_cli.buoy}_{args_cli.year}_{args_cli.pred_len}hr.csv'
    pd.DataFrame([{
        'model': args_cli.model,
        'buoy': args_cli.buoy,
        'year': args_cli.year,
        'pred_len_hr': args_cli.pred_len,
        'windows': len(preds),
        'mae_degC': round(float(mae), 4),
        'rmse_degC': round(float(rmse), 4),
        'mse': round(float(mse), 4),
        'mape': round(float(mape), 4),
        'corr': round(corr, 4),
        'checkpoint': ckpt_path,
    }]).to_csv(summary_path, index=False)

    # Plot the most recent forecast window (full 0-to-max Y-axis range)
    y_true = trues[-1, :, 0]
    y_pred = preds[-1, :, 0]
    y_min = 0.0
    y_max = float(max(max_val, y_true.max(), y_pred.max())) + 1.0

    plt.figure(figsize=(14, 5))
    plt.plot(y_true, label='Ground-Truth (Latest)', color='k')
    plt.plot(y_pred, label=f'{args_cli.model} Forecast', color='r')
    plt.ylim(y_min, y_max)
    plt.ylabel('Sea Surface Temp (°C)')
    plt.xlabel('Forecast Hour')
    plt.title(f'{args_cli.model} Real-Time Test — Buoy {args_cli.buoy} ({args_cli.year}, {args_cli.pred_len}hr) | RMSE={rmse:.2f}°C')
    plt.legend()
    plt.grid()
    plot_path = f'results/realtime_{args_cli.model}_{args_cli.buoy}_{args_cli.year}_{args_cli.pred_len}hr.png'
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f'Saved metrics to {summary_path} and plot to {plot_path}')


if __name__ == '__main__':
    main()
