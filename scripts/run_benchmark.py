"""
Automated, Crash-Safe, Resumable 1d-7d Univariate Benchmark Runner.

Benchmarks Baseline WaveFormer/Informer (V1: tempformer) vs. TempformerV2.1 (tempformerv2)
across 2020-2024 NDBC buoys and 1d-7d horizons (24h..168h), saving all checkpoints,
per-run plots, 2025 out-of-sample evaluations, and summary gain/drop plots directly
to --output_dir (e.g., Google Drive).

Usage:
    python3 scripts/run_benchmark.py --output_dir /content/drive/MyDrive/TempFormer_1d_7d
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from build.build import TempFormer
from Tempformer.config import TempformerConfig, TempformerV2Config
from Tempformer.databuilder.preprocessor import preprocessor
from Tempformer.utils.metrics import metric, CORR
from Tempformer.utils.plot import plot
from Tempformer.utils.benchmark_plots import generate_all_benchmark_plots
from realtime_inference import (
    load_training_scaler,
    fetch_latest_year_hourly,
    build_model_from_args,
    evaluate_realtime,
)


DEFAULT_HORIZONS = [24, 48, 72, 96, 120, 144, 168]
LONG_ABLATIONS = [
    # (buoy, pred_len, seq_len) for >72h lookback exploration
    ('41013', 96, 336),
    ('41013', 120, 360),
    ('41013', 168, 504),
]


def make_setting_name(args, buoy: str) -> str:
    return (
        f'{args.model}_{args.data}_ft{args.features}_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_'
        f'dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}_df{args.d_ff}_'
        f'at{args.attn}_fc{args.factor}_eb{args.embed}_dt{args.distil}_mx{args.mix}_{args.des}_0_buoy{buoy}'
    )


def run_realtime_for_checkpoint(args, ckpt_path: str, buoy: str, eval_year: int, rt_dir: str,
                                df_latest_cache: dict, scaler_cache: dict, stride: int = 6):
    if eval_year <= 0:
        return None
    try:
        if buoy not in scaler_cache:
            scaler_cache[buoy] = load_training_scaler(buoy, features='S')
        scaler, max_val, cols, col_max = scaler_cache[buoy]

        key = (buoy, eval_year)
        if key not in df_latest_cache:
            df_latest_cache[key] = fetch_latest_year_hourly(buoy, eval_year, cols=['WTMP'])
        df_latest = df_latest_cache[key]

        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        model = build_model_from_args(args, device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))

        preds, trues = evaluate_realtime(args, model, scaler, max_val, cols, col_max, df_latest, device, stride=stride)
        mae, mse, rmse, mape, _ = metric(preds, trues)
        corr = float(CORR(preds.reshape(-1, 1), trues.reshape(-1, 1)))

        os.makedirs(rt_dir, exist_ok=True)
        y_true = trues[-1, :, 0]
        y_pred = preds[-1, :, 0]
        plt.figure(figsize=(14, 5))
        plt.plot(y_true, label='Ground-Truth (Latest)', color='k')
        plt.plot(y_pred, label=f'{args.model} Forecast', color='r')
        plt.ylim(0.0, float(max(max_val, y_true.max(), y_pred.max())) + 1.0)
        plt.ylabel('Sea Surface Temp (°C)')
        plt.xlabel('Forecast Hour')
        plt.title(f'{args.model} {eval_year} Eval — Buoy {buoy} (sl{args.seq_len}, {args.pred_len}hr) | RMSE={rmse:.2f}°C')
        plt.legend()
        plt.grid()
        plot_path = os.path.join(rt_dir, f'realtime_{args.model}_{buoy}_{eval_year}_sl{args.seq_len}_pl{args.pred_len}.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()

        return {
            'rt_mae_degC': round(float(mae), 4),
            'rt_rmse_degC': round(float(rmse), 4),
            'rt_mape': round(float(mape), 4),
            'rt_corr': round(corr, 4),
            'rt_plot_path': plot_path,
        }
    except Exception as exc:
        print(f'  [WARN] {eval_year} realtime eval failed for {args.model} buoy={buoy} pl={args.pred_len}: {exc}')
        return None


def _df_to_md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        headers = [str(c) for c in df.columns]
        rows_str = [
            '| ' + ' | '.join(headers) + ' |',
            '| ' + ' | '.join(['---'] * len(headers)) + ' |',
        ]
        for _, r in df.iterrows():
            rows_str.append('| ' + ' | '.join(str(r[c]) for c in df.columns) + ' |')
        return '\n'.join(rows_str)


def write_markdown_report(results_df: pd.DataFrame, gain_df: pd.DataFrame, output_dir: str, buoys: list[str]):
    lines = [
        '# TempFormer 1d–7d Univariate Benchmark Report\n\n',
        f'- **Buoys evaluated (`2020–2024` 5-year span)**: `{", ".join(buoys)}` *(univariate `WTMP` only)*\n',
        f'- **Total completed runs**: **{len(results_df)}**\n',
    ]
    if len(buoys) == 3:
        lines.append('- **Dataset note**: `41004`, `41008`, and `41013` provide complete 5-year `2020–2024` archives; `42036` (`2021–2023`) and `42039` (`2019–2022`) were excluded from the aligned 5-year comparison.\n')
    lines.append('\n')

    if not gain_df.empty:
        std_g = gain_df[gain_df['seq_len_hr'] == 2 * gain_df['pred_len_hr']]
        if not std_g.empty:
            avg_mae_gain = std_g['mae_gain_pct'].mean()
            avg_rmse_gain = std_g['rmse_gain_pct'].mean()
            wins = int((std_g['mae_gain_pct'] > 0).sum())
            lines.append(f'- **Average V2.1 Gain over V1 (Test MAE)**: **`{avg_mae_gain:+.2f}%`** ({wins}/{len(std_g)} buoy-horizon pairs improved)\n')
            lines.append(f'- **Average V2.1 Gain over V1 (Test RMSE)**: **`{avg_rmse_gain:+.2f}%`**\n\n')

        lines.append('## V1 (WaveFormer/Informer) vs. V2.1 Accuracy Gains & Drops\n\n')
        cols = [
            'buoy', 'pred_len_hr', 'seq_len_hr',
            'test_mae_degC_v1', 'test_mae_degC_v2', 'mae_gain_degC', 'mae_gain_pct',
            'test_rmse_degC_v1', 'test_rmse_degC_v2', 'rmse_gain_degC', 'rmse_gain_pct',
            'test_corr_v1', 'test_corr_v2',
        ]
        cols = [c for c in cols if c in gain_df.columns]
        lines.append(_df_to_md(gain_df[cols].round(4)))
        lines.append('\n\n')

    lines.append('## Full Experiment Results\n\n')
    drop_cols = [c for c in ('checkpoint', 'plot_path', 'rt_plot_path') if c in results_df.columns]
    lines.append(_df_to_md(results_df.drop(columns=drop_cols)))
    lines.append('\n')

    report_path = os.path.join(output_dir, 'BENCHMARK_REPORT.md')
    with open(report_path, 'w') as f:
        f.writelines(lines)
    print(f'Saved report to {report_path}')


def main():
    parser = argparse.ArgumentParser(description='Automated 1d-7d Univariate Benchmark Runner')
    parser.add_argument('--buoys', type=str, default='41004,41008,41013',
                        help='Comma-separated NDBC buoy IDs (or "auto" to read 2020-2024 buoys from data/dataset_summary.csv)')
    parser.add_argument('--horizons', type=str, default='24,48,72,96,120,144,168',
                        help='Comma-separated forecast horizons in hours (1d-7d)')
    parser.add_argument('--models', type=str, default='tempformer,tempformerv2',
                        help='Models to benchmark (tempformer=V1 Informer, tempformerv2=V2.1)')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval_year', type=int, default=2025, help='Out-of-sample NDBC year (0 to disable)')
    parser.add_argument('--include_long_ablations', action='store_true',
                        help='Include 3 extended lookback ablations for pred_len > 72h on Buoy 41013')
    parser.add_argument('--output_dir', type=str, default='./benchmark_1d_7d',
                        help='Root directory (local or Google Drive) for checkpoints, plots, and CSVs')
    args_cli = parser.parse_args()

    os.environ['WANDB_MODE'] = 'disabled'
    os.makedirs(args_cli.output_dir, exist_ok=True)

    if args_cli.buoys.strip().lower() == 'auto':
        summary_csv = os.path.join(REPO_ROOT, 'data', 'dataset_summary.csv')
        sdf = pd.read_csv(summary_csv)
        buoys = [str(b) for b in sdf[sdf['years'] == '2020-2024']['buoy'].tolist()]
    else:
        buoys = [b.strip() for b in args_cli.buoys.split(',') if b.strip()]

    horizons = [int(h.strip()) for h in args_cli.horizons.split(',') if h.strip()]
    models = [m.strip() for m in args_cli.models.split(',') if m.strip()]

    # Build experiment matrix
    tasks = []
    for buoy in buoys:
        for pred_len in horizons:
            seq_len = 2 * pred_len
            for model in models:
                tasks.append((model, buoy, pred_len, seq_len))

    if args_cli.include_long_ablations and 'tempformerv2' in models:
        for buoy, pred_len, seq_len in LONG_ABLATIONS:
            if buoy in buoys and pred_len in horizons:
                tasks.append(('tempformerv2', buoy, pred_len, seq_len))

    results_csv = os.path.join(args_cli.output_dir, 'benchmark_results.csv')
    if os.path.exists(results_csv):
        existing_df = pd.read_csv(results_csv)
        completed = set(
            zip(
                existing_df['model'].astype(str),
                existing_df['buoy'].astype(str),
                existing_df['seq_len_hr'].astype(int),
                existing_df['pred_len_hr'].astype(int),
            )
        )
        rows = existing_df.to_dict('records')
    else:
        completed = set()
        rows = []

    print(f'Benchmark matrix: {len(tasks)} total runs | Already completed: {len(completed)}')
    max_cache, scaler_cache, df_latest_cache = {}, {}, {}

    for idx, (model_name, buoy, pred_len, seq_len) in enumerate(tasks, 1):
        key = (model_name, str(buoy), int(seq_len), int(pred_len))
        if key in completed:
            print(f'[{idx}/{len(tasks)}] SKIP (already in CSV): {key}')
            continue

        if buoy not in max_cache:
            max_cache[buoy] = preprocessor(data_path=f'{buoy}_5Y.csv', buoy=buoy)
        max_val = max_cache[buoy]

        config_fn = TempformerV2Config if model_name == 'tempformerv2' else TempformerConfig
        args = config_fn(sequence=seq_len, label=pred_len, pred=pred_len, buoy=buoy)
        args.features = 'S'
        args.enc_in = 1
        args.dec_in = 1
        args.c_out = 1
        args.train_epochs = args_cli.epochs
        args.seed = args_cli.seed
        args.checkpoints = os.path.join(args_cli.output_dir, 'checkpoints', model_name)
        args.results_dir = os.path.join(args_cli.output_dir, 'runs', model_name)

        setting = make_setting_name(args, buoy)
        print(f'\n[{idx}/{len(tasks)}] Running {model_name} | Buoy {buoy} | seq={seq_len}h -> pred={pred_len}h ...')

        exp = TempFormer(args)
        exp.train(setting)
        mae, mse, rmse, mape, mspe = exp.test(setting)
        if args.do_predict:
            exp.predict(setting, True)

        model_label = 'TempformerV2.1' if model_name == 'tempformerv2' else 'WaveFormer (V1)'
        max_corr, _ = plot(setting, max_val, pred_len, buoy=buoy, results_dir=args.results_dir, model_label=model_label)

        run_dir = os.path.join(args.results_dir, setting)
        preds = np.load(os.path.join(run_dir, 'pred.npy')) * max_val
        trues = np.load(os.path.join(run_dir, 'true.npy')) * max_val
        mae_c = float(np.mean(np.abs(preds - trues)))
        rmse_c = float(np.sqrt(np.mean((preds - trues) ** 2)))

        ckpt_path = os.path.join(args.checkpoints, setting, 'checkpoint.pth')
        plot_path = os.path.join(run_dir, f'{pred_len}hr_plot.png')

        row = {
            'model': model_name,
            'buoy': str(buoy),
            'seq_len_hr': int(seq_len),
            'pred_len_hr': int(pred_len),
            'test_mae_norm': round(float(mae), 5),
            'test_rmse_norm': round(float(rmse), 5),
            'test_mae_degC': round(mae_c, 4),
            'test_rmse_degC': round(rmse_c, 4),
            'test_mape': round(float(mape), 4),
            'test_corr': round(float(max_corr), 4),
            'checkpoint': ckpt_path,
            'plot_path': plot_path,
        }

        rt_res = run_realtime_for_checkpoint(
            args, ckpt_path, buoy, args_cli.eval_year,
            os.path.join(args_cli.output_dir, 'realtime'),
            df_latest_cache, scaler_cache,
        )
        if rt_res:
            row.update(rt_res)

        rows.append(row)
        completed.add(key)
        pd.DataFrame(rows).to_csv(results_csv, index=False)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    results_df = pd.DataFrame(rows)
    gain_df = generate_all_benchmark_plots(results_df, args_cli.output_dir)
    write_markdown_report(results_df, gain_df, args_cli.output_dir, buoys)
    print(f'\nBenchmark complete! Outputs saved under {args_cli.output_dir}')


if __name__ == '__main__':
    main()
