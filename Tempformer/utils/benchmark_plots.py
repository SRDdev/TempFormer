"""
Publication-grade summary & gain/drop visualization suite for 1d-7d TempFormer benchmarks.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def compute_gain_drop_table(df: pd.DataFrame) -> pd.DataFrame:
    """Pair V1 (tempformer) vs V2.1 (tempformerv2) on matching (buoy, seq_len_hr, pred_len_hr)."""
    v1 = df[df['model'] == 'tempformer'].copy()
    v2 = df[df['model'] == 'tempformerv2'].copy()
    merged = pd.merge(
        v1,
        v2,
        on=['buoy', 'seq_len_hr', 'pred_len_hr'],
        suffixes=('_v1', '_v2'),
    )
    if merged.empty:
        return merged

    merged['mae_gain_degC'] = merged['test_mae_degC_v1'] - merged['test_mae_degC_v2']
    merged['mae_gain_pct'] = 100.0 * merged['mae_gain_degC'] / merged['test_mae_degC_v1'].clip(lower=1e-6)
    merged['rmse_gain_degC'] = merged['test_rmse_degC_v1'] - merged['test_rmse_degC_v2']
    merged['rmse_gain_pct'] = 100.0 * merged['rmse_gain_degC'] / merged['test_rmse_degC_v1'].clip(lower=1e-6)
    merged['corr_gain'] = merged['test_corr_v2'] - merged['test_corr_v1']

    if 'rt_mae_degC_v1' in merged.columns and 'rt_mae_degC_v2' in merged.columns:
        merged['rt_mae_gain_degC'] = merged['rt_mae_degC_v1'] - merged['rt_mae_degC_v2']
        merged['rt_mae_gain_pct'] = 100.0 * merged['rt_mae_gain_degC'] / merged['rt_mae_degC_v1'].clip(lower=1e-6)
        merged['rt_rmse_gain_degC'] = merged['rt_rmse_degC_v1'] - merged['rt_rmse_degC_v2']
        merged['rt_rmse_gain_pct'] = 100.0 * merged['rt_rmse_gain_degC'] / merged['rt_rmse_degC_v1'].clip(lower=1e-6)

    return merged.sort_values(['buoy', 'pred_len_hr', 'seq_len_hr']).reset_index(drop=True)


def plot_horizon_degradation(df: pd.DataFrame, out_dir: str):
    """Plot 1d-7d MAE and RMSE degradation curves (V1 vs V2.1) for each buoy."""
    std_df = df[df['seq_len_hr'] == 2 * df['pred_len_hr']].copy()
    buoys = sorted(std_df['buoy'].astype(str).unique())
    if not buoys:
        return

    fig, axes = plt.subplots(len(buoys), 2, figsize=(14, 4.2 * len(buoys)), squeeze=False)
    for r, buoy in enumerate(buoys):
        sub = std_df[std_df['buoy'].astype(str) == buoy].sort_values('pred_len_hr')
        for c, (metric_col, title_m) in enumerate([('test_mae_degC', 'MAE (°C)'), ('test_rmse_degC', 'RMSE (°C)')]):
            ax = axes[r, c]
            for model, label, color, marker in [
                ('tempformer', 'WaveFormer/Informer (V1)', '#1f77b4', 'o'),
                ('tempformerv2', 'TempformerV2.1', '#d62728', 's'),
            ]:
                msub = sub[sub['model'] == model]
                if not msub.empty:
                    days = msub['pred_len_hr'] / 24.0
                    ax.plot(days, msub[metric_col], marker=marker, linewidth=2, label=label, color=color)
            ax.set_title(f'Buoy {buoy} — {title_m} Across 1d–7d')
            ax.set_xlabel('Forecast Horizon (Days)')
            ax.set_ylabel(title_m)
            ax.set_xticks(range(1, 8))
            ax.grid(True, alpha=0.3)
            ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'horizon_degradation_1d_7d.png'), dpi=180, bbox_inches='tight')
    plt.close()


def plot_gain_drop_charts(gain_df: pd.DataFrame, out_dir: str):
    """Plot % MAE and RMSE gain/drop bars & heatmaps across buoys and 1d-7d horizons."""
    std_g = gain_df[gain_df['seq_len_hr'] == 2 * gain_df['pred_len_hr']].copy()
    if std_g.empty:
        return

    # 1. Grouped Bar Chart of % Gain/Drop
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    buoys = sorted(std_g['buoy'].astype(str).unique())
    horizons = sorted(std_g['pred_len_hr'].unique())
    x = np.arange(len(horizons))
    width = 0.8 / max(len(buoys), 1)

    for ax, col, title in [
        (axes[0], 'mae_gain_pct', 'MAE % Gain (V2.1 vs V1)'),
        (axes[1], 'rmse_gain_pct', 'RMSE % Gain (V2.1 vs V1)'),
    ]:
        for idx, buoy in enumerate(buoys):
            bsub = std_g[std_g['buoy'].astype(str) == buoy].set_index('pred_len_hr')
            vals = [float(bsub.loc[h, col]) if h in bsub.index else 0.0 for h in horizons]
            bars = ax.bar(x + (idx - (len(buoys) - 1) / 2) * width, vals, width=width * 0.9, label=f'Buoy {buoy}')
            for bar, v in zip(bars, vals):
                if v < 0:
                    bar.set_hatch('//')
        ax.axhline(0.0, color='black', linewidth=1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([f'{h // 24}d\n({h}h)' for h in horizons])
        ax.set_ylabel('% Improvement (+ = Gain, - = Drop)')
        ax.set_title(title)
        ax.grid(True, axis='y', alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'gain_drop_bars.png'), dpi=180, bbox_inches='tight')
    plt.close()

    # 2. Heatmap of % MAE Gain and % RMSE Gain
    fig, axes = plt.subplots(1, 2, figsize=(14, max(3.5, 1.3 * len(buoys))))
    for ax, col, title in [
        (axes[0], 'mae_gain_pct', 'Test MAE Gain (%) [V2.1 over V1]'),
        (axes[1], 'rmse_gain_pct', 'Test RMSE Gain (%) [V2.1 over V1]'),
    ]:
        piv = std_g.pivot(index='buoy', columns='pred_len_hr', values=col)
        mat = piv.values.astype(float)
        vmax = max(abs(np.nanmin(mat)), abs(np.nanmax(mat)), 5.0)
        im = ax.imshow(mat, cmap='RdYlGn', vmin=-vmax, vmax=vmax, aspect='auto')
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f'{int(h)//24}d' for h in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f'Buoy {b}' for b in piv.index])
        ax.set_title(title)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f'{val:+.1f}%', ha='center', va='center', color='black', fontsize=9, fontweight='bold')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'gain_drop_heatmap.png'), dpi=180, bbox_inches='tight')
    plt.close()


def plot_realtime_2025_comparison(df: pd.DataFrame, out_dir: str):
    """Plot 2025 out-of-sample MAE & RMSE across buoys and horizons."""
    if 'rt_mae_degC' not in df.columns:
        return
    rt_df = df[(df['seq_len_hr'] == 2 * df['pred_len_hr']) & df['rt_mae_degC'].notna()].copy()
    if rt_df.empty:
        return

    buoys = sorted(rt_df['buoy'].astype(str).unique())
    fig, axes = plt.subplots(len(buoys), 2, figsize=(14, 4.2 * len(buoys)), squeeze=False)
    for r, buoy in enumerate(buoys):
        sub = rt_df[rt_df['buoy'].astype(str) == buoy].sort_values('pred_len_hr')
        for c, (metric_col, title_m) in enumerate([('rt_mae_degC', '2025 MAE (°C)'), ('rt_rmse_degC', '2025 RMSE (°C)')]):
            ax = axes[r, c]
            for model, label, color, marker in [
                ('tempformer', 'WaveFormer/Informer (V1)', '#1f77b4', 'o'),
                ('tempformerv2', 'TempformerV2.1', '#d62728', 's'),
            ]:
                msub = sub[sub['model'] == model]
                if not msub.empty:
                    ax.plot(msub['pred_len_hr'] / 24.0, msub[metric_col], marker=marker, linewidth=2, label=label, color=color)
            ax.set_title(f'Buoy {buoy} (2025 Out-of-Sample) — {title_m}')
            ax.set_xlabel('Forecast Horizon (Days)')
            ax.set_ylabel(title_m)
            ax.set_xticks(range(1, 8))
            ax.grid(True, alpha=0.3)
            ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'realtime_2025_1d_7d.png'), dpi=180, bbox_inches='tight')
    plt.close()


def plot_long_horizon_ablation(df: pd.DataFrame, out_dir: str):
    """Plot >72hr lookback ablation comparing seq_len=2*pred_len vs extended lookbacks."""
    v2 = df[(df['model'] == 'tempformerv2') & (df['pred_len_hr'] > 72)].copy()
    if v2.empty:
        return

    # Find horizons that have more than one seq_len for the same buoy
    ab_groups = v2.groupby(['buoy', 'pred_len_hr']).filter(lambda g: g['seq_len_hr'].nunique() > 1)
    if ab_groups.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    labels = []
    maes = []
    rmses = []
    for _, row in ab_groups.sort_values(['buoy', 'pred_len_hr', 'seq_len_hr']).iterrows():
        labels.append(f"B{row['buoy']}\n{int(row['pred_len_hr'])}h / sl{int(row['seq_len_hr'])}")
        maes.append(row['test_mae_degC'])
        rmses.append(row['test_rmse_degC'])

    x = np.arange(len(labels))
    ax.bar(x - 0.18, maes, width=0.35, label='MAE (°C)', color='#2ca02c')
    ax.bar(x + 0.18, rmses, width=0.35, label='RMSE (°C)', color='#ff7f0e')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Error (°C)')
    ax.set_title('TempformerV2.1 Long-Horizon (>72hr) Lookback Ablation')
    ax.grid(True, axis='y', alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'long_horizon_lookback_ablation.png'), dpi=180, bbox_inches='tight')
    plt.close()


def generate_all_benchmark_plots(results_df: pd.DataFrame, output_dir: str):
    plots_dir = os.path.join(output_dir, 'summary_plots')
    os.makedirs(plots_dir, exist_ok=True)
    plot_horizon_degradation(results_df, plots_dir)
    gain_df = compute_gain_drop_table(results_df)
    if not gain_df.empty:
        gain_df.to_csv(os.path.join(output_dir, 'gain_drop_summary.csv'), index=False)
        plot_gain_drop_charts(gain_df, plots_dir)
    plot_realtime_2025_comparison(results_df, plots_dir)
    plot_long_horizon_ablation(results_df, plots_dir)
    return gain_df
