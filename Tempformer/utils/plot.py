import os
import matplotlib.pyplot as plt
import numpy as np
import wandb


def plot(configs, max_val, forcast_length, buoy=None, results_dir='./results', model_label='TempFormer'):
    base_dir = os.path.join(results_dir, configs)
    preds = np.load(os.path.join(base_dir, 'pred.npy'))
    trues = np.load(os.path.join(base_dir, 'true.npy'))
    preds = preds * max_val
    trues = trues * max_val
    max_corr_value = -1.0
    max_corr_index = 0
    for i in range(len(trues)):
        corr = np.corrcoef(trues[i, :, 0], preds[i, :, 0])[0, 1]
        if not np.isnan(corr) and corr > max_corr_value:
            max_corr_value = corr
            max_corr_index = i

    y_true = trues[max_corr_index, :, -1]
    y_pred = preds[max_corr_index, :, -1]
    y_min = 0.0
    y_max = float(max(max_val, y_true.max(), y_pred.max())) + 1.0

    plt.figure(figsize=(15, 5))
    plt.plot(y_true, label='Ground-Truth', color='k')
    plt.plot(y_pred, label=f'{model_label} Forecast', color='r')
    plt.ylim(y_min, y_max)
    plt.ylabel('Sea Surface Temp (°C)')
    plt.xlabel('Time Step (hours)')
    plt.legend()
    plt.grid()
    title_suffix = f' (Buoy {buoy})' if buoy else ''
    plt.title(f'{model_label} Testing Results : {forcast_length}hr{title_suffix}')
    out_path = os.path.join(base_dir, f'{forcast_length}hr_plot.png')
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    if wandb.run is not None:
        wandb.log({'testing corr': max_corr_value})
    return max_corr_value, max_corr_index
