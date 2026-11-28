#-----------------------Imports------------------#
import argparse
import os
import shutil
import numpy as np
import wandb
from build.build import TempFormer
from Tempformer.config import TempformerConfig, TempformerV2Config
from Tempformer.databuilder.preprocessor import preprocessor
from Tempformer.utils.plot import plot


def main():
    parser = argparse.ArgumentParser(description='Train TempFormer for Sea Surface Temperature Forecasting')
    parser.add_argument('--model', type=str, default='tempformerv2', choices=['tempformer', 'tempformerv2'],
                        help='Model architecture (tempformer or tempformerv2)')
    parser.add_argument('--buoy', type=str, default='42039', help='NDBC buoy station ID')
    parser.add_argument('--pred_len', type=int, default=72, help='Prediction horizon in hours (24, 48, 72, 96)')
    parser.add_argument('--seq_len', type=int, default=0, help='Lookback length in hours (default: 2 * pred_len)')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
    parser.add_argument('--loss', type=str, default=None, choices=['mse', 'mae', 'huber', 'huber_slope'], help='Loss function')
    parser.add_argument('--lr', type=float, default=None, help='Learning rate')
    parser.add_argument('--use_wandb', action='store_true', help='Enable online WandB logging')
    args_cli = parser.parse_args()

    terminal_width = shutil.get_terminal_size().columns

    wandb_key = os.environ.get('WANDB_API_KEY', '')
    use_wandb = args_cli.use_wandb or bool(wandb_key)

    if use_wandb:
        wandb.login(key=wandb_key) if wandb_key else wandb.login()
    else:
        os.environ['WANDB_MODE'] = 'disabled'

    #-----------------------Load Data------------------#
    raw_csv = f'{args_cli.buoy}_5Y.csv'
    max_val = preprocessor(data_path=raw_csv, buoy=args_cli.buoy)

    #-----------------------Experiment Args------------------#
    seq_len = args_cli.seq_len if args_cli.seq_len > 0 else int(args_cli.pred_len * 2)
    config_fn = TempformerV2Config if args_cli.model == 'tempformerv2' else TempformerConfig
    args = config_fn(
        sequence=seq_len,
        label=args_cli.pred_len,
        pred=args_cli.pred_len,
        buoy=args_cli.buoy,
    )
    args.train_epochs = args_cli.epochs
    if args_cli.loss is not None:
        args.loss = args_cli.loss
    if args_cli.lr is not None:
        args.learning_rate = args_cli.lr

    wandb.init(
        project='TempFormer',
        config=args,
        name=f'{args.model}_{args.attn}_TempFormer_{args_cli.buoy}_{args.pred_len}hr',
        mode='online' if use_wandb else 'disabled',
    )

    for ii in range(args.itr):
        configs = (
            f'{args.model}_{args.data}_ft{args.features}_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_'
            f'dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}_df{args.d_ff}_'
            f'at{args.attn}_fc{args.factor}_eb{args.embed}_dt{args.distil}_mx{args.mix}_{args.des}_{ii}_buoy{args_cli.buoy}'
        )

        exp = TempFormer(args)
        n_params = sum(p.numel() for p in exp.model.parameters() if p.requires_grad)
        print('-' * terminal_width)
        print(f'  Training {args.model} (Buoy {args_cli.buoy}, seq={args.seq_len}h, pred={args.pred_len}h, params={n_params:,})')
        print('-' * terminal_width)
        exp.train(configs)

        print('-' * terminal_width)
        print(f'  Testing {args.model} (Buoy {args_cli.buoy}, {args.pred_len}hr)')
        print('-' * terminal_width)
        mae, mse, rmse, mape, mspe = exp.test(configs)
        preds = np.load(f'results/{configs}/pred.npy') * max_val
        trues = np.load(f'results/{configs}/true.npy') * max_val
        mae_c = float(np.mean(np.abs(preds - trues)))
        rmse_c = float(np.sqrt(np.mean((preds - trues) ** 2)))
        print(
            f'testing mae: {mae:.4f} ({mae_c:.4f} degC), \ntesting mse: {mse:.4f}, \n'
            f'testing rmse: {rmse:.4f} ({rmse_c:.4f} degC), \ntesting mape: {mape:.4f}, \ntesting mspe: {mspe:.4f}'
        )

        if args.do_predict:
            print('-' * terminal_width)
            print('                     Forecasting !                   ')
            print('-' * terminal_width)
            exp.predict(configs, True)

        plot(configs, max_val, args.pred_len, buoy=args_cli.buoy)

    wandb.finish()


if __name__ == '__main__':
    main()