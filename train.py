#-----------------------Imports------------------#
import argparse
import os
import shutil
import wandb
from build.build import TempFormer
from Tempformer.config import TempformerConfig
from Tempformer.databuilder.preprocessor import preprocessor
from Tempformer.utils.plot import plot


def main():
    parser = argparse.ArgumentParser(description='Train TempFormer for Sea Surface Temperature Forecasting')
    parser.add_argument('--buoy', type=str, default='42039', help='NDBC buoy station ID')
    parser.add_argument('--pred_len', type=int, default=72, help='Prediction horizon in hours (24, 48, 72, 96)')
    parser.add_argument('--epochs', type=int, default=10, help='Number of training epochs')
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
    args = TempformerConfig(
        sequence=int(args_cli.pred_len * 2),
        label=args_cli.pred_len,
        pred=args_cli.pred_len,
        buoy=args_cli.buoy,
    )
    args.train_epochs = args_cli.epochs

    wandb.init(
        project='TempFormer',
        config=args,
        name=f'{args.attn}_TempFormer_{args_cli.buoy}_{args.pred_len}hr',
        mode='online' if use_wandb else 'disabled',
    )

    for ii in range(args.itr):
        configs = (
            f'{args.model}_{args.data}_ft{args.features}_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_'
            f'dm{args.d_model}_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}_df{args.d_ff}_'
            f'at{args.attn}_fc{args.factor}_eb{args.embed}_dt{args.distil}_mx{args.mix}_{args.des}_{ii}_buoy{args_cli.buoy}'
        )

        exp = TempFormer(args)
        print('-' * terminal_width)
        print(f'                     Training TempFormer (Buoy {args_cli.buoy}, {args.pred_len}hr) !')
        print('-' * terminal_width)
        exp.train(configs)

        print('-' * terminal_width)
        print(f'                     Testing TempFormer (Buoy {args_cli.buoy}, {args.pred_len}hr) !')
        print('-' * terminal_width)
        mae, mse, rmse, mape, mspe = exp.test(configs)
        print(
            f'testing mae: {mae:.4f}, \ntesting mse: {mse:.4f}, \n'
            f'testing rmse: {rmse:.4f}, \ntesting mape: {mape:.4f}, \ntesting mspe: {mspe:.4f}'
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