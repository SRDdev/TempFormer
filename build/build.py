#---------Import-------------#
import os
import random
import time
import warnings
import wandb
import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader 

from build.basic_build import Basic
from Tempformer.databuilder.data_loader import Dataset_Custom, Dataset_Pred
from Tempformer.models.model import Tempformer, TempformerStack
from Tempformer.models.v2 import TempformerV2, SlopeHuberLoss
from Tempformer.utils.metrics import metric
from Tempformer.utils.tools import EarlyStopping, adjust_learning_rate

warnings.filterwarnings('ignore')

#---------TempFormer-------------#
class TempFormer(Basic):
    def __init__(self, args):
        """
        Initialize TempFormer model.

        Args:
            args: An object containing various configuration parameters.
        """
        seed = getattr(args, 'seed', None)
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        super(TempFormer, self).__init__(args)


    def _build_model(self):
        """
        Build the TempFormer model based on the specified configuration.

        Returns:
            model: The TempFormer model.
        """
        model_dict = {
            'tempformer': Tempformer,
            'tempformerstack': TempformerStack,
            'tempformerv2': TempformerV2,
        }
        if self.args.model == 'tempformerv2':
            model = TempformerV2(
                enc_in=self.args.enc_in,
                c_out=self.args.c_out,
                seq_len=self.args.seq_len,
                out_len=self.args.pred_len,
                d_model=self.args.d_model,
                n_heads=self.args.n_heads,
                e_layers=self.args.e_layers,
                d_ff=self.args.d_ff,
                dropout=self.args.dropout,
                head_dropout=getattr(self.args, 'head_dropout', None) or 0.25,
                patch_len=getattr(self.args, 'patch_len', None) or 16,
                stride=getattr(self.args, 'stride', None) or 8,
                freq=self.args.freq,
                embed=self.args.embed,
            ).float()
        elif self.args.model=='tempformer' or self.args.model=='tempformerstack':
            e_layers = self.args.e_layers if self.args.model=='tempformer' else self.args.s_layers
            model = model_dict[self.args.model](
                self.args.enc_in,
                self.args.dec_in, 
                self.args.c_out, 
                self.args.seq_len, 
                self.args.label_len,
                self.args.pred_len, 
                self.args.factor,
                self.args.d_model, 
                self.args.n_heads, 
                e_layers, # self.args.e_layers,
                self.args.d_layers, 
                self.args.d_ff,
                self.args.dropout, 
                self.args.attn,
                self.args.embed,
                self.args.freq,
                self.args.activation,
                self.args.output_attention,
                self.args.distil,
                self.args.mix,
                self.device
            ).float()
        
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model
    
    def _get_data(self, flag):
        """
        Get the appropriate data loader based on the specified flag.

        Args:
            flag: A string indicating whether the data loader is for training, validation, testing, or prediction.

        Returns:
            data_set: The corresponding dataset.
            data_loader: The DataLoader for the dataset.
        """
        args = self.args

        data_dict = {
            'custom': Dataset_Custom,
        }
        Data = data_dict[self.args.data]
        timeenc = 0 if args.embed != 'timeF' else 1

        if flag == 'test':
            shuffle_flag = False; drop_last = True; batch_size = args.batch_size; freq = args.freq
        elif flag == 'pred':
            shuffle_flag = False; drop_last = False; batch_size = 1; freq = args.detail_freq
            Data = Dataset_Pred
        else:
            shuffle_flag = True; drop_last = True; batch_size = args.batch_size; freq = args.freq

        data_set = Data(
            root_path=args.root_path,
            data_path=args.data_path,
            flag=flag,
            size=[args.seq_len, args.label_len, args.pred_len],
            features=args.features,
            target=args.target,
            inverse=args.inverse,
            timeenc=timeenc,
            freq=freq,
            cols=args.cols
        )
        print(f"{flag}:{len(data_set)}")
        data_loader = DataLoader(
            data_set,
            batch_size=batch_size,
            shuffle=shuffle_flag,
            num_workers=args.num_workers,
            drop_last=drop_last)

        return data_set, data_loader
    
    def _select_optimizer(self):
        """
        Select and return the optimizer for training the model.

        Returns:
            model_optim: The selected optimizer.
        """
        opt_name = (getattr(self.args, 'optimizer', None) or 'adam').lower()
        if opt_name == 'adamw':
            weight_decay = getattr(self.args, 'weight_decay', None) or 1e-4
            model_optim = optim.AdamW(self.model.parameters(), lr=self.args.learning_rate, weight_decay=weight_decay)
        else:
            model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim
    
    def _select_criterion(self):
        """
        Select and return the loss criterion for training the model.

        Returns:
            criterion: The selected loss criterion.
        """
        loss_name = (getattr(self.args, 'loss', None) or 'mse').lower()
        if loss_name == 'mae':
            return nn.L1Loss()
        elif loss_name == 'huber':
            return nn.SmoothL1Loss(beta=0.05)
        elif loss_name == 'huber_slope':
            return SlopeHuberLoss(beta=0.02, slope_weight=0.5)
        return nn.MSELoss()
    
    #-----------Validation-----------#
    def vali(self, vali_data, vali_loader, criterion):
        """
        Perform validation on the provided validation data.

        Args:
            vali_data: The validation dataset.
            vali_loader: The DataLoader for the validation dataset.
            criterion: The loss criterion for validation.

        Returns:
            total_loss: The average loss over the validation dataset.
        """
        self.model.eval()
        total_loss = []
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
            pred, true = self._process_one_batch(
                vali_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
            loss = criterion(pred.detach().cpu(), true.detach().cpu())
            total_loss.append(loss)
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss
    
    #-----------------------Train------------------#
    def train(self, setting):
        """
        Train the WaveFormer model.

        Args:
            setting: A string indicating the current training setting.

        Returns:
            model: The trained WaveFormer model.
        """
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        
        model_optim = self._select_optimizer()
        criterion =  self._select_criterion()
        scheduler = (
            optim.lr_scheduler.CosineAnnealingLR(
                model_optim, T_max=max(self.args.train_epochs, 1), eta_min=1e-6
            )
            if getattr(self.args, 'lradj', None) == 'cosine'
            else None
        )

        if self.args.use_amp:
            scaler = torch.cuda.amp.GradScaler()
        print("-"*120)
        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []
            
            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                
                model_optim.zero_grad()
                pred, true = self._process_one_batch(
                    train_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
                loss = criterion(pred, true)
                train_loss.append(loss.item())
                
                if (i+1) % 100 == 0:
                    
                    print(f" iters: {i + 1} | epoch: {epoch + 1} | loss: {loss.item():.7f}" +
                    f" | speed: {((time.time() - time_now) / iter_count):.4f}s/iter | left time: {(((time.time() - time_now) / iter_count) * ((self.args.train_epochs - epoch) * train_steps - i)):.4f}s")
                    print('-'*120)
                    iter_count = 0
                    time_now = time.time()

                if self.args.use_amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(model_optim)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(model_optim)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    model_optim.step()

            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            if wandb.run is not None:
                wandb.log({
                    "train_loss": train_loss,
                    "vali_loss": vali_loss,
                    "test_loss": test_loss
                })
            
            print(" "*120)
            print(" "*120)
            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss), end=" | ")
            print("Epoch: {} cost time: {:.4f}s".format(epoch + 1, time.time() - epoch_time))
            print('-'*120)
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            if scheduler is not None:
                scheduler.step()
                print(f"Updating learning rate to {scheduler.get_last_lr()[0]:.6g}")
            else:
                adjust_learning_rate(model_optim, epoch+1, self.args)
            
        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))
        
        return self.model
    
    #----------------------Test------------------#
    def test(self, setting):
        """
        Test the trained model on the test dataset and save metrics and predictions.

        Args:
            setting: A string indicating the current training setting.
        """
        test_data, test_loader = self._get_data(flag='test')
        
        self.model.eval()
        
        preds = []
        trues = []
        
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
            pred, true = self._process_one_batch(
                test_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
            preds.append(pred.detach().cpu().numpy())
            trues.append(true.detach().cpu().numpy())

        preds = np.array(preds)
        trues = np.array(trues)
        print('test shape:', preds.shape, trues.shape)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        trues = trues.reshape(-1, trues.shape[-2], trues.shape[-1])
        print('test shape:', preds.shape, trues.shape)

        # result save
        results_root = getattr(self.args, 'results_dir', None) or './results'
        folder_path = os.path.join(results_root, setting) + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        mae, mse, rmse, mape, mspe = metric(preds, trues)
        if wandb.run is not None:
            wandb.log({
               'mae':mae,'mse':mse,'rmse':rmse,'mape':mape, 'mspe':mspe
            })
        np.save(folder_path+'metrics.npy', np.array([mae, mse, rmse, mape, mspe]))
        np.save(folder_path+'pred.npy', preds)
        np.save(folder_path+'true.npy', trues)

        return mae, mse, rmse, mape, mspe
    
    def predict(self, setting, load=False):
        """
        Make predictions on new data using the trained model.

        Args:
            setting: A string indicating the current training setting.
            load: A boolean indicating whether to load the trained model.

        Returns:
            None
        """
        pred_data, pred_loader = self._get_data(flag='pred')
        
        if load:
            path = os.path.join(self.args.checkpoints, setting)
            best_model_path = path + '/' + 'checkpoint.pth'
            self.model.load_state_dict(torch.load(best_model_path))

        self.model.eval()
        
        preds = []
        
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(pred_loader):
            pred, true = self._process_one_batch(
                pred_data, batch_x, batch_y, batch_x_mark, batch_y_mark)
            preds.append(pred.detach().cpu().numpy())

        preds = np.array(preds)
        preds = preds.reshape(-1, preds.shape[-2], preds.shape[-1])
        
        # result save
        results_root = getattr(self.args, 'results_dir', None) or './results'
        folder_path = os.path.join(results_root, setting) + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        
        np.save(folder_path+'real_prediction.npy', preds)
        return

    def _process_one_batch(self, dataset_object, batch_x, batch_y, batch_x_mark, batch_y_mark):
        """
        Process one batch of data.

        Args:
            dataset_object: The dataset object.
            batch_x: The input data.
            batch_y: The target data.
            batch_x_mark: The input mark data.
            batch_y_mark: The target mark data.

        Returns:
            outputs: The model predictions.
            batch_y: The target data.
        """
        batch_x = batch_x.float().to(self.device)
        batch_y = batch_y.float()

        batch_x_mark = batch_x_mark.float().to(self.device)
        batch_y_mark = batch_y_mark.float().to(self.device)

        # decoder input
        if self.args.padding == 0:
            dec_inp = torch.zeros([batch_y.shape[0], self.args.pred_len, batch_y.shape[-1]]).float()
        elif self.args.padding == 1:
            dec_inp = torch.ones([batch_y.shape[0], self.args.pred_len, batch_y.shape[-1]]).float()
        dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
        # encoder - decoder
        if self.args.use_amp:
            with torch.cuda.amp.autocast():
                if self.args.output_attention:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
                else:
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        else:
            if self.args.output_attention:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)[0]
            else:
                outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
        if self.args.inverse:
            outputs = dataset_object.inverse_transform(outputs)
        f_dim = -1 if self.args.features == 'MS' else 0
        batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

        return outputs, batch_y
