import numpy as np
import torch

def adjust_learning_rate(optimizer, epoch, args):
    """
    Adjusts the learning rate of the optimizer based on the specified schedule.

    Args:
    - optimizer (torch.optim.Optimizer): The optimizer whose learning rate needs adjustment.
    - epoch (int): The current epoch number.
    - args (argparse.Namespace): Command-line arguments containing the learning rate schedule and type.

    Output:
    None
    """
    # lr = args.learning_rate * (0.2 ** (epoch // 2))
    if args.lradj == 'type1':
        lr_adjust = {epoch: args.learning_rate * (0.5 ** ((epoch-1) // 1))}
    elif args.lradj == 'type2':
        lr_adjust = {
            2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 
            10: 5e-7, 15: 1e-7, 20: 5e-8
        }
    elif args.lradj == 'cosine':
        total_epochs = max(getattr(args, 'train_epochs', None) or 10, 1)
        eta_min = 1e-6
        lr = eta_min + 0.5 * (args.learning_rate - eta_min) * (1.0 + np.cos(np.pi * epoch / total_epochs))
        lr_adjust = {epoch: float(lr)}
    else:
        lr_adjust = {}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        print('Updating learning rate to {}'.format(lr))
        print(" "*120)
        print(" "*120)
        
class EarlyStopping:
    """
    Early stopping to stop training when validation loss doesn't improve.

    Args:
    - patience (int): Number of epochs with no improvement after which training will be stopped.
    - verbose (bool): If True, prints a message for each validation loss improvement.
    - delta (float): Minimum change in the monitored quantity to qualify as an improvement.
    """
    def __init__(self, patience=7, verbose=False, delta=0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta

    def __call__(self, val_loss, model, path):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
        elif score < self.best_score + self.delta:
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model, path)
            self.counter = 0

    def save_checkpoint(self, val_loss, model, path):
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), path+'/'+'checkpoint.pth')
        self.val_loss_min = val_loss

class dotdict(dict):
    """
    Dictionary with dot notation access to attributes.

    Example:
    config = dotdict({'lr': 0.001, 'batch_size': 64})
    print(config.lr)  # Accessing using dot notation
    """
    __getattr__ = dict.get
    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class StandardScaler():
    """
    Standardizes input data by subtracting mean and dividing by standard deviation.

    Example:
    scaler = StandardScaler()
    scaler.fit(train_data)
    scaled_data = scaler.transform(test_data)
    """
    def __init__(self):
        self.mean = 0.
        self.std = 1.
    
    def fit(self, data):
        self.mean = data.mean(0)
        self.std = data.std(0)

    def transform(self, data):
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
        return (data - mean) / std

    def inverse_transform(self, data):
        mean = torch.from_numpy(self.mean).type_as(data).to(data.device) if torch.is_tensor(data) else self.mean
        std = torch.from_numpy(self.std).type_as(data).to(data.device) if torch.is_tensor(data) else self.std
        if data.shape[-1] != mean.shape[-1]:
            mean = mean[-1:]
            std = std[-1:]
        return (data * std) + mean
