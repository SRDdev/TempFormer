#---------------Imports-------------#
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from Tempformer.utils.tools import StandardScaler
from Tempformer.utils.timefeatures import time_features
import warnings
warnings.filterwarnings('ignore')

#------------------Dataset------------------#
class Dataset_Custom(Dataset):
    def __init__(self, root_path, flag='train', size=None, 
                 features='S', data_path='data.csv', 
                 target='WTMP', scale=True, inverse=False, timeenc=0, freq='h', cols=None):
        """
        Initialize the custom dataset with specified parameters.

        Args:
            root_path (str): The root path of the dataset.
            flag (str): The type of dataset, one of 'train', 'test', or 'val'.
            size (list): A list containing [seq_len, label_len, pred_len] for sequence, label, and prediction lengths.
            features (str): Type of features, 'S' for single feature, 'M' for multiple features, 'MS' for mixed features.
            data_path (str): The path to the CSV file containing the dataset.
            target (str): The target feature to predict.
            scale (bool): Whether to scale the data using StandardScaler.
            inverse (bool): Whether to use inverse transformation during data processing.
            timeenc (int): Time encoding parameter.
            freq (str): Frequency of time series data, e.g., 'h' for hourly.
            cols (list): List of columns to consider in the dataset.
        """
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train':0, 'val':1, 'test':2}
        self.set_type = type_map[flag]
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols=cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        """
        Read and preprocess the dataset.

        This private method is called during initialization to read and preprocess the dataset based on the specified parameters.
        """
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        # cols = list(df_raw.columns); 
        if self.cols:
            cols=self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns); cols.remove(self.target); cols.remove('date')
        df_raw = df_raw[['date']+cols+[self.target]]

        num_train = int(len(df_raw)*0.7)
        num_test = int(len(df_raw)*0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train-self.seq_len, len(df_raw)-num_test-self.seq_len]
        border2s = [num_train, num_train+num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
        
        if self.features=='M' or self.features=='MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features=='S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
            
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq)

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
    
    def __getitem__(self, index):
        """
        Get an item from the dataset at the specified index.
        Args:index (int): Index of the item to retrieve.
        Returns:tuple: A tuple containing sequence_x, sequence_y, sequence_x_mark, and sequence_y_mark.
        """
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len 
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = np.concatenate([self.data_x[r_begin:r_begin+self.label_len], self.data_y[r_begin+self.label_len:r_end]], 0)
        else:
            seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark
    
    def __len__(self):
        """
        Get the length of the dataset.
        Returns: (int) The length of the dataset.
        """
        return len(self.data_x) - self.seq_len- self.pred_len + 1

    def inverse_transform(self, data):
        """
        Inverse transform the scaled data using the StandardScaler.
        Args:
            data: The data to be inverse transformed.
        Returns:
            array: The inverse transformed data.
        """
        return self.scaler.inverse_transform(data)

class Dataset_Pred(Dataset):
    def __init__(self, root_path, flag='pred', size=None, 
                 features='S', data_path='data.csv', 
                 target='WTMP', scale=True, inverse=False, timeenc=0, freq='h', cols=None):
        """
        Dataset_Pred constructor to initialize the dataset object.

        Args:
        - root_path (str): The root path where the dataset is located.
        - flag (str): A string indicating the purpose of the dataset. Default is 'pred'.
        - size (list): A list containing [seq_len, label_len, pred_len]. Default is None.
        - features (str): A string indicating the type of features to use ('S', 'M', or 'MS'). Default is 'S'.
        - data_path (str): The file name of the dataset. Default is 'data.csv'.
        - target (str): The target feature to predict. Default is 'WTMP'.
        - scale (bool): Whether to scale the data using StandardScaler. Default is True.
        - inverse (bool): Whether to invert the transformation during prediction. Default is False.
        - timeenc (int): Time encoding parameter. Default is 0.
        - freq (str): The frequency of the time series data. Default is '1hr'.
        - cols (list): A list of column names to include in the dataset. Default is None.
        """
        # size [seq_len, label_len, pred_len]
        # info
        if size is None:
            self.seq_len = 24*4*4
            self.label_len = 24*4
            self.pred_len = 24*4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['pred']
        
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.freq = freq
        self.cols = cols
        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        """
        Read and preprocess the dataset.

        This private method reads the CSV file, performs data preprocessing,
        and stores the scaled data, timestamps, and other relevant information in the object.
        """
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        if self.cols:
            cols = self.cols.copy()
            cols.remove(self.target)
        else:
            cols = list(df_raw.columns); cols.remove(self.target); cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        
        border1 = len(df_raw) - self.seq_len
        border2 = len(df_raw)
        
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            self.scaler.fit(df_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
            
        tmp_stamp = df_raw[['date']][border1:border2]
        tmp_stamp['date'] = pd.to_datetime(tmp_stamp.date)
        pred_dates = pd.date_range(tmp_stamp.date.values[-1], periods=self.pred_len + 1, freq=self.freq)
        
        df_stamp = pd.DataFrame(columns=['date'])
        df_stamp.date = list(tmp_stamp.date.values) + list(pred_dates[1:])
        data_stamp = time_features(df_stamp, timeenc=self.timeenc, freq=self.freq[-1:])

        self.data_x = data[border1:border2]
        if self.inverse:
            self.data_y = df_data.values[border1:border2]
        else:
            self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
    
    def __getitem__(self, index):
        """
        Get a single item from the dataset.

        Args:
        - index (int): Index of the item.

        Returns:
        - seq_x: Input sequence.
        - seq_y: Target sequence.
        - seq_x_mark: Timestamps for the input sequence.
        - seq_y_mark: Timestamps for the target sequence.
        """
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        if self.inverse:
            seq_y = self.data_x[r_begin:r_begin + self.label_len]
        else:
            seq_y = self.data_y[r_begin:r_begin + self.label_len]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark
    
    def __len__(self):
        """
        Get the length of the dataset.

        Returns:
        - int: Length of the dataset.
        """
        return len(self.data_x) - self.seq_len + 1

    def inverse_transform(self, data):
        """
        Inverse transform the scaled data.

        Args:
        - data: Scaled data to be inverse transformed.

        Returns:
        - ndarray: Inverse transformed data.
        """
        return self.scaler.inverse_transform(data)
