#-----------Imports---------#
import os
import torch
import numpy as np

class Basic(object):
    def __init__(self, args):
        """
        Base class for machine learning tasks.
        Args:
            args: Object containing configuration parameters.
        """
        self.args = args
        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        """
        Abstract method for building the machine learning model.

        Returns:
            torch.nn.Module: The machine learning model.
        """
        raise NotImplementedError
        return None
    
    def _acquire_device(self):
        """
        Acquires the computing device (CPU or GPU) based on configuration.
        Returns:
            torch.device: The computing device.
        """
        if self.args.use_gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        """
        Abstract method for obtaining and preprocessing the data.
        """
        pass

    def vali(self):
        """
        Validation method.
        """
        pass

    def train(self):
        """
        Training method.
        """
        pass

    def test(self):
        """
        Testing method.
        """
        pass

