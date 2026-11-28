#-------Imports--------#
import json
import numpy as np

def RSE(pred, true):
    """
    Calculate Relative Squared Error (RSE).

    Args:
    - pred (np.ndarray): Predicted values.
    - true (np.ndarray): True values.

    Returns:
    - float: RSE value.
    """
    return np.sqrt(np.sum((true - pred)**2)) / np.sqrt(np.sum((true - true.mean())**2))

def CORR(pred, true):
    """
    Calculate Pearson correlation coefficient.

    Args:
    - pred (np.ndarray): Predicted values.
    - true (np.ndarray): True values.

    Returns:
    - float: Pearson correlation coefficient.
    """
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0))**2).sum(0) * ((pred - pred.mean(0))**2).sum(0))
    return (u / d).mean(-1)

def MAE(pred, true):
    """
    Calculate Mean Absolute Error (MAE).

    Args:
    - pred (np.ndarray): Predicted values.
    - true (np.ndarray): True values.

    Returns:
    - float: MAE value.
    """
    return np.mean(np.abs(pred - true))

def MSE(pred, true):
    """
    Calculate Mean Squared Error (MSE).

    Args:
    - pred (np.ndarray): Predicted values.
    - true (np.ndarray): True values.

    Returns:
    - float: MSE value.
    """
    return np.mean((pred - true)**2)

def RMSE(pred, true):
    """
    Calculate Root Mean Squared Error (RMSE).

    Args:
    - pred (np.ndarray): Predicted values.
    - true (np.ndarray): True values.

    Returns:
    - float: RMSE value.
    """
    return np.sqrt(MSE(pred, true))

def MAPE(pred, true):
    """
    Calculate Mean Absolute Percentage Error (MAPE).

    Args:
    - pred (np.ndarray): Predicted values.
    - true (np.ndarray): True values.

    Returns:
    - float: MAPE value.
    """
    return np.mean(np.abs((pred - true) / true))

def MSPE(pred, true):
    """
    Calculate Mean Squared Percentage Error (MSPE).

    Args:
    - pred (np.ndarray): Predicted values.
    - true (np.ndarray): True values.

    Returns:
    - float: MSPE value.
    """
    return np.mean(np.square((pred - true) / true))

def metric(pred, true, save_path=None):
    """
    Calculate multiple evaluation metrics for regression models and save them in a dictionary.

    Args:
    - pred (np.ndarray): Predicted values.
    - true (np.ndarray): True values.
    - save_path (str): Path to save the metrics dictionary. Default is None.

    Returns:
    - Dict[str, float]: Dictionary containing MAE, MSE, RMSE, MAPE, MSPE, and CORR values.
    """
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    #  add C  
    metrics_dict = {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
        'MSPE': mspe,
    }

    if save_path:
        with open(save_path, 'w') as file:
            json.dump(metrics_dict, file)

    return mae, mse, rmse, mape, mspe 

