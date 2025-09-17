import numpy as np
from scipy.stats import norm

def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))

def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)

def MAE(pred, true):
    return np.mean(np.abs(pred - true))

def MSE(pred, true):
    return np.mean((pred - true) ** 2)

def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))

def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))

def CRPS(pred, sigma, true):
    """
    Calculate the Continuous Ranked Probability Score (CRPS) for a normal distribution.

    Parameters:
    - pred: Scalar, predicted mean (mean of normal distribution).
    - sigma: Scalar, predicted standard deviation (standard deviation of normal distribution).
    - true: Scalar, the true observation.

    Returns:
    - CRPS score.
    """
    # Calculate z-score
    z = (true - pred) / sigma

    # Calculate CRPS using the known formula for normal distribution
    crps_score = sigma * np.sqrt(2 / np.pi) * ((z / 2 + 0.5) * norm.cdf(z) - 0.5)
    return np.mean(crps_score)

def CRPS(pred, sigma, true):
    # Standardize the difference between the true value and predicted mean
    z = (true - pred) / sigma

    # Calculate CRPS for the Gaussian distribution
    crps_value = sigma * (z * norm.pdf(z) + norm.cdf(z) - 0.5)
    return np.mean(crps_value)

def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    # crps = CRPS(pred, sigma, true)

    return mae, mse, rmse, mape, mspe