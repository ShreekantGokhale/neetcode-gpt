import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:
        # X is (n, m), weights is (m,) -> return (n,) predictions
        # Round to 5 decimal places
        m = X.shape[1]
        W = weights.reshape(m,-1)
        y_pred = np.matmul(X,W)
        return np.round(y_pred.reshape(X.shape[0]),5)

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:
        # Compute mean squared error between predictions and ground truth
        # Round to 5 decimal places
        n = model_prediction.shape
        return np.round(np.mean((model_prediction-ground_truth.reshape(n))**2),5)
