import numpy as np

def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return np.where(x >= 0,
                    1.0 / (1.0 + np.exp(-x)),
                    np.exp(x) / (1.0 + np.exp(x)))