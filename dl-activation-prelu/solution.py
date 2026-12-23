import numpy as np


def prelu(x: np.ndarray, alpha: float | np.ndarray) -> np.ndarray:
    return np.where(x>0,x,x*alpha)
    
    """Compute PReLU (Parametric ReLU) activation.

    Args:
        x: Input array of any shape.
        alpha: Scalar or array-like with same shape as x.
               Slope for negative inputs.

    Returns:
        Output array with same shape as x.
    """
    pass
