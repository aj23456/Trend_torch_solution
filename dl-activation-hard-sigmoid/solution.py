import numpy as np


def hard_sigmoid(x: np.ndarray) -> np.ndarray:
    

    return np.clip(x*0.2+0.5,0,1)
    
    """Compute hard sigmoid activation.

    The hard sigmoid is a piecewise linear approximation of sigmoid.

    Args:
        x: Input array of any shape.

    Returns:
        Output array with same shape as x, values in [0, 1].
    """
    pass
