import numpy as np


def softplus(x: np.ndarray, beta: float=1.0) -> np.ndarray:
    fun=np.logaddexp(0.0,x*beta)
    return fun/beta
    
    
    """Compute softplus activation, smooth approximation to ReLU.

    Args:
        x: Input array of any shape.
        beta: Positive steepness parameter.

    Returns:
        Output array with same shape as x, always positive.
    """
    pass
