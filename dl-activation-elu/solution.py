import numpy as np


def elu(x: np.ndarray, alpha: float=1.0) -> np.ndarray:
    scal_fac=np.exp(x)-1
    output= np.where(x>0,x,alpha*scal_fac)
    return output
    
    """Compute ELU activation.

    Args:
        x: Input array of any shape.
        alpha: Positive scaling factor for negative region.

    Returns:
        Output array with same shape as x.
    """
    pass
