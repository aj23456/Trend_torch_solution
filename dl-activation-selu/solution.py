import numpy as np


def selu(x: np.ndarray) -> np.ndarray:
    LAMBDA = 1.0507
    ALPHA = 1.6733
    selu_fun=LAMBDA*(np.where(x>0,x,(np.exp(x)-1)*ALPHA))
    return selu_fun
    """Compute SELU activation with self-normalizing properties.

    Args:
        x: Input array of any shape.

    Returns:
        Output array with same shape as x.
    """
    pass
