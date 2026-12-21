import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    
    output=1/(1+np.exp(-np.asarray(x)))
    return output
    """
    Apply the logistic sigmoid 1/(1+e^-x) element-wise to an array of logits without
    overflowing for large positive or negative values.

    Returns:
        A float NumPy array of the same shape with values in [0,1].
    """
    pass
