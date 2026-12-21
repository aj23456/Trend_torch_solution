import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    x_new=np.maximum(np.asarray(x),0)
    return x_new
    """
    Apply the ReLU activation element-wise: max(0,x).

    Returns:
        A NumPy array of the same shape: negative values become 0, others are unchanged.
    """
    pass
