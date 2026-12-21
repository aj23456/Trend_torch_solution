import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    x=np.asarray(x)
    return np.where(x<=0,0.0,1.0)
    """
    Compute the derivative mask of ReLU: 1 where the input is strictly positive and 0
    elsewhere (including at 0).

    Returns:
        A float NumPy array of `0.0` and `1.0` with the same shape as `x`.
    """
    pass
