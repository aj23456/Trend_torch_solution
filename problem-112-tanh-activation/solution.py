import numpy as np
from numpy.typing import ArrayLike


def solve(x: ArrayLike) -> np.ndarray:
    x=np.asarray(x)
    tanh=(np.exp(x)-np.exp(-x))/(np.exp(x)+np.exp(-x))
    return tanh
    """
    Apply the hyperbolic tangent activation element-wise.

    Returns:
        A float NumPy array of the same shape with values in (-1,1).
    """
    pass
