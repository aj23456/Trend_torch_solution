import numpy as np


def sum_(a: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    return np.sum(a,axis=axis,keepdims=keepdims)
    """Mirrors torch.sum(a, dim=axis, keepdim=keepdims)."""
    pass


def mean_(a: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray:
    return np.mean(a,axis=axis,keepdims=keepdims)
    """Mirrors torch.mean(a, dim=axis, keepdim=keepdims)."""
    pass


def max_(a: np.ndarray, axis: int | None = None, keepdims: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    if axis is  None :
        return np.max(a)
    
    max_val=np.max(a,axis=axis, keepdims=keepdims)
    indices = np.argmax(a, axis=axis, keepdims=keepdims)
    return max_val,indices
    """
    Mirrors torch.max(a, dim=axis, keepdim=keepdims):
      - axis=None: returns a single scalar, the max over the whole array.
      - axis given: returns (values, indices), the max value AND its
        index along that axis, both with the same shape (respecting
        keepdims). This differs from np.max, which only ever returns
        the values, never the indices.
    """
    pass
