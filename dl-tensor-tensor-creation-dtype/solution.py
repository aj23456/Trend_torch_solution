import numpy as np
from numpy.typing import ArrayLike


def make_tensor(data: ArrayLike, dtype: np.dtype | None = None) -> np.ndarray:
    x=np.asarray(data,dtype=dtype)
    if dtype is None and np.issubdtype(x.dtype,np.floating):
        x=x.astype(np.float32)
    
    return x
    """
    Mirrors torch.tensor(data, dtype=dtype)'s dtype-inference rule,
    which differs from NumPy's own default:
      - if dtype is given, cast to it, no inference needed.
      - otherwise, if the inferred dtype is floating-point, use
        float32 (PyTorch's real default float dtype), NOT NumPy's own
        default of float64.
      - otherwise (integers, bools), keep whatever NumPy inferred.
    """
    


def zeros(shape: tuple[int, ...], dtype: np.dtype = np.float32) -> np.ndarray:
    x=np.zeros(shape,dtype=dtype)
    return x
    """Mirrors torch.zeros(shape, dtype=dtype) -- PyTorch's own default dtype is float32."""
    


def ones(shape: tuple[int, ...], dtype: np.dtype = np.float32) -> np.ndarray:
    x=np.ones(shape,dtype=dtype)
    return x
    """Mirrors torch.ones(shape, dtype=dtype)."""
    


def arange(start: float, stop: float, step: float = 1, dtype: np.dtype | None = None) -> np.ndarray:
    x=np.arange(start,stop,step,dtype)
    if dtype is None and np.issubdtype(x.dtype,np.floating):
        x=x.astype(np.float32)
    
    return x
    """Mirrors torch.arange(start, stop, step, dtype=dtype), same float32-default rule as make_tensor."""
    pass
