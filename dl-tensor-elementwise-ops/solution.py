import numpy as np


def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    sum_ab=a+b
    return sum_ab
    """Mirrors torch.add(a, b) / a + b."""
    pass


def sub(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a-b
    """Mirrors torch.sub(a, b) / a - b."""
    pass


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a*b
    """Mirrors torch.mul(a, b) / a * b."""
    pass


def div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    
    return np.divide(a,b)
    """
    Mirrors torch.div(a, b): TRUE division, always -- even when both a
    and b are integer tensors, the result is floating-point, never
    truncated toward zero the way `//` would.
    """
    pass


def power(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.power(a,b)
    
    """Mirrors torch.pow(a, b) / a ** b."""
    pass
