import numpy as np


def basic_slice(a: np.ndarray, start: int, stop: int) -> np.ndarray:
    return a[start:stop]
    """a[start:stop] along the first axis."""
    pass


def boolean_mask(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return a[mask]
    """a[mask], mask a same-shape (or broadcastable) boolean array."""
    pass


def fancy_index(a: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return a[indices]
    """a[indices], indices an integer array."""
    pass


def is_a_view_of(child: np.ndarray, parent: np.ndarray) -> bool:
    if child.size == 0 or parent.size == 0:
        return False
    return bool(np.shares_memory(child, parent))
    
    """
    Whether `child`'s underlying memory overlaps `parent`'s, i.e.
    whether `child` is a VIEW of `parent` rather than an independent copy.
    """
    pass
