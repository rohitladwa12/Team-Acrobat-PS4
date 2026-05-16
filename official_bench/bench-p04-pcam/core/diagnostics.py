import time
import functools
import numpy as np

def profile_runtime(func):
    """
    Decorator to profile the runtime of core geometry functions.
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        end = time.perf_counter()
        duration = end - start
        # Log to a global profiling store or print for demo
        print(f"[PROFILER] {func.__name__} took {duration*1000:.4f}ms")
        return result
    return wrapper

def check_numerical_stability(data: np.ndarray, name: str = "Variable"):
    """
    Checks for NaNs or Inf values in critical computations.
    """
    if np.any(np.isnan(data)):
        print(f"[CRITICAL] NaN detected in {name}!")
        return False
    if np.any(np.isinf(data)):
        print(f"[CRITICAL] Inf detected in {name}!")
        return False
    return True
