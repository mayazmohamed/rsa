
import numpy as np

def entropy_gray(arr: np.ndarray) -> float:
    hist,_ = np.histogram(arr, bins=32, range=(0,255), density=True)
    hist = hist + 1e-9
    return float(-(hist*np.log(hist)).sum()/np.log(len(hist)))

def saliency_simple(arr: np.ndarray) -> float:
    # proxy: normalized variance
    v = float(arr.var())
    return min(1.0, v/5000.0)
