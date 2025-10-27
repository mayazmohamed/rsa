
import numpy as np, cv2
def stripe_score_horizontal(bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    prof = gray.mean(axis=1)  # vertical profile
    prof -= prof.mean()
    spec = np.fft.rfft(prof)
    f = np.abs(spec)
    if len(f) < 8: return 0.0
    peak = np.max(f[2:])  # skip DC and lowest
    score = float(peak / (np.sum(f)+1e-6))
    return min(1.0, score*4.0)
