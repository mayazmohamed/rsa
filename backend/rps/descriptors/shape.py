
import numpy as np, cv2

def upper_silhouette_chamfer(gray: np.ndarray, top_ratio=0.6) -> float:
    h,w = gray.shape[:2]
    roi = gray[:int(h*top_ratio),:]
    edges = cv2.Canny(roi, 60, 150)
    dist = cv2.distanceTransform(255-edges, cv2.DIST_L2, 3)
    # simplistic: score = normalized mean distance
    score = float(dist.mean() / (np.hypot(h,w)+1e-6))
    # lower score = better match; here we invert for simplicity
    return 1.0 - min(1.0, score*4.0)
