
import numpy as np, cv2

def detect_vertical_periodicity(bgr: np.ndarray) -> tuple[float,float]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    prof = gray.mean(axis=1)
    prof = prof - prof.mean()
    corr = np.correlate(prof, prof, mode='full')
    mid = corr.size//2
    right = corr[mid+1:mid+1+int(len(prof)*0.5)]
    if right.size<8: return 0.0, 0.0
    t = np.argmax(right)+1
    conf = float(right[t-1]/(right.max()+1e-6))
    return float(t), conf

def split_bbox_into_rows(bgr: np.ndarray, period: float, tol: float=0.15):
    h = bgr.shape[0]
    T = int(period)
    if T<=0: return [(0,h)]
    rows = []
    y=0
    while y+T<=h:
        rows.append((y, y+T))
        y += T
    if rows and rows[-1][1] < h and (h-rows[-1][1]) > (1-tol)*T:
        rows.append((rows[-1][1], h))
    return rows
