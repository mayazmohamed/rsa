
import numpy as np, cv2
from .utils_img import read_image_from_bytes, to_numpy
from typing import Dict

def detect_rail_mask(bgr: np.ndarray) -> tuple[np.ndarray, bool, tuple[int,int]]:
    h,w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, minLineLength=int(0.5*w), maxLineGap=10)
    band = np.zeros((h,w), np.uint8)
    y0,y1 = int(0.88*h), int(0.96*h)
    has = False
    if lines is not None:
        for x1,y1l,x2,y2l in lines[:,0,:]:
            if abs(y1l-y2l) < 3 and y1l > 0.75*h:
                cv2.rectangle(band, (0, max(0,y1l-12)), (w, min(h,y1l+28)), 255, -1)
                has = True
    if not has:
        cv2.rectangle(band, (0,y0), (w,y1), 255, -1)
    return band, has, (int(y0), int(y1))

def detect_mullions(bgr: np.ndarray) -> np.ndarray:
    h,w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=int(0.4*h), maxLineGap=10)
    mask = np.zeros((h,w), np.uint8)
    if lines is not None:
        for x1,y1,x2,y2 in lines[:,0,:]:
            if abs(x1-x2) < 3:
                cv2.rectangle(mask, (max(0,x1-6),0), (min(w,x1+6),h), 255, -1)
    return mask

def glare_mask(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:,:,2]/255.0
    s = hsv[:,:,1]/255.0
    mask = ((v>0.92) & (s<0.18)).astype(np.uint8)*255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
    return mask

def wb_from_price_labels(bgr: np.ndarray, gain_clip=(0.85,1.15), min_patches=2) -> tuple[np.ndarray, dict]:
    # heuristic: find near-white patches (value high, saturation low) in rectangular price label regions (edges)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:,:,2]/255.0; s = hsv[:,:,1]/255.0
    near_white = (v>0.8) & (s<0.2)
    if near_white.sum() < 200:
        return bgr, {"applied": False, "gains":[1,1,1]}
    # compute gray-world gains on near-white
    bgr_f = bgr.astype(np.float32)+1e-6
    gains = bgr_f[near_white].mean(axis=0)
    gains = gains.mean()/gains
    gains = np.clip(gains, gain_clip[0], gain_clip[1])
    bgr_corr = (bgr_f*gains).clip(0,255).astype(np.uint8)
    return bgr_corr, {"applied": True, "gains": gains.tolist(), "patches": int(near_white.sum())}
