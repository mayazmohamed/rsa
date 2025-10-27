
import numpy as np, cv2, math, time

def _angle(p1, p2):
    return math.degrees(math.atan2(p2[1]-p1[1], p2[0]-p1[0]))

def _gms_filter(kp1, kp2, matches):
    # simple displacement consensus filtering (proxy of GMS)
    if len(matches) < 8: return matches
    disp = []
    for m in matches:
        p1 = np.array(kp1[m.queryIdx].pt)
        p2 = np.array(kp2[m.trainIdx].pt)
        disp.append(p2-p1)
    disp = np.array(disp)
    med = np.median(disp, axis=0)
    md = np.median(np.linalg.norm(disp-med, axis=1))
    keep = []
    for i,m in enumerate(matches):
        if np.linalg.norm(disp[i]-med) <= max(2.5*md, 4.0):
            keep.append(m)
    return keep

def match_keypoints(bgr1: np.ndarray, bgr2: np.ndarray, reject_horizontal_deg=5.0, gms_enabled=True, timeout_ms=40) -> dict:
    t0 = time.time()
    gray1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(bgr2, cv2.COLOR_BGR2GRAY)
    try:
        orb = cv2.ORB_create(1000)
    except Exception:
        orb = cv2.ORB_create()
    k1,d1 = orb.detectAndCompute(gray1, None)
    k2,d2 = orb.detectAndCompute(gray2, None)
    matches = []
    if d1 is not None and d2 is not None and len(d1)>0 and len(d2)>0:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        ms = bf.match(d1,d2)
        # angle filter (remove near-horizontal)
        for m in ms:
            a = _angle(k1[m.queryIdx].pt, k2[m.trainIdx].pt)
            a = (a+360)%180
            if min(abs(a-0), abs(a-180)) <= reject_horizontal_deg:
                continue
            matches.append(m)
        if gms_enabled:
            matches = _gms_filter(k1,k2,matches)
    inliers = 0
    H = None
    if len(matches) >= 4:
        src = np.float32([k1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
        dst = np.float32([k2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)
        method = getattr(cv2, "USAC_MAGSAC", 8)  # fallback to RANSAC=8
        H, mask = cv2.findHomography(src, dst, method, 3.0)
        if mask is not None:
            inliers = int(mask.ravel().sum())
    elapsed_ms = int((time.time()-t0)*1000)
    return {"k1":len(k1), "k2":len(k2), "matches":len(matches), "inliers":inliers, "elapsed_ms":elapsed_ms}
