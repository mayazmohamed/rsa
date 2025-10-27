
import numpy as np, cv2
def color_layout_descriptor(bgr: np.ndarray, size=8) -> np.ndarray:
    # MPEG-7 CLD-like: downsample and DCT on YCrCb
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    small = cv2.resize(ycrcb, (size,size), interpolation=cv2.INTER_AREA).astype(np.float32)
    coeffs = []
    for i in range(3):
        c = cv2.dct(small[:,:,i])
        coeffs.append(c[:3,:3].flatten())
    return np.concatenate(coeffs).astype(np.float32)
