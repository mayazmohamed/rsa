
import numpy as np, cv2

def embed_global(bgr: np.ndarray) -> np.ndarray:
    # very light proxy: resize and take normalized color histogram
    small = cv2.resize(bgr, (32,32), interpolation=cv2.INTER_AREA)
    hist = cv2.calcHist([small],[0,1,2],None,[8,8,8],[0,256,0,256,0,256]).flatten()
    hist = hist/(hist.sum()+1e-6)
    return hist.astype('float32')

def embed_top(bgr: np.ndarray) -> np.ndarray:
    h = bgr.shape[0]
    return embed_global(bgr[:int(h*0.5),:])
