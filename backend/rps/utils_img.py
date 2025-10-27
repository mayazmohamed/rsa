
from PIL import Image
import numpy as np, io

def read_image_from_bytes(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("RGB")

def to_numpy(img: Image.Image) -> np.ndarray:
    return np.asarray(img)

def from_numpy(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(arr.astype('uint8'))

def resize(img: Image.Image, max_edge=1024) -> Image.Image:
    w,h = img.size
    scale = max_edge / max(w,h)
    if scale < 1.0:
        return img.resize((int(w*scale), int(h*scale)))
    return img
