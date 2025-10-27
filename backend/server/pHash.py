
# Simple average hash for duplicate detection
from PIL import Image
import numpy as np

def phash(img: Image.Image, hash_size=8) -> str:
    img = img.convert("L").resize((hash_size, hash_size))
    arr = np.asarray(img, dtype=np.float32)
    avg = arr.mean()
    bits = (arr > avg).astype(np.uint8).flatten()
    return ''.join('1' if b else '0' for b in bits)
