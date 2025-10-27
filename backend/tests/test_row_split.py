
from rps.merge import detect_vertical_periodicity, split_bbox_into_rows
import numpy as np, cv2

def test_row_split():
    img = np.zeros((240,320,3), dtype='uint8')
    # draw 3 bright bands to simulate rows
    for i in range(3):
        img[i*80:(i+1)*80,:,:] = (50+50*i)
    T, conf = detect_vertical_periodicity(img)
    rows = split_bbox_into_rows(img, T, 0.15)
    assert len(rows) >= 3
