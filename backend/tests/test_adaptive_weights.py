
from rps.pipeline_infer import adapt_region_weights
import numpy as np, cv2

def test_adapt_weights_bottom_zero_on_rail():
    img = np.ones((200,300,3), dtype='uint8')*255
    w, meta = adapt_region_weights(img, {"regional":{"yaourt_pot":{"top":0.5,"mid":0.45,"bottom":0.05}}, "adapt":{"entropy_bottom_tau":1.0, "saliency_mid_tau":0.0}}, True)
    assert w["bottom"] == 0.0
