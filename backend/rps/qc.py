
import numpy as np, cv2

def laplacian_var(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def glare_pct(mask_glare: np.ndarray) -> float:
    return float(mask_glare.mean()/255.0)

def effective_min_height(family_cfg: dict, var_lap: float, glare: float, qc_cfg: dict) -> int:
    base = int(family_cfg["min_h_px"])
    if var_lap >= qc_cfg["var_lap_tau"] and glare <= qc_cfg["glare_pct_tau"]:
        base = int(base * qc_cfg.get("relax_ratio", 1.0))
    return max(base, int(family_cfg["min_h_hard"]))
