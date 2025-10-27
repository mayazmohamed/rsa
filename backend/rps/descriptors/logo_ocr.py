
def ocr_score_stub(x_height_px: int, glare_ratio: float, cfg: dict) -> tuple[float,bool]:
    if x_height_px < cfg.get("x_height_min_px",30): return 0.0, False
    if glare_ratio > cfg.get("glare_px_max_ratio",0.02): return 0.0, False
    return 0.7, True  # pretend confident OCR when guard rails ok
