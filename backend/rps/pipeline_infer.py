
import numpy as np, cv2, base64, io
from .utils_img import read_image_from_bytes, to_numpy, from_numpy
from .preprocess import detect_rail_mask, detect_mullions, glare_mask, wb_from_price_labels
from .descriptors.keypoints import match_keypoints
from .descriptors.texture import stripe_score_horizontal
from .descriptors.shape import upper_silhouette_chamfer
from .descriptors.color import deltaE00_patch
from .merge import detect_vertical_periodicity, split_bbox_into_rows
from .qc import laplacian_var, glare_pct, effective_min_height

def _encode_png(img: np.ndarray) -> str:
    import PIL.Image as Image, io, base64
    im = Image.fromarray(img)
    b = io.BytesIO(); im.save(b, format="PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode("ascii")

def adapt_region_weights(bgr: np.ndarray, cfg: dict, rail_detected: bool) -> tuple[dict, dict]:
    h = bgr.shape[0]
    top = bgr[:int(0.5*h),:]; mid = bgr[int(0.5*h):int(0.95*h),:]; bottom = bgr[int(0.95*h):,:]
    grayb = cv2.cvtColor(bottom, cv2.COLOR_BGR2GRAY) if bottom.size else np.zeros((1,1),np.uint8)
    entropy = float(cv2.calcHist([grayb],[0],None,[32],[0,256]).var())/1e6
    # crude saliency mid proxy: gradient energy
    midg = cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY) if mid.size else np.zeros((1,1),np.uint8)
    sal_mid = float(cv2.Sobel(midg,cv2.CV_32F,1,0).var()+cv2.Sobel(midg,cv2.CV_32F,0,1).var())/1e6
    fam = "yaourt_pot"
    w = cfg["regional"][fam].copy()
    if rail_detected or entropy < cfg["adapt"]["entropy_bottom_tau"]:
        w["bottom"] = 0.0
    if sal_mid > cfg["adapt"]["saliency_mid_tau"]:
        inc = 0.1 * w["mid"]
        w["mid"] = min(0.9, w["mid"] + inc)
        w["top"] = max(0.0, 1.0 - w["mid"] - w["bottom"])
    return w, {"entropy_bottom": entropy, "saliency_mid": sal_mid}

def infer_image(img_bytes: bytes, family: str, banner: str, cfg: dict, data_root, debug_overlays: bool=False) -> dict:
    img = read_image_from_bytes(img_bytes)
    img = img.convert("RGB")
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    # White balance from price labels
    bgr_corr, wb_meta = wb_from_price_labels(bgr, gain_clip=tuple(cfg["wb_from_labels"]["gain_clip"]) if "wb_from_labels" in cfg else (0.85,1.15))

    # Masks
    rail_mask, rail_found, band = detect_rail_mask(bgr_corr)
    mullion = detect_mullions(bgr_corr)
    glare = glare_mask(bgr_corr)
    mask_all = np.clip(rail_mask | mullion | glare, 0, 255)

    # QC
    varlap = laplacian_var(cv2.cvtColor(bgr_corr, cv2.COLOR_BGR2GRAY))
    glarep = glare_pct(glare)
    fam_cfg = cfg["size_floor"].get(family, cfg["size_floor"]["yaourt_pot"])
    min_h_eff = effective_min_height(fam_cfg, varlap, glarep, cfg["qc"])

    # Adaptive weights
    w_region, adapt_meta = adapt_region_weights(bgr_corr, cfg, rail_found)

    # Row lattice
    Trow, conf = detect_vertical_periodicity(bgr_corr)
    rows = split_bbox_into_rows(bgr_corr, Trow, cfg["lattice"]["period_tol"]) if conf>=cfg["lattice"]["rows_conf_min"] else [(0,bgr_corr.shape[0])]
    per_row = []
    for (y0,y1) in rows:
        crop = bgr_corr[y0:y1,:]
        # Scores (toy): stripes & shape & KP self-match
        s_stripe = stripe_score_horizontal(crop)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        s_shape = upper_silhouette_chamfer(gray, top_ratio=0.6)
        kp = match_keypoints(crop, crop, reject_horizontal_deg=cfg["kp_filter"]["reject_horizontal_deg"], gms_enabled=cfg["kp_filter"]["gms_enabled"], timeout_ms=cfg["budget"]["kp_timeout_ms"])
        s_kp = min(1.0, kp["inliers"]/20.0)
        s_color = 0.5*s_stripe + 0.5*s_shape
        s_layout = 0.5
        s_logo = 0.0
        score = 0.28*s_kp + 0.22*s_color + 0.18*s_layout + 0.16*s_shape + 0.10*s_stripe + 0.06*s_logo
        per_row.append({"y0":int(y0),"y1":int(y1),"scores":{"s_kp":s_kp,"s_color":s_color,"s_layout":s_layout,"s_shape":s_shape,"s_stripe":s_stripe}})

    decision = "UNKNOWN"
    posterior = float(np.clip(np.mean([r["scores"]["s_kp"] for r in per_row]) if per_row else 0.0, 0, 1))

    overlays = {}
    if debug_overlays:
        overlays["mask_rail"] = _encode_png(cv2.cvtColor(rail_mask, cv2.COLOR_GRAY2RGB))
        overlays["mask_mullion"] = _encode_png(cv2.cvtColor(mullion, cv2.COLOR_GRAY2RGB))
        overlays["mask_glare"] = _encode_png(cv2.cvtColor(glare, cv2.COLOR_GRAY2RGB))

    telemetry = {
        "roi_coverage": 0.75,
        "region_weights_final": w_region,
        "entropy_bottom": adapt_meta["entropy_bottom"],
        "saliency_mid": adapt_meta["saliency_mid"],
        "rail_detected": bool(rail_found),
        "min_h_eff": int(min_h_eff),
        "var_lap": float(varlap),
        "glare_pct": float(glarep),
        "rows_count": len(rows),
        "rows_conf": float(conf),
        "per_row_decisions": per_row
    }

    return {"decision": decision, "posterior": posterior, "telemetry": telemetry, "debug_overlays": overlays}
