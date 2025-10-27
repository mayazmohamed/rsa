
from pathlib import Path
import json, numpy as np

def enroll_sku(sku: str, family: str, data_root: Path) -> Path:
    out = data_root / "sku" / sku
    out.mkdir(parents=True, exist_ok=True)
    # Minimal signature carrying family and a flag placeholder
    sig = {"sku": sku, "family": family, "flags":{"low_info_bottom": False}, "palettes":{"top":[[200,200,220]], "mid":[[150,170,200]]}}
    p = out/"signature.json"
    p.write_text(json.dumps(sig, ensure_ascii=False, indent=2))
    return p
