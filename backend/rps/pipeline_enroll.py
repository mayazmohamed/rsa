
from pathlib import Path
from .signature import enroll_sku

def enroll_sku(sku: str, family: str, data_root: Path):
    return enroll_sku.__wrapped__(sku, family, data_root) if hasattr(enroll_sku, "__wrapped__") else enroll_sku(sku, family, data_root)
