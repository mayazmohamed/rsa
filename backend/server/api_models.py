
from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any

class BenchRequest(BaseModel):
    dataset: str
    family: Optional[str] = None
    profile: Optional[str] = None

class CalibrateRequest(BaseModel):
    family: str
    mode: str = Field("isotonic", pattern="^(isotonic|platt)$")
    target_fpr: float = 0.005

class PredictionsPayload(BaseModel):
    items: List[Dict[str, Any]]
    gt_len_cm: Dict[str, float] | None = None
