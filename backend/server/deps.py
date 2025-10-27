
import os, yaml, json, time, hashlib
from pathlib import Path

DATA_ROOT = Path(os.getenv("DATA_ROOT", Path(__file__).resolve().parents[1] / "data")).resolve()
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "defaults.yaml"
PROFILES_PATH = DATA_ROOT / "profiles.json"
AUDIT_PATH = DATA_ROOT / "audit.log"

def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def save_config(cfg: dict):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

def log_audit(action: str, meta: dict):
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), "action": action, "meta": meta}) + "\n")

def load_profiles() -> dict:
    if PROFILES_PATH.exists():
        return json.loads(PROFILES_PATH.read_text("utf-8"))
    return {"active": "default@global", "profiles": {"default@global": load_config()}}

def save_profiles(profiles: dict):
    PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROFILES_PATH.write_text(json.dumps(profiles, ensure_ascii=False, indent=2))
