
from pathlib import Path
import yaml

def load_yaml(p: Path) -> dict:
    return yaml.safe_load(p.read_text("utf-8"))
