
from pathlib import Path
import numpy as np, json
try:
    import faiss
except Exception:
    faiss = None

def rebuild_family_index(family: str, data_root: Path, dual: bool=True):
    out = data_root / "index" / family
    out.mkdir(parents=True, exist_ok=True)
    # create toy vectors
    rng = np.random.default_rng(123)
    vecs = rng.normal(size=(32,128)).astype('float32')
    stats = {"family":family, "size": int(vecs.shape[0]), "dual": bool(dual)}
    if faiss is not None:
        index = faiss.IndexFlatL2(vecs.shape[1])
        index.add(vecs)
        faiss.write_index(index, str(out/"global.index"))
    else:
        np.save(out/"global.npy", vecs)
    (out/"stats.json").write_text(json.dumps(stats))
    return stats

def stats_for_family(family: str, data_root: Path):
    p = data_root / "index" / family / "stats.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else {"family":family, "size":0}
