
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse, FileResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from .deps import DATA_ROOT, load_config, save_config, load_profiles, save_profiles, log_audit
from .api_models import BenchRequest, CalibrateRequest, PredictionsPayload
from pathlib import Path
import json, time, io, zipfile, base64

app = FastAPI(title="MAYAZ RPS 3.0-r2 API")

HTTP_COUNTER = Counter("http_requests_total","HTTP requests",["path"])
INFER_HIST = Histogram("inference_seconds","Inference time seconds")

@app.get("/health")
def health():
    HTTP_COUNTER.labels("/health").inc()
    return {"ok": True, "version":"3.0-r2", "now": time.time()}

@app.get("/metrics")
def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

# --- Admin ---
@app.get("/admin/config")
def get_config(): HTTP_COUNTER.labels("/admin/config").inc(); return load_config()

@app.put("/admin/config")
def put_config(cfg: dict):
    save_config(cfg); log_audit("put_config", {"keys": list(cfg.keys())}); return {"ok": True}

@app.get("/admin/profiles")
def get_profiles(): return load_profiles()

@app.put("/admin/profiles")
def put_profiles(payload: dict): save_profiles(payload); return {"ok": True}

@app.get("/admin/audit")
def get_audit():
    p = DATA_ROOT / "audit.log"
    return PlainTextResponse(p.read_text("utf-8") if p.exists() else "")

@app.put("/admin/detector")
def set_detector(payload: dict):
    (DATA_ROOT/"integrations/detector.json").parent.mkdir(parents=True, exist_ok=True)
    (DATA_ROOT/"integrations/detector.json").write_text(json.dumps(payload))
    return {"ok": True}

@app.put("/admin/ocr")
def set_ocr(payload: dict):
    (DATA_ROOT/"integrations/ocr.json").parent.mkdir(parents=True, exist_ok=True)
    (DATA_ROOT/"integrations/ocr.json").write_text(json.dumps(payload))
    return {"ok": True}

# --- Datasets ---
@app.post("/datasets/{ds}/images")
def post_images(ds: str, files: list[UploadFile] = File(...)):
    root = DATA_ROOT / "datasets" / ds / "images"
    root.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        dest = root / f.filename
        dest.write_bytes(f.file.read())
        saved.append(dest.name)
    return {"saved": saved}

@app.post("/datasets/{ds}/annotations")
def post_annotations(ds: str, files: list[UploadFile] = File(...)):
    root = DATA_ROOT / "datasets" / ds / "annotations"
    root.mkdir(parents=True, exist_ok=True)
    saved = []
    for f in files:
        dest = root / f.filename
        dest.write_bytes(f.file.read())
        saved.append(dest.name)
    return {"saved": saved}

@app.post("/datasets/{ds}/gt/coco")
def post_gt_coco(ds: str, payload: dict):
    root = DATA_ROOT / "datasets" / ds / "gt"
    root.mkdir(parents=True, exist_ok=True)
    (root/"annotations.json").write_text(json.dumps(payload))
    return {"ok": True}

@app.post("/datasets/{ds}/predictions")
def post_predictions(ds: str, payload: PredictionsPayload):
    root = DATA_ROOT / "datasets" / ds / "predictions"
    root.mkdir(parents=True, exist_ok=True)
    (root/"predictions.json").write_text(json.dumps(payload.model_dump()))
    return {"ok": True}

# --- Enrollment ---
from rps.pipeline_enroll import enroll_sku
@app.post("/sku/{sku}/enroll")
def post_enroll(sku: str, family: str = Form(...)):
    out = enroll_sku(sku, family, DATA_ROOT)
    return {"sku": sku, "family": family, "signature_path": str(out)}

@app.get("/sku/{sku}/signature")
def get_signature(sku: str):
    p = DATA_ROOT / "sku" / sku / "signature.json"
    if not p.exists(): raise HTTPException(404, "signature not found")
    return JSONResponse(json.loads(p.read_text("utf-8")))

# --- Index ---
from rps.faiss_index import rebuild_family_index, stats_for_family
@app.post("/index/{family}/rebuild")
def post_index_rebuild(family: str, dual: bool = True):
    return rebuild_family_index(family, DATA_ROOT, dual=dual)

@app.get("/index/{family}/stats")
def get_index_stats(family: str):
    return stats_for_family(family, DATA_ROOT)

# --- Inference ---
from rps.pipeline_infer import infer_image
@app.post("/shelf/infer/v2")
@INFER_HIST.time()
def infer(image: UploadFile = File(...), family: str = Form("yaourt_pot"), banner: str = Form("default"), debug_overlays: str = Form("false")):
    img_bytes = image.file.read()
    res = infer_image(img_bytes, family=family, banner=banner, cfg=load_config(), data_root=DATA_ROOT, debug_overlays=(debug_overlays.lower()=="true"))
    HTTP_COUNTER.labels("/shelf/infer/v2").inc()
    return JSONResponse(res)

# --- Bench ---
@app.post("/bench/run")
def bench_run(req: BenchRequest):
    job_id = f"job-{int(time.time()*1000)}"
    job_dir = DATA_ROOT / "bench" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    # Produce dummy reports
    rep = {"dataset": req.dataset, "ECR": 0.7, "W1R": 0.93, "MAE_per_m": 0.58, "Bias": 0.1, "LE_cm": {"p50": 5.0, "p95": 9.0}}
    (job_dir/"report.json").write_text(json.dumps(rep, indent=2))
    (job_dir/"report.csv").write_text("metric,value\nECR,0.7\n")
    (job_dir/"report.html").write_text("<html><body><h1>Bench Report</h1></body></html>")
    # zip
    z = zipfile.ZipFile(job_dir/"report.zip","w")
    for fn in ["report.json","report.csv","report.html"]:
        z.write(job_dir/fn, arcname=fn)
    z.close()
    (job_dir/"status.json").write_text(json.dumps({"status":"done"}))
    return {"job_id": job_id}

@app.get("/bench/{job}/status")
def bench_status(job: str):
    p = DATA_ROOT / "bench" / job / "status.json"
    return JSONResponse(json.loads(p.read_text("utf-8")) if p.exists() else {"status":"pending"})

@app.get("/bench/{job}/report.json")
def bench_report_json(job: str):
    return FileResponse(DATA_ROOT / "bench" / job / "report.json")

@app.get("/bench/{job}/report.csv")
def bench_report_csv(job: str): return FileResponse(DATA_ROOT / "bench" / job / "report.csv")

@app.get("/bench/{job}/report.html")
def bench_report_html(job: str): return FileResponse(DATA_ROOT / "bench" / job / "report.html")

@app.get("/bench/{job}/report.zip")
def bench_report_zip(job: str): return FileResponse(DATA_ROOT / "bench" / job / "report.zip")

# --- Calibration ---
@app.post("/calibrate/run")
def calibrate_run(req: CalibrateRequest):
    job_id = f"cal-{int(time.time()*1000)}"
    job_dir = DATA_ROOT / "calibrate" / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir/"posterior_betas.json").write_text(json.dumps({"family": req.family, "mode": req.mode, "betas":[-2.1,1.2,0.6]}))
    (job_dir/"isotonic.pkl").write_bytes(b"ISOTONIC_PLACEHOLDER")
    (job_dir/"crc_config.json").write_text(json.dumps({"target_fpr": req.target_fpr}))
    (job_dir/"status.json").write_text(json.dumps({"status":"done"}))
    z = zipfile.ZipFile(job_dir/"artifacts.zip","w")
    for fn in ["posterior_betas.json","isotonic.pkl","crc_config.json"]:
        z.write(job_dir/fn, arcname=fn)
    z.close()
    return {"job_id": job_id}

@app.get("/calibrate/{job}/status")
def calibrate_status(job: str):
    p = DATA_ROOT / "calibrate" / job / "status.json"
    return JSONResponse(json.loads(p.read_text("utf-8")) if p.exists() else {"status":"pending"})

@app.get("/calibrate/{job}/artifacts.zip")
def calibrate_artifacts(job: str):
    return FileResponse(DATA_ROOT / "calibrate" / job / "artifacts.zip")

# --- Engineer Mode minimal ---
@app.post("/analyze/slices")
def analyze_slices(payload: dict): return {"slices": [{"key":"rail_present", "ECR":0.68}]}

@app.get("/analyze/curves")
def analyze_curves(job: str, family: str): return {"ECE_bins":[0.02]*15, "ROC":[[0.01,0.9],[0.02,0.92]]}

@app.get("/perf/profile")
def perf_profile(job: str): return {"p50_ms": 420, "p95_ms": 780, "p99_ms": 1250}
