import os, json, time, base64, pathlib, requests
BASE = os.environ.get("API_BASE", "http://localhost:8080")
def check(path, method="get", **kw):
    url = f"{BASE}{path}"
    r = getattr(requests, method)(url, **kw)
    r.raise_for_status()
    return r

print("Health:", check("/health").json())

cfg = check("/admin/config").json()
cfg["note"] = "selftest"
check("/admin/config", method="put", json=cfg)
print("PUT config OK")

# Minimal predictions contract upload
payload = {"items":[{"image_id":"demo.jpg","pred_count":10,"gt_count":10,"posterior":0.9,"label_ok":1,"pred_len_cm":80.0}], "gt_len_cm":{"demo.jpg":80.0}}
check("/datasets/selftest/predictions", method="post", json=payload)
print("Predictions uploaded")

# Enroll dummy SKU
r = check("/sku/DEMO/enroll", method="post", files={"family":(None,"yaourt_pot")})
print("Enroll:", r.json())

# Index rebuild
r = check("/index/yaourt_pot/rebuild?dual=true", method="post")
print("Index stats:", r.json())

# Infer on small generated image (white rect)
from PIL import Image, ImageDraw
img = Image.new("RGB",(640,480),(200,200,200))
d = ImageDraw.Draw(img)
d.rectangle([140,120,500,420], outline=(0,128,255), width=4)
buf = pathlib.Path("/tmp/self.jpg")
img.save(buf)
r = check("/shelf/infer/v2", method="post", files={"image":open(buf,"rb")}, data={"family":"yaourt_pot","banner":"demo","debug_overlays":"true"})
print("Infer telemetry keys:", list(r.json().get("telemetry",{}).keys()))

# Bench run and fetch report JSON
j = check("/bench/run", method="post", json={"dataset":"selftest"}).json()["job_id"]
time.sleep(0.5)
stat = check(f"/bench/{j}/status").json()
rep = check(f"/bench/{j}/report.json").json()
print("Bench status:", stat["status"], "ECR" in rep)

# Calibrate
job = check("/calibrate/run", method="post", json={"family":"yaourt_pot","mode":"isotonic","target_fpr":0.005}).json()["job_id"]
time.sleep(0.5)
print("Calib artifacts:", check(f"/calibrate/{job}/status").json())
print("SELFTEST PASS")
