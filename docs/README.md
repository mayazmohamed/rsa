
MAYAZ RPS 3.0-r2 — all-in-one

Quickstart (local):
  python -m venv .venv && source .venv/bin/activate
  pip install -r backend/requirements.txt
  python backend/scripts/run_server.py  # http://localhost:8080
  # open frontend/index.html in a static server or use docker-compose

Docker:
  docker compose up -d
  # UI on http://localhost:8088  API on http://localhost:8080

Self-test:
  python backend/scripts/selftest.py
