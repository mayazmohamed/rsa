FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app/backend
COPY backend/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ .
ENV DATA_ROOT=/data
RUN mkdir -p /data

EXPOSE 8080
CMD ["python", "-m", "scripts.run_server"]   # <-- module mode
