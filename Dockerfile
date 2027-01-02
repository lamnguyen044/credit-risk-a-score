# A-Score API
#   docker build -t a-score-api:1 .                      (tag theo version mô hình để dễ rollback)
#   docker run -p 8000:8000 -e API_KEY=demo-key a-score-api:1
# Trước khi build cần có: mlflow.db + mlruns/ (scripts/register_model.py)
#                         models/online_features.db + features/online_schema.json (scripts/build_online_store.py)
FROM python:3.14-slim

# LightGBM cần OpenMP
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY . .
# MLflow lưu đường dẫn tuyệt đối của máy build mô hình: đổi sang /app
RUN python scripts/relocate_mlflow.py --root /app

ENV PYTHONPATH=/app/src MLFLOW_DISABLE_AGENT_HINT=1
EXPOSE 8000
# API_KEY truyền lúc chạy (-e API_KEY=...), không đóng vào image. Render tự đặt biến PORT.
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000}"]
