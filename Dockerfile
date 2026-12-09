FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    SERVO_DATA_DIR=/data \
    SERVO_DB_PATH=/data/servo_rank_ledger.sqlite3

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY config ./config
COPY src ./src
COPY tests ./tests
COPY docs ./docs

RUN mkdir -p /data

EXPOSE 8000

CMD ["python3", "-m", "servo_ratio_rank.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
