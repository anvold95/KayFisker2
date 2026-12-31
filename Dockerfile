FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Låste versjoner. Feiler installasjonen, skal byggingen stoppe her.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV HF_HOME=/app/cache HF_HUB_CACHE=/app/cache PYTHONUNBUFFERED=1
RUN mkdir -p /app/cache && chmod -R 777 /app

EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
