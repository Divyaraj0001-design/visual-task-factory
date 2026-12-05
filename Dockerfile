# Reproducible environment for judges. No API keys needed for the smoke run.
#   docker build -t vtf .
#   docker run --rm vtf                       # tests + regenerate dataset + local gates 2 and 3
#   docker run --rm --env-file .env vtf python -m eval.run_eval   # model evaluation (needs keys)
#   docker run --rm -p 7860:7860 --env-file .env vtf python -m demo.app   # live demo
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PORT=7860

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
RUN chmod +x scripts/docker_smoke.sh

EXPOSE 7860
CMD ["bash", "scripts/docker_smoke.sh"]
