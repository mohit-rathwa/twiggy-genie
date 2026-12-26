FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m -u 10001 genie && mkdir -p /data && chown -R genie:genie /data
COPY main.py agent.py safety.py storage.py group_cart.py entrypoint.py index.html ./
COPY twiggy_genie_v1 ./twiggy_genie_v1
ENV DB=/data/twig.db PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/health', timeout=3)"
CMD ["python", "/app/entrypoint.py"]
