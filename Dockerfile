# syntax=docker/dockerfile:1
# NeuralFoundry: CPU-only image. Torch comes from the CPU wheel index so no CUDA libraries are pulled.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    NEURALFOUNDRY_HOME=/data \
    NF_IN_CONTAINER=1

WORKDIR /app
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY examples ./examples
RUN pip install . \
 && useradd --create-home --uid 10001 foundry \
 && mkdir -p /data && chown foundry /data
COPY scripts/docker-entrypoint.sh /usr/local/bin/nf-entrypoint
RUN chmod 0755 /usr/local/bin/nf-entrypoint

USER foundry
VOLUME ["/data"]
EXPOSE 8770
# The app only accepts Host headers for loopback names, so the health check calls 127.0.0.1 inside the container.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8770/api/v1/health')"
ENTRYPOINT ["nf-entrypoint"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8770", "--worker"]
