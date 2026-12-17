# syntax=docker/dockerfile:1
FROM python:3.10-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/fipl \
    HF_HOME=/home/fipl/.cache/huggingface

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./

# Fetch only the torch wheel from the CPU index. Resolve all dependencies on PyPI.
RUN --mount=type=cache,target=/root/.cache/pip \
    export PIP_CACHE_DIR=/root/.cache/pip \
    && printf '%s\n' 'torch==2.11.0+cpu' > /tmp/torch-requirement.txt \
    && python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/torch-requirement.txt \
    && python -m pip install -r requirements.txt -r /tmp/torch-requirement.txt \
    && python -m pip check \
    && rm /tmp/torch-requirement.txt

COPY solution/ solution/
COPY data/ data/
COPY examples/ examples/
COPY tests/ tests/
COPY submission_templates/metrics.example.json submission_templates/

RUN groupadd --gid 10001 fipl \
    && useradd --uid 10001 --gid 10001 --create-home --home-dir /home/fipl fipl \
    && install -d -o fipl -g fipl /app/index /io/input /io/output "$HF_HOME" \
    && install -o fipl -g fipl -m 0644 /dev/null /app/index/.volume-owner \
    && install -o fipl -g fipl -m 0644 /dev/null "$HF_HOME/.volume-owner"

USER 10001:10001
CMD ["python", "-m", "solution", "--help"]
