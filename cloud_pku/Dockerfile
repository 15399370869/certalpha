FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

WORKDIR /workspace/source

# Build context: source/ produced by build_cloud_bundle.py. It intentionally
# excludes raw repositories, secrets, holdout/final labels and retired_source replay.
COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.lock

COPY certalpha ./certalpha
COPY scripts ./scripts
COPY profiles ./profiles
COPY cloud_pku ./cloud_pku

ENTRYPOINT ["python", "cloud_pku/scripts/run_pku_pipeline.py"]
