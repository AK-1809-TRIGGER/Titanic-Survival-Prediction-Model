FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

# Only install dependencies required to run the API, not UI/notebook libraries.
COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app.py features.py predictor.py titanic.py serve.py train.csv ./
# Build the reproducible model into the image rather than downloading it on boot.
RUN python titanic.py \
    && groupadd --gid 10001 predictor \
    && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin predictor

USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "serve.py", "--healthcheck"]
CMD ["python", "serve.py"]
