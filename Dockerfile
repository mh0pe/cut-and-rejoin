FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_WAIT_POLICY=PASSIVE

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt pytest pytest-cov Pillow

COPY . .
RUN cc -std=c99 -O3 -ffp-contract=off -fopenmp -fPIC -shared native_neighbors.c -o libnative_neighbors.so

CMD ["pytest", "-q"]
