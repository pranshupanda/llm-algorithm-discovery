FROM python:3.10-slim@sha256:6ff506466f8b1e981719b468cc0023b8ef000b983cdec0eafe119d01f379e31d
RUN python -m pip install --no-cache-dir numpy==2.2.6 scipy==1.15.3 torch==2.11.0
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
USER 65534:65534
WORKDIR /tmp
