# MattGPT-138M Glass-Box Studio — Google Cloud Run Container (OpenBLAS AVX2/AVX-512)
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
      gcc libc6-dev make libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy & compile native C Glass-Box engine with OpenBLAS acceleration
COPY c/ /app/c/
RUN make -C /app/c clean && make -C /app/c USE_OPENBLAS=1 libglassbox

# Copy Glass-Box server, UI, and MattGPT-138M weights
COPY glassbox/ /app/glassbox/
COPY checkpoints/mattgpt_32k.bpe /app/checkpoints/mattgpt_32k.bpe
COPY checkpoints/mattgpt_138m_chat.c.ckpt /app/checkpoints/mattgpt_138m_chat.c.ckpt

ENV PORT=8080 \
    OPENBLAS_NUM_THREADS=4 \
    GLASSBOX_CKPT=/app/checkpoints/mattgpt_138m_chat.c.ckpt \
    GLASSBOX_TOK=/app/checkpoints/mattgpt_32k.bpe \
    GLASSBOX_LOCK_MODEL=1 \
    GLASSBOX_MAX_SESSIONS=10

EXPOSE 8080
CMD ["python3", "-u", "/app/glassbox/server.py"]
