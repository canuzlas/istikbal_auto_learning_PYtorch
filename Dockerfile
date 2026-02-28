# ─── İstikbal AI — GPU Eğitim Docker Image ──────────────────
# NVIDIA CUDA 12.1 + PyTorch 2.2 tabanlı
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime

LABEL maintainer="istikbal-ai"
LABEL description="İstikbal AI — Sıfırdan Türkçe Transformer Eğitim Ortamı"

# Sistem bağımlılıkları
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Çalışma dizini
WORKDIR /app

# Python bağımlılıkları
COPY core-model/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Kaynak kodları kopyala
COPY core-model/ /app/
COPY knowledge-base/ /app/../knowledge-base/

# Checkpoint dizini
RUN mkdir -p /app/checkpoints /app/tokenizer_data

# Varsayılan komut
ENV EPOCHS=50
ENV BATCH_SIZE=64

CMD ["bash", "-c", "python3 tokenizer.py --train && python3 train.py --epochs ${EPOCHS} --batch-size ${BATCH_SIZE} --compile --grad-accum 4"]
