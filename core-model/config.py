#!/usr/bin/env python3
"""
İstikbal AI — Merkezi Yapılandırma
===================================

Tüm modüller bu dosyadaki sabitleri kullanır.
Hiçbir 3. parti LLM/SLM kullanılmaz — İstikbal tamamen sıfırdan inşa edilir.
"""

import os
from pathlib import Path

# ─── Dizin Yolları ───────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.parent
KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "knowledge-base"
CHROMA_PERSIST_DIR = KNOWLEDGE_BASE_DIR / ".chroma_db"
CHECKPOINTS_DIR = Path(__file__).parent / "checkpoints"
TOKENIZER_DIR = Path(__file__).parent / "tokenizer_data"

# ─── Cihaz Seçimi ───────────────────────────────────────────────

def get_device():
    """En uygun cihazı otomatik seç: MPS > CUDA > CPU."""
    try:
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"

DEVICE = get_device()

# ─── İstikbal Model Hiperparametreleri ───────────────────────────

MODEL_CONFIG = {
    "vocab_size": 16000,      # BPE tokenizer sözlük boyutu (Türkçe morfoloji için artırıldı)
    "n_embd": 256,            # Embedding boyutu
    "n_head": 8,              # Dikkat başlığı sayısı
    "n_layer": 6,             # Transformer katman sayısı
    "block_size": 256,        # Maksimum bağlam uzunluğu (token)
    "dropout": 0.1,           # Dropout oranı
    "bias": False,            # LayerNorm ve Linear bias
}

# ─── Tokenizer Yapılandırması ────────────────────────────────────

TOKENIZER_CONFIG = {
    "vocab_size": MODEL_CONFIG["vocab_size"],
    "min_frequency": 3,       # Daha temiz sözlük için artırıldı
    "special_tokens": [
        "<|bos|>",    # Başlangıç (Beginning of Sequence)
        "<|son|>",    # Son (End of Sequence)
        "<|ayir|>",   # Ayırıcı (Separator)
        "<|doldur|>", # Dolgu (Padding)
        "<|bilinmeyen|>",  # Bilinmeyen token
    ],
    "model_file": "istikbal_tokenizer.json",
}

# ─── Eğitim Yapılandırması ──────────────────────────────────────

TRAINING_CONFIG = {
    "batch_size": 64,         # Artırıldı (grad accum ile efektif 256)
    "epochs": 50,
    "learning_rate": 3e-4,
    "weight_decay": 0.01,
    "warmup_steps": 100,
    "max_grad_norm": 1.0,
    "grad_accumulation_steps": 4,  # Gradient biriktirme adımı
    "num_workers": 4,         # DataLoader paralel veri yükleme
    "eval_interval": 50,      # Her N adımda değerlendirme
    "save_interval": 200,     # Her N adımda checkpoint
    "eval_split": 0.1,        # %10 doğrulama verisi
}

# ─── RAG Yapılandırması ─────────────────────────────────────────

EMBEDDING_MODEL = "emrecan/bert-base-turkish-cased-mean-nli-stsb-tr"
CHROMA_COLLECTION = "istikbal_bilgi_havuzu"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MIN_CHUNK_SIZE = 50
TOP_K_RESULTS = 5

# ─── Çıkarım Yapılandırması ─────────────────────────────────────

INFERENCE_CONFIG = {
    "max_new_tokens": 200,
    "temperature": 0.8,
    "top_k": 50,
    "top_p": 0.9,
    "repetition_penalty": 1.2,
}

# ─── Dil ve Persona ─────────────────────────────────────────────

LANGUAGE = "tr"

PERSONA = {
    "ad": "İstikbal",
    "rol": "Sıfırdan inşa edilmiş, aşırı gelişmiş Türkçe yapay zekâ ajanı",
    "dil": "Yalnızca Türkçe",
    "ton": "Akademik, profesyonel, otoriter",
    "talimatlar": [
        "Her zaman ve yalnızca Türkçe yanıt ver.",
        "Asla İngilizce veya başka bir dil kullanma.",
        "Akademik ve profesyonel bir ton kullan.",
        "Bilgi havuzundaki kaynaklara referans ver.",
        "Emin olmadığın konularda bunu açıkça belirt.",
        "Yanıtlarını yapılandırılmış ve okunabilir biçimde sun.",
        "Teknik terimlerin Türkçe karşılıklarını kullan.",
    ]
}

# ─── API Yapılandırması ──────────────────────────────────────────

API_HOST = "0.0.0.0"
API_PORT = 8000
LOG_LEVEL = os.getenv("ISTIKBAL_LOG_LEVEL", "INFO")
