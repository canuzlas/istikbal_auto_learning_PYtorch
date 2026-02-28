#!/usr/bin/env python3
"""
İstikbal AI — FastAPI Orkestratör Sunucusu
=============================================

Tüm modülleri REST API üzerinden erişilebilir kılar.
Tüm endpoint'ler ve yanıtlar YALNIZCA Türkçe'dir.

Kullanım:
    python3 server.py
    # veya
    uvicorn server:app --host 0.0.0.0 --port 8000 --reload
"""

import sys
import os
from pathlib import Path

# Core model dizinini ekle
sys.path.insert(0, str(Path(__file__).parent.parent / "core-model"))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from config import API_HOST, API_PORT, PERSONA
from agent import IstikbalAgent

# ─── FastAPI ─────────────────────────────────────────────────────

app = FastAPI(
    title="İstikbal AI",
    description="Sıfırdan inşa edilmiş Türkçe yapay zekâ ajanı API'si",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Agent (lazy loading)
_agent: Optional[IstikbalAgent] = None


def get_agent() -> IstikbalAgent:
    """Agent'ı lazy olarak başlat."""
    global _agent
    if _agent is None:
        _agent = IstikbalAgent()
    return _agent


# ─── İstek/Yanıt Modelleri ──────────────────────────────────────

class SoruIstegi(BaseModel):
    """Soru isteği."""
    soru: str
    rag_kullan: bool = True

class SoruYaniti(BaseModel):
    """Soru yanıtı."""
    yanit: str
    kaynaklar: list
    rag_kullanildi: bool

class BilgiEkleIstegi(BaseModel):
    """Bilgi ekleme isteği."""
    metin: str
    kaynak: str = "api_girisi"

class DurumYaniti(BaseModel):
    """Sistem durumu yanıtı."""
    agent: str
    rol: str
    dil: str
    model: dict
    bilgi_havuzu: dict


# ─── Endpoint'ler ────────────────────────────────────────────────

@app.get("/")
async def ana_sayfa():
    """API karşılama mesajı."""
    return {
        "mesaj": f"🧠 {PERSONA['ad']} API'sine hoş geldiniz!",
        "durum": "aktif",
        "surum": "1.0.0",
        "endpointler": {
            "soru_sor": "POST /soru",
            "bilgi_ekle": "POST /bilgi-ekle",
            "durum": "GET /durum",
        }
    }


@app.post("/soru", response_model=SoruYaniti)
async def soru_sor(istek: SoruIstegi):
    """
    Soruya Türkçe yanıt üret.

    - RAG ile bilgi havuzundan bağlam çeker.
    - İstikbal modeli ile yanıt üretir.
    """
    if not istek.soru.strip():
        raise HTTPException(status_code=400, detail="Soru boş olamaz.")

    try:
        agent = get_agent()
        result = agent.answer(istek.soru, use_rag=istek.rag_kullan)
        return SoruYaniti(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Yanıt üretilirken hata: {str(e)}")


@app.post("/bilgi-ekle")
async def bilgi_ekle(istek: BilgiEkleIstegi):
    """Bilgi havuzuna yeni metin ekle."""
    if not istek.metin.strip():
        raise HTTPException(status_code=400, detail="Metin boş olamaz.")

    try:
        agent = get_agent()
        count = agent.rag.add_document(istek.metin, source=istek.kaynak)
        return {
            "mesaj": "Bilgi başarıyla eklendi.",
            "eklenen_parca": count,
            "kaynak": istek.kaynak,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Bilgi eklenirken hata: {str(e)}")


@app.get("/durum", response_model=DurumYaniti)
async def sistem_durumu():
    """Sistem durumunu döndür."""
    try:
        agent = get_agent()
        return DurumYaniti(**agent.get_status())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Durum sorgulanırken hata: {str(e)}")


# ─── Çalıştırma ─────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║       🧠 İstikbal AI — API Sunucusu             ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    uvicorn.run(
        "server:app",
        host=API_HOST,
        port=API_PORT,
        reload=False,
        log_level="info",
    )
