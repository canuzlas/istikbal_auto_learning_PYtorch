#!/usr/bin/env python3
"""
İstikbal AI — Türkçe AI Agent
===============================

RAG motoru + İstikbal modeli birleştirilerek
bağlam duyarlı Türkçe yanıtlar üretir.

Tüm yanıtlar YALNIZCA Türkçe'dir.
"""

from config import PERSONA, TOP_K_RESULTS
from inference import IstikbalInference


class IstikbalAgent:
    """Bilgi havuzu destekli Türkçe AI ajanı."""

    def __init__(self, checkpoint_path: str = None, use_rag: bool = True):
        """Agent'ı başlat."""
        print()
        print("╔══════════════════════════════════════════════════╗")
        print("║       🧠 İstikbal AI — Ajan Başlatılıyor        ║")
        print("╚══════════════════════════════════════════════════╝")
        print()

        # RAG motoru (opsiyonel — yalnızca istendiğinde yükle)
        self.rag = None
        self._rag_enabled = use_rag

        if use_rag:
            try:
                from rag_engine import RAGEngine
                self.rag = RAGEngine()
            except Exception as e:
                print(f"   ⚠️ RAG yüklenemedi: {e}")
                print("   💡 RAG olmadan devam ediliyor.")
                self._rag_enabled = False

        # İstikbal çıkarım motoru
        print()
        self.llm = IstikbalInference(checkpoint_path=checkpoint_path)

        print()
        print(f"✅ {PERSONA['ad']} hazır.")
        print(f"   Rol: {PERSONA['rol']}")
        print(f"   Dil: {PERSONA['dil']}")
        print(f"   RAG: {'Aktif' if self._rag_enabled else 'Devre dışı'}")
        print()

    def answer(self, question: str, use_rag: bool = True) -> dict:
        """
        Soruya Türkçe yanıt üret.

        Args:
            question: Kullanıcının sorusu (Türkçe)
            use_rag: Bilgi havuzundan bağlam çek

        Returns:
            dict: {
                "yanit": str,
                "kaynaklar": list,
                "rag_kullanildi": bool,
            }
        """
        sources = []
        context = ""

        # RAG bağlamı
        if use_rag and self.rag and self._rag_enabled:
            try:
                rag_results = self.rag.query(question, top_k=TOP_K_RESULTS)
                if rag_results:
                    context_parts = []
                    for r in rag_results:
                        context_parts.append(r["metin"])
                        sources.append({
                            "kaynak": r["kaynak"],
                            "benzerlik": round(r["benzerlik"], 3),
                        })
                    context = "\n\n".join(context_parts)
            except Exception as e:
                print(f"   ⚠️ RAG sorgu hatası: {e}")

        # Prompt oluştur
        if context:
            prompt = f"Bilgi: {context}\n\nSoru: {question}\n\nYanıt:"
        else:
            prompt = f"Soru: {question}\n\nYanıt:"

        # Metin üret
        response = self.llm.generate(prompt)

        # Prompt'u yanıttan kaldır (tekrar edebilir)
        if response.startswith(prompt):
            response = response[len(prompt):].strip()

        return {
            "yanit": response,
            "kaynaklar": sources,
            "rag_kullanildi": bool(context),
        }

    def get_status(self) -> dict:
        """Sistem durumunu döndür."""
        model_params = self.llm.model.count_parameters()

        status = {
            "agent": PERSONA["ad"],
            "rol": PERSONA["rol"],
            "dil": PERSONA["dil"],
            "model": {
                "parametreler": f"{model_params['toplam']:,}",
                "boyut_mb": f"{model_params['toplam_mb']:.2f} MB",
                "cihaz": str(self.llm.device),
            },
            "bilgi_havuzu": {
                "toplam_parca": 0,
                "koleksiyon": "yok",
            },
        }

        if self.rag and self._rag_enabled:
            try:
                rag_stats = self.rag.stats()
                status["bilgi_havuzu"] = {
                    "toplam_parca": rag_stats["toplam_parca"],
                    "koleksiyon": rag_stats["koleksiyon"],
                }
            except:
                pass

        return status
