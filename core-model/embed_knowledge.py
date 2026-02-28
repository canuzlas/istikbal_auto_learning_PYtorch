#!/usr/bin/env python3
"""
İstikbal AI — Bilgi Havuzu İndeksleyici
=========================================

knowledge-base/ dizinindeki tüm .txt dosyalarını okuyup
ChromaDB'ye vektör olarak indeksler.

Kullanım:
    python3 embed_knowledge.py
"""

import time
from pathlib import Path

from config import KNOWLEDGE_BASE_DIR
from rag_engine import RAGEngine


def main():
    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║     🧠 İstikbal AI — Bilgi Havuzu İndeksleyici  ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    # Bilgi havuzu dizinini kontrol et
    kb_dir = Path(KNOWLEDGE_BASE_DIR)
    if not kb_dir.exists():
        print(f"❌ Bilgi havuzu dizini bulunamadı: {kb_dir}")
        return

    # .txt dosyalarını bul
    txt_files = list(kb_dir.glob("*.txt"))
    if not txt_files:
        print(f"⚠️  Bilgi havuzunda .txt dosyası bulunamadı: {kb_dir}")
        print("   Önce veri çekme hattını çalıştırın:")
        print("   cd data-pipeline && node index.js")
        return

    print(f"📁 Bilgi havuzu: {kb_dir}")
    print(f"📄 Bulunan dosya sayısı: {len(txt_files)}")
    print()

    # RAG motorunu başlat
    engine = RAGEngine()
    print()

    # Dosyaları indeksle
    start_time = time.perf_counter()
    toplam_parca = 0

    print("📥 İndeksleme başlıyor...")
    for filepath in txt_files:
        try:
            text = filepath.read_text(encoding="utf-8")
            count = engine.add_document(text, source=filepath.stem)
            toplam_parca += count
        except Exception as e:
            print(f"   ❌ Hata ({filepath.name}): {e}")

    elapsed = time.perf_counter() - start_time

    # Sonuç raporu
    print()
    print("═" * 52)
    print(f"  ✅ İndeksleme tamamlandı!")
    print(f"  📄 İşlenen dosya : {len(txt_files)}")
    print(f"  📦 Toplam parça  : {toplam_parca}")
    print(f"  ⏱️  Süre          : {elapsed:.2f} saniye")
    stats = engine.stats()
    print(f"  💾 Veritabanı    : {stats['toplam_parca']} parça")
    print("═" * 52)
    print()


if __name__ == "__main__":
    main()
