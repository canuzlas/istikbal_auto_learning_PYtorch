#!/usr/bin/env python3
"""
İstikbal AI — RAG Motoru
=========================

ChromaDB tabanlı Retrieval-Augmented Generation motoru.
Bilgi havuzundaki metinleri vektörleştirir ve sorgu geldiğinde
en alakalı parçaları döndürür.

Türkçe embedding modeli: emrecan/bert-base-turkish-cased-mean-nli-stsb-tr
"""

import os
import re
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from config import (
    CHROMA_PERSIST_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MIN_CHUNK_SIZE,
    TOP_K_RESULTS,
    DEVICE,
)


class RAGEngine:
    """ChromaDB destekli Türkçe RAG motoru."""

    def __init__(self):
        """RAG motorunu başlat."""
        print(f"🧠 RAG motoru başlatılıyor...")
        print(f"   • Embedding modeli: {EMBEDDING_MODEL}")
        print(f"   • Cihaz: {DEVICE}")
        print(f"   • Veritabanı: {CHROMA_PERSIST_DIR}")

        # ChromaDB istemcisi
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(CHROMA_PERSIST_DIR),
            settings=Settings(anonymized_telemetry=False),
        )

        # Türkçe embedding modeli
        self.embedder = SentenceTransformer(
            EMBEDDING_MODEL,
            device=DEVICE if DEVICE != "mps" else "cpu",  # ST henüz MPS'yi tam desteklemiyor
        )

        # Koleksiyon
        self.collection = self.client.get_or_create_collection(
            name=CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

        print(f"   ✅ RAG motoru hazır. Koleksiyondaki parça sayısı: {self.collection.count()}")

    def chunk_text(self, text: str, source: str = "") -> list[dict]:
        """
        Metni akıllı parçalara böler.

        Args:
            text: Parçalanacak metin
            source: Kaynak dosya adı

        Returns:
            Parça sözlükleri listesi
        """
        # Meta bilgi satırlarını atla (# ile başlayan ilk satırlar)
        lines = text.split("\n")
        content_start = 0
        for i, line in enumerate(lines):
            if line.startswith("#"):
                content_start = i + 1
            else:
                break

        clean_text = "\n".join(lines[content_start:]).strip()

        # Paragraf bazlı bölme
        paragraphs = re.split(r"\n\n+", clean_text)

        chunks = []
        current_chunk = ""
        chunk_id = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Paragraf tek başına bir parça olabilecek kadar büyükse
            if len(current_chunk) + len(para) > CHUNK_SIZE:
                if len(current_chunk) >= MIN_CHUNK_SIZE:
                    chunks.append({
                        "id": f"{source}__parca_{chunk_id}",
                        "text": current_chunk.strip(),
                        "metadata": {
                            "kaynak": source,
                            "parca_no": chunk_id,
                        }
                    })
                    chunk_id += 1

                    # Örtüşme: son cümleleri koru
                    if CHUNK_OVERLAP > 0:
                        overlap_text = current_chunk[-CHUNK_OVERLAP:]
                        current_chunk = overlap_text + " " + para
                    else:
                        current_chunk = para
                else:
                    current_chunk += "\n\n" + para
            else:
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para

        # Son parça
        if len(current_chunk) >= MIN_CHUNK_SIZE:
            chunks.append({
                "id": f"{source}__parca_{chunk_id}",
                "text": current_chunk.strip(),
                "metadata": {
                    "kaynak": source,
                    "parca_no": chunk_id,
                }
            })

        return chunks

    def add_document(self, text: str, source: str = "bilinmeyen"):
        """
        Bir belgeyi parçalayıp bilgi havuzuna ekler.

        Args:
            text: Belge metni
            source: Kaynak adı
        """
        chunks = self.chunk_text(text, source)

        if not chunks:
            print(f"   ⚠️  '{source}' belgesi çok kısa, atlandı.")
            return 0

        ids = [c["id"] for c in chunks]
        texts = [c["text"] for c in chunks]
        metadatas = [c["metadata"] for c in chunks]

        # Embedding oluştur
        embeddings = self.embedder.encode(texts, show_progress_bar=False).tolist()

        # ChromaDB'ye ekle (mevcut ID'leri güncelle)
        self.collection.upsert(
            ids=ids,
            documents=texts,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        print(f"   📄 '{source}': {len(chunks)} parça eklendi.")
        return len(chunks)

    def query(self, question: str, top_k: Optional[int] = None) -> list[dict]:
        """
        Bilgi havuzunda arama yapar.

        Args:
            question: Türkçe soru
            top_k: Döndürülecek sonuç sayısı

        Returns:
            En alakalı parçaların listesi
        """
        k = top_k or TOP_K_RESULTS

        if self.collection.count() == 0:
            return []

        # Sorgu embedding'i oluştur
        query_embedding = self.embedder.encode([question]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        # Sonuçları düzenle
        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append({
                "metin": results["documents"][0][i],
                "kaynak": results["metadatas"][0][i].get("kaynak", "bilinmeyen"),
                "parca_no": results["metadatas"][0][i].get("parca_no", 0),
                "benzerlik": 1 - results["distances"][0][i],  # cosine distance -> similarity
            })

        return formatted

    def get_context(self, question: str, top_k: Optional[int] = None) -> str:
        """
        Soru için bağlam metni oluşturur (prompt'a eklemek için).

        Args:
            question: Türkçe soru

        Returns:
            Biçimlendirilmiş bağlam metni
        """
        results = self.query(question, top_k)

        if not results:
            return "Bilgi havuzunda ilgili bilgi bulunamadı."

        context_parts = []
        for i, r in enumerate(results, 1):
            context_parts.append(
                f"[Kaynak {i}: {r['kaynak']} | Benzerlik: {r['benzerlik']:.2f}]\n{r['metin']}"
            )

        return "\n\n---\n\n".join(context_parts)

    def stats(self) -> dict:
        """Bilgi havuzu istatistikleri."""
        return {
            "toplam_parca": self.collection.count(),
            "koleksiyon": CHROMA_COLLECTION,
            "embedding_modeli": EMBEDDING_MODEL,
            "cihaz": DEVICE,
        }
