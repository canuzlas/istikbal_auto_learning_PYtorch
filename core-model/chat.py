#!/usr/bin/env python3
"""
İstikbal AI — Terminal Sohbet Arayüzü
========================================

İstikbal ile Türkçe sohbet edin.
RAG destekli bağlam duyarlı yanıtlar.

Kullanım:
    python3 chat.py             # Hızlı başlatma
    python3 chat.py --rag       # RAG destekli (ChromaDB + BERT gerektirir)
"""

import argparse
import sys

from agent import IstikbalAgent
from config import PERSONA


# ANSI renk kodları
class Renk:
    MAVI = "\033[94m"
    YESIL = "\033[92m"
    SARI = "\033[93m"
    KIRMIZI = "\033[91m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    SIFIRLA = "\033[0m"
    CAMGOBEGI = "\033[96m"


def print_banner():
    """Başlık göster."""
    print()
    print(f"{Renk.CAMGOBEGI}{Renk.BOLD}")
    print("  ╔══════════════════════════════════════════════════╗")
    print("  ║                                                  ║")
    print("  ║          🧠 İ S T İ K B A L   A I               ║")
    print("  ║                                                  ║")
    print("  ║     Sıfırdan İnşa Edilmiş Türkçe Yapay Zekâ     ║")
    print("  ║                                                  ║")
    print("  ╚══════════════════════════════════════════════════╝")
    print(f"{Renk.SIFIRLA}")
    print(f"  {Renk.DIM}Komutlar: /durum  /temizle  /cikis{Renk.SIFIRLA}")
    print(f"  {Renk.DIM}Çıkmak için: /cikis veya Ctrl+C{Renk.SIFIRLA}")
    print()


def print_response(result: dict):
    """Yanıtı biçimlendirilmiş olarak göster."""
    print()
    print(f"  {Renk.YESIL}{Renk.BOLD}İstikbal:{Renk.SIFIRLA}")
    print()

    # Yanıt
    lines = result["yanit"].split("\n")
    for line in lines:
        print(f"  {line}")

    # Kaynaklar
    if result["kaynaklar"]:
        print()
        print(f"  {Renk.DIM}📚 Kaynaklar:{Renk.SIFIRLA}")
        for src in result["kaynaklar"]:
            benzerlik = src["benzerlik"]
            bar = "█" * int(benzerlik * 10) + "░" * (10 - int(benzerlik * 10))
            print(f"  {Renk.DIM}   [{bar}] {benzerlik:.1%} — {src['kaynak']}{Renk.SIFIRLA}")

    print()


def print_status(status: dict):
    """Sistem durumunu göster."""
    print()
    print(f"  {Renk.CAMGOBEGI}{Renk.BOLD}📊 Sistem Durumu:{Renk.SIFIRLA}")
    print(f"  ├─ Agent      : {status['agent']}")
    print(f"  ├─ Rol        : {status['rol']}")
    print(f"  ├─ Dil        : {status['dil']}")
    print(f"  ├─ Model")
    print(f"  │  ├─ Parametre: {status['model']['parametreler']}")
    print(f"  │  ├─ Boyut    : {status['model']['boyut_mb']}")
    print(f"  │  └─ Cihaz    : {status['model']['cihaz']}")
    print(f"  └─ Bilgi Havuzu")
    print(f"     ├─ Parça    : {status['bilgi_havuzu']['toplam_parca']}")
    print(f"     └─ Koleksiyon: {status['bilgi_havuzu']['koleksiyon']}")
    print()


def main():
    parser = argparse.ArgumentParser(description="İstikbal AI — Sohbet")
    parser.add_argument("--rag", action="store_true", help="RAG motorunu etkinleştir (ChromaDB + BERT gerektirir)")
    args = parser.parse_args()

    use_rag = args.rag

    print_banner()

    try:
        agent = IstikbalAgent(use_rag=use_rag)
    except FileNotFoundError as e:
        print(f"  {Renk.KIRMIZI}❌ {e}{Renk.SIFIRLA}")
        print(f"  {Renk.SARI}Önce modeli eğitin: python3 train.py{Renk.SIFIRLA}")
        sys.exit(1)

    print(f"  {Renk.DIM}{'RAG aktif' if use_rag else 'RAG devre dışı'}{Renk.SIFIRLA}")
    print()

    while True:
        try:
            # Kullanıcı girdisi
            user_input = input(f"  {Renk.MAVI}{Renk.BOLD}Sen:{Renk.SIFIRLA} ").strip()

            if not user_input:
                continue

            # Komutlar
            if user_input.lower() == "/cikis":
                print(f"\n  {Renk.DIM}Görüşmek üzere! 👋{Renk.SIFIRLA}\n")
                break
            elif user_input.lower() == "/durum":
                status = agent.get_status()
                print_status(status)
                continue
            elif user_input.lower() == "/temizle":
                print("\033[2J\033[H")  # Terminal temizle
                print_banner()
                continue

            # Yanıt üret
            print(f"  {Renk.DIM}⏳ Düşünüyorum...{Renk.SIFIRLA}", end="", flush=True)
            result = agent.answer(user_input, use_rag=use_rag)
            print("\r" + " " * 30 + "\r", end="")  # Bekleniyor mesajını sil

            print_response(result)

        except KeyboardInterrupt:
            print(f"\n\n  {Renk.DIM}Görüşmek üzere! 👋{Renk.SIFIRLA}\n")
            break
        except Exception as e:
            print(f"\n  {Renk.KIRMIZI}❌ Hata: {e}{Renk.SIFIRLA}\n")


if __name__ == "__main__":
    main()
