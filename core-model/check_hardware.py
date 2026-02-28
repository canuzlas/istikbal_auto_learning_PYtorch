#!/usr/bin/env python3
"""
İstikbal AI — Donanım Kontrol Scripti
======================================

Apple Silicon MPS (Metal Performance Shaders) desteğini kontrol eder.
GPU hızlandırmasının kullanılabilir olduğunu doğrular ve basit bir
tensor işlemi ile performans testi yapar.

Kullanım:
    python3 check_hardware.py
"""

import sys
import platform
import time


def print_header():
    """Başlık yazdır."""
    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║        🧠 İstikbal AI — Donanım Kontrolü        ║")
    print("║        Apple Silicon MPS Doğrulama v1.0          ║")
    print("╚══════════════════════════════════════════════════╝")
    print()


def check_system_info():
    """Sistem bilgilerini göster."""
    print("📋 Sistem Bilgileri:")
    print(f"   • Platform      : {platform.platform()}")
    print(f"   • İşlemci       : {platform.processor() or platform.machine()}")
    print(f"   • Mimari        : {platform.machine()}")
    print(f"   • Python Sürümü : {sys.version.split()[0]}")
    print()


def check_pytorch():
    """PyTorch kurulumunu ve MPS desteğini kontrol et."""
    try:
        import torch
    except ImportError:
        print("❌ PyTorch kurulu değil!")
        print("   Kurulum: pip install torch torchvision torchaudio")
        return False

    print(f"📦 PyTorch Sürümü  : {torch.__version__}")
    print()

    # --- MPS Kontrolü ---
    print("🔍 MPS (Metal Performance Shaders) Kontrolü:")

    mps_built = torch.backends.mps.is_built()
    print(f"   • MPS Derlenmiş (built)    : {'✅ Evet' if mps_built else '❌ Hayır'}")

    if not mps_built:
        print()
        print("   ⚠️  PyTorch, MPS desteği olmadan derlenmiş.")
        print("   → Apple Silicon için optimize PyTorch kurun:")
        print("     pip install --upgrade torch torchvision torchaudio")
        return False

    mps_available = torch.backends.mps.is_available()
    print(f"   • MPS Kullanılabilir        : {'✅ Evet' if mps_available else '❌ Hayır'}")

    if not mps_available:
        print()
        print("   ⚠️  MPS derlenmiş ama kullanılamıyor.")
        print("   → macOS 12.3+ gereklidir.")
        return False

    print()
    print("🚀 MPS Performans Testi:")

    # Basit tensor işlemi ile MPS doğrulama
    device = torch.device("mps")
    print(f"   • Cihaz: {device}")

    # Küçük matris çarpımı
    size = 1024
    print(f"   • Test : {size}x{size} matris çarpımı...")

    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # Isınma (ilk çalıştırma yavaş olabilir)
    _ = torch.mm(a, b)
    torch.mps.synchronize()

    # Gerçek ölçüm
    start = time.perf_counter()
    iterations = 10
    for _ in range(iterations):
        c = torch.mm(a, b)
    torch.mps.synchronize()
    elapsed = time.perf_counter() - start

    avg_ms = (elapsed / iterations) * 1000
    print(f"   • Sonuç: {iterations} iterasyon, ortalama {avg_ms:.2f} ms/iterasyon")
    print(f"   • Çıktı tensor boyutu: {c.shape}")
    print(f"   • Çıktı cihazı: {c.device}")

    print()
    print("✅ Apple Silicon MPS başarıyla doğrulandı!")
    print("   GPU hızlandırması kullanıma hazır.")

    return True


def check_additional_packages():
    """Ek paketlerin kurulumunu kontrol et."""
    print()
    print("📦 Ek Paket Kontrolü:")

    packages = {
        "transformers": "Hugging Face Transformers",
        "accelerate": "Accelerate (HF)",
        "chromadb": "ChromaDB (Vektör DB)",
        "langchain": "LangChain (Orkestrasyon)",
        "sentence_transformers": "Sentence Transformers",
    }

    all_ok = True
    for module, name in packages.items():
        try:
            __import__(module)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ⬜ {name} (henüz kurulmamış)")
            all_ok = False

    return all_ok


def main():
    print_header()
    check_system_info()

    mps_ok = check_pytorch()
    check_additional_packages()

    print()
    if mps_ok:
        print("═" * 52)
        print("  🎉 Sonuç: Sistem İstikbal AI için hazır!")
        print("═" * 52)
    else:
        print("═" * 52)
        print("  ⚠️  Sonuç: MPS kullanılamıyor, CPU ile devam edilebilir.")
        print("═" * 52)
    print()


if __name__ == "__main__":
    main()
