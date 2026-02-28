#!/usr/bin/env python3
"""
İstikbal AI — Çıkarım (Inference) Motoru
==========================================

Eğitilmiş İstikbal modeliyle Türkçe metin üretir.
RAG bağlamını kullanarak soruları yanıtlar.

Kullanım:
    python3 inference.py --prompt "Yapay zekâ"
    python3 inference.py --prompt "Makine öğrenmesi nedir?" --max-tokens 300
"""

import argparse
import sys

import torch

from config import DEVICE, CHECKPOINTS_DIR, MODEL_CONFIG, INFERENCE_CONFIG
from tokenizer import IstikbalTokenizer
from model import IstikbalModel


class IstikbalInference:
    """İstikbal modeli ile Türkçe metin üretimi."""

    def __init__(self, checkpoint_path: str = None):
        """
        Çıkarım motorunu başlat.

        Args:
            checkpoint_path: Model checkpoint dosya yolu (None = en iyi model)
        """
        self.device = torch.device(DEVICE)

        # Tokenizer
        print("🔤 Tokenizer yükleniyor...")
        self.tokenizer = IstikbalTokenizer()
        self.tokenizer.load()

        # Model
        # en iyi checkpoint yoksa son checkpoint'u dene
        if checkpoint_path:
            ckpt_path = checkpoint_path
        else:
            best = CHECKPOINTS_DIR / "istikbal-en-iyi.pt"
            last = CHECKPOINTS_DIR / "istikbal-son.pt"
            ckpt_path = str(best if best.exists() else last)

        print(f"🧠 Model yükleniyor: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)

        config = checkpoint.get("config", MODEL_CONFIG)
        # Tokenizer'ın gerçek sözlük boyutunu kullan
        config["vocab_size"] = self.tokenizer.get_vocab_size()

        self.model = IstikbalModel(config)
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device)
        self.model.eval()

        epoch = checkpoint.get("epoch", "?")
        val_loss = checkpoint.get("val_loss", "?")
        print(f"   ✅ Model yüklendi (epoch: {epoch}, val_loss: {val_loss})")
        print(f"   🖥️  Cihaz: {self.device}")

        # Özel token ID'leri
        self.bos_id = self.tokenizer.tokenizer.token_to_id("<|bos|>")
        self.eos_id = self.tokenizer.tokenizer.token_to_id("<|son|>")

    def generate(self, prompt: str, max_new_tokens: int = None,
                 temperature: float = None, top_k: int = None,
                 top_p: float = None) -> str:
        """
        Verilen prompt'tan Türkçe metin üret.

        Args:
            prompt: Başlangıç metni
            max_new_tokens: Üretilecek maksimum token sayısı
            temperature: Sıcaklık
            top_k: Top-K sampling
            top_p: Nucleus sampling

        Returns:
            Üretilen metin
        """
        # Varsayılan değerler
        max_new_tokens = max_new_tokens or INFERENCE_CONFIG["max_new_tokens"]
        temperature = temperature or INFERENCE_CONFIG["temperature"]
        top_k = top_k or INFERENCE_CONFIG["top_k"]
        top_p = top_p or INFERENCE_CONFIG["top_p"]

        # Prompt'u tokenize et
        input_ids = self.tokenizer.encode(prompt)
        idx = torch.tensor([input_ids], dtype=torch.long, device=self.device)

        # Metin üret
        with torch.no_grad():
            output_ids = self.model.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=INFERENCE_CONFIG["repetition_penalty"],
                eos_token_id=self.eos_id,
            )

        # Token'ları metne dönüştür
        generated_ids = output_ids[0].tolist()
        text = self.tokenizer.decode(generated_ids)

        # Özel tokenleri temizle
        for special in ["<|bos|>", "<|son|>", "<|ayir|>", "<|doldur|>", "<|bilinmeyen|>"]:
            text = text.replace(special, "")

        return text.strip()


def main():
    parser = argparse.ArgumentParser(description="İstikbal AI — Metin Üretimi")
    parser.add_argument("--prompt", type=str, required=True, help="Başlangıç metni")
    parser.add_argument("--max-tokens", type=int, default=None, help="Maksimum token sayısı")
    parser.add_argument("--temperature", type=float, default=None, help="Sıcaklık (0.1-2.0)")
    parser.add_argument("--top-k", type=int, default=None, help="Top-K sampling")
    parser.add_argument("--top-p", type=float, default=None, help="Nucleus sampling")
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint dosyası")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║       🧠 İstikbal AI — Metin Üretimi            ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    engine = IstikbalInference(checkpoint_path=args.checkpoint)

    print()
    print(f"📝 Prompt: {args.prompt}")
    print(f"⚙️  Ayarlar: max_tokens={args.max_tokens or INFERENCE_CONFIG['max_new_tokens']}, "
          f"temp={args.temperature or INFERENCE_CONFIG['temperature']}")
    print()
    print("─" * 52)

    result = engine.generate(
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
    )

    print(result)
    print("─" * 52)
    print()


if __name__ == "__main__":
    main()
