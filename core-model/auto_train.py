#!/usr/bin/env python3
"""
İstikbal AI — Otomatik Eğitim Scripti
========================================

Daemon tarafından tetiklenir veya bağımsız çalıştırılır.
Yeterli yeni veri biriktiğinde:
  1. Tokenizer'ı yeniden eğitir
  2. Modeli son checkpoint'tan devam ettirerek eğitir
  3. Eğitim loglarını kaydeder

Kullanım:
    python3 auto_train.py               # Otomatik kontrol + eğitim
    python3 auto_train.py --force       # Zorla eğit (veri kontrolü atla)
"""

import argparse
import sys
import time
from pathlib import Path

# Config ve diğer modüller
from config import (
    KNOWLEDGE_BASE_DIR, CHECKPOINTS_DIR, TOKENIZER_DIR,
    MODEL_CONFIG, TRAINING_CONFIG,
)


def count_knowledge_files():
    """Bilgi havuzundaki dosya ve toplam boyutu say."""
    kb_dir = Path(KNOWLEDGE_BASE_DIR)
    if not kb_dir.exists():
        return 0, 0

    files = list(kb_dir.glob("*.txt"))
    total_size = sum(f.stat().st_size for f in files)
    return len(files), total_size


def auto_train(force=False):
    """Otomatik eğitim pipeline'ı."""
    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║     🧠 İstikbal AI — Otomatik Eğitim            ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    # Bilgi havuzu durumu
    file_count, total_bytes = count_knowledge_files()
    total_kb = total_bytes / 1024

    print(f"📁 Bilgi havuzu: {file_count} dosya ({total_kb:.1f} KB)")

    if file_count == 0:
        print("❌ Bilgi havuzunda dosya yok! Önce veri toplayın.")
        return False

    if not force and total_kb < 10:
        print("⏸️  Yeterli veri yok (min: 10 KB). --force ile zorlayabilirsiniz.")
        return False

    # ─── Adım 1: Tokenizer Eğitimi ───────────────────────────
    print()
    print("═" * 52)
    print("  📌 Adım 1/2: Tokenizer yeniden eğitiliyor...")
    print("═" * 52)
    print()

    from tokenizer import IstikbalTokenizer
    tok = IstikbalTokenizer()
    success = tok.train()

    if not success:
        print("❌ Tokenizer eğitimi başarısız!")
        return False

    # ─── Adım 2: Model Eğitimi ───────────────────────────────
    print()
    print("═" * 52)
    print("  📌 Adım 2/2: Model eğitimi başlıyor...")
    print("═" * 52)
    print()

    import torch
    from config import DEVICE
    from model import IstikbalModel
    from train import TurkceMetinDataset, load_training_data, evaluate, save_checkpoint
    from torch.utils.data import DataLoader
    import math

    device = torch.device(DEVICE)
    print(f"🖥️  Cihaz: {device}")

    # Tokenizer'ı yeniden yükle
    tok = IstikbalTokenizer()
    tok.load()
    actual_vocab = tok.get_vocab_size()

    # Config güncelle
    config = MODEL_CONFIG.copy()
    config["vocab_size"] = actual_vocab

    # Veri yükle
    all_tokens = load_training_data(tok)
    split_idx = int(len(all_tokens) * (1 - TRAINING_CONFIG["eval_split"]))
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]

    block_size = config["block_size"]
    batch_size = TRAINING_CONFIG["batch_size"]

    train_dataset = TurkceMetinDataset(train_tokens, block_size)
    val_dataset = TurkceMetinDataset(val_tokens, block_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=True)

    # Model oluştur
    model = IstikbalModel(config)

    # Son checkpoint'tan devam etmeyi dene
    ckpt_path = CHECKPOINTS_DIR / "istikbal-son.pt"
    start_epoch = 0

    if ckpt_path.exists():
        try:
            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
            old_config = checkpoint.get("config", {})
            # Sözlük boyutu değiştiyse yeni modelden başla
            if old_config.get("vocab_size") == config["vocab_size"]:
                model.load_state_dict(checkpoint["model"])
                start_epoch = checkpoint.get("epoch", 0) + 1
                print(f"📂 Checkpoint yüklendi, epoch {start_epoch}'dan devam")
            else:
                print("🔄 Sözlük boyutu değişti, sıfırdan eğitim")
        except Exception as e:
            print(f"⚠️  Checkpoint yüklenemedi: {e}, sıfırdan eğitim")

    model = model.to(device)

    # Auto-train için epoch sayısı
    epochs = 20
    total_epochs = start_epoch + epochs

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=len(train_loader) * epochs
    )

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    print(f"\n🏋️ Eğitim: {epochs} epoch, {len(train_loader)} batch/epoch")
    print()

    for epoch in range(start_epoch, total_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_start = time.perf_counter()

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAINING_CONFIG["max_grad_norm"])
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / max(len(train_loader), 1)
        val_loss = evaluate(model, val_loader, device)
        elapsed = time.perf_counter() - epoch_start

        ppl = math.exp(min(avg_loss, 20))
        val_ppl = math.exp(min(val_loss, 20))

        print(f"  Epoch {epoch+1:3d}/{total_epochs} │ "
              f"Kayıp: {avg_loss:.4f} │ PPL: {ppl:.1f} │ "
              f"Val: {val_loss:.4f} │ {elapsed:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, config,
                          CHECKPOINTS_DIR / "istikbal-en-iyi.pt")

    # Son checkpoint
    save_checkpoint(model, optimizer, total_epochs - 1, val_loss, config,
                   CHECKPOINTS_DIR / "istikbal-son.pt")

    print()
    print("═" * 52)
    print(f"  ✅ Otomatik eğitim tamamlandı!")
    print(f"  📊 En iyi val kaybı: {best_val_loss:.4f}")
    print(f"  📁 Eğitim verisi: {file_count} dosya, {total_kb:.1f} KB")
    print(f"  📊 Toplam token: {len(all_tokens)}")
    print("═" * 52)
    print()

    return True


def main():
    parser = argparse.ArgumentParser(description="İstikbal AI — Otomatik Eğitim")
    parser.add_argument("--force", action="store_true", help="Veri kontrolünü atla, zorla eğit")
    args = parser.parse_args()

    success = auto_train(force=args.force)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
