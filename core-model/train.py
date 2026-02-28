#!/usr/bin/env python3
"""
İstikbal AI — Optimize Edilmiş Eğitim Pipeline'ı
===================================================

Bilgi havuzundaki Türkçe metinlerden İstikbal modelini eğitir.

Optimizasyonlar:
  - Mixed Precision (AMP) — float16 ile hızlı eğitim
  - Gradient Accumulation — küçük batch'leri biriktirme
  - DataLoader optimizasyonları — çoklu worker, pin_memory
  - torch.compile() desteği — PyTorch 2.x kernel fusion
  - Warmup + Cosine Annealing scheduler

Kullanım:
    python3 train.py                        # Varsayılan ayarlarla
    python3 train.py --epochs 100           # 100 epoch
    python3 train.py --batch-size 16        # Batch boyutu 16
    python3 train.py --resume               # Son checkpoint'tan devam et
    python3 train.py --compile              # torch.compile() ile hızlandır
    python3 train.py --grad-accum 8         # Gradient accumulation adımı
"""

import argparse
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from config import (
    DEVICE, KNOWLEDGE_BASE_DIR, CHECKPOINTS_DIR,
    MODEL_CONFIG, TRAINING_CONFIG,
)
from tokenizer import IstikbalTokenizer
from model import IstikbalModel


class TurkceMetinDataset(Dataset):
    """Türkçe metin veri seti — tokenize edilmiş diziler."""

    def __init__(self, token_ids: list[int], block_size: int):
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self):
        return max(0, len(self.data) - self.block_size - 1)

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


def load_training_data(tokenizer: IstikbalTokenizer) -> list[int]:
    """Bilgi havuzundaki tüm metinleri temizle ve tokenize et."""
    kb_dir = Path(KNOWLEDGE_BASE_DIR)
    txt_files = list(kb_dir.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(
            f"Eğitim verisi bulunamadı: {kb_dir}\n"
            "Önce: cd data-pipeline && node index.js"
        )

    all_tokens = []
    print(f"📚 Eğitim verisi yükleniyor ({len(txt_files)} dosya)...")

    for filepath in txt_files:
        text = filepath.read_text(encoding="utf-8", errors="ignore")
        # Türkçe olmayan karakterleri temizle
        text = IstikbalTokenizer.clean_for_training(text)
        if len(text) < 50:
            continue
        tokens = tokenizer.encode(text)
        all_tokens.extend(tokens)
        print(f"   📄 {filepath.name}: {len(tokens)} token")

    print(f"   📊 Toplam: {len(all_tokens)} token")
    return all_tokens


def get_lr_scheduler(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1):
    """Warmup + Cosine Annealing scheduler."""

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            # Doğrusal warmup
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine annealing
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(min_lr_ratio, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(args):
    """Ana eğitim döngüsü — optimize edilmiş."""
    print()
    print("╔══════════════════════════════════════════════════╗")
    print("║       🧠 İstikbal AI — Optimize Eğitim          ║")
    print("║       Mixed Precision + Grad Accumulation        ║")
    print("╚══════════════════════════════════════════════════╝")
    print()

    # ─── Cihaz ────────────────────────────────────────────────
    device = torch.device(DEVICE)
    is_cuda = device.type == "cuda"
    is_mps = device.type == "mps"
    print(f"🖥️  Cihaz: {device}")

    # AMP (Automatic Mixed Precision) ayarları
    # MPS: autocast destekler ama GradScaler desteklemez
    # CUDA: her ikisi de destekler
    # CPU: autocast sınırlı, GradScaler yok
    use_amp = is_cuda or is_mps
    amp_dtype = torch.float16 if is_cuda else torch.bfloat16 if is_mps else torch.float32

    if use_amp:
        print(f"⚡ Mixed Precision: AÇIK ({amp_dtype})")
    else:
        print("⚡ Mixed Precision: KAPALI (CPU)")

    # GradScaler sadece CUDA'da
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

    # ─── Tokenizer ────────────────────────────────────────────
    print()
    print("🔤 Tokenizer yükleniyor...")
    tokenizer = IstikbalTokenizer()
    tokenizer.load()
    actual_vocab = tokenizer.get_vocab_size()
    print(f"   Sözlük boyutu: {actual_vocab}")

    # Config'i tokenizer'a göre güncelle
    config = MODEL_CONFIG.copy()
    config["vocab_size"] = actual_vocab

    # ─── Veri ─────────────────────────────────────────────────
    print()
    all_tokens = load_training_data(tokenizer)

    # Eğitim / doğrulama bölmesi
    split_idx = int(len(all_tokens) * (1 - TRAINING_CONFIG["eval_split"]))
    train_tokens = all_tokens[:split_idx]
    val_tokens = all_tokens[split_idx:]

    print(f"   🏋️ Eğitim  : {len(train_tokens)} token")
    print(f"   📋 Doğrulama: {len(val_tokens)} token")

    block_size = config["block_size"]
    batch_size = args.batch_size or TRAINING_CONFIG["batch_size"]
    grad_accum_steps = args.grad_accum or TRAINING_CONFIG.get("grad_accumulation_steps", 1)
    num_workers = TRAINING_CONFIG.get("num_workers", 0)

    train_dataset = TurkceMetinDataset(train_tokens, block_size)
    val_dataset = TurkceMetinDataset(val_tokens, block_size)

    # DataLoader optimizasyonları
    loader_kwargs = {
        "batch_size": batch_size,
        "drop_last": True,
    }
    if num_workers > 0:
        loader_kwargs["num_workers"] = num_workers
        loader_kwargs["persistent_workers"] = True
    if is_cuda:
        loader_kwargs["pin_memory"] = True

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    # ─── Model ────────────────────────────────────────────────
    print()
    model = IstikbalModel(config)
    model = model.to(device)

    param_info = model.count_parameters()
    print(f"   Parametreler: {param_info['toplam']:,} ({param_info['toplam_mb']:.2f} MB)")

    # torch.compile() desteği
    if args.compile and hasattr(torch, "compile"):
        print("🔧 torch.compile() ile model derleniyor...")
        model = torch.compile(model)
        print("   ✅ Model derlendi (ilk epoch yavaş olabilir)")

    # ─── Optimizer ────────────────────────────────────────────
    lr = args.lr or TRAINING_CONFIG["learning_rate"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=TRAINING_CONFIG["weight_decay"],
        betas=(0.9, 0.95),
    )

    # Warmup + Cosine Annealing
    epochs = args.epochs or TRAINING_CONFIG["epochs"]
    total_steps = len(train_loader) * epochs // grad_accum_steps
    warmup_steps = TRAINING_CONFIG.get("warmup_steps", 100)
    scheduler = get_lr_scheduler(optimizer, warmup_steps, total_steps)

    # ─── Checkpoint yükleme ───────────────────────────────────
    start_epoch = 0
    best_val_loss = float("inf")

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.resume:
        ckpt_path = CHECKPOINTS_DIR / "istikbal-son.pt"
        if ckpt_path.exists():
            print(f"\n📂 Checkpoint yükleniyor: {ckpt_path}")
            checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            start_epoch = checkpoint.get("epoch", 0) + 1
            best_val_loss = checkpoint.get("val_loss", float("inf"))
            print(f"   ✅ Epoch {start_epoch}'dan devam ediliyor")
        else:
            print("   ⚠️ Checkpoint bulunamadı, sıfırdan başlanıyor.")

    # ─── Eğitim Döngüsü ──────────────────────────────────────
    effective_batch = batch_size * grad_accum_steps
    print()
    print(f"🏋️ Eğitim başlıyor:")
    print(f"   • Epoch       : {epochs}")
    print(f"   • Batch boyutu: {batch_size} (efektif: {effective_batch})")
    print(f"   • Grad accum  : {grad_accum_steps} adım")
    print(f"   • Öğrenme hızı: {lr}")
    print(f"   • Blok boyutu : {block_size}")
    print(f"   • Warmup      : {warmup_steps} adım")
    print(f"   • AMP         : {'Açık' if use_amp else 'Kapalı'}")
    print(f"   • Workers     : {num_workers}")
    print()

    global_step = 0

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0.0
        epoch_tokens = 0
        epoch_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        num_batches = len(train_loader)
        for batch_idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            # Mixed precision ileri geçiş
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                logits, loss = model(x, y)
                # Gradient accumulation: kaybı adım sayısına böl
                loss = loss / grad_accum_steps

            # Geri yayılım (AMP scaler ile)
            scaler.scale(loss).backward()

            # Gradient accumulation adımı tamamlandı mı?
            if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == num_batches:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), TRAINING_CONFIG["max_grad_norm"]
                )
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            epoch_loss += loss.item() * grad_accum_steps  # Orijinal kayıp
            epoch_tokens += x.numel()

            # Batch ilerleme (her 50 batch'te bir)
            if (batch_idx + 1) % 50 == 0:
                batch_loss = loss.item() * grad_accum_steps
                current_lr = scheduler.get_last_lr()[0]
                print(
                    f"    [{batch_idx+1:4d}/{num_batches}] "
                    f"kayıp: {batch_loss:.4f} | lr: {current_lr:.2e}",
                    end="\r",
                )

        # Epoch istatistikleri
        avg_loss = epoch_loss / max(num_batches, 1)
        perplexity = math.exp(min(avg_loss, 20))  # Overflow koruması
        elapsed = time.perf_counter() - epoch_start
        tok_per_sec = epoch_tokens / elapsed if elapsed > 0 else 0

        # Doğrulama
        val_loss = evaluate(model, val_loader, device, use_amp, amp_dtype)
        val_ppl = math.exp(min(val_loss, 20))

        current_lr = scheduler.get_last_lr()[0]
        print(
            f"  Epoch {epoch+1:3d}/{epochs} │ "
            f"Kayıp: {avg_loss:.4f} │ PPL: {perplexity:.1f} │ "
            f"Val Kayıp: {val_loss:.4f} │ Val PPL: {val_ppl:.1f} │ "
            f"{tok_per_sec:.0f} tok/s │ lr: {current_lr:.2e} │ {elapsed:.1f}s"
        )

        # En iyi modeli kaydet
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, optimizer, epoch, val_loss, config,
                          CHECKPOINTS_DIR / "istikbal-en-iyi.pt")
            print(f"  💾 En iyi model kaydedildi (val_loss: {val_loss:.4f})")

        # Periyodik checkpoint
        if (epoch + 1) % 10 == 0:
            save_checkpoint(model, optimizer, epoch, val_loss, config,
                          CHECKPOINTS_DIR / "istikbal-son.pt")

    # ─── Son kayıt ────────────────────────────────────────────
    save_checkpoint(model, optimizer, epochs - 1, val_loss, config,
                   CHECKPOINTS_DIR / "istikbal-son.pt")

    print()
    print("═" * 52)
    print(f"  ✅ Eğitim tamamlandı!")
    print(f"  📊 En iyi doğrulama kaybı: {best_val_loss:.4f}")
    print(f"  💾 Checkpoint: {CHECKPOINTS_DIR}")
    print("═" * 52)
    print()


@torch.no_grad()
def evaluate(model, val_loader, device, use_amp=False, amp_dtype=torch.float32) -> float:
    """Doğrulama seti üzerinde kayıp hesapla."""
    model.eval()
    total_loss = 0.0
    count = 0

    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            _, loss = model(x, y)
        total_loss += loss.item()
        count += 1

    model.train()
    return total_loss / max(count, 1)


def save_checkpoint(model, optimizer, epoch, val_loss, config, path):
    """Checkpoint kaydet."""
    # torch.compile() ile sarılmışsa orijinal modeli al
    actual_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save({
        "model": actual_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "val_loss": val_loss,
        "config": config,
    }, path)


def main():
    parser = argparse.ArgumentParser(description="İstikbal AI — Optimize Model Eğitimi")
    parser.add_argument("--epochs", type=int, default=None, help="Epoch sayısı")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch boyutu")
    parser.add_argument("--lr", type=float, default=None, help="Öğrenme hızı")
    parser.add_argument("--resume", action="store_true", help="Son checkpoint'tan devam et")
    parser.add_argument("--compile", action="store_true", help="torch.compile() ile hızlandır")
    parser.add_argument("--grad-accum", type=int, default=None, help="Gradient accumulation adımı")
    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
