#!/usr/bin/env python3
"""
İstikbal AI — Sıfırdan Transformer Modeli
============================================

Pure PyTorch ile yazılmış GPT tarzı decoder-only Transformer.
Hiçbir 3. parti LLM/SLM kullanmaz.

Mimari:
    - Token Embedding + Pozisyonel Embedding
    - N × TransformerBlock (MultiHeadAttention + FeedForward + LayerNorm)
    - Language Model Head (lineer projeksiyon)

Tüm bileşenler Apple Silicon MPS uyumludur.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import MODEL_CONFIG


class MultiHeadAttention(nn.Module):
    """Çoklu Causal Self-Attention."""

    def __init__(self, config: dict):
        super().__init__()
        n_embd = config["n_embd"]
        n_head = config["n_head"]
        dropout = config["dropout"]
        block_size = config["block_size"]
        bias = config.get("bias", False)

        assert n_embd % n_head == 0, "n_embd, n_head'e bölünebilir olmalıdır"

        self.n_head = n_head
        self.n_embd = n_embd
        self.head_dim = n_embd // n_head

        # Q, K, V projeksiyon — tek matris ile
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=bias)
        # Çıktı projeksiyon
        self.c_proj = nn.Linear(n_embd, n_embd, bias=bias)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal maske (alt üçgen)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size)
        )

    def forward(self, x):
        B, T, C = x.size()  # batch, seq_len, embedding

        # Q, K, V hesapla
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        # Başlıklara böl
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hs)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        att = (q @ k.transpose(-2, -1)) * scale  # (B, nh, T, T)
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # Değerlerle çarp
        y = att @ v  # (B, nh, T, hs)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)

        # Çıktı projeksiyon
        y = self.resid_dropout(self.c_proj(y))
        return y


class FeedForward(nn.Module):
    """İki katmanlı MLP ile GELU aktivasyonu."""

    def __init__(self, config: dict):
        super().__init__()
        n_embd = config["n_embd"]
        dropout = config["dropout"]
        bias = config.get("bias", False)

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd, bias=bias),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Tek Transformer bloğu: Attention + FFN + LayerNorm."""

    def __init__(self, config: dict):
        super().__init__()
        n_embd = config["n_embd"]

        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadAttention(config)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(config)

    def forward(self, x):
        # Pre-norm mimarisi (GPT-2 tarzı)
        x = x + self.attn(self.ln_1(x))
        x = x + self.ffn(self.ln_2(x))
        return x


class IstikbalModel(nn.Module):
    """
    İstikbal — Sıfırdan inşa edilmiş Türkçe Transformer modeli.

    GPT tarzı decoder-only autoregressive language model.
    """

    def __init__(self, config: dict = None):
        super().__init__()
        config = config or MODEL_CONFIG
        self.config = config

        vocab_size = config["vocab_size"]
        n_embd = config["n_embd"]
        block_size = config["block_size"]
        n_layer = config["n_layer"]
        dropout = config["dropout"]

        # Token ve pozisyon embedding'leri
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.drop = nn.Dropout(dropout)

        # Transformer blokları
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(n_layer)
        ])

        # Son katman normalizasyonu
        self.ln_f = nn.LayerNorm(n_embd)

        # Language model head (embedding'e tied weight)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Ağırlık paylaşımı (weight tying)
        self.tok_emb.weight = self.lm_head.weight

        # Ağırlık başlatma
        self.apply(self._init_weights)

        # Parametre sayısı
        n_params = sum(p.numel() for p in self.parameters())
        print(f"🧠 İstikbal modeli oluşturuldu: {n_params / 1e6:.2f}M parametre")

    def _init_weights(self, module):
        """Xavier/Kaiming ağırlık başlatma."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        """
        İleri geçiş.

        Args:
            idx: Token ID tensörü (B, T)
            targets: Hedef token ID'leri (B, T) — eğitim için

        Returns:
            logits: Sonraki token olasılıkları (B, T, vocab_size)
            loss: Cross-entropy kaybı (eğer targets verilmişse)
        """
        B, T = idx.size()
        device = idx.device

        assert T <= self.config["block_size"], (
            f"Dizi uzunluğu ({T}) maksimum bağlam uzunluğunu "
            f"({self.config['block_size']}) aşamaz"
        )

        # Token ve pozisyon embedding'leri
        tok_emb = self.tok_emb(idx)  # (B, T, n_embd)
        pos = torch.arange(0, T, dtype=torch.long, device=device)  # (T,)
        pos_emb = self.pos_emb(pos)  # (T, n_embd)

        x = self.drop(tok_emb + pos_emb)

        # Transformer blokları
        for block in self.blocks:
            x = block(x)

        # Son normalizasyon
        x = self.ln_f(x)

        # Language model head
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Kayıp hesapla
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=50, top_p=0.9,
                 repetition_penalty=1.2, eos_token_id=None):
        """
        Autoregressive metin üretimi.

        Args:
            idx: Başlangıç token dizisi (B, T)
            max_new_tokens: Üretilecek maksimum token sayısı
            temperature: Sıcaklık (düşük = daha deterministik)
            top_k: En olası K token arasından örnekle
            top_p: Nucleus sampling eşiği
            repetition_penalty: Tekrar cezası
            eos_token_id: Bitiş token ID'si

        Returns:
            Genişletilmiş token dizisi (B, T + max_new_tokens)
        """
        block_size = self.config["block_size"]

        for _ in range(max_new_tokens):
            # Bağlam penceresini kırp
            idx_cond = idx if idx.size(1) <= block_size else idx[:, -block_size:]

            # İleri geçiş
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # Son pozisyonun logitleri (B, vocab_size)

            # Tekrar cezası
            if repetition_penalty != 1.0:
                for b in range(idx.size(0)):
                    for prev_token in set(idx[b].tolist()):
                        if logits[b, prev_token] > 0:
                            logits[b, prev_token] /= repetition_penalty
                        else:
                            logits[b, prev_token] *= repetition_penalty

            # Sıcaklık
            logits = logits / temperature

            # Top-k filtreleme
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Top-p (nucleus) filtreleme
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_mask = cumulative_probs - F.softmax(sorted_logits, dim=-1) > top_p
                sorted_logits[sorted_mask] = float("-inf")
                # Orijinal sıraya geri döndür
                logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

            # Olasılık dağılımından örnekle
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # EOS kontrolü
            if eos_token_id is not None and idx_next.item() == eos_token_id:
                break

            # Diziye ekle
            idx = torch.cat([idx, idx_next], dim=1)

        return idx

    def count_parameters(self) -> dict:
        """Model parametre sayılarını döndür."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "toplam": total,
            "egitilebilir": trainable,
            "toplam_mb": total * 4 / (1024 * 1024),  # float32
        }
