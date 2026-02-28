#!/usr/bin/env python3
"""
İstikbal AI — Geliştirilmiş Türkçe BPE Tokenizer
====================================================

Başarılı Türkçe LLM tokenizer'larından esinlenerek tasarlanmış
ByteLevel BPE tokenizer.

İyileştirmeler:
  - ByteLevel pre-tokenizer (Unicode dostu, boşluk korumalı)
  - NFC normalizer (Türkçe İ/ı ayrımını korur)
  - ByteLevel decoder (doğru metin geri çözümlemesi)
  - 16000 vocab boyutu (Türkçe morfolojisi için optimize)
  - Continuing subword prefix ("##") ile alt-kelime sınırları

Kullanım:
    python3 tokenizer.py --train          # Tokenizer'ı eğit
    python3 tokenizer.py --test "metin"   # Test et
"""

import argparse
import json
import re
import tempfile
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer
from tokenizers.normalizers import Sequence, NFC, Strip
from tokenizers.processors import TemplateProcessing
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

from config import KNOWLEDGE_BASE_DIR, TOKENIZER_DIR, TOKENIZER_CONFIG


class IstikbalTokenizer:
    """İstikbal için geliştirilmiş Türkçe BPE tokenizer."""

    ALLOWED_CHARS = re.compile(
        r'[^'
        r'a-zA-Z'
        r'\u00c7\u00e7'   # Çç
        r'\u011e\u011f'   # Ğğ
        r'\u0130\u0131'   # İı
        r'\u00d6\u00f6'   # Öö
        r'\u015e\u015f'   # Şş
        r'\u00dc\u00fc'   # Üü
        r'\u00c2\u00e2'   # Ââ
        r'\u00ce\u00ee'   # Îî (nadiren)
        r'0-9'
        r'\s'
        r'.,;:!?\-\'"()\[\]\{\}/+=%&@#\*'
        r']'
    )

    @staticmethod
    def clean_for_training(text: str) -> str:
        """Eğitim için metni temizle: yalnızca Türkçe/Latin karakterleri koru."""
        # Meta satırlarını (# ile başlayan) kaldır
        lines = text.split('\n')
        cleaned_lines = []
        for line in lines:
            if line.strip().startswith('#'):
                continue
            cleaned_lines.append(line)
        text = '\n'.join(cleaned_lines)

        # Yalnızca izin verilen karakterleri koru
        text = IstikbalTokenizer.ALLOWED_CHARS.sub(' ', text)

        # Çoklu boşlukları tekleştir
        text = re.sub(r'\s+', ' ', text)

        # Satır sonlarını koru ama fazlalıkları sil
        text = re.sub(r'\n{3,}', '\n\n', text)

        return text.strip()

    def __init__(self):
        self.tokenizer = None
        self.model_path = TOKENIZER_DIR / TOKENIZER_CONFIG["model_file"]
        self.special_tokens = TOKENIZER_CONFIG["special_tokens"]

    def train(self):
        """Bilgi havuzundaki metinlerden geliştirilmiş tokenizer eğit."""
        print()
        print("╔══════════════════════════════════════════════════╗")
        print("║  🔤 İstikbal Tokenizer — Geliştirilmiş BPE      ║")
        print("║  ByteLevel + NFC + Türkçe Morfoloji Optimizasyonu║")
        print("╚══════════════════════════════════════════════════╝")
        print()

        # Eğitim dosyalarını bul
        kb_dir = Path(KNOWLEDGE_BASE_DIR)
        txt_files = list(kb_dir.glob("*.txt"))

        if not txt_files:
            print("❌ Bilgi havuzunda .txt dosyası bulunamadı!")
            print("   Önce: cd data-pipeline && node index.js")
            return False

        print(f"📁 Eğitim verisi: {len(txt_files)} dosya")
        for f in txt_files[:10]:  # İlk 10 dosyayı göster
            size_kb = f.stat().st_size / 1024
            print(f"   📄 {f.name} ({size_kb:.1f} KB)")
        if len(txt_files) > 10:
            print(f"   ... ve {len(txt_files) - 10} dosya daha")

        # ─── Geliştirilmiş BPE tokenizer oluştur ──────────────
        tokenizer = Tokenizer(BPE(
            unk_token="<|bilinmeyen|>",
        ))

        # Normalizer: NFC (Türkçe İ/ı, Ğ/ğ, Ş/ş ayrımını korur)
        tokenizer.normalizer = Sequence([
            NFC(),
            Strip(),
        ])

        # Pre-tokenizer: ByteLevel (Unicode dostu, boşluk bazlı bölme)
        # add_prefix_space=False: kelime başına otomatik Ġ ekleme
        tokenizer.pre_tokenizer = ByteLevelPreTokenizer(
            add_prefix_space=False,
        )

        # Decoder: ByteLevel (byte dizilerini doğru metne çevir)
        tokenizer.decoder = ByteLevelDecoder()

        # Trainer — sık kullanılan Türkçe morfemleri hedefle
        trainer = BpeTrainer(
            vocab_size=TOKENIZER_CONFIG["vocab_size"],
            min_frequency=TOKENIZER_CONFIG["min_frequency"],
            special_tokens=self.special_tokens,
            show_progress=True,
            initial_alphabet=ByteLevelPreTokenizer.alphabet(),
        )

        # Eğitim dosyalarını temizleyerek geçici dosyalara yaz
        print()
        print("🧹 Metinler temizleniyor (yalnızca Türkçe karakterler)...")
        clean_dir = tempfile.mkdtemp(prefix='istikbal_tok_')
        clean_paths = []
        total_chars = 0
        removed_chars = 0

        for f in txt_files:
            raw = f.read_text(encoding='utf-8', errors='ignore')
            cleaned = self.clean_for_training(raw)
            if len(cleaned) > 50:
                clean_path = Path(clean_dir) / f.name
                clean_path.write_text(cleaned, encoding='utf-8')
                clean_paths.append(str(clean_path))
                total_chars += len(cleaned)
                removed_chars += len(raw) - len(cleaned)

        print(f"   ✅ {len(clean_paths)} dosya temizlendi")
        print(f"   📊 Toplam: {total_chars:,} karakter, {removed_chars:,} kirli karakter silindi")

        print()
        print(f"🏋️ Eğitim başlıyor (sözlük: {TOKENIZER_CONFIG['vocab_size']} token)...")
        tokenizer.train(clean_paths, trainer)

        # Geçici dosyaları temizle
        import shutil
        shutil.rmtree(clean_dir, ignore_errors=True)

        # Özel BOS/EOS işleme
        bos_id = tokenizer.token_to_id("<|bos|>")
        son_id = tokenizer.token_to_id("<|son|>")

        if bos_id is not None and son_id is not None:
            tokenizer.post_processor = TemplateProcessing(
                single=f"<|bos|> $A <|son|>",
                special_tokens=[
                    ("<|bos|>", bos_id),
                    ("<|son|>", son_id),
                ],
            )

        # Kaydet
        TOKENIZER_DIR.mkdir(parents=True, exist_ok=True)
        tokenizer.save(str(self.model_path))

        self.tokenizer = tokenizer

        # İstatistikler
        vocab_size = tokenizer.get_vocab_size()
        print()
        print("═" * 52)
        print(f"  ✅ Tokenizer eğitimi tamamlandı!")
        print(f"  📊 Sözlük boyutu : {vocab_size} token")
        print(f"  💾 Kaydedildi     : {self.model_path}")
        print()

        # Kalite kontrol testleri
        self._run_quality_tests()

        print("═" * 52)
        print()

        return True

    def _run_quality_tests(self):
        """Tokenizer kalite kontrolü — Türkçe heceleme testi."""
        test_sentences = [
            "Yapay zekâ, insanlığın geleceğini şekillendirecek en önemli teknolojidir.",
            "Türkiye'nin başkenti Ankara'dır.",
            "Bilgisayarlarımızın işlemcileri çok hızlıdır.",
            "Atatürk, Cumhuriyeti kurarak milletimize yeni bir gelecek sunmuştur.",
            "Osmanlı İmparatorluğu'nun çöküşü birçok faktörden kaynaklanmaktadır.",
        ]

        print()
        print("  🧪 Kalite kontrol testleri:")
        for sent in test_sentences:
            encoding = self.tokenizer.encode(sent)
            tokens = encoding.tokens
            # BOS/EOS tokenleri çıkar
            display_tokens = [t for t in tokens if not t.startswith("<|")]
            compression = len(sent) / len(tokens) if tokens else 0
            print(f"     📝 \"{sent[:50]}...\"")
            print(f"        → {len(display_tokens)} token | sıkıştırma: {compression:.1f} kr/tk")
            print(f"        → {display_tokens[:12]}{'...' if len(display_tokens) > 12 else ''}")
            print()

    def load(self):
        """Eğitilmiş tokenizer'ı yükle."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Tokenizer bulunamadı: {self.model_path}\n"
                f"Önce eğitin: python3 tokenizer.py --train"
            )
        self.tokenizer = Tokenizer.from_file(str(self.model_path))
        return self

    def encode(self, text: str) -> list[int]:
        """Metni token ID'lerine dönüştür."""
        if self.tokenizer is None:
            self.load()
        return self.tokenizer.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        """Token ID'lerini metne dönüştür."""
        if self.tokenizer is None:
            self.load()
        return self.tokenizer.decode(ids)

    def get_vocab_size(self) -> int:
        """Sözlük boyutunu döndür."""
        if self.tokenizer is None:
            self.load()
        return self.tokenizer.get_vocab_size()

    def test(self, text: str):
        """Tokenizer'ı test et — encoding/decoding göster."""
        if self.tokenizer is None:
            self.load()

        encoding = self.tokenizer.encode(text)
        tokens = encoding.tokens
        ids = encoding.ids

        print()
        print(f"📝 Girdi metni  : {text}")
        print(f"🔢 Token sayısı : {len(tokens)}")
        print(f"🏷️  Tokenler    : {tokens}")
        print(f"🔑 ID'ler       : {ids}")
        decoded = self.tokenizer.decode(ids)
        print(f"🔄 Çözümleme    : {decoded}")
        compression = len(text) / len(tokens) if tokens else 0
        print(f"📊 Sıkıştırma   : {compression:.2f} karakter/token")
        print()


def main():
    parser = argparse.ArgumentParser(description="İstikbal Geliştirilmiş Türkçe BPE Tokenizer")
    parser.add_argument("--train", action="store_true", help="Tokenizer'ı eğit")
    parser.add_argument("--test", type=str, help="Verilen metni tokenize et")
    args = parser.parse_args()

    tok = IstikbalTokenizer()

    if args.train:
        tok.train()
        # Eğitimden hemen sonra test
        tok.test("Yapay zekâ, insanlığın geleceğini şekillendirecek en önemli teknolojidir.")
    elif args.test:
        tok.test(args.test)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
