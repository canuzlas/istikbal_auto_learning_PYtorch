/**
 * İstikbal AI — Data Pipeline Giriş Noktası
 * 
 * Wikipedia makalelerini çekip temizlenmiş metin olarak
 * /knowledge-base dizinine kaydeder.
 * 
 * Kullanım:
 *   node index.js                           # Varsayılan: Yapay zeka makalesi
 *   node index.js <wikipedia-url>           # Belirli bir makale
 */

import { scrapeWikipedia } from './scrapers/wikipedia.js';
import { writeFile, mkdir } from 'node:fs/promises';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

// ESM'de __dirname eşdeğeri
const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// Bilgi havuzu dizini
const KNOWLEDGE_BASE_DIR = join(__dirname, '..', 'knowledge-base');

// Varsayılan Wikipedia URL'si
const DEFAULT_URL = 'https://tr.wikipedia.org/wiki/Yapay_zeka';

/**
 * Dosya adını güvenli hale getir (özel karakterleri temizle)
 */
function sanitizeFilename(name) {
  return name
    .replace(/[/\\?%*:|"<>]/g, '-')
    .replace(/\s+/g, '_')
    .substring(0, 100);
}

/**
 * Ana çalıştırma fonksiyonu
 */
async function main() {
  const url = process.argv[2] || DEFAULT_URL;

  console.log('');
  console.log('╔══════════════════════════════════════════════════╗');
  console.log('║        🧠 İstikbal AI — Data Pipeline           ║');
  console.log('║        Wikipedia Scraper v1.0                    ║');
  console.log('╚══════════════════════════════════════════════════╝');
  console.log('');

  try {
    // 1. Makaleyi çek
    const { title, content } = await scrapeWikipedia(url);

    // 2. Bilgi havuzu dizininin var olduğundan emin ol
    await mkdir(KNOWLEDGE_BASE_DIR, { recursive: true });

    // 3. Dosya olarak kaydet
    const filename = `${sanitizeFilename(title)}.txt`;
    const filepath = join(KNOWLEDGE_BASE_DIR, filename);

    // Meta bilgi başlığı ekle
    const header = [
      `# ${title}`,
      `# Kaynak: ${url}`,
      `# Çekilme Tarihi: ${new Date().toISOString()}`,
      `# Karakter Sayısı: ${content.length}`,
      '#'.repeat(60),
      '',
    ].join('\n');

    await writeFile(filepath, header + content, 'utf-8');

    console.log('');
    console.log(`📁 Dosya kaydedildi: ${filepath}`);
    console.log(`📊 Toplam: ${content.length} karakter`);
    console.log('');
    console.log('✅ Veri çekme işlemi başarıyla tamamlandı!');
    console.log('');

  } catch (error) {
    console.error('');
    console.error(`❌ Hata: ${error.message}`);
    console.error('');
    process.exit(1);
  }
}

main();
