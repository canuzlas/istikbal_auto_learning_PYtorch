#!/usr/bin/env node
/**
 * İstikbal AI — Otonom Öğrenme Daemon'u
 * 
 * Bilgisayar açık kaldığı sürece sürekli çalışan,
 * internetten Türkçe veri toplayan, işleyen ve
 * otomatik eğitim tetikleyen otonom sistem.
 * 
 * Kullanım:
 *   node daemon.js             # Daemon'u başlat
 *   node daemon.js --once      # Tek döngü çalıştır
 * 
 * Durdurmak için: Ctrl+C (graceful shutdown)
 */

import { writeFile, readdir, stat, mkdir } from 'node:fs/promises';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

import { scrapeNews } from './scrapers/news.js';
import { scrapeWeb, resetVisited } from './scrapers/general.js';
import { scrapeRandomWikipedia, scrapeWikipediaCategory, WIKI_CATEGORIES } from './scrapers/academic.js';
import { filterContent } from './cleaners/turkishFilter.js';
import { checkDuplicate, loadHashes, saveHashes, getHashCount } from './cleaners/deduplicator.js';
import { Scheduler } from './scheduler.js';

import config from './config.json' with { type: 'json' };

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const KNOWLEDGE_BASE_DIR = join(__dirname, '..', 'knowledge-base');
const CORE_MODEL_DIR = join(__dirname, '..', 'core-model');

// ─── Durum İzleme ─────────────────────────────────────────────

const stats = {
  startTime: Date.now(),
  cycles: 0,
  totalArticles: 0,
  savedArticles: 0,
  filteredOut: 0,
  duplicates: 0,
  errors: 0,
  lastTrainTime: 0,
  trainCount: 0,
  totalKbSizeKb: 0,
};

let isRunning = true;

// ─── Yardımcı Fonksiyonlar ────────────────────────────────────

function timestamp() {
  return new Date().toLocaleString('tr-TR', { hour12: false });
}

function formatDuration(ms) {
  const seconds = Math.floor(ms / 1000);
  const minutes = Math.floor(seconds / 60);
  const hours = Math.floor(minutes / 60);
  if (hours > 0) return `${hours}s ${minutes % 60}dk`;
  if (minutes > 0) return `${minutes}dk ${seconds % 60}sn`;
  return `${seconds}sn`;
}

function sanitizeFilename(name) {
  return name
    .replace(/[/\\?%*:|"<>]/g, '-')
    .replace(/\s+/g, '_')
    .substring(0, 80);
}

/**
 * Bilgi havuzunun toplam boyutunu hesapla (KB).
 */
async function getKnowledgeBaseSize() {
  try {
    const files = await readdir(KNOWLEDGE_BASE_DIR);
    let totalSize = 0;
    for (const file of files) {
      if (file.endsWith('.txt')) {
        const fileStat = await stat(join(KNOWLEDGE_BASE_DIR, file));
        totalSize += fileStat.size;
      }
    }
    return totalSize / 1024; // KB
  } catch {
    return 0;
  }
}

/**
 * Son eğitimden bu yana biriken yeni veri miktarını hesapla.
 */
async function getNewDataSinceLastTrain() {
  const currentSize = await getKnowledgeBaseSize();
  const diff = currentSize - stats.totalKbSizeKb;
  return diff;
}

// ─── Makale Kaydetme ──────────────────────────────────────────

async function saveArticle(article) {
  await mkdir(KNOWLEDGE_BASE_DIR, { recursive: true });

  const filename = `${sanitizeFilename(article.title)}.txt`;
  const filepath = join(KNOWLEDGE_BASE_DIR, filename);

  await writeFile(filepath, article.content, 'utf-8');
  return filepath;
}

// ─── Kaynak İşleyicileri ──────────────────────────────────────

async function handleSource(source, scheduler) {
  let articles = [];

  try {
    switch (source.id) {
      case 'wikipedia_random':
        articles = await scrapeRandomWikipedia(config.scraping.max_per_source);
        break;

      case 'wikipedia_cat': {
        const category = scheduler.nextCategory(WIKI_CATEGORIES);
        articles = await scrapeWikipediaCategory(category, config.scraping.max_per_source);
        break;
      }

      case 'news_rss':
        articles = await scrapeNews(3);
        break;

      case 'web_crawl':
        resetVisited();
        articles = await scrapeWeb(3);
        break;

      default:
        console.log(`   ⚠️  Bilinmeyen kaynak: ${source.id}`);
        return 0;
    }

    // Makaleleri işle
    let savedCount = 0;
    for (const article of articles) {
      stats.totalArticles++;

      // İçerik metni (header'sız)
      const contentOnly = article.content.split('#'.repeat(60)).pop() || article.content;

      // 1. Türkçe + kalite filtresi
      const filterResult = filterContent(contentOnly);
      if (!filterResult.pass) {
        stats.filteredOut++;
        continue;
      }

      // 2. Deduplikasyon
      const dupResult = checkDuplicate(contentOnly);
      if (dupResult.isDuplicate) {
        stats.duplicates++;
        continue;
      }

      // 3. Kaydet
      try {
        await saveArticle(article);
        savedCount++;
        stats.savedArticles++;
      } catch (err) {
        stats.errors++;
      }
    }

    scheduler.markSuccess(source.id, savedCount);
    return savedCount;

  } catch (error) {
    console.log(`   ❌ Kaynak hatası (${source.label}): ${error.message}`);
    scheduler.markFailed(source.id);
    stats.errors++;
    return 0;
  }
}

// ─── Otomatik Eğitim ─────────────────────────────────────────

async function triggerAutoTrain() {
  console.log('\n🧠 Otomatik eğitim tetikleniyor...');

  return new Promise((resolve) => {
    const process = spawn('python3', ['auto_train.py'], {
      cwd: CORE_MODEL_DIR,
      stdio: 'inherit',
    });

    process.on('close', (code) => {
      if (code === 0) {
        console.log('✅ Otomatik eğitim tamamlandı!');
        stats.trainCount++;
        stats.lastTrainTime = Date.now();
      } else {
        console.log(`⚠️  Eğitim hata kodu: ${code}`);
      }
      resolve(code);
    });

    process.on('error', (err) => {
      console.log(`❌ Eğitim başlatılamadı: ${err.message}`);
      resolve(1);
    });
  });
}

// ─── Durum Raporu ─────────────────────────────────────────────

function printStatus() {
  const uptime = Date.now() - stats.startTime;
  const kbSize = stats.totalKbSizeKb;

  console.log();
  console.log('┌─────────────────────────────────────────────┐');
  console.log(`│  📊 İstikbal AI — Daemon Durumu              │`);
  console.log('├─────────────────────────────────────────────┤');
  console.log(`│  ⏱️  Çalışma süresi : ${formatDuration(uptime).padEnd(22)}│`);
  console.log(`│  🔄 Döngü sayısı   : ${String(stats.cycles).padEnd(22)}│`);
  console.log(`│  📥 Toplam makale  : ${String(stats.totalArticles).padEnd(22)}│`);
  console.log(`│  💾 Kaydedilen     : ${String(stats.savedArticles).padEnd(22)}│`);
  console.log(`│  🚫 Filtrelenen    : ${String(stats.filteredOut).padEnd(22)}│`);
  console.log(`│  🔁 Tekrar         : ${String(stats.duplicates).padEnd(22)}│`);
  console.log(`│  ❌ Hata           : ${String(stats.errors).padEnd(22)}│`);
  console.log(`│  📦 Bilgi havuzu   : ${(kbSize.toFixed(1) + ' KB').padEnd(22)}│`);
  console.log(`│  🔢 Dedup hash     : ${String(getHashCount()).padEnd(22)}│`);
  console.log(`│  🧠 Eğitim sayısı  : ${String(stats.trainCount).padEnd(22)}│`);
  console.log('└─────────────────────────────────────────────┘');
  console.log();
}

// ─── Ana Döngü ────────────────────────────────────────────────

async function mainLoop(singleRun = false) {
  console.log();
  console.log('╔══════════════════════════════════════════════════╗');
  console.log('║     🧠 İstikbal AI — Otonom Öğrenme Daemonu     ║');
  console.log('║     Sürekli öğrenen Türkçe yapay zekâ            ║');
  console.log('╚══════════════════════════════════════════════════╝');
  console.log();
  console.log(`   ⏰ Başlangıç: ${timestamp()}`);
  console.log(`   🔧 Mod: ${singleRun ? 'Tek döngü' : 'Sürekli (Ctrl+C ile durdur)'}`);
  console.log();

  // Dedup hash'lerini yükle
  await loadHashes();

  // Mevcut bilgi havuzu boyutu
  stats.totalKbSizeKb = await getKnowledgeBaseSize();
  console.log(`   📦 Mevcut bilgi havuzu: ${stats.totalKbSizeKb.toFixed(1)} KB`);
  console.log();

  const scheduler = new Scheduler();
  let lastStatusTime = Date.now();
  let lastTrainCheck = stats.totalKbSizeKb;

  while (isRunning) {
    stats.cycles++;

    // Sıradaki kaynağı al
    const source = scheduler.next();

    if (source) {
      console.log(`\n🔄 Döngü #${stats.cycles} — ${timestamp()}`);
      console.log(`   📡 Kaynak: ${source.label}`);

      const savedCount = await handleSource(source, scheduler);

      if (savedCount > 0) {
        console.log(`   💾 ${savedCount} yeni makale kaydedildi`);
        // Dedup hash'lerini kaydet
        await saveHashes();
      }

      // Bilgi havuzu boyutunu güncelle
      stats.totalKbSizeKb = await getKnowledgeBaseSize();

      // Otomatik eğitim kontrolü
      if (config.training.auto_retrain) {
        const newDataKb = stats.totalKbSizeKb - lastTrainCheck;
        if (newDataKb >= config.daemon.auto_train_threshold_kb) {
          await triggerAutoTrain();
          lastTrainCheck = stats.totalKbSizeKb;
        }
      }
    }

    // Periyodik durum raporu
    if (Date.now() - lastStatusTime >= config.daemon.log_interval_ms) {
      printStatus();
      lastStatusTime = Date.now();
    }

    // Tek döngü modunda çık
    if (singleRun) {
      printStatus();
      break;
    }

    // Bekleme
    const delay = source ? config.daemon.cycle_delay_ms : 5000;
    await new Promise(r => setTimeout(r, delay));
  }

  // Çıkışta kaydet
  await saveHashes();
  console.log('\n🛑 Daemon durduruldu. Dedup hash\'leri kaydedildi.');
}

// ─── Graceful Shutdown ────────────────────────────────────────

process.on('SIGINT', () => {
  console.log('\n\n⚡ Durdurma sinyali alındı...');
  isRunning = false;
});

process.on('SIGTERM', () => {
  console.log('\n\n⚡ Sonlandırma sinyali alındı...');
  isRunning = false;
});

// ─── Başlat ───────────────────────────────────────────────────

const singleRun = process.argv.includes('--once');
mainLoop(singleRun).catch(err => {
  console.error(`\n❌ Kritik hata: ${err.message}`);
  process.exit(1);
});
