/**
 * İstikbal AI — Genel Web Kazıma (Crawler)
 * 
 * Verilen seed URL'lerden başlayarak linkleri takip eden,
 * robots.txt'e saygılı, derinlik limitli web crawler.
 * Sadece Türkçe içerikleri toplar.
 */

import axios from 'axios';
import * as cheerio from 'cheerio';
import { cleanHtml } from '../cleaners/htmlCleaner.js';

const VISITED = new Set();
const MAX_DEPTH = 2;
const MAX_PAGES_PER_SEED = 10;

// Türkçe içerik seed URL'leri
const SEED_URLS = [
  'https://tr.wikipedia.org/wiki/%C3%96zel:Rastgele',
  'https://evrimagaci.org/makaleler',
  'https://www.bilimteknik.com.tr/',
  'https://www.webtekno.com/bilim',
  'https://dergipark.org.tr/',
];

/**
 * robots.txt kontrolü — basit implementasyon.
 */
async function isAllowed(url) {
  try {
    const u = new URL(url);
    const robotsUrl = `${u.protocol}//${u.host}/robots.txt`;

    const { data } = await axios.get(robotsUrl, { timeout: 5000 });
    const lines = data.split('\n');

    let applies = false;
    for (const line of lines) {
      const trimmed = line.trim().toLowerCase();
      if (trimmed.startsWith('user-agent:')) {
        const agent = trimmed.split(':')[1].trim();
        applies = agent === '*' || agent.includes('bot');
      }
      if (applies && trimmed.startsWith('disallow:')) {
        const path = trimmed.split(':').slice(1).join(':').trim();
        if (path && u.pathname.startsWith(path)) {
          return false;
        }
      }
    }
    return true;
  } catch {
    return true; // robots.txt yoksa izin ver
  }
}

/**
 * Tek sayfadan içerik ve linkler çıkar.
 */
async function fetchPage(url) {
  if (VISITED.has(url)) return null;
  VISITED.add(url);

  try {
    const allowed = await isAllowed(url);
    if (!allowed) {
      console.log(`   🚫 robots.txt engelledi: ${url}`);
      return null;
    }

    const { data: html } = await axios.get(url, {
      headers: {
        'User-Agent': 'IstikbalAI/2.0 (Autonomous Turkish Research Bot)',
        'Accept-Language': 'tr-TR,tr;q=0.9',
      },
      timeout: 15000,
      maxContentLength: 5 * 1024 * 1024, // 5MB limit
    });

    const $ = cheerio.load(html);

    // Sayfa dili kontrolü
    const lang = $('html').attr('lang') || '';
    if (lang && !lang.startsWith('tr') && !lang.startsWith('TR')) {
      // Lang attribute varsa ve Türkçe değilse atla
      // (attribute yoksa devam et, içerik filtresi yakalayacak)
      if (lang.length > 0) return null;
    }

    // Başlık
    const title = $('title').text().trim() || $('h1').first().text().trim() || 'Başlıksız';

    // Gereksiz öğeleri kaldır
    $('script, style, nav, footer, header, aside, iframe, .cookie, .popup, .ad, .menu, .social, .comments, form').remove();

    // Paragrafları topla
    const paragraphs = [];
    $('p').each((_, el) => {
      const text = $(el).text().trim();
      if (text.length > 30) {
        paragraphs.push(text);
      }
    });

    const content = cleanHtml(paragraphs.join('\n\n'));

    // Aynı domain'deki linkleri topla
    const baseUrl = new URL(url);
    const links = [];
    $('a[href]').each((_, el) => {
      try {
        const href = $(el).attr('href');
        const resolved = new URL(href, url);
        // Aynı domain ve http(s) protokolü
        if (resolved.hostname === baseUrl.hostname &&
            resolved.protocol.startsWith('http') &&
            !resolved.pathname.match(/\.(jpg|png|gif|pdf|zip|mp4|mp3)$/i) &&
            !VISITED.has(resolved.href)) {
          links.push(resolved.href);
        }
      } catch {}
    });

    return { title, content, links, url };
  } catch (error) {
    return null;
  }
}

/**
 * Seed URL'den başlayarak derinlik limitli kazıma yap.
 * @param {string} seedUrl - Başlangıç URL'si
 * @param {number} maxDepth - Maksimum derinlik
 * @param {number} maxPages - Maksimum sayfa sayısı
 * @returns {Promise<Array>} Çekilen sayfalar
 */
async function crawlFromSeed(seedUrl, maxDepth = MAX_DEPTH, maxPages = MAX_PAGES_PER_SEED) {
  const results = [];
  const queue = [{ url: seedUrl, depth: 0 }];

  while (queue.length > 0 && results.length < maxPages) {
    const { url, depth } = queue.shift();

    if (depth > maxDepth) continue;
    if (VISITED.has(url)) continue;

    const page = await fetchPage(url);
    if (!page || page.content.length < 200) continue;

    const header = [
      `# ${page.title}`,
      `# URL: ${page.url}`,
      `# Çekilme: ${new Date().toISOString()}`,
      '#'.repeat(60),
      '',
    ].join('\n');

    results.push({
      title: page.title,
      content: header + page.content,
      url: page.url,
      charCount: page.content.length,
    });

    console.log(`   📄 [D${depth}] ${page.title.substring(0, 50)}... (${page.content.length} chr)`);

    // Alt linkleri kuyruğa ekle
    if (depth < maxDepth) {
      const shuffledLinks = page.links.sort(() => Math.random() - 0.5);
      for (const link of shuffledLinks.slice(0, 5)) {
        queue.push({ url: link, depth: depth + 1 });
      }
    }

    // Rate limit
    await new Promise(r => setTimeout(r, 1500));
  }

  return results;
}

/**
 * Tüm seed URL'lerden kazıma yap.
 */
export async function scrapeWeb(maxPagesPerSeed = 5) {
  console.log('🌐 Web kazıma başlıyor...');

  const allResults = [];

  for (const seedUrl of SEED_URLS) {
    console.log(`\n🔗 Seed: ${seedUrl}`);
    try {
      const results = await crawlFromSeed(seedUrl, MAX_DEPTH, maxPagesPerSeed);
      allResults.push(...results);
    } catch (error) {
      console.log(`   ⚠️  Hata: ${error.message}`);
    }
    // Seed'ler arası bekleme
    await new Promise(r => setTimeout(r, 3000));
  }

  console.log(`\n🌐 Toplam: ${allResults.length} sayfa çekildi`);
  return allResults;
}

/**
 * Ziyaret edilen URL'leri sıfırla (yeni döngü için).
 */
export function resetVisited() {
  VISITED.clear();
}

export { SEED_URLS };
