/**
 * İstikbal AI — Türkçe Haber RSS Scraper
 * 
 * Türkçe haber sitelerinden RSS feed üzerinden
 * otomatik makale çeken modül.
 */

import Parser from 'rss-parser';
import axios from 'axios';
import * as cheerio from 'cheerio';
import { cleanHtml } from '../cleaners/htmlCleaner.js';

const parser = new Parser({
  timeout: 15000,
  headers: {
    'User-Agent': 'IstikbalAI/2.0 (Autonomous Research Bot)',
    'Accept-Language': 'tr-TR,tr;q=0.9',
  },
});

// Türkçe haber kaynakları
const NEWS_SOURCES = [
  {
    name: 'TRT Haber - Son Dakika',
    url: 'http://www.trthaber.com/sondakika.rss',
    type: 'rss',
  },
  {
    name: 'TRT Haber - Bilim Teknoloji',
    url: 'http://www.trthaber.com/bilim_teknoloji_rss.xml',
    type: 'rss',
  },
  {
    name: 'BBC Turkce',
    url: 'https://feeds.bbci.co.uk/turkce/rss.xml',
    type: 'rss',
  },
  {
    name: 'NTV - Son Dakika',
    url: 'https://www.ntv.com.tr/son-dakika.rss',
    type: 'rss',
  },
  {
    name: 'Evrim Agaci',
    url: 'https://evrimagaci.org/rss.xml',
    type: 'rss',
  },
];

/**
 * Bir RSS feed'inden makaleleri çek.
 */
async function fetchFeed(source) {
  try {
    console.log(`   📡 RSS çekiliyor: ${source.name}`);
    const feed = await parser.parseURL(source.url);

    const articles = [];
    for (const item of feed.items || []) {
      if (item.link && item.title) {
        articles.push({
          title: item.title,
          url: item.link,
          date: item.pubDate || item.isoDate || new Date().toISOString(),
          source: source.name,
          summary: item.contentSnippet || item.content || '',
        });
      }
    }

    console.log(`   ✅ ${source.name}: ${articles.length} makale bulundu`);
    return articles;
  } catch (error) {
    console.log(`   ⚠️  ${source.name}: RSS çekilemedi (${error.message})`);
    return [];
  }
}

/**
 * Makale URL'sinden tam metin çek.
 */
async function fetchArticleContent(url) {
  try {
    const { data: html } = await axios.get(url, {
      headers: {
        'User-Agent': 'IstikbalAI/2.0 (Autonomous Research Bot)',
        'Accept-Language': 'tr-TR,tr;q=0.9',
      },
      timeout: 15000,
    });

    const $ = cheerio.load(html);

    // Gereksiz öğeleri kaldır
    $('script, style, nav, footer, header, aside, .social-share, .comments, .ad, .advertisement, .sidebar, .menu, .cookie, [class*="cookie"], [class*="popup"]').remove();

    // Ana içerik alanını bul (yaygın selektörler)
    const contentSelectors = [
      'article .content', 'article .entry-content', 'article',
      '.article-body', '.article-content', '.post-content',
      '.news-detail', '.detail-content', '.content-area',
      '.entry-content', '.post-body', 'main',
    ];

    let content = '';
    for (const selector of contentSelectors) {
      const el = $(selector);
      if (el.length && el.text().trim().length > 200) {
        content = el.find('p').map((_, p) => $(p).text().trim()).get().join('\n\n');
        if (content.length > 200) break;
      }
    }

    // Fallback: tüm paragrafları topla
    if (content.length < 200) {
      content = $('p').map((_, p) => $(p).text().trim()).get()
        .filter(t => t.length > 30)
        .join('\n\n');
    }

    return cleanHtml(content);
  } catch (error) {
    return '';
  }
}

/**
 * Tüm haber kaynaklarından veri çek.
 * @param {number} maxPerSource - Kaynak başına maksimum makale
 * @returns {Promise<Array>} Çekilen makale listesi
 */
export async function scrapeNews(maxPerSource = 5) {
  console.log('📰 Haber kaynakları taranıyor...');

  const results = [];

  for (const source of NEWS_SOURCES) {
    const articles = await fetchFeed(source);
    const selected = articles.slice(0, maxPerSource);

    for (const article of selected) {
      const fullContent = await fetchArticleContent(article.url);

      if (fullContent.length >= 200) {
        const header = [
          `# ${article.title}`,
          `# Kaynak: ${article.source}`,
          `# URL: ${article.url}`,
          `# Tarih: ${article.date}`,
          `# Çekilme: ${new Date().toISOString()}`,
          '#'.repeat(60),
          '',
        ].join('\n');

        results.push({
          title: article.title,
          content: header + fullContent,
          source: article.source,
          url: article.url,
          charCount: fullContent.length,
        });
      }
    }

    // Rate limit — kaynaklar arası 2sn bekle
    await new Promise(r => setTimeout(r, 2000));
  }

  console.log(`📰 Toplam: ${results.length} haber makalesi çekildi`);
  return results;
}

export { NEWS_SOURCES };
