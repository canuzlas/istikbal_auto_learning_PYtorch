/**
 * İstikbal AI — Akademik ve Ansiklopedik Kaynak Scraper
 * 
 * Wikipedia rastgele makale + kategori tarama,
 * TDK ve diğer Türkçe bilgi kaynaklarından veri çekme.
 */

import axios from 'axios';
import * as cheerio from 'cheerio';
import { cleanHtml } from '../cleaners/htmlCleaner.js';

/**
 * Wikipedia'dan rastgele Türkçe makale çek (API kullanarak).
 * @param {number} count - Çekilecek makale sayısı
 */
export async function scrapeRandomWikipedia(count = 5) {
  console.log(`📚 Wikipedia'dan ${count} rastgele makale çekiliyor...`);
  const results = [];

  for (let i = 0; i < count; i++) {
    try {
      // Wikipedia API ile rastgele makale
      const apiUrl = 'https://tr.wikipedia.org/w/api.php';
      const { data } = await axios.get(apiUrl, {
        params: {
          action: 'query',
          list: 'random',
          rnnamespace: 0, // Ana makale namespace'i
          rnlimit: 1,
          format: 'json',
        },
        headers: {
          'User-Agent': 'IstikbalAI/2.0 (Autonomous Research Bot)',
        },
        timeout: 10000,
      });

      const page = data.query?.random?.[0];
      if (!page) continue;

      const title = page.title;
      const pageUrl = `https://tr.wikipedia.org/wiki/${encodeURIComponent(title)}`;

      // Makale içeriğini API ile çek (HTML parse yerine daha hızlı)
      const contentRes = await axios.get(apiUrl, {
        params: {
          action: 'query',
          prop: 'extracts',
          exintro: false,
          explaintext: true,
          titles: title,
          format: 'json',
        },
        headers: {
          'User-Agent': 'IstikbalAI/2.0 (Autonomous Research Bot)',
        },
        timeout: 10000,
      });

      const pages = contentRes.data.query?.pages;
      const pageData = Object.values(pages)[0];
      const extract = pageData?.extract || '';

      if (extract.length < 200) {
        console.log(`   ⏩ Atlandı (kısa): ${title}`);
        continue;
      }

      const cleaned = cleanHtml(extract);

      const header = [
        `# ${title}`,
        `# Kaynak: Wikipedia (Türkçe)`,
        `# URL: ${pageUrl}`,
        `# Çekilme: ${new Date().toISOString()}`,
        '#'.repeat(60),
        '',
      ].join('\n');

      results.push({
        title,
        content: header + cleaned,
        source: 'Wikipedia',
        url: pageUrl,
        charCount: cleaned.length,
      });

      console.log(`   📄 ${title} (${cleaned.length} karakter)`);

      // Rate limit
      await new Promise(r => setTimeout(r, 1000));
    } catch (error) {
      console.log(`   ⚠️  Hata: ${error.message}`);
    }
  }

  console.log(`📚 Wikipedia: ${results.length} makale çekildi`);
  return results;
}

/**
 * Wikipedia'dan belirli kategorideki makaleleri çek.
 * @param {string} category - Kategori adı (ör. "Bilgisayar_bilimi")
 * @param {number} limit - Maksimum makale sayısı
 */
export async function scrapeWikipediaCategory(category, limit = 10) {
  console.log(`📂 Wikipedia kategorisi: ${category}`);

  try {
    const apiUrl = 'https://tr.wikipedia.org/w/api.php';
    const { data } = await axios.get(apiUrl, {
      params: {
        action: 'query',
        list: 'categorymembers',
        cmtitle: `Kategori:${category}`,
        cmlimit: limit,
        cmtype: 'page',
        format: 'json',
      },
      headers: {
        'User-Agent': 'IstikbalAI/2.0 (Autonomous Research Bot)',
      },
      timeout: 10000,
    });

    const members = data.query?.categorymembers || [];
    const titles = members.map(m => m.title);

    console.log(`   📋 ${titles.length} makale bulundu`);

    const results = [];
    for (const title of titles) {
      try {
        const contentRes = await axios.get(apiUrl, {
          params: {
            action: 'query',
            prop: 'extracts',
            explaintext: true,
            titles: title,
            format: 'json',
          },
          headers: {
            'User-Agent': 'IstikbalAI/2.0 (Autonomous Research Bot)',
          },
          timeout: 10000,
        });

        const pages = contentRes.data.query?.pages;
        const pageData = Object.values(pages)[0];
        const extract = pageData?.extract || '';

        if (extract.length < 200) continue;

        const cleaned = cleanHtml(extract);
        const pageUrl = `https://tr.wikipedia.org/wiki/${encodeURIComponent(title)}`;

        const header = [
          `# ${title}`,
          `# Kaynak: Wikipedia - ${category}`,
          `# URL: ${pageUrl}`,
          `# Çekilme: ${new Date().toISOString()}`,
          '#'.repeat(60),
          '',
        ].join('\n');

        results.push({
          title,
          content: header + cleaned,
          source: `Wikipedia:${category}`,
          url: pageUrl,
          charCount: cleaned.length,
        });

        console.log(`   📄 ${title} (${cleaned.length} karakter)`);
        await new Promise(r => setTimeout(r, 500));
      } catch {}
    }

    return results;
  } catch (error) {
    console.log(`   ⚠️  Kategori hatası: ${error.message}`);
    return [];
  }
}

// Taranacak Wikipedia kategorileri
export const WIKI_CATEGORIES = [
  'Yapay_zeka',
  'Bilgisayar_bilimi',
  'Makine_öğrenmesi',
  'Matematik',
  'Fizik',
  'Biyoloji',
  'Felsefe',
  'Türk_tarihi',
  'Türk_edebiyatı',
  'Astronomi',
  'Kimya',
  'Psikoloji',
  'Ekonomi',
  'Tıp',
  'Mühendislik',
  'Elektronik',
  'Robotik',
];
