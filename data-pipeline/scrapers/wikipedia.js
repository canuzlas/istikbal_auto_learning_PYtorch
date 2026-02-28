/**
 * İstikbal AI — Wikipedia Scraper Modülü
 *
 * Verilen bir Wikipedia URL'sinden makale başlığını ve ana gövde metnini çeker.
 * HTML'den arındırılmış saf metin döndürür.
 */

import axios from "axios";
import * as cheerio from "cheerio";
import { cleanHtml } from "../cleaners/htmlCleaner.js";

/**
 * Wikipedia makalesini çeker ve temizlenmiş metni döndürür.
 * @param {string} url - Wikipedia makale URL'si
 * @returns {Promise<{title: string, content: string}>} Makale başlığı ve temiz metin
 */
export async function scrapeWikipedia(url) {
  console.log(`🌐 Wikipedia makalesi çekiliyor: ${url}`);

  const { data: html } = await axios.get(url, {
    headers: {
      "User-Agent": "IstikbalAI/1.0 (Local Research Bot; contact: dev@istikbal.local)",
      "Accept-Language": "tr-TR,tr;q=0.9,en;q=0.8",
    },
    timeout: 15000,
  });

  const $ = cheerio.load(html);

  // Makale başlığı
  const title = $("#firstHeading").text().trim() || "Başlıksız";

  // Gereksiz bölümleri kaldır
  const selectorsToRemove = [
    ".mw-editsection", // [düzenle] linkleri
    ".reference", // Referans numaraları [1], [2]
    ".reflist", // Kaynakça listesi
    ".navbox", // Navigasyon kutuları
    ".sidebar", // Yan panel kutuları
    ".infobox", // Bilgi kutuları
    ".toc", // İçindekiler tablosu
    ".mw-jump-link", // Atla linkleri
    ".noprint", // Yazdırılmayan öğeler
    "table", // Tüm tablolar
    "style", // Stil blokları
    "script", // Script blokları
    ".mw-empty-elt", // Boş öğeler
    "#coordinates", // Koordinatlar
    ".hatnote", // Üst not kutuları
    ".thumb", // Küçük resimler
    ".gallery", // Galeriler
  ];

  selectorsToRemove.forEach((selector) => $(selector).remove());

  // Ana içerik alanı
  const contentDiv = $("#mw-content-text .mw-parser-output");

  if (!contentDiv.length) {
    throw new Error("Wikipedia makale içeriği bulunamadı. URL doğru mu?");
  }

  // Paragraf ve başlıkları topla
  const sections = [];
  contentDiv.children("p, h2, h3, h4").each((_, el) => {
    const tag = $(el).prop("tagName").toLowerCase();
    const text = $(el).text().trim();

    if (!text) return;

    if (tag.startsWith("h")) {
      // Başlıkları temizle ([düzenle] gibi kalıntıları sil)
      const cleanTitle = text.replace(/\[.*?\]/g, "").trim();
      if (cleanTitle) {
        sections.push(`\n## ${cleanTitle}\n`);
      }
    } else {
      sections.push(text);
    }
  });

  const rawContent = sections.join("\n\n");
  const content = cleanHtml(rawContent);

  console.log(`✅ Makale çekildi: "${title}" (${content.length} karakter)`);

  return { title, content };
}
