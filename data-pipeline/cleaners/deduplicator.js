/**
 * İstikbal AI — İçerik Dedup Modülü
 * 
 * SimHash tabanlı yakın-tekrar tespiti.
 * Daha önce kaydedilmiş içeriklerin hash'lerini tutarak
 * aynı veya çok benzer içerikleri engeller.
 */

import { createHash } from 'node:crypto';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

const HASH_STORE_PATH = join(__dirname, '..', '.dedup_hashes.json');

// Bellekteki hash seti
let hashStore = new Set();

/**
 * Metnin SimHash'ini hesapla (basitleştirilmiş).
 * Metin üzerinde n-gram'lar kullanarak benzerlik hash'i üretir.
 */
function computeSimHash(text, ngramSize = 3) {
  const normalized = text.toLowerCase().replace(/\s+/g, ' ').trim();
  const words = normalized.split(' ');

  // N-gram'lar oluştur
  const ngrams = [];
  for (let i = 0; i <= words.length - ngramSize; i++) {
    ngrams.push(words.slice(i, i + ngramSize).join(' '));
  }

  if (ngrams.length === 0) return '0';

  // Her n-gram için hash hesapla ve bit vektörü birleştir
  const bitCount = 64;
  const vector = new Array(bitCount).fill(0);

  for (const ngram of ngrams) {
    const hash = createHash('md5').update(ngram).digest('hex');
    // Hash'i bit vektörüne dönüştür
    for (let i = 0; i < bitCount; i++) {
      const hexIdx = Math.floor(i / 4);
      const bitIdx = i % 4;
      const bit = (parseInt(hash[hexIdx], 16) >> bitIdx) & 1;
      vector[i] += bit ? 1 : -1;
    }
  }

  // Bit vektörünü hash'e dönüştür
  let simhash = '';
  for (let i = 0; i < bitCount; i++) {
    simhash += vector[i] >= 0 ? '1' : '0';
  }

  return simhash;
}

/**
 * İki SimHash arasındaki Hamming mesafesini hesapla.
 */
function hammingDistance(hash1, hash2) {
  if (hash1.length !== hash2.length) return Infinity;
  let distance = 0;
  for (let i = 0; i < hash1.length; i++) {
    if (hash1[i] !== hash2[i]) distance++;
  }
  return distance;
}

/**
 * Hash deposunu diskten yükle.
 */
export async function loadHashes() {
  try {
    const data = await readFile(HASH_STORE_PATH, 'utf-8');
    const arr = JSON.parse(data);
    hashStore = new Set(arr);
    console.log(`   📦 Dedup: ${hashStore.size} hash yüklendi`);
  } catch {
    hashStore = new Set();
  }
}

/**
 * Hash deposunu diske kaydet.
 */
export async function saveHashes() {
  try {
    await writeFile(HASH_STORE_PATH, JSON.stringify([...hashStore]), 'utf-8');
  } catch (error) {
    console.log(`   ⚠️  Dedup hash kayıt hatası: ${error.message}`);
  }
}

/**
 * İçeriğin daha önce görülüp görülmediğini kontrol et.
 * @param {string} text - Kontrol edilecek metin
 * @param {number} threshold - Benzerlik eşiği (Hamming mesafesi, düşük=benzer)
 * @returns {{isDuplicate: boolean, similarity: number}}
 */
export function checkDuplicate(text, threshold = 5) {
  const hash = computeSimHash(text);

  // Tam eşleşme
  if (hashStore.has(hash)) {
    return { isDuplicate: true, similarity: 1.0 };
  }

  // Yakın eşleşme (Hamming mesafesi ile)
  for (const existing of hashStore) {
    const distance = hammingDistance(hash, existing);
    if (distance <= threshold) {
      const similarity = 1 - (distance / 64);
      return { isDuplicate: true, similarity };
    }
  }

  // Yeni içerik — hash'i kaydet
  hashStore.add(hash);
  return { isDuplicate: false, similarity: 0 };
}

/**
 * Hash deposundaki kayıt sayısını döndür.
 */
export function getHashCount() {
  return hashStore.size;
}
