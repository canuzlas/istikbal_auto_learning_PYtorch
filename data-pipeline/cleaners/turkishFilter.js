/**
 * İstikbal AI — Türkçe Dil Tespiti ve Kalite Filtresi
 * 
 * Gelen metinlerin Türkçe olup olmadığını tespit eder
 * ve düşük kaliteli içerikleri eler.
 */

// Türkçe'ye özgü karakterler ve yaygın kelimeler
const TURKISH_CHARS = /[çÇğĞıİöÖşŞüÜ]/;
const TURKISH_COMMON_WORDS = new Set([
  'bir', 'bu', 've', 'da', 'de', 'ile', 'için', 'olan', 'olarak',
  'gibi', 'daha', 'en', 'çok', 'her', 'ne', 'ama', 'ancak', 'ya',
  'hem', 'veya', 'kadar', 'sonra', 'önce', 'arasında', 'üzerinde',
  'altında', 'içinde', 'dışında', 'hakkında', 'göre', 'karşı',
  'tarafından', 'dolayı', 'yüzünden', 'rağmen', 'boyunca',
  'olan', 'olan', 'değil', 'var', 'yok', 'ise', 'olan',
  'olduğu', 'edilmiş', 'yapılan', 'olarak', 'olabilir',
  'gerekir', 'bulunmaktadır', 'yer', 'almaktadır',
  'başlayan', 'biten', 'gelen', 'giden', 'eden', 'olan',
  'türkiye', 'istanbul', 'ankara', 'dünya', 'zaman',
]);

/**
 * Metnin Türkçe olup olmadığını tespit et.
 * @param {string} text - Kontrol edilecek metin
 * @returns {{isTurkish: boolean, score: number, reason: string}}
 */
export function detectTurkish(text) {
  if (!text || text.length < 50) {
    return { isTurkish: false, score: 0, reason: 'Metin çok kısa' };
  }

  let score = 0;
  const reasons = [];

  // 1. Türkçe özel karakter kontrolü
  const turkishCharCount = (text.match(/[çÇğĞıİöÖşŞüÜ]/g) || []).length;
  const turkishCharRatio = turkishCharCount / text.length;

  if (turkishCharRatio > 0.01) {
    score += 40;
    reasons.push('Türkçe karakterler bulundu');
  } else if (turkishCharRatio > 0.005) {
    score += 20;
  }

  // 2. Türkçe kelime eşleşmesi
  const words = text.toLowerCase().split(/\s+/);
  const turkishWordCount = words.filter(w => TURKISH_COMMON_WORDS.has(w)).length;
  const turkishWordRatio = turkishWordCount / words.length;

  if (turkishWordRatio > 0.08) {
    score += 40;
    reasons.push('Türkçe kelime oranı yüksek');
  } else if (turkishWordRatio > 0.04) {
    score += 20;
  }

  // 3. Türkçe eklerin varlığı
  const turkishSuffixes = /(?:lar|ler|dır|dir|tır|tir|dır|mak|mek|arak|erek|ması|mesi|lığı|liği|ında|inde|ıyla|iyle)\b/gi;
  const suffixMatches = (text.match(turkishSuffixes) || []).length;
  const suffixRatio = suffixMatches / words.length;

  if (suffixRatio > 0.05) {
    score += 20;
    reasons.push('Türkçe ekler bulundu');
  } else if (suffixRatio > 0.02) {
    score += 10;
  }

  const isTurkish = score >= 50;

  return {
    isTurkish,
    score,
    reason: isTurkish
      ? reasons.join(', ')
      : 'Yeterli Türkçe göstergesi bulunamadı',
  };
}

/**
 * İçerik kalitesini değerlendir.
 * @param {string} text - Değerlendirilecek metin
 * @returns {{isQuality: boolean, score: number, reason: string}}
 */
export function assessQuality(text) {
  if (!text) {
    return { isQuality: false, score: 0, reason: 'Boş metin' };
  }

  let score = 100;
  const problems = [];

  // 1. Minimum uzunluk
  if (text.length < 200) {
    score -= 50;
    problems.push('Çok kısa (<200 karakter)');
  } else if (text.length < 500) {
    score -= 20;
  }

  // 2. Kelime çeşitliliği (unique kelime oranı)
  const words = text.toLowerCase().split(/\s+/).filter(w => w.length > 2);
  const uniqueWords = new Set(words);
  const diversityRatio = uniqueWords.size / Math.max(words.length, 1);

  if (diversityRatio < 0.3) {
    score -= 30;
    problems.push('Düşük kelime çeşitliliği (tekrar çok)');
  }

  // 3. Aşırı kısa cümle kontrolü (spam göstergesi)
  const sentences = text.split(/[.!?]+/).filter(s => s.trim().length > 0);
  const avgSentenceLength = text.length / Math.max(sentences.length, 1);

  if (avgSentenceLength < 20) {
    score -= 20;
    problems.push('Cümleler çok kısa');
  }

  // 4. Özel karakter oranı (spam/kod göstergesi)
  const specialChars = (text.match(/[^a-zA-ZçÇğĞıİöÖşŞüÜ0-9\s.,;:!?'"()\-]/g) || []).length;
  const specialRatio = specialChars / text.length;

  if (specialRatio > 0.15) {
    score -= 25;
    problems.push('Çok fazla özel karakter');
  }

  // 5. URL/link yoğunluğu
  const urlCount = (text.match(/https?:\/\/\S+/g) || []).length;
  if (urlCount > 5) {
    score -= 15;
    problems.push('Çok fazla URL');
  }

  const isQuality = score >= 50;

  return {
    isQuality,
    score: Math.max(0, score),
    reason: isQuality
      ? 'Kalite yeterli'
      : problems.join(', '),
  };
}

/**
 * Tam filtre pipeline'ı: Türkçe tespiti + kalite kontrolü.
 * @param {string} text
 * @returns {{pass: boolean, turkishScore: number, qualityScore: number, reason: string}}
 */
export function filterContent(text) {
  const lang = detectTurkish(text);
  if (!lang.isTurkish) {
    return { pass: false, turkishScore: lang.score, qualityScore: 0, reason: `Dil: ${lang.reason}` };
  }

  const quality = assessQuality(text);
  if (!quality.isQuality) {
    return { pass: false, turkishScore: lang.score, qualityScore: quality.score, reason: `Kalite: ${quality.reason}` };
  }

  return {
    pass: true,
    turkishScore: lang.score,
    qualityScore: quality.score,
    reason: 'Geçti',
  };
}
