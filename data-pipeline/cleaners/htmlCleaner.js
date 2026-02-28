/**
 * İstikbal AI — HTML Temizleyici Modülü
 * 
 * Gelen metinden HTML etiketlerini, referans numaralarını,
 * ve gereksiz boşlukları temizleyerek saf metin üretir.
 */

/**
 * Ham metni temizler: HTML kalıntılarını, referansları ve fazla boşlukları siler.
 * @param {string} rawText - Temizlenecek ham metin
 * @returns {string} Temizlenmiş saf metin
 */
export function cleanHtml(rawText) {
  if (!rawText || typeof rawText !== 'string') {
    return '';
  }

  let cleaned = rawText;

  // 1. Kalan HTML etiketlerini kaldır
  cleaned = cleaned.replace(/<[^>]*>/g, '');

  // 2. HTML entity'lerini çöz
  const entities = {
    '&amp;': '&',
    '&lt;': '<',
    '&gt;': '>',
    '&quot;': '"',
    '&#039;': "'",
    '&apos;': "'",
    '&nbsp;': ' ',
    '&ndash;': '–',
    '&mdash;': '—',
    '&laquo;': '«',
    '&raquo;': '»',
    '&hellip;': '…',
  };
  for (const [entity, char] of Object.entries(entities)) {
    cleaned = cleaned.replaceAll(entity, char);
  }
  // Sayısal entity'ler (&#123; gibi)
  cleaned = cleaned.replace(/&#(\d+);/g, (_, code) => String.fromCharCode(Number(code)));

  // 3. Wikipedia referans numaralarını kaldır [1], [2], [kaynak belirtilmeli] vb.
  cleaned = cleaned.replace(/\[\d+\]/g, '');
  cleaned = cleaned.replace(/\[kaynak[^\]]*\]/gi, '');
  cleaned = cleaned.replace(/\[açıklama[^\]]*\]/gi, '');
  cleaned = cleaned.replace(/\[düzenle\]/gi, '');

  // 4. Birden fazla boş satırı tek boş satıra indir
  cleaned = cleaned.replace(/\n{3,}/g, '\n\n');

  // 5. Satır sonu boşluklarını temizle
  cleaned = cleaned.replace(/[ \t]+$/gm, '');

  // 6. Birden fazla boşluğu tekleştir (satır başı hariç)
  cleaned = cleaned.replace(/([^\n]) {2,}/g, '$1 ');

  // 7. Baş ve sondaki boşlukları temizle
  cleaned = cleaned.trim();

  return cleaned;
}
