/**
 * İstikbal AI — Kaynak Zamanlayıcısı
 * 
 * Veri kaynaklarını round-robin + öncelik sırasıyla döndürür.
 * Her kaynak için rate-limit ve backoff yönetimi sağlar.
 */

const DEFAULT_SOURCES = [
  { id: 'wikipedia_random', type: 'academic', priority: 3, cooldown: 10000,  label: 'Wikipedia Rastgele' },
  { id: 'wikipedia_cat',    type: 'academic', priority: 2, cooldown: 15000,  label: 'Wikipedia Kategori' },
  { id: 'news_rss',         type: 'news',     priority: 3, cooldown: 60000,  label: 'Haber RSS' },
  { id: 'web_crawl',        type: 'general',  priority: 1, cooldown: 30000,  label: 'Web Kazıma' },
];

export class Scheduler {
  constructor(sources = DEFAULT_SOURCES) {
    this.sources = sources.map(s => ({
      ...s,
      lastRun: 0,
      failCount: 0,
      successCount: 0,
      totalItems: 0,
    }));
    this.currentIndex = 0;
    this.categoryIndex = 0;
  }

  /**
   * Sıradaki çalıştırılabilir kaynağı döndür.
   * @returns {Object|null} Kaynak nesnesi veya null (hiçbiri hazır değilse)
   */
  next() {
    const now = Date.now();
    
    // Önceliğe göre sırala
    const sorted = [...this.sources]
      .filter(s => {
        const effectiveCooldown = s.cooldown * Math.pow(2, Math.min(s.failCount, 5));
        return now - s.lastRun >= effectiveCooldown;
      })
      .sort((a, b) => b.priority - a.priority);

    if (sorted.length === 0) return null;

    // En yüksek öncelikli hazır kaynağı döndür
    const source = sorted[0];
    source.lastRun = now;
    return source;
  }

  /**
   * Kaynağı başarılı olarak işaretle.
   */
  markSuccess(sourceId, itemCount = 0) {
    const source = this.sources.find(s => s.id === sourceId);
    if (source) {
      source.failCount = 0;
      source.successCount++;
      source.totalItems += itemCount;
    }
  }

  /**
   * Kaynağı başarısız olarak işaretle (backoff uygula).
   */
  markFailed(sourceId) {
    const source = this.sources.find(s => s.id === sourceId);
    if (source) {
      source.failCount++;
    }
  }

  /**
   * Tüm kaynakların durumunu döndür.
   */
  getStatus() {
    return this.sources.map(s => ({
      id: s.id,
      label: s.label,
      priority: s.priority,
      failCount: s.failCount,
      successCount: s.successCount,
      totalItems: s.totalItems,
      cooldownMs: s.cooldown * Math.pow(2, Math.min(s.failCount, 5)),
      readyIn: Math.max(0, (s.lastRun + s.cooldown * Math.pow(2, Math.min(s.failCount, 5))) - Date.now()),
    }));
  }

  /**
   * Bir sonraki Wikipedia kategorisini al (round-robin).
   */
  nextCategory(categories) {
    const cat = categories[this.categoryIndex % categories.length];
    this.categoryIndex++;
    return cat;
  }
}
