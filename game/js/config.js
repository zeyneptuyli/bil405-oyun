// Oyunun tüm ayarları burada. Veritabanı bilgileri gelince yalnızca bu dosya değişir.
window.CONFIG = {
  // Supabase > Project Settings > API. Boşsa olaylar yalnızca tarayıcıda tutulur.
  SUPABASE_URL: 'https://xqshedlsmzngyiszoeoj.supabase.co',
  // Yalnızca "publishable" (sb_publishable_...) ya da eski tip "anon public" anahtar.
  // "secret" / "service_role" anahtarını ASLA buraya koyma: oyunun kodunu herkes görebilir.
  SUPABASE_ANON_KEY: 'sb_publishable_YFCZHnyP65Q073r5ZWlkSg_Q2Enjx9b',
  TABLE: 'events',

  // Verileri ayırmak için: 'pilot', 'tur1', 'tur2'
  GAME_VERSION: 'tur1',

  // 1: herkeste zorluk sabit, ab_group boş.
  // 2: oyuncular rastgele 'acik' / 'kapali' gruplarına ayrılır.
  ROUND: 1,

  BASE_DIFFICULTY: 1.0,

  // Dinamik zorluk (yalnızca ROUND 2 ve "acik" grup): bırakma olasılığı model eşiğini aşınca
  // difficulty STEP kadar düşer, MIN'in altına inmez. Eşik game/js/model.js içinde.
  DDA: { STEP: 0.15, MIN: 0.6 },

  CONSENT_TEXT: 'Oyun içi hareketlerin (zıplama, ölüm, süre vb.) anonim olarak bir ders projesinde kullanılacak. ' +
    'İsim, e-posta veya kişisel bilgi alınmaz. İstediğin zaman oyunu bırakabilirsin.'
};

// Test için: ?debug&round=2 adresiyle 2. tur davranışı denenir (yalnızca hata ayıklama modunda).
(function () {
  const p = new URLSearchParams(location.search);
  if (p.has('debug') && p.get('round')) window.CONFIG.ROUND = Number(p.get('round'));
})();
