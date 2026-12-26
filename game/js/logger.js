// Olay kaydı: kuyruğa yazar, toplu gönderir, gönderilemeyeni saklayıp yeniden dener.
(function () {
  const C = window.CONFIG;
  const QUEUE = 'kv_queue';
  const ARCHIVE = 'kv_archive';
  const COLUMNS = ['event_id', 'player_id', 'session_id', 'attempt_id', 'timestamp', 'event',
    'level', 'x', 'y', 'difficulty', 'reaction_ms', 'experience', 'device', 'ab_group', 'game_version'];

  function uuid() {
    if (window.crypto && crypto.randomUUID) return crypto.randomUUID();
    // Güvenli olmayan bağlantıda (yerel ağ IP'si gibi) randomUUID yoktur.
    return '10000000-1000-4000-8000-100000000000'.replace(/[018]/g, c =>
      (Number(c) ^ (crypto.getRandomValues(new Uint8Array(1))[0] & (15 >> (Number(c) / 4)))).toString(16));
  }

  const store = {
    get(key, fallback) {
      try {
        const v = localStorage.getItem(key);
        return v === null ? fallback : JSON.parse(v);
      } catch (e) { return fallback; }
    },
    set(key, value) {
      try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) { /* depolama kapalı ya da dolu */ }
    }
  };

  let playerId = store.get('kv_player_id', null);
  if (!playerId) { playerId = uuid(); store.set('kv_player_id', playerId); }
  const sessionId = uuid();

  let abGroup = null;
  if (C.ROUND === 2) {
    abGroup = store.get('kv_ab_group', null);
    if (!abGroup) {
      abGroup = Math.random() < 0.5 ? 'acik' : 'kapali';
      store.set('kv_ab_group', abGroup);
    }
  }

  let queue = store.get(QUEUE, []);
  let sending = false;
  // Bilgisayarda yapılan testler (localhost) gerçek tabloya yazılmaz; yalnızca tarayıcıda tutulur.
  const isLocal = ['localhost', '127.0.0.1', '[::1]', ''].includes(location.hostname);
  const enabled = () => Boolean(C.SUPABASE_URL && C.SUPABASE_ANON_KEY) && !isLocal;

  function post(rows) {
    const headers = {
      apikey: C.SUPABASE_ANON_KEY,
      'Content-Type': 'application/json',
      Prefer: 'return=minimal'
    };
    // Eski tip "anon" anahtar bir JWT'dir (eyJ... ile başlar) ve Authorization'a da konur.
    // Yeni tip "sb_publishable_..." anahtar yalnızca apikey başlığında gönderilir.
    if (C.SUPABASE_ANON_KEY.startsWith('eyJ')) headers.Authorization = `Bearer ${C.SUPABASE_ANON_KEY}`;
    return fetch(`${C.SUPABASE_URL.replace(/\/+$/, '')}/rest/v1/${C.TABLE}`, {
      method: 'POST',
      keepalive: true, // sekme kapanırken de gönderilsin
      headers,
      body: JSON.stringify(rows)
    });
  }

  function remove(rows) {
    const ids = new Set(rows.map(r => r.event_id));
    queue = queue.filter(r => !ids.has(r.event_id));
    store.set(QUEUE, queue);
  }

  async function flush() {
    if (!enabled() || sending || queue.length === 0) return;
    sending = true;
    try {
      const batch = queue.slice(0, 100);
      const res = await post(batch);
      if (res.ok) {
        remove(batch);
      } else if (res.status === 409) {
        // Partide daha önce yazılmış bir satır var: tek tek gönder.
        for (const row of batch) {
          const one = await post([row]);
          if (one.ok || one.status === 409) remove([row]);
        }
      } else {
        console.warn('Kayıt gönderilemedi', res.status, await res.text());
      }
    } catch (e) {
      console.warn('Bağlantı yok, sonra tekrar denenecek', e);
    } finally {
      sending = false;
    }
  }

  function log(event, data) {
    const row = {};
    COLUMNS.forEach(c => { row[c] = null; }); // toplu eklemede her satırda aynı sütunlar olmalı
    Object.assign(row, data, {
      event_id: uuid(),
      player_id: playerId,
      session_id: sessionId,
      timestamp: Date.now(),
      event,
      ab_group: abGroup,
      game_version: C.GAME_VERSION
    });
    queue.push(row);
    store.set(QUEUE, queue);
    if (!enabled() || location.search.includes('debug')) {
      const archive = store.get(ARCHIVE, []);
      archive.push(row);
      store.set(ARCHIVE, archive.slice(-5000));
    }
    if (event !== 'jump') flush();
    return row;
  }

  function downloadCsv() {
    const cell = v => (v === null || v === undefined) ? '' : String(v);
    const rows = store.get(ARCHIVE, []);
    const text = [COLUMNS.join(',')].concat(rows.map(r => COLUMNS.map(c => cell(r[c])).join(','))).join('\n');
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
    a.download = 'events_yerel.csv';
    a.click();
    URL.revokeObjectURL(a.href);
  }

  setInterval(flush, 3000);
  window.addEventListener('pagehide', () => { sending = false; flush(); });

  window.Logger = { log, flush, uuid, store, downloadCsv, playerId, sessionId, abGroup, COLUMNS };
})();
