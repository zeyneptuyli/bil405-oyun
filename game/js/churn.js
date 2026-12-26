// Oyun içi churn tahmini: ml/on_isleme.py ile AYNI öznitelikleri hesaplar ve
// game/js/model.js içindeki lojistik regresyonla bırakma olasılığını verir.
(function () {
  const STATS_KEY = 'kv_stats';
  const { store } = window.Logger;

  function emptyStats() {
    return { attempts: 0, deaths: 0, levelsCompleted: 0, playTime: 0, consecutiveDeaths: 0,
      prevOutcome: 'yok', perLevel: {} };
  }

  const missing = v => v === null || v === undefined || Number.isNaN(v);

  // Python Pipeline'ının aynısı: imputer -> (ordinal/one-hot) -> scaler -> w·x + b -> sigmoid
  function predict(features, model = window.CHURN_MODEL) {
    if (!model) return null;
    const x = [];
    model.numeric.forEach(f => {
      const v = missing(features[f.name]) ? f.median : Number(features[f.name]);
      x.push((v - f.mean) / f.scale);
    });
    model.ordinal.forEach(f => {
      const raw = missing(features[f.name]) ? f.fill : String(features[f.name]);
      const code = f.categories.indexOf(raw); // bilinmeyen -> -1 (Python: unknown_value=-1)
      x.push((code - f.mean) / f.scale);
    });
    model.nominal.forEach(f => {
      const raw = missing(features[f.name]) ? f.fill : String(features[f.name]);
      f.categories.forEach(c => x.push(raw === c ? 1 : 0));
    });
    const z = x.reduce((sum, v, i) => sum + v * model.coef[i], model.intercept);
    return 1 / (1 + Math.exp(-z));
  }

  // Bir deneme sırasında toplanan bilgiler.
  function startAttempt(level, startTs) {
    return { level, startTs, jumps: 0, powerups: 0, reactions: [] };
  }

  // Deneme bitince (ölüm ya da bölüm sonu) öznitelikleri üretir ve oyuncu istatistiklerini günceller.
  function finishAttempt(attempt, endTs, outcome, survey) {
    const s = store.get(STATS_KEY, emptyStats());
    const lv = s.perLevel[attempt.level] || { attempts: 0, deaths: 0 };
    const died = outcome === 'death' ? 1 : 0;
    const duration = (endTs - attempt.startTs) / 1000;
    const features = {
      level: attempt.level,
      attempt_no: s.attempts + 1,
      attempt_in_level: lv.attempts + 1,
      duration_s: duration,
      died,
      jumps: attempt.jumps,
      jumps_per_s: duration > 0 ? attempt.jumps / duration : null,
      powerups: attempt.powerups,
      mean_reaction_ms: attempt.reactions.length
        ? attempt.reactions.reduce((a, b) => a + b, 0) / attempt.reactions.length : null,
      consecutive_deaths: died ? s.consecutiveDeaths + 1 : 0,
      deaths_in_level_so_far: lv.deaths + died,
      deaths_so_far: s.deaths + died,
      levels_completed_so_far: s.levelsCompleted + (1 - died),
      play_time_so_far_s: s.playTime + duration,
      experience: survey.experience,
      device: survey.device,
      prev_outcome: s.prevOutcome
    };

    s.attempts += 1;
    s.deaths += died;
    s.levelsCompleted += 1 - died;
    s.playTime += duration;
    s.consecutiveDeaths = features.consecutive_deaths;
    s.prevOutcome = outcome;
    s.perLevel[attempt.level] = { attempts: lv.attempts + 1, deaths: lv.deaths + died };
    store.set(STATS_KEY, s);

    return { features, probability: predict(features) };
  }

  window.Churn = { predict, startAttempt, finishAttempt };
})();
