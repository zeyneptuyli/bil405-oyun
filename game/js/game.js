// "Kıvılcım'ın Yolu": Phaser 3 platform oyunu.
(function () {
  const W = 800, H = 450, FLOOR = 400;
  const SPEED = 220, JUMP = -520, GRAVITY = 1200;
  const SEE_DISTANCE = 260; // engel bu kadar yaklaşınca "göründü" sayılır
  const { log, store, uuid } = window.Logger;
  const $ = id => document.getElementById(id);

  // Dinamik zorluk yalnızca 2. turda ve "acik" A/B grubunda çalışır; 1. turda oyun hiç değişmez.
  const DDA = window.CONFIG.DDA;
  const ddaActive = window.CONFIG.ROUND === 2 && window.Logger.abGroup === 'acik' && Boolean(window.CHURN_MODEL);

  const state = {
    level: store.get('kv_level', 0),
    difficulty: ddaActive ? store.get('kv_difficulty', window.CONFIG.BASE_DIFFICULTY) : window.CONFIG.BASE_DIFFICULTY,
    survey: store.get('kv_survey', null),
    attemptId: null,
    attempt: null, // churn öznitelikleri için o denemenin sayaçları
    touch: { left: false, right: false, jump: false }
  };
  const debug = new URLSearchParams(location.search).has('debug');
  // Test için: ?debug&level=6 doğrudan 6. bölümden başlatır.
  const params = new URLSearchParams(location.search);
  if (params.has('debug') && params.get('level')) state.level = Number(params.get('level')) - 1;
  if (!window.LEVELS[state.level]) state.level = 0;

  // ---- Ekran katmanı ------------------------------------------------------
  let onContinue = null;
  let readyAt = 0;

  function showPanel(title, text, button, action) {
    $('panel-title').textContent = title;
    $('panel-text').textContent = text;
    $('panel-button').textContent = button;
    $('panel').hidden = false;
    onContinue = action;
    readyAt = performance.now() + 500; // zıplama tuşuyla yanlışlıkla geçilmesin
  }

  function proceed() {
    if (!onContinue || performance.now() < readyAt) return;
    const action = onContinue;
    onContinue = null;
    $('panel').hidden = true;
    $('panel-button').blur();
    action();
  }

  // ---- Oyun sahnesi -------------------------------------------------------
  class Play extends Phaser.Scene {
    constructor() { super('play'); }

    create() {
      this.makeTextures();
      this.cursors = this.input.keyboard.createCursorKeys();
      this.keys = this.input.keyboard.addKeys('A,D,W');
      this.running = false;
      this.build();
      if (this.autoStart) return; // "Tekrar dene" / "Devam": deneme update'te başlar
      if (state.survey) this.offerStart();
      else $('survey').hidden = false;
    }

    makeTextures() {
      const draw = (key, w, h, paint) => {
        if (this.textures.exists(key)) return;
        const g = this.make.graphics({ add: false });
        paint(g);
        g.generateTexture(key, w, h);
        g.destroy();
      };
      draw('hero', 26, 30, g => {
        g.fillStyle(0xffb02e).fillRoundedRect(0, 0, 26, 30, 8);
        g.fillStyle(0x1b1b2f).fillCircle(16, 11, 3).fillCircle(22, 11, 3);
      });
      draw('ground', 32, 32, g => {
        g.fillStyle(0x3d5a80).fillRect(0, 0, 32, 32);
        g.fillStyle(0x98c1d9).fillRect(0, 0, 32, 5);
      });
      draw('spike', 24, 20, g => g.fillStyle(0xe0e1dd).fillTriangle(0, 20, 12, 0, 24, 20));
      draw('saw', 34, 34, g => {
        g.fillStyle(0xc9184a);
        for (let i = 0; i < 8; i++) {
          const a = i * Math.PI / 4;
          g.fillCircle(17 + Math.cos(a) * 12, 17 + Math.sin(a) * 12, 5);
        }
        g.fillCircle(17, 17, 12);
        g.fillStyle(0x1b1b2f).fillCircle(17, 17, 4);
      });
      draw('enemy', 30, 26, g => {
        g.fillStyle(0x9d4edd).fillRoundedRect(0, 0, 30, 26, 10);
        g.fillStyle(0xffffff).fillCircle(9, 10, 4).fillCircle(21, 10, 4);
      });
      draw('shield', 24, 24, g => {
        g.lineStyle(3, 0x4cc9f0).strokeCircle(12, 12, 10);
        g.fillStyle(0x4cc9f0).fillCircle(12, 12, 4);
      });
      draw('flag', 30, 80, g => {
        g.fillStyle(0xe0e1dd).fillRect(0, 0, 4, 80);
        g.fillStyle(0x80ed99).fillTriangle(4, 2, 30, 14, 4, 28);
      });
    }

    build() {
      const level = window.LEVELS[state.level];
      const d = state.difficulty;
      const items = level.items.filter(i => !i.min || d >= i.min);
      this.levelData = level;
      this.hazardMarks = [];
      this.movers = [];
      this.enemies = [];
      this.saws = [];

      this.physics.world.setBounds(0, -200, level.width, H + 400);
      this.physics.world.setBoundsCollision(true, true, false, false);
      this.cameras.main.setBounds(0, 0, level.width, H).setBackgroundColor('#1b1b2f');

      this.solids = this.physics.add.staticGroup();
      this.deadly = this.physics.add.group({ allowGravity: false, immovable: true });
      const powerups = this.physics.add.group({ allowGravity: false });

      // Boşluk genişliği difficulty ile büyür/küçülür.
      const gapScale = 0.75 + 0.25 * d;
      const holes = [];
      items.forEach(i => {
        if (i.type === 'gap') holes.push([i.x, i.x + Math.round(i.w * gapScale)]);
        if (i.type === 'mover') holes.push([i.x, i.x + Math.round(i.range * gapScale)]);
      });
      holes.sort((a, b) => a[0] - b[0]);
      let from = 0;
      holes.concat([[level.width, level.width]]).forEach(([start, end]) => {
        if (start > from) {
          const ground = this.add.tileSprite(from, FLOOR, start - from, H - FLOOR, 'ground').setOrigin(0);
          this.physics.add.existing(ground, true);
          this.solids.add(ground);
        }
        from = Math.max(from, end);
        if (start < level.width) this.hazardMarks.push({ x: start });
      });

      const moverBodies = this.physics.add.group({ allowGravity: false, immovable: true });
      items.forEach(i => {
        if (i.type === 'spike') {
          for (let k = 0; k < i.n; k++) {
            const s = this.deadly.create(i.x + k * 24 + 12, FLOOR - 10, 'spike');
            s.body.setSize(14, 14).setOffset(5, 6);
          }
          this.hazardMarks.push({ x: i.x });
        } else if (i.type === 'saw') {
          const s = this.deadly.create(i.x, FLOOR - 20, 'saw');
          s.body.setCircle(13, 4, 4);
          s.setVelocityY(-i.speed * d);
          this.saws.push({ sprite: s, top: FLOOR - 20 - i.range, bottom: FLOOR - 20, speed: i.speed * d });
          this.hazardMarks.push({ x: i.x });
        } else if (i.type === 'enemy') {
          const s = this.deadly.create(i.x, FLOOR - 13, 'enemy');
          s.body.setSize(24, 22);
          s.setVelocityX(-i.speed * d);
          this.enemies.push({ sprite: s, min: i.x - i.range, max: i.x + i.range, speed: i.speed * d });
          this.hazardMarks.push({ x: i.x - i.range });
        } else if (i.type === 'mover') {
          const end = i.x + Math.round(i.range * gapScale);
          const p = this.add.tileSprite(i.x + 50, FLOOR + 8, 100, 16, 'ground');
          moverBodies.add(p);
          p.body.setAllowGravity(false).setImmovable(true);
          p.body.setVelocityX(i.speed * d);
          this.movers.push({ sprite: p, min: i.x + 50, max: end - 50, speed: i.speed * d });
        } else if (i.type === 'shield') {
          powerups.create(i.x, FLOOR - 30, 'shield');
        }
      });

      this.add.image(level.width - 80, FLOOR - 40, 'flag');
      this.goalX = level.width - 80;

      this.hero = this.physics.add.sprite(80, FLOOR - 40, 'hero');
      this.hero.setCollideWorldBounds(true).setGravityY(GRAVITY);
      this.cameras.main.startFollow(this.hero, true, 1, 1, -150, 0);
      this.physics.add.collider(this.hero, this.solids);
      // Platformun üstündeki oyuncu platformla birlikte taşınır.
      this.physics.add.collider(this.hero, moverBodies, (hero, platform) => {
        if (hero.body.touching.down) { this.riding = platform; this.ridingAt = this.time.now; }
      });
      this.physics.add.overlap(this.hero, this.deadly, () => this.hit());
      this.physics.add.overlap(this.hero, powerups, (hero, p) => {
        p.destroy();
        this.shielded = true;
        hero.setTint(0x4cc9f0);
        this.record('powerup');
      });

      const hud = { fontFamily: 'sans-serif', fontSize: '16px', color: '#e0e1dd' };
      this.add.text(12, 10, `Bölüm ${state.level + 1}/${window.LEVELS.length}: ${level.name}`, hud).setScrollFactor(0);

      this.shielded = false;
      this.riding = null;
      this.ridingAt = -1000;
      this.safeUntil = 0;
      this.lastGround = 0;
      this.jumpPressed = 0;
      this.jumpWasDown = false;
      this.physics.pause();
    }

    record(event, extra) {
      const a = state.attempt;
      if (a && event === 'jump') {
        a.jumps += 1;
        if (extra && extra.reaction_ms !== null && extra.reaction_ms !== undefined) a.reactions.push(extra.reaction_ms);
      }
      if (a && event === 'powerup') a.powerups += 1;
      return log(event, Object.assign({
        attempt_id: state.attemptId,
        level: state.level + 1,
        x: this.hero ? Math.round(this.hero.x) : null,
        y: this.hero ? Math.round(Math.min(this.hero.y, H)) : null,
        difficulty: state.difficulty,
        experience: state.survey.experience,
        device: state.survey.device
      }, extra));
    }

    offerStart() {
      showPanel(`Bölüm ${state.level + 1}: ${this.levelData.name}`,
        document.body.classList.contains('touch') || window.matchMedia('(pointer: coarse)').matches
          ? 'Yürü: ◀ ▶ düğmeleri. Zıpla: ▲ düğmesi. Yeşil bayrağa ulaş!'
          : 'Yürü: ← → veya A D. Zıpla: boşluk, ↑ veya W. Yeşil bayrağa ulaş!',
        'Başla', () => this.begin());
    }

    begin() {
      // Her "Başla / Tekrar dene" yeni bir denemedir.
      state.attemptId = uuid();
      this.running = true;
      this.input.keyboard.resetKeys();
      this.jumpWasDown = false;
      this.physics.resume();
      state.attempt = null;
      const row = this.record('level_start');
      state.attempt = window.Churn.startAttempt(state.level + 1, row.timestamp);
    }

    // Deneme bitti: bırakma olasılığını hesapla; 2. turda "acik" grupta eşik aşılırsa zorluğu düşür.
    assess(endRow, outcome) {
      if (!state.attempt) return '';
      const { features, probability } = window.Churn.finishAttempt(state.attempt, endRow.timestamp, outcome, state.survey);
      state.attempt = null;
      if (probability === null) return '';
      const model = window.CHURN_MODEL;
      const before = state.difficulty;
      if (ddaActive && probability >= model.threshold) {
        state.difficulty = Math.max(DDA.MIN, Math.round((state.difficulty - DDA.STEP) * 100) / 100);
        store.set('kv_difficulty', state.difficulty);
      }
      if (debug) {
        (window.__kv.featureLog = window.__kv.featureLog || []).push({ attempt_id: endRow.attempt_id, features, probability });
        return ` [p=${probability.toFixed(2)}, eşik ${model.threshold.toFixed(2)}, zorluk ${before} → ${state.difficulty}]`;
      }
      return '';
    }

    rebuild() {
      this.scene.restart();
    }

    hit() {
      if (!this.running || this.time.now < this.safeUntil) return;
      if (this.shielded) {
        this.shielded = false;
        this.safeUntil = this.time.now + 1200;
        this.hero.clearTint();
        return;
      }
      this.die();
    }

    die() {
      this.running = false;
      const info = this.assess(this.record('death'), 'death');
      this.physics.pause();
      this.hero.setTint(0xff4d6d);
      showPanel('Yandın!', 'Aynı bölümü yeniden deneyebilirsin.' + info, 'Tekrar dene',
        () => { this.autoStart = true; this.rebuild(); });
    }

    win() {
      this.running = false;
      const info = this.assess(this.record('level_complete'), 'complete');
      this.physics.pause();
      const last = state.level === window.LEVELS.length - 1;
      if (last) {
        this.record('game_complete');
        store.set('kv_level', 0);
        showPanel('Oyunu bitirdin! 🎉', 'Katıldığın için teşekkürler. Sekmeyi kapatabilirsin.', 'Baştan oyna',
          () => { state.level = 0; this.autoStart = true; this.rebuild(); });
        return;
      }
      showPanel('Bölüm tamam!', 'Sıradaki bölüm hazır.' + info, 'Devam',
        () => { state.level += 1; store.set('kv_level', state.level); this.autoStart = true; this.rebuild(); });
    }

    update(time) {
      // Yeniden kurulan sahnede oyuncu butona zaten bastıysa doğrudan başla.
      if (this.autoStart) { this.autoStart = false; this.begin(); }
      if (!this.running) return;

      const body = this.hero.body;
      const left = this.cursors.left.isDown || this.keys.A.isDown || state.touch.left;
      const right = this.cursors.right.isDown || this.keys.D.isDown || state.touch.right;
      const jump = this.cursors.space.isDown || this.cursors.up.isDown || this.keys.W.isDown || state.touch.jump;

      const carry = this.riding && time - this.ridingAt < 100 ? this.riding.body.velocity.x : 0;
      this.hero.setVelocityX((left ? -SPEED : right ? SPEED : 0) + carry);
      if (body.blocked.down || body.touching.down) this.lastGround = time;
      if (jump && !this.jumpWasDown) this.jumpPressed = time;
      this.jumpWasDown = jump;
      // Küçük tolerans: kenardan hemen sonra ya da yere değmeden az önce basılan zıplama sayılır.
      if (this.jumpPressed && time - this.jumpPressed < 100 && time - this.lastGround < 80) {
        this.hero.setVelocityY(JUMP);
        this.jumpPressed = 0;
        this.lastGround = -1000;
        this.record('jump', { reaction_ms: this.reaction() });
      }

      const now = Date.now();
      this.hazardMarks.forEach(h => {
        if (!h.seenAt && h.x > this.hero.x && h.x - this.hero.x < SEE_DISTANCE) h.seenAt = now;
      });

      // Platform her uçta kısa süre bekler ki oyuncu inip binebilsin.
      this.movers.forEach(m => {
        const body = m.sprite.body;
        if (m.waitUntil) {
          if (time < m.waitUntil) return;
          m.waitUntil = 0;
          body.setVelocityX(m.sprite.x >= m.max ? -m.speed : m.speed);
          return;
        }
        if ((m.sprite.x >= m.max && body.velocity.x > 0) || (m.sprite.x <= m.min && body.velocity.x < 0)) {
          m.sprite.x = Phaser.Math.Clamp(m.sprite.x, m.min, m.max);
          body.reset(m.sprite.x, m.sprite.y);
          m.waitUntil = time + 800;
        }
      });
      this.enemies.forEach(e => bounce(e.sprite.body, e.sprite.x, e.min, e.max, e.speed, 'x'));
      this.saws.forEach(s => {
        bounce(s.sprite.body, s.sprite.y, s.top, s.bottom, s.speed, 'y');
        s.sprite.angle += 6;
      });

      if (this.hero.y > H + 20) this.die();
      else if (this.hero.x >= this.goalX) this.win();
    }

    // En yakın, henüz tepki verilmemiş engelin görünmesinden bu yana geçen süre.
    reaction() {
      const ahead = this.hazardMarks
        .filter(h => h.seenAt && !h.reacted && h.x > this.hero.x - 10 && h.x - this.hero.x < SEE_DISTANCE)
        .sort((a, b) => a.x - b.x)[0];
      if (!ahead) return null;
      ahead.reacted = true;
      return Date.now() - ahead.seenAt;
    }
  }

  function bounce(body, pos, min, max, speed, axis) {
    const set = v => (axis === 'x' ? body.setVelocityX(v) : body.setVelocityY(v));
    if (pos <= min) set(speed);
    else if (pos >= max) set(-speed);
  }

  // ---- Sayfa olayları -----------------------------------------------------
  const game = new Phaser.Game({
    type: Phaser.AUTO,
    parent: 'game',
    width: W,
    height: H,
    // Boyutu fitCanvas() ayarlar: Phaser döndürülmüş #app'i yanlış ölçüyor.
    scale: { mode: Phaser.Scale.NONE },
    physics: { default: 'arcade', arcade: { gravity: { y: 0 } } },
    scene: Play
  });

  $('consent').textContent = window.CONFIG.CONSENT_TEXT;
  $('survey-form').addEventListener('submit', e => {
    e.preventDefault();
    const form = new FormData(e.target);
    state.survey = { experience: form.get('experience'), device: form.get('device') };
    store.set('kv_survey', state.survey);
    $('survey').hidden = true;
    document.body.classList.toggle('touch', state.survey.device === 'dokunmatik');
    game.scene.getScene('play').offerStart();
  });
  if (state.survey) document.body.classList.toggle('touch', state.survey.device === 'dokunmatik');

  // Telefon döndürülünce (CSS oyunu dikeyde 90° çevirir) oyun alanını yeniden ölç.
  const portrait = window.matchMedia('(orientation: portrait) and (pointer: coarse)');
  // offsetWidth/offsetHeight döndürme öncesi boyutu verir, yani her zaman yatay ölçüdür.
  const fitCanvas = () => {
    const app = $('app');
    const s = Math.min(app.offsetWidth / W, app.offsetHeight / H);
    game.canvas.style.width = `${Math.floor(W * s)}px`;
    game.canvas.style.height = `${Math.floor(H * s)}px`;
  };
  const refit = () => {
    Object.keys(state.touch).forEach(k => { state.touch[k] = false; });
    fitCanvas();
    setTimeout(fitCanvas, 300); // bazı telefonlar boyutu dönüşten biraz sonra günceller
  };
  portrait.addEventListener('change', refit);
  window.addEventListener('resize', refit);
  game.events.once('ready', fitCanvas);

  $('panel-button').addEventListener('click', proceed);
  window.addEventListener('keydown', e => {
    if (!$('panel').hidden && (e.code === 'Enter' || e.code === 'Space') && !e.repeat) {
      e.preventDefault();
      proceed();
    }
  });

  document.querySelectorAll('[data-touch]').forEach(button => {
    const key = button.dataset.touch;
    const set = value => e => { e.preventDefault(); state.touch[key] = value; };
    button.addEventListener('pointerdown', set(true));
    ['pointerup', 'pointerleave', 'pointercancel'].forEach(n => button.addEventListener(n, set(false)));
    button.addEventListener('contextmenu', e => e.preventDefault());
  });

  if (location.search.includes('debug')) {
    $('download').hidden = false;
    $('download').addEventListener('click', () => window.Logger.downloadCsv());
    window.__kv = { game, state, proceed };
  }
})();
