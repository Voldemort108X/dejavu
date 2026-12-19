// Interactive walk-through of Déjà Vu on real SPair-71k keypoints (data: assets/demo/examples.json,
// decoded with the released code).
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const N = 840, GAP = 40, OX = N + GAP;          // canvas side, gap, x offset of the target panel
  const STEP_MS = 3200, END_MS = 4500;
  const STAGES = ['Query', 'Forward', 'Recall', 'Backward', 'Rerank'];
  const SHOW = 10;                                // rows in the score panel (+ the winner if lower)

  const root = document.getElementById('dv-demo');
  if (!root) return;
  const svg = root.querySelector('svg');
  const caption = root.querySelector('.dv-caption');
  const scores = root.querySelector('.dv-scores');
  const pills = root.querySelector('.dv-steps');
  const picker = root.querySelector('.dv-examples');
  const playBtn = root.querySelector('.dv-play');
  const reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  let data, ex, stage = 0, timer = null, playing = !reduce, exIndex = 0;

  const el = (tag, attrs, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const T = (p) => [OX + p[0], p[1]];
  const fmt = (v, d = 3) => Number(v).toFixed(d);

  function arc(a, b, bend) {
    const mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const cx = mx + bend * dy, cy = Math.min(Math.max(my - bend * Math.abs(dx), 20), N - 20);
    return `M${a[0]},${a[1]} Q${cx},${cy} ${b[0]},${b[1]}`;
  }

  function dcycColour(d, dmax) {
    const t = Math.min(d / Math.max(dmax, 1e-6), 1);
    const a = [34, 197, 94], b = [239, 68, 68];   // green (returns home) -> red (lands far away)
    return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`;
  }

  function star(cx, cy, r) {
    const pts = [];
    for (let i = 0; i < 10; i++) {
      const a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? r * 0.45 : r;
      pts.push(`${cx + rr * Math.cos(a)},${cy + rr * Math.sin(a)}`);
    }
    return pts.join(' ');
  }

  function build() {
    svg.innerHTML = '';
    const base = `assets/demo/${ex.id}/`;
    el('image', { href: base + 'src.jpg', x: 0, y: 0, width: N, height: N }, svg);
    el('image', { href: base + 'tgt.jpg', x: OX, y: 0, width: N, height: N }, svg);
    el('image', { href: base + 'heat.png', x: OX, y: 0, width: N, height: N, class: 'dv-heat',
                  preserveAspectRatio: 'none' }, svg);
    el('text', { x: 14, y: 36, class: 'dv-label' }, svg).textContent = 'source';
    el('text', { x: OX + 14, y: 36, class: 'dv-label' }, svg).textContent = 'target';

    const c = ex.candidates, top1 = c[ex.top1], win = c[ex.ours];
    const dmax = Math.max(...c.map(x => x.d_cyc));
    const q = ex.query;

    // 3 recall: candidate pool
    const pool = el('g', { class: 'dv-layer dv-pool' }, svg);
    c.forEach((x, i) => {
      const p = T(x.xy);
      el('circle', { cx: p[0], cy: p[1], r: 9, class: 'dv-cand', style: `transition-delay:${i * 25}ms` }, pool);
    });
    // 4 backward: reverse nearest neighbour of every candidate (top-16 by similarity, others are faint)
    const back = el('g', { class: 'dv-layer dv-back' }, svg);
    c.forEach((x, i) => {
      if (i === ex.top1 || i === ex.ours || i >= 16) return;
      const col = dcycColour(x.d_cyc, dmax), p = T(x.xy);
      const g = el('g', { style: `transition-delay:${120 + i * 40}ms` }, back);
      el('line', { x1: p[0], y1: p[1], x2: x.back[0], y2: x.back[1], stroke: col, class: 'dv-backline' }, g);
      el('circle', { cx: x.back[0], cy: x.back[1], r: 8, stroke: col, class: 'dv-backdot' }, g);
    });
    // 2 forward: top-1
    const f = el('g', { class: 'dv-layer dv-fwd' }, svg);
    el('path', { d: arc(q, T(top1.xy), 0.16), class: 'dv-arc dv-red dv-draw' }, f);
    el('circle', { cx: T(top1.xy)[0], cy: T(top1.xy)[1], r: 15, class: 'dv-pt dv-red-fill' }, f);
    // 4 backward of top-1
    const fb = el('g', { class: 'dv-layer dv-fwdback' }, svg);
    el('path', { d: arc(T(top1.xy), top1.back, -0.16), class: 'dv-arc dv-red dv-dash' }, fb);
    el('circle', { cx: top1.back[0], cy: top1.back[1], r: 15, class: 'dv-pt dv-hollow dv-red-stroke' }, fb);
    // 5 rerank: Déjà Vu's pick, its cycle, ground truth
    const w = el('g', { class: 'dv-layer dv-win' }, svg);
    el('path', { d: arc(q, T(win.xy), -0.22), class: 'dv-arc dv-green dv-draw' }, w);
    el('path', { d: arc(T(win.xy), win.back, 0.22), class: 'dv-arc dv-green dv-dash' }, w);
    el('circle', { cx: win.back[0], cy: win.back[1], r: 15, class: 'dv-pt dv-hollow dv-green-stroke' }, w);
    el('circle', { cx: T(win.xy)[0], cy: T(win.xy)[1], r: 16, class: 'dv-pt dv-green-fill' }, w);
    const gt = el('g', { class: 'dv-layer dv-gt' }, svg);
    el('circle', { cx: T(ex.gt)[0], cy: T(ex.gt)[1], r: ex.pck_radius, class: 'dv-pck' }, gt);
    el('polygon', { points: star(T(ex.gt)[0], T(ex.gt)[1], 22), class: 'dv-star' }, gt);
    // query (always)
    el('circle', { cx: q[0], cy: q[1], r: 16, class: 'dv-pt dv-query' }, svg);

    svg.querySelectorAll('.dv-draw').forEach(p => {
      const L = p.getTotalLength();
      p.style.strokeDasharray = L; p.style.strokeDashoffset = L;
    });
    buildScores();
  }

  function buildScores() {
    const c = ex.candidates;
    let rows = c.slice(0, SHOW).map((x, i) => ({ ...x, i }));
    if (ex.ours >= SHOW) rows.push({ ...c[ex.ours], i: ex.ours });
    const maxSim = Math.max(...rows.map(r => r.sim));
    scores.innerHTML = '<div class="dv-scores-head"><span>candidate</span><span class="dv-num">sim</span>' +
      '<span class="dv-num">d<sub>cyc</sub></span><span class="dv-num">score</span></div>';
    const body = document.createElement('div');
    body.className = 'dv-rows';
    body.style.height = (rows.length * 30) + 'px';
    scores.appendChild(body);
    const pen = (r) => ex.lam * r.d_cyc / ex.grid;
    rows.forEach(r => {
      const d = document.createElement('div');
      d.className = 'dv-row' + (r.i === ex.top1 ? ' is-top1' : '') + (r.i === ex.ours ? ' is-win' : '');
      d.dataset.simRank = r.i;
      d.innerHTML =
        `<span class="dv-rank">#${r.i + 1}${r.correct ? ' <span class="dv-ok" title="within PCK@0.1 of the ground truth">✓</span>' : ''}</span>` +
        `<span class="dv-bar"><span class="dv-bar-sim" style="width:${100 * r.sim / maxSim}%"></span>` +
        `<span class="dv-bar-pen" style="left:${100 * (r.sim - pen(r)) / maxSim}%;width:${100 * pen(r) / maxSim}%"></span></span>` +
        `<span class="dv-num">${fmt(r.sim)}</span><span class="dv-num dv-d">${fmt(r.d_cyc, 1)}</span>` +
        `<span class="dv-num dv-s">${fmt(r.score)}</span>`;
      body.appendChild(d);
      r.node = d;
    });
    scores._rows = rows;
  }

  function layoutScores() {
    const rows = scores._rows;
    const byScore = stage >= 4;
    const order = rows.slice().sort((a, b) => byScore ? b.score - a.score : a.i - b.i);
    order.forEach((r, k) => { r.node.style.transform = `translateY(${k * 30}px)`; });
    scores.classList.toggle('show-d', stage >= 3);
    scores.classList.toggle('show-s', stage >= 4);
    scores.classList.toggle('show-rows', stage >= 2);
    scores.classList.toggle('show-top1', stage >= 1);
  }

  function text() {
    const c = ex.candidates, top1 = c[ex.top1], win = c[ex.ours];
    const n = ex.pool, rank = ex.ours + 1, nOk = c.filter(x => x.correct).length;
    const lines = [
      `A query keypoint on the <b>source</b> image (a ${ex.category}). Its patch feature is compared with every patch of the <b>target</b>.`,
      `<b>Forward.</b> The similarities (heat map) spread over parts that look alike. Nearest-neighbour matching keeps only the single most similar patch (<span class="dv-t-red">red</span>, similarity ${fmt(top1.sim)}), which here is the wrong one.`,
      `<b>Recall.</b> Déjà Vu keeps an adaptive top-<i>p</i> pool instead (p = 0.9, at most 30): here ${n} candidates, ${nOk} of them within PCK@0.1 of the ground truth (<span class="dv-t-gold">✓</span>).`,
      `<b>Backward.</b> Each candidate looks back for its own nearest source patch. The top-1 lands <b>${fmt(top1.d_cyc, 1)}</b> patches from the query: it is matched to a different source part.`,
      `<b>Rerank.</b> Score = similarity − λ·d<sub>cyc</sub>/w (λ = ${ex.lam}, w = ${ex.grid}). Candidate #${rank} (similarity ${fmt(win.sim)}) returns ${fmt(win.d_cyc, 1)} patches from the query and wins; it falls inside the PCK@0.1 circle around the ground truth (<span class="dv-t-gold">★</span>).`
    ];
    caption.innerHTML = lines[stage];
  }

  function render() {
    root.dataset.stage = stage;
    pills.querySelectorAll('button').forEach((b, i) => {
      b.classList.toggle('is-active', i === stage);
      b.classList.toggle('is-done', i < stage);
    });
    svg.querySelectorAll('.dv-draw').forEach(p => {
      const on = (p.closest('.dv-fwd') && stage >= 1) || (p.closest('.dv-win') && stage >= 4);
      p.style.strokeDashoffset = on ? 0 : p.style.strokeDasharray;
    });
    text();
    layoutScores();
  }

  function setExample(i) {
    exIndex = (i + data.examples.length) % data.examples.length;
    ex = data.examples[exIndex];
    picker.querySelectorAll('button').forEach((b, k) => b.classList.toggle('is-active', k === exIndex));
    stage = 0;
    build();
    // let the browser lay out the hidden state before transitions start
    requestAnimationFrame(() => requestAnimationFrame(render));
  }

  function schedule() {
    clearTimeout(timer);
    if (!playing) return;
    timer = setTimeout(() => {
      if (stage < STAGES.length - 1) { stage++; render(); } else { setExample(exIndex + 1); }
      schedule();
    }, stage === STAGES.length - 1 ? END_MS : STEP_MS);
  }

  function setPlaying(p) {
    playing = p;
    playBtn.innerHTML = p ? '<span aria-hidden="true">❚❚</span>' : '<span aria-hidden="true">▶</span>';
    playBtn.setAttribute('aria-label', p ? 'Pause autoplay' : 'Play');
    playBtn.title = p ? 'Pause' : 'Play';
    playBtn.setAttribute('aria-pressed', p);
    schedule();
  }

  function go(s) { stage = Math.max(0, Math.min(STAGES.length - 1, s)); render(); setPlaying(false); }

  STAGES.forEach((s, i) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.innerHTML = `<span class="dv-step-n">${i + 1}</span> ${s}`;
    b.addEventListener('click', () => go(i));
    pills.appendChild(b);
  });
  root.querySelector('.dv-prev').addEventListener('click', () => go(stage - 1));
  root.querySelector('.dv-next').addEventListener('click', () => go(stage + 1));
  playBtn.addEventListener('click', () => setPlaying(!playing));
  root.addEventListener('keydown', (e) => {
    if (e.key === 'ArrowRight') { go(stage + 1); e.preventDefault(); }
    if (e.key === 'ArrowLeft') { go(stage - 1); e.preventDefault(); }
  });

  fetch('assets/demo/examples.json').then(r => r.json()).then(d => {
    data = d;
    d.examples.forEach((e, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.title = `${e.category}: pair ${e.id.split('_')[1]}, keypoint ${e.id.split('_')[2]}`;
      b.innerHTML = `<img src="assets/demo/${e.id}/src.jpg" alt="" loading="lazy"><span>${e.category}</span>`;
      b.addEventListener('click', () => { setExample(i); setPlaying(false); });
      picker.appendChild(b);
    });
    setExample(0);
    setPlaying(playing);
  }).catch(() => {
    caption.textContent = 'The interactive demo needs the page to be served over http (e.g. python -m http.server).';
  });
})();
