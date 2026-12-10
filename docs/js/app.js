// llm-from-scratch site. The writer drives the real model (worker.js); everything else is drawn from
// docs/data/site.json, which export_web.py writes from the run logs. Motion uses transform and opacity
// (and one canvas), and respects reduced-motion.
const R = matchMedia('(prefers-reduced-motion: reduce)').matches || !Element.prototype.animate;
const E = 'cubic-bezier(.2,.8,.2,1)', SPR = 'cubic-bezier(.34,1.45,.64,1)';
const $ = (s, r) => (r || document).querySelector(s), $$ = (s, r) => [...(r || document).querySelectorAll(s)];
const esc = s => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const shown = s => s === '<|endoftext|>' ? 'end of story' : s.replace(/\n/g, '↵').replace(/\t/g, '⇥').replace(/^ /, '␣');
if (R) document.documentElement.classList.remove('js');
const anim = (el, kf, o) => el.animate(kf, Object.assign({ fill: 'both', easing: E }, o));
function onView(el, fn, th) {
  if (!('IntersectionObserver' in window)) return fn();
  new IntersectionObserver((es, o) => es.forEach(e => { if (e.isIntersecting) { o.disconnect(); fn(); } }), { threshold: th || .3 }).observe(el);
}
function count(el, to, ms, delay, dec, suf) {
  const fmt = v => (dec ? v.toFixed(dec) : Math.round(v).toLocaleString()) + (suf || '');
  if (R) { el.textContent = fmt(to); return; }
  el.textContent = fmt(0);
  setTimeout(() => { const t0 = performance.now();
    (function f(t) { const k = Math.min(1, (t - t0) / ms); el.textContent = fmt(to * (1 - Math.pow(1 - k, 4))); if (k < 1) requestAnimationFrame(f); })(t0); }, delay || 0);
}

/* ---------------------------------------------------------------- hero */
(function hero() {
  const reel = $('.slot .reel'), last = () => reel.lastElementChild.offsetTop;
  if (R) { reel.style.transform = `translateY(-${last()}px)`; return; }
  $$('h1 .ln>span').forEach((s, i) => anim(s, [{ transform: 'translateY(105%)' }, { transform: 'none' }], { duration: 1000, delay: 150 + i * 140, easing: 'cubic-bezier(.16,1,.3,1)' }));
  reel.animate([{ transform: 'translateY(0)' }, { transform: `translateY(-${last()}px)` }], { duration: 1500, delay: 750, easing: 'cubic-bezier(.65,0,.15,1.15)', fill: 'both' });
  $$('.hero .reveal').forEach((el, i) => anim(el, [{ opacity: 0, transform: 'translateY(14px)' }, { opacity: 1, transform: 'none' }], { duration: 800, delay: 900 + i * 150 }));
})();

/* -------------------------------------------------------------- writer */
const PROMPTS = ['Once upon a time', 'Lily wanted to', 'The little dog'];
const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const writer = (function () {
  const page = $('#page'), cands = $('#cands'), ctx = $('#ctx'), why = $('#why'), controls = $('#controls');
  const rows = [];
  let job = 0, prompt = PROMPTS[0], queue = [], done = false, busy = false, pos = 0, ready = false, timer = null, chipIndex = 0;
  const caret = document.createElement('span'); caret.className = 'caret';

  PROMPTS.forEach((p, i) => { const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.textContent = p;
    b.onclick = () => { chipIndex = i; start(p); }; controls.insertBefore(b, $('#own')); });
  $('#own').onsubmit = e => { e.preventDefault(); const v = $('#ownIn').value.trim(); if (v) { chipIndex = -1; start(v); } };
  $('#again').onclick = () => start(prompt);

  function buildRows() {
    cands.innerHTML = '';
    for (let k = 0; k < 6; k++) { const d = document.createElement('div'); d.className = 'cand' + (k === 5 ? ' other' : ''); d.innerHTML = '<i></i><span></span><b></b>'; cands.appendChild(d); rows.push(d); }
  }
  function span(text, cls) { const s = document.createElement('span'); s.className = 't' + (cls ? ' ' + cls : ''); s.textContent = text; return s; }

  function start(p) {
    if (!ready) { prompt = p; return; }
    clearTimeout(timer); job++; prompt = p; queue = []; done = false; busy = false; pos = 0;
    $$('.chip', controls).forEach((c, j) => c.classList.toggle('on', j === chipIndex));
    const seed = (Math.random() * 1e9) >>> 0;
    $('#mseed').textContent = seed; $('#tn').textContent = 0;
    page.innerHTML = ''; page.appendChild(caret);
    worker.postMessage({ type: 'write', id: job, prompt: p, maxTokens: innerWidth < 900 ? 70 : 110, temperature: 0.8, topK: 50, seed });
  }

  function guesses(s, still) {
    const text = [...page.querySelectorAll('.t')].map(t => t.textContent).join('');
    ctx.innerHTML = '<em>…</em>' + esc(text.slice(-34));
    const hit = s.rank < 5 ? s.rank : -1;
    s.top.forEach(([w, p], k) => {
      const r = rows[k], bar = r.querySelector('i'), to = `scaleX(${Math.max(p, .003)})`;
      r.classList.remove('win');
      r.querySelector('span').textContent = shown(w);
      r.querySelector('b').textContent = (p * 100).toFixed(p < .1 ? 1 : 0) + '%';
      if (still) { bar.style.transform = to; return; }
      const a = bar.animate([{ transform: bar.style.transform || 'scaleX(0)' }, { transform: to }], { duration: 460, delay: k * 40, easing: E, fill: 'forwards' });
      a.onfinish = () => { bar.style.transform = to; a.cancel(); };
      r.querySelector('span').animate([{ opacity: 0, transform: 'translateY(8px)' }, { opacity: 1, transform: 'none' }], { duration: 260, delay: k * 40, easing: E });
    });
    const o = rows[5];
    if (hit < 0) { o.classList.add('show'); o.querySelector('span').textContent = shown(s.t) + '  from further down';
      o.querySelector('b').textContent = (s.p * 100).toFixed(1) + '%'; o.querySelector('i').style.transform = `scaleX(${s.p})`; }
    else o.classList.remove('show');
    why.textContent = hit === 0 ? 'Picked the top guess.' : hit > 0 ? `Picked guess #${hit + 1}: it samples, so the top guess does not always win.` : 'Picked a token outside the top five: sampling allows it.';
    return hit < 0 ? 5 : hit;
  }

  function endMark(reason) {
    const e = document.createElement('span'); e.className = 'end';
    e.textContent = reason === 'end' ? '<|endoftext|> story over' : 'length limit';
    page.insertBefore(e, caret);
    if (!R) anim(e, [{ opacity: 0, transform: 'scale(.6)' }, { opacity: 1, transform: 'none' }], { duration: 500, easing: SPR });
  }

  function pump() {                           // play the next computed token, at a pace people can follow
    if (busy) return;
    const s = queue.shift();
    if (!s) { if (done && done.id === job) finish(); return; }
    busy = true;
    const me = job, slow = pos < 6;
    if (s.eot) { guesses(s, R); rows[s.rank < 5 ? s.rank : 5].classList.add('win'); pos++; $('#tn').textContent = pos; busy = false; return pump(); }
    const win = guesses(s, R), row = rows[win];
    const land = () => {
      if (me !== job) return;
      const t = span(s.t, s.p < .12 ? 'rare' : ''); page.insertBefore(t, caret);
      pos++; $('#tn').textContent = pos; busy = false;
      timer = setTimeout(pump, R ? 0 : slow ? 520 : 360);
    };
    if (R) { row.classList.add('win'); return land(); }
    timer = setTimeout(() => {
      if (me !== job) return;
      row.classList.add('win');
      const from = row.querySelector('span').getBoundingClientRect(), to = caret.getBoundingClientRect();
      const fly = document.createElement('span'); fly.className = 'fly'; fly.textContent = s.t; document.body.appendChild(fly);
      const sc = 16 / parseFloat(getComputedStyle(fly).fontSize), dx = to.left - from.left, dy = to.top - from.top;
      fly.animate([{ transform: `translate(${from.left}px,${from.top - 3}px) scale(${sc})`, opacity: .9 },
                   { transform: `translate(${from.left + dx * .55}px,${from.top + dy * .45 - 46}px) scale(${(sc + 1) / 2})`, opacity: 1, offset: .55 },
                   { transform: `translate(${to.left}px,${to.top - 2}px) scale(1)`, opacity: 1 }],
                  { duration: 540, easing: 'cubic-bezier(.45,0,.2,1)' }).onfinish = () => { fly.remove(); land(); };
    }, slow ? 780 : 560);
  }

  function finish() {
    endMark(done.reason);
    if (chipIndex >= 0 && !R) timer = setTimeout(() => { if (!document.hidden) { chipIndex = (chipIndex + 1) % PROMPTS.length; start(PROMPTS[chipIndex]); } }, 4200);
  }

  worker.onmessage = ({ data: d }) => {
    if (d.type === 'progress') {
      const k = d.total ? d.loaded / d.total : 0;
      $('#lbar').style.transform = `scaleX(${k})`;
      $('#ltext').textContent = `Loading the model · ${(d.loaded / 1e6).toFixed(1)}${d.total ? ' of ' + (d.total / 1e6).toFixed(1) : ''} MB`;
    } else if (d.type === 'ready') {
      ready = true; buildRows(); $('#mrun').textContent = d.info.run;
      how(d.info.how);
      onView(page, () => start(prompt), .2);
    } else if (d.id !== job) return;
    else if (d.type === 'prompt') { page.innerHTML = ''; d.tokens.forEach(t => page.appendChild(span(t, 'p'))); page.appendChild(caret); }
    else if (d.type === 'step') { queue.push(d); pump(); }
    else if (d.type === 'done') { done = d; if (!busy && !queue.length) finish(); }
  };
  worker.onerror = worker.onmessageerror = () => fail('The model could not start in this browser.');
  function fail(msg) { $('#ltext').textContent = msg + ' The rest of the page still works.'; }
  worker.addEventListener('message', ({ data: d }) => { if (d.type === 'error') fail(d.message); });
  worker.postMessage({ type: 'load' });
  return { start };
})();

/* --------------------------------------------------------- site data */
const site = await (await fetch('data/site.json')).json();
const runs = Object.keys(site.runs), [mainRun, otherRun] = runs;
const fv = Object.fromEntries(site.full_validation.map(r => [r.run, r]));

(function numbers() {
  const main = fv[mainRun], other = fv[otherRun], gain = (1 - main.val_loss_full / other.val_loss_full) * 100;
  const items = [[site.params / 1e6, 2, 'M', 'parameters, all written by hand'],
    [main.val_loss_full, 3, '', `validation loss on ${(main.tokens_scored / 1e6).toFixed(2)}M held-out tokens`],
    [main.perplexity, 2, '', 'perplexity'], [gain, 1, '%', 'lower loss than the GPT-2 design', true], [2, 0, ' GB', 'laptop GPU it trained on']];
  $('#nums').innerHTML = items.map(([, , , label, hot]) => `<div><b${hot ? ' class="hot"' : ''}>0</b>${label}</div>`).join('');
  (R ? f => f() : f => onView($('#nums'), f))(() => $$('#nums b').forEach((b, i) => count(b, items[i][0], 1400, i * 120, items[i][1], items[i][2])));
})();

(function race() {
  const W = 900, H = 420, L = 54, T = 18, B = 44, ymin = 1.6, ymax = 4.1, smax = Math.max(...site.runs[mainRun].map(r => r[0]));
  const X = s => L + s / smax * (W - L - 20), Y = v => T + (ymax - Math.min(v, ymax)) / (ymax - ymin) * (H - T - B);
  const g = site.runs[otherRun].filter(([s]) => s > 0), m = site.runs[mainRun].filter(([s]) => s > 0);
  const gEnd = g[g.length - 1][1], cross = m.find(([, v]) => v <= gEnd);
  $('#raceLede').innerHTML = `Same size, data, settings and seed; only the design differs. The modern one (RoPE, RMSNorm, SwiGLU) reached the GPT-2 model's final loss <b>${(smax - cross[0]).toLocaleString()} steps early</b>.`;
  let ax = '';
  [2, 2.5, 3, 3.5, 4].forEach(v => ax += `<line x1="${L}" x2="${W - 20}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e6e6e6"/><text x="${L - 12}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`);
  [0, smax / 3, smax * 2 / 3, smax].forEach(s => ax += `<text x="${X(s)}" y="${H - 14}" text-anchor="middle">${Math.round(s).toLocaleString()}</text>`);
  ax += `<text x="${W - 20}" y="${H - 32}" text-anchor="end">steps</text><line x1="${L}" x2="${W - 20}" y1="${H - B}" y2="${H - B}" stroke="#0d0d0d" stroke-width="2"/>`;
  $('#axes').innerHTML = ax;
  const path = a => 'M' + a.map(([s, v]) => `${X(s).toFixed(1)} ${Y(v).toFixed(1)}`).join(' L');
  $('#lines').innerHTML = `<path d="${path(g)}" fill="none" stroke="#0d0d0d" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="${path(m)}" fill="none" stroke="#ff6a13" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="${X(cross[0])}" x2="${X(cross[0])}" y1="${Y(cross[1]) - 70}" y2="${H - B}" stroke="#ff6a13" stroke-dasharray="4 5"/>
    <circle cx="${X(cross[0])}" cy="${Y(cross[1])}" r="6" fill="#ff6a13"/>
    <text x="${X(cross[0]) - 10}" y="${Y(cross[1]) - 80}" text-anchor="end" style="fill:#ff6a13">step ${cross[0].toLocaleString()}: modern reaches GPT-2's final loss</text>`;
  const at = (a, s) => { let v = a[0][1]; for (const [x, y] of a) if (x <= s) v = y; return v; };
  const setAt = s => { $('#lg').textContent = at(g, s).toFixed(3); $('#lm').textContent = at(m, s).toFixed(3); $('#sn').textContent = Math.round(s).toLocaleString(); };
  if (R) return setAt(smax);
  setAt(g[0][0]);
  onView($('#chart'), () => {
    const DUR = 3400, t0 = performance.now();
    anim($('#chart .lines'), [{ clipPath: 'inset(0 100% 0 0)' }, { clipPath: 'inset(0 0% 0 0)' }], { duration: DUR, easing: 'cubic-bezier(.4,0,.2,1)' });
    (function f(t) { let k = Math.min(1, (t - t0) / DUR); k = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
      setAt(g[0][0] + k * (smax - g[0][0])); if (k < 1) requestAnimationFrame(f); })(t0);
  }, .4);
})();

function how(info) {          // called once the model has loaded; every value comes from the model
  $('#tiles').innerHTML = info.tokens.map(([t, id]) => `<span class="tile">${esc(t.replace(/ /g, '␣'))}<small>id ${id}</small></span>`).join('');
  const mx = Math.max(...info.embedding.map(Math.abs));
  $('#vec').innerHTML = info.embedding.map(v => `<i class="${v < 0 ? 'neg' : ''}" style="height:${(8 + Math.abs(v) / mx * 92).toFixed(0)}%"></i>`).join('');
  $('#blocks').innerHTML = [1, 2, 3, 4, 5, 6].map(n => `<div><i></i><span>block ${n}</span></div>`).join('');
  $('#probs').innerHTML = info.top.map(([w, p], k) => `<div class="r${k ? '' : ' lead'}"><span>${esc(shown(w))}</span><span class="bar"><i style="transform:scaleX(${p})"></i></span><span>${(p * 100).toFixed(1)}%</span></div>`).join('');
  if (R) { $$('.stage').forEach(s => s.classList.add('lit')); $$('.blocks i').forEach(i => i.style.transform = 'none'); return; }
  $$('.vec i').forEach(i => i.style.transform = 'scaleY(0)');
  $$('.probs .bar i').forEach(i => { i.dataset.p = i.style.transform; i.style.transform = 'scaleX(0)'; });
  onView($('#flow'), () => {
    const stages = $$('.stage'), ys = stages.map(s => s.offsetTop + 30), DUR = 3600, t = i => DUR * (i + .2) / (ys.length + .2);
    anim($('#rider'), [{ opacity: 0, transform: `translateY(${ys[0] - 20}px)` }].concat(ys.map((y, i) => ({ opacity: 1, transform: `translateY(${y}px)`, offset: (i + .2) / (ys.length + .2) }))), { duration: DUR, easing: 'cubic-bezier(.45,0,.3,1)' });
    stages.forEach((s, i) => setTimeout(() => s.classList.add('lit'), t(i)));
    $$('.tile').forEach((el, k) => anim(el, [{ opacity: 0, transform: 'translateY(-10px) rotate(-4deg)' }, { opacity: 1, transform: 'none' }], { duration: 500, delay: t(1) + k * 90, easing: SPR }));
    $$('.vec i').forEach((el, k) => anim(el, [{ transform: 'scaleY(0)' }, { transform: 'scaleY(1)' }], { duration: 500, delay: t(2) + k * 14, easing: SPR }));
    $$('.blocks i').forEach((el, k) => anim(el, [{ transform: 'scaleX(0)' }, { transform: 'scaleX(1)' }], { duration: 260, delay: t(3) + k * 120, easing: 'linear' }));
    $$('.probs .bar i').forEach((el, k) => anim(el, [{ transform: 'scaleX(0)' }, { transform: el.dataset.p }], { duration: 700, delay: t(4) + k * 80 }));
  }, .25);
}

(function learned() {
  const sky = $('#sky'), cv = document.createElement('canvas'); sky.appendChild(cv);
  const c = cv.getContext('2d'), dpr = Math.min(2, devicePixelRatio || 1), emb = site.embedding_map;
  let W = 0, H = 0;
  const size = () => { W = sky.clientWidth; H = sky.clientHeight; cv.width = W * dpr; cv.height = H * dpr; c.setTransform(dpr, 0, 0, dpr, 0, 0); };
  size();
  const pad = () => innerWidth < 900 ? 30 : 60, pos = e => [pad() + (e[2] + 1) / 2 * (W - 2 * pad() - 60), pad() + (1 - (e[3] + 1) / 2) * (H - 2 * pad())];
  const stars = emb.map((e, i) => ({ e, from: [Math.random(), Math.random()], d: i * 22 }));
  const groups = [...new Set(emb.map(e => e[0]))], edges = [];
  groups.forEach(g => {                     // join each group by its shortest links (Prim)
    const s = stars.filter(x => x.e[0] === g), inT = [s[0]], out = s.slice(1), dist = (a, b) => Math.hypot(a.e[2] - b.e[2], a.e[3] - b.e[3]);
    while (out.length) { let best = null; inT.forEach(a => out.forEach(b => { const d = dist(a, b); if (!best || d < best[2]) best = [a, b, d]; }));
      edges.push([best[0], best[1], g]); inT.push(best[1]); out.splice(out.indexOf(best[1]), 1); }
  });
  let odd = null;                           // the closest pair of words from different groups, stated plainly
  stars.forEach(a => stars.forEach(b => { const d = Math.hypot(a.e[2] - b.e[2], a.e[3] - b.e[3]);
    if (a.e[0] < b.e[0] && (!odd || d < odd[2])) odd = [a.e, b.e, d]; }));
  if (odd) $('#odd').textContent = `It is not perfect: “${odd[0][1]}” (${odd[0][0]}) sits right next to “${odd[1][1]}” (${odd[1][0]}).`;
  const words = stars.map(s => { const l = document.createElement('span'); l.className = 'wl'; l.textContent = s.e[1]; sky.appendChild(l); return l; });
  const placeWords = () => stars.forEach((s, i) => { const [x, y] = pos(s.e); words[i].style.transform = `translate(${x + 8}px,${y - 9}px)`; });
  placeWords();
  let focus = 'names', t0 = null, running = false;
  const glow = Object.fromEntries(groups.map(g => [g, g === focus ? 1 : 0]));
  const gb = $('#groups');
  groups.forEach(g => { const b = document.createElement('button'); b.type = 'button';
    b.innerHTML = `<span>${g}</span><small>${stars.filter(s => s.e[0] === g).length} words</small>`;
    b.onmouseenter = b.onclick = () => setFocus(g); gb.appendChild(b); });
  function setFocus(g) {
    focus = g; $$('button', gb).forEach(b => b.classList.toggle('on', b.firstChild.textContent === g));
    words.forEach((w, i) => w.classList.toggle('hot', stars[i].e[0] === g));
    if (t0 !== null) kick();
  }
  const ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  function frame(now) {
    if (t0 === null) t0 = now;
    const t = now - t0;
    let moving = t < 4200;
    groups.forEach(g => { const to = g === focus ? 1 : 0; glow[g] += (to - glow[g]) * .12; if (Math.abs(to - glow[g]) > .01) moving = true; else glow[g] = to; });
    c.clearRect(0, 0, W, H);
    const lk = Math.max(0, Math.min(1, (t - 2600) / 1200));
    if (lk) edges.forEach(([a, b, g]) => { const [x1, y1] = pos(a.e), [x2, y2] = pos(b.e);
      c.strokeStyle = glow[g] > .5 ? `rgba(255,106,19,${.25 + .5 * glow[g]})` : `rgba(13,13,13,${.18 + .4 * glow[g]})`; c.lineWidth = 1 + glow[g];
      c.beginPath(); c.moveTo(x1, y1); c.lineTo(x1 + (x2 - x1) * lk, y1 + (y2 - y1) * lk); c.stroke(); });
    stars.forEach(s => { const k = ease(Math.max(0, Math.min(1, (t - s.d) / 2400))), [tx, ty] = pos(s.e), fx = s.from[0] * W, fy = s.from[1] * H;
      const x = fx + (tx - fx) * k, y = fy + (ty - fy) * k, gl = glow[s.e[0]], r = 3 + 1.5 * gl;
      if (gl > .05) { c.fillStyle = `rgba(255,106,19,${.16 * gl})`; c.beginPath(); c.arc(x, y, r + 8 * gl, 0, 6.283); c.fill(); }
      c.fillStyle = gl > .5 ? '#ff6a13' : '#0d0d0d'; c.beginPath(); c.arc(x, y, r, 0, 6.283); c.fill(); });
    if (moving) requestAnimationFrame(frame); else running = false;
  }
  function kick() { if (!running) { running = true; requestAnimationFrame(frame); } }
  setFocus('names');
  addEventListener('resize', () => { size(); placeWords(); if (t0 !== null) kick(); });
  if (R) { t0 = -1e6; frame(0); words.forEach(w => w.style.opacity = .9); return; }
  onView(sky, () => { kick(); words.forEach((w, i) => anim(w, [{ opacity: 0 }, { opacity: .9 }], { duration: 600, delay: 2400 + i * 18 })); }, .3);
})();

(function terminal() {        // a real run of `generate.py --guesses`, captured by export_web.py
  const cli = site.cli, term = $('#term');
  if (!cli) { $('#cli').remove(); return; }
  const k = cli.focus, before = cli.prompt + cli.steps.slice(0, k).map(s => s.t).join('');
  const row = html => `<div class="row">${html}</div>`;
  term.innerHTML = row(`<span class="c">$</span> ${esc(cli.command)}`) + row(`<span class="c">${esc(cli.header)}</span>`) + row(' ') +
    row(`<span class="c">${esc(cli.prompt)}</span>` + cli.steps.map((s, i) => `<span class="${i % 2 ? 'u2' : 'u1'}${i === k ? ' o' : ''}">${esc(s.t)}</span>`).join('')) +
    row(`<span class="c">${' '.repeat(before.length + 1)}└ </span>` + cli.steps[k].top.map(([w, p]) => `<span class="${w === cli.steps[k].t ? 'o' : 'c'}">${esc(w.trim() || '␣')} ${(p * 100).toFixed(0)}%</span>`).join('  '));
  if (!R) onView(term, () => $$('.row', term).forEach((r, i) => anim(r, [{ opacity: 0, transform: 'translateX(-8px)' }, { opacity: 1, transform: 'none' }], { duration: 380, delay: i * 420 })), .4);
})();

if (!R) $$('.sec .reveal').forEach(el => onView(el, () => anim(el, [{ opacity: 0, transform: 'translateY(22px)' }, { opacity: 1, transform: 'none' }], { duration: 850 }), .2));
