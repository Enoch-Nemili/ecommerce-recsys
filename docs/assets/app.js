const IMPORTANCE = [['total_events', 1469, 'u'], ['num_sessions', 937, 'u'], ['popularity_score', 926, 'it'], ['buy_count', 622, 'u'], ['distinct_users', 530, 'it'], ['view_count', 517, 'it'], ['item_buy_count', 500, 'it'], ['item_total_events', 499, 'it']];
const $ = id => document.getElementById(id);
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
let session = null, cur = 0, order = 'cov', scores = null, inputs = null;
const AV = ['#ff5a36', '#0ea5a0', '#6d5efc', '#f59e0b', '#ec4899', '#14b8a6', '#8b5cf6', '#ef4444'];

function hue(n) { let h = n % 360; return h; }
function art(cat, item) {
  const h = hue(cat * 0.6180339887 * 360 | 0), h2 = (h + 40) % 360, r = item % 5;
  const shapes = [
    `<circle cx="50" cy="52" r="26" fill="hsl(${h2} 70% 92%)"/>`,
    `<rect x="26" y="26" width="48" height="48" rx="10" fill="hsl(${h2} 70% 92%)" transform="rotate(12 50 50)"/>`,
    `<path d="M50 22 L78 74 H22 Z" fill="hsl(${h2} 70% 92%)"/>`,
    `<rect x="22" y="38" width="56" height="26" rx="13" fill="hsl(${h2} 70% 92%)"/>`,
    `<circle cx="38" cy="50" r="16" fill="hsl(${h2} 70% 92%)"/><circle cx="62" cy="50" r="16" fill="hsl(${h2} 70% 85%)"/>`,
  ];
  return `<svg viewBox="0 0 100 100" aria-hidden="true"><rect width="100" height="100" fill="hsl(${h} 62% 58%)"/>${shapes[r]}</svg>`;
}

// shoppers
DATA.users.forEach((u, i) => {
  const b = document.createElement('button'); b.className = 'shopper'; b.dataset.i = i;
  const kind = u.buy_count >= 20 ? 'heavy buyer' : u.total_events < 30 ? 'light browser' : u.total_events > 300 ? 'power browser' : 'regular';
  b.innerHTML = `<div class="av" style="background:${AV[i % AV.length]}">${String(u.user_id).slice(-2)}</div><b>#${u.user_id}</b><span>${u.total_events} events · ${u.buy_count} buys</span><span>${kind}</span>`;
  b.onclick = () => pick(i);
  $('shoppers').appendChild(b);
});

function setWhatIf(u) {
  $('wE').value = u.total_events; $('wS').value = u.num_sessions; $('wB').value = u.buy_count; labels();
}
function labels() { $('wEv').textContent = $('wE').value; $('wSv').textContent = $('wS').value; $('wBv').textContent = $('wB').value; }

async function pick(i) {
  cur = i; baseOrder = null; const u = DATA.users[i];
  document.querySelectorAll('.shopper').forEach(b => b.classList.toggle('on', +b.dataset.i === i));
  $('pname').textContent = `Shopper #${u.user_id}`; $('pe').textContent = u.total_events; $('ps').textContent = u.num_sessions; $('pb').textContent = u.buy_count;
  setWhatIf(u);
  buildTiles(u);
  await rescore(true);
}

function buildTiles(u) {
  const g = $('grid'); g.replaceChildren();
  u.candidates.forEach((c, idx) => {
    const t = document.createElement('div'); t.className = 'tile'; t.dataset.idx = idx;
    t.innerHTML = `<div class="art">${art(c.category_id, c.item_id)}<span class="pos">#${c.rank}</span><span class="mv"></span></div><div class="tid">Item ${c.item_id}</div><div class="tcat">Cat ${c.category_id} · pop ${Math.round(c.popularity_score)}</div><div class="sbar"><i></i></div>`;
    t.title = `Item ${c.item_id} · category ${c.category_id}\nco-visitation weight ${c.covisit} · ${c.item_total_events} events · ${c.item_buy_count} buys · ${c.distinct_users} users`;
    g.appendChild(t);
  });
}

async function score(u, ov) {
  const X = new Float32Array(u.candidates.length * 8);
  u.candidates.forEach((c, i) => X.set([ov.e, ov.s, ov.b, c.item_total_events, c.item_buy_count, c.view_count, c.distinct_users, c.popularity_score], i * 8));
  const out = await session.run({ input: new ort.Tensor('float32', X, [u.candidates.length, 8]) });
  const p = out.probabilities.data;
  return u.candidates.map((_, i) => p[i * 2 + 1]);
}

let baseOrder = null;
async function rescore(animate) {
  const u = DATA.users[cur];
  if (!session) return;
  scores = await score(u, { e: +$('wE').value, s: +$('wS').value, b: +$('wB').value });
  const ord = u.candidates.map((_, i) => i).sort((a, b) => scores[b] - scores[a] || u.candidates[a].rank - u.candidates[b].rank);
  const real = +$('wE').value === u.total_events && +$('wS').value === u.num_sessions && +$('wB').value === u.buy_count;
  if (real || !baseOrder) baseOrder = ord;
  $('wAvg').textContent = (scores.reduce((a, b) => a + b, 0) / scores.length).toFixed(3);
  $('wMoved').textContent = ord.filter((idx, pos) => baseOrder[pos] !== idx).length + ' / ' + ord.length;
  layout(animate);
}

function layout(animate) {
  const u = DATA.users[cur], g = $('grid');
  const tiles = [...g.children];
  const first = new Map(tiles.map(t => [t, t.getBoundingClientRect()]));
  const idxs = u.candidates.map((_, i) => i);
  const modelOrder = scores ? [...idxs].sort((a, b) => scores[b] - scores[a] || u.candidates[a].rank - u.candidates[b].rank) : idxs;
  const seq = order === 'mod' && scores ? modelOrder : idxs;
  const modelPos = new Map(modelOrder.map((idx, pos) => [idx, pos]));
  seq.forEach((idx, pos) => {
    const t = tiles.find(x => +x.dataset.idx === idx); g.appendChild(t);
    const inTop = pos < 10;
    t.classList.toggle('top', inTop && order === 'mod');
    t.classList.toggle('dim', order === 'mod' && !inTop);
    t.querySelector('.pos').textContent = '#' + (pos + 1);
    const mv = t.querySelector('.mv');
    if (order === 'mod' && scores) {
      const d = u.candidates[idx].rank - 1 - modelPos.get(idx);
      mv.textContent = d > 0 ? `▲${d}` : d < 0 ? `▼${-d}` : '•'; mv.className = 'mv ' + (d > 0 ? 'up' : d < 0 ? 'down' : '');
    } else { mv.textContent = ''; mv.className = 'mv'; }
    t.querySelector('.sbar i').style.width = scores ? (scores[idx] * 100).toFixed(1) + '%' : '0';
    t.title = t.title.split('\nmodel')[0] + (scores ? `\nmodel score ${scores[idx].toFixed(4)}` : '');
  });
  if (animate && !reduce) {
    tiles.forEach(t => {
      const a = first.get(t), b = t.getBoundingClientRect(), dx = a.left - b.left, dy = a.top - b.top;
      if (!dx && !dy) return;
      t.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: 'none' }], { duration: 650, easing: 'cubic-bezier(.2,.8,.2,1)' });
    });
  }
}

function setOrder(o) { order = o; $('oCov').setAttribute('aria-pressed', o === 'cov'); $('oMod').setAttribute('aria-pressed', o === 'mod'); layout(true); }
$('oCov').onclick = () => setOrder('cov');
$('oMod').onclick = () => setOrder('mod');
let pending;
['wE', 'wS', 'wB'].forEach(id => $(id).oninput = () => { labels(); clearTimeout(pending); pending = setTimeout(() => rescore(true), 60); });
$('wReset').onclick = () => { setWhatIf(DATA.users[cur]); rescore(true); };

// importance + popularity insight
const maxImp = IMPORTANCE[0][1];
$('imp').innerHTML = IMPORTANCE.map(([n, v, k]) => `<div><span>${n}</span><i class="${k}" style="width:${(100 * v / maxImp).toFixed(1)}%"></i><em>${v}</em></div>`).join('');

async function popInsight() {
  const rows = [];
  for (const u of DATA.users) {
    const p = await score(u, { e: u.total_events, s: u.num_sessions, b: u.buy_count });
    const hi = [], lo = [];
    u.candidates.forEach((c, i) => (p[i] > 0.5 ? hi : lo).push(c.popularity_score));
    const med = a => { if (!a.length) return null; const s = [...a].sort((x, y) => x - y); return s[Math.floor((s.length - 1) / 2)]; };
    rows.push([u.user_id, med(hi), med(lo)]);
  }
  const max = Math.max(...rows.flatMap(r => [r[1] || 0, r[2] || 0]));
  $('pops').innerHTML += rows.map(([id, h, l]) => `<div><span>#${id}</span><span style="display:flex;gap:6px;align-items:center"><i style="width:${(100 * (h || 0) / max).toFixed(0)}%;background:#ff8a6b"></i>${h == null ? '—' : Math.round(h)}</span><span style="display:flex;gap:6px;align-items:center"><i style="width:${(100 * (l || 0) / max).toFixed(0)}%;background:#7f86ad"></i>${l == null ? '—' : Math.round(l)}</span></div>`).join('');
}

// counters + latency bars on view
function countUp(el) {
  const target = +el.dataset.count, t0 = performance.now(), dur = reduce ? 0 : 1400;
  const tick = t => { const k = dur ? Math.min(1, (t - t0) / dur) : 1; el.textContent = Math.round(target * (1 - Math.pow(1 - k, 3))).toLocaleString(); if (k < 1) requestAnimationFrame(tick); };
  requestAnimationFrame(tick);
}
const io = 'IntersectionObserver' in window ? new IntersectionObserver(es => es.forEach(e => {
  if (!e.isIntersecting) return;
  if (e.target.dataset.count) countUp(e.target);
  if (e.target.classList.contains('lat')) e.target.querySelectorAll('.tr i').forEach(i => i.style.width = (100 * i.dataset.v / +e.target.dataset.max) + '%');
  io.unobserve(e.target);
}), { threshold: 0.3 }) : null;
document.querySelectorAll('[data-count], .lat').forEach(el => io ? io.observe(el) : (el.dataset.count ? (el.textContent = (+el.dataset.count).toLocaleString()) : el.querySelectorAll('.tr i').forEach(i => i.style.width = (100 * i.dataset.v / 22) + '%')));

async function boot() {
  pick(3);
  try {
    session = await ort.InferenceSession.create('ranker_model.onnx', { executionProviders: ['wasm'] });
    $('status').innerHTML = '<span style="color:var(--teal)">●</span> ONNX ranker loaded · scoring in your browser';
    await rescore(false);
    setTimeout(() => setOrder('mod'), reduce ? 0 : 700);
    popInsight();
  } catch (err) {
    $('status').textContent = 'Could not load the model: ' + err.message;
  }
}
boot();
