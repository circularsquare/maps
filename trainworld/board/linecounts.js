// Source lines per section over time (T-5468): the complexity graph under the open-tasks one. Data: line-counts.json
// (linecounts.py). Uses $, el, svg from board.js.

let LC = null;
let LC_FOCUS = false;      // only the track and map sections
let LC_OPEN = true;
try { LC_FOCUS = localStorage.getItem('twb-lcfocus') === '1'; LC_OPEN = localStorage.getItem('twb-lcopen') !== '0'; } catch (e) { /* not remembered */ }

const LC_COLOURS = { 'sim/track': '--a-track', 'sim/demand': '--a-demand', 'app/map': '--a-schedule', 'app/ui': '--a-schematic', 'app/game': '--a-community', tools: '--a-ops' };
const LC_FOCUSED = ['sim/track', 'app/map'];
const lcFmt = (n) => n.toLocaleString('en-GB');

async function loadLineCounts() {
  try {
    const r = await fetch(`line-counts.json?t=${Date.now()}`, { cache: 'no-store' });
    LC = r.ok ? await r.json() : null;
  } catch (e) { LC = null; }
}

const LC_OVERRIDES_SHOWN = 20;
function lcOverrides() {
  const list = (LC && LC.overrides) || [];
  if (!list.length) return el('div', { class: 'hmeta' }, 'Branch overrides: 0');
  const sg = (n) => `${n > 0 ? '+' : ''}${n}`;
  const items = list.slice(0, LC_OVERRIDES_SHOWN).map((o) => {
    const d = o.delta || {};
    return el('li', {},
      el('span', { class: 'hmeta' }, `${String(o.t || '').slice(0, 10)} ${o.tree || ''} ${o.task || ''}`.trim()),
      el('span', { class: 'hmeta' }, `decisions ${sg(d.decisions || 0)}, flags ${sg(d.flags || 0)}, cases ${sg(d.cases || 0)}`),
      el('span', {}, o.why || ''));
  });
  const more = list.length > items.length ? ` (newest ${items.length} shown)` : '';
  return el('details', { class: 'lcover' }, el('summary', {}, `Branch overrides (${list.length})${more}`), el('ul', {}, items));
}

function renderLineCounts() {
  const box = $('#linecounts');
  box.replaceChildren();
  const rows = LC && LC.rows;
  if (!rows || rows.length < 2) { box.hidden = true; return; }
  box.hidden = false;
  const series = LC.sections.filter((s) => !LC_FOCUS || LC_FOCUSED.includes(s.slug))
    .map((s) => ({ key: s.slug, name: s.name, colour: `var(${LC_COLOURS[s.slug]})` }));
  const total = (r) => series.reduce((a, s) => a + (r.sec[s.key] || 0), 0);
  const first = rows[0], last = rows[rows.length - 1];
  const delta = total(last) - total(first);
  const tip = el('span', { class: 'hmeta' });
  const save = (k, v) => { try { localStorage.setItem(k, v ? '1' : '0'); } catch (e) { /* not remembered */ } };
  box.append(el('div', { class: 'hhead' },
    el('b', {}, 'Source lines'),
    el('span', { class: 'hnow' }, lcFmt(total(last))),
    el('span', { class: 'hmeta' }, `${delta > 0 ? '+' : ''}${lcFmt(delta)} since ${first.t.slice(0, 10)}`),
    el('span', { class: 'hmeta' }, `tests ${lcFmt(last.test)} (not stacked)`),
    el('button', { type: 'button', 'aria-pressed': String(LC_FOCUS), onclick: () => {
      LC_FOCUS = !LC_FOCUS; save('twb-lcfocus', LC_FOCUS); renderLineCounts();
    } }, 'Track + map only'),
    el('button', { type: 'button', onclick: () => { LC_OPEN = !LC_OPEN; save('twb-lcopen', LC_OPEN); renderLineCounts(); } }, LC_OPEN ? 'Hide' : 'Show'),
    tip));
  if (!LC_OPEN) { box.append(lcOverrides()); return; }

  const W = 720, H = 130, L = 40, R = 34, T = 8, B = 16;
  const t0 = Date.parse(first.t), t1 = Date.parse(last.t);
  const x = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - R);
  const step = 25000;
  const top = Math.ceil(Math.max(...rows.map(total)) / step) * step;
  const y = (v) => T + (1 - v / top) * (H - T - B);
  const px = (r) => x(Date.parse(r.t)).toFixed(1);
  const s = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Source lines per section over time' });
  for (let v = 0; v <= top; v += step) {
    s.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: y(v), y2: y(v) }));
    s.append(svg('text', { x: L - 4, y: y(v) + 3, 'text-anchor': 'end' }, `${v / 1000}k`));
  }
  const acc = rows.map(() => 0);
  for (const sr of series) {
    const lo = acc.slice();
    rows.forEach((r, i) => { acc[i] += r.sec[sr.key] || 0; });
    const up = rows.map((r, i) => `${px(r)},${y(acc[i]).toFixed(1)}`);
    const dn = rows.map((r, i) => `${px(r)},${y(lo[i]).toFixed(1)}`).reverse();
    s.append(svg('polygon', { points: up.concat(dn).join(' '), fill: sr.colour }));
  }
  s.append(svg('polyline', { class: 'tot', points: rows.map((r) => `${px(r)},${y(total(r)).toFixed(1)}`).join(' ') }));
  s.append(svg('text', { class: 'totl', x: x(t1) + 4, y: y(total(last)) + 3 }, `${(total(last) / 1000).toFixed(1)}k`));
  for (const r of rows) {
    const name = LC.milestones[Object.keys(LC.milestones).find((c) => r.c.startsWith(c))];
    if (!name) continue;
    s.append(svg('line', { class: 'mile', x1: px(r), x2: px(r), y1: T, y2: H - B }));
    s.append(svg('text', { x: Number(px(r)) + 3, y: T + 8 }, name));
  }
  const every = Math.ceil(rows.length / 8);
  rows.forEach((r, i) => {
    if (i % every) return;
    s.append(svg('text', { x: px(r), y: H - 3, 'text-anchor': 'middle' }, new Date(r.t).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })));
  });
  const hov = svg('line', { class: 'hov', y1: T, y2: H - B, visibility: 'hidden' });
  s.append(hov);
  s.addEventListener('mousemove', (e) => {
    const mx = ((e.clientX - s.getBoundingClientRect().left) / s.getBoundingClientRect().width) * W;
    const r = rows.reduce((a, b) => (Math.abs(x(Date.parse(b.t)) - mx) < Math.abs(x(Date.parse(a.t)) - mx) ? b : a));
    hov.setAttribute('x1', px(r)); hov.setAttribute('x2', px(r)); hov.setAttribute('visibility', 'visible');
    tip.textContent = `${r.t.replace('T', ' ').replace('Z', ' UTC')}: ${series.map((sr) => `${sr.key} ${lcFmt(r.sec[sr.key] || 0)}`).join(', ')}; total ${lcFmt(total(r))}; tests ${lcFmt(r.test)}`;
  });
  s.addEventListener('mouseleave', () => { hov.setAttribute('visibility', 'hidden'); tip.textContent = ''; });
  const keyRows = series.slice().reverse().map((sr) => el('span', {},
    el('i', { style: `background: ${sr.colour}` }), sr.name, el('em', {}, lcFmt(last.sec[sr.key] || 0))));
  box.append(el('div', { class: 'hbody' }, s, el('div', { class: 'hkey' }, keyRows)), lcOverrides());
}
