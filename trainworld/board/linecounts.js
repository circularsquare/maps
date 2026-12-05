// Source lines per section over time (T-5468): the complexity graph under the open-tasks one. Data: line-counts.json
// (linecounts.py). Uses $, el, svg from board.js.

let LC = null;
let LC_FOCUS = false;      // only the track and map sections
let LC_OPEN = true;
let LC_METRIC = 'lines';   // lines | decisions | cases
try {
  LC_FOCUS = localStorage.getItem('twb-lcfocus') === '1'; LC_OPEN = localStorage.getItem('twb-lcopen') !== '0';
  const m = localStorage.getItem('twb-lcmetric');
  if (m === 'decisions' || m === 'cases') LC_METRIC = m;
} catch (e) { /* not remembered */ }

// Where each metric lives on a row, and its header title.
const LC_METRICS = {
  lines: { label: 'Lines', title: 'Source lines', field: 'sec' },
  decisions: { label: 'Decisions', title: 'Decisions', field: 'dec' },
  cases: { label: 'Case comments', title: 'Case comments', field: 'cases' },
};
const LC_STEPS = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000];
// Smallest nice step that gives at most 6 grid intervals.
const lcStep = (maxVal) => LC_STEPS.find((s) => maxVal / s <= 6) || LC_STEPS[LC_STEPS.length - 1];
const lcAxis = (v) => (v < 1000 ? String(v) : `${Number((v / 1000).toFixed(1))}k`);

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
  const all = LC && LC.rows;
  if (!all || all.length < 2) { box.hidden = true; return; }
  box.hidden = false;
  const M = LC_METRICS[LC_METRIC];
  const rows = LC_METRIC === 'lines' ? all : all.filter((r) => r[M.field]);
  const val = (r, key) => (r[M.field] && r[M.field][key]) || 0;
  const series = LC.sections.filter((s) => !LC_FOCUS || LC_FOCUSED.includes(s.slug))
    .map((s) => ({ key: s.slug, name: s.name, colour: `var(${LC_COLOURS[s.slug]})` }));
  const total = (r) => series.reduce((a, s) => a + val(r, s.key), 0);
  const tip = el('span', { class: 'hmeta' });
  const save = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* not remembered */ } };
  const enough = rows.length >= 2;
  const first = rows[0], last = rows[rows.length - 1];
  const delta = enough ? total(last) - total(first) : 0;
  const metricButtons = Object.entries(LC_METRICS).map(([k, m]) => el('button', { type: 'button', 'aria-pressed': String(LC_METRIC === k), onclick: () => {
    LC_METRIC = k; save('twb-lcmetric', k); renderLineCounts();
  } }, m.label));
  box.append(el('div', { class: 'hhead' },
    el('b', {}, M.title),
    ...(enough ? [
      el('span', { class: 'hnow' }, lcFmt(total(last))),
      el('span', { class: 'hmeta' }, `${delta > 0 ? '+' : ''}${lcFmt(delta)} since ${first.t.slice(0, 10)}`),
      ...(LC_METRIC === 'lines' ? [el('span', { class: 'hmeta' }, `tests ${lcFmt(last.test)} (not stacked)`)] : []),
    ] : []),
    ...metricButtons,
    el('button', { type: 'button', 'aria-pressed': String(LC_FOCUS), onclick: () => {
      LC_FOCUS = !LC_FOCUS; save('twb-lcfocus', LC_FOCUS ? '1' : '0'); renderLineCounts();
    } }, 'Track + map only'),
    el('button', { type: 'button', onclick: () => { LC_OPEN = !LC_OPEN; save('twb-lcopen', LC_OPEN ? '1' : '0'); renderLineCounts(); } }, LC_OPEN ? 'Hide' : 'Show'),
    tip));
  if (!LC_OPEN) { box.append(lcOverrides()); return; }
  if (!enough) {
    box.append(el('div', { class: 'hmeta' }, 'No decision history yet (need at least 2 recorded commits)'), lcOverrides());
    return;
  }

  const W = 720, H = 130, L = 40, R = 34, T = 8, B = 16;
  const t0 = Date.parse(first.t), t1 = Date.parse(last.t);
  const x = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - R);
  const maxVal = Math.max(...rows.map(total));
  const step = lcStep(maxVal);
  const top = Math.max(step, Math.ceil(maxVal / step) * step);
  const y = (v) => T + (1 - v / top) * (H - T - B);
  const px = (r) => x(Date.parse(r.t)).toFixed(1);
  const s = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${M.title} per section over time` });
  for (let v = 0; v <= top; v += step) {
    s.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: y(v), y2: y(v) }));
    s.append(svg('text', { x: L - 4, y: y(v) + 3, 'text-anchor': 'end' }, lcAxis(v)));
  }
  const acc = rows.map(() => 0);
  for (const sr of series) {
    const lo = acc.slice();
    rows.forEach((r, i) => { acc[i] += val(r, sr.key); });
    const up = rows.map((r, i) => `${px(r)},${y(acc[i]).toFixed(1)}`);
    const dn = rows.map((r, i) => `${px(r)},${y(lo[i]).toFixed(1)}`).reverse();
    s.append(svg('polygon', { points: up.concat(dn).join(' '), fill: sr.colour }));
  }
  s.append(svg('polyline', { class: 'tot', points: rows.map((r) => `${px(r)},${y(total(r)).toFixed(1)}`).join(' ') }));
  s.append(svg('text', { class: 'totl', x: x(t1) + 4, y: y(total(last)) + 3 }, lcAxis(total(last))));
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
    tip.textContent = `${r.t.replace('T', ' ').replace('Z', ' UTC')}: ${series.map((sr) => `${sr.key} ${lcFmt(val(r, sr.key))}`).join(', ')}; total ${lcFmt(total(r))}${LC_METRIC === 'lines' ? `; tests ${lcFmt(r.test)}` : ''}`;
  });
  s.addEventListener('mouseleave', () => { hov.setAttribute('visibility', 'hidden'); tip.textContent = ''; });
  const keyRows = series.slice().reverse().map((sr) => el('span', {},
    el('i', { style: `background: ${sr.colour}` }), sr.name, el('em', {}, lcFmt(val(last, sr.key)))));
  box.append(el('div', { class: 'hbody' }, s, el('div', { class: 'hkey' }, keyRows)), lcOverrides());
}
