// Source lines per section over time (T-5468): the complexity graph under the open-tasks one. Data: line-counts.json
// (linecounts.py). Uses $, el, svg from board.js.

let LC = null;
let LC_FOCUS = false;      // only the track and map sections
let LC_OPEN = true;
let LC_METRIC = 'lines';   // a key of LC_METRICS

// Where each metric lives on a row, and its header title. track: sim/track by part (T-5502); gross: per-day bars of what
// was added and removed (row.gross[kind], since the row before).
const LC_METRICS = {
  lines: { label: 'Lines', title: 'Source lines', field: 'sec' },
  decisions: { label: 'Decisions', title: 'Decisions', field: 'dec' },
  cases: { label: 'Case comments', title: 'Case comments', field: 'cases' },
  track: { label: 'Track parts', title: 'sim/track lines by part', field: 'track' },
  grosslines: { label: 'Lines +/-', title: 'Lines added and removed per day', gross: 'lines' },
  grossdec: { label: 'Decisions +/-', title: 'Decisions added and removed per day', gross: 'dec' },
};
try {
  LC_FOCUS = localStorage.getItem('twb-lcfocus') === '1'; LC_OPEN = localStorage.getItem('twb-lcopen') !== '0';
  const m = localStorage.getItem('twb-lcmetric');
  if (m in LC_METRICS) LC_METRIC = m;
} catch (e) { /* not remembered */ }
const LC_TRACK_COLOURS = ['--a-track', '--a-demand', '--a-schedule', '--a-schematic', '--a-community', '--a-ops', '--a-interface', '--a-performance'];
const LC_GAME = ['sim/track', 'sim/demand', 'app/map', 'app/ui', 'app/game'];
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

// The biggest parts of sim/track on the last row, one colour each; the rest as "other".
function lcTrackSeries(last) {
  const parts = Object.entries(last.track || {}).sort((a, b) => b[1] - a[1]).map(([k]) => k);
  const top = parts.slice(0, LC_TRACK_COLOURS.length - 1);
  const rest = parts.slice(top.length);
  const series = top.map((k, i) => ({ key: k, name: k, colour: `var(${LC_TRACK_COLOURS[i]})` }));
  if (rest.length) series.push({ key: '_other', name: `other (${rest.length})`, colour: 'var(--a-none)', of: rest });
  return series;
}

// Per UTC day: gross added and removed of kind ('lines' | 'dec') over the rows of that day.
function lcGrossDays(rows, kind) {
  const days = new Map();
  for (const r of rows) {
    const g = r.gross && r.gross[kind];
    if (!g) continue;
    const d = days.get(r.t.slice(0, 10)) || { day: r.t.slice(0, 10), added: 0, removed: 0 };
    d.added += g.added || 0; d.removed += g.removed || 0;
    days.set(d.day, d);
  }
  return [...days.values()].sort((a, b) => (a.day < b.day ? -1 : 1));
}

// Bars up for added, down for removed, one pair per day.
function lcGrossSvg(days, title, tip) {
  const W = 720, H = 150, L = 40, R = 34, T = 8, B = 16;
  const mid = T + (H - T - B) / 2;
  const maxVal = Math.max(1, ...days.map((d) => Math.max(d.added, d.removed)));
  const step = lcStep(maxVal);
  const top = Math.max(step, Math.ceil(maxVal / step) * step);
  const y = (v) => mid - (v / top) * ((H - T - B) / 2);
  const s = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': title });
  for (const v of [-top, 0, top]) {
    s.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: y(v), y2: y(v) }));
    s.append(svg('text', { x: L - 4, y: y(v) + 3, 'text-anchor': 'end' }, `${v > 0 ? '+' : v < 0 ? '-' : ''}${lcAxis(Math.abs(v))}`));
  }
  const bw = (W - L - R) / days.length;
  const every = Math.ceil(days.length / 8);
  days.forEach((d, i) => {
    const x = L + i * bw + bw * 0.15, w = Math.max(1, bw * 0.7);
    const show = () => { tip.textContent = `${d.day}: +${lcFmt(d.added)} / -${lcFmt(d.removed)} (net ${d.added - d.removed > 0 ? '+' : ''}${lcFmt(d.added - d.removed)})`; };
    for (const [v, colour] of [[d.added, 'var(--a-community)'], [-d.removed, 'var(--a-ops)']]) {
      const bar = svg('rect', { x, width: w, y: Math.min(y(v), mid), height: Math.abs(y(v) - mid), fill: colour });
      bar.addEventListener('mouseenter', show);
      s.append(bar);
    }
    if (!(i % every)) s.append(svg('text', { x: x + w / 2, y: H - 3, 'text-anchor': 'middle' }, new Date(d.day).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })));
  });
  s.addEventListener('mouseleave', () => { tip.textContent = ''; });
  return s;
}

function renderLineCounts() {
  const box = $('#linecounts');
  box.replaceChildren();
  const all = LC && LC.rows;
  if (!all || all.length < 2) { box.hidden = true; return; }
  box.hidden = false;
  const M = LC_METRICS[LC_METRIC];
  const days = M.gross ? lcGrossDays(all, M.gross) : [];
  const rows = M.gross ? all : LC_METRIC === 'lines' ? all : all.filter((r) => r[M.field]);
  const series = LC_METRIC === 'track' ? lcTrackSeries(rows[rows.length - 1] || {})
    : LC.sections.filter((s) => !LC_FOCUS || LC_FOCUSED.includes(s.slug))
      .map((s) => ({ key: s.slug, name: s.name, colour: `var(${LC_COLOURS[s.slug]})` }));
  const other = Object.fromEntries(series.filter((s) => s.of).map((s) => [s.key, s.of]));
  const val = (r, key) => (other[key] ? other[key].reduce((a, k) => a + ((r[M.field] || {})[k] || 0), 0) : (r[M.field] && r[M.field][key]) || 0);
  const total = (r) => series.reduce((a, s) => a + val(r, s.key), 0);
  const tip = el('span', { class: 'hmeta' });
  const save = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* not remembered */ } };
  const enough = M.gross ? days.length >= 1 : rows.length >= 2;
  const first = rows[0], last = rows[rows.length - 1];
  const delta = enough && !M.gross ? total(last) - total(first) : 0;
  const game = (r) => LC_GAME.reduce((a, k) => a + ((r.sec || {})[k] || 0), 0);
  const sumDays = (k) => days.reduce((a, d) => a + d[k], 0);
  const metricButtons = Object.entries(LC_METRICS).map(([k, m]) => el('button', { type: 'button', 'aria-pressed': String(LC_METRIC === k), onclick: () => {
    LC_METRIC = k; save('twb-lcmetric', k); renderLineCounts();
  } }, m.label));
  box.append(el('div', { class: 'hhead' },
    el('b', {}, M.title),
    ...(enough && M.gross ? [
      el('span', { class: 'hmeta' }, `+${lcFmt(sumDays('added'))} / -${lcFmt(sumDays('removed'))} over ${days.length} day(s)`),
    ] : enough ? [
      el('span', { class: 'hnow' }, lcFmt(total(last))),
      el('span', { class: 'hmeta' }, `${delta > 0 ? '+' : ''}${lcFmt(delta)} since ${first.t.slice(0, 10)}`),
      ...(LC_METRIC === 'lines' ? [el('span', { class: 'hmeta' }, `game ${lcFmt(game(last))}, tools ${lcFmt((last.sec || {}).tools || 0)}; tests ${lcFmt(last.test)} (not stacked)`)] : []),
    ] : []),
    ...metricButtons,
    el('button', { type: 'button', 'aria-pressed': String(LC_FOCUS), onclick: () => {
      LC_FOCUS = !LC_FOCUS; save('twb-lcfocus', LC_FOCUS ? '1' : '0'); renderLineCounts();
    } }, 'Track + map only'),
    el('button', { type: 'button', onclick: () => { LC_OPEN = !LC_OPEN; save('twb-lcopen', LC_OPEN ? '1' : '0'); renderLineCounts(); } }, LC_OPEN ? 'Hide' : 'Show'),
    tip));
  if (!LC_OPEN) { box.append(lcOverrides()); return; }
  if (!enough) {
    box.append(el('div', { class: 'hmeta' }, M.gross ? 'No gross history yet (linecounts.py backfill-gross fills it)' : 'No history yet for this view (need at least 2 recorded commits)'), lcOverrides());
    return;
  }
  if (M.gross) {
    box.append(el('div', { class: 'hbody' }, lcGrossSvg(days, M.title, tip), el('div', { class: 'hkey' },
      el('span', {}, el('i', { style: 'background: var(--a-community)' }), 'added'),
      el('span', {}, el('i', { style: 'background: var(--a-ops)' }), 'removed'))), lcOverrides());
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
