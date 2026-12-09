// The track rework view (T-5782). Every card's place and arrows come stored from build.py (track_layout), so finishing
// a task only turns its card grey.

const TRACK_MIN_RE = /\babout (\d+) min/i;
const TRACK_STATES = [['done', 'Done'], ['progress', 'In progress'], ['upnext', 'Up next'], ['ready', 'Ready'], ['after', 'Waiting']];
let TRACK_LAYOUT = {};   // id -> {row, col, after}, as last drawn

function trackModel() {
  const tr = DATA.track || { lines: [], planned: [], done: [], since: '', layout: {} };
  const open = Object.values(DATA.tasks).filter((t) => tr.lines.includes(t.line)).sort((a, b) => num(a.id) - num(b.id));
  const byId = Object.fromEntries(open.map((t) => [t.id, t]));
  const waits = {};   // {after:} tags an arrow doesn't show: no task id, or an open task off this view
  for (const t of open) {
    waits[t.id] = t.after.filter((a) => {
      const ids = a.match(/T-\d+/g) || [];
      return !ids.length || ids.some((id) => !byId[id] && DATA.tasks[id]);
    });
  }
  return { tr, open, byId, waits };
}

/** the task's state on this view: one of TRACK_STATES' keys */
function trackState(t) {
  if (t.status === 'progress') return 'progress';
  if ((DATA.upnext || []).includes(t.id)) return 'upnext';
  return t.status === 'ready' ? 'ready' : 'after';
}

function trackMinutes(t) {
  const m = TRACK_MIN_RE.exec((t.fields || {}).context || '');
  return m ? Number(m[1]) : null;
}

function trackCard(t, m, q) {
  const state = trackState(t);
  const card = taskCard(t, state);
  const running = DATA.live.running || DATA.live.agents || [];
  const agent = state === 'progress' && (running.find((a) => ((a.task || '').match(/\bT-\d+\b/g) || []).includes(t.id)) || running.find((a) => a.name === t.agent));
  const min = trackMinutes(t);
  const planned = m.tr.planned.includes(t.id);
  const runText = agent
    ? (agent.stage === 'between' && agent.reported ? `between runs, reported ${ago(agent.reported)}`
      : `${(agent.stage_label || 'running').toLowerCase()}${agent.started ? ` ${ago(agent.started)}` : ''}`)
    : null;
  card.append(...[el('div', { class: 'tv-tags' },
    el('span', { class: `tv-plan${planned ? ' yes' : ''}` }, planned ? 'Planned' : 'No plan'),
    min ? el('span', {}, `about ${min} min`) : null,
    runText ? el('span', { class: 'tv-run' }, runText) : null),
  m.waits[t.id].length ? el('div', { class: 'tv-wait' }, `after ${m.waits[t.id].join(', ')}`) : null].filter(Boolean));
  if (q && !taskHits(t, q)) card.classList.add('dim');
  return card;
}

function doneCard(d, q) {
  const closed = /^closed without code/i.test(d.outcome);
  return el('button', {
    class: `card task tv-done${closed ? ' closed' : ''}${q && !`${d.id} ${d.text} ${d.outcome}`.toLowerCase().includes(q) ? ' dim' : ''}`,
    type: 'button', style: colour('done'), title: `${day(d.day)}: ${d.outcome}`, onclick: () => goTask(d.id),
  }, el('div', { class: 'row' }, el('div', { class: 'name' }, d.id), closed ? el('div', { class: 'agent' }, 'closed') : null, priBadge(d.pri)),
  el('div', { class: 'ttl' }, d.text));
}

function placed(card, id, at) {
  card.style.gridRow = String(at.row + 1);
  card.style.gridColumn = String(at.col + 1);
  card.dataset.tv = id;
  return card;
}

function renderTrack() {
  const box = $('#track');
  const m = trackModel();
  TRACK_LAYOUT = m.tr.layout;
  const q = query();
  const mins = m.open.map(trackMinutes).filter((x) => x);
  const total = mins.reduce((a, b) => a + b, 0);
  const counts = Object.fromEntries(TRACK_STATES.map(([k]) => [k, 0]));
  counts.done = m.tr.done.length;
  for (const t of m.open) counts[trackState(t)] += 1;
  const since = m.tr.since ? day(m.tr.since) : '';

  const doneById = Object.fromEntries(m.tr.done.map((d) => [d.id, d]));
  const cards = Object.entries(TRACK_LAYOUT).map(([id, at]) => {
    if (m.byId[id]) return placed(trackCard(m.byId[id], m, q), id, at);
    return doneById[id] ? placed(doneCard(doneById[id], q), id, at) : null;   // a task that left these lines keeps its cell
  }).filter(Boolean);
  const cols = Math.max(0, ...Object.values(TRACK_LAYOUT).map((at) => at.col + 1));
  const past = m.tr.done.filter((d) => !TRACK_LAYOUT[d.id]);
  const graph = el('div', { class: 'tv-graph', style: `grid-template-columns: repeat(${cols}, 200px)` }, cards);
  box.replaceChildren(
    el('div', { class: 'tv-top' },
      el('h2', { class: 'section' }, 'Track rework',
        el('span', { class: 'n' }, ` ${m.open.length} open, ${counts.done} done since ${since}`)),
      total ? el('span', { class: 'meta' }, `about ${Math.round(total / 60)} h left for the ${mins.length} with an estimate`) : null,
      el('button', { class: 'btn', type: 'button', onclick: () => {
        openPanel({ kind: 'notes', name: TRACK_REWORK_NOTE });
        if (NOTES_CACHE[TRACK_REWORK_NOTE]) loadNotes(TRACK_REWORK_NOTE, true);
      } }, 'Status report')),
    el('div', { class: 'tv-key' }, TRACK_STATES.map(([k, name]) => el('span', { style: colour(k) }, el('i'), `${name} ${counts[k]}`)),
      el('span', { class: 'meta' }, 'Lower is later; arrows point at the task that waits')),
    el('div', { class: 'tv-wrap' }, graph),
    ...(past.length ? [el('h3', { class: 'tv-head' }, 'Done earlier'),
      el('div', { class: 'tv-band' }, past.map((d) => doneCard(d, q)))] : []));
  requestAnimationFrame(drawTrackArrows);
}

function drawTrackArrows() {
  const graph = $('#track .tv-graph');
  if (!graph || view !== 'track') return;
  const old = graph.querySelector('svg.tv-arrows');
  if (old) old.remove();
  const box = graph.getBoundingClientRect();
  const s = svg('svg', { class: 'tv-arrows', width: graph.scrollWidth, height: graph.scrollHeight, 'aria-hidden': 'true' },
    svg('defs', {}, svg('marker', { id: 'tv-head', viewBox: '0 0 8 8', refX: 7, refY: 4, markerWidth: 7, markerHeight: 7, orient: 'auto' },
      svg('path', { d: 'M0 0L8 4L0 8z' }))));
  const at = (id) => graph.querySelector(`[data-tv="${id}"]`);
  for (const card of graph.querySelectorAll('[data-tv]')) {
    for (const p of TRACK_LAYOUT[card.dataset.tv].after) {
      const from = at(p);
      if (!from) continue;
      const a = from.getBoundingClientRect(), b = card.getBoundingClientRect();
      const x1 = a.left + a.width / 2 - box.left, y1 = a.bottom - box.top;
      const x2 = b.left + b.width / 2 - box.left, y2 = b.top - box.top - 1;
      const bend = Math.max(12, (y2 - y1) / 2);
      // past a row, run down the gap beside the target's column: behind a card it would read as that card's arrow
      const gap = b.left - box.left - 7;
      const d = y2 - y1 > a.height ? `M${x1} ${y1}V${y1 + 7}H${gap}V${y2 - 8}H${x2}V${y2}`
        : `M${x1} ${y1}C${x1} ${y1 + bend} ${x2} ${y2 - bend} ${x2} ${y2}`;
      s.append(svg('path', { d, 'marker-end': 'url(#tv-head)' }));
    }
  }
  graph.prepend(s);
}

new ResizeObserver(() => { if (view === 'track') drawTrackArrows(); }).observe($('#track'));
