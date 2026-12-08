// The track rework view (T-5782, notes/T-5782-plan.md). Every task on the track lines in a fixed place: a task's row
// is its depth in the {after:} graph (lower is later) and a chain keeps its own columns; tasks with no arrows sit in a
// band above, by line, priority and id. Places come from the graph alone, never from state, so a card stays put.

const TRACK_MIN_RE = /\babout (\d+) min/i;
const TRACK_STATES = [['done', 'Done'], ['progress', 'In progress'], ['upnext', 'Up next'], ['ready', 'Ready'], ['after', 'Waiting']];
let TRACK_DEPS = {};   // id -> the open track tasks it waits on, as last drawn: the arrows

function trackModel() {
  const tr = DATA.track || { lines: [], planned: [], done: [], since: '' };
  const open = Object.values(DATA.tasks).filter((t) => tr.lines.includes(t.line)).sort((a, b) => num(a.id) - num(b.id));
  const byId = Object.fromEntries(open.map((t) => [t.id, t]));
  const deps = {};
  const waits = {};   // {after:} tags an arrow doesn't show: no task id, or an open task off this view
  for (const t of open) {
    deps[t.id] = [];
    waits[t.id] = [];
    for (const a of t.after) {
      const ids = a.match(/T-\d+/g) || [];
      deps[t.id].push(...ids.filter((id) => byId[id] && id !== t.id));
      if (!ids.length || ids.some((id) => !byId[id] && DATA.tasks[id])) waits[t.id].push(a);
    }
  }
  const depth = {};
  const depthOf = (id, seen = new Set()) => {
    if (depth[id] !== undefined) return depth[id];
    if (seen.has(id)) return 0;   // a cycle in the tags: break it rather than hang
    seen.add(id);
    depth[id] = deps[id].reduce((d, p) => Math.max(d, depthOf(p, seen) + 1), 0);
    return depth[id];
  };
  open.forEach((t) => depthOf(t.id));

  // chains: tasks joined by arrows either way
  const root = Object.fromEntries(open.map((t) => [t.id, t.id]));
  const find = (id) => (root[id] === id ? id : (root[id] = find(root[id])));
  for (const t of open) for (const p of deps[t.id]) root[find(p)] = find(t.id);
  const groups = {};
  for (const t of open) (groups[find(t.id)] = groups[find(t.id)] || []).push(t.id);
  const chains = Object.values(groups).filter((g) => g.length > 1)
    .sort((a, b) => b.length - a.length || num(a[0]) - num(b[0]));
  const loose = open.filter((t) => groups[find(t.id)].length === 1)
    .sort((a, b) => tr.lines.indexOf(a.line) - tr.lines.indexOf(b.line) || (PRI_RANK[a.pri] || 9) - (PRI_RANK[b.pri] || 9) || num(a.id) - num(b.id));

  // each chain laid out on its own: row = depth, a task straight down from the prerequisite it waits on longest
  const local = {};   // id -> [row, col] inside its chain
  const boxes = chains.map((g) => {
    const taken = {};
    let width = 0, height = 0;
    for (const id of g.slice().sort((a, b) => depth[a] - depth[b] || num(a) - num(b))) {
      const row = depth[id];
      const last = deps[id].slice().sort((a, b) => depth[b] - depth[a] || num(a) - num(b))[0];
      const used = taken[row] = taken[row] || new Set();
      let c = last ? local[last][1] : 0;
      if (used.has(c)) for (c = 0; used.has(c);) c += 1;
      used.add(c);
      local[id] = [row, c];
      width = Math.max(width, c + 1);
      height = Math.max(height, row + 1);
    }
    return { g, width, height };
  });
  // then packed: a chain goes under earlier ones where it fits within the tallest chain's height, else to the right
  const tall = Math.max(0, ...boxes.map((b) => b.height));
  const floor = [];   // per column, the first free row
  const place = {};   // id -> [row, col]
  for (const b of boxes) {
    let at = null;
    for (let c = 0; at === null; c++) {
      const top = Math.max(0, ...floor.slice(c, c + b.width).map((f) => f + 1));
      if (c >= floor.length || top + b.height <= tall) at = [c >= floor.length ? 0 : top, c];
    }
    for (let c = at[1]; c < at[1] + b.width; c++) floor[c] = at[0] + b.height;
    for (const id of b.g) place[id] = [at[0] + local[id][0], at[1] + local[id][1]];
  }
  return { tr, open, deps, waits, place, loose, cols: floor.length };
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
  const agent = state === 'progress' && DATA.live.agents.find((a) => a.name === t.agent);
  const min = trackMinutes(t);
  const planned = m.tr.planned.includes(t.id);
  card.append(...[el('div', { class: 'tv-tags' },
    el('span', { class: `tv-plan${planned ? ' yes' : ''}` }, planned ? 'Planned' : 'No plan'),
    min ? el('span', {}, `about ${min} min`) : null,
    agent && agent.started ? el('span', { class: 'tv-run' }, `running ${ago(agent.started)}`) : null),
  m.waits[t.id].length ? el('div', { class: 'tv-wait' }, `after ${m.waits[t.id].join(', ')}`) : null].filter(Boolean));
  if (m.place[t.id]) {
    const [row, col] = m.place[t.id];
    card.style.gridRow = String(row + 1);
    card.style.gridColumn = String(col + 1);
    card.dataset.tv = t.id;
  }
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

function renderTrack() {
  const box = $('#track');
  const m = trackModel();
  TRACK_DEPS = m.deps;
  const q = query();
  const mins = m.open.map(trackMinutes).filter((x) => x);
  const total = mins.reduce((a, b) => a + b, 0);
  const counts = Object.fromEntries(TRACK_STATES.map(([k]) => [k, 0]));
  counts.done = m.tr.done.length;
  for (const t of m.open) counts[trackState(t)] += 1;
  const since = m.tr.since ? day(m.tr.since) : '';

  const graph = el('div', { class: 'tv-graph', style: `grid-template-columns: repeat(${m.cols}, 200px)` },
    m.open.filter((t) => m.place[t.id]).map((t) => trackCard(t, m, q)));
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
      el('span', { class: 'meta' }, 'Arrows point at the task that waits')),
    m.tr.done.length ? el('div', { class: 'tv-band tv-past' }, m.tr.done.map((d) => doneCard(d, q))) : null,
    m.loose.length ? el('h3', { class: 'tv-head' }, 'No prerequisites on this view') : null,
    m.loose.length ? el('div', { class: 'tv-band' }, m.loose.map((t) => trackCard(t, m, q))) : null,
    m.cols ? el('h3', { class: 'tv-head' }, 'Chains, lower is later') : null,
    el('div', { class: 'tv-wrap' }, graph));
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
    for (const p of TRACK_DEPS[card.dataset.tv] || []) {
      const from = at(p);
      if (!from) continue;
      const a = from.getBoundingClientRect(), b = card.getBoundingClientRect();
      const x1 = a.left + a.width / 2 - box.left, y1 = a.bottom - box.top;
      const x2 = b.left + b.width / 2 - box.left, y2 = b.top - box.top - 1;
      const bend = Math.max(12, (y2 - y1) / 2);
      s.append(svg('path', { d: `M${x1} ${y1}C${x1} ${y1 + bend} ${x2} ${y2 - bend} ${x2} ${y2}`, 'marker-end': 'url(#tv-head)' }));
    }
  }
  graph.prepend(s);
}

new ResizeObserver(() => { if (view === 'track') drawTrackArrows(); }).observe($('#track'));
