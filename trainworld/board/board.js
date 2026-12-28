// The trainworld board (T-3391, T-3392). Reads data.json, which build.py writes, and the inbox through
// serve.py's /twboard/_inbox; notes/T-3391.md has the formats.
'use strict';

const PRI_RANK = { P1: 1, P2: 2, P3: 3, P4: 4 };
const PRIS = ['P1', 'P2', 'P3', 'P4'];
const POLL_MS = 15000;
const TRACK_REWORK_NOTE = 'track-rework-status-report.md';
const $ = (sel) => document.querySelector(sel);

let DATA = null;
let HIST = null;            // history.json: the open-task counts per hour (history.py), for the graph
let HIST_BY = 'area';       // the graph stacks by area or by priority
let HIST_OPEN = true;
try { HIST_BY = localStorage.getItem('twb-histby') || 'area'; HIST_OPEN = localStorage.getItem('twb-histopen') !== '0'; } catch (e) { /* not remembered */ }
/** every task in data.json is counted and shown, including P4 */
function counted(t) { return !!t; }
const MSG_READ_TTL_MS = 4 * 60 * 60 * 1000;
let VIEW = null;            // the lines as the board shows them: data.json plus her queued moves
let INBOX = { ok: false, pending: [], pads: [], replies: [], last_at: null, sent_at: null };
let MSG = { ok: false, messages: [], unread: 0, need_unread: 0, total: 0 }; // orchestrator messages (T-5167)
let msgNeedOnly = false;
let msgReplyTo = null;
let panel = null;           // {kind: 'line', slug} | {kind: 'ask', id} | {kind: 'queue'} | {kind: 'pad'} | {kind: 'messages'} | {kind: 'closed', id} | {kind: 'notes', name}
const drafts = {};          // text typed in the panel, by field key, so a re-render keeps it
const opened = new Set();   // task comment boxes that are open
let confirm = null;         // {key, action}: a select change waiting for Queue change or Cancel
const withdrawn = new Set();
let REQ = null;             // requests.json: player request groups, their reports, pasted items
let view = 'board';         // 'board' | 'requests' | 'changelog' | 'track' (a task panel opens over the board or the track view)
// one changelog list's state (T-3424); menu: the item whose area menu is open (T-3466)
const clState = (list) => ({ list, data: null, ok: true, status: {}, timers: {}, conflict: {}, menu: null, folded: {}, byArea: false, all: false });
const CLS = { next: clState('next') };
let CL = CLS.next;          // the list on screen
let clLists = ['next'];     // the lists serve.py has a file for
const expanded = new Set(); // request groups showing their reports
let lastGroup = null;       // the group last opened, kept in the URL hash
let groupForm = null;       // {gid, kind: 'accept' | 'merge' | 'dismiss' | 'comment'}
const notesOpen = new Set(); // task rows showing their notes
const toolsOpen = new Set(); // task rows showing their priority and line selects
let flashTask = null;       // the task a link just landed on, highlighted briefly
let flashUntil = 0;
let ARCHIVE = null;         // archive.json, loaded on demand when a closed task is opened or board search has text
let ARCHIVED = new Set();   // closed task numbers, from data.json
const NOTES_CACHE = {};     // notes name -> {state: 'loading' | 'ok' | 'missing', text}
let hashApplied = false;    // the URL hash is read once data.json is in (a task id needs it)

function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') e.className = v;
    else if (k === 'style') e.style.cssText = v;
    else if (k === 'value') e.value = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) e.append(kid);
  return e;
}
const colour = (key) => `--c: var(--s-${key})`;

const SVG_NS = 'http://www.w3.org/2000/svg';
// small line icons, 16 px box, drawn in currentColor
const ICONS = {
  need: [['circle', { cx: 8, cy: 8, r: 7, fill: 'currentColor', stroke: 'none' }],
    ['path', { d: 'M8 4.2v4.6', style: 'stroke: var(--icon-on, #fff)', 'stroke-width': 1.9 }],
    ['circle', { cx: 8, cy: 11.4, r: 1.05, style: 'fill: var(--icon-on, #fff)', stroke: 'none' }]],
  context: [['rect', { x: 3, y: 3, width: 10, height: 10, rx: 1.5 }]],
  goal: [['path', { d: 'M2.5 8h10M9 4.5 12.5 8 9 11.5' }]],
  other: [['circle', { cx: 3.5, cy: 8, r: 1.3, fill: 'currentColor', stroke: 'none' }],
    ['circle', { cx: 8, cy: 8, r: 1.3, fill: 'currentColor', stroke: 'none' }],
    ['circle', { cx: 12.5, cy: 8, r: 1.3, fill: 'currentColor', stroke: 'none' }]],
  eye: [['path', { d: 'M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8 12.1 12.5 8 12.5 1.5 8 1.5 8z' }], ['circle', { cx: 8, cy: 8, r: 2 }]],
  'eye-off': [['path', { d: 'M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8 12.1 12.5 8 12.5 1.5 8 1.5 8z' }], ['circle', { cx: 8, cy: 8, r: 2 }],
    ['path', { d: 'M2.5 13.5 13.5 2.5' }]],
  star: [['path', { d: 'M8 2l1.8 3.7 4 .6-2.9 2.8.7 4L8 11.2 4.4 13.1l.7-4L2.2 6.3l4-.6z' }]],
  undo: [['path', { d: 'M5.5 3.5 2.5 6.5l3 3' }], ['path', { d: 'M2.5 6.5h7a3.5 3.5 0 0 1 0 7H6' }]],
  grip: [['circle', { cx: 5.5, cy: 3.5, r: 1.1 }], ['circle', { cx: 10.5, cy: 3.5, r: 1.1 }], ['circle', { cx: 5.5, cy: 8, r: 1.1 }],
    ['circle', { cx: 10.5, cy: 8, r: 1.1 }], ['circle', { cx: 5.5, cy: 12.5, r: 1.1 }], ['circle', { cx: 10.5, cy: 12.5, r: 1.1 }]],
  chev: [['path', { d: 'M6 4l4 4-4 4' }]],
  // the changelog's areas (T-3466), as the game draws them (app/src/ui/widgets.tsx, Changelog.tsx)
  'a-track': [['path', { d: 'M2.5 10.5l8-8M5.5 13.5l8-8M3 9l4 4M6 6l4 4M9 3l4 4' }]],
  'a-demand': [['circle', { class: 'bubble', cx: 8, cy: 8, r: 5.5 }]],
  'a-scheduling': [['path', { d: 'M1.5 2.5h13M1.5 13.5h13M2 13.5l4-11M7.5 2.5l4 11M10 13.5l4-11' }]],
  'a-fares': [['rect', { x: 1.5, y: 3.5, width: 10, height: 6.5 }], ['circle', { cx: 6.5, cy: 6.75, r: 1.4 }],
    ['circle', { class: 'bg', cx: 11.5, cy: 11.5, r: 3 }], ['circle', { cx: 11.5, cy: 11.5, r: 1.2 }]],
  'a-schematic': [['path', { d: 'M1.5 4l4-1.5 5 2 4-1.5v9.5l-4 1.5-5-2-4 1.5zM5.5 2.5V12M10.5 4.5V14' }]],
  'a-community': [['circle', { cx: 8, cy: 5.2, r: 2.9 }], ['path', { d: 'M2.4 14.2c.6-3 2.9-4.6 5.6-4.6s5 1.6 5.6 4.6' }]],
  'a-performance': [['rect', { class: 'screen', x: 1.5, y: 2.5, width: 13, height: 8.5, rx: 1 }], ['path', { d: 'M8 11v2.5M5 13.8h6' }]],
  'a-other': [['circle', { cx: 8, cy: 8, r: 2, fill: 'currentColor', stroke: 'none' }]],
  'a-bug': [['path', { d: 'M6.2 4.8a1.8 1.8 0 013.6 0' }], ['rect', { x: 4.8, y: 4.8, width: 6.4, height: 9.2, rx: 3.2 }],
    ['path', { d: 'M8 7.6V14M4.8 8.6H2.4M4.8 11.6l-2.2 1.5M11.2 8.6h2.4M11.2 11.6l2.2 1.5M5.3 6.3L3.4 4.6M10.7 6.3l1.9-1.7' }]],
};
function icon(name) {
  const s = document.createElementNS(SVG_NS, 'svg');
  for (const [k, v] of Object.entries({ viewBox: '0 0 16 16', width: 14, height: 14, fill: 'none', stroke: 'currentColor',
    'stroke-width': 1.5, 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true', class: `ic ic-${name}` })) s.setAttribute(k, v);
  for (const [tag, attrs] of ICONS[name]) {
    const e = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    s.append(e);
  }
  return s;
}

/** a priority as a small pill in its colour (P1 strongest) */
function priBadge(p) {
  return p && PRI_RANK[p] ? el('span', { class: `pri ${p.toLowerCase()}` }, p) : el('span', { class: 'pri none' }, 'no priority');
}
/** when the task first launched and how many launches it has had; warn/high colours follow the retry count (3rd / 5th run) */
function runBadge(t) {
  const free = Object.entries(t.readonly || {}).map(([kind, n]) => `${n} ${kind}`).join(', ');
  if (!t.runs && !t.launches && !free) return null;
  const level = t.runs >= 5 ? ' high' : t.runs >= 3 ? ' warn' : '';
  const age = t.first_launch ? ago(t.first_launch) : '';
  const main = t.launches
    ? [age ? `started ${age} ago` : '', `${t.launches} ${t.launches === 1 ? 'launch' : 'launches'}`].filter(Boolean).join(' · ')
    : (t.runs ? `run ${t.runs} · ${t.hours.toFixed(1)} h` : '');
  const text = [main, free ? `${free} not counted` : ''];
  return el('span', { class: `runs${level}` }, text.filter(Boolean).join(' · '));
}
/** text with its P1..P4 shown as pills, the rest as rich text */
function withPri(text) {
  return String(text).split(/\b(P[1-4])\b/).flatMap((part, i) => (i % 2 ? [priBadge(part)] : [].concat(rich(part))));
}
/** a priority select tinted in the chosen priority's colour */
function tintPri(sel) {
  const set = () => { sel.dataset.pri = sel.value; };
  set();
  sel.addEventListener('change', set);
  return sel;
}

function ago(iso) {
  const t = Date.parse(iso);
  if (!isFinite(t)) return '';
  const m = Math.max(0, Math.round((Date.now() - t) / 60000));
  if (m < 60) return `${m} min`;
  const h = Math.floor(m / 60);
  if (h < 48) return m % 60 ? `${h} h ${m % 60} min` : `${h} h`;
  return `${Math.floor(h / 24)} days`;
}
function clock(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return '';
  return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
}
function day(s) {
  const d = new Date(s + 'T12:00:00');
  return isNaN(d) ? s : d.toLocaleDateString([], { day: 'numeric', month: 'short' });
}

// ---------- loading ----------

// The page used to reload data.json only on a click or when the orchestrator handled one of her actions, so
// tasks started or closed since then never showed. Every few minutes it rebuilds itself, unless she is mid-edit.
const AUTO_REBUILD_MS = 120000;
let lastRebuild = Date.now();
function boardBusy() {
  const a = document.activeElement;
  const typing = a && (a.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName));
  return !!typing || !!clDrag.id || !!RM.drag || !!RM.timer || clTyping() || $('#refresh').disabled;
}
async function rebuild() {
  const btn = $('#refresh');
  if (btn.disabled) return;
  btn.disabled = true;
  try {
    setBuilt('Rebuilding');
    if (!DATA) {
      await Promise.all([fetchInbox(), fetchMessages()]);
      await load('Rebuilding');
    }
    const failed = await requestRebuild();
    await Promise.all([fetchInbox(), fetchMessages()]);
    if (failed) {
      setBuilt(failed, true);
      render();
    } else await load();
  } finally {
    lastRebuild = Date.now();
    btn.disabled = false;
  }
}

async function requestRebuild() {
  try {
    let r = await fetch('_run/rebuild', { method: 'POST', headers: { 'X-Maps-Run': '1' } });
    while (r.ok) {
      const s = await r.json();
      if (!s.running) return s.code === 0 ? null : `Rebuild failed${s.line ? ' · ' + s.line : ''}`;
      await new Promise((res) => setTimeout(res, 250));
      r = await fetch('_run/rebuild', { cache: 'no-store' });
    }
    return `Rebuild unavailable (${r.status})`;
  } catch (e) {
    return 'Server not reachable';
  }
}

// an older data.json still says high/low: both are the one Ready pool now
function legacyStatus(d) {
  const fix = (k) => (k === 'high' || k === 'low' ? 'ready' : k);
  const seen = new Set();
  d.columns = (d.columns || []).filter((c) => { c.key = fix(c.key); if (c.key === 'ready') c.name = 'Ready'; if (seen.has(c.key)) return false; seen.add(c.key); return true; });
  for (const t of Object.values(d.tasks || {})) t.status = fix(t.status);
  for (const l of d.lines || []) {
    l.status = fix(l.status);
    if (l.counts && (l.counts.high || l.counts.low)) { l.counts.ready = (l.counts.ready || 0) + (l.counts.high || 0) + (l.counts.low || 0); delete l.counts.high; delete l.counts.low; }
  }
}

/** the best priority (1..4) of a line's open ready tasks; 9 when none has one */
function bestReadyPri(line) {
  let best = 9;
  for (const id of line.tasks) { const t = DATA.tasks[id]; if (counted(t) && t.status === 'ready') best = Math.min(best, PRI_RANK[t.pri] || 9); }
  return best;
}

/** Ready is two columns: lines holding a P1 or P2 ready task, and the rest (T-4101). Tasks and counts keep status 'ready'. */
const READY_SPLIT = 2;
function gridColumns() {
  return DATA.columns.flatMap((c) => (c.key === 'ready'
    ? [{ ...c, id: 'ready-p2', name: 'Ready, P2 lines' }, { ...c, id: 'ready', name: 'Ready, other lines' }]
    : [{ ...c, id: c.key }]));
}
/** the grid column a line sits in */
function colId(line) {
  return line.status === 'ready' && bestReadyPri(line) <= READY_SPLIT ? 'ready-p2' : line.status;
}

async function load(status) {
  try {
    const r = await fetch(`data.json?t=${Date.now()}`, { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status);
    const next = await r.json();
    if (!next.built) throw new Error('Missing build time');
    if (DATA && next.built < DATA.built) {
      setBuilt('The saved board is older', true);
      return;
    }
    legacyStatus(next);
    DATA = next;
  } catch (e) {
    if (!status) setBuilt('Could not load the board', true);
    return;
  }
  try {
    const r = await fetch(`requests.json?t=${Date.now()}`, { cache: 'no-store' });
    if (r.ok) REQ = await r.json();
  } catch (e) { /* a build from before stage 3: no requests yet */ }
  try {
    const r = await fetch(`history.json?t=${Date.now()}`, { cache: 'no-store' });
    HIST = r.ok ? await r.json() : null;
  } catch (e) { HIST = null; }
  await loadLineCounts();
  ARCHIVED = new Set(DATA.archived || []);
  ARCHIVE = null;
  archiveLoading = null;
  for (const k of Object.keys(NOTES_CACHE)) if (NOTES_CACHE[k].state !== 'loading') loadNotes(k, true);
  const first = !hashApplied;
  if (first) { hashApplied = true; applyHash(); }
  if (panel && panel.kind === 'closed') loadArchive();
  setBuilt(status);
  render();
  if (first && panel && panel.task) {
    const row = $(`#panel [data-task="${panel.task}"]`);
    if (row) row.scrollIntoView({ block: 'center' });
  }
}

function setBuilt(text, bad) {
  const b = $('#built');
  b.textContent = [DATA && `Showing board built at ${clock(DATA.built)}`, text].filter(Boolean).join(' · ');
  b.classList.toggle('bad', !!bad);
}

// ---------- the inbox ----------

function padsSig(pads) { return (pads || []).map((p) => p.id + (p.handled ? 'h' : '')).join(); }
function msgSig(st) { return `${st.ok}:${st.unread}:${st.total}:${(st.messages || []).map((m) => m.id + (m.read ? 'r' : 'u')).join()}`; }

/** true when the pending list, sent pads, or sent replies changed */
async function fetchInbox() {
  const before = INBOX.pending.map((a) => a.id).join();
  const beforePads = padsSig(INBOX.pads);
  const beforeReplies = padsSig(INBOX.replies);
  try {
    const r = await fetch('_inbox', { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status);
    INBOX = { ok: true, ...(await r.json()) };
    // pad-send and orch-reply wake watch.py immediately and have their own lists; they are not queued changes
    INBOX.pending = INBOX.pending.filter((a) => a.type !== 'pad-send' && a.type !== 'orch-reply');
    INBOX.pads = INBOX.pads || [];
    INBOX.replies = INBOX.replies || [];
  } catch (e) {
    INBOX = { ok: false, pending: [], pads: [], replies: [], last_at: null, sent_at: null };
  }
  return INBOX.pending.map((a) => a.id).join() !== before
    || padsSig(INBOX.pads) !== beforePads
    || padsSig(INBOX.replies) !== beforeReplies;
}

/** true when orchestrator messages or read state changed */
async function fetchMessages() {
  const before = msgSig(MSG);
  try {
    const r = await fetch('_messages', { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status);
    MSG = { ok: true, ...(await r.json()) };
    MSG.messages = MSG.messages || [];
  } catch (e) {
    MSG = { ok: false, messages: [], unread: 0, need_unread: 0, total: 0 };
  }
  return msgSig(MSG) !== before;
}

async function postMessages(obj) {
  try {
    const r = await fetch('_messages', {
      method: 'POST', headers: { 'X-Maps-Run': '1', 'Content-Type': 'application/json' }, body: JSON.stringify(obj),
    });
    if (!r.ok) throw new Error(r.status);
    MSG = { ok: true, ...(await r.json()) };
    MSG.messages = MSG.messages || [];
    renderTop();
    if (panel && panel.kind === 'messages') renderPanel();
    return true;
  } catch (e) {
    setBuilt('Could not update message read state', true);
    return false;
  }
}

async function sendOrchReply() {
  const text = (drafts['orch-reply'] || '').trim();
  if (!text) return;
  const payload = { type: 'orch-reply', text };
  if (msgReplyTo) payload.reply_to = msgReplyTo;
  const ok = await post(payload);
  if (ok) {
    delete drafts['orch-reply'];
    msgReplyTo = null;
    if (panel && panel.kind === 'messages') renderPanel();
  }
}

async function post(obj) {
  try {
    const r = await fetch('_inbox', {
      method: 'POST', headers: { 'X-Maps-Run': '1', 'Content-Type': 'application/json' }, body: JSON.stringify(obj),
    });
    if (!r.ok) throw new Error(r.status);
  } catch (e) {
    setBuilt(`Not saved: ${e.message === '413' ? 'too long' : 'server not reachable'}`, true);
    return false;
  }
  await fetchInbox();
  render();
  return true;
}

const queue = post;

async function withdraw(id) {
  withdrawn.add(id);
  await post({ handled: id, by: 'anita', note: 'withdrawn' });
}

/** pending actions that touch a line (itself or one of its tasks) or a task */
function pendingFor(slug, taskId) {
  return INBOX.pending.filter((a) => (taskId ? a.task === taskId : a.line === slug || (a.task && DATA.tasks[a.task] && DATA.tasks[a.task].line === slug)));
}

function sent() {
  return INBOX.sent_at && (!INBOX.last_at || INBOX.sent_at >= INBOX.last_at);
}

// her queued reorders and area moves, laid over data.json so the board shows where she put things
function buildView() {
  const lines = DATA.lines.map((l) => ({ ...l }));
  const bySlug = new Map(lines.map((l) => [l.slug, l]));
  let order = lines.map((l) => l.slug);
  for (const a of INBOX.pending) {
    const l = bySlug.get(a.line);
    if (!l) continue;
    if (a.type === 'area' && a.to) {
      l.area = a.to;
      order = order.filter((s) => s !== a.line).concat(a.line);
    } else if (a.type === 'reorder' && Array.isArray(a.order)) {
      const want = a.order.filter((s) => bySlug.has(s) && bySlug.get(s).area === l.area);
      const slots = order.map((s, i) => (want.includes(s) ? i : -1)).filter((i) => i >= 0);
      if (slots.length !== want.length) continue;
      slots.forEach((i, k) => { order[i] = want[k]; });
    }
  }
  for (const l of lines) {
    const counts = Object.fromEntries(DATA.columns.map((c) => [c.key, 0]));
    for (const id of l.tasks) if (DATA.tasks[id]) counts[DATA.tasks[id].status] += 1;
    l.counts = counts;
    l.open = l.tasks.length;
    l.status = ['you', 'ready', 'after'].find((k) => counts[k]) || (l.done_recent ? 'done' : null);
  }
  VIEW = order.map((s) => bySlug.get(s));
}

const lineOf = (slug) => DATA.lines.find((l) => l.slug === slug);
const askOf = (id) => (DATA.asks || []).find((x) => x.id === id);
const lineName = (slug) => (lineOf(slug) || { name: slug }).name;
const areaName = (slug) => (DATA.areas.find((x) => x.slug === slug) || { name: slug }).name;

function askText(id) {
  const a = askOf(id);
  const t = a ? a.title || a.text : id;
  return t.length > 70 ? t.slice(0, 70) + '...' : t;
}

function describe(a) {
  switch (a.type) {
    case 'reorder': return `Move ${lineName(a.line)} ${a.dir === 'down' ? 'down' : 'up'}`;
    case 'area': return `Move ${lineName(a.line)} to ${areaName(a.to)}`;
    case 'priority': return `Change ${a.task} to ${a.to}`;
    case 'move-task': return `Move ${a.task} to ${lineName(a.to)}`;
    case 'answer': return `Answer on ${a.task}: ${a.text}`;
    case 'ask-answer': return a.dismiss && !a.text ? `Dismiss ask: ${askText(a.ask)}` : `${a.dismiss ? 'Answer and dismiss' : 'Answer'} ask: ${askText(a.ask)}: ${a.text}`;
    case 'text-ack': return a.text ? `Text acknowledged: ${a.text}` : 'Text acknowledged';
    case 'add': {
      const where = [a.area ? areaName(a.area) : '', a.line ? lineName(a.line) : ''].filter(Boolean).join(', ');
      return `New item${where ? ` (${where})` : ''}: ${a.text}`;
    }
    case 'pad-send': return `Sent for filing: ${a.text}`;
    case 'orch-reply': return a.reply_to ? `Reply to ${a.reply_to}: ${a.text}` : `Reply to orchestrator: ${a.text}`;
    case 'comment': return `Comment on ${a.group ? groupTitle(a.group) : a.task || lineName(a.line)}: ${a.text}`;
    case 'accept': return `Accept ${groupTitle(a.group)} as ${a.priority} in ${a.line === 'new' ? 'a new line' : lineName(a.line)} (${areaName(a.area)})`;
    case 'merge': return `Merge ${groupTitle(a.group)} into ${a.task || lineName(a.line)}`;
    case 'dismiss': return `Dismiss ${groupTitle(a.group)}`;
    case 'paste': return `Report from ${a.source || 'elsewhere'}: ${a.text.length > 120 ? a.text.slice(0, 120) + '...' : a.text}`;
    default: return a.type || 'Action';
  }
}

function queuedList(actions) {
  return el('div', { class: 'queued-box' }, actions.map((a) => el('div', { class: 'queued-item', 'data-action': a.id },
    el('div', { class: 'what' }, a.type === 'priority' || a.type === 'accept' ? withPri(describe(a)) : rich(describe(a))),
    a.comment ? el('div', { class: 'why' }, a.comment) : null,
    el('div', { class: 'when' }, `Queued ${clock(a.at)} · `,
      el('button', { class: 'link', type: 'button', onclick: () => withdraw(a.id) }, 'Withdraw')))));
}

// ---------- filtering ----------

function query() { return $('#search').value.trim().toLowerCase(); }

function taskHits(t, q) {
  return t.id.toLowerCase().includes(q) || t.text.toLowerCase().includes(q)
    || Object.values(t.fields || {}).some((v) => v.toLowerCase().includes(q));
}

/** null when the line is hidden; else the number of its tasks that match the search (or -1: no search) */
function lineMatch(line, q) {
  if (!line.status) return null;
  if (!q) return -1;
  const own = line.name.toLowerCase().includes(q) || line.about.toLowerCase().includes(q) || line.slug.includes(q);
  const n = line.tasks.filter((id) => counted(DATA.tasks[id]) && taskHits(DATA.tasks[id], q)).length;
  if (!own && !n) return null;
  return n;
}

// ---------- rendering ----------

function render() {
  if (!DATA) return;
  buildView();
  renderTop();
  const req = view === 'requests', cl = view === 'changelog', trk = view === 'track';
  for (const id of ['#strip', '#history', '#linecounts', '#grid-wrap', '#done-hits']) $(id).hidden = view !== 'board';
  $('#requests').hidden = !req; $('#changelog').hidden = !cl; $('#track').hidden = !trk;
  $('#search').placeholder = req ? 'Search requests' : cl ? 'Search the changelog' : trk ? 'Search track tasks' : 'Search lines and tasks';
  $('#v-board').setAttribute('aria-pressed', String(view === 'board'));
  $('#v-requests').setAttribute('aria-pressed', String(req));
  $('#v-changelog').setAttribute('aria-pressed', String(cl));
  $('#v-track').setAttribute('aria-pressed', String(trk));
  if (cl) renderChangelog();
  else if (req) renderRequests();
  else if (trk) renderTrack();
  else {
    renderStrip();
    renderHistory();
    renderLineCounts();
    renderGrid();
    renderDoneHits();
  }
  renderWarnings();
  renderPanel();
}

function renderTop() {
  const n = INBOX.pending.length;
  for (const id of ['#pad', '#queued', '#send']) $(id).hidden = !INBOX.ok;
  $('#queued').hidden = !INBOX.ok || !n;
  $('#queued').textContent = `${n} queued`;
  const send = $('#send');
  send.textContent = n && sent() ? 'Sent' : 'Send now';
  send.disabled = !n || !!sent();
  $('#nosave').hidden = INBOX.ok;
  renderMessagesButton();
}

function renderMessagesButton() {
  const btn = $('#msgs');
  if (!btn) return;
  const open = !!(panel && panel.kind === 'messages');
  const unread = MSG.ok ? MSG.unread : 0;
  const need = MSG.ok ? MSG.need_unread : 0;
  btn.setAttribute('aria-pressed', String(open));
  btn.classList.toggle('has-unread', unread > 0);
  btn.classList.toggle('has-need', need > 0);
  btn.title = !MSG.ok
    ? 'Messages offline until serve.py is restarted'
    : need > 0
      ? `${unread} unread (${need} need you)`
      : unread > 0
        ? `${unread} unread`
        : 'Orchestrator messages';
  if (unread > 0) {
    btn.replaceChildren('Messages', el('span', { class: `om-badge${need > 0 ? ' need' : ''}` }, String(unread)));
  } else {
    btn.replaceChildren('Messages');
  }
}

/** unread first (oldest at top), then read within 4 h of read_at (oldest at top) */
function visibleMessages() {
  const now = Date.now();
  const active = (MSG.messages || []).filter((m) => {
    if (!m.read) return true;
    const t = Date.parse(m.read_at || '');
    return !isFinite(t) || now - t < MSG_READ_TTL_MS;
  });
  const cmp = (a, b) => String(a.at || '').localeCompare(String(b.at || ''))
    || String(a.id || '').localeCompare(String(b.id || ''), undefined, { numeric: true });
  return active.filter((m) => !m.read).sort(cmp).concat(active.filter((m) => m.read).sort(cmp));
}

function messagesPanel() {
  const msgs = visibleMessages();
  const needCount = msgs.filter((m) => m.need).length;
  const unreadIds = msgs.filter((m) => !m.read).map((m) => m.id);

  const subhead = el('div', { class: 'om-head' },
    MSG.ok
      ? el('span', { class: `om-badge${MSG.unread ? '' : ' quiet'}` }, MSG.unread ? `${MSG.unread} unread` : 'All read')
      : el('span', { class: 'om-badge quiet' }, 'Offline'),
    MSG.ok && MSG.need_unread > 0
      ? el('span', { class: 'om-badge need' }, `${MSG.need_unread} need you`)
      : null,
    el('span', { class: 'om-controls' },
      el('button', {
        class: 'om-btn', type: 'button', 'aria-pressed': String(msgNeedOnly),
        disabled: !MSG.ok,
        onclick: () => { msgNeedOnly = !msgNeedOnly; renderPanel(); },
      }, needCount ? `Needs you (${needCount})` : 'Needs you'),
      el('button', {
        class: 'om-btn', type: 'button',
        disabled: !MSG.ok || !unreadIds.length,
        onclick: () => postMessages({ op: 'read-all', ids: unreadIds }),
      }, 'Mark all read')));

  const list = el('div', { class: 'om-list' });
  if (!MSG.ok) {
    list.append(el('div', { class: 'om-empty' }, 'Messages can\'t be loaded until serve.py is restarted.'));
  } else {
    const shown = msgNeedOnly ? msgs.filter((m) => m.need) : msgs;
    if (!shown.length) {
      list.append(el('div', { class: 'om-empty' }, msgNeedOnly ? 'No messages marked Needs you.' : 'No orchestrator messages yet.'));
    } else {
      for (const m of shown) {
        const cls = `om-item ${m.read ? 'read' : 'unread'}${m.need ? ' need' : ''}`;
        list.append(el('div', { class: cls, 'data-msg': m.id },
          el('div', { class: 'om-item-head' },
            !m.read ? el('span', { class: 'om-dot', title: 'Unread' }) : null,
            m.need ? el('span', { class: 'om-pill' }, 'Needs you') : null,
            m.title ? el('span', { class: 'om-item-title' }, m.title) : null,
            el('span', { class: 'om-meta' }, `${m.from} · ${padStamp(m.at)}${ago(m.at) ? ` (${ago(m.at)})` : ''} · `, el('span', { class: 'mono' }, m.id)),
            el('span', { class: 'om-item-actions' },
              !m.read ? el('button', {
                class: 'link', type: 'button',
                onclick: () => postMessages({ op: 'read', id: m.id }),
              }, 'Mark read') : null,
              INBOX.ok ? el('button', {
                class: 'link', type: 'button',
                onclick: () => {
                  msgReplyTo = m.id;
                  renderPanel();
                  const inp = $('#panel .om-reply-input');
                  if (inp) inp.focus();
                },
              }, 'Reply') : null)),
          el('div', { class: 'om-body' }, md(m.text))));
      }
    }
  }

  let replyBar = null;
  let repliesBox = null;
  if (INBOX.ok) {
    const input = el('input', {
      class: 'om-reply-input', type: 'text', 'data-key': 'orch-reply',
      placeholder: msgReplyTo ? `Reply to ${msgReplyTo}...` : 'Quick reply to orchestrator...',
      value: drafts['orch-reply'] || '',
      oninput: (e) => { drafts['orch-reply'] = e.target.value; },
      onkeydown: (e) => {
        if (e.key === 'Enter' && !e.shiftKey) {
          e.preventDefault();
          sendOrchReply();
        }
      },
    });
    replyBar = el('div', { class: 'om-reply-bar' },
      msgReplyTo ? el('span', { class: 'om-reply-chip' }, `Replying to ${msgReplyTo}`,
        el('button', { type: 'button', title: 'Clear reply target', onclick: () => { msgReplyTo = null; renderPanel(); } }, '×')) : null,
      input,
      el('button', { class: 'om-btn', type: 'button', onclick: sendOrchReply }, 'Send reply'));

    const replies = (INBOX.replies || []).slice().reverse();
    const pendingReplies = replies.filter((r) => !r.handled);
    const handledReplies = replies.filter((r) => r.handled).slice(0, 2);
    const recentReplies = pendingReplies.concat(handledReplies);
    if (recentReplies.length) {
      repliesBox = el('div', { class: 'om-replies' }, recentReplies.map((r) => el('div', { class: 'om-reply-row' },
        el('span', { class: 'om-reply-text' }, r.reply_to ? `Re ${r.reply_to}: ${r.text}` : r.text),
        r.handled
          ? el('span', {}, `Handled ${clock(r.handled.at)}${r.handled.by ? ` by ${r.handled.by}` : ''}${r.handled.note ? ` — ${r.handled.note}` : ''}`)
          : el('span', {}, `Sent ${clock(r.at)} · `,
            el('button', { class: 'link', type: 'button', onclick: () => withdraw(r.id) }, 'Withdraw')))));
    }
  }

  return [
    head('Orchestrator messages'),
    el('div', { class: 'om-drawer' + (MSG.ok && MSG.need_unread > 0 ? ' has-need' : '') }, subhead, list, replyBar, repliesBox),
  ];
}

function renderStrip() {
  const live = DATA.live;
  const strip = $('#strip');
  strip.replaceChildren();
  const row = (label, ...kids) => el('div', { class: 'srow' }, el('span', { class: 'slab' }, label), el('div', { class: 'sitems' }, ...kids));

  const running = live.running || live.agents || [];
  strip.append(row(`Running now ${running.length}${live.orchestrator ? `, ${live.orchestrator}` : ''}`,
    running.length ? stripItems(running) : el('span', { class: 'quiet' }, 'None running')));
  const waiting = live.waiting || [];
  if (waiting.length) {
    const note = live.target != null && live.target_base != null && live.target < live.target_base
      ? el('span', { class: 'sitem time' }, `target ${live.target} (usually ${live.target_base})`) : null;
    strip.append(row(`Waiting to land ${waiting.length}`, note, stripItems(waiting)));
  }
  const held = live.held || [];
  if (held.length) strip.append(row(`Held ${held.length}`, stripItems(held)));

  const wt = DATA.worktrees || [];
  if (wt.length) {
    strip.append(row('Worktrees', wt.map((w) => el('span', { class: 'sitem' },
      el('b', {}, w.main ? 'main' : w.name), ' ', el('span', { class: 'mono' }, w.branch),
      w.date ? el('span', { class: 'time' }, ` ${ago(w.date)}`) : null))));
  }

  const b = live.builds || {};
  const builds = [['master', DATA.head || b.master], ['8800', b['8800']], ['live', b.live]].filter(([, v]) => v)
    .map(([k, v]) => el('span', { class: 'sitem' }, el('span', { class: 'time' }, `${k} `), el('span', { class: 'mono' }, v)));
  const c = DATA.cores;
  const claims = (c && c.claims) || [];
  const runs = live.runs.map((r) => el('span', { class: 'sitem' }, el('b', {}, r.name), r.doing ? ` ${r.doing}` : '',
    el('span', { class: 'time' }, ` ${ago(r.started)}`)));
  strip.append(el('div', { class: 'srow' },
    el('span', { class: 'slab' }, 'Builds'), el('div', { class: 'sitems' }, builds,
      el('span', { class: 'slab inline' }, 'Long runs'), runs.length ? runs : el('span', { class: 'sitem quiet' }, 'none'),
      el('span', { class: 'slab inline' }, 'Cores'),
      c && c.cap != null ? el('span', { class: 'sitem' }, `${c.claimed} of ${c.cap} claimed`) : el('span', { class: 'sitem quiet' }, 'ledger not readable'),
      claims.map((x) => el('span', { class: 'sitem' }, el('b', {}, x.name), ` ${x.cores}`, el('span', { class: 'time' }, ` ${x.age}`))),
      rebuildQueue(DATA.rebuildq))));
}

// agents on the same task doing the same thing in the same stage share one item
function stripItems(rows) {
  const groups = [];
  for (const a of rows) {
    const stage = a.stage || 'building';
    const stageLabel = a.stage_label || (stage === 'building' ? 'Building' : stage);
    const doing = a.doing || '';
    const g = !a.task ? null : groups.find((x) => x.task === a.task && x.stage === stage && x.doing === doing && x.tree === a.tree && x.readonly === a.readonly);
    if (g) g.names.push(a.name);
    else groups.push({ task: a.task, topic: a.topic || '', full: a.full || null, reason: a.reason || '', stage, stageLabel, doing, tree: a.tree, readonly: a.readonly, started: a.started, reported: a.reported || '', age: a.age || '', names: [a.name] });
  }
  return groups.map((g) => {
    const badge = el('span', { class: `stage st-${g.stage}` }, g.stageLabel);
    const timing = (g.stage === 'waiting' || g.stage === 'held') && g.reported
      ? el('span', { class: 'time' }, ` ${g.stage === 'waiting' ? 'waiting' : 'reported'} ${ago(g.reported)}`)
      : (g.started ? el('span', { class: 'time' }, ` ${ago(g.started)}`) : (g.age ? el('span', { class: 'time' }, ` ${g.age}`) : null));
    if (g.stage === 'helper' && !g.task) {
      return el('span', { class: 'sitem agent' }, badge, ' ', el('b', { title: g.full }, `helper: ${g.topic || g.names.join(', ')}`), timing);
    }
    return el('span', { class: 'sitem agent' },
      badge, ' ',
      g.task ? taskLink(g.task) : el('b', {}, g.names.join(', ')),
      g.doing ? el('span', { class: 'doing', title: g.full }, ' ', rich(g.doing)) : null,
      g.reason ? el('span', { class: 'time' }, ` — ${g.reason}`) : null,
      g.readonly ? el('span', { class: 'time' }, ` ${g.readonly}, not counted`) : null,
      timing);
  });
}

// tools/rebuildq.py: what runs, how many wait (on her only when held on her words), the last to end
function rebuildQueue(q) {
  if (!q || !q.jobs || !q.jobs.length) return null;
  const items = q.running.map((r) => el('span', { class: 'sitem' }, el('b', {}, r.id), ' ', taskLink(r.task),
    el('span', { class: 'time' }, ` ${ago(r.started)}`)));
  const cut = (s) => (s.length > 140 ? s.slice(0, 139) + '…' : s);
  const list = (jobs) => jobs.map((j) => cut(`${j.id}${j.task ? ` (${j.task})` : ''}: ${j.why || j.what}`)).join('\n');
  const group = (jobs, label) => jobs.length && items.push(el('span', { class: 'sitem', title: list(jobs) }, `${jobs.length} ${label}`));
  const waits = q.jobs.filter((j) => j.status === 'waits');
  group(q.jobs.filter((j) => j.status === 'ready' || j.status === 'blocked'), 'queued');
  group(waits.filter((j) => (j.why || '').startsWith('her ')), 'waiting on you');
  group(waits.filter((j) => !(j.why || '').startsWith('her ')), 'held');
  if (q.last) items.push(el('span', { class: 'sitem' }, 'last ', el('b', {}, q.last.id), ` ${q.last.status}`,
    el('span', { class: 'time' }, ` ${ago(q.last.ended)}`)));
  return [el('span', { class: 'slab inline' }, 'Rebuild queue'), ...(items.length ? items : [el('span', { class: 'sitem quiet' }, 'empty')])];
}

// ---------- open tasks over time ----------

const SVGNS = 'http://www.w3.org/2000/svg';
function svg(tag, attrs, ...kids) {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, v);
  for (const c of kids) if (c != null) n.append(c);
  return n;
}

function renderHistory() {
  const box = $('#history');
  box.replaceChildren();
  const rows = HIST && HIST.rows;
  if (!rows || rows.length < 2) { box.hidden = true; return; }
  box.hidden = false;
  const last = rows[rows.length - 1];
  const t1 = Date.parse(last.t);
  const week = rows.filter((r) => Date.parse(r.t) >= t1 - 7 * 864e5);
  const sum = (since, k) => rows.filter((r) => Date.parse(r.t) > t1 - since).reduce((a, r) => a + (r[k] || 0), 0);
  const first = week[0];
  const delta = last.n - first.n;
  const toggle = (key, label) => el('button', { type: 'button', 'aria-pressed': String(HIST_BY === key), onclick: () => {
    HIST_BY = key;
    try { localStorage.setItem('twb-histby', key); } catch (e) { /* not remembered */ }
    renderHistory();
  } }, label);
  box.append(el('div', { class: 'hhead' },
    el('b', {}, 'Open tasks'),
    el('span', { class: 'hnow' }, String(last.n)),
    el('span', { class: 'hmeta' }, `${delta > 0 ? '+' : ''}${delta} in 7 days`),
    el('span', { class: 'hmeta' }, `opened ${sum(864e5, 'opened')}, closed ${sum(864e5, 'closed')} in 24 hours`),
    el('span', { class: 'hmeta' }, `opened ${sum(7 * 864e5, 'opened')}, closed ${sum(7 * 864e5, 'closed')} in 7 days`),
    el('span', { class: 'hsw' }, toggle('area', 'By area'), toggle('pri', 'By priority')),
    el('button', { type: 'button', onclick: () => {
      HIST_OPEN = !HIST_OPEN;
      try { localStorage.setItem('twb-histopen', HIST_OPEN ? '1' : '0'); } catch (e) { /* not remembered */ }
      renderHistory();
    } }, HIST_OPEN ? 'Hide' : 'Show')));
  if (!HIST_OPEN) return;

  const byArea = HIST_BY === 'area';
  const series = byArea
    ? HIST.areas.map((a) => ({ key: a.slug, name: a.name, colour: `var(--a-${a.slug})` }))
    : [['P1', 'P1'], ['P2', 'P2'], ['P3', 'P3'], ['P4', 'P4'], ['none', 'No priority']].map(([k, n]) => ({ key: k, name: n, colour: k === 'none' ? 'var(--p-none)' : `var(--${k.toLowerCase()})` }));
  const field = byArea ? 'area' : 'pri';
  const W = 720, H = 130, L = 30, R = 34, T = 8, B = 16;
  const t0 = t1 - 7 * 864e5;
  const x = (t) => L + ((t - t0) / (t1 - t0)) * (W - L - R);
  const max = Math.max(...week.map((r) => r.n));
  const step = max > 300 ? 100 : 50;
  const top = Math.ceil(max / step) * step;
  const y = (v) => T + (1 - v / top) * (H - T - B);
  const s = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Open tasks over the last 7 days' });
  for (let v = 0; v <= top; v += step) {
    s.append(svg('line', { class: 'grid', x1: L, x2: W - R, y1: y(v), y2: y(v) }));
    s.append(svg('text', { x: L - 4, y: y(v) + 3, 'text-anchor': 'end' }, String(v)));
  }
  // stacks, bottom series first
  const acc = week.map(() => 0);
  for (const sr of series) {
    const lo = acc.slice();
    week.forEach((r, i) => { acc[i] += (r[field] && r[field][sr.key]) || 0; });
    if (acc.every((v, i) => v === lo[i])) { sr.total = 0; continue; }
    const up = week.map((r, i) => `${x(Date.parse(r.t)).toFixed(1)},${y(acc[i]).toFixed(1)}`);
    const dn = week.map((r, i) => `${x(Date.parse(r.t)).toFixed(1)},${y(lo[i]).toFixed(1)}`).reverse();
    s.append(svg('polygon', { points: up.concat(dn).join(' '), fill: sr.colour }));
  }
  s.append(svg('polyline', { class: 'tot', points: week.map((r) => `${x(Date.parse(r.t)).toFixed(1)},${y(r.n).toFixed(1)}`).join(' ') }));
  s.append(svg('text', { class: 'totl', x: x(t1) + 4, y: y(last.n) + 3 }, String(last.n)));
  // a tick at each local midnight
  const d = new Date(t0); d.setHours(24, 0, 0, 0);
  for (; d.getTime() <= t1; d.setDate(d.getDate() + 1)) {
    const px = x(d.getTime());
    s.append(svg('line', { class: 'grid', x1: px, x2: px, y1: H - B, y2: H - B + 3 }));
    s.append(svg('text', { x: px, y: H - 3, 'text-anchor': 'middle' }, d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric' })));
  }
  const keyRows = series.filter((sr) => sr.total !== 0 && (last[field] && last[field][sr.key])).reverse().map((sr) => el('span', {},
    el('i', { style: `background: ${sr.colour}` }), sr.name, el('em', {}, String((last[field] && last[field][sr.key]) || 0))));
  box.append(el('div', { class: 'hbody' }, s, el('div', { class: 'hkey' }, keyRows)));
}

function taskLink(text) {
  const id = (String(text || '').match(/T-\d+/) || [])[0];
  if (!id || !knownTask(id)) return text || '';
  return el('button', { class: 'link', type: 'button', onclick: () => goTask(id) }, text);
}

function showTask(id) { goTask(id); }

function renderGrid() {
  const q = query();
  const grid = $('#grid');
  grid.replaceChildren();

  const shown = new Map();
  for (const line of VIEW) {
    const m = lineMatch(line, q);
    if (m !== null) shown.set(line.slug, m);
  }
  const perCol = {};
  const cardCols = { progress: statusTasks('progress', q), waiting: statusTasks('waiting', q), upnext: upnextTasks(q) };
  for (const [k, ts] of Object.entries(cardCols)) perCol[k] = ts.length;
  for (const line of VIEW) if (shown.has(line.slug)) { const k = colId(line); perCol[k] = (perCol[k] || 0) + 1; }
  const asks = (DATA.asks || []).filter((a) => !q || `${a.title || ''} ${a.text}`.toLowerCase().includes(q));
  if (asks.length) perCol.you = (perCol.you || 0) + asks.length;

  const cols = gridColumns();
  const last = cols.length;   // columns 0 (the area names) .. last; a drag edge on the right of all but the last
  grid.append(el('div', { class: 'colhead', style: 'background: var(--bg)' }, colGrip(0)));
  cols.forEach((col, i) => {
    grid.append(el('div', { class: 'colhead', style: colour(col.key) },
      col.name, perCol[col.id] ? el('span', { class: 'n' }, ` ${perCol[col.id]}`) : null, i + 1 < last ? colGrip(i + 1) : null));
  });
  if (asks.length) {
    grid.append(el('div', { class: 'rowhead' }, 'Asks, not tasks', colGrip(0)));
    for (const [i, col] of cols.entries()) {
      const cell = el('div', { class: 'cell', 'data-area': 'asks', 'data-status': col.key }, i + 1 < last ? colGrip(i + 1) : null);
      if (col.key === 'you') for (const a of asks) cell.append(askCard(a));
      grid.append(cell);
    }
  }
  for (const area of DATA.areas) {
    grid.append(el('div', { class: 'rowhead' }, area.name, colGrip(0)));
    for (const [i, col] of cols.entries()) {
      const cell = el('div', { class: 'cell', 'data-area': area.slug, 'data-status': col.key }, i + 1 < last ? colGrip(i + 1) : null);
      if (cardCols[col.key]) {
        for (const t of cardCols[col.key]) if (upnextArea(t) === area.slug) cell.append(taskCard(t, col.key));
        grid.append(cell);
        continue;
      }
      const here = VIEW.filter((line) => line.area === area.slug && colId(line) === col.id && shown.has(line.slug));
      if (col.key === 'ready') here.sort((a, b) => bestReadyPri(a) - bestReadyPri(b));   // stable: ties keep her order
      for (const line of here) cell.append(card(line, shown.get(line.slug)));
      grid.append(cell);
    }
  }
  applyColWidths();
}

// Column widths: dragging the line between two columns moves width from one to the other, so the board keeps its
// width. Kept as fr weights (the widths in px when she let go) in localStorage, so they follow the window's size.
const COLW_KEY = 'twboard.colw';
let COLW = null;
try { const w = JSON.parse(localStorage.getItem(COLW_KEY)); if (Array.isArray(w) && w.every((x) => x > 0)) COLW = w; } catch (e) { /* default widths */ }
function applyColWidths() {
  const grid = $('#grid');
  const ok = COLW && DATA && COLW.length === gridColumns().length + 1;
  grid.style.gridTemplateColumns = ok ? COLW.map((w) => `minmax(0, ${w}fr)`).join(' ') : '';
}
function colGrip(i) {
  return el('div', { class: 'col-edge', title: 'Drag to resize, double-click to reset', ondblclick: () => {
    COLW = null;
    try { localStorage.removeItem(COLW_KEY); } catch (e) { /* not remembered */ }
    applyColWidths();
  }, onpointerdown: (e) => {
    e.preventDefault();
    const grid = $('#grid');
    const heads = [...grid.querySelectorAll('.colhead')];
    const start = heads.map((h) => h.getBoundingClientRect().width);
    const x0 = e.clientX;
    const MIN = i === 0 ? 70 : 90;
    const edge = e.currentTarget;
    edge.setPointerCapture(e.pointerId);
    document.body.classList.add('col-dragging');
    const move = (ev) => {
      const pair = start[i] + start[i + 1];
      const a = Math.max(MIN, Math.min(pair - 90, start[i] + ev.clientX - x0));
      const w = start.slice();
      w[i] = a;
      w[i + 1] = pair - a;
      COLW = w.map((x) => Math.round(x));
      applyColWidths();
    };
    const up = () => {
      edge.removeEventListener('pointermove', move);
      edge.removeEventListener('pointerup', up);
      document.body.classList.remove('col-dragging');
      try { if (COLW) localStorage.setItem(COLW_KEY, JSON.stringify(COLW)); } catch (err) { /* not remembered */ }
    };
    edge.addEventListener('pointermove', move);
    edge.addEventListener('pointerup', up);
  } });
}

function askCard(a) {
  const isOpen = panel && panel.kind === 'ask' && panel.id === a.id;
  const q = INBOX.pending.filter((p) => p.type === 'ask-answer' && p.ask === a.id).length;
  return el('button', {
    class: 'card ask' + (isOpen ? ' open' : ''), type: 'button', 'data-ask': a.id, style: colour('you'),
    onclick: () => openPanel(isOpen ? null : { kind: 'ask', id: a.id }),
  }, el('div', { class: 'row' }, el('div', { class: 'name' }, a.title || a.text), el('div', { class: 'count' }, a.since ? day(a.since) : '')),
  q ? el('div', { class: 'queued' }, `${q} queued`) : null);
}

function askPanel(id) {
  const a = askOf(id);
  if (!a) return [head('Ask'), el('p', { class: 'meta' }, 'This ask is gone: it was answered or removed.')];
  const k = `ask:${id}`;
  const mine = INBOX.pending.filter((p) => p.type === 'ask-answer' && p.ask === id);
  return [
    head(a.title || 'Ask'),
    el('div', { class: 'meta' }, [a.by ? `From ${a.by}` : '', a.since ? `since ${day(a.since)}` : ''].filter(Boolean).join(', ')),
    el('p', { class: 'about' }, rich(a.text)),
    mine.length ? queuedList(mine) : null,
    INBOX.ok ? el('div', { class: 'compose' },
      textBox(`${k}:answer`, 'Your answer', 2),
      el('button', { class: 'btn', type: 'button', onclick: () => submit(`${k}:answer`, { type: 'ask-answer', ask: id }) }, 'Send answer'),
      el('button', { class: 'btn', type: 'button', onclick: () => submit(`${k}:answer`, { type: 'ask-answer', ask: id, dismiss: true }, true) }, 'Dismiss')) : null,
  ];
}

// The "Up next" queue (notes/board-live.json, kept by tools/tasks.py upnext): one card per task, in queue order.
function upnextTasks(q) {
  return (DATA.upnext || []).map((id) => DATA.tasks[id]).filter((t) => t && (!q || taskHits(t, q)));
}
// "In progress" and "Waiting to land" list tasks, like Up next, in priority then id order.
function statusTasks(status, q) {
  return Object.values(DATA.tasks).filter((t) => t.status === status && (!q || taskHits(t, q)))
    .sort((a, b) => (PRI_RANK[a.pri] || 9) - (PRI_RANK[b.pri] || 9) || num(a.id) - num(b.id));
}
function upnextArea(t) { return (lineOf(t.line) || {}).area || 'ops'; }
function taskCard(t, col) {
  const line = lineOf(t.line);
  const note = col === 'progress' || col === 'waiting' ? t.stage_label : col === 'upnext' ? t.blocked_by : null;
  return el('button', { class: 'card task', type: 'button', style: colour(col), 'data-task': t.id, onclick: () => goTask(t.id) },
    el('div', { class: 'row' }, el('div', { class: 'name' }, t.id), note ? el('div', { class: 'agent', title: note }, note) : null, priBadge(t.pri)),
    el('div', { class: 'ttl' }, t.text),
    el('div', { class: 'foot' }, line ? el('div', { class: 'sub' }, line.name) : null, runBadge(t)));
}

const DONE_LIMIT = 50;
let doneAllQuery = null;    // query for which "Show all" was clicked; resets naturally when the query changes

function stripTags(text) { return (text || '').replace(/\{\s*(L|waits|after|goal)\s*:[^}]*\}\s*/g, ''); }
function archiveLine(a) {
  const m = a.text.match(/\{L:([\w-]+)\}/);
  return m ? lineOf(m[1]) : null;
}

function renderDoneHits() {
  const box = $('#done-hits');
  const q = query();
  if (!q) { box.hidden = true; box.replaceChildren(); return; }
  box.hidden = false;
  if (!ARCHIVE) {
    loadArchive();
    box.replaceChildren(
      el('div', { class: 'done-head' }, el('h2', { class: 'section' }, 'Finished tasks')),
      el('p', { class: 'meta' }, 'Loading'));
    return;
  }
  const hits = [];
  for (const [id, a] of Object.entries(ARCHIVE)) {
    if (DATA.tasks[id]) continue;
    const line = archiveLine(a);
    if (id.toLowerCase().includes(q) || a.text.toLowerCase().includes(q) || (line && line.name.toLowerCase().includes(q))) {
      hits.push([id, a, line]);
    }
  }
  const showAll = doneAllQuery === q || hits.length <= DONE_LIMIT;
  const shown = showAll ? hits : hits.slice(0, DONE_LIMIT);
  const count = showAll ? ` ${hits.length}` : ` ${shown.length} of ${hits.length}`;
  box.replaceChildren(
    el('div', { class: 'done-head' },
      el('h2', { class: 'section' }, 'Finished tasks', el('span', { class: 'n' }, count)),
      !showAll ? el('button', { class: 'link', type: 'button', onclick: () => { doneAllQuery = q; renderDoneHits(); } }, `Show all ${hits.length}`) : null),
    hits.length
      ? el('div', { class: 'done-list' }, shown.map(([id, a, line]) => doneHitCard(id, a, line)))
      : el('p', { class: 'meta' }, 'No finished tasks match.'));
}

function doneHitCard(id, a, line) {
  const isOpen = panel && panel.kind === 'closed' && panel.id === id;
  const date = (a.text.match(/\((\d{4}-\d\d-\d\d)\)/) || [])[1];
  const body = stripTags(a.text)
    .replace(/^T-\d+\w*\s+/, '')
    .replace(/^\[P[1-4]\]\s+/, '');
  return el('button', {
    class: 'card task done-hit' + (isOpen ? ' open' : ''), type: 'button',
    style: colour('done'), 'data-task': id, onclick: () => goTask(id),
  },
  el('div', { class: 'row' },
    el('div', { class: 'name' }, id),
    el('span', { class: 'done-tag' }, 'Done'),
    date ? el('div', { class: 'count' }, day(date)) : null),
  el('div', { class: 'ttl' }, body),
  line ? el('div', { class: 'foot' }, el('div', { class: 'sub' }, line.name)) : null);
}

function card(line, hits) {
  let count;
  if (line.status === 'done') count = line.done ? `Done ${day(line.done)}` : 'Done';
  else count = hits > 0 ? `${hits} match` : `${line.open} open`;
  // one segment per open task in both bars, in the same order, so each task's status sits right above its priority
  const colRank = Object.fromEntries(DATA.columns.map((c, i) => [c.key, i]));
  const ts = line.tasks.map((id) => DATA.tasks[id]).filter(counted)
    .sort((a, b) => colRank[a.status] - colRank[b.status] || (PRI_RANK[a.pri] || 9) - (PRI_RANK[b.pri] || 9) || num(a.id) - num(b.id));
  const statusBar = el('div', { class: 'bar' }, ts.map((t) => el('span', { style: `background: var(--s-${t.status})` })));
  const priBar = el('div', { class: 'bar pri-bar' }, ts.map((t) => el('span', { style: `background: ${PRI_RANK[t.pri] ? `var(--${t.pri.toLowerCase()})` : 'var(--soft)'}` })));
  const bar = ts.length ? [statusBar, priBar] : null;
  const q = pendingFor(line.slug).length;
  const isOpen = panel && panel.kind === 'line' && panel.slug === line.slug;
  return el('button', {
    class: 'card' + (isOpen ? ' open' : ''), type: 'button', 'data-slug': line.slug,
    style: colour(line.status), onclick: () => openPanel(isOpen ? null : { kind: 'line', slug: line.slug }),
  }, el('div', { class: 'row' }, el('div', { class: 'name' }, line.name),
    line.status === 'ready' && bestReadyPri(line) < 9 ? el('div', { class: 'bestpri' }, `P${bestReadyPri(line)}`) : null,
    el('div', { class: 'count' }, count)),
  line.open ? bar : null,
  q ? el('div', { class: 'queued' }, `${q} queued`) : null);
}

/** the view a task's panel opens over: the track view stays, any other goes to the board */
function taskView() { return view === 'track' ? 'track' : 'board'; }

function openPanel(p) {
  panel = p;
  confirm = null;
  if (p && p.kind === 'line') view = taskView();
  setHash();
  render();
  if (p && p.kind !== 'line') $('#panel').scrollTop = 0;
}

// ---------- the side panel ----------

function renderPanel() {
  const box = $('#panel');
  if (panel && panel.kind === 'pad' && PAD.root && box.contains(PAD.root)) {
    // the pad's own nodes stay put, so typing and focus are not disturbed
    padShowStatus();
    padRenderSent();
    return;
  }
  if (!(panel && panel.kind === 'pad') && PAD.root) padFlush();
  const focus = document.activeElement && box.contains(document.activeElement) ? document.activeElement.dataset.key : null;
  const caret = focus ? [document.activeElement.selectionStart, document.activeElement.selectionEnd] : null;
  const scroll = box.scrollTop;
  let kids = null;
  if (panel && panel.kind === 'line') kids = linePanel(VIEW.find((l) => l.slug === panel.slug));
  else if (panel && panel.kind === 'ask') kids = askPanel(panel.id);
  else if (panel && panel.kind === 'queue') kids = queuePanel();
  else if (panel && panel.kind === 'pad') kids = padPanel();
  else if (panel && panel.kind === 'messages') kids = messagesPanel();
  else if (panel && panel.kind === 'closed') kids = closedPanel(panel.id);
  else if (panel && panel.kind === 'notes') kids = notesPanel(panel.name);
  if (!kids) { box.hidden = true; box.replaceChildren(); $('#grip').hidden = true; return; }
  box.replaceChildren(...kids.filter(Boolean));
  box.hidden = false;
  $('#grip').hidden = false;
  box.scrollTop = scroll;
  if (focus) {
    const f = box.querySelector(`[data-key="${CSS.escape(focus)}"]`);
    if (f) {
      f.focus({ preventScroll: true });     // focus() alone scrolls the field into view: the snap she saw
      if (caret && f.setSelectionRange && caret[0] != null) try { f.setSelectionRange(caret[0], caret[1]); } catch (e) { /* a select */ }
    }
  }
  box.scrollTop = scroll;
  applyPendingScroll(box);
}

// Back and Forward return to where she was: the panel's scroll and her open notes are kept in each history entry.
let pendingScroll = null;   // {top, until}: waits for the notes to finish loading, then scrolls
let scrollTimer = null;
function saveScroll() {
  clearTimeout(scrollTimer);
  const box = $('#panel');
  if (!panel || box.hidden) return;
  try { history.replaceState({ sc: box.scrollTop, notes: [...notesOpen] }, ''); } catch (e) { /* no history */ }
}
function applyPendingScroll(box) {
  if (!pendingScroll) return;
  box.scrollTop = pendingScroll.top;
  if (Date.now() > pendingScroll.until || !box.querySelector('.notes.meta')) pendingScroll = null;
}
$('#panel').addEventListener('scroll', () => {
  if (pendingScroll) return;
  clearTimeout(scrollTimer);
  scrollTimer = setTimeout(saveScroll, 200);
});

function head(title) {
  return el('div', { class: 'head' }, el('h2', {}, title),
    el('button', { class: 'close', type: 'button', onclick: () => openPanel(null) }, 'Close'));
}

/** a textarea whose text survives re-renders */
function textBox(key, placeholder, rows = 2) {
  return el('textarea', {
    class: 'input', rows, placeholder, 'data-key': key, value: drafts[key] || '',
    oninput: (e) => { drafts[key] = e.target.value; },
  });
}
function textOf(key) { return (drafts[key] || '').trim(); }

async function submit(key, action, keepEmpty) {
  const text = textOf(key);
  if (!text && !keepEmpty) return;
  if (await queue({ ...action, ...(text ? { text } : {}) })) {
    delete drafts[key];
    render();
  }
}

/** a select that, once changed, asks for an optional comment before queueing */
function changeSelect(key, label, current, options, makeAction) {
  const sel = el('select', {
    class: 'small', 'data-key': key,
    onchange: (e) => {
      if (e.target.value === current) { confirm = null; } else { confirm = { key, action: makeAction(e.target.value) }; }
      renderPanel();
    },
  }, options.map((o) => (o.group
    ? el('optgroup', { label: o.group }, o.options.map((x) => el('option', { value: x.value }, x.label)))
    : el('option', { value: o.value }, o.label))));
  sel.value = confirm && confirm.key === key ? valueOf(confirm.action) : current;
  return el('label', { class: 'field' }, el('span', {}, label), sel);
}
function valueOf(a) { return a.to; }

function confirmRow(key) {
  if (!confirm || confirm.key !== key) return null;
  const ck = `${key}:why`;
  return el('div', { class: 'confirm' },
    el('input', { class: 'input', type: 'text', placeholder: 'Comment (optional)', 'data-key': ck, value: drafts[ck] || '',
      oninput: (e) => { drafts[ck] = e.target.value; },
      onkeydown: (e) => { if (e.key === 'Enter') doConfirm(key); } }),
    el('button', { class: 'btn', type: 'button', onclick: () => doConfirm(key) }, 'Queue change'),
    el('button', { class: 'btn plain', type: 'button', onclick: () => { confirm = null; delete drafts[ck]; renderPanel(); } }, 'Cancel'));
}
async function doConfirm(key) {
  const ck = `${key}:why`;
  const comment = textOf(ck);
  const action = { ...confirm.action, ...(comment ? { comment } : {}) };
  if (await queue(action)) {
    confirm = null;
    delete drafts[ck];
    render();
  }
}

function areaOptions() { return DATA.areas.map((a) => ({ value: a.slug, label: a.name })); }
function lineOptions(extra) {
  return DATA.areas.map((a) => ({
    group: a.name,
    options: VIEW.filter((l) => l.area === a.slug && (l.slug !== 'not-sorted' || l.slug === extra)).map((l) => ({ value: l.slug, label: l.name })),
  })).filter((g) => g.options.length);
}

/** where up and down would take a line: its neighbours in the same cell */
function neighbours(line) {
  const cell = VIEW.filter((l) => l.area === line.area && l.status === line.status);
  const i = cell.findIndex((l) => l.slug === line.slug);
  return { prev: cell[i - 1], next: cell[i + 1] };
}

function move(line, dir) {
  const { prev, next } = neighbours(line);
  const other = dir === 'up' ? prev : next;
  if (!other) return;
  const area = VIEW.filter((l) => l.area === line.area).map((l) => l.slug).filter((s) => s !== line.slug);
  const at = area.indexOf(other.slug) + (dir === 'up' ? 0 : 1);
  area.splice(at, 0, line.slug);
  queue({ type: 'reorder', line: line.slug, area: line.area, dir, order: area, [dir === 'up' ? 'before' : 'after']: other.slug });
}

function linePanel(line) {
  if (!line) return null;
  const upd = DATA.updates.find((u) => u.key === line.update);
  const q = query();

  const byStatus = {};
  for (const id of line.tasks) if (DATA.tasks[id]) (byStatus[DATA.tasks[id].status] ||= []).push(DATA.tasks[id]);
  const groups = [];
  for (const col of DATA.columns) {
    const ts = byStatus[col.key];
    if (!ts) continue;
    ts.sort((a, b) => (PRI_RANK[a.pri] || 9) - (PRI_RANK[b.pri] || 9) || num(a.id) - num(b.id));
    groups.push(el('h3', { style: colour(col.key) }, el('span', { class: 'dot' }), col.name, el('span', { class: 'n' }, String(ts.length))));
    for (const t of ts) groups.push(taskRow(t, col.key, q));
  }

  const meta = [areaName(line.area), line.done && !line.open ? `done ${day(line.done)}` : ''].filter(Boolean).join(', ');
  const mine = INBOX.pending.filter((a) => a.line === line.slug && !a.task);
  const { prev, next } = neighbours(line);
  const k = `line:${line.slug}`;
  const editable = INBOX.ok && line.slug !== 'not-sorted';
  return [
    head(line.name),
    el('div', { class: 'meta' }, meta),
    upd ? el('div', { class: 'meta' }, `Part of the ${upd.name.toLowerCase()}`) : null,
    el('p', { class: 'about' }, rich(line.about)),
    editable ? el('div', { class: 'controls' },
      el('button', { class: 'btn', type: 'button', disabled: !prev, onclick: () => move(line, 'up') }, 'Move up'),
      el('button', { class: 'btn', type: 'button', disabled: !next, onclick: () => move(line, 'down') }, 'Move down'),
      changeSelect(`${k}:area`, 'Area', line.area, areaOptions(), (to) => ({ type: 'area', line: line.slug, from: line.area, to }))) : null,
    editable ? confirmRow(`${k}:area`) : null,
    mine.length ? queuedList(mine) : null,
    INBOX.ok ? el('div', { class: 'compose' },
      textBox(`${k}:comment`, 'Comment on this line', 1),
      el('button', { class: 'btn', type: 'button', onclick: () => submit(`${k}:comment`, { type: 'comment', line: line.slug }) }, 'Add comment')) : null,
    ...(groups.length ? groups : [el('p', { class: 'meta' }, 'No open tasks')]),
  ];
}

function num(id) { return parseInt(id.slice(2), 10); }

/** what a select shows: her latest queued value, else the files' */
function queuedTo(pend, type, current) {
  const last = pend.filter((a) => a.type === type).pop();
  return last ? last.to : current;
}

function taskRow(t, key, q) {
  const notes = [];
  if (t.stage_label) notes.push([t.stage_label]);
  else if (t.agent) notes.push([`agent ${t.agent}`]);
  const waits = [...t.waits.map((w) => [w === 'Anita' ? 'you' : w]),
    ...(t.wait_items || []).filter((w) => w.pending).map((w) => waitParts(w))];
  if (waits.length) {
    const parts = ['waits on '];
    waits.forEach((w, i) => {
      if (i) parts.push(', ');
      parts.push(...w);
    });
    notes.push(parts);
  }
  if (t.section) notes.push([`listed under ${t.section}`]);
  const where = el('span', { class: 'where' });
  notes.forEach((n, i) => where.append(...(i ? [' · '] : []), ...n));

  const k = `task:${t.id}`;
  const pend = pendingFor(null, t.id);
  const waitsOnYou = t.waits.includes('Anita') && !pend.some((a) => a.type === 'answer');
  const showing = t.notes && notesOpen.has(t.id);
  if (t.notes) {
    where.append(...(notes.length ? [' · '] : []), el('button', { class: 'link', type: 'button', onclick: () => {
      if (showing) notesOpen.delete(t.id); else notesOpen.add(t.id);
      renderPanel();
    } }, showing ? 'Hide notes' : 'Show notes'));
  }
  // one small line: where it stands, then her controls; the priority and line selects stay folded until she opens them
  const small = el('div', { class: 'controls small' }, where);
  let after = [];
  if (INBOX.ok) {
    const toolsShown = toolsOpen.has(t.id) || !!(confirm && confirm.key.startsWith(`${k}:`));
    const sep = () => (where.childNodes.length ? ' · ' : '');
    if (!opened.has(t.id)) where.append(sep(), el('button', { class: 'link', type: 'button', onclick: () => { opened.add(t.id); renderPanel(); } }, 'Comment'));
    where.append(sep(), el('button', { class: 'link fold' + (toolsShown ? ' open' : ''), type: 'button', 'aria-expanded': String(toolsShown),
      onclick: () => { if (toolsShown) { toolsOpen.delete(t.id); if (confirm && confirm.key.startsWith(`${k}:`)) confirm = null; } else toolsOpen.add(t.id); renderPanel(); } },
    'Priority and line', icon('chev')));
    if (toolsShown) {
      const priOpts = (t.pri ? [] : [{ value: '', label: 'none' }]).concat(PRIS.map((p) => ({ value: p, label: p })));
      const pri = changeSelect(`${k}:pri`, 'Priority', queuedTo(pend, 'priority', t.pri || ''), priOpts, (to) => ({ type: 'priority', task: t.id, from: t.pri, to }));
      tintPri(pri.querySelector('select'));
      small.append(el('span', { class: 'tools' }, pri,
        changeSelect(`${k}:line`, 'Line', queuedTo(pend, 'move-task', t.line), lineOptions(t.line), (to) => ({ type: 'move-task', task: t.id, from: t.line, to }))));
    }
    after = [
      waitsOnYou ? el('div', { class: 'compose' },
        textBox(`${k}:answer`, 'Your answer', 2),
        el('button', { class: 'btn', type: 'button', onclick: () => submit(`${k}:answer`, { type: 'answer', task: t.id }) }, 'Save answer')) : null,
      opened.has(t.id) ? el('div', { class: 'compose' },
        textBox(`${k}:comment`, `Comment on ${t.id}`),
        el('button', { class: 'btn', type: 'button', onclick: async () => { await submit(`${k}:comment`, { type: 'comment', task: t.id, line: t.line }); if (!drafts[`${k}:comment`]) { opened.delete(t.id); renderPanel(); } } }, 'Add comment'),
        el('button', { class: 'btn plain', type: 'button', onclick: () => { opened.delete(t.id); delete drafts[`${k}:comment`]; renderPanel(); } }, 'Cancel')) : null,
    ];
  }
  const flash = flashTask === t.id && Date.now() < flashUntil;
  const pc = t.pri && PRI_RANK[t.pri] ? `; --pc: var(--${t.pri.toLowerCase()})` : '';
  // the row's parts in order; the notes sit right above the answer box so she can read and answer in one place
  return el('div', { class: 'task-row' + (q && taskHits(t, q) ? ' hit' : '') + (flash ? ' flash' : ''), style: colour(key) + pc, 'data-task': t.id },
    el('div', { class: 'top' }, el('b', { class: 'tid' }, t.id), priBadge(t.pri), el('span', { class: t.fields ? 'title' : 'text' }, rich(t.text)), runBadge(t)),
    taskBody(t),
    waitingOn(t),
    small,
    INBOX.ok ? confirmRow(`${k}:pri`) : null,
    INBOX.ok ? confirmRow(`${k}:line`) : null,
    showing ? notesBlock(t.notes, t.id) : null,
    pend.length ? queuedList(pend) : null,
    after);
}

/** a task's fields, each led by an icon in place of its label */
const FIELD_LABELS = [['need', 'Need from Anita'], ['context', 'Context'], ['goal', 'Goal'], ['other', 'Other']];
function taskBody(t) {
  if (!t.fields) return null;
  imgDir = 'trainworld/';
  const rows = FIELD_LABELS.filter(([k]) => t.fields[k]).map(([k, label]) =>
    el('div', { class: `field-row ${k}` }, el('span', { class: 'lab', title: label, 'aria-label': label }, icon(k)), el('span', { class: 'val' }, rich(t.fields[k]))));
  return rows.length ? el('div', { class: 'fields' }, rows) : null;
}

function waitParts({ kind, item, pending, why }, detail = false) {
  if (kind === 'ask') return [pending ? askOf(item)?.title || item : item + ' (answered)'];
  if (kind === 'job') return [item, why ? ' · ' + why : ''];
  if (kind === 'release') return [item, pending ? '' : ' (published)'];
  if (kind !== 'task') return [rich(item)];
  const parts = [taskLink(item)];
  if (detail) {
    let title = DATA.tasks[item]?.text;
    if (!title && knownTask(item)) {
      if (ARCHIVE) title = stripTags((ARCHIVE[item] || {}).text);
      else loadArchive();
    }
    if (title) parts.push(' ', rich(title));
    if (!pending) parts.push(el('span', { class: 'meta' }, ' (done)'));
  }
  return parts;
}

function waitingOn(t) {
  if (!t.wait_items?.length) return null;
  const items = t.wait_items.map((w) => el('div', { class: 'wait-item' }, ...waitParts(w, true)));
  const label = t.wait_items.every((w) => w.pending) ? 'Waiting on' : 'Dependencies';
  return el('div', { class: 'waiting' }, el('div', { class: 'wait-lab' }, label), items);
}

function queuePanel() {
  const list = INBOX.pending;
  return [
    head('Queued'),
    el('p', { class: 'about' }, 'The orchestrator picks these up 3 minutes after your last change, or when you press Send now.'),
    list.length ? queuedList(list) : el('p', { class: 'meta' }, 'Nothing queued'),
  ];
}

// ---------- the scratch pad (T-3396) ----------
// One free-text area, saved on the server as she types (/_pad), sent for filing as a pad-send action.

const PAD_IDLE_MS = 1500;
const PAD_PREVIEW = 200;
const PAD = {
  text: '', version: 0, loaded: false, status: 'loading', reason: '',
  saving: false, timer: null, retry: null, mine: null, root: null, sentList: null,
};
const padOpen = new Set();      // sent items showing their whole text

function padStatusText() {
  if (PAD.status === 'error') return `Not saved: ${PAD.reason}`;
  if (PAD.status === 'saving') return 'Saving';
  if (PAD.status === 'loading') return 'Loading';
  return 'Saved';
}
function padShowStatus() {
  if (!PAD.root) return;
  const s = PAD.root.querySelector('.pad-state');
  s.textContent = padStatusText();
  s.classList.toggle('bad', PAD.status === 'error');
  PAD.root.querySelector('.pad-send').disabled = !PAD.text.trim() || !!PAD.mine;
}

async function padLoad() {
  try {
    const r = await fetch('_pad', { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status);
    const s = await r.json();
    PAD.text = s.text;
    PAD.version = s.version;
    PAD.loaded = true;
    PAD.status = 'saved';
  } catch (e) {
    PAD.status = 'error';
    PAD.reason = 'server not reachable';
  }
  if (PAD.root) PAD.root.querySelector('textarea').value = PAD.text;
  padShowStatus();
}

function padChanged() {
  PAD.status = 'saving';
  padShowStatus();
  clearTimeout(PAD.timer);
  PAD.timer = setTimeout(padSave, PAD_IDLE_MS);
}

/** PUT the text; resolves when it is saved or has failed. `beacon` is for a page that is going away */
async function padSave(beacon) {
  clearTimeout(PAD.timer);
  clearTimeout(PAD.retry);
  PAD.timer = null;
  if (PAD.saving || !PAD.loaded || PAD.mine) return;
  PAD.saving = true;
  const text = PAD.text;
  try {
    const r = await fetch('_pad', {
      method: 'PUT', keepalive: !!beacon && text.length < 30000,
      headers: { 'X-Maps-Run': '1', 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, version: PAD.version }),
    });
    if (r.status === 409) {
      const cur = await r.json();
      if (cur.text !== text) PAD.mine = text;
      PAD.text = cur.text;
      PAD.version = cur.version;
      PAD.status = 'saved';
      if (PAD.root) PAD.root.querySelector('textarea').value = PAD.text;
      padRenderMine();
    } else if (!r.ok) {
      throw new Error(r.status);
    } else {
      PAD.version = (await r.json()).version;
      PAD.status = PAD.text === text ? 'saved' : 'saving';
    }
  } catch (e) {
    PAD.status = 'error';
    PAD.reason = e.message === '413' ? 'too long' : 'server not reachable';
    if (e.message !== '413') PAD.retry = setTimeout(padSave, 5000);
  }
  PAD.saving = false;
  if (PAD.status === 'saving') PAD.timer = setTimeout(padSave, PAD_IDLE_MS);
  padShowStatus();
}

/** save now, if something is waiting */
function padFlush(beacon) {
  if (PAD.timer || PAD.status === 'error') padSave(beacon);
}

/** the "Your unsaved text" box, after another tab saved first */
function padRenderMine() {
  if (!PAD.root) return;
  const box = PAD.root.querySelector('.pad-mine');
  box.hidden = !PAD.mine;
  box.querySelector('textarea').value = PAD.mine || '';
  padShowStatus();
}

async function padSend() {
  const sentText = PAD.text;
  if (!sentText.trim() || PAD.mine) return;
  clearTimeout(PAD.timer);
  PAD.timer = null;
  while (PAD.saving) await new Promise((res) => setTimeout(res, 50));
  if (PAD.status !== 'saved') await padSave();
  if (PAD.status === 'error' || PAD.mine) return;
  if (!(await post({ type: 'pad-send', text: sentText }))) return;
  // what she typed after pressing stays for the next send
  const rest = PAD.text.startsWith(sentText) ? PAD.text.slice(sentText.length).replace(/^\s+/, '') : PAD.text;
  PAD.text = rest;
  PAD.root.querySelector('textarea').value = rest;
  PAD.status = 'saving';
  await padSave();
  padRenderSent();
}

/** the first ~200 characters, cut at a space */
function padPreview(text) {
  if (text.length <= PAD_PREVIEW) return text;
  const cut = text.lastIndexOf(' ', PAD_PREVIEW);
  return text.slice(0, cut > 100 ? cut : PAD_PREVIEW) + '...';
}

function padRenderSent() {
  if (!PAD.sentList) return;
  const pads = (INBOX.pads || []).slice().sort((a, b) => (a.id < b.id ? 1 : -1));
  PAD.sentList.replaceChildren(
    el('h3', {}, 'Sent for filing'),
    ...(pads.length ? pads.map((p) => {
      const long = p.text.length > PAD_PREVIEW;
      const whole = padOpen.has(p.id);
      return el('div', { class: 'pad-item' + (p.handled ? ' done' : ''), 'data-pad': p.id },
        el('div', { class: 'when' }, `Sent ${padStamp(p.at)}`),
        p.handled
          ? el('div', { class: 'note' }, p.handled.note ? rich(p.handled.note) : 'Filed')
          : el('div', { class: 'wait' }, 'Waiting to be filed'),
        el('div', { class: 'sent-text' }, rich(whole ? p.text : padPreview(p.text))),
        long ? el('button', {
          class: 'link', type: 'button',
          onclick: () => { if (whole) padOpen.delete(p.id); else padOpen.add(p.id); padRenderSent(); },
        }, whole ? 'Show less' : 'Show all') : null);
    }) : [el('p', { class: 'meta' }, 'Nothing sent in the last 14 days')]));
}

function padStamp(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return '';
  const today = new Date().toDateString() === d.toDateString();
  return today ? clock(iso) : `${d.toLocaleDateString([], { day: 'numeric', month: 'short' })}, ${clock(iso)}`;
}

function padBuild() {
  const area = el('textarea', {
    class: 'input pad-area', 'data-key': 'pad:text', spellcheck: 'true',
    placeholder: 'Type requests and ideas, as many as you like. Nothing is sent until you press Send for filing.',
    oninput: (e) => { PAD.text = e.target.value; padChanged(); },
    onblur: () => padFlush(),
  });
  area.value = PAD.text;
  const mine = el('div', { class: 'pad-mine', hidden: true },
    el('h3', {}, 'Your unsaved text'),
    el('p', { class: 'meta' }, 'The pad changed in another tab, so it now shows that version. What you typed here is below.'),
    el('textarea', { class: 'input', rows: 6, readonly: true }),
    el('div', { class: 'controls' },
      el('button', { class: 'btn', type: 'button', onclick: () => {
        const add = PAD.mine;
        PAD.mine = null;
        PAD.text = PAD.text ? `${PAD.text.replace(/\s+$/, '')}\n\n${add}` : add;
        area.value = PAD.text;
        padRenderMine();
        padChanged();
      } }, 'Add to the pad'),
      el('button', { class: 'btn plain', type: 'button', onclick: () => { PAD.mine = null; padRenderMine(); } }, 'Discard')));
  PAD.sentList = el('div', { class: 'pad-sent' });
  PAD.root = el('div', { class: 'pad' }, area, mine,
    el('div', { class: 'controls' },
      el('button', { class: 'btn pad-send', type: 'button', onclick: padSend }, 'Send for filing'),
      el('span', { class: 'pad-state' })),
    PAD.sentList);
  return PAD.root;
}

function padPanel() {
  if (!PAD.root) padBuild();
  padShowStatus();
  padRenderMine();
  padRenderSent();
  if (!PAD.loaded || (!PAD.timer && !PAD.saving && PAD.status !== 'error')) padLoad();
  return [head('Scratch pad'), PAD.root];
}

function renderWarnings() {
  const w = $('#warnings');
  const list = DATA.warnings || [];
  w.hidden = !list.length;
  if (!list.length) return;
  w.querySelector('summary').textContent = `Problems reading the task files (${list.length})`;
  w.querySelector('ul').replaceChildren(...list.map((s) => el('li', {}, rich(s))));
}
