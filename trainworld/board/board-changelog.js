// Changelog view.
// ---------- changelog (T-3424) ----------

const CL_IDLE_MS = 1200;
const CL_ALL_KEY = 'twboard.changelogAll';
const CL_LIST_KEY = 'twboard.changelogList';
let clPicked = null;        // the list she last clicked in this tab; null: the first list opens
try {
  CLS.next.all = localStorage.getItem(CL_ALL_KEY) === '1';
  clPicked = sessionStorage.getItem(CL_LIST_KEY);
} catch (e) { /* default view */ }
if (clPicked) CL = CLS[clPicked] = CLS[clPicked] || clState(clPicked);

/** Ids repeat between lists, so a request keeps the list it started from (`cl`), whatever is on screen when it answers. */
const clUrl = (cl) => (cl.list === 'next' ? '_changelog' : `_changelog?list=${encodeURIComponent(cl.list)}`);
const clKey = (id, cl = CL) => `cl:${cl.list}:${id}`;
const clLabel = (list) => (list !== 'next' ? list : clLists.length > 1 ? 'Later update' : 'Next update');

async function loadChangelog() {
  const cl = CL;
  try {
    const r = await fetch(clUrl(cl), { cache: 'no-store' });
    if (r.status === 404 && cl.list !== 'next') {      // its release is online, so serve.py no longer has it
      if (cl === CL) { clPick(null); clOpen('next'); }
      return;
    }
    if (!r.ok) throw new Error(r.status);
    cl.data = await r.json();
    clLists = cl.data.lists || ['next'];
    cl.ok = true;
    if (cl === CL && !clPicked && cl.list !== clLists[0]) {     // a release's own list comes before the next update
      clOpen(clLists[0]);
      return;
    }
  } catch (e) {
    cl.ok = false;
  }
  if (view === 'changelog') renderChangelog();
}

function clPick(list) {
  clPicked = list;
  try {
    if (list) sessionStorage.setItem(CL_LIST_KEY, list);
    else sessionStorage.removeItem(CL_LIST_KEY);
  } catch (e) { /* not remembered */ }
}

function clOpen(list) {
  if (list === CL.list) return;
  CL.menu = null;
  CL = CLS[list] = CLS[list] || clState(list);
  if (view === 'changelog') renderChangelog(null);
  loadChangelog();
}

function clSwitchRow() {
  if (clLists.length < 2) return null;
  return el('div', { class: 'cl-lists' }, ...clLists.map((list) => el('button', {
    class: `btn plain${list === CL.list ? ' on' : ''}`, type: 'button', 'aria-pressed': String(list === CL.list),
    onclick: () => { clPick(list); clOpen(list); } }, clLabel(list))));
}

/** an edit in any list still waits to be saved */
const clTyping = () => Object.values(CLS).some((cl) => Object.values(cl.timers).some(Boolean));

function clShown(it) { return it.edited || it.reworded || it.text; }

// T-3466: what an item is about, in the game's order (app/src/ui/updates.ts AREAS); the names are the board's only
const CL_AREAS = [['track', 'Track'], ['demand', 'Demand'], ['scheduling', 'Scheduling'], ['fares', 'Fares and money'],
  ['schematic', 'Map and schematic'], ['community', 'Community and accounts'], ['performance', 'Performance'],
  ['other', 'Other (a plain dot)'], ['bug', 'Bug fix of no area']];
const clRank = (it) => { const a = CL_AREAS.findIndex(([k]) => k === it.area); return (a < 0 ? CL_AREAS.length : a) * 2 + (it.fix ? 1 : 0); };

/** T-3591: the board's three sections, top to bottom: highlights, the rest of what is shown, hidden */
const clClass = (it) => (it.hidden ? 2 : it.highlight ? 0 : 1);

/** T-3590: her order is the file's (new items first); highlights first (T-3591), then the other shown items, then hidden
 *  ones; a group's items under it. A hidden group goes down with its items. Within a group, hidden items come after the
 *  shown ones. */
function clOrdered(all) {
  const groups = new Set(all.filter((i) => i.group).map((i) => i.id));
  const top = all.filter((it) => !groups.has(it.parent));
  const kidsOf = (g) => all.filter((c) => c.parent === g.id);
  const stable = (arr) => arr.map((it, n) => [it, n]).sort((a, b) => clClass(a[0]) - clClass(b[0]) || a[1] - b[1]).map(([it]) => it);
  return stable(top).flatMap((it) => (it.group ? [it, ...stable(kidsOf(it)).map((c) => ({ ...c, child: true }))] : [it]));
}

/** the same move changelog.move_item makes: it just before `before` (an id), or last, under the group `under` (an id or
 *  null; undefined keeps the parent) */
function clMoveLocal(id, before, under) {
  const items = CL.data.items;
  const it = items.find((x) => x.id === id);
  if (!it) return;
  if (under !== undefined && (under || undefined) !== it.parent) {
    if (under) {
      it.parent = under;
      delete it.highlight;
      if (items.find((x) => x.id === under).hidden) it.hidden = true;
    } else delete it.parent;
  }
  items.splice(items.indexOf(it), 1);
  items.splice(before == null ? items.length : items.findIndex((x) => x.id === before), 0, it);
}

const clDrag = { id: null, over: null, after: false };

function clDropClear() {
  for (const e of document.querySelectorAll('#changelog .cl-drop-before, #changelog .cl-drop-after, #changelog .cl-drop-into, #changelog .cl-dragging'))
    e.classList.remove('cl-drop-before', 'cl-drop-after', 'cl-drop-into', 'cl-dragging');
}

/** where a drag of the item `id` would land, from the row under the pointer and where on it (`frac`, 0 top to 1
 *  bottom): {parent, before, row, mode} or null. parent is the group it ends up under (null: top level); mode is
 *  'before' or 'after' the row (a line), or 'into' (the group row is lit). On a group row the top quarter drops above
 *  the group, the rest puts the item first in the group. A group never goes inside a group. An item dropped in a
 *  group joins that group's section (hidden when the group is); within a section the order is the file's. */
function clTarget(id, rowId, frac) {
  const all = CL.data.items;
  const it = all.find((x) => x.id === id);
  const row = all.find((x) => x.id === rowId);
  if (!it || !row || row.id === id) return null;
  const isGroup = (x) => !!x.group;
  const grp = (x) => (x.parent && all.some((g) => g.group && g.id === x.parent) ? x.parent : null);
  let parent;
  let mode;
  let at = row;                                   // the row the drop is placed against
  if (isGroup(row) && !isGroup(it) && frac > 0.25) { parent = row.id; mode = 'into'; }
  else if (grp(row)) {
    if (isGroup(it)) { at = all.find((x) => x.id === grp(row)); parent = null; mode = 'after'; if (at.id === id) return null; }
    else { parent = grp(row); mode = frac > 0.5 ? 'after' : 'before'; }
  } else { parent = null; mode = frac > 0.5 ? 'after' : 'before'; }
  const gHidden = parent ? !!all.find((x) => x.id === parent).hidden : false;
  const cls = it.hidden || gHidden ? 2 : parent ? 1 : clClass(it);
  const order = clOrdered(all).filter((x) => grp(x) === parent && x.id !== id);
  let before;
  if (mode === 'into') {
    const first = order.find((x) => clClass(x) === cls);
    before = first ? first.id : null;
    if (!first && order.some((x) => clClass(x) > cls)) before = order.find((x) => clClass(x) > cls).id;
  } else {
    const k = order.findIndex((x) => x.id === at.id);
    if (k < 0 || clClass(order[k]) !== cls) return null;        // highlights, the rest and hidden items keep apart
    const next = order[k + (mode === 'after' ? 1 : 0)];
    before = next && clClass(next) === cls ? next.id : null;
    if (before === null && order.slice(k + 1).some((x) => clClass(x) === cls)) return null;
  }
  return { parent, before, row: at.id, mode };
}

async function clMove(id, before, under) {
  const cl = CL;
  clMoveLocal(id, before, under);
  cl.status[id] = 'Saving';
  renderChangelog();
  try {
    const r = await clPost({ op: 'move', id, before, under });
    if (!r.ok) throw new Error(r.status);
    cl.status[id] = 'Saved';
  } catch (e) {
    cl.status[id] = 'Not saved: could not reorder';
  }
  await loadChangelog();
}

function clAreaIcon(area) {
  return el('span', { class: `cl-area cl-a-${area || 'none'}` }, icon(`a-${area || 'other'}`));
}

async function clPost(body, cl = CL) {
  const r = await fetch(clUrl(cl), {
    method: 'POST', headers: { 'X-Maps-Run': '1', 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  });
  if (!r.ok && r.status !== 409) throw new Error(r.status);
  return r;
}

async function clAddGroup() {
  const cl = CL;
  try {
    const r = await clPost({ op: 'group', text: 'new group', area: 'bug', fix: true });
    const it = await r.json();
    cl.data.items.unshift(it);
    cl.menu = it.id;
  } catch (e) {
    cl.ok = false;
  }
  if (cl !== CL) return;
  renderChangelog();
  const a = document.querySelector(`#changelog [data-item="${CL.menu}"] textarea.cl-text`);
  if (a) { a.focus(); a.select(); }
}

async function clDelete(it) {
  const cl = CL;
  try {
    const r = await clPost({ op: 'delete', id: it.id, rev: it.rev });
    if (r.status === 409) clSetItem(await r.json(), cl);
    else cl.data.items = cl.data.items.filter((x) => x.id !== it.id);
  } catch (e) {
    cl.status[it.id] = 'Not deleted: server not reachable';
  }
  cl.menu = null;
  renderChangelog();
}

/** the area menu under an item's icon: its area, bug fix or not, and the group it sits under */
function clMenu(it) {
  const groups = CL.data.items.filter((g) => g.group && g.id !== it.id);
  const kids = CL.data.items.some((c) => c.parent === it.id);
  const startCollapsed = it.collapsed !== undefined ? !!it.collapsed : !!it.fix;
  return el('div', { class: 'cl-menu', onclick: (e) => e.stopPropagation() },
    ...CL_AREAS.map(([k, name]) => el('button', { class: `cl-pick${it.area === k ? ' on' : ''}`, type: 'button',
      onclick: () => { CL.menu = null; clSave(it.id, { area: k }); } }, clAreaIcon(k), name)),
    el('label', { class: 'cl-check' }, el('input', { type: 'checkbox', checked: !!it.fix,
      onchange: (e) => clSave(it.id, { fix: e.target.checked }) }), 'Bug fix (lighter text)'),
    it.group ? el('label', { class: 'cl-check cl-check-sub' }, el('input', { type: 'checkbox', checked: startCollapsed,
      onchange: (e) => clSave(it.id, { collapsed: e.target.checked }) }), 'Start collapsed in game') : null,
    it.group ? (kids ? null : el('button', { class: 'btn plain cl-del', type: 'button', onclick: () => clDelete(it) }, 'Delete this group'))
      : el('label', { class: 'cl-under' }, 'Under ', el('select', { class: 'small',
        onchange: (e) => { CL.menu = null; clSave(it.id, { parent: e.target.value || null }); } },
        el('option', { value: '' }, 'no group'),
        ...groups.map((g) => el('option', { value: g.id, selected: it.parent === g.id }, clShown(g))))));
}
function clDraft(it) { const d = drafts[clKey(it.id)]; return d === undefined ? clShown(it) : d; }

let clSig = null;

function renderChangelog(anchor = '.cl-item[data-item]') {
  const cols = document.querySelector('#changelog .rm-cols');
  const left = cols ? cols.scrollLeft : 0;
  // T-3587: the poll re-renders every 15 s; nothing changed, nothing to redraw
  const sig = JSON.stringify([CL.list, clLists, CL.data, CL.ok, CL.menu, CL.folded, CL.byArea, CL.all, CL.conflict, CL.status, RM.doc, RM.status, RM.ok, query(), drafts]);
  if (sig === clSig && $('#changelog').childElementCount) return;
  clSig = sig;
  keepFocus($('#changelog'), () => {
    drawChangelog();
    for (const a of document.querySelectorAll('#changelog textarea.cl-text, #changelog .rm textarea')) clGrow(a);
    const c2 = document.querySelector('#changelog .rm-cols');
    if (c2) c2.scrollLeft = left;
  }, anchor);
}

function clGrow(a) {
  a.style.height = 'auto';
  a.style.height = `${a.scrollHeight + 2}px`;
}

function clSetItem(item, cl) {
  const i = cl.data.items.findIndex((x) => x.id === item.id);
  if (i >= 0) cl.data.items[i] = item;
}

async function clSave(id, fields, cl = CL) {
  const it = cl.data && cl.data.items.find((x) => x.id === id);
  if (!it) return;
  const key = clKey(id, cl);
  const sent = drafts[key];
  const body = { id, rev: it.rev, ...fields };
  if (!fields) { delete body.undefined; body.edited = sent; }
  cl.status[id] = 'Saving';
  if (cl === CL) clStatus(id);
  try {
    const r = await clPost(body, cl);
    const cur = await r.json();
    clSetItem(cur, cl);
    if (r.status === 409) {
      cl.conflict[id] = fields ? null : sent;
      delete drafts[key];
      cl.status[id] = '';
    } else {
      if (drafts[key] === sent) delete drafts[key];
      cl.status[id] = drafts[key] === undefined ? 'Saved' : 'Saving';
    }
  } catch (e) {
    cl.status[id] = `Not saved: ${e.message === '503' ? 'busy, try again' : 'server not reachable'}`;
  }
  if (view === 'changelog') renderChangelog();
}

function clStatus(id) {
  const s = document.querySelector(`#changelog [data-item="${id}"] .cl-state`);
  if (s) s.textContent = CL.status[id] || '';
}

/** T-3585: *word* and **word** are bold in the game; a lone asterisk stays as typed (same rule as app/src/ui/Changelog.tsx) */
function clBold(s) {
  const out = [];
  let at = 0;
  for (const m of String(s).matchAll(/\*\*(?=\S)([^*\n]*?\S)\*\*|\*(?=\S)([^*\n]*?\S)\*/g)) {
    if (m.index > at) out.push(s.slice(at, m.index));
    out.push(el('b', {}, m[1] != null ? m[1] : m[2]));
    at = m.index + m[0].length;
  }
  if (at < s.length) out.push(s.slice(at));
  return out;
}

function clItem(it, nKids) {
  const cl = CL;
  const id = it.id;
  const key = clKey(id);
  const when = new Date(it.at).toLocaleDateString([], { day: 'numeric', month: 'short' });
  const folded = !!CL.folded[id];
  const taskCell = it.group ? el('button', { class: `link fold cl-task cl-fold${folded ? '' : ' open'}`, type: 'button',
    'aria-expanded': String(!folded), title: folded ? 'Expand group' : 'Collapse group',
    onclick: () => { CL.folded[id] = !folded; renderChangelog(); } }, icon('chev'), `group (${nKids})`)
    : it.task ? el('span', { class: 'cl-task' }, rich(it.task)) : el('span', { class: 'cl-task meta' }, 'no task');
  const areaTitle = `${(CL_AREAS.find(([k]) => k === it.area) || [0, 'No area yet'])[1]}${it.fix ? ', bug fix' : ''}`;
  const cls = `cl-item${it.release ? ' is-released' : ''}${it.highlight ? ' is-highlight' : ''}${it.hidden ? ' is-hidden' : ''}${it.fix ? ' is-fix' : ''}${it.group ? ' is-group' : ''}${it.child ? ' is-child' : ''}`;
  if (it.release) {
    return el('div', { class: cls, 'data-item': id },
      el('div', { class: 'cl-row' },
        el('span', { class: 'cl-grip off', 'aria-hidden': 'true' }),
        el('span', { class: 'cl-area-cell' },
          el('span', { class: 'icon-btn cl-area-btn cl-ro-icon', title: areaTitle }, clAreaIcon(it.area))),
        taskCell,
        el('span', { class: 'cl-wrap' }, el('div', { class: 'cl-view cl-ro' }, ...clBold(clShown(it)))),
        el('span', { class: 'cl-by' }, `${it.release}, ${when}`),
        el('span', { class: 'cl-state' }),
        el('span', { class: 'icon-btn ghost' }),
        it.highlight && !it.child ? el('span', { class: 'icon-btn star cl-ro-icon', 'aria-pressed': 'true', title: 'Highlight' }, icon('star')) : el('span', { class: 'icon-btn ghost' }),
        el('span', { class: 'icon-btn ghost' })));
  }
  const bv = el('div', { class: 'cl-view', 'aria-hidden': 'true' }, ...clBold(clDraft(it)));
  const area = el('textarea', {
    class: 'input cl-text', rows: 1, spellcheck: 'true', 'data-key': key,
    oninput: (e) => {
      drafts[key] = e.target.value;
      bv.replaceChildren(...clBold(e.target.value));
      clGrow(e.target);
      CL.status[id] = 'Saving';
      clStatus(id);
      clearTimeout(CL.timers[id]);
      CL.timers[id] = setTimeout(() => { cl.timers[id] = null; clSave(id, undefined, cl); }, CL_IDLE_MS);
    },
    onblur: () => {
      if (drafts[key] === undefined || !cl.timers[id]) return;
      clearTimeout(cl.timers[id]);
      cl.timers[id] = null;
      clSave(id, undefined, cl);
    },
  });
  area.value = clDraft(it);
  const mine = CL.conflict[id];
  return el('div', { class: cls, 'data-item': id,
    ondragstart: (e) => {
      if (!e.currentTarget.draggable || e.target !== e.currentTarget) { e.preventDefault(); return; }
      clDrag.id = id;
      e.dataTransfer.effectAllowed = 'move';
      e.dataTransfer.setData('text/plain', id);
      e.currentTarget.classList.add('cl-dragging');
    },
    ondragover: (e) => {
      if (!clDrag.id) return;
      const b = e.currentTarget.getBoundingClientRect();
      const t = clTarget(clDrag.id, id, (e.clientY - b.top) / b.height);
      clDropClear();
      const src = document.querySelector(`#changelog [data-item="${clDrag.id}"]`);
      if (src) src.classList.add('cl-dragging');
      if (!t) return;
      e.preventDefault();
      const row = document.querySelector(`#changelog [data-item="${t.row}"]`);
      if (row) row.classList.add(t.mode === 'into' ? 'cl-drop-into' : t.mode === 'after' ? 'cl-drop-after' : 'cl-drop-before');
    },
    ondrop: (e) => {
      if (!clDrag.id) return;
      e.preventDefault();
      const b = e.currentTarget.getBoundingClientRect();
      const t = clTarget(clDrag.id, id, (e.clientY - b.top) / b.height);
      const moved = clDrag.id;
      clDrag.id = null;
      clDropClear();
      if (t) clMove(moved, t.before, t.parent);
    },
    ondragend: (e) => { clDrag.id = null; e.currentTarget.draggable = false; clDropClear(); } },
    el('div', { class: 'cl-row' },
      el('span', { class: `cl-grip${CL.byArea ? ' off' : ''}`, 'aria-label': CL.byArea ? 'Reorder in file order' : 'Drag to reorder',
        title: CL.byArea ? 'Switch back to file order to drag-reorder' : '',
        onpointerdown: (e) => { if (!CL.byArea) e.currentTarget.closest('.cl-item').draggable = true; },
        onpointerup: (e) => { e.currentTarget.closest('.cl-item').draggable = false; } }, icon('grip')),
      el('span', { class: 'cl-area-cell' },
        el('button', { class: 'icon-btn cl-area-btn', type: 'button', 'aria-expanded': String(CL.menu === id),
          title: `${areaTitle}. Click to change`,
          onclick: (e) => { e.stopPropagation(); CL.menu = CL.menu === id ? null : id; renderChangelog(); } }, clAreaIcon(it.area)),
        CL.menu === id ? clMenu(it) : null),
      taskCell,
      el('span', { class: 'cl-wrap' }, area, bv),
      el('span', { class: 'cl-by' }, `added by ${it.by || 'an agent'}, ${when}`, it.edited ? ', edited' : it.reworded ? ', reworded by an agent' : ''),
      el('span', { class: 'cl-state' }, CL.status[id] || ''),
      it.edited ? el('button', { class: 'icon-btn', type: 'button', title: `Use the ${it.reworded ? 'reworded' : 'agent\'s'} wording: ${it.reworded || it.text}`, 'aria-label': 'Use the agent\'s wording',
        onclick: () => { delete drafts[key]; clSave(id, { edited: null }); } }, icon('undo')) : el('span', { class: 'icon-btn ghost' }),
      it.child ? el('span', { class: 'icon-btn ghost' })
        : el('button', { class: 'icon-btn star', type: 'button', 'aria-pressed': String(!!it.highlight),
          'aria-label': it.highlight ? 'Remove from the highlights' : 'Make a highlight',
          onclick: () => clSave(id, { highlight: !it.highlight }) }, icon('star')),
      el('button', { class: 'icon-btn eye', type: 'button', 'aria-pressed': String(!it.hidden),
        title: it.hidden ? 'Hidden from the update. Click to show it' : 'In the update. Click to hide it',
        'aria-label': it.hidden ? 'Show in the update' : 'Hide from the update',
        onclick: () => clSave(id, { hidden: !it.hidden }) }, icon(it.hidden ? 'eye-off' : 'eye'))),
    mine ? el('div', { class: 'cl-conflict' },
      el('p', { class: 'meta' }, 'This item changed while you were editing, so it shows the new wording. What you typed:'),
      el('textarea', { class: 'input', rows: 2, readonly: true }, mine),
      el('div', { class: 'controls' },
        el('button', { class: 'btn', type: 'button', onclick: () => { drafts[key] = mine; CL.conflict[id] = null; clSave(id); } }, 'Use my wording'),
        el('button', { class: 'btn plain', type: 'button', onclick: () => { CL.conflict[id] = null; renderChangelog(); } }, 'Discard'))) : null);
}

const CL_LINE_MAX = 80; // changelog.py LINE_MAX

/** the start-menu line, edited in place; saved like an item's text, refused over CL_LINE_MAX */
function clLineRow() {
  const cl = CL;
  const key = clKey('line');
  const cur = () => (drafts[key] === undefined ? CL.data.line || '' : drafts[key]);
  const count = el('span', { class: 'cl-line-count meta' });
  const state = el('span', { class: 'cl-state' }, CL.status.line || '');
  const paint = (v) => {
    const n = [...v.split(/\s+/).filter(Boolean).join(' ')].length;
    count.textContent = `${n}/${CL_LINE_MAX}`;
    count.classList.toggle('over', n > CL_LINE_MAX);
    return n;
  };
  const save = async () => {
    clearTimeout(cl.timers.line);
    cl.timers.line = null;
    const v = drafts[key];
    if (v === undefined) return;
    if (paint(v) > CL_LINE_MAX) { cl.status.line = 'Not saved: over the limit'; state.textContent = cl.status.line; return; }
    try {
      const r = await clPost({ op: 'line', line: v }, cl);
      if (!r.ok) throw new Error(r.status);
      cl.data.line = (await r.json()).line;
      if (drafts[key] === v) delete drafts[key];
      cl.status.line = drafts[key] === undefined ? 'Saved' : 'Saving';
    } catch (e) {
      cl.status.line = `Not saved: ${e.message === '503' ? 'busy, try again' : e.message === '400' ? 'over the limit' : 'server not reachable'}`;
    }
    if (view === 'changelog') renderChangelog();
  };
  const input = el('input', { class: 'input cl-line', type: 'text', 'data-key': key, spellcheck: 'true',
    placeholder: 'update v0.4.6: ...', 'aria-label': 'Start-menu line',
    oninput: (e) => {
      drafts[key] = e.target.value;
      const ok = paint(e.target.value) <= CL_LINE_MAX;
      CL.status.line = ok ? 'Saving' : 'Not saved: over the limit';
      state.textContent = CL.status.line;
      clearTimeout(CL.timers.line);
      if (ok) CL.timers.line = setTimeout(save, CL_IDLE_MS);
    },
    onblur: () => { if (drafts[key] !== undefined) save(); } });
  input.value = cur();
  paint(cur());
  return el('div', { class: 'cl-line-row' }, el('span', { class: 'meta' }, 'Start-menu line'), input, count, state);
}

function clWithHeadings(items, hits) {
  const ids = new Set(hits.flatMap((i) => [i.id, i.parent]));
  return items.filter((i) => ids.has(i.id));
}

function drawChangelog() {
  const box = $('#changelog');
  if (!CL.data) {
    box.replaceChildren(...[clSwitchRow(), el('p', { class: 'meta' }, CL.ok ? 'Loading' : 'The changelog can\'t be read until serve.py is restarted')].filter(Boolean));
    return;
  }
  const q = query();
  const { since, items, lineVersion, released = [] } = CL.data;
  const hasAll = !!(since || released.length);
  const canAll = hasAll && clLists.length < 2;      // the other lists on the switch are the same items, and can be edited
  const recent = hasAll && !(canAll && CL.all);
  const listLabel = clLabel(CL.list);
  const sinceLabel = since ? `Since ${since}` : listLabel;
  const allLabel = canAll && `All of ${lineVersion || since.split('.').slice(0, 2).join('.')}`;
  const scope = recent ? (since ? items.filter((i) => i.isNew) : items) : [...items, ...released];
  const rows = recent && since ? clWithHeadings(items, scope) : scope;
  const matches = (i) => (i.text + ' ' + (i.reworded || '') + ' ' + (i.edited || '') + ' ' + (i.task || '') + ' ' + (i.release || '')).toLowerCase().includes(q);
  const all = q ? clWithHeadings(rows, rows.filter(matches)) : rows;
  const row = (it) => clItem(it, it.group ? rows.filter((c) => c.parent === it.id).length : 0);
  const hid = scope.filter((i) => i.hidden).length;
  const next = CL.list === 'next';        // the roadmap belongs to the next update
  const kids = [
    clSwitchRow(),
    next ? drawRoadmap() : null,
    el('div', { class: 'cl-head' },
      el('h2', { class: 'section' }, recent ? sinceLabel : allLabel || listLabel,
        el('span', { class: 'n' }, ` ${scope.length - hid} shown, ${hid} hidden`)),
      el('div', { class: 'cl-head-actions' },
        canAll ? el('button', { class: 'btn plain', type: 'button', onclick: () => {
          CL.all = !CL.all;
          try { localStorage.setItem(CL_ALL_KEY, CL.all ? '1' : '0'); } catch (e) { /* not remembered */ }
          renderChangelog(null);
        } }, recent ? allLabel : sinceLabel) : null,
        el('button', { class: `btn plain${CL.byArea ? ' on' : ''}`, type: 'button', 'aria-pressed': String(CL.byArea),
          title: 'Preview grouped by area as shown in the game',
          onclick: () => { CL.byArea = !CL.byArea; renderChangelog(); } }, CL.byArea ? 'File order' : 'Group by area'),
        el('button', { class: 'btn', type: 'button', onclick: clAddGroup }, 'Add group'))),
    CL.data.release === 'next' ? clLineRow() : null,     // a published list's line is in the game already
  ].filter(Boolean);
  if (!CL.ok) kids.push(el('p', { class: 'meta' }, 'Not saved: server not reachable'));
  if (!rows.length) kids.push(el('p', { class: 'meta' }, 'Nothing here yet'));
  const ordered = clOrdered(all).filter((i) => q || !i.child || !CL.folded[i.parent]);
  if (CL.byArea) {
    const top = ordered.filter((it) => !it.child);
    const expand = (arr) => arr.flatMap((it) => it.group ? [it, ...ordered.filter((c) => c.parent === it.id)] : [it]);
    const hl = expand(top.filter((it) => clClass(it) === 0));
    if (hl.length) {
      kids.push(el('h3', { class: 'cl-section' }, 'Highlights'));
      for (const it of hl) kids.push(row(it));
    }
    const rest = top.filter((it) => clClass(it) === 1);
    const known = new Set(CL_AREAS.map(([k]) => k));
    for (const [ak, label] of [...CL_AREAS, ['', 'No area']]) {
      const inArea = rest.filter((it) => (ak ? it.area === ak : !known.has(it.area)))
        .map((it, n) => [it, n]).sort((a, b) => (a[0].fix ? 1 : 0) - (b[0].fix ? 1 : 0) || a[1] - b[1]).map(([it]) => it);
      const shown = expand(inArea);
      if (!shown.length) continue;
      const topN = shown.filter((x) => !x.child).length;
      kids.push(el('h3', { class: 'cl-section cl-area-sec' }, clAreaIcon(ak || 'none'), label, el('span', { class: 'n' }, ` (${topN})`)));
      for (const it of shown) kids.push(row(it));
    }
    const hidden = expand(top.filter((it) => clClass(it) === 2));
    if (hidden.length) {
      kids.push(el('h3', { class: 'cl-section' }, 'Hidden'));
      for (const it of hidden) kids.push(row(it));
    }
  } else {
    // T-3591: with any highlights, two small labels split the shown items
    const anyHl = all.some((i) => i.highlight && !i.hidden && !i.parent);
    let last = -1;
    for (const it of ordered) {
      const c = clClass(it);
      if (!it.child && c !== last && anyHl && c < 2) kids.push(el('h3', { class: 'cl-section' }, c === 0 ? 'Highlights' : 'Everything else'));
      if (!it.child) last = c;
      kids.push(row(it));
    }
  }
  box.replaceChildren(...kids);
}
