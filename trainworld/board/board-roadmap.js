// Roadmap on the changelog tab.
// ---------- roadmap (T-3467) ----------
// Planned versions (0.4, 0.5, ...) as columns of short items, on the changelog tab only. Saved whole to
// trainworld/changelog/roadmap.json through serve.py's /_roadmap (the pad's pattern: a PUT names the version it
// read, and a newer file answers 409, which reloads it). Not shown in the game.

const RM = { doc: null, version: 0, ok: true, status: '', timer: null, drag: null };
const RM_IDLE_MS = 1200;
const rmId = (p) => p + Math.random().toString(36).slice(2, 9);

async function loadRoadmap() {
  try {
    const r = await fetch('_roadmap', { cache: 'no-store' });
    if (!r.ok) throw new Error(r.status);
    const s = await r.json();
    RM.version = s.version;
    RM.doc = s.text ? JSON.parse(s.text) : null;
    RM.ok = true;
  } catch (e) {
    RM.ok = false;
  }
  if (!RM.doc || !Array.isArray(RM.doc.versions)) {
    RM.doc = { versions: [{ id: rmId('v'), name: '0.4', items: [] }, { id: rmId('v'), name: '0.5', items: [] }] };
  }
  if (view === 'changelog') renderChangelog();
}

/** save the whole roadmap now, or soon (after she stops typing) */
function rmSave(soon) {
  clearTimeout(RM.timer);
  RM.status = 'Saving';
  rmShowStatus();
  RM.timer = setTimeout(rmPut, soon ? RM_IDLE_MS : 0);
}

async function rmPut() {
  RM.timer = null;
  try {
    const r = await fetch('_roadmap', {
      method: 'PUT', headers: { 'X-Maps-Run': '1', 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: JSON.stringify(RM.doc, null, 2) + String.fromCharCode(10), version: RM.version }),
    });
    if (r.status === 409) {
      const s = await r.json();
      RM.version = s.version;
      RM.doc = JSON.parse(s.text);
      RM.status = 'Changed in another tab, so this shows that one; redo the last change';
      for (const k of Object.keys(drafts)) if (k.startsWith('rm:')) delete drafts[k];
      if (view === 'changelog') renderChangelog();
      return;
    }
    if (!r.ok) throw new Error(r.status);
    RM.version = (await r.json()).version;
    RM.status = 'Saved';
  } catch (e) {
    RM.status = 'Not saved: server not reachable';
  }
  rmShowStatus();
}

function rmShowStatus() {
  const s = document.querySelector('#changelog .rm-state');
  if (s) s.textContent = RM.status;
}

/** where an item is: [version, index] */
function rmFind(id) {
  for (const v of RM.doc.versions) {
    const i = v.items.findIndex((x) => x.id === id);
    if (i >= 0) return [v, i];
  }
  return [null, -1];
}

/** the next version's name: one more in the last part of the last one ("0.5" after "0.4") */
function rmNextName() {
  const last = RM.doc.versions[RM.doc.versions.length - 1];
  const m = last && /^(.*?)(\d+)$/.exec(last.name.trim());
  return m ? m[1] + (Number(m[2]) + 1) : '0.4';
}

function rmText(key, value, onSave, cls) {
  const t = el('textarea', {
    class: `input ${cls}`, rows: 1, spellcheck: 'true', 'data-key': key,
    oninput: (e) => { drafts[key] = e.target.value; clGrow(e.target); onSave(e.target.value); rmSave(true); },
    onblur: () => { delete drafts[key]; if (RM.timer) { clearTimeout(RM.timer); rmPut(); } },
  });
  t.value = drafts[key] !== undefined ? drafts[key] : value;
  return t;
}

/** the index the dragged item would drop at in this item list, from the pointer's height */
function rmDropAt(list, y) {
  const cards = [...list.querySelectorAll(':scope > .rm-card:not(.dragging)')];
  const i = cards.findIndex((c) => { const b = c.getBoundingClientRect(); return y < b.top + b.height / 2; });
  return [cards, i < 0 ? cards.length : i];
}

function rmClearMarks() {
  for (const m of document.querySelectorAll('#changelog .rm-drop-before, #changelog .rm-drop-end')) m.classList.remove('rm-drop-before', 'rm-drop-end');
}

function rmCard(v, it) {
  const card = el('div', { class: 'rm-card', 'data-rm': it.id },
    el('span', { class: 'rm-grip', draggable: 'true', title: 'Drag to move',
      ondragstart: (e) => {
        RM.drag = it.id;
        e.dataTransfer.effectAllowed = 'move';
        e.dataTransfer.setData('text/plain', it.id);
        e.dataTransfer.setDragImage(card, 12, 12);
        requestAnimationFrame(() => card.classList.add('dragging'));
      },
      ondragend: () => { RM.drag = null; card.classList.remove('dragging'); rmClearMarks(); } }, '⠿'),
    rmText(`rm:i:${it.id}`, it.text, (val) => { it.text = val; }, 'rm-text'),
    el('button', { class: 'icon-btn rm-x', type: 'button', title: 'Delete this item', 'aria-label': 'Delete this item',
      onclick: () => { v.items = v.items.filter((x) => x !== it); rmSave(); renderChangelog(); } }, '×'));
  return card;
}

function rmColumn(v) {
  const list = el('div', { class: 'rm-items',
    ondragover: (e) => {
      if (!RM.drag) return;
      e.preventDefault();
      rmClearMarks();
      const [cards, i] = rmDropAt(list, e.clientY);
      if (cards[i]) cards[i].classList.add('rm-drop-before'); else list.classList.add('rm-drop-end');
    },
    ondragleave: (e) => { if (!list.contains(e.relatedTarget)) rmClearMarks(); },
    ondrop: (e) => {
      e.preventDefault();
      const id = RM.drag;
      rmClearMarks();
      if (!id) return;
      const [, i] = rmDropAt(list, e.clientY);
      const [from, at] = rmFind(id);
      if (!from) return;
      const [it] = from.items.splice(at, 1);
      v.items.splice(i, 0, it);
      RM.drag = null;
      rmSave();
      renderChangelog();
    } },
  ...v.items.map((it) => rmCard(v, it)));
  const key = `rm:add:${v.id}`;
  const add = el('input', { class: 'input rm-add', type: 'text', placeholder: 'Add an item', 'data-key': key,
    oninput: (e) => { drafts[key] = e.target.value; },
    onkeydown: (e) => {
      if (e.key !== 'Enter' || !e.target.value.trim()) return;
      v.items.push({ id: rmId('r'), text: e.target.value.trim() });
      delete drafts[key];
      rmSave();
      renderChangelog();
    } });
  add.value = drafts[key] || '';
  return el('div', { class: 'rm-col', 'data-version': v.id },
    el('div', { class: 'rm-col-head' },
      rmText(`rm:v:${v.id}`, v.name, (val) => { v.name = val; }, 'rm-name'),
      el('button', { class: 'icon-btn rm-x', type: 'button', title: 'Delete this version', 'aria-label': 'Delete this version',
        onclick: () => {
          if (v.items.length && !confirm(`Delete ${v.name} and its ${v.items.length} items?`)) return;
          RM.doc.versions = RM.doc.versions.filter((x) => x !== v);
          rmSave();
          renderChangelog();
        } }, '×')),
    list, add);
}

function drawRoadmap() {
  if (!RM.doc) return el('p', { class: 'meta' }, 'Loading the roadmap');
  return el('div', { class: 'rm' },
    el('div', { class: 'cl-head' },
      el('h2', { class: 'section' }, 'Roadmap', el('span', { class: 'n' }, ' not shown in the game')),
      el('span', { class: 'rm-state meta' }, RM.ok ? RM.status : 'The roadmap can\'t be read until serve.py is restarted'),
      el('button', { class: 'btn', type: 'button', onclick: () => {
        RM.doc.versions.push({ id: rmId('v'), name: rmNextName(), items: [] });
        rmSave();
        renderChangelog();
        const cols = document.querySelector('#changelog .rm-cols');
        if (cols) cols.scrollLeft = cols.scrollWidth;
      } }, 'Add version')),
    el('div', { class: 'rm-cols' }, ...RM.doc.versions.map(rmColumn)));
}
