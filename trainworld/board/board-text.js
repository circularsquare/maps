// Links, images, notes and markdown for the board (split from board.js, T-5586). Plain script on board.js globals.
// ---------- player requests ----------

const KIND = { feature: 'Feature', error: 'Bug', feedback: 'Feedback', language: 'Language' };
const STATE = { accepted: 'Accepted', merged: 'Merged', dismissed: 'Dismissed' };
const SOURCES = ['Discord', 'Twitter', 'Other'];

function groupTitle(gid) {
  const g = REQ && REQ.groups.find((x) => x.id === gid);
  return g ? g.title : gid;
}

function hashNow() {
  if (view === 'track') return '#track';
  if (panel && panel.kind === 'line' && panel.task) return `#task/${panel.task}`;
  if (panel && panel.kind === 'closed') return `#task/${panel.id}`;
  if (panel && panel.kind === 'notes') return `#notes/${panel.name}`;
  if (view === 'changelog') return '#changelog';
  if (view === 'requests') return lastGroup ? `#requests/${lastGroup}` : '#requests';
  if (panel && panel.kind === 'line') return `#${panel.slug}`;
  return '';
}

/** push: a jump Back should undo (a link to a task or notes); otherwise the hash is just kept current */
function setHash(push) {
  const h = hashNow();
  if (h === location.hash || (!h && !location.hash)) return;
  const url = h || location.pathname + location.search;
  if (push) history.pushState(null, '', url); else history.replaceState(history.state, '', url);
}

function applyHash() {
  const hash = decodeURIComponent(location.hash.slice(1));
  panel = null;
  view = 'board';
  if (hash === 'track') view = 'track';
  else if (hash === 'changelog') {
    view = 'changelog';
    loadChangelog();
    loadRoadmap();
  } else if (hash === 'requests' || hash.startsWith('requests/')) {
    view = 'requests';
    const g = hash.split('/')[1];
    if (g) { expanded.add(g); lastGroup = g; }
  } else if (hash.startsWith('task/')) {
    const id = hash.slice(5);
    if (DATA && DATA.tasks[id]) { panel = { kind: 'line', slug: DATA.tasks[id].line, task: id }; flash(id); }
    else panel = { kind: 'closed', id };
  } else if (hash.startsWith('notes/')) panel = { kind: 'notes', name: hash.slice(6) };
  else if (hash) panel = { kind: 'line', slug: hash };
  if (panel && panel.kind === 'closed') loadArchive();
}

// ---------- links to tasks and notes, and the notes view ----------

// T-1840, T 1840, T1840 (and T-1840's); notes paths and /twnotes/ URLs as tasks and messages cite them
const LINK_RE = /((?:https?:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?|\.\.)?\/twnotes\/(?:[\w.-]+\/)*[\w.-]+\.md(?:#[\w-]+)?|(?:trainworld\/)?notes\/(?:archive\/[\w-]+\/)?(?:[\w.-]+?\.md|T-\d+\/))|\bT[- ]?(\d{2,5})(?!\d)/g;

function knownTask(id) {
  return !!(DATA && (DATA.tasks[id] || ARCHIVED.has(parseInt(id.slice(2), 10))));
}

// An image path in any text the board shows becomes a thumbnail (served from maps/artifacts by serve.py's /_img).
// "artifacts/..." (also ../artifacts, maps/artifacts, C:\...\artifacts\) is exact; a bare or relative name ("b.png" after
// "artifacts/trainworld/t1191/a.png") is tried in the folder of the last exact one, and stays text if nothing is there.
const IMG_RE = /(?<![\w*.\/\\-])((?:[\w.:-]+[\\/])*?artifacts[\\/])?([\w][\w.-]*(?:[\\/][\w.-]+)*\.(?:png|jpe?g|webp))(?![\w\/\\])/gi;
let imgDir = 'trainworld/';  // where a bare image name is looked for: the folder of the last exact path seen
const DIR_RE = /(?<![\w*.\/\\-])(?:[\w.:-]+[\\/])*?artifacts[\\/]((?:[\w][\w.-]*[\\/])*)(?![\w.-])/gi;
function images(text) {
  const out = [];
  let at = 0;
  // a bare folder path ("artifacts/trainworld/t2625/") sets the folder for the bare names after it
  const dirs = [...text.matchAll(DIR_RE)].map((d) => ({ end: d.index + d[0].length, dir: d[1].replace(/\\/g, '/') }));
  let di = 0;
  for (const m of text.matchAll(IMG_RE)) {
    while (di < dirs.length && dirs[di].end <= m.index) imgDir = dirs[di++].dir;
    const rest = m[2].replace(/\\/g, '/');
    let src;
    if (m[1]) {
      src = rest;
      imgDir = rest.includes('/') ? rest.slice(0, rest.lastIndexOf('/') + 1) : '';
    } else src = imgDir + rest;
    if (m.index > at) out.push(text.slice(at, m.index));
    out.push(thumb(src, m[0]));
    at = m.index + m[0].length;
  }
  while (di < dirs.length) imgDir = dirs[di++].dir;
  if (!out.length) return null;
  if (at < text.length) out.push(text.slice(at));
  return out;
}
// Ctrl+V of a clipboard image into any board textarea: saved by serve.py's /_paste, its path typed in at the caret
document.addEventListener('paste', async (e) => {
  const area = e.target;
  if (!(area instanceof HTMLTextAreaElement) || area.readOnly) return;
  const file = [...(e.clipboardData ? e.clipboardData.items : [])].find((i) => i.kind === 'file' && /^image\/(png|jpeg|webp)$/.test(i.type));
  if (!file) return;
  e.preventDefault();
  const blob = file.getAsFile();
  const note = el('span', { class: 'meta paste-note' }, 'Adding image');
  area.after(note);
  const done = (msg, ms) => { note.textContent = msg; setTimeout(() => note.remove(), ms); };
  try {
    const r = await fetch('_paste', { method: 'POST', headers: { 'X-Maps-Run': '1', 'Content-Type': blob.type }, body: blob });
    if (!r.ok) throw new Error(r.status === 413 ? 'too big (10 MB)' : r.status);
    const { path } = await r.json();
    const at = area.selectionStart, end = area.selectionEnd, v = area.value;
    const pre = at && !/\s$/.test(v.slice(0, at)) ? '\n' : '';
    const ins = pre + path + '\n';
    area.value = v.slice(0, at) + ins + v.slice(end);
    area.selectionStart = area.selectionEnd = at + ins.length;
    area.dispatchEvent(new Event('input', { bubbles: true }));
    done('Image added', 2000);
  } catch (err) {
    done(`Image not added: ${err.message || err}`, 5000);
  }
});
function imgUrl(src) { return '_img/' + src.split('/').map(encodeURIComponent).join('/'); }
/** the path as a link, and a small picture of it at the end of its paragraph (list item, cell, field); both open it
 * large. If the file isn't there, the plain text comes back and no picture shows. */
function thumb(src, text) {
  const open = (e) => { e.stopPropagation(); showImage(src); };
  const link = el('button', { class: 'link img-link', type: 'button', title: `artifacts/${src}`, onclick: open }, text);
  const img = el('img', { src: imgUrl(src), alt: text, loading: 'lazy' });
  const pic = el('button', { class: 'thumb', type: 'button', title: `artifacts/${src}`, onclick: open }, img);
  img.addEventListener('error', () => { pic.remove(); if (link.isConnected || link.parentNode) link.replaceWith(document.createTextNode(text)); });
  // once the surrounding text is built, the picture joins its block's strip
  queueMicrotask(() => {
    const block = link.parentNode && link.parentElement.closest('p, li, td, th, .val, .text, .title, .rtext, .gsummary, .notes, div');
    if (!block) return;
    let strip = [...block.children].find((c) => c.classList.contains('thumbs'));
    if (!strip) {
      strip = el('span', { class: 'thumbs' });
      const sub = block.tagName === 'LI' ? [...block.children].find((c) => c.tagName === 'UL' || c.tagName === 'OL') : null;
      block.insertBefore(strip, sub || null);
    }
    if (!img.complete || img.naturalWidth) strip.append(pic);
  });
  return link;
}
function showImage(src) {
  const close = () => { box.remove(); document.removeEventListener('keydown', onKey); };
  const onKey = (e) => { if (e.key === 'Escape') close(); };
  const box = el('div', { class: 'lightbox', onclick: close },
    el('img', { src: imgUrl(src), alt: src }),
    el('div', { class: 'lb-cap' }, `artifacts/${src}`));
  document.addEventListener('keydown', onKey);
  document.body.append(box);
}

/** text with task ids and notes paths as links and image paths as thumbnails; anything that resolves to nothing stays plain */
function rich(text) {
  const s = String(text == null ? '' : text);
  if (!DATA) return s;
  const parts = images(s);
  if (parts) return parts.flatMap((p) => (typeof p === 'string' ? richLinks(p) : [p]));
  return richLinks(s);
}
function richLinks(s) {
  const out = [];
  let at = 0;
  for (const m of s.matchAll(LINK_RE)) {
    let node = null;
    if (m[1]) {
      const name = notesName(m[1]);
      if (name) node = el('button', { class: 'link', type: 'button', onclick: () => goNotes(name) }, m[1]);
    } else {
      const id = `T-${parseInt(m[2], 10)}`;
      if (knownTask(id)) node = el('button', { class: 'link', type: 'button', onclick: () => goTask(id) }, m[0]);
    }
    if (!node) continue;
    if (m.index > at) out.push(s.slice(at, m.index));
    out.push(node);
    at = m.index + m[0].length;
  }
  if (at < s.length) out.push(s.slice(at));
  return out;
}

function safeNotesRel(rel) {
  const clean = String(rel || '').replace(/\\/g, '/').replace(/^\/+/, '');
  if (!clean) return null;
  const trimmed = clean.endsWith('/') ? clean.slice(0, -1) : clean;
  if (!trimmed) return null;
  const parts = trimmed.split('/');
  if (parts.some((p) => !p || p === '.' || p === '..')) return null;
  return clean;
}

/** "notes/archive/t1000-1499/T-1114.md", "http://localhost:8800/twnotes/foo.md", or "T-3390.md" -> its key in the notes index (or live relative .md path), or null */
function notesName(path) {
  const idx = (DATA && DATA.notes_index) || {};
  const raw = String(path || '').trim().replace(/[?#].*$/, '');
  if (!raw) return null;
  let explicit = null;
  const tw = raw.match(/^(?:https?:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?|\.\.)?\/?twnotes\/(.+)$/i);
  if (tw) {
    try { explicit = decodeURIComponent(tw[1]); } catch (e) { explicit = tw[1]; }
  } else {
    const nt = raw.match(/^(?:file:\/\/\/.*\/)?(?:trainworld\/)?\.?\/?notes\/(.+)$/i);
    if (nt) {
      try { explicit = decodeURIComponent(nt[1]); } catch (e) { explicit = nt[1]; }
    }
  }
  if (explicit) {
    const rel = safeNotesRel(explicit);
    if (!rel) return null;
    const base = rel.endsWith('/') ? rel.split('/').slice(-2).join('/') : rel.split('/').pop();
    if (idx[base]) return base;
    if (/\.md$/i.test(rel)) return rel;
    return null;
  }
  if (/^[a-z][a-z0-9+.-]*:/i.test(raw)) return null;
  const p = raw.replace(/^\.?\/?/, '');
  const base = p.endsWith('/') ? p.split('/').slice(-2).join('/') : p.split('/').pop();
  return idx[base] ? base : null;
}

function flash(id) {
  flashTask = id;
  flashUntil = Date.now() + 1800;
}

function goTask(id) {
  saveScroll();
  if (DATA.tasks[id]) {
    view = taskView();
    panel = { kind: 'line', slug: DATA.tasks[id].line, task: id };
    confirm = null;
    flash(id);
    setHash(true);
    render();
    const row = $(`#panel [data-task="${id}"]`);
    if (row) row.scrollIntoView({ block: 'center' });
  } else {
    panel = { kind: 'closed', id };
    setHash(true);
    loadArchive();
    render();
    $('#panel').scrollTop = 0;
  }
}

function goNotes(name) {
  saveScroll();
  panel = { kind: 'notes', name };
  setHash(true);
  render();
  $('#panel').scrollTop = 0;
}

let archiveLoading = null;

async function loadArchive() {
  if (ARCHIVE) return;
  if (archiveLoading) return archiveLoading;
  const p = (async () => {
    try {
      const r = await fetch(`archive.json?t=${Date.now()}`, { cache: 'no-store' });
      if (archiveLoading === p) ARCHIVE = r.ok ? await r.json() : {};
    } catch (e) {
      if (archiveLoading === p) ARCHIVE = {};
    }
    if (archiveLoading !== p) return;
    archiveLoading = null;
    renderPanel();
    if (view === 'board' && query()) renderDoneHits();
  })();
  archiveLoading = p;
  return p;
}

function closedPanel(id) {
  const k = [head(id)];
  if (!ARCHIVE) return k.concat(el('p', { class: 'meta' }, 'Loading'));
  const a = ARCHIVE[id];
  if (!a) return k.concat(el('p', { class: 'meta' }, 'Not in the task files'));
  const line = archiveLine(a);
  return k.concat(
    el('div', { class: 'meta' }, `Closed, in ${a.file}`, line ? ' · ' : null,
      line ? el('button', { class: 'link', type: 'button', onclick: () => openPanel({ kind: 'line', slug: line.slug }) }, line.name) : null),
    el('div', { class: 'task-row closed', style: colour('done') }, el('div', { class: 'text' }, rich(stripTags(a.text)))),
    a.notes ? el('h3', {}, 'Notes') : null,
    a.notes ? notesBlock(a.notes, id) : null);
}

function notesPanel(name) {
  const title = name === TRACK_REWORK_NOTE ? 'Track rework status' : name;
  const c = NOTES_CACHE[name];
  const busy = !!(c && (c.state === 'loading' || c.reloading));
  const hdr = el('div', { class: 'head' },
    el('h2', {}, title),
    el('div', { class: 'head-actions' },
      el('button', { class: 'close', type: 'button', disabled: busy, onclick: () => reloadNotes(name) }, busy ? 'Reloading...' : 'Reload'),
      el('button', { class: 'close', type: 'button', onclick: () => openPanel(null) }, 'Close')));
  return [hdr, notesBlock(name, null)];
}

/** the notes file, rendered; a file several tasks share (someday.md) shows only this task's part, with the rest a click away */
function notesBlock(name, taskId) {
  const c = NOTES_CACHE[name];
  if (!c) { loadNotes(name); return el('div', { class: 'notes meta' }, 'Loading notes'); }
  if (c.state === 'loading') return el('div', { class: 'notes meta' }, 'Loading notes');
  if (c.state === 'missing') return el('div', { class: 'notes meta' }, 'Notes file not found');
  let text = c.text;
  let part = false;
  const shared = taskId && !name.startsWith(taskId + '.') && !name.startsWith(taskId + '-') && !name.startsWith(taskId + '/');
  if (shared) {
    const mine = excerpt(text, taskId);
    if (mine) { text = mine; part = true; }
  }
  const srcParts = taskId
    ? [part ? `From ${name} · ` : `${name} · `,
      el('button', { class: 'link', type: 'button', onclick: () => goNotes(name) }, part ? 'Show the whole file' : 'Open on its own')]
    : [`notes/${name}`, c.loadedAt ? ` · Loaded ${clock(new Date(c.loadedAt).toISOString())}` : null];
  return el('div', { class: 'notes' },
    el('div', { class: 'notes-src' }, ...srcParts),
    md(text));
}

/** the list item or section about one task in a shared notes file, else null */
function excerpt(text, id) {
  const lines = text.split('\n');
  const rx = new RegExp(`^(\\s*[-*]\\s+|#+\\s+)${id}\\b`);
  const i = lines.findIndex((l) => rx.test(l));
  if (i < 0) return null;
  const headLevel = (lines[i].match(/^(#+)\s/) || [])[1];
  const out = [lines[i]];
  for (let j = i + 1; j < lines.length; j++) {
    const l = lines[j];
    if (headLevel ? new RegExp(`^#{1,${headLevel.length}}\\s`).test(l) : (/^\s*[-*]\s+T-\d+/.test(l) || /^#+\s/.test(l) || (!l.trim() && !/^\s+\S/.test(lines[j + 1] || '')))) break;
    out.push(l);
  }
  return out.join('\n');
}

async function reloadNotes(name) {
  const c = NOTES_CACHE[name];
  if (c && c.state === 'ok') {
    c.reloading = true;
    renderPanel();
    await loadNotes(name, true);
  } else {
    await loadNotes(name, false);
  }
}

/** quiet: a refresh that keeps showing the old text, and redraws only if the file changed (a redraw must not move her scroll) */
async function loadNotes(name, quiet) {
  const old = NOTES_CACHE[name];
  const wasReloading = !!(old && old.reloading);
  if (!quiet) NOTES_CACHE[name] = { state: 'loading' };
  const entry = ((DATA && DATA.notes_index) || {})[name];
  const rel = !entry && /\.md$/i.test(name) ? safeNotesRel(name) : null;
  const paths = Array.isArray(entry) ? entry : entry ? [entry] : rel ? [rel] : [];
  try {
    const texts = [];
    for (const p of paths) {
      const r = await fetch(`../twnotes/${p.split('/').map(encodeURIComponent).join('/')}`, { cache: 'no-store' });
      if (!r.ok) throw new Error(r.status);
      const t = await r.text();
      texts.push(paths.length > 1 ? `# ${p.split('/').pop()}\n\n${t}` : t);
    }
    NOTES_CACHE[name] = paths.length ? { state: 'ok', text: texts.join('\n\n'), loadedAt: Date.now() } : { state: 'missing' };
  } catch (e) {
    NOTES_CACHE[name] = quiet && old ? { ...old, reloading: false } : { state: 'missing' };
  }
  if (quiet && old && !wasReloading && old.state === NOTES_CACHE[name].state && old.text === NOTES_CACHE[name].text) return;
  if (view === 'requests') renderRequests();
  renderPanel();
}

// A small markdown reader for the notes: headings, lists, tables, quotes, code, bold, links. It builds DOM nodes
// (never HTML strings), so nothing in a note can run as markup.
function md(src) {
  imgDir = 'trainworld/';
  const lines = src.replace(/\r/g, '').split('\n');
  const out = [];
  let i = 0;
  const isBlockStart = (l) => /^\s*```/.test(l) || /^#{1,6}\s/.test(l) || /^\s*([-*+]|\d+[.)])\s+/.test(l) || /^\s*>/.test(l) || /^\s*\|/.test(l);
  while (i < lines.length) {
    const l = lines[i];
    if (!l.trim()) { i++; continue; }
    if (/^\s*```/.test(l)) {
      const code = [];
      for (i++; i < lines.length && !/^\s*```/.test(lines[i]); i++) code.push(lines[i]);
      i++;
      out.push(el('pre', {}, el('code', {}, code.join('\n'))));
      continue;
    }
    const h = l.match(/^(#{1,6})\s+(.*)$/);
    if (h) { out.push(el('div', { class: `md-h md-h${Math.min(h[1].length, 3)}` }, inline(h[2]))); i++; continue; }
    if (/^\s*(-{3,}|\*{3,}|_{3,})\s*$/.test(l)) { out.push(el('hr')); i++; continue; }
    if (/^\s*\|/.test(l) && i + 1 < lines.length && /^\s*\|?\s*:?-{2,}/.test(lines[i + 1])) {
      const cells = (row) => row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
      const head = cells(l);
      const body = [];
      for (i += 2; i < lines.length && /^\s*\|/.test(lines[i]); i++) body.push(cells(lines[i]));
      const table = el('table', {},
        el('thead', {}, el('tr', {}, head.map((c) => el('th', { class: c.length <= 24 ? 'short' : null }, inline(c))))),
        el('tbody', {}, body.map((r) => el('tr', {}, r.map((c) => el('td', { class: c.length <= 24 ? 'short' : null }, inline(c)))))));
      resizable(table);
      out.push(el('div', { class: 'md-table' }, table));
      continue;
    }
    if (/^\s*>/.test(l)) {
      const q = [];
      for (; i < lines.length && /^\s*>/.test(lines[i]); i++) q.push(lines[i].replace(/^\s*>\s?/, ''));
      const callout = q.length ? q[0].match(/^\[!(NOTE|TIP|IMPORTANT|WARNING|CAUTION)\]\s*$/i) : null;
      if (callout) {
        const tag = callout[1].toUpperCase();
        out.push(el('blockquote', { class: `md-callout md-callout-${tag.toLowerCase()}` },
          el('div', { class: 'md-callout-tag' }, tag),
          md(q.slice(1).join('\n'))));
      } else {
        out.push(el('blockquote', {}, md(q.join('\n'))));
      }
      continue;
    }
    if (/^\s*([-*+]|\d+[.)])\s+/.test(l)) {
      const stack = [];
      let last = null;
      for (; i < lines.length; i++) {
        const x = lines[i];
        const m = x.match(/^(\s*)([-*+]|\d+[.)])\s+(.*)$/);
        if (m) {
          const ind = m[1].replace(/\t/g, '    ').length;
          const ordered = /\d/.test(m[2]);
          while (stack.length && stack[stack.length - 1].ind > ind) stack.pop();
          if (!stack.length || ind > stack[stack.length - 1].ind) {
            const list = el(ordered ? 'ol' : 'ul');
            if (stack.length && last) last.append(list); else out.push(list);
            stack.push({ ind, list });
          }
          last = el('li', {}, inline(m[3]));
          stack[stack.length - 1].list.append(last);
        } else if (x.trim() && /^\s+\S/.test(x) && last) {
          last.append(' ', ...inline(x.trim()));
        } else if (!x.trim() && /^\s*([-*+]|\d+[.)])\s+|^\s{2,}\S/.test(lines[i + 1] || '')) {
          continue;
        } else break;
      }
      continue;
    }
    const para = [];
    for (; i < lines.length && lines[i].trim() && !(para.length && isBlockStart(lines[i])); i++) para.push(lines[i]);
    const nodes = [];
    para.forEach((ln, idx) => {
      if (idx > 0) nodes.push(/  $/.test(para[idx - 1]) ? el('br') : ' ');
      nodes.push(...inline(ln.trim()));
    });
    out.push(el('p', {}, nodes));
  }
  return out;
}

/** a drag handle on the right edge of every header cell; the first drag fixes all the widths where they are */
function resizable(table) {
  const ths = [...table.tHead.rows[0].cells];
  ths.forEach((th, i) => {
    const grip = el('span', { class: 'col-grip' });
    grip.addEventListener('pointerdown', (e) => {
      e.preventDefault();
      e.stopPropagation();
      if (!table.classList.contains('fixed')) {
        const w = ths.map((x) => x.offsetWidth);
        ths.forEach((x, j) => { x.style.width = `${w[j]}px`; });
        table.style.width = `${w.reduce((a, b) => a + b, 0)}px`;
        table.classList.add('fixed');
      }
      const x0 = e.clientX;
      const w0 = th.offsetWidth;
      const t0 = table.offsetWidth;
      grip.setPointerCapture(e.pointerId);
      const move = (ev) => {
        const w = Math.max(36, w0 + ev.clientX - x0);
        th.style.width = `${w}px`;
        table.style.width = `${t0 + w - w0}px`;
      };
      const up = () => {
        grip.removeEventListener('pointermove', move);
        grip.removeEventListener('pointerup', up);
      };
      grip.addEventListener('pointermove', move);
      grip.addEventListener('pointerup', up);
    });
    th.append(grip);
  });
}

const INLINE_RE = /(`[^`]+`)|(\*\*[^*]+\*\*)|(\[[^\]]+\]\([^)\s]+\))|(\*[^*\s][^*]*\*)/g;

function inline(text) {
  const out = [];
  let at = 0;
  for (const m of text.matchAll(INLINE_RE)) {
    if (m.index > at) out.push(...rich(text.slice(at, m.index)));
    const t = m[0];
    if (m[1]) {
      const code = t.slice(1, -1);
      const pic = images(code);
      if (pic && pic.length === 1) {
        out.push(pic[0]);
      } else if (/^T-\d{2,5}$/.test(code) && knownTask(code)) {
        out.push(el('code', {}, el('button', { class: 'link', type: 'button', onclick: () => goTask(code) }, code)));
      } else if (/^(?:(?:https?:\/\/(?:localhost|127\.0\.0\.1)(?::\d+)?|\.\.)?\/?twnotes\/|(?:trainworld\/)?notes\/)/i.test(code) && notesName(code)) {
        const name = notesName(code);
        out.push(el('code', {}, el('button', { class: 'link', type: 'button', onclick: () => goNotes(name) }, code)));
      } else {
        out.push(el('code', {}, code));
      }
    }
    else if (m[2]) out.push(el('b', {}, inline(t.slice(2, -2))));
    else if (m[4]) out.push(el('i', {}, inline(t.slice(1, -1))));
    else {
      const [, label, url] = t.match(/^\[([^\]]+)\]\(([^)\s]+)\)$/);
      const pic = /^https?:/i.test(url) ? null : images(url);
      const note = notesName(url);
      if (pic && pic.length === 1) {
        const prev = out[out.length - 1];
        if (typeof prev === 'string' && prev.endsWith('!')) out[out.length - 1] = prev.slice(0, -1);   // ![alt](x.png)
        out.push(pic[0]);
      } else if (note) {
        out.push(el('button', { class: 'link', type: 'button', onclick: () => goNotes(note) }, label));
      } else if (/^https?:\/\//i.test(url)) {
        out.push(el('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, label));
      } else {
        out.push(...rich(label));
      }
    }
    at = m.index + t.length;
  }
  if (at < text.length) out.push(...rich(text.slice(at)));
  return out;
}
