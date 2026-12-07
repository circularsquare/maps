// Player requests view and the view switch.
function showView(v) {
  view = v;
  if (v !== 'board' && panel && panel.kind === 'line') panel = null;
  if (v === 'changelog') { loadChangelog(); loadRoadmap(); }
  setHash();
  render();
  window.scrollTo(0, 0);
}

function padStamp(iso) {
  const d = new Date(iso);
  if (isNaN(d)) return '';
  return d.toLocaleString([], { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
}

function safeLink(url) {
  return /^https?:\/\//i.test(url || '') ? el('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, url) : (url || null);
}

/** pasted items still waiting for a sort: queued ones, plus handled ones no group holds (not withdrawn) */
function unsortedPastes() {
  const inGroups = new Set(REQ ? REQ.groups.flatMap((g) => g.pasted || []) : []);
  return INBOX.pending.filter((a) => a.type === 'paste' && !inGroups.has(a.id));
}

function groupText(g) {
  const parts = [g.title, g.summary];
  for (const id of g.reports || []) { const r = REQ.reports[id]; if (r) parts.push(r.text, r.name); }
  for (const id of g.pasted || []) { const p = REQ.pastes[id]; if (p) parts.push(p.text); }
  return parts.join(' ').toLowerCase();
}

/** re-render a container without losing the field she is typing in */
function keepFocus(box, fn, anchorSel) {
  const a = document.activeElement;
  const key = a && box.contains(a) ? a.dataset.key : null;
  const caret = key && a.selectionStart != null ? [a.selectionStart, a.selectionEnd] : null;
  // T-3587: keep her place. The first element still on screen stays where it was, even if items came in above it
  const y = window.scrollY;
  let anchor = null;
  if (anchorSel) {
    const el0 = [...box.querySelectorAll(anchorSel)].find((e) => e.getBoundingClientRect().bottom > 0);
    if (el0) anchor = [el0.dataset.item, el0.getBoundingClientRect().top];
  }
  fn();
  const f = key ? box.querySelector(`[data-key="${CSS.escape(key)}"]`) : null;
  if (f) {
    f.focus({ preventScroll: true });
    if (caret) try { f.setSelectionRange(caret[0], caret[1]); } catch (e) { /* a select */ }
  }
  const now = anchor && box.querySelector(`[data-item="${CSS.escape(anchor[0])}"]`);
  window.scrollTo(0, now ? window.scrollY + now.getBoundingClientRect().top - anchor[1] : y);
}

function renderRequests() {
  keepFocus($('#requests'), drawRequests);
}

function drawRequests() {
  const box = $('#requests');
  const q = query();
  const kids = [pasteBox()];
  if (!REQ) {
    kids.push(el('p', { class: 'meta' }, 'No player requests yet'));
    box.replaceChildren(...kids);
    return;
  }
  const show = (g) => !q || groupText(g).includes(q);
  const open = REQ.groups.filter((g) => (g.state || 'open') === 'open' && show(g))
    .sort((a, b) => (b.count || 0) - (a.count || 0) || a.title.localeCompare(b.title));
  const decided = REQ.groups.filter((g) => (g.state || 'open') !== 'open' && show(g))
    .sort((a, b) => String(b.decided_at || '').localeCompare(String(a.decided_at || '')));

  const pastes = unsortedPastes().filter((p) => !q || p.text.toLowerCase().includes(q));
  const reports = (REQ.unsorted_reports || []).map((id) => REQ.reports[id]).filter((r) => r && (!q || r.text.toLowerCase().includes(q)));
  if (pastes.length || reports.length) {
    kids.push(el('h2', { class: 'section' }, 'Not sorted yet', el('span', { class: 'n' }, ` ${pastes.length + reports.length}`)));
    for (const p of pastes) {
      kids.push(el('div', { class: 'group unsorted' }, pasteItem(p),
        el('div', { class: 'rmeta' }, `Queued ${clock(p.at)} · `,
          el('button', { class: 'link', type: 'button', onclick: () => withdraw(p.id) }, 'Withdraw'))));
    }
    for (const r of reports) kids.push(el('div', { class: 'group unsorted' }, reportItem(r)));
  }
  kids.push(el('h2', { class: 'section' }, 'Open', el('span', { class: 'n' }, ` ${open.length}`)));
  for (const g of open) kids.push(groupCard(g, true));
  if (decided.length) {
    kids.push(el('h2', { class: 'section' }, 'Decided', el('span', { class: 'n' }, ` ${decided.length}`)));
    for (const g of decided) kids.push(groupCard(g, false));
  }
  box.replaceChildren(...kids);
}

function pasteBox() {
  const src = drafts['paste:source'] || 'Discord';
  return el('div', { class: 'paste' },
    el('h2', { class: 'section' }, 'Paste a report'),
    textBox('paste:text', 'A bug report or suggestion from Discord, Twitter or elsewhere', 3),
    el('div', { class: 'controls' },
      el('label', { class: 'field' }, el('span', {}, 'From'),
        (() => {
          const s = el('select', { class: 'small', 'data-key': 'paste:source', onchange: (e) => { drafts['paste:source'] = e.target.value; } },
            SOURCES.map((x) => el('option', { value: x }, x)));
          s.value = src;
          return s;
        })()),
      el('input', { class: 'input link-input', type: 'text', placeholder: 'Link (optional)', 'data-key': 'paste:link',
        value: drafts['paste:link'] || '', oninput: (e) => { drafts['paste:link'] = e.target.value; } }),
      el('button', { class: 'btn', type: 'button', disabled: !INBOX.ok, onclick: async () => {
        const link = (drafts['paste:link'] || '').trim();
        const action = { type: 'paste', source: drafts['paste:source'] || 'Discord' };
        if (link) action.link = link;
        await submit('paste:text', action);
        if (!drafts['paste:text']) delete drafts['paste:link'];
        render();
      } }, 'Add report')));
}

function reportItem(r) {
  const meta = [KIND[r.kind] || r.kind, padStamp(r.time), r.name, r.lang].filter(Boolean).join(' · ');
  return el('div', { class: 'report' },
    el('div', { class: 'rmeta' }, meta, r.pictures ? ` · ${r.pictures} ${r.pictures === 1 ? 'picture' : 'pictures'}` : ''),
    el('div', { class: 'rtext' }, rich(r.text || '')));
}

function pasteItem(p) {
  const link = safeLink(p.link);
  return el('div', { class: 'report' },
    el('div', { class: 'rmeta' }, [p.source || 'Other', padStamp(p.at)].join(' · '), link ? ' · ' : null, link),
    el('div', { class: 'rtext' }, rich(p.text || '')));
}

function matchInfo(g) {
  const m = g.match;
  if (!m || (!m.line && !m.task)) return el('span', {}, 'No line yet');
  const parts = [];
  if (m.line) parts.push(el('button', { class: 'link', type: 'button', onclick: () => openPanel({ kind: 'line', slug: m.line }) }, lineName(m.line)));
  if (m.task) {
    if (parts.length) parts.push(', ');
    parts.push(taskLink(m.task), DATA.tasks[m.task] ? '' : ' (closed)');
  }
  return el('span', {}, 'On the board: ', parts);
}

function groupCard(g, isOpen) {
  const pend = INBOX.pending.filter((a) => a.group === g.id);
  const shown = expanded.has(g.id);
  const n = g.count || (g.reports || []).length + (g.pasted || []).length;
  const reach = g.reach ? `${g.reach[0].toUpperCase()}${g.reach.slice(1)} players${g.reach_why ? `: ${g.reach_why}` : ''}` : '';
  const toggle = () => {
    if (shown) expanded.delete(g.id); else { expanded.add(g.id); lastGroup = g.id; }
    if (shown && lastGroup === g.id) lastGroup = null;
    setHash();
    renderRequests();
  };
  return el('div', { class: 'group' + (isOpen ? '' : ' decided'), 'data-group': g.id },
    el('div', { class: 'ghead' },
      el('button', { class: 'gtitle', type: 'button', onclick: toggle }, g.title),
      el('span', { class: 'gcount' }, isOpen ? `${n} ${n === 1 ? 'report' : 'reports'}`
        : `${STATE[g.state] || g.state}${g.decided_at ? ` ${day(String(g.decided_at).slice(0, 10))}` : ''}, ${n} ${n === 1 ? 'report' : 'reports'}`)),
    el('div', { class: 'gmeta' }, reach || null, reach ? ' · ' : null, matchInfo(g)),
    g.summary ? el('p', { class: 'gsummary' }, rich(g.summary)) : null,
    pend.length ? queuedList(pend) : null,
    el('div', { class: 'controls small' },
      isOpen && INBOX.ok ? [
        formButton(g, 'accept', 'Accept'), formButton(g, 'merge', 'Merge into'),
        formButton(g, 'dismiss', 'Dismiss'), formButton(g, 'comment', 'Comment'),
      ] : null,
      el('button', { class: 'link', type: 'button', onclick: toggle }, shown ? 'Hide reports' : 'Show reports')),
    groupForm && groupForm.gid === g.id ? groupFormBox(g) : null,
    shown ? el('div', { class: 'reports' },
      (g.reports || []).map((id) => REQ.reports[id]).filter(Boolean).map(reportItem),
      (g.pasted || []).map((id) => REQ.pastes[id] || INBOX.pending.find((a) => a.id === id)).filter(Boolean).map(pasteItem)) : null);
}

function formButton(g, kind, label) {
  const on = groupForm && groupForm.gid === g.id && groupForm.kind === kind;
  return el('button', { class: 'btn' + (on ? ' on' : ''), type: 'button', onclick: () => {
    groupForm = on ? null : { gid: g.id, kind };
    renderRequests();
  } }, label);
}

function groupFormBox(g) {
  const k = `group:${g.id}:${groupForm.kind}`;
  const m = g.match || {};
  const close = () => { groupForm = null; renderRequests(); };
  const why = el('input', { class: 'input', type: 'text', placeholder: 'Comment (optional)', 'data-key': `${k}:why`,
    value: drafts[`${k}:why`] || '', oninput: (e) => { drafts[`${k}:why`] = e.target.value; } });
  const send = async (action) => {
    const comment = textOf(`${k}:why`);
    if (await queue({ ...action, group: g.id, ...(comment ? { comment } : {}) })) {
      for (const key of Object.keys(drafts)) if (key.startsWith(k)) delete drafts[key];
      groupForm = null;
      render();
    }
  };
  const cancel = el('button', { class: 'btn plain', type: 'button', onclick: close }, 'Cancel');
  const pick = (key, fallback) => (drafts[`${k}:${key}`] != null ? drafts[`${k}:${key}`] : fallback);
  const sel = (key, options, value, rerender) => {
    const s = el('select', { class: 'small', 'data-key': `${k}:${key}`, onchange: (e) => { drafts[`${k}:${key}`] = e.target.value; if (rerender) renderRequests(); } },
      options.map((o) => (o.group ? el('optgroup', { label: o.group }, o.options.map((x) => el('option', { value: x.value }, x.label)))
        : el('option', { value: o.value }, o.label))));
    s.value = value;
    return s;
  };

  if (groupForm.kind === 'accept') {
    const matchLine = VIEW.find((l) => l.slug === m.line);
    const area = pick('area', matchLine ? matchLine.area : DATA.areas[0].slug);
    const linesHere = VIEW.filter((l) => l.area === area && l.slug !== 'not-sorted');
    const lineVal = pick('line', matchLine && matchLine.area === area ? matchLine.slug : 'new');
    const pri = pick('pri', 'P3');
    return el('div', { class: 'gform' },
      el('div', { class: 'controls' },
        el('label', { class: 'field' }, el('span', {}, 'Area'), sel('area', areaOptions(), area, true)),
        el('label', { class: 'field' }, el('span', {}, 'Line'),
          sel('line', [{ value: 'new', label: 'New line' }].concat(linesHere.map((l) => ({ value: l.slug, label: l.name }))), lineVal)),
        el('label', { class: 'field' }, el('span', {}, 'Priority'), tintPri(sel('pri', PRIS.map((p) => ({ value: p, label: p })), pri)))),
      el('div', { class: 'confirm' }, why,
        el('button', { class: 'btn', type: 'button', onclick: () => send({ type: 'accept', area: pick('area', area), line: pick('line', lineVal), priority: pick('pri', pri) }) }, 'Queue accept'),
        cancel));
  }
  if (groupForm.kind === 'merge') {
    const lineVal = pick('line', m.line || VIEW[0].slug);
    const task = el('input', { class: 'input task-input', type: 'text', placeholder: 'optional', 'data-key': `${k}:task`,
      value: pick('task', m.task || ''), oninput: (e) => { drafts[`${k}:task`] = e.target.value; } });
    return el('div', { class: 'gform' },
      el('div', { class: 'controls' },
        el('label', { class: 'field' }, el('span', {}, 'Line'), sel('line', lineOptions(), lineVal)),
        el('label', { class: 'field' }, el('span', {}, 'Task'), task)),
      el('div', { class: 'confirm' }, why,
        el('button', { class: 'btn', type: 'button', onclick: () => {
          const t = (pick('task', m.task || '') || '').trim().toUpperCase();
          send({ type: 'merge', line: pick('line', lineVal), ...(t ? { task: t } : {}) });
        } }, 'Queue merge'),
        cancel));
  }
  if (groupForm.kind === 'dismiss') {
    return el('div', { class: 'gform' }, el('div', { class: 'confirm' }, why,
      el('button', { class: 'btn', type: 'button', onclick: () => send({ type: 'dismiss' }) }, 'Queue dismiss'), cancel));
  }
  return el('div', { class: 'gform compose' },
    textBox(`${k}:text`, 'Comment on this request'),
    el('div', { class: 'controls' },
      el('button', { class: 'btn', type: 'button', onclick: async () => {
        const text = textOf(`${k}:text`);
        if (!text) return;
        await send({ type: 'comment', text });
      } }, 'Add comment'),
      cancel));
}
