// Page wiring and start; loads last.

// ---------- wiring ----------

try {
  const w = parseInt(localStorage.getItem('twboard.panelw'), 10);
  if (w >= 360) document.documentElement.style.setProperty('--panel-w', `${Math.min(w, window.innerWidth)}px`);
} catch (e) { /* storage blocked: the default width */ }
$('#grip').addEventListener('pointerdown', (e) => {
  e.preventDefault();
  const grip = $('#grip');
  grip.setPointerCapture(e.pointerId);
  const move = (ev) => {
    const w = Math.round(Math.max(360, Math.min(window.innerWidth - ev.clientX, window.innerWidth * 0.92)));
    document.documentElement.style.setProperty('--panel-w', `${w}px`);
  };
  const up = () => {
    grip.removeEventListener('pointermove', move);
    grip.removeEventListener('pointerup', up);
    const w = parseInt(document.documentElement.style.getPropertyValue('--panel-w'), 10);
    try { if (w) localStorage.setItem('twboard.panelw', String(w)); } catch (err) { /* not remembered */ }
  };
  grip.addEventListener('pointermove', move);
  grip.addEventListener('pointerup', up);
});
$('#search').addEventListener('input', () => render());
$('#v-board').addEventListener('click', () => showView('board'));
$('#v-requests').addEventListener('click', () => showView('requests'));
$('#v-changelog').addEventListener('click', () => showView('changelog'));
document.addEventListener('click', () => { if (CL.menu) { CL.menu = null; if (view === 'changelog') renderChangelog(); } });
$('#refresh').addEventListener('click', rebuild);
$('#track-rework').addEventListener('click', () => {
  if (panel && panel.kind === 'notes' && panel.name === TRACK_REWORK_NOTE) {
    openPanel(null);
    return;
  }
  openPanel({ kind: 'notes', name: TRACK_REWORK_NOTE });
  if (NOTES_CACHE[TRACK_REWORK_NOTE]) loadNotes(TRACK_REWORK_NOTE, true);
});
$('#msgs').addEventListener('click', () => openPanel(panel && panel.kind === 'messages' ? null : { kind: 'messages' }));
$('#pad').addEventListener('click', () => openPanel(panel && panel.kind === 'pad' ? null : { kind: 'pad' }));
$('#queued').addEventListener('click', () => openPanel({ kind: 'queue' }));
$('#send').addEventListener('click', () => post({ type: 'send-now' }));
window.addEventListener('pagehide', () => padFlush(true));
document.addEventListener('visibilitychange', () => { if (document.hidden) padFlush(true); });
document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && panel) openPanel(null);
  // Anita presses Ctrl+S out of habit; edits here save on their own, so the browser's Save as is never wanted.
  if ((e.ctrlKey || e.metaKey) && (e.key === 's' || e.key === 'S')) e.preventDefault();
});
new ResizeObserver(() => {
  document.documentElement.style.setProperty('--head', `${$('#top').offsetHeight}px`);
}).observe($('#top'));
window.addEventListener('popstate', (e) => {
  if (!DATA) return;
  applyHash();
  const st = e.state;
  if (st && Array.isArray(st.notes)) { notesOpen.clear(); st.notes.forEach((n) => notesOpen.add(n)); }
  const restored = !!(panel && st && typeof st.sc === 'number');
  if (restored) pendingScroll = { top: st.sc, until: Date.now() + 4000 };
  render();
  if (panel && panel.task && !restored) {
    const row = $(`#panel [data-task="${panel.task}"]`);
    if (row) row.scrollIntoView({ block: 'center' });
  }
});
setInterval(() => DATA && renderStrip(), 60000);
// the orchestrator marks actions handled as it applies them; then the files have changed too
setInterval(async () => {
  if (!DATA || document.hidden) return;
  if (view === 'changelog' && !CL.menu && !clDrag.id && !RM.drag && !Object.values(CL.timers).some(Boolean)) loadChangelog();
  if (view === 'changelog' && !RM.drag && !RM.timer && !Object.keys(drafts).some((k) => k.startsWith('rm:'))) loadRoadmap();
  const msgChanged = await fetchMessages();
  const was = new Set(INBOX.pending.map((a) => a.id));
  const padsWere = new Set(INBOX.pads.filter((p) => p.handled).map((p) => p.id));
  const repliesWere = new Set((INBOX.replies || []).filter((p) => p.handled).map((p) => p.id));
  const inboxChanged = await fetchInbox();
  if (!inboxChanged) {
    if (msgChanged) {
      renderTop();
      if (panel && panel.kind === 'messages') renderPanel();
    }
    if (Date.now() - lastRebuild >= AUTO_REBUILD_MS && !boardBusy()) rebuild();
    return;
  }
  const applied = [...was].some((id) => !withdrawn.has(id) && !INBOX.pending.some((a) => a.id === id))
    || INBOX.pads.some((p) => p.handled && !padsWere.has(p.id))
    || (INBOX.replies || []).some((p) => p.handled && !repliesWere.has(p.id));
  if (applied) rebuild();
  else if (Date.now() - lastRebuild >= AUTO_REBUILD_MS && !boardBusy()) rebuild();
  else render();
}, POLL_MS);
rebuild();
