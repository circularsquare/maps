VERDICT: simplest

1. Making `LoadingScreen` a native modal `<dialog>` through `useModalDialog` ([Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L35-L46)) reuses the same top-layer stack every window already uses, avoids maintaining a list of open-window signals to close, and preserves typed text across graphics recovery.
   rule: When the game cannot go on (such as lost graphics), its message opens above any open window, blocks input behind it, and lets you open Submit feedback above it without losing what you typed; if graphics return, the message closes and your open windows remain; exceptions: while the page is still starting (`.opening`), the box sits inline under the logo with no window behind it (keep — otherwise the startup logo layout breaks).

2. edit time ok
   Only UI modal/key handling, CSS, and the graphics-loss diagnostic line are touched; nothing in sim, track, or edit paths changes.

3. derived state: none
   Stacking order is owned by the browser's top layer, and open window classes are read directly from open `<dialog>` elements in the DOM at loss time ([diagnostics.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/diagnostics.ts#L32-L41)).

4. visible: as asked; controls: none new
   No new UI controls or player-facing text are added; existing `FeedbackOpen` and `FeedbackButton` ([FeedbackPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/FeedbackPanel.tsx#L120-L135)) keep their look and raise the form when already open.

5. limits: ok
   No fixed speed/memory stop rules, no removed penalties or refusals, and no track rule rows.

6. gaps: five concrete fixes needed before launching the builder (the remaining checks — worker allowlist in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L279-L305), budget row, 2-run stop, master expectation, and privacy — are all ok):
   - **Focus & Esc / game hotkeys (`e.stopPropagation()` missing):** Plan item 2 lets keys through `blockKeysOutside` whenever the target is inside `dialog:modal`, but [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L988-L1150) handles `Space`, tool keys, `Ctrl+Z`, and `Delete` on `window` bubble without checking `menuOrDialogOpen()`, relying on each `<dialog>` calling `e.stopPropagation()` ([Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L75), [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L83)). Add `e.stopPropagation()` to `LoadingScreen`'s `onKeyDown` (alongside `if (e.key === "Escape") e.preventDefault()`), or `Space` will unpause the clock and hotkeys will fire behind the box.
   - **Before page drawn (`.opening` transition) & no `<dialog>` support:**
     - `#page-loading.opening` ([LoadingScreen.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/LoadingScreen.tsx#L243-L248)) is a DOM class, not a signal. If an early error fires before `finishPageStart()` (e.g. while [StartMenu.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/StartMenu.tsx#L355-L361) awaits `listSaves()`), `LoadingScreen` mounts as non-modal `<dialog open>`, won't re-render when `finishPageStart()` removes `.opening`, and without `z-index: 101` gets covered by `.start-menu` (`z-index: 100`). Track `pageOpening` as a signal cleared in `finishPageStart()`, and close/clear `open` before calling `showModal()` when transitioning from `.opening` to modal (otherwise `el.open` is already true in [Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L40) and `showModal()` throws `InvalidStateError` on an already-open non-modal dialog).
     - Firefox 89–97 has both WebGL2 and WASM SIMD (passes [main.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/main.ts#L198-L210)) but lacks `HTMLDialogElement.prototype.showModal` (Firefox 98 / Safari 15.4). Guard `typeof el.showModal === "function"` in `useModalDialog` ([Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L40-L42)), falling back to setting/removing the `open` attribute.
   - **Viewport sizing & phones (CSS):** Native `dialog:modal` defaults to `width: fit-content; height: fit-content` even with `inset: 0; max-width: none; max-height: none`, and [style.css](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/style.css#L1-L100) has no global `box-sizing: border-box`. Give modal `.loading-screen` `width: 100%; height: 100%; box-sizing: border-box;` (resetting `width: auto; height: auto;` under `.opening .loading-screen`) so the 72% tinted backdrop fills the screen and scrolls cleanly on small/landscape phones.
   - **Recovery on `webglcontextrestored` (`onClose` guard):** `el.close()` in `useModalDialog`'s cleanup ([Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L42)) fires `close` asynchronously after unmount when graphics return ([loading.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/loading.ts#L315-L318)). `LoadingScreen`'s `onClose` reopen must check `failureScreenUp.peek() && el.isConnected && !pageOpening.peek()` (not a render-time `up`).
   - **Readers table & `runningLine` details:**
     - Readers table omits two `dialog:modal` callers: [HelpPanel.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/HelpPanel.tsx#L29) and [NameEdit.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/inspector/NameEdit.tsx#L66) (both becoming true with the box up is desirable).
     - In [diagnostics.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/diagnostics.ts#L32-L41), guard `typeof document === "undefined"` (matching line 24) and trim `el.className` (or join `el.classList`), since [Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L71) leaves a trailing space when `cls` is empty (`SavesPanel`, `WithFriends`). Note `querySelectorAll("dialog[open]")` is DOM order rather than open-time order.
     - Verified all 4 `<dialog>` elements ([Modal.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Modal.tsx#L71), [Community.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Community.tsx#L415), [Friends.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/Friends.tsx#L20), [ToolNotes.tsx](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/ToolNotes.tsx#L82)) and all 18 `<Modal>` callers: every class name is a hardcoded CSS literal, so nothing a player typed can ever enter the kept loss line, and [privacy.html](file:///C:/Users/anita/projects/maps/trainworld/app/public/privacy.html#L127) covers "what the game was doing then".

## Goals

No goal tags on `T-8775` ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L102-L104)).
goals: none further away

CHECK: PASS WITH FIXES
