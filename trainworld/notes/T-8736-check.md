VERDICT: simplest

1. **Model & rule**: A new `trainworld/desktop/` folder with plain `.cjs`/`.mjs` and its own `package.json` is the simplest shape: it keeps Electron (159 MB) and its main process out of `trainworld/app/` (whose `node_modules` is junction-linked across worktrees and whose Vite/TS config serves the website) and needs no build step.
   - rule: The downloadable app opens the same game in one window, serves requested game files from disk when present and otherwise from the web, and keeps saves in its own app-data folder; exceptions: none (accounts/Community/leaderboards stay hidden via existing [account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L103-L116) because `trainsworld` has no dot).
   - **Website build**: untouched by T-8736 (zero edits in `trainworld/app/`; `tw-files` is injected by `files.cjs` when serving `index.html`, [T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L117)).

2. `edit time ok`
   - T-8736 touches no simulation, demand, or `app/src/` code. The plan notes MapLibre's main-thread hop for non-http tile URLs ([T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L132)), which only activates after T-8739 and is checked against Chrome in the same run.

3. `derived state: none`
   - `files.cjs` resolves `app://trainsworld/net/<host>/<path>` directly from `<userData>/files/` or fetches from the web without caching web responses on disk ([T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L114-L116)).

4. `visible: as asked` · `controls: none new`
   - Website sees nothing. The app's unsaved-close prompt (`"This game isn't saved. Close anyway?"` / `"Close"` / `"Keep playing"`, [T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L113-L165)) is the native OS equivalent of the browser's `beforeunload` dialog, required because Electron silently refuses to close on `preventDefault()`.

5. `limits: ok`
   - No fixed speed or memory stop rules (compared with Chrome on the same build in the same run, [T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L127-L132)). 0 track rules or test limits changed.

6. `gaps: 4 fixes needed before launch (save loss on normal close; direct https lockdown & openExternal scheme check; downloads vs hidden-mode dialogs; how trial.mjs gets electron.exe and dist/)`
   - **Save safety**:
     - *Closing (gap)*: [T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L113) only handles `beforeunload` (`will-prevent-unload`), which [slots.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/slots.ts#L225-L228) sets *only* when `saves.edited && !writableNow()`. In the normal writable case, autosave runs every 60 s ([clockState.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockState.ts#L27)) and [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L658-L661) only fire-and-forgets `post({ kind: "flush" })` on `pagehide`. Closing the Electron window quits the process immediately and can kill the clock worker before the async IndexedDB write commits, silently losing up to 60 s of edits. Fix: flush/wait briefly on close (like [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L665-L675) `saveBeforeReload`) or handle it in `main.cjs` before destroying the window, and test closing right after an edit in `trial.mjs`.
     - *Updating*: safe if `userData` stays `<appData>/trainsworld` (outside the app install folder) and the origin stays `app://trainsworld` ([T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L118)).
     - *Two windows*: safe via single-instance lock focusing the first window ([T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L111)) and `setWindowOpenHandler` denying popups.
     - *Crash*: same as Chrome (last committed IndexedDB autosave and crash journal in [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L536) survive; normal-file backups are deferred).
     - *Moving between website and app (gap)*: done via Download as a file / Load file (`.save`), since storage is separate and accounts are hidden. The trial ([main.cjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8512bc/work/app/main.cjs#L9-L10) and [main.cjs](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8512bc/work/app/main.cjs#L46)) blocked `will-download` and `dialog.*`; the plan should specify that normal mode allows downloads/file dialogs (so `.save` export/import works) while hidden/trial mode suppresses them so nothing opens on Anita's screen.
   - **Window lockdown**:
     - *No Node*: planned (`sandbox: true`, `nodeIntegration: false`, `contextIsolation: true`).
     - *Links open outside (gap)*: `main.cjs` must check the scheme (`https:` / `http:` only) before calling `shell.openExternal`, so non-web URLs cannot reach the OS shell.
     - *Only its own files and game addresses (gap)*: the 6 hosts in [T-8736-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8736-plan.md#L115) match all file hosts in `app/src/` (glyphs/sprites are local in [basemap.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/basemap.ts#L388-L392)). However, `files.cjs` only gates `app://trainsworld/net/...` and does not block direct `https://` requests from the renderer. Add a `session.defaultSession.webRequest.onBeforeRequest` allowlist for `app://trainsworld/*` and those 6 hosts (plus `blob:`/`data:`/`devtools:` as needed).
   - **Master claims & worker allowlist**:
     - Verified [account.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/account.ts#L103-L116), [modded.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/modded.ts#L40-L42), [export.py](file:///C:/Users/anita/projects/maps/trainworld/tools/opensource/export.py#L36-L55), and `.gitignore` (`node_modules/` already ignored).
     - Checked [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L131) and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L684-L698): `node --test trainworld/desktop/files.test.mjs`, `node trainworld/desktop/trial.mjs`, and `cores.py claim/release` are allowed for Claude (refused for Gemini, as the plan says).
     - *Worker setup gap*: `artifacts/trainworld/scratch/t8512bc/downloads/electron/` only has `electron-v45.8.3-win32-x64.zip` (not unpacked), and [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L850) refuses `npm install` and `unzip`. The plan needs to say how `trial.mjs` locates/unpacks `electron.exe` and which built `dist/` folder it loads.
     - Note: [gates.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/gates.mjs#L31) `windowFile` does not scan `trainworld/desktop/`, so the worker must ensure `windowsHide: true` on spawns in `trial.mjs` without relying on the gate. [track-rules.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/track-rules.mjs#L189) `pointerFile` does not apply to `desktop/files.test.mjs`.

## Goals

- T-8736 has no goal id in its head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L114)).
- `goals: none further away` (all goals in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) checked; Saves 1 holds since the save format is unchanged, and Performance 2 is checked against Chrome in `trial.mjs`).

CHECK: PASS WITH FIXES
