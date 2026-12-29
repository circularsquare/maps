1.
VERDICT: simplest
rule: the page's four building settings (new-station naming, track level reach, auto-build crossovers, quad directions) are sent to the clock worker together in one message whenever any of them changes and after each load; exceptions: none.
- Replaces four parallel message kinds, `CLOCK_MSG_CLASS` rows, handlers, and `effect` + `loaded` posts ([protocolEdits.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/protocolEdits.ts#L575-L584), [clockFollowUpOrder.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockFollowUpOrder.ts#L103-L107), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L985-L999), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L638-L641), [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L1261-L1264)) with one `{ kind: "buildSettings" } & BuildSettings` message and deletes the four old kinds in this landing.
- Dropping the `{ kind: "setting", key, value }` table for saved settings is right: `home`, `legacyAsked`, `typesAsked`, `hideLines`, and `newHeadway` each have distinct dirty/autosave/wrap policies ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L981-L984), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1000-L1003), [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1069-L1085)) and still need their separate save-header and open/new-game code ([saveFile.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/saveFile.ts#L202-L233), [clockSaveOpen.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockSaveOpen.ts#L44)).

2. edit time ok
- Today [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L640-L641) reads `display.value.autoCrossovers` and `display.value.quadByDirection`, so changing any unrelated `DisplaySettings` field posts two `"flush"` messages; moving both to `computed` signals in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L651) stops those needless flushes.
- All four Rust setters are O(1) stores, and `set_auto_crossovers` only calls `line_edits_changed()` when the value actually changes ([crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1026-L1030), [draw.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/draw.rs#L89-L91), [stations.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/stations.rs#L1190-L1192), [world_data.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/world_data.rs#L233-L235)).

3. derived state: none
- `autoCrossovers` and `quadByDirection` in [ui.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/ui.ts#L651) are reactive `@preact/signals` `computed` projections over `display.value` (matching `levelReach` and [stationBinding.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/stationBinding.ts#L8)), with no manual cache or refresh points.

4. visible: as asked
- Pure internal cleanup; no player-visible changes, strings, or changelog items.

5. limits: ok
- No fixed speed/memory stop rules, no removed penalties or test limits, no loosened refusals, and no track rule row edits.

6. gaps: none
- Readers verified across the repo: the four deleted message kinds are referenced only in the four worker files above, and [t5495-clock-msg-table.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5495-clock-msg-table.mjs#L46-L81) discovers `ToClock` variants dynamically from `protocolEdits.ts` (note: define `BuildSettings` as `export interface BuildSettings` like `RouteAsk` so `members()` at [t5495-clock-msg-table.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t5495-clock-msg-table.mjs#L55-L61) traverses `TSInterfaceDeclaration` cleanly; `display` in [clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L30) becomes unused and can be dropped).
- Every claim about master matches the code: `loaded` fires for both normal loads and crash rebuilds ([clockMain.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockMain.ts#L855-L892), [clockPanic.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockPanic.ts#L339)), `handleMessage` drops messages when `!cs.api` ([clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L1229-L1230)), and [ui-inspectors.md](file:///C:/Users/anita/projects/maps/trainworld/docs/ui-inspectors.md#L974) only names `DisplaySettings.bindNew`, which stays.
- Commands (`npm run check --prefix trainworld/app`, `node trainworld/checks/t5495-clock-msg-table.mjs`, `node trainworld/checks/play.mjs`) are all allowed in [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L293-L305) / [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L494-L506) and fit the "App logic" budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L119); no new tests or existing standing game checks are added/run.

## Goals
- No goal id in `T-8359`'s head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L484-L486)).
- goals: none further away

CHECK: PASS
