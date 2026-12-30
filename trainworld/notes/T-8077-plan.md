# T-8077 plan: unused testing options leave the page address

Anita, 12-27: "yeah lets do both". Checked against master dfc5c6a24 with `git grep` over checks/, tools/, docs/ and app/src.
**Now.** The game reads 20 options from the page address that no check, tool or test uses. Each keeps code alive only for itself (forced
read failures, a second set of slot sizes, four unused map tints). A player sees no change after this.
**Rule.** Every option the page reads is used by a check, a tool or a person. An option goes with the code only it reaches.

**Changed since notes/T-8077.md (12-27).** `exactSum` and `sumOrder` are gone already (`exactSum.ts` is only a file's name now). `localShare`
is used again, by checks/t3925-restart-solve.mjs: keep. T-7795 is on master, so that no longer holds it. Start it after T-3572 lands: both change clockClient.ts, clockSaveOpen.ts and `ToClock`.
**Keep:** `notrack`, `track`, `invariants`, `video`, `localShare`, `keepMs`, `quietMs`, `backupMs`, `maskWaitMs`, `perfOff`, `notiles`, `lod`.

| Option | Where it is read | What goes with it |
|---|---|---|
| `awayMs`, `figuresMs`, `stallMs`, `memFree`, `focusWorkers` | playerAway, figuresStopped, loading, demandClientCores, demandAside | the override; the constant stays with its value |
| `startMs`, `clockStall` | clockClient `watchStart`, `onBooted` | the override and the stall branches |
| `readFails`, `listFails` | clockClient, clock.worker, StartMenu | `failReads`, `failLists`, `forced` and `retried`'s `kind` (saveFile) |
| `loadPanic` | clockClient, clock.worker | `panicState.panicOnLoad` and its use in clockSaveOpen |
| `saveRoom` | clockClient, clock.worker | `refuseSaveBuffers`, `refuse`, `isRoomMade`; demandClient's `saveRoom` is something else and stays |
| `slotRoom`, `trainNames`, `reachTest` | strokeSlots, trainSlots, rendererSelect | `tinySlots`, `trainRoom`, `trainNamesTest`, `reachTest` and renderer.ts's re-export |
| `rawdem`, `realExtra` | demFlat, regionsJson | `RAW`; `realExtraBase` stays |
| `town` | basemap `townLook` | the lookup, its browser storage and every tint but `TOWN_GREEN`, which is what shows now |

**Last, in the same tree, once they are on master:** `logo` (StartMenu `LOGO` and `START_LOGO`, read in main.ts, T-2375's file; the welcome
heading and its text go too) and `debugStall` (demandClientMemory; its worker half is in T-8411's files). If either isn't there yet, leave
it and say so in the report. Grep each name once more before it goes, artifacts/trainworld/scratch younger than a week included.
**Stays the same.** `?debug=1` and `tw.client.debugPanic`; every wait, limit and retry at the value players have.
**Tests.** Typecheck, the app's unit tests, one game run on the typical save: it opens, a line is added, saved and opened again. No
new test. Budget row: App logic.
**Docs, strings, changelog.** docs/code-map.md "URL switches", ui-panels.md (`figuresMs`), ui-demand-views.md (`stallMs`), architecture.md
(`awayMs`), ui-map.md (`rawdem`), demand-runtime.md (`focusWorkers`): the half sentence naming the option. No strings, no changelog.

## After the check (this wins over the steps)
- 19 options go, not 20. T-2375 is on master, so `logo` goes in the same tree: main.ts's `START_LOGO`, docs/ui-windows.md's `?logo=0` and the welcome heading. `debugStall` goes once T-8411 is on master, with its worker half; otherwise leave it and say so.
- `startMenu.welcome` goes from en.json, context.json, the 15 translations and their sources, if nothing else reads it.
- With `saveRoom` also go `NO_BUFFER` (saveFile.ts), `roomMade` (clockSaveOpen.ts) and gzipCore.ts's `room` callback, each only if nothing else uses it.
- Tests by name: `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app`, one `play.mjs` run.

## Production files
- `trainworld/app/src/game/playerAway.ts#*`, `trainworld/app/src/game/figuresStopped.ts#*`, `trainworld/app/src/game/loading.ts#STALL_MS`
- `trainworld/app/src/workers/demandClientCores.ts#MEM_FREE`, `trainworld/app/src/workers/demandAside.ts#*`
- `trainworld/app/src/workers/clockClient.ts#*`, `trainworld/app/src/workers/clockPanic.ts#panicState`
- `trainworld/app/src/workers/clock.worker.ts#use#dispatch`, `trainworld/app/src/workers/protocolEdits.ts#ToClock`, `trainworld/app/src/workers/clockSaveOpen.ts#isRoomMade#openSave`
- `trainworld/app/src/workers/saveFile.ts#refuse#refuseSaveBuffers#room#forced#failReads#failLists#retried`
- `trainworld/app/src/ui/StartMenu.tsx#*`, `trainworld/app/src/map/strokeSlots.ts#*`, `trainworld/app/src/map/trainSlots.ts#*`
- `trainworld/app/src/map/rendererTrains.ts#*`, `trainworld/app/src/map/rendererSelect.ts#*`, `trainworld/app/src/map/demFlat.ts#*`
- `trainworld/app/src/map/regionsJson.ts#realExtraBase`, `trainworld/app/src/map/basemap.ts#*`
- `trainworld/app/src/main.ts#START_LOGO`, `trainworld/app/src/map/renderer.ts#reachTest`, `trainworld/app/src/workers/gzipCore.ts#room`, `trainworld/app/src/workers/demandClientMemory.ts#debugStall`
