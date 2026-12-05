# T-5470 Pass 2: v0.4.7.2 fixes and translations on the 0.4.7.1 branch (tw/hotfix-0472)

Save level unchanged: `sim/src/track/save.rs:133 LEVEL = 41`, `app/src/workers/saveFile.ts:31 SAVE_LEVEL = 41`.
No track rework. No figure-moving demand fixes (T-4720, T-4728, T-3894 not taken). The four game/*.json data files
are untouched. All Pass 2 work is uncommitted.

## Already committed (13 cherry-picks, before Pass 2)
- 2839017ac T-4381: BRT lane cap removed.
- 47b6620e4 T-4377: drag a line onto another to group it on touch screens.
- fed08c4d1 T-4390: Columns::pack phone panic.
- 86c0cef8b T-4501 stage 1: focus pool solves a city selected during a load.
- 643ca5b16 T-4502: city panel waits on marketDue.
- 96856b172 T-4615: a new line's fares during the calculation.
- 2c73a33c9 T-4614: a new line's city trips and riders at the first estimate.
- 7d646d2f0 T-4238: weekend headway never shorter than weekday.
- e1a475e83 T-4690: editing stops or path keeps rates by slot.
- 1a3874c15 T-4726: RTL stop names.
- e724ba328 T-4724: real-station rings retry.
- a1c233bb9 T-4808: ferry legs.
- 2a797bc78 T-5382 stage 6a: demFlat leak, tripView builtOn, waterFetches LRU, zones cap.

## Ported in Pass 2 (uncommitted)
- Group A:
  - e6414911d T-2868: demand worker max memory (`demandMaxMemory`, `initWasmWithMax`).
  - f162b0ed4 T-4744: memory refusal text on load.
  - 369028f03, 41c883346 and 08456a714 T-3642: shared save caps (MAX_SHARED_SAVE 4 MB), the diagram sheet. Track-rework parts (borders, TWT7) and `hiddenModes` were reverted to this branch's.
  - 620db8af3 and 29e9d9a34 T-5382 stage 2: map tile cache setting (`map/tileCache.ts`).
  - dabe8f8c9 T-4408: save before reload and leave to the menu. Not taken: the Cores slider pool cap.
  - d9d093f1a T-4618: stale build shows "updated" with Save and reload. deploy.py not touched.
  - 2a6c073e4 and 370af4ecf T-4725: worker files warmed before spawn; page error line; WebView browser name.
  - 17b4e2074 and 082d81eea T-4501: bare copies for bubbles.
  - e4f2ea3ee (PR 48): IME composing guard (`keys.ts composing`) in every Enter handler.
- Group B:
  - 058329914, e6bef6250 and 277404db4 T-4211: load bar late rate, `solveRate`, `sizedLate`. Not taken: the WaitRecord.workers scaling and the gap median, because this branch has neither.
  - 5ebfdb849 and 3c441125e T-3882: zone progress while a result is pending.
  - d704d6803 T-5433: over-cap lowering in the clock worker before the load's snapshot. Adapted (no pairs, no line_totals).
  - cf06d394e T-1634: `inGameLoad`.
  - def52fdcb T-5327: `aheadSize`, plus a paint before a URL-chosen load.
- Group C:
  - 131e916a0 T-5115: custom-hours "none" periods. Covers `line_trains_now`/`line_tph_now` (twin.rs), lines_info, line_tph_rest, the capLoad skip of headway lines, the world.ts and schedule.tsx guards, and the test `mixed_hours_none_low_reads_zero_trains_and_tph`. The test's line_totals asserts were dropped (no such API here).
  - 359ed122a T-1211: GroupPill layout batching, inkBox cache, LinesTab fitMoney only on header change.
- Notes copied: T-2868, T-4744, T-3642, T-4408, T-4618, T-4725, T-4501, T-4211, T-3882, T-5433, T-1634, T-5327, T-5115, T-1211.

## Skipped, and why
- e2f683b7f T-5434 and a30a3549d: need maybeRedeal/applyPlan, which 0.4.7.1 lacks.
- eea303a9d T-5453: needs demandClientCache and clockGround load reordering (the network opens over water and masks). It is load-time track ordering on files absent here, so the risk is too high for a hotfix.
- 6c421c790 T-4407: needs Show modes (T-4400, `hidden.modes`), absent here.
- 4688d5f72 T-4310 and f692a2407 T-4153: large lineBands refactors; lineBands.ts here differs by 270+ lines from their parent.
- 32f19bfea T-5325: no legacy station redraw prompt (`legacyAsked`, T-5258) on this branch.
- 4e60bfbb5 T-5279: needs `fifths`/`offeredLevel`/LevelStepper (fractional levels), absent here.
- a9c1b9492 T-5404: this branch has no Arabic locale and no RTL rules.
- 1900ba0c5 T-879: not clean (6 map files drifted).
- db03bd6a5 T-3256 and 00d7c16f2 T-2762: demand kernel and intercity Rust changes, not clean (search.rs differs by 350 lines). They could also move figures.
- PRs 47, 44, 43, 39 and 36: not part of e4f2ea3ee.

## English strings (old -> new)
- clockClient.trainsBought: (missing from every locale at HEAD) -> translated in all 12 from master.
- demandStopped.updated: (new) -> "The game was updated while this page was open. Reload the page to start it again."
- demandStopped.saveReload: (new) -> "Save and reload"
- settingsTab.tileCache: (new) -> "Map tile cache"
- settingsTab.tileCacheTip: (new) -> "How many map tiles to cache in memory"
- settingsTab.tileCacheAuto: (new) -> "Auto"
- Removed by T-4381 (committed):
  - busInspector.lane "Busiest lane"
  - busInspector.laneLoad "{n}/{most} buses per hour"
  - busInspector.laneFullTip "Above {most} buses per hour, lines on this lane run fewer buses."
  - busInspector.laneHeld "{n, plural, one {# bus held out of service} other {# buses held out of service}}"
  - capacityKinds.laneTitle "BRT lane"
  - These were already gone from the locales.
- Busway: toolBar.busway, trackInspector.nameBusway and trackInspector.kindBusway are already translated in all 12 locales here.
- New-key translations:
  - trainsBought and demandStopped.*: master's.
  - tileCache*: mine.
  - All are recorded in sources/.

## Test results (release prep, 2026-12-05, after every Pass 2 edit including T-5115)
This branch's `agent_cargo.py` has only `test`, `wasm` and `cargo <args>`. Master's `check`, `test --demand`
and `wasm --all` do not exist here. The nearest equivalents:
- `agent_cargo.py test`: both suites (the default features, then `--features demand --lib`), exit 0.
  - Default suite: 821 passed, 0 failed, 12 ignored.
  - Demand suite: 1058 passed, 0 failed, 44 ignored.
  - `mixed_hours_none_low_reads_zero_trains_and_tph` passes in both.
  - Both suites compile, which covers `check`. The `cargo check` passthrough was refused by permissions.
  - One warning: `street_bus_kmh` is never used (left over from the T-4381 lane cap).
- `agent_cargo.py wasm`: both modules (track, demand) built with the agent profile, which includes T-5115, exit 0.
  - market-corridors.bin was written again (433 KB).
  - Demand build warning: `sketch`/`unsketch` are never used.
  - Every output is gitignored.
- `npm run build --prefix trainworld/app` (release `npm run wasm`, tsc and vite build into dist): **not run**, because
  permissions refused it (CLAUDE.md: no full builds in a tree).
  - dist still holds the 17:08 build, which predates the T-5115 WASM.
  - The orchestrator should run it so that 8800/trainworld-hotfix/ has T-5115. vite `base: "./"`, so any path works.
- `npm run check --prefix trainworld/app` (tsc --noEmit): 0 errors.
- `node trainworld/checks/i18n.mjs --stale --no-scan`: every locale 3306/3306, nothing stale or unrecorded.
- `changelog.py publish --version v0.4.7.2 --dry-run`: refused by permissions, even as a dry run, so it was not run.
  Its preconditions were checked by hand against `changelog.py list` and publish's code:
  - 31 visible items, every one with an area;
  - line "update v0.4.7.2: phone crash, memory, sharing, loading and demand fixes" (72 of 80 characters);
  - 5 highlights (at most 8);
  - no braces;
  - v0.4.7.2 is not yet in updates.ts (the newest there is v0.4.7.1).
  - c001-c006 (T-4351, T-4337, T-4349, T-4272 x2, T-4359): their commits are on this branch.

## Docs (done)
- checks/INDEX.md: the t2868-max-memory.mjs row.
- architecture.md: the T-2868 32-bit memory maximum (the workers section) and the T-4725 worker-file warm-up (the downloads paragraph).
- ui-panels.md: def52fdcb's two changes (the bunny card painted first for an address-chosen game; the estimate from `stationsAhead`).
- docs/memory-breakdown.md does not exist on this branch (master added it later, with measurements of master's
  code), so the T-5382 stage 2 rule went into ui-panels.md Settings > Performance instead: the Map tile cache slider
  (8-60 in steps of 4, Auto 12 on a small device or 28 otherwise, 5 terrain PNGs per tile, lifted for video).
- Each copied claim was checked against this branch's code (deviceMemory.ts `demandMaxMemory`, wasmInit.ts,
  workerWarm.ts, map/tileCache.ts, demFlat.ts `BYTES_PER_TILE`, main.ts T-5327, demandClient `aheadSize`).

## v0.4.7.2 changelog translations (after `changelog.py publish`)
- The 24 `updates.v0472*` keys (Line, Change1-23) were the only ones missing: 3306/3330 in every locale before.
  They are now in all 12 `messages/<lang>.json`, and the English is recorded in `sources/<lang>.json`. They sit after
  `updates.v0471Change1`, where v0.4.7.1's keys went (the files aren't sorted there).
- Each language's own glossary and UI strings were used: "Let others open a copy" is `community.letCopy`, "Map tile cache" is
  `settingsTab.tileCache`, plus trips, headways, schedule, periods, fares, demand bubbles and waypoints. The style
  (`behoben:`, `arreglado:`, 〜を修正, 修复了…的问题, 수정했어요) follows v0.4.7.1 and v0.4.7.
- `l10n.mjs merge`/`lint` were refused by permissions, so the inserts were done by hand.
  No back-translation or review pass (docs/localization.md passes 2-3) was run.
- Doubts for a reviewer:
  - Change3 ("curved slopes") is read as slopes on curves.
  - Change7 ("bus lanes") uses each locale's ordinary bus-lane word, not the busway term.
- `checks/i18n.mjs --stale` (full scan): every locale is 3330/3330, with no FAULT, stale or unrecorded lines, exit 0.
  `npm run check`: 0 errors.

## Still to do
- The orchestrator: `npm run build --prefix trainworld/app` for 8800/trainworld-hotfix/, and the changelog dry run.
- Server: MAX_SHARED_SAVE is now 4 MB, so the shonei-server caps need to allow it.
