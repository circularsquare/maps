VERDICT: simplest
Storing `next` and `train` once per trip in `remap` ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L632-L668)) and routing all four holds through one `sameTrain(i, j)` helper unifies the existing same-trip skips (`grants[g] === c` at `:1199`, `x !== c` at `:1025-1026`) with the multi-trip same-vehicle rule in one file, while deleting `nextIndex` (`:173`) and its per-call Map lookups in `nextOf` (`:926-932`). The narrower `nextOf`-pair fix in [line61-tallinn-diagnosis.md](file:///C:/Users/anita/projects/maps/trainworld/notes/line61-tallinn-diagnosis.md#L51-L52) would miss same-trip two-pass reversals (`singleRow`, `:560-567`), two-hop lag carry (`:899-900`), and the following rule (`:848-871`).

2. edit time ok
`TrainGuard` runs on rendered frames, not during edits or previews. `remap` runs only when the trip buffer, epoch, or `placeLines` changes ([trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L679-L680)), doing linear work over the buffer (replacing `nextIndex` construction and `nextOf` Map lookups with `Int32Array` reads). Per frame, `sameTrain` is an O(1) array comparison and the following rule's two-minimum tracking (`:848-871`) stays O(1) per track registration with no pair loop.

3. derived state: `next` and `train` (`Int32Array` per trip) on `TrainGuard` in [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L632-L668)
Rebuilt exclusively in `remap` whenever `f.trips`, `f.epoch`, or `placeLines` changes — the exact lifecycle of `nextIndex`, which they replace. `rnd.trips` and `rnd.tripNexts` are always updated together ([rendererTrains.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/rendererTrains.ts#L325-L327)), and `rendererDraw.ts:1120` is the sole caller of `guard.update`.

4. visible: as asked
Fixes the 20-30 minute turnback pause and flickering second train reported on Tallinn line 61 ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L527-L529)); no new controls, text, or gameplay rule changes.

4b. limits: ok
Step 1's stop rule checks whether master reproduces a self-hold on her save, and Step 3 compares directly against Step 1's master counts in the same `play.mjs` session (no fixed speed or memory thresholds). No penalty, cap (`LAG_MAX`, `CONFLICT_WAIT_MAX`, `SINGLE_AFTER_S`), or test limit is removed.

5. gaps: none
- **Readers:** `git grep` confirms `nextIndex` is only at [trainGuard.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trainGuard.ts#L173) (`:663`, `:666`, `:930`) and `TrainGuard.nextOf` is only called at `:903` and `:940` (the `nextOf` at [terminalBays.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/terminalBays.ts#L388) is an unrelated local helper). Standing checks (`t1965-follow.mjs`, `t2018-trail.mjs`, `t2233-passing-map.mjs`, `t2980-terminus.mjs`, `t3264-overlaps.mjs`) only read `lastTime`, `heldCount`, `guardedCount`, `placeLog`, and `resetCounts`.
- **Done command & budget:** `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`, and one `play.mjs` session with reload match the App logic row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/trainworld/CLAUDE.md#L168).
- **Fixture:** `artifacts/trainworld/scratch/line61/fetched/trainsworld-helsinki-day-112.save` exists on disk (108,716 bytes).
- **Edit pricing:** N/A (display-only guard).

CHECK: PASS
