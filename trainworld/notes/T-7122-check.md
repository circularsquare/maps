VERDICT: simplest
- The inactivity-timeout model on a monotonic install counter (`groundLanded`) in `groundForBlueprint` is the simplest model that preserves the 20 s stall guard (T-3196) while letting large blueprints finish.
- One file can be dropped: [roadFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/roadFeed.ts#L126-L129) already calls `this.add()` synchronously right after `this.inModel.add(key)`. Bumping `groundLanded++` inside the existing `add` callback in [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L570-L576) removes the `roadFeed.ts` edit and third constructor callback altogether (1 production file instead of 2).

2. edit time ok
- [clock.worker.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clock.worker.ts#L678-L681) calls `groundForBlueprint` only on `construct`, `constructAll`, `constructLine`, and `rebuild`. `blueprintGroundNeed()` still runs once per Construct ([clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L535-L540)); each poll round reads one counter. (Make sure the round races `fetchDone` against the ~1 s tick so the common already-in case returns immediately instead of sleeping 1 s.)

3. derived state: none
- `groundLanded` is a monotonic counter of ground installs compared only with its own prior value during one `groundForBlueprint` wait; `trimBlocks` ([clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L272-L286)) does not affect it and no edit needs to sync it.

4. visible: as asked
- Construct finishes on big blueprints/long lines instead of refusing with `RoadsMissing`/`TerrainMissing`, with no new UI or player text. Panels and other edits still queue behind Construct while tiles download (now past 20 s as long as tiles keep landing); note that if a single Construct ever waited over 3 minutes (`CLOCK_QUIET_MS = 180_000` in [figuresStopped.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/figuresStopped.ts#L12)), `clockClient.unansweredSince()` ([clockClient.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockClient.ts#L367-L369)) would trigger the figures-stopped notice.

4b. limits: ok
- No perf stop rule uses a fixed speed or memory number (`CLOCK_QUIET_MS` is the existing UI watchdog threshold). The plan replaces the fixed 20 s whole-wait cap in [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L538) with a 20 s stall cap, names what it held up (T-3196), and keeps that guard. Adds/rewrites 0 track rule rows.

5. gaps: three small fixes in the test/done spec and `roadFeed.ts`
- Readers table verified against `git grep` for `groundForBlueprint`, `GROUND_WAIT_MS`, `blueprintGroundMissing`, `fetchBlueprintGround`, `within`, `RoadsMissing`, `TerrainMissing`, and install points — all match. No new off-by-default setting; no post-edit pricing step.
- **Fix 1 (slow-tile fixture in [t3196-download-stall.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs#L40-L41)):** the plan reuses t3196's ~4 km blueprint, which spans only ~3–4 zoom-14 tiles — fewer than `RoadFeed`'s `PARALLEL = 6` ([roadFeed.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/roadFeed.ts#L13)). With 1 round of fetches, a fixed per-tile delay cannot both stay under `GROUND_WAIT_MS` (20 s) and exceed `GROUND_WAIT_MS + MARGIN_MS` (28 s). The slow-tile case must draw a longer blueprint spanning `> 6` uncached tiles (e.g. 18+ tiles / 3+ rounds, at `level: 0` if testing road-crossing charges) with a per-tile delay under 20 s (e.g. 10 s × 3 rounds = 30 s > 28 s).
- **Fix 2 (`blueprintTotalNow` timing in [t3196-download-stall.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t3196-download-stall.mjs)):** [quotes.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/quotes.ts#L97-L100) returns `undefined` from `blueprintTotalNow(v)` while the quote is an estimate (before Construct, while tiles are still downloading), and the blueprint is gone after Construct succeeds. To compare `r.charge` with `blueprintTotalNow`, undo Construct once it succeeds (tiles remain in `inModel`, so `blueprintQuote` is immediately final) and assert `r.charge === blueprintTotalNow(v)`.
- **Fix 3 (done command & `roadFeed.ts`):** pass `http://localhost:<own port>/` to `node trainworld/checks/t2613-terrain-net.mjs` (its default port at [t2613-terrain-net.mjs](file:///C:/Users/anita/projects/maps/trainworld/checks/t2613-terrain-net.mjs#L16) is `6491`), and drop the `roadFeed.ts` edit by bumping `groundLanded++` in [clockGround.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/workers/clockGround.ts#L573).

6. goals: none further away
- [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L304) has no `{goal:...}` tag on `T-7122`. Landing 1 removes a spurious Construct refusal and makes no goal in [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md) less true.

CHECK: PASS WITH FIXES
