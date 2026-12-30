Scope check (before T-8241 adds zones near 180°): the plan is small enough for what players meet today. Even without Fiji/Chukotka/Aleutian zones, players already have zones on both sides of the Pacific (e.g. Yokohama–Seattle ferries) and hit Landing 1's wide-view trip-line bug (`mercRunToScreen`). Every item in the plan serves a ferry over 180°, Landing 1's review fix, or keeping track over 180° refused after `metresBetween` wraps — except item 8 (`busKmByRegion`), which is skipped for ferries ([regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L210), [regionRules.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionRules.ts#L250), [regionMoney.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/regionMoney.ts#L105)) while buses over 180° remain refused; it is a 1-line fix so harmless to keep or drop.

VERDICT: simplest

1. Storing every place in `[-180, 180)` and taking neighbour steps through the four existing helpers ([frame.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/frame.rs#L77-L110), [frame.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/game/frame.ts#L24-L52), [geo.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/geo.ts#L183)) avoids run-on storage, port-answer wrapping, and old-save conversion, and leaves no old model beside the new one.
   rule: Ferries and distances cross 180° longitude the short way round, just like anywhere else on the map; exceptions:
   - Track over 180° is still refused (`issues.outsideWorld`) — **keep** (until T-8266; without it, rail geometry and crossings across 180° break).
   - Buses over 180° are still refused (`busRoads.ts`) — **keep** (road-tile routing does not wrap yet).
   - Schematic view of a ferry over 180° still spans the world — **keep** (deferred to Landing 3).
   - Save thumbnail of a network on both sides of 180° can span the world — **keep** (minor limit; avoids rewriting `clockSaveOpen.ts`).

2. edit time ok
   - Every sim and app change replaces a plain subtraction with `wrap_dx`, `canon_x`, `worldStep`, `lonGap`, or `eastStep`, or splits only legs that cross the edge when `!a.round` in [busLayer.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/busLayer.ts#L719-L769). No whole-world scans, skipped caches, or extra loops are added.

3. derived state: none
   - No new caches, tables, or copies are introduced; existing `ground_cum`, `busLayer.local`, `twoWayIntervals`, and `bendsOf` rebuild at the same points as today. `tooFar` ([trackDraw.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/trackDraw.ts#L635-L639)) stays the client fast-path ahead of the sim's `merc_inside` ([frame.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/frame.rs#L59-L62)) so the ghost tag shows the refusal immediately without a worker round-trip.

4. visible: as asked
   - Matches T-4248's goal in [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L221-L224) and Landing 1's review finding. No new in-game strings; `issues.outsideWorld` ([en.json](file:///C:/Users/anita/projects/maps/trainworld/app/src/i18n/messages/en.json#L1437)) is reused.

5. limits: ok
   - No fixed speed or memory stop rules (the `at_road` rule compares against master in the same run). 0 track rule rows added, rewritten, or removed. Track over 180° remains refused.

6. gaps: three small fixes to the plan before launch
   - **Order of `canon_x` and `quant` in [ferry.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry.rs#L9-L30):** specify `canon_x(quant(x))`, not `quant(canon_x(x))`. Because `WORLD_W / 2.0 = 20_015_114.442` ([frame.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/frame.rs#L66)), quantizing after `canon_x` can round `20_015_114.4419` up to `+WORLD_W / 2.0`, which `merc_inside`'s half-open range ([frame.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/shared/frame.rs#L61)) refuses.
   - **Missing production file [tools.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/tools.ts#L783):** if `tooFar` returns which refusal case fired so `tooFarText` ([toolParts.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/toolParts.ts#L102)) can distinguish >500 km from crossing 180°, `Tools.tooFar`'s `: boolean` wrapper in `tools.ts` must update too (add `trainworld/app/src/map/tools.ts#tooFar` to Production files).
   - **Minor symbol name in [locate.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ui/locate.ts#L127-L132):** Production files lists `fitAhead` where the first `fitBounds` box is actually in `atHome` (`locate.ts:130`).
   - Verified clean: Readers table matches `git grep` across sim and app; `buildRaster` ([route.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/ferry/route.ts#L313-L328)) is the only tile-column wrap still needed in `route.ts` (`spansClear` at L881-884 and `pointOpenInTile` at L897-898 already handle unwrapped longitudes); 0 new `#[test]`s (plain helper called from [ferry_tests.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/ferry_tests.rs#L305)); `over180.test.ts` cites existing heading [world.md](file:///C:/Users/anita/projects/maps/trainworld/docs/world.md#L135); budget matches `sim` + 1 granted `play.mjs` run; all 5 done commands pass [worker_allowlist.py](file:///C:/Users/anita/projects/maps/trainworld/tools/worker_allowlist.py#L207-L211) (checked by reading `worker_allowlist.py`, as running Python is not permitted in this read-only session).

## Goals
- T-4248 has no goal tag in its head line ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L221)).
- goals: none further away (Track 4 at [GOALS.md](file:///C:/Users/anita/projects/maps/trainworld/GOALS.md#L15) already lists crossing 180° as a track refusal; no new refusal is added).

CHECK: PASS WITH FIXES
