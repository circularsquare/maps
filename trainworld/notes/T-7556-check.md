VERDICT: simplest
rule: hovering a platform circle whose click adds or moves a stop shows the red "Unreachable stop. The line will not run if this stop is added." line when that click would leave a running line without a route; exceptions: removing a stop (keep: removing always succeeds per R35 and never adds), "Turn back on any platform" (keep: only widens choices), a line with no other station or already broken (keep: matches the station marker, nothing running to break), refused clicks like one-way or tram track (keep: already show their refusal reason), crossover offer or missing money (keep: the stop is reachable).
- Reuses the existing `platformReach` dry-click response already held in [lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L18-L38) with no new worker queries, sim changes, or strings, and stays inside `unreachable` which [T-7781-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7781-plan.md#L43) already takes over.
- Verified the distinction in Rust: `put_tail` ([lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L998-L1006)) appends no tail whenever `click.code != 0` or `click.rows.is_empty()`. Crossover offers (`finish_placer` -> `NeedCrossovers`, [crossovers.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/crossovers.rs#L1463); `finish_line_edit`, [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1309)), missing money ([platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1309), or in dry mode `dry_commit` succeeds with real route rows, [edits.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/edits.rs#L108-L110)), and refusals all return `code != 0` (no tail -> `pathTail` is `null` -> `leavesNoRoute` is `false`). A click that breaks the line commits unrouted (`code == 0`, `dry.tried == true`, [platforms.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/platforms.rs#L1331)), and `rows_after` -> `line_polylines_by` ([polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L1006)) returns `[0.0]`, so `pathTail(data, 6)?.rows.length === 1` isolates it cleanly.

edit time ok
- No sim changes, no extra worker queries, and no loops: `leavesNoRoute` is an O(1) read of the single `read` already fetched by `hoverPlatform` ([lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L26-L38), [stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L582-L588)).

derived state: none
- No new cache, table, or copy; reads the existing `read` in [lineToolAhead.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/lineToolAhead.ts#L18-L27) (already scoped by `gameStamp` and `editsSentCount()`), which `askPlatReach`'s follow-up queries for sibling circles do not overwrite ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L614)).

visible: as asked
- Matches [TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L638-L640) ("on platform circles"), reuses `stopMarkers.breaksLine`, and leaves the circle's own look unchanged.

limits: ok
- No fixed speed/memory numbers, no removed or loosened penalties/refusals/test limits, and no track rule rows added or edited.

gaps: `scratch/try0ceb/krakow.save` in [T-7556-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-7556-plan.md#L39) does not exist at repo root or under `trainworld/`; fix the path to `artifacts/trainworld/scratch/try0ceb/krakow.save` (where both `krakow.save` and `dd.js` live).
- All other claims about master verified: `unreachable` is private and only called by `words` ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L1199)); `recordPlatReach` rewords the tag on arrival ([stopMarkers.ts](file:///C:/Users/anita/projects/maps/trainworld/app/src/map/stopMarkers.ts#L559-L561)); `T-7845`'s changelog entry is in [next.json](file:///C:/Users/anita/projects/maps/trainworld/changelog/next.json#L348-L359); check scope (typecheck + 1 game run) fits the "App logic" budget row in [CLAUDE.md](file:///C:/Users/anita/projects/maps/trainworld/CLAUDE.md#L118).

## Goals

No goal id in T-7556's head tag ([TASKS.md](file:///C:/Users/anita/projects/maps/trainworld/TASKS.md#L638)).
goals: none further away
- Adds only a hover warning line; clicks still go through with no new refusal, rollback, or undone edit.

CHECK: PASS WITH FIXES
