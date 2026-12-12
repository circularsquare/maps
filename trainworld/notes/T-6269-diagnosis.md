# T-6269: what the first map waits on now (diagnosis, 2026-12-12)

Read-only: no code changed, no builds or benchmark runs. Sources: `artifacts/trainworld/perfbench/compare-2026-12-120641.json`
(v0472 = 1270443ae against beta96ab = 96ab62b68, ABBA, 2 runs each, 4 cores), `notes/perf-ledger.jsonl`, the run records in
`artifacts/trainworld/perfbench/runs/` (their `timeline`), `notes/T-6192-bench-read.md`, `notes/T-5505.md`,
`notes/T-5505-p2-design.md`, `notes/T-4521.md`, `tools/perf_bench.mjs`, and the load path in app/ and sim/.

## Verdict

The cause is narrowed to one place, the clock worker's import, but **not yet to one stage**, and the stage decides the
fix. No plan written; one measurement settles it (below).

## What `firstMap` is

`PROBE` marks `drawn` when `tw.world.value.save.lines.length > 0` on the page. That world comes from the clock worker's
first full `state`, sent at the end of `restart()` (`workers/clockMain.ts`), after:

1. `whole()` -> `intoNewSlot()` -> `loadGame()` -> `openSave()` (`workers/clockSaveOpen.ts`): decode, `stationsAhead`,
   the kept-trips key, then `openNetwork()` (`workers/clockGround.ts`): world water, terrain index and masks awaited,
   `api.load(net)` (the whole track model derive, `sim/src/track/world/load.rs reload_with`), masks and terrain for the
   loaded network.
2. `restart()`: `lowerOverCap` (`game/capLoad.ts`, one full commit per over-cap line), `send loaded`, `sendState()`
   (`buildState`, the drawn network), `buildSnapshot()`.
3. The page's handling of that state, up to the next 20 ms probe tick.

Demand is not in it: in every run record the `drawn` mark lands 60-160 ms after the clock's load solve request, and on
master the demand packs finish opening 4-16 s before the map (T-5505 table).

## Evidence that the clock worker is where the time went

| | v0472 NYC | beta NYC | v0472 Tokyo | beta Tokyo |
|---|---|---|---|---|
| firstMap s (2 runs) | 6.8 / 7.3 | 16.5 / 13.9 | 8.5 / 7.6 | 21.2 / 19.0 |
| 4th thread CPU s (the clock worker, T-5505's reading) | 6.3 / 6.6 | 13.7 / 14.1 | 6.8 / 6.3 | 19.0 / 21.5 |
| page CPU s (whole load) | 3.7 / 3.6 | 9.5 / 9.2 | 6.2 / 6.0 | 9.9 / 9.5 |
| MB downloaded at boot / requests | 44.6 / 62 | 40.3 / 52 | 42.2 / 176 | 37.7 / 150 |

The clock worker's extra CPU (+7.4 / +7.5 s NYC, +12.2 / +15.2 s Tokyo) is about the size of the first-map gap
(+9.7 / +6.6 s NYC, +12.7 / +11.4 s Tokyo), and the clock is one thread, so its work is serial wall time. Downloads went
down, so they are not it.

History: master's first map was 5-10 s up to 11-29 (once4768 7.6 s NYC, master4745 Tokyo 7.4 s). It was 11.5 / 15.9 s on
12-04 (fd5468c4a), 17-23 s on 12-05, 10.5 / 14.9 s after T-5505 Part 1 (12-06), and 11.8-15.7 s NYC since (all single runs;
first map moves up to 2x between runs, T-4225). The step came in between 11-29 and 12-04, the same window as T-6261's
edit +1 s.

## What the first map now waits on that v0.4.7.2 did not

v0.4.7.2 is the 0.4.7 line (merge-base 6692949a3, 11-26) plus 14 hotfixes; it has neither the track rework (fe7ddde1c,
merged 11-29) nor anything after. Both bench saves are old: `T-007-real-nyc.save` is TWT4 with no level (committed
11-03), `t3939-standin-13zones.save` dates from 11-21. perf_bench loads the same unconverted file on every run.

1. **Legacy conversion inside `api.load`, on every bench run.** `reload_with(merge, load)` for a save at or below level 47
   (`OLD_NODE_STATIONS`, `wasm/saves.rs:165`) runs `merge_old_stations`, and for any old save also `migrate_runs`
   (pre-72), `keep_backs` plus a per-line route fill (T-3954), `lay_old_loops`, `lay_old_passing`, `init_legacy_spreads`
   (no LSS1), `ends_push_free`, `settle_train_counts` when the save has no pacing, and `place_departures` when it has no
   phases. The merge, the route fills, the laid loops and passing tracks, the spreads and the run migration came with
   or after the rework, so v0.4.7.2 runs none of them (the last two settle steps are older). T-4521 measured the merge alone at 8.2 s, cut to about 2.7 s (11-29); first map on
   NYC was +52% at the merge (6.7 -> 10.2 s). More conversion steps were added after (save levels 49-72+: T-3954, T-5170,
   T-5416/T-5677, T-6111 309587ced, T-3972 8bb76f65f).
2. **`lowerOverCap` in `restart`, before the first state.** v0.4.7.2 has the same call (clockMain.ts:652 at 1270443ae), but
   on master each lowering is a full commit (settle plus retime, about 110-127 ms): Tokyo lowers 39 lines, 4.1-5.0 s on one
   thread and about 6.5 s under bench_hold (T-5505). Anita kept the exact one-at-a-time lowering on 12-06 (DECISIONS
   2026-12-06, Option A) because it is a one-time cost for a legacy save; the bench pays it on every run because it never
   reloads a lowered save. How many NYC lowers is not recorded.
3. **A heavier first state.** The drawn network is now read from the sim's rails, rows and platform walks (T-5473
   ed40cbb54, T-5837 f95109a1f, T-5854 5d3cfa18e, ed932b35b, T-5859 f2c710229). T-5505 Part 1 removed the O(N^2) part;
   in Node after it, `sendState` still took 3.1 s on raw NYC and 3.2 s on converted Tokyo. No v0.4.7.2 figure to set
   against it.
4. **The page's handling of the first state**: page CPU over the whole load is up 5.8 s on NYC and 3.6 s on Tokyo; how
   much of it falls before the mark is unknown.

Items 1 and 2 are paid once per old save by a player (the slot is rewritten at the current level with lowered counts) and
on every run by the bench. Items 3 and 4 are paid on every load. A rough sum fits the gap (Tokyo: about 6.5 s lowering +
conversion + about 3 s state is about +12 s; NYC: about 2.7 s merge + about 2-3 s extra state + the rest), but those parts
come from different builds and days, so the split is not known.

## Why there is no plan yet

The fixes for the two halves are different tasks:

- If the one-time half dominates: the bench measures a cost a player pays once per old save. The fix is to time the bench on
  saves re-saved at the current level (with T-6262, after the tooling freeze), and, separately, whether to make an old
  save's first open faster (show the map before `lowerOverCap`, or reopen T-5505 Part 2 design B, which is Anita's call).
- If the every-load half dominates: speed up `buildState`/`sendState` and the page's first build (and T-6261's edit +1 s may
  share the cause, since each edit goes through the same state build).

## The measurement that settles it (no game code change)

Both builds already post their load steps to the page as `loadStep` messages: the clock's ("decoding the save", "world
water...", "network into the track model", "terrain under the network", "network open") and, in beta96ab, every step of
`api.load` from `sim/src/progress.rs` (T-6179, 8bb76f65f: "deriving the network", "merging old stations into anchors",
"settling lines", "track ends", "service", "departures and timetables", ...). Then `restart` posts `loaded` (after
`lowerOverCap`), `state` (after `buildState`) and `snapshot`. `ClockClient.worker` is a TS-private field, reachable at
runtime as `window.tw.client.worker` in both builds.

A bench builder (Sonnet; scratch script in its own scratchpad folder, nothing in checks/ or tools/, so the tooling freeze
does not apply) writes `t6269_steps.mjs` from `tools/perf_bench.mjs`'s `runOnce` (same `launchChrome`, static server, `?debug=1&new=1&demandWorkers=3`, the same import post and PROBE), adding before the
import post:

```js
const log = (window.__steps = []);
window.tw.client.worker.addEventListener('message', (e) => { const m = e.data;
  if (['loadStep', 'stationsAhead', 'loaded', 'state', 'snapshot'].includes(m?.kind)) log.push([Math.round(performance.now() - t0), m.kind, m.step ?? '']); });
```

and records `__steps` with the `drawn` mark. Then, for the head only, after the raw load's first map: post
`{ kind: 'export', share: true }`, take the bytes from the `exported` message, and time a second import of them in a fresh
Chrome (a re-saved game: no conversion, counts already lowered).

Command (4 cores held, about 25 minutes):

```
powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node <its scratchpad>/t6269_steps.mjs artifacts/trainworld/perfbench/dist/v0472 artifacts/trainworld/perfbench/dist/beta96ab --saves nyc,tokyo --runs 2"
```

(ABBA order per save, as `perf_bench compare` does.) Report per build and save: ms at each step, and the four spans
import -> "network open", "network open" -> `loaded` (lowerOverCap), `loaded` -> `state` (buildState), `state` -> drawn
(page); and the re-saved head's first map. The planner then takes the largest span.
