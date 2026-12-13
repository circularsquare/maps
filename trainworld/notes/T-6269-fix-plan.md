# T-6269 fix plan: a re-saved game's first state works each sample out once

Written 12-13 against master bfe8718b6, read only (nothing run). Paths are under `trainworld/app/src/` unless they start
with `trainworld/`. Inputs: notes/T-6269.md (the probe's table and Node laps), T-6269-plan.md, T-6269-diagnosis.md,
notes/speed-triage-2026-12-13.md, and the code of the first state (workers/clockMain.ts#buildState#stateSteps,
map/network.ts#networkSteps, map/networkLines.ts#buildLines, map/lineBands.ts#bands, map/corridors.ts,
map/ribbonSlots.ts), with v0.4.7.2 (1270443ae) for what is new.

## Two corrections to the probe's reading
- **sRest is not a pass of its own.** In buildState, `sRest` is the span from after the lines' rows to after the marks,
  so it holds `sLineRails`, `sEnds`, `sSync`, `sSamples` and `sMarks`. NYC: 1014 ms = 277 + 728 + about 10. The rows'
  line work is `sSamples` (0.73 s NYC, 0.78 s Tokyo, Node) plus `sLineRails` (0.27 / 0.40 s), not 1.0 + 0.7.
- **v0.4.7.2 had the corridors.** Its corridors.ts (672 lines) ran `besideSamples` on every first build. What is new
  in the `b.corridors` lap is `steadyBeside` (T-6079 12-10, T-6181 12-11); `ribbonSlots` (T-6077 12-10) is new whole.
  Node runs at about 0.7x browser speed here (buffers 5.7 s Node, 4.1 s browser on NYC), so the target, about 0.73 s off
  the browser's first map on each save, is about 1.0 s of Node laps on each.

## Where the time goes, from the code (to be confirmed by step 0)
- **steadyBeside, whole build** (corridors.ts). For every edge, `ownOf` walks a window of its track 2 km each way
  (`HOLD_RUN_M`, through plain joints) and, per window sample, rebuilds its settled partner list (`sees`), groups the
  partners into tracks, and for every track scans the whole window again (`at(w)`, a `some` over that sample's
  partners: tracks x samples x partners). A gap is filled by `nearest`, which scans every segment of the partner
  track's pieces per gap sample, and each edge in the gap does that for the whole gap again. `placeOf` finds a
  sample's point by a linear scan from the edge's start on every call. So each sample is worked out once for every edge
  whose window holds it, about 16 times on NYC's short pieces. An edit pays this only for its few edges.
- **ribbonSlots, whole build** (ribbonSlots.ts#lineSlots). In `easeChain`, `at(m)` scans the chain's points from its
  start on every call, and `straight` loops from the chain's start (or end) and skips to the ease. Both run at every
  ribbon change and every stop on the chain: pieces x points per chain, on lines of thousands of points. The lap also
  holds the bands' lazy ribbon walks (lineBands.ts `ribbonAt`, asked from `placeAt`).

## Simplest model and invariant
- **Invariant:** the first state's drawn network is byte-identical to master's, and each fact about a sample (its
  point, its settled partners, whether it sees a partner track, its nearest point on a partner piece) and each chain
  ease is worked out once per call, read by every window that holds it. Work per sample does not grow with how many
  windows overlap it.
- **Why nothing simpler works:**
  - *Draw the first map before the passes:* lines would draw on their own tracks, then jump apart a few seconds later on
    every load, and the first edit would wait behind the passes. The bench's mark would also stop meaning "the map as
    the player sees it".
  - *Store the result in the save:* it is derived from the track's geometry, so it would be a second copy of the
    drawing in every save. Its format is the one T-6402 to T-6404 are changing now, and it differs with the pack switch
    (8800 against a published build). Checking a stored copy against the track costs most of deriving it, and old
    saves have none.
  - *One pass per track chain:* this removes the per-edge window too, but it groups partner pieces per chain instead of
    per window, so a few gaps would be held differently: a change to T-6079's rule that needs a look check. It is the
    fallback if L1's measured lap is still the biggest after it, not the first step.
- Cost: two landings of about 45-60 minutes each, plus a third only if the final run misses (below).

## L1 (T-6269): steadyBeside's whole build, once per sample (fix, about 45-60 min)
0. **Measure first, on the tree before any edit.** Copy artifacts/trainworld/scratch/bench6269c/t6269_laps.mjs to the
   builder's scratch folder, with `TREE` set to its own tree. Have it also print one digest of every typed array in the
   posted state (taken in the `postMessage` stub before it detaches them). Run it twice each for `nyc` and `tokyo`. The
   two runs' digests must match, or narrow the digest to the state's network and say so. Then profile one NYC run
   (`node --cpu-prof --cpu-prof-dir <scratch>`), and write the top self-time functions under `b.corridors` and
   `lines.slots` into notes/T-6269.md. If the profile puts `besideSamples`, not `steadyBeside`, on top of
   `b.corridors`, stop and report: this plan's premise is wrong.
1. lineBands.ts#bands: split the lap. `blap("beside")` after `besideSamples`, and the lap after `steadyBeside` renamed
   `steady` (no tool reads lap names: grep of trainworld/tools and checks finds none).
2. corridors.ts#steadyBeside, all inside one call, nothing kept after it returns:
   - `placeOf`: each sample's point and heading worked out once (one walk per edge, not a scan from its start per call).
   - `ownOf`: each sample's settled partners (records with `settle` 1, in record order) worked out once. A window
     only filters them by its own pieces (`mine`).
   - `ownOf`'s `at`: per track group, whether each window sample sees it, filled in one pass over the window's partner
     lists. The gap scan then reads that array.
   - `nearest`: per sample and partner piece, the piece's closest segment worked out once (its least squared distance,
     the last segment reaching it, and t). A call walks `track` in its given order with today's `d <= best` and box
     test, so ties at a shared joint pick the same piece as now. The box test still runs first, so the hold's two radii
     share one entry.
   Only change what step 0's profile shows costs time. Every change keeps the output identical.
   **Mid-build call (orchestrator 9, 12-13 10:00, r-de27279c):** after the review fix NYC is 10.2% faster (1,826 -> 1,640 ms) and Tokyo 2.6% slower (817 -> 838 ms), digests identical. Master's own two Tokyo runs were 751 and 884 ms, so +21 ms is inside that spread and not a slowdown; L1 passes its stop rule. Finish with the one game run and land.
3. **Stop rule:** in the same session, the step 0 runs again after the edit (2 each). The `beside` + `steady` sum must be
   under master's `b.corridors` from step 0 on both saves, and the digests must equal master's. A differing digest means
   a slip: stop at the first one and report it. If `steady` is still the biggest lap of the first build after the change,
   report the profile; the chain model is the next landing, with its own plan.

## L2 (new task): ribbonSlots' eases read only the points near them (fix, about 40-50 min)
- Line: loading. Title: "A saved game's line slots work each ease out once". Goal: `lines.slots` on NYC and Tokyo
  below master's in the same run, with the same knots.
- ribbonSlots.ts#lineSlots, inside `easeChain`: `at(m)` finds its segment by a binary search on the chain's metres
  (`geo.m`, which never goes down along a chain, so the first index found is the one the scan finds). `straight` starts at
  the first point past `g0` on its side, found the same way, and stops within `L0` as now.
- At most one more exact fix that L2's own step-0 profile names inside `lines.slots`. It stays out of `placeAt`,
  `valAt`, `sweepKnots` and the pieces of `easeChain` T-6403 rewrites (`same`, `put`, the pack-move step). The report
  names the fix.
- The same harness, digest and stop rule as L1 (the `lines.slots` lap against master's, from the same session).
- **Shared with T-6402 to T-6404:** `easeChain` (T-6403 L2 rewrites parts of it). T-6402, running now, changes
  ribbonSlots.ts only in its import line and `M_STEP`, so nothing collides. Launch L2 now, in parallel with L1 (different
  files), and land it before T-6403 launches. If T-6403 has started by then, L2 waits for it and rebases.
  L1 shares nothing with them (corridors.ts). Its lap split is two lines in lineBands.ts#bands, a different place from
  T-6403's `FIT_UNITS` and `ribbon.pitch` edits.

## After both: the task's own stop rule
One held run of the T-6269 steps script (a Sonnet bench builder, as the probe's Part A, about 25 min, 4 cores): v0472
on the original saves, a master dist from before L1 and the head after L2 on the re-saved ones, ABBA, 2 runs, trips on.
Done when the head's re-saved first map is within 20% of v0472's in that run (the task's goal) on NYC and Tokyo, and
under the pre-L1 master's. If one save misses, L3 is planned from that run's laps (rows' `sSamples`, the WASM
`run_polyline` and `run_bends` per line, whose share v0.4.7.2 also paid in some form), not before.

## Readers, from a search (one owner: corridors.ts#steadyBeside for L1, ribbonSlots.ts#lineSlots for L2)
- steadyBeside's callers: lineBands.ts:801 (the only production one); corridors.test.ts:51, :80-81, :103-104, :120-121,
  :153-154, :174, :186-187, :200, :203, :212, :215, :225-226. Its output (`Beside`) does not change shape.
- Inside it: `placeOf` corridors.ts:998 (called at :1008); `geoOf` :1011, :1021; `nearest` :1076 (hold, pack on only),
  :1093 (gap); `settle` :1035, :1047; `at` :1063, read at :1084, :1086; `ownOf` :1114.
- besideSamples is also read by workers/clockPost.ts:91 (the schematic diagram); untouched.
- easeChain: ribbonSlots.ts:461-462; `at` :504, read at :515; `straight` :512, read at :563; `geoOf` :505, :513.
- The laps: `bandLaps` copied into `cs.timing` "b." keys at workers/clockMain.ts:931; `blap("corridors")`
  lineBands.ts:822; `lap("lines.slots")` networkLines.ts:1119. No tool or check reads a lap by name.

## Deletes
- L1: `placeOf`'s scan from the edge's start per call; the window's per-track `some` over each sample's partners;
  `nearest`'s second segment scan of a piece for the same sample.
- L2: `at`'s and `straight`'s scans from the chain's start.
- Nothing else: no switch, no tool, no lap reader. The step-0 scripts stay in the builder's scratch.

## What the player will see
A saved game opens to its map sooner, on every load: about a second sooner on a New York or Tokyo sized network,
less on small ones. Nothing on the map changes. The lines, their places side by side and the Traffic view are drawn
from the same numbers as before. Edits on shared track may show up a little sooner too (the same work, done for fewer
pieces), but no figure is claimed for that. One changelog item once the final run confirms it, not per landing.

## Edit time
No whole-world scan inside a loop over stops, pairs or lines is added, and no cache is skipped. The memos live for one
call: an edit's call on its few edges builds small ones, and they are dropped when it returns. No whole-save work per
edit or preview.

## Derived state
None. Nothing outlives a call, and `?patch=check`, t4153-net and the digest compare against a fresh build.

## Production files
- L1: `trainworld/app/src/map/corridors.ts#steadyBeside`, `trainworld/app/src/map/lineBands.ts#bands`;
  `trainworld/notes/T-6269.md` (profile table)
- L2: `trainworld/app/src/map/ribbonSlots.ts#lineSlots` (plus the one profile-named function, listed in the report);
  `trainworld/notes/T-6269.md`
- No docs: no rule changes.

## Done commands, tests, fixtures (each landing)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm` (the Node harness loads the tree's WASM)
- `node <scratch>/t6269_laps.mjs nyc` and `... tokyo`, 2 each, before the first edit and after (the stop rule). Saves:
  artifacts/trainworld/scratch/bench6269c/resaved-nyc.save, resaved-tokyo.save. The profile run adds
  `--cpu-prof --cpu-prof-dir <scratch>`. If Astra's sandbox refuses a scratch script or the flag, stop and ask.
- `npm run test:ts --prefix trainworld/app -- src/map/corridors.test.ts` (L1) or `-- src/map/ribbonSlots.test.ts` (L2):
  every shape passes unchanged. That covers the hold, the gaps, the T-6181 reach and edits against whole at unit scale.
  No new unit test: the digest on two real saves checks "identical" better than a new shape would.
- `node trainworld/checks/t4153-net.mjs 2 12 nyc` (kept against whole after edits, with `?patch=check`).
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- Budget row: Loading, memory. The orchestrator's bench builder runs 1 perf_bench NYC after L2 with the final steps run.

## Estimate and builder
- Similar: T-6261 plan 3 (corridors' edit path, +124/-59) 23 + 16 + 17 min; T-6275 (+10/-8) 20 + 17 min; T-6273
  (slots per moved line, +73/-36) 11 + 14 min; T-6342 Astra run 15 min.
- L1 45-60 min (step 0 about 15, edits about 20, checks and reruns about 15). L2 40-50 min. Final held run about 25.
- **Seconds each should take off** (estimates from the code and the Node laps at 0.7x; step 0 replaces them):
  - L1: NYC about 0.8-1.2 s of 9.4 s (9-13%), Tokyo about 0.3-0.5 s of 8.4 s (4-6%).
  - L2: NYC about 0.5-1.0 s (5-10%), Tokyo about 0.4-0.8 s (5-10%).
  - NYC likely meets the goal on L1 alone. Tokyo needs both.
- Builder: Astra (both). Each is exact work on known functions, checked by a digest and a lap.

Ask Anita: none.

VERDICT: simplest. Same output, each sample and ease worked out once per call. The per-chain model is simpler still in
the work it does, but it changes T-6079's hold rule, so it waits for L1's measurement.
