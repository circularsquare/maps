# T-6837 plan: a line's speed table is kept when only its trains' times moved

**Call made mid-build, 12-20 21:44 (orchestrator, to t6837):** Review findings: C:\Users\anita\projects\maps\artifacts\trainworld\review\t6837-review.md. Read it and fix its one finding; everything else passed. PLAN CHANGE accepted by the orchestrator: remove bit 9 (has_geom) from LineMoney::flags in sim/src/track/wasm/kept.rs (and its comment), and keep only the svc_geom check in meta_rows_of. The noted list already names every line that can go stale, and bit 9 adds a scan of every line's segments on refreshes while an edit is owed. The drop_stop test must still pass without bit 9. If it fails, stop and report which line was not noted; don't put a flag back. Extend that test to compare line_phase_stamp too, since the review found nothing checks it.

**Call made mid-build, 12-20 22:34 (orchestrator, to t6837):** The landing's rebase onto master stopped on conflicts in sim/src/track/wasm/kept.rs and service.rs; your tree is mid-rebase. Resolve them keeping master's changes and your one svc_geom rule (every reader of a line's rows goes through it, any new one on master included), then run: node trainworld/checks/agent-tree.mjs continue t6837. Then the closing checks.

Read-only plan against master (after T-6807's e2ce05abb). Serves Performance (the Edit speed line, goal P2 as tagged).
Makes no goal less true: no refusal, no rollback, nothing drawn changes.

Evidence: T-6807 probe 2 (notes/T-6807-probe2.md, NYC, `--runs 3`): on the end drop of line 1, samples 1-3 alike, 108 of
109 lines fail `samePhasesOf` in the speeds loop (`w.speeds` 108, `n.speeds` 40-49 DEV ms); a middle drop fails none.

## Why nearly every line's speed table is remade (from code)

- The speeds loop (`networkLines.ts#buildSpeeds`) keeps a line's speeds by a fast gate (its own phase table is the same
  array, `sameMetaOf`), else by `samePhasesOf`, a bit compare of the line's SPEED_LEVEL phases. A phase is four words,
  `t, s, v, a` (`service.rs#push_phases`). `samePhasesOf` compares all four, and `sameMetaOf` compares the trip seconds.
- What the speeds read is only `s, v, a` and each run's count and length: `speedAt` (networkEval.ts) and `phaseFinder`
  read words 1-3, `lineTrainSpeeds` reads the meta count and length. `phaseDelta` already skips `t` for this reason.
  **A phase's time never reaches a speed table, but it decides whether the table is remade.**
- On an end drop the sim retimes nearly every line: the line's ends change, so `build.rs` resets its `end_wait`
  (T-4442's `same_ends`), its round trip and fleet move, and the settle steps every line in its sharing closure. On NYC
  that closure is the whole subway (109 lines; the one left out is likely the line sharing nothing). Their stop holds
  move, which shifts `t` after a stop and leaves `s, v, a` alone. A middle drop keeps the ends: nothing retimed, 0 lines.
- Probe 2's `speedsMade` fits: 106 entries made per end drop, about line 1's own path (its start drop moves every
  entry's distance along). If the other 107 lines' `s, v, a` had moved, their entries would have been made too. Not
  conclusive: an entry remade with no kept table (`phaseDelta` null on a count change) is not counted. Step 1 settles it.

So the remake is not genuine for the speeds, only for the timetables. Whether the sim should retime 107 far lines on an
end drop is a separate question (see "Not asked for").

## Simplest model and invariant

**Invariant: a line's speed table is a function of its path, windows, strokes, building, and its SPEED_LEVEL phases'
places and speeds (`s, v, a`, count, run length). Time (`t`, trip seconds) never enters the speeds cache.**

One owner: the two compares that guard the cache (`samePhasesOf`, `sameMetaOf`) compare exactly what the table reads,
as `phaseDelta` already does. Nothing new is stored: the kept `LineSpeeds.ph` keeps whatever `t` it had, and no reader
of it reads `t`.

Why nothing simpler, and why not "store once in the sim": a sim-side "speed stamp" per line (hash of slot 3's `s, v, a`)
would be one owner too, but adds a WASM function, a protocol field and a `ClockRender` map for a compare the app already
makes in one pass over the same words. The cost was never the compare; it was the remake after it (the `speedPhases`
copy, `phaseDelta`, `lineTrainSpeeds`' per-entry keep walk, for 107 lines). Fixing the sim so far lines are not retimed
would cut more (the rows read of 108 phase tables too), but it is a trip-timing change with its own figure diff, and
whether the retime is right is not settled. Out of this task.

Track rules: 0 rows added, 0 removed (an app cache rule, no track behaviour).

## Build (one Sonnet tw-builder, own tree, budget row "Edit speed")

**Step 1, probe (at most 15 min).** Scratch counters in `buildSpeeds` only (removed after): for each line that fails
`samePhasesOf` and has a kept `sp.ph`, compare it with `speedPhases(l.id, r)` and count it in one class: (a) count or
run length differs, (b) only `t` words differ, (c) some `s, v, a` word differs. Also the largest `t` shift in class (b)
(for the follow-up question). One `bench_hold.ps1 -Cores 4` run in the tree:
`node trainworld/tools/edit_bench.mjs --save nyc --only order --steps --runs 3 --no-ledger`. Read all three end-drop samples.

Go/stop:
- Class (b) holds most of the 107 lines other than line 1: **go** to Step 2.
- Class (c) or (a) holds most of them: the speeds really change; the remake is genuine. **Stop**, report the classes
  and the largest `s`/`v` moves, no code change. The sim retime question goes to the orchestrator.

**Step 2, change (about 10 min).**
- `map/networkLines.ts#samePhasesOf`: compare the count and run length as now, and per phase only words 1-3 (`s, v, a`).
  Its comment says the invariant (time is not read by the speeds).
- `map/networkLines.ts#sameMetaOf`: compare count and length, not the trip seconds (speeds never read them).
- `LineSpeeds.ph`'s comment (or `speedPhases`'): its `t` words may be from an older timing and are never read.
- Remove the Step 1 counters.

**Step 3, measure and check (about 15 min).** One `bench_hold.ps1 -Cores 4` session, `edit_bench --save nyc --only
order --steps --runs 3 --no-ledger`, the tree then master (the main tree's own Vite), back to back.
Stop rule: the tree's end-drop `w.speeds` must be at most Step 1's class (a) + (c) count plus line 1, against master's
108 in the same session, and the tree's end-drop `n.speeds` median must be below master's. If not, stop and report.
Then the game run with `?patch=check` (below), typecheck, gates.

## Readers, from a search (master)

| Thing | Owner | Readers, and what this plan does |
|---|---|---|
| phase words `t, s, v, a` | service.rs:766 `push_phases` | networkEval.ts:24, :27 `speedAt` (s, v, a); networkLines.ts:296, :300-302 `phaseFinder` (s, v, a); :220 `phaseDelta` (s, v, a); :336 `samePhasesOf` (all four: now s, v, a). Train positions read `t` from `r.phases` itself, untouched |
| `LineSpeeds.ph` | networkLines.ts:1391 (`speedPhases` :341), stored :1415 | :1374 `samePhasesOf`, :1391 kept when same, :1393 `phaseDelta`. None reads `t` after this plan |
| `LineSpeeds.meta` | networkLines.ts:1384 `metaOf` (:308) | :1369 `sameMetaOf` (now count, length), :1393 `sameRunLens` (length). Unchanged otherwise |
| `samePhasesOf` | networkLines.ts:327 | :1374 only |
| `sameMetaOf` | networkLines.ts:317 | :1369 only |
| `netWork.speeds`, `speedsMade` | networkEdges.ts:50, networkLines.ts:268, :1386 | edit_bench `--steps` (`w.speeds`), network.ts:217 reset. Unchanged |

## Deletes

- The `t` word compare in `samePhasesOf` (every fourth word).
- The trip seconds compare in `sameMetaOf`.
- Step 1's scratch counters.

## What the player will see

Removing a line's end stop shows up a little faster on big saves: on NYC the ~40 ms (DEV) spent working out the train
speeds of every other line again goes. Any edit that retimes far lines without moving their trains' speeds gets the
same. Nothing drawn changes; `?patch=check`'s whole-build compares stay clean.

## Not asked for

- An end drop on NYC shifts the timetable of nearly every subway line by a little (the end stand reset re-settles the
  whole shared network). Should a sim task look at whether far lines should be retimed at all? It would also cut the
  rows read of 108 phase tables per end drop, but it changes trip timing and needs a figure diff. Step 1's largest
  `t` shift says how big the shift is.

## Edit time and derived state

Removes work. No scan in a loop over stops, pairs or lines, no cache skipped, no whole-save work per edit (the compare
already runs per failing line; it now passes). Derived state: none new. The cache key narrows to what the table reads.

## Production files

- `trainworld/app/src/map/networkLines.ts#samePhasesOf#sameMetaOf#LineSpeeds`
- No sim, no docs, no test file. Changelog: "Removing a line's end stop shows up faster", area lines (fold with
  T-6807's item if it is still unreleased: `--note` "same wait as T-6807").

## Done command, tests

- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change fix`.
- No new unit test: a kept table that should have changed shows in `?patch=check`'s whole-build compare, which already
  covers speeds (`selfTest.ts` fault "speeds").
- One game run, NYC (`T-007-real-nyc.save`), `?patch=check`: drop line 1's end stop from the group panel, then undo. No
  `T-6077 check` or whole-build compare error (the T-4149 line-5 error is master's, filed separately). Look at the speed
  colours once.
- Bench: Step 3's session is the Edit speed row's one run.

## Estimate and builder

Expected saving: `n.speeds` on the end drop from 40-49 DEV ms to about the middle drop's (a few ms). Against the end
drop's wait after T-6807 (about 400 ms built, dist, not yet measured), that is roughly 30-40 ms built, about 8-10%.

About 40 min of one agent: 15 for Step 1, 10 for Step 2 (a few lines, like T-6804/T-6816 at 8 min each), 15 for the bench
session and game run (T-6807 rewrite 6's Sonnet build, same shape: 32 min). Builder: Sonnet tw-builder (app cache code,
no track rule, success read off the bench).

VERDICT: simplest (two compares narrowed to what the speed table reads; no new state, no sim change). Probe first.
