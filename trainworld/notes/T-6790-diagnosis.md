# T-6790 diagnosis: 'stop click, added: line path' 787 ms (2026-12-17, read only)

Code, ledger and git only; nothing built or run.

## What the number is
- edit_bench.mjs:736-738: with Edit stops on the save's biggest rail line, the camera centres on its middle stop and the
  bench presses it twice (remove, then add back). `line path` = `built` in `editsOf` (:252-283): from the pointerdown to
  the first frame drawn after the first `r.setNetwork`/`setService`/`staged` that follows the edit's `applied` word.
- So it covers: the sim's apply (`toggle_stop` -> `add_stop` -> `commit_runs` -> `commit_line_in` (tries
  `quickest_runs` first, then `commit_order`) -> crossovers.rs ~1607 `lay_line(UntilClosed)` -> turns.rs `lay_input`),
  the rows sent first (`rowsSoon`), the follow-up (clock.worker.ts:826 `later`; clockFollowUp.ts `stepThenRun` runs the
  boarding `editSteps` first, then `followSteps` posts `state(false)` with the net), the worker's line build
  (networkLines/lineBands/corridors/ribbonSlots), the page's take and `setNetwork`, one frame.
- Dev build. No `--dist` in that run (hash `fd01caec`, no perf-build label), so Vite dev serves the JS; the WASM is the
  full release profile (`snap_wasm.py --if-light`). The 12-06 baseline was the same kind. Dev-only JS on this path:
  the invariant sweep (clockInvariants.ts), `dev.checkPatched`, and line packing (`PACK_LINES`, lineBands.ts:25: dev
  and 8800 only, so players never run it).
- Bench usage slip: `--only 'stop click, added: line path'` selects nothing (`want()` matches group names). Use `--only stop`.

## First: the 787 may be noise (one sample, cores 48% busy before the game)
Same-build spread in the ledger (NYC, quiet pass, added line path, ms):
- 00be8e52 (12-13): 382 in one run, 794 in the next. 422bc299 (12-16): 509, then 400/436/407, then 293/275/223.
- 11290e3a (12-15): 1525. Removed samples on one build run 196-923.
- Last master runs before fd01caec: d98cb6e3-based (bbb4c865+changes, 12-16) 316/411/296 and 247/323/371.
So the 12-06 range was still being met on 12-16. If the slowdown is real, it landed in d98cb6e3..fd01caec
(480 commits, about 30 on this path). The same run's slower rows (station built +36%, drop an end stop +59%) are also single samples.

## Suspects, ranked
1. 023e16043 (T-6705, 12-16 22:43, sim): every `lay_input` (every rail stop add, possibly twice through
   `commit_line_in`'s `quickest_runs` try) now, when nothing more is laid, re-runs `existing_cycle` after unlaying and
   calls `lay_far_end` -> `far_end_turns` (serve walks of both runs). On a line with a far end no candidate fixes,
   every candidate piece costs a `sketch_partial` + `route_cycle` + unlay, on every edit of that line. Release WASM,
   so players pay it too. It fits add (+103%) and drop an end stop (+59%) more than a middle removal (+25%).
2. Worker line build: bc4da4731 (12-16 08:44, ribbonSlots +175 lines: per-stroke `tracks`/`drawn` compared with
   `sameBytes`, `railMean` per covered sample when packing, which is dev only) and f29eb14eb (T-6774's layout in world
   units, landed 2 minutes before fd01caec). These would slow add and remove alike; most other edits in the same run got faster.
3. 076f290da (T-6767, 12-17 00:43, dev only): the sweep now never ends. Every 200 ms tick while quiet it checks one
   line in full: `check_invariants_lines`, `line_polylines_of`, stand points, `drawnJoinBreaks`, `linesDiffer`. Before,
   a tick checked one line's sim invariants, and the drawn check ran once per lap. The bench presses after about 1 s of
   quiet, so a press can wait behind a slice (T-6767 timed one NA line's slice at 281-308 ms). Random, so it would
   widen the spread. It can't be the whole story: the spread was already there on 12-13.

## Cheapest confirmation (builder, 4 builds, `--only stop --runs 3 --steps`)
1. fd01caec. If its three samples sit in 250-450, close T-6790 as noise: no fix.
2. d98cb6e3, the same day's base.
3. 023e16043^ and 4. 023e16043, only if fd01caec is still slow.
`--steps` splits each click (`splitOf`): `apply` up means suspect 1; `network wait` up means suspect 2; `queue` with
`behind: invariants sweep` means suspect 3. That split may settle it without builds 3-4.
Worth a second look: fd01caec with `--dist` (a production build) takes the dev-only work out of the number.

## Fix sketches, by owner
- Suspect 1, sim/src/track/wasm/turns.rs (`lay_input`, `lay_far_end`), with mend.rs and net/validate.rs: lay far ends
  only for a line whose ends this edit changed, and skip the second `existing_cycle` when nothing was unlaid. Storing
  "no fitting candidate" per line would be state to keep in sync, so prefer the first. No overlap with T-6788's files
  (net.rs, net/costs.rs, net/store.rs, wasm/links.rs, wasm/money.rs) or T-6784's.
- Suspect 2, app/src/map/ribbonSlots.ts, networkLines.ts, lineBands.ts: compare strokes by key and track index before
  the bytes, and keep `railMean` per edge, not per sample. This is next to T-6784's network.ts and networkEdges.ts
  (`SlotRails`, `railProfile` live in networkEdges.ts), so wait for T-6784 to land.
- Suspect 3, app/src/workers/clockInvariants.ts: dev only. Sweep once after a game opens and the changed lines after
  each edit, then stop, so no slice runs while a player could click. No overlap with T-6784 or T-6788.
