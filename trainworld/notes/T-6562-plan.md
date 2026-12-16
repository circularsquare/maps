# T-6562 plan: hover and apply work only on touched track (landing 7 of 12)

**Call made mid-build, 12-15 20:57 (orchestrator, to t6562):** Diagnosis dg6562 (Neon, r-99aa3f88): not a fault in 7a. t5202_exact_stop_check_scoped_to_affected_lines injects stale exact-stop data by hand; under 7a the injected line_plats entry survives an unrelated edit, and your move of the corruption into line_runs made step 3 mark l1 broken, which your restore left broken, so step 4 mends l1 and reports [0,7,0] beside l2's [1,1,0]. Rewrite the fixture so it lays the stale state the way the game does: break l1's pinned platform at B1 with set_tracks_way before step 1, run steps 1-3, then flip B1's track back with set_tracks_way before step 4 so l1 mends cleanly. Keep every expected result unchanged (I-T7). Then the full Rust suite (agent_cargo.py test --full), agent_cargo.py check, gates, and report with Fate: done. A failing test: fix your own code; ask before you change any expected result.

**Call made mid-build, 12-15 21:10 (orchestrator, to t6562):** Orchestrator: your full run at 02:10Z still fails t5202_exact_stop_check_scoped_to_affected_lines alone. Don't run the full suite again until that one test passes by name (agent_cargo.py test t5202_exact_stop_check_scoped_to_affected_lines). Rewrite its setup as the diagnosis says (break l1's pinned platform at B1 with set_tracks_way before step 1, flip it back before step 4), keep every expected result. If it still fails by name after two tries, stop and report the failing assertion and your read of it.

Written 12-15 against master a94a60e42 by p6562 (Opus, read-only). Design: notes/edit-independent-of-save-size-2026-12-14.md
sections 2, 4 and 6. T-6559 (landing 4, tree t6559) is not on master: where they meet (`derive_with`, the answered path
`add_route` takes) this plans against notes/T-6559-plan.md. Paths are under `trainworld/sim/src/track/`. No code was changed.

## Measured (her North America save, day 640; Node, one core, 13 of 14 cores claimed elsewhere)
A CPU profile of the sim with function names (the agent-profile WASM of tree t6583: master's 20d71f182 sim plus test
helpers and small edits in ends.rs, crossings.rs, rebuild.rs; about 1.4x slower than release: hover 29 ms here, 21 in release). Scripts, logs and breakdowns:
`artifacts/trainworld/scratch/p6562/` (`prof.mjs` runs the clicks, `an.mjs` and `kids.mjs` read the profile).

| Mean per action, agent build | Hover, open ground | Hover, on from a built end | Hover, across built | Apply, open ground | Apply, built end | Apply, across built |
|---|---|---|---|---|---|---|
| Total | 30 ms | 85 | 28 | 228 | 315 | 209 |
| `derive_with`, all passes | 27 (89%) | 78 (91%) | 26 | 17 | 62 | 15 |
| of which `refresh_line_views` | 9 | 24 | 9 | 5 | 17 | 4 |
| of which stub turns (`compile_stub_turns`, inlined) | about 11 | about 30 | about 10 | about 5 | about 18 | about 5 |
| `back_watch` (real edits only; 90% `way_beside`) | 0 | 0 | 0 | 8 | 21 | 6 |
| `route_cycle` retrying broken lines (`rederive_ops`) | 0 | 0 | 0 | 204 (90%) | 237 | 190 |

- "Apply" is `apply_checked_inner`, the part of a click T-6559 keeps. The rest of master's click (631 ms here) is
  `commit_with`'s whole cost sums and services, which T-6559 removes (`total_and_built_cost` alone 412 ms a click).
- Every derive pass (an apply has 2 to 8; a hover 2 to 6, its route planning's sketches included) rewrites every
  rail line's views and compiles every single track's stub turns in the save. That is the hover.
- Every click that adds track retries all 22 broken lines (`impact.rs#affected_lines`: `allow_mend && adds_track`),
  even 30 km from any of them. That is the apply.
- **Track parts on that save** (`parts.mjs`): 166 separate networks, the biggest 1,164 nodes. All 22 broken lines have
  their stops in one part each; 8 in the biggest. So a click in open ground or across track touches no broken line's
  part, and one on the biggest network touches 8.
- Small, left: `spread_all` (0.1 ms a hover), `partial_cost`, `Frozen::capture` (0.2 ms an edit), `maybe_compact` and
  `busway_key` (no samples), `bus::lines_touched` (returns at once for track clicks), `any_one_way` (0.1 ms a call).
  Guessed, not separable here: `derive_with`'s own 12% (the crossing list's filter and full sort sit in it).

## Simplest model and invariant
**I-T7: everything a derive or an apply works out again from the network for the whole save (stub turns, line views,
which broken lines to retry) depends only on track joined to it. So an edit works out again only what lies in the track
parts it touched, found by one walk from the nodes it touched; what lies in other parts keeps its stored result.**
- One helper, `Network::track_part(seeds)`: a walk from `seeds` over live pieces through every node (as `joined_by`
  walks, anchors joined to their piece's ends), returning the nodes reached (anchors on reached pieces included) and the
  pieces reached. Its cost is the size of the parts touched: nothing for open ground, 1,164 nodes at most there.
- **Stub turns are stored once per single.** `compile_stub_turns` today is a loop over every single (`stub_at`) and
  then one sort and dedup. Each single's own entries become a stored part (`stub_parts`, keyed by single); the table
  the readers search is their merge: concatenated in ascending single id, then exactly today's sorts and dedups (so
  ties come out as today). A derive recompiles the parts of the singles among `track_part`'s pieces (and drops those of
  singles that died or stopped being single), and merges only when one changed. Why parts are enough: `stub_at`,
  `stub_walk`, `stub_links` (`passing_loop_end`, `on_loop`), `to_first_stop` and `edge_limits` read only pieces,
  nodes and stations joined to the single. Why not a tighter corridor (double track up to a station): `on_loop` reads
  single track beyond a loop's far end, so a corridor rule is easy to get quietly wrong; parts are a few percent of
  this save. The I0 rule stays: the table is empty while `compile_piece` runs, and merged after.
- **Line views follow their stops.** A line's `line_plats`, `line_ones` and (new) `line_beside` (= `way_beside`, the
  90% of `back_watch`) read its runs and its stop stations (`side_places`, `station_places`, `can_one_stop`,
  `way_limited`). A derive rewrites them for `t.lines` and for every rail line with a stop (`line_stops`, or a run
  stop's `node` or `serves`) among `track_part`'s nodes: one pass over the lines' stops with a binary search each,
  skipped when no reached node is a station. The rewrite moves above the broken-flags block so `back_watch` reads fresh
  flags. `back_watch` reads `line_beside` instead of calling `way_beside`; it still calls `any_one_way` as today
  (`edit_scans_real_nyc` asserts it is counted).
- **A broken line is retried by an edit that touched its part.** A failed route search reads only track joined to its
  stops, so it gives the same answer until an edit changes something in a part one of its stops is in.
  `affected_lines` puts a was-broken line in the pool for mending only when one of its stop nodes (as above) is in
  `track_part` of the edit's nodes (the `edges` and `nodes` it already gathers, both ends of each edge). Same gate
  (`allow_mend && adds_track`), same result for every line it keeps; the walk runs only when some line was broken.
- **`Bridged` candidates by index.** The loop over every line (`check_line` on each before testing `on_laid`;
  `affected_lines`' `check_line` time is about 3 ms a built-end hover, guessed mostly this loop) takes only `lines_on_edge` and `back_over` of the `laid` pieces and of the crossover's slot pieces,
  then the same tests. A line uses a piece only if its path or kept return runs over it.
- **Why nothing simpler:** a cheaper whole pass still grows with the save; part labels kept between edits would need
  repair on deletes and trial rollbacks, where the walk keeps nothing; recording each failed search's reach changes the
  hottest code (`route_cycle_search`, `hop_time`) and on this save comes out the same as the part. Mending only at
  Construct: she would see a repaired line stay broken.

## Two landings (two tasks; the orchestrator files 7b)
**7a, T-6562: every derive pass works out stub turns and line views for the touched part** (the hover; every apply pass).
- net/paths.rs: new `track_part`; `back_watch` reads `line_beside`.
- stubturn.rs: `stub_part(s)` (today's per-single loop body), `merge_stub_parts`; `compile_stub_turns` stays as the
  proof's whole reference (cfg(test)) and for nothing else.
- net/derive.rs `derive_with`: replaces the stub clear-and-compile with: clear the table before `compile_piece` (I0),
  then `track_part(nodes ∪ t.stations)`, recompile the reached singles' parts, drop dead ones, merge if any changed.
  Replaces `refresh_line_views` with the per-part rewrite, moved before the broken-flags block. Line-only sketches
  (`recompile_stubs` false) touch neither.
- runs.rs: `write_line_views` also writes `line_beside`; `refresh_line_views` stays for `migrate_runs` (load).
- net.rs `Network`: `stub_parts`, `line_beside`; net/store.rs `new`, `grow_lines`; net/edit.rs `set_line`'s clears.
- Proof in every sim test (cfg(test), at the end of `derive_with`): the merged table equals `compile_stub_turns` from
  scratch, and every live rail line's three views equal a fresh `write_line_views`. If that slows the full suite by more
  than a fifth, gate it as `invariants::on()` gates the others.
**7b, new task (line edit-speed): an apply retries only the broken lines whose part it touched.**
- world/impact.rs `affected_lines`: the mending gate and the `Bridged` candidates above.
- Proof in every sim test (cfg(test), in `affected_lines`): every was-broken line the part rule left out still has no
  route (`CycleInput::filled` then `route_cycle` gives None), as `rederive_ops` would have found.

## Readers, from a search (owner of each thing)
- `stubs` (owner: `derive_with`, through `merge_stub_parts`): written derive.rs:186, :228, stubturn.rs:136; read only
  through stubturn.rs's accessors :333-:470 (`entry_track` 27 call sites, `stub_w` 4, `wrong_slow` 4, `stub_shunt_out_ok`
  5, `stub_from`/`stub_steps`/`wrong_cost`/`stub_move_ok`/`stub_shunt_in_ok` 3 each, the rest 1-2). Unchanged API.
  New `stub_parts` (owner `derive_with`): read only by `merge_stub_parts` and the proof. Default: store.rs:67.
- `compile_stub_turns`: derive.rs:228 only.
- `line_plats`/`line_ones`/new `line_beside` (owner: `write_line_views`): written edit.rs:434, :436-437, :473-474,
  runs.rs:1243-1244, derive.rs:346 (via `refresh_line_views`), migrate_runs.rs:214; pushed store.rs:513-514; read
  store.rs:958-967, legacy.rs:289, platgoal.rs:95, :117, service/build.rs:123, wasm/platforms.rs:272,
  migrate_runs.rs:203.
- `way_beside` (owner: perdir/paths rules, writer of `line_beside`): paths.rs:319; test oneway_tests.rs:431.
- `back_watch`: derive.rs:328, history.rs:1486; tests invariants_tests.rs:563, lanes_tests.rs:372-373.
- `affected_lines`: reroute.rs:176 only. `Frozen.broken` read impact.rs:184, :194, :197, :229, :243, :281, :328, :345.
- The same part walk exists in `joined_by` (paths.rs:405; callers wasm/lines.rs:1115, :1302): left, named for the
  code health review.

## Deletes
- From the production path: `derive_with`'s `self.stubs = Default` + whole `compile_stub_turns` call, and its
  `refresh_line_views` call (both replaced, the whole versions kept as described).
- `back_watch`'s per-line `way_beside` call. `affected_lines`' loop over every line for mending, and its loop over every
  line for `Bridged`.

## What the player will see
Drawing track on a big save keeps up better: the ghost follows the pointer more closely, and a click in open ground or
across a running line shows up sooner. On her North America save the sim's part of a hover is about 21 ms today; after
7a it should be a few ms in open ground and a fraction of today next to built track (estimates; the bench gives the
figures). After 7b, a click away from broken lines no longer retries the save's 22 broken lines (about 140 ms in release
of the click T-6559 leaves); one on the biggest network retries its 8. Broken lines still mend at the edit that fixes
them, and nothing about trains, trips, prices or what can be drawn changes. No new player text. Changelog, area track:
7a "The track ghost follows the pointer more closely on big saves"; 7b "Drawing track away from broken lines shows up
faster on big saves".

## Not asked for
Nothing in the build needs her answer. Ideas for later: a tighter corridor than the part for stub turns (only worth it
on a save that is one continent-wide network; the guard will say); keeping the crossing list sorted instead of
re-sorting it every derive.

## Edit time and derived state
- Adds no whole-save work: the walk and everything after it are the size of the parts touched; the lines' stop pass is
  one binary search per stop and skipped without a station. Takes out, per derive pass, every line's views and every
  single's stub turns, and per click every broken line's route search outside the touched parts.
- Derived state: `stub_parts` (per single) and `line_beside` (per line), both written only in `derive_with` (and
  `set_line` for the views), rebuilt whole on load (load's derive touches everything). The proofs compare both with a
  whole rebuild after every derive in every sim test.

## Production files
- trainworld/sim/src/track/net/paths.rs#track_part#back_watch
- trainworld/sim/src/track/stubturn.rs#compile_stub_turns#stub_part#merge_stub_parts
- trainworld/sim/src/track/net/derive.rs#derive_with
- trainworld/sim/src/track/runs.rs#write_line_views#refresh_line_views
- trainworld/sim/src/track/net.rs#Network
- trainworld/sim/src/track/net/store.rs#new#grow_lines
- trainworld/sim/src/track/net/edit.rs#set_line
- trainworld/sim/src/track/invariants_tests.rs (the 7a proof's helper, if it lives there)
- 7b: trainworld/sim/src/track/world/impact.rs#affected_lines, trainworld/sim/src/track/world/impact_tests.rs (new test)

## Tests (what each must show) and done command
- 7a: the proof above, in every sim test. One new test in wasm/stubturn_tests.rs: a blueprint drawn in open ground beside
  a fixture with a crossover single recompiles no single's part (count with `scans::count`), and one drawn on from that
  crossover's track recompiles it, the table equal to a whole compile both times.
- 7b: in world/impact_tests.rs, copy `t5417_mended_and_undo_exact`'s fixture (two stubs, line B broken across them):
  a route in open ground far off runs no `route_cycle` (`scans::take()[Scan::RouteCycle]` is 0 across the click) and B
  stays broken; the joining route still mends B (that test unchanged).
- Any existing test whose expected result changes: stop and report it (none expected: results are the same by I-T7).
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `agent_cargo.py wasm` then
  `node trainworld/checks/boot-smoke.mjs --city nyc` and `node trainworld/checks/held-saves.mjs` (the load path derives
  through this), `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change refactor`.
- **Bench (the orchestrator's builder, core hold, tree and master back to back in one session), each landing:**
  `powershell -NoProfile -ExecutionPolicy Bypass -File trainworld/tools/ops/bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --only ghost,track --save nyc,C:/Users/anita/Downloads/trainsworld-north-america-day-640.save --runs 3 --label T-6562a"`,
  then master's run and `--compare`. Beside it, sim only: `node artifacts/trainworld/scratch/p6562/prof.mjs <that save>
  <tree's WASM folder>` against master's folder (no `--cpu-prof`). Stop rule: on her North America save the tree's
  ghost answer time (7a) and "track piece: shows" (7b) below master's of the same session; NYC no worse than master's.
  Budget row: Edit speed.

## Estimate and builder
Neon (all sim/ work). 7a about 90 min (+150 lines over 7 files and the proof; like T-6537, +193/-156), 7b about 60 min
(+60 lines in one file and a test; like T-6522, +86). Both after T-6559 (7a shares `derive_with`; 7b changes what the
answered click T-6559 gives `add_route` pays). Overlap: t6559 (derive.rs, history.rs), compile risk only.

VERDICT: simplest
edit time ok
derived state: stub parts per single and a one-way flag per line, written only by derive, proved against a whole rebuild
visible: the track ghost keeps up on big saves; clicks away from broken lines answer sooner
