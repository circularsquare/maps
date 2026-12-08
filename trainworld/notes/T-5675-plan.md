I couldn't save the plan file because Write is turned off in this session. The plan is below; the orchestrator should save it as `trainworld/notes/T-5675-plan.md`. Nothing was run: everything comes from reading master (after T-5814, ae097731e) and `git diff master` in `.tw-trees/t5674`. "tree" marks line numbers from T-5674 Round 2, which hasn't landed. Paths are under `trainworld/sim/src/track/`.

# T-5675 plan: readers work from the runs (stage 84-3a)

## Simplest model and invariant
**Model: the stored runs are the answer. Readers read `RunStop.node`, `side` and `place`, and nothing works them out again from stops, path and picks.**
- Today six readers rebuild "where does run r stop for stop j" through `way_stops`/`way_runs` (perdir.rs:567, :598) from the `picks` copy (all confirmed by reading):
  - the chip's `stop_ways` (:663)
  - `stand_in` (:723)
  - `picks_with` (:708)
  - `line_places` (platgoal.rs:476)
  - the service builder (service/build.rs:75, :360)
  - the validator (validate.rs:417)
- After T-5674, the writer stores the serving node (tree runs.rs `autofill_in`), and `settle_auto` (runs.rs:524-563) overwrites each Auto stop's node, side and place with where the route stood. So a settled run already holds the answer.
- **One helper, `runs::run_nodes(runs, stops, r)`.** For each stop j it gives the node of the next RunStop in run r with `serves == stops[j]`, else `stops[j]` (the run passes it).
  - It matches in order, so a loop's closing stop and a part-built prefix line up.
  - It gives `way_stops`' output shape, read from the runs instead of worked out.
- **Invariant:** every reader's "run r stops at node m for stop j" is `run_nodes(line_runs(l), stops, r)[j]`, and that stop's platform is that RunStop's side and place.

## What the player will see
Trains stop where their route stands. Any line whose worked-out stand-in disagreed with the stored one now runs as routed; the NYC figure diff will show how many. The stop list's track chip offers only stations of the stop's complex for a run's other way, and no longer any station within 300 m. A click adding a one-way station swaps in only a complex member (`way_others`). This is the rule T-5674 put into the writer, so the chip, the click and the writer agree. No new text.

## Changes
- **runs.rs**
  - Add `run_nodes`.
  - Add `runs_places(runs)`: every (node, side, place) with side < 2 and a place, first per (node, side). `runs_plats` (:735) becomes `runs_places` filtered to sides with two or more platforms.
  - `routed_back_stops` (:721-727), simple branch: `run_nodes(&self.runs, &self.stops, 1)` reversed, in place of `back_way_stops`. T-5665's plan hands this reader to T-5675.
- **perdir.rs**
  - `way_group` (:127) drops the 300 m walk (:134, :138-140) and keeps complex members only.
  - Pull T-5674's member test (the `ok` closure in tree `serving_station`) out as `serving_members(s, th, skip, cx)`. `serving_station` and the chip's `choices` both use it, so there is one copy.
  - `stop_ways`: `at[r]` comes from `run_nodes` (absent means u32::MAX), and `taken` from `picks_of(runs)` (tree runs.rs:608). No `way_stops` call.
  - `stand_in`: `Out` when a run has a RunStop at node m, with no `way_stops` call. The T-4715 branch reads `picks_of(runs)`.
- **wasm/stopchip.rs `set_stop_pick`**: "already so" (returns 1) means the stop's RunStop in that run already has node `at`. Refuse when `!serves_heading(at, heading)`. No `picks_with`.
- **platgoal.rs**: `line_places`' routed body moves into `plats_now` (:466), its last routed caller, which T-5676 deletes. The other readers use `runs_places(line_runs(l))`: passing.rs:409, wasm/platforms.rs:228 and overtake/tests.rs:481-492.
- **service/build.rs**
  - `build_run` :75 uses `run_nodes(line_runs(l), on.stops, 0)`.
  - `build_on` :355-357 uses `picks_of(line_runs(l))`.
  - The car fit at :360 runs over the nodes of RunStops whose `serves` is in `stops`, so a part-built line ignores unbuilt stations.
- **world/impact.rs**: `Frozen.picks` (:46) and `diff_impact` (:325) read `picks_of(line_runs(l))`.
- **wasm/lines.rs**: `line_one_stops` (:568) and :1321 read `ones_of(net, line_runs(id), one_way)` instead of the `line_ones` copy.
- **net/validate.rs** (this depends on T-5674's last fix):
  - `check_route_with` takes `runs: &Runs` in place of `picks`. Run 0 is checked in `check_run` as `run_nodes(runs, stops, 0)`.
  - That makes the tree's `by_station` fallback (tree validate.rs:387-399) unnecessary, so it goes. It maps path nodes back to stations (a repair) and rebuilds the complexes table on every miss (an edit-time cost).
  - Callers: validate.rs:322; perdir.rs:984, 987, 995; wasm/onetrack.rs:257, 299; world/load.rs:58, 61, 73, plus the tree's new one. Tests: plats_tests.rs:271, route_tests.rs:315, impact_tests.rs:803.

## Deleted
- **Goes:** `picks_with`, `picks_gone` (no caller), `back_way_stops`, the name `line_places`, the 300 m walk in `way_group`, the tree's `by_station`, and validate's `fwd_stops_of` call. About -60 to -80 lines.
- **Kept for later stages:**
  - `way_stops`, `way_runs` and `fwd_stops_of` (paths.rs:302, vias.rs:270/345, migrate_runs.rs:154): 72-7a, 84-4a, 84-5b.
  - `sister_pick`, the `line_picks`/`line_ones`/`line_plats` copies and `rules.ones`: 84-5b and T-5537.

## Owners
- Which node, side and place a run stops at: `line_runs`, written by `autofill_in` and settled by `settle_auto`.
- Stand-ins: `picks_of(runs)`.
- Platforms stood at: `runs_places`.

## What depends on T-5674 landing as its Round 2 says
1. The writer stores the serving node.
2. `picks_of` exists.
3. `serving_station` takes `(.., cx, prefer)`.
4. `resplit_routed` runs after edits and on reload. A refused re-split leaves the old runs, which the router also runs, so readers still agree with it.
5. The validator fix. If T-5674 lands a different one, only the validate.rs bullet needs a new plan.

## Edit time and derived state
- **Edit time ok.** Every reader gets cheaper: a read instead of `stop_nodes_for` plus `match_run` per line.
  - `line_platform_users` loops over all lines and ran `way_stops` plus `back_run` for each; now it is a read.
  - The validator stops building complexes on each miss.
- **Derived state: none new. On the edge:** the runs are only right where every route write is followed by a settle.
  - T-5679 found one write that isn't: in the overtake test `construct_preserves_lone_stopping_line_and_existing_picks`, planned passing tracks leave `{node 4, side 0, place None}` while routing stops at place 2.
  - Fix it in the writer by settling after that edit. If that isn't a few lines, keep passing.rs on the routed reading, file a task, and say so in the report.

## Done command, fixture, budget
- **Gate:**
  - `agent_cargo.py check`
  - `agent_cargo.py test --full` (the car fit can change capacity)
  - `node trainworld/checks/deletes.mjs trainworld/notes/T-5675.md`
  - `line-limit.mjs`
- **Real saves:** `agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`. The orchestrator confirms with `tools/worker_allowlist.py` that the worker may run these, and runs the NYC figure diff at landing.
- **Proof tests:** `stand_in_tests`, `perdir_tests::t4715`, `oneleg_tests`, `plats_tests`, `overtake/tests.rs`, `exact_tests`, `impact_tests`.
- **New assertions:** extend T-5674's new kerbside test in `runs_tests.rs`. At each step, `line_stop_picks` gives `at = [N, S]` wherever the stand-in is stored, and service run 0's stop node equals `run_nodes`.
- **Fixture:** no new scene. No scene in docs/test-scenes.md has a complex, so copy T-5674's kerbside setup.
- **Stop rule:** if more than 10 tests fail on the first run, write the cause table and hand back.
- **Budget row:** "Trip figures, sim".
- **Production files:** runs.rs, perdir.rs, platgoal.rs, passing.rs, service/build.rs, world/impact.rs, world/load.rs, net/validate.rs, wasm/stopchip.rs, wasm/lines.rs, wasm/platforms.rs, wasm/onetrack.rs; docs/track-and-service.md (chip choices; a stand-in is no longer any station within 300 m). wasm/standin.rs and wasm/route_search.rs read these functions but their code doesn't change.
- **Minutes:** similar finished tasks took T-5672 32, T-5673 40, T-5814 103 and T-5800 103 (from launches.jsonl and landings.jsonl). I didn't run `agent_tokens.py stats` because this session is read-only; the orchestrator should confirm. The split plan priced this stage at 70. With the validator and `routed_back_stops` added it is **about 90 minutes, Opus**, because a misaligned reader gives a quietly wrong answer. If it has to fit under 75, the validator bullet can be its own landing straight after.

## T-5676: needs its own plan, a short one
- T-5674 Round 2 already deleted `keep_plats`' re-split and made world/load.rs's fill loop the only reload re-split.
- What is left: settle each line's runs on its stored paths in that loop, as the edit pass does. Then delete `keep_plats`, `plats_now` (with the routed body this task moves into it), `StopsAt`, `moved_at` and `stops_at` (which has no caller).
- About 45 minutes, down from 65.
- It shares platgoal.rs and world/load.rs with T-5675, so it runs after T-5675, not alongside.

VERDICT: simplest (PASS): store once, read once; one helper replaces six re-derivations and the validator's complex repair
VERDICT: edit time ok
VERDICT: derived state: none (on the edge: one route write isn't settled, the overtake case, to be fixed in the writer)
VERDICT: visible: the chip and one-way clicks offer only stations of the complex, no 300 m neighbours; trains stop at the stand-ins stored on their runs
VERDICT: gaps: none beyond the overtake settle and T-5674's validator fix landing as planned

No call here is Anita's. The visible change follows the rule T-5674 already accepted (R23, E11), so the orchestrator tells her after landing.


## Grown by T-5674's design round (12-08 17:33)
artifacts/trainworld/review/t5674-design3-2026-12-08.md points 2-4: T-5675 also moves the readers T-5674's review named onto run_nodes (paths.rs:393, lines.rs:707 and :1402, vias.rs:255, service/build.rs:126, autofill_in's match_run), (12-08 17:52, maps-96) The last step, turning forward-run stand-ins on at non-leg stations and rewriting t4909, is split out as T-5866 (a rule change, two runs). T-5675 stays mechanical, about 80 minutes, one landing. Re-check this plan against T-5674 as it lands before launch.
