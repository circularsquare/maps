# T-6934 plan: a stop click's route search stops counting every line, and the commit stops routing the same stops again

Written 12-18 against master b22d6987b (T-6933 9093cd50b and T-6932 0918b91aa landed). Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Read-only: nothing here was run or measured.
The Seoul save (artifacts/trainworld/scratch/discord-seoul/fetched/) is not under "Her saves" in docs/test-scenes.md,
so timing uses `artifacts/trainworld/perfbench/saves/asianita-day633.save` (280 lines, 3,207 stations), master and
the tree in the same session.

## What grows with the save (from the code; the timing test confirms it first)
A stop click (`click_path` on hover, `toggle_stop` on the click) runs `best_runs` (price every slot: `price_slots`, each
a `route_on_track` cycle search, then `propose_cycle` where none closes), then the commit (`commit_order`: the winner's
`route_on_track` again; on a real click `quickest_runs` first prices the same runs again; then `lay_line`/`lay_input`
rounds of `existing_cycle` and `propose_cycle`). Two things in that grow with the save rather than with the edit:
1. **Every line, at every settled search state at a stop.** `Pass::stops` calls `Network::aimed_platform` for each
   Auto stop without a place (every stop in a proposer search, `prefs` off). `aimed_platform` counts, for each track
   into the station (up to 12 at Seoul's Line 1) and once more, every line's platform picks (`line_count` x
   `line_plats`). A cycle search settles up to 200,000 states (`CYCLE_SETTLE_MAX`); tens of thousands sit at stop
   nodes on a multi-track station. On her Asia save that is 280 lines per count, per state.
2. **The same route question, asked again.** The winner's `route_on_track` answer is found while pricing, then searched
   again by `commit_order`, and on a real click also by `quickest_runs`' `current_best`. Where no cycle closes on
   existing track (every refused-for-room click), each of those searches runs to the cap.

## Simplest model and invariant
- **Invariant:** a route search reads nothing per state that grows with the save, and a stop click asks each route
  question once. Concretely:
  - Which platform an unpicked stop aims at (fewest other lines' picks, then nearest the running side) depends only on
    other lines' picks, which no search changes. It is worked out once per search for each (station, side) the search
    meets, in one pass over the lines; the per-state check is a lookup plus `running_rank`.
  - What pricing found for the winning runs (its `route_on_track` answer: routed, or unrouted with no cycle) travels
    with the pick (`stop_pick`, already kept until the model changes) to the commit, which reads it instead of routing
    the same runs again. `quickest_runs` takes the pick's cost as its `current_best` instead of pricing the clicked
    runs again.
- **Same answers:** the aim is the same formula counted once; the carried route is the same function on the same input
  on the same network (the pick is cleared on every model change, `note_model_change`, and read only before the
  click's first trial commit, `untried`). In test builds (`Bound::Check`) the commit asserts the carried answer equals a
  fresh `route_on_track`, as `best_runs` already asserts its pick ("stale stop pick").
- **Why nothing simpler works:**
  - A lower `CYCLE_SETTLE_MAX` is an invented threshold and would refuse real edits on big saves.
  - A route cache in `Network` keyed by an edit counter is derived state that every mutation must invalidate; the pick
    already has one owner of its validity.
  - A stored "platform users" index in `Network` would need syncing wherever `line_plats` is written
    (`write_line_views`); a per-search memo needs none.
  - Reusing the hover's refusal for the click is not exact: only the real click tries a reordered stop list
    (`quickest_runs`) first, which can succeed where the hover refused.
- **Not covered, left as a follow-up the worker writes from the breakdown:** a search that cannot close still settles up
  to the cap. On a refused click that is the first slot's existing-track route, and the crossover layer's last
  `propose_cycle` round after its proposals fail to lay (`lay_input`, where the proposer's room gate passes crossovers
  the placer cannot fit, notes/T-6932-diagnosis.md), once per hover and once per click. Cutting those needs a design
  call (what may end a search that has no cycle to beat), so on the Seoul save the click will be faster but not about a
  second.
- **Track rules:** adds 0 rows, removes 0. R36 (preview is a dry run of the real edit) and D1 are kept as written.

## Changes
- **platgoal.rs:** `aimed_platform` becomes two steps: `platform_aim(n, side, line)` gathers, in one pass over the lines'
  picks at (n, side), the users of each place and the best (users, rank) among the tracks in, or none where fewer than
  two places serve that way; its `aims_at(p)` answers for one entry. `plat_users` goes (no callers).
- **net/cycle.rs:** `Pass` gets a per-search memo of `platform_aim` by (station, side), beside `room` and
  `successors`; `stops` reads it.
- **wasm/platforms.rs:**
  - `price_slots` keeps, beside its best, that candidate's `route_on_track` answer, and `choose_runs_in` returns it.
    `choose_runs` and `choose_runs_cost` keep their answers.
  - `commit_line_in` takes the click's priced answer (none from every other caller): its cost goes to `quickest_runs`;
    its route goes to `commit_order` unless `quickest_runs` tried another order first (then a fresh search, as today).
  - `commit_order` takes the carried route in place of its `route_on_track` for an Add, with the test-build assert.
- **wasm/lines.rs:** `best_runs` returns and caches the winner's runs with its priced answer; `add_stop_with` commits
  with it; `toggle_stops` keeps reading only the runs.
- **world.rs:** `stop_pick` holds the priced answer beside the runs.
- **wasm/order_table.rs:** `quickest_runs` takes an optional known cost for the clicked runs.
- **Temporary, test-only:** `scans::scope` lines around the pricing, the commit's route, `quickest_runs`, the commit's
  `lay_line` (crossovers.rs `run_line_turnbacks_core`) and the aim check; removed with the timing test.
- **trainworld/docs/track-and-service.md** "Platform picks": the function name it cites.

## Readers, from a search (each with its one owner)
- **`aimed_platform`** (owner platgoal.rs): net/cycle.rs:773, the only caller. **`plat_users`**: none.
- **`Pass`** (owner net/cycle.rs): built only in `search_one`, cycle.rs:1207; memo fields beside cycle.rs:600-601.
- **`stop_pick`** (owner world.rs:397): lines.rs:339, :350, :360 (`toggle_stops` saves and restores it), :1105, :1113
  (`best_runs`); cleared at kept.rs:498 and world/load.rs:24, :42; buildings.rs:244-254 test only `is_some`/`is_none`.
- **`best_runs`** (owner lines.rs): lines.rs:348 (`toggle_stops`, `.ok()`), :1158 (`add_stop_with`).
- **`price_slots`** (owner platforms.rs): platforms.rs:776, :777, :792 (all in `choose_runs_in`).
- **`choose_runs_in`**: platforms.rs:916 (`choose_runs`), :927 (`choose_runs_cost`), order_table.rs:454.
- **`commit_line_in`**: lines.rs:949, platforms.rs:987 (`commit_line`, which every `commit_runs` goes through).
- **`commit_order`**: lines.rs:218, platforms.rs:491, :998, :1007.
- **`route_on_track`**: platforms.rs:841 (`price_slots`), :967 (`plan_removal_ops`), :1060 (`commit_order`).
- **`quickest_runs`**: platforms.rs:995.
- **Open trees:** none of d6838, t6366, t6837, t6846, t6938 changes these files (`git diff master...tw/<tree>`);
  t5900 is the 0.4.7 release branch.

## Deletes
- `Network::plat_users` (dead).
- `aimed_platform`'s per-call count of every line, once per track in and once more.
- `commit_order`'s second `route_on_track` on a priced stop click, and `quickest_runs`' re-pricing of the clicked runs.
- The temporary timing test and scopes, once the figures are in notes/T-6934.md.

## What the player will see
On a big save, hovering a station in Edit stops and clicking it show up faster, with the same result, most on saves
with many lines and at stations with many tracks. A click whose stops cannot make a round trip on the track there
still takes several seconds on the Seoul save. No new player text. One changelog item, area performance: "Adding a
stop on a big network shows up faster".

## Not asked for
Nothing in the build. One idea, a question for Anita: while a hover's dry click is still working (seconds on saves like
this), should the station's hover say "calculating" instead of the general tier it shows until the answer comes?

## Goals
Adds no refusal, rollback or undone edit. Performance 1 ("grows with what the edit touches, not with the size of the
save") gets truer: the per-state count of every line goes. Not true yet for searches that cannot close (follow-up).

## Edit time and derived state
- **Edit time:** removes work only. Added per search: one pass over the lines' picks per (station, side) it meets, in
  place of one per track per settled state. No cache skipped, no whole-save work per edit or preview.
- **Derived state:** the aim memo lives inside one search. The priced answer lives in `stop_pick`, which already has
  one owner of its validity (cleared on every model change); it is passed down explicitly within the click, not looked
  up by equality.

## Tests and stop rules
- **`t6934_asia_stop_click_time`** (`#[ignore]`, temporary, in wasm/load_timing_tests.rs): T-6954's method
  (notes/T-6954.md): `load_real` on asianita-day633 inside `collect_breaks`, `allow_invariant_breaks`,
  `disable_reuse_check_for_timing`, all under `with_bound(Bound::On, ..)` (the default Check mode prices twice). The
  three rail lines with the most `passed_stations`; for each passed station, `click_path` (the hover), then
  `toggle_stop` and `undo` (the click). Prints per pair: seconds of each, tier and stations, return code, issue kinds,
  the line's runs and path after the click, the search counts (`take_search_counts`) and the scope breakdown; totals and
  the five slowest pairs. A progress line per line. Run on the tree with the scopes added before any production edit
  (master's figures), then at the end, same session.
- **Full suite** with the commit's carried-route assert on: proves the carried answer equals a fresh search wherever a
  test clicks a stop.
- **Stop rules:**
  - If master's breakdown puts the aim check plus the repeated route questions under half of the slowest pair's
    seconds, stop before any production edit and report the breakdown: the cost is elsewhere and needs another plan.
  - If any pair's answer (tier, stations, return code, issue kinds, runs and path after) differs from master's, report
    the pairs and why.
  - If the new seconds are not below master's, report the breakdown.
- **Report:** the breakdown before and after, and a follow-up task (line edit-speed; title, context, goal) for the
  searches that cannot close, with their share of the remaining seconds.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6934_asia_stop_click_time -- --ignored --nocapture`
  (before and after, as in the stop rules)
- `node trainworld/checks/gates.mjs --change refactor`
- Budget row "Trip figures, sim". No WASM build or game check (no app change, answer shapes unchanged); the NYC figure
  diff is skipped (services untouched; US packs offline).

## Production files
- trainworld/sim/src/track/platgoal.rs#aimed_platform#plat_users#platform_aim#PlatformAim
- trainworld/sim/src/track/net/cycle.rs#Pass#new#stops
- trainworld/sim/src/track/wasm/platforms.rs#price_slots#choose_runs_in#choose_runs#choose_runs_cost#commit_line_in#commit_order
- trainworld/sim/src/track/wasm/lines.rs#best_runs#add_stop_with#toggle_stops
- trainworld/sim/src/track/world.rs#TrackWorld
- trainworld/sim/src/track/wasm/order_table.rs#quickest_runs
- trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core (temporary scope only)
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t6934_asia_stop_click_time (temporary)
- trainworld/docs/track-and-service.md (Platform picks: function name)
- trainworld/notes/T-6934.md (figures)

## Estimate and builder
- Similar: t6954 (+127/-37, Neon, native Asia timing) 38 min launch to landing; t6959 (+90/-73, Neon, same method)
  37 min; t6932 (+143/-64, in this code) 96 min with a diagnosis rerun.
- This one: about +150/-50 plus the temporary test, the full suite and two native sweeps of her Asia save:
  **about 75 min**.
- **Builder: Gemini Neon** (sim/ only, track work).

VERDICT: simplest
edit time ok (removes work only)
derived state: none new beyond `stop_pick`'s carried answer, same owner and lifetime
visible: faster hovers and stop clicks on big saves, same results; one changelog item
gaps: searches that cannot close still run to the 200,000-state cap (refused-for-room clicks); follow-up filed from the breakdown
