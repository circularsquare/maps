# T-8572 plan: real network lines stay on the track planned for them

Written 12-31 from the code on master and the diagnosis in `notes/realtrains-2026-12-31.md`. Nothing here was built or run. Paths start at `trainworld/`.

**Differs from the task's text:** the goal says "at least the trains an hour of the shipped ones". This landing can't promise that for PATH (New York), Moscow or Saint Petersburg:
their plan itself is worse, which is T-8573. Suggested goal: "In a rebuilt real network, lines planned on different double tracks side by side run on different ones, and New York and
Rome pass the comparison with the shipped saves".

## Simplest model and invariant
**Invariant: while the builder lays a real network, a line's way over side by side tracks is an input, never a result.** What is saved is a plain way, like any other line's.

- The plan is already in the network: `lay_line` in `realsave.rs` stores the planned path on each line. `cycle_new_line` then replaces it with the quickest way, and equal lines all pick the same track.
- So before the lines are laid, each gets a waypoint on every piece of its way that has a track beside it, both ways. The game's own search then places the stops, the crossovers and the way back
  with those tracks fixed. After `reroute` and before the train fit, the waypoints come off again and the way stays.
- No new search, no new field in the save, no change to how the game routes lines.

**Why nothing simpler works**
- *Only keep the planned path (don't force the search).* The plan has no way back and no turnback crossovers. Laying a crossover forces the search again (`lay_line` in `turns.rs`), and then the hold is lost.
- *Swap the pieces back afterwards.* Stops stand on platforms and crossovers were laid for the other track, so each swap needs its own checks. The waypoints get this from the router.
- *A lean in the router toward emptier track.* It changes every player's lines and edit time. Not for this.

## The choices that were open
**1. A waypoint the player sees, or a stored way? Stored way.**

| | Waypoints kept in the save | Waypoints only while laying (pick) |
|---|---|---|
| Seen by the player | a row in the line's stop list and a dot on the track, for each | nothing |
| How many in New York | one for each planned piece with a track beside it: 1,138 one way, on 71 of 108 lines (up to 49 on one). Only where a line left its track: the trial put 19, each way tried, but it could match only 199 of 517 pieces, so the full number is higher | 0 |
| Loading the save | stays | stays: a line with a way back stored loads as saved (`saves.rs`, the comment at T-5420). Later one-time conversions could move a line; shipped files go through `--resave`, covered below |
| Track edited nearby | stays | stays unless the edit breaks the line, which then takes the quickest way |
| The line itself edited | stays | that line takes the quickest way, as every line in the game does, and may join a full track. The others stay |

The last row is the price. It is the normal rule ("everything not set goes by round-trip seconds"), it moves one line, and the full-track mark shows it.

**2. Would it be enough to join side by side pairs only where a line changes between them? No.**
- That is already how `track_model` does it: piece ends are joined only where some line runs between them. One line changing pair is enough to open the choice to all lines through that node.
- New York's one stray line is such a case. In Rome, Moscow, Stockholm and Saint Petersburg several lines really change pair, so the joins would stay and so would the pile-up.

| | Hold in `realsave` (this task) | Fewer joins in the plan (T-8573) |
|---|---|---|
| Lines of code | about 60, plus a test | 10-20 for New York's cause; the lost pairs aren't traced, so unknown |
| Mends | every city whose plan spreads its lines | New York, and any other city where a line strays |
| Leaves | crossings where a line really changes pair; plans with too little track | the pile-up wherever a real join remains |
| Risk | small: builder only | changes the plan of all 63 networks |

Both are worth having. This one first, since it makes a small change in the plan harmless.

**3. The crossings at the joins (PATH Hoboken 5.3 against 8.7): not mended here.**
- The cause is one PATH line. Its three patterns through 33 St share the hop 33 St - 23 St, but the Journal Square via Hoboken one (line 31, no trains at the busiest hour) has its 33 St stop
  3.5 m from the others', and the router put it on the B and D's track there (piece 285), the other two on the F and M's (piece 381).
  So the three meet at 23 St and trains cross.
- This corrects the diagnosis note: it is the routing of the hop (`route_hops`), not the packing of a route's patterns. Their route ids differ (1024, 859, 861), so "one route's patterns on one pair" would not have caught it.
- The fix belongs in T-8573: lines of one operator between the same two stops take one route, where their routes lie within `WIDE` of each other. It can also merge patterns that have tracks of their own
  (fast and slow lines), and so lose a pair, which is why it needs all the cities compared.

## Changes
1. **`sim/src/real_finish.rs`**, two new functions:
   - `hold_ways(w)`: for each rail line with a stored path and no waypoints of its own:
     - fill its runs from the path where it has none yet (what `cycle_line` does first: `autofill` with `PathHint::Run0`);
     - for each entry of its path whose piece has a piece across in its bundle (`Network::across`), put a waypoint halfway along on that entry's track, in the hop the entry lies in (`run_visits` gives each stop's place in the path; `Circuit::insert_via`), in running order;
     - the same for run 1, over the stored way back, or where there is none over the path turned round on each track's partner (`partner_entry`);
     - leave out the pieces its first and last stops stand on: trains turn there and need both platforms.
   - `release_ways(w)`: take every waypoint off the lines `hold_ways` gave them to, path and way back unchanged. `hold_ways` returns those lines.
2. **`sim/src/bin/realsave.rs` `main`**: `hold_ways` before the loop that lays turnbacks, `release_ways` after `reroute` and before `allocate_unallocated`.
   - In the loop, a line that can't be laid with its waypoints is laid once more without them, so no line is lost that runs today.
   - Print: lines held, lines laid without, and lines whose finished way leaves its plan on a piece with track beside it (0 expected but for those laid without).
3. **`sim/src/bin/realsave.rs` `resave`**, under `--finish`: the same two calls around `reroute_lines`. Without them the next resave would move lines back: `reroute_lines` takes any way that is quicker and shorter.
4. **`docs/architecture.md` "Real networks"**, the paragraph on routing and fitting trains: a line keeps the track planned for it where tracks lie side by side; without a plan, the track it has.

**Not changed: `wasm/cut.rs`.** Opening a country with some of its regions lays the lines cut at an edge again, with the same fault. Only cut lines move, and it runs in the player's game, where the extra
search time would count. If its figures show it, it is a follow-up: "Lines cut at a region's edge keep their track", goal: a cut line stays on the track it had in the whole network.

**A two-way ring** has no second run before it is laid, so only its first lap is held. Report how many such lines pass side by side track.

## Track rules
Rows added 0, removed 0. R21 ("one router finds each line's quickest full round trip") still holds: the router answers with waypoints given, as R25 says. Nothing in the game's own routing changes.

## Readers
What a search on master gives for the things this touches:
- `cycle_new_line`: `sim/src/bin/realsave.rs:622`; tests `sim/src/real_finish.rs:283`, `:423`, `:466`. Owner `wasm/mend.rs:453`. Unchanged.
- `reroute` / `reroute_lines`: `realsave.rs:647`, `:1009`; `real_finish.rs:287` (test). Unchanged.
- `fit_trains`: `realsave.rs:649`, `:1012`; `real_finish.rs:289`, `:382`, `:398` (tests). Unchanged.
- `insert_via`: `circuit.rs:361`, `save/migrate_runs.rs:149`, `wasm/vias.rs:340`, tests. Used as is.
- Pieces across: `net/store.rs` `across`, filled by `legacy::lay_bundles` from the plan's `beside` groups (`realsave.rs:600`).
- Waypoints in the finished save: none, so no reader in the app changes.

## Deletes
None. Nothing is replaced: the quickest-way search stays the one router, and gets its fixed points from the plan.

## Edit time and derived state
Edit time ok: only `realsave` calls the new functions. Derived state: none (the waypoints live only inside one build).
Building takes longer, as each waypoint adds a leg to the search. Report New York's build time against the same build on master.

## What the player will see
Nothing in the game changes by itself. In real networks rebuilt after this, lines spread over side by side tracks and run more trains. No new waypoints, no new text.
Changelog: none here; one item when the rebuilt networks ship.

## Test
In `sim/src/real_finish.rs`, docs comment `docs/architecture.md "Real networks"`. Fixture: `scenes::split_doubles` (two double branches between the same two junctions, equally long), the two branches made one bundle with
`legacy::lay_bundles` as `realsave` does. Two lines W1 to E, one planned over each branch, laid as `t8405_each_group_keeps_its_kinds_side` lays its lines. It must show:
- each line's way out and back is on its own branch, and it has no waypoints left;
- the same after saving and loading, and after `hold_ways`, `reroute_lines`, `release_ways` once more;
- without `hold_ways`, both take one branch. If they don't in 2 runs, stop and report the shape needed.

## Proof on cities
Inputs: `artifacts/trainworld/scratch/real63/out` (`<city>_real.json`, `_real_geom.json`, `_real_corridors.json`). Output into the task's scratch folder, never `trainworld/data/`. Each city is built twice from the same plan, with
master's `realsave` and the tree's. The builder reads trains an hour with `realsave --rates`. The orchestrator runs the verdict, since a worker may not: `realauto.py compare <shipped save> <new save> --exe <realsave>`.

**First New York and Rome.** Trains an hour; the trial column is what waypoints gave on finished saves with the shipped train counts, so expect about that:

| Line | Asks | Shipped | New plan on master | Trial |
|---|---|---|---|---|
| New York B | 7.1 | 6.9 | 2.9 | 6.2 |
| D | 8.0 | 8.2 | 3.4 | 7.3 |
| F | 10.6 | 9.7 | 4.2 | 8.9 |
| M | 7.9 | 7.9 | 3.1 | 7.4 |
| PATH 33 St - Hoboken | 7.1 | 8.7 | 4.4 | 5.3 (T-8573) |
| Rome FL4, three patterns | 2.5, 2.5, 2.3 | 3.3, 3.0, 2.5 | 0.8, 1.1, 0.6 | 2.5, 2.2, 2.6 |
| FL7 | 6.8 | 7.5 | 4.8 | 7.4 |
| FL8 | 6.0 | 6.4 | 2.5 | 6.4 |
| Tiburtina - Colleferro | 6.1 | 6.6 | 3.7 | 6.1 |

**Then**, in this order: Stockholm (13: 5.9 now, trial 9.8), Melbourne (its lines at Flinders Street, and the slowest build), Osaka (Motomachi - Umeda 4.5 now, 7.7 shipped), and Berlin as the city that should
hardly change. Moscow and Saint Petersburg once, for the figures only: they should gain, and still fall short until T-8573.

## Done when
- The test passes, and the build log says no line left its planned track except those laid without waypoints, each named with why.
- New York and Rome have no line marked STOP in the comparison (its rule: under 60% of the shipped trains and under 90% of what the data asks), PATH named apart if it is one.
- No line that runs in master's build of the same plan has stopped running in any city built, and no city has fewer trains an hour in all than master's build.
- A B, D, F, M or Rome line more than one train an hour under its trial figure: report where it is held (`--slow` names the full places), don't tune.

Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test real_finish`, then `test --full`; builds with `agent_cargo.py run --release --features demand,track-api --bin realsave -- --city <id> --dir <inputs> --out <scratch> --shared --slow`
(add `--left` and `--other-side` as the city's `auto_<id>.log` has them); `node trainworld/checks/gates.mjs --change fix`. Cores: claim 2 for the builds.

## What of T-8573 falls away
- **Its urgency.** A line planned on another track after a small drawing change no longer halves everyone's trains; what is left is the crossing it makes.
- **"One route's patterns on one pair"** as written: it aims at the packing, and New York's cause is the routing. Replace it with "one operator's lines between the same two stops take one route" (above).
- **Stays:** the lost pairs (Ladozhsky 1-2 double tracks over 20 km, was 3; Paveletsky 6 over 13 km, was 34). At Ladozhsky the old line shapes with today's Python give the 3 back, so look in the shapes step first.

## Production files
- `trainworld/sim/src/real_finish.rs#hold_ways#release_ways` (both new) and its test (new)
- `trainworld/sim/src/bin/realsave.rs#main#resave`
- `trainworld/docs/architecture.md`

## Estimate
About 60 lines and one test. 75-90 minutes: 45 for the code and test, 30-40 for the city builds (New York 40 s and Rome 14 s each on master, Melbourne over 2 minutes; the full test run on top).
Similar: T-8405 (243 lines, real network sides), T-8551 (76 lines, `realsave` and the fit). Builder: Claude Opus rather than Gemini Neon. It is builder code, not track rework, and the waypoints on the way back and at line ends
need judgement.

## Unsure
- Whether waypoints on every side by side piece, which includes parallel platforms, make some stop or turn worse than the trial did: the trial put them only where a line had left its track.
- How much longer the big cities take to build.
- Whether the crossover search places turnbacks well with waypoints near a line's end. Leaving out the end stops' own pieces is meant to cover it.

VERDICT: simplest
edit time ok
derived state: none
visible: nothing until rebuilt networks ship, then more trains on the lines named
goals: none further away

## After the check (orchestrator, 12-31; overrides the text above)

From `T-8572-check.md`:
- **The worker doesn't run realsave.** The city builds, `--rates` and the comparison are the orchestrator's or world data's; the worker runs `agent_cargo.py test real_finish`,
  `check`, `test --full` and gates, and reports "Code written" for the builds. New York and Rome are built first, then the others as the plan lists.
- **Two-way rings hold both laps:** autofill gives them a second run before they are laid. Only lines that turn at their ends leave out the end pieces.
- `hold_ways` skips a line with a hop its planned way doesn't serve (`visits.served`), so no waypoint lands on the wrong hop.
- After 0.6: it needs a rebuild of the real networks, which are frozen for the release.
