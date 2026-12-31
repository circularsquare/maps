# T-8474: real networks give monorails and maglevs their own track (pipeline part of T-8470)

**Call made mid-build, 12-30 19:36 (orchestrator, to t8474):** The venv is Python 3.9, so zip(strict=True) doesn't exist: drop it (compare the lengths first where it matters) and anything else newer than 3.9. That was your own setup, not a failing test: go on, the node and level assertions included, until the three test files, the rest of the pipeline tests, ruff and the gates pass. Compare Mexico City's save without stats.seconds, and name that in the notes. The four city builds still wait for T-8470 on master: report again when everything before them is green, Fate: left: the four builds.

**Call made mid-build, 12-30 20:54 (orchestrator, to t8474):** Your tree is rebased onto master 31b2889ba, which has T-8470 (every real line runs the vehicle kind the map data gives it); 108 real-network tests pass there. Now the four city builds of your plan: Tokyo, Chongqing, Shanghai, Mexico City, each compared with master's as the plan says. pipeline/ is in use by world data's Indonesia run: read nothing it is writing, write only to your scratch folder, no freeze and no packs in data/. Use at most 2 cores, one city at a time, and claim them. Then the report: per city what changed (lines, stations, km, and which mode changed), anything that got worse, and Fate.

**Call made mid-build, 12-30 20:58 (orchestrator, answering t8474's question 1):** Yes, build it in your tree: venv\Scripts\python.exe trainworld/tools/agent_cargo.py cargo build --bin realsave --features demand,track-api. The tree is on current master, so it is the right one, and it stays there until the landing. It claims its own cores; stay at 2 in all. Then copy the binary to scratch/t8474 and keep every other write in scratch. Before the first city, check that its pack root is your tree's own data and that it only reads there. Use the T-8248b inputs and T-8073 graphs as you say, the same ones for both sides of each comparison. Question: "T-8470 scratch realsave.exe embeds the removed t8470 tree as its pack root, and t8486proof predates T-8470. Can you supply a current master realsave.exe with a live pack root in scratch/t8474? Alternatively authorize agent_cargo.py cargo build --bin realsave --features demand,track-api in my tree (outside scratch, conflicts with no Rust and two core limit). I prefer a supplied binary so I can use the T-8248b inputs and T-8073 graphs and keep all writes in scratch."

**Call made mid-build, 12-30 20:59 (orchestrator, answering t8474's question 2):** Yes: up to 3 cores for that compile, claimed by agent_cargo.py itself. Then at most 2 for the cities, no overlapping claims. Question: "agent_cargo.py:94,603-604 hardcodes WANT = 3, minimum 2 for builds, with no claim-size option. Authorize that one automatic claim up to 3 for the compile only? I would use the exact authorized command and still claim at most 2 for cities, with no overlapping claims. Otherwise please supply a binary."

**Call made mid-build, 12-30 21:06 (orchestrator, to t8474):** The binary is there: artifacts/trainworld/scratch/t8474/realsave.exe, built by me just now from your tree (sim/ is master's), its pack root is your tree's data. Now run the four cities, master's pipeline output against your tree's, the same inputs for both, at most 2 cores, one city at a time, writes in scratch only. Then the rebased landing checks (your targeted tests, the pipeline suite, Ruff, gates) in one go. Report per city: lines, stations, km and modes before and after, anything that got worse, and Fate. If something is refused again, finish the rest first and name it in the report.

## Settled after the check (12-30, notes/T-8470-check.md; this wins over the text below)
- Step 2: `fresh_split` keeps at least one pair for each bucket still to come, so a piece with three buckets gets a pair each.
- Step 4: `cmd_gamesave`'s closing print loses its fleet figures too (it would fail on the missing key). `realsave.rs` keeps writing the three
  fields until its next change; nothing reads them then.
- The new tests name `docs/architecture.md` "Real networks". The worker's check is the three test files under unittest.
- The four whole-city builds: the worker runs them through a scratch runner as T-8073's did (notes/T-8073.md). If that is refused it says so and
  stops there, and world data runs them before landing.

The reasons, counts and figures are in trainworld/notes/T-8470-plan.md. **After T-8470's sim part is on master** (an older `realsave` doesn't know
the kind `maglev`). realauto.py is not touched, so it waits for neither T-8395 nor T-8405.

**Invariant: lines share a piece of track or a station node only where the game lets their trains share it.** Today only trams and light rail are
kept apart from trains; a monorail counts as a train.

1. `realnet.py`: `auto_city` passes the city's row of a new table `kinds` in `realauto.json` on its source, and `load_osm` lets it win over the
   route's kind where `route_kind` is stored (looked up by the route's ref or name, as `tph` is). Frequencies, train length and speed stay the
   route's. A row that names no route of the city stops the step. Two rows: Shanghai "Shanghai Maglev Line" and Changsha "Maglev" are `maglev`.
   They go in the net step, so no extract is made again.
2. `realcorridors.py` `track_bucket`: monorail and maglev each get a bucket of their own. `fresh_split` and `fam_min`, which split off trams with
   a test for bucket 2, split off every bucket whose track others can't use (tram, monorail, maglev) with one loop. Light rail and rail stay as now.
3. `reallevels.py` `assign`: takes the monorail and maglev edges as `raised`, and gives them level 1 from end to end where it would sample the map.
   The game has no monorail track below ground, and today's levels come from whatever other track is near (22 of the 25 lines are off the map
   graph). One level also means no ramps. `realcorridors.py` `build` passes them beside `tram_edges`.
4. `realnet.py` `cmd_gamesave`: the fleet fields and the sum over `trains` go. The game gives a start every car its lines run as it opens
   (`clockSaveOpen.ts` `openSave`, `buy_missing`, unpaid for a new game from a real network).

## Tests
- `test_realcorridors.py`, new: a monorail and a train the router laid on one chain get a pair each, and share no node. A tram and a train come out
  as before.
- `test_real_tram.py`, new beside `test_reallevels_keeps_street_tram_above_subway`: a monorail over a subway tunnel is at level 1 all along.
- `test_realnet_world.py`: `test_gamesave_and_ship_stamp_both_fields` drops its `fleet` input; new: a stated kind wins, and one naming no route stops.
- By hand, in a scratch `REALNET_OUT` with copied extracts: Tokyo, Chongqing and Shanghai built whole. Every line of the last build runs, nothing is
  left out, and Mexico City (no own-track line) gives the same `_real_corridors.json` to the byte.

## Production files
- `trainworld/pipeline/realnet.py#auto_city#load_osm#cmd_gamesave`
- `trainworld/pipeline/realauto.json`
- `trainworld/pipeline/realcorridors.py#build`
- `trainworld/pipeline/reallevels.py#assign`
- `trainworld/pipeline/test_realcorridors.py`
- `trainworld/pipeline/test_real_tram.py`
- `trainworld/pipeline/test_realnet_world.py`

VERDICT: simplest
