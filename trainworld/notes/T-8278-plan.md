# T-8278 plan: platform picks count every line at a station, whichever way it runs

Written 12-31 against master d95792500, by reading only. Work counts come from the kept master counts (`artifacts/trainworld/edit-work/cache/big.json`, `typical.json`). Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.

**This replaces part B of `notes/T-8527-plan.md`.** T-8527's builder builds part A only and leaves `passing.rs`, `platgoal.rs` and `wasm/oneleg_tests.rs` alone. The difference from part B: two of the three functions that list a station's lines are deleted, where part B kept all three.

**Waits for:** T-8399 (another function of `passing.rs`), T-8498 (another function of `platgoal.rs`; `wasm/platforms.rs`), then T-8527. No function is shared with any of them. T-8530 edits `free_platforms` in `wasm/platforms.rs`, beside a line this reads: whichever is second rebases.
**Nothing waits for Anita.** No rule row changes (see "Rules").

## Is it worth it?
Yes, but only because it is small and deletes more than it adds. The case is real and rare, and no player reported it. It was closed once for that (12-27) and brought back because "pick another platform yourself" is a poor answer.
It needs a piece of track that some line uses only on its way back, with two or more platforms for the same direction on it. That means the two directions on separate track, each with two tracks or more. An ordinary double or four-track station is one piece, so its lines are all counted today.
Passing tracks hide most of it already: at a built station with passing tracks the sort after each edit (`outer_plat_ops`) reads both ways and puts lines right. What is left is stations with several platforms one way and no passing tracks, and stations or lines still waiting for Construct.

## Model
**Invariant: one function lists the rail lines at a station, both ways, and every question about a station's lines asks it.**

- Today three functions answer it: `rail_lines_at` (way out only), `rail_lines_by_station` (both ways, per station), `rail_lines_at_both_ways` (both ways, one list for all).
- `rail_lines_by_station` stays, takes the short name `rail_lines_at`, and the other two go.
- What is counted from that list is already right both ways: `through_places` walks the way back, and `line_plats` holds the stops of both runs.

**Why nothing simpler works**
- Only calling `rail_lines_at_both_ways` from `plat_uses`, once per station, is one line. It reads every return once per station, and the three functions stay.
- Putting returns into the stored list of lines on a piece (`lines_on_edge`) touches about 25 readers, upkeep shares among them.

## Changes
1. **`passing.rs#rail_lines_by_station`, renamed `rail_lines_at`, `pub(super)`.**
   - It asks `Network::back_over` for the lines that return over any of the pieces, and walks only those returns to tell the stations apart. Today it walks every return in the save. Same answer.
   - Its `by_track` test moves out to `outer_plat_ops`, where the stations are gathered. The other callers must get their lines at any station, as today.
   - With no stations it reads nothing.
2. **`platgoal.rs#plat_uses`** calls it once, with only the stations where a way in has a choice of platform. It still returns one entry per station asked, in the same order (`plats_of` and a test rely on that). Its comment loses "only lines whose way out".
3. **`platgoal.rs#place_users`** and **`wasm/platforms.rs#line_platform_users`** call it in place of `rail_lines_at_both_ways`. The second needs one list: join, sort, remove repeats, so the rows come in the same order.
4. **`passing.rs#passing_batch`** (old saves only) calls it for one station. The list only says which stations to retry one at a time when the single edit breaks a line. It now also names a station that line passes on its way back.
5. **`trainworld/docs/track-and-service.md`, "Platform picks":** the "(gap: a line at the station only on its way back isn't counted ...)" sentence goes.

## Readers, from a search

| Thing (owner) | Readers |
|---|---|
| `rail_lines_at` (passing.rs:592), deleted | passing.rs:549; platgoal.rs:239; comments passing.rs:623, platgoal.rs:185, :230 |
| `rail_lines_by_station` (passing.rs:598), kept and renamed | passing.rs:325 |
| `rail_lines_at_both_ways` (passing.rs:624), deleted | platgoal.rs:258; wasm/platforms.rs:447 |
| `plat_uses` (platgoal.rs:232) | net/aims.rs:181; wasm/exact_tests.rs:1428 |
| `aimed_platform` (platgoal.rs:314) | net/cycle.rs:1113; wasm/exact_tests.rs:1429 |
| `place_users` (platgoal.rs:257) | wasm/platforms.rs:879; wasm/stop_edit_tests.rs:247, :248 |
| `through_places` (platgoal.rs:188), signature unchanged | passing.rs:329; platgoal.rs:241, :264; overtake/tests.rs:1004; wasm/passloop_tests.rs:348, :534 |
| `back_over` (net/paths.rs:559), unchanged | net/derive.rs:367; net/paths.rs:580; world/history.rs:1865; world/reroute.rs:449; new: `rail_lines_at` |

Other code that reads `lines_on_edge` alone (capacity, spacing, upkeep, crossovers) asks about track, not platforms. It is left as it is.

## Deletes
- `passing.rs#rail_lines_at` as it is now (way out only).
- `passing.rs#rail_lines_at_both_ways`.
- The gap sentence in `track-and-service.md`.

## What the player will see
Where the two directions run on separate track and a station has two platforms for the same direction, a line you draw or edit now also keeps off a platform that other lines use only on their way back. Before, it could share that platform while the one beside it stood empty.
Ordinary stations stay the same. No control, text or refusal changes.

**Do lines that stand already move?** Not by themselves: this runs only inside a route search, and nothing is searched because of it. Three cases where a line is searched, all as today:
- The player edits the line. Its other stops with no platform picked are weighed again too, and one may leave a platform that other lines run through.
- Track or a station under the line changes so that it must be routed again (R33). Anita approved the lean for rerouted lines too (a-2026-12-21-44). A line looked at only for a quicker way moves only when that is at least 1 s quicker in plain seconds, leans left out (`rederive_ops`).
- An old save whose conversion searches routes. A save on the current level opens with its stored routes, unless a line has none and is looked for again.

Picked platforms never move.

Changelog (`--area track --fix`): "a new line's stop also keeps off platforms other lines use only on their way back"

## Rules
Rows added 0, removed 0, reworded 0. The rules page already says it, with no word about direction:
- "An Auto stop leans 1.5 s toward the platform fewest lines pass through without stopping, then the one fewest other lines use (Anita, 2026-12-21)."
- "A new stop at a line's last station takes the platforms fewest other lines use, if that adds at most 60 s to the round trip." (Already counted both ways.)

The code fell short of the first one. Goals: none further away. No refusal is added.

## Cases

| Case | Result |
|---|---|
| Left or right hand running | No difference: the count has no side to it. The running side only breaks ties (`running_rank`). |
| Track used both ways | Lines running through count from either direction. Stopping lines count per direction, as today (see "Left alone"). |
| A line that ends there | Counts as stopping, never as running through, wherever it turns (T-8406). Now also where only its return is on that track. |
| Exact lines | Their stops are set, so they don't lean. They count as other lines, both ways. |
| Loops | A loop run both ways keeps its second lap as its way back, so that lap now counts on its own track. A loop run one way has no way back. |
| Trams | Same as trains. Stations whose platforms name no track have no choice to make. Buses and ferries aren't counted. |
| Waypoints | Nothing to do: a waypoint is put on one track by the player, so nothing is picked for it. Clicking one searches the line again and so uses the new count for its stops. |
| Where a run first stands (T-8527) | Not asked here. The stored stops already hold the side and platform (`line_plats`). No second function. |

**Left alone, on purpose:** on a two-way platform track, a line stopping there from the other direction is not counted among the stopping lines (`PlatUses::stops` is kept by side). It can be read as part of "fewest other lines use". But three-track pieces have a two-way middle track by default, so changing it would move picks at a far more common kind of station, and I have no case where today's pick is wrong for a player. It would be its own task, with its own figures.

## Edit time
- `HopBounds` keeps the answer per station, so the read happens once per set of searches and new group of stations, never per arrival or per place tried.
- Where no station has a choice, nothing is read. That is every counted step on the typical save.
- On the big save, one `back_over` is about 1.1 million instructions. Master's sort read is 6.5 million, and that one shrinks to `back_over` plus the lines it finds.

| Step on the big save | Whole step | Reads added | Added, before the found lines' walk | Sort read on master |
|---|---|---|---|---|
| busy stop hover | 2,052 M | 2 | 2.2 M | 6.5 M |
| busy stop click | 58,901 M | 3 | 3.4 M | 6.5 M |
| busy waypoint hover | 4,944 M | 4 | 4.5 M | 6.1 M |
| busy waypoint click | 3,669 M | 3 | 3.4 M | 6.1 M |

- So by reading these steps come out level or a little lighter.
- **Worst case, not covered by a counted step:** the lightest line hover (85 M) at a station with a choice but no passing tracks. It opens at most 6 sets of searches, so about 7 M more, 8%. Not noticeable, but not free.
- `passing_batch` reads once per old passing station, once in a save's life.

## Derived state
None. Nothing new is stored.

## Tests
No new test function. No expected value of an existing test should change. If one does, stop and report the test, both values and which looks right.

**Extend `wasm/oneleg_tests.rs` `t7193_passing_stations_on_separate_one_way_legs`** (named by R117). It has what is needed: one-way legs on separate track, a station with two platforms the same way on each, both drawing directions.
- After its present checks, draw a line between the two outer stations that stops at neither leg station.
- On each leg, `aimed_platform` for a train arriving on that line's own track, with no line left out, must be `Aim::RunThrough`.
- **On master this must fail** on the leg the line uses on its way back: there it is missing from the count, so the answer can't be `RunThrough`, whatever the tie-break. Run it once before the change to show that.
- If it passes on master, or the scene doesn't show it in 2 runs, stop and report the shape you need.

**Must hold unchanged:** `stop_edit_tests.rs` "only the way back passes it" (`place_users`), `t7404_locals_keep_off_the_express_track`, all `t7193`, `t7658`, `exact_tests.rs` `aims`, and `overtake/tests.rs` for `lay_old_passing` and `passing_batch`.

**Commands, in order**
1. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7193`: the new check alone (fails), then with steps 1 to 4 (passes).
2. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/edit-work.mjs <tree> --saves big`, before the docs. If its verdict is worse than master on any step, stop and report the step.
3. `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`.
4. `node trainworld/checks/gates.mjs --change fix`.

Budget row: "Trip figures, sim", plus that one edit count, since the router's shared read changes.

## Landing
- **Held saves** (`node trainworld/checks/held-saves.mjs --landing`): 0 failures. Trains per hour equal on every save that opens without a route search. On older saves a few lines may move, because their conversion searches routes. I expect none or a handful, and have no count.
- **Figures** (`agent_cargo.py figures`, typical and big, `--lines`): equal, or only lines explained by a moved platform.
- **What stops it:**
  - a line that ran and no longer does;
  - a line on a current-level save with another platform straight after loading;
  - any line whose figures move without calling at or passing a station where some line runs only on its way back and two platforms serve one direction. Then the change did something it shouldn't.
- A moved line that fits the case but runs fewer trains goes to the orchestrator with its station named. It isn't pinned on the spot.
- Real networks: their importer uses the same router, so the next rebuild of a pack may put some lines on another platform. Nothing changes until then.

## Production files
- `trainworld/sim/src/track/passing.rs#rail_lines_at#rail_lines_by_station#rail_lines_at_both_ways#outer_plat_ops#passing_batch`
- `trainworld/sim/src/track/platgoal.rs#plat_uses#place_users#through_places` (the last one: its comment only)
- `trainworld/sim/src/track/wasm/platforms.rs#line_platform_users`
- `trainworld/sim/src/track/wasm/oneleg_tests.rs#t7193_passing_stations_on_separate_one_way_legs`
- `trainworld/docs/track-and-service.md`

The changelog item goes in through `trainworld/tools/changelog.py`.

## Estimate
**45 minutes** in the tree, most of it the full suite and the edit count. The code is small, with fewer lines after than before. Nearest finished task: T-8406, the same function, 3 lines. Gemini Neon can build it: every call is made above.

edit time ok
derived state: none
visible: as asked
goals: none further away

VERDICT: simplest
