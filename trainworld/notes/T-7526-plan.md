# T-7526 plan: a stop 0.4 made one way only stays one way after loading

This comes from reading the code. Nothing was run. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`. Line numbers are from the t7503 tree and will shift.

**Settled by the orchestrator (12-23), these win over the steps below:**
- No rule is reworded: R49 stays as it is. The sentence about 0.4 saves goes in docs/track-and-service.md beside the other loading steps, and the new test is named under R44.
- Changelog area `track`, with `--fix`.
- Copy the survey scripts from artifacts/trainworld/scratch/t7503/ into your own scratch folder first and run them from there with node.
- Run `held-saves.mjs --landing` on master once before the change, so there is something to compare with.
- S23 L22 and C15 L22 were fixed by T-7530 (a crossover that shortens the trip): check they stay fixed. C19 L19 L42 and S29 L29 are not covered: name them in the report as what is left of T-7526; the task stays open for them.
- Starts after T-7530, T-7517 and T-7447 are on master.

## Context

In 0.4, some lines stop at a station on the way out and pass it on the way back, on another track 35-48 m away. 0.4 worked that out on each load and saved no mark. 0.5 finds an unmarked stop and gives it to both directions. 18 lines in the surveyed saves changed this way, and 7 of them now run over 1.5 times as long one way. C15 L12, for example, went from 35 km each way to 35 out and 190 back.

**0.4's rule (`perdir.rs` in 0.4, `way_group`, `legs`, `match_run`):** a station on one-way track is served once per round trip, by the direction that runs along its track. It is never paired with another platform. 0.5 does pair it (`autofill_in`'s `pick_alt`, through `serving_members`).

## The rule

**When a 0.4 save loads, a middle stop on one-way track stays in the direction that runs along that track, and is stored as a one-way stop.**

The mark is the existing `RunStop::one`. Once it is stored:
- `player_one` in `autofill_in` keeps it through the rest of the load and later edits.
- The save keeps it.
- Nothing has to be worked out again.

| Way | Gives 0.4's result? | What can go wrong |
|---|---|---|
| (a) Work out 0.4's way back again | Yes | Needs a second copy of 0.4's route search, run on track 0.5 has already changed |
| (b) Drop a stop that costs over 5% | No | Leaves the 11 lines with no long detour serving both ways, can drop stops 0.4 served both ways, and needs a search per stop |
| **(c) Store the mark from the station's own track** | Yes, for one-way-track stations | A later edit no longer adds the other platform by itself. That matches 0.4, and the player can set the stop both ways |

Changing only `pick_alt` isn't enough: without a mark, the next edit adds the other platform back.

**On the edge: one extra case.** A platform on one side of double track may have been given a one-way-track station as its other half. 0.4 never did that either. C22's and S35's trams may be this case (1517 for 1518, 3311 for 3983). Step 1 decides: add the case only if a counted line needs it.

## Changes

1. **First, a temporary print (removed before the report).** For the 18 lines, print each counted stop:
   - whether it is on one-way track (`leg_stop`)
   - the platform each direction uses
   - whether the saved path passes it

   All 18 should fit the rule or the extra case. **If any fits neither, stop and report it.**
2. **`save/migrate_runs.rs`: one small helper, `keep_leg_stops`**, about 20 lines. For each middle stop of the line where `leg_stop` is true:
   - Its direction is out if the saved outward path passes it (`path_serves`), otherwise back.
   - If that direction stops at the station's own platform, remove the stop from the other direction and set `one = true`.
   - Otherwise leave the line alone. A stop is never removed from both directions.
3. **`world/load.rs`, `reload_with`:** call it when `load && net.legacy_04`, at the end of the branch that fills an empty direction. That is after `autofill_in` and `serve_unserved`, and before the route search. Loops, exact lines, buses and ferries never reach it with a middle stop to change: skip closed lines in the call.
4. **Docs:**
   - `trainworld/docs/track-rules.md`: one clause on R49, that a 0.4 save's stop on one-way track loads as a one-way stop. No new row.
   - `trainworld/notes/old-saves-0.5.md`: update the T-7526 rows from the survey.

**Already supported:** `one_way_stop_in` (`wasm/lines.rs`) sets the same mark on the same kind of station when a player shift-clicks it. Shift-clicking again sets it both ways if another platform there serves the other direction.

## What the player sees

- The stop shows as one way in the panel and on the map, as a player-made one does. Riders can't use it in the other direction, as in 0.4.
- The line runs its 0.4 way back.
- **The conversion card doesn't list it.** The line runs as it did in 0.4, so there is nothing to report.
- No new or changed text.
- One changelog item, area `lines`, `--fix`: "Lines from 0.4 saves no longer take a long detour to serve a stop they only served one way."

## What must not change

- Every other line in the surveyed saves keeps its stops, directions and km. A hidden mark may be added to a stop that is already one way.
- Saves from before 0.4, 0.5 betas and current saves: `legacy_04` is false for them.
- Stops 0.4 served both ways, and one-way marks already saved. C15 L79 and L81 keep 13389 on the way back and should get 13434 on the way out, as in 0.4.

## The lines this doesn't cover

- **C19 L19 and L42:** leave out. The count finds no stop on them that 0.4 served one way and 0.5 serves both ways. They reverse where single track meets double, so a missing join is likely, but I didn't confirm it.
- **S29 L29:** leave out for the same reason. Its cause is unknown (257 km out, 641 back).
- **C15 L22** (50 km out, 108 back) is listed under T-7526 in `old-saves-0.5.md` but isn't among the 18 either. Leave it out unless the survey shows it fixed.

These four stay open in `old-saves-0.5.md` and need their own task, so none drops out unnoticed. Suggested title: "Four repaired old lines still take a long way around one way".

## Proof

**One Rust test**, beside the level-41 split test in `wasm/conns_tests.rs`. Reuse its setup: double track that splits into two one-way tracks, one station on each, saved as a 0.4 save. Changes to it:
- Link the two stations, and have the line list only one.
- Store no mark.

Check that:
- the stop is in one direction only, with `one` set, for a station on the outward track and for one on the return track
- the way back uses its own track and has no reversal partway
- saving and loading again gives the same stops
- shift-clicking sets it both ways

It must fail before the fix. If it doesn't in 2 tries, stop and report. `t3348_*` and `t5674_*` must pass unchanged: new lines still get both platforms.

**Survey**, before and after, on the same 17 saves, with the scripts in `artifacts/trainworld/scratch/t7503/`. Take "before" on the master this is built from, since T-7517 and T-7447 change loading.

| Check | Expected |
|---|---|
| `oneway_count.mjs` | 18 lines to 0; the 7 long ones to 0 |
| km out and back | L12 35/35, L105 27/27, L122 86/86, L79 and L81 38/38, near enough |
| Stop lists and directions | Only the 18 lines differ |
| Lines running | None stops |

**Commands:**
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
- `node trainworld/checks/held-saves.mjs --landing`
- `node trainworld/checks/gates.mjs --change fix`

A changed held-save route is accepted only for one of the 18 lines, and is pinned with its reason.

## Stop and report if

- a line outside the 18 changes its stops, direction or km
- a line that ran stops running
- one of the 7 long lines is still over 5% longer than in 0.4 (Anita's limit)
- the mark is lost later in the load, or the fix needs a second place in the code
- another test's expected result would have to change

## Landing and time

**One landing**, after T-7517 (it edits `world/load.rs`) and T-7447 (it edits `runs.rs` and `cycle.rs`). Rebase first and find the fill branch again. Neither plan changes this rule.

**Builder:** Opus, about 45-60 minutes, mostly the full suite and two surveys. This is a rough guess: the two similar load fixes I found took 15-17 minutes each, without a survey.

**Edit speed:** no change, since it runs only while loading a 0.4 save. No derived state is added.

## Production files

- `trainworld/sim/src/track/save/migrate_runs.rs#keep_leg_stops` (new)
- `trainworld/sim/src/track/world/load.rs#reload_with`
- `trainworld/sim/src/track/wasm/conns_tests.rs`
- `trainworld/docs/track-rules.md`
- `trainworld/notes/old-saves-0.5.md`

## Not checked

- That all 18 lines fit the rule. I traced five, all on C15. Step 1 settles the rest.
- That one-way track reads the same at this point in the load as it did in 0.4. The directions are stored earlier in `reload_with`, so it should.

VERDICT: PASS - simplest: store 0.4's one-way stop once, on load, with the mark the game already has
