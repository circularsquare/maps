# T-6606 plan: close it; the rows it asks for are standing tests already

Read-only plan, 12-28, on master 729dcfc54. Nothing was built or run; every claim below is from reading code and logs. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.

**This differs from the task.** It asks for 96 passing rows and four layouts in the edit table. I recommend building none of them and closing T-6606. If the orchestrator still wants the one thing no test does (a second edit at a station that has passing tracks), that is 8 rows, planned below as "Fallback". It is not needed first.

## Why it isn't worth building any more
A new standing check is only for a fault that really happened and could quietly come back (trainworld/CLAUDE.md, testing budget).
- **The faults that happened are guarded.** Passing tracks overlapping the line and pulling it apart (Paulstrasse, 12-14), and a passing track left loose at one end (T-7631, a player, 12-24). Each has its own tests, written by the task that fixed it, after T-6573's plan. The table would not have caught the second: `run_rows` has no measure for a loose end.
- **The four layouts are guarded too**, one or more tests each (next section).
- **Passing tracks have no placement code of their own now.** Since T-6672 and T-6674 the button runs the station's Add a track (`TrackWorld::station_add_ops`, `Network::add_tracks_on`), and what it lays is ordinary track. The table's 90 "add a track" rows run `add_tracks_on` as well.
- **Every test edit already checks for moved rails**, in the table or not: `TrackWorld::test_noted_clean` fails any test whose edit breaks I3 or I6. 8800 and dev builds report the same breaks in play.
- **The tasks that held faulty rows are closed**: T-6576 to T-6580, T-6610, T-6611, T-6612, T-6625, T-6628.
- **The source of the 96 rows is gone.** `artifacts/trainworld/scratch/hotfix0503/` (s4.mjs), `passinglook/` and `t6573/master.json` no longer exist, so "port s4.mjs" would mean inventing the rows again.
- Test time is **not** a reason: all 96 would add at most about 3 s of one core.

**A wrong premise in the task:** T-8017, T-8050, T-7781, T-7302 and T-8106 do not change what these rows lay. They change stops, waypoints, hovers and line drawing. Of the track-laying files, T-8017 and T-8050 touch only `passing.rs`, 1 and 2 lines, and neither touches `addtrack.rs` or `net/spread.rs`.

## What already covers each part
| Asked for (T-6573 plan) | Standing test today | Checks |
|---|---|---|
| Passing, plain joints past the platform | `t6579_passing_tracks_part_past_plain_joints` (24 layouts), `t6570_rebuilt_station_passing_tracks_run_straight_and_keep_line_joined` (12, with undo) | old rails within 1 mm, spacing every 5 m, joints meet, price |
| Passing, branch or crossover near the platforms | `t6571_passing_tracks_with_branch_keep_spacing_along_platform`, `t7631_passing_tracks_join_before_a_branch_with_room`, `t6579_passing_tracks_end_joined_past_crossovers`, `t6570_passing_tracks_uncrossable_joints_and_fallbacks` | the same, both ends joined, or refused with nothing changed |
| Passing, made longer after | `t6570_lengthening_with_passing_tracks_keeps_line_joined` (island and side, to 240, 280, 320, 400 m) | the line stays joined |
| Passing, more tracks into fewer | `t6579_passing_tracks_stop_at_a_change_of_count_or_kind`, `t6752_passing_tracks_cross_a_count_change_on_their_far_side`, `t6570_narrowing_joints_without_passing_tracks_keep_one_push` (24) | as above |
| Passing loop on single track | `t6571_passing_loop_keeps_spacing_along_platform` | 4 m along the platform |
| Lengthen after a middle delete | `t6578_a_lengthen_keeps_the_gap`, `t6554_platform_edit_after_add_or_middle_delete` | the gap and rails stay |
| Two close stations | `t6571_two_stations_close_together_bend_between_platforms`, `t6570_ring_close_stations_and_refresh_after_joint_clamp` | no bend beside a platform |
| A double off a station's quad end | `t6414_a_double_off_a_quad_carries_straight_on` (then lengthens and removes the station), `t6183_fewer_tracks_carry_on_off_a_quad_end_past_a_station` | rails stay, ends meet |
| One of two side by side stations deleted | `t6578_side_by_side_delete_takes_off_only_its_push` (5 variants) | the other's rails stay within 1 mm |

These are in wasm/offset_tests.rs, wasm/spread_tests.rs and wasm/passloop_tests.rs. In all, about 75 layouts get passing tracks in a standing test.

**What nothing covers, so it isn't claimed:**
- After passing tracks are laid: adding a track beyond them, putting a deleted one back, branching off next to them, removing the station. Deleting one is covered (wasm/beside_tests.rs, T-6906's case), lengthening too. I found no report or note of a fault in the uncovered ones. This is the Fallback.
- Passing tracks at a station on a curve. The 12-14 diagnosis measured straight and 600 to 40 m curves and found no difference.
- An island station with passing tracks next to 2 tracks into 1. Side platforms are covered, and the island is covered without passing tracks.

## What to do with the task
1. Close T-6606 as already covered, linking this file. No code, docs or tests change.
2. It is the only open task tagged with goal Track 1 ("A placed track stays exactly where it is unless you edit that track or its own station"). Closing it leaves that goal with no open task. Whether the goal is reached is Anita's to say. Known remainder, held by nobody: cutting curved track over 20 km long can shift stored places by up to 32 cm (T-7959's archive line).
3. No new habit is needed: plan-check point 5 already asks for a table row when a landing removes or loosens a refusal. The next task that loosens the passing tracks refusal adds the Fallback rows as part of its own landing.

# Fallback: 8 rows, only if the orchestrator wants them

## Model and invariant
**A second edit at a station with passing tracks obeys the table's rule: it is laid, moves no other placed rail, and overlaps nothing.** Eight more rows in three existing groups: no new test function, measure, edit kind or outcome. Nothing simpler covers it, since these edits need the passing tracks laid first. Track rule rows: 0 added, 0 removed, 0 reworded.

## The rows
One new layout, `passing_layout(template)`: `Shape { n: 2, template, past: Past::Joint(30) }.station_table()`, then the Passing tracks button, then Construct all. It reads `piece` and `station` again afterwards by position, as `over_a_crossover` does, because the button cuts the piece. The 30 m joint is the distance where the real fault was. Laying it is itself checked, since a break while a layout is built fails the test.

Each sequence runs for side and island platforms, every step expected `Laid`:

| Group (existing test) | Steps | Rows |
|---|---|---|
| `add_a_track` | add a track beyond the passing track, delete it, add it again | 2 |
| `delete_at_station` | delete one passing track at the station, undo | 2 |
| `branch_off_a_station` | branch at the joint past the platform, lengthen to 280 m | 2 |
| `branch_off_a_station` | branch at the joint past the platform, remove the station | 2 |

**Dropped from the 96, and why:** every row that only presses the button (joints, branches, crossovers, count changes, loops) repeats a test in the table above. "Made longer after" on its own does too. Curves made no difference when measured. Tram and rail share the code and both are in `t6579_passing_tracks_part_past_plain_joints`. Outer platforms are left out: passing tracks beside a double get side or island platforms.

## Changes
- wasm/edit_table_tests.rs: `passing_layout` (new); `add_a_track`, `delete_at_station` and `branch_off_a_station` each push their rows before `run_rows`. The steps use today's `Add`, `Delete`, `Station`, `Undo`, `Branch`, `Lengthen` and `RemoveStation`.

## Readers, from a search
```
run_rows               wasm/edit_table_tests.rs:169 (owner)  :367 :466 :486 :576   (unchanged)
Shape::station_table   wasm/edit_table_tests.rs:298 (owner)  :329 :415 ; new: passing_layout
add_passing_tracks     wasm/upgrades.rs:126 (owner)          read only
edit_table_tests       wasm/tests.rs:63 ; trainworld/tools/agent_cargo.py:857 ; trainworld/tools/test_agent_cargo.py:344   (unchanged)
```

## Deletes
symbols: none

s4.mjs is already gone with its folder. The 8 rows replace no test: each test in the coverage table checks a first edit, spacing, price or joins, which the rows don't.

## What the player will see
Nothing.

## Not asked for
Nothing.

## Edit time and derived state
Test code only, so edit time is unchanged. Derived state: none.

## Test time
- Basis: T-6573's three groups, 274 rows, passed in 2.73 s together (notes/T-6573.md). On at most three threads that is at most 0.03 s of one core per row.
- **8 rows: at most about 0.25 s of one core, spread over three groups.** The full run's tests took 82 to 137 s in the logs I found (12-19 to 12-26), so it won't show. The table has about 360 rows today.
- For comparison, 96 rows: at most about 3 s.
- The per-row time was not measured on today's master. The builder reports `edit_table`'s time before and after, with no limit on it.

## When a row fails
The builder never changes an expected result, a measure or a distance to make a row pass, and never picks a `held` id.
1. If the layout itself doesn't lay, or a step aims at the wrong piece, that is the fixture: fix it, at most 2 tries, then stop and report the shape.
2. If a step is refused or a fault is listed: run no variations. Report the row, step, fault text, and the function that caused it if the text names it.
3. **No open task owns such a fault today**, so there is no id to write. The report files it as a line (title, context, goal, what a player would see). The orchestrator decides whether it is a fault, files the task, and gives its id. Only then does the row get `held: Some("T-...")`.
4. A refusal that goal Track 4's or Track 9's list allows may be right. That is still the orchestrator's call, made on the refusal's name.

## Order with trees not landed
File lists from `git diff --stat`, 12-28.
- **t8161 first.** It edits the same file (new refused rows, two `Edit` kinds, `Row::refused`) and renames refusals.
- **t7883b, either order.** It edits `t7883_what_a_cable_refuses` in the same file, and one condition each in `passing.rs` and `addtrack.rs`, for cable cars only. The second to land rebases.
- **t8019, either order.** It changes how a line is drawn where single tracks merge (`ends.rs`, `drawn.rs`, `lateral.rs`). No row here has such a merge.
- **t8055 and t7758 don't matter here.** The first is about a loop's stops, the second about saves and paste. Neither touches the table, `passing.rs`, `addtrack.rs` or `net/spread.rs`.

## Production files
```
trainworld/sim/src/track/wasm/edit_table_tests.rs#passing_layout#add_a_track#delete_at_station#branch_off_a_station
trainworld/notes/T-6606.md
```
`passing_layout` and `T-6606.md` are new. One landing.

## Done command, fixture, stop rule
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test edit_table`, once before the change for master's result and time, once after.
- `node trainworld/checks/gates.mjs --change tooling --deletes trainworld/notes/T-6606-plan.md`
- The landing runs the full suite. No WASM, game run or benchmark.
- Fixture: `Shape::station_table` and `over_a_crossover` in the same file.
- **Stop** when a row fails for any reason but the fixture, when an existing row changes result, or when the change needs any file outside the list.

## Estimate and builder
About 40 minutes, a guess: 10 for the rows, two test builds (a full compile took 6 minutes in the runs log), one fix, the report. Builder: Gemini Neon.

goal T1 (Track 1): closing T-6606 or building the 8 rows changes nothing a player meets; the goal has no other open task
goals: none further away
edit time ok
derived state: none
visible: nothing
limits: ok
VERDICT: simpler exists: close T-6606 and build nothing. (`tasks.py launch` refuses this line on purpose. Whoever chooses the 8 rows changes it to "simplest".)
