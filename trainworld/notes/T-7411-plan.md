# T-7411 plan: a branch near a planned junction is laid

**Plan check 12-21 (notes/T-7411-check.md): pass with one fix, which wins over the steps below:** `branch_end`'s `Ok(Loc::Node(m))` arm in wasm/draw.rs reads `ports_at(m)` and `port_s(m, c)` too, so another station's platform on the host piece is seen. Starts once T-7228 is on master.

Written from reading master and the t7228 tree. No tests were run. Builder: Claude Opus. One landing, about 80 min, after T-7228 lands.

**Goals.** No new refusal, so Track 4 ("A track you draw is refused only in these cases") gets more true: a cut near a planned junction is not on its list. Track 5 ("starts and ends on the track you actually clicked") still holds: same track, moved about 5 m at most along it.

**One thing goes beyond her words.** A crossover clicked under 5 m from a *built* junction is refused today too. It gets the same slide, because planned and built must act the same.

## 1. The model

**Invariant:** a drawn end that cuts existing track lands, after the snap, at least 5 m from every junction on that track, planned or built. Where the stretch between two junctions has no such spot, it lands on the nearer junction.

**The fault.** `split_room` slides a click clear of a piece's *ends*. A planned junction is stored on the host piece and the piece isn't split, so `split_room` never sees it. `cut_at` does, and refuses. The slide arithmetic also exists three times (`split_room`, `back_on_piece`, `inward_split_s`), none of them knowing about planned junctions.

**The change.** One new function, `Network::cut_spot`, beside `split_plan_at` and below `cut_at`. Given a piece and a chainage, it bounds the stretch by the nearest planned junctions or the piece's ends. It returns a clear chainage, or the nearer bounding node.
- It judges by `split_plan_at`'s own post-snap position, not by the click.
- A cut that snaps exactly onto a planned junction is that junction (today's `Cut::Reuse`, T-7400).
- It keeps today's 5.1 m (5 m plus 0.1 for rounding).
- If the snap to a curve boundary pulls the cut back too close, it moves past that boundary, as `inward_split_s` does now.
- A click on a ramp comes back unchanged and is refused as today. A slid spot on a ramp is not a candidate.

**Rule rows: 0 added, 0 removed, 0 reworded.** "Planned and built act the same" is the only sane reading of the existing rows (R5, R9, R13, R36, R66, R91).

**Why nothing simpler works**
- Dropping `cut_at`'s check stores planned junctions under 5 m apart, which `cut_vertices` refuses at Construct.
- Removing the 5 m everywhere is T-6660, with many more readers, and leaves sliver pieces.
- Always landing on the junction moves a 4.9 m click by 4.9 m, makes four-way junctions, and changes built junctions (T-3690 chose the slide).

## 2. Settled questions

**Slide or land on the junction?** Slide, as at a built junction.

| Click from junction | Starts at | Moved |
|---|---|---|
| 1 m | 5.1 m, clicked side | 4.1 m |
| 3 m | 5.1 m, clicked side | 2.1 m |
| 4.9 m | 5.1 m, clicked side | 0.2 m |

The app snaps the pointer to a junction within 12 px: over 5 m at zoom 18 and out, 2.7 m at zoom 19 (New York). So at usual zooms 1 m already means the junction itself, and the slide is met only zoomed in, with the pointer visibly beside it.

**Hover.** Preview and click both go through `route_op_placed`, so the ghost starts where the click will lay it. Before the first click the snap dot stays under the pointer, as at built junctions.

**Very short piece or stretch (under about 10.2 m).** A branch is laid, starting at the nearer junction, as if that junction were clicked. No refusal of its own. If that node is a station's, the existing platform rules apply.

**Which draws**
- **Branch and merge:** through `split_room`.
- **Crossover:** through `pick_on_edge`. If no clear spot exists it keeps the clicked chainage, so today's answer stands.
- **Flyover ramp:** no change. It splits only its own new piece at least 10 m from the ends, and a failed spot falls back to the next or to flat.

**What stays refused:** two ends of one stroke under 5 m apart on one piece, as on master.

## 3. Places that change

- **`net/paths.rs`**: new `cut_spot`.
- **`wasm/draw.rs`**
  - `split_room` keeps its plain-joint and bare-end cases, then asks `cut_spot`.
  - `back_on_piece` asks `cut_spot` for its spot.
  - `branch_end`: the arm for a located node reads `ports_at` and `port_s`, so a planned junction shows its host. Check by reading whether the `loose` case can reach `back_on_piece` with a planned junction's host port. If so, guard it with `host_at`.
  - `cut_at`: check unchanged, still the single guard. Only its comment changes.
- **`wasm/stroke.rs` `locate_or_stop`**: when a branch slides past a platform, a planned junction within `JOINT_SNAP` ahead becomes the start, as a built one does. Without this, `split_room` would push the start back toward the platform.
- **`wasm/route.rs`**: `drawn_crossover` uses `cut_spot` in `pick_on_edge` and in place of both `inward_split_s` calls. `drawn_tail_merge` loses its own 5 m check.
- **`wasm/manual_crossover.rs` `plan_manual_crossover`**: `snap_split` loses its planned-junction check. The platform check stays first (T-5156).
- **`docs/track-and-service.md`**: the paragraph on route ends near a piece's end, and the drawn crossover's `SplitPoint` clause.

## 4. Readers (grep on master, under `trainworld/sim/src/track/`)

| Thing | Owner | Readers |
|---|---|---|
| `split_room` | wasm/draw.rs:1515 | draw.rs:1178, :1264; route.rs:1101, :1114 |
| `back_on_piece` | wasm/draw.rs:1568 | draw.rs:1283, :1565 |
| `back_on_bare` | wasm/draw.rs:1559 | draw.rs:1178; route.rs:1114 |
| `resolve_plain_ends` | wasm/draw.rs:1163 | route.rs:679; crossings.rs:496 (wants two nodes; a planned one finds no piece and gives none) |
| `branch_end` | wasm/draw.rs:1262 | draw.rs:1177, :1284, :1485; route.rs:1100, :1107; spread_tests.rs:1986 |
| `inward_split_s` (deleted) | wasm/route.rs:240 | route.rs:493, :594 |
| `TrackApi::cut_at` | wasm/draw.rs:89 | draw.rs:188; manual_crossover.rs:329, :372, :406, :450, :509, :545; t7228 tree route.rs:903 |
| `split_plan_at` | net/paths.rs:561 | paths.rs:558; draw.rs:130, :169; manual_crossover.rs:178; tests/answer_tests.rs:623, :624; t7228 tree route.rs:863 |
| `locate_or_stop` | wasm/stroke.rs:561 | draw.rs:1487 |
| `plan_manual_crossover` | wasm/manual_crossover.rs:117 | route.rs:660 |
| `SPLIT_ROOM`, in functions changed here | net.rs:25 | draw.rs:113, :1522, :1544, :1575; route.rs:242-255, :748; manual_crossover.rs:175-183; stroke.rs:562 |
| `SPLIT_ROOM`, untouched | net.rs:25 | paths.rs:603; throat.rs:57, :77; crossovers.rs:145, :150, :1389, :1413, :1415, :1439; move_plan.rs:282 |

- Unrelated functions with the same names: `Network::cut_at` (derived.rs:402) and `Network::branch_end` (net/edit.rs:430).
- `Issue::SplitPoint` stays for stations, added points and ramps. Its readers don't change: app/src/game/issues.ts:60, app/src/map/stationTool.ts:958, wasm/copy.rs:85, wasm/rebuild.rs:923, wasm/stations.rs:945.
- Automatic crossovers pick their own clear spots (`split_point_ok`) and are not touched.
- Re-run the greps after rebasing on T-7228.

## Deletes

- `inward_split_s`, whole.
- The 5.1 m arithmetic inside `split_room` and `back_on_piece`.
- `snap_split`'s planned-junction check (a copy of `cut_at`'s).
- `drawn_tail_merge`'s own 5 m check (a copy of `split_plan_at`'s).
- No saved data changes, so no save conversion.

## What the player will see

Drawing a branch, a merge or a crossover close to a junction you have planned but not built now works. The new track starts about 5 m along from it, as it does beside a built junction. On a piece too short for that, it starts at the junction. The "Too close to the end of a piece of track" message no longer appears for these draws, except on a ramp or a stroke whose own two ends are under 5 m apart.

## Not asked for

- Should "Add point" and stations near a junction get the same treatment? That is T-6660 (P4). Not built here.

## 5. Edit time and derived state

- **Edit time:** one extra fit of the clicked piece per stroke end, one or two more when it slides. No world scan, no skipped cache, no whole-save work.
- **Derived state:** none. `cut_spot` reads the stored planned junctions and keeps nothing.

## 6. Tests

New rows in `branch_off_a_station` (`edit_table_tests.rs`), which R91 already names, so no new `#[test]` and no rule row. Copy the built double and helpers there; for the merge, copy the scene in T-7228's test. Lay everything through `add_route`.

**First, before any fix:** on a built double with one planned branch, a second branch clicked 3 m from it. It must fail with `SplitPoint`. If it doesn't reproduce in 2 runs, stop and report the shape you need.

Then show that:
1. Clicks at 1, 3 and 4.9 m are laid about 5.1 m from the planned junction, and the same clicks after Construct land at the same spots.
2. The preview's start equals the laid start.
3. A click between two planned junctions under 10 m apart starts at the nearer one.
4. A crossover end 3 m from a planned junction is laid, and so is one 3 m from a built junction.
5. A tail merge 3 m from a planned junction is laid.
6. A branch from a station whose platform clearance ends just short of a planned junction starts at that junction.
7. A branch near a built junction with a curve starting 3 to 5 m along is laid, and Construct accepts it. By reading, master lays this one and then refuses it at Construct.
8. Undo restores the network in each case, and existing rails stay put.

**Must stay green:** `t7400_crossover_and_branch_at_one_node_connect`, and case C in `spread_tests.rs` (a start 3 m before a plain end goes on that end).

**Stop rule:** stop and report if an existing test that expected a refusal now gets track, or if any rails-kept test that passes on master in the same run fails. A grep found no test that names `SplitPoint`.

## 7. Done

- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `node trainworld/checks/gates.mjs --change fix`
- One changelog item with `tools/changelog.py add` (track area, `--fix`, noting it fixes unreleased T-7222 and T-7228).
- Budget row "Trip figures, sim", without `--full`: no route or capacity change. No WASM build, app change or game run. No new player text.

## Production files

- `trainworld/sim/src/track/net/paths.rs#cut_spot` (new function)
- `trainworld/sim/src/track/wasm/draw.rs#split_room#back_on_piece#branch_end#cut_at`
- `trainworld/sim/src/track/wasm/route.rs#inward_split_s#drawn_crossover#drawn_tail_merge`
- `trainworld/sim/src/track/wasm/manual_crossover.rs#plan_manual_crossover`
- `trainworld/sim/src/track/wasm/stroke.rs#locate_or_stop`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#branch_off_a_station`
- `trainworld/docs/track-and-service.md`

## 8. Estimate and order

- **75 to 90 min.** Nearest finished tasks: T-7222 95 min (same functions), T-7400 74, T-7261 75, T-7389 128.
- **After T-7228**, which edits `drawn_tail_merge` and is not on master yet. Both go in before the next release.
- **If the first run shows it is too big,** split by landing:
  1. `cut_spot`, `split_room`, `back_on_piece`, `branch_end`, `locate_or_stop` and the merge check. This is the part the release needs.
  2. Crossover ends, and deleting `inward_split_s` and `snap_split`'s check.

VERDICT: simplest
