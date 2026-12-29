I found two faults to fix and one behaviour to clear on the held saves. I didn't run anything. This session only allows Read, Grep and Glob, so I didn't use `git show`. I read the T-8232 tree (`.tw-trees/t8232`), whose line numbers match the diff's base, with the diff applied by hand. Line numbers below are the branch's unless marked "base".

## Faults

**1. `sync_stops` now gives a wrong order for a loop that passes its own first station partway round.** `runs.rs:1425-1429`
- **Cause:** `next` starts at the closing stop. The first item walked is that same closing stop, and the search looks for it only before `next`, so it finds the first station's middle visit instead.
- **Traced example:** the way out is `A B A C A`. The way back, reversed, is `A B A F C A`, where F has a platform for the way back only.
  - The closing A sets `next` to 2, C is then not found, and F goes in at 2.
  - The list becomes `A B F A C A`. The old code gave the correct `A B A F C A`.
- **Player's steps:**
  1. Draw a two-way figure-of-eight loop whose first stop is the station at the crossing.
  2. Add a station with a platform for the way back only, on the second half.
- **Result:** `return_rows` finds no row for C or for the middle A. Way-back trains lose those stops in the service (`service/build.rs:98-122` base), while the route check, which no longer reads the list, calls the line fine.
- **Saves:** a line saved with the right order changes too, because the `fits && stops != self.stops` branch overwrites it at the next `set_line`. A rename is enough.
- **Same cause, second case:** `r1_rev` isn't deduplicated here. Two platforms in a row at one station (`B B`) send the second B to an earlier visit of B, if the line has one.
- **Fix:** match the closing stop to the closing row before the walk, and walk stations with adjacent repeats removed.

**2. A line saved with the old wrong order jumps at an unrelated edit, and its way back keeps the old list.** `runs.rs:1444-1452`
- **Cause:** take a saved list `A G B H B A` for the laps `A B H B A | A B G B A`.
  - The old code worked out the same wrong list each time, so nothing moved. The new code works out `A B H G B A`.
  - The saved list isn't in the way back's order, so `fits` is false. The code reaches the plain `self.stops = stops`, which skips `sync_back`.
- **Player's steps:**
  1. Load such a save. Loading doesn't normally rewrite the list: `keep_backs` only refreshes the way back from the saved order.
  2. Rename or recolour the line (`wasm/lines.rs:246` base, then `net/edit.rs:571` base).
- **Result:**
  - The stop list reorders on screen after a rename.
  - `rail_line` pairs the old `back.stops` with rows from the new list (`build.rs:530-531` base). The lengths match, so nothing refuses it, but the names are wrong: G's visit is labelled H, and the passed stop is labelled B.
  - A waypoint on the way back is saved by its row in the old list and read back by the new one (`vias.rs:225-231` and `migrate_runs.rs:22-32`, both base). It can come back in another hop and change the route.
- **Possible further effect (not traced to a changed stop):** if a reroute corrects the list while the runs stay the same, `net/edit.rs:567` (base) sees "same runs, different stops" and refills the runs with `autofill`.
- **Fix:** correct the order once on load, writing both lists together (`sync_kept`). Also have `sync_stops` refresh the way back whenever it changes the list and keeps the paths.

## To clear on the held saves

**3. A line that stops twice at one station can now pass with a visit no train can make.** `net/validate.rs:782`
- **Cause:** the old form compared a visit with the visit across from it. The new one accepts any visit of the other way at that station.
- **Player's steps:**
  1. Run a two-way loop through a four-track station twice, on tracks 1 and 2, then on 3 and 4.
  2. Leave the platforms on 3 and 4 as blueprints, or remove them.
- **Result:** both ways miss the second visit, but each sees the other stopping on 1 or 2. Before, the line waited for Construct or was refused. Now it counts as fine and trains pass that visit.
- **Status:** the plan accepted this on condition that such lines are listed from the held saves. That list doesn't exist yet and should block the landing.

## Your other questions

- **Can a running line stop?** I found no case from the new `NoLapBack` rule. For simple lines, the layouts it refuses already failed because the way back's path starts at another station. Exact lines whose laps start apart always count as sharing no order, so they are exempt.
- **What does the player's list show?** The app shows `line_stops` as it is (`stateRowsParts.ts:684`). The 10 good lines get a better order, apart from faults 1 and 2.
- **Readers left on the merged list:**

| Reader | Safe for this landing? |
|---|---|
| `stop_spread` | Yes. It only ranks candidates |
| `line_spines` | Yes, once 1 and 2 are fixed. It numbers stretches by `back.stops` |
| `turn_offers` | Yes, once 1 and 2 are fixed. It reads `back.stops` directly |
| `keep_backs` | Yes for its partner search. Its refresh copies a wrong saved order, which is part of fault 2 |

- **Is a rule stored twice?** No new stored copy. `RoutedBack.stops` is still the second copy until landing 2, and fault 2 comes from it.
- **Do waypoints follow the same rule?** In the route check, yes: they are matched on each way's own stops. The row they show at and are saved by still comes from the merged list, so faults 1 and 2 reach them.
- **Is there a simpler model?** On the edge. `sync_stops` rebuilds an order by matching, which is why both faults exist. The plan tried ordering by the runs alone and it failed `t7500` and `t7256`, so I wouldn't redo it here.

VERDICT: FIX 1 2

---
# Neon's review
### Simplicity check
The Landing 1 model (`way_rows` from `own_rows`, unified `missed_stops`, leaving `RoutedBack.stops` deletion to Landing 2) is the simplest incremental model. One minor caveat: the new `NoLapBack` guard in [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs) (diff lines 106–109) still carries the `!asymmetric(...)` exception that [T-8065-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8065-plan.md#L8) hoped to drop, because a circle whose two laps share no stations legitimately starts at two different stations.

---

### Concrete faults

1. **`sync_stops` updates `self.stops` without calling `sync_back` when `fits == false`, jumping old-save stop order on unrelated edits and silently desyncing `RoutedBack.stops` in `rail_line`**
   - **Where:** [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1370) & [runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1396-L1405) (`sync_stops`, diff lines 191–206), [edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L571) (`set_line_with_service`), [validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L744) (diff line 98), and [service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L530-L531) & [service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L98-L130) (`rail_line` / `build_run`).
   - **Player's steps:**
     1. Load an old save with a built end-loop line `A B H B A | A B G B A` whose saved `stops` is `[A, G, B, H, B, A]` and `back.stops` is `[A, B, H, B, G, A]`. (On load alone it stays as saved unless `settle_auto` triggers `set_line` at [load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L521-L524).)
     2. Rename/recolour the line (`set_line_look`, [wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L255-L259)) or change train length (`set_line_cars`, [wasm/lines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/lines.rs#L269-L272)).
     3. `Op::Line` runs `set_line_with_service` -> `d.sync_stops(self)`. `sync_stops` computes `[A, B, H, G, B, A]`. Because `back = [A, B, G, B, A]` is not a subsequence of old `self.stops = [A, G, B, H, B, A]`, `fits` is `false`.
     4. `if fits && stops != self.stops` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1396-L1402)) is skipped, so `self.stops = stops` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1404)) runs **without calling `self.sync_back(net)`**.
     5. **Result:** The player's stop list jumps from `A G B H B A` to `A B H G B A` on an unrelated edit, and `d.back.stops` stays stale (`[A, B, H, B, G, A]`, length 6) while `return_rows` has the new order (`[A, B, G, H, B, A]`, length 6). Because `check_route_with` no longer checks `k.stops`, the line stays non-broken, while `build_run` ([service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L99-L129)) passes `rows.len() == stops.len()` and pairs run 1's rows with the wrong stations (G's visit paired with H, H's pass paired with B, B's visit paired with G — corrupting `place_passed`, `apply_end_once`, and `station_built`), and `line_spines` / `via_row` read the stale `d.back.stops`.
   - **Fix:** In `sync_stops`, call `self.sync_back(net)` whenever `stops != self.stops` (not only when `fits` is true), until Landing 2 removes `RoutedBack.stops`.

---

### Answers to each review question

- **Can a line that runs today stop running, or a refused layout come through with trains that can't run it?**
  - *Stop running:* Unifying `missed_stops` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs), diff lines 160–165) now checks partway reversals (`turns.contains(&at.0[j])`) on **run 1** too; the old asymmetric branch ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L788)) only checked `k == 0 || k + 1 == rows.len()` for run 1. An asymmetric/exact line whose run 1 reverses partway at a stub station (`turn_end`) with a one-sided platform on the wrong side (while run 0 has a platform there) passed before and now fails with `OneTrackStop`.
  - *Refused layout passing with trains that can't run it:* Any line whose `RoutedBack.stops` has a stale length now passes `check_route_with` (`line_broken == false`), whereas `rail_line` -> `build_run` ([service/build.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/service/build.rs#L99-L101)) still reads `d.back.stops` and returns `None` (`ls.running = false`). On load `keep_backs` ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L716-L722)) repairs it, and `T-8065-check.md` accepted this for hand-staled lists until Landing 2, but Fault 1 makes stale `back.stops` reachable in normal play.

- **Can a built line in a save change its stops, stop order, times, or platform (`sync_stops`)?**
  - Neither `runs`, paths, times, nor platforms change from `sync_stops` alone (unless Fault 1 corrupts `build_run` on an unbuilt/one-way stop).
  - **What the player's list shows:** For the 10 end-loop cases (`A B H B A | A B G B A`), the list changes from `A → G → B → H → B → A` (wrong: `G` past `B` and `H` stood before `B`) to `A → B → H → G → B → A` (correct: `G` between the two `B`s).
  - **Can an old save's stop order jump on load or an unrelated edit:** Yes — on load if `settle_auto` triggers `set_line` ([load.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/world/load.rs#L521-L524)), and on any unrelated `Op::Line` edit (rename, recolour, train cars) via `set_line_with_service` ([edit.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/edit.rs#L571)) -> Fault 1.

- **Lines that stop twice at one station and may now pass the platform check:**
  - In `missed_stops` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs), diff lines 164–165), `other()` checks if the other way has a platform at **any** visit of station `s`, instead of the mirrored index `n - 1 - j` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs#L792)).
  - A line visiting station `B` twice (`A → B(1) → C → B(2) → D`) where neither way has a platform at `B(1)` but the other way has a platform at `B(2)` previously failed `OneTrackStop` and now passes. Trains can run it (they pass `B(1)` via `run_passes_as` and stop at `B(2)`). Note that [T-8065-note.md](file:///C:/Users/anita/projects/maps/artifacts/trainworld/scratch/orchestrator/T-8065-note.md#L27) notes `held-saves.mjs` and `edit-work.mjs` were not run yet; both still need to run before landing per [T-8065-plan.md](file:///C:/Users/anita/projects/maps/trainworld/notes/T-8065-plan.md#L17-L18).

- **Readers left on the merged list — safe for Landing 1?**
  - `stop_spread` ([wasm/route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L338-L348)): **Safe** (reads `run_nodes(..., 0)` from `d.stops`, not `RoutedBack.stops`; needed for `t6544` / `t5686`).
  - `line_spines` ([wasm/polylines.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/polylines.rs#L372-L388)): **Safe once Fault 1 is fixed** (reads `net.back_run(l)` at line 386; breaks if `d.back.stops` goes stale).
  - `turn_offers` ([wasm/route_search.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/route_search.rs#L140-L237)): **Safe once Fault 1 is fixed** (reads `b.stops` at line 227 and pairs indices against `run_nodes` at lines 216, 231–232).
  - `keep_backs` ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L707-L768)): **Safe and required** for Landing 1 (lines 716–722 repair stale `RoutedBack.stops` for `rail_line` until Landing 2).

- **Is a rule stored twice now?**
  - No new state is stored twice (`RoutedBack.stops` remains temporarily until Landing 2 as planned). In logic, the `!asymmetric(...)` exception for a loop's lap 1 starting at another station is now written in `check_route_with` ([validate.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/net/validate.rs), diff line 107) alongside `return_rows` ([runs.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/runs.rs#L1450)).

- **Do waypoints follow the same rule?**
  - **Route checking: yes** — `match_rows` -> `stood_rows` ([perdir.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/perdir.rs#L323-L328)) already passes each way's own stops (`&runs[r]`) to `cycle_vias` and `serve_walk`, never the merged list.
  - **Display/save row mapping: not yet (Landing 2)** — `via_row` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L225-L237)) and `listed_stops` ([vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L65-L71)) still read `d.back.stops`, so Fault 1 triggers the `nodes != listed` fallback at [vias.rs](file:///C:/Users/anita/projects/maps/trainworld/sim/src/track/vias.rs#L228).

VERDICT: FIX 1
