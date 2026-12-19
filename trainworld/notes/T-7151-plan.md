# T-7151 plan: a trip shifts as far as its train's slack allows

**Call made mid-build, 12-19 16:33 (orchestrator, to t7151):** Review: trainworld/notes/T-7151-review.md (on master, VERDICT PLAN CHANGE). Mid-build call on finding 1: the boarding account runs moved trains at their moved time (draw), so riders, crowding and fares follow the train to its new hour; the moved time is the one truth (boarding.rs around line 1744 and every reader the review names). Figures change only on lines with moved trains; say in your report which tests' numbers moved and why. Finding 2: fold it (drop run_deps_with's floor at ready in favour of hand_over's end-of-trip pass) only if it deletes code and the full suite stays green; otherwise leave it and say so. Keep both strings as they are. Fix the smaller points the review lists if they are real faults. Then run agent_cargo.py test --full (with --demand if boarding moved), wasm, npm run check, gates.mjs --change feature, and report. Ask before changing any other test's expected result, loosening a check or changing a rule.

Written against master 3ac4c0460. Paths are under `trainworld/sim/src/track/` unless they start with `app/`, `docs/` or
`wiki/`. Nothing here was run. Her ask, 12-19 (notes/T-7151.md): a shift limited by the real slack, "hours" for a line
with one train a day, and the refusal saying the train hasn't arrived yet.

Neon's check (notes/T-7151-check.md, "5. gaps") passed this plan, and its three fixes are folded in below: the timed
partners' window, the player-only reach for plain reads, and the end of a trip moved earlier with no next trip.

This does what she asked. One number changes that she didn't name: the 30 min outer cap becomes 12 h. Only a train
that leaves once a day can reach it (see "Simplest model"). Count lines keep their 2 min. That limit is real, and she
said after the turnaround explanation to "leave it as is".

## What limits a move today (read from the code)
- `move_range` (move_train.rs) has three limits.
  - Rule 1: the stand at each end, at least `TURN_MIN_S` (60 s). Hover "Leaves" when moving later, "Arrives" when moving earlier.
  - Rule 2: one minute or more (`line_occ`) from the trains of its own line going the same way. Hover "Close".
  - `Why::Far`: `MAX_MOVE_S` = 1800 s, a fixed outer cap.
- A train that stands more than an hour (`HANDOVER_MAX_S`) leaves service and another starts. For such a trip
  `Trip::next` and the trip before it are None, so rule 1 never applies to it. One train every 4 h is one of these.
  - Only Far and rule 2 limit it, and rule 2's neighbour 4 h away is outside the trips window
    (`dep + 2*hcap + MAX_MOVE_S + 120`, hcap at most 1 h). So **today the 30 min cap is the whole limit wherever there is slack**.
  - On a headway line whose trains do hand over, rule 1 already gives the stand minus 60 s.
- `MAX_MOVE_S` has a second job: it is how far every lookup widens to catch a moved train (lattice.rs, timing.rs, gap_pass.rs).
  - The trips window (`line_window_as`) and `prune_eras` don't widen at all. They are only safe because a move is at most 30 min.

## Simplest model and invariant
- **Invariant: a move is limited by rule 1 (its train's real stand at each end) and rule 2 (its own line's order), and
  by nothing else short of half a day. Every window that finds trains reaches as far as that line's own moves do.**
- Two parts.
  1. **The cap goes from 30 min to 12 h (`MAX_MOVE_S` = 43200).**
     - A move is a shift of a time of day: +13 h is the same train as -11 h. So half a day is the most a move can mean, not an invented number.
     - Rule 2 can't bind for a run with one departure a day, because its neighbour is the same departure tomorrow, moved
       by the same move. So something must end the range, and 12 h is the only bound that loses nothing.
  2. **The lookup windows widen by the line's own moves, not by the cap.**
     - New `moves::reach(&[Move])` gives the largest earlier and the largest later seconds in a list.
     - New `Service::move_reach(l, eras, plain)` folds the moves a reader applies: as they run now plus the eras' moves, or the player's alone for plain reads.
     - It is the one owner of "how far a moved train can sit from its pattern". Every window below reads it.
     - Most lines have no moves or small ones, so most windows get narrower than today's 30 min.
- The gap pass keeps its own 30 min cap on the game's own shifts. That cap is unchanged in value and moves to its own
  constant `SHIFT_MAX_S` in gap_pass.rs, so the 90 s gap and auto-space never move a train hours.
- Why nothing simpler works: only raising `MAX_MOVE_S` would widen every lookup on every line with a move to ±12 h
  (thousands of departures per call on a frequent line). The trips window and `prune_eras` would still drop a train moved
  hours (it would vanish from the map and the schedule hour blocks).
- Rule 2's neighbour must be found wherever it is.
  - First `move_range` looks in today's window: the 30 min term goes and the line's reach comes in.
  - If either same-run neighbour is missing, it looks once more over ±(12 h + dur + hcap + reach).
  - The second call happens only for the first or last train of a run's service day, or on a sparse line. That keeps clamp_moves cheap.
- Track rules: none touched. 0 rows added, 0 removed.
- Goals: none made less true. No new refusal: Far keeps its meaning with a new number, and the Arrives hover is reworded.
- Per-train shifts for Space trains evenly: they don't come for free. Auto-space keeps `REACH_S` (6 min) and count lines keep 2 min.

## Places that change
- **moves.rs**
  - `MAX_MOVE_S`: 1800 becomes 43200, with a doc line saying it is half a day because a move is a shift of a time of day.
  - New `reach(mv) -> (earlier, later)`: 0 for an empty list.
  - `secs` keeps its clamp to `MAX_MOVE_S`. This is a guard on loaded seconds only; `clamp_moves` holds them to the range.
- **service.rs**
  - New `Service::move_reach(l, eras, plain)`: `moves::reach` over the moves the reader applies, the larger of each side.
    It reads `moves_of(l)` and each era's `moves`, or `moves::player(&moves_of(l))` alone when `plain`.
    That is the same list `run_deps_with` applies when `plain` (and `comp_key`'s `line_words` reads), so the gap pass never pads by its own moves.
  - `line_window_as`: the run window's start widens by the later reach and its end by the earlier reach, passing its own `plain`.
  - `hand_over`: a trip whose train takes no next departure ends at its moved end (`ready + moved`, its own run and
    turnaround as moved), still floored by the era wait (`from`) as today.
    - Today it keeps `end` floored at `ready`, the unmoved end. A train moved 6 h earlier with no next trip would stand
      drawn at the far end for 6 h.
    - The floor at `ready` in `run_deps_with` stays. It is what lets a train moved earlier still take its next
      departure, and pairing still reads `ready`.
    - So the fix is one rule at the one place that knows whether a train goes on. `run_deps_with` keeps its rule.
- **service/eras.rs** `prune_eras`: `keep` also subtracts the line's later reach, so an era lives as long as its moved trains can still be drawn.
- **service/lattice.rs**
  - `lattice_deps_moved` and `lattice_deps_local_moved`: widen by `moves::reach(mv)` (start by later, end by earlier), not ±`MAX_MOVE_S`.
  - `move_dep`: its comment becomes "half a headway is at most two hours". The headway is 4 h at most; the ±7200 window is right as it is.
- **timing.rs** `train_lost`: the `moves_of` closure widens by `moves::reach(mv)`.
- **gap_pass.rs**
  - New const `SHIFT_MAX_S` = 1800 (the game's own shifts). `Seen::new`'s pad, `Model::range` and `clear_shift`'s stop read it instead of `MAX_MOVE_S`.
  - `build_row`'s `pad`: `MAX_MOVE_S` becomes `svc.move_reach(l, &[], true)` (the player's moves, as `line_trips_plain` applies them), the larger side.
- **move_train.rs**
  - Module doc: rule 1's wording gains "a train going into or out of service has no stand to keep".
  - `move_range`: the trips window drops `MAX_MOVE_S`. Its start widens by the line's earlier reach and its end by the
    later reach, so a train moved earlier is still found once its trip ends at its moved end. If either same-run
    neighbour is missing, it fetches once more over the wide span. lo and hi still start at ∓`MAX_MOVE_S` with `Why::Far`.
  - `Range` gains `hw`, the picked trip's headway, from `me.hw`.
    - `move_op` reads it from each group member's range in place of its ±1 s `line_trips` lookup. That lookup already
      misses a trip moved more than a second, since it filters by where the trip is drawn.
    - One owner for "this departure's headway", and one trips call fewer per step.
  - `group`: the partner's trips window (fixed ±7200 s around `g`) widens by `move_reach` of the partner's line, so a
    partner moved more than 2 h with this train is still found and `reset_moves_op` takes it back too.
- **app/src/i18n/messages/en.json** and **context.json**: `trainMove.arrives` and `trainMove.far` change (strings below).
  The other languages go stale on their own (`sources/`).
- **docs/track-and-service.md** "Moved trains", Range sentence:
  - "at most 30 min (`MAX_MOVE_S`)" becomes "at most 12 h either way (`MAX_MOVE_S`: a move shifts a time of day)".
  - Add one clause: a train going into or out of service has no stand to keep, so only its own line's trains limit it.
  - Add that lookups widen by the line's own moves (`Service::move_reach`).
- **wiki/scheduling.md** "Moving one train":
  - Add: "Earlier, it can go only as far as its train has arrived. A train starting or ending its day can move hours."
  - Run `wiki_build.py`.

Stop rules:
- `a_train_on_a_count_line_moves_two_minutes_either_way` and `a_train_keeps_clear_of_its_lines_neighbours` pass unchanged.
- gap_pass_tests and the auto-space tests pass unchanged.
- If any of them needs its expected result changed, stop and report (CLAUDE.md "A failing test").

## Readers (grep, master 3ac4c0460)
| Thing | Reader | Owner after |
|---|---|---|
| `MAX_MOVE_S` as cap | move_train.rs:111, :112; moves.rs:135 | moves.rs (cap, 12 h) |
| `MAX_MOVE_S` as window | lattice.rs:359, :369; timing.rs:819; move_train.rs:96; gap_pass.rs:677 | `moves::reach` / `Service::move_reach` |
| `MAX_MOVE_S` as gap's own cap | gap_pass.rs:154, :186, :189, :232 (import :19) | gap_pass.rs `SHIFT_MAX_S` |
| `MAX_MOVE_S` in text | docs/track-and-service.md:2261; daily.rs:390 (test comment "way beyond simple mode's MAX_MOVE_S", no longer true at 12 h: reword to "an exact line keeps no stand") | docs |
| run window pad | service.rs:1253-1256 `line_window_as`, called by `trips` :1212, `line_trips` :1223, `line_trips_plain` :1233, `line_window` :1241 -> trip_memo.rs:94 | `Service::move_reach` |
| era lifetime | eras.rs:330-331 `prune_eras` | `Service::move_reach` |
| plain reach | gap_pass.rs:677 `build_row`; service.rs:1045 (`run_deps_with` plain applies `moves::player`); gap_pass.rs:540 `comp_key` `line_words` | `Service::move_reach(.., plain)` |
| partners' window | move_train.rs:174 `group` (±7200) | `Service::move_reach` |
| a departure's headway in a step | move_train.rs:274 `move_op` (±1 s `line_trips`) | `Range::hw` |
| a moved trip's end | service.rs:1075-1084 `run_deps_with` (floor at `ready`), :1125-1127 and :1183-1185 `hand_over`; drawn by wasm/service.rs:139 | `hand_over` |
| `Why::Far` | move_train.rs:41, :111, :112, :239; wasm/schedule.rs:190, :204; app/src/game/trainMove.ts:19, :22; app/src/ui/inspector/TrainMove.tsx:31 | unchanged |
| `trainMove.far` | en.json:2912; context.json:2883; 17 languages' messages and sources | en.json |
| `trainMove.arrives` | TrainMove.tsx:25; en.json:2901; context.json:2872 | en.json |
| `move_range` | move_train.rs:176, :233, :320, :376; wasm/schedule.rs:177; tests (move_train/tests.rs, gap_pass_tests.rs:105, :110, timing/tests.rs:528, :540, daily.rs:661, wasm/move_tests.rs:247) | move_train.rs |

## Deletes
- `MAX_MOVE_S` as a lookup width: its five window uses (lattice.rs ×2, timing.rs, move_train.rs:96, gap_pass.rs:677).
- gap_pass.rs's import of `MAX_MOVE_S`.
- `move_op`'s ±1 s `line_trips` call for each group member's headway (read from `Range::hw` instead).
- No switches, probes or scripts.

## What the player will see
- In a rail line's schedule window, a picked train's arrows now go as far as the train really waits.
- On a line where trains go into the depot between trips (one every few hours, or the first and last trains of the
  day), a train moves hours either way, until it is a minute from its own line's next train going that way.
- On a headway line whose trains wait at the ends, it moves as long as the wait, minus a minute.
- A count line still moves about 2 min, since its trains wait only the turnaround.
- At the earlier end the arrow's hover now says the train hasn't arrived yet.
- The "30 min at most" hover becomes "12 h at most". Only a train that leaves once a day can meet it.

Strings (en.json), old -> new:
- `trainMove.arrives`: "Its train gets to {station} at {time}" -> "Its train only gets to {station} at {time}, so it can't leave earlier"
- `trainMove.far`: "30 min at most" -> "12 h at most"
- context.json notes for both say the same in a translator's words (the far one: "no train moves more than 12 hours either way").
- Changelog, one item (area schedule): "A train moved in the schedule window can go as far as it waits at the ends, hours on a line with few trains, up from 30 min."

## Not asked for
- Show the room on the arrows' hover before the limit ("up to 3 h 10 min later")? Idea only; not built.
- Let Space trains evenly use the same slack (`REACH_S` 6 min, gap_pass/auto.rs)? It could then even out lines with
  long waits. It changes trips on ticked lines, so it would be its own task.
- An existing bug, on master today (the check confirmed it): a weekday train moved past midnight runs on the next day
  even when that is a Saturday, and Saturday's own trains don't keep clear of it.
  - A Friday 23:45 train moved 25 min later already runs at 0:10 on Saturday.
  - The range is checked on a weekday only (`clamp_moves`), and Saturday's 90 s gap leaves Friday's train out.
  - Hours of room make it easier to hit. Fix it by keeping a moved train on its own day? That guard would be a new
    refusal, so it waits for her yes and stays out of T-7151.

## Edit time
- No whole-world scan.
- `clamp_moves` calls `move_range` once per stored move per edit, as today. The trips window there loses 30 min and
  gains the line's reach. The second, wide call happens only for a moved first or last train of a run's day, or on a sparse line.
- Lines with no moves pay nothing, as today. `lattice_deps_moved` and `train_lost` get narrower for most lines.
- A line with a move of hours widens its own hour blocks (`line_window`, trip_memo) by that much. That is the cost of drawing that train.
- `moves::reach` is a scan of one line's list per call: tens of moves, no cache.

## Derived state
None. The reach is worked out from the moves list each time. If a profile ever shows it, it would go beside the list's `Arc`.

## Production files
- trainworld/sim/src/track/moves.rs#MAX_MOVE_S#reach
- trainworld/sim/src/track/service.rs#move_reach#line_window_as#hand_over
- trainworld/sim/src/track/service/eras.rs#prune_eras
- trainworld/sim/src/track/service/lattice.rs#lattice_deps_moved#lattice_deps_local_moved#move_dep
- trainworld/sim/src/track/timing.rs#train_lost
- trainworld/sim/src/track/gap_pass.rs#SHIFT_MAX_S#new#range#clear_shift#build_row
- trainworld/sim/src/track/move_train.rs#move_range#Range#group#move_op
- trainworld/sim/src/track/move_train/tests.rs#a_train_with_hours_of_slack_moves_hours#a_train_moves_as_far_as_it_stands
- trainworld/sim/src/track/daily.rs (test comment only, one line)
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/track-and-service.md, trainworld/wiki/scheduling.md (and wiki/read/ by wiki_build.py)

## Tests and done
Fixture: `corridor(3)` from hours_tests.rs (its headway line h), with `set_headway` from tests.rs, as move_train/tests.rs already does.
- `a_train_with_hours_of_slack_moves_hours`
  - Setup: h at one train every 4 h (tph 0.25), so its trains leave service between trips.
  - The picked trip's range goes past 3600 s each way, and each end is `Why::Close`.
  - Walking it in 600 s steps reaches hi with no train entering or leaving service (`shape`).
  - The moved trip comes out the same from a `line_trips` window that starts 2 h after its unmoved departure, and from `svc.trips` over its new hour.
  - Walked the other way to lo, the trip (no next) ends at its moved end, not its unmoved one: `end` is `ready + moved`,
    and it is not drawn at the far end after that.
  - Undone, it is to the bit.
- `a_local_moves_the_express_timed_behind_it`: an existing test, unchanged. It still shows that partners move with a train,
  now through `Range::hw`.
- `a_train_moves_as_far_as_it_stands`
  - Setup: h at a headway that leaves about 20 min spare a round trip, so trains hand over and stand about 10 min at each end.
  - hi is the far-end stand minus 60 s (`Leaves`) and lo the first-stop stand minus 60 s (`Arrives`), both over 120 s.
- Existing tests unchanged (stop rules).
- Done:
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change feature`
- Budget row "Trip figures, sim": Rust tests only. No figure change is expected on the real NYC save, because no saved move
  passes 30 min and the windows find the same trains. The orchestrator's figure run can be skipped. No benchmarks.

## Estimate and builder
- About 70-85 min of one agent: one sim change across six files with the check's three fixes, two tests, two strings and two docs. That is close to
  T-7118's 66 min builder run (notes/agent-tokens.jsonl).
- Builder: **Astra**, since it touches both sim/ and app/.
  - The app part is only the two message strings in en.json and context.json, with no TypeScript.
  - So if Astra is out of usage, Neon can take the whole landing.

VERDICT: simplest
