Review of T-8203 landing 1a, by reading only. Paths are under `trainworld/sim/src/track/` in the tree. No behaviour change found. One call drops the line's pick; it is harmless now and wrong once 1b stores Tram.

**1. Same answers: PASS.** `run_type(list, pick) == Tram` is `stops_family == 1` whenever the pick isn't Tram.
- No code stores Tram: the picker takes `PICKS` only (`wasm/money.rs:523`), the save reader gives only HighSpeed, Metro and Intercity (`save/blocks/early.rs:72, 90-94`), and `fit_kind` and `rebuild.rs:770` set Train.
- Empty lists, ports and stops without track are family 0, busway 2, monorail 3, cable 5, maglev 6. All answer "not tram", as before.
- Separate lists are still asked one by one with `||` (`cycle.rs:214`, `cycle.rs:1535`, `validate.rs:809`, `lines.rs:1136`, `lines.rs:1194`), so a tram and monorail mix answers as before.
- `plain_cycle` without a line keeps Train's motion and standing times (`cycle.rs:1537-1538`).

**2. The right pick: one fault.**
- **FIX 1, `wasm/platforms.rs:1224`** (called from `wasm/links.rs:1498`): `plan_lost_stop` passes a bare `View` to `plan_removal_ops`, and `From<View>` makes it Train.
  - It then goes through `route_on_track`, `routing_base` (970) and `simple_split` (695) to `autofill`, whose search has no line and so uses that Train.
  - It takes a loop with one lap that loses its first station, opens into a line with two ends, and has a stop served one way only. `edited_stops` just before it uses the live line's pick, so the two searches would disagree.
  - Player: nothing in 1a. After 1b, deleting that station on a tram line with no tram stop left makes the search refuse tram track, so one-way stops can be split wrongly or the line left without a route.
  - Fix: `self.plan_removal_ops(l, d, view.with_pick(pick))`, with `let pick = d.pick` before it. The plan's list missed this place too.
- Correct: `set_line_with_service`, `resplit_routed`, `impact.rs:399`, `load.rs:248` and `347`, `mend.rs:413`, `filled`, `see`, waypoints (`vias.rs:459`, through `see`), and `edit_from`'s early return. A new line gets Train. A cloned or sketched line gets `d.pick` through `see` and `filled`.

**3. Tram questions left: PASS.** `Network::stops_tram` is gone. What still reads stops is what the plan keeps: `turn_end.rs:551`, `stop_places.rs:508`, `stands_tram` (`cut_off.rs:241`), `path_tram` in `CycleInput::of`, `fit_kind` (`edit.rs:528-535`) and the picker gate (`money.rs:524`). The app asks only through `TrackApi::stops_tram` (`clockEdits.ts:419`).

**4. Cost: PASS.** `run_type` does the same walk over the stops, plus an empty list and a match. It runs once per search set-up (`cycle.rs:214`, `cycle.rs:1535`, `order_table.rs:73`, `order_table.rs:708`) or once per way (`aims.rs:442`), never per step: the searches read the stored `tram` flag (`order_table.rs:147`). `check_route_with` still stops at the first yes.

**5. The two fields: `LineView::pick` earns its place, `EditFrom::pick` doesn't.**
- `LineView::pick` is read by the search without a line, by `prepare_with` for a line not stored yet, and by `gap.rs:594`.
- `EditFrom::pick` copies `line_pick`, and its only reader that matters is `see_stops`. Its nine callers have a `d`, a live line, or a new line that is Train, so `see_stops` could take the pick as an argument.
- The picks at `turns.rs:68` and `turns.rs:1435-1437` are never read, because `CycleInput::of` ignores them.
- On the edge: the plan chose this field and it does no harm in 1a, so I don't count it as a fix. The silent Train in `From<View>` is what hid FIX 1; removing that conversion would make the compiler find such calls.

**6. The new test: PASS, but narrow.** Without the change it doesn't compile (no `pick` field). With the fields but without the early-return line (`paths.rs:307`) its Metro check fails, and without `d.pick` in `see` its Intercity check fails. It doesn't reach the autofill search or FIX 1; the autofill test planned for 1b should also delete a loop's first station.

VERDICT: FIX 1
