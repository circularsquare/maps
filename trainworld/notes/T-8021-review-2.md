I read code only and ran nothing. Points 1 and 3 of the first review are mended. Point 2 is mended for running lines on two-way track, but the mend breaks two neighbouring cases.

## Fixes

**1. On one-way track, a turn that needs the way past an unbuilt station no longer counts as waiting for it.**
- **Where:** `net/cycle.rs:1774-1777`. The new check asks only whether a shunt from a nearer switch fits. It doesn't ask whether the train can get from that switch back past the station.
- **Why it can't:** on one-way track the way back runs against the track. An ordinary move there doesn't exist (`compile.rs:1605`, `cut_from` needs `track_of`). A stub walk either stops at the second switch or is marked as passing the station.
- **What disagrees:** the search marks every such route `past` (`steps.rs:87, 99-105`), while the stored path now reads as not waiting. `shunt_move` also hides any stub moves inside the longer span.
- **New on this branch:** when the return leaves at X1, master measures from X1, finds the station inside the span and reports the wait.
- **Player's path:**
  - On an ordinary double track, a line runs past its last stop, turns 220 m past crossover X1 and comes back wrong-way to X1.
  - A two-way branch X2 leaves the same track 180 m beyond X1 and leads nowhere useful. There is at least 220 m of track past it.
  - The player draws a station between X1 and X2.
  - `rests_on_unbuilt` is now false, so the game doesn't draw the crossover the line will need (`wasm/turns.rs:1143, 1206`).
  - At Construct, `turned_past` misses the line, so no blueprint crossover is brought with the station (`wasm/links.rs:313-315`). The built station cuts the turn, and the stored route no longer runs.
  - If X2 is a useful crossover, the line can be routed over it, so the harm is small.
- **Fix:** skip the station only if every step between it and the nearer switch is an ordinary move, both in and back. In code: `move_ok` on `path[i..k-n]` and on `path[k+n-1..2k-i]`, where `n` is the nearer span, also allowing `shunt_out_ok` on the first step back. Add this double-track shape as a test. The sentence added to `docs/track-and-service.md` needs the same condition.

**2. A planned line is now priced from a switch its own search can't use.**
- **Where:** `shunt.rs:401`. `shunt_starts` always walks with `View::AsBuilt`, so `reversal` crosses the unbuilt station for planned lines too.
- **What disagrees:** the planned search won't shunt across the station if it has another way, so it measures from X2. The stored price and timetable measure from X1.
- **Size:** with switches 180 m apart, the stored round trip is 360 m short, about 16 s at 80 km/h or 8 s at 160 km/h. `assert_price` allows about 6.2 s on a two-stop line, so `cycle.rs:1613` would panic in a test build.
- **Player's path:** plan a line over built two-way track with an unbuilt station between the two switches. Its trip time is too short until Construct, then grows.
- **Whose fault:** partly the first review's, which said to take the guard out of `reversal`. That guard kept planned lines right. Master has this mismatch when the return leaves at X1, but not when it passes both switches.
- **Fix:** give `reversal` the line's view. A running line walks past unbuilt stations, a planned one stops at them. Fix 1 is still needed.

## The three earlier points

| Point | Result |
|---|---|
| 1. Slow charge inside a shunt | Mended. The price now leaves out the same moves as the search. |
| 2. Drawing a station moves a running line's turn | Mended for running lines. The mend causes both fixes above. |
| 3. Tests that fail on the old code | Mended, see below. |

## What you asked about

- **First fitting switch:** right. The loop keeps the farthest switch that leaves room, stops at a run's own stop, and matches the search's limits.
- **Can a real wrong-way move cost nothing?** Not that I found.
  - Moves are free only from the shunt's entry to its exit, where the search also charges nothing.
  - The exit is free only when `shunt_out_ok` holds, as in `steps.rs:84`.
  - A wrong-way run that continues past the first switch is still charged.
- **Sharing `shunt_move`:** sound for pricing. In the waiting check it is safe only once fix 1 is in.
- **Is the look for a nearer switch bounded?** Yes, by 16 pieces, once per unbuilt station in the shunt.
- **Can it answer differently before and after Construct?** Yes.
  - On two-way track the route stays valid, but the turn moves from 40 m to 220 m past X2. That is correct once the station is built, but nothing warns of it.
  - On one-way track the answer before Construct is wrong (fix 1).
- **Saves:** nothing in the stored path changes on opening. One known leftover remains: a waypoint on the last stretch, which the shorter turn no longer reaches. The 41-save count found none, but it predates these fixes.
- **Simplicity:** working the switch out from the path is still the simplest model. Both faults come from ignoring the view or the track's way, not from the model.

## Do the new cases fail on the old code?

| Case | Master | First version of this branch |
|---|---|---|
| Hand-made path | fails | passes |
| Return through both switches | fails (220 m, wants 148) | passes, as expected |
| Station between the switches | fails, only after the station is drawn (reads as waiting) | fails (turn moves to 220 m) |
| Slow move inside a shunt | fails | fails |

The station case uses two-way track and never runs the planned search after drawing the station, so it misses both faults. Calling `check_shunt_price` again at its end would show fix 2.

## Runtime checks that could still show a fault

- **The new cases themselves:** whether the waypoint edit is accepted, whether the route takes the expected switch, and whether `slow_s` is above 0 on the way in.
- **`t7359` and the full Rust run:** the `cycle_past mismatch` check (`cycle.rs:1614`) and `assert_price` run on every search, so they could hit either fault in an existing scene.
- **The ten Sao Paulo removals:** the only proof that the interior slow charge caused the 1.2 s. Reading supports it but can't settle it.
- **The 41-save comparison:** needs repeating, with waypoints and waiting lines counted as well as spans.
- **`t6124`, `t5348` and the Warsaw replay:** should pass. A failure would mean the timetable and price disagree on a span.

VERDICT: FIX 2
