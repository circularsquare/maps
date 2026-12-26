# T-7864: an exact line is one ring of stops, and a click changes one of them

Written 2026-12-25 by the track lead. Takes over T-7863's landing 2. Two landings, each Claude Opus, budget row "Trip figures, sim". After T-7863 landing 1 (same files, and landing 2 here needs its stop places). Cause and Anita's words: `notes/T-7864.md`. Replays: `artifacts/trainworld/scratch/loopstop/` (`ring*.mjs`, `ends2.mjs`, `helper-click/`).

Anita, 12-25: "every click in exact mode changes literally just one stop. every other stop is fixed." Zoomed out, a click on a station of the line still takes off all its stops there ("exception: yeah thats fine").

## Causes

Her line, as the ring its trains run: K-sw, L-sw, (turn), L-ne, (loop), back to K-sw. It is stored cut in two at K-sw and L-sw. She clicks D, past L where the trains turn.

1. **An extra stop.** `plan_click` (`wasm/platforms.rs`) offers "end extensions", which keep the old end's stop in both runs, and `share_ends` (`runs.rs`) copies a stop put in at a joint into both runs. Either way K-ne appears, which nobody clicked.
2. **The good place loses on price.** It is offered (`run_inserts`) and runs. But `cycle_cost` charges a turnaround at each of the two joints (R100, her 12-15), and D's turn inside a run is charged on top. Trains drive straight through both joints there. Proven by replay: the pick flips exactly where that extra (turnaround minus dwell) outweighs the longer way: 180 s picks the double loop, 120 s picks right. Real round trips: 475.9 s for the right place, 813.4 s for the one picked.
3. **Wrong ends on the page.** The cut stays where the clicks left it, and the page reads its two joints as the line's ends.

R100 stays as it is: two ends, one turnaround each. The fault is that the ends aren't where trains turn.

## Landing 1: the click

One pair of functions in `runs.rs` owns the ring: `ring(&Runs)` lists an open exact line's stops in running order, each joint once, and `cut(ring, a, b)` makes the two runs from it with ring stops `a` and `b` as the joints, pins stored as R22 says.

A platform click that adds a stop, and "Add a stop after":

- For each gap of the ring (for "Add a stop after", the one gap), the new stop goes in with the joints as they are.
- Where the gap touches a joint, also with that joint moved to the new stop. Her click then gives K-sw > L-sw > D, back D > L-ne > K-sw.
- `choose_runs` prices them as today and the cheapest goes in. None runs: the nearest goes in and the line breaks, as today.

That is at most four candidates more than the gaps, and today's per-run inserts, shared-end pairs and end extensions go, so a click prices about as many as now. Count it on the longest exact line of the big save.

Deleted: `end_exts`, the broken-line pairs and `run_inserts` for exact lines in `plan_click`. `share_ends` no longer promotes a stop into the other run for an exact line whose runs come from `cut`; it stays for normal lines and for conversion.

- **One-way loops and balloons** (first stop = closing stop): the ring is run 0 without its closing copy. The balloon's stem growth keeps the old first stop once, on the platform it arrives at.
- **Loops both ways**: two rings. A click changes one lap only, as now (`t6013_circle_on_ring`).
- **One stop**: the second click pairs both runs, as now.
- **An end open to any platform** (Any) that is no longer an end keeps its one stop, on the platform trains arrive at.
- **Taking a stop off** and **moving one** go through the same `ring` and `cut`. A joint taken off passes to the neighbour that prices lower.
- **Waypoints** name a run and hop. When the cut moves, each keeps its gap in the ring. T-7782 later makes them follow a stop, which removes this step.

**Tests.** One helper compares the ring before and after an exact edit and fails unless one stop was added, moved or taken off. It is called where the exact tests' edits go through, so every one of them checks it. New cases: her line with its four stops (a scene on `teardrop` with `loop_tracks: 1`), and the same with K as the clicked stop.

Changed expected results, approved by Anita's words above: `t6030_shared_end_pin_stored_once` (Mid is served toward East only), `t5971_platform_click_past_end_keeps_old_end_both_ways` (both cases). `t6348_router_price_is_the_stored_price` and `t5685_click_path_is_the_commit` case 6 only if they go through an exact line. Any other changed result: stop and ask.

Docs: `docs/track-and-service.md` "Exact stops", the sentences on a shared end. `docs/ui-building.md` already says it.

## Landing 2: the ends

After an exact edit is routed, and once when a save loads, `cut_at_turns` puts the joints where trains turn. The path is known by then, so it searches nothing and moves no train.

- A stop is a turn when its trains reverse there, or when it is the last stop before the trains come back over track they have run the other way (a loop). Both are read in one pass over the round trip's path.
- With two turns, those are the ends. With fewer, or on a true ring, nothing changes.
- With more than two (Anita: "sometimes when people have reversals part way, how do we define ends? we do have to pick one sometimes"): first leave out the stations trains turn at both on the way out and on the way back, as long as two others are left. A line A - F - Z that reverses at F both ways ends at A and Z, however far away F is. Of the rest, the two farthest apart on the map, in a straight line. A tie keeps the ends it has.
- Not by time or distance along the trip: with F near the middle, its two visits are as far apart as A and Z, so a few seconds would decide, and the ends would change with the timetable.
- The pick changes names, bullets and numbering only. Every turn is charged its turnaround wherever the cut is, so an odd pick never changes a route.
- The first of the two stays the end that was first, else the one nearer the old first stop, so numbers in the list move as little as they can.

Then every reader of a line's first and last stop is right: names, "to X", the diagram's bullets, stop 1.

**Step 1, before the rest:** count on the held saves how many exact lines move their cut, and what that does to riders, since an exact line's runs are packed as two one-way lines (`asymmetric`). If riders on a line move by more than 1%, stop and report the lines: then saved lines are cut again at their next edit only.

**Tests:** the four click orders of `ends2.mjs` give the same two ends; A - F - Z reversing at F both ways ends at A and Z, with F nearest the middle and with F farthest out; a branch reversed at once on the way out only; a ring keeps its own; a save with a waypoint on a moved gap loads with the same route.

## Track rules (hers; both approved 12-25: "yes new rules ok.")

- R48, old, with her 12-25 yes: "Running an exact line pins all stops except ends open to any platform, and every stop edit keeps the pick of each stop it keeps and adds only the stop the player clicked." (33 words; the check allows 30.)
  New: "Running an exact line pins all stops except ends open to any platform, and every click changes just one stop."
- New, with landing 2: "An exact line's ends are the stops where its trains turn around, reversing or looping; with more, the two farthest apart, leaving out stops trains turn at both ways." (her yes, 12-25: "ok that rule for picking ends is fine.")

## Stops and waypoints

Waypoints already change one at a time. Nothing else is needed.

## Not here: normal lines

Anita: "ideally treating exact and nonexact lines both as circles might be nice... idk." `ring` and `cut` are written so normal lines can use them. First count what reads run 0 and run 1 as out and back; then a task of its own.
