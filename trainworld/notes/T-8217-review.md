I found one real fault, which needs a fix, and one check from the plan that I can't find a result for. I only read the code and ran nothing.

## 1. FIX: on a loop with Exact stops on, the search stops after 15 places in line order, so the waypoint can land in the wrong part of the line

**Where:** `trainworld/sim/src/track/wasm/vias.rs:355-358`, `:377` and `:407-408`; `trainworld/sim/src/track/net/cycle.rs:175-186`

**Cause:**
- The cutoff assumes places are sorted by estimate. A loop with Exact stops, whose kind is set and whose lap has no reversal partway, has no estimates (`no_partway`), so every place gets 0.0.
- The sort then leaves them in list order: the first direction from its first stop, then the other direction.
- Because 0 is never over the best trip, master searches every place. The new code stops 15 places after the first trip it finds, wherever that is on the loop.

**Why an early, bad place gives a trip:** `route_via_cand` (`:192-196`) first looks for a lap with no reversal. If there is none, it accepts one with reversals. An early place therefore gets a trip wherever trains can reverse on the way out to the waypoint and back.

**What a player does and sees:**
- They have a 30-stop loop with Exact stops on and crossovers along it, and click a passing track between stops 25 and 26.
- If a trip with reversals is found between stops 3 and 4, the search ends around stops 18 and 19. The waypoint is listed there, and trains run ahead to it, reverse, come back and reverse again. Master puts it between 25 and 26 with no reversal.
- On a loop run both ways, a waypoint on the second direction's track can be missed entirely, because all of the first direction's places come first.
- This is an ordinary click close to the line, which the plan says the cutoff never touches.
- Moving a waypoint has the same fault. Its old place is tried first, then the list from the start.
- If trains can't reverse anywhere on the loop, the early places give no trip and the result is still right.

**Fix:** start the count only where the places have real estimates (`floors[i] > 0.0`). These loops then search every place, as on master.

**Tests can't catch this:** they run in `Bound::Check` by default, which turns the cutoff off (`:366`, `:407`). It needs one test under `Bound::On`, with an Exact stops loop of more than 16 places.

## 2. Not shown: "about a minute slower" comes from one line

- **What the code allows:** the search runs in rounds, with limits of the least estimate plus 60 s, then plus 600 s, then the final limit. The loss is under 60 s in the first round, but can reach about 540 s in the second. In the last round only the final limit bounds it: twice the least possible time with Auto-build crossovers on, and possibly nothing otherwise.
- **Worst shape:** a long line with closely spaced stops, and a waypoint on a branch where trains can't reverse nearby. Many places then have similar estimates, all far too low. A shorter line can be hit too, if it has more than 16 places within 10 minutes of the least estimate. There, 9 minutes is a large share of the round trip.
- **What is missing:** the plan asks for three far waypoints on other lines of the big save, each within 1% with the cutoff off and on. `artifacts/trainworld/scratch/t8217` holds only the original cases. Get those results before landing, or point to them if they are elsewhere. I don't count this as a code fix.

## Checked, no fault found
- **Refusals:** the count starts only once a usable trip is found, so the cutoff can't turn "found" into "none". A trip without the return run doesn't start it. A trip waiting on unbuilt track doesn't either, unless the waypoint's own piece is unbuilt.
- **Retries:** if the chosen place can't be built, up to 8 places are tried, now from the shorter search. In theory all 8 could fail where one of master's 8 would work. I found no concrete case.
- **Hover and click:** both use the same function, order and count. The order depends only on the estimates and the list, and a paused hover replays the same steps.
- **What the 15 counts from:** the first qualifying trip, not the best one. Later, better trips don't extend it. Places that give no trip still use up the count.
- **New crossovers:** the passes before and after the crossover search still find a trip whenever master does.
- **Dragging onto a chosen row:** this tries a single place, so it isn't affected.
- **Undo:** still one edit.
- **Stops:** adding a stop has no cutoff, and the plan says why. Until fault 1 is fixed, a stop and a waypoint at the same spot on such a loop can land in different parts of the line.

The cutoff itself is a simple enough model, and fault 1 needs only one more condition on it.

VERDICT: FIX 1
