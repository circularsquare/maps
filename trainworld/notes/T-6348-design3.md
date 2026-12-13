# T-6348 L1 + T-6393, design 3: does a passed station bound a stretch? (read-only, 12-13, tree t6348 diff; nothing run)

**The failures:** 3 tests, all `build_run`'s priced-vs-simulated free-turn `assert_eq!`, line 0 run 1. Priced stops [10, 13]
(`run_stop_nodes`, what the router layers), sim stops [10, 11, 12, 13] (`routed_back_stops` pads a simple line's back
run with the other direction's one-way stops at their mirrored places, so `match_run` can index them; `run.away` marks
11 and 12 passed). `run_turns` on the sim side counts 11 and 12 as stretch bounds (`at` -> `state.stopped`, `next += 1`)
and as own stop nodes (`stops.contains`, which clears `FRESH` in `passed`/`needs_stop`). So `Lends::stretch` sees three
stretches where the router sees one, and the far turnless end's lend lands on the "middle" stretch: priced `Lent`, sim
`Bare`. Exactly diag2's "left open" case.

**What a real train does.** A turnaround is the driver changing ends plus the stand; where it happens doesn't matter.
A station the run passes at line speed has no doors opening and no dwell: for this run it is track, the same as another
line's platform (which the rule already treats as track: `platform_len > 0` is a fresh-turn place, not a bound). A
turnless end lends its turnaround because the train can't reverse at its platform and runs on to the first place it can;
rolling through a platform the other direction serves on the way doesn't change that it's still the end move. Likewise a
fresh departure's free turn is spent before the next stop where riders are served, not before the next platform passed.
The one passed station that does matter is the run's own stop reached out of order (it will serve it after reversing),
and both sides already keep that: `own` reads the run's served list. The padded list is positional bookkeeping for
`match_run`, not a train rule.

**VERDICT: only stops the run serves bound a stretch (for a lend, term 8) or end a fresh departure. A station the run
passes without stopping is track.** The router's rule stands; the sim walk changes. This is the one place "the sim
wins" (T-6393) doesn't apply, because the sim's side here was an artifact of the padded list.

**Changes (sim walk only; router, `cycle_cost`, `lap_price`, `Pass::*` untouched):**
1. `service/build.rs#build_run`: before `end_turns_on`, build the served pair: for `j` in `0..stops.len()` where `j == 0`
   or `j` not in `run.away`, push `stops[j]` and `run.stop_idx[j]`. Stop 0 is kept even when `end_once` marked it away:
   it is the run end `TurnState::depart` reads, and the walk never treats index 0 as a stop. Pass those two lists
   (stops and indices together, so they can never be different lengths: check finding 1's shift stays impossible).
   `stops_at`, `bare`, `run.turn`, `run.pass` are unchanged.
2. `net/validate.rs#run_turns#end_turns_on`: `visits` becomes `Option<&[u32]>` (indices only); the `away` argument, the
   `stopped` local and the "A passed stop still separates two stretches" comment go. One branch: `if at { if rev
   { push AtStop }; state = state.stopped(false, rev); next += 1 } else if rev { reverse } else { passed }`. Doc on
   `run_turns`: stretches count the stops the run serves.
3. `net/validate.rs#open_end_turns`, `net/cycle.rs#lap_price`: `Some((&idx, &[]))` -> `Some(&idx)`. `end_turns` unchanged.
4. The `cfg(test)` assertion in `build_run` stays as written and two-sided (priced: `run_stop_nodes` + own walk; sim:
   served pair + `match_run` indices), `assert_eq!` on the full lists. `TurnState` stays the one owner; nothing new in it.

**Reverses T-6393 step 7 and check finding 1: yes, plainly.** Step 7 passed `run.away` so passed stops bound stretches;
that rule is dropped. Finding 1's warning (never pair a shortened index list with the full stop list) is kept by filtering
both together. diag2's "PLAN CHANGE" is this design. T-6393-plan.md's "What the player will see" needs one line updated.

**Player-visible:** routes, stored prices and the slot pick don't move (router unchanged). Timetables move on one shape:
a simple line with a station only one direction stops at, where the other direction passes it and reverses beyond it
before its next served stop, either lent by a run end that can't turn trains (a one-way single-track terminus) or as the
free turn right after leaving its terminus. Those trains stop standing a second turnaround there (up to 3 min quicker a
round trip by default), matching what the route planner already charged; applies on load. Rarely the other way: a two-stop
run with both ends turnless now has one stretch, so a second lend on it is charged. No controls, text or changelog item
(a player couldn't name it); the NYC figure diff at landing shows if any line moves.

**Stop rule unchanged:** if the assertion then fails on another shape, report line, run, both lists; no tolerance.
