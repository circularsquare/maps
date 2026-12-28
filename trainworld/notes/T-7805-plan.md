# T-7805: a waypoint pointed at track the line can't reach is answered at once

Written anew 2026-12-28 by the track lead, with the count from T-8115's build and the second check (`T-7805-check2.md`) taken in; the first version is in git (f54817c3a). By reading; I ran nothing. One landing, Claude Opus, about 50 min. **Start when T-8115 is on master.** Paths are under `trainworld/sim/src/track/`.

## What the count changed

| Spot on the big save | What it is | This task |
|---|---|---|
| line 35, piece 4075 (no answer in an hour) | 22 pieces joined to nothing else | **yes**: one question answers it |
| line 227, piece 5248 (348.9 G after T-8115, about 80 s) | joined, and there is a trip on existing track | **no**: T-8125 |

- For 227 the floors take 3.8 G and 236 searches on existing track 345.0 G. New crossovers are never asked. So `cut_off` says "there may be a way" there and saves nothing, and a limit on the crossover step saves nothing either.
- **Dropped:** the old plan's item 2 (floors and a limit for the crossover step). No counted hover spends its time there.
- `cut_off` over existing track doesn't help 227 either: the searches there run under T-8115's near limit, and one of them finds a trip.

## The rule

**No place is searched for a waypoint on track that no train of the line can reach and come back from.** Stops have this since T-7777 (`cut_off`). The answers don't change.

## The change

1. **`net/cut_off.rs`: `cut_off` also starts from a waypoint's track.** Today `here` is a list of stands: where the walk starts (`into_node`) and where it ends (`stands_at`). For a waypoint both are the entries of its piece, on any track of the piece and either way, passed without stopping.
   Any track, because the search may reach a waypoint on another track than the one pointed at. That only errs towards "there may be a way", as the function must.
   One function with two kinds of `here`, no copy of the walk. The line's ends that lend a turnaround stay the ones it has; a waypoint adds none.
2. **`wasm/vias.rs` `via_slot` asks it before `price_vias`**, over existing track and new crossovers, as a step of the hover as `cut_off_step` is. Cut off: straight to `Unrouted`, with the place picked as now. So the other run isn't priced for `WrongWay` either: no run gets there.
   Not asked with `left_out` (that ask ends in None as now).
3. **Before any search on existing track without a limit** (`price_vias`, the reach with no end, with automatic crossovers on or off): ask `cut_off` over existing track alone. Cut off: skip that search.
   With automatic crossovers off this comes before the crossover step, so it is "before a search without a limit", never "the last step".

About 45 lines in, few out.

## What the player will see

Pointing a waypoint at track that isn't joined to the line's gives its answer at once on every save. The answer, the tag and what a click does are the same.

**Not asked for:** nothing. **Strings, track rules, goals:** none change. **Stops and waypoints:** the same question for both, from one function. **Derived state:** none kept.
**Edit time:** every waypoint hover pays one walk, which ends at the first stop it reaches and comes back from. For stops that was +1% at most.

## Production files

- trainworld/sim/src/track/net/cut_off.rs#*
- trainworld/sim/src/track/wasm/vias.rs#via_slot#price_vias
- trainworld/sim/src/track/wasm/vias_tests.rs#t7618_a_waypoint_click_builds_what_its_hover_showed
- trainworld/changelog/next.json

## Done and tests

- Under `Bound::Check`, wherever `cut_off` says no, every place is priced anyway and none may work. That runs in every waypoint test.
- `t7618_a_waypoint_click_builds_what_its_hover_showed` gains a waypoint on track joined to nothing: hover and click agree, and the waypoint goes in with the line broken, as today.
- `agent_cargo.py test --full`, `track-rules.mjs`, `agent_cargo.py wasm`.
- A copy of `artifacts/trainworld/scratch/t7777/hover2.mjs` with the tree's path: the four spots on the lines' own way and 227 on 5248, tree against master, same answer, place and way both ways. 35 on 4075 in the tree only, with a hard stop of 2 minutes; never on master.
- **Done:** 35 on 4075 does at most twice the work of the tree's own hover in the middle of line 35, same run.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work than the tool allows.
- Changelog, one item, area performance: "pointing a waypoint at track that isn't joined to the line no longer freezes the hover on huge saves" (check the area's name in `AREAS`).

**Stop and tell the track lead** if an answer changes, if one of the four own-way spots does over 10% more work than master's, if 35 on 4075 misses its limit, or if `cut_off` needs a second walk beside the one it has.

## What stays slow: T-8125

Line 227 on 5248, and the waypoint clicks T-8115 leaves at 48-114 G, have one cause by reading. The estimate that aims the search (`SideTable`, `net/aims.rs`) runs over track either way, whatever way its trains go. Near a waypoint that needs doubling back it is far too low, so each search looks everywhere round it, and no place can be ruled out by its floor.
T-8115's "follow-up worth a task" is the same thing. It gets its own plan by the track lead, after a count of where the searched states lie.

VERDICT: simplest

## One count for T-8125 (track lead, 12-28)

While the build is there, on the big save, line 227 on piece 5248 and T-7751's row 48: how many settled states lie in the hop with the waypoint and how many in all the others, and for the winning place its floor against its real trip time. A temporary counter, out again before the hash; the figures go in notes/T-7805.md.
