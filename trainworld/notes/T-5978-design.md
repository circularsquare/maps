# T-5978 design round after two failed runs (2026-12-09, revised after Fable's review)

Read: the T-5978 plan, check, both reviews, spin diagnosis, run-2 brief, the tree's notes (reruns 1-19) and diff
(uncommitted, base 8d0fefa00, 20 behind master); master 2945fe360 `Pass::new`/`Pass::stops` (cycle.rs:430-445,
:580-594), `stand_at` and `autofill_in` (runs.rs:46-64, :366-406). Fable's review:
artifacts/trainworld/review/t5978-design-fable-2026-12-09.md. Her 12-09 on the direction: "yeah that seems like a
strict improvement. lets do it".

## 1. What the player sees as broken

Her 12-09 call: a station on a joint where the track count changes stays there with its platforms on one piece (its
home piece), instead of being refused or shoved onto the wider piece. That switch is T-5861; T-5978 is its groundwork
on master: a platform dragged to another track at a track-end station does nothing (`platpic.rs:276` reads the move as
a removal); one function picks a home (`home_at`); lines through homed stations route as through slot stations.
T-5978 itself changes nothing a player sees. The hold fault in section 2 is live on master today at stations placed
mid-track (they already store a platform): a player can lose a turn offer or get an extra reversal there now.

## 2. Why two routes failed

- **Shared premise:** the six tests' expected routes are right for homed stations, so the router must change. The
  plan's step 5 tie-break (same fixture with slot stations) never ran. Homing makes a station `by_track`, so
  `settle_auto` stores a platform on every Auto stop there, and B5's hold now covers stations the by-axis form left free.
- **Run 1: the hold is the bug.** It deleted `held` for every line (against precedence rule 2 and DECISIONS 12-04 B5),
  then scoped it to "the edited line" inside routines that can't tell whose edit it was (track edits, detours and
  load mending run them too): t5009 broke, and the worker started cutting by station shape.
- **Run 2: the stale hold bites only where crossovers were laid.** Turn offers and stop inserts lay none; to get t5356
  green it kept crossovers whenever the free cycle beat the held cost (`turns.rs:247-249`), for every caller: t5009 red.
- **The root, traced for two of the six** (`both_ends_turn`, `branch_stops_go_in_route_order`): an Auto stop's pick is
  stored per stop as (arrival side, platform) (`RunStop`, runs.rs:26-35). On a new stop list `pick_from` copies the
  first old stop at the same station (runs.rs:384-397); `Pass::new` makes it a pinned (side, place) (cycle.rs:439) and
  `stand_at` refuses any other side (runs.rs:57-60); the held search wins if it closes at all (cycle.rs:852). Where the
  station is now passed the other way, the held side is stale. t4860 has another cause (section 5); t5356 is
  "apparently" (rerun 8); `a_click_never_turns...` and `one_way_passaround_via...` have no result since run 2.

## 3. Simplest model

- **T-5978: no routing change.** Invariant: a homed station answers every reader as the slot station on the same
  tracks does. Tests that fail with slot stations too stay unhomed in T-5978.
- **The hold task (new, before T-5861): store once.** A stored (side, platform) pair stays true about the station
  wherever autofill copies it; only its position goes stale. So the hold reads the pairs by (station, arrival side)
  and stops holding the side. **Smaller version, picked:** the pairs come from the list `route_cycle` is given (the
  autofilled one). Autofill still decides which picks survive: it drops run 1's on an open-to-loop turn
  (runs.rs:399-406) and `keep_role` clears an end that became a middle stop; those stops are free.
- **Invariant (stated as weak as it is):** for each (station, arrival side) pick the new stop list carries over, a
  rerouted cycle arriving at that station from that side stops at one of the platforms carried for that side, unless
  no cycle closes that way (then all free, as B5 today). Which side a station is arrived at is the new route's.
- **The key is a set, per pass, from arriving stops only.** Allowed platforms are a set per (station, side): a dead-end
  or reversing station has both runs arriving from one side, often on different platforms (runs.rs:159, :172), and
  a station passed twice the same way has two. Built per `Pass` (an open line's two runs together, or one loop lap,
  searched alone at cycle.rs:775), so lap 1 of a ring is not pinned to lap 0's platform. Built from stops 1 onward
  (as the layers already skip at :433): a circle's first stop stores the side it leaves by (paths.rs:1085).
- **The 0.05 s lean in the held pass.** Today the held arm sets no `pref` (cycle.rs:440). Held stops get
  `pref = (side, place)` of their own copied pick, so within the set each stop leans to its old platform.
- **Touches:** `Layer::Stop` (cycle.rs:324-329) gains the per-side set in place of the held `pinned`; `Pass::new`
  builds it; `Pass::stops` (cycle.rs:580-594) checks it after `stand_at` and applies the lean. `Stand`, `stand_at` and
  `settle_auto` stay as they are (`settle_auto` shares `Stand`). **Must not touch:** `world/impact.rs`,
  `crossovers.rs:2160` `write_cycle_runs(l, false, ..)`, `lay_input`'s `mark_closed`/`unlay_to` guard (t5009),
  hard-first-then-free, `without_plats` (cycle.rs:210-220), `autofill`.
- **What players lose against B5** (B5 held the direction too): a train may come through a station the other way
  whenever that is cheaper, by any amount, and then takes that side's remembered platform, else the cheapest; a
  double-track terminus whose trains turn beyond the platform, or a side with no carried pick, can swap platform; at
  a reversing station the two runs may swap within the set when cheaper (the lean only settles ties); after an
  open-to-loop turn the return direction's platforms are free.
- **Her three answers each flip one default** (asked separately):
  - Platform may change when the direction through a station reverses. Default yes. "No" means `Pass::stops` keeps
    today's per-stop side for stops whose station the old list passed the same way (a second arm, costed then).
  - Reversing and dead-end stations may swap platforms. Default yes (the set). "Keep fixed" means a station whose stops
    all arrive from one side keeps each stop's own pick as today; arrival side can't go stale there.
  - Loops: smaller version first. "Keep the return's platforms" means the larger version: read the pairs from the
    line's stored runs before the list is rebuilt, with a `CycleInput` field `without_plats` clears (about +30 min).
- **Guard test:** one test that fails when the hold goes (`t5416_auto_not_wiped` allows C to move, runs_tests.rs:69-72).
  Shape: a line settles at a 4-track station; an unrelated edit (a track edit elsewhere, rerouting it through
  impact.rs) makes another platform there cheaper. Assert first that the free route (`without_plats`) moves the stop,
  then that the line keeps its platform.
- **Rules.** track-rules.md, under Line routing after E23 (T-5970's), numbered at landing:
  `| E24 | On existing track, an Auto stop arriving from a side its station has carried platform picks for stops at one of them while any cycle closes that way, leaning to its own. | exception to R21 | net/cycle.rs Pass::new, Pass::stops | <guard test> |`
  DECISIONS (Track), replacing 12-04's B5 clause: "2026-12-09 (Anita, T-5978 design): Auto stops' held picks are keyed
  by station and arrival side, as a set per side read from the picks the new stop list carries over; the arrival
  side is no longer held. Supersedes the 12-04 B5 per-stop hold. notes/T-5978-design.md". Mark :71's B5 clause
  superseded; fix `wasm/platforms.rs:450`'s comment if it no longer reads true.
- **Before building, the hold task records** for each of the six which stop is stale and how; a test with no stale
  side gets its own diagnosis first, not this fix.

## 4. The tests

- **Right as written, by intent:** `a_click_never_turns...`, `branch_stops...`, `one_way_passaround_via...`, `t4860...`,
  `t5009...` (what a player sees: stop order, no reversal, exact mode accepted, platforms after narrowing). t5009 went
  red only from code outside the plan. Delete none.
- **`both_ends_turn`:** the failure is real (no west-end turn), but `(7, 7)` pins tier numbers, an internal; rewrite
  to "both ends are offered a turn" only if a later change moves the tier and nothing else.
- **`t5356_relaxing_bundle_track...`:** add the premise (l's return runs on `ba_slot`) as its own assert first.
- **The six** are candidates for the hold task's proof, two of them traced. T-5875 rewrote `branch_stops...` and
  `turn_tests` on master (insert_stop became add_stop): every result is re-taken on current master.

## 5. Tree: restart from master, and the split

- **Restart** (tree 20 commits behind, test edits on T-5875's old code). Carry a patch of: `platpic.rs` End move;
  `HomePick`/`home_pick`/`home_at` and the `net.rs` re-export; `home_stations` with its assert; the three platpic home
  shapes; `side_arriving_tracks` as a pure fold of `side_places`/`platform_ways`/`side_stops`, `stub` flag removed;
  the `loops.rs` End arm. Drop `turns.rs`, and `paths.rs`/`exact_plat_exists`'s stub arrivals.
- **The restart builder (Sonnet) stops at a table.** Apply the patch; run the six homed with slot and with home
  stations; record slot result, home result and first failing assert per test in notes/T-5978.md; run
  `agent_cargo.py test --full` (three readers live on master are rewritten) and `gates.mjs --change fix`, both on
  record. No fixes: any red after that is a new brief. Homing calls land only in tests green homed. Also lands: the
  DECISIONS entry and R47 row from the plan.
- **t4860 is its own task, before T-5861:**
  - Title: Exact stops accept a platform a train reaches by a stub turn
  - Context: From notes/T-5978-design.md. R27 stub turns let a train arrive on a passing loop's outward track;
    `settle_auto` stores that platform but `exact_plat_exists` (platgoal.rs) rejects it, so `set_line_exact` refuses
    (t4860 homed). The checker gets its own named question ("platforms reachable arriving from this side"), not a
    bool on the R17 helper. Changes exact picks at mid-track stations on master. Neon, about 45 min.
  - Goal: Exact mode accepts every platform the router itself stops a train at
- **Cost:** restart about 50 min (Sonnet); hold task about 90 min (Neon, Opus review; full suite, NYC figure diff);
  t4860 about 45 min (own NYC diff). About 185 min over three landings; the first two, about 140 min, are the fix.

## 6. For Anita

A line remembers which platform it uses at each station, so trains don't hop platforms for a second's gain when
something nearby changes. Today that memory is kept per stop, together with which way the train came through. When
you turn a line's end into a loop or add a stop that changes the order, the game copies the old memory onto the new
list by guessing, then obeys it even where the train now comes through the other way: an extra reversal, or no turn
offered at all. This already happens at stations placed mid-track, and joint stations (your 12-09 call) would hit it
much more. T-5978 lands only its simple parts first (dragging a platform at a station at a track end, and choosing
which piece a joint station sits on). The fix changes the memory to "at this station, a train going this way uses
this platform". It no longer says which way the train has to come through; the new route decides that. A train still
going the same way keeps its platform. A train that now comes through the other way takes the platform remembered
for that way, or the cheapest one if there is none. Two landings, about 140 minutes together, plus a small separate
fix (about 45 minutes); all before the joint-station switch, which now waits for two stop-click fixes already in
progress.

## 7. Order

T-5978 restart (needs no wait: no `platforms.rs`, `route_search.rs` or `lines.rs`; whichever of it and T-5970 lands
second reruns stop_edit_tests), T-5970, T-5971, the hold task (it changes which stop orders price cheapest, which both
decide, and its NYC diff should measure against their settled clicks), the t4860 task (any time before T-5861; its own
NYC diff), T-5861.
