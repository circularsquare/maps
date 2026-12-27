# T-7973, landing 2: a no is asked once, a trip is searched once

Track lead, 12-26, from the table in `notes/T-7973.md` and the code in tree t7973. Rewritten the same night after `T-7973-L2-check.md`: in part A trains turn at every stop of the line and it is one walk; in part B the limit rule is new and nothing is kept while the map is sketched on. Two parts that don't need each other. **Part A** can start when landing 1 is on master (the same builder has the context; Claude Opus, about 90 min). **Part B** starts when T-7970's landing 1 is on master (about 75 min). No rule row changes, no new text, same answers everywhere.

## 1. What the table says

- **9506 on line 52** (48 G for the station, 56 for each platform after it): every place fails at 9506 itself. Each is still searched four times, and each search looks at 20,000 states before it asks for a proof (`NO_WAY_AT`).
- **5515 on line 60, platform 1:0** (253 G): one search of about 25 G is made four times in the hover and five in the click, with equal inputs. Two of them have a limit that cuts nothing.
- **573 on line 28** (287 G for the station, 52 for each platform): a loop run both ways. Lap 0 is found, the long way round, in 96 of 100 places, and then lap 1 has no way that isn't lap 0's.

**573 isn't solved here.** "Lap 1 before lap 0" doesn't work: lap 1 is refused because of the track lap 0 took (`mirror_of`), so there is nothing to ask before lap 0 is known. A proof that every lap 0 must take the same track would have to deal with stems that both laps may share, and a wrong proof refuses a click that works. What helps there is T-7977 (a hover is priced in pieces and stops when the pointer leaves) and T-7811.

## 2. Part A: can a train come round?

**The rule: a stop can only go on a line if a train that has stopped there can get to another stop of the line and back to where it stood, the way it stood.**

`cut_off` asks the two halves apart: from any arrival at the station to some stop, and from some stop to any arrival. At 9506 both are yes, but not for the same train. The one question takes the place of the two, in the same function, so both callers (the station's in `StopPlaces::choose`, the platform's in `plan_click`) get it.

**A wrong "no" refuses a stop that works, so wherever this is in doubt it answers "maybe".**

**What counts as a stop**, at the new station ("here") and at the line's other stops ("there"):
- An arrival on a platform's track, the train then **standing**. A train standing at any stop, here or there, may turn (`at_stop` in `Pass::search`). Today's walk only lets it turn where the walk began; that must not carry over, or a double-track line whose end stations have track going on would be refused everywhere.
- Crossing in behind a platform, only when new crossovers are asked: `crossing_in` gives the entries the train leaves on. Such a stop is the entry it leaves on, and the walk goes on from there. This takes the place of starting at `out_of_node`, for pinned stops too.
- A train that reaches a stop may also pass it: both ways on are kept.

"There" is the whole complex of each stop, at its loosest (`RunStop::auto(s).stand()`). "Here" is the pinned stand, or any of the station's. A place that is both counts as there at once.

**The walk** (`gets_to` becomes it), over states of where the train is and whether it has stopped there yet since it left here:
1. Start from a stop here: every arrival at the station that stands, and for new crossovers every arrival that `crossing_in` takes behind a platform, on the entries it gives. Nearest first: towards the closest stop there, then back towards here. Existing track before new crossovers, by `NEW_XO_AWAY_M` as now.
2. It ends at the first stop here that it reaches after one there. If that stop is one already on this chain, a train can go round: **"maybe", done.** Otherwise go on from that stop the same way, and add it to the chain.
3. A stop here from which nothing comes back is dead. Go back to the walk that led to it and let that one look on. **What a dead walk has seen is dead for all later ones**, so in a "no" each state is looked at once, however many tracks the station has.
4. Every stop here dead: the proof.

Going round by way of a second track of the same station is a round trip too, so a chain that closes on any of its stops is right. In the usual "maybe" this is two short walks, as today.

It stays loose where `cut_off` is loose now: any turn a run's end could lend, no waypoints, shunts past any station, no locks on a lap. The check went through every kind of line: each one's trip closes on its start, so none needs an exception.

**Step 0, before the rest is polished:** ask it for 9506 with every stop of line 52, over new crossovers. My runs of two-stop lines with 9506 found no route for 11 of the 22, so I expect "no". **If it says "maybe", stop and send me the way it goes round** (its stops and where it turns).

**Then the other way, for the wrong "no":** ask it for every stop of every running rail line on both saves, as if that stop were new to the line without it (a line needs three stops or more). Each of those has a round trip today, so **every answer must be "maybe"; one "no" is a stop.** Do the same with each stop pinned where it stands. Take a tenth of the big save's lines if all of them take over 10 minutes, and say which.

What it costs where the answer is "maybe" matters more than the no, since every hover pays it: `cut_off` is 5.6 G on 5515 today. **It may not cost over 10% more than now on 5515, on 573, or on the hovers of `scratch/t7777/hover.mjs`.**

Expected: 9506 from 48 and 56 G to about 2 each.

`Bound::Check` already asserts that nothing is found where `cut_off` says no; both callers keep it.

## 3. Part B: a trip over new crossovers is searched once

**The rule: until something changes, the same search over new crossovers isn't made twice, whoever asks: pricing a place, the trial build, or the click.**

1. The last eight searches over new crossovers are kept where they are made (`route_cycle_in` with candidates), not around `propose_cycle_under`: its first pass has another view and no limit, so it is a question of its own. Kept: the whole input (`CycleRuns` as owned data, view, the line's own crossovers, the candidates, the cap), the limit in the search's own seconds (`ub`), the trip or none, and what it disabled. They live on the network in a `RefCell`, since `route_cycle_in` has nothing else to hand; a copy of the network starts with none.
2. **The limit.** A kept trip answers a question with another limit only if its own cost, charges in, is under **both** limits: the one it was found with and the one asked now. Then no cheaper trip can have been cut, and it isn't cut now. "None" answers only the very same limit. Anything else is searched. Never make a "none" out of a kept trip.
3. **Only on the map as it is.** `sketch*`, `dry_apply` and `apply_plan` change the network without dropping `StopMemo`. The network gets a count of what is on the map for a try: up in those, down in `unsketch`, `roll_back` and `take_back_plans` (`plans_on` counts some of it in tests already). The memory is read and written only at 0. `out.mark()` isn't enough: with Auto-build on, the line itself is sketched before `lay_input`.
4. Dropped where `StopMemo` is dropped today, by one function that does both. T-7977 may land before this part and has a memory of its own there, for whole places of one hover: leave it as it is.
5. Who gains: `price` in `price_slots` (both calls), `lay_input`'s first round, whose trip then goes on as T-7970's "trip in hand", and the click's pricing (`commit_line_in`, through `order_table::quickest_runs`).
6. `Bound::Check`: a kept answer is compared with a fresh search, trip and disabled candidates, as `stop_pick` does.

With Auto-build on, `lay_input` runs on a sketched map and gains nothing. Count 5515 1:0 with it on too, and give me both.

Also: two pinned places that are the same line (a station that goes in at an end) are the same input, so the second one is answered from memory. Don't take one of them out: the pick depends on the order.

Expected: 1:0 from 253 to about 180 G, and to about 85 with T-7970's landing 1; the click saves one more 25.

## 4. Tests and done

- A, in the test of `cut_off` that is there: (1) a station trains can get into, and out of, but not both with one train: refused as before, and nothing is priced; (2) a double-track line whose two end stations have track going on: a new stop between them is "maybe"; (3) a pinned platform reached only by crossing in behind it: "maybe".
- B, in `t6972_...` and `t7618_a_bound_drops_no_winner`: with `SEARCH_COUNTS`, pointing at a platform and clicking it makes one search where it made four and five. No new test names.
- `agent_cargo.py test --full`; no expected result changes, one that does is a stop.
- `agent_cargo.py wasm`, then `tree.mjs` on the hovers of landing 1's table, tree against master: same answers. Then `edit-work.mjs`, typical, then big: no step over 5% more. Scripts from other scratch folders (`tree.mjs`, `hover.mjs`) need a copy in yours, through `worker_copy.py`.
- B: T-7970's compared clicks (platform cases, the saved track, the money), as in its plan. Any difference is a stop.
- Then T-7973's goal is met for 9506 only. Give me the new counts; what stays open is 573 (T-7977) and the cost of one 25 G search (T-7970's landing 2 counts it).
- Changelog: landing 1's item covers it.

## Production files

Part A:
- `trainworld/sim/src/track/net/cut_off.rs#cut_off#gets_to`
- `trainworld/sim/src/track/wasm/stop_places.rs#choose`, only if the call changes

Part B:
- `trainworld/sim/src/track/net.rs#Network`
- `trainworld/sim/src/track/world.rs#StopMemo`
- `trainworld/sim/src/track/wasm/kept.rs`, `trainworld/sim/src/track/world/load.rs`, where `StopMemo` is dropped
- `trainworld/sim/src/track/world/history.rs#sketch#dry_apply#unsketch#roll_back#take_back_plans`
- `trainworld/sim/src/track/world/reroute.rs#apply_plan`
- `trainworld/sim/src/track/net/cycle.rs#route_cycle_in`
- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`
- `trainworld/sim/src/track/wasm/platforms.rs#choose_slots#price_slots#commit_line_in`
- `trainworld/sim/src/track/wasm/stop_places.rs#quickest`
- `trainworld/sim/src/track/wasm/turns.rs#lay_input`
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`

## Notes from the second check (T-7973-L2-check2.md, 12-26: part A is sound; they win over the text above)

**Part A (checked points 1–5):**
- **(1) Chain closure & completeness:** Sound. Each stop here is either `Stand(p)` (state `(p, from_shunt=false, stands=true)`) or `CrossIn(q)` (state `(q, from_shunt=false, stands=false)`). Every link starts at the exact entry, track and direction where the prior link ended, so a closed chain is a genuine round trip ("maybe" is right). Because a walk pauses when it reaches a new stop here with `hit_other = true` and resumes if that stop dies — while keeping the passing branch `(p, from_shunt, stands=false, hit_other=true)` (plan line 24) — no real cycle can be missed. *Implementation detail:* `CrossIn(q)` starts must pass through the same arrival check ("there" / "here") as pushed successors (in case `net.path_nodes(q).1` is an adjacent stop "there"), and a stop in both "here" and "there" starts with `hit_other = true`.
- **(2) `dead` across starts:** Sound, provided a walk's `seen` is added to `dead` **only when that walk finishes with its `open` heap completely empty** (both `over = false` and `over = true` expanded for every `seen` state, and every child stop reached with `hit_other = true` also dead; never while paused). The transition relation from `(p, from_shunt, stands, hit_other)` does not depend on which start or chain is active: `stands`, `from_shunt`, `hit_other` are in the state, and `lends` and `with` are fixed for the call.
- **(3) Turning & `crossing_in` vs `cycle.rs`, `propose.rs`, `steps.rs`:** Matches. In `Pass::search` ([cycle.rs]), `at_stop` enables turning (`steps.rs:61-68, 84`, `cycle.rs:984-1001`), while `!at_stop` enables `shunt` ([cycle.rs]) and `into_cands` / `crossing_in` ([propose.rs], [cycle.rs]). `crossing_in`'s leaving entries `q` match `cycle_starts` ([cycle.rs]); `RunStop::auto(s).stand()` ([runs.rs]) is the loosest `Stand` for `stand_at` / `stand_on` ([runs.rs], [runs.rs]); `shunt_m` ([shunt.rs]) takes min platform length so expanding complexes is looser or equal.
- **(4) New crossovers the click could lay:** Covered. Both callers pass `Some(&Candidates::default())` ([stop_places.rs], [platforms.rs]), which has `MidPieces::Anywhere`, `disabled: []`, `not_partway: false` ([propose.rs]). Turnbacks + far turnbacks (`next`), mid-run + join crossovers (`over_cands`), and `crossing_in` cover every crossover `propose_cycle` can lay; `ensure_terminal_scissors` ([turns.rs]) only runs on lines that already have a path.
- **(5) Step 0 & saves check (minor fixes to tighten):**
  - Filter rail lines with a route by `d.bus.is_none() && d.ferry.is_none() && !d.path.is_empty()` (lines without a route have `d.path.is_empty()` and are excluded; lines with 0 trains but `!d.path.is_empty()` still have a route).
  - When testing stop `s` as new to the line without it, remove `s` from **both `d.stops` and `d.runs`** (`cut_off.rs:138` builds `others` from both — leaving `s` in `d.runs` leaves `s` in `others` and weakens the check). Include 2-stop lines too (removing 1 leaves 1 stop in `others`, testing 2-stop termini), and pin at the actual `(node, side, place)` where the train stands on the line's route (handling complex stand-ins). Note that existing running lines already have their crossovers built, so this check validates existing-track walks well (strongest if also run with `with = None`), while `crossing_in` relies on unit test (3) in Section 4.
- Tests & files: extends the existing `cut_off` test ([stop_edit_tests.rs]), 0 new track test names; `stop_edit_tests.rs` should also be listed under Part A's Production files.

**Part B (first check's points):**
- **Limit rule:** Sound for `Pass::search` ([cycle.rs]), `propose_on` ([propose.rs]), and 2-lap loops ([cycle.rs]), except one tiny edge case: if the kept `Some(p)` stopped at `CYCLE_SETTLE_MAX` (`stopped == true`), a tighter `ub_asked < ub_found` can prune labels and finish under the cap with a cheaper trip. Require `!stopped` whenever `ub_asked != ub_found`.
- **Sketch counter bugs (must fix before Part B builds):**
  1. `trial` ([history.rs]) and `trial_cost` ([history.rs]) call `apply_checked(..., Apply::Trial { mend: false })` directly (not `dry_apply`) and then `roll_back([inv], &flags)`. If `roll_back` decrements without those incrementing, every `trial` / `trial_cost` will **underflow**, and `trial`'s `inspect(self)` would run on a mutated map at count 0.
  2. `take_back_plans` ([history.rs]) calls `self.roll_back(inverses, &[])`; decrementing in both would **double-decrement**.
  3. `sketch(..., true)` ([history.rs]) and `sketch_spread` ([history.rs]) call `self.unsketch(inv)` internally on issue recheck before returning; the counter must increment right after `apply_and_derive_with` (not only on `Ok` return) or the internal `unsketch` underflows. `sketch_followed` ([history.rs]) returns one batched inverse undone by one `unsketch`, so it must increment once.
  4. `trial_with_bill` ([history.rs]) and direct `TrackWorld` edits (`commit_recorded` / `restore`) mutate `w.net` without calling `TrackApi::note_model_change`; clearing `net`'s proposal memo on `commit_recorded` / `restore` (or guarding `trial_with_bill` with the counter) prevents stale hits in Rust tests and `trial_with_bill`.
- **While sketched:** Nothing reads or writes `net`'s proposal memo at `sketched > 0`. With Auto-build off, `plan_crossovers_for_edit_inner` ([crossovers.rs]) calls `lay_input` before `sketch_pending` (round 1 hits at `sketched == 0`, later rounds run at `sketched > 0`). With Auto-build on, `run_line_turnbacks_core` ([crossovers.rs]) sketches `base_op` before `lay_input`, so `lay_input` runs at `sketched > 0` and bypasses the memo as the plan states.
