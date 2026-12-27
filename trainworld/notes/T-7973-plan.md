# T-7973, landing 2: a no is asked once, a trip is searched once

**12-27, track lead: part B is built without its waypoint item** (carrying the trip on `ViaPick` in `wasm/vias.rs`, `price_vias`, `try_via`): waypoints become entries in the line's list of stops, which removes that code. Wins over the text below.

**Call made mid-build, 12-27 00:47 (orchestrator), part A:** as planned, 9506 on line 52 came out "maybe": `cut_off` let any stop that can't turn a train lend its turnaround, where the router lets only a run's first and last stop (`Lends::new`, `Lends::stretch` in net/validate.rs). So only these lend: the new stop with its complex, and the first and last stop with their complexes of every run the line has, worked out on the runs without a stop that is being moved. No limit on count or stretch. Counted without lending: 9506 "no" at 0.01 G, 5515 2.1 to 2.8 G (as planned 9.6 to 10.5). It wins over the text below.

Track lead, 12-26, from the table in `notes/T-7973.md` and the code in tree t7973. Rewritten the same night after `T-7973-check-L2-first.md`: in part A trains turn at every stop of the line and it is one walk; part B was written a third time after `T-7973-check.md`: the trip found is handed on with the place picked, and no memory sits in the search. Two parts that don't need each other. **Part A** can start when landing 1 is on master (the same builder has the context; Claude Opus, about 90 min). **Part B** starts when T-7970's landing 1 and T-7977 are on master (about 60 min). No rule row changes, no new text, same answers everywhere.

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

## 3. Part B: the trip that priced a place is the trip that gets laid

**The rule: the trip over new crossovers that won a place its price goes along with that place, and laying starts from it. The game doesn't search for it again.**

The version before this kept searches on the network and had to count what is sketched on the map, in every function that sketches or takes back. The second check found four places where that count went wrong. It isn't needed: `RouteMemo` already goes from pricing (`price_slots`) with the pick (`StopPick::route`) to the commit (`known_route`), and its `seed` gives `lay_input` the route on *existing* track, used only where the input is equal (`Known`). The trip over *new* crossovers goes the same way. It is dropped with `StopMemo`, as the rest of the pick is.

1. **`RouteMemo` gets `trip`**: what `price` in `price_slots` got from `propose_cycle_under` for this place. The input (`CycleInput`), the candidates it was asked with, the `Proposal`, and the candidates as the search left them (`disabled`). Only where the place's price is that trip's.
2. **`lay_input` takes it for its first round** in place of the search there, only if:
   - nothing is laid yet (the mark `seed_known` compares), and the input is equal, both as for `seed`;
   - the candidates it would ask with are equal to those the trip was asked with, once `cands.mid` is refreshed;
   - the pricing search didn't stop at its cap (`CYCLE_SETTLE_MAX`), and the trip's own cost, charges in, is under the limit it was asked with. `lay_input` asks without a limit, so then no cheaper trip was cut. The trip from the pass over built track has no limit and passes.
   Otherwise it searches as today. The candidates go on from what the pricing search left. From there it is T-7970's "trip in hand".
   **The base edit is on the map by then with Auto-build on.** `seed` is used there today, on the same terms: the edit writes the line, not track. Where `pre_ops` lays or changes track, hand on no trip.
3. **One search for one question inside `price_slots`.** It keeps its last few answers in a local list for as long as it runs, when nothing on the map can change: the target line and limit in, the answer out. The same target and the same limit: the answer again. That covers the second `price` of a place after `cut`, and two pinned places that are the same line. Nothing cleverer with limits. Don't take one of two equal places out: the pick depends on the order.
4. **`Bound::Check`** (or `CHECK_REUSE`, whichever `seed` uses): the trip handed on is compared with a fresh search, trip and disabled candidates.

**Step 0:** print every search over new crossovers in the hover and in the click of 5515 1:0, on master as it is then: who asks, the input, the limit, G. My count (four in the hover, five in the click) is from before landing 1 and T-7977. Say which of them points 2 and 3 take away. `quickest_runs` in the click gets the pick's `RouteMemo` too, so its `trip` can serve there where it prices the clicked order again. **If over 25 G of repeats is left after this, send me the list; don't add a memory for it.**

**Waypoints:** `price_vias` tries new crossovers only where no trip on existing track works, and `lay_input` then searches again. Same hand-over if `ViaPick` can carry the trip in a few lines. If not, say what it would take.

Expected: one 25 G search less in each trial build and in each click that lays crossovers, with Auto-build on as well as off, and one less where a place is priced twice. Count 5515 1:0 both ways.

## 4. Tests and done

- A, in the test of `cut_off` that is there: (1) a station trains can get into, and out of, but not both with one train: refused as before, and nothing is priced; (2) a double-track line whose two end stations have track going on: a new stop between them is "maybe"; (3) a pinned platform reached only by crossing in behind it: "maybe".
- B, in `t6972_...` and `t7618_a_bound_drops_no_winner`: with `SEARCH_COUNTS`, the trial build of a picked place makes one search over new crossovers less than on master (the last one, "nothing better is left", stays), and so does the click. No new test names.
- `agent_cargo.py test --full`; no expected result changes, one that does is a stop.
- `agent_cargo.py wasm`, then `tree.mjs` on the hovers of landing 1's table, tree against master: same answers. Then `edit-work.mjs`, typical, then big: no step over 5% more. Scripts from other scratch folders (`tree.mjs`, `hover.mjs`) need a copy in yours, through `worker_copy.py`.
- B: T-7970's compared clicks (platform cases, the saved track, the money), as in its plan. Any difference is a stop.
- Then T-7973's goal is met for 9506 only. Give me the new counts; what stays open is 573 (T-7977) and the cost of one 25 G search (T-7970's landing 2 counts it).
- Changelog: landing 1's item covers it.

## Production files

Part A:
- `trainworld/sim/src/track/net/cut_off.rs#cut_off#gets_to`
- `trainworld/sim/src/track/wasm/stop_places.rs#choose`, only if the call changes
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`

## Part B's files (claimed when part B starts, after T-7970 landing 1 and T-7977)

- `trainworld/sim/src/track/wasm/platforms.rs#RouteMemo#price_slots#commit_order_body`
- `trainworld/sim/src/track/wasm/order_table.rs#quickest_runs`
- `trainworld/sim/src/track/wasm/turns.rs#lay_input#seed_known#lay_line#lay_edit`
- `trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_core#plan_crossovers_for_edit_inner`
- `trainworld/sim/src/track/net/propose.rs#Proposal`
- `trainworld/sim/src/track/wasm/vias.rs#ViaPick`, only if the waypoint part goes in
- `trainworld/sim/src/track/wasm/stop_edit_tests.rs`

## Notes from the second check (T-7973-check.md, 12-26: part A is sound; they win over the text above)

**Part A (checked points 1–5):**
- **(1) Chain closure & completeness:** Sound. Each stop here is either `Stand(p)` (state `(p, from_shunt=false, stands=true)`) or `CrossIn(q)` (state `(q, from_shunt=false, stands=false)`). Every link starts at the exact entry, track and direction where the prior link ended, so a closed chain is a genuine round trip ("maybe" is right). Because a walk pauses when it reaches a new stop here with `hit_other = true` and resumes if that stop dies — while keeping the passing branch `(p, from_shunt, stands=false, hit_other=true)` (plan line 24) — no real cycle can be missed. *Implementation detail:* `CrossIn(q)` starts must pass through the same arrival check ("there" / "here") as pushed successors (in case `net.path_nodes(q).1` is an adjacent stop "there"), and a stop in both "here" and "there" starts with `hit_other = true`.
- **(2) `dead` across starts:** Sound, provided a walk's `seen` is added to `dead` **only when that walk finishes with its `open` heap completely empty** (both `over = false` and `over = true` expanded for every `seen` state, and every child stop reached with `hit_other = true` also dead; never while paused). The transition relation from `(p, from_shunt, stands, hit_other)` does not depend on which start or chain is active: `stands`, `from_shunt`, `hit_other` are in the state, and `lends` and `with` are fixed for the call.
- **(3) Turning & `crossing_in` vs `cycle.rs`, `propose.rs`, `steps.rs`:** Matches. In `Pass::search` ([cycle.rs]), `at_stop` enables turning (`steps.rs:61-68, 84`, `cycle.rs:984-1001`), while `!at_stop` enables `shunt` ([cycle.rs]) and `into_cands` / `crossing_in` ([propose.rs], [cycle.rs]). `crossing_in`'s leaving entries `q` match `cycle_starts` ([cycle.rs]); `RunStop::auto(s).stand()` ([runs.rs]) is the loosest `Stand` for `stand_at` / `stand_on` ([runs.rs], [runs.rs]); `shunt_m` ([shunt.rs]) takes min platform length so expanding complexes is looser or equal.
- **(4) New crossovers the click could lay:** Covered. Both callers pass `Some(&Candidates::default())` ([stop_places.rs], [platforms.rs]), which has `MidPieces::Anywhere`, `disabled: []`, `not_partway: false` ([propose.rs]). Turnbacks + far turnbacks (`next`), mid-run + join crossovers (`over_cands`), and `crossing_in` cover every crossover `propose_cycle` can lay; `ensure_terminal_scissors` ([turns.rs]) only runs on lines that already have a path.
- **(5) Step 0 & saves check (minor fixes to tighten):**
  - Filter rail lines with a route by `d.bus.is_none() && d.ferry.is_none() && !d.path.is_empty()` (lines without a route have `d.path.is_empty()` and are excluded; lines with 0 trains but `!d.path.is_empty()` still have a route).
  - When testing stop `s` as new to the line without it, remove `s` from **both `d.stops` and `d.runs`** (`cut_off.rs:138` builds `others` from both — leaving `s` in `d.runs` leaves `s` in `others` and weakens the check). Include 2-stop lines too (removing 1 leaves 1 stop in `others`, testing 2-stop termini), and pin at the actual `(node, side, place)` where the train stands on the line's route (handling complex stand-ins). Note that existing running lines already have their crossovers built, so this check validates existing-track walks well (strongest if also run with `with = None`), while `crossing_in` relies on unit test (3) in Section 4.
- Tests & files: extends the existing `cut_off` test ([stop_edit_tests.rs]), 0 new track test names; `stop_edit_tests.rs` should also be listed under Part A's Production files.

**Part B:** its points were about the memory in the search and the count of sketches. Both are gone (section 3 is newer than that check). What stays from it is in point 2: nothing is handed on from a search that stopped at its cap.

## Part B: fixes from its check (T-7973-B-check.md, 12-27; they win over section 3)

- **Fix 1 (missing wiring for 5515 1:0 — platform hovers/clicks):** `plan_click` ([platforms.rs]) calls `best_or_nearest` ([stop_places.rs]) -> `choose_runs` ([platforms.rs]), which does `choose_slots(...).map(|c| c.0)` and **drops `RouteMemo` (`c.3`)**, and `platform_stop_in` never writes `stop_memo.pick`. On a platform hover (`dry_platform_stop`), `self.dry.is_some()` skips `quickest_runs` ([platforms.rs]), so `commit_order_with` receives `known = None` and misses `stop_memo.pick` — `lay_input` never gets `trip` on 5515 1:0's hover (and on the click, `quickest_runs` misses `stop_memo.pick` at [order_table.rs] and prices `d.runs` again). Thread `(Price, RouteMemo)` (or `Option<RouteMemo>`) from `choose_runs` / `best_or_nearest` / `plan_click` through `put_stop` -> `try_place` -> `commit_line_in` (also feeding `quickest_runs`) -> `commit_order_with`.

   - **Fix 2 (limit condition bug on `past` trips, plan line 58):** `Pass::search` prunes on `f - charged >= ub` regardless of `past` ([cycle.rs]), while `RouteCost` ranks `(past, secs)` with `false < true` ([cycle.rs]). If a `past = true` trip has `cost_s < limit` under finite `limit`, a `past = false` trip with `cost_s >= ub` could have been cut, which `lay_input` (`ub = f64::INFINITY`) would return instead (same in `propose_on` clash resolution at [propose.rs]). Require `limit.is_infinite() || (!p.cycle.past && p.cycle.cost_s < c.search_ub(limit))` (or `< limit` when `!p.cycle.past`; `< ub` also reuses ties within `0.001` s, and the built-track pass at [propose.rs] already runs with `f64::INFINITY` and `!p.cycle.past`).

   - **Fix 3 (cap tracking across sub-searches, plan line 58):** `Pass::stopped()` ([cycle.rs], [cycle.rs]) only checks the *last* `Pass::search` call, whereas `propose_cycle_under` can run multiple searches (`with_cands` reuse passes, `propose_on` clash resolution, circle+balloon, lap 0 + lap 1, built-track pass). Accumulate `stopped |= pass.stopped()` across every `search` in `propose_cycle_under` (as `*cut |= pass.cut` does at [cycle.rs]).

   - **Fix 4 (check switch, plan line 62):** Use `Bound::Check`, not `CHECK_REUSE`. `CHECK_REUSE` ([turns.rs], [turns.rs]) stays `true` inside `with_bound(Bound::On, ...)`, which would run a fresh `propose_cycle` in `t6972_accepted_click_after_hover_replays_its_op` ([stop_edit_tests.rs]) and break the `SEARCH_COUNTS` test in Section 4.

   - **Waypoints:** `price_vias` ([vias.rs]) already calls `propose_cycle` (no limit) on `inp.without_plats()` with `Candidates::default()`, and `try_via` ([vias.rs]) calls `plan_crossovers_for_edit_inner` ([crossovers.rs]) with the exact same `inp.without_plats()` and `Candidates::default()`. Carrying `trip` on `ViaPick` fits in a few lines (just give `CycleInput` `Debug` or skip `trip` in `ViaPick`'s `Debug`/`PartialEq` used at [vias.rs]).

   - **Unchecked:** `tools/worker_allowlist.py` could not be executed under read-only reviewer command rules (`git grep` / `git ls-files` / `Get-ChildItem` only).
