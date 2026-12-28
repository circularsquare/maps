# T-8142 plan

**Call made mid-build, 12-28 (track lead): the rule counts exactly where the search can stand, not the whole complex.** This replaces "What a stop may stand at" and the [A, B] to [A, C] example below; my example was wrong, the search never stands at A' there.
- A stop's places are its `node` and its `serves`, pinned or not. Where only a list of stops is known (`runs` empty), the stop itself. No `stand_nodes` in `picks_built`.
- One owner: `Stand` gives its places, and `matches_node` and `picks_built` both read them from there.
- Why this can't say no wrongly (read in `runs.rs` `autofill_in`): the view is chosen from the bare stop list before stand-ins are picked, but a stand-in is only picked for one direction of a one-way station between the ends, and the other direction still stops at the station itself. Both lie on one trip, so the station itself is in the same joined part. Later calls have the runs, and with them the stand-in.
- [A, B] to [A, C] with A' and C elsewhere: the rule says no and the line does what it does on master. The search isn't taught to change stations: that would move where a line stops.
- `cut_off.rs` `with_mates` counts the whole complex and stays: it only decides whether to give up, so it may err towards yes.
- Tests: replace that case with a middle stop on one-way track that has a real stand-in, all built, reached through both `set_stops` (stops only) and a later edit (runs known): the line stays on built track both times. Keep one line for [A, C]: the answer is no.

**Call made mid-build, 12-28 14:34 (orchestrator, to t8142):** Your first two failures were the test's layout, which is fine. The third is different: it reached the assertion, and with A unpinned the line isn't on built track. That is the plan's own case (plan lines 41 to 43), so don't change the test's shape again before you know why. In one run, print: the layers the search gets for the first stop (is a2 among its stand nodes, and does station_built say yes for it), the built parts found (does one hold both a2's and c's pieces), what the new rule answers, and the way set_stops ends up with. Then: (1) the rule says yes but a later step takes the blueprint way: find that step, it is a second place with the same fault; (2) the rule says no: name the input that is wrong; (3) a2 or c isn't a constructed station in this fixture, or the join didn't take: then it is the test, fix that. If that one run doesn't settle it, stop and report 'design question' with what you printed. Don't loosen the assertion.

**Call made mid-build, 12-28 14:56 (orchestrator, to t8142):** Your finding was right and the plan's example was wrong. The track lead's call is at the top of notes/T-8142-plan.md on master (730a9bcd6; read it with git show master:trainworld/notes/T-8142-plan.md). In short: the rule counts exactly the nodes the search can stand at, and the search doesn't change. A stop's places are its node and its serves; where only a stop list is known (runs empty), the stop itself; stand_nodes leaves picks_built. One owner: Stand gives its places, and matches_node and picks_built both read them there. cut_off.rs with_mates stays. Tests, in place of your complex case: a middle stop on one-way track with a real stand-in, all built, once through set_stops and once through a later edit that has the runs: the line stays on built track both times; keep one line that [A, C] answers no. If the set_stops test fails, stop and report it: it goes back to the track lead. If it passes, go on to your brief's finish (counting runs, changelog, gates); GitHub does the full Rust run at the landing.

**Call made mid-build, 12-28 15:08 (orchestrator, to t8142):** Diagnosis by Opus: C:\Users\anita\projects\maps\trainworld\notes\T-8142-diagnosis.md. Your change is right by reading; only the test's track shape was wrong (raw legs must leave a joint exactly along the track, with the curve starting at the node). Section 2 holds a complete fixture built on the neighbour test's track: take it as it is in place of yours, with its name in the call. Don't run t7352_stop_edits_keep_a_running_line_on_built_track again yourself: the cap is right to stop you. Finish everything else (check, t7727, counting runs, changelog, gates), then report with that one test named as not run, Fate: left. I have it run once from outside, since the diagnosis is a new reading and not another guess.

**Call made mid-build, 12-28 16:18 (orchestrator, to t8142):** Thank you, the fix passed its Opus review with no findings. The one test you left has now run: GitHub run 52386084690 (your tree with t8185 and t8133), 't7352_stop_edits_keep_a_running_line_on_built_track ... ok', 1,768 passed, 0 failed; held saves 407 lines, 0 failures. Change nothing and run nothing: only file a new short report that repeats what r-220af304 says you changed, its strings and changelog line, cites that run for the test, and ends Fate: done. The landing waits for it.

Second version, with the check (`trainworld/notes/T-8142-check.md`) folded in. Read on tw/t8115 (3d7824512) and written on T-7805's `joined_any` as `trainworld/notes/T-7805-plan.md` has it. **Start when T-8115 and T-7805 are on master.** Read only: nothing built, run or counted. Paths are from `trainworld/sim/src/track/` unless they start with `trainworld/` or `artifacts/`.

**Differs from what was asked, please read first**
- The task's two cases have different causes.
- **Only the middle is built** (not done after 20 minutes): the cause can be read, and this plan fixes it.
- **The whole way round is blueprint** (573-610 G): by reading, blueprint isn't what makes it slow. That would make it T-8125's problem. One counting run settles it (step 1); no change is planned for it here.
- After this landing the middle-only case should cost about what the wholly blueprint one costs, so line 227 still takes minutes. The task's goal isn't met until T-8125 lands.

## What runs, and why it doesn't end

**How many searches.** `artifacts/trainworld/scratch/t8115/wait3.mjs` calls `add_line_via`, which names no row.
- `via_slot` then takes every hop of both runs. `via_places` looks only at the hops, not at the piece, so line 227 has the 218 places counted in T-8115 for any piece.
- So it is the same search many times over, multiplied by places and by limits:
  - Laps don't multiply it: `route_cycle_search` does one `search_one` for a line that isn't a loop.
  - Crossover rounds don't either: `lay_input` runs in the commit, for the place picked.

**A. Only the middle built.** The waypoint's own piece is constructed, so `picks_built` (`net/paths.rs`) says yes and `EditFrom::see` gives `View::AsBuilt`, built track first. No built way reaches the piece, so every trip is `past`. Then nothing ends early:
1. `Heap` (`net/cycle.rs`) orders by `past` first. Each search goes through all built states under its limit before any that waits.
2. `RouteCost::search_limit` is infinite for a `past` trip. In `price_vias`, a trip found for one place never lowers the limit for the next, and no place is skipped by its floor.
3. `quickest.search_limit() + 2*TIE_S >= reach` is then always true below the last limit, so all the limits run: +60 s, +600 s, near.
4. The best trip `may_hide`, so `on_track(INFINITY)` runs +60, +600 and no limit again. The last pass searches all 218 places with no limit.
5. A search that runs out of memory with nothing found runs once more without built-first (`search_one`).
6. `broken_hop` can't stop it: it covers stops only, and it never asks `waits_on`, so blueprint counts as a way.

Size, worked out and not counted: two full searches of line 227 took 178 G in T-8115. 218 of them would be about 19,000 G, which fits "not done after 20 minutes". The infinite limit itself is certain from the code.

**B. All of it blueprint.** `picks_built` says no, so the view is `Planned` and `built_only` is off.
- `waits_on` and `waits_on_stop` are then false for every entry. No trip is `past`, and the limits work as on built track.
- The nearest count, a click on built track off the line (227 on piece 5248), was 574.8 G on the tree in `trainworld/notes/T-7777.md`. This case took 573 and 610 G.
- So it looks like the ordinary price of a waypoint off the line. **That is an inference from two different places on the map**, so step 1 checks it.

## The missing rule

**A running line is searched built track first only where one joined part of the built track holds a place to stand for every stop, and every waypoint.** Where none does, no built way exists to look for.

It takes work away: the built-first search isn't asked. There is no new limit.

**What changed from the first version.** That one asked whether each new thing was joined to the line's old path. The check's case breaks it, and I agree with it from the code:
- Line [A, B] runs on part X. A is unpinned and in one complex with A' on part Y. The edit makes it [A, C] with C on Y.
- The old rule said no, because C isn't joined to the old path, although A' to C is built.
- The new rule never looks at the old path. Y holds A' and C, so it says yes.
- A line moved wholly to other built track gets yes too. Both exceptions are gone, and so is the new field in `EditFrom`.

**What a stop may stand at**
- Pinned: its own station only (`RunStop::stand`, `stand_on`).
- Unpinned: its `node`, its `serves`, and the rest of the complex (`stand_nodes`), counting only constructed stations (`station_built`).

**Why it can't say no wrongly**
- A trip on built track is one connected walk, so everything it visits lies in one part.
- The question ignores directions and which track meets which, so it only errs towards yes.
- The line's `own` unbuilt crossovers count as built, as in the search.
- A new crossover joins tracks of one piece, or tracks that meet at a node (`trainworld/notes/T-7805-plan.md`), so it can't join two parts.

**Tram: `picks_built` passes `true`.** The walk then uses rail and tram track, never a busway (`edge_barred`). `see_stops` has no path to work the flag out from, and `true` can only err towards yes. The cost: a train line whose waypoint is joined only over tram track is searched as slowly as today.

**Why nothing simpler works:** a finite limit for `past` trips could drop a slower built trip, which T-8115 ruled out. Teaching `broken_hop` about waypoints would still ask once per place, after 20,000 states each time.

**Waypoints and stops:** the same rule, in the one function both use. Stops have the same gap by reading (A6), uncounted. So in this case waypoints aren't dearer than stops; what makes them dearer is that `cut_off` and `broken_hop` leave them out.

**Track rules:** no row added or removed. R33 covers it and already names `EditFrom` and `edit_from`; R56 is unchanged.

## The change

1. **`net/paths.rs`, one walk over pieces.** Move the body of T-7805's `joined_any` into a walk that is told where to start, which pieces it may use and when to stop. It keeps its seen pieces in a set, not a vector of every node. `joined_any` keeps its signature and stops at the first target; `joined_by` still calls it.
2. **`net/aims.rs`, `HopBounds`: where the answer is kept.** It holds the built parts found so far, each a set of pieces, beside the `own` list they were walked with. A part is walked once, without stopping early, the first time something on it is asked about.
   - `HopBounds` is already "what searches on one unchanged network share". A paused hover keeps it, and it is dropped with the hover, so nothing new can go stale.
3. **`net/paths.rs`, `picks_built`.** After today's test:
   - Start from the first waypoint's piece. With no waypoint, start from each place the first stop may stand at.
   - Yes if one of those parts holds every waypoint's piece, and for every stop a piece at one of the places it may stand (`pieces_of`, which covers stations partway along a piece).

About 45 lines. `EditFrom`, `price_vias`, `lay_edit`, `existing_near` and the search don't change.

**What the walk costs**
- `price_vias` and `choose_slots` price inside `HopBounds::scoped` (`wasm/vias.rs:284`, `wasm/slot_price.rs:259`). All 218 places share one walk; after that each `see` is one set lookup per stop and waypoint.
- Outside a scope each `see` walks once. In a commit that is once per routing, not per place. It can't be kept across those, because each crossover sketched there changes the pieces.
- One walk covers the whole part. Line 28's network has 3,123 pieces (`trainworld/notes/T-7777.md`). This is the price of the plainer rule: the first version stopped at the line. Every edit of a running line pays it, so it is counted below.

**Readers.** `see_stops` is the one owner, and `see` calls it. `picks_built` has one caller (`net/cycle.rs:132`). These get the rule without an edit:
- `net/detour.rs:111`; `wasm/detour.rs:86,171,194`; `wasm/gap.rs:592,602`
- `wasm/crossovers.rs:255,716,720,755,789,822`; `wasm/turns.rs:56,1099,1135`; `wasm/vias.rs:129,144,383,416,485`
- `wasm/lines.rs:65,100,254,858,1107,1377`; `wasm/order_table.rs:530,539,694`; `wasm/platforms.rs:564,1093,1259`
- `wasm/route_search.rs:70,143,158,162`; `wasm/slot_price.rs:117,131,222,302`; `wasm/stop_places.rs:201,321`

`joined_by` is read at `net/paths.rs:579`, `wasm/click_path.rs:173` and `wasm/lines.rs:1197`; `joined_any` by T-7805's `via_slot`. Repairs in `world/` don't use `see` and stay as they are.

## Deletes

`joined_any`'s own loop, which moves into the shared walk. T-8115's search again after `may_hide` stays: a waypoint that is joined, but only the wrong way round, still needs it, and stays slow.

## One answer can move

Today such a line keeps to built track as far as it can, because a state reached on built track beats a quicker one over blueprint (`best_at` compares `past` first). With this rule it takes the quickest way over any track, as it does today when the waypoint itself is blueprint. The line waits for Construct either way. **The builder reports every counted line whose path changes, with both trip times.**

## What the player will see

On a huge save, adding a waypoint or a stop on a built piece that only blueprint track leads to no longer freezes the game for the better part of an hour. It takes as long as one on the blueprint track beside it, which on the longest lines is still minutes. The line may take a shorter blueprint way elsewhere too.

**Not asked for:** the same for stops. **Strings, goals:** none change. **Derived state:** the built parts in `HopBounds`, dropped with it.
**Edit time:** one walk over the built track per pricing, and one per routing in the commit.

## Production files

- trainworld/sim/src/track/net/paths.rs#picks_built#joined_any#joined_by
- trainworld/sim/src/track/net/aims.rs#HopBounds
- trainworld/sim/src/track/net/cycle.rs#EditFrom
- trainworld/sim/src/track/wasm/vias.rs#price_vias
- trainworld/sim/src/track/wasm/slot_price.rs#choose_slots
- trainworld/sim/src/track/wasm/vias_tests.rs#t7727_a_waypoint_takes_a_place_it_can_build
- trainworld/sim/src/track/wasm/tram_tests.rs#t7352_stop_edits_keep_a_running_line_on_built_track
- trainworld/changelog/next.json

(`cycle.rs`: `see`'s comment only. `vias.rs` and `slot_price.rs`: the test check only.)

## Steps, tests, done

**Scripts.** Copy `artifacts/trainworld/scratch/t8115/wait3.mjs` into your own scratch folder and run it from there with `node`. In the copy:
- Point `TREE` (line 8) at your tree; `.tw-trees/t8115` goes away when that task closes.
- Send both dumps (lines 83 and 119) to your own folder. They name a file "tree" when the build path holds `t8115`; make that your tree's name.

**Step 1, the one counting run.** Add a mode `built`: the `bypass` scene with every new piece constructed. Run `bypass` and `built` on the big save, lines 227 and 35, same build, both slots. It doesn't depend on the change.
- **Within 15% of each other:** blueprint costs nothing there. Add the scene to T-8125's measured cases; that half of T-8142 is T-8125's.
- **`built` much cheaper:** count each search.
  - Follow the counter in `artifacts/trainworld/scratch/t8115/instrument.py`, but don't run that file: it edits `.tw-trees/t8115p` and writes into t8115's folder.
  - For each search add its place, floor, limit, settled states, and whether it was pricing, new crossovers or the commit.
  - Report the table and take the counter out. That half needs its own plan; the change below can still land.

**Step 2, the change.** No new test function:
- `t7727_a_waypoint_takes_a_place_it_can_build`: its last scene (`running`, not `whole`) is this very case. Add that `see` no longer gives `built_only` there, and still does in the two `running` and `whole` scenes.
- `t7352_stop_edits_keep_a_running_line_on_built_track`: one more part, the check's case. [A, B] on X becomes [A, C] with A' and C on Y, and a quicker blueprint way between X and Y. It stays on built track and runs. With A pinned, it waits.
- Under `Bound::Check`, in both pricing functions: where the rule says no, search with `View::AsBuilt` too. That must give a trip that waits, or none.
- The `t7352_*`, `t7380_*`, `t7339_*` and `t7334_*` tests pass unchanged.
- `agent_cargo.py test --full`, then `agent_cargo.py wasm`.

**Done when:**
- `island`, big save, line 227: each slot at most 1.2 times the same slot in `bypass`, same build. Stop it after 10 minutes; never run it on master.
- `island`, typical save, lines 33 and 34, tree and master in the same run: no more work than master, no new crossover, and master's path unless "One answer can move" explains it.
- The report says how many walks one waypoint click on line 227 makes, and their share of its work.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step over what the tool allows.
- Changelog, one item, area performance, for the built-piece case only.

**Stop and tell the track lead** if an expected test result changes, if a typical-save line gains a crossover, if `island` misses its limit, or if `edit-work.mjs` shows the walks.

**Overlap:** T-8125 also edits `HopBounds` in `net/aims.rs` (its answers per node), so the two shouldn't be built at once. When I looked there was no branch for either T-7805 or T-8125.

**Estimate:** about 90 minutes, counting included. That is my judgement from T-7973 (84 and 126 minutes, Opus), and it is at the limit for one run. If it has to be cut, step 1 comes off cleanly as its own job. Builder: Gemini Neon.

VERDICT: simplest for the case it fixes. The wholly blueprint case gets one count and no design until that is in.

### Critical Files for Implementation
- C:/Users/anita/projects/maps/trainworld/sim/src/track/net/paths.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/net/aims.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/net/cycle.rs
- C:/Users/anita/projects/maps/trainworld/sim/src/track/wasm/vias_tests.rs
- C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t8115/wait3.mjs
