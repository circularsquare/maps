# T-7935: a stop click that lays a crossover is quick

Written 2026-12-26 by the track lead, from the code on master 490907d5a. Counts are from tree t7777c's build. T-7935-check.md's fixes are in. Three landings, each useful alone. **Landing 1 first: it is the biggest and helps every edit of track.**
G = billion WASM instructions; on Connor's Boston about 10 G is a second.

## Answers while landing 1 was built (12-26, by reading tree t7935's diff)

1. **Not counting stations only on a run short enough to be a loop (`loop_room`) is right**; the plan's "along a loop run" was too wide. One-way track and splits are fine: where `on_loop` holds for a node station, nothing double lies beyond its pieces, so the run is that one piece, and a through station's run is at most its reach plus the run-out, inside `loop_cap(1)`. Two changes make it hold in every case:
   - `passing_loop_end` asks every platform that reaches a piece (`platforms_on`), so also one that hangs over from another loop across a short single. Then it can be true on a run of any length. Ask only the stations standing on the run (`stops_cut_on`). This can change an answer in that one shape: compare old and new for every double piece on the two big saves and the held saves. Any difference: stop and report it.
   - `beside_nodes` tests `edge_recs.n() == 2` and `built_tracks == 2`, while `on_loop` counts `line_slots`. A double with a third, unjoined track is missed. Use `line_slots(y, built).len() == 2` for both.
2. **Step 1 stays.** The case that needs it: the edit makes the run too long to be a loop, so `loop_room` is empty just when the loop's turn goes away. The scene: single S, then a loop of two pieces met by a plain joint, **two** stations on the piece next to S, the far end a track end. Draw a long double on from the far end, so the run is over `loop_cap(2)`. Lay it all as blueprint, or construct the new double too, since a built loop keeps its turn until then. The edit touches the far piece and the joint, not the near piece or its stations. From the joint the walk meets two stations and stops, and S keeps a turn it no longer has. With one station the walk still gets there, so one doesn't show it.
   **Built since: it passes without step 1**, so I had this wrong. Drawing makes two derives, and the second fits the near piece again, so its stations are starts anyway. The scene left to try is the same long double deleted and undone, which should come back in one derive. If that passes too, step 1 stays with a note that no scene needs it on its own (the builder's scenes fail with it and the loop exemption both out, so it is the second guard), unless it makes a derive on Boston much dearer: count with and without.

## What the click does, counted

Line 50 at 4991, Auto-build on: **211 G, 22 s**. The result is right and stays: 5 crossovers laid.

| Part | G | Times |
|---|---|---|
| Working the network out again after a crossover is tried, laid or taken out (`derive_with`) | 96 | 95, about 1 each |
| Searching for the next crossover to lay (`propose_cycle_under`) | 98 | 56 |
| Pricing the trip on the track there is (`existing_cycle`) | 11 | 62 |
| The rest | 6 | |

The same on two more lines there: 52 at 12481 157 G (derives 59), 245 at 4961 154 G (derives 42). On the big save a derive costs 0.12 G, since its track is in many separate parts (226 at 2232: 30 G in all).

**Three causes:**

1. **Every derive works out all stub turns of the joined network.** By profile, about 70% of `derive_with` is `stub_part` and what it calls. T-6562 made it work per joined part of the network, which is a few percent of the big save, but all of Boston is one part. (Stub turn: a train turning back over a Y or a passing loop's end.)
2. **The whole laying is done again from the start.** `lay_used` lays (66 G), finds one crossover unused, tries with only the used ones (51 G and 6 to lay those), finds that no better, then lays the first way again: 66 G for what it already had.
3. **13 of the first laying's 21 searches lead to nothing.** Each finds the best round trip, and then its crossover isn't laid:
   - 8 times the placer finds no room for a turn (`lay_turn`). The search's own check (`turn_room`) is looser than the placer. It is really 4 crossovers, the 4 track pairs of one spot, refused twice: the refused list names a piece and a place on it, and once a crossover cuts that piece the same spot has another name (3333 at 4301.7 m became 22289 at 105.1 m).
   - 5 times it offers another copy, along the same throat, of a turn it already laid (`Asked`, `laid_for`).

**Do T-7727 landing 2 or T-7778 change any of this? No.** T-7727's landing 1 is on master and in these counts; its landing 2 is about waypoints out of reach and leaves `turns.rs` alone. T-7778 is about choosing the place, which is quick here (this click takes 0.3 s with Auto-build off). A waypoint that lays a crossover gets quicker by this plan too.

## Rule

No rule row changes, no strings. **The crossovers laid, the route and the price stay the same.**

## Landing 1: stub turns are worked out only near the edit (Opus, about 75 min)

`net/derive.rs` `derive_with` passes `update_stub_turns` every piece `track_part` reached. Pass it a nearer set, from a new walk beside `track_part`. `track_part` itself stays: what else reads its nodes is unchanged.

**The rule for the walk: it must reach every single whose stub turn can read a touched node or piece.** Working out too many is only slow, too few is wrong. What a stub turn reads, from the code:
- `stub_walk`: along the track to the first built station, going on past unbuilt ones, or to a track end;
- `passing_loop_end` and `loop_run`: the whole run of a loop, past the stations along it;
- `on_loop`: the pieces beyond a loop's far ends, whether they are single;
- `push_shunt_legs`: at most `WALK_LEGS` pieces.

**The walk:**
1. **Start** from the nodes `track_part` starts from, and add `loops::beside_node` of each: the stations whose `on_loop` reads that node. That function exists and station prices already rely on it. No second list of what `on_loop` reads.
2. **Go on** by whole pieces. For each piece reached take in its whole loop run, both `loop_run(e, false)` and `loop_run(e, true)`.
3. **Stop** at the second built station on the way. A station the walk starts from doesn't count, nor does one along a loop run. `stub_walk` stops at the first, so this leaves one to spare.

Why step 1 (T-7935-check.md found it): S2 - n - double - station B1 - double - k. Building a station at k means B1 is on no loop any more, and that takes away the stub turn of single S2 at the other end. Counting stations from k would stop at B1 or just past it. With step 1 the walk starts at B1 as well. The same goes for a loop run with two or more stations along it.

T-6562 chose the whole part because "a corridor rule is easy to get quietly wrong". That holds, so the proof comes with it:
- `derive_with` already asserts in every test that the stored stub turns equal `compile_stub_turns` over the whole network. That covers every edit in the suite.
- Two scenes added to `wasm/passloop_tests.rs` `t4932_node_station_both_sides_loop_pairs_straight_through_only` (it has the node station with a double on both sides): the case above, and a loop run with two stations along it. In each a station is built, constructed and removed at the loop's far end. Run them once with step 1 left out and the walk stopping at the first station: the assertion must fail in the first scene, or the scene doesn't show the case.
- A scratch run, not kept: Connor's Boston and the big save in a test build with that assertion on, 300 edits each: crossovers laid and removed, a station placed and removed, a piece deleted, a track added beside another, each undone. **Half of them within two stations of a passing loop** (a piece where `passing_loop_end` is true), since plain edits would seldom meet one. No failure.
- If one fails and the reason isn't one of the four reads above, stop and report it.

Expected: a derive on Boston from about 1 G to 0.3, this click from 211 G to about 145. Drawing track, placing stations and ghosts there gain as well: count `edit-work.mjs` steps before and after.

## Landing 2: nothing is laid twice (Sonnet, about 45 min, after T-7750, which changes `Laid` and `lay_plan`)

`wasm/turns.rs` `lay_used`: keep the first laying instead of doing it again.
1. After the first `lay`, where some crossover is unused, take its sketches back but keep its ops, node and piece ids, singles, specs and previews (don't `release` the ids).
2. Try with the used ones, as today. If that is kept, release the first laying's ids.
3. If not, take the second back and sketch the first's ops again as one batch: one derive, not a search. The first's answer is the one that counts: `lay_edit` overwrites `res` on the second try, so keep the first's. The callers at crossovers.rs:1432 and detour.rs:268 already guard with `if !again`.

Test: in `wasm/tests/reach_tests.rs` `t6315_relay_cost_matches_the_charge_and_leaves_no_unused_blueprints`, a scene where the second try loses. The ops committed equal master's, and `propose_cycle` isn't asked after the second try. Ids may differ from master's only where the second try wins.

Expected: about 40 G off this click after landing 1.

## Landing 3: the search isn't offered what can't be laid (Opus, about 75 min)

1. **The same turn isn't offered again.** `Candidates` gets the turns already asked for (`Asked::Turn`: station, side, track keys, past the stop or not), and the search leaves out candidates that match, where it leaves out `disabled` ones (`net/propose.rs`): in `cands` after its cached list, in `into_cands` and in `far_cand`. The place that builds a `Candidates` by hand (propose.rs:429) passes the list on. `lay_input` keeps that list in step with `laid_for`, so a turn whose crossovers are taken out can be offered again.
2. **The search's room check agrees with the placer.** Name first which part of `TurnRoom` lets the 4 refused ones through (`walk`, `mate` or `split`): print it on the first refusal. My guess is `split`: it asks only that the two tracks part (`split_pair`), while the placer asks `spot_past_split` for a real spot. Then have that part ask the placer's own question, only where `walk` is false. It must stay an upper bound, or a crossover that fits is never offered; `lay_candidate` asserts it (`pre_fits`). With no trip to ask, `split_pair` returns only the first pair of singles, so where a track has more than one way on, leave the answer yes or ask for every pair.
   If the placer's answer depends on the round trip, which the search doesn't know yet, leave the check as it is and do 3 alone.
3. **A refused crossover stays refused after a cut.** Carry `disabled` through the `Op::Split`s laid since, as `CycleInput::past_splits` does for waypoints: past the cut it goes to `new_edge`, less the cut's distance, with its part counted on the new piece. One that spans the cut is dropped. Keep each refused one as it was, with how many ops there were then, and work out its place now from the ops since. Changing the list in place would leave pieces in it that `unlay_to` has taken out again.

Could an answer change? Only where a refused crossover got a second try by its new name and then fitted. After a cut there is less room, so I expect none. Compare the suite, and `clicks.mjs` (same folder as `lay3.mjs`; it prints a hash of stops, paths and plan for each click, about 10 s a click) on 20 stop clicks on Boston, the three above among them, on the build before and yours. Any difference: stop, and send me the case with both routes.

Expected: this click at about 50 G, 5 s.

## Then count again

The goal is under about 2 s, and by these numbers three landings reach about 5. What is left is one real search per crossover laid, 1.5 to 2 G each here, but 8 to 11 G on lines 52 and 245. So after landing 3, count the three clicks again and send me the table. The next step is probably a limit: once a round trip closes, `propose_cycle_under` need not look past what a crossover must save. T-7935 stays open until then.

## Production files

Landing 1:
- trainworld/sim/src/track/net/derive.rs#derive_with
- trainworld/sim/src/track/net/paths.rs#track_part
- trainworld/sim/src/track/stubturn.rs#update_stub_turns
- trainworld/sim/src/track/wasm/passloop_tests.rs#t4932_node_station_both_sides_loop_pairs_straight_through_only

Landing 2:
- trainworld/sim/src/track/wasm/turns.rs#lay_used#lay_edit#unlay_to
- trainworld/sim/src/track/wasm/crossovers.rs, the caller of `lay_used` at 1432
- trainworld/sim/src/track/wasm/detour.rs, the caller of `lay_used` at 268
- trainworld/sim/src/track/wasm/tests/reach_tests.rs#t6315_relay_cost_matches_the_charge_and_leaves_no_unused_blueprints

Landing 3:
- trainworld/sim/src/track/wasm/turns.rs#lay_input#Asked
- trainworld/sim/src/track/net/propose.rs#Candidates#cands#far_cand#into_cands#turn_fits
- trainworld/sim/src/track/net/xo_room.rs#turn_room
- trainworld/sim/src/track/wasm/crossovers.rs#spot_past_split (it moves to `Network`, so that the search can ask it)

All: trainworld/changelog/next.json

## Checks, each landing

- Before coding and at the end: `node artifacts/trainworld/scratch/t7912lead/lay3.mjs connor 50:4991 <build folder>` (a tree's `trainworld/app/src/wasm/track`), the same with `52:12481` and `245:4961`, and `big 226:2232`. About a minute each, three at a time. The first line gives the stops, path lengths and G, then each step's count; `all` at the end prints every step in order. The stops and path lengths must not change.
- `agent_cargo.py test --full`, `track-rules.mjs`, `agent_cargo.py wasm`, `edit-work.mjs <tree> --saves typical`, then `--saves big`: no step does more work.
- Changelog, one item over the three landings: "clicking a stop is faster on big connected networks when it builds crossovers", area performance.

**Stop** if a stop, route or price changes, or if landing 1 leaves a derive on Boston above half of master's in the same run.
