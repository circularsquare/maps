# T-5951 plan: a junction past the crossover doesn't stop a train turning back

**Call made mid-build, 12-16 00:21 (orchestrator, to t5951):** Diagnosis r-db6b6067 (reports.py is the orchestrator's; it is summarized here): both fixture refusals were real game rules broken by raw edge_with, not bugs. Next: (1) in turns_tests.rs junction_turnback, lay the trunk and the diverging branches with a.add_route(&[at_node(&a, n), free(x, y)].concat(), &[], tracks, false) as junction_turn_scene does (lines ~345-347; set_route_pick as in spread_tests.rs:4986 if a quad slot must be targeted); no raw edge_with. (2) Also check on the real save with mend_tests::load_real on artifacts/trainworld/held-saves/saves/trainsworld-game-day-324.save: L6 at n36 (Higashi-Ainonai) and L41 at n619 (Shihoro). (3) Your test filter matched nothing: the full paths are track::wasm::crossovers::turns::turns_tests::t5951_a_turnback_runs_past_a_junction_beyond_the_crossover and ...::t5951_a_turnback_past_the_platform_steps_past_a_junction. Mid-build call on R27 (the 44-word approved text breaks the 30-word cap): leave R27's row exactly as on master, and add a new row R101 'A train reversing past a branch runs on through any other junctions in that stretch.' (kind rule, with its code and check cells); if Anita words it differently I'll change it at landing. Then build the routing change per the plan and the check's three gaps, run the full Rust suite, and report. A failing test: fix your own code; ask before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-16 00:22 (orchestrator, to t5951):** Change to the R27 call, from Anita just now ('i feel like that might not be necessary? does it follow from the other rules?'): it does. R27 never said the stretch past a branch must be plain track; the code's stop at the first switch was the departure. So add NO new row and leave R27's row exactly as on master. Your change is a fix that makes the code follow R27 as written; correct any text in docs/track-and-service.md that says the walk stops at a switch.

**Call made mid-build, 12-16 01:40 (orchestrator, answering t5951's question 1):** 1 (T6111): yes. A count of allocated node slots fails when only internals change; compare the live node ids before and after reload and keep every connection assert. But check the trial allocations aren't new from your change: if T-5951's placer now leaves dead node slots on master's path where it didn't, that's a leak to fix, not a test to change; say which in your report. 2 (T6543): no fallback. The plan's invariant is that a shunt retraces its own track to the switch it left from. Here the shunt left from n9, so the retrace must end at n9 and never walk on to station n3. Find why the walk doesn't recognise n9 as its own switch (the approach and the return share n9) and fix that, so router and stored lengths agree; a second path that picks the first legal switch would hide the fault. If the plan's rule can't express this case, stop and report it instead. Question: "T5951 full suite two failures isolated. T6111 reload node count 977 to 975, last two slots dead on both sides from trial allocations. May I compare live node ids before/after instead of allocated node_count, keeping all connection asserts? T6543 router charges a 100 m shunt from switch n9 on edge 5 (984 m), returns back onto its approach through n9 to pinned station n3, so retrace-first shunt_span walks to n3 and loses the shunt (router 806.7431 vs stored 846.4569). May I retain the first legal shunts_from switch as fallback only when the retrace ends without a legal divergent switch, preservi"

**Call made mid-build, 12-16 01:41 (orchestrator, answering t5951's question 2):** Approved, as one rule: when the return mirrors the approach exactly, the shunt's switch is the outermost legal shunt start in the mirrored stretch, meaning the one farthest from the stop and nearest the reversal point (the last branch the train runs past, which R27's 'a train length plus 40 m past a branch' is measured from). One shared step for router and placer, no second path, and the 'first difference' rule stays for returns that diverge. Write it at the top of your notes as a mid-build call with this reasoning, and add T6543 as its test. Carry on with the full suite. Question: "T6543 proof: n9 has another exit but the router actually takes the exact reverse of e9 (approach n10 to n9), then exact reverse e10 to n3. shunt_ok only checks another exit exists, next permits return down approach. First difference cannot identify n9. Could a single retrace scan instead identify the outermost legal shunt start in the fully mirrored stretch? n9 is the only legal start here, n10 and n3 are not. No second path. This changes the settled switch rule so I will stop if not approved. T6111 checking released slot reuse separately."

**Call made mid-build, 12-16 02:38 (orchestrator, to t5951):** Diagnosis dg5951b (Neon, r-84407e7c; notes/T-5951-diagnosis.md in your tree) sorted the 87 held-save differences. One is a fault: shunt.rs shunt_onward filters edge_tracks >= 2, which shunt_walk now uses through shunt_next, so a shunt can't continue along multi-piece single track (polska-day-15922 L54, +3.9 km at n2342). Remove that filter from shunt_onward; keep edge_tracks >= 2 only in far_turn_run and in stubturn.rs's push_shunt_legs. Add one regression test copying that shape: a shunt continuing along two single-track pieces. The other 86 are kept (K2 load-order cascades, K3 far crossover reuse within XO_TIE_S, K4-K6 shorter or equal turns): the orchestrator pins them at landing. Then the full suite once (agent_cargo.py test --full), agent_cargo.py check, wasm, held-saves.mjs --new <your tree WASM>, gates, and report the held-save counts by save, confirming L54 clears. A failing test: fix your own code; ask before you change any expected result.

**Call made mid-build, 12-16 03:27 (orchestrator, to t5951):** Nothing to build. Your last report's Fate: left named only the held-save pins, and those are the orchestrator's landing step, not work left on the task. Make no changes and run nothing: end with a two-line report whose last line before END OF REPORT is 'Fate: done'.

Written 12-15 against T-6671 as it will land (tree t6671, read with `git -C .tw-trees/t6671 diff master`, its debug
prints ignored), not master. Read, not run. Paths are under `trainworld/sim/src/track/` unless they start with `docs/`.
Launch only after T-6671 lands ({after:T-6671}). Her words (12-09): "a junction past the crossover shouldn't stop a
train running past it to reverse, as in real life."

## Why it fails today (T-6706, T-6671's notes)
- A turnback past the platform has two walks, and both treat the first switch as a wall:
  - **the run past**: after the crossover the train runs a train length plus 40 m (`shunt_m`) and reverses. The
    router builds that run with `shunt_walk`, which steps only through plain joints (`shunt_plain_next`); the
    proposer and placer check it with `far_turn_run`, which steps both tracks with `track_step(.., Through::Plain)`.
    A junction or a narrowing inside that stretch kills the spot. That is the 6 ends where the far side has room
    (Higashi-Ainonai n36: 36 m free, the four tracks narrow to two at 42 m; Teshikaga n725; Kushiro Kahan n910).
  - **the spot search past the platform**: T-6671's far walk is `Walk::PastMerge`, which stops at any node with more
    than two ports. At Shihoro (n619) the far node n2968 is 20 m out: the 4-track `e665` meets double `e3212` plus two
    singles (T-6671 notes). Both sides of the platform have 18-19 m, the S needs 20, so nothing fits (the 10 "neither").
- R27 says "a train length plus 40 m past a branch". It never said plain track; the code is stricter than the rule.

## Simplest model and invariant
- **Invariant: a junction is not a wall past the switch a train reverses through. The train's run of a train length
  plus 40 m goes through any switches along its own track and comes back the same way, and past the platform the
  crossover search steps past a junction onto the piece both of the line's tracks carry on to.**
- **One step function for the run past:** new `Network::shunt_onward(e, end, slot)`: where track `slot` of piece `e`
  carries on across `end` for a shunt. A plain joint gives what it gives today (`plain_joint_other` + `joint_slot`); a
  switch node without a platform gives every track `tracks_into` links it to, in the node's order. The router
  (`shunt_walk`, through new `shunt_next(h)`, the entry form) and the proposer and placer (`far_turn_run`) both step
  with it, taking at each node the first onward track whose leg passes the checks each already makes (built,
  not busway, mode, `shunt_back`, `barred`, cuts, the line's own stops). No backtracking: a dead end deeper in fails
  the spot, as a switch does today. One rule, one step, so the router lays the same run the placer priced.
- **Finding the switch from a stored path:** `shunt_span` today calls the first node going back from the reversal
  where `shunts_from` allows a shunt "the switch". With switches inside the run, a trailing merge there would pass
  that test and the run would be measured from the wrong switch. The switch is instead **the first node going back
  where the way out differs from the way in**: the loop first checks the path retraces (`shunt_next` and
  `shunt_back`), and only where it doesn't asks `shunts_from`. On plain joints the two orders give the same answer.
- **Past the platform, past a junction:** `Walk::PastJunction` takes `Option<&[PathEntry]>`. `Some(line)` is today's
  arrival-side walk. `None` (past the platform, where the line has no path) keeps, at a junction, only targets on
  the one piece both tracks link to (`connected_pair` with that filter). T-6671's `far_cand` and `lay_candidate`'s far
  list use it, so proposer and placer still walk the same way.
- **Why nothing simpler:** dropping only the run's plain-joint limit leaves Shihoro's 10-shape ends (no spot either
  side); dropping only the spot walk's limit puts S's 20 m past Shihoro's junction whose 240 m run then hits the next
  switch. A run-past that checks junctions in one walk but not the other is the drift T-6671 just removed. Storing
  the run (legs on the line) is what the path already does; the fix is in how it is first found, once.
- **Rows: 0 added, 0 removed, 1 reworded (R27).** R80's wording ("on its own tracks within 450 m before or past its
  platform") already covers a spot past a junction both tracks carry on through; only its Check column grows.

## Track rules (to her before launch)
- **R27**, old: "A train turns back only at a stop, a track end, a turn point an end stop lends, or a train length
  plus 40 m past a branch."
  New: "A train turns back only at a stop, a track end, a turn point an end stop lends, or a train length plus 40 m
  past a branch; other junctions in that stretch don't stop it."
  Code column adds `shunt.rs` `shunt_onward`, `shunt_next`; drops `shunt_plain_next`. Check adds the two new tests.
  This covers every partway reversal, not only line ends: a normal line may now reverse past a switch with another
  junction in the stretch (same price as any shunt).
- **R80**: wording unchanged. Code adds `pair_walk.rs` `pair_past_junction`; Check adds
  `t5951_a_turnback_past_the_platform_steps_past_a_junction`.
- **docs/track-and-service.md**: "Crossovers" (the R80 paragraph, about :461): "(on the arrival side) junctions where
  both tracks continue separately on the leg the line uses" becomes junctions where both tracks carry on onto one
  piece (on the arrival side, the piece the line uses). "Reversing partway" (about :1832-1845): "walking straight
  through plain joints" becomes "through plain joints and switches along its own track, taking the first onward
  track that works"; "None where the stretch before a switch, station, or track end is shorter than E" drops
  "switch".

## Changes
- **shunt.rs**: new `shunt_onward`, `shunt_next` (replaces `shunt_plain_next`); `shunt_walk` steps with `shunt_next`;
  `shunt_span` checks the retrace first, then `shunts_from`; `far_turn_run` steps the leaving track (`slots[1]`) with
  `shunt_onward` instead of both tracks with `track_step(Through::Plain)`. Its `edge_tracks < 2` stop, cut stop,
  bare-end return, one-way `facing_stub` logic and `barred` checks stay as they are. It still returns one distance.
- **pair_walk.rs**: `Walk::PastJunction(Option<&[PathEntry]>)`; `pair_past_junction`'s filter: the line's path for
  `Some`, else the piece both tracks' `tracks_into` targets share.
- **net/propose.rs `far_cand`**: walks with `Walk::PastJunction(None)` instead of `Walk::PastMerge`.
- **wasm/turns.rs `lay_candidate`**: the near list holds `PastJunction(Some(&all))`; the far list is Throat,
  PastMerge, `PastJunction(None)` (today `&walks[..2]`).

## Readers, from a search (t6671 working copy; line numbers shift by T-6671's prints)
| Thing | Defined | Readers | Owner |
|---|---|---|---|
| `shunt_plain_next` (goes) | shunt.rs:273 | shunt.rs:311 `shunt_walk`, :337 `shunt_span` | replaced by `shunt_next` |
| `shunt_walk` | shunt.rs:293 | net/cycle.rs:750 (prices), :954 (rebuilds the legs) | shunt.rs |
| `shunt_span` | shunt.rs:324 | shunt.rs:347, :353 `shunt_len_at`, :361 `shunt_shape`, :373, :379 `steps_on_at`; wasm/route_search.rs:325; through `shunt_len_at`: service/build.rs:181, net/validate.rs:498 `shunt_short` | shunt.rs |
| `far_turn_run` | shunt.rs:213 | net/propose.rs:196, :209 `far_cand`; wasm/crossovers.rs:1200 `spot_on_piece_ex`; wasm/turns.rs:20 `host_room` | shunt.rs |
| `Walk::PastJunction` | pair_walk.rs:30, :55, :76 | wasm/turns.rs:280 (near list), :286 (far slice) | pair_walk.rs |
| far walk kind | net/propose.rs:181 `far_cand` | `walk_turnback_side` shunt.rs:99 | propose.rs, must match turns.rs:286 |

## Deletes
- `shunt_plain_next`; `far_turn_run`'s pair of `track_step(.., Through::Plain)` steps; the `&walks[..2]` far slice.
- In docs: "switch" from the shunt's stop list; "separately on the leg the line uses".

## What the player will see
She ends a line at a station where a crossover only fits past the platform and a junction or a narrowing sits within
a train's length plus 40 m beyond it. Today the end is refused, or the line runs on kilometres to turn. After, the
game lays the crossover there and trains run through the junction, reverse, and come back, drawn and timed on that
track. Where neither side of the platform has room but both tracks carry on together past a junction just beyond it,
the crossover goes there, within 450 m. On her old Hokkaido save the Higashi-Ainonai, Teshikaga and Kushiro Kahan ends
(lines 6, 9, 44, 70; today 32-101 km run past) should turn at the station after an edit. Normal lines that reverse
partway may now do so past a switch with another junction close behind, so an edited line's route can get shorter.
No new player text. Changelog (track, `--fix`): "A line can turn back past a crossover even with a junction right
beyond it."

## Not asked for
- The run past still needs two or more tracks on every piece (`far_turn_run`'s `edge_tracks < 2` stop, "2+ track h" in
  track-and-service). In real life a train can reverse on a single-track branch. Drop that too? (Not in this build.)
- At a facing split in the run, the train takes the first branch in the node's order, so the line may be drawn
  running 240 m onto a branch rather than the main line. Prefer the branch with the most tracks? (Looks only.)

## Edit time and derived state
- **Edit time ok.** Each shunt walk is still one path of at most `WALK_LEGS` pieces and about 240 m, now stopping a few
  pieces later; `shunts_from` results stay cached per state (`parts.shunts`). The far spot walk may step one junction
  more inside its 450 m. No whole-world scan.
- **Derived state: none.** The run's legs are stored on the line's path, as now.

## Production files
- sim/src/track/shunt.rs#shunt_onward#shunt_next#shunt_plain_next#shunt_walk#shunt_span#far_turn_run
- sim/src/track/pair_walk.rs#Walk#pair_past_junction#connected_pair
- sim/src/track/net/propose.rs#far_cand
- sim/src/track/wasm/turns.rs#lay_candidate
- sim/src/track/wasm/turns_tests.rs#t5951_a_turnback_runs_past_a_junction_beyond_the_crossover#t5951_a_turnback_past_the_platform_steps_past_a_junction
- docs/track-rules.md; docs/track-and-service.md

## Tests and done command
- **Fixtures copy two survey ends, each shown failing on the base (T-6671 landed) in the same run first:**
  - `t5951_a_turnback_runs_past_a_junction_beyond_the_crossover`, Higashi-Ainonai (game-day-324 L6 at n36): a
    four-track piece, a 200 m island platform on the middle two tracks, a branch 20 m before the platform end (too
    short for the S), and 42 m past the far platform end the four tracks narrow to a double that goes on. Build as
    t6390 does (`scenes::straight` or `Build`, `add_route` forks, `add_line`; spread_tests.rs `quad_end` lays a
    4-track 200 m island station). Base: the end is refused or runs past more than 450 m. After: one S between the
    platform end and the narrowing, the line runs, `net.shunts` finds the reversal past that S, and its in-legs
    cross the narrowing node.
  - `t5951_a_turnback_past_the_platform_steps_past_a_junction`, Shihoro (L41 at n619): the same station with a
    4-port node 20 m past each platform end; on the far side the line's two tracks carry on into one double (like
    `e3212`, 129 m, then more track), with two singles leaving the node too. Base: no spot either side. After: the S
    lies on that double within 450 m of the platform end, and the line runs through it.
  - The junction links (which slot goes where) aren't in T-6706's output. If a shape is unclear, print `tracks_into`
    for the platform piece's slots at the node once with T-6706's probe
    (artifacts/trainworld/scratch/s6706/t6706_probe.rs, `load_real`), then remove it.
  - **If a shape doesn't reproduce in 2 runs, stop and report the shape you need.**
- **Guards, unchanged expectations:** turns_tests.rs (t6390's S still lands in 3060..3500-run, as nearest wins),
  t6323, t6313, both t6671 tests, crossover_tests.rs, stubturn_tests.rs, her_cases_tests.rs, exact_tests.rs
  `t6119_shunt_reversal_closes_it`, reach_tests.rs `t6410_lengthen_turns_past_the_platform`.
- Done: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes change), then
  `node trainworld/checks/held-saves.mjs` (old saves are re-routed by the load mend), then
  `node trainworld/checks/gates.mjs --change fix`. Report from held-saves which of T-6706's 20 junction ends changed,
  with km before and after.

## Stop rules
- A guard test's turnback moves or breaks: stop, report the test with the seconds of both.
- held-saves: any line that breaks or gets longer: stop and report it (save, line, station, km). Lines that get
  shorter are the orchestrator's to pin, reason "T-5951: run past a junction".
- `shunt_span`'s retrace-first order changes any existing shunt test: stop and report it; the old order may be needed.
- The Shihoro test alone won't reproduce in 2 runs: land the run-past part, report the spot-walk part as left.

## Estimate and builder
- Similar: T-6390 (far turnback, +144/-74) about 75 min launch to land; T-6313 (arrival walk past a junction) about
  92 min. This is about 120 lines plus two fixtures: **about 90 min**. Builder: Astra.
- Overlap: T-6705 (no run past the last stop) edits the fallback after `far_cand`, same file, other code; T-6668
  (old saves load as they are) removes the load mend: if it lands first, held-saves no longer shows these ends and
  the report says so. T-6660 (5 m end clearance) and T-6667 touch crossovers.rs and turns.rs, other functions.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked; partway reversals on normal lines get the same rule (in R27's wording, to her); two ideas in Not asked for
