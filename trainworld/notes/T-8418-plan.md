# T-8418: making a long line's track one way takes seconds (plan, 2026-12-30, third version, after the Opus review)

**Call made mid-build, 12-30 10:06 (orchestrator, to t8418):** New plan (third version, committed): trainworld/notes/T-8418-plan.md. It replaces both of my earlier calls. The search stays as on master; the lap it finds is checked hop by hop, and a proof beside broken_hop ends hopeless searches early. Remove what "Remove from the tree" lists first. The check of the plan (trainworld/notes/T-8418-check-2.md) passes with two fixes, both to be made: (1) late_hop must never refuse what the check allows: with crossover candidates, a passing arrival may cross behind the platform (into_cands swaps the keys and asks turn_fits facing=true), so seed and step the proof with the most generous of the two; if in doubt a step costs nothing. (2) Set self.turns before the check returns None, so with_cands tries again without a turn that has no room. R123's text is the one in the plan now (30 words, "Unless a loop or waypoint sends it"); add late_hop to its code column. Changelog: say it for lines, not loops. Then the module's tests, gates, tree WASM, edit-work typical, then big. An Opus review follows your "Code written".

**Call made mid-build, 12-30 10:23 (orchestrator, to t8418):** Good, the plan stands. The oval fixture: a tenth of a second is needlessly fine. Use extra in [-60.0, 60.0] and let the premise hold within 20 seconds: just under and just over an hour is what it has to show. Expected results stay. Then finish as planned: the module's tests, WASM, edit-work typical, then big, each with its own claim. An Opus review of the code runs now and comes to you as a message.

**Call made mid-build, 12-30 10:25 (orchestrator, answering t8418's question 1):** Finish the focused test, then report 'Code written' with its result and stop: a tree is rebased by the orchestrator between two runs, never under a running worker. I rebase it and resume you for the module tests, WASM and edit-work, with the review's points if there are any. Question: "Master has newer sim and app changes since t8418 branched at 5c54ad90e. edit-work requires rebase and matching WASM. agent-tree.mjs rebase commits WIP and workers must not commit. Can you rebase t8418 for me after the focused test or tell me how to proceed? I recommend an orchestrator rebase before the module tests and WASM. The only pending process is the focused Rust test."

**Call made mid-build, 12-30 10:26 (orchestrator, to t8418):** The review is in (T-8418-review-2.md): model, times and proof pass, two small mends follow after the rebase. Stop now as asked with 'Code written'.

**Call made mid-build, 12-30 10:33 (orchestrator, to t8418):** The tree is on today's master now. The second Opus review (C:/Users/anita/projects/maps/trainworld/notes/T-8418-review-2.md) passes the model, the times and the proof. Two mends, both worth making: (1) A refusal for lateness says "Trains can't turn back near B" when the late hop is the first one back. Mark a late refusal apart from a missing turn, so that route_reach returns that hop with turn: false, and name the first late hop in both places. (2) Work: before direct_s builds a table, ask the cached aims[k] time over all track less its largest seed: within an hour of that, no table (an infinite seed: ask as now); and order fastest_hop's queue by time plus straight distance over v_top, as broken_hop aims. Then: the module's tests, WASM, edit-work typical, then big, each with its own claim. Say in the report whether either save has a legal line with a hop over an hour; if none, name that as not measured. Report Fate: done. Write both mends first; start no cargo, WASM or game run while check-smoke-36668 is in cores.py list: that smoke holds up a build Anita waits for.

**Call made mid-build, 12-30 10:49 (orchestrator, answering t8418's question 1):** Good. Finish the WASM, clean up, skip test --full (the cloud runs the full suite on your pushed branch), then report 'Code written' with the 13 tests and stop. I rebase at once: since only app files moved, your WASM stays valid, and edit-work typical and big run right after, before the next sim landing. I don't hold landings. Question: "Both mends complete, all 13 module tests passed. WASM queued. Master moved to b12bd8f7c during compilation, changing app/index.html, diagram/thin.ts and more app files, no sim changes. edit-work requires the same app base. Shall I finish WASM and test --full, remove temporary steps, then stop so you can rebase and hold landings for the counts? I recommend that unless you have another way."

**Call made mid-build, 12-30 10:57 (orchestrator, to t8418):** For your information: master between f0a7ff819 and a fix now on its way can't load app/vite.config.ts (import.meta.glob is not a function), so app tests, Vite and game pages fail in a tree that has it. Not your fault and not yours to fix. Do what doesn't need the app; if only app checks are left, report 'Code written' naming them, and I resume you after the fix.

**Call made mid-build, 12-30 13:44 (orchestrator, to t8418):** Next part of T-8418: the section 'Its own reason' at the end of C:/Users/anita/projects/maps/trainworld/notes/T-8418-plan.md, corrected today after measuring. The one hour limit you built stays as it is; it was held because a stopped line was told a wrong reason. Your tree is rebased onto today's master with your work as commits. Build the mend (three small steps), the wording exactly as given there (train and tram versions, map hover, no Try: line), and its two tests; English and context.json only, the other languages through l10n.mjs after the wording is seen. claude/t-8438 is changing another part of wasm/gap.rs (the search for a missing piece, about line 980): touch only what the mend needs. Write everything first, one compile with --min 2, then the filters t8418, t7199 and the gap tests, routeFaults.test.ts, typecheck, gates. No full suite, no game run: a look agent does line 29. Changelog item t8418-1 stays. Commit nothing. Report the strings old and new.

**Call made mid-build, 12-30 14:14 (orchestrator, answering t8418's question 1):** Your recommendation, put as one rule for open and closed lines alike: turn_place counts when it read a real broken step in a stored path (it knows); when it only assumed the end of the outward path because no return is stored (it guesses), the search decides. So ask about how the answer came about, not whether the lap is closed. The old test and its expected result stay as they are; t6270 too. If an open line with a stored return that has a real broken step then keeps its turn answer, that is right. Update the plan's sentence in your tree's note, not the plan file. Question: "T-8418 gap_tests: 18 pass, open_balloon_marks_turn_place expects (0,3,0,0) but reach gives (0,6,0,1). This is a closed balloon S M K M S, with a real broken closing step as t6270 confirms via runs_gap(true). The plan overrides turn_place for all non-turn failures. I recommend preserving the stored turn for a closed lap where line_gap names a real broken step, unlike a missing return on an open line. Alternative: keep plan priority unchanged and remove the old test. Which should I do? t8418 and t7199 passed."

**Call made mid-build, 12-30 14:34 (orchestrator, to t8418):** Opus review, notes/T-8418-review-4.md in the main checkout: five points, read it whole. Mend 1 to 4. 1: with a missing return and a failed search, the row is the search's own run and stop; place only for Closes or no answer. 2: broken_hop's answer after the state limit must keep whether the failed hop was the turn. 3: a search that stopped at its limit is no answer (None), not a failed hop. 4: total work per question is bounded over all stopped lines, like OPPOSED_JOINT_MAX does, with a line past the limit keeping what it says today; count the work and state it. 5 (Show on a hop too long for both stations): only if one small change serves reasons 6 and 7 alike, else leave it and say so. One case each for 1 and 3 in the existing t8418 test. Same filters, WASM, typecheck, gates. Commit nothing; report to the inbox, a new orchestrator reads it.

**What happens.** The click asks which lines change (`trackWays` / `oneWays`), then the edit searches again. On player-big, before T-8370: 5 s for the question, 12 to 55 s for the edit.
**Cause.** The click turns the whole stretch between two junctions one way. The return must serve the stops there against the only way left, so it runs a whole lap of the network per stop: line 35 goes from 970 to 15,385 km. Each lap floods the network again, and the edit then works out the timetable of a line that long.

**Model.** `Pass::search` picks its lap as on master: no change to labels, costs, estimate or order. The hour is asked in two places, and neither changes which lap is picked:
- **The check** is the rule. The lap found is measured hop by hop, and one hop over the hour means no way.
- **The proof** is only for speed. Where even the least time some train could take over a hop is over the hour, no lap can pass, so the search stops early. It never says no where the check would say yes.

The check alone would keep the rule but not the speed. The search would still flood 1.17 million states before the check refuses its lap, and would then flood again looking for new crossovers: about 10 s for line 35's question, worse than today (my estimate, from the trial with a limit on the whole trip).

## The rule, exactly
- It holds for lines that run out and back. **Loops are left out** (`self.c.is_loop()`, each lap of a loop included): a circle can't go back the way it came, so "either direction" would refuse a healthy lopsided circle, and measuring only in the lap's own direction would refuse almost nothing. A loop may still be sent the long way, as today.
- A hop with a waypoint is left out: the player set it.
- Hop time: from leaving one stop to arriving at the next, turns and stands on the way included. The stop's own stand, the turn made there and the charges for new crossovers don't count.
- Yardstick, `direct_s`: the least time between the two stops over track taken either way, never on track this line may not use (`edge_barred`). For a lap on built track it walks built track, the line's own pieces and planned crossovers its view allows. For a lap that waits on blueprint (`past`) it walks all track. No such way: no limit.
- Refused: hop time > `direct_s` + `HOP_LATE_S` (3,600).

**New row R123 for Anita (30 words), in place of the one in a-2026-12-30-21:** "Unless a loop or waypoint sends it, no train reaches its next stop over an hour later than by the quickest track, either direction; lines with no other way stop."

## Code
1. **The check**, at the end of `Pass::search`, once `best` is known and before its `Found` is built. Walk the winner's labels back (`prev`). For a hop's layer `k`: (`cost - charged` of its last label) minus (`cost - charged` of its first label), plus `entry_time` of the first label's entry. The first hop needs no case of its own, as its start label counts its first piece the same way. Hops of an hour or less ask nothing. A hop over the limit: `self.reached = k`, return None, and `cut` is not set.
2. **The proof**, `late_hop(with)` in `cut_off.rs`, beside `broken_hop` and asked in the same place: `self.broken_hop(with).or_else(|| self.late_hop(with))` at `NO_WAY_AT`. For each hop without a waypoint (pairs of stops as in `broken_hop`, the wrap included), one Dijkstra by time from every arrival at the first stop (`into_node`, those that `stops`; with candidates, all of them) to the first that stops at the next. If its least time is over an hour, ask `direct_s` over **built** track where the view is built first. Over that plus the hour: return `k`.
   - It must never overstate. Turns and stands cost nothing, the first step costs the lesser of its `run_s` and `entry_time`, and a step over a candidate crossover (`over_cands`) costs nothing. Where `into_cands` isn't empty, the hop counts as arrived.
   - It needs the times of `hop_steps`: split that into one that returns the `Onward`s and today's, which maps them to `At`. `opposed.rs` stays as it is.
3. **The test-only assert** after the search (`broken_hop(with)` is None where a way was found) moves behind the check and asks `late_hop` too. So every Rust test that finds a way also tests that the proof is right.

**One place for all callers.** One-way clicks, drawing, extending, platform clicks and repairs on opening all end in `Pass::search`: through `search_one`, `with_cands` for new crossovers, or `route_reach`. `route_reach` reads `reached`, so the message names the hop as it does for `broken_hop`. A stored route is not searched, so it stays until something routes it again.

## Remove from the tree
- `Label.left_at`, the test at the push (the `took` lines), `Pass.direct` (also in `cut_off.rs` `bare`), and the pair `rest` returns: `rest` is as on master again.
- Keep `HOP_LATE_S`, `direct_s` / `time_over` in `aims.rs`, the piece test shared with `waits_on`, the changelog item and the ring test. `Pass::direct_s` stays without its map.
- Reword R123, `track-and-service.md`, the wiki line and the head comment of `cycle.rs` for "open lines". The wiki pages need no other change.

## What it gives up
- **A dearer legal lap behind an illegal cheapest one.** This needs two separate detours, each under an hour and together over it, that can both fall in one hop or be split over two. Example: a 40 min one-way loop the train can run before or after stop S, and one-way track beyond S that adds 30 min. If "after" is a second cheaper, the line stops, though "before" was allowed. A player could build it, but I expect it to be very rare: in 550 clicks on the players' saves only two answers had any hop over the hour. The line stops with that hop named, and a waypoint there frees it. For the same reason new track could, in such a network, make the cheapest lap an illegal one.
- **New crossovers.** The search on existing track runs first. When its lap is refused, the search that may lay crossovers follows where the caller allows it, as after any "no way". There a crossover costs 20 s for each use, so a lap that saves an hour by one loses only if it is about an hour dearer elsewhere: the case above again.
- **A drawn way within the hour behind a built detour.** The search takes built laps first, so the line shows no way instead of waiting for the blueprint. It stops either way, and is looked for again once the track is constructed.

## Speed
- The limit inside the search did make failing searches shorter: line 35's question went from 1,167,000 to 39,000 states, 4.9 to 0.2 s. The proof should keep most of that. In my trial the same per-hop times took 4,500 states for all of line 35 and found its bad hop (at least 6,633 s; no hop of the old return was over 52 km) and line 89's (at least 11,517 s; none over 161 km). So a failing search should end at about 25,000 states. This is not measured with the limit.
- Lost against the limit inside the search: laps of just under an hour (line 115: 2.0 s for the question, 7.5 s for the edit) stay as slow as today, where that limit saved about 1 s. A bad hop the proof can't see is found only by the check, after the full search. Loops stay as slow as today.
- Goal for TASKS.md: "Making a long line's track one way costs no more than deleting that track".

## Proof, the worker's
- `net/cycle_tests.rs`, all in R123's one test: the ring cases already there; the ring with its long piece first, from each terminus; a detour just under and just over the hour; a lopsided circle (A-B-C 80 min, C-A 3 h) that keeps its lap; the over-hour ring with `ASK_AT` 1 and with it never asked, which must agree. The tram shortcut runs over two plain nodes with tram track only between them, as the game refuses mixed track at a station.
- `agent_cargo.py test --full`: the moved assert runs in all of it.
- `edit-work.mjs <tree> --saves typical`, then `--saves big`, with two steps added to the tree's `checks/lib/edit-steps.mjs` and taken out before the report: the longest line's middle piece made one way on all tracks (question and edit), and the same piece deleted. Pass: one-way costs no more than deleting, and no other step is up over 1% on master in the same run. If a step is up because long hops ask `direct_s`, keep its answers in `HopBounds` (key: stops, tram, built or all, own pieces); not before.

## The orchestrator's
- `held-saves.mjs` on all held saves against master: no line newly stopped or rerouted without Anita's word.
- In the game: draw a line whose return has only laps, and read the message.
- The 550 clicks, master against the tree (`artifacts/trainworld/scratch/t8418/sweep.mjs` with its `root` pointed at each, then `cmp.mjs`): list every changed answer.

## Production files
- `trainworld/sim/src/track/net/cycle.rs`, `net/cut_off.rs`, `net/aims.rs`, `net/cycle_tests.rs`
- `trainworld/docs/track-rules.md` (R123), `trainworld/docs/track-and-service.md`, `trainworld/wiki/tracks.md`, `trainworld/wiki/read/tracks.md`, `trainworld/changelog/next.json`

## Its own reason (added 12-30, corrected the same day after measuring on Polska day 15922 in tree t8418)

**What the line gets today.** `route_faults` (`wasm/gap.rs`) finds the reason afresh, in this order: a gap or one-way track between two stops, tracks meeting head on, `turn_place`, and only then the search (`CycleInput::reach`). `turn_place` doesn't ask what refused the line. It reads the stored path, and where an open line has no stored return it always names the end of the outward path (`line_gap`). Tarnów Centralny is such an end, and line 29 has no stored return (checked). The search does know the right hop (`late` in `SearchEnd`), but is never asked, and `Reach::Fails` drops the `late`.
**Who reads it.** The alerts, the line panel and the map mark with its hover all take the one row of `route_faults` (`game/routeFaults.ts`), so one mend fixes them all. The Lines list shows only "Broken", and "# lines stopped running" gives no reason: both stay.

**Rule.** The reason shown is the one that refused the line. A stored path only says where a turn is missing once the search has said a turn is what's missing.
**Other refusals in the same trap:** on a line without a stored return, every fault of the return that the pair test misses: a hop that can only be reached by turning at a middle stop (really one-way track, reason 2) and "no route" (6). The same mend covers them.

**Mend.**
1. `Reach::Fails` gets `late: bool`, filled in `route_reach` from `pass.reached.late`.
2. In `route_faults`, where `turn_place` is asked now: ask `turn_place`, then `reach`.
   - `late`: new reason 7, `from` and `to` in travel order, the two stations as ends. That is the row of reason 6, so nothing else in its shape changes.
   - `turn`, or a search that finds a way or gives no answer: the `turn_place` row where there is one, as today.
   - Any other failure: today's code for it (reason 2 or 6).
   The gap, one-way and head-on tests stay first: they name track the player can mend.
3. `routeFaults.ts`: `REASON.tooLong: 7`. `faultText` takes both station names for it, and `brokenLineText` passes them. The mark stands halfway between the two stations, as for "no route", and "Show" frames both. No new icon.
Cost: one search per stopped line that `turn_place` answered alone until now, only when alerts or that line are open.

**What stops line 29 (measured).** Two places, both on the lap the search found, against the quickest built track:
- Kielce end, Śródmieście to Szydłówek: 4,081 s, 37 s direct. Trains arrive at Śródmieście on one track and must leave on the other, with no crossover there, so they run on to a far turn and come back. This is the hop the search names (the first late one of the lap).
- Dębica Wschodnia to Pustynia, return run: 10,539 s. Trains leave the platform eastbound on the right lane (piece 772). At node 1152 that lane leads only on to piece 1166. The single track (1167) is reached only from the left lane, which runs the other way: no join, and direction. Not sharpness, R121 or the platform. Dębica to Dębica Wschodnia is fine (35 s).
- Tarnów Centralny, the station named today, isn't late, but only just: turning there takes 3,497 s.

**What cures it (each tried on a fresh copy, built).** No single change: each place alone leaves the line stopped.
- Kielce: one crossover, on either side of Śródmieście, either direction (all four work).
- Dębica, with Kielce cured: a second single track from the right lane onto the branch; or piece 772 two-way plus a crossover from the right to the left lane between the two Dębicas (818 may stay one-way). Two-way alone or the crossover alone: still stopped. A crossover east of the platform is refused, no room. So the look agent's cure was right for Dębica; the Kielce end hid it. Another platform wasn't tried.

**Wording (new, for Anita; tram version with "Trams").** One line, no "Try:". The cure can be a crossover behind the first station, a direction plus a crossover before it, or new track, so no general advice is certain.
- "Trains would go over an hour out of their way from {from} to {to}". On the map hover: "Trains would go over an hour out of their way here".
- The earlier B ("The only way from ...") is dropped: it blames the track between the two stations, and at Kielce that track is fine.
- It names one pair, the first late one. When that is cured the next shows: Śródmieście to Szydłówek, then Dębica Wschodnia to Pustynia.

**The waypoint: its own task.** Timed: one `add_line_via` on the direct track (818) of stopped line 29, native test build, automatic crossovers off. It was stopped unfinished after about 8 minutes of searching:
- 104 places (52 hops, two runs). The two limited passes cost nothing (12 searches, 0 s); the unlimited pass searched all 104: 222 s, none found.
- Then a crossover proposal for each place: 32 done in 272 s, the last eight about 26 s each. The other 72 at 2 to 26 s would add 2 to 31 minutes. One plain search of the line (`reach`) takes 1.8 s.
- General fault: a line with no route is tried in full at every place, though the waypoint is put in anyway (`ViaSlot::Unrouted`).
- Suggested rule, not tried: on a line that has no route, price only the place with the least estimate (`floors`), once, and put the waypoint there whether or not it gives a route. In `price_vias` (`wasm/vias.rs`), which the hover (`via_path`) uses too. That is 1 place, not 104, but its one proposal can still take 26 s. To check when planning: a waypoint on the long way still gets the hop it cures.

**Files.** `sim/src/track/net/cycle.rs` (`Reach`, `route_reach`), `sim/src/track/wasm/gap.rs` (and its list of reasons), `app/src/game/routeFaults.ts`, `app/src/i18n/messages/en.json`, `app/src/i18n/context.json`, `docs/ui-building.md` (by "One-way and turn-back marks"); other languages after Anita's yes, through `l10n.mjs`.
**Tests.**
- `wasm/gap_tests.rs`, `t8418_late_hop_names_its_stations`, named on R123: an open line on the over-hour ring, once with no stored return and once with its return's track turned one way. Both give reason 7 with the late hop's two stations. A line whose only fault is the missing turn still gives 3 (`t7199_deleted_end_crossover_names_turn_back` stays as it is).
- `game/routeFaults.test.ts`: the message with both names, train and tram, the hover without names, and that the crossover "next to the station" line isn't shown.
- The orchestrator: line 29 in Polska day 15922, alert, panel and mark in one screenshot.
**Builder.** Astra can do it: three small changes with the order settled above. An Opus look at the `route_faults` order is enough review.
