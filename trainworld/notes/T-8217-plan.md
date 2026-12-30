# T-8217 plan — Find where the waypoint estimate loses an hour

**Call made mid-build, 12-29 05:59 (orchestrator, answering t8217's question 1):** My slip: there is no check file, so no fixes apply; the plan stands as written, counting only. Keep the counters in the tree, use the scratch baseline and a diagnostic WASM. No stop for a code review: nothing of this lands. Go on to the counts yourself after the filtered test and check. Question: "T-8217 decision requires fixes from the check, but master notes has only T-8217-plan.md and no T-8217-check.md. What fixes apply? I would keep temporary counters in-tree per decision, use scratch big-save baseline and diagnostic WASM, and stop after one filtered counter test and check for code review before counting unless directed otherwise."

**Call made mid-build, 12-29 06:31 (orchestrator, answering t8217's question 2):** Yes: request counts apart, compare final answers, line hashes and trip figures. Pauses depend on the clock, so their number says nothing. Question: "T-8217 scratch comparator included number of requests until pointer_paused cleared. Line 89 required 1 vs 2 requests because pauses use clock time (hover.rs time_up). Final answer length and hash, broken flag, line hash and trip figures identical. I propose logging request counts separately, comparing all final answers and figures unchanged and resuming diagnostic replay. OK?"

**Call made mid-build, 12-29 16:06 (orchestrator, to t8217):** Your brief points to the wrong file. The plan to build is trainworld/notes/T-8217-plan-2.md (the track lead's), approved: its check, trainworld/notes/T-8217-check-2.md, passed with fixes, and they are worked in. T-8217-plan.md is an old diagnosis, already done: don't build or measure from it. If plan 2 names other files than you hold, name them in the report.

**Call made mid-build, 12-29 16:54 (orchestrator, to t8217):** Neon passes it; Opus found one fault (trainworld/notes/T-8217-review.md in the main checkout): a loop with Exact stops has no estimates (no_partway gives 0.0 for every place), so the places stand in line order and the cutoff ends 15 places after the first trip found, which can be on the wrong side of the loop. The rule: the search may stop early only where the order of the places means something, so count only among places with a real estimate (floors > 0), and with none it searches all, as master does. Check what else gives equal or no estimates. A test under Bound::On, failing first: an Exact stops loop with more than 16 places and crossovers, a waypoint between late stops, both directions; the same place as master's full search. Then the plan's comparison, which is missing: three far waypoints on other lines of the big save, cutoff off and on, each within 1% of the round trip, and add a long line with closely spaced stops and a waypoint on a branch where trains can't reverse nearby (Opus's worst shape). Compare by the test or a scratch harness on the sim, no game page. If one is over 1%, report the numbers and stop. Then the full Rust run (the review is done), WASM, gates, and edit-work typical and big. Claim with --min 2. Fate line as before.

**Call made mid-build, 12-29 17:58 (orchestrator, answering t8217's question 1):** Neither: leave the queues and report now, with what has run and 'Left: the 1% comparison (its exact command), full Rust run, WASM, edit-work typical and big'. Those go to the landing agent, which runs them once for the whole round. Good work on the loop. Question: "Exact loop failed and now passes. CPU queues have taken about 48 minutes so far. The comparison is waiting behind 19 cores, about 55 minutes remain of 120, then full test, WASM and edit-work need claims too. If the queue exhausts the budget should I stop at the last completed check for resume, or can the run extend to finish the checks? I would extend to finish once because the code and regression are ready."

**Call made mid-build, 12-29 18:16 (orchestrator, to t8217):** Third review: trainworld/notes/T-8217-review-3.md in the main checkout. The loop fix holds. One condition too many, and it was my plan's: on unbuilt track the '|| !waypoint_built' lets a trip that shunts or turns back past a station start the count, so a clean trip later in the order can be missed. An unbuilt waypoint piece doesn't by itself make a trip 'past', so the exception isn't needed: delete waypoint_built, start the count on !trip.cost.past alone, take the clause out of docs/track-and-service.md, and say in the note what it costs (an unbuilt piece whose every trip is past searches all places, as today). One test on unbuilt track with a shunting trip first and a clean one more than 15 places later, failing first. The Exact loop test and agent_cargo.py check, then report; the 1% comparison, full run, WASM and edit-work stay with the landing.

**Call made mid-build, 12-29 19:40 (orchestrator, answering t8217's question 1):** Yes. If the queue eats your time, report with the test's state (fixture done, red or green not yet seen) and I resume you with a fresh budget; nothing is lost. Your build may claim with --first once, my word: it is the oldest of the waiting sim tasks. Question: "The first setup needed a junction fix, then Exact stops to preserve the order and distinct platforms. The shunt premise passed, and the corrected fixture has queued for 20 minutes after a previous 38 minute queue. About 35 minutes remain of 120. If another queue exhausts the budget, can you extend to finish red/green and check? I would extend to avoid leaving a failing test."

**Call made mid-build, 12-29 19:51 (orchestrator, answering t8217's question 2):** Yes: test price_vias directly in vias.rs on this fixture, same assertions on the shunting and on the clean West to Mid hop. The full click stays covered by your other cases; say in the report which ones. And write down the PlatformTwice in notes/T-8217.md with the fixture's shape and whether master refuses the same click: if a player can meet it on an Exact line, it becomes a task of its own, not part of this one. Question: "The new fixture verifies the first hop shunts across an unbuilt station and is past. Even with 21 distinct stops, committing the selected trip hits PlatformTwice on this Exact line before comparing the hops. May I test price_vias directly in vias.rs on this fixture instead of the full click, keeping the same assertions about shunting and the clean West to Mid hop? I prefer it since the rule is pricing and a mixed shunt can independently fail at commit."

**Call made mid-build, 12-29 20:07 (orchestrator, to t8217):** Finish in this order; the queue for cores is what costs you, so ask for few runs. 1. Write the production fix now (remove the unbuilt-piece exception, as trainworld/notes/T-8217-review-3.md directs), and keep the old condition behind a test-only argument or constant, so that one run of t8217_unbuilt_spur shows both: it fails with the old condition and passes with the new. Then take the old one out. 2. In the same run, answer the PlatformTwice question: the uncapped click on that fixture (Bound::Check), refused or not. Refused by the uncapped search too: it is older than this task; write the shape in notes/T-8217.md and propose a task line. Not refused: it is this task's fault, mend it. 3. Take the temporary diagnostic out, update the docs and scratch/t8217/compare.patch, run the T-8217, T-6910 and T-7618 tests together in one call, gates, report. agent_cargo.py claims cores by itself: don't claim separately. The landing keeps the 1% comparison, full Rust, WASM and edit-work.

**Call made mid-build, 12-29 21:27 (orchestrator, answering t8217's question 1):** Yes, since it is your own new test and no existing expected result changes. Write the expectation as: the capped search picks the same run, neighbours and position as the search without the limit, plus your no-shunt assertion; don't rest it on the direction alone. Show once that the old starting condition fails it, and put that in the note. The click's PlatformTwice refusal without the limit is today's behaviour: leave it, and name the scene in the report in one line. Then remove the diagnostics and temporary counters and run the via tests once. No cores within ten minutes: report Code written with the command under Left. Question: "The old condition picked run 0 nodes 6 to 7 past true at position 0. New and full both picked run 1 Mid to West 26 to 25 past false at position 40. Uncapped click also refused PlatformTwice. The test failed only on my expected direction, run 0 West to Mid. May I correct that expectation to match the observed full search run 1 Mid to West, keeping the no-shunt and exact match assertions, then remove diagnostics and run via once? I recommend yes, as the estimate for the return is 118.5 s lower."

**Recommendation: diagnosis only for this landing.** I don't see a simple change yet that is likely to bring the click down to a few seconds without making everyday hovers dearer. Keep T-8217 open.

Read against master `312c5bc9c`. Nothing changed or run. Paths below are relative to the repository root.

## Simplest model and invariant

**One estimate of the remaining round trip, always at or below the price the train can actually achieve.**

The route search already owns the rules for moving a train. The estimate can leave rules out where that saves work. It must never exclude a possible winner. Storing the last route's price cannot establish a minimum for a different waypoint placement.

Keep the existing shared tables. No second estimate, preliminary search, restart, persistent cache or new track rule.

## Why the estimate is so low

- `trainworld/sim/src/track/net/aims.rs:19–29,55–82` remembers a node and arrival side. It can reverse at every node for the change-of-ends price.
- `trainworld/sim/src/track/net/aims.rs:375–400` takes one representative track per piece, either way. It loses which track the train actually occupies and which moves connect it to the next piece.
- `trainworld/sim/src/track/net/aims.rs:266–309` allows reaching any node of the waypoint's piece. The real train must pass the chosen position on the chosen track, including on shunt legs (`trainworld/sim/src/track/net/cycle.rs:879–891,1372–1377`).
- **The estimate already carries arrival side through intermediate stops.** `trainworld/sim/src/track/net/aims.rs:281–308` combines the two departure prices with the cost of reversing. The suggestion in `trainworld/notes/T-8125.md:225–228` that it forgets the side needs narrowing. It forgets the track, and can turn illegitimately further along.
- The actual search also charges for extra stands, braking and starting, and crossover moves (`trainworld/sim/src/track/net/cycle.rs:686–694,1313–1338`). I don't know how much each contributes here.

The first experiment explains **4,122 of 7,506 missing seconds** on 227's planned slot 0. Restricting reversals raised 18,970 to 23,092 against 26,476. That still leaves 3,384 seconds unexplained (`trainworld/notes/T-8125.md:118–127`).

It also made 35's ordinary hover cost 41.1 G against 8.2 G. Answering both sides in the backward search became expensive. Both attempts to avoid that expense missed their bars (`trainworld/notes/T-8125.md:132–177`).

The second experiment left 1.4 million states on the waypoint stretch and 1.5 million elsewhere on existing track. Its isolated stretch price cannot account for the whole round trip (`trainworld/notes/T-8125.md:203–230`).

The two searches that ran out of memory have already been removed for unbuilt waypoints (`trainworld/notes/T-8125.md:3–18`). Don't count that saving again.

**On the edge:** carrying the actual incoming track could remove much of the remaining gap. It could also turn the estimate into another route search. The counts don't distinguish those possibilities.

## One worker run

1. Copy the big-save fixture from `artifacts/trainworld/scratch/t8125/count3.mjs:8–54` and `artifacts/trainworld/scratch/t8125/count.mjs:82–89,118–145` into this worker's scratch folder. Remove the old tree path, switches and removed exports.
2. Count master first. Use both planned and built slots on 227, piece 5248, and ordinary hovers on 35, 227, 89 and 226. Preserve edit results, hover answers, line hashes and trip figures.
3. In a temporary diagnostic build, record the floor, limit, placement, search kind, states settled and result for each attempt in `price_vias` and `Pass::search`. Separate repeated limits from distinct placements.
4. On the winning existing-track path, walk the existing predecessor chain. At each step record the actual price increment plus the new remaining estimate minus the old remaining estimate. Include the initial choice and final closure. Their sum must reconcile to the winning price minus its floor, allowing the existing rounding slack.
5. Group those seconds by stretch and actual move. At the largest losses inspect the cheapest continuation the existing table permits and identify its first impossible move against the real search. Distinguish an illegal reversal, wrong track or join, missed waypoint position, extra stand and other charges. Leave unexplained seconds labelled.
6. For losing placements, count where the search spends its states before exceeding the limit. A failed search has no winning path to decompose. Don't attribute its work from the winner alone.
7. Report whether the same missing fact explains both the expensive placements and the winning gap. If it doesn't, stop. If it does, describe the smallest single change and its likely effect on ordinary hovers for a separate landing.

## Readers and owners

Nothing moves or becomes shared. These are the existing owners and the readers the temporary measurement must cover.

| Owner | Readers |
|---|---|
| `SideTable::arriving` | `trainworld/sim/src/track/net/aims.rs:99`, `trainworld/sim/src/track/net/cycle.rs:940` |
| `Pass::rest` | `trainworld/sim/src/track/net/cycle.rs:1200,1234,1380` |
| `Pass::search` | `trainworld/sim/src/track/net/cycle.rs:1465,1705`, `trainworld/sim/src/track/net/propose.rs:484` |
| `price_vias` | `trainworld/sim/src/track/wasm/vias.rs:284` |

`trainworld/sim/src/track/wasm/vias.rs:398–457,500–535` owns placement order, limits, ties and the crossover alternative. Leave all four unchanged.

## Overlap

- **T-8021** shares `net/cycle.rs` and the route pricing being measured. Its plan also edits `net/propose.rs`, `net/steps.rs`, shunts and stored prices (`trainworld/notes/T-8021-plan.md:34–45`). Measure on one revision throughout. Its reported 1–5 s discrepancy cannot explain thousands of seconds.
- **T-8210** shares the cost of clicks laying crossovers. Its listed edits are in capacity and overtaking, with no direct production-file collision here (`trainworld/notes/T-8210-plan.md:36–39`). Separate its 15–17 G from routing work (`trainworld/TASKS.md:77–79`).

## Deletes

Remove every temporary counter, export and diagnostic branch before reporting. Neither rejected T-8125 design returns. No save conversion.

## What the player will see

Nothing changes in this landing. The minute-long click remains open. No new controls, strings or refusals.

Track rules R25, R53 and R27 remain unchanged (`trainworld/docs/track-rules.md:115,117,143`). Zero rows added or removed. Stops and waypoints retain the same search.

**Edit time and derived state.** No shipped work, scans, cache changes or additional state. Diagnostic records last one measurement only.

## Production files

- `trainworld/notes/T-8217.md` (new, findings and counts only)

Temporary instrumentation only in `trainworld/sim/src/track/net/cycle.rs#search` and `trainworld/sim/src/track/wasm/vias.rs#price_vias` plus a temporary measurement export. Revert all before landing.

## Done and tests

- Build the diagnostic WASM with `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`. Run the adapted scratch counter under the worker's core claim. Count instructions, never judge elapsed time.
- Master reference for planned 227 is 414.8/452.4 G (`trainworld/notes/T-8125.md:11–18`). The board's 10–40 G built figure conflicts with the earlier built bypass counts of 400/434 G (`trainworld/notes/T-8125-plan.md:5`). Verify the fixture before comparing.
- If the scene doesn't reproduce in two runs, stop and report the shape needed. Stop on any changed answer or an unreconciled price decomposition.
- Existing correctness checks for a later implementation are `t7735_the_estimate_counts_waypoints_and_is_never_too_high`, `t7727_a_waypoint_takes_a_place_it_can_build` and `t7618_a_waypoint_click_builds_what_its_hover_showed` (`trainworld/sim/src/track/wasm/vias_tests.rs:691,154,1516`). No new test for a notes-only landing.
- Done command after removing probes: `git diff --exit-code -- trainworld/sim trainworld/app`. The report must identify the missing seconds or say explicitly what remains unknown.

**Builder:** Gemini Neon, 75–90 minutes for diagnosis only. T-7735 and T-8125 landed at `trainworld/notes/landings.jsonl:1703,2139` and consumed 137 and 266 minutes respectively (`trainworld/notes/agent-tokens.jsonl:4139,4651`). A third speculative implementation doesn't fit this run.

VERDICT: simplest
