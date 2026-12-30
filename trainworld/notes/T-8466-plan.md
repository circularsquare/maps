# T-8466: a player's Korea save crashes when it opens

**Call made mid-build, 12-30 15:10 (orchestrator, to t8466):** Neon's review, one finding, I read it in the code and it is real: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8466-T-8466-code-written-20261230150528591455-neon.md. wasm/schedule.rs: line_stop_times offers a time box for return stops the loop doesn't store, and set_stop_time then reads line_circuit.arriving(r, stop) out of range (line 542). Mend: both use one shared check that the stop is stored in that direction (one helper, with your arrival_stop rule if it fits): line_stop_times leaves such stops out, set_stop_time refuses. Check in SchedulePanel.tsx that a row without a time shows normally. Extend your case in t8314_repeat_and_one_way: the loop in Exact lists no return times, and set_stop_time on return stop 1 refuses without a panic. The return visit keeps the normal stop time, as T-8314's plan says. Every other reader was checked and is safe. No change to loading or repair. The tree is rebased onto 6a7f69058 and its gates pass: don't rebase. Then, with progress lines: the T-8314 filters, the Rust compile check, gates, the tree's WASM, typecheck if app/ changes, and trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save (artifacts/trainworld/held-saves) opening on this tree's WASM with master's rows: say how many lines run and how many are stopped, against the 12-30 08:54 WASM if that can be had cheaply, else against the held-saves reference. No full suite and no other held saves, the landing runs those. Everything else waits on this tree. Then report ready to land, with Fate.

**Call made mid-build, 12-30 15:15 (orchestrator, to t8466):** Your runs go before everyone else's on the cores: pass --first on your test and check claims from now on, on the orchestrator's word. If your waiting claim can't change, leave it, it is next in line.

**Call made mid-build, 12-30 15:15 (orchestrator, to t8466):** From the orchestrator: T-8466 goes before everything on the cores. Your Rust test, WASM and save runs may claim with --first, on their word. If your build is still waiting for cores, stop that waiting command and start it again with --first (and --min 2).

**Call made mid-build, 12-30 15:16 (orchestrator, answering t8466's question 1):** Correction: agent_cargo.py has no --first. Ignore that part, don't restart anything, just run your commands as usual: I am claiming cores for your whole session, and your builds start inside that claim by themselves. Question: "agent_cargo.py claim hardcodes --min 2 and exposes no --first argument for test, check or wasm. Test t8314 is already queued. I recommend leaving it queued and running the standard wrapper as required unless you can prioritize rust-t8466 from outside. May I proceed that way? The Korea probe can use a priority claim."

**Call made mid-build, 12-30 15:17 (orchestrator, to t8466):** Yes: leave the wrapper as it is and keep your place in the queue. Use the priority claim for the Korea save only.

**What happens.** `trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save` (in artifacts/trainworld/held-saves) stops
the sim on load with an index out of range in `build_run`. It did so twice on 7e514953a; the WASM of 12-30 08:54 opens it.

**Likely cause, not proven.** T-8314 (218241a4a) reads the stop time as `c.exact[r][i].stop_s` (service/build.rs:107).
`exact[r]` can be shorter than the stops or empty: `append_layers` in net/cycle.rs already reads it with `.get(i)`.

**First step.** Find which list is short on this save, for which line and direction, and why, and say so in the report.
If the list ought to be full there, mend what leaves it short. If empty is allowed, go on with the rule.

**Rule.** A stop's own time is read in one place, which answers "none" when that direction has no stop list. No reader
indexes `exact[r]` by a stop's number on its own. Look for the other readers T-8314 added and give them the same call.

**Test.** One case added to an existing T-8314 test, with the kind of line found in the first step, which fails without the fix.
Then the Korea save opens on this tree's WASM with no stopped lines, and as many as before.

**Not in it.** No new standing check, no change to stop times themselves. No strings. Changelog: none (never live).

## Production files

- `trainworld/sim/src/track/service/build.rs#build_run`
- `trainworld/sim/src/track/net/cycle.rs#CycleRuns`
