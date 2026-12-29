# Hovering with the track tool lists only the touched lines

**Call made mid-build, 12-29 14:07 (orchestrator, to t8326):** Neon's review of your code is PASS. Finish it now: the parity tests, agent_cargo.py test --full, gates, WASM, and both hover instruction counts (edit-work.mjs --saves typical, then big). Report the counts before and after in one table, and 'Fate: done' or what is left.

**Call made mid-build, 12-29 15:24 (orchestrator, answering t8326's question 1):** Yes: once held saves is finished, use agent-tree.mjs rebase t8326; its WIP commit in your own tree is the normal way and not the commit your brief means. Then build the WASM and do the typical count only; leave the big one to the landing if less than 20 minutes remain. If the rebase stops on a conflict in a file you didn't write, back out and report without the counts. After a clean rebase the full Rust run isn't repeated by you: the landing does it. Question: "edit-work typical stopped before counting because t8326 branched from an older sim than master. It requires node trainworld/checks/agent-tree.mjs rebase t8326 and rebuilding WASM. This helper commits dirty work as WIP, conflicting with leave uncommitted. Do you authorize that helper or defer counts to landing? I recommend the helper after held saves finishes if time permits. Full Rust including parity and gates passed, track WASM built. About 45 minutes remain after long core queues."

## Simplest model

Use the old line already stored for undo. No second record of its stops, no prediction of which lines will change, no new cache.

## Who needs the stops

- `Frozen::capture` lists every live rail line’s stations before the edit. `diff_impact` lists them afterwards only for the affected pool. Only `LostStop` needs this comparison. It also suppresses `Rerouted` (`trainworld/sim/src/track/world/impact.rs:59-82,609-634`).
- Real edits keep the notices (`trainworld/sim/src/track/world/history.rs:727-733,1434-1436`).
- Drawing hover needs the proposed track, price and errors. `trial_light`, `trial_cost`, `keep_trial` and `trial_check` discard the notices (`trainworld/sim/src/track/world/history.rs:343-352,384-389,465-475,489-494`).
- **Delete hover needs them.** It calls `removal_report`, which reads `LostStop` (`trainworld/checks/lib/edit-steps.mjs:305-330`, `trainworld/sim/src/track/wasm/links.rs:806-840`). Do not skip all trials.
- One-way previews read impact rows for broken lines and moved stops (`trainworld/sim/src/track/wasm/oneway.rs:81-82,249-281`).

## Which lines

`op_lines` knows train and timetable edits, including batches. It returns `None` for track, station and route edits (`trainworld/sim/src/track/world/ops.rs:20-30`).

`op_info` knows explicitly edited lines beforehand. The full pool comes after applying the edit (`trainworld/sim/src/track/world/impact.rs:281-298,339-365,439-450`). The settle scope comes later still, from changed services and shared capacity (`trainworld/sim/src/track/world/history.rs:1726-1729`). Neither bounds a track hover beforehand.

## Smallest change

Remove `Frozen.stops` and its eager collection. Pass the existing inverse to `diff_impact` (`trainworld/sim/src/track/world/reroute.rs:270-297`).

For each pool line, compare its original `RestoreLine` data with its current runs. With nested batches, the last restoration in undo order gives the original data (`trainworld/sim/src/track/world/ops.rs:222-223,816-823,1066-1071`). Without a line write, skip the stop comparison. Keep the other notices unchanged.

The check (T-8326-check.md) followed every writer: line stops change only through `write_line_with_service`, whose two production callers always record a `RestoreLine`. So no fallback. Build the map from line to old data out of the inverse once, before the loop over the pool.

T-8273 fits unchanged. Its two direction bits replace the station union on both sides of the same comparison (`trainworld/notes/T-8273-plan.md:7-9,35-39`).

## Production files
- `trainworld/sim/src/track/world/impact.rs`
- `trainworld/sim/src/track/world/reroute.rs`

## Check

Run `t5496_removal_report_parity` (`trainworld/sim/src/track/world/impact_tests.rs:378-458`).

Run `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5496`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`. Line numbers above are from the tree of T-8252: start once it is on master. Budget row: edit speed. No changelog line.

Run `node trainworld/checks/edit-work.mjs <tree> --saves typical`, then repeat with `--saves big`. T-8252 raised the big save's hover steps by up to 13% (open 21.2M to 23.9M instructions, extend and drag 9%); against master with T-8252, expect them to fall by as much, and no step to rise. I did not run the checks in this read-only review.

VERDICT: PASS on the simpler model, subject to verifying inverse coverage.
