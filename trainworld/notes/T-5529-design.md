I couldn't save the design to a file: the Write tool is turned off in this session, and this round was read-only anyway. Please save the text between the lines as `trainworld/notes/T-5529-design.md`. I only read code; nothing was run, so the failure numbers below come from the worker's own run.

---

# T-5529 design round: lines[2] (`[p, n]`) in t3662

From reading the code: tree t5529 against master. Paths are under `trainworld/sim/src/track/`.

## 1. Did the worker's change cause it? No. The strict test only now reaches an older fault.
- The tree's `affected_lines` (`world/impact.rs:199-275`) is the same as master's. Only the three `resplit_routed` calls changed (`impact.rs:303`, `:351`; `load.rs:146`).
- `[p, n]` has no middle stop, so `resplit` returns None at `runs.rs:702-703`. `resplit_routed` then returns at `:721`, before the new gate. Master does the same.
- So the line is not stale. It is still valid and not off its path, so the most it gets is `Why::Settle`, which keeps its path.
- The gate (`runs.rs:727-737`) only refuses a candidate that reverses more often than the stored cycle, with both counted on the same track. If this line were ever re-split, master would accept that worse candidate. So the change can't make lines[2] worse.
- Master never reached lines[2]:
  - Its old assert (`master wasm/tracksel_tests.rs:75`) only checks `line_broken == check_line().is_err()`.
  - The worker's strict step-1 run on master panicked on lines[1] (right hand) first.
- Why the count flips:
  - `end_turns_on` (`net/validate.rs:626-627`) lets a `turnless` run end lend its turnaround to the shunt at the junction past N.
  - Once N's leg is two-way, N's platform can turn a train. `turnless(n)` (`validate.rs:534-547`) becomes false, and the same shunt now counts as a partway reversal.
  - The line's path didn't change; only the track under it did.

## 2. What should hold for lines[2]: R32, so the assert is wrong
- R32: lines an edit did not touch keep their stored cycle. In the precedence list, "other lines' routes stay put" (2) is above "the cheapest automatic choice" (3).
- lines[2] was not edited, broken, re-split or moved off its path, so it keeps its detour past N.
- The assert compares `was`, counted on the old track, with `now`, counted on the new track. The count changes even though the line hasn't.
- The rule T-5529 adds, and the gate that enforces it, compare two cycles on the current track ("no more often than the cycle it has now"). The test should measure the same way.

## 3. Simplest change: test only, `wasm/tracksel_tests.rs` `t3662_one_kerbside_piece_switched`
- Before the switch, keep each line's cycle rather than a count: `line_runs(l).clone()`, `line_path(l).to_vec()`, `back_path(l).unwrap_or_default()`.
- After the switch, work out `was = net.runs_partway_reversals(&old_runs, [&old_path, &old_back], net.line_balloon(l))` on the new track. Leave `now` as it is and assert `now <= was`.
- That is the gate's own comparison, so the test checks the same rule the code enforces:
  - lines[1] on master still fails (2 against 0).
  - lines[2] is compared with its own unchanged cycle, so it passes.
- Keep the assert that no run stops at both N and S.
- No production change is needed beyond the worker's.
- The left-hand pass (`right_hand = false`), the case this task is named for, has never run with the strict asserts. Both hands must pass before landing.
- lines[2] is not a separate fault, so there's no split. One optional follow-up, which would be her call:
  - Today, when a way change lets a line's end stop turn trains, the line still turns at its old place (R32 keeps the detour).
  - Changing that means the Bridged reroute (`impact.rs:246-265`, which moves a valid line onto a cycle at least 1 s faster) would also run after way changes.
  - That changes how lines route, so it needs an ack from her.
- Side gap for the code health review: Bridged has no row in `docs/track-rules.md`, so it is an exception to R32 that isn't written down.

## 4. Rule number: E20
- E17 and E18 belong to T-5866 (master `track-rules.md:102-103`). E19 belongs to T-5878 (tree t5878 `track-rules.md:145`). No plan, note or tree uses E20.
- The worker's pending row in `notes/T-5529.md` changes from E19 to E20, and so do the plan's mentions of E19.

## Simplicity
- The gate is a backstop on a derived split. Storing the split once would undo E11 as T-5674 applied it: in the P-N-Q case, N goes back into both runs once it serves both ways.
- The gate reuses the measure `route_on_track` already applies to platform edits (`wasm/platforms.rs:442`), so it adds no new measure. A simpler redo isn't needed.

VERDICT: PASS: the worker's `resplit_routed` gate stands. lines[2] fails because the test compares counts taken on two different tracks, and the fix belongs in the test.

next: resume worker with "count each line's pre-switch runs, path and return on the post-switch track as `was` (the gate's own measure), rerun t3662 for both hands, renumber the new row to E20, then finish the plan's remaining steps."
