# T-6283 diagnosis 2: the three failing test runs (12-12, read-only)

Sources: the worker's logs codex-1/-2/codex.jsonl in artifacts/trainworld/codex/agents/t6283-20261212-115426 (tool calls and
outputs), `git diff` of .tw-trees/t6283, master's runs.rs `sync_stops` and world/impact.rs. Nothing was run.

## 1. The runs were not three tries at one fix
- Run 1 (17:05, unfixed code, one-track one-way teardrop): exact, loop_clicks and passed_add failed. Premise: S1 (a click
  moves an earlier stop to the other run). The failures were the tests' own lap and exact-visit counts (diagnosis 1).
- Run 2 (17:22, unfixed code, corrected tests plus the two-track island shape): two expected failures, the premise
  reproduced. through_islands: `assertion failed: kept`, trace `11: place 2 -> Some(3)`, stops [6,7,12,11,10]
  (L3 slotted before L1, no stop changed run: S2). loop_clicks: Sort stops gave `left: [6,7,10,8,9] right: [6,7,9,8,10]`.
- Run 3 (17:38, the fix): premise "a click only appends (click_slot) and stop edits keep interior runs (keep_split), so
  click order holds and the loop runs once". loop_clicks, exact and passed_add now pass, so Sort stops is fixed.
  through_islands still fails. Its panic text is not in the log: agent_cargo prints only test names and the worker was
  stopped before it read `sim/target/agent-test.log` in its tree (that trace is already on disk; it needs no rerun).
  The test was not edited between runs 2 and 3.

## 2. Which kind of failure
Not a test asking more than the plan: its checks (earlier stops keep their places, only old ends may change run,
stops == click order, each directed loop part once) are the mid-build call and the 12-12 continuation note word for word.
Most likely incomplete, in the plan's own model: the slot can no longer move, but the plan re-decides a stop that was
the end before the click (R50/E23, "new stops and former ends"). At the L3 click that stop is L1. On a two-track loop
both ways round cost the same, so E23 is a tie and can serve L1 on the return only. `sync_stops` then keeps L1 at its
place unless `simple_asymmetric` holds, which drops it from `stops`. So the trace has to say which. The other candidate
is a refused click (toggle_stop non-zero): the build also removed the prepend slot, the [new, a] pair, front
end-extension, balloon stem growth (T-3122), the reversed circle lap (T-3840) and shift-click's one-way pricing in
`one_way_stop` (a shift-click on a new station is now a plain add, against R49/T-3711). That goes past the plan and will
likely fail full-suite tests (t5686_shift_click_fresh_matches_add_then_one_way, the T-3122/T-3840 ones).

## 3. What changes next (no identical rerun)
- Read run 3's trace lines in the tree's agent-test.log (`stops [6, 7, 11`, `place`, `panicked`).
- If L1 changes run or place at the L3 click: in `autofill_in`, an old end that becomes interior keeps run 0 at its place
  (put in `kept` for run 0); R50/E23 only decide whether run 1 also stops there. This edits the R50 and E23 rows, so
  add one line to the plan first, as a second mid-build call. Her words already settle it ("the order clicked is the
  order kept"), so it needs no new ask.
- Either way: put the `one_way_stop` (None, None) branch back as it was (keeping click_slot), and drop the T-3122/T-3840
  removals unless the plan names them. Then one filtered t6283 run, then `--full`.

Next: read run 3's through_islands trace in the t6283 tree's sim/target/agent-test.log, then revise the plan's ex-end rule or restore the removed click paths to match.
