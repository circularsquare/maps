# T-6342 diagnosis: t5348 picks slot 0 bounded, slot 3 unbounded (line 1)

Read-only, 12-12, tree t6342. One run of the test with a backtrace; no code changed.

**What the failed run assumed:** a slot's router seconds (`cost_s`) are never more than its `line_cycle_cost` plus the stops' tie sum (1.56 s a stop), so a slot cut at `slot_bound` can't be the winner (plan "L1", from T-6123-check).

**What the code and the run show (pruning, not ordering):**
- Backtrace: `platform_reach` -> `can_platform_stop` -> `platform_stop` -> `plan_click` step 4 (platforms.rs:1164-1167, `all = end_exts + run_inserts`). So exact=true, and L2 is line 1. The 8 slots for a station X are: 0 `[A,C,X],[X,C,A]`, 1 `[X,A,C],[C,A,X]`, 2-4 X put into run 0 (end, middle, start), 5-7 X put into run 1. Slot 3 is `[A,X,C],[C,A]`.
- `beats_choice` (:578-592): slot 0 counts as appended (run 0 now ends at X), slot 3 does not, so slot 3 can only beat slot 0 on cost. Slot 0 is first in index order, so for the unbounded loop to end on 3, slot 3 must be more than 0.001 s cheaper than the best seen when it was tried (and that best costs no more than slot 0). The other way (3 tying slot 1 and winning on spread) would leave slot 1 as the bounded pick, not 0.
- Every slot except 3 and 6 moves a line end, so with `auto_xo` on its limit is infinite (:681): those slots cost the same in both modes. If slot 3 had been priced with its unbounded cost, it would have beaten the chain that slot 0 sits in, whatever the order. For the bounded loop to end on 0, slot 3 must have gone through the `_ if cut => skip` arm (:706).
- E34's excuse (:636) didn't print, so the unbounded slot 3 routed on existing track (`Some`, no new crossover). E34 doesn't cover this, and it isn't a tie-order problem. A slot whose line cost beat the best got cut, so `slot_bound` isn't admissible here: router `cost_s` minus `line_cycle_cost` is bigger than the stops' tie sum.
- Station: not B. B's slot 3 is the shortest slot by length (1460 m), so it is priced first and never bounded. It is D or E (lengths: 2 and 7 at 1590, then 0, 3 and 6 at 1720), where slot 3 is priced after 2, 7 and 0.
- Likely source (unproven): slot 3 runs A -> past C -> turns at E -> D -> C. The router charges the reversal at E (a `bare` `change_ends(false)`: it isn't fresh from a run end, and C is a stop node), but `cycle_cost` files that reversal as the open end's own turn (`open_end_turns`, cycle.rs:1212, "already paid in terminus_s") and charges nothing. A whole turnaround is far more than the 7.8 s of slack for 5 stops.

**Who is right:** the test. The code follows the plan, but the plan's bound formula is wrong whenever the router and `cycle_cost` price a reversal differently.

**What the worker changes next:**
1. In the `Bound::Check` assert (:643), add `cuts` and both picks' costs to the message (keep this). Then, as a temporary print for one run: for a cut slot, route it again with no bound and print `cost_s`, `line_cycle_cost` and `ub`. Confirm that the gap is the E reversal.
2. PLAN CHANGE: the bound has to allow for every way the router prices above the line. Two options. (a) If the gap is only the open-end reversal: `slot_bound` adds one `change_ends(false)` for each open run end (2 for an open line, 0 for a loop). Pruning gets a little looser and the speedup stays. (b) Make `cycle_cost` and the router price that reversal the same way. That moves D4 prices and line figures, so it is a separate task with an NYC figure diff. Recommend (a) now, with (b) filed. Don't loosen the E34 check: this slot laid no crossover.
3. Run t5348 again, then the full suite. Check that the Belgrade probe's speedup holds with the wider slack.
