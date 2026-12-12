# T-6253 diagnosis: line 93's I1 break on the Korea load (read only, 12-12)

1. **Premise.** The six inherited LinePath failures came only from refused-split rollbacks leaving returning ends at (0, 0), so restoring the snapshot side lets the 430-station edit land and breaks no line that ran on master.

2. **Most likely cause: an older check mismatch the new load route reaches, not the fix.**
- The snapshot side is only temporary. `derive_with` re-derives every node at a touched piece's ends (net/derive.rs:125-151), and `derive_node` rewrites every end's side and rank from bearings (derive.rs:330-347). A `ports_before` value outlives a derive only on refusal paths that take the touch without deriving (world/reroute.rs:14-20, passing.rs:207-211). There it is exact: only `set_edge` and `derive_node` write `node_ports` (edit.rs:280-281, derive.rs:349), so the window-start copy is the last derive's output. Mend's trials (sketch/unsketch, world/history.rs:414-486) all derive.
- 430 s against 1373 s means the 430-station edit now lands (master spent about 900 s falling back to one station at a time). Its acceptance check (passing.rs:447-462) runs inside the lenient window. There `check_line` skips the run join (validate.rs:426, `!self.cycle_lenient`) and the per-edit invariant check is off (invariants_tests.rs:28). So different passing tracks now stand around node 7189 than on master, and nothing during that step checks a wrap.
- At drop, I1 checks only lines with `line_broken` false (invariants.rs:146-152). Every later load step ends in a full reload that sets `line_broken = check_line(l).is_err()` strictly (world/load.rs:36-38, derive.rs:287-290). So strict `check_line(93)` most likely passes while `line_breaks`' `runs_gap` fails, which is two rules for one question. Where the two differ: `check_route_with` (net/validate.rs) checks the run-0/run-1 join only for open, non-once lines (validate.rs:411, 426), and a Circle only by `closes_on_track` (validate.rs:405). `runs_gap` (invariants.rs:136-143, 191) treats every line whose `runs[0]` is not `exact_closed` as one run0+run1 cycle and judges each wrap by `steps_on`. `mend_old_cycles` (wasm/mend.rs:63-70) catches a closed-stops line whose lap doesn't close only when `mend_loops` (level < LOOPS_LEVEL).
- Master mended 93, so its strict check failed there and `mend_one` then demanded `runs_join` (mend.rs:129). Here it likely never failed `check_line`, so it was never mended.
- Less likely: a stale `line_broken` flag (a step after the last full reload changed 93 or 7189 without re-flagging). Least likely: the fix itself, which would need a refusal at 7189 whose window did not start from a derive.

3. **Observation that settles it** (one Korea load in the tree, about 8 min). At the end of `load_timed`, before the world drops, print the following:
- for line 93: `stops_closed`, `exact_closed(runs[0])`, `one_way`, `balloon`, `runs_once`, `check_line(93)`, `line_broken[93]`, `runs_join(path, back)`, and whether it is in `load_mended()` or the stopped list;
- for node 7189: `node_ports` beside a fresh `derive_node` of it, and `turn_end(7189)`;
- one eprintln in `set_edge`'s `kept` when `node == 7189` takes the `ports_before` branch, with the progress step.

Then call `allow_invariant_breaks()` so the same run also prints step timings and the broken list (stop rule c's data).
- Ports differ from the fresh derive: a no-derive path left stale sides, and if the eprintln fired, it is the fix.
- Ports match and `check_line` is Ok: rule mismatch (older bug).
- Ports match, `check_line` is Err and the flag is false: stale flag (older bug).

4. **Next.** The probe above, not a retry. If it clears the fix, T-6253 can land on its own evidence (the full suite plus the six lines fixed), with a separate task: one owner for "the cycle closes". `check_route_with` should judge the join by the same `runs_gap` I1 uses, so `check_line` can't pass a line that I1 fails. Its first case is line 93. If the probe implicates the fix, change plan 2: restore from `ports_before` only on the refusal path (apply_raw's rollback in world/ops.rs), not in every `set_edge`.
