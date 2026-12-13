# T-6283 L2 diagnosis: edit_scans_real_nyc "order" row (scan_tests.rs:127)

Premise: the row fails with `LinePath { line: 1 }`. Question: does it test the deleted order path (a) or show exact mode losing its way to reorder (b)?

Master (tree base ff41283c9), step by step: line 1 is a normal line (never set exact); `order_stops(l, swapped)` set `d.hand = true`, rebuilt runs with `autofill_in` from the line's *old* runs, and committed with `allow_dup = true` (old lines.rs `order_stops`, the removed block at tree lines.rs:~100). Then undo.
Tree: scan_tests.rs:121 adds `set_line_exact(l, true)`, then :127 `set_stops(l, swapped)`, then an extra undo (:135) for the exact switch. So the row now runs a combination no master test ran on NYC: a whole-list `set_stops` on an exact line.

Evidence it is (a), not a regression:
- `set_stops` -> `set_stops_data` (lines.rs:47-61) is byte-identical to master; on an exact line it drops the old runs (:55, `old_runs = [] if d.exact`) and autofills from scratch.
- `commit_stop_edit` (lines.rs:~1064) behaves as master's did for `set_stops` (allow_dup false, stops given); `first_blocked` only lost the unused hop index. platforms.rs, runs.rs (bar a comment) and edits.rs are untouched by the diff.
- At the base, `line_hand` was read only by the save writer (encode.rs:391), `touched.rs:103` and the `line_hand` getter: nothing in routing or commit read it. Removing it cannot change whether an exact line routes.
- Exact mode's real reorder is not `set_stops`: ExactStops.tsx has no drag; it reorders by removing a visit (`dropExactStop`) and adding one after a row (`addExactStopAfter`, platforms.rs:394, which passes `allow_dup = true`). Both are untouched.
- So the same `set_stops` call on an exact line 1 would fail identically on master. Likely cause (not run): a fresh autofill of 49 stops with no old sides/places, under exact's new-duplicate check (`new_dup_refused`, runs.rs:270) or a route that needs a reversal. That is existing exact `set_stops` behaviour, not L2's.

Which: (a). The "set exact first" step came from plan 3's line 268, written when exact lines still kept `order_stops`; mid-build call 2 removed that, so the premise is stale.

Next change (not a rerun): in scan_tests.rs drop the `set_line_exact(l, true)` at :121 and the extra `assert_eq!(a.undo(), 0)` at :135; keep `set_stops(l, &order)` on the normal line, which in L2 still keeps the given order (T-5684) and is the edit the "order" phase now measures. If a scan count passes its budget row, reset it by the file's own max(2n, n+10) rule and name it in the landing report. L3 (re-order on every stop edit) must revisit :128 (`line_stops == order`), since a normal line will no longer keep a swapped order.
