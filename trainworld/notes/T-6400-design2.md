# T-6400 design round 2: which lines the load relays

Read-only round, 12-13, after the step-1 gate fired (report r-64a46e9a, tree note notes/T-6400.md). Nothing run.

## 1. Why line 105 is not in the list
The Korea day-1737 save is from before stored runs (no `LRS1`) and holds no return for line 105. A partner return
(the outward path run back) is put in early in the load, by `migrate_runs` (save/migrate_runs.rs, `partner_offer`)
or `keep_backs` (perdir.rs). The fill in world/load.rs `reload_with` then judges it: `kept` is false (route check
plus gap check fails). The writer's existing-track cycle takes another outward path, so the fill falls to
`else if stops_closed(stops) || d.runs == *runs { continue }` and writes nothing. The plan pushed `load_routed` only
at the fill's `set_line`, so a line the fill rejected but did not write was missed. Line 105 then passes the strict
check, so the mend never sees it either.

## 2. The rule
**Invariant: a two-way rail line keeps its return through a load only if, at the fill, that return passes the route
and gap checks; every other two-way rail line the mend did not lay is laid again at the end of the load by the
edit's writer.** In code: push the line into `load_routed` right after `if kept { continue; }`, before any write,
instead of at `set_line`. One site, same as the plan, and it covers all three ways a line gets there: no return
(fill writes), a partner return that fails (line 105), a saved return that fails.

Precedence (player act > existing rails staying put): a return that passes route and gap is never relayed, whether
the save held it or a partner lookup rebuilt it (a passing partner return is the way the old build ran the line, so
rule 2 keeps it). A return that fails today's checks cannot stay put by today's rules anyway. The worker's widening
(every partner return from migration and `keep_backs`) is broader than needed: it would also relay passing partner
returns, moving routes that rule 2 says stay, on every pre-`LRS1` save. Do not take it. Pinned stops: the edit's
writer keeps them as an edit does; the new test asserts relayed lines' pins are unchanged (`pins()` in mend.rs).

Risk to watch: the fill runs on every load. On a current save every running line's return should pass, so
`load_routed` must be empty there. Add that assert to the new test's line 1 side (built by today's game) and print
the count on NYC in the Step 1 redo: if NYC's list is not empty, stop and report the lines.

## 3. Files and estimate
Unchanged from notes/T-6400-plan.md except the push site: world/load.rs `reload_with` (push after `kept`, `load`
only), world.rs `TrackWorld::load_routed`, wasm/mend.rs (`mend_one` trials, `undo_worse` list, `relay_load_lines`),
wasm/saves.rs `load`, mend_tests.rs (new test, `t6332_korea_old_lines`), the docs lines and DECISIONS entry as
planned. Doc wording: "a line whose return fails at the load's fill is laid again once the load is done". The tree
already confirmed line 105's candidates are turns-only (pieces 3182 and 36, 18,293 s), so step 1's second stop does
not fire. Estimate holds: about 60-75 min for Astra on its same tree (resume t6400), Step 1 redo about 5 min.

## 4. Close or narrow
Not needed: the rule is one site and one sentence. Drop the worker's "Ask Anita" line: this is a call under the
plan's existing ack, not a new question. Not covered (out of scope, no change): `settle_lines`'s off-path
`on_track` write during load, which T-6400 does not touch.

VERDICT: proceed with the narrowed push site (after the fill's `kept` test); reject the partner-return widening
