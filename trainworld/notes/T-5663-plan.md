# T-5663 plan: route writers pass the return, no put-back (read-only, 2026-12-08)

Master dfa8c2a71 (T-5660 landed). Nothing built or run. Lines are master's.

## 1. What is done, what is left
- **Done by T-5660.** The clear rule is gone: `set_line` stores `d.back` as given (net/edit.rs:394-398). `Op::Back`, `set_back`, `last_back`, `push_line_keeping_back` and every `same_back` compare are gone (rg finds none). Every writer sets `back` itself. The writers that route through T-5659's writer already pass its return: crossovers.rs:1909, :2393, :2401, :2479; turns.rs:293; passing.rs:471; load.rs:610; saves.rs:77; impact.rs:309; platforms.rs:482.
- **"Pass the writer's return instead of None" can't be done in this task.** The writers that set None route stop to stop, not through `CycleInput::apply_runs`, so there is no return from the writer to pass. On a simple line, None today means "runs its partner run back, worked out on read" (`back_to_keep` itself returns None where the partner lookup works, perdir.rs:1100). Moving those writers onto the writer is T-5661 (open lines), T-5667 (loops) and T-5670 (waypoints, platform moves, `fallback_route`).
- **The only put-back after an edit** is world/impact.rs:275, `line_back.or_else(back_to_keep)` in `rederive_ops` for Edited and Kept lines, plus its triggers `unkept` and `partner_brk` (impact.rs:227-231). It can go only once every writer stores a return, which is T-5671's job ("the after-edit backstop ... becomes a check"). `keep_backs` at load (perdir.rs:1152, load.rs:50) belongs to T-5662.
- **The test-build check** ("changed the route but kept the old return") would compare values to guess intent. That is the trap T-5660 design 2 §1 removed: `turned_ops`, `lines_renamed`, `via_ops`, the onetrack settle and `undo_worse` keep the return on purpose while runs or vias change. The check worth having looks at state ("the stored return still runs and joins run 0"), and that is T-5664's `check_line`.
- **What is really left:** three comments that still describe the pair writes: world/ops.rs:89 ("re-pushes the kept return ... Op::Line drops it"), ops.rs:934-935 ("restore line_back after Op::Line (which clears it)"), net/validate.rs:345 (names `TrackWorld::back_ops`, which no longer exists).
- **Proposal:** close T-5663 into T-5664 as one landing. Its writer line is already in T-5661, T-5667 and T-5670, its put-back line in T-5671, and its check becomes T-5664's state check.

## 2. The rule after this landing
`line_back[l]` is the `back` of the last record written for `l`, and nothing else changes it apart from `keep_backs` at load. `check_line` judges a stored return as it is stored: a return that no longer runs, misses its stops, is on track closed to the line, or doesn't join run 0 makes the line broken. Nothing filters it out on read and quietly works out another one. None still means "partner run back, worked out on read" until T-5669.

## 3. Census by search (production; rg `line_back`, `.back =`, `back:`, `apply_runs`, `on_track(`, `kept_back(`, `check_route_back(`)
| file:line | what it does | change |
|---|---|---|
| net/edit.rs:395 | `set_line` stores `d.back` | none |
| perdir.rs:1155 `keep_backs` | load fill | none (T-5662) |
| world/impact.rs:275-287 | after-edit put-back via `back_to_keep` | none (T-5671) |
| impact.rs:309; crossovers.rs:2393, :2401, :2479, :1909; turns.rs:293; passing.rs:471; load.rs:610; saves.rs:77 | writer return (`apply_runs` / `on_track`) | none |
| platforms.rs:482 `settle_routed` | writer return, or None when not kept | none |
| lines.rs:104, :148, :870, :905; vias.rs:163; platforms.rs:428, :523, :588, :602; links.rs:1328; load.rs:585, :618; saves.rs:53, :86; decode.rs:1948; crossovers.rs:2390, :2449 | stop-to-stop route or path cut, None | none (T-5661 / T-5667 / T-5670) |
| lines.rs:86 (`set_stops` pin pass), :192 (`set_line_exact`) | `kept_back(id).cloned()` | read `line_back` as stored (:86 can drop the line, `ld` already holds it) |
| copy.rs:372 paste | maps `src.kept_back(l)` | `src.line_back` as stored |
| perdir.rs:1162 `back_run` | `kept_back`, else worked out | stored return if Some, else as now |
| validate.rs:322 `check_line` | `check_route_back(.., kept_back(l))` | `check_route_with(.., line_back.as_ref())` |
| validate.rs:377, :383, :398; impact.rs:186, :190, :195; onetrack.rs:257, :298; paths.rs:500; vias.rs:305 via `check_route_mendable` | three names for one check | one `check_route_with(l, stops, path, once, back, rules, picks)`; back None = worked out |
| join.rs:290, links.rs:1315, draw.rs:264, stations.rs:997, legacy.rs:485, ops.rs:958 split, reroute.rs:280/314, wasm/mend.rs `undo_worse` | carry the return onto renamed pieces, or as read | none |
| bin/lanes_parity.rs:350 | counts `kept_back` | `line_back` plus `check_line` ok |

## 4. Still guessed or patched, and the combined landing
- Still patched after this: `kept_back` quietly drops a stale stored return and works one out (validate.rs:347); `rederive_ops` puts back `back_to_keep`; `keep_backs` at load; the return worked out on read for None. Only the first is in reach now, and it is T-5664's whole job.
- T-5664 is not much bigger than T-5663's leftover: fold `kept_back_runs` and `kept_back_stops` (path valid, steps on, open to the line, stops match) into `check_route_with`'s return branch next to `runs_join`. Delete `kept_back`, `kept_back_runs`, `kept_back_stops`, `check_route_back` and `check_route`, about -40 lines. One landing, about 80 minutes.
- Behaviour change: a line whose stored return a track edit breaks becomes Broken, and `rederive_ops` routes it again through the cycle router (impact.rs:293) or `fallback_route`. Today it falls back quietly to the partner run back. Some routes may move: F (NYC figure diff) at landing. An edited line (no track or station change) left with a stale return now gets the edit refused (history.rs:1126-1142). After T-5660 no writer should leave one, and the tests will show it if one does.
- Order: T-5664 has no dependency it lacks. 72-5's "needs 72-3a backstop" is met by impact.rs:275, and a None return still passes, so it doesn't need 72-4b either.

## 5. Files, minutes, money, tests
- Files: net/validate.rs, perdir.rs, world/impact.rs, world/ops.rs (comments), wasm/onetrack.rs, wasm/lines.rs, wasm/copy.rs, net/paths.rs, wasm/vias.rs (only if `check_route_mendable` changes), bin/lanes_parity.rs. Tests: lanes_tests.rs:367-403, legacy_merge_tests.rs:124, 129, 266, 272, exact_tests.rs:2038, the 2 test calls of `check_route`/`check_route_with` (plats_tests, tests/route_tests).
- Minutes: about 80 (the plan's 72-5 figure is 75, plus 5 for the comments).
- Money: no write changes, so the edit-time pricing stays the same. `TrackApi::run` / `apply_paid` / `trains_to_buy` (edits.rs:43, money.rs:645) buy for the final state, and a line now broken by a stale return builds no service (service/build.rs:308) and is routed again in the same edit at no charge (after-edit ops). `same_service` (net.rs:650) blanks `back`, so rates don't reset. `follows` (impact.rs:145) blanks `back`. The crossover offer, detour `saved_s`, paste and bus charges don't read the return.
- Tests: G (`agent_cargo.py check`, `test`, `deletes.mjs` on the T-5664 note, which needs its own `## Deletes` block, `line-limit.mjs`) and S (`t5531_real_saves_hold_invariants`: 0 lines newly stopped on NYC and Tallinn). Must still pass: `t3954_partner_is_reverse`, `t5197_split_and_anchor_preserve_line_back`, impact_tests `t5417_*`, vias_tests `t5660_return_via_drops_stale_kept_return`. lanes_tests :396-401 changes meaning: a sketched stale return now leaves the line broken (assert `line_broken`); unsketch restores it. Try T-5619's switched-off tests once.
- Open: whether `check_route_mendable` keeps its `back_run_with` escape (vias.rs:305). Keep it, since it judges a route that isn't stored yet.
