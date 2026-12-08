# T-5545 plan: an open line's end is one stop (read-only, 2026-12-08)

Master 01c91180f (T-5661, T-5662, T-5667, T-5695 A, T-5773, T-5787, T-5788 landed). T-5668 (tree t5668) and T-5790 (tree t5790) are
being built. Nothing built or run; .tw-trees not opened. Paths under sim/src/track/. Advisor not called. Places that assume a T-5668
or T-5790 outcome are marked [A1], [A2] and checked in section 6.

## 1. The rule after this landing, and the simplest model
**Not fixed by tonight's landings.** T-5667's own run tried every switched-off test (notes/T-5667.md:9-13): T-5545's still fail, as
after T-5661 (notes/T-5661.md:57, 0 of 8). T-5788 changed only the balloon's first stop; T-5662, T-5773, T-5787 touch no stop record.
**Cause, from the code.** An open line's shared end is stored twice: run 0's last stop and run 1's first (and run 1's last with run
0's first). Nothing keeps the two equal. (a) Removals promote two mid-stop records to the new end: `drop_station` (runs.rs:213-229,
via `removal_runs`, lines.rs:1306, for take_stop and drop_stop) and `remove_at` (runs.rs:181-210, remove_exact_stop and Off clicks)
leave B's run-0 copy on its eastbound arrival and B's run-1 copy on its westbound one. (b) `pin_with_twin` (wasm/platforms.rs:353-364)
skips a twin "the player pinned to another platform (a split-side terminus)", so a click moves one copy only. The router follows the
arriving copy (net/cycle.rs:447-449: own pin first, else the twin); I2 (invariants.rs:218-223) and the panels read the other copy.
That gives the logged break exactly, side and place both swapped. All 8 tests make an exact line and then remove an end or click one
(t5199 `take_stop`; t5393, t5467, t5416_can_equals `remove_exact_stop`; t5263, t5407 Off clicks; t5416_exact_clicks the lone
two-sided first stop, platforms.rs:770-772; t5455 end clicks). Her S3 ("clicked south platform force-redirects to the north one")
fits (b). First 5 minutes of the run: one test with `--nocapture`, confirm `runs[1][0] != runs[0].last()` before the break.
**Rule.** An open line's end is one stop: where the train stands, having arrived on the run that ends there (R18, R22, R24, I2;
T-5467's rule, runs_tests.rs:420). A balloon lap's first stop is its closing stop (E12, T-5788). Where the two records were pinned to
different platforms, the arriving one wins, which is what the router already runs (my call, to DECISIONS.md: a train can't stand at
both, and removal never refuses).
**Stored once:** the arriving run's last stop. The next run's first stop becomes a view of it, written by `sync_views`
(runs.rs:621, "the sole writer of the derived views"; every rail `Op::Line` passes it at net/edit.rs:371, and `apply_runs` at
cycle.rs:165). New `runs::share_ends(&mut Runs, kind)` (about 12 lines) uses the router's choice: a Pinned copy beats an Auto one, and
if both are pinned the arriving copy wins. It writes the choice into both records. It runs only where both runs have 2 or more stops and
the end's nodes match: the 1-stop lone state and asymmetric ends that don't route stay as they are. The router reads the same helper
(`CycleInput::of`, cycle.rs:93), so Pass::new's twin fallback goes. End state now? Yes for the shared end. One meaning for a stop's
side everywhere (circles' "leaves by") is T-5481's (650+ minutes), not this.

## 2. Census by search (production; rg `runs\[1\]\[0\]|runs\[1\]\.first\(\)|runs\[0\]\[0\]|runs\[0\]\.first\(\)|\[r\]\[0\]|\brun\[0\]|end_twin\(|pin_with_twin\(|same_plat\(|fill_first_exact_stop\(|share_new_end\(|sync_views\(|start_stand|came_in\(|run_ins\(`)
| file:line | what it does | change |
|---|---|---|
| runs.rs:621 `sync_views` | writes stops/ones/picks/plats from runs | first: `share_ends`; the views then read equal ends |
| net/cycle.rs:93 `CycleInput::of`, :447-449 Pass::new | exact copies cloned; last-stop layer takes own pin, else the twin's | `share_ends` on the clone; :448 deleted, :449 `let at = own` |
| wasm/platforms.rs:353-364 `pin_with_twin` | pins a stop and its twin unless the twin is pinned elsewhere | always both (filter :356-359 goes) |
| platforms.rs:335 `end_twin`, :736, :754, :760, :797-798, :940-947 `other_end_follows` | find/pin both copies | none; the split case can no longer arise |
| platforms.rs:743-762 (b) `shared_start`/`shared_end` same_plat | "opposite side of a shared terminus" click | none; true wherever the nodes match, so this branch now takes the S3 click |
| platforms.rs:770-772 lone, :819-820 | 1-stop exact line, run 1 on A's other side | none; `share_ends` makes the two A records one once B is added (the later click, run 1's, wins) |
| runs.rs:181-210 `remove_at` same_plat twins; :213-262 `drop_station`, `share_new_end` | removal makes the new end | none; the write's `sync_views` makes its two records one |
| runs.rs:98-111 `exact_platform_counts`, :582 | count a shared end once when same_plat | none; now always counted once |
| runs.rs:486-505 `settle_auto` first stop; net/paths.rs:1228 `fill_first_exact_stop` (cycle.rs:157-160) | settle/fill a run's first stop from `start_stand(came_in)` | none (same answer as the copy for open lines; circles and balloons need them) |
| invariants.rs:172, :213-223 `stop_gap` | I2: first stop vs `start_stand` | none; passes once the copies agree |
| wasm/lines.rs:154-175 `line_visits`, platgoal.rs:478 `line_places`, wasm/polylines.rs:323-343, service/build.rs:76 | lit platforms, stand points, service stand | none in code; the first row of a once-split line now names where the train stands |
| platforms.rs:388, :532, :571, :876-905, perdir.rs:1161, lines.rs:1306 | node-only end tests, terminus-extension candidates | none |
| net/cycle.rs:459, :997; ways.rs, beside.rs, crossings.rs, links.rs:1414, rebuild.rs:1482 | other `run[0]` (nodes, track runs) | not stop records |
| docs/track-rules.md:92 R18 | stop list | add: "An open line's two runs share each end as one stop, where the train stands having arrived." Code column `runs.rs` `share_ends` |

## 3. Still guessed or patched after this landing
- A circle's first stop still means "leaves by" (`came_in` None; `start_stand`'s leave-side fallback, paths.rs:1036; `first_stop_point`,
  stations.rs:742; `run_passes_as`, :731; platgoal.rs:433; paths.rs:604-612, :1165, :1191-1198; perdir.rs:983, :1055; platforms.rs:260
  `1 - leave`; lines.rs:1390): one meaning for a stop's side, T-5481 (Fable's "track plus direction").
- The end still has two records in the save and in `Runs`; one list is R18's target, T-5484's stages (T-5677 save format).
- A save holding split ends keeps them until its next edit; none in NYC or Tallinn (T-5788's t5531 I2 scan, 0 breaks): T-5676.
- A terminus extension (platforms.rs:876-905) keeps the old end's run-1 record, with the end's side, as a mid stop: T-5674.

## 4. Files, minutes, routes, money, tests
- Files: runs.rs, net/cycle.rs, wasm/platforms.rs, docs/track-rules.md, DECISIONS.md; tests: wasm/tests.rs:324-338, the 8 ignore
  lines (runs_tests.rs:110, :345, :425; wasm/exact_tests.rs:1654, :1860, :2113; wasm/crossover_tests.rs:2145; wasm/plats_tests.rs:405),
  her_cases_tests.rs:7-8 (doc line), one new test file or wasm/stop_edit_tests.rs.
- Minutes: about 70, one landing (T-5788 57, T-5661 63; "Trip figures, sim" median 45). Likely fix run: one of the 8 also fails on
  something else once I2 passes (t5199 part 2 on quad, t5455): fix if it's this rule, else switch it back off naming a new task.
- Moves routes: no on her saves. The router already runs the arriving copy, and saves hold no split ends. Clicks on a once-split end move,
  and that is the fix. No F; S = the t5531 real-save scan (NYC, Tallinn, T-007): 0 I2 breaks, before and after.
- Money: the copy is no edit and charges nothing. Clicks (`platform_stop` -> `commit_runs` -> `apply_paid`, history.rs:57;
  `trains_to_buy`, money.rs:645) and removals keep their paths. A click that used to "succeed" by snapping back now routes there, or
  offers crossovers priced as any offer (`plan_crossovers_for_edit_inner`, `edge_cost`), or refuses with NoWayBack. Undo restores
  the old record (the copy is inside the edit's `Op::Line`).
- Tests: G + S. Back on: all 8 named T-5545, t5199 (her S3) and t5416_can_equals_click (S1's marker test) among them. Rewrite
  `t5416_pin_with_twin_keeps_split_side_terminus` (wasm/tests.rs:326): pinning one copy moves both. New, on a library scene: an exact
  A-B-C line, `remove_exact_stop` of C leaves `runs[1][0] == runs[0].last()` and no I2 break; a click on the end's other platform with
  a crossover past it moves both records and `line_path` arrives there.
- Changelog: one item, area lines `--fix`: "Clicking the other platform at a line's end moves the end there instead of snapping back."

## 5. Overlap
- T-5668 (plan: paths.rs, perdir.rs, world/load.rs, impact.rs, derive.rs, wasm/saves.rs, mend.rs, save.rs, migrate_runs.rs; tree
  t5668 diff: those plus impact_tests, mend_tests, loop_way_tests, track-rules.md, track-and-service.md): no shared code file. track-rules.md
  rows (it adds E9/E13 near :103-105, this edits :92): a rebase. [A1]
- T-5790 (no plan file; task: profile, remove the repeat, routes unchanged; tree t5790 so far PROF lines in platforms.rs :448-625,
  lines.rs :43-80, crossovers.rs, detour.rs, turns.rs): platforms.rs, other hunks (this edits :353-364). [A2]
- T-5665 (plan: paths.rs, runs.rs :594 and :664-673, platgoal.rs, stations.rs, build.rs, vias.rs, load.rs, exact_tests.rs): runs.rs
  next to `sync_views` (:621-661), exact_tests.rs (its new test, our 3 ignore lines). Either order; the second rebases.
- Open trees: balloon-kind (uncommitted runs.rs, cycle.rs, platforms.rs: T-5667's old tree, handoff says dead; conflicts if revived);
  platform-seams-2 (stations.rs, wasm/stations.rs, history.rs, load.rs): none. Others change app, json or notes only.

## 6. Check after T-5668 and T-5790 land
[A1] `git show --stat <T-5668 commit>` lists no runs.rs, net/cycle.rs or wasm/platforms.rs, and `rg -n "fn sync_views" runs.rs` is
unchanged. [A2] `git show <T-5790 commit> -- trainworld/sim/src/track/wasm/platforms.rs` touches neither `pin_with_twin` nor
`end_twin`, and `sync_views` is not on its list of repeats (if T-5790 caches `sync_views`' output, `share_ends` goes in front of it).

## Deletes
symbols: pin_with_twin's split-side exception (platforms.rs:356-359), Pass::new's `twin` (cycle.rs:448), the split half of
t5416_pin_with_twin_keeps_split_side_terminus; 8 `#[ignore = "T-5545 ..."]`
net lines: production about +8 (share_ends +12, two calls +2, -6); tests about +25
