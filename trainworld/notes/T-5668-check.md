# T-5668 check: runs once read from the stored return (read-only, 2026-12-08)
Master 324cb8e2d (T-5662, T-5773, T-5789, T-5667 landed since the plan's 575aed4dc). Plan: notes/T-5662-plan.md, its T-5668 parts.
Nothing built or run; .tw-trees not opened. Advisor not called. Paths under sim/src/track/.
## 1. The plan's section 6 checks on master: all hold
- [C1] `rg -n "line_balloon\(l\)" net/paths.rs` -> `483: || self.line_balloon(l)` in `runs_once` (:479-485). `rg -n "fn on_track" -A 3 net/cycle.rs`
  -> :190 keeps `is_loop || !rs[1].is_empty()`; `apply_runs` (:167) stores no return for an empty lap 1 (L7). track-rules.md :103 D3, :105 E12.
- [C2] `rg -n "fn runs_join" -A 12 wasm/turns.rs` -> :355 `runs_gap(is_loop, ..)`, which judges each lap alone (invariants.rs:136-138). [C3] `rg -n "CycleInput::filled" world/impact.rs` -> :294 (reroute branch); `CycleInput::of` (cycle.rs:55-59) takes its mode from `d.loop_kind`.
- [A1] `rg -n "back_run\(" service/build.rs` -> :354 `if whole { net.back_run(l) }` (was :70).
## 2. What changed since the plan
- T-5662: `back_to_keep` gone; `keep_backs` (perdir.rs:1119-1131) stores `runnable_back` (:1110-1116), which skips a closed line whose partner
  lookup works (:1113, "until T-5668"). So a two-way ring with a partner return stores none today.
- T-5667: kind stored once (`line_kind`, net.rs:1283; not set = `LoopKind::None`, LKU1). A balloon's lap 1 is already dropped by `set_line`
  (edit.rs:373-377) and on load by `keep_backs` (perdir.rs:1122-1125): that part of the plan's load step is done. `branch_end` callers:
  `apply_runs` (cycle.rs:140) and `stop_every_pass` (wasm/saves.rs:51) only.
- T-5773, T-5789: no census row. E10 is now T-5667's row (track-rules.md:104), so the T-5668 Context "rule E10" is stale; E9, E13 are free (cycle.rs:14 cites E9).
## 3. Census rows that moved (plan -> now)
perdir.rs keep_backs 1152-1161 -> 1119-1131; back_to_keep -> deleted, runnable_back 1110-1116 new; runs_once callers 1101, 1166, 1174 -> 1112,
1127, 1136, 1144. impact.rs:275 is now `line_back.or_else(runnable_back)`. load.rs:618 -> 615. saves.rs:86 -> 83, new row saves.rs:51.
edit.rs:395, :473 -> :376, :388, :466. paths.rs back_watch 534-545 -> 537-552, stretch_runs_once 567-570 -> 571-574. build.rs:70 -> :354,
:339 -> :340. snapshot.rs:474 -> :493. vias.rs:315 -> :316. onetrack.rs:297 -> :298. lines.rs:1358 -> :1288. crossovers.rs:2380 gone. Rest as planned.
## 4. Save level: holds
LEVEL is 79 (BASE 59 plus 20 level files; T-5667 took 79). T-5667 added no load mend, so a save written at 79 can still hold an older loop
whose lap does not close. T-5668 adds save-levels/T-5668.level (no blocks line) -> 80, a fixed literal `OLD_LOOPS: u32 = 79` beside
`OLD_CYCLES` (save.rs:357), gated in `load` beside wasm/saves.rs:130-144. Set it to LEVEL - 1 as of landing.
## 5. What T-5668 must now also do
1. Partner lookup first in the load fill. Once `runs_once` reads `line_back.is_none()`, every ring storing none today reads "runs once" and the
   plan's ring step would give it the writer's laps, rerouting lap 0. Drop perdir.rs:1113 so `keep_backs` stores the partner return (no move,
   R32 holds on load); the writer only for a ring with no passing return. Same order as the T-5669 plan's fill.
2. Break the loop in the fill: `runnable_back` (:1112 `runs_once`; :1114 `back_run` -> :1136), `keep_backs`' check (:1127) and
   migrate_runs.rs:155 would read "once" for a ring with nothing stored yet. They must test once by setting only (one way or balloon): that is
   `set_once` plus the balloon term, which the plan deletes. Keep one helper or inline it, and fix the Deletes block to match.
3. Drop the dead trigger `|| net.branch_end(&d).is_some()` (wasm/saves.rs:51) and its doc sentence (:42-43). `set_line` no longer rotates, so
   it only rewrites a one-way loop unchanged and adds a reload to every load. stop_pass_tests.rs:274 still guards the real path (apply_runs).
4. Line edits clearing a ring's return outside the writer (passing.rs:469, wasm/crossovers.rs:2418, wasm/links.rs:1329, wasm/vias.rs:163) turn it
   "runs once" until refilled: with items 1-2, impact.rs:275 refills partner rings; check the L10 pool reaches the rest.
5. A ring whose track gives no lap 1 stores none for good, so the ring step runs the writer on it at every load: S shows a second load moves nothing.
## 6. Files, minutes, routes, money, tests
- Files: the plan's (net/paths.rs, perdir.rs, world/load.rs, world/impact.rs, net/derive.rs comment, wasm/saves.rs, wasm/mend.rs, save.rs,
  save-levels/T-5668.level, track-rules.md E9 E13, track-and-service.md "One way by its track") plus save/migrate_runs.rs.
- Minutes: plan 80, about 95 with section 5. Recent landings ran long: T-5662 planned 45, took 93 launch to landing; T-5667 planned 120, took 128;
  T-5661 63. Budget 100-130 launch to landing.
- Routes move: yes, fewer with item 1: rings with no passing return (writer), rings the writer finds no lap 1 for (run one way, run 1's trains go),
  loops mended in saves at 79 or below, rings regaining lap 1 after a track edit (L10). F at landing on NYC against post-T-5667 master
  (artifacts/trainworld/review/figdiff-t5667-2026-12-08.md), her bar (no line over 20%, average under 3%), each line turned one way named.
  S on NYC, Tallinn and T-007: rings stored by partner and by writer, turned one way, loops mended, lines stopped; a second load moves nothing.
- Money: as planned. Mend free, off undo (`mend_one`, wasm/mend.rs:95); L10 reroutes in the edit's `apply_paid` (history.rs:57); `trains_to_buy`
  (money.rs:645) buys for a ring gaining lap 1, nothing on load; offer prices crossovers.rs:2487 and detour.rs:112 unchanged.
- Tests: the plan's (loop_way_tests.rs, impact_tests.rs, mend_tests.rs; `t5414_current_level_no_mend` :121 holds), plus: a two-way ring with a
  partner return, loaded with none, stores it and keeps its path. `rg T-5668 sim/src`: only the perdir.rs:1109 comment, no switched-off test.
