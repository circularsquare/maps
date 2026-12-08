# T-5662 / T-5668 plan: every line's return stored once; runs once read from it (read-only, 2026-12-08)

Master 575aed4dc (T-5664 landed: a stored return is judged as stored, `back_run` None for a line that runs once). Nothing
built or run. Lines are master's. Stages 72-4a and 72-6a. Assumes T-5667 (notes/T-5667-plan.md), and through it T-5661,
T-5695 A and T-5788, for T-5668 only; each assumed outcome is tagged [C1]-[C3], [A1], checked in section 6. Advisor not called.

## 1. The rule after the landings, and the simplest model
**Store once:** a rail line's return (`line_back`) is stored for every line that runs both ways, and "runs once" is read
from it: a loop runs once when it is set one way, is a balloon [C1], or has no stored lap 1 (L8, new row E9). Nothing
re-derives either on read. On load each line stores **the return it runs now**, so a load moves no route (R32 holds for
loads too). The writer is used only where nothing is stored that could run: a both-ways ring with no lap 1, on load and
after any track edit (L10, new row E13, exception to R32); an empty lap 1 is its answer (L7 [C1]).
**Differs from the 72-4a row and T-5658 "Older saves":** they route every loaded open line by the writer, which re-routes
run 0 of every older-save line with none stored (`back_to_keep` keeps none where the partner lookup works). Storing the
worked-out return moves nothing: it is the value the service runs today. A loop lap that does not close is T-5668's mend.
**Two landings, not one:** together about 125 minutes, over one run. The split falls where the dependency does:
T-5662 needs only T-5664 (landed) and touches no file of T-5661, T-5695, T-5788 or T-5667, so it can start now; its
`{after:T-5619}` can go (the old design routed loops in the fill; this one leaves loops to T-5668). T-5668 is the end
state for loops and waits on T-5667.
- **T-5662 (open lines):** `keep_backs` drops a stored return that fails the check, then stores `back_run(l)` for every
  open two-way rail line with none (on every load and reload: a left/right flip clears them). The after-edit backstop
  (impact.rs:275) stores the same. Loops keep today's behaviour (worked out on read) until T-5668.
- **T-5668 (loops):** `runs_once` reads the store; the load pass gives a both-ways ring with no lap 1 the writer's laps
  (after `migrate_runs`, which fills runs it needs) and drops a balloon's stored lap 1; the after-edit pool gains such
  rings (L10); `back_watch` loses its "no return, no partner" clause; once per save below a new level, a loop whose lap
  does not close (I1) is mended by `mend_cycles` (writer, then crossovers laid free, listed by `load_mended`).
**Rows relied on** (docs/track-rules.md, checked): R18 with E4, R20, R32, R33, invariant I1. From T-5667: D3, E12 [C1].
New with T-5668: E9 (exception to D3, T-5658 wording), E13 (exception to R32: L10). E11 stays T-5484's.

## 2. Census by search (production)
rg `keep_backs|back_to_keep|line_back\[.*\]\s*=|line_back\.iter_mut|\.back = None` and `line_back` readers:
| file:line | what it does | change |
|---|---|---|
| perdir.rs:1152-1161 `keep_backs` | stale or None -> `back_to_keep` | 62: stale -> None; open two-way rail line with None -> `back_run(l)`. 68: + rings (below) |
| perdir.rs:1097-1139 `back_to_keep` | None where partner lookup works; exact/pinned routed | 62: delete (its exact branch is `back_run`'s :1172-1203) |
| world/load.rs:50, :53 | keep_backs then migrate_runs | 62: none. 68: ring step after migrate_runs (needs `line_runs`) |
| world/impact.rs:275 `rederive_ops` backstop | `line_back.or_else(back_to_keep)` | 62: `.or_else(back_run)` for open lines. 68: a ring with no lap 1 takes the reroute branch [C3] |
| world/load.rs:573, :585, :592, :618; wasm/saves.rs:53, :86 | flip and load repairs send back None | none: each is followed by `reload()`, which refills (62) |
| net/edit.rs:395, :473 | set_line stores `d.back` / clears | none |
| net/paths.rs:345 `exact_asymmetric` | simple: `line_back.is_some() && simple_asymmetric` | moves: simple_asymmetric decides alone (as T-5661 noted). F confirms |
| world/impact.rs:50 `cycle_s`, :126 `unkept`, :227 `partner_brk`, :231 | branch on `line_back.is_none()` | 62: cycle_s/partner_brk stop firing for open lines (Bridged compares `cycle_cost` of the stored cycle); more lines reach `unkept`. 68: partner_brk replaced by L10 |
| net/paths.rs:534-545 `back_watch` | over, or (any_one_way and (None and no partner, or way_beside)) | 68: `over || way_beside`; set_once, stretch_set_once go |
| paths.rs:514 back_over, join.rs:279, ops.rs:954, wasm/stations.rs:992, links.rs:1282, onetrack.rs:218, :256, platgoal.rs:468, :483, vias.rs:122, legacy.rs:293, copy.rs:370, mend.rs:99, saves.rs:67, history.rs:1453 | read stored stops or pieces | none: partner returns lie on run 0's pieces, stand-ins are already in picks |
| save/encode.rs:126, :1035, :1129; decode.rs:1003, :1129 | save the return | one return per open line in the save; format unchanged |
rg `runs_once\(|back_laps\(|set_once\(` (68 changes the body, not the signature, so callers stay):
| file:line | change |
|---|---|
| net/paths.rs:479 `runs_once` | `stops_closed && !path.is_empty() && (one_way || balloon [C1] || line_back[l].is_none())` |
| paths.rs:298, :341, :364, :422, :444, :471, :567-570; validate.rs:322; service/build.rs:70, :339; perdir.rs:1101, :1166, :1174; platgoal.rs:489; migrate_runs.rs:155; impact.rs:180-194, :227; load.rs:605; saves.rs:72; passing.rs:417; vias.rs:249, :315, :335; onetrack.rs:255, :297; snapshot.rs:404, :474; lines.rs:1358; crossovers.rs:2380 | none: they get the stored answer. Stretch callers pass an arc's stops (not closed: false) |
| net/paths.rs:486 `back_laps` | callers left: vias.rs:308 (T-5670) |
Readers whose answer moves in 68: service/build.rs:70 and :339 (rings with stored lap 1 run it; with none, once), capacity
and train counts through them, snapshot.rs:404, :474 (the return drawn or not).

## 3. Still guessed or patched after each landing
- After 62: loops still worked out on read (T-5668). `back_run`'s worked-out branch (perdir.rs:1172-1205) stays for loops,
  part-built stretches and old saves' first load: T-5669. The fill needs `back_run_with` for saves from before 62 for good:
  T-5671 keeps `partner_back` for it, or gates it on a save level (its call).
- After 68 (the end state for "runs once"): flip repairs and `fallback_route` still route stop to stop with back None
  (load.rs:618, impact.rs:186): T-5670. A loaded ring whose stored lap 1 runs a node pair the way lap 0 does (L6) stays as
  saved: S counts them, file if any. Reading the return only from the store: T-5669.

## 4. Files, minutes, routes, money, tests
- **T-5662**, about 45 min: perdir.rs, world/impact.rs, docs/track-and-service.md (the kept-return paragraph, :385-395: every
  two-way line stores its return). Like T-3954 (built keep_backs, 66 min, far more). Routes move: no. Figures: F at landing,
  expect 0 change (a mover is a simple asymmetric line, paths.rs:345); P (one perf_bench NYC: save bytes up by one return per
  line, load and edit reads stop re-deriving). Money: `apply_paid` (history.rs:57) and `trains_to_buy` (money.rs:645) buy for
  the final service, whose return is the same value; no track laid. Tests: impact_tests.rs:778-782 and exact_tests.rs:1644-1645
  read `back_run`; new: an open line loaded with none stores the worked-out return, kept after a flip and a round trip. S: 0 stop.
- **T-5668**, about 80 min, flagged: net/paths.rs, perdir.rs, world/load.rs, world/impact.rs, net/derive.rs (comment), wasm/saves.rs,
  wasm/mend.rs, save.rs + save-levels/T-5668.level, docs/track-rules.md (E9, E13), docs/track-and-service.md ("One way by its
  track"). Like T-5660 (82) and T-5667's writer share (65). Likeliest fix run: loop tests counting runs after one-way edits.
  Routes move: yes, rings with no lap 1 written by the writer on load and after track edits, loops mended in older saves.
  At landing F (her 12-07 bar; each line that turns one way named; over 1% on NYC or a stopped line goes to Anita) and S
  (rings given lap 1, balloons' lap 1 dropped, loops mended, on NYC and Tallinn). No edit_bench: NYC has few loops.
  Money: the mend lays free and off the undo history (`mend_one`, as `mend_old_cycles`); L10 reroutes go in the edit's own
  `apply_paid`, so `trains_to_buy` buys for a ring gaining lap 1; offer price (crossovers.rs:2493) and detour (detour.rs:84) unchanged.
  Tests: wasm/loop_way_tests.rs: one-way track gives one lap, two-way again gives lap 1 (L10); world/impact_tests.rs: a both-ways
  ring loaded with no lap 1 gets the writer's; a balloon's stored lap 1 dropped on load; wasm/mend_tests.rs: a save below the new
  level with an open lap is mended, `t5414_current_level_no_mend` holds. No switched-off test names T-5662 or T-5668 (rg).

## 5. Overlap
- T-5661 (tree t5661: cycle.rs, runs.rs, crossovers.rs, detour.rs, lines.rs, platforms.rs, stop_edit_tests.rs, track-rules.md):
  62 none; 68 track-rules.md only (other rows).
- T-5695 A (tree t5695: capacity.rs, cycle.rs, validate.rs, service.rs, service/build.rs, tests.rs, wasm.rs, balloon_tests.rs): none.
- T-5788 (plan): world/impact.rs:278 `settle_auto` beside 62's :275: a rebase. runs.rs, invariants.rs: none.
- T-5667 (plan): net/paths.rs:479 `runs_once` (its balloon term, 68 rewrites the same line: land after), impact.rs reroute branch
  (68 relies on it [C3]), track-rules.md.
- Open trees: platform-seams-2 changes world/load.rs (2 lines), world/history.rs: a rebase for 68. balloon-kind (T-5695's old
  tree) not read. The other trees change no sim file.

## 6. Check after T-5667 lands (one rg each, before T-5668 starts)
[C1] `runs_once` has a balloon term; `CycleInput::on_track` returns with an empty lap 1 for a loop; D3, E12 in track-rules.md.
[C2] `runs_join` judges a loop lap by lap (the mend's selection). [C3] `rederive_ops`' reroute branch routes a loop in its
stored kind. [A1] service/build.rs:70 still reads `net.back_run(l)` for a whole line (T-5695 A resolves both runs first).

## Deletes
T-5662 symbols: back_to_keep. Net lines: <= -35
T-5668 symbols: set_once, stretch_set_once. Net lines: <= 0 (mend and L10 add about 30)
