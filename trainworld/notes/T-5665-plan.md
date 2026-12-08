# T-5665 plan: asymmetric read from the stored runs, the load repair of return waypoints goes (read-only, 2026-12-08)

Master 01c91180f (T-5661, T-5662, T-5667, T-5695 A, T-5788 landed). T-5668 is being built (tree t5668, no sim edit yet), T-5669 planned
(notes/T-5669-plan.md). Nothing built or run. Lines are master's, paths under sim/src/track/. Stage 72-6b. Advisor not called.
Places that assume a T-5668 or T-5669 outcome are marked [A1]-[A3] and checked in section 6.

## 1. The rule after this landing, and the simplest model
**Store once:** which stations each run stops at is stored once, in the line's runs (`line_runs`, R18's stop list, run 0 out and
run 1 back). A rail line is asymmetric (its runs share no stop order, so demand packs it as two one-way lines) by a reading of those
runs and nothing else: `exact_asymmetric` stops reading `line_back.stops` (exact branch, paths.rs:347-357) and stops depending on
whether a return path is stored (`line_back[i].is_some()`, simple branch, :345). Both branches move to one helper,
`runs::asymmetric(net, runs, exact, stops, path, one_way)`: exact lines compare run 1's stations reversed with `stops`, simple lines
keep `simple_asymmetric`. The three readers that take the asymmetric line's return stops from `line_back.stops` read run 1's nodes
instead (the same list wherever the writer wrote it: `routed_back_stops`, runs.rs:672-673). A return waypoint's stop pair (`Via.hop`)
is restored on load from the stored return at its saved index (decode.rs:1003-1016), so the load repair `sync_back_vias` goes.
**What was derived and repaired:** asymmetry from a second copy of run 1 and from "is a path stored" (a broken simple line with
asymmetric runs reads symmetric today, so `drop_stops` and `removal_runs` refill and clobber its run 1); the waypoint pairs, worked
out again after every load although decode already reads them from the store. Nothing new is stored.
**Who owns "built": T-5669.** `back_built` (paths.rs:362-377) leaves this task. It has the same partner guess as `back_only_edges`
(:442-450, already in T-5669 L1) and must read the same return as T-5669's part-built slice (`part_back`), since `line_stretch` asks
`line_constructed` first: split over two landings, a line with a stored return off its partner could be wholly built by one test and
not by the other. In T-5669 L1, `back_built` = runs once, or `back_run(l)` (the store) has every entry built and every stop a built
station; one branch, no `exact_asymmetric`, no `partner_return` (so T-5671 deletes it without waiting on T-5665). About +10 min to
T-5669 (75 -> 85). It also catches a return stopping at a blueprint stand-in station, which the partner branch counts as built today.
**One landing, not folded into T-5669:** what is left is about 45 min; T-5669 plus it would be about 130, past one run.
**Rows relied on** (docs/track-rules.md, checked): R18, R20, R22 (an exact line's pinned run 1 is never refilled), R25 and E5 (return
waypoints; one an old save cannot place is dropped), E4 and E12 (a line that runs once is never asymmetric), R32. No row names
asymmetric lines; they are a reading of R18's list, so no new row.

## 2. Census by search (production)
rg `exact_asymmetric|simple_asymmetric|fn asymmetric|sync_back_vias|back_built|back_only_edges` (tests excluded):
| file:line | what it does | change |
|---|---|---|
| net/paths.rs:339-357 `exact_asymmetric` | exact: `line_back.stops` vs stops reversed with picks; simple: `line_back.is_some() &&` simple_asymmetric | gates kept (line_ok, bus, ferry, `line_runs_once` [A2]), then `runs::asymmetric` on `line_runs[i]` |
| runs.rs:594 `simple_asymmetric`, :664 `LineData::asymmetric` | simple test; private wrapper | new `asymmetric` beside it; `LineData::asymmetric` calls it (:672 unchanged: exact already takes run 1's nodes) |
| platgoal.rs:467-470 | asymmetric: tidy plats over stops + `line_back.stops` | stops + `line_runs[l][1]` nodes |
| net/stations.rs:813 | asymmetric: refuse removal if `line_back.stops` has the node | `line_runs[l][1].iter().any(s.node == node)` |
| service/build.rs:341, :344 | `ls.asymmetric`; `back_st` = `line_back.stops` for car fit | :341 none; :344 run 1's nodes |
| vias.rs:115-133 `sync_back_vias`, world/load.rs:47-49 | load: re-set run-1 waypoint pairs from `line_back` or `back_own` | delete both [A1] |
| net/paths.rs:367 `back_built`, :444 `back_only_edges` | asymmetric branch / partner test | T-5669 L1 [A3] |
| wasm/links.rs:1317 | keep the return when uncutting | T-5670 (uncuts both always, T-5669 plan L2) |
| platgoal.rs:537, net/paths.rs:316, net/validate.rs:476, world/impact.rs:229, wasm/lines.rs:158, :280, :1309, wasm/snapshot.rs:507, service.rs:137 (doc) | read `exact_asymmetric` | none in code; answer moves only where the copy disagreed with the runs or no path was stored (a broken line) |
Readers of `ls.asymmetric` (rg `\.asymmetric\b`): demand/network.rs:526, span.rs:337, service.rs:229, snapshot.rs:499, and the app's
`line_exact_asymmetric` (workers/clockDemand.ts:536): unchanged. `back_own` keeps one caller (perdir.rs:871), kept for T-5537.
Not this task: other `line_back.stops` readers (platgoal.rs:483, decode.rs:1129, encode.rs:1134, links.rs:1282, onetrack.rs:218): T-5675.

## 3. Still guessed or patched after this landing
- Run 1's stops are stored twice (`line_runs[1]` and `line_back.stops`, mirrored for simple lines by `back_way_stops`); the matched-length
  tests `r.len() != n` at paths.rs:316 and validate.rs:476 read the copy: T-5675.
- `check_one_track` judges asymmetry from the stored line while checking a candidate (onetrack.rs:257, impact.rs:186-195): T-5670.
- Encode and decode guess a return of stops reversed for a line with none stored (encode.rs:1035-1038, decode.rs:1003-1006): after
  T-5669 only once-round and broken lines; T-5671 can drop the guess.
- The name `exact_asymmetric` covers simple lines too; rename with T-5675, which touches the same readers.

## 4. Files, minutes, routes, money, tests
- Files: net/paths.rs, runs.rs, platgoal.rs, net/stations.rs, service/build.rs, vias.rs, world/load.rs, service.rs (doc line);
  one test file (wasm/exact_tests.rs). Docs: none (track-and-service.md:1656 describes asymmetric lines in words, still true).
- Minutes: about 45, one landing (`agent_tokens.py stats`: "Trip figures, sim" median 45; T-5788 57, T-5661 63 were larger).
- Routes move: no. Service: `ls.asymmetric` and the car fit can change only for a line whose stored return stops disagree with its
  runs; broken lines don't run. F at landing beside it, expected flat. No E.
- Money: `drop_stops` (lines.rs:280) and `removal_runs` (:1309) pick keep or refill by asymmetry; the result is charged as before
  (`apply_paid`, history.rs:57; `trains_to_buy`, money.rs:645). Only a broken asymmetric simple line changes: it keeps its run 1 (R22).
  The car fit (build.rs:344) sets train length, not a price. The load change charges nothing.
- Tests: G + S. exact_tests.rs (:500-589, :1022-1122) and vias_tests.rs:403 `lrw2_round_trips_return_via_beside_picked_station`
  pass unchanged (its doc says `line_back == None`; since T-5661 the line stores one: fix the comment). New, in exact_tests.rs: on the
  diamond scene's asymmetric exact line and an asymmetric simple line, setting `line_back` to None leaves `exact_asymmetric` true.
  No switched-off test names T-5665, T-4897 or T-5175 (rg `#[ignore`).

## 5. Overlap
- T-5668 (plan files: paths.rs, perdir.rs, world/load.rs, impact.rs, derive.rs, wasm/saves.rs, mend.rs, save.rs, migrate_runs.rs; tree
  has no sim edit yet): paths.rs (`runs_once` beside `exact_asymmetric`), load.rs (its fill sits near `keep_backs`, :50, next to the
  :47-49 delete). Land after it [A1, A2].
- T-5669 L1 (perdir.rs, paths.rs, cycle.rs, build.rs:354, load.rs:616, wasm/saves.rs, wasm/vias.rs, + `back_built`): paths.rs
  :362-377 sits next to :339-357, build.rs :354 next to :341-344. Either order; the second rebases. Can run beside it after T-5668.
- T-5790 (tree t5790: wasm/crossovers.rs, detour.rs, lines.rs, platforms.rs, turns.rs): none.
- Open trees: balloon-kind (uncommitted, no commits past master; runs.rs, build.rs, validate.rs: looks like T-5667's old tree; a rebase
  if alive); platform-seams-2 (world/load.rs:17, another hunk). The other six change app or json files only.

## 6. Check after T-5668 and T-5669 land (one rg each)
[A1] Rings with a partner store it: `rg -n "partner_back\(stops, path, rules, picks\)\.is_ok\(\) \{ return None" perdir.rs` finds nothing
(T-5668 item 1). Else a ring storing none reads its runs for asymmetry, still symmetric for a mirrored run 1: harmless, note it.
[A2] `exact_asymmetric` still gates on `line_runs_once`, which T-5668 reads from the store: `rg -n "fn runs_once" -A 6 net/paths.rs`.
[A3] T-5669 took `back_built`: `rg -n "exact_asymmetric|partner_return" net/paths.rs` shows only :316 and the definition. If not,
T-5665 takes `back_built` as section 1 states (+10 min).

## Deletes
symbols: sync_back_vias (and the exact branch of exact_asymmetric)
net lines: <= -25
