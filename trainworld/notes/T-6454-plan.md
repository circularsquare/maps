# T-6454 plan: where a stop click's second goes on boblovespi's save, then cut the biggest part

## Landing 2: split the train work

Read-only planner, 12-14, master 26629e709. Nothing built or run. L1's probe (notes/T-6454.md) put a click's train
work at 1,974-2,049 ms of 2.29-2.30 s on boblovespi's save (line 24, station 19) and 35 ms on NYC (line 1, station 38).
L2 measures that train work by step, natively, in the same probe; no production behaviour changes. L3 is the cut L2
names (table at the end). Paths under `trainworld/` unless they say otherwise.

### What "train work" is on master (the probe's `run(Op::Line)` row)
`edits.rs#run` -> `edits.rs#commit` -> `history.rs#commit_edit` -> `commit_recorded` -> `commit_with`:
reads (`total_and_built_cost` twice, `held_spreads`, `move_plan_before`, `ahead`), `apply_checked` (apply, derive,
check), then `services_after` = `services_begin` (weekday `update_scoped` of `lines_touched`), `services_weekend`
(`mirror_weekend` -> `update_mirrored`), `services_settle` (`sharing_closure`, `settle_train_counts`: weekday
`settle_unpaced` + `pace_merges` rounds, `settle_weekend`; then `place_departures`, `place_weekend`), `services_time`
(`load.rs#retime` -> `gap_and_time` -> `timing::retime`, own-end rounds; the resources loop). Then `commit_edit`'s
`extra` (`money.rs#trains_to_buy`) and `edits.rs#settle` (`note_changes`, `cars_needed`, `done`). The four
`services_*` pieces are the same ones `settle_owed_step` runs for an answered edit, so timers there also time
T-6460's follow-up.

### Simplest model and invariant
**Invariant: one probe run prints, for the train-work row and the whole click on both saves, each step's ms and calls,
and the top-level steps add up to the row within its own spread.** Nothing stored. The timers are T-4441's shape
(`ph.rs`: a name, summed ms and calls, taken and emptied) moved into the existing test-only counter module
`track/mod.rs#scans` (T-5813's `take`), so they are compiled out of every game build: "off" costs nothing, and there is
one counter module, not two. T-4441's patch does not apply (world.rs has split into world/), its wasm `now()` and
`TrackApi::take_phases` are not needed (native only), and drive.mjs drives a station click in Node: not used. Why
nothing simpler: the row is one number; only timers inside the commit split it, and a native test is the only place
they can sit without production code.

### Changes (one Neon run)
1. `track/mod.rs#scans`: add step timers beside the scan counts: each timed function keeps its own local stopwatch
   (`&mut Instant`, so nested "of which" laps never reset outer top-level laps), `lap(t, name)` adds the time since
   the last lap on `t` to `name` and counts a call, `count(name, n)` adds a size, `take_steps()` returns and empties
   them in first-seen order. `&'static str` names as T-4441 (dotted: `tw.*` top level, the rest "of which"). Every call
   site is one statement under `#[cfg(test)]`, as `scans::note` is.
2. Top-level steps (non-overlapping `tw.*` steps that add up to `commit_edit`), in `world/history.rs`: `commit_edit`
   (whole, recorded separately and excluded from the `tw.*` top-level sum so `edits.rs`'s part is the row minus
   `commit_edit`: no timer in `edits.rs#run`, which T-6460 edits), `commit_with` (reads; apply and check; costs after),
   `services_begin`, `services_weekend`, `services_settle` (closure, with the scope's size counted; settle; weekday
   place; weekend place), `services_time` (retime; resources loop), `commit_edit`'s `extra`.
3. Of which (summed over every caller, never added to the top level):
   - `service/build.rs#update_from`: line builds, `note_moved`, capacity (`cap.update`, or `build` + `solve` on the
     global pass, named apart), `holds_for`, profiles, shared tail; counts: calls, lines rebuilt, lines affected.
   - `world/settle.rs#settle_train_counts`: sync update, weekday `settle_unpaced`, `pace_merges`, `settle_weekend`;
     `#settle_counts`: calls, rounds, lines in scope, `bottlenecks`, `probe_trips`, `fill`, the round's
     `update_scoped`, `reshare_full`; `#settle_weekend`: a count when it copies the weekdays' service afresh.
   - `world/load.rs#retime`: `gap_and_time` rounds (count), own-end rounds (count, and their settle).
   - `timing.rs#retime`: clusters and keys, memo, `lead_in`, `passing_waits`, `floor`, `following`, `tail_follow`, end;
     counts: clusters, clusters redone, lines redone.
4. `wasm/scan_tests.rs#t6454_click_split_probe`: `take_steps()` before and after each whole click and each train-work
   run (no new loads); per row print each step's median ms over the 3 repeats, share of the row, median calls, then
   "unnamed" = row minus the top-level sum. NYC add (its `Op::Line` is refused) gets the whole click's steps only.
5. notes/T-6454.md: section "Train work split": the step table for boblovespi remove/add and NYC remove/add, the
   counts, the biggest step, and the L3 row the table below picks. notes/T-4441.md's tools line points at the new
   timers.

**Stop rules (this run only):** (a) unnamed is bigger than the biggest named step: stop and report (a step is
missing; if it is edits.rs's own part, say so: splitting it would touch `run`, T-6460's). (b) An "of which" total is
bigger than the steps it runs inside: a timer is misplaced, stop. (c) The whole click runs `services_begin` more than
once (`commit_order`'s fallback commit, `commit_line_in`'s retry): report it first; "train work once per click" then
heads the cut table. (d) No fixed number is compared.

### Readers, from a search (one owner each)
| What | file:line | Owner |
|---|---|---|
| test counters (`take`, `note`); readers | sim/src/track/mod.rs:113; scan_tests.rs:8, :117-121, :236; stop_edit_tests.rs:130 | mod.rs `scans` |
| commit path | world/history.rs:81 `commit_edit`, :538 `commit_recorded`, :1032 `commit_with` | history.rs |
| services pieces (also `settle_owed_step` :666) | world/history.rs:1142, :1261, :1275, :1358 | history.rs |
| settle | world/settle.rs:255 `settle_train_counts`, :279 `sharing_closure`, :838 `settle_weekend`, :940 `settle_counts`, :1177 `reshare_full` | settle.rs |
| placing, retime | world/load.rs:427 `retime`, :456 `gap_and_time`, :557, :570 | load.rs |
| service update, capacity | service/build.rs:659 `update_scoped`, :666 `update_mirrored`, :670 `update_from`; capacity.rs:1838 `update`, :2162 `holds_for` | build.rs, capacity.rs |
| timing | timing.rs:280 `retime` (its env-gated `check::stats` stays) | timing.rs |
| edits.rs part (by subtraction) | wasm/edits.rs:99 `commit`, :134 `run`, :352 `settle`; wasm/money.rs:568 `cars_needed`, :614 `trains_to_buy` | edits.rs |
| other test-only counters, left as they are | world/settle.rs:39 `SETTLE_UPDATES`; service/build.rs:595 `PROFILES_TAKEN` | as now |

### Overlap with T-6460 (after T-6454; its L1 sim, L2 app)
- Both edit `wasm/scan_tests.rs#t6454_click_split_probe` (T-6460 L1 adds an "answered" row). L2 lands first; T-6460
  adds its row to this probe, and the step tables then split its follow-up too.
- `world/history.rs`: same file, no shared function. L2 times `commit_edit`, `commit_with`, `services_*`; T-6460
  adds `take_back_local` and `owed_line` and calls `services_*` unchanged.
- `wasm/edits.rs#run` and `#take_back`, `crossovers.rs`, `platforms.rs`, `service.rs#svc_live`: T-6460 only.

### Deletes
- notes/T-4441/instrumentation.patch, drive.mjs, build.py (replaced by the in-tree timers; run-asia-1482.json stays,
  T-4441.md's figures).

### What the player will see
Nothing: test-only timers and a test. L3's cut is what the player feels.

### Not asked for
- Idea (refactor, no question needed): fold `timing::check::stats`' calls and ns, `SETTLE_UPDATES` and
  `PROFILES_TAKEN` into `scans`, so tests read one counter module. Later, not in L2.

### Edit time and derived state
Game builds: nothing (cfg(test)). Tests: about 40 clock reads per edit. No whole-world scan added. Derived state: none.

### Production files
- `trainworld/sim/src/track/mod.rs#scans`
- `trainworld/sim/src/track/world/history.rs#commit_edit#commit_with#services_begin#services_weekend#services_settle#services_time`
- `trainworld/sim/src/track/world/settle.rs#settle_train_counts#settle_counts#settle_weekend`
- `trainworld/sim/src/track/world/load.rs#retime#gap_and_time`
- `trainworld/sim/src/track/service/build.rs#update_from`
- `trainworld/sim/src/track/timing.rs#retime`
- `trainworld/sim/src/track/wasm/scan_tests.rs#t6454_click_split_probe`
- `trainworld/notes/T-6454.md`, `trainworld/notes/T-4441.md`, notes/T-4441/ (deletes)

### Done command
`venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --lib t6454_click_split_probe --save artifacts/trainworld/scratch/t6238/fetched/trainsworld-new-york-boblovespi-day-511.save --ignored --nocapture`,
then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the timers compile into every test) and
`node trainworld/checks/gates.mjs --change tooling`. Fixture: L1's probe as it is. Benchmark runs: 0.

### Estimate
About 60 min, Neon. L1 (one probe, one run, a note) took about 35 min from launch to landing; L2 adds about 35
one-line timer sites in six files (T-4441's patch had about 50) and a step table in the probe.

### L3: the cut L2 names (one task, sized here)
The worker picks the row of the biggest top-level step on boblovespi (both clicks), using the counts to choose within it.

| Biggest step | Counts that decide | Cut (one invariant) | Builder, min |
|---|---|---|---|
| any, with (c) | `services_begin` calls > 1 | a stop click commits once: the fallback and retry take the priced line, not a second whole commit | Neon, 60 |
| settle | closure time high, rounds low | the sharing groups stored once with the capacity (`cap.update` keeps them), read, not re-grown per edit | Neon, 60 |
| settle | rounds x round update high | Opus plan first: the settle's rounds are its rule (figures may move: her NYC shift report) | Opus plan, then Neon 90 |
| weekend copy or place | fresh copy count > 0, or `settle_weekend` high | a weekend settle steps only in-scope lines that run other weekend rates; the weekend service kept across an edit | Neon, 75 |
| retime | `gap_and_time` or own-end rounds > 1 | the second round times only clusters whose key moved | Neon, 60 |
| retime | one round, lines redone far above lines touched | Opus plan first: time a redone cluster's lines the edit can reach | Opus plan, then Neon 90 |
| services update / capacity | lines rebuilt far above 1, or `cap.update` per call high | rebuild only lines whose runs moved; capacity re-solved only on resources they use | Neon, 75 |

**L3 stop rule, against master in the same run:** the cut keeps master's path behind a test-only switch (as
`order_table::with_order` and T-6460's `set_answer_first(false)`), and the probe prints both train-work rows and both
step tables in one run. Stop if the cut's median is not below master's path, or the step it cut did not drop. Then the
bench builder (Sonnet) runs edit_bench `--only stop --steps --runs 3` on the tree and master back to back in one
session, as below; a figure shift on NYC goes to Anita (CLAUDE.md "Performance"). The switch goes when T-6454 closes.

VERDICT (L2): simplest

## Landing 1 (landed 12-14, notes/T-6454.md)

Read-only planner, 12-14, master b72a714fe. Nothing was built or run. Figures are the per-click records of the two
newest boblovespi edit_bench runs (12-14, same save and flags, `--only stop,burst --steps --runs 3`):
artifacts/trainworld/editbench/splits/de5b68cb+changes@20261214051548-2924.json (master, T-6426's m side) and
f217550d+changes@20261214052757-26944.json (joins off), with 7c8aa718+changes@20261213193543-30344.json (12-13) as a
check. Paths are under `trainworld/` unless they say otherwise.

## Where a single click's wait goes (measured)
Single clicks (remove and add, 12 samples over the two 12-14 runs), first frame ("shows" = panel rows) 1.31-2.39 s,
median about 1.4 s. Steps from `split.steps`, medians:

| step | ms | share of shows |
|---|---|---|
| worker `apply` (the sim's `toggle_stop`, one number, no split) | 1,040-1,210 (one 1,950) | about 78% |
| rows out (rows state; `sEdges` 165-225 of it, `nEdges` 0) | 180-235 | about 14% |
| rows taken and drawn on the page | 55-100 | about 5% |
| page, queue | 5-50 | 1-3% (one 990 queue behind a hover) |

The line path ("built") comes 0.3-0.9 s after that (network wait 0.2-0.6, take 0.06-0.24, draw 0.08-0.15). Remove and
add cost the same apply (remove 1,039-1,213; add 1,065-1,678), though an add also picks a slot.

**No record splits the 1.1 s apply.** Its parts, from the code (`lines.rs#toggle_stop` -> `take_stop`/`add_stop` ->
`platforms.rs#commit_runs` -> `commit_line_in`):
1. Re-order: `order_table.rs#quickest_runs` (hop table, solve, up to 3 router-priced orders).
2. Routing: `commit_order` -> `route_on_track`, `crossovers.rs#run_line_turnbacks_kind` (sketch, `lay_line`, cleanup),
   `with_detour_offer` for an add.
3. Train work: `edits.rs#run` -> `history.rs#apply_paid` -> services (`update_scoped` weekdays, `mirror_weekend`,
   `services_settle` over `sharing_closure`, placing, `retime` of the redone cluster), then `edits.rs#settle`.

## Leads, ranked by seconds a player would get back (inferred, not measured)
1. **Train work, about 0.6-0.9 s of the 1.1 (55-80% of the wait).** Her NYC save (own track per line) does the whole
   native stop click in 78-200 ms (T-6399's scan, line 1, 49 stops, longer than line 5's 41), so routing a long line is
   not slow by itself; what grows with interlining is the cluster and closure the train work redoes. T-4441 found train
   work 139 of 152 ms of a click on a shared trunk. A grouped burst click (3 clicks, one commit) costs about one lone
   click's apply: the per-commit work dominates, the per-click slot pick does not.
2. **Routing repeated, about 0.1-0.3 s (10-25%).** The edit's own order is routed 2-3 times and a winner twice
   (T-6399-diag "Work done twice"); turnbacks sketch and route again.
3. **Rows state, 0.17-0.22 s measured (about 14%).** `clockMain.ts#buildState(true)` -> `stateRows.begin`
   (`lines_info`, the touched reads), app side. Separate Astra lead.
4. **Hop table dropped per click (T-6320's lead), under 0.01 s.** A cold table is 1.5 ms natively on NYC line 1 (98
   searches, T-6399.md). Not worth a landing.
5. Not a lead on the bench but worth knowing: `clockEdits.ts#withAutoFast` runs the click 2-3 times when the click
   flips the line's high-speed share across 0.5 (boblovespi has two high-speed lines). Rare, so not ranked.

Lead 1's share is inferred, and its fix depends on which part of train work it is. So the landing below splits the
click first, natively, on this save; the cut is the follow-up the split names (sized at the end). Planning the cut
now would guess which of five service steps to change.

## Simplest model and invariant
**Invariant: one run on boblovespi's save says, for the bench's own click, how many ms each of re-order, routing and
train work takes, and they add up to the whole click within the run's own spread.** Nothing is stored. Why nothing
simpler: edit_bench's `work.apply` is one number from the page, and a browser split would need timers in production
code (T-4441's patch, which never landed); a native ignored test calls the existing entry points one at a time.

## L1: the split probe (Neon, sim test only, about 35 min)
1. `sim/src/track/wasm/scan_tests.rs#t6454_click_split_probe`, `#[ignore = "requires boblovespi's save"]`, beside
   `belgrade_stop_probe`, save from `T6179_SAVE` (agent_cargo `--save`). Line: the rail line with the most stops,
   lowest id on a tie, and its middle stop (`stops[n / 2]`), the pair edit_bench's single clicks use; assert 41 stops
   so a changed save fails loudly, print line and station. `set_cash(1e9)` as the other probes.
2. For the removal, then the add back (each from its own fresh `load_real`; 3 repeats; print each and the median):
   - whole: `toggle_stop`, with `take()` scan counts (RouteCycle) and `HopTable` searches;
   - without re-order: the same click inside `order_table::with_order(false, ..)`; re-order = whole minus this;
   - routing: `dry(false, |a| a.toggle_stop(..))` on a fresh load (dry skips the re-order and all train work:
     `commit_line_in` skips `quickest_runs` when dry, `run` goes to `dry_commit`);
   - train work: on a fresh load, `run(Op::Line { id, data: Some(after) })` with `after` the line data the whole
     click left (read with `line_data` after it). Assert the click laid no piece (edge count unchanged); if it did,
     print that and skip this row (the laid crossovers would be missing);
   - rest: whole minus re-order, routing and train work (detour offer, `check_detour_offer`, the rest).
3. The same five rows on `T-007-real-nyc.save` line 1, station 38 (edit_scans_real_nyc's pair) in the same run, as
   the own-track reference.
4. Results to notes/T-6454.md: the table (ms, share of whole) for both saves, scan counts, and which part is biggest.

**Stop rules (all within this one run):** (a) the rest row on boblovespi is bigger than the biggest named part: stop
and report (an unsplit part dominates; the subtraction is wrong). (b) boblovespi's train work is not above NYC's in
the same run: report (the interlining reading is wrong; lead 2 moves up). No speed figure is compared with a fixed
number.

## Readers, from a search (the probe reads only; one owner each)
| What | file:line | Owner |
|---|---|---|
| `toggle_stop`, `take_stop`, `add_stop` | wasm/lines.rs:288, :391, :403 | lines.rs |
| `commit_runs`, `commit_line_in`, `commit_order` | wasm/platforms.rs:840, :858, :878 | platforms.rs |
| `quickest_runs`, `with_order` (cfg(test)) | wasm/order_table.rs:421, :205 | order_table.rs |
| `run_line_turnbacks_kind`, `with_detour_offer` | wasm/crossovers.rs:1685, :1672 | crossovers.rs |
| `run`, `settle`, `dry`, `dry_commit`, `undo` | wasm/edits.rs:44, :345, :1215, :1244, :1153 | edits.rs |
| train work: `apply_paid`, `services_settle`, closure | world/history.rs:71, :1284, :1294 | history.rs |
| `update_scoped`, `retime` | service/build.rs:659; timing.rs:280 | service, timing |
| hop table drop | wasm/kept.rs:485 `note_model_change` | kept.rs |
| `load_real` | wasm/mend_tests.rs:758 | mend_tests.rs |
| app's apply and its type flip | app/src/workers/clockEdits.ts:179 `apply`, :71 `withAutoFast`, :445 toggleStop | clockEdits.ts |

## Deletes
- Nothing. The probe stays ignored (as `belgrade_stop_probe`): each follow-up cut reruns it against master's numbers
  in the same run.

## What the player will see
Nothing: L1 is a test. The follow-up cut is what the player feels.

## Not asked for
- Should a stop click show its new stop list before its train work, as placing a station already does (T-4272's
  answered edits)? The list would change at once on any save; the line's trains and round trip in the panel would
  update with the line on the map, and a click would never be refused for money (cash can go below zero, as after a
  station). It would take most of lead 1 off the first frame, whatever its parts. Two landings, sim and app.
- Should Edit stops skip the high-speed type check until you leave the tool, so no click is ever made twice? A line's
  type would then change when you finish editing, not mid-edit.

## Edit time and derived state
- No production code changes. The probe loads the save about 25 times natively (a few minutes, one agent_cargo run).
- Derived state: none.

## Production files
- `trainworld/sim/src/track/wasm/scan_tests.rs#t6454_click_split_probe`
- `trainworld/notes/T-6454.md` (results)

## Done command and fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --lib t6454_click_split_probe --save artifacts/trainworld/scratch/t6238/fetched/trainsworld-new-york-boblovespi-day-511.save --ignored --nocapture`
  (the shared fetched copy; agent_cargo refuses a save in Downloads). Fixture: `belgrade_stop_probe`'s `measure` and
  `load` helpers; NYC from `edit_scans_real_nyc`. Then `node trainworld/checks/gates.mjs --change tooling`.
- No bench: no speed change. Benchmark runs: 0.

## Follow-ups the split picks (one task each, by landing)
- **Train work biggest (expected):** split it once more with T-4441's timers (notes/T-4441/instrumentation.patch and
  drive.mjs, Node, never lands; rebased on master) on this save, then cut its largest step: the weekend copy
  (`mirror_weekend` + `place_weekend`, a third of the work in T-4441), `retime`'s redone cluster, or the two capacity
  updates. Split about 45 min (Neon), the cut 60-90 min (Neon), sized from that split.
- **Routing biggest:** route a click once: the commit takes the route `quickest_runs` or `best_runs` already priced
  instead of routing it again (one owner: the priced `LineData` goes to the commit). About 70 min, Neon.
- **Rows state** (lead 3, app, measured 14%): what `stateRows.begin` reads per state on 85 lines; about 45 min, Astra.
- Each cut's stop rule: the bench builder (Sonnet) runs `bench_hold.ps1 -Cores 4 -Run "node trainworld/tools/edit_bench.mjs --save C:/Users/anita/Downloads/trainsworld-new-york-boblovespi-day-511.save --only stop --steps --runs 3"`
  on the tree and on master back to back in one session (n is 3, and T-6426 saw +35% between runs, so never across
  sessions). Stop if the tree's single remove or add panel rows median is not below master's in that session; then
  rerun the probe on both and report the split.

## Estimate
From launches and landings: T-6342's first probe run 20 min (Astra), T-6273 27 min, T-4441's measurement about an
hour with a Node driver. L1 is one ignored test about 70 lines, one native run on a big save and a note: about 35 min,
Neon. No bench.

VERDICT: simplest (for the split; the cut is planned from its numbers)
