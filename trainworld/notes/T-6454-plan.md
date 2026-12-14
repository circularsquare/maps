# T-6454 plan: where a stop click's second goes on boblovespi's save, then cut the biggest part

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
