# T-6332 plan: old saves' two-way lines get a return run before mending (A), old rings that run one way load One way (C)

**Mid-build call (orchestrator 15, 12-12, from notes/T-6332-diag.md):** in the fill loop, `kept` means the stored return
passes the strict check (`check_route_with` and `line_gap(..., line_legacy_ends(l))` is none), since old loads run it
with `cycle_lenient` on. Invariant A: after `reload_with`, every two-way open line that fails the strict check has a run 1.

Written 12-12 against master 0ae35587f, read only. Paths under `trainworld/sim/src/track/` unless they start with
`trainworld/`. Rows: R76 (filled in), E26 (unchanged), R62 (reused). Sources: notes/korea-lines-2026-12-12.md, the
t6332 probe (tree t6332, test `t6332_korea_cycle_probe`) on the Korea day-1737 save.

## What the probe showed (Korea day-1737)

Logs: `artifacts/trainworld/scratch/t6332/probe-default.log`, `probe-highcap.log` (wrapper output only: timings),
`probe-highcap-test-output.log` (the per-line prints, copied from the tree's `sim/target/agent-test.log`). **The
default run's per-line prints were overwritten by the high-cap run** (the tree keeps one test log); a rerun was not
possible from the planner. Group A, C and D prints do not depend on the budget; for B the default figures are
T-6274's (notes/korea-lines-2026-12-12.md). Broken after the 2,000,000 load: 6 9 11 14 23 24 44 66 76 78 79 87 100 117
125 141 148 151 152.

| Line | Group | What the probe printed | Verdict |
|---|---|---|---|
| 9 | A | runs [2, 0], no stored return, no cycle input, in `stopped_links` | confirmed (T-6111 link-broken line) |
| 23 | A | runs [35, 0], no return, no cycle input, NoWayBack | confirmed |
| 76, 78 | A | runs [10, 0] / [9, 0], ends 6514 and 306, no input, NoWayBack | confirmed |
| 79 | A | runs [16, 0], ends 1741 and 6514, no input, NoWayBack | confirmed |
| 117 | A | runs [12, 0], ends 6514 and 3516, no input, NoWayBack | confirmed |
| 60, 105 | B | not broken and not mended at 2 M, no cap print | budget: close **on existing track** at 2 M |
| 61 | B | mended at 2 M; existing-track search still capped twice at 2 M (layer 68/68) | budget: candidates close under 2 M |
| 97 | B | mended; existing-track search capped at 2 M at the turn (layer 18/36, turn 18) | budget, as 61 |
| 143 | B | mended; existing-track search capped at 2 M one stop past the turn (32/62, turn 31) | budget, as 61 |
| 153, 158, 160 | B | mended at 2 M, no cap print | budget |
| 6, 14 | B (corrected) | still NoWayBack at 2 M with input and both runs, **no cap print**: the search ends with no cycle | not budget; both end at 1741 and 768, as room line 11 does |
| 125, 151, 152 | C | Circle, set both ways, runs [63/45/53, 0], a one-way piece on each path, NoLapBack | confirmed: the return lap would run a one-way piece backwards |
| 87, 141 | D | saved running (`saved_broken=false`), now LinePath at path index 314 / 847; not shunt, not stop match | confirmed: run 0's own path breaks during the load |

Counts: **A 6, B 8 budget + 2 not budget, C 3, D 2.** Also seen: lines 46 and 96 (mended at both budgets) run
existing-track searches that cap at 2 M too (46 four times, 96 twice), stalled at the turn.

**Load time** (whole test: decode, load, prints; 4 held logical cores, one run each): default 178 s, 2 M cap 342 s,
**+164 s, about 92% more**. Most of it is likely 11 existing-track searches that cap even at 2 M (about 20 M extra
states spent learning nothing), not the six lines it mends.

## Simplest model and invariant

- **A. Store once:** after a load, **every two-way open rail line stores both runs' stops.** Today the load's writer
  pass (`TrackWorld::reload_with`) already works out the missing run 1 (`autofill_in` / `seed_empty_lap1`) but throws
  it away unless a cycle closes on existing track, and `CycleInput::of` returns None for an open line without run 1,
  so the mend's `lay_line` never searches. Keep the fill whatever the routing says. Nothing in the mend or the router
  changes, and every later reader (the mend, T-6299's legacy-end trials, the panel) sees an ordinary line.
- **Invariant A:** a rail line with a path that is neither one-way nor a ring has a non-empty run 1 after
  `reload_with`. Runs change only for lines that close no cycle on existing track (they are stopped at that point), so
  no running line moves.
- **C. R76, reusing R62's rule:** after the old-save mend, a ring set both ways still stopped with `NoLapBack` goes
  through `close_way` (R62: both ways routed on existing track, else One way if one lap routes). After the mend, not
  before, so a ring the mend gives both ways with a crossover keeps both ways (routes staying put beat looks).
- **Invariant C:** after an older save loads, no rail ring is stopped with `NoLapBack` whose single lap routes on
  existing track. In play E26 holds as today.
- **Why nothing simpler works.** Filling in `migrate_runs` or `CycleInput::of` would change run 1 for lines that run
  today (the writer pass then skips its own fill, so their platforms could differ). A helper in `mend_one` (the note's
  first idea) works but repairs derived state per mend, needs its own rollback, and collides with T-6299's rewrite of
  `mend_one`. For C, setting One way in the writer pass (before the mend) would flip rings the mend mends both ways.

## Changes

- **world/load.rs `TrackWorld::reload_with`** (the fill loop, today load.rs:51-77): fill the empty run (the existing two
  branches) before the "run 0 passes" guard, with the path hint only when run 0 passes (else no hint, as
  `CycleInput::filled` does). Then: run 0 fails, or `on_track` returns false: store the filled data through `set_line`
  when its runs changed and the line is open (not a ring: L7 keeps a ring's empty lap 1), and set `fill_ops`. The
  success branch is unchanged. Line 9 (run 0 fails) is covered by the same rule.
- **wasm/mend.rs `mend_old_cycles`:** after `mend_cycles`, before the fleet is restored, call the new step below; the
  rings it sets join `mend.mended` (id order), so `stopped` and the load notice no longer list them.
- **New: wasm/mend.rs `one_way_old_rings(&mut self, lines: &[u32]) -> Vec<u32>`:** each of `lines` still broken with
  `check_line == NoLapBack`: its `line_data` through `close_way`; where that set One way, sketch the `Op::Line` off the
  history as `mend_one`'s rollback branch does. Returns the lines set.
- **wasm/lines.rs `close_way`:** visibility only (`pub(super)`), so R62 and R76 share one copy of the rule.
- **Docs:** docs/track-rules.md R76 code and check cells; docs/track-and-service.md the load paragraph at "On load and
  reload (`Network::keep_backs`)": a two-way open line whose return closes on no existing track still stores its return
  run's stops, for the old-save mend. DECISIONS.md Track: A stored in the writer pass, C after the mend.

## Readers, from a search (master)

| Thing | Readers | Owner |
|---|---|---|
| stored run 1 of an open line | net/cycle.rs:114-122 (`CycleInput::of`), :61; world/load.rs:53, :62, :65; wasm/turns.rs:458, :479; wasm/mend.rs:67-71 (`ran` via `check_line`); net/validate.rs:315, :332; runs.rs:150; wasm/platforms.rs:170, :211, :215; wasm/lines.rs:1036; perdir.rs:465, :519; world/impact.rs:47, :89; save/encode.rs:1220, :1243 | net/edit.rs `set_line`, filled by world/load.rs `reload_with` |
| `line_one_way` | net/edit.rs:433, :480; net/store.rs:633; save/decode.rs:366, :372; save/encode.rs:412; service/build.rs:445, :494; world/impact.rs:217 | net/edit.rs `set_line` |
| `close_way` | wasm/lines.rs:57, :89 | wasm/lines.rs |
| `mend.mended` / `mend.stopped` | wasm/mend.rs:76-86; wasm/saves.rs:267-272 (`load_mended`, `load_stopped`) | wasm/mend.rs |

## Deletes
None. The probe (tree t6332) is thrown away with its tree; it never lands.

## What the player will see

An older save opens with the same loading steps. On Korea day 1737, six two-way lines that stopped because they had no
return trip are now searched like any other: each gets a turnback crossover where one fits, free and built, and runs
with its saved trains. Where none fits they still stop, unless T-6299 (landing first) lets them turn back without a
crossover. Three rings set both ways over track that only goes around one way load as One way and run one lap,
instead of stopping. The list of stopped lines after loading is shorter. Current saves, new games and edits behave as
today; a ring broken in play still shows broken. No new text. Changelog (area track, `--fix`): "Old saves: lines saved
without a return trip, and rings whose track only goes one way around, run after loading."

## Edit time and derived state
- No edit, preview or per-edit work changes. Load: `set_line` once per filled line (cheap), plus the mend's searches
  for the six A lines (the mend's usual cost per line, about 1 s each from T-6252), and one existing-track route per
  stopped ring.
- Derived state: none. Run 1 is stored once; nothing repairs it later.

## Tests and done
- **Korea, `#[ignore]`, run by the orchestrator:** `t6332_korea_old_lines` in wasm/mend_tests.rs (fixture: `load_real`,
  `save_net` there, save via `--save`). Shows: lines 9, 23, 76, 78, 79, 117 each have a cycle input after the load;
  rings 125, 151, 152 are One way and not broken; prints `load_mended`, `load_stopped` and the load seconds.
  Command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --save ../../artifacts/trainworld/scratch/t6243/fetched/trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save t6332_korea_old_lines -- --ignored --nocapture`,
  on the untouched tree first, then after, in one session.
- **Hand, A:** `t6332_old_line_without_return_is_mended`: `old_save()`'s line 0 with run 1 cleared and no return,
  saved, loaded at `OLD_CYCLES`. Premise (untouched tree): line 0 in `load_stopped`, not mended. After: mended,
  running, built crossovers, saved trains.
- **Hand, C:** `t6332_old_ring_on_one_way_track_loads_one_way` in wasm/loop_way_tests.rs, from
  `t6122_both_ways_ring_on_one_way_track_is_broken`'s shape (triangle, ring both ways, AB one way), saved and loaded at
  `OLD_CYCLES`: One way, running, in `load_mended`; loaded at `LEVEL`: still broken `NoLapBack`, Both ways (E26).
- Each hand premise gets one try; if it does not reproduce, drop that test and rely on Korea.
- `agent_cargo.py test --full` (routes move for these lines); `node trainworld/checks/gates.mjs --change fix`.

## Stop rules (Korea against the untouched tree in the same session)
- A premise fails on the untouched tree: stop.
- A rail line running in the untouched run is broken after, or a line not in A or C changes runs or path: stop, list.
- A ring set One way that was not stopped `NoLapBack` in the untouched run: stop.
- Any existing test fails (t6122's, t6270's, t5668's, t5414's included): stop and ask with expected and got.
- Report, not a stop: A lines mended, still stopped and why (capped, room); load and "mending old lines" seconds before
  and after.

## Production files
- trainworld/sim/src/track/world/load.rs#reload_with
- trainworld/sim/src/track/wasm/mend.rs#mend_old_cycles#one_way_old_rings (new)
- trainworld/sim/src/track/wasm/lines.rs#close_way
- trainworld/sim/src/track/wasm/mend_tests.rs#t6332_korea_old_lines#t6332_old_line_without_return_is_mended (new)
- trainworld/sim/src/track/wasm/loop_way_tests.rs#t6332_old_ring_on_one_way_track_loads_one_way (new)
- trainworld/docs/track-rules.md (R76), trainworld/docs/track-and-service.md, trainworld/DECISIONS.md

## Order, overlap, estimate
**Land after T-6299.** It rewrites `mend_one`, adds `keeps_mend` and a third list to `mend_old_cycles`, and touches
wasm/lines.rs near `close_way`'s second caller; this plan avoids `mend_one`, `lay_line`, `route_cycle_in` and
`search`, and its only shared function is `mend_old_cycles` (one added call). world/load.rs is not in T-6299's tree.
With T-6299 in, any A line whose real search fails gets T-6299's turnback without a crossover, so all six should run.
Estimate: like T-6270 and T-6122 (small load-path fixes) plus two Korea loads of about 5 min each: **about 75 min of
one agent. Builder: Astra** (track work; Neon if Astra is busy).

## What B needs instead of a load-time retry (T-6333)
The bigger budget does close 8 of the 10 B lines (60 and 105 on existing track; 61, 97, 143, 153, 158, 160 with
crossovers), but raising it for the whole load costs 164 s on Korea (+92%), far past the 20%-of-0.4.7 goal, and a
targeted load-time retry was not measured. Two things change the picture: T-6299, landing first, will most likely run
these lines on a turnback without a crossover (a permitted free end turn closes the search early), so the player no
longer sees them stopped; and T-6299's retry after the game shows (`retry_legacy`, sent by T-6300) is the natural place
to spend a bigger budget, costing no load time. So T-6333 should become: after T-6299 and T-6300 land, `propose_cycle`
reports a capped search distinctly from "no cycle", and `retry_legacy` retries a capped line once with a larger cap
(candidate search only; the existing-track search stays at today's cap, since it can't turn back and burns any
budget). First step: re-run this probe on master after T-6299 to see which B lines it left on a turnback. Lines 6 and
14 are not a budget problem; they belong with the room refusals at 1741 and 768 (T-6323, T-6313). Separately worth a
look for load time (T-6324): an existing-track search that cannot get past the turn spends its whole cap, today
200,000 states each time, for lines 46, 61, 96, 97, 143 at least.

## Group D (87, 141)
Both were saved running and break during the load itself: run 0's own path fails at entry or step 314 (line 87) and
847 (line 141), not at a shunt or a stop match, and neither was in `link_broken`, so they broke before the off-track
links were dropped: in `TrackWorld::loaded` (`home_saved`, `migrate_runs`, `merge_old_stations`, `lay_old_loops`,
`lay_old_passing`) or the old-station-ways reload. The mend takes only lines missing a return (or link-broken lines),
so it never tries them. Not a turnback. Next: one probe printing `check_line` for 87 and 141 after each of those steps
names the step; the likely fix follows T-6111's pattern (a line the save had running that a load step breaks goes to
the mend), a separate task.

VERDICT: simplest
