# T-6243 plan: an old save's passing tracks laid in halves, never one station at a time

Written against master a776bb5de. Paths are under `trainworld/sim/src/track/` unless they start with `sim/` or
`docs/`. Test save (her community save, 12-11, docs/test-scenes.md "Her saves"):
`C:\Users\anita\Downloads\trainsworld-a-realistic-united-korea-gloomilktea-day-1737.save`, copied by the worker (or
the orchestrator at launch) to `artifacts/trainworld/scratch/<tree>/fetched/` and read from there.

## Master's figure on her save (planner's run, 12-11 22:00, native, 4 other cores claimed)
`T6179_SAVE=<her save> T6179_SECS=3600 agent_cargo.py test t6179_day324_loads_in_time -- --ignored --nocapture`:
- Whole `TrackApi::load` **1263.9 s**. 565 stations carry the old bit; all 565 have passing tracks after (by platform
  count; the batches name 559 taken, so 6 were refused by `passing_ops` and gain a platform another way, as day-324's
  3086). No I1, I2 or I5 break.
- **Both batches broke a line.** One edit for 559 stations (gather 33 s, edit 76 s) broke lines; their 129 stations were
  left out and one edit for the other 430 (gather 24 s, edit 49 s) broke other lines, so all 559 went one at a time:
  **856 s, 68% of the load**, 1.5 s each. Every one of them was kept one at a time: no single station breaks a line;
  only many together do.
- The rest: mending old lines 180 s (147 lines), the reload after it 39 s, everything else about 6 s.
- Rail lines broken after the load (79, master's set to compare against): 3, 6, 9, 11, 14, 17, 18, 23, 24, 31, 33, 34,
  35, 44, 46, 55, 59, 60, 61, 64, 65, 68, 69, 70, 71, 76, 78, 79, 80, 81, 82, 84, 85, 86, 87, 89, 90, 94, 95, 96, 97, 98,
  100, 101, 102, 103, 104, 105, 106, 110, 111, 114, 115, 116, 117, 118, 119, 120, 121, 122, 125, 130, 132, 134, 135,
  136, 139, 140, 141, 143, 145, 148, 151, 152, 153, 156, 157, 158, 160.
- **Live has neither step**: `git grep` finds no `lay_old_passing` and no `mend_cycles` in v0.4.7.2. So even a passing
  step that never breaks (one edit, about 110 s here) plus the mend (180 s) and its reload (39 s) leave the beta
  about 5.5 min natively behind live on this save, about 8 in the browser (T-6179's WASM ran about 1.5x native). This
  task can take the 856 s away; it cannot reach live's time on its own (stop rule).

## Simplest model and invariant
- **Invariant: no station's passing tracks cost a whole edit of their own unless a set holding it broke a line; the
  number of edits grows with the breaks, not with the stations.** A set of stations is laid as one edit. If that edit
  breaks a line in `ran` (or is refused), it is undone and the set is split into two halves in id order, each tried
  the same way on the network the one before it left. A set of one that breaks a line loses its passing tracks (only
  the bit goes: track-and-service.md "Passing tracks", "laid free as real track where it fits"; track-rules precedence
  "existing rails/routes staying put" above anything automatic). Everything that lays without breaking a line that ran
  is laid.
- **Cost model, from the figures above**: an edit costs about 1.3 s plus about 0.19 s per station in it (gather
  included). Halving costs about 0.19 s x n per level that still breaks, plus 1.3 s per edit. If halves of about 16-64
  stations hold, that is about 340-620 s against 856 s plus the two failed batches' 182 s; if only singles hold, about
  twice today's. The probe (step 1) tells which before step 2's run.
- **Why halving, not the suspect list.** The list (stations on the broken lines) guessed a cause, and on this save the
  guess failed: leaving the 129 out made other lines break. Halving needs no guess, and it replaces the suspect list,
  the second batch and the one-at-a-time loop with one rule.
- **Why not (b), fixing why many cuts in one edit break a line one cut keeps.** Unknown yet. Two leads, neither proven:
  `CYCLE_SETTLE_MAX` (params.rs, 200,000 states) cutting off `route_cycle` in `rederive_ops` (world/impact.rs) when a
  line must route afresh; or a piece cut by two stations in the same batch (the second cut lands on a piece the first
  made: Korea has runs of consecutive station ids, 1729-1745, likely on one line), so the line's path can't be carried
  across both and routes afresh. Step 1's probe records which, for a cause task. Fixing either changes every edit's
  routing, so it is not cheap and certain tonight; halving stays right whatever the cause.
- **Why not (c), the stations on broken lines lose only the bit.** Fewer edits (peel the broken lines' stations each
  round), but on this save at least 129 stations that keep their tracks one at a time would lose them: a rule players
  reason about, Anita's call (T-6179 plan). It goes to her only under the stop rule below.
- **Why gather again for each half.** Each station's ops read the network the ones before it leave, and their fresh ids
  depend on that order; after one half is laid the other half's ops differ.

## Steps
1. **Probe, then the test.** In load_timing_tests.rs move `t6179_day324_loads_in_time`'s thread-and-wait part into one
   helper `load_waited(path, secs)`; it and a new `t6243_korea_loads_in_time` (her save's path above under
   artifacts, `T6243_SAVE` overrides it; wait `T6179_SECS`, default 3600 for this one) each only name their save.
   With a temporary probe in `lay_old_passing` (printing, per batch edit: its size, the lines it broke with their
   `check_line` issue, and for each broken line how many stations of that batch cut a piece its path ran on), run
   the new test on master's code, stopping after the two batches (the probe may end the load there). Write the
   probe's lines and which lead they support into notes/T-6243.md. The probe goes before the report. Master's whole
   figure is the planner's above; no second 21-minute master run unless step 3's figure comes within a third of it.
2. **passing.rs `lay_old_passing`**: keep the bits-off edit, `rates`, `ran` and the rates put back. Replace the `batch`
   closure, the second batch and the suspect loop with one private recursive `lay_passing_set(&mut self, ns, ran) ->
   usize`:
   - `passing_batch(ns)`; nothing taken: 0.
   - one `apply_rerouted(Op::Batch(ops), true)`; refused, or a line of `ran` failing `check_line` after it: undo with
     `apply_rerouted(inv, false)` as the closure does today.
   - kept: how many it took. Broken with one station taken: 0. Broken with more: split the stations taken (not `ns`:
     those `passing_ops` refused are refused again) into first and second half in id order; return the two calls'
     sum, first half first.
   - progress: keep "passing tracks: one edit for {n} stations" per edit (the text changes with n, so each posts), so
     a diagnostics export shows the edit count; drop "passing tracks one at a time".
   - rewrite the doc comment's T-6179 lines to the halving rule.
3. **Delete** `lay_one_passing`, and the per-station lines in `passing_batch`'s return (below).
4. **Timed run** of `t6243_korea_loads_in_time` after the change, and `t6179_day324_loads_in_time` once (day-324 never
   broke: still one edit for 686 stations, its time near T-6179's 116.9 s).
5. **notes/T-6243.md**: the probe, both timings, the per-part log, edits made. No rule doc changes.
6. **Changelog**: one raw item, `--fix`, area loading, `--note "fixes unreleased T-6179"` so the batch pass folds it
   away: "A big older save with passing tracks no longer sits at 0% for 20 minutes while it loads."

**Stop rule** (goal: "loads on the beta about as fast as on live, keeping its passing tracks"):
- Edits: the "one edit for" steps in the after-run's log may be no more than the halving bound for the stations that
  lost their tracks (about 2 x lost x log2(559) + 1, or, with none lost, as many as the probe's break depth needs); more
  means a bug: stop and report.
- Time: the after-run's passing step (from "passing tracks: clearing old bits" to "settling lines") beside master's
  1038 s (two batches plus 856 s one at a time), and the whole load beside 1263.9 s, each as a share. If the passing
  step is not clearly below master's, stop and report the probe: the cause task comes first.
- Against live: the orchestrator's builder runs one `perf_bench compare` of a v0.4.7.2 build against the tree's build on
  this save (copied to `artifacts/trainworld/perfbench/saves/korea-day1737.save`). Report the tree's load as a share
  of live's. The expected result, from the figures above, is still minutes behind live, mostly the mend: report it,
  and propose the mend as its own task; don't start it here. If the passing step alone still takes longer than live's
  whole load, add `Ask Anita:` whether stations whose half breaks a line may lose their passing tracks (only the bit).
- Kept: stations with passing tracks no fewer than master's 565, or each one listed with why. No rail line broken that
  is not in master's 79 above.

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `lay_old_passing` | world/load.rs:92 (`reload_with`, load only); overtake/tests.rs:512 (asserts 0 laid for uneven joint layouts: unchanged, a refused set lays 0) | passing.rs |
| `lay_one_passing` | passing.rs:475 (the suspect loop; deleted with it) | passing.rs, deleted |
| `passing_batch` | passing.rs:448 (the closure, becomes `lay_passing_set`); overtake/tests.rs:48-49 `passing_on` (asserts every station taken, mapping `x.0`) | passing.rs |
| `rail_lines_at` | passing.rs:342 (`outer_plat_ops`, stays), :494 (`passing_batch`, goes) | passing.rs |
| `apply_rerouted` | unchanged; called once per set tried | world/reroute.rs |
| progress steps of `lay_old_passing` | sim/src/progress.rs (native log, wasm `twLoadStep`); diagnostics and the load failure text only | passing.rs |
| `t6179_day324_loads_in_time` body | wasm/load_timing_tests.rs:45 (becomes `load_waited`'s first caller) | load_timing_tests.rs |

- `passing_batch` returns each station's lines only for the suspect list. With the list gone its return is the ops and
  the stations taken, and `passing_on`'s assert compares the stations directly.

## Deletes
- `lay_one_passing`.
- In `lay_old_passing`: the `batch` closure, the second batch of "the rest", the suspect list and the one-at-a-time loop.
- `passing_batch`'s per-station lines (`rail_lines_at` call and the tuple), and the `.map(|x| x.0)` in `passing_on`.
- The step 1 probe.

## What the player will see
- Her Korea save, and any big older save with passing tracks at many stations, gets past "Loading 0%" in a few minutes
  instead of 20 or more; still slower than on live, since the beta also mends old lines on load.
- Stations keep their passing tracks as before. A station whose passing tracks would stop a line that ran loses them,
  as today; which ones may differ slightly from one-at-a-time laying, since each half is laid on the network the half
  before it left.
- No new player text: the progress steps are diagnostics.

## Edit time
- Load only (`reload_with` with `load`); no change to edits or previews.
- Whole-network work per edit (`Frozen::capture`, rerouting, the check of every `ran` line) is unchanged; edits go from
  one per suspect to one per set tried. No whole-world scan is added inside a loop over stops, pairs or lines.

## Derived state
- None. Nothing new is stored; the bit is cleared before laying, as today.

## Production files
- trainworld/sim/src/track/passing.rs#lay_old_passing#lay_passing_set#lay_one_passing#passing_batch
- trainworld/sim/src/track/overtake/tests.rs#passing_on
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t6179_day324_loads_in_time#t6243_korea_loads_in_time#load_waited
- trainworld/notes/T-6243.md
- Read only: world/reroute.rs, world/impact.rs, net/cycle.rs, world/load.rs, sim/src/progress.rs.

## Done command, tests, fixture
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`: `passing_on`'s callers and
  `joint_station_with_uneven_layouts_refused_passing_tracks` (overtake/tests.rs) pass unchanged.
- `T6179_SECS=3600 venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6243_korea_loads_in_time -- --ignored --nocapture`
  after the change (the printed lines land in `trainworld/sim/target/agent-test.log`): whole seconds and the passing
  step beside master's above as shares; the "one edit for" count within the bound; stations kept and lines broken
  against master's.
- `T6179_SECS=600 ... test t6179_day324_loads_in_time -- --ignored --nocapture` once after: one edit for 686 stations,
  the same broken lines as T-6179's final run.
- `node trainworld/checks/gates.mjs --change fix`.
- No game run and no WASM build in the tree: the change is inside one Rust function on the load path and the progress
  hook is unchanged; the `perf_bench compare` (orchestrator's builder) opens the save in a browser on the tree's build.
- Fixture: her save; `load_real` (wasm/mend_tests.rs) through the existing harness. No unit test: no small scene is
  known where a batch breaks a line one station keeps (T-6179 found none); her save is that scene.
- Budget: the "Loading, memory" row; the one benchmark run is the `perf_bench compare` against v0.4.7.2 on this save.

## Estimate and builder
- Similar: T-6179's final run 132 min (batch, progress hook, WASM, game run, review fixes), its stage 1 34.8 min, a
  follow-up 12.7 min; T-6146 about 33 min over two runs. This is one function rewritten and one deleted, a test
  helper split, a probe run of about 5 min and an after-run of about 6-12 min natively, plus two cargo builds.
- **About 70 min.**
- **Builder: Gemini Neon** (track work), or resume the T-6179 builder (Opus) if still addressable: it knows the harness.

VERDICT: simplest for tonight's landing (halving keeps every passing track one at a time keeps, at far fewer edits when
halves hold). Not enough for the goal: live parity needs the old-line mend (180 s here) and the cause of the batch
breaking (step 1's probe) as their own tasks; "stations on broken lines lose only the bit" is simpler but is her call.
edit time ok
derived state: none
visible: big old saves with passing tracks load in minutes, not 20+; still behind live while the mend runs on load
gaps: the halving cost depends on the unproven cause; if only singles hold it is about twice today's (stop rule catches it)
