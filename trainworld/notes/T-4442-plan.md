# T-4442 plan: the timing piece in three, so a later click waits behind one part (after T-6750)

Read-only planner p4442, 12-16, master 0f9a945a2 (T-6750 is 715204a89). Nothing built or run. `sim/` paths are under
`trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

## Where it stands, and what the measurements do not say
- Before T-6750, a slow later click on her Asia save waited behind `rows: read` (139-243 ms) and `settle: timing`
  (106-152 ms) (notes/T-6717.md; median later click 207 ms). On T-6750's tree (notes/b6750.md, one run, held cores 54-62%
  busy) no later click waited behind `rows: read`; the only worker waits were `settle: timing` 108, boarding steps 12,
  trains noted 12. But those confirms were 403-628 ms, so most of that run's wait is not split (page side, busy machine).
  The quiet Asia pair T-6750 left owes that split.
- What is inside `settle: timing` has not been measured since T-4449 (11-27: retime 48 -> 13-19 ms natively) and Stage 6
  (12-06, the scoped `own_ends` settle). Since then T-6454 added `spaced_pairs` to the gap pass, which fits a changed
  cluster a second time. So the measurements on master do not say which part of the piece is biggest. Step 1 decides.
- **Launch only if** the orchestrator's quiet Asia pair (T-6750's left) still shows `settle: timing` as the largest worker
  lap behind later clicks. If the page side or another lap is bigger, this plan waits and that one gets planned.

## Step 1 (about 10-15 minutes): the split, and the rule written now
- Copy `artifacts/trainworld/perfbench/saves/asianita-day568.save` into the tree's scratch folder (`--save` takes only
  paths inside the tree or its scratch).
- A temporary ignored test `t4442_timing_split_probe` in wasm/scan_tests.rs, built like `t6454_click_split_probe`:
  `load_real`, `allow_invariant_breaks`, `set_cash(1e9)`, **`a.w.gap_on = true`** (the game's value; tests default to
  off, world/load.rs `gap_on: !cfg!(test)`), **`gap_pass::CHECK` off** for the probe and put back after it (a guard, as
  `t6454_click_split_probe` does: under test it compares every gap pass with a whole one, which would swell G),
  `a.w.retime()`, `settle_owed`. Then four station clicks on edge 1482 placed
  as notes/T-4442/clickprobe.rs places them (`preview_station` on the click's piece, `add_station(2, e, x, y, 200, "")`),
  each followed by `settle_owed_step` one piece at a time, with `take_steps` around the timing piece. Print per click:
  the piece's ms, `rt.gap_moves`, `rt.timing_retime`, `rt.gap_rounds`, `rt.own_end_rounds`, `rt.own_end_settle`, the
  `tm.*` laps, `tw.resources`.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t4442_timing_split_probe --save <scratch copy> --ignored --nocapture`
- Per later click (2-4), median: **G** = gap pass (`rt.gap_moves / rt.gap_rounds`, spaced pairs included), **R** = the
  timing fit (`rt.timing_retime / rt.gap_rounds`), **E** = the piece minus G minus R (`own_ends`, any rounds after it,
  the resources list, `owed_worked`).
- **Rule:**
  - Build Steps 2-4 if the largest of G, R, E is at most 60% of the piece.
  - Stop if one is over 60%: write its inner laps (`tm.lead_in` ... `tm.tail_follow`, `rt.own_end_settle`, rounds) to
    notes/T-4442.md "Stage 7", report Fate: left. That part's own speed-up is the next plan.
  - Stop too if, in the same probe run, the timing piece is under half of the click's owed work (all its
    `settle_owed_step` pieces summed). In the page it is about two thirds (106-152 ms of it against trains noted, services,
    weekend copy and rates together about 40-50), so a smaller share means the page's wait is not this code. Report it.
- Write the numbers to notes/T-4442.md "Stage 7" in every case.

## Simplest model and invariant
- **Invariant: every piece of the owed train work ends at a state a click can be committed on and the work begun again
  from, and the timing is three such pieces: the gap pass, the timing fit, the end stands.** A later click then waits
  behind at most one part, not the whole timing.
- The one stored thing is `Part::stage`. It already counts pieces, and a click between pieces already marks the run
  stale and begins it again with rates put back (`put_back_run`). This adds two stage values. No new flag, list or cache.
- Each seam leaves a state the code already has between "rates and departures" and "timing": settled, with timing not
  yet worked out. After G the gap moves are fresh and the variants old. After R the variants are fresh and the end stands
  old. A restart redoes both from `services_begin`.
- **Why nothing simpler works:**
  - Make the parts cheaper: each click changes the trunk, so the keyed caches (`timing_keys`, `spaced`, `gap_cache`)
    miss on purpose. Keys and hold plans were already cut (T-4441: keys 2 ms; T-4449). What is left is the trunk's own
    fitting, which needs a per-pass profile: that is Step 1's stop branch, not a guess now.
  - Delay the timing in app/: rejected in notes/T-4442-timing-post.md (it adds the delay to every station's built time).
  - Keep variants across clicks: they are worked out from the trunk's run, which each click changes.
- Track rules: none touched.

## Changes (Steps 2-4)
- **world/load.rs `TrackWorld::retime`:** becomes three steps in a row: the gap pass (`clamp_moves`, `gap_moves`), the
  timing fit (`timing::retime`), the end stands (the `own_ends` loop, which still runs `gap_and_time` again per round).
  One function per step, `retime` calls the three, so its other callers stay whole. `gap_and_time` stays for the rounds.
- **world.rs `Part` / `RATES_SET`:** two more stage values after `RATES_SET`, named for the gap pass done and the fit
  done; the doc comment lists the timing's three pieces.
- **world/history.rs `settle_owed_step`:** at `RATES_SET` runs the gap pass, at the next the fit, at the last the end
  stands and then what `services_time` does after `retime` (the resources list, `Dirty`), then `owed_worked`. The stale
  branch and `owed_rejoins` keep `>= RATES_SET` as they are (a click after the settle puts rates back either way).
  `services_time` keeps the whole retime for `services_end` (the whole path); its tail after `retime` moves into one
  helper both use. `owed_piece` returns the new stages as they are.
- **app/workers/clockFollowUp.ts `SETTLE_PIECES`:** "settle: timing" splits into "settle: gap pass", "settle: timing",
  "settle: end stands" (i18n-ignore, diagnostics). `answer_tests` still sees `owed_piece() == 4` first ("the timing
  next" is the gap pass now: keep the assert, reword its message).
- **docs/architecture.md** (the follow-up's "five pieces" sentence): seven pieces, the timing as gap pass, fit, end stands.

## Readers, from a search (one owner each)
| What moves | file:line | Owner |
|---|---|---|
| `Part::stage`, `RATES_SET` | world.rs:238-251; world/history.rs:664, :672-673, :724, :743, :755; world_tests.rs:534, :541 | world.rs |
| `TrackWorld::owed_piece` | world/history.rs:671; wasm/edits.rs:243-245; wasm/tests/answer_tests.rs:343, :601, :608 | world/history.rs |
| `TrackApi::owed_piece`, piece names | app/workers/clockFollowUp.ts:89, :112; app/wasm/track/sim.d.ts:1851 (generated) | wasm/edits.rs |
| `services_time` | world/history.rs:736, :1371 (def :1474) | world/history.rs |
| `TrackWorld::retime` (stays whole) | world/history.rs:388, :1482; world/load.rs:211, :632, :654; wasm/world_data.rs:80; wasm/scan_tests.rs:157; tests: gap_pass_tests.rs (33 calls), timing/tests.rs:130, :279, :493, :498, :574, move_train/tests.rs:269, wasm/move_tests.rs:203 | world/load.rs |
| `settle_owed_step` (one piece; now 7 a run, not 5) | world/history.rs:714 (`settle_owed`), :721 (def); wasm/edits.rs:206, :237; app/workers/clockFollowUp.ts:112; app/wasm/track/sim.d.ts:3007 (generated); tests: world_tests.rs:539; wasm/tests/answer_tests.rs:337-341, :356-359, :445, :599-600, :627-628 (only :359 counts to the end) | world/history.rs |
| `owed_rejoins` (unchanged) | world/history.rs:573, :662; wasm/edits.rs:168 | world/history.rs |

## Deletes
- `t4442_timing_split_probe` (wasm/scan_tests.rs) after its before and after runs; its numbers live in notes/T-4442.md.
- `services_time`'s copy of the post-retime tail (now the shared helper).

## What the player will see
On a big save, placing stations quickly along running track: a later click waits less for the train timing of the
click before it. Maps, lines, timetables and figures come out the same. No new text.
- **Measured:** the timing piece is 106-152 ms in the page (T-6717 pair, 2 runs) and 108 ms on T-6750's tree.
- **Guessed:** split at worst 60/40 by the rule, likely nearer 45% for the largest part, so a click waits behind 50-90
  ms of it instead of 106-152: **about 50-70 ms off, a quarter to a third of a later click's 207 ms wait** (the last quiet
  median, from before T-6750). The quiet pair after landing measures it.
- Changelog: no new item; c699 (later clicks) covers it, with `--note` naming this landing.

## Not asked for
- None.

## Edit time
No new scan, loop or cache. Two more yields per owed run (one `setTimeout` each, a few ms on a station's built time).
A click between the timing's parts begins the owed work again, as a click between the earlier pieces does now: more
total work in a fast click run, never in front of a click; the built time after the last click is unchanged. No
whole-save work per edit or preview.

## Derived state
None new. Between parts the model holds gap moves or variants worked out for the run so far. Every cache the parts
fill (`gap_cache`, `spaced`, `timing_keys`, `timing_memo`) is keyed by its inputs, and a restart begins at
`services_begin` with rates put back, so it reads only entries that still match.

## Production files
- trainworld/sim/src/track/world/load.rs#retime#gap_and_time
- trainworld/sim/src/track/world.rs#Part#RATES_SET
- trainworld/sim/src/track/world/history.rs#settle_owed_step#services_time#owed_piece
- trainworld/app/src/workers/clockFollowUp.ts#SETTLE_PIECES
- trainworld/docs/architecture.md

Tests:
- trainworld/sim/src/track/world_tests.rs#a_run_owed_together_ends_as_one_edit_making_all_of_it
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#a_quick_run_on_running_track_is_worked_out_as_one_edit: the
  :343 message reworded; :359 counts the pieces begun again after the second click and must show **5** (services,
  weekend copy, settle, gap pass, fit, then the end stands as the last), not 3. The count is the only change: the same
  run, more seams. The other asserts stay.
- trainworld/sim/src/track/wasm/scan_tests.rs#t4442_timing_split_probe (temporary)

## Done command and tests
- **The seam test:** `a_run_owed_together_ends_as_one_edit_making_all_of_it` runs its second click after every piece up
  to the last timing part (`1..=` the last stage, not `RATES_SET`), once as now and once with `gap_on = true` in `make()`
  (the game's value; the Shinkansen fixture shares track, so the gap pass runs). Each must equal the run owed together,
  and both undos the rates before the run. Every other existing test passes unchanged, except answer_tests.rs:359's
  piece count (3 -> 5, under Tests).
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (the full suite if any figure moves: it should not).
- The probe again on the tree: the largest timing part per later click, against Step 1's whole piece.
- `agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change fix`.
- **Game run** ("Edit speed" row): `node trainworld/checks/play.mjs` on the tree's Vite, NYC save with `?patch=check` and
  `twPatchChecks(true)`, four stations 300 ms apart on running edge 130, then undo all four (as T-6750's run). All placed
  and named, 1,756 stations after the undos, no `T-4442`, `T-4291`, `T-1540` or `T-4214` check error.
- **Benchmarks are the orchestrator's** (a builder, `bench_hold.ps1 -Cores 4`): NYC clickrun on the tree, and the Asia
  pair tree vs master. **Met when** the largest `settle:` lap behind any tree later click is under 70% of master's
  largest `settle: timing` lap, every click ok on both, same tries, `noPatch` 0. Report later-click confirm median and
  p90 both sides.

## Overlap
Running trees (handoff 12-16): t6718, t6703, t6729, t6751. None names world/history.rs `settle_owed_step`, world/load.rs
`retime` or clockFollowUp.ts in its plan (T-6564-plan.md cites history.rs and load.rs only as readers). Re-grep at launch.

## Estimate and builder
- Similar: T-6750 (+58/-14, Rust and TS, launch 18:17 to landing 19:55 with its bench), T-6717 (+62/-18), Stage 6
  (t4442-retime-opt, world/settle.rs and load.rs, Rust only). Each about 30-45 minutes of worker time plus WASM builds
  and a game run.
- This: Step 1 about 15; Steps 2-4 about 60-80 lines of Rust, 3 of TS and one test loop: about 35; checks and the game
  run about 25. **About 75 minutes**, or about 20 if Step 1 stops it. The Asia pair after: about 40 more, the orchestrator's.
- **Builder: Astra** (sim/ track code and app/).

VERDICT: simplest, for a later click's wait behind the timing piece when no part of it is over 60%; if one is, Step 1
stops the run and that part's own speed-up is the next plan.
