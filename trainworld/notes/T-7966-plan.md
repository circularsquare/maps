# T-7966: an undo is answered like the click it takes back

**On hold until T-8006 is in; design being rewritten (orchestrator, 12-27; wins over everything below).** Step 0's counts (notes/T-7966.md): undo itself is cheap (7.0 G on the big save), but it first pays the click's owed train work (39.8 of 46.7 G). Steps 2 and 3 and the cash change are off. Running the settle in rounds that stop and go on failed its check (T-7966-check2.md: state left alive between calls). New model, judged sound by reading (notes/T-7966.md, first 34 lines; sim 60 lines in, about 60 out, app 25, tests 40): with T-8006's way of seeing a waiting click, the settle gives up between rounds, puts its changes back and counts as not begun; an undo then only cancels owed work (step 1). Before building: count the bytes of one capacity copy on the big save (too big: a small part of A comes back); the timing runs to its end; the run at the hold limit can't be interrupted, so steady clicking can't starve it; T-8006's line that owed work can't be stopped changes. Redo stays as it is.


Track lead, 12-26, from the code on master 7707cd079 and `T-7966-diagnosis.md` (by reading; nothing was run). Checked 12-26, PASS WITH FIXES (`T-7966-check.md`), its six fixes are in. One landing, Claude Opus, about 3 h. **After T-7959**, and after T-7782 and T-7778, which change the same files.

## 1. What is wrong

A stop click is answered at once and its train work is owed: it follows in pieces, only for lines changed since the click began (`commit_local`, `Owed`, `RunSnap`). Its undo has that same path, `step_local` (T-6560), but takes it only where the click moved no trains (`Rates::local`). Any undo that moves a running line's trains goes the old whole way instead:

1. `TrackApi::step` first works out all the train work the click still owes, to undo it right after.
2. Then it reads every line's trains (`before_edit(.., None)`), and times every line again (`services_end` gives `services_time` no snapshot, so `note_moved_lines` marks every line).

The diagnosis would make the whole way cheaper. This plan sends the undo down the click's way, which already does all of that, so there is one way and not two to keep quick.

**Why T-6560 stopped at blueprints:** money only (its "Not asked for" 2). An undo short of cash for its trains is refused today; answered, it buys them and cash may go below zero. Stop clicks have worked like that since T-6460. Decided by the track lead: undo and redo follow the click's rule. It is rare, since trains a line gives up stay in the fleet.

**The 41 G is two things together.** `many.mjs` undoes right after the click, so its undo also pays the click's own train work. Step 0 parts them.

## 2. The rule

**An undo or redo of an answered edit is answered the same way, and an undo of a click whose train work hasn't begun cancels it.** Only an edit that sets a line's trains, headways, rates or schedule (`sets_rates`, `t.schedules`, `t.weekend`), and an edit that was never answered (moving a station, Construct), is still undone the whole way.

## 3. Steps

**0. Count, before any change** (a copy of `artifacts/trainworld/scratch/t7727/many.mjs`, in your scratch): big `28:621p0` and Connor `50:4991p0`, four numbers each: the click, its `settle_owed`, the undo after that, the undo's own `settle_owed` (0 today). And the click, then undo with nothing settled. Marks on `pay_owed`, `step_paid`, `gap_moves`, `timing::retime`, `before_edit`, `back_watch`. **If the undo after a settle is not dearer than click plus settle, stop and report:** then only step 1 is worth doing.

**1. Undo cancels an owed click.** In `TrackApi::step`, before `pay_owed`, for an undo: `take_back_local`, which gives back the inverse too. `take_back` throws it away as now; `step` puts it on the redo history (`Rates` unknown, same `local` and `other_setting`, the undo history's length). `step` then ends as an answered edit does: `edit_start`, `owed_from = None` where nothing is owed any more (as `take_back`), and `settle(Ok((r, 0.0)), None)`. Two things its one caller today never meets, since it always runs straight after the click:
   - Where the owed work was begun again after a later click joined, the piece is not stale any more. `take_back_local` must mark it stale, or the undone click's services stay in.
   - It then has to be able to begin again (`owed_rejoins`); where it can't, or where the only click's work has begun, `pay_owed` as today, then step 2.
   `take_back_local` empties nothing on the redo history, so several undos in a row each add to it.

**2. An answered edit's undo and redo are answered, trains or not.**
   - `commit_local` marks `local: !sets`. `owed_worked` no longer drops the mark where the run moved trains.
   - `step_local` sets `Owed::trains` from `trains_read` and no longer goes whole for it. Its check for schedules, weekend rows and `sets_rates` stays, with the rollback.
   - **Rates go back as they were:** `settle_owed_step_at` already sets `restore_to` from the undone edit's `Rates` for an undo or redo. The whole way does one thing more, needed once trains move: where nothing is found to restore, `end_k_owed = back.searched` (`commit_recorded`). Put setting both in one function that both ways call. **They are cleared at different times in the owed work:** `restore_to` right after `services_begin`, as now; `end_k_owed` stays until the last piece, since `Begun::idle`, `services_settle` and the timing read it. The timing takes it; the two early ends (`idle`, and `Err` from `services_begin`) must clear it.
   - In-flight trains, eras and the trains bought come from `owed_worked` and `pay_owed_step`, as for a click. `other_setting` is kept, as `step_local` does now.
   - An undo's run is never joined by a click (`owed_rejoins`, unchanged). A second undo works out the first one's train work before it, as today.

**3. The app** (`clock.worker.ts`). `undo` and `redo` give `mapPatch` no `settle`, as stop edits do, so the answer never works the trains out first. Most undos still get their patch. Where there is none (`NEED_SETTLE`: a line mended or brought back, or one with stops of its own on the way back), the follow-up is asked with `path: true`, which draws the network before the train work and not after it. `buys: "trains"` stays on both: an undo that goes the whole way (a line deleted, a train count, a moved station, Construct) can still be refused for money.

**4. Whole edits read only what changed** (moving a station, Construct, and their undos): `services_end` passes `Some(snap)` on to `services_time`. The snapshot is there already (`Ahead`, taken before the apply). **But the answer tests compare the answered way with the whole way**, so the whole way must not lose its independence: under `cfg(test)`, a scoped timing run is checked against one that reads every line, as `full_before` does for eras. If the two differ on any test, leave step 4 out and report which line.

Not in this task: `back_watch` (T-7792). Report its share from step 0 there.

## 4. What the player sees

- Ctrl+Z after a stop click, a platform pick, a waypoint, a station placed or track deleted on running lines comes back as quickly as the click did; the line's trains, round trip and minutes follow a moment later, as they do after the click. The same for redo.
- Undo right after a click no longer buys the trains that click would have needed. R102 (undo restores money exactly) is truer than today.
- These undos are not refused for money. In the rare case that one needs trains you no longer have, it buys them, as a click does. (Decided by the track lead to match Anita's stop click call of 11-25; told to her 12-26. Say so in `docs/architecture.md`.)

No new text. Changelog: "undo is faster on big saves", `--area performance`.

## 5. Tests and done

- `answer_tests.rs`: the two `t6560_` tests grow, no new ones (R102 already names five, the most a row may have):
  1. `t6560_blueprint_undo_and_redo_are_answered`, its third part (a station on the running line's track): the undo now owes, trains too, so `assert!(!a.owes())` turns round and a settle comes before the saves are compared. Add the redo, and the same on a headway line sharing the track. Track, stops, rates, trains, departures, eras and money equal to `set_answer_first(false)`, edit for edit.
  2. `t6560_a_runs_clicks_undone_answered_put_back_the_run`: its `owes` and `owes_trains` asserts change where a running line is touched, each with a settle after. Add three clicks with the third undone: with nothing begun; with the work begun and stale; with it begun again over all three. Each ends as two clicks would, nothing is bought for the third, and redo brings it back.
  These assert changes are approved; the saves and rates they compare must not change.
- Any other existing test whose expected result changes: stop and report, except a refusal for money on undo, which is meant (list it).
- `agent_cargo.py test --full`; typecheck; `edit-work.mjs` on both saves (undo and redo steps down, no step over 5% more).
- Step 0's counts again. **Done:** undo plus its settle costs no more than click plus settle on both saves, and undoing an owed click costs under a tenth of it.
- One game run on the typical save: stop click, Ctrl+Z at once; stop click, wait, Ctrl+Z, redo; delete a piece under a running line, Ctrl+Z (the line shows again before its trains are worked out). No console error; trains on the map keep running.
- `docs/architecture.md`: the paragraphs on answered edits and on undo. R102's row doesn't change.

## Production files

- `trainworld/sim/src/track/world/history.rs#commit_local#commit_recorded#step_local#take_back_local#owed_rejoins#settle_owed_step_at#owed_worked#services_end`
- `trainworld/sim/src/track/world/ops.rs#line_service_changed` (its comment)
- `trainworld/sim/src/track/world.rs` (`Rates::local`'s comment)
- `trainworld/sim/src/track/wasm/edits.rs#step#take_back`
- `trainworld/app/src/workers/clock.worker.ts#handleEdit`
- `trainworld/sim/src/track/wasm/tests/answer_tests.rs`
- `trainworld/docs/architecture.md`
