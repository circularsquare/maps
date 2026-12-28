# T-7966: undoing a stop click whose trains aren't worked out yet

12-28, from master (ba22a77b8), by reading only. Replaces every earlier model; it answers `T-7966-check2.md` and has the fixes of `T-7966-check3.md` in it (passed; no further check). Counts are from `T-7966.md` (G = 1e9 WASM instructions).
One landing, Opus, after T-7751's landing 2 (same test file). About 60 lines of Rust, 30 of app code, 55 of tests.

## Is it still there? Yes

T-8006 calls off questions, not owed train work. T-8017 changed neither path. `TrackApi::step` still begins with `pay_owed()`, and `step_local` still answers only edits that move no trains. So an undo right after a stop
click works out all of the click's trains, then undoes them: 46.7 G on the big save (about 9 to 13 s), 4.0 on Boston. The settle, one call of 34 G on big, can't be interrupted either.

**An undo after the trains are done is fine** (6.95 G on big against 43 for the click with its trains) and stays as it is.

## The rule

**An undo that comes before a click's trains are worked out is one more change to the same owed run.** The run then has one click fewer. A run with none left puts the old rates back and settles nothing.

Nearly all of it exists. A click that joins a begun run marks it stale, and the next piece puts every line's rates back from `Owed::snap` and begins again (`put_back_run`). `take_back_local` already
takes a later click out of a run that way. So there is no copy of the capacity, no settle kept alive between calls and no second way to undo half-done work.

## Steps

**1. `world/history.rs`, `world.rs`: a run may have no clicks.** `Owed::later` becomes `Owed::clicks` (it counts all of them; `later == 0` becomes `clicks == 1`, `later > 0` becomes `clicks > 1`; `put_back.rs` reads it too).
   - `take_back_local` also takes the only click of a run that has begun, where `owed_rejoins()` holds. It merges what the inverse touched into the run, as `commit_local` does, and marks the part stale whenever one has begun
     (today it relies on the click having done so, which is no longer true once the run has begun again). Nothing begun and no click left: the run is dropped, as now.
   - A run with no clicks left gives `None` at once. Without that a second undo would take back the edit before the run.
   - It still refuses an inverse that sets a line's service (`sets_rates`), and a run whose weekend service can't be put back (`owed_rejoins`): those pay and undo the whole way, as today.
   - It returns the inverse too. `take_back` throws it away as now.
   - `settle_owed_step_at`, begun again with no clicks: after `put_back_run`, `restore_to = Some((vec![], o.snap.tables.rest_solved))`. That is how an undo puts rates back today, so nothing is settled again.
     `owed_worked` then finds no undo entry to write to, which is right.

**2. `TrackApi::step` (`wasm/edits.rs`), before `pay_owed`:** an undo tries `take_back_local` first and puts what it returns on the redo history with `unknown: true`. It ends as `take_back` does (`owed_from` cleared if nothing is owed).

**3. Redo of such a click is the click again.** Its train work was never done, so the whole way would do all of it at once (about 43 G on big; today's redo there is 6). So `step`, before `pay_owed`, tries it as a click
when all of these hold: `answer_first`; the entry is still `unknown`; `last.1 == self.undo.len() && last.2.is_empty()`, as `step_local` asks; `owed_rejoins()` (which also says no to an undo's or redo's own run). It joins the run if there is one.
   - `commit_local(op)` keeps its signature (its callers are many) and calls a private `commit_local_with(op, how, keep_redo)`; the redo passes `Apply::Restore` and `true`.
   - On `Local::Whole` or an error the popped entry goes back on the redo history, as in `step_local`. `Whole` then goes on the whole way.
   - Every other redo stays as it is.
   **Money:** neither buys anything at once. The run buys what its trains need when it is done, as for any stop click.

**4. The settle can be called off, for an undo, a redo or another stop click.** On big this is most of the gain: without it the undo waits for up to 34 G.
   - `settle.rs`: at the top of a round of the weekdays' `settle_counts`, and in the two loops that call it (`settle_weekdays`, `snap_to_runs`), stop if `net.hover.called_off()`. Rates and services agree there. Once called off it stays
     so, so every loop ends by itself. `settle_weekend_with` returns at its first line, so nothing is ever left swapped; a weekend settle that has begun runs to its end. `services_settle` returns right after
     `settle_train_counts` (with `switching` and `settle_scope` cleared): no line goes on `svc.demand` or `svc.recomputed`, nothing is placed. `settle_counts` also skips its last `trains_from_counts` and `settle_kept` write.
   - `settle_owed_step_at` marks the part `stage: RATES_SET, stale: true`. It heeds the sign only for a click's run whose newest inverse `take_back_local` would take; else the work would be thrown away for nothing. A run with no clicks left never heeds it.
   - **Between calls** the owed work is then as it is today when a click joins after the settle, and the edit that called it off is the next message handled. Until it is, `lines_info` and the like would read
     half-settled rates, so the rates go back (`put_back_run`) in the call that stops, not in the next one. The lines it put back wait in `Begun::put`.
   - `counts_lowered`, which `snap_to_runs` may have set, needs no putting back: only `restart` reads it, after a load, and a load clears it first (`rebuild_service`).
   - **App, one rule: a sign belongs to one queued run, and it is its newest edit's. Called off once, it is used up.** The edits with a sign are the `lineStops` ones, undo and redo, all alike; posting one calls off the sign before it
     (`callOffFor`, one more `StopSign` in `stopSign.ts`). An undo needs one too: of two quick Ctrl+Z the second would else wait for the whole settle of the click left. From the rule:
     - `followSteps` arms the follow-up's sign (`begin_question`, `end_question`, only where `signsWork()`) round piece 2 only, and only in the scheduled pieces. Where `end_question` says called off, it drops `f.sign`. The run begins again
       without one, so each sign stops it once at most and it always comes to its end, also when the edit that called it off is refused or leaves clicks in the run.
     - `pump`'s slice ends when `f.sign` changed in it, so the waiting edit runs before pieces 0 to 2 do again.
     - `joined(a, b)` takes `b.sign`, never `a.sign`, also where `b` has none. `processStops` gives the folded edit its last click's sign, not the first's, which the later clicks have called off.
   - A follow-up run whole (`due`, a save, leaving) never arms it.
   - **Steady clicking can't starve the trains:** past the hold limit (30 s at 1x) the edit is `due`, and the run is worked out whole.

**5. App, `clock.worker.ts`:** an undo or redo after which `owes_trains()` holds gives `mapPatch` no `settle`, as stop edits do. Where there is then no patch, its follow-up gets `path: true`, which sends the
network before the train work. The answer goes with that state (`worldSent`).

## What the check asked

| Gap | Answer |
|---|---|
| Two models in two files | One, and it copies nothing. The model part of `T-7966.md` is history; its counts stand. |
| Readers between rounds | Rates are put back before the call returns. |
| State across the four callers, weekend swaps | None is kept. The sign isn't heeded once a weekend settle has begun. |
| `put_back_run` skips a line whose rate came back | Safe at the top of a round: its service was last worked out with the rates that stand, and a neighbour whose rate differs is put back and rebuilds it. The test compares everything, not only rates. |
| `svc_rest.lines`, `svc.moved` | The run begins again over all that was touched (pieces 0 and 1), which rebuilds both. |
| Redo and cash | Step 3. |
| A sign called off for good (check 3) | Used up at once: the rule in step 4. |
| A crash midway | As today: `self.owed` is put back on every return but the last. |

## What it should cost (G, from the counts, not measured)

| | Now | After |
|---|---|---|
| Big: undo during the settle | rest of 34, then 12.6 | at most 2.3 (one round) + about 0.1 |
| Big: undo during the timing | 12.6 at most | the same: that piece runs to its end |
| Boston: undo with nothing settled | 4.0 | about 0.2, then about 1 behind it |
| Big: a second stop click during the settle | rest of 34 + 3.7 | at most 6 |

## Player text, rules

None changes. R102 (undo restores everything exactly) holds better: an undone click no longer buys the trains it would have needed.

## Checks

Edit speed row: typecheck, one game run, `edit-work.mjs` once typical and once big, no more work than master. Rust tests with `--full`. No new test, three get cases:
- `t4170-one-path.mjs` (the one game run; it already fails when an edit's final network isn't in within 2 minutes, after refused edits and undos, but it sends no stop click). In its part 4: a stop click, a second one once the first is answered
  (else the two fold into one), an undo at once: the line has the first click's stops. Then a stop click, an edit it knows is refused and an undo sent together, so the undo takes back nothing: the click stands. `settle()` after each shows that
  the train work came to its end.
- `a_run_owed_together_ends_as_one_edit_making_all_of_it`: a click, then 0 to 3 pieces, or the settle called off after 1 and 5 looks, then undone: the whole of `settled()` as at the start. Redone: as the click alone leaves it. The same with a second
  click in place of the undo: as the two together. Two clicks, called off, the second undone: as the first alone, in at most four more pieces once the question has ended.
- `t6560_a_runs_clicks_undone_answered_put_back_the_run`: cash, fleet and save bytes after such an undo are those before the click.
Then `artifacts/trainworld/scratch/t7966/undo-count.mjs` once against each build, for the table above.

## Stop and report if

- after an undo anything in `settled()` differs from the start: say what. Don't widen what is put back to hide it;
- the called-off settle needs state kept beyond `Part`, `Begun` and `Owed::snap`. Then land steps 1, 2, 3 and 5 alone and say what 4 lacks;
- an undo with nothing settled costs more than the click did;
- a sign is needed anywhere but on the follow-up, or a second one for the same run.

## Production files

- `trainworld/sim/src/track/world.rs#Owed#Part`
- `trainworld/sim/src/track/world/history.rs#take_back_local#commit_local#commit_local_with#settle_owed_step_at#owed_worked`
- `trainworld/sim/src/track/world/put_back.rs#click_undone`
- `trainworld/sim/src/track/world/settle.rs#services_settle#settle_weekdays#snap_to_runs#settle_counts#settle_weekend_with`
- `trainworld/sim/src/track/wasm/edits.rs#step#take_back`
- `trainworld/app/src/workers/stopSign.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockFollowUp.ts#followSteps#pump#joined#later`
- `trainworld/app/src/workers/clockQueries.ts#unlessCalledOff`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/sim/src/track/world_tests.rs`
- `trainworld/sim/src/track/wasm/tests/answer_tests.rs`
- `trainworld/checks/t4170-one-path.mjs`
