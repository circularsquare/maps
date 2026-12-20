# T-6560 plan: undo and redo of blueprints do no train work (landing 5 of 12)

Written 12-20 against master af6e98255, read only (nothing built or run). Design: notes/edit-independent-of-save-size-2026-12-14.md
sections 2 and 4; landing 4 is T-6559 (notes/T-6559-plan.md, landed 83eb15629). Paths are under `trainworld/sim/src/track/` unless
they start with `app/` or `docs/`. Goals: no refusal, rollback or "edit is undone" is added; none removed; no goal made less true.
It does what she asked, the way the design said.

## Where the undo's time goes today
`TrackApi::step` (wasm/edits.rs) always takes the whole path: `pay_owed`, `before_edit` and `spendable`, then `step_paid` (phases
copied) -> `step` -> `restore` -> `commit_recorded` (`line_rates_all` twice, `found`) -> `commit_with` (`ahead`, the apply,
`services_after`: `lines_touched`, the `was_sharing` walk over every capacity resource, `demand_view` of every line, settle,
placing, `retime`, the resources walk), then `trains_to_buy` and `settle`'s `note_changes` and `cars_needed`. All before the
answer. The blueprint click it takes back (T-6559) is answered after its apply and its services follow in pieces. Undo of a click
is 227 ms on her North America save (design table). T-6804 already took the price tallies off the restore.

## Simplest model and invariant
- **An undo or redo is a click like the edit it takes back.** A step of an edit that changed nothing running trains read is applied
  from what it touches, goes on the other stack at once, and owes its services exactly as the click did (`commit_local`'s path).
- **Invariant (I-T5): a step is answered exactly when its own entry says the edit changed nothing running trains read; its owed
  services then end where the whole path's `restore` would (rates put back by `found` where it finds them, else settled as an
  edit), and it owes no train work.**
- **Store the mark, never derive it again.** `commit_local` already decides "trains read" once per click (`trains_read`). That
  answer goes on the click's undo entry (`Rates::local`), and an answered step puts the same mark on the entry it pushes.
  Undo is last-in first-out, so a step is only ever applied to the state it was made against: entries above it are undone first,
  and a step with off-history edits around it (`Back::again`, the redo entry's after-list) keeps the whole path. So the mark
  never needs repair. Deriving it at the undo instead means applying first and rolling back every step that turns out to move
  trains (stations on running track, deletes of built track): an extra apply on undos that are already slow.
- **The owed run must know where its entry is and what it puts back.** Today `Owed.first` is an index into the undo stack. An undo's
  inverse goes on the redo stack, and a step has the Rates of the edit it takes back. One field replaces `first`:
  `Owed.from`, an enum `Click { first }`, `Undo { at, back }` (entry at `redo[at]`), `Redo { first, back }`. One owner, no
  second flag kept beside it.
- **A step's run is never joined.** `owed_rejoins()` is false for `Undo` and `Redo`, so the next click pays the step's services first
  (`run_answered` already does this), and `take_back_local` takes back only `Click` runs. Joining would mean a put-back over
  clicks it never saw.
- **Why nothing simpler works.** Answering every step (trains read or not) would let an undo short of cash buy its trains below
  zero where today it is refused, a money change she didn't ask for ("Not asked for" 2). Leaving the undo's redo entry with
  unknown rates would make its redo settle afresh, which on shared track can end a train up or down (architecture.md's "Lie").
- Track rules: 0 rows added, 0 removed. R102 ("Undo restores ... exactly ... and redo replays the edit") is what the tests prove;
  its Check column gains the two new tests.

## Places that change
- **world.rs:** `Rates` gets `local: bool` (doc: the edit changed nothing running trains read, so its undo or redo is answered,
  `step_local`). `Owed.first` becomes `from: OwedFrom` (new enum, as above).
- **world/history.rs:**
  - `commit_local`: the click's entry gets `local: !trains`; a new run is `OwedFrom::Click { first }`.
  - new `step_local(redo) -> Option<Result<Local, Vec<Issue>>>`: None with nothing to step. `Local::Whole` (nothing changed) when
    the step to take is not marked local, or has off-history edits around it (undo: the top entry must be it, `again` None; redo:
    `redo.last().1 == undo.len()` and an empty after-list). Undo first runs `drop_done_steps`, as `step` does. Otherwise: pop the
    entry, apply unchecked as `restore` does (`apply_checked(op, false)`), clear `impact`, take a new run id, push the inverse
    (undo: onto redo with the undo stack's length and no after-list; redo: onto undo, `again` None) with Rates `unknown`, `local`
    and the run, and owe it (`trains` false, `from` with the popped entry's Rates as `back`). Never clears redo.
  - The proof in `step_local`: after the apply, the Whole conditions `commit_local` checks (`t.schedules`, `t.weekend`,
    `sets_rates`) and `trains_read` must all be false. In tests a debug assertion; in release, if one is true, roll back
    (`apply_and_derive(inv)`), put the entry back and return `Local::Whole`.
  - `settle_owed_step`: at a run's first begin, for `Undo`/`Redo`, set `restore_to` from `found(back, &before)` (the `before` it
    already reads) before `services_begin`, and clear it after, as `commit_recorded` does around `commit_with`.
  - `owed_worked`: takes `&OwedFrom` and the run's `trains`; writes `undo[first]` (Click, Redo) or `redo.get_mut(at)` (Undo; never
    an index, since `TrackApi::take_back` clears redo right after its `step(false)`). The entry keeps `local` only while the run read
    no trains (`local && !trains`): a run's first entry carries the whole run's Rates, so a blueprint click joined by a click on
    running track must not be undone answered, or its put-back would move running lines with no train work owed (Neon's check,
    notes/T-6560-check.md item 5). For
    `Undo` whose `back` is `unknown` with a run (a run's later click), calls `note_run_undo(back.run, &lines)`, which `step` calls
    today on the whole path.
  - `take_back_local`, `owed_rejoins`: as above.
  - `step`, `restore`, `commit_recorded`, `note_run_undo`: unchanged (the design listed them; the whole path stays as it is).
- **wasm/edits.rs `TrackApi::step`:** after the dry branch and `pay_owed`, call `edit_start` once. With `answer_first` on, try
  `w.step_local(redo)`: Answered -> `settle(Ok((r, 0.0)), None)`, as `run_answered`; Err -> `settle(Err(Issues))`; None -> as today's
  None arm. Whole -> today's path, using the same `at`. `settle` itself is unchanged.
- **docs/architecture.md**, the paragraph "Blueprint track, stations and track deletes are applied from what they touch": add that the
  undo and redo of such an edit that changed nothing running trains read are answered the same way [T-6560], never joined by a click.
- **docs/track-rules.md** R102 Check column: the two new tests.

## Readers, from a search (one owner each)
- `Rates` (owner: `commit_local`, `step_local`, `owed_worked`, `commit_recorded`): world.rs:194; history.rs:236-237 (`step`), :676,
  :703, :890, :902-906 (`note_run_undo`), :949-968 (`found`).
- `Owed.first` -> `from` (owner: `commit_local`, `step_local`): history.rs:715, :751, :852, :875, :885. Other `Owed` reads:
  history.rs:3-12, :688-791, :815-881; world/load.rs:182 (`owed = None`).
- `owed_rejoins` (owner: history.rs): wasm/edits.rs:165; history.rs:688. `take_back_local`: wasm/edits.rs:1161.
- `Local` (owner: history.rs): wasm/edits.rs:170-171; world_tests.rs:564-583.
- `TrackApi::step` (owner: wasm/edits.rs): edits.rs:1152 `undo`, :1155 `redo`, :1170 `take_back` (callers crossovers.rs:1154, :1766,
  platforms.rs:1171; app/src/workers/clockEdits.ts:80 `withAutoFast`, around a stop edit; `take_back` then `clear_redo`s). `undo`/`redo` callers: app/src/workers/clockEdits.ts:684, :686; clockDemand.ts:784 (`addPorts` taking back
  ports); bins edit_bench.rs:209-247, branch_bench.rs:76, edit_fuzz.rs:274-277, lanes_parity.rs:310.
- `TrackWorld::undo`/`redo`/`step_paid` (whole path, unchanged): history.rs:178, :185, :636, :640; world_tests.rs:587, :592;
  bench.rs:343; world-level tests in 80 files call `w.undo()`/`w.redo()` and keep the whole path.
- What an owed answer reads in the worker (unchanged, already generic for clicks): app/src/workers/clockFollowUp.ts:104-143
  (`owes`, `owes_trains`, `settle_owed_step`, `take_settled_running`), clock.worker.ts:784 (`trips`: `moved` is false at an
  answered step, the follow-up's `settleOwed` decides), clockPatch.ts:64-69 and clockPatchLines.ts:39-61 (`NEED_SETTLE` while owed).

## Deletes
- `Owed.first` (replaced by `Owed.from`). Nothing else.

## What the player will see
Undo and redo of blueprint track, blueprint stations and blueprint deletes show up sooner on big saves: the simulation answers
them after the apply, as it answers the click, and works out the planned lines' services after (her North America save: 227 ms
before the answer today; the bench gives the new figure). Trips and boarding follow the same rule as the click. Undo of anything
that changed running track, a station on it, or a line's trains or rows works as today, refusals for money included. No new player
text. Changelog: one item, area track, "Undo and redo of blueprint track show up faster on big saves".

## Not asked for
1. Idea: an undo right after a click whose services are still being worked out waits for them first (`pay_owed`). Taking the owed
   click back directly (`take_back_local`, then a redo entry) would make that undo instant too. Its own task if wanted; internal.
2. Ask Anita: should undo of a station or delete on running track be answered too? It would show up sooner, but an undo the cash
   can't cover would buy its trains and go below zero, as the click does, instead of being refused. I'd leave it as it is.
3. Idea: the worker answers an undo only after its full state (an undo is not sent as a map click). Answering it at its patch, as
   station clicks are, is app work for after this lands, if the bench shows the page wait matters.

## Edit time
- Taken off a blueprint undo's answer: `before_edit`, the phases copy, `line_rates_all` twice, `ahead`, the whole services pass,
  `trains_to_buy`, `note_changes`, `cars_needed`. They move to the owed follow-up, in its pieces, as for the click.
- Added: one stored-mark check, one unchecked apply (what `restore` did), one `trains_read` (touch lists; its line walk only when an
  end platform is covered, as at the click). No whole-save scan in a loop, no cache skipped, no whole-save work per edit or preview.
- Unchanged: the next click after an answered step waits for that step's services (today it waited for them inside the undo).

## Derived state
`Rates::local` is stored once when an entry is made (`commit_local` from the gate, `step_local` on the inverse) and never repaired:
last-in first-out keeps it true. The one place it can only narrow is `owed_worked`, which clears it on a run's first entry when the
run read trains. `Owed.from` lives for one run, as `first` did. The debug assertion in `step_local` checks the mark
against `trains_read` in every sim test that undoes.

## Production files
- trainworld/sim/src/track/world.rs#Rates#Owed#OwedFrom
- trainworld/sim/src/track/world/history.rs#commit_local#step_local#settle_owed_step#owed_worked#take_back_local#owed_rejoins
- trainworld/sim/src/track/wasm/edits.rs#step
- trainworld/sim/src/track/wasm/tests/answer_tests.rs#t6560_blueprint_undo_and_redo_are_answered#t6560_a_runs_clicks_undone_answered_put_back_the_run
- trainworld/docs/architecture.md
- trainworld/docs/track-rules.md (R102 Check column only)

## Tests (what each must show)
Fixture: `line_and_blueprint()` in wasm/tests/answer_tests.rs (a running line on built track, blueprint 3 km north), and `tool_station`.
1. `t6560_blueprint_undo_and_redo_are_answered`: on `a` (answered) and a twin `b` with `set_answer_first(false)`: a blueprint click in
   open ground and one drawn on from the blueprint's end, each undone and redone. Right after each step on `a`: `owes()` true,
   `owes_trains()` false; after `settle_owed`: `take_settled_running()` false, `save()` equal to `b`'s, and after each undo equal to
   the save before that click. Then a station on the running line's track: its undo on `a` leaves `owes()` false (whole path) and
   the save equal to `b`'s.
2. `t6560_a_runs_clicks_undone_answered_put_back_the_run`: a planned line that the first of two blueprint clicks mends, the second
   click made before `settle_owed` (one run). On `a` both undone and redone answered; on a twin making the same run, undone and
   redone with `set_answer_first(false)` before its steps. After each settle: saves and `line_summary` of both lines equal, after
   both undos the save from before the run, and `RUNS_PUT_BACK` rose by the same on both (`note_run_undo` moved, `found` with `out`).
   Then a mixed run: a blueprint click joined by a station on the running line's track; undoing both on `a` leaves `owes()` false
   after the first click's undo (whole path, its mark dropped by `owed_worked`) and the save equal to the twin's.
- No expected result of an existing test changes. A test that reads services straight after `TrackApi::undo`/`redo` of a
  blueprint step may now see them owed: add `settle_owed()` after the step, as the game does (a setup change). If that spreads past
  a few files, or the `step_local` debug assertion fires in any test, stop and report the list.
- Done command: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `agent_cargo.py wasm`; one game run with
  `node trainworld/checks/play.mjs` on NYC (draw a blueprint piece, undo, redo: it goes and comes back, no error);
  `node trainworld/checks/gates.mjs --change refactor`. No app change, so `npm run check` only if the gate asks.
- **Stop rule (builder under the core hold, tree and master back to back in one session):** on her North America save, a Node
  timing script on the WASM: 7 open-ground blueprint clicks, each undone and redone. Tree's undo and redo medians no higher than
  the tree's own click median of that run (the goal), and below master's undo median of the same session; `owes_trains()` false
  after every tree step. `edit_bench.mjs --only undo --save nyc`: "built" no worse than master's run of the same session.
  Budget row: Edit speed.

## Estimate and builder
About 70 min, Gemini Neon (track code). Similar: T-6559 (+216/-76, two Astra runs of 21 and 23 min plus three diagnoses), T-6562
56 min (+162/-46, Astra), T-6804 8 min (+30/-18). This is about +140/-15 lines over 3 production files, 2 tests and 2 docs. If it
runs long, split by landing: 5a redo answered (its entry sits on the undo stack like a click's), then 5b undo answered (`Undo { at }`
and the moved `note_run_undo`). Overlap: tree t5900 edits world.rs and architecture.md (compile and text risk only).

VERDICT: simplest
edit time ok
derived state: one stored mark per undo entry, true by last-in first-out, checked in tests
visible: blueprint undo and redo answer sooner on big saves; everything else undoes as today
