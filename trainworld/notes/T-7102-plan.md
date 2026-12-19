# T-7102 plan: the detour question is asked after the line shows up

**Call made mid-build, 12-19 07:25 (orchestrator, answering t7102's question 1):** 1) t7101 has landed, so track-rules.md is free: name your new test in the Check cell of the row that already names t5055 (the detour-offer row). If gates still refuse, fold its assertions into t5055 as you propose, keeping its expectations. Don't call across modules. 2) The Seoul save is an old save: its I5 banners on opening are likely already there on master. Run the same hosted Seoul click once on master's build to compare. If master shows the same banners and exit code, and the click gives the same result (applied, no offer, station added), it is not this task's failure: say so with both runs and report Fate: done. If the tree differs from master, report Fate: left with the difference. Question: "Source gate rejects the new T-7102 test without a named track rules row. R36 is full and t7101 owns track-rules.md. I would fold its assertions into t5055_detour_1_5x_length_offer_accept_and_decline which uses the same fixture, keeping existing expectations and leaving t6972 untouched, although t5055 is not named in R36. Alternative is calling the new helper from the R36 t6972 test across modules. Also the one hosted Seoul run showed opening=true I5 banners before the click, exited 1, tier null but applied then edited success with no offer and station added. Plan says stop on failed check so I"

**Call made mid-build, 12-19 07:25 (orchestrator, answering t7102's question 2):** No master run needed. The I5 banners (routed rows apart, parted rails on line 14 pieces 1249-1244, drawn gap on line 6 pieces 678-677) show as the old Seoul save opens, before any edit, and your change only moves the detour question after an accepted edit, so they can't come from it; the run's exit 1 is those banners. Folding into t5055 is fine. Note the banners and the click result (applied, no offer, station added) in your report and report Fate: done if everything else passes. Question: "There is no t5055 or detour-offer row in this tree so folding into t5055. For the requested master game comparison only my tree on :6179 is allowed by the brief, never start/serve or 8800. Can you run the master control and relay results, or specify an authorized master game port and command? Seoul day 113, select line 14, act.camera([126.92649725472104,37.51343203680339],15), act.editStops(), hover and press there. I5 routed rows apart and parted rails line 14 pieces 1249 to 1244, drawn gap line 6 pieces 678 to 677."

Written 12-19 against master d44adc2f6 (T-6972 L2 landed as d6746acd8). Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Read only: nothing here was run. Figures: notes/T-6972.md (native `agent`
profile, `Bound::On`, her Seoul save `artifacts/trainworld/scratch/discord-seoul/fetched/trainsworld-seoul-day-113.save`).

## Read first: this differs from the task as filed
- **There is no repeat to store.** `with_detour_offer` asks `check_detour_offer` only on a real commit (`dry` is
  None), so the hover never asks it and every accepted click asks it once, hover or not. Its `propose_cycle` (all
  candidates, on the world the edit made) is a question nothing else in the click asks: `lay_input` stops offering
  lane changes once a cycle closes (`MidRun::UntilClosed`), and that is exactly what the detour check looks for.
- **So no plan removes the search and keeps every real offer.** The three ways out:
  - **(a, this plan)** ask it after the worker has sent the edit's `applied` message, so the line shows up first.
    The search still runs in the same worker turn; the offer arrives with the edit's answer, as it does now. Both
    clicks gain (after a hover and without one), and so does every other line edit that ends in this check.
  - (b) ask it in the hover and keep it with the stored op: moves about 0.7 s into every accepted hover whose hop on
    2+ tracks changes (most stop hovers on Seoul's double track), and most hovers are never clicked. Worse.
  - (c) a bounded or cheaper detour test: only the 2-minute arm bounds by time; the 1.5x length arm needs the cheapest
    proposal itself. That changes the offer rule (her call), and no exact relaxation is known (T-6934 plan 3).
- **The goal is restated:** "An accepted stop click shows up without waiting for the detour check (about 0.7 s
  sooner on Daebang, hover or not), and shows the same offer as now."

## Simplest model and invariant
- **Invariant:** the crossover-offer slot holds an offer, or the one detour question a line edit left, asked of the
  world that edit made. It is answered the first time anything reads or applies the offer, and dropped wherever the
  offer is cleared now. Nothing changes the world between the edit and that read: the worker reads it in the same
  synchronous handler, right after sending `applied`.
- **One slot, three states** (`None`, an offer, a question: line id and the hops before the edit), replacing
  `TrackApi.crossover_offer: Option<CrossoverOffer>`. A second "pending" field beside the offer would have to be
  cleared everywhere the offer is: one slot cannot get out of step.
- **Where the world can change first:** every clear of the offer drops the question, as it drops an offer now. The one
  commit that keeps an offer (`commit` with `clear_offer` false: `charged_with`, `off_history`) answers a question
  before it applies, so it sees master's offer on master's world. `note_model_change` for `Edit` and `Extras` drops a
  question left after that, as a safety: the creating edit notes its own change before the question is set.
- **Why nothing simpler works:** (b) and (c) above; keeping the check inside the edit call and making the worker send
  `applied` from inside Rust is not possible (the worker owns messages).
- **Track rules:** adds 0 rows, removes 0, rewrites 0. The offer's rule (docs/track-and-service.md "Crossover
  offers") is unchanged: when it is worked out is not part of it.

## Changes
- **wasm.rs:** the `TrackApi` field becomes the slot type (defined in wasm/crossovers.rs beside `CrossoverOffer`).
- **wasm/crossovers.rs:** `with_detour_offer` keeps its hop snapshot and, on a real `r == 0`, puts the question in the
  slot instead of calling `check_detour_offer`. One `&mut self` method answers a question in place (runs
  `check_detour_offer`, leaves an offer or `None`); `crossover_offer_info`, `crossover_offer_saved_s`,
  `crossover_offer_verts` (now `&mut self`), `apply_crossover_offer` and `finish_placer`'s turns-only read go through
  it. `clear_crossover_offer` and the internal set/clear sites write the slot.
- **wasm/detour.rs:** `check_detour_offer` unchanged; it writes the slot's offer state.
- **wasm/edits.rs:** `commit` answers a question first when `clear_offer` is false; `run_answered`, `take_back`,
  `step`, `noop` and `dry` keep clearing, taking and restoring the slot as they do the offer now.
- **wasm/kept.rs `note_model_change`:** drops a question on `Edit` and `Extras`.
- **wasm/platforms.rs `commit_line_in`, `commit_order`, `commit_order_body`; wasm/lines.rs `toggle_stops`;
  wasm/saves.rs `load`; wasm/world_data.rs `set_empty_frame`:** the existing offer sets, clears and `is_none` reads
  move to the slot, same meaning.
- **trainworld/app/src/workers/clock.worker.ts** (the stop-click handler around `crossover_offer_info`): read the offer
  right after `send({ kind: "applied", ... })`, still before any yield; the refused, clean early `answer()` reads it
  before returning, as now. One small helper both use.
- **Tests that read the field directly** (stop_edit_tests.rs `crossover_offer.is_some()` twice, runs_tests.rs
  `has_offer`) read through the slot's method: setup only, no expected result changes.
- **Temporary:** the Seoul probe again (wasm/load_timing_tests.rs, the shape of T-6972's, never committed): for L14
  Daebang hover, click after hover and click without hover, seconds and capped searches of the edit call and of the
  offer read separately, and the offer (line, count, price, saved s). Removed after.

## Readers, from a search on master (each with its one owner after the change)
Owner: the slot on `TrackApi`, written by `with_detour_offer` (question), `check_detour_offer` and the planner
(offers); answered only by the slot's method.
- `crossover_offer` (production): wasm.rs:101, :410; wasm/crossovers.rs:1632, :1674, :1689, :1843, :1850, :1856, :1873;
  wasm/detour.rs:121; wasm/edits.rs:97, :154, :408, :1160, :1172, :1241, :1248, :1250; wasm/lines.rs:363;
  wasm/platforms.rs:1085, :1161, :1231, :1247, :1300; wasm/saves.rs:280; wasm/world_data.rs:51.
- Tests: stop_edit_tests.rs:322, :578; runs_tests.rs:75; the rest go through `accept_crossover_offer` /
  `clear_crossover_offer` (her_cases_tests.rs:37, runs_tests.rs:597, :614, detour_tests.rs:167, :179, :202,
  exact_tests.rs:44, :495, :563, plats_tests.rs:342, turns_tests.rs:793, turn_tests.rs:172).
- `with_detour_offer`: crossovers.rs:1104, :1107 (def); platforms.rs:1166 (replay), :1279; vias.rs:124.
  `check_detour_offer`: detour.rs:85 (def); crossovers.rs:1111 (moves into the slot's method).
- App: clock.worker.ts:742-745 (read), :942 (clear); clockEdits.ts:484 (accept).
- Open trees: t7101 edits wasm/order_table.rs `HopTable` (`search`, `hop`, `prepare_with`) and order_table_tests.rs
  only; this plan touches neither file. T-7103 edits platforms.rs `price_slots` and net/cycle.rs; the only shared file
  is platforms.rs, in different functions.

## Deletes
- The `Option<CrossoverOffer>` field and its direct reads (folded into the slot).
- The direct `check_detour_offer` call in `with_detour_offer`.
- The temporary probe.

## What the player will see
A stop, platform or waypoint edit on a rail line shows up on the map before the game checks whether the line now runs
a long way around; the crossover offer, when there is one, comes with the edit's answer as it does now. On the Seoul
save the Daebang stop click shows up about 0.7 s sooner: about 40% off its 1.73 s after a hover, about 15% off its
4.53 s without (native; the game is 2-4x slower). Edits of several lines in one action stop asking the question for
each line, since all but the last are cleared unread. No answer or offer changes, no new player text. Changelog, one
raw item: "Adding a stop to a rail line shows up faster where the line has double track" (`--note follows T-6972`).

## Not asked for
- Nothing visible is added. An idea, not in this build: ask the hover's detour question while its tag is showing, so
  an offer could be named in the tag before the click. Worth its own task?

## Goals
Adds no refusal, rollback or undone edit; offers are master's. Track 4 and Track 9 untouched. Performance 1 gets truer.

## Edit time and derived state
- **Edit time:** no new search; removes detour searches whose offer was cleared unread. No whole-save scan.
- **Derived state:** the question (line id, hop set) lives in the offer slot from the edit to its first read, and goes
  wherever the offer goes (cleared, taken by a dry run and put back, dropped by a model change).

## Tests and stop rules
- **New `t7102_detour_question_waits_for_its_reader`** (wasm/detour_tests.rs; fixture `trunk_with_detour_loop` as
  `t5055_detour_1_5x_length_offer_accept_and_decline` builds it): the edit that makes the long way round settles no
  proposal search of its own beyond the lay (`take_search_counts` before and after), reading `crossover_offer_saved_s`
  then runs the detour search and gives that test's offer, and a second edit before any read leaves no offer and
  runs no detour search.
- **`t6972_accepted_click_after_hover_replays_its_op`**: unchanged; its "fewer states than the twin" still holds.
- **Full suite** (`agent_cargo.py test --full`: every detour and offer test must pass unchanged).
- **Seoul probe** before production edits, then after, same session.
- **Stop rules:**
  - Any existing test's expected offer changes: stop and report (trainworld/CLAUDE.md "A failing test").
  - Any Seoul answer or offer differs from the same session's master run: report.
  - The edit call still runs a capped search on Daebang click after hover: report which caller.
- **Report:** per action, edit call seconds and capped searches, offer read seconds, before and after.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `... test t7102_seoul_detour_probe --
  --ignored --nocapture`, then `npm run check --prefix trainworld/app`, then `agent_cargo.py wasm` and one game run
  (`node trainworld/checks/play.mjs`) on the Seoul save: Daebang hover then click, `applied` before the answer and the
  answer's `crossoverOffer` as the probe's, then `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Edit speed": one game run, one `edit_bench` NYC run asked of the orchestrator.

## Production files
- trainworld/sim/src/track/wasm.rs#TrackApi
- trainworld/sim/src/track/wasm/crossovers.rs#CrossoverOffer#with_detour_offer#finish_placer#apply_crossover_offer#crossover_offer_info#crossover_offer_saved_s#crossover_offer_verts#clear_crossover_offer
- trainworld/sim/src/track/wasm/detour.rs#check_detour_offer
- trainworld/sim/src/track/wasm/edits.rs#commit#run_answered#noop#take_back#step#dry
- trainworld/sim/src/track/wasm/kept.rs#note_model_change
- trainworld/sim/src/track/wasm/platforms.rs#commit_line_in#commit_order#commit_order_body
- trainworld/sim/src/track/wasm/lines.rs#toggle_stops
- trainworld/sim/src/track/wasm/saves.rs#load
- trainworld/sim/src/track/wasm/world_data.rs#set_empty_frame
- trainworld/app/src/workers/clock.worker.ts (stop-click handler, the offer read)
- trainworld/sim/src/track/wasm/detour_tests.rs#t7102_detour_question_waits_for_its_reader
- trainworld/sim/src/track/wasm/stop_edit_tests.rs, trainworld/sim/src/track/runs_tests.rs#has_offer (reads only)
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t7102_seoul_detour_probe (temporary)
- trainworld/notes/T-7102.md (figures)

## Order, estimate and builder
- **With T-7103:** independent; separate trees can run together. T-7103's "at most one capped search" counts the
  click's edit call, so this landing takes the detour search out of that count on Daebang.
- **Estimate:** about +70/-40 lines, most of it the slot's mechanical moves, plus the probe and a WASM build. Similar:
  T-6972 L1 (+160/-56, 146 min with a review round), t6974 (+251/-127, 58 min). With the Seoul runs, the suite, a
  WASM build and one game run: **about 80 min**. **Builder: Gemini Neon** (sim/ track work).

VERDICT: simplest, given that the search itself cannot go without changing the offer rule
