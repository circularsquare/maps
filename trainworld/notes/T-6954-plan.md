# T-6954 plan: Add a track's preview tries the whole pick first

**Call made mid-build, 12-18 01:51 (orchestrator, to t6954):** Opus review: PASS (artifacts/trainworld/claude-reviews/t6954.md); its one pre-existing finding is filed separately, not yours. Now run the full Rust suite (agent_cargo.py test --full), then the ignored Asia timing test again for the after figure, and report both against master's 11.871 s / 105 trials, with done, total and price. A failing test: fix your own code and carry on; ask (question.py) before changing a test's expected result, loosening a check or changing a rule.

**Call made mid-build, 12-18 01:54 (orchestrator, answering t6954's question 1):** Option 2. Record the before and after Asia figures (secs, trials, done, total, price) in notes/T-6954.md, then drop the ignored timing test (a one-off measurement, not a standing test). Fold the one-trial assertion into t4024_side_and_refusals, keeping that test's existing assertions unchanged. No rule rows added. Question: "gates.mjs --change refactor fails on trackRulesGate: New track tests no rule row names: addtrack_tests.rs t6954_a_pick_that_fits_is_one_trial and t6954_asia_add_track_preview_time. The plan says Track rules: adds 0 rows, Docs: none, and R2, R90, R32, R36 already have 5 tests each (MAX_TESTS=5). Options: (1) keep both tests as planned and report with the gate failure for orchestrator override at landing, (2) fold t6954_a_pick_that_fits_is_one_trial into t4024_side_and_refusals (already in R2) and drop the ignored Asia timing test after recording its before/after figures in notes/T-6954.md so ga"

**Calls (newest last):**
- 12-18, orchestrator 1, from the Neon plan check (notes/T-6954-check.md gap 5): `blamed_pieces` sorts its candidate list
  itself before `culprits` runs, since `culprits` checks membership by binary search and `add_track_plan`'s pieces are in
  pick order. The Rebuild quote is T-6959.

Written 12-18 against master 0ffa39ae9 (after T-6880 landed). Paths are under `trainworld/sim/src/track/` unless they
start with `app/`. Read-only: nothing here was run or measured.

**Which preview.** The Goal's "track count preview" is read as Add a track's tip ("{done} of {total} segments" and its
price), `TrackApi::preview_add_track`: it is the preview that runs on every pick and the one T-6880 timed at 16-18 s.
The Rebuild quote (`plan_edges`, 102 s on the same pick) is a different planner and a second task, below.

## Simplest model and invariant
- **Today** (wasm/crossings.rs `add_track_plan`): every segment of the pick is trialled alone, up to 4 times (two sides x
  join or loose), then `preview_add_track` trials the accepted ones together once more for the price. A 500-piece pick
  in Tokyo is a few hundred trials. Each re-routes every line on its segment and pays the per-trial whole-save scans
  (`trial_light`: `partial_cost` loops every flat crossing twice, `total_and_built_cost` twice when a station is touched,
  `Frozen::capture` copies every line's stops and return path).
- **Invariant:** the plan's ops are exactly what one trial accepted as a whole, and that trial's result is the
  preview's price. Segments are trialled alone only when a whole-pick trial refused them.
- **The plan, in three steps, nothing else:**
  1. One trial of every segment's first choice (its side as today, joined at its ends: `connect = true`).
  2. If refused, the pieces its issues name (`culprits`, the same blame `plan_edges` uses) mark their segments as
     blamed; one trial of the rest.
  3. What is still not placed (the blamed; or everything left, when step 2 is refused or blamed nothing; and any
     segment whose first-choice ops `segment_ops` refuses before a trial) is tried alone exactly as today: same
     sides, same join order, same reasons.
  If step 3 placed any segment, one final trial of all placed segments' ops, in pick order, gives the price (today's
  preview trial, moved into the plan). Otherwise the accepted batch's result is the price, with no further trial.
- **Typical cost:** 1 trial, or 2-3 plus a few alone trials, instead of several hundred. Worst case (step 2 refused):
  today's trials plus two whole-pick trials.
- **Why nothing simpler works:**
  - One whole-pick trial, all or nothing, breaks "a segment that cannot take one is skipped and named"
    (docs/track-and-service.md, Add a track).
  - Whole pick, else today's loop: a dense 500-piece pick nearly always has one segment that does not fit, so it
    falls back to today's cost. The one blame round is the least that keeps skipping.
  - Making each trial cheaper instead (no whole-save scan in `trial_light`) keeps the hundreds of trials and their
    re-routing, and touches the pricing of every edit. After this plan a preview pays those scans a fixed 1-3 times.
  - Storing the preview's plan for the click (`add_track`) to reuse needs a cache keyed on the world version (derived
    state to keep in sync) to save about one trial. Not worth it.
- **Track rules:** adds 0 rows, removes 0. No row says segments are tried alone. R90 (joins) and track-and-service.md's
  "skipped and named" stay true as written.

## What the player will see
Add a track's tip on a big selection shows up in a few seconds instead of 15-18 s on her Asia save, and clicking
Add a track is quicker too (it runs the same plan). The track added, its side, joins and price are the same as
today. One rare difference: a segment that fits only together with the rest of the pick (its join or ramp needs a
neighbour's new track) now gets its track on its first-choice side and joined, where today it was skipped or got the
fallback side. This follows "a segment that cannot take one is skipped" and the precedence rule (the player's act
first), so it is not a new rule. No new player text. One changelog item: "Add a track's preview on a big selection
shows up faster" (area: track; the worker adds it with `tools/changelog.py add`).

## Not asked for
Nothing.

## Goals
- Adds no refusal, rollback or undone edit: Track 4 and Track 9 are untouched. No goal is made less true.
- **P1** ("the wait after an edit grows with what the edit touches, not with the size of the save"): truer, not yet
  true for this preview. The save-size work is no longer multiplied by the number of segments, but each of the 1-3
  remaining trials still scans the whole save (the three `trial_light` scans above). Those are every edit's, not this
  preview's; see the second task.

## Changes
- **wasm/crossings.rs**
  - `AddPlan`: gains the accepted trial's outcome (`Result<EditResult, Vec<Issue>>` of exactly `ops`).
  - `add_track_plan`: the three steps above. The existing per-segment loop body (sides x connect, `seg_err`, the ring
    break) moves unchanged into one helper that tries one segment alone and returns its ops or its first reason.
    Per-segment state is one entry per segment (its chosen ops or its reason); `ops` are assembled in pick order;
    `done` counts placed segments; `why` is the reason of the first refused segment in pick order (as today).
    Blamed pieces map to segments through one map from piece to segment index, built once from `segs`. The doc
    comment says whole pick first, alone only when blamed.
  - `preview_add_track`: no trial of its own; it reads the plan's outcome where it read `r`. The rest (clearing
    `dirty`, `self.last = None`, the `why` refuse, the `[-1, 0, total]` answers) is unchanged.
  - `add_track`: unchanged (it runs the plan's ops as the edit).
- **wasm/rebuild.rs:** a `pub(super)` `blamed_pieces(net, cand, issues)` beside `culprits`: `culprits` with no
  `Beyond`. `plan_edges`' own-blame call (`culprits(.., &Beyond::default())`) uses it, so there is one blame rule.
- **world/history.rs** `trial_light`: one test-only `scans::scope("tw.trial")` line, so tests can count trials
  (`scans::take_steps` has no reader yet).
- **wasm/addtrack_tests.rs:** the tests below.

## Readers, from a search (each with its one owner)
- **`add_track_plan`** (owner: crossings.rs `add_track_plan`): crossings.rs:32 (`add_track`), crossings.rs:43
  (`preview_add_track`). No other caller.
- **`AddPlan`** (owner: crossings.rs): crossings.rs:12 (definition), :146 (built). No reader outside crossings.rs.
- **`preview_add_track`** (owner: crossings.rs; answer shape unchanged): app/src/workers/clockEdits.ts:783;
  wasm/addtrack_tests.rs:27, :198, :203, :205, :231; wasm/spread_tests.rs:2065; wasm/t4116_tests.rs:51;
  invariants_tests.rs:230.
- **`add_track`** (signature unchanged): app/src/workers/clockEdits.ts:255; 40 call sites in sim tests.
- **`culprits`** (owner: rebuild.rs `culprits`): rebuild.rs:1244 (with `bey`, unchanged), :1246 (becomes
  `blamed_pieces`); new reader crossings.rs `add_track_plan`. `Beyond` stays private to rebuild.rs (:134).
- **`scans::take_steps`**: mod.rs:200, no reader today; the new tests are the first.
- **Open trees:** none of the 13 open trees changes crossings.rs, rebuild.rs, history.rs or addtrack_tests.rs
  (`git diff master...HEAD` and uncommitted, 12-18).

## Deletes
- `preview_add_track`'s own whole-pick trial (the plan's accepted trial is the price).
- The per-segment-first entry path of `add_track_plan` (its loop body stays, as the alone helper for blamed segments).
- The inline `culprits(.., &Beyond::default())` in `plan_edges` (replaced by `blamed_pieces`).
- The "Each segment is tried alone" doc comment on `add_track_plan`.

## Edit time and derived state
- **Edit time:** removes trials; adds no whole-save scan in a loop over segments, stops, pairs or lines. Added work:
  one piece-to-segment map per call and one `culprits` pass per refused whole-pick trial (each issue looks at its
  own piece or node's ports). No cache is skipped. Nothing new per edit or preview on the whole save.
- **Derived state: none.** The stored trial outcome lives inside one call.

## Tests (what each must show)
All in wasm/addtrack_tests.rs. Trial counts come from the `tw.trial` step's `calls` in `scans::take_steps`.
- **`t6954_a_pick_that_fits_is_one_trial`:** `scene(true)` as `t4024_side_and_refusals` sets it up, `xm` at the track
  limit and `wx` free: the preview of `[xm, wx]` answers 1 of 2 with `AddTrack:NoFit`, as today, in exactly 1 trial;
  `add_track` then raises the blueprint cost by the previewed price (as `t6491_added_tracks_join_free_tracks_they_line_up_with`
  checks).
- **`t6954_trials_do_not_grow_with_fitting_segments`:** `chain_with_tracks` (test_util::scenes) with one segment whose
  added track its trial refuses (a track within a pitch on the forced side, or a platform with no room), picked once
  with one fitting segment and once with three: the answers name the same refused segment and reason, done grows by 2,
  and both previews take the same number of trials. If no trial-refused shape reproduces in 2 tries, keep only the
  first test and report the shape needed.
- **`t6954_asia_add_track_preview_time`** (`#[ignore]`): loads `artifacts/trainworld/perfbench/saves/asianita-day633.save`
  with `mend_tests::load_real` (path form as `city_saves` builds Tallinn's, with an env override); picks the 500 built
  pieces whose midpoints are nearest `from_lonlat(139.75, 35.65)`; prints the preview's seconds, trial count, done,
  total and price.
- **Existing tests that must still pass:** all of addtrack_tests.rs (`t6491_added_tracks_join_each_other_in_any_order`
  covers two segments joining each other in one pick), t4116_tests.rs `a_previewed_add_track_leaves_the_runs_track_ids_alone`,
  spread_tests.rs around :2065, invariants_tests.rs around :230, and every `plan_edges` test (the blame helper).
- **Stop rules:** write `t6954_asia_add_track_preview_time` first and run it before any production edit (master's
  figure), then again at the end in the same session. Stop and report the trial count, the `tw.trial` ms and the issue
  kinds that blamed nothing if the new time is not below master's. If done, total or price differ from master's,
  report which segments changed and why (only "fits only with the rest" is expected).

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6954_asia_add_track_preview_time -- --ignored --nocapture`
  (twice, as in the stop rules)
- `node trainworld/checks/gates.mjs --change fix`
- Budget row: "Trip figures, sim", without `--full` (no route or capacity rule moves). No WASM build or game check:
  no app code changes and the answer shape is the same. The NYC figure diff can be skipped: services are untouched.

## Production files
- trainworld/sim/src/track/wasm/crossings.rs#AddPlan#add_track_plan#preview_add_track
- trainworld/sim/src/track/wasm/rebuild.rs#culprits#plan_edges
- trainworld/sim/src/track/world/history.rs#trial_light
- trainworld/sim/src/track/wasm/addtrack_tests.rs#t6954_a_pick_that_fits_is_one_trial#t6954_trials_do_not_grow_with_fitting_segments#t6954_asia_add_track_preview_time
- Docs: none (no rule changes). Read only: world/reroute.rs, world/impact.rs, net/costs.rs.

## Split: the second task (file separately, not in this landing)
**"The Rebuild quote on a big selection takes over a minute"** {L:edit-speed} {goal:P1}: T-6880 timed 102 s for a
level change quote on the same 501 pieces. `plan_edges` runs up to 200 whole-pick blame rounds, then one trial of the
growing `take` per group and per solo piece, each also sorting every flat crossing (`flat`, rebuild.rs:1181). Goal: a
Rebuild quote on 500 pieces shows up in a few seconds. Worth doing: a player choosing a level on a big built pick
waits over a minute now. It may fold in the three per-trial whole-save scans of `trial_light`, which would make P1
true for both previews. Needs its own plan (Neon, sim/).

## Estimate and builder
- Similar work: t6764 (sim edit-speed refactor, +106/-42) took about 35 min launch to landing; t6491 (the same
  `add_track_plan`, +161/-55, Neon) about 110 min with a review in between.
- This one is about +90/-40 lines in crossings.rs, under 10 in rebuild.rs and history.rs, about 100 of tests, plus
  two native loads of her Asia save: **about 70 min**.
- **Builder: Gemini Neon** (sim/ only).

VERDICT: simplest
