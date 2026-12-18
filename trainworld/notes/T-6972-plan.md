# T-6972 plan: one existing-track search per stop edit, and a refused click answered from its hover

**Call made mid-build, 12-18 14:50 (orchestrator, to t6972):** Review findings: artifacts/trainworld/claude-reviews/t6972-review.md. Orchestrator call on finding 1 (PLAN CHANGE, accepted, simpler): StopMemo stores a refusal only when it was reached in a dry run (self.dry.is_some()) and fresh; drop the money_short guard it replaces, and add the small test that a money refusal is never stored. Finding 3: accepted, return (strict input, None) as the seed when no_partway's strict search fails, so the lay's strict search hits. Finding 2: make the Bound::Check asserts compare only state the hover stored, or skip when real mode carries a stale offer or issues; your call, say which. Then run your full tests (agent_cargo.py test, and check) and report. A failing test: fix your own code and carry on; ask before changing a test's expected result, loosening a check, or changing a rule.

Written 12-18 against master 47844fd47, with T-6934 plan 3 not yet landed (read from `git -C .tw-trees/t6934 diff
master`; build after it lands). Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/`.
Read-only: nothing here was run. Figures are notes/T-6934.md "Plan 3 before vs after" (native `agent` profile, her
Seoul save `artifacts/trainworld/scratch/discord-seoul/fetched/trainsworld-seoul-day-113.save`, hover then click).

## What is left after T-6934 plan 3
| Click | Answer | Hover / click (tree) | Capped hover / click |
|---|---|---:|---:|
| L14 Yongsan | NoRoomForCrossovers | 4.26 / 4.37 s | 3 / 1 |
| L14 Daebang | accepted | 3.83 / 4.46 s | 4 / 1 |
| L14 Geumjeong | LinePath | 7.73 / 5.40 s | 3 / 2 |
| L15 Yongsan | LinePath | 5.80 / 4.66 s | 0 / 0 |
- Three of the four slow clicks are refusals, and each click costs what its hover cost: the hover is a dry run of the
  whole click (`click_path` -> `dry_path(toggle_stop)`), and the click keeps only `best_runs`' pick (`stop_pick`), so
  `commit_order` and everything under it runs twice.
- Inside one edit the existing-track question is asked up to three times on the same input: `commit_order`'s
  `route_on_track`, then `lay_line`'s `existing_cycle` round 0 (a fresh `Known`), then, on a LinePath or NoWayBack
  fallback, `plan_crossovers_for_edit_inner`'s `lay_input` round 0 (`&mut None`). On a line that can't close, each is a
  200,000-state search. The hover adds `best_runs`' own pricing (`price_slots`), one search per slot candidate.

## Simplest model and invariant
- **Invariant:** on an unchanged world, a stop edit's answer is worked out once. (a) Within an edit, the existing-track
  cycle `commit_order` searched is handed to every lay it starts, as that lay's `Known`. (b) A refusal `commit_order`
  reached on the world as the edit began is stored beside the stop pick, and the next `commit_order` with the same input
  on the same world returns it instead of searching again.
- **(a) is store-once, by construction:** `route_on_track` returns the exact `CycleInput` it searched with its answer.
  `lay_line` and `plan_crossovers_for_edit_inner` start their `Known` from it at their entry mark; `existing_cycle`
  already reuses only on an equal input and mark, and in tests `CHECK_REUSE` asserts the reused answer against a fresh
  search. Both lays run with the same `pre_ops` sketched as the search; the only difference is line `l`'s own sketched
  data, which the router does not read (`aimed_platform` counts other lines' picks, `running_rank` is geometry).
  A line that `route_on_track` routed is sent with settled stops, so its lay input differs and simply misses.
- **(b) is R36 taken literally:** "A preview is a dry run of the real edit, so the preview and the edit always agree."
  It sits at `commit_order`, after the click-only reorder (`quickest_runs`, E25), so a reorder the hover leaves out can
  still rescue a click. Only refusals are stored: an accepted click must commit anyway, and a refusal that left a
  crossover offer (NeedCrossovers) is not stored, since the offer is state the click must set.
- **One owner for both stores:** `stop_pick` becomes one `StopMemo { pick, refused }` field on `TrackWorld`, cleared
  by the one assignment that clears `stop_pick` today (`note_model_change`: every edit, extras, refusal; and reload).
  Read and written only when the edit starts fresh (`untried()`, as `best_runs`), `pre_ops` empty, kind not Removal.
  `fresh` is taken at `commit_order`'s entry: a dry run's trial commits set `tried` before its end.
- **Why nothing simpler works:** a smaller cap turns found cycles into refusals (L15 Yongsan closes at 186,000); an
  early proof of "no cycle" needs a relaxation of the turn rules, a second router (plan 3, "Capped searches"); a
  cache of `route_cycle` by input alone needs to know the network is the base one, which nothing tracks today; caching
  the whole `toggle_stop` answer would skip `quickest_runs` and change clicks it rescues.
- **Track rules:** adds 0 rows, removes 0. R36 is the rule; its Code cell gains `wasm/platforms.rs` `commit_order`.

## Changes
- **net/cycle.rs:** `CycleInput::route_under` (and `route_with`) also return the input of the last search run and its
  answer (with `no_partway` as searched, so a relaxed handed lap is recorded as the relaxed input). `route` ignores it.
- **wasm/platforms.rs:** `route_on_track` passes that pair out (`price_slots`, `route_existing`, `plan_removal_ops`
  ignore it). `commit_order`: at entry decide `fresh`; if `StopMemo.refused` holds this key, return its result and
  issues (in test builds under `Bound::Check`, compute in full and assert equal instead of returning: the
  `stale stop pick` pattern); pass the searched pair to `run_line_turnbacks_kind` (Add branch) and
  `plan_crossovers_for_edit_inner`; at exit, when `fresh` and the result is a refusal with no crossover offer, store it.
  Key: line id, the `LineData` after `settle_edit`, kind, `allow_dup`, `keep_kind`, `turnbacks_enabled()`,
  `auto_crossovers`. Value: the `Result<u32, PlatReach>` and `issues`.
- **wasm/crossovers.rs:** `run_line_turnbacks_kind` and `run_line_turnbacks_core` take the seed and hand it to
  `lay_line`; `plan_crossovers_for_edit_inner` takes it and starts `lay_input`'s `Known` from it at `laid`'s mark. The
  other callers (`run_line_turnbacks_inner`, vias.rs, removal branch, `plan_crossovers_for_edit`) pass None.
- **wasm/turns.rs:** `lay_line` takes the seed and starts `known` from it at `out`'s entry mark; its other callers
  (`try_turns`, mend.rs `cycle_line`, stations.rs `lengthen_op`, crossovers.rs `apply_offer_inner`) pass None. `Known` gets a small constructor
  so the mark is set in one place.
- **world.rs / world/load.rs / wasm/kept.rs / wasm/lines.rs:** `stop_pick` -> `stop_memo` (`StopMemo`), cleared as
  today; `best_runs` and `toggle_stops` read and restore `stop_memo.pick`.
- **Temporary:** the Seoul probe of T-6934 (wasm/load_timing_tests.rs `t6972_seoul_stop_click_breakdown`) printing per
  click: seconds, answer, settled states, capped searches by caller (price, commit.route, lay.existing,
  plan_xo.existing, propose), seed hits, memo hits. Removed after.
- **trainworld/docs/track-rules.md** R36 Code cell. **trainworld/notes/T-6972.md**: the figures.

## Readers, from a search on master (each with its one owner after the change)
Owner of the memo: world.rs `StopMemo`, written by `best_runs` (pick) and `commit_order` (refused). Owner of the seed:
`route_on_track`'s answer, for one `commit_order` call.
- `stop_pick`: world.rs:397 (def), world/load.rs:24, :42; wasm/kept.rs:498; wasm/lines.rs:339, :350, :360, :1112,
  :1120; wasm/buildings.rs:244, :248, :251, :254 (tests).
- `commit_order`: platforms.rs:1012 (def), :493, :1000, :1009; lines.rs:218.
- `route_on_track`: platforms.rs:648 (def), :685, :843, :969, :1062. `route_under`: cycle.rs:224 (def), :221, platforms.rs:666.
- `run_line_turnbacks_kind`: crossovers.rs:1304 (def), :1301; platforms.rs:1028, :1073; vias.rs:123.
- `plan_crossovers_for_edit_inner`: crossovers.rs:1851 (def), :1843; platforms.rs:1087.
- `lay_line`: turns.rs:705 (def), :690; crossovers.rs:1370, :1946; mend.rs:309; stations.rs:1571.
- `existing_cycle`: turns.rs:163 (def), :556, :578, :635, :678. `Known`: turns.rs:94. `lay_input`: turns.rs:547 (def),
  :713; crossovers.rs:1859; detour.rs:105 (keeps its own `known`).
- Running now: T-6973 (pair_walk.rs, wasm/crossovers.rs): different functions; T-6972 needs nothing from it. Whichever
  lands second rebases `crossovers.rs`.

## Deletes
- The `stop_pick` field (folded into `StopMemo`).
- `plan_crossovers_for_edit_inner`'s `&mut None` for `known` and `lay_line`'s bare `let mut known = None`.
- The temporary probe.

## What the player will see
A stop click that is refused (no room for crossovers, no route) shows its refusal at once once its hover tag has
shown, where it took as long again as the hover: on the Seoul save that is three of the four slow clicks (4.4-5.4 s
native now). Every stop edit and hover asks the existing-track question once instead of two or three times, about
0.15 s native each where it can't close. The accepted Daebang click keeps most of its time (it lays and commits). No
answer changes, no new player text. Changelog: plan 2's item "Clicking a stop where no crossover fits shows up
faster" covers it, so no new item.

## Not asked for
Nothing in the build. Follow-ups worth a look after the figures (no question for her; neither is visible):
- An accepted click commits the crossovers its hover laid instead of laying them again (Daebang: most of its 4.5 s).
  Needs the dry run's ops replayed on the real world, ids included; a design round.
- `best_runs` keeps the winner's existing-track answer with its pick, so the hover's `commit_order` skips one more search.

## Goals
Adds no refusal, rollback or undone edit (Track 4 and Track 9 untouched). Performance 1 gets truer.

## Edit time and derived state
- **Edit time:** removes searches. Added per stop edit: one `LineData` compare against the stored key, and one clone
  when a refusal is stored. No whole-save scan, no cache skipped.
- **Derived state:** `StopMemo.refused`, kept in sync exactly as `stop_pick` is (same field, same clearing). The seed
  lives inside one `commit_order` call.

## Tests and stop rules
- **New `t6972_refused_click_after_hover_reuses_its_answer`** (wasm/stop_edit_tests.rs, beside
  `t5685_click_path_is_the_commit`; fixture from reach_tests.rs `t6932_short_crossover_room_refusal_names_stations`):
  `click_path` then `toggle_stop` on the refused stop: the click refuses `NoRoomForCrossovers` with the hover's two
  stations, and under `Bound::On` it settles no search states (`take_search_counts`). An edit between them makes the
  click search again.
- **Full suite** with `CHECK_REUSE` and the memo's `Bound::Check` assert on.
- **Seoul probe** on master, then the tree, same session; plus the Asia sweep (asianita-day633, 31 hover and click pairs).
- **Stop rules:**
  - The memo's check-mode assert fires in any test: the hover's dry run and the real click differ at `commit_order` on
    master's code. Stop and report the test; it is an R36 break to diagnose, not to patch around.
  - On the Seoul probe with `CHECK_REUSE` on, a seeded reuse asserts: stop and report. If the seed never hits on L14
    Yongsan or Geumjeong, report which `CycleInput` field differs before normalising anything.
  - Any Seoul answer, or any Asia pair's tier, code, issues, runs or path, differs from master's: report.
  - A click's seconds on the tree not below master's in the same run: report its breakdown.
  - A test whose expected result changes: stop and report (trainworld/CLAUDE.md "A failing test").
- **Figures the report must show:** per Seoul click (L14 Yongsan, L14 Daebang, L14 Geumjeong, L15 Yongsan), master and
  tree: hover s, click-after-hover s, click-without-hover s, capped searches per action by caller, seed and memo hits.
  Native (`agent` profile, the probe) and WASM (one game run per build on the save: hover each stop until its tag
  shows, click, time from press to the answer in the page; the tree on its own Vite, master from a master build by the
  orchestrator's bench builder). Seconds also as a percent of the click's wait.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6972_seoul_stop_click_breakdown -- --ignored --nocapture`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then the Seoul game run.
- `node trainworld/checks/gates.mjs --change fix`
- Budget row "Edit speed": the game run above and one `edit_bench` NYC run (asked for in the report).

## Production files
- trainworld/sim/src/track/net/cycle.rs#route_under#route_with#route
- trainworld/sim/src/track/wasm/platforms.rs#route_on_track#route_existing#plan_removal_ops#price_slots#commit_order
- trainworld/sim/src/track/wasm/crossovers.rs#run_line_turnbacks_inner#run_line_turnbacks_kind#run_line_turnbacks_core#plan_crossovers_for_edit#plan_crossovers_for_edit_inner#apply_offer_inner
- trainworld/sim/src/track/wasm/turns.rs#Known#lay_line#try_turns
- trainworld/sim/src/track/wasm/vias.rs (the `run_line_turnbacks_kind` call at the removal)
- trainworld/sim/src/track/wasm/mend.rs#cycle_line
- trainworld/sim/src/track/wasm/stations.rs#lengthen_op
- trainworld/sim/src/track/world.rs#StopMemo#TrackWorld
- trainworld/sim/src/track/world/load.rs#opened#reload_with
- trainworld/sim/src/track/wasm/kept.rs#note_model_change
- trainworld/sim/src/track/wasm/lines.rs#best_runs#toggle_stops
- trainworld/sim/src/track/wasm/buildings.rs (tests reading `stop_pick`)
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t6972_refused_click_after_hover_reuses_its_answer
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t6972_seoul_stop_click_breakdown (temporary)
- trainworld/docs/track-rules.md (R36 Code cell)
- trainworld/notes/T-6972.md (figures)

## Scope, T-6934, estimate and builder
- **T-6972 is this whole plan.** Fold T-6934's left part (the click redoing its hover) in for refusals, and close
  T-6934 when plan 3 lands. Suggested Goal for T-6972: "A Seoul stop click runs at most one capped search, and a
  refused click right after its hover shows up at once." The accepted-click replay above is a new task only if
  Daebang's figure still matters after this.
- **Estimate:** about +170/-40 lines, mostly plumbing; the full suite, two Seoul probe runs, the Asia sweep, a WASM build
  and one game run. Similar: t6932 (+143/-64) 96 min; t6974 (+251/-127, landed 12-18). Edit speed median 26 min per
  agent run (agent_tokens.py stats). **About 85 min.** **Builder: Gemini Neon** (sim/ track work).

VERDICT: simplest
