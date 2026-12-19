# T-7103 plan: an end-moving slot is searched only while it can still win

**Call made mid-build, 12-19 06:59 (orchestrator, to t7103):** From the orchestrator: t7102 (T-7102) is editing platforms.rs commit_line_in, commit_order and commit_order_body in its own tree. Your plan says commit_order_body only passes no gate: keep any change there to that one call site, and fold the check's two gaps (LapMode::Either soundness, the missing reader; notes/T-7103-check.md) into your build.

Revised 12-19 after the Neon check (notes/T-7103-check.md): the gate is now the route search's own floor (no added
search), with the check's three soundness points folded in. Written 12-19 against master d44adc2f6. Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Read only: nothing here was run. Figures: notes/T-6972.md (native `agent`
profile, `Bound::On`, her Seoul save `artifacts/trainworld/scratch/discord-seoul/fetched/trainsworld-seoul-day-113.save`).

## Read first: this differs from the task as filed
- **The proposal does not replace the existing-track search.** `price_slots` prices an end-moving slot (automatic
  crossovers on) as its commit lays it: where a cycle closes on existing track, by that cycle or a cheaper one with new
  turnbacks only (`propose_cands(UntilClosed, true)`); where none closes, by the cheapest proposal with lane changes
  too (`Candidates::default()`). That split is rule D1 with `MidRun::UntilClosed`: lane changes are laid only until a
  cycle closes, the rest go to the detour offer. One proposal cannot tell which case a slot is in, so pricing by it
  alone changes picks and makes the price differ from what the commit lays (R36, D1). Her call, not planned.
- **What is true instead:** the search's own lower bound at its start (`Pass::rest` at each start, the sum of each
  hop's fastest undirected running time plus the terminus stands) is under every price the slot can get: existing
  track, turnbacks or lane changes, since candidates and Auto-stop leans only add time. So a slot whose floor is over
  the best so far loses, and its route search can say so before it settles a single state. Every other slot already
  gets this from its bounded route (E34); end-moving slots skip it only because their bound had to allow a new
  turnback.
- **The goal may not be met everywhere.** It removes searches of slots that lose. The winning slot's own searches
  (its route and its proposal) stay, and so does the click's detour check until T-7102 moves it. The probe says which
  of the 3-5 capped searches are rivals'.

## Simplest model and invariant
- **Invariant:** every slot after the first is searched only while it can still beat the best so far
  (`min(best, initial)`): a slot that keeps its ends is bounded on existing track, as now; a slot that moves an end
  is not searched at all when its floor is over that bound, and is priced exactly as master prices it otherwise.
- **Change:** the end-moving slot's own route search (`route_on_track`, unbounded, as now) takes a floor gate, the
  best so far. Right after building its pass, and before settling any state, the search compares the cheapest start's
  `cost + rest` with the gate plus the tie slack; over it, it settles nothing and reports "floored", and
  `price_slots` skips the slot. Under it, the search runs exactly as master's.
- **Free by construction, no case slower than master:** the gate reads the pass the route search builds anyway (its
  layers and hop bounds), and settles no state. A floored slot runs nothing more; a slot under its floor runs master's
  searches and nothing else. No extra proposal, so nothing to reuse.
- **Soundness, from the plan check (notes/T-7103-check.md):**
  - No candidates enter the gate, so the per-crossing `XO_TIE_S` overcharge of a first proposal pass cannot prune a
    winner.
  - The gate is used only when `simple_split` did not rewrite the slot's runs (the split base is the candidate
    itself), so all three of master's branches price the same stops the floor was taken on, the `!on_track_ok`
    fallback (`target = &ld`) included.
  - The slack (`slot_ties() + 2 * QUICKER_TIE_S`, then `next_up`) is added inside net/cycle.rs, where those are
    private, as `route_with` already does for its limit.
  - A loop line: floored only when every lap search it would start (circle and balloon for lap 0) is over the gate;
    lap 1 only adds cost, so it takes no gate.
- **Why nothing simpler works:**
  - Pricing by the proposal alone: changes picks (above).
  - A bounded proposal or bounded zero-charge search as the gate (this plan's first version): tighter, but where it
    fails to rule a slot out it is a whole extra search on top of master's, up to 200,000 states. Kept as the
    follow-up only if the probe shows the floor misses most losers.
  - Skipping the rivals' existing-track search but keeping their proposal: the turnbacks-or-lane-changes choice needs
    it, so only a bound that holds for both can skip it.
- **Track rules:** adds 0 rows, removes 0, rewrites 0. E34's Check cell gains the new test.

## The probe first (temporary, wasm/load_timing_tests.rs)
- T-6972's Seoul probe shape (never committed; rebuild it): for L14 Yongsan, L14 Geumjeong, L15 Yongsan, L14 Daebang,
  hover and click without hover, every capped search with its caller and, inside `price_slots`, its slot index,
  whether it moves an end, which branch priced it, its price, the best at that point and whether it won.
- **Stop rule:** run it on master before any production edit. If under half of the capped searches on the four clicks
  without a hover are searches of end-moving slots that lose, stop and report that table: this plan does not reach
  the rest.

## Changes
- **net/cycle.rs `route_under`, `route_with`, `route_cycle_search`, `route_lap`, `search_one`:** a gate (default
  infinite) threaded the way `ub` is, and a "floored" out flag the way `cut` is. `search_one` checks it after
  `Pass::new`; `route_with` adds the slack for both its searches (strict and relaxed `no_partway`). Every other
  caller passes no gate, so nothing else changes.
- **wasm/platforms.rs `route_on_track`, `route_on_track_fresh`:** take the gate; the gate is used only where
  `simple_split` returned None, and the floored flag comes back beside `cut`. The memo hit (unlimited, no gate from
  `commit_order_body`) is unchanged.
- **wasm/platforms.rs `price_slots`:** passes the gate only where `bounded`, the slot moves an end with `auto_xo`,
  and `min(best, initial)` exists; a floored slot is skipped. A test-only counter like `SLOT_CUTS` counts them.
- `choose_runs_in`'s `Bound::Check` run (On against Off, picks equal) already compares this with master's full
  pricing in every test, since under `Bound::Off` no gate is passed. Floored slots are not passed to `skipped` and
  floored is never folded into `cut`, so the E34 exception cannot hide a mismatch.

## Readers, from a search on master (each with its one owner after the change)
Owner: `price_slots` owns which slots are searched; net/cycle.rs owns the search and its flags.
- `price_slots`: platforms.rs:874 (def), :845, :846 (Check), :861. `choose_runs_in`: platforms.rs:828 (def), :986,
  :997; lines.rs:1167; order_table.rs:460, :468 (`quickest_runs`, unchanged: same signature and answers).
  `choose_runs`: platforms.rs:1453, :1563, :1576. `choose_runs_cost`: lines.rs:534, :535.
- `route_on_track` / `route_on_track_fresh`: platforms.rs:682 (def), :698, :712, :715 (def), :752 (`route_existing`),
  :910 (`price_slots`, the only gated caller), :1267 (`commit_order_body`). `simple_split`: platforms.rs:633 (def),
  :728; crossovers.rs:1541 (unchanged).
- `route_under`: cycle.rs:221 (`route`), :224 (def); platforms.rs:733. `route_with`: cycle.rs:226, :231 (def), :283
  (`on_track_with`). `route_cycle_search`: cycle.rs:1058 (`route_cycle_bounded`), :1119 (`route_cycle_in`), :1122
  (def). `route_lap`: cycle.rs:1141, :1152, :1216 (def). `search_one`: cycle.rs:1137, :1217, :1222, :1241 (def). Only
  the `price_slots` path passes a gate.
- `propose_cycle`: propose.rs:346 (def); platforms.rs:925, :952; turns.rs:400, :411, :580; detour.rs:96;
  vias.rs:354; cycle.rs:1086. All unchanged (no proposal is added).
- `SLOT_CUTS` / `take_slot_cuts`: platforms.rs:866, :870, :938; stop_edit_tests.rs:71, :76, :78.
- Open trees: t7101 edits wasm/order_table.rs `HopTable` (`search`, `hop`, `prepare_with`) and order_table_tests.rs;
  this plan edits neither and keeps `choose_runs_in`'s signature, which `quickest_runs` calls. T-7102 edits
  platforms.rs `commit_line_in`, `commit_order`, `commit_order_body` only: different functions.

## Deletes
- The temporary probe. (No helper moves: the split choice stays in `route_on_track_fresh`, which knows whether it
  split.)

## What the player will see
Hovers and clicks on a stop where the line could take it at an end or partway skip working out slots that cannot
win, so they show up sooner where those slots are slow to rule out. The figure is the probe's: on the Seoul save the
clicks without a hover take 4.25-4.63 s native now, and a capped search is about 0.15 s of that (T-6934 plan 3). No answer changes,
no new player text. Changelog, one raw item if the probe shows at least 10% off one of the four waits: "Adding a stop
near a line's end shows up faster" (`--note follows T-6972`).

## Not asked for
- Nothing visible is added.

## Goals
Adds no refusal, rollback or undone edit; picks are master's. Track 4 and Track 9 untouched. Performance 1 gets truer.

## Edit time and derived state
- **Edit time:** no case slower than master. A floored slot builds its pass and stops (master built the same pass
  and then searched); any other slot runs master's searches unchanged, plus one comparison per start. No added
  search, no whole-save scan, no cache skipped.
- **Derived state:** none; the gate and its flag live in one search.

## Tests and stop rules
- **New `t7103_losing_end_slot_is_not_searched`** (wasm/stop_edit_tests.rs; copy `t6342_bounded_pick_matches`, its
  `y_line` fixture with automatic crossovers on, clicking a stop that offers an end-moving slot much longer than the
  winner): under `Bound::On` the slot counts as floored and the click settles fewer search states than under
  `Bound::Off`, and the two picks and lines are equal. A second click there whose slot was split by `simple_split`
  counts none floored. If no `y_line` stop gives such a slot in 2 runs, stop and report the shape needed.
- **Full suite** (`Bound::Check` by default, so every pick is compared with master's full pricing).
- **Seoul probe** on master first, then after, same session; the Asia sweep (asianita-day633, 31 pairs) after.
- **Stop rules:**
  - The `Bound::Check` pick assert fires in any test: stop and report it; a ruled-out slot that would have won is a
    wrong lower bound (likely the input differing from the priced branch's), never patched around.
  - Any Seoul answer, or any Asia pair's tier, code, issues, runs or path, differs from master's: report.
  - Any of the eight Seoul waits settles more states than master's in the same session: a bug (the gate adds no
    search); stop and report.
  - The floor rules out under half of the losing end-moving slots the master probe found: land it if nothing is
    slower, and report the per-slot floors against the best, so the tighter gate (a bounded zero-charge search) can
    be judged as its own task.
  - A test whose expected result changes: stop and report (trainworld/CLAUDE.md "A failing test").
- **Report:** per Seoul stop, hover and click without hover, before and after: seconds (also as a percent of that
  wait), settled, capped by caller, slots ruled out.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `... test t7103_seoul_slot_probe --
  --ignored --nocapture`, then `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Edit speed": Rust tests and one `edit_bench` NYC run asked of the orchestrator; no app change, no WASM.

## Production files
- trainworld/sim/src/track/net/cycle.rs#route_under#route_with#route_cycle_search#route_lap#search_one#route_cycle_bounded#route_cycle_in
- trainworld/sim/src/track/wasm/platforms.rs#price_slots#route_on_track#route_on_track_fresh#route_existing#commit_order_body#SLOT_CUTS (the last two only pass no gate)
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7103_losing_end_slot_is_not_searched
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t7103_seoul_slot_probe (temporary)
- trainworld/docs/track-rules.md (E34 Check cell); trainworld/notes/T-7103.md (figures)

## Order, estimate and builder
- **With T-7102:** independent; separate trees can run together. If this lands first, Daebang's click without a
  hover still counts T-7102's detour search until that lands.
- **Split if long:** if the probe's stop rule fires, the landing is the probe's table in notes/T-7103.md and the
  task is closed or re-filed from it (about 30 min).
- **Estimate:** about +50/-10 production lines plus the probe. Similar: t6932 (+143/-64, 95 min), T-6972 L1
  (+160/-56, first report after 37 min), t6974 (+251/-127, 58 min). With two Seoul runs, the Asia sweep and the full
  suite: **about 85 min**. **Builder: Gemini Neon** (sim/ track work).

VERDICT: simplest exact version; pricing by the proposal alone is simpler but changes picks (her call)
