# T-7103 plan: an end-moving slot is searched only while it can still win

Written 12-19 against master d44adc2f6 (T-6972 L2 landed as d6746acd8). Paths are under `trainworld/sim/src/track/`
unless they start with `trainworld/`. Read only: nothing here was run. Figures: notes/T-6972.md (native `agent`
profile, `Bound::On`, her Seoul save `artifacts/trainworld/scratch/discord-seoul/fetched/trainsworld-seoul-day-113.save`).

## Read first: this differs from the task as filed
- **The proposal does not replace the existing-track search.** `price_slots` prices an end-moving slot (automatic
  crossovers on) as its commit lays it: where a cycle closes on existing track, by that cycle or a cheaper one with new
  turnbacks only (`propose_cands(UntilClosed, true)`); where none closes, by the cheapest proposal with lane changes
  too (`Candidates::default()`). That split is rule D1 with `MidRun::UntilClosed`: lane changes are laid only until a
  cycle closes, the rest go to the detour offer. One proposal cannot tell which case a slot is in, so pricing by it
  alone changes picks and makes the price differ from what the commit lays (R36, D1). Her call, not planned.
- **What is true instead:** no price a slot can get is below its cheapest proposal with all candidates (that space
  holds existing track and both kinds of crossover, and every Auto-stop lean is non-negative, `AUTO_MOVE_TIE_S`). So
  one search bounded by the best so far proves a losing slot loses. Every other slot already gets this test from its
  bounded route (E34); end-moving slots skip it only because their bound had to allow a new turnback.
- **The goal may not be met everywhere.** It removes searches of slots that lose. The winning slot's own searches
  (its route and its proposal) stay, and so does the click's detour check until T-7102 moves it. The probe says which
  of the 3-5 capped searches are rivals'.

## Simplest model and invariant
- **Invariant:** every slot after the first is searched only under the best so far (`min(best, initial)` plus the
  tie slack `route_under` uses): a slot that keeps its ends is bounded on existing track, as now; a slot that moves an
  end is bounded on its full proposal. A slot whose bounded search proves nothing comes under the bound is not priced.
- **Change:** in `price_slots`, bounded mode, for an end-moving slot with `auto_xo` and a bound to test against, first
  run one bounded proposal with all candidates on the slot's unrouted line (the input master's no-cycle branch uses).
  Proven empty (not capped): `continue`. Found, or capped: price the slot exactly as master does.
- **Proven needs a flag the search does not give yet:** a capped search returning nothing proves nothing.
  `route_cycle_search` reports `cut` through an out flag; it reports capped the same way, and
  `Network::propose_cycle_under` returns the proposal with whether the search ran to its end.
- **Why nothing simpler works:**
  - Pricing by the proposal alone: changes picks (above).
  - The search's own floor with no search (its lower bound at the start state): the bounded search already stops
    there when the floor is over the bound, at no cost, so it adds nothing.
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
- **net/cycle.rs `route_cycle_search`, `route_lap`, `search_one`:** report capped beside `cut` (one out flag each,
  threaded the way `cut` is).
- **net/propose.rs:** `Network::propose_cycle_under(c, off, ub)` beside `propose_cycle`: the bounded proposal and
  whether it ran to its end. `propose_cycle` unchanged.
- **wasm/platforms.rs `price_slots`:** the test above, before `route_on_track`, only where `bounded`, the slot moves an
  end with `auto_xo`, and a bound exists. The unrouted base comes from one helper `slot_base` (the `simple_split`
  choice now inside `route_on_track_fresh`, moved out so both read it). A test-only counter like `SLOT_CUTS` counts
  slots ruled out this way.
- **wasm/platforms.rs `route_on_track_fresh`:** calls `slot_base`.
- `choose_runs_in`'s `Bound::Check` run (On against Off, picks equal) already compares this with master's full
  pricing in every test; ruled-out slots are not passed to `skipped`, so the E34 exception cannot hide a mismatch.

## Readers, from a search on master (each with its one owner after the change)
Owner: `price_slots` owns which slots are searched; net/cycle.rs owns the search and its flags.
- `price_slots`: platforms.rs:874 (def), :845, :846 (Check), :861. `choose_runs_in`: platforms.rs:828 (def), :986,
  :997; lines.rs:1167; order_table.rs:460, :468 (`quickest_runs`, unchanged: same signature and answers).
  `choose_runs`: platforms.rs:1453, :1563, :1576. `choose_runs_cost`: lines.rs:534, :535.
- `route_on_track_fresh`: platforms.rs:698, :712, :715 (def). `simple_split`: platforms.rs:633 (def), :728;
  crossovers.rs:1541 (unchanged).
- `route_cycle_search`: cycle.rs:1058 (`route_cycle_bounded`), :1119 (`route_cycle_in`), :1122 (def). `route_lap`:
  cycle.rs:1141, :1152, :1216 (def). `search_one`: cycle.rs:1137, :1217, :1222, :1241 (def).
- `propose_cycle`: propose.rs:346 (def); platforms.rs:925, :952; turns.rs:400, :411, :580; detour.rs:96;
  vias.rs:354; cycle.rs:1086. All unchanged.
- `SLOT_CUTS` / `take_slot_cuts`: platforms.rs:866, :870, :938; stop_edit_tests.rs:71, :76, :78.
- Open trees: t7101 edits wasm/order_table.rs `HopTable` (`search`, `hop`, `prepare_with`) and order_table_tests.rs;
  this plan edits neither and keeps `choose_runs_in`'s signature, which `quickest_runs` calls. T-7102 edits
  platforms.rs `commit_line_in`, `commit_order`, `commit_order_body` only: different functions.

## Deletes
- The `simple_split` choice inline in `route_on_track_fresh` (moved to `slot_base`).
- The temporary probe.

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
- **Edit time:** adds one bounded search per end-moving slot after the first, which ends at once where the slot's
  floor is over the bound; a slot that may win pays it on top of master's searches (the probe shows how often). No
  whole-save scan, no cache skipped.
- **Derived state:** none; the flag lives in one search.

## Tests and stop rules
- **New `t7103_losing_end_slot_is_not_searched`** (wasm/stop_edit_tests.rs; copy `t6342_bounded_pick_matches`, its
  `y_line` fixture with automatic crossovers on, clicking a stop that offers an end-moving slot much longer than the
  winner): under `Bound::On` the slot counts as ruled out and the click settles fewer search states than under
  `Bound::Off`, and the two picks and lines are equal. If no `y_line` stop gives such a slot in 2 runs, stop and report
  the shape needed.
- **Full suite** (`Bound::Check` by default, so every pick is compared with master's full pricing).
- **Seoul probe** on master first, then after, same session; the Asia sweep (asianita-day633, 31 pairs) after.
- **Stop rules:**
  - The `Bound::Check` pick assert fires in any test: stop and report it; a ruled-out slot that would have won is a
    wrong lower bound (likely the input differing from the priced branch's), never patched around.
  - Any Seoul answer, or any Asia pair's tier, code, issues, runs or path, differs from master's: report.
  - Any of the eight Seoul waits settles more states than master's in the same session: report it with the slots that
    paid the test and still had to be priced; do not land.
  - A test whose expected result changes: stop and report (trainworld/CLAUDE.md "A failing test").
- **Report:** per Seoul stop, hover and click without hover, before and after: seconds (also as a percent of that
  wait), settled, capped by caller, slots ruled out.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `... test t7103_seoul_slot_probe --
  --ignored --nocapture`, then `node trainworld/checks/gates.mjs --change fix`.
- Budget row "Edit speed": Rust tests and one `edit_bench` NYC run asked of the orchestrator; no app change, no WASM.

## Production files
- trainworld/sim/src/track/net/cycle.rs#route_cycle_search#route_lap#search_one#route_cycle_bounded#route_cycle_in
- trainworld/sim/src/track/net/propose.rs#propose_cycle_under
- trainworld/sim/src/track/wasm/platforms.rs#price_slots#route_on_track_fresh#slot_base#SLOT_CUTS
- trainworld/sim/src/track/wasm/stop_edit_tests.rs#t7103_losing_end_slot_is_not_searched
- trainworld/sim/src/track/wasm/load_timing_tests.rs#t7103_seoul_slot_probe (temporary)
- trainworld/docs/track-rules.md (E34 Check cell); trainworld/notes/T-7103.md (figures)

## Order, estimate and builder
- **With T-7102:** independent; separate trees can run together. If this lands first, Daebang's click without a
  hover still counts T-7102's detour search until that lands.
- **Split if long:** if the probe's stop rule fires, the landing is the probe's table in notes/T-7103.md and the
  task is closed or re-filed from it (about 30 min).
- **Estimate:** about +70/-15 production lines plus the probe. Similar: t6932 (+143/-64, 95 min), T-6972 L1
  (+160/-56, first report after 37 min), t6974 (+251/-127, 58 min). With two Seoul runs, the Asia sweep and the full
  suite: **about 85 min**. **Builder: Gemini Neon** (sim/ track work).

VERDICT: simplest exact version; pricing by the proposal alone is simpler but changes picks (her call)
