# T-5877 plan: waypoint slots and part-built returns on the one router

**Orchestrator, 12-10 (part of the plan, read first):** to build beside T-6024, this task stays out of wasm/lines.rs,
wasm/platforms.rs and net.rs. Keep the three literal 4s (lines.rs:1099, platforms.rs:939 and :1015); only wasm/vias.rs
reads the new SHORTLIST_K. Leave the dead `route_hops_relaxed` / `VirtualHop` re-export in net.rs for T-5687. T-6040
rewrote the waypoint code this plan edits (vias.rs, `hop_vias`, `set_via_runs`): read master after T-6040 lands and
adapt before editing (artifacts/trainworld/review/track-order-2026-12-10.md).

**Call made mid-build, 12-10 10:45 (orchestrator 10):** the crossover-pass guard's fixture. `four_track()` didn't give the
premise in 2 tries (Express's turnbacks at A and C let Auto Local move onto existing track; pinning Local exact gave
LinePath). One more try on a minimal four-track piece: `four_track`'s layout with Local only, no Express and no turnbacks
on the other pair. If its premise doesn't show on unfixed code either, the guard is left out and the report names the
shape needed; no third shape, no pinned stops.

**Call made mid-build, 12-10 11:20 (orchestrator 10):** `part_back` step 3 keeps `route_cycle`, and when the cycle's
return run (`cy.runs[1]`) closes through an unbuilt blueprint turnback outside the line's stops, the return is sliced to
the stops' span (`pos[0]..end_of[last]`), so a part-built line on built double track keeps its built stretch as today
(t5870_whole_outward_built_blueprint_return_keeps_part_back, upkeep_of_a_ten_km_line_and_its_shares,
t4036_terminus_at_anchor_as_split unchanged). Treating such a terminus as unrunnable would be a rule change.

**Call made mid-build, 12-10 (orchestrator 10, after the close check):** the shortlist also keeps every hop the line
already passes the waypoint in (`passed_hops`, wasm/vias.rs), whatever its straight-line distance, so a waypoint the
line runs over today is never dropped from its own hop by the 4-nearest cut; E24 says so.

**Superseded 12-10 11:25 (orchestrator 10):** the slice can't work: the unbuilt crossover lies between the last two
stops, inside the span, and on built double track with no built crossover at the far stop no closed cycle exists, so
`route_cycle` can't give the open return those 3 tests assert. `part_back` step 3 stays on `route_hops_t` as on master;
this task lands the waypoint half only. The part-built return moves to T-5687 (the final stop-router delete), which must
give an open return on built track without a closed cycle, or bring the rule question to her.

Revised after Neon's check (notes/T-5877-check.md item 5: Pass 3's hit test and run gate, part_back's alignment; item 4's
visible change). Written 12-09 against master cbd25e5b5 (T-5684 640b4bda0, T-5892 41ee660dd and T-5486 0c7446b6f landed). Landing 7 of
notes/T-5537-reslice.md, with Carbon's fix 4 (artifacts/trainworld/review/t5537-reslice-carbon-2026-12-09.md). Her
12-09 principle: exact stays fixed, normal lines follow cost. Paths are under `trainworld/sim/src/track/`. Nothing here was run.

## Simplest model and invariant
- **Invariant:** every route a waypoint edit prices or commits, and every return a part-built line runs, comes from the
  one router: `route_cycle` on existing track, `propose_cycle` where crossovers are needed, ranked by the cycle's own
  seconds (`Cycle::cost_s`). No hop search (`route_hops_t`, `route_hops_relaxed`) and no `order_cost` answers either.
- **Store once:** the line (runs, `vias`, `line_back`) is already stored once. These are the last two places that work a
  route out with the old hop search beside the router; the fix is to ask the router, not to store more.
  - `via_slot` routes each candidate with `route_via_cand` (the via commit's own route) but ranks by `order_cost`
    (T-1899's metre charge, deleted in T-5687) and a reversal count (`base_revs`, the cap her 12-09 "cost decides"
    removes; T-6021 lists it as left over), over every hop of both runs: O(stops) cycles.
  - `via_slot_relaxed` re-runs the stop list per hop on the relaxed hop graph to pick a hop needing crossovers, which
    the planner then lays with the router anyway (`plan_crossovers_for_edit` -> `lay_input`).
  - `part_back` step 3 routes a part's return with `route_hops_t` when there is no built stored slice and no partner
    (the one-way loop arc, tests.rs:407).
- **Why nothing simpler:**
  - **Not `choose_runs`** (the task's Context said so): it prices with `route_existing_in`, the stop commit's routing,
    while `put_line_via` commits `route_via_cand`'s. Pricing one routing and committing another is the R36 fault class;
    `choose_runs` also takes `Runs` and has no hit check. The shared idea ("existing track, then the proposer, cheapest
    seconds") stays in two short loops with different tie rules, named for the code health fold.
  - **Storing a part's return:** a one-way loop's plan has none; it exists only while the loop is part built, so
    storing it means a rewrite at each construction step (T-5669 chose reading).
  - **Deleting step 3 outright** stops a part-built one-way loop arc running until the loop is whole: a rule change.
  - **Later, simpler still:** a waypoint edit as a plain `commit_line` edit (`PendingLineEdit::Via` folded into `Line`),
    once the Via relocation and `without_plats` move into the stop commit: its own landing, after T-5916.

## Changes
- **wasm/vias.rs**
  - `route_via_cand`: returns the `Cycle` (runs and `cost_s`), not just the runs. After T-6021 it is one `route_cycle`.
  - `run_hop_cands`: unpinned (`after` None), each run's hops are cut to the `SHORTLIST_K` nearest the waypoint by
    straight-line added distance (the helper below), kept in hop order; on a move, `prefer`'s hop is added if cut and
    stays first. `after` (Exact Stops "Add waypoint after") is untouched: one candidate.
  - `via_slot`:
    - **Pass 1, existing track:** as now, but ranked by `cost_s` (forward wins ties; `keeps_back` first as now).
    - **Return hops** are tried when pinned to run 1, the track has no partner, `prefer` is run 1, no forward
      candidate ran, or the forward winner lost the back. The `base_revs` term and `revs` go.
    - **Pass 3, crossovers:** only when pass 1 found nothing, the shortlisted candidates go through
      `CycleInput::of(..).without_plats()` and `propose_cycle`, as `plan_crossovers_for_edit_inner` builds its input.
      Run 0's hops first; run 1's only under pass 1's return-hop condition (the `try_return` gate, as
      `via_slot_relaxed` has it at wasm/vias.rs:436-440), so a paired track never lands on run 1 while run 0 works.
    - **Pass 3's hit test is the input, not the path.** `path_hits_vias_in_hop` misreads a proposal: a lane-change
      crossover is two entries on one piece and part (net/propose.rs:38, :85), so `stop_nodes_for` repeats a node and
      `match_stops` cuts the hop before the entry that passes the waypoint. `Pass::new` (net/cycle.rs:434) already
      makes every live waypoint in `inp.vias[r]` a layer the cycle must pass. So a candidate counts when
      `inp.vias[r]` holds `(hop_idx, placed.hop_via())` and the live `held` waypoints of that hop, and the proposal's
      runs pass pass 1's non-empty and joined-back checks. The cheapest `cost_s` wins. Pass 1 keeps
      `path_hits_vias_in_hop` (its paths are real track, as today).
    - It returns which pass won (on track: vias, runs, placed; proposed: vias, placed), or None.
    - Pass 3 never calls the planner per candidate: it sketches, and its Via relocation scans every piece
      (crossovers.rs:2321).
  - `put_line_via`: the Err branch takes pass 3's candidate where it took `via_slot_relaxed`'s; nothing else changes.
- **vias.rs (track):** hop_vias' `added` closure (:147-150) becomes one `Network` helper, the straight-line distance a
  waypoint adds to a hop. `hop_vias`' `best_dist` and `run_hop_cands`' cut both call it.
- **wasm/route_search.rs:** `SHORTLIST_K = 4` beside `shortlist`; the three literal 4s (wasm/lines.rs:1099,
  wasm/platforms.rs:939, :1015) read it, and so does wasm/vias.rs.
- **wasm/crossovers.rs `build_pending_line`:** the Via arm reads `route_via_cand`'s `Cycle.runs`.
- **net/paths.rs `part_back`:** step 3 builds a `CycleRuns` for the part: runs `nodes[0]` and `nodes[1]`, no
  waypoints, `TurnCosts::line`, `line_tram`, and `exact` aligned stop by stop with those two node lists. The line's
  whole runs can't be passed: `nodes` is sliced to `a..=b` (paths.rs:429), so `Pass::new` (cycle.rs:435) would drop
  every mismatched stop, and cycle.rs:453 refuses a cycle whose run-1 end differs from run 0's start by a stand-in.
  - **Alignment:** `run_nodes_opt_of` (runs.rs:658) becomes the one matcher, returning the matched `RunStop`
    (`run_nodes_opt` maps it to `.node`). `part_back` takes its `a..=b` slice for run 0, the same for run 1 reversed
    to `nodes[1]`'s order, and `RunStop::auto(node)` where a run has no stop there (a one-way loop's empty run 1).
  - It keeps `route_cycle`'s run 1 only where every entry and stop is built, as now. Doc steps 1-4 updated.
- **If T-5686 has landed** (grep `relaxed_insert_stops` first): `route_hops_relaxed`, `extract_virtual_hops`,
  `VirtualHop`, net.rs:1708's re-export and crossovers.rs:10's import lose their last reader and go here. Otherwise
  T-5686 deletes them. `find_hop_relaxed` and the relaxed search mode stay for T-5687 (test reader vias_tests.rs:400).

## Readers, from a search
| Thing | Owner | Readers |
|---|---|---|
| `via_slot` (reworked) | wasm/vias.rs:264 | wasm/vias.rs:63 |
| `via_slot_relaxed` (deleted) | wasm/vias.rs:339 | wasm/vias.rs:66 |
| `route_via_cand` (returns `Cycle`) | wasm/vias.rs:245 | wasm/vias.rs:164 (`drop_line_via`), :303; wasm/crossovers.rs:2339 |
| `run_hop_cands` (cut to K) | wasm/vias.rs:208 | wasm/vias.rs:325, :332 (:435, :439 go) |
| Added-distance helper (new) | vias.rs (track) | vias.rs:176, :202 (`hop_vias`); wasm/vias.rs `run_hop_cands` |
| `SHORTLIST_K` (new) | wasm/route_search.rs | wasm/lines.rs:1099; wasm/platforms.rs:939, :1015; wasm/vias.rs |
| `order_cost` (loses one) | wasm/route_search.rs:457 | goes: wasm/vias.rs:317. Stay: wasm/lines.rs:121, :1386; wasm/legs.rs:39; wasm/route_search.rs:728, :761; stop_edit_tests.rs:540, :550 |
| `route_hops_relaxed` | net/paths.rs:804 | go: wasm/vias.rs:375, :382. Stays until T-5686: wasm/crossovers.rs:2279 |
| `extract_virtual_hops` | net/paths.rs:33 | go: wasm/vias.rs:419. Stays until T-5686: wasm/crossovers.rs:2280 |
| `route_hops_t` (loses one) | net/paths.rs:1054 | goes: net/paths.rs:490. Stay: net/paths.rs:1049 (`route_hops`), wasm/platforms.rs:393 (`route_runs`) |
| `run_nodes_opt_of` (returns the `RunStop`) | runs.rs:658 | runs.rs:675 (`run_nodes_of`, read at :446, :686), :681 (`run_nodes_opt`, read at perdir.rs:657, :658); net/paths.rs `part_back` (new) |
| `part_back` | net/paths.rs:466 | net/paths.rs:429 (`line_stretch_with_back`, read at :367 and service/build.rs:330) |
| `propose_cycle` (new reader) | net/propose.rs:249 | wasm/platforms.rs:615; wasm/turns.rs:239; wasm/detour.rs:96 |
| `route_cycle` (new reader in paths.rs) | net/cycle.rs:756 | net/cycle.rs:184, :190; wasm/turns.rs:230, :332, :361; wasm/vias.rs:249, :254; wasm/detour.rs:95, :111; world/impact.rs:54, :293 |
| `PendingLineEdit::Via` | wasm/crossovers.rs | wasm/crossovers.rs:2316, :2405, :2508 (T-6022 deletes :2508's block); wasm/vias.rs:90, :106 |

## Deletes
- wasm/vias.rs: `via_slot_relaxed` (about 105 lines); `base_revs`, `revs` and the `order_cost` score in `via_slot`.
- net/paths.rs: `part_back` step 3's `route_hops_t` call and its doc line.
- Conditional on T-5686 having landed: `route_hops_relaxed`, `extract_virtual_hops`, `VirtualHop`, their re-export and import.
- docs: the two `route_hops_t` mentions in docs/track-and-service.md (:380, :2300).

## What the player will see
Usually nothing. Placing or moving a waypoint on a long line is quicker: the game tries the few stretches between stops
nearest it, not every one. It goes where the round trip is quickest in seconds (before: metres plus a 5 km charge per
reversal, nearly always the same stretch), and one whose only possible stretch is not among the four nearest is
refused. One needing new crossovers goes in the stretch where the round trip with the proposed crossovers is quickest in
seconds; before, the stretch with the fewest reversals, then fewest crossovers, then least time, won. On
double track it stays on the forward trains even when that adds a reversal. A partly built one-way loop runs its arc
back as before, perhaps on another platform at the arc's ends where quicker. No new player text. A changelog item only
if the scan phase shows NYC line 1's placement at least a second faster. No ack: E22's approximation, extended.

## Edit time and derived state
- A waypoint add or move goes from every hop of both runs (about 96 `route_cycle` calls on NYC line 1, plus O(stops)
  relaxed stop-list searches where none runs) to `SHORTLIST_K` + 1 hops per run times the places in that hop, then as
  many `propose_cycle`. No whole-world scan in the hop loop (`via_xy` once, arithmetic per hop).
- `part_back`: as many calls as today, `route_cycle` for `route_hops_t`, only for part-built lines with no built stored
  slice and no partner. No whole-save work per edit or preview.
- **Derived state: none new.** `vias_now` still rewrites `hop` and `hop_idx` after edits (T-6022, T-6025); a part's
  return is worked out on read, as today.

## Production files
wasm/vias.rs, vias.rs, runs.rs, wasm/route_search.rs, wasm/lines.rs (one literal), wasm/platforms.rs (two literals),
wasm/crossovers.rs, net/paths.rs, net.rs (conditional), wasm/vias_tests.rs, wasm/scan_tests.rs, docs/track-rules.md,
docs/track-and-service.md, DECISIONS.md, notes/T-5877.md.

## Tests, done command, stop rules
- **Before any edit:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`;
    record its NYC and Tallinn lines.
  - Add the scan phase below (test only) and run `agent_cargo.py test edit_scans_real_nyc -- --nocapture`. Record the
    phase's counts and seconds: master's figure.
- **Scan phase** (wasm/scan_tests.rs `edit_scans_real_nyc`, phase "waypoint"): a waypoint on the track line 1's path
  uses in the hop after stop `i`, at the middle of that piece, by `add_line_via`, then undo. It must land in hop `i`
  (`line_vias`). **Stop rule:** after the fix its `RouteCycle` count must be below master's from the before-run;
  otherwise stop and report both. Its budget row is then set by the file's rule (max(2n, n + 10)) from the fixed run.
- **Guard, crossover pass** (wasm/vias_tests.rs; fixture `four_track()`, docs/test-scenes.md): a waypoint on a track
  Local neither runs nor partners, so reaching it needs a crossover. Auto crossovers off: refused with
  NeedCrossovers. On: code 0, the waypoint listed, Local's path passing it. **Premise on unfixed code** (it runs
  through `via_slot_relaxed` there). If no track of the piece gives that in 2 tries, stop and report the shape needed.
- **Part-built:** tests.rs `a_partly_built_one_way_loop_arc_is_watched_for_its_way_back` and
  `a_partly_built_one_way_stretch_never_returns_over_unbuilt_track` pass unchanged; they are step 3's proof. If either
  fails, stop and report; don't edit them.
- `agent_cargo.py test --full` (waypoint routes and part-built returns can move). A failing vias test that asserts a
  hop outside the four nearest, or the return run chosen over a forward one because the forward added a reversal:
  stop and report it (test, hop, costs). Any other failure: stop and report.
- **End:** `t5531_...` again; running and stopped counts equal the first run's, or name each line that changed.
- `node trainworld/checks/gates.mjs --change refactor`.
- **Budget:** "Trip figures, sim" with `--full`; no WASM build or typecheck. NYC figure diff only if t5531's counts moved.
- **Docs:** track-rules.md, two rows at the next free numbers, read at landing (R47 is used twice today, :89 and
  :105; T-6017 takes R48): "A waypoint goes in the hop and place
  where the line's cycle costs least, run 0's hops first when its track has a partner." (`via_slot`; vias_tests.rs) and
  its exception "A waypoint prices the four hops nearest in a straight line, plus the hop it was in when moved."
  (`run_hop_cands`; scan_tests.rs); E22's code column adds `SHORTLIST_K`. track-and-service.md: Waypoints' "Unpinned
  placement" sentence; :380 and :2300 name `route_cycle`. DECISIONS.md Track: the shortlist's lie. notes/T-5877.md: scan figures.

## Order with T-6017, T-6021, T-6022 and others
- **After T-6017, T-6021 and T-6022.** T-6017 leaves wasm/vias.rs code alone. T-6021 makes `route_via_cand` one
  `route_cycle` call, which this plan then has return the `Cycle`. T-6022 (P1 rule change) deletes `verify_via_placed`,
  `count_matching_vias` and crossovers.rs' T-5203 block; this plan only swaps `put_line_via`'s Err-branch candidate.
  They don't fight on behaviour: T-6022 decides what an unreachable waypoint does, T-5877 only how its hop is priced.
  Landing second, T-5877 rebases a small mechanical change onto a settled rule.
- **T-6025** edits `hop_vias`, where `added` becomes a helper: the second to land re-greps. **T-5686** first: see Deletes.
- **T-5916's plan** (`choose_runs` row, :390 note) expects a `choose_runs` caller in vias.rs; there will be none.
- T-5877's Context: "{after:T-6021 and T-6022}", and "priced by choose_runs" becomes "priced by the router".

## Estimate
- **Similar runs:** t5486 46 min (+337/-307), t5875 80 min (+112/-122), t5684 113 min (+49/-171), t5892 113 min
  (+139/-43) (launches.jsonl:584, :589, :605, :607; landings.jsonl).
- **T-5877:** about +90/-150 production, one guard, one scan phase, 3 full-suite runs: **about 80 min**, Gemini Neon.
- **If it runs over, split by landing:** "Part-built returns on the one router" (net/paths.rs, docs :2300; about 25
  min), then "Waypoint slots on the one router" (the rest; about 60 min). They share no code file.

VERDICT: simplest
edit time ok
derived state: none new
visible: waypoint placement tries the four nearest stretches, by round-trip seconds; part-built one-way loop arcs run as before
gaps: folding the waypoint commit into commit_line (a later landing, after T-5916); the K = 4 rule now also refuses a waypoint whose only working hop is farther
