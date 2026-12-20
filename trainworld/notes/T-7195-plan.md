# T-7195 plan: a line a delete breaks counts at no junction from the click

**Call made mid-build, 12-20 00:57 (orchestrator, to t7195):** Code-written review passed (artifacts/trainworld/review/t7195-review.md; fix any small point it raises). Rebase onto master (agent-tree.mjs rebase t7195), run your full tests (agent_cargo.py test --full), then report. A failing test: fix your code; ask before changing an expected result, loosening a check or changing a rule.

Written 12-20 against master caf532e3c (T-7190 and T-7210 landed), read only; nothing here was run. Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`. One landing.

Differs from the T-7190 planner's proposal in one part: `Kept::note` does not take the edit's lines (why below). Nothing
here differs from Anita's ask, and no goal is made less true: no refusal, rollback or undo is added.

## Cause, read from the code
- After an answered delete (`run_answered`, `answer_first` on by default) the line's services are owed. The network
  already says the line is broken (`net.line_broken`, set in `derive`), but its `LineSvc` is still the one from before
  the click (ok, running, old runs) until `settle_owed` rebuilds it as `LineSvc::default()` (service/build.rs
  `build_line`).
- `capacity::line_active_rail` reads only the service (`ok && running && !bus && tph > 0`). So while owed, the broken
  line's moves through junctions on track still live count in `Kept::line_units` (`moves`), `pairs_at` keeps node 9377
  busy, and the click patch's node row (`nodes_info_of`, `Kept::busy`) says "crosses". After the settle the service
  is default, the move goes, and the state's row says it doesn't: "the patched rows differ ... nodes 9377: crosses".
- T-7210 already made the TrackApi readers take a broken line as running nothing while owed (`svc_any`), and the page
  does the same (clockPatchLines.ts: a newly broken line is patched `ok: false, running: false`). The capacity and kept
  readers are the ones left reading the old service.

## Simplest model and invariant
- **Invariant: a broken line runs no trains for any reader, from the click on: `line_active_rail` is false for it
  before and after its owed services are rebuilt.** The stored fact is `net.line_broken`; the service only lags.
- **Change:** `line_active_rail` also requires the line not broken (read with `get`, as the `line_tph` read beside it).
  Outside an owed window nothing moves: a broken line's built service is already default, so already inactive.
- **Kept names the line by what it reads.** `line_units` now reads the broken flag through `line_active_rail`, so the
  flag joins `LineMoney.flags` (`line_money`), which `lines_moved` already compares for every line at each refresh. A
  broken flip then names the line to the Kept by the Kept's own rule ("compared at every refresh: a change names it"),
  and `units_key`'s `active` bit makes its units, moves and platform spans worked out again.
- **Why not `Kept::note` taking the edit's lines (the T-7190 proposal):** `note_lines` at the commit already puts every
  touched line in `svc.kept_changed` (the same list the patch's line read uses, `peek_noted_lines`), so it would add a
  second namer for the same lines. The `LineMoney` bit names exactly the flag that is new to the Kept's inputs.
- **Why not store "runs nothing" in the service at the click** (reset the broken line's `LineSvc` in `commit_local`):
  the owed work notes the trains running from that service (`before_edit`, `owed_from`), puts lines back between
  pieces (`put_back_run`) and undoes the first owed click from it. Changing it at the click touches all of that, and
  T-7210 already chose the reader rule for the same window.
- **Track rules: 0 rows added, 0 removed.** No row covers which lines count at a junction while owed; "active running
  rail lines" (docs/ui-map.md, T-5204) already excludes a broken line. Nothing here lets a row go.

## Changes
- **capacity.rs `line_active_rail`:** add the not-broken clause; its doc says "running" includes not broken.
- **wasm/kept.rs**
  - `line_money`: `flags` gains the network's broken bit at bit 8 (`<< 8`), for a line in the network (0 otherwise).
    Bits 0-3 are ok, running, bus, ferry and `live_runs` sits from bit 4 (at most 2, so bits 4-5); 8 leaves room.
    `LineMoney.flags` doc names it.
  - `LineK.used` doc: "an ok rail line's live runs" becomes "an active rail line's (`line_active_rail`)".
- **docs/architecture.md**, the sentence "The patch leaves out a line whose owed services could say otherwise of it
  (broken or mended, ...)": drop "broken or", and add that a line an edit breaks runs nothing from the click, its row,
  junction moves and track in use included (`svc_any`, `capacity::line_active_rail`).

## Readers, from a search (each with its one owner)
Owner of "this line has no route": `Network::line_broken` (written net/derive.rs:358, net/store.rs:519). Owner of
"this rail line runs trains": `capacity::line_active_rail` for capacity and kept readers; `TrackApi::svc_any`
(wasm/service.rs:962) for TrackApi readers.
- `line_active_rail`: capacity.rs:973 (def), :984 `track_in_use`, :1085 `move_conflicts`, :1136 `edges_in_use`;
  wasm/kept.rs:334 `line_units`, :359 `line_plat_spans`, :438 `units_key`; docs/ui-map.md:542 (names it).
- through `track_in_use`: capacity.rs:1010 `append_diamond_crossings_where` (wasm/kept.rs:1508 `crossings`, :1528
  `inactive_crossings`); wasm/service.rs:707 `line_marks`.
- through `move_conflicts`: capacity.rs:1125 `conflict_nodes` (wasm/snapshot.rs:225 `nodes_info`); wasm/service.rs:645
  `line_marks`; tests.rs:674, :687; wasm/flyover_tests.rs:160.
- through `edges_in_use`: wasm/service.rs:646 `line_marks`.
- through the Kept's units: wasm/kept.rs:1486 `busy` (wasm/snapshot.rs:238 `nodes_info_of`, the click patch's node
  rows); :1448 `conflicts` (wasm/service.rs:594 `guard_conflicts`, app/src/workers/clockMain.ts:696); :1471 `platforms`
  (wasm/service.rs:621 `guard_platforms`, clockMain.ts:698); `kept_check` wasm/money.rs:246-248.
- `LineMoney.flags`: written wasm/kept.rs:285 `line_money`; compared :982 `money_moved`, :1004 `lines_moved`.
- Already read "broken runs nothing", no edit: wasm/service.rs:963 `svc_any`, :992 `svc_live`; service/build.rs:455
  `build_line`; app/src/workers/clockPatchLines.ts:55-56, :100.

## Deletes
- No code goes. In docs/architecture.md the words "broken or" in the patch sentence (that case is now patched).

## What the player will see
After deleting track that leaves a line with no route, a flat junction badge (and a flat crossing mark) that only that
line's trains made clears at the click, instead of a few seconds later when its services are worked out (1-6 s on big
saves, notes/T-7184-diagnosis.md). Other lines' trains stop waiting at that junction for the broken line in the same
window (train guard). On 8800 the console's "T-4214 check: the patched rows differ ... nodes N: crosses" after such a
delete is gone. No new player text, and no changelog item (too brief for a player to notice).

## Not asked for
None.

## Cousins, not in this landing
- **A rerouted (not broken) line while owed** reads its old runs at junctions too: the network has its new path but no
  runs until the settle, so its new moves can't be known at the click. It would show as the same check naming a node
  after a delete that reroutes a line through a touched junction. Not seen yet; worth a task only if the check shows it.
- **Money weight of a broken line while owed** (`line_money`'s `weight`, and its copy in `shares_all`, both read
  `s.running`): upkeep shares read the old service until the settle. Not in the click patch; settles with the services.
  The two copies of the weight rule are for the code health review to fold.

## Edit time and derived state
- **Edit time ok.** One indexed read per `line_active_rail` call, inside passes over lines that exist already. The
  `LineMoney` bit rides `lines_moved`, already a pass over the lines at each refresh. No new scan, no skipped cache.
- **Derived state:** the Kept's cached `LineK.used`, `LineK.moves` and `plat_spans`, and from them `pairs` and
  `in_use`, now also depend on `net.line_broken`. Where they are refreshed: `Kept::refresh` runs `lines_moved`, which
  compares every line's `LineMoney` (now with the broken bit) and adds a line whose bit flipped to `noted`; then
  `lines_noted` sees `units_key`'s `active` bit moved and works out `line_units` again (its `used` and `moves` symdiffed
  into `in_use` and `node_moves`, the nodes into `pairs_dirty`, then `pairs_at`), and `platforms_noted` redoes
  `plat_spans`. `kept_check` compares all of them with a whole read (`Kept::from_whole`).
- **Why storing is not simpler:** these caches exist so a click reads a few lines, not every line (T-4299). Storing
  "runs nothing" once in the service at the click (`LineSvc` reset in `commit_local`) would make every reader right
  with no new input, but the owed work reads that service as the trains running before the click (`before_edit`,
  `owed_from`, `put_back_run`, the first owed click's undo), so it moves far more than this landing. The broken flag is
  already the one stored fact; the Kept just needs to name it as an input.
- Sketches set `line_broken` too (`derive_trial`); a line a sketch breaks also counts nowhere while sketched, the same
  reading. Kept is noted only by applied edits, so no sketch reaches it.

## Production files
- sim/src/track/capacity.rs#line_active_rail
- sim/src/track/wasm/kept.rs#line_money#LineMoney#LineK (doc lines)
- sim/src/track/wasm/pick_removal_tests.rs#t7195_broken_line_counts_at_no_junction_while_owed (new)
- docs/architecture.md (the patch sentence, under "Blueprint track, stations and track deletes are applied")

## Tests (what each must show)
Fixture: `scenes::y_junction` (wasm/tests/scenes.rs, as `test_util::scenes`): lines M (Trunk to Main) and B (Trunk to
Branch) through a flat double-track junction, where B's eastbound move crosses M's westbound one. The second break
copies the isolated-station stop click of `t7210_broken_line_reads_no_service_while_owed` (wasm/exact_tests.rs).
New test `t7195_broken_line_counts_at_no_junction_while_owed`, on a fresh scene for each of two breaks:
1. **Delete:** on `scenes::y_junction()` (lines from its struct: `main_line`, `branch_line`, `junction`),
   `delete_parts(&[scenes::piece_near(&a, 4800.0, 0.0)], &[], &[])`, the piece past Main (Main's station node at
   x 4400 splits the trunk route), as `t7190_delete_parts_clears_broken_line_path_and_undo_restores` calls it. If that
   doesn't break M, the piece past Branch, `piece_near(&a, 4400.0, 1900.0)`. Both leave `trunk_piece`, `main_piece`
   and `branch_piece` (the junction's pieces) live.
2. **Routeless stop click** on B (an isolated station, as t7210).

For each:
- before the edit: both lines run, and the junction's `nodes_info_of` flags have the crosses bit (2) set, so the test
  fails on master;
- after it: `owes()` and the line is broken; the junction's `nodes_info_of` row while owed equals its row after
  `settle_owed`, crosses bit clear; `guard_conflicts` while owed equals it after the settle; `kept_check` is "" while owed.
- These stand unchanged in what they expect: `t7210_broken_line_reads_no_service_while_owed`, the four `t7190_*` tests in
  wasm/pick_removal_tests.rs, the flyover_tests junction tests, and the `move_conflicts` tests in tests.rs. If any
  expected result changes, stop and ask.
- If neither delete breaks a line, or the crosses bit isn't set before the edit, in 2 runs: stop and report the shape.

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no route or capacity figure moves: the capacity
  build doesn't read `line_active_rail`, and outside an owed window a broken line's service is already inactive)
- `node trainworld/checks/gates.mjs --change fix`
- Budget: "Trip figures, sim" without `--full`; the NYC figure diff can be skipped. One game check at landing, the
  orchestrator's call: d7184's long pick delete on asianita-day568 (notes/T-7184-diagnosis.md) on the tree's WASM,
  watching for "T-4214 check" and saving the "I5 drawn gap" banner's detail if it shows (notes/T-7195.md asks for it).

## Estimate and builder
- Gemini Neon, **45-60 min**, about 10 production lines and one test of about 60.
- Similar: T-7210 (the same window, TrackApi readers) took 60 min launch to landing for +13/-7 lines
  (launches.jsonl t7210 03:54, landings.jsonl 04:54).

VERDICT: simplest
