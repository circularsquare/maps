# T-6098 plan: the I5 break at node 419 on her Bastioni save

**Orchestrator 18, 12-10 19:30 (t6098's question):** with the gate gone, a linked single at node 623 (pieces 532 -> 534) got a false Lead because `leads_at` computed its end offset without `linked_end_offs`. `leads_at` reads each end's offset through the drawing's own reader (linked offsets included), never a second formula; no gate comes back.

**Plan after step 1 (12-10):** read-only diagnosis (Opus helper) of step 1's printout in tree t6098 (notes/T-6098.md
there), against master 86c579dd0 (ends.rs, drawn.rs, polylines.rs unchanged since the tree's base 3918ae835). Save
fields read with scratch copies of readsave.py (artifacts/trainworld/scratch/diag6098/, show.txt and eases.txt).
**This section replaces Steps 2 and 4 and the (L)/(E) fixes below. Step 1 and step 3 (`i5_breaks`) are done in the tree.**

- **What the save holds at 419.** 306's track end there has `Join::Auto`, no link, base offset -2 m (laid on 308's
  slot 1 line, T-4727). 419's pairs join 306's end to *both* of 308's tracks (ids 11783-11784, 11783-11785). 308 slot 0
  (key 0, +2 m) runs b to a, slot 1 (key 1, -2 m) a to b. Her save stores no ease on 306 or 308 (LTE2), so key 0 ends
  at +2 m at 419, 4 m from the single: the double was there before the single was drawn onto key 1's line, and
  `end_eases` leaves track an edit doesn't lay where it is (ends.rs module doc). That is a legal stored state.
- **So 419 holds a stored move that is never drawn.** The compile gives the move key 0 (b to a) -> 306 (compile.rs
  `compile_node`; `auto_rank` is None at a 1-to-2 joint, so every end across connects, ways deciding). `reached`
  (ends.rs:80) finds it from 306's end. But `leads_at` skips the single first: ends.rs:332 `if !self.leads_off(c, t)
  { continue; }`, and `leads_off` (ends.rs:104) is true only for a two-way single with a counted Left/Right join.
  306's join is Auto, so no `Lead`, on load as well. The rail map has had no switch drawn onto key 0 at 419 all along.
- **Why the break shows only after the round trip.** On load Line 2 runs both ways on key 1 (stored path slot 1),
  the track the single meets, so its rows join. Re-routed with bare stop ids, both runs take key 0 (run 0 into the
  stub wrong way, R27; run 1 out on its own way), crossing the undrawn move. `lead_ends` has no Lead to match, so the
  308 row keeps its +2 m end: 7.87 m in the plane at Helsinki's `k_at`.
- **Cause, in one line:** `leads_at` decides whether a stored move gets a lead from the single's join kind and way
  (a re-derived policy), not from the stored move and the two stored ends. The distance test at ends.rs:351
  (`(to - from).abs() > LEAD_M`) is already the whole rule.
- **Fix (ends.rs `leads_at`, one place):** delete the `leads_off` gate at ends.rs:332-334. Every move the single's end
  reaches on the straightest wider piece across gets a lead exactly when its two drawn ends are more than `LEAD_M`
  apart. A double that closes onto the single (the usual passing loop end, `end_target`) still meets it and gets none.
  - `leads_off` keeps one reader, `end_target`'s `kept` (ends.rs:146: a side-joined two-way single keeps the double
    apart). Rename it `holds_double_apart` and reword its doc so it no longer says it decides leads. `kept`'s
    behaviour is unchanged: laying stays as it is.
  - Reword `leads_at`'s doc first bullet: "a single's end gets a lead along the straightest wider piece across to each
    track its moves reach there whose end is drawn apart from it".
  - `lead_ends` (polylines.rs:263) needs nothing: the new Lead has `track` = 306's track, `to` = key 0's +2 m end,
    `end` 0 on 308, so both runs' 308 rows move onto `from` (-2 m) and meet 306. The (L) TrackId match and (E) are
    not needed for this break; leave them out (a separate task only if a test shows the metre match missing).
- **Not removed by a chain task.** T-5862 (station homes), T-5687 (stop router), T-6082/T-6080 (track ways and the set
  mark) don't touch `leads_at`, `leads_off` or `lead_ends`. After this fix `leads_at` reads no way at all, so T-6080
  can't bring the gate back. The router's key 0 pick is legal (R9 move, R27 wrong-way stub), so it isn't the fault.
- **Tests.** The tree's `t6098_bastioni_last_stop_round_trips` passing (0 on load, 0 after) is the test. No new unit
  test: `a_move_between_tracks_of_multi_track_pieces_is_drawn_once` covers lead drawing, and the real save covers this
  shape. Then `t5531_real_saves_hold_invariants` (NYC and Tallinn stay at 0 on all three kinds) and the full
  `agent_cargo.py test`. A test that expected no lead where a stored move's ends are apart is the stop rule (CLAUDE.md):
  stop and ask, don't change it.
- **What the player will see.** The rail map now draws the switch (a lead over `TAPER_M`) wherever a single meets one
  track of a double and the other track it connects to ends apart: at 419 in her save on load. Line 2 no longer steps
  sideways there after a stop edit. Changelog (area track, `--fix`): "Switches where single track meets the far track
  of a double are drawn, and lines no longer jump sideways there".
- **Docs.** track-rules.md R9 row, code column, adds `ends.rs` `leads_at` (a stored move is drawn) and the test column
  the real-save test. test-scenes.md "Her saves" Bastioni row names the test.
- **Production files:** trainworld/sim/src/track/ends.rs#leads_at#leads_off#end_target;
  trainworld/sim/src/track/wasm/mend_tests.rs#t6098_bastioni_last_stop_round_trips#load_breaks (done);
  trainworld/sim/src/track/wasm/polylines_tests.rs#i5_breaks#check_i5 (done); trainworld/docs/track-rules.md;
  trainworld/docs/test-scenes.md.
- **Estimate:** about 30 min for the Neon worker continuing in tree t6098: about 5 min for the edit, the rest for the
  real-save test, t5531, the full suite and gates. About 45 if a suite test expects no lead and has to be reported.

**Neon check folded (orchestrator 18, 12-10; notes/T-6098-check.md, PASS WITH FIXES):** (L) also stores `t: TrackId` on `RailAt` (polylines.rs) so `lead_ends` can compare it with the `Lead`'s reached track. (E) as written changes nothing: for a 2+ track piece `linked_end_offs` already gives the same sum as `RailAt::off_at`. If step 1 points at (E), check `linked_end_offs` returning `None` (`!is_link()` or `wide.len() != 1`) and the sign at drawn.rs:96, and stop and report instead of rewriting the formula.

Written against master e67c905ae, read only. Paths are under `trainworld/sim/src/track/` unless they start with `app/`
or `trainworld/`. Nothing was run in a game or cargo. The save was read with `pipeline/readsave.py` (scratch scripts in
artifacts/trainworld/scratch/plan6098/).

## No chain task deletes the cause
T-6099/T-5862 (notes/T-5862-plan.md) delete slot stations and station turning; T-5537's remaining landings and T-5687
(notes/T-5537-reslice.md) delete the stop router. None touches `wasm/polylines.rs`, `ends.rs` `leads_at` or `drawn.rs`
`linked_end_offs`, where the rows meeting at 419 are drawn. I5 is a drawing invariant: it must hold whatever route the
router picks. So this is planned, not left to the chain.

## What her save says (new; corrects the diagnosis)
- "line 1 'Line 2'" is Line 2 (19 stops, Sirbi to Laagna tee). Laagna tee (node 418) is an anchor station on piece 308,
  a 244 m double between node 419 and node 417. Its platforms are on both tracks, 80 m long, centred 60 m from 419.
  Piece 306 (416 to 419) and piece 307 (beyond 417) are single, so 308 is a passing loop with the terminus inside it.
  The stored path ends (306, 308 part 0).
- **Node 419 is the switch where single 306 meets the double. It is not a stop.**
- Which I5 check names a node (railPolylines.ts `i5Breaks`):
  - The stand check names the stop's own node. `stop_stands_in` writes `run.nodes[run.stop_idx[i]]`, which at an
    anchor is the cut node, 418.
  - The branch check names a branch's first node. A branch that starts at 419 always attaches, because both spines
    pass 419.
  - The join check names `p.nodeB`, the node between two consecutive rows of one chain.
- **So the break is a join gap at 419.** The 306 row and the 308 row of one run are drawn more than 0.5 m apart. The
  diagnosis's case (a terminus stand past every drawn row) would have named 418. It may still be the "+1" second
  break, and step 1 lists it if so.
- Two rules decide where those rows end at 419, each derived on its own:
  - (L) `lead_ends` (polylines.rs) moves the double's row end onto the single, but only for the track a `Lead` reaches
    (`ends.rs` `leads_at`). It finds that track by comparing offsets: `l.to` within 0.5 m of the row's end offset, or
    of its own offset. The Lead already knows the track it reaches (`u` in `leads_at`) and drops it.
  - (E) `linked_end_offs` (drawn.rs, E16) draws the single's end at the joined track's offset, using its own formula
    (`track_ease_off + spread_push_at`). The double's row reads that track through `RailAt::off_at`
    (`track_ease_off + pushed_at` over the `spread_all` index).
- Why the round trip can reach it: dropping Laagna tee makes Mustakivi the end. Putting it back with bare node ids
  routes the terminus without the stored side and place picks. Trains may then run on 308's other track (the case for
  (L)), and the station's platforms and spread may be laid again (the case for (E)).
- Not known without a run: whether the gap is already there on load, which run it is on, and whether (L) or (E)
  misses. Step 1 finds out.

## Simplest model and invariant
- **Invariant (R37, R40, I5):** on load and after any stop edit, consecutive rows of a chain meet within 0.5 m, every
  branch attaches to a spine, and every stop's stand point lies on a drawn row of its line. This includes the brief's
  stand point invariant.
- **Store once:** each drawn end at a switch comes from one source, never re-found.
  - (L): the Lead carries the TrackId it reaches, and `lead_ends` matches on it. The two metre comparisons go.
  - (E): the single's linked end and the double's row read one function for "a track's drawn offset at a piece end"
    (`RailAt`'s), and the second formula in `linked_end_offs` goes.
  - Either way, a re-derivation is deleted rather than a repair added. Nothing simpler works: the rows are worked out
    per call from track state, so they cannot be "stored" any further back than the identity of the track they meet.
- The real-save check that missed it (`load_breaks`, join gaps only) lists all three kinds after this, from one Rust
  function, so "0 breaks on real saves" means the whole of I5.

## Steps
1. **Name the break on her save** (about 15 min). Add a real-save test, ignored like T-5531's, on the Bastioni save
   (`load_real`). It lists the I5 breaks on load, then does the probe's edit on the three running lines with the most
   stops: `set_stops` without the last stop, then the full list again. Then it lists the breaks again. For a gap it
   prints both rows: run, branch, entry, piece, track key, window, moved bits. It also prints the Leads at that node
   and each row's end offset. Before any fix this is expected to fail at 419. Record the printout in notes/T-6098.md.
2. **Fix by what step 1 shows:**
   - The 308 row is on the track a Lead at 419 reaches, its moved bit is 0, and it misses by more than 0.5 m: fix (L).
     `Lead` gains the reached TrackId (`drawn.rs` `Lead`, set in `ends.rs` `leads_at` from `u`). `lead_ends` matches
     on piece, end, single's track and that TrackId, and the `at` and own-offset comparisons go.
   - The 308 row is on the joined track, its moved bit is 0, and it misses 306's end by more than 0.5 m: fix (E).
     `linked_end_offs` takes the wide track's end offset from the same reader `RailAt::off_at` uses at that end, and
     its own formula goes. Keep the no-recursion guard (it reads the wide track's profile and pushes only).
   - Anything else stops here: no Lead where the run takes a stored move that doesn't meet, a gap that isn't at 419,
     a stand or branch break, or no break at all. Report the printout. That is a different fault, and gets its own plan.
3. **One Rust copy of the three checks.** Add `i5_breaks` in polylines_tests.rs: join gaps, unattached branches and
   stands more than 2 m off, as text, the same three checks as the app's `i5Breaks`. `check_i5` asserts it is empty in
   place of its own branch loop and stand distance assert, and keeps its other asserts. `load_breaks` uses it in place
   of `join_gaps`.
4. Update `lead_runs_onto_the_track_it_reaches` for the new field (fix L only), and add one assertion there: a rail on
   the reached track whose end offset differs from `to` (pushed) still moves. Fix (E) gets no new unit test. The
   real-save test and the existing `t5796_*` spread-and-crossover tests cover it.

## Readers (grep, master)
| Thing | Readers | Owner |
|---|---|---|
| `Lead` | drawn.rs:29 (def); ends.rs:352 (built); wasm/polylines.rs:192 `lead_into`, :269-270 `lead_ends`; wasm/snapshot.rs:135; wasm/polylines_tests.rs:403, :414-420, :462-469; wasm/crossover_tests.rs:455 | ends.rs `leads_at` |
| `lead_ends` | wasm/polylines.rs:295 (`line_entries`), :500 (`line_polylines_in` spines); polylines_tests.rs:414, :419-420, :469 | wasm/polylines.rs |
| `leads_at` | wasm/polylines.rs:218, :469, :687; wasm/snapshot.rs:125; crossover_tests.rs:455; polylines_tests.rs:462 | ends.rs |
| `linked_end_offs` | drawn.rs:108, :133; wasm/draw.rs:753; wasm/polylines.rs:60 (`RailAt::new`) | drawn.rs |
| `line_polylines` / `stop_stand_points` | app/src/workers/clockInvariants.ts:37-38 (`i5Breaks`); app/src/workers/clockMain.ts:533, :537; polylines_tests.rs (many) | wasm/polylines.rs |
| `join_gaps` | wasm/mend_tests.rs:382 (`load_breaks`); polylines_tests.rs:220, :918 | polylines_tests.rs |

`lead_into` and `snapshot.rs` read `from` and `to` to draw the lead link itself. Both stay, so neither changes.

## Deletes
- Fix (L): in `lead_ends`, the `at` local and both metre tests (`(l.to - at).abs() < 0.5`,
  `(l.to - rail.own as f32).abs() < 0.5`).
- Fix (E): the inline offset formula in `linked_end_offs` (drawn.rs:95).
- `load_breaks`' join-only I5 list; `check_i5`'s own branch-attachment loop and stand distance assert (folded into
  `i5_breaks`).

## What the player will see
With the map drawing lines from `line_polylines` (T-6004), Line 2's colour has a sideways step of a few metres at the
switch 60 m before Laagna tee, at street zoom. After the fix the line runs smoothly through the switch onto the
platform track, after the stop is dropped and put back too. No new control, no player text, and no changelog item
unless step 1 shows the step on load in her save as well. Then it is a fix she'd have met: "Lines no longer jump
sideways at a switch just before an end station", area track, `--fix`. The red I5 pill is dev-only (8800 and
`?invariants=1`).

## Edit time
No new scan. Fix (L) swaps two float comparisons for an id compare inside a loop that already runs. Fix (E) calls a
reader of the same cost. The new tests run only in cargo. No per-edit or per-preview work is added.

## Derived state
None new. The Lead's reached TrackId is worked out in the same `leads_at` pass and never stored.

## Production files
- trainworld/sim/src/track/wasm/mend_tests.rs#load_breaks#t6098_bastioni_last_stop_round_trips
- trainworld/sim/src/track/wasm/polylines_tests.rs#i5_breaks#check_i5#lead_runs_onto_the_track_it_reaches
- fix (L): trainworld/sim/src/track/drawn.rs#Lead, trainworld/sim/src/track/ends.rs#leads_at,
  trainworld/sim/src/track/wasm/polylines.rs#lead_ends
- fix (E): trainworld/sim/src/track/drawn.rs#linked_end_offs, trainworld/sim/src/track/wasm/polylines.rs#RailAt
- trainworld/docs/track-rules.md (R37 row's test column names the real-save test)
- trainworld/docs/test-scenes.md ("Her saves" Bastioni row names the test)

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6098_bastioni_last_stop_round_trips -- --ignored --nocapture`
  shows 0 I5 breaks on load and after the three round trips. Run it before the fix for step 1.
- `agent_cargo.py test t5531_real_saves_hold_invariants -- --ignored --nocapture`: NYC and Tallinn stay at 0, now on
  all three kinds. A stand or branch break that shows up there for the first time is not this fix. Stop and report it
  (CLAUDE.md, a test failing unexpectedly).
- `agent_cargo.py test` (the polylines, spread and crossover tests above must pass unchanged but for the Lead field).
- Fixture: her save `artifacts/trainworld/scratch/bastioni/fetched/bastioni-helsinki-day-97.save`. The path comes from
  env `T6098_BASTIONI`, defaulting as `T5531_TALLINN` does. The edits copy probe.js
  (artifacts/trainworld/scratch/t6077/probe.js). No invented map.
- Gates: `node trainworld/checks/gates.mjs --change fix`. No game run is needed. If one is wanted, the orchestrator
  reads the pill's title on her save after the round trips.

## Estimate and builder
About 70 min. Similar finished work: T-6004's drawing fix took 62 min and T-5880's second-derivation invariant fix
68 min (notes/agent-tokens.jsonl). Step 1 is about 15 min of that. If step 2 stops, about 25 min. Builder: Gemini Neon
(track work). If step 1's printout fits neither branch, it stops and hands back. It does not search further.

## Copies to name
The I5 checks live twice: the app's `i5Breaks` (railPolylines.ts) drives the pill, and the Rust `i5_breaks` drives the
tests. That is left for the code health review. Folding the app onto a sim export is a separate change.

VERDICT: simplest. The fix is chosen by step 1's printout: either way a re-derived drawn end gives way to one source.
