# T-6617 plan: old saves get back every drawn passing loop

Written 12-16 against master e047171d3 by a read-only planner; revised after Neon's check (notes/T-6617-check.md,
PASS WITH FIXES: both item 5 gaps folded into Changes 2 and 5 and the done command). Paths are under `trainworld/sim/src/track/` unless they
start with `trainworld/`. Nothing here was run. One landing, builder Astra (codex).

## What the code does today
- `loops.rs` `lay_old_loops` lays each piece's loop as its own edit, in piece id order: the split (`apply_rerouted`), then
  the doubled part (`loop_edges`), then a check that every line on that piece still runs, else it undoes that piece.
- A node station on single track has two pieces, one per side. So its first side is laid, joined and checked while the
  second side is still single, and the second side is laid later onto a half-built loop.
- Since T-6551 (a4458a453) the per-piece edit stores joins at once (`world/reroute.rs` `apply_rerouted_inner`, the
  `laid` exception for loops), `loop_tracks` clears the old single's end ids, and `passing_loop_end`/`on_loop` read
  turns off loop state. Before T-6551 nothing was stored until both sides were double (only the end-of-load
  `loop_link_ops` pass).
- The Polska table (notes/T-6604.md) fits this: 13 of 14 stations keep exactly one side (which one was laid second
  is not yet known). Node 539 loses both; its neighbours 577, 580, 581 are node stations too, so both of its pieces are
  "second sides" of something. Not verified by a run: step 1 below checks it first.
- The station tool never meets this. `wasm/stations.rs` `with_loops` lays every loop of an edit at once: all splits,
  then all doubled parts, then `loop_link_ops` over the parts' end nodes, in one edit (`t4932_node_station_both_sides_loop_pairs_straight_through_only`).

## Simplest model and invariant
- **Invariant: a loop is never half laid.** Every passing loop a load lays is laid the way the station tool lays one:
  all its splits and doubled parts, and the joins at their end nodes (`loop_link_ops`), in one edit built by one
  function (`loops.rs` `TrackWorld::loop_ops`), which both `with_loops` and `lay_old_loops` call.
- `lay_old_loops` lays all of a save's splittable drawn loops in one such try (its splits, then its doubled parts
  with their joins, as today's two applies per piece) and checks the lines that ran once (as
  `passing.rs` `lay_old_passing` has done since T-6179). Only where that edit stops a line: the plans on that line's
  pieces are left out of a second edit, then each is laid alone after it (today's per-piece fallback).
- What is stored once: the joins at a loop's ends, written when every piece of the loop is double. Nothing is joined
  against a half loop and repaired when the other side arrives.
- **Why nothing simpler works.**
  - Linking each piece's own ends in its own edit (calling `loop_link_ops` per plan) still joins the second side
    against a first side whose ends are already stored: `store_joins` and `loop_link_ops` both use Auto's rule
    (`connector`) there, so it changes nothing about the half-laid state.
  - Dropping the `laid` exception in `reroute.rs` undoes T-6604's reason for it (a new loop needs its ends before the
    check) and touches the edit path every player edit runs.
  - Not clearing end ids in `loop_tracks` brings back the T-5578/T-5602 failures T-6551 fixed.
  - Grouping plans by shared station chains whole lines of node stations into one group anyway, with a fallback
    just as large; one edit for the save is the same code with fewer cases.
- **Track rules: 0 rows added, 0 changed, 0 removed.** This is old-save conversion and one shared builder; R13 ("joins
  are stored at laying") already says what the loop edit does. `docs/track-and-service.md` (the `lay_old_loops`
  sentence) is reworded, see Changes.

## Changes
1. **Step 1, confirm the cause (about 10 min, before any code).** A temporary log in `lay_old_loops` on master, run
   by the new Polska test below: for each plan touching the 14 nodes, laid / split refused / doubling refused /
   undone because line L stopped (with `check_line`'s issue). Also print master's total rail metres and each node's
   second-track metres, and the nodes the edge apply hands `store_joins_ops` that are not loop parts' end nodes
   (compared again after the change, step 5). **Stop rule:** if a lost side's plan is refused at the split or doubling (not undone for a
   stopped line), or its other side was not laid by an earlier plan, stop and report the log: the model above
   assumes half-laid loops. The log is gone before landing.
2. **loops.rs, new `TrackWorld::loop_ops(plans, free)`.** The body of `with_loops` from its `loop_plans` result on:
   every plan's `loop_splits`, sketch them, `loop_edges`, sketch those, `loop_link_ops` over the parts' end nodes
   with `doubled` = the parts, its Edge ops replacing the matching ones, unsketch both. Returns the split ops and the
   edge ops (doubled parts, end ids, `Op::Conns`, `Op::Laid`) separately, and the fresh ids; the network is left as
   it was. Nothing, with the ids released, when the splits are refused, as today (all or nothing, as the tool has it).
3. **loops.rs `loop_edges`** becomes private to loops.rs (its only reader is `loop_ops`).
4. **wasm/stations.rs `with_loops`.** Sketch the outer ops, pick `want`, `loop_plans`, call `loop_ops` with
   `|_, _| false`, unsketch, extend with the splits then the edges. Behaviour unchanged.
5. **loops.rs `lay_old_loops`.**
   - Plans are worked out once, as today. Per plan, the lines that ran on its piece, as today's `ran`.
   - **Splittable plans only.** Before any try, each plan's `loop_splits` is sketched alone and unsketched, its ids
     released; a plan whose splits are refused (a cut on a ramp, `Issue::SplitPoint`) is dropped, as today's loop
     `continue`s and as `passing_batch` skips a refused station. So one unsplittable plan never empties the batch.
   - **One try** = `loop_ops` on a set of plans with today's `free` closure (`loop_stations` all built), applied as
     two `apply_rerouted(.., true)` calls inside the try, as today: the splits alone, then the edge ops. Result:
     - Ok(laid) when both apply and every line that ran on those plans' pieces still runs;
     - Err(stopped lines) when a line stopped: undo both, release the ids;
     - Err(all of the set's lines) when `loop_ops` returns nothing or either apply returns Err (undo what applied,
       release the ids): every plan of the set is a suspect, as passing.rs treats a refused batch.
   - Try all plans. On Err: try the plans whose lines did not stop; if that is Err too, all plans are suspects.
     Then each suspect alone, kept only where its lines still run. Only suspects are ever laid one piece at a time.
   - **Joins at the outer pieces' far ends.** Splits go in their own apply with no `Op::Laid`, so on an old save
     (`conns_old`) `reroute.rs` stores no joins for them, exactly as today; only the edge apply carries `Op::Laid`,
     and by then `loop_link_ops` has given every end at the parts' end nodes an id, so `store_joins_ops` there only
     prunes dead pairs. Step 1's log also prints the nodes that edge apply passes to `store_joins_ops` that are not
     parts' end nodes, before and after the change; **stop rule:** after the change that list must be no longer than
     master's in the same run, else stop and report it (joins stored early, before T-6604's mend and relay).
   - Rates put back as today. Returns how many plans were laid (its two test readers assert `> 0`).
   - The T-4932 pass at the end keeps linking saved real loops still on Auto, but no longer collects `laid_parts`:
     every newly laid loop's end nodes already hold ids, and `loop_link_ops` skips such nodes, so pass `&[]` as
     `doubled`.
   - Progress text stays the existing "old passing loops" (no new player text).
6. **trainworld/docs/track-and-service.md**, the `lay_old_loops` sentence: "...has it laid on load, all of a save's
   loops in one edit as the station tool lays them (`loops::loop_ops`), free where the station is built (...), its
   lines keeping their rates. Where that edit would stop a line that ran, the loops on that line's pieces are laid one
   at a time after it, and one that still cannot be laid (a cut on a ramp, or a line that ran would break) keeps the
   drawn loop: ..."

## Readers, from a search
- **`with_loops` (one owner: wasm/stations.rs):** stations.rs:822 (station placement), onetrack.rs:141 (one track to
  both switch). Signature unchanged.
- **`loop_ops` (new; one owner: loops.rs):** stations.rs `with_loops`, loops.rs `lay_old_loops`.
- **`loop_edges` (owner loops.rs:485):** loops.rs:530, stations.rs:920. Both become `loop_ops`.
- **`loop_link_ops` (owner loops.rs:356):** loops.rs:561 (end-of-load pass), stations.rs:924 (moves into `loop_ops`).
- **`loop_splits` (owner loops.rs:461):** loops.rs:516 and stations.rs:910 (both become `loop_ops`); addtrack.rs:428
  (`station_add_ops`) and stations.rs:1743 (loop lengthening) unchanged.
- **`lay_old_loops` (owner loops.rs:504):** world/load.rs:122 (return ignored), overtake/tests.rs:373,
  wasm/lanes_tests.rs:1311 (asserts `> 0`). Return meaning kept.
- **The batch-then-suspects shape** also lives in passing.rs `lay_old_passing` (T-6179). Not folded: passing reads
  each station's ops off the network the one before leaves (`passing_batch`), loops' plans are independent. Name it
  in the report as a second copy.

## Deletes
- `with_loops`' own split/sketch/link body (stations.rs, about 35 lines), moved into `loop_ops`.
- `lay_old_loops`' per-piece loop as the first path (it stays only as the suspects' one-at-a-time step, through `loop_ops`).
- `laid_parts` in `lay_old_loops` and its use as `doubled` in the end-of-load link pass.
- `pub(crate)` on `loop_edges`.
- The step 1 log.

## What the player will see
An old save whose stations on single track had their passing loops only drawn loads with every loop laid again, both
sides. On the Polska day 15922 save, 14 stations get back their second track (1,242.7 m in all), so trains can pass
there again as they did before 0.5.0.3. Loading such a save is the same or a little faster (one edit in place of one
per piece). New games and the station tool are unchanged. T-6551 shipped in 0.5.0.3, so one changelog fix item
(area track, `--fix`, `--note "fixes T-6551 old-save loops"`), no new strings.

## Not asked for
- The end-of-load T-4932 pass links saved loops still on Auto joins; `settle_old_joins` now stores Auto joins for every
  old save later in the load. Should a later task check whether that pass can go?

## Edit time and derived state
- **Edit time ok.** Load only. One edit and one line check for the whole save in place of one per piece; the existing
  whole-network scans (`wants_loop` over nodes, `on_loop` in the end pass) run once, as today. The station tool runs
  the same ops through `loop_ops` as before. No per-edit or per-preview work, no cache skipped.
- **Derived state: none new.** The loop's tracks, end ids and pairs are stored in the edit that lays them.

## Production files
- trainworld/sim/src/track/loops.rs#lay_old_loops#loop_ops#loop_edges
- trainworld/sim/src/track/wasm/stations.rs#with_loops

## Tests, done command, fixture
- **Real case (ignored), wasm/passloop_tests.rs `t6617_polska_drawn_loops_laid_on_load`:** loads
  `artifacts/trainworld/held-saves/saves/trainsworld-polska-day-15922.save` from the held-saves folder (path as
  `t6580_held_saves_keep_linked_ends` builds it). Must show: each of the 14 nodes' second-track metres equal the
  "Before T-6551" column of notes/T-6604.md to 0.1 m; total rail metres equal master's figure from step 1 plus
  1,242.7 m, to 0.1 m; no `off_track_pairs` or `non_meeting_multi_joins` at those nodes; every line running on master
  in step 1 still runs.
- **Default suite, wasm/passloop_tests.rs `t6617_node_station_drawn_loop_laid_both_sides_on_load`:** the shape of
  `t4932_node_station_both_sides_loop_pairs_straight_through_only` (Polska's node stations), with `mid` saved with both
  platforms on its one track as `drawn_loops` does for anchors, then reloaded. Must show both sides double, two
  straight pairs at `mid`, the line running. It must fail on master first; if it passes there in 2 tries, the shape
  doesn't reproduce: drop it and report.
- **Done:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; the Polska test with `--ignored
  --nocapture`; `agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree wasm dir>`. It must
  show no failure on any save that master passes in the same run (the other 40 saves' loops and joins come out as
  before), and Polska with no more failures than master (its lines are pinned from before T-6551, so they should
  match better, not worse); any new failure goes in the report with its save and line, never pinned by the worker; `node
  trainworld/checks/gates.mjs --change fix`. No app files.
- **Budget:** "Trip figures, sim" without `--full`; no NYC figure diff (NYC has no drawn loops), no benchmarks.

## Overlap
T-6603 edits world/load.rs and wasm/saves.rs, T-6610 world/ops.rs `apply_spread_updates`: no shared production
file. This plan leaves world/load.rs and world/reroute.rs alone; tests go in passloop_tests.rs, not mend_tests.rs.

## Estimate
Similar: T-6604 (load-time joins and turns, Astra) 82 min for +103/-54; T-6580 (old-save ends, Astra) 31 min for
+135/-110. About +110/-70 here with a 10 min diagnosis and two 41-save checks: **about 65-80 min**.

VERDICT: simplest
