# T-7760 plan: one mark says what is a crossover

Rewritten 2026-12-27 from the code on master 98e391f71 (nothing built or run). The checks in `T-7760-check.md` were on the older text; its fixes are in. T-7388 (a double click carries on past crossovers) is done: T-7953, 144d606ed. **This is the sim half, one landing.** Start when T-7970's landing 1 is on master.

## 1. The rule

**A piece is a crossover if it carries the stored mark and isn't a merge (2+ tracks at one end, one at the other). Every walk along track asks that one question, `is_crossover_single`.**

The mark is written when a crossover is laid (`crossover_single_data`) and when an old save loads (`mark_laid_crossovers`). A merge drawn beside a double carries the mark too, so the merge test belongs to the rule. Pasting an old clip is the one place that forgets to write it (step 7).

Three questions stay, because they are different ones:

- **Was this piece laid by the crossover code?** The mark alone, merges included: `edge_crossover`, which the page, adding a track and a line's cleanup read.
- **Can a train turn back over this link?** `stub_crossover`. Trains turn over links the player drew too (`t6822_split_singles_turn_at_a_drawn_crossover`), and those have no mark.
- **Which track is the crossover beside?** `crossover(e)`, `host_run`: prices, drawing, room.

## 2. Why: the count (43 saves, 18 games, 2,060 pieces, 12-26)

| Pieces | Stored mark | Shape (`is_crossover_single` today) | `crossover_across` today | What it is |
|---|---|---|---|---|
| 1,455 | yes | yes | yes | ordinary crossover |
| 572 | yes | yes | **no** | both crossovers of a scissors |
| 4 | yes | **no** | yes | automatic crossover between two single tracks |
| 1 | yes | **no** | **no** | crossover whose track was removed at one end (Delhi, piece 86) |
| 28 | no | no | 16 yes, 12 no | links the player drew, 30 to 833 m: never to be marked |

No piece has the shape without the mark, no automatic one among these lacks the mark, and no marked piece is a merge. Numbers: `artifacts/trainworld/scratch/plan7760/results.json`.

## 3. Steps (paths under `sim/src/track/`)

1. **`compile.rs` `is_crossover_single`** keeps its name and its callers. New body: false unless `edge_ok(e)`; then true if the mark is set and `merges_tail(e) != Some(true)`; else, only while `unmarked_crossovers` is set (an old save still loading), `self.crossover(e).is_some()`. Both halves are needed during a load: old crossovers have no mark yet, and the ones the load lays between two singles have no shape.
2. **`mark_laid_crossovers`** asks `self.crossover(e).is_some() || self.orphan_host(e).is_some()`. The only place left where shape decides the mark.
3. **`laid_crossover` goes.** `line_ports` (loses its own `merges_tail` test), `waits_on`, `opposed` (twice), `edit_from` and `needed_crossovers` read `is_crossover_single`. `lines_shortened` (`world/impact.rs`, new with T-7960) wants a crossover or a merge: `net.edge_recs[e as usize].is_crossover() || net.host_run(e).is_some()`, the same answer as today.
4. **`path_crossover` goes** (`wasm/turns.rs`). `crossover_users` and `line_crossovers` read `self.edge_crossover(e)`, the mark alone. Not `is_crossover_single`: an automatic crossover whose track was narrowed beyond one end looks like a merge, and the cleanup would take it from a line that runs over it. Everything done with these lists is for automatic crossovers or ones in a platform's way, which all carry the mark.
5. **`stub_crossover`** ends in `|| self.crossover(s).is_some()`: today's answer, so no turnback changes.
6. **`crossover_across`**: right after the `n0 == n1` test, `if self.is_crossover_single(s) { return true; }`. This is the scissors fix. The rest then only decides whether a drawn link is a branch; its comment says so.
7. **`paste`** (`wasm/copy.rs`): just before `src.own_vias()`, `if std::mem::take(&mut src.unmarked_crossovers) { src.mark_laid_crossovers(); }`. A clip from before the mark pastes its crossovers unmarked today, and only the shape test hides it.
8. **Platforms** (found on this reading, missing in the first plan). A platform's walk (`continues_across`) reads `is_crossover_single`, so it now passes a built crossover between two single tracks. What takes such a crossover out must agree, or Construct refuses a station the click accepted. So in `reached_crossovers` (`wasm/stations.rs`, in `add`) and `platform_shift` (`net/stations/shift.rs`, `is_xo`), `crossover(xo).is_some()` becomes `is_crossover_single(xo)`. `drop_turnback_ops` already handles one with no track beside it. This is E32 as written.
9. Comments that name the removed functions or the shape: `loops.rs` `crossover`, the helper above `t7339_single_track_bypass_is_no_crossover`.

**Stay as they are:** `split_plan_in` (`net/paths.rs`), which writes the same rule out on purpose, before the network is derived; the other readers of the raw mark (`addtrack.rs`, `crossings.rs`, `drawn.rs`, `ends.rs`, `polylines.rs`, `links.rs`, `move_plan.rs`, `put_back.rs`, `net/edit.rs`, `encode.rs`, `span_obstacles`, `bp_crossover_hits_span`); every other `crossover(e)`, which needs the track beside it.

**One corner changes and is accepted:** a crossover whose track was narrowed beyond one end counts as a merge in `waits_on`, `opposed`, `edit_from` and `needed_crossovers` too (today only in walks). None of the 43 saves has one.

**Not planned:** dropping the link test for drawn links. It needs a new save level and branch marks in every older save, and players would see nothing.

## 4. What a player sees

| Case | Change |
|---|---|
| scissors | "One way" on a track, and a double click that traces one track, carry on past it, as past a single crossover. |
| crossover between two single tracks | No point can be added to it. With automatic crossovers on, a platform that reaches it moves it out of the way. Both as for any other crossover. |
| crossover with a cut end | No point can be added to it. |
| drawn links | Nothing. |

No direction changes when a save opens: the scissors found are all on 2+ tracks, where automatic directions don't use this answer.

**Strings:** none. **Changelog**, one item, `--area track --fix`: "fixed One way stopping at a pair of crossovers that cross". The double click's item is in already.
**Stops and waypoints:** neither needs anything; both reach crossovers through these functions.
**Rule rows:** none changes. R55 names `crossover_across`, which stays; E32's functions keep their names. **Goals:** none made less true.

## 5. Saves and undo

No new bytes, block or level (body level stays 18). Saves from body level 16 hold the mark; older ones get it at load, as now; older clips get it when pasted (step 7). The mark is part of the piece's tracks, so undo carries it. Known and unchanged: where an old save's track beside a crossover was already cut to one, the two can't be told apart.

## Production files

- `trainworld/sim/src/track/compile.rs#laid_crossover#mark_laid_crossovers#is_crossover_single`
- `trainworld/sim/src/track/stubturn.rs#stub_crossover`
- `trainworld/sim/src/track/ways.rs#crossover_across`
- `trainworld/sim/src/track/loops.rs#crossover`
- `trainworld/sim/src/track/net/corridor.rs#line_ports`
- `trainworld/sim/src/track/net/cycle.rs#waits_on`
- `trainworld/sim/src/track/net/opposed.rs#opposed`
- `trainworld/sim/src/track/net/paths.rs#edit_from`
- `trainworld/sim/src/track/net/stations/shift.rs#platform_shift`
- `trainworld/sim/src/track/world/impact.rs#lines_shortened`
- `trainworld/sim/src/track/wasm/turns.rs#path_crossover#crossover_users#needed_crossovers#line_crossovers`
- `trainworld/sim/src/track/wasm/stations.rs#reached_crossovers`
- `trainworld/sim/src/track/wasm/copy.rs#paste`
- `trainworld/sim/src/track/wasm/oneway_tests.rs`
- `trainworld/sim/src/track/wasm/conns_tests.rs`
- `trainworld/sim/src/track/wasm/mend_tests.rs`
- `trainworld/sim/src/track/wasm/turns_tests.rs`
- `trainworld/sim/src/track/wasm/tram_tests.rs`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs`
- `trainworld/docs/track-and-service.md`
- `trainworld/changelog/next.json`

## 6. Tests (no new `#[test]`, so no rule row needs a name)

1. `t7176_double_track_way_carries_past_a_crossover_to_a_fork`: a second crossover the other way between the same two junctions (check that both singles join the same two nodes; `draw_xo` may return the first one). The reach still covers the three west pieces and setting the way changes them all. Fails today.
2. `t6889_turnback_laid_across_split_singles`: **one expected result changes, approved here:** `is_crossover_single(xo)` is now true. The `laid_crossover` line goes.
3. A helper called from that same test, for step 8: the same scene with its crossover constructed, then a blueprint station on one leg whose platform covers the crossover's end. It is accepted, `crossovers_in_way` lists the crossover, `construct_all` returns 0, that crossover is gone and the line runs. If the station is refused for another reason at two spots, stop and report the shape.
4. A helper called from the test that calls `t7381_paste_beta_split_clip_keeps_directions`: a double with a drawn crossover, written with `encode_at_level(&net, 15)` (the last level without the mark) and pasted; the pasted piece answers `edge_crossover`. Check first that `save::is_merc` holds for those bytes (other frames are marked on conversion), and that it fails without step 7.
5. `t6823_an_auto_crossover_across_singles_is_cleaned_up` makes a drawn link automatic by hand, without the mark the game's own have. Setup only: `d.tracks.mark_crossover()` where it sets `d.built = false`. Asserts stay.
6. `t7112_her_day56_gets_an_auto_crossover` and `t7112_her_day55_turns_without_her_crossover`: `!net.is_crossover_single(e)` becomes `net.crossover(e).is_none()`, which is what it meant. Counts stay: one on day 56, none on day 55.
7. `t7339_single_track_bypass_is_no_crossover`, `laid_west_of` and `draw_near` read `is_crossover_single` for `laid_crossover`. Same results.
8. Everything else passes untouched, `t6822_*`, `t7128_*`, `t7253_*`, `t7329_*` and the other `t7112_*` included. Any other expected result that would change: stop and report it.

## 7. Done (budget row "Trip figures, sim", plus the save check, since the load's marking changes)

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    node trainworld/checks/held-saves.mjs
    node trainworld/checks/gates.mjs

Held saves: no row or figure that master's own build doesn't show (run it once more with `--new C:/Users/anita/projects/maps/trainworld/app/src/wasm/track`). Master's landing set at 56ce171d5: 11 saves, 407 running lines, 0 failures. No game run and no edit count: nothing changes in the app, and each replaced call does less work.

Docs, `track-and-service.md`: the paragraph on saved marks ("From body level 16", the rule of section 1 and that pasted clips are marked too) and "A set way spreads" (past a scissors too). `ui-building.md` and the wiki are right as they are.

## 8. Order, size, builder

- **After T-7970's landing 1** (tree t7970: `wasm/turns.rs`, `net/cycle.rs`; it adds no reader of these functions).
- **Not beside** T-7928 (claims all of `net/cycle.rs`), T-7951 or T-7973 part B (`wasm/turns.rs`). T-7929 shares only `tram_tests.rs` and a doc, T-7927 nothing. T-7761 comes after.
- About 35 lines out, 20 in, tests about 70 in. About 75 minutes, one landing. Claude Opus: a wrong answer here shows up as a line quietly losing its crossover.

## Fixes from the second check (T-7760-check2.md, 12-27; they win over the text above)

1. Section 6 item 3 can't be set up as written: a new planned station over a built crossover is refused, and stays refused. Only lengthening a planned station may move a built crossover (E32). Place a shorter planned station clear of the built crossover, then lengthen it over the crossover's end. Section 4's table row says "lengthening a platform".
2. Four readers of `crossover(e)` only ask whether it is there and don't need the track beside it: one in world/impact.rs, one in net/propose.rs, two in net/xo_room.rs. They stay as they are; don't count them among those that need it.
3. A save from before level 16 with a crossover across singles in `auto_turnbacks` would keep it unmarked. None of the 43 saves has one. When the load found the marks missing, mark the pieces in `auto_turnbacks` too if that is one line; if it takes more, leave it and say so in the report.

## The track lead's answer on links drawn by hand (t6571, 12-27; it wins over the text above)

**The rule:** a single drawn with the route tool gets the mark when it is laid, if it then has a crossover's shape (`crossover(e).is_some()`). It is asked in that edit and never again.

1. **Yes, a crossover in every respect.** One drawn with the route tool from rail to rail already is: `crossover_ops` lays it through `crossover_single_data`, mark and all. The one in t6571 only misses that path, because its first end is a loose track at a branch and the walk along the line can't start there. So platform lengthening may take it (Anita, 12-13: "lets just try to move all crossovers, including ones players laid"), One way goes past it, and it is in the lists. One thing changes from today: a track can't be added to it any more (`can_add_track` reads the mark), as with any other crossover. The clean-up still never takes it, since that asks for automatic ones.
2. **A piece that gets the shape later stays an ordinary single.** So the same drawing in another order can give another answer, and that is fine: what is laid stays what it was laid as. A player could see One way stop there, a point go in, or a station's passing tracks count one more. Lines still turn over it (`stub_crossover` keeps asking the shape). None of the 43 saves has one, and drawing the link again puts it right.
3. **Where: `end_ops` in `world/reroute.rs`, beside the branch marks**, not `drawn_op`. That is where a drawn track's lasting marks are decided already, after its joins are stored, which the shape needs. For each piece of `laid.runs` with one track and no mark yet: if `net.crossover(e).is_some()`, `mark_crossover()` on its entry in `by_edge`. About six lines.
   - **Only `laid.runs`** (new strokes), not `laid.ends`: those also hold reshaped pieces, and a load passes every piece of an old save.
   - **The other edits need nothing.** Add a track lays no new single between two tracks; a paste copies the mark; Construct and joining two pieces keep the piece's own.
   - **Merges stay unmarked here.** Marking them would stop players adding a track to one, which works today.
   - **Cost while pointing:** no trial of its own. One shape test per single drawn, and the mark goes into the `Op::Edge` that the branch mark writes. If it needs a trial or a second apply on a drawing that isn't a crossover, stop and report.

Section 2's "never to be marked" is about the 28 drawn links without the shape; it holds. Section 1: the mark is also written when a drawn single is laid with the shape.

**Tests:** `t6571_passing_tracks_with_branch_keep_spacing_along_platform` passes with its expected results as they are, and `assert_rail_to_rail_crossover` also asserts `a.edge_crossover(xo)`. In `t7631_a_single_between_two_lines_is_no_crossover`, the single between two lines has no mark (one assertion). No new `#[test]`.

**Production files, also:** `trainworld/sim/src/track/world/reroute.rs#end_ops`, `trainworld/sim/src/track/wasm/offset_tests.rs`. Docs: the paragraph on saved marks says when a drawn single gets it.

**The four tests with new setups are fine as changed.** They do show one click that changes: at a terminal with a scissors, a direction set on the line's track now goes on into the platform track, and the other way round, so the two can't be set apart by a click. That is how it is behind a single crossover today, and it is what section 4 promises. Trains still turn there: a train may run a short way against a one-way track to its crossover (`stubturn.rs`), and `set_tracks_way` still reroutes the lines or shows them broken. Read from the code, not run. Say it in the report; no question for Anita.
