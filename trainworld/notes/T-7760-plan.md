# T-7760 plan: one mark says what is a crossover (with T-7388)

Written by reading the code of tree `.tw-trees/t7892` (T-7892, not landed yet), plus one count on saves. Build it after T-7892 lands. T-7899 touches other functions in the same area and can land before or after.

## 1. The count

43 saves: `player-typical`, `player-big` and the 41 held saves, opened in the main tree's build. Every single-track piece was asked all five questions. Several saves are one game at different days, so the table takes the largest save of each: 18 games, 2,060 pieces that at least one answer calls a crossover.

The five answers, in the order of the columns:

1. **mark**: the stored mark
2. **shape**: `is_crossover_single` (a crossover beside 2+ track, by its geometry)
3. **laid**: `laid_crossover` (shape, else the mark)
4. **link**: `stub_crossover` (each end joined to one track that carries on)
5. **across**: `crossover_across` (link, and no way round between its ends)

| mark | shape | laid | link | across | pieces | games | what it is |
|---|---|---|---|---|---|---|---|
| yes | yes | yes | yes | yes | 1,455 | 17 | an ordinary crossover |
| yes | yes | yes | yes | **no** | **572** | **12** | both crossovers of a scissors (two that cross in an X, sharing both junctions) |
| yes | **no** | yes | yes | yes | 4 | 3 | automatic crossover between two separate single tracks |
| yes | **no** | yes | **no** | **no** | 1 | 1 | crossover whose track was removed at one end (Delhi, piece 86) |
| **no** | **no** | **no** | yes | yes | 16 | 7 | track the player drew from one track to another, 30 to 833 m |
| **no** | **no** | **no** | yes | **no** | 12 | 3 | the same with another way round, 48 to 829 m |

So they differ on 605 of 2,060 pieces, and 572 of those are scissors. Two facts carry the plan:

- **No piece has the shape without the mark.** The old-save pass finds all of them, also on saves that went through the format conversion first.
- **The unmarked ones are not crossovers.** An 833 m connection must stay ordinary track. The mark must not be put on them.

How exact this is: answers 1 and 2 came from the game (`edge_crossover`, and `add_point`'s refusal). 3 to 5 were worked out in the script from the records the game saves, because those functions can't be called from outside. That a row is a scissors comes from the code and the end counts (4 or 6 track ends at both junctions, every time), not from looking at the map. No marked merge turned up in any save. Script and numbers: `artifacts/trainworld/scratch/plan7760/count.mjs`, `results.json`.

## 2. The model

**Invariant: a piece is a crossover if it carries the mark and isn't a merge (2+ tracks at one end, one at the other). Every question "is this a crossover" in the sim reads that.** The page and the code that adds tracks read the mark alone, so both answer the same on a merge (section 3).

The mark is already written in the right places: `crossover_single_data` when one is laid, `mark_laid_crossovers` when an old save loads. One place is missing, pasting an old clip (section 3).

Two questions stay, because they are different ones:

- **Can a train turn back over this link?** (`stub_crossover`, for `stubturn.rs` and `pair_walk.rs`.) Trains turn over drawn links too (`t6822_split_singles_turn_at_a_drawn_crossover`), so the mark can't answer it.
- **Which track is the crossover beside?** (`crossover(e)`, `host_run`.) Prices, drawing and platform room need the track itself.

## 3. Landing 1: the sim reads the mark

- **`compile.rs` `is_crossover_single(e)`** keeps its name, so its roughly 20 callers and the tests don't change. New body: `edge_ok(e)` first (callers pass dead pieces, and `merges_tail` would fail on one), then the mark, then `merges_tail(e) != Some(true)`. While `unmarked_crossovers` is set (an old save still loading) it answers by shape, as today.
- **`mark_laid_crossovers`** asks `self.crossover(e).is_some() || self.orphan_host(e).is_some()`. The second half stays as it is: it finds a crossover whose joined track was deleted, and without it an old save or clip would lose that mark for good. This is the only place left where shape decides the mark.
- **`stub_crossover`** ends in `|| self.crossover(s).is_some()`: the same answer as today, so no turnback changes.
- **`laid_crossover` goes.** Its five callers read `is_crossover_single`: `line_ports`, `waits_on`, `opposed`, `edit_from`, `needed_crossovers`. `line_ports` loses its `merges_tail` test, which is now inside. A merge still counts as a track there.
- **`path_crossover` goes** (`wasm/turns.rs`). Its two callers read `is_crossover_single`. Its lists are used for automatic crossovers and those in a platform's way, and all of those carry the mark.
- **`crossover_across`**: after its first check, a crossover with two different ends answers yes at once. That is the scissors fix. The rest of the function then only decides whether a drawn link is a branch. Say so in its comment.
- **`paste`** (`wasm/copy.rs`): after the clip's joins are settled, `if take(src.unmarked_crossovers) { src.mark_laid_crossovers() }`. Today a clip from before the mark pastes its crossovers unmarked, and only the shape test hides it. Without this line they would turn into plain track.

**Deletes:** `laid_crossover`, `path_crossover`, the shape test in every walk, the second merge test in `line_ports`.

The places that read the raw mark stay as they are: `edge_crossover` (`wasm/oneway.rs`, what the page reads), `addtrack.rs`, `crossings.rs`, `shift.rs`, `drawn.rs`, `ends.rs`, `polylines.rs`, `links.rs`, `put_back.rs`, `net/stations.rs` 1262, `net/paths.rs` 844, `net/edit.rs`, `encode.rs`. They read the mark already, and for them a merge counts.

**A marked merge on the page:** `edge_crossover` keeps reading the mark alone. So the page and adding a track agree (both leave a merge out), and its answer never depends on the track beside it, so the page's quick update after an edit (`peek_touched`) can't leave it out of date. The price: a double click also carries on past a merge, where the sim counts a junction. None of the 43 saves has a marked merge, so this is left as the simpler choice.

## 4. Landing 2: a double click carries on (T-7388)

`runOf` in `game/blueprintPick.ts` stops wherever more than two pieces meet, so at every crossover. It now builds its neighbours from `w.edges.filter((e) => !e.crossover)`. A double click on a crossover itself picks that crossover alone: `if (start.crossover) return [edge]`, before the walk.

App only, and independent of landing 1: either can go first. It passes a merge too (section 3).

## 5. What the player sees

| case | change |
|---|---|
| scissors (572) | "One way" on a track, and a double click that traces one track, carry on past it. Today they stop there, though they pass a single crossover. |
| crossover between two single tracks (4) | You can't add a point to it, as on any other crossover. A search for a place to turn trains looks past it. |
| crossover with a cut end (1) | Same as the row above. |
| drawn links (28) | Nothing. |
| any crossover | A double click on track picks on to the next junction that isn't a crossover. The pick is longer than today, so Remove after a double click takes more track. |

No direction changes when a save opens: at a scissors on 2+ track, automatic directions don't use this answer. The held saves must show the same lines as master (section 10).

Strings: none. Changelog, two raw items, both `--area track --fix`:

- landing 1: "fixed One way stopping at a pair of crossovers that cross"
- landing 2: "double click on track selects past crossovers"

**Stops and waypoints:** neither needs anything. Both reach crossovers through the same functions.

## 6. Edit time, saves, undo

- **Edit time** should fall slightly: the shape test walks the track beside the piece, and it is replaced by a flag and one look at two junctions. Not measured, and no timed run is needed: every replaced call does less.
- **Saves:** no new bytes and no new save level. Saves from body level 16 hold the mark. Older ones get it at load, as now.
- **Undo:** the mark is part of the piece's tracks, so it goes and comes back with them.
- **Known and unchanged:** where an old save's track beside a crossover was already cut to one, the two can't be told apart (`track-and-service.md` says so).

## 7. The four dangers from T-7746

- **Track beside the crossover narrowed to one.** The mark stays. If only one end was narrowed it is a merge, as today.
- **A plain single drawn between two singles.** Unmarked, and handled as today by the link test and its branch marks.
- **A passing loop's leg.** Never marked, so never a crossover, whatever is added later.
- **A merge, or a crossover that is the only way on.** `line_ports` still returns everything when two or fewer ends meet, and a merge isn't a crossover.

## 8. Not planned

Removing the link test for drawn links as well. It would need a new save level, branch marks written into every older save, and the old test kept for loading. Players would see nothing.

## 9. Production files

- `trainworld/sim/src/track/compile.rs#laid_crossover#mark_laid_crossovers#is_crossover_single`
- `trainworld/sim/src/track/stubturn.rs#stub_crossover`
- `trainworld/sim/src/track/ways.rs#crossover_across`
- `trainworld/sim/src/track/net/corridor.rs#line_ports`
- `trainworld/sim/src/track/net/cycle.rs#waits_on`
- `trainworld/sim/src/track/net/opposed.rs#opposed`
- `trainworld/sim/src/track/net/paths.rs#edit_from`
- `trainworld/sim/src/track/wasm/turns.rs#path_crossover#crossover_users#needed_crossovers#line_crossovers`
- `trainworld/sim/src/track/wasm/copy.rs#paste`
- `trainworld/sim/src/track/wasm/oneway_tests.rs#t7176_double_track_way_carries_past_a_crossover_to_a_fork`
- `trainworld/sim/src/track/wasm/conns_tests.rs`
- `trainworld/sim/src/track/wasm/mend_tests.rs#t7112_her_day55_turns_without_her_crossover#t7112_her_day56_gets_an_auto_crossover`
- `trainworld/sim/src/track/wasm/turns_tests.rs#laid_west_of#t6889_turnback_laid_across_split_singles`
- `trainworld/sim/src/track/wasm/tram_tests.rs#t7339_single_track_bypass_is_no_crossover`
- `trainworld/sim/src/track/wasm/edit_table_tests.rs#draw_near`
- `trainworld/app/src/game/blueprintPick.ts#runOf`
- `trainworld/app/src/game/blueprintPick.test.ts`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`

## 10. Tests and done

Landing 1, extending existing tests:

1. `t7176_...`: a second crossover the other way between the same two junctions (check that both share them). The reach still covers all three west pieces, and setting the way still changes them all. This fails today.
2. `t6889_turnback_laid_across_split_singles`: **one expected result changes, approved here:** `is_crossover_single(xo)` is now true. The `laid_crossover` line goes.
3. A new helper without `#[test]`, called from the same R68 test that calls `t7381_paste_beta_split_clip_keeps_directions` (`conns_tests.rs`, about line 1683), so no new test needs a rule row: a double with a drawn crossover, written with `encode_at_level(&net, 15)` (the last level without the mark), pasted: the pasted piece is a crossover. Check that it fails without the new line in `paste`.
4. `t7339_...`, `laid_west_of`, `draw_near`: read `is_crossover_single` instead of `laid_crossover`. Same results.
5. `mend_tests.rs`: `t7112_her_day56_gets_an_auto_crossover` and `t7112_her_day55_turns_without_her_crossover` look for a new crossover between two single tracks with `!net.is_crossover_single(e)`. That crossover now answers yes, so day 56 would fail and day 55 would check nothing. In both, write `net.crossover(e).is_none()` (no 2+ track beside it), which is what the old call meant. The expected counts stay: one on day 56, none on day 55.
6. Must pass untouched: `t7128_*`, the other `t7112_*`, `t7631_*`, `t7117_*`, `t7219_*`, `t7253_*`, `t6822_*`. If any other expected result changes, stop and report it.
7. Held saves. On master's build now (df9c8329, 12-26), the landing set shows nothing and the full set shows ten rows: Polska day 15922 lines 24, 25 and 54, and game day 324's rail total and lines 16, 32, 33, 36, 55 and 125. This landing must show nothing on the landing set, and no row or figure on the full set that master doesn't. If master's build has changed by then, run its own (`--new C:/Users/anita/projects/maps/trainworld/app/src/wasm/track`) and compare with that.

Landing 2:

1. New `blueprintPick.test.ts`, on `runOf`: past one crossover, past a scissors, stopping at a branch, and a crossover alone. Its top comment names `docs/ui-building.md "The Select tool"` (a heading; "Runs" is only a bullet under it).
2. One double click in the game, with a screenshot. Scene: a copy of `artifacts/trainworld/perfbench/saves/player-typical.save`, the double track beside piece 820 (a scissors, about 136.7225 E, 35.1332 N). The pick carries on past it both ways. If it doesn't reproduce in 2 runs, stop and report the shape you need.

Docs: `track-and-service.md`, the paragraph on saved marks (one rule, and what reads it) and "A set way spreads" (past a scissors too). `ui-building.md` "Runs" (past crossovers).

Landing 1:

```
venv/Scripts/python.exe trainworld/tools/agent_cargo.py test
venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
node trainworld/checks/held-saves.mjs
node trainworld/checks/gates.mjs
```

Landing 2:

```
npm run test:ts --prefix trainworld/app src/game/blueprintPick.test.ts
npm run check --prefix trainworld/app
node trainworld/checks/gates.mjs
```

Nothing of this was built or tested for the plan. Only the count was run. Rule rows: R55 names `crossover_across`, which stays, so none changes. Goals: none made less true.

## 11. Size, builder, time

- Landing 1: about 30 lines out, 20 in, tests about 40 in. Less comes out than the 80 to 100 T-7746 guessed, because the link test stays for drawn links.
- Landing 2: about 4 lines in, 2 out, tests about 50 in.
- Builder: Sonnet for both. The calls are settled here.
- About 60 and 25 minutes (estimates, not from a ledger time).
- Not needed in 0.5.2.

VERDICT: simplest
