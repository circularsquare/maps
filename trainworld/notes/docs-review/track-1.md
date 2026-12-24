# Docs review, share track-1

Share: `docs/track-and-service.md` lines 1-1683 (called T&S here) and `docs/track-rules.md`.

## Summary

- **Size**: T&S 1-1683 is 31,200 words, with 457 task ids. track-rules.md is 188 lines, 5,400 words, 107 rows.
- **How much could go**: T&S 31,200 -> about 18,300 words (41% shorter). About 1,100 of those words move to ui docs and the
  rest (about 38%) is deleted. Estimated section by section from the counted words of the passages listed below, not from a
  trial rewrite. track-rules.md stays as it is but for a few rows.
- **Finds**: wrong now 14; contradicts another doc 4; repeats track-rules.md 12 passages; missing from or loose in
  track-rules.md 9; shouldn't be there 20 passages; hard to use 6; design 2, plus 1 about how the doc is kept.
- **Why it went stale**: DECISIONS.md 2026-12-05 ("rules budget") retired routine T&S updates for track edits, since
  track-rules.md took over. The old text stayed in T&S and still reads as current. trainworld/CLAUDE.md says a section
  a later one contradicts is never left. So: cut every track rule from T&S that a row holds, and keep only what a
  row can't hold (numbers, formats, how a mechanism works).

**Checked in code**: every item under "Wrong now", all backticked identifiers in T&S 1-1683 (564), and about 45 constants
(list at the end). **On trust**: see "Not checked".

## Wrong now, in order of harm

Code paths are under `sim/src/track/` unless they start with `app/`.

1. **Drawing on built track is said to split it.** T&S L632 (Drawn crossovers: "splits the piece at both ends") and the
   branch text. A crossover or branch drawn on built track now leaves the piece whole: it adds a planned junction to the built piece's
   record (`BlueprintNode`, at most 15 a piece), and splits only where that can't be done (`wasm/draw.rs` `cut_at`,
   used by `wasm/route.rs` and `wasm/manual_crossover.rs` `XoCut::Planned`). Lines there aren't worked out again until Construct. No doc and
   no rule row says this; T&S has only "a junction, planned or built" at L28. An agent would write an edit with
   `Op::Split` and bring back the slow edits T-7227 and T-7422 removed.
   Fix: one paragraph under "Routes beside track, crossovers, junctions", and a rule row (below).
2. **How track ends without ids join.** L1165-1170 and L1195-1196 (The graph): ends with no id "meet the ends across by the
   rule below", and flyovers and Rebuild "lay pieces without ids". Now every edit runs `lay_joins` (`world/ops.rs`,
   `world/reroute.rs`), an older save has its joins stored on load (`settle_old_joins`), and invariant I6 reports an unstored
   end (`invariants.rs`). The same paragraph says so at L1202, and R9 and R13 do too. An agent would leave ids out of new track
   and count on the fallback. Fix: delete it and point to R9.
3. **Where a track is drawn.** L309-321 places each end "from the compile's moves and the end's join", with cases for no
   join and old automatic merges. `drawn.rs` now adds the track's own offset, its stored profile and the station push,
   nothing else (R4, R5, R110). An agent would fix a drawing fault with another case at drawing time.
   Fix: replace by a pointer to R4, R5 and R110; keep `track_rows`, the leads sentence and L321-324.
4. **A station said to split its track.** L159: "click on track (it is split there)". Stations are anchors that leave the
   track whole (`wasm/stations.rs` `add_station` comment); the text at L1277-1285 is about exactly that. An agent would look for
   a node or two pieces at every station. Fix: "click on track, which stays one piece".
5. **One-way edits said to be refused for a line.** L359-361 ("else the switch is refused naming it") and L421-422. The code
   never refuses for a line: it reroutes or shows broken (`wasm/oneway.rs` `set_edges_oneway`, `set_tracks_way`). L354,
   L365-366 and R34 say that too. Fix: delete both.
6. **One-way controls that are gone.** L350-353, L362-363: a "Run trains one way" switch, "Use automatic way", "Reverse direction".
   Direction is set on the track picture: right-click flips, Shift-click one or two way, Alt-click automatic
   (`app/src/game/blueprintPick.ts` `directionGesture`). "Stores the run's own way, else 1" also contradicts R65.
   Fix: delete; point to R65 and ui-building.md "One piece in the selection bar". The strings `trackInspector.oneWay`,
   `reverse`, `oneWayAutoTip`, `autoWay` in en.json have no user and can go in the same task.
7. **A corner list that is gone.** L110-117: a corner list in the track inspector with a radius stepper, a level stepper, Remove, and Add corner.
   `TrackInspector.tsx` has none, and ui-building.md L1190-1204 says it has no controls. Fix: delete; "Adding a point" (L150) is the current way.
8. **Smallest curve.** L70-71 "Refused: a curve under 100 m". The limit is the kind's own: rail 25 m, high speed 50, tram 18, busway 12,
   monorail 30 (`wasm/draw.rs` `route_min_radius`, `net/validate.rs` `check_edge`). 100 m is only for traced real lines
   (`TRACE_MIN_RADIUS`). L218-221 has it right. ui-building.md L359 repeats the 100 m. Fix: point to L218.
9. **Quad track as two pairs.** L439 "the 4 button lays two pairs", straight after L437 says new quad track is one 4-track
   piece. Also L556-558, L730, L767-768, L781-782, L811, L857, L994, L1284. In the game two pairs are laid only when carrying on an
   end that has a loose pair beside it (`wasm/route.rs`, `quad`; `two_pair_quads` is true in tests only). An agent would write bridge, ramp and
   branch code for pairs. Fix: one sentence under Quad track, delete the rest.
10. **Water price.** L42 "water's +2" and L743 "cost 2x". Track adds 2.5 to its multiplier (`params.rs` `WATER_SURCHARGE`;
    section 6.4 has it right). 2x is for stations, junctions, crossings and upgrades (`WATER_COST`). Fix: point to 6.4.
11. **Flyover curve.** L676-677 "30 m over the track's smallest, 55 m on high-speed track". It is 5 m over the smallest, which makes
    30 m and 55 m (`wasm/flyover.rs` `LEG_MIN_OVER` = 5). Fix: "5 m over the track's smallest".
12. **A "left or right" join.** L1161-1163 and L306-308. `tracks.rs` `Join` has Auto, Loose and Link. L281-283 already says left and right are from old saves. Fix: delete.
13. **End station distance, three versions.** L159-160 "within half a platform"; L94-95 "half the platform plus 1 m"; E14 "or up
    to 30 m past it". Code: half plus 1 m (`platform_clear`), and the app takes 30 m past the end and 8 m to the side (`STATION_END_SNAP_M`,
    `STATION_END_SIDE_M`). Fix: keep E14, drop the other two (and ui-building.md L398).
14. **Names and pointers.** L501 `find_path_side` doesn't exist. L1552 `kept_headway` is only a word in a comment. L5 calls
    `notes/T-008.md` the "full design, numbers and sources"; it is an archived early note. Fix: drop all three.

## Contradicts another doc

1. Branch from a station: ui-building.md L377-378 "20 m past the platform's end"; T&S L715 and code 5 m (`PLAT_TURNOUT_CLEAR`).
2. Tram top speed: ui-building.md L1198 "80"; code 75 (`TRAM_V_CAP_KMH`).
3. Crossovers: ui-building.md L186 and L911 "the game adds none"; rows D1, D2 and R80 have automatic ones. SPEC.md L244-246 ("adds no
   crossovers") says the same about quad track, in the two-pair terms of find 9.
4. Smallest curve: ui-building.md L359 (find 8).

## track-rules.md: rows that need Anita's OK

The page works: rows are short, findable and mostly have a test. Wording below is a draft.

| Row | What is off | Draft |
|---|---|---|
| new | Planned junctions (find 1) | "Track drawn onto built track leaves the built piece whole until Construct, and running lines keep their routes." |
| new | T&S L1082-1087: when passing tracks open, stops on an automatic platform can move onto them (`passing.rs` `outer_plat_ops`). An automatic change to a line that no row covers | "At a station with passing tracks, an automatic stop uses them if its line is alone that way or a faster line shares it, unless that line already uses them." |
| R42 | Omits two refusals: a flat crossing within 1 m of the platform, and a platform on a ramp (T&S L105-107, L1153) | add "a flat crossing, a ramp" to the list |
| R11 | Silent on tracks less than a full level apart, which can't cross (T&S L1156-1158) | "Tracks on different levels never meet unless a ramp joins them, and cross only a full level or more apart." |
| R108 | Not literally true: a standard double's inside track may be 2 m under the limit (`route_min_radius`), and older saves' tighter track still loads and runs | "No new track's centre line is drawn or built tighter than its kind's smallest radius." |
| E7 | "Half elsewhere" is rounded up, at least 1 (`turn_places`) | "half elsewhere, rounded up" |

No OK needed (not rule wording):
- R80's Code cell holds behaviour in brackets (which leans count while laying). Move it to the 1.5 s lean bullet at the top.
- The Check column cites I1 to I6 and the page never says what they are. Add "I1-I6: `invariants.rs`".
- The top says only 6.1 holds the detail. Rows rest on 6.2 and 6.3 too.
- Code comment: `drawn.rs` line 3 cites E1, a folded row (now R3).

## Repeats of track-rules.md (keep the row, cut the prose to what the row can't hold)

| T&S | Rows |
|---|---|
| L88-104 platform over a joint, lengthening | R42, E14, E31, E32, R33 |
| L290-294 | R105 |
| L373-384 direction | R55, R68 |
| L466-469 crossovers | R13, D1, D2, R80, R27 |
| L559, L570-580 Add a track | R107, R90 |
| L601-611 | R16 |
| L708-727 branches | R59, R66 |
| L946-969 Platforms take room | R3, R8, R59, R85, R87, R104 |
| L1058-1073 passing tracks | R97, R98, R101 |
| L1177-1195 | R66, R105 |
| L1210-1215 | R13, R90 |
| L1371-1398 turnbacks | E7, E30 |

## Shouldn't be there

- **Old saves and history** (delete; the save code holds it): L229-231, L306-308, L340-341, L383-392, L400-409, L437-438, L448-452, L647-652 (a removed
  tool), L874-881, L1089-1091, L1216-1221, L1277-1285. L453-465 (old saves and turnbacks): keep two sentences.
- **Measurements and worked examples** (delete; the tests named there hold the numbers): L685-688, L1450-1454, L1475-1484, L1572-1579.
- **Belongs in a ui doc**: station name suggestions L169-212 (672 words, to ui-building.md "Placing stations"); how upgrades are
  drawn L1108-1130 (406 words, to ui-map.md).
- **Already in a ui doc** (delete): drawing clicks L34-44 (ui-building.md "Clicks"); capacity dots' look L1652-1678 (ui-map.md); tram look L535-541.
- **Reasons**: L1427-1431 and L1568-1571 give Anita's dated reasons. Check that DECISIONS.md has each before cutting, else move it there.

## Hard to use

1. **"The graph" (L1148-1344) is one block of 200 lines and about 4,000 words** under "6.2 Capacity and junctions". It holds how track ends
   connect, how stations are stored, joining stations, line paths, platform order, moves and flat crossings. Someone changing track joins would not look under capacity.
2. "Track settings" (6,700 words) also holds quad track, crossovers, high speed, trams, street and road snap and Add a track.
3. "Add a track" (L559) starts with a side case; what it does comes after a broken sentence ("The bar (T-4024...): one more track").
4. Rules for station and complex names (L440-452) sit at the end of the "Quad track" bullet.
5. Platform-over-joint and lengthening rules (L88-107) sit in "One piece per segment".
6. "Platforms take room" (L931) is 1,600 words with no break.

## The design itself

1. **Store a single track's automatic direction when it is laid.** Two or more tracks already do (`net/conns.rs` `carried_ways`). A single's is worked
   out again after each edit by a vote with many exceptions (`ways.rs` `end_vote`, `base_way`, `merged_leg`, `branch_through`;
   T&S L325-349, 460 words). Worth a task: one rule for both, and about 60 lines of doc gone. It changes R55, so it needs
   Anita's OK: today a single follows its neighbours when they change, and stored it would not.
2. **Drop the two-pair quad path** (`wasm/route.rs` about L1112-1280). It exists to carry on two doubles laid side by side. Laying one
   4-track piece there, or converting old pairs on load, removes it and the exceptions in find 9. Worth a task if few
   saves have loose pairs; not counted.
3. **How the doc is kept**: with the 12-05 decision T&S isn't updated on track edits, so whatever track rule is left in it goes stale. The cut
   plan's edits 2 to 4 fix that once. After them, a track rule goes in a row, and T&S keeps only mechanisms and formats.

## Cut plan

Each edit is one sitting for one agent. Other docs and some code comments link to bold names here, so keep these as headings or bold names: Placing
stations, Levels, Flyovers, Ramping over track, Snap to roads, Station templates, Tram track, A route beside track, Single track meeting double
track, Where tracks are drawn, Platforms take room, What an edge is for, Held until Construct, Station buildings, The graph.

| # | Edit | Words before | After |
|---|---|---|---|
| 1 | Fix the 14 wrong statements in place, with the 4 in ui-building.md. First, since it stands alone | - | about 900 fewer, counted below |
| 2 | 6.2 "The graph": cut, and split into headed parts: Track ends and joins (moves to 6.1), Stations as stored, Line paths, Platform order, Moves and flat crossings | 4,187 | 2,000 |
| 3 | Track settings: split into Single track and direction, Quad track, Kinds of track, Snapping, Add a track; cut repeats and old saves | 6,678 | 3,300 |
| 4 | Geometry (1,117 -> 800), Pieces (1,231 -> 800), Routes and crossovers (2,453 -> 1,500), Water and ramps (1,409 -> 1,100) | 6,210 | 4,200 |
| 5 | Placing stations and levels (1,910 -> 900, names to ui-building.md), Stations (4,588 -> 3,000), Upgrades (1,603 -> 800, drawing to ui-map.md) | 8,101 | 4,700 |
| 6 | Train length (188, unchanged), Resources (1,203 -> 1,000), Delay and slower trains (2,895 -> 1,700), Capacity limits (1,757 -> 1,200) | 6,043 | 4,088 |
| | **Total** | **31,219** | **18,288** |

Edits 2 and 3 each need someone who reads the code as they go. The row changes wait for Anita and block none of these, except that
the prose behind a missing row (L105-107, L1082-1087, L1156-1158) stays until its row is in.

## Checked, and right

- Identifiers: of 564, only `find_path_side` and `kept_headway` are missing from code.
- Constants that match: lateral acceleration 1.1, the 1,796 m top radius, smallest radii, ramp floors and aims, 8 m a level, `SPLIT_ROOM` 5,
  `LEAD_M` 0.5, `MAX_TRACKS` 16, `J3_MIN` 150, `THROAT_MAX_M` 450, crossing times 120/45/150 s, passing 40 s, `CROSS_TURN_S` 25, 240 s
  turn, `PASS_CLEAR_S` 60, 80 settle rounds, upkeep 0.2%, `DETOUR_LEN_RATIO` 1.5, dots at 75%, save levels 94, 100, 103, 108 and 47.
- L325-349 (a single's direction votes) matches `ways.rs`. R82 matches `station_passing_state`.

## Not checked

- `checks/track-rules.mjs` was read, not run, and the behaviour behind most R rows was not compared with code.
- Taken on trust: island and wedge shapes, where a bridge puts its corners, naming distances, station buildings, the following and overtaking
  maths, end-gap rules, road and street snap numbers, and `outer_plat_ops` beyond its text.
- Whether DECISIONS.md already holds each reason marked for cutting.
- No tests, no game. t7618's version of these docs was not looked at.
