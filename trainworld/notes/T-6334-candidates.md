# T-6334: which track rules could go by making the game handle more cases the same way

**Anita, 12-28:** the goal is now at most 110 ("sure, 110 track rules"). A is off: "i'd rather just break it tbh". C is T-8174, D T-8176, E T-8177, G T-8175, B goes with T-7783. That makes 112, two short of the goal. F stays out (track lead).

Read-only study for goal Track 8, 2026-12-28. Nothing was built, run or tested. [read] = I read the code or the words;
[inferred] = my conclusion from reading. Sizes are guesses. Paths are under `trainworld/sim/src/track/` unless said otherwise.

## 1. The count

By script (`artifacts/trainworld/scratch/track-lead/t6334/count.py`), on today's `docs/track-rules.md`:

| | Rows | Literal "except" / "unless" | Total |
|---|---|---|---|
| Today | 110 (15 of them E, 4 of them D) | 11 | **121** |
| After T-7911 (D2 goes, R48 loses its "except") | 109 | 10 | **119** |
| After T-7229 (always cut at a click) | 109 | 10 | **119** |

- The 11: R89, R114, R11, R62 ("unless"); R86, R10, R81, R48, R77, R117, E25 ("except"). Not counted, though they do the same job: R87
  "excluding", R110 "leaving out". Counting them adds 2 to every total.
- T-7229 lets no row go. Its plan says "No row added, removed or reworded"; only the code and test columns of R13, R32 and R33 change. [read]
- **The start figure is ambiguous.** The 118 of 12-15 counted rows only. The same page had 9 except/unless clauses, so it was 127 on the
  yardstick above. 30% off 118 is **82**; 30% off 127 is **89**. The brief uses 82. Section 4 gives both.
- The page was down to 102 rows on 12-18 and has grown since.

## 2. Candidates, best first

Seven changes, 11 off the count in all: 119 to 108. A, B, C, D and E are worth doing (8 off, to 111). F and G are only worth doing if a first check
goes well (3 more).

### A. A loop runs the laps its track allows (2 off)

**Goes**
- E26: "A loop set both ways whose return lap can't be routed shows as broken (`NoLapBack`), keeping its setting; one in a 0.4 save is set One way on load."
- R62's "unless": "New rail loops start Both ways ~~unless existing track without new crossovers allows only one lap, then One way~~."
- D3 would gain a few words so the page stays complete: "...one each way around, or one lap where the track only goes one way."

**Today** [read]: closing a loop tries both ways, and sets One way if only one lap fits (`close_way`). A loop set both ways that later loses one lap
stops running, with "This loop's track only goes around one way". An old save's loop is switched to One way by its own load step.
**Instead**: the setting stays Both ways. The loop runs one lap while only one fits, and the second starts when the track allows it. The line panel says so.
**A player would notice**: you set one track of a double-track circle line one way to rebuild the other. Today the whole circle stops. Then, half its
trains keep going round, and the other half come back by themselves when you finish. Bad side: a loop you meant to run both ways can
quietly run one way, if you miss the note.
**Code that goes**: `wasm/lines.rs` `close_way` and most of `single_lap`; `wasm/mend.rs` `one_way_old_loops`; the issue `NoLapBack` in `net/validate.rs`
(3 places), `net.rs`, `wasm/click_path.rs`, `copy.rs`, `crossovers.rs`, `platforms.rs`, `app/src/game/issues.ts`, `routeFaults.ts`, `LineInspector.tsx`.
**Size**: a day, with the timetable and panel part. [inferred]
**Could go wrong**: this is close to E13, a quiet one-lap fallback deleted on 12-11 (T-6122). The difference has to be that the panel says it.
A stop only the missing lap can serve must still show the line as broken.
**Her words**: 12-11, on broken or one lap: "either one is reasonable. lets do whatever is more straight forward from the systems we have."
12-15: "yes new end loops start both ways." 12-12, on old saves: "yeah we can set them one way when an old save loads." So she was neutral, but this
reverses what was built from her answer, and needs asking.

### B. Waypoints are placed, moved and taken off by the stops' own code (3 off)

**Goes**
- R52: "When a reorder reverses stops around a one-way waypoint, it moves to the run passing it the right way."
- R53: "A free click picks the quickest round trip (run 0 wins ties), but a waypoint added from a waypoint row goes right after it in that hop."
- E5: "Deleting a waypoint's track takes the waypoint out."

**Today** [read]: stops and waypoints now sit in one list (T-8017, 12-27). But a waypoint still has its own place finder (`wasm/vias.rs` `via_slot`, `via_places`,
`price_vias`), is given its place again whenever the stops are set anew, sometimes on the other run (`circuit.rs` `place`), and has its own removal
when track goes (`world/reroute.rs` `gone_ops`).
**Instead**: D4's search places both, and its row reads "Clicking a station or track adds a stop or waypoint...". A reorder that would make a one-way
waypoint run backwards is skipped, as it already is for one-way stops (`quickest_runs`, [read]). Deleting track takes off what stood on it, platform or
waypoint, in one step (R35, R88 with "waypoint" added).
**A player would notice**: very little, which is the point. In rare cases a normal line with a one-way waypoint keeps its stop order where today it is
reversed for a quicker trip. Good side: fewer waypoint-only bugs. About 17 tasks since 11-30 came from the two drifting apart (notes/one-stop-model-plan.md).
**Code that goes**: the functions above, or most of them; the waypoint half of the crossover offer.
**Size**: several days, much of it already planned (T-7783 is open and touches the same code). [inferred]
**Could go wrong**: her 12-15 "no" to letting waypoints float free of the stop order. This keeps them in order. Waypoint clicks must not get slower.
R53 and E5 only count if the separate code is really gone. If just the words move into D4 and R88, it is a merge and the goal says that still counts: then B is 1 off.
**Her words**: 12-18: "the waypoint goes at a specific spot in the exact order, and only affects one run. it shouuld work just like an exact stop".
12-24: "theres probably more we could do to make waypoints consistent with stops so that we stop having to implement things twice".
12-27, saying no to a longer E5: "if a waypoint is truly just like a stop it should be trivial."

### C. Every track's direction is stored when it is laid (1 off)

**Goes**
- R55: "Track direction is player-set and kept, or automatic: a single follows the two ends of the track it is part of, past any branch; 2+ tracks keep their laid direction."
- R12's second half has to widen, or the page loses a fact: "...; only the player changes a track's direction." R65's bracket about automatic direction goes too (not counted).

**Today** [read]: tracks in a piece of two or more store their direction. A single nobody set has it worked out again after edits, from votes at the two ends of
the stretch it is part of (`ways.rs` `derive_ways`, `end_vote`, `run_way_in`, special cases for branches, crossovers, closed runs and terminus branches).
**Instead**: a single drawn off existing track takes that track's direction once (R68, already so). One drawn on open ground is two-way. Neither changes until the player changes it.
**A player would notice**: today, a single on open ground later joined at both ends to one-way tracks becomes one way by itself. Then, it stays two-way and shows
no arrow. Trains run the same and capacity is the same, since R61 counts a single per direction by how trains use it. Good side: drawing a branch can never flip a
track elsewhere, the fault behind T-7112, T-7128 and T-7253.
**Code that goes**: the voting half of `ways.rs` (975 lines in all; I'd guess 400-500 go) and the `edge_infer` column. Old saves work it out once on load and store it, so
the voting code may have to stay for that load. If it does, the player's case still gets simpler, but less code goes.
**Size**: several days. [inferred]
**Could go wrong**: a line's route on a single that used to turn one way may now run it the other way, so held saves must be compared. Undo and split/join must carry the stored direction.
**Her words**: 12-20: "i just dont want people manually setting things and then having it auto change back." 12-19, on no special case for a branch: "yeah no exception i think".
This goes further the same way.

### D. Reordering has no list of exceptions (1 off)

**Goes**: R77's "except": "Normal open lines reorder changed station sets for speed (ties unchanged)~~, except balloons, under three stations, platform clicks laying track and stops after waypoints~~."

**Today**, the four parts [read]:
- Under three stations: there is nothing to reorder. Not an exception to anything.
- Platform clicks laying track: no longer exists. `commit_line_in` skips the reorder when an edit carries other track changes, and the only caller that passes any is a crossover's removal (`wasm/turns.rs`:1592).
- Stops after waypoints: D4 already says a stop added after a station or waypoint goes right after it.
- Balloons: `quickest_runs` returns early for them. This is the one real case.

**Instead**: a line with an end loop is reordered like any open line; its turning loop is how it turns round, not part of the order.
**A player would notice**: clicking the stops of a tram line with an end loop in the wrong order comes out right, as for any other line. Today it zigzags.
**Code that goes**: the `d.balloon()` test in `wasm/order_table.rs` `quickest_runs`, and the `pre_ops` test if a removal may reorder.
**Size**: small to a day, depending on how the order table prices the loop. [inferred]
**Could go wrong**: the reorder could pull a stop on the loop itself into the middle of the line. If so, leave the balloon part and correct the row's dead parts: a true row, 0 off.
**Her words**: none found on balloons and order.

### E. Switching off a move also switches off the track joined to it (1 off)

**Goes**: R81's "except": "Construct all builds what is switched on~~, except track joined to a switched-off move~~; Construct builds the selected line, station or piece either way."

**Today** [read]: track joined to a switched-off move still shows as on, but Construct all leaves it out (`construct_ops_with_plan`, `net.blueprint_joined`). The switch only touches the pieces picked (`switch_ops`).
**Instead**: the switch flips the move and the planned track joined to it together, so what shows as on is what gets built.
**A player would notice**: you plan to move a track and draw a branch off its new place, then switch the move off. Today the branch looks on, but Construct all skips it. Then, it goes off too, and comes back when you
switch the move on. Bad side: a branch you had switched off yourself comes back on with the move.
**Code that goes**: the `blueprint_joined` filter in Construct all (`net/move_plan.rs`). `switch_ops` gains the join.
**Size**: half a day to a day. [inferred]
**Could go wrong**: drawing new track onto a switched-off move must start switched off, or the exception returns.
**Her words**: 12-12: "lets just have them all 3 be bundled and turn them on. and off at once." On 12-14 she split station and track again ("we should be able to divorce the station from the track"); this ties track to track only.
R81 was looked at on 12-26 (T-7892) and kept as it is by the track lead, not by her.

### F. All tracks leaving a station close up together, or stay apart together (2 off, look at pictures first)

**Goes**
- R85: "Evenly pushed bundles parting from a station stay apart through covered forks and later stations, closing before uncovered track or another station's push."
- R86 and its except: "Tracks ending together all stay apart when any of them has no room to close up, except a track inside a neighbour on its push side that closes up."
- One row replaces the three: "Tracks moved apart by a station's platforms stay apart until there is room for all of them to close up."

**Today** [read]: neighbouring tracks are grouped by where they go next, each group decides for itself, and an inside track is then let off so the gap isn't squeezed (`net/spread/parting.rs` `Seams`, `seam_choice`, `first_even`; `net/spread/way.rs` `even_stop`).
**Instead**: one choice for each end of the station.
**A player would notice**: a quad whose outer pair branches off soon after a station. Today the inner pair curves back in on its own; then, it stays wide until the outer pair can close too, or for good if it never can. Straighter, but wider for longer.
**Size**: several days. **Could go wrong**: this is the most reworked track code there is, and a shape a player already has must not move (R3), so old and new stations would differ until edited.
**Her words**: 12-13: "yes, inner ones curving back and outer ones staying wide at loose end should work the same way", which fits. Also 12-13: "in general we dont need to bundle things that are drawn separately ... i think the less bundling the better", which leans against it.
And: "if a single track is heading straight east, andthey extend it straight east, it needs to be straight. any curvature / bending back toward the others would be crazy", which must stay true.

### G. A single drawn along other track stays its own track (1 off, needs one run first)

**Goes**: R70: "A single drawn with no clicks between the two ends of a piece it runs along joins that piece as one more track, on the side its ends lie."

**Today** [read]: after laying the single, `wasm/crossings.rs` `drawn_added_track` checks for this one shape and widens the old piece instead. It exists because in T-6186 (12-11) the second single got the same middle line as the first, and was refused or crossed it.
**Instead**: nothing special happens. Since T-7617 a track runs from the middle of the rails it starts on to those it joins (R6), so the second single should already lie beside the first. [inferred, not run]
**A player would notice**: selecting one of the two no longer selects the pair as one piece. Trains, price and stations treat them alike (R1).
**Code that goes**: `drawn_added_track` whole. **Size**: small.
**Could go wrong**: if the two still overlap, dropping this brings back a refusal, against goal Track 4. Then keep R70. So the first step is the two T-6186 test shapes with the function off.
**Her words**: 12-11: "adding another single turning it into a double is a bit weird because we dont do that in any other situation ... we dont merge tracks into bundles. but i guess its fine."

## 3. Look special, but must stay

- **E38** (a lone platform on one of several tracks serves one way): worked out in T-7134 and settled 12-28. Serving both ways makes trains cross over, or breaks lines. She OK'd the row the same day.
- **E20** (stops change runs only when no slower): T-6665 tried twice to drop it. It lets a line pick up a stop it can now serve. Whether it still earns its place since R44 changed on 12-25 is unsettled.
- **E10** (exact loops don't gain partway reversals): the way an exact line runs is part of what she wants fixed (12-09). Without it an exact loop could start reversing halfway round after an edit.
- **R48, R110, R71, R93** (exact lines beside normal ones): she said no to having one kind of line, 12-15.
- **R97, R74, R101, R107, R117** (passing tracks): 12-16, after pictures: "i think these faetures we hve for passing tracks are helpful and desirable. lets keep them." Without R117's except, expresses couldn't overtake.
- **R82** (no second set of passing tracks): without it, pressing Add passing tracks on 20 stations gives the ones that have them another pair.
- **R10's except** (real-network track): the imported networks have no true levels, so crossings there would be false.
- **R11, R89, R114 "unless"**: physical room. Dropping one means a new refusal (goal Track 4) or a rail that moves by itself.
- **E32** (a longer platform removes crossovers): her 12-13 "lets just try to move all crossovers, including ones players laid. that'll be simpler".
- **E25** (hover shows nothing at some one-way stations): 12-25 "i dont really care that much about hover catching all cases in general". Filling it in adds work to every hover.
- **R113** (click off and on): 12-26 "ok fine". **E14, E15, E31**: each approved; dropping E14 or E31 brings back refusals.
- **E37** (0.4 saves' planned way back): only for old saves, but T-7803, which would have retired that code, was closed 12-26. Taking the row off the page alone is "moved out of the page".
- **E19** (one stroke for two tracks), **R100** (12-15: "leave and reword"), **R91**, **R115, R116** (cable cars, OK'd 12-27): wanted as they are.

## 4. Verdict

**No.** The goal can't be reached with changes that make the game better or leave it as good.

| | Count | Short of 82 | Short of 89 |
|---|---|---|---|
| After T-7911 and T-7229 | 119 | 37 | 30 |
| With A to E | 111 | 29 | 22 |
| With F and G too | 108 | 26 | 19 |

- Even then, B counts for 3 only if its separate code goes. Some replacements put words into rows that stay (D3, D4, R12, R35, R88).
- What is left mostly isn't special cases. 95 of the 110 rows are plain rules or D rows: what a platform is, what a crossover is, what undo does. The page has to describe the whole system, so those can't go without the feature going.
- The changes big enough to close the gap would drop features she has said she wants: one kind of line instead of normal and exact, no passing-track button, or no automatic crossovers. I don't propose them.
- A to C are worth doing for the game anyway. The goal's number is the part to reconsider. A true version might be "no rule is an exception the game could avoid", or a target near 110. That is Anita's to decide.

## 5. Rows that don't match what I read

- **R77**: "platform clicks laying track" has no code left behind it (D above). [read]
- **R59**: "Only loose ends may close a spread" disagrees with docs/track-and-service.md, where a spread normally closes on track that carries on ("The station's tracks come back together on the ramp or after it"; an evenly pushed bundle "eases back over the room ahead"). Its second half matches. [read in the docs; the code side inferred]
- **R19**: the code column names `wasm/turns.rs` `CycleInput::of`, which that file only passes on. The code is in `net/cycle.rs`. A pointer, not a wrong rule. [read]
- **TASKS.md, T-6334**: names E16 and E29, which are already gone. [read]
- R52, R53, E5, E10, E26, E38, R62, R70, R81 and R82 match the code I read. I did not check every other row against its code.
