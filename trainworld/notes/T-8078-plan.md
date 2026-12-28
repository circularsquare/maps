# T-8078 plan: a line keeps running when single track across its turn is built

Cloud builder, 2026-12-28, on the branch at 5bd5aae9 (T-8074 in). Step 1 only: nothing is fixed. The cause was read in the code and
followed with temporary prints. The rule was then tried once in throwaway code, which is taken out again. Paths are under
`trainworld/sim/src/track/`.

## First, a trial: does a junction have to stop a train running back? (track lead, after Anita's question)

Anita, about the question below: "how can constructing stop a line? ... didnt u just add track, how would adding track take track away?" She is right that it shouldn't, and goal Track 2 says so: "Laying or deleting a track only affects that track." Nothing is taken away. **It is a limit of our own: `stub_walk` ends where any single joins the track.**

- **Why it is there** (`notes/T-5424.md`, second deviation, 12-04): without it, runs against the track's direction "chain into a whole-line wrong-way run paying nothing". A week later (T-6124, R73) such a run got its price: at most 40 km/h past 450 m. So the reason may be gone, or half gone: runs under 450 m are still free, and several could follow one another.
- **If the limit can go, the line simply keeps its turn when track is built across it.** Landing 1 is then not needed, nor the question for track; only a station in the way is left. T-8074's mark could go too.

**The trial, in throwaway code, 40 minutes at most, before landing 1:** in `stub_walk` only, not in placement, let the walk go on along its own track past a single that joins it, built or not, with the price of the whole length it runs. A run against the direction must not lead into another one. Keep stopping at stations. Then:
1. The table below, for track: does every running line keep running, on the same way?
2. The tests that found the chain, `t5415_stub_turn_facing_manual` and `t5169` case 1, and the full suite once: list every changed result, old and new.
3. How many running lines on the held saves take another way, and the three biggest changes.

Report that to me and build nothing yet. **If lines run long stretches against the direction, or many routes move, the limit stays** and the rest of this plan stands as written. Until I have answered, landing 1 waits and nobody asks Anita about landing 2.

## Settled by the track lead, 12-28 (where the text below differs, this holds)

Read on master, nothing run. The cause and parts 1-4 are right. **Two landings: parts 1-4 now, part 5 after Anita's word, and part 5 asks instead of refusing.**

**A. Construct doesn't refuse, it asks first.**
- Goals Track 4 and 9 list every reason a drawn track or a placed station may be refused. A line losing its turn isn't one, and refusing at Construct refuses the track all the same.
- Anita has already said yes to the line breaking: R33 was put to her with "A line left with nowhere to turn breaks when you construct the station, not when you place it" (a-2026-12-20-54).
- What is wrong today is that nothing is said, and Construct can't be undone. Removing track or changing its direction has the same problem and asks first (R34), so Construct does too.
- **One rule for planned and running lines: where Construct would leave a line that has a route without one, it asks first, naming the lines.** Yes builds it. No builds and charges nothing. Lines with no route before aren't named.

**B. Not `NeedCrossovers`.** The app takes that word as a sign that a crossover offer is waiting (`readOffer` in `clock.worker.ts`), and the question also covers causes a crossover wouldn't mend. No refusal is left to word.

**C. It goes before T-8050.** Neither T-8050, T-8054 nor T-7781 takes away anything this changes.
- **After T-8017**, which lists all of `draw.rs` and `impact.rs`.
- T-7751 landing 2 has other functions of `turns.rs` (`lay_*`, `Asked`); whichever lands second rebases. Its landing 3 (T-7769, `draw.rs`) isn't planned yet and starts from this.
- T-7229 will later take out the cut in part 4 and perhaps the mark in part 1, since a planned crossover is then a real junction. That is far off, and this is P1. Keep both small.

### Landing 1: parts 1-4
- R33 already says it ("a new station, platform or track lays the crossovers lines then need"). **Its words don't change**, only its code and test cells.
- **Part 2: `add_route` does call a relay today**, `relay_connected` (T-7751 landing 1): after the drawing, and only for broken lines the new track joins up. Don't leave two in one edit without looking: if those lines can go through the same relay, on the same sketch, `relay_connected` goes. If that comes out longer, keep both and say so in the report. Either way the drawing stands when a crossover doesn't fit, and one undo takes both.
- `drawn_xos` is set around the drawing's commit. It must still be set when the commit goes through the relay.
- Both t7002 tests stay as they are. In the table test, the cases with automatic crossovers off end with the line broken after Construct, as today; landing 2 changes them.
- Changelog: one raw item.

### Landing 2: Construct asks (waits for Anita: rule R34 and the strings)
- The four Construct edits (`construct`, `constructAll`, `constructLine`, `constructMoveGroup`) carry whether the player has said yes. Without it, an edit that leaves a line newly without a route is taken back and answers with those lines; the app asks and sends it again with the yes. So the usual Construct does no extra work, and there is one place that decides.
- Only the lines this edit broke (`Impact::Broken` rows). T-3332's lines in `check` go on the same list when the edit is a Construct, where the only fault is that they have no route. Its other faults (`TramTrack`, `NoTrackStop`) still refuse.
- The price quote counts as a yes: it shows the price and asks nothing.
- `play.mjs` and the checks that construct: an unanswered question must come back as a plain answer naming the lines, never hang.
- The t7002 tests construct with the yes and keep every expected value; one of them also checks the question without it.
- Use the question box the direction change uses (`ask` in `game/oneWay.ts`).
- Strings: question "Construct anyway?" (new). A running line: "{line} will stop running until you fix its route." (reused, `remove.lineEffect`). A planned line: "{line} won't run until you fix its route." (new). Buttons "Construct" and "Cancel" (both reused).
- R34 old: "An edit lists the lines it affects; a removal or direction change that changes a line asks first." New: "An edit lists the lines it affects; a removal or direction change that changes a line, or a Construct that leaves one with no route, asks first."
- More production files than the list below, all for landing 2: the app's Construct senders, `workers/clockEdits.ts`, `workers/protocolEdits.ts`, `wasm/links.rs`' four doors. The builder lists them before starting.

**The extra crossover (section 4)** needs no task of its own: I take it into T-7751 landing 3's plan, with the other places where the search promises more than the crossover gives.

## What happens today

Built double, a branch joining it at 2,000 m, line B to a stop at 2,500 m. Its trains turn at the stop and run back to the join against
the track's direction. Then something is put on the double at about 2,250 m and constructed.

| Put there | Automatic crossovers | Line running on built track | Planned line, made first |
|---|---|---|---|
| crossover | on or off | **stops, nothing said** | Construct refused, `LinePath` |
| single branch | on or off | **stops, nothing said** | Construct refused, `LinePath` |
| station | on | keeps running | runs |
| station | off | **stops, nothing said** | Construct refused, `LinePath` |

- So it isn't only crossovers: **any single track joined there does it**, and with automatic crossovers off a station does too.
- If only the new piece is constructed and not everything, a planned line breaks without a word as well.
- Construct can't be undone (`EditMode::charged_with` is `Final`). With automatic crossovers on, setting the line's stops again mends it.
- T-8074 covers only a line made after the crossover is drawn.

## 1. Why the line keeps its turn, and what takes it away

- **While drawn.** `stub_walk` marks the turn as going past the crossover (`StubTurns.past`), but a running line is routed with
  `View::AsBuilt`, which ignores what isn't built. That is R33 and right.
- **Once built.** The piece is cut at the crossover's junctions, and `turn_step_clear` refuses a turn against the direction past a single
  that is built. The turn is gone. `rederive_ops` looks for another way, finds none, and never lays a crossover. The line is broken.
- **Why a station doesn't do this.** Placing one goes through `commit_station_relay`: it lays a planned crossover at the join, the line
  waits for it (`waits_for`), and Construct brings it along (`turned_past`, `sketch_act`). Single track skips all three:
  - `add_route` never calls the relay;
  - `waited_ends` drops every mark that isn't a station's (a single's mark is `None`);
  - `turned_past` collects only stations.

## 2. Why nobody is told

`check` (`world/reroute.rs`) looks only at lines the edit itself sets. Construct sets none, so its list is empty, though the line is
among those the edit touched and is already flagged broken. The edit does note it (`Impact::Broken`, given out by `edit_impact`), but I
found nothing in `app/src` that reads that.

**The refusal with a planned join is luck.** `check` also adds the lines stopping at any one-track station the edit builds (T-3332,
meant for something else). Stop B is on the single branch, so when it is built in the same Construct the line gets looked at. Construct
the crossover alone and the same planned line breaks silently.

## 3. The rule

**Whatever is put across a line's turn, station or single track, goes the same way: the crossover the line will need is laid when it is
drawn and brought along when it is constructed, and an edit that constructs something is refused if it would stop a line.**

1. **Marks say what they are.** `Passed` becomes "station n" or "single e" in place of `Option<u32>`; `single_links` gives the single.
2. **Drawing.** `add_route` commits single track through `commit_station_relay`, with the pieces its ends stand on. Same switch as for
   stations. Running lines keep their route; planned lines move at once.
3. **Waiting.** `waited_ends` counts singles too, but not the game's own planned crossovers. Otherwise a crossover it laid looks needed
   because of itself and stays when its station is deleted (T-7487 met this; the trial's first version failed two t7319 tests on it).
   `needed_crossovers` no longer switches `crossovers_in_way` off itself: `waits_for` turns it on only where a player's single is passed.
4. **Construct.** `turned_past` also takes the singles being built. `sketch_act` must look at these lines with the double cut at the new
   junctions, as the real edit cuts it. Its sketch doesn't today, so it thinks the turn is still there and brings nothing. `apply_plan(op, true)`
   cuts; it has to be taken back the way its comment says, and the station clearing after it still needs the whole piece.
5. **The refusal.** In `apply_checked_core`, where the edit builds track or a station, the lines it newly broke join the list `check`
   gets. Lines broken before are let off, as now. This doesn't depend on 1-4, so it also catches causes nobody has thought of.

**Tried:** crossover, single branch and station; planned and running line; Construct all and the new piece alone; automatic crossovers on
and off. With them on every line runs, on built track if it did before; with them off Construct is refused. Of 57 existing tests picked
by the rules touched (R33, D1, R63), two change, below. **The full suite was not run on the trial.**

## Two decisions before building

1. **Refuse, or build and stop the line?** Two tests expect Construct to go through and the line to stop, where no crossover fits:
   `t7002_no_room_leaves_the_line_broken` and `t7002_refused_relay_falls_back_to_station_alone`. Part 5 refuses there. I'd refuse: planned
   lines already are, and Construct can't be undone. The price is that one such line holds up Construct all. Placing the station stays
   allowed (goal Track 9). If no, leave out part 5 and have the app show the `Broken` row instead.
2. **What it says.** `LinePath` reads "No track joins these stations in this order." and names no line. `NeedCrossovers` reads "Line 4 can't
   reach that track without a crossover." I'd have Construct answer with that one, for planned lines too; no new text.

## 4. The extra crossover by the stop: another cause

The search promises that a crossover by the stop saves 58 s (519.3 to 461.7), so it is laid. The trip then takes 515.6 s, and `lay_input`
keeps it, because the first crossover of a round only has to save 0.001 s, not D1's 20 s. Why the promise is 54 s off wasn't traced. Own task.

## From the plan check (Neon, 12-27: simplest; notes/T-8078-check.md)

Take these in for landing 1: `apply_removal` also cleans up the crossover laid for a deleted single; the other callers of
`needed_crossovers` and the comparison in `turns_tests.rs` follow the new mark; extend an existing track test where the test cap is met; R33's
words stay as they are. Part 5 as a refusal is dropped: landing 2 asks the player, once Anita has answered.

## Production files

- `trainworld/sim/src/track/pair_walk.rs#single_links`
- `trainworld/sim/src/track/pair_walk.rs#turn_step_clear_with`
- `trainworld/sim/src/track/stubturn.rs#stub_walk`
- `trainworld/sim/src/track/stubturn.rs#stub_move_passed`
- `trainworld/sim/src/track/stubturn.rs#stub_past`
- `trainworld/sim/src/track/net/cycle.rs#for_each_past_step`
- `trainworld/sim/src/track/wasm/turns.rs#waited_ends`
- `trainworld/sim/src/track/wasm/turns.rs#waits_for`
- `trainworld/sim/src/track/wasm/turns.rs#needed_crossovers`
- `trainworld/sim/src/track/wasm/draw.rs#add_route`
- `trainworld/sim/src/track/wasm/links.rs#turned_past`
- `trainworld/sim/src/track/wasm/links.rs#sketch_act`
- `trainworld/sim/src/track/wasm/links.rs#construct_run_ops`
- `trainworld/sim/src/track/world/impact.rs#op_info`
- `trainworld/sim/src/track/world/history.rs#apply_checked_core`

R33 in `docs/track-rules.md` gets the rule's words and `add_route` in its code column. The trial was about 60 lines in, 20 out.

## Tests

- One table test in `wasm/crossover_tests.rs`, beside `t7401_line_through_a_one_way_join_gets_its_crossover`: the cases tried above, both
  hands for the crossover. After drawing: a running line's route is unchanged and one crossover is planned at the join. After Construct: it runs on
  built track, or Construct is refused, names the line, and nothing is built or paid. On today's code it fails for crossover and branch, and for a station with the switch off.
- Undo of the drawing takes the laid crossover with it; deleting the drawn single removes the laid one; save and load keep both.
- `turns_tests.rs` compares a mark with a station number in one place: same check, new type.
- The two t7002 tests change only if decision 1 is yes. Any other changed result: stop and report.
- Both full test builds here; `edit-work.mjs` and one look in the game on the PC.

## What an edit costs more (read in the code, not timed)

- **Drawing single track onto a line's track:** one sketch and its undo, and two checks for each line over that piece. A search only for a
  line whose turn passes the new track, or that no longer joins up. The trial sketched twice; once should do.
- **Constructing single track:** the same checks for the lines on the pieces it joins; for a line whose turn it crosses, the sketch and up
  to two searches, plus one for each crossover found if there are several. The Construct quote does the same work.
- **Every other edit:** nothing beyond reading a flag, except that `waits_for` walks a line's turn twice.
- Nothing new is saved or kept between edits.
