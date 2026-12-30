# T-8370: a train backing out of a platform runs straight over crossovers (track lead, 2026-12-29)

## Track lead's calls, 2026-12-29, on f1114a917

1. **A southern platform alone may get one nearer crossover** in the test scene: one is enough, and all seven together lay only -5 > -79. On Anita's own save each southern platform alone gets -5 > -79, and the other two then add nothing, also with Stop editing after each click.
   What the scene doesn't ask: southern platforms added one at a time with Stop editing after each. A nearer crossover for the first could mean one more for each of the others. That goes into T-8379's count, no reason to hold this.
2. **Crossovers past 450 m: the limit stays, no task.** 14 of 2,436 is fewer than before, and past 450 m a turn is far outside the station.
3. **Before it lands: her save, not only the scene.** On the branch's first version (852382f64, the build in t8370c) a northern platform clicked alone on her cleaned station plans crossovers it doesn't need: platform 0 five, platforms 1 to 3 one each (`-79 > -5`), none on the line's way. Landing 6 plans none there.
   That is what she complained about. The scene's test passes on f1114a917, so it may be mended since, but no build of that version is here. Run `WASM=<tree>/trainworld/app/src/wasm/track node artifacts/trainworld/scratch/track-lead/term1229/c3.mjs`.
   It must say `planned -` for "alone 0" to "alone 3", and only `-5>-79` for the rest.

Cause 2 of `T-7911-terminal-diagnosis.md`, read that first. Builder: Opus (cloud builder A), Opus review. Checked 2026-12-29 (`T-8370-check.md`, pass with fixes, all worked in). Base: master after T-7911 landing 6.

**The rule that should hold: laying or building a crossover never takes a way away from a train that turns back within 450 m.** Today a turning train may run against
its track's way only to the nearest crossover, so each new one cuts the turns that pass it.

## What a player sees

At a station with many platforms a line uses the crossover that is there, and one crossover before the tracks widen serves them all. Building a planned crossover
never leaves a line without a route.

## Fourth call, 2026-12-29: the guard switches the whole change off at Anita's station

**Found** on 0e6a5ebe9's WASM (the new code is in it). Her cleaned station passes: platforms 0 to 3 plan nothing. Her station **with the extra crossovers** gives exactly landing 6's answers: 52 clicks compared, none differs (`c4.mjs`). Platform 0 still plans 580 > 479 past the station; platform 1 with one crossover at 98 > 5 is refused.
**Why:** Astoria, a plain built station, stands at -141, so there is a turning place close behind the crossover at -5 > -79, and change 3 stops every walk past the ones at 5 to 98 and further in.
Proof: the same clicks with Astoria taken away (`c7.mjs`). Then T-8370 works: with all her extra crossovers platforms 0, 1 and 6 plan nothing (689, 694 and 732 s; landing 6: 890, 890, 660 with one planned each).
The scene note said the next station was "far west". That was the track lead's mistake, and the reason the tests are green. A next station within 450 m of the throat is ordinary on a metro, so this is the main case.

**Change 3 becomes:** where two walks would join into a run between two crossovers, **the one that turns at a Terminal stays, the other ends as today.** Ending one of the two is enough to rule the run out (the review says the same of its fix 1). Both Terminals, or neither: both end, as built now.
- Passing Y, the walk doesn't know its own turning place yet. So it goes on marked, and is dropped at the end unless it turns at a built Terminal and nothing behind X within reach is one.
- A walk to a plain station with a Terminal behind X within 450 m of Y ends at Y.
- Fix 1 of the review holds beside it: an unbuilt station never decides.
- Making a station a Terminal, or taking that off, now changes the table: the stations nearby must be compiled again, and running lines looked at as after any such edit.

**Tests:** the scene gets its plain station at -141 (`T-8370-scene.md`, corrected). Both halves again with it, and the clicks themselves: with the extra crossovers built, each platform alone and all seven, nothing planned past the station. The mirror case: a line turning at the plain station keeps its turn over its nearest crossover.
**The count needs a control:** "of 1,240 crossovers none costs a turn" can't have seen this. Run it on her save too (`term1229/ny.save`): on 0e6a5ebe9 it must find some, after the change none at the Terminal.
**If this gets long** (over about 60 lines), stop and ask: storing whole turns, which needs no guard, is then the better way.

## Change

1. `stubturn.rs` `stub_walk` goes on straight past a **built** single that links to the track it is on, and a walk that has done so ends once it is over `THROAT_MAX_M` (450 m) long: the existing
   `forked` flag, set there too. A walk that passes none keeps today's reach. "Straight" is the step the walk already works out (`next`), never onto the single itself: in the `tracks_into`
   branch, `push` still refuses `single == Some(o)`, which `turn_step_clear_with` did.
2. A **planned** single keeps today's handling: the walk goes on whatever its length, without `forked`, so a running line's turn 600 m away survives a crossover drawn at 300 m until Construct (R33, T-7422).
   New: `Passed::Single` is recorded only for a walk over 450 m. Under that it is no obstacle now or once built.
3. **No run between two crossovers without turning.** The tables hold pairs of steps, so a walk entered at X2 and one that leaves at X1 would share steps where each passes the other's crossover. That
   needs a turning place R within 450 m past X1 and another, R', within 450 m the other way past X2. So a walk from X to R passes a built single Y only where the track, followed on from X away from R,
   has no built turning place within 450 m of Y (a planned one only marks the walk `Passed::Station`: a drawn station never takes a running line's turn before Construct, R33, T-8370-review.md). The test gives the same answer from both sides, so neither walk passes and both end as today. It sits in `stub_walk` alone: no reader of the
   tables (`hop_way.rs`, `order_table.rs`, `detour.rs`, `cycle.rs`, `stubs_use_single`) changes. A turning place is where `stub_walk` would end a walk: a station, or a track end.
4. `turn_end.rs`: `track_ways` runs its own walk over the joins, already past crossovers, so it says yes to turns the router refused. Leave it; after change 1 the two agree within 450 m. Take out what landing 6
   added only because of the nearest crossover (`straight_start`'s "the one trains run against its way first", `own_turn_end`) where the tests stay green without it. Say in the report what stayed and why.
5. `docs/track-and-service.md` and the module comment of `stubturn.rs` say the new rule. No row of `track-rules.md` changes: R27 (a train length past a branch), R73 (40 km/h past 450 m) and R80 hold as written.

## What can go wrong

- **More steps to search.** Each crossover within 450 m of a platform gets its own walk. Bounded by the crossovers in one throat.
- **Running lines.** Opening a save keeps every stored way (T-7847, R33). Only an edited line may take a new, quicker one.
- **Stations under 900 m apart with crossovers between** keep today's behaviour where change 3 bites. Counted in step 1.
- **Edits.** `stub_part` of one single now reads the track on its other side too; `stub_reach` already goes on past crossovers to the first built station each way. Check that a station built or deleted there refreshes it
  (`compile_stub_turns` is the comparison).

## Step 1, before the rest: count

With changes 1 to 3 made, on the typical and the big save against master (the counting scripts go in the builder's own scratch folder; a cloud builder without the saves counts on the test scenes and the orchestrator runs the
saves): table rows, lines whose way changes on opening (must be 0), and how many crossovers change 3 keeps from being passed. If the table grows over 10% on the big save, build this instead: only walks that end at a
station pass crossovers, those to a bare track end stop as today. **Stop and ask the track lead** if it is still over 10%, or if change 3 bites at more than one in ten throats with two or more crossovers.

## Tests

`checks/track-rules.mjs` lets the count of tests no row names only go down, so these go into existing ones: extend `t5415_stub_turn_arrival_side` (`stubturn_tests.rs`) or merge it with a neighbour there.
Run `agent_cargo.py test --full`: routes move.

- Her throat (metres, right hand running): double from -1250 to 0, then 7 tracks at offsets 24, 14, 10, 0, -4, -14, -18, the north track fanning onto the 4 northern ones and the south onto the 3 southern ones by 98. Terminal, platforms
  287 to 407, track ends at 605. A crossover -688 > -774 behind the far west station, and -79 on the south track to -5 on the north. Each platform alone turns back at the station: the northern 4 lay nothing, the southern 3 at most the
  other leg -5 > -79. All seven in any order lay only that.
- The same line, then crossovers between platform tracks built one at a time at 5 > 98, 104 > 204 and 224 > 282: no way is lost and `line_issue` stays empty after `finalize_line_crossovers`.
- Two stations 400 m apart, two crossovers between them, one-way double track: no search and no path check takes a trip that enters at one and leaves at the other without turning.
- A running line that turns 600 m away keeps its way when a crossover is drawn at 300 m, and gets what it needs at Construct, as today.
- Existing results that change: list each, old and new, and stop before changing one that isn't a train now using a nearer or quicker crossover.

## Done when

The last section of `T-7911-terminal-diagnosis.md` holds on her save, except the signs (T-8371). `edit-work.mjs` typical, then big.
