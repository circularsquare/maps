# Terminals still go wrong: causes, today's order, the simpler order (track lead, 2026-12-29)

Anita's New York test game, Sunnyside Gardens 2, build d734932d5 (T-7911 landings 1 to 5, not 6). Her save and diagnostics are copied to
`artifacts/trainworld/scratch/track-lead/term1229/`; every figure below is a replay there on that build's WASM (`b3.mjs` to `b15.mjs`).

Her words: "often see one when i want to click the other. shouldnt both show?", "isn't that clearly way too many? ... it should just use the one on the
left that it's already using", "diagnose like every way in which this goes wrong", "laying out explicitly like what the order of things we try is".

**The place.** Two tracks widen to seven at x = 5 to 98 m; the platforms are at 287 to 407 m; the seven tracks go on east to about 600 m. The top track
leads to platforms 1 to 4 from the top (places 0 to 3), the bottom one to 5 to 7 (4 to 6). One crossover is built before the widening (-79 to -5), from the bottom
track to the top one. It alone serves platforms 1 to 4. The other leg of the same X serves 5 to 7: with both legs built, all seven platforms can be
lit with nothing else laid (`b14.mjs`). So this station needs one crossover more than she had, for all seven platforms.

**Landing 6 replayed here, 12-29 (`c1.mjs`, `c2.mjs`, build 5f2b463f9).** With the extra crossovers deleted: platforms 1 to 4 lay nothing, 5 to 7 only the other leg before the widening, all seven in six
orders only that one, and Stop editing leaves the way alone. With the extra ones built, as in her save: platforms 1 and 2 still turn past the station (990 s), 6 and 7 still run past it. That is cause 2, T-8370.

## Causes

1. **The Terminal lays crossovers trains don't need (row D2).** With the added ones deleted, a click on the top platform plans 5; none is on the line's way. The
   same click with the Terminal upgrade taken off plans 0, same way. D2 also counts its own pair as used, so the clean-up keeps it. Landing 6 removes D2.
2. **A crossover takes a turn away from other platforms.** A train backing out runs against its track's way only as far as the nearest crossover
   (`stubturn.rs` `stub_walk`, `pair_walk.rs` `turn_step_clear_with`). A crossover laid between the platform and the one it turns over cuts that turn. Real trains run
   straight over it. Proof: with every track there set both ways, the same crossovers break nothing. This is why more were laid the second time, and why
   each new one can cause the next. Landing 6 keeps this and works around it (its note, point 1: 7 crossovers on four plain tracks).
3. **The click is judged before the crossovers are there.** While planned they are skipped as obstacles, so the click is accepted (773.7 s). Stop editing builds two of the
   five, cause 2 takes effect, and the line has no route (`LinePath`). Building any one of 15, 18, 22 or 40 alone changes the way too. Undo doesn't give it back (T-8352).
4. **Running past the station is chosen by itself.** On her save, platforms 6 and 7 alone go past the station and turn over a new crossover there (753 and 759 s). Deleting
   the one built crossover at 224 to 282 m, which cuts their way out (cause 2), makes them turn back at the station again (719 and 794 s), so
   this comes from cause 2: with no way to turn at the platform, the game lays one past it and says nothing. With platform 4 lit first the crossover before the
   widening is in use, so 7 is added without a new one.
5. **The signs follow what the line does now, not what a click can do.** `TurnEnd::at` gives turn back signs only where the stored way turns back at the station. When
   cause 4 sends the line past it, the signs become < and >, and no second platform can be added. The design has both signs side by side; it was left for the second piece.
6. **The marker over a planned crossover** fades by the gap between the two tracks of one pair, not when lines stop being bundled, and has its own darker blue (`markBlueprint`).

Not faults: a round trip that rises when a line is constructed (line 1's trains then wait for each other), and platform 4 slower at a plain station.

## What one click goes through today

1. Decide what the click means, from the line's present way (cause 5).
2. Find the quickest round trip with that platform on track that is there; several stop orders are tried.
3. Pick free platforms for a new end.
4. Lay the Terminal's pair for each lit platform, before asking whether trains need one (cause 1).
5. Lay crossovers until there is a round trip, then any that saves over 20 s, then one at the far end.
6. Take off the ones the line doesn't use, where the Terminal's pair counts as used, and lay again. Go back if that is over 20 s slower.
7. Write the way, over planned and built track, with planned crossovers not in the way of anything (cause 3).
8. On Stop editing: clean up again by another list, build those on built track, find the way again.

Steps 4, 5, 6 and 8 each decide what is needed, by their own test.

## The order it should be

1. The sign clicked says what to do: turn back here on this platform, or stop and go on. The game never swaps one for the other.
2. For each lit platform: can trains get in and out over the track that is there? If all can, stop. Nothing is laid.
3. If not, one crossover at the place that serves the most of the platforms that lack a way, farthest out first (before the tracks widen).
4. For a platform still without a way, one of its own.
5. One more only where it saves over 20 s (D1).
6. Take off whatever of this edit no lit platform and no trip uses.
7. Stop editing only builds what the click showed. It decides nothing.

What makes this order safe is cause 2's cure: once a crossover never takes a turn away, laying one can only add ways, so nothing has to be tried again afterwards.
Landing 6 does 2 to 6. T-8370 is the cure. T-8371 is 1.

## Who does what

| Cause | Where |
|---|---|
| 1 | T-7911 landing 6. Its replay on her save comes before it lands (asked of the orchestrator, 12-29) |
| 2, 3, 4 | **T-8370** (P1), `T-8370-plan.md`: a train backing out runs straight over crossovers. After landing 6, before the update |
| 5, and never running past by itself | **T-8371** (P2): both signs, the second piece of T-7911, moved up |
| 6 | **T-8372** (P3) |

## Done when, on her save as it is

- Clicking the top platform off and on plans nothing. So does each of the seven, but for one crossover before the widening for the bottom three.
- Each platform alone turns back at the station. Stop editing changes no way, and all seven can be lit in any order.
