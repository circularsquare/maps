# T-7497: a line with no room to turn at its last station

**Closed 2026-12-26, nothing built.** Anita: "this is for like 2 stops really close together right? sure." (no automatic crossover further back), and on R33 with track direction: "i think this might cause some counterintuitive ehavior", "the direction cases should be pretty rare". R33 and the hint stay as they are. Kept in case players ask.

Rewritten 2026-12-26 by the track lead. The 12-22 plan is in git (`git show d3d97cded:trainworld/notes/T-7497-plan.md`). **Waits for Anita (a-2026-12-26-9 and a-2026-12-26-10 for the wording of R33); then one landing, about 60 min, Claude Opus.** Waits for no other task.

**Anita's idea, 12-22**: put the crossover before the second to last station, or wherever it first fits, and run both ways on one track. "no last station idea for now".

## Recommendation: don't build the automatic version; close the two gaps it leaves

The old plan's Step 1 (search again once an old save's joins settle) landed as T-7501 (46d6a390a). What was left was the full version, 250 to 400 lines: a new kind of crossover spot, trains running wrong-way through stations, and two holes in how capacity is counted there.

**The game can already do what the idea needs**: one track set both ways by hand. Trains may then go back on it through any station, the crossover search looks past the station, and capacity counts the stretch rightly (R61). So I set tracks both ways at the ends of every stopped line and asked for the route again.

Run on master's build of 12-26 (d3d97cded), nothing saved; scripts `artifacts/trainworld/scratch/t7497/` (`ends.mjs`, `endall.mjs`, `byhand.mjs`, `slots.mjs`, `whole.mjs`). Saves loaded as they are today: each line below still stops.

| Line | With track at its ends set both ways |
|---|---|
| S36 L21 (Madrid tram) | runs: one track, back to the second stop (72 m), one crossover laid |
| whigy6j9 L45 | runs: one track, back to the second stop, no crossover needed |
| Premade Berlin 131, 132 | run: one track, back to the second stop (804 m) at the last end, a crossover laid |
| Premade Berlin 43 | runs: one track at each end |
| 8ng66bk6 L32, L33, L34 | run only with all tracks both ways over the first stretch, 30 km of 4 and 2 tracks. The end piece alone isn't enough, one or two of its tracks. Which part is needed isn't measured |
| Premade Hong Kong 19 | runs only with every track both ways four stops back at both ends |
| C13 L30 | doesn't run, even with its whole route both ways. Not an end's room |
| kg7ixe2w L55 | not from its ends; runs with its whole route both ways. It lacks a junction link as well |
| C01 L37, L173, L222 | not measured: the save took over 10 minutes to load and I stopped it |

- The automatic version moves trains on one track both ways and nothing more, so I expect it to cure no line that this doesn't. By that it surely cures 2 of the ten lines in the surveyed saves and Berlin's 3; the three of 8ng66bk6 only if it may take many kilometres of track.
- The survey: 35 of 17,236 lines stop, ten of them for this cause.
- Doing the same by itself on loading was considered: it would change the direction of a player's track unasked. Anita, 12-03: "without silently flipping track two-way" (the decision's words, T-5410); 12-17, on stop clicks changing direction: "its confusing ing ameplay". Not proposed.

## The two gaps

1. **The crossover doesn't come.** After the player sets the track both ways, S36 L21 and Berlin 131 and 132 stay stopped until a stop is edited: a direction change lays no crossover, while drawing track does since T-7751 landing 1. (whigy6j9 L45 runs at once.)
2. **The hint can't be followed.** The broken line says "Trains can't turn back near X. Try: build a crossover next to the station", exactly where there is no room for one.

## The rule

**A track edit that could let a broken line run lays the crossovers it needs, whether the edit adds track or changes its direction.** This is the part of T-7751 listed as "broken lines whose stops were connected all along", for direction changes.

R33, reworded (needs her yes):
- Old: "A touched line is routed again; a new station, platform or track lays the crossovers lines then need, but a built line keeps its route until they are constructed."
- New: "A touched line is routed again; a new station, platform, track **or direction** lays the crossovers lines then need, but a built line keeps its route until they are constructed."

## The change

1. `relay_connected` (`wasm/draw.rs`) splits: finding the lines stays with the drawing; laying for a list of lines, joined into the edit's undo step, becomes a function of its own, `relay_after(lines)`. The drawing calls it as today.
2. `run_way_plan` (`wasm/oneway.rs`): when the change went through, and outside a dry run and with Auto-build on, `relay_after` gets the rail and tram lines that are still broken and have a stop or a waypoint on a piece the change touched (the pieces in the `Op`, so all that the change spread to). A stop counts whether its station sits along the piece or at its end.
   Turning track one way goes through here too. A line that this change breaks is not in the list: only lines broken before it, so a change never lays a crossover to mend its own damage. Take the list of broken lines before the commit.
3. String `routeFault.tryCrossover`, one hint for both cures, no new logic:
   - Old: "Try: build a crossover next to the station"
   - New: "Try: build a crossover next to the station, or change track direction in Direction view"
   - The second half is `routeFault.tryDirection` as it stands on master, which is Anita's wording: she turned down naming both ways in a hint (12-25, T-7862: "sometimes the appropriate solution is to flip a track direction"). It fits here too: in Direction view the player sees which way the tracks at the end run, and the cure can be either.
4. Docs: "Crossover offers" in `docs/track-and-service.md`, the sentence on `relay_connected` gains the direction change.

About 30 lines in, 5 out. Capacity, search and saves are untouched.

**What the player sees**: a line that can't turn at its end says to try a crossover or the track direction. In Direction view they Shift-click a track at the end to turn it two-way, the crossover appears further back as a blueprint, and the line runs once it is constructed. One undo takes both back. Fewer trains fit on the shared stretch, as on any single track. The change can reach far (8.6 km for the Madrid tram), but only the stretch trains really use both ways counts as shared (R61).

## Production files

- trainworld/sim/src/track/wasm/draw.rs#relay_connected
- trainworld/sim/src/track/wasm/oneway.rs#run_way_plan
- trainworld/sim/src/track/wasm/gap_tests.rs#t7736_the_joint_that_stops_a_line_is_marked
- trainworld/app/src/i18n/messages/en.json
- trainworld/app/src/game/routeFaults.test.ts#*
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md
- trainworld/changelog/next.json

## Checks

- No new test function: R33 already names five. A block in `t7736_the_joint_that_stops_a_line_is_marked`, after its T-7751 blocks, on its scene `no_crossover_at_the_end`: a line stopped for want of room at its last station; that track set both ways: the line gets its crossover and runs; undo gives back both, in one step.
- A line broken by the same change gets nothing laid (same block).
- The drawing tests of T-7751 landing 1 pass unchanged.
- `routeFaults.test.ts` has the old hint in it (`const crossover`): change it to the new text and run `npm run test:ts --prefix trainworld/app src/game/routeFaults.test.ts`.
- `agent_cargo.py test --full`, `track-rules.mjs`, typecheck. No `edit-work.mjs`: it has no direction change among its steps, and the new work only runs for lines that were already stopped. Then a copy of `byhand.mjs` on the tree's build: S36 L21 and Berlin 131 and 132 say "by itself: RUNS".
- One game run: S36 is `artifacts/trainworld/held-saves/saves/trainsworld-world-sandbox-day-73.save`. Direction view, Shift-click a track at Chopera, the tram's first stop, screenshot, undo.
- Changelog, one item: `tools/changelog.py add "setting a track to both ways also builds the crossovers a stopped line needs to run" --area track --fix --task T-7497`.

## Not in this landing

After a save and load, `reconstruct_turnback_record` guesses which two-way tracks the game itself had set beside its crossover, and removing that crossover turns them back (`T-7497-read-saves.md`). That can undo a player's own choice, against R12. The game sets none today: every record made today is empty (`turns.rs` 400 and 698). So the cure is to delete the guess and the record, about 200 lines out, as a task of its own. Tried on master's build with `reload.mjs` on S36 L21 and Berlin 131, where the crossover comes and goes: no direction was lost, so it needs a rarer shape and this landing doesn't wait for it.

## For T-7549 (premade networks)

Berlin 43, 131 and 132 need no game code: the network builder can set one track both ways at the ends named above before it saves, then set the line's stops again. Hong Kong 19 needs both ends, four stops back.

## If Anita wants the automatic version after all

Build it as a direction change the game makes, not as wrong-way running: try the ends as `ends.mjs` does, nearest first, only on track no other line uses. About 80 lines instead of 250 to 400, and none of the capacity holes. It would need a rule row saying when the game may change a track's direction.
