# T-8716: turn back signs where trains stop on the way out and turn past a Terminal

**Orchestrator, 01-01:** the plan's question is settled as proposed (the stop's platform keeps its lit arrow, the others get signs; turning on that same platform takes two clicks). A rare case, so Anita isn't asked. Built after T-8714 is on master.

**Rule changed after the review of the written code (orchestrator, 01-01), replacing change 1's "the other run comes back" test:** an end's side is the side by which trains first reach the station in the run's last hop, after the stop before it. `TurnEnd::at` accepts only that side, wherever the stop is, and what follows the stop is asked of `run_after`, never of run 1 - r: on an end loop each lap is followed by itself, so run 1 - r is the other lap and both sides would become ends. `past` is "the route doesn't turn here" (after the second look, 01-01: where a line has a route, the path alone says whether trains turn at the stop; its list counts only without a route, and `TurnEnd::at`, `lights` and the click all follow that. This replaces "a stop with a list whose trains run on past it is an end they turn at, as now" in change 1). An end loop of one lap gets signs too, and the test has end loops: two laps stopping on the way out and on the way back, one lap stopping on the way out.

Plan of 2027-01-01, read from master 34475b6d5. One landing, after T-8714 (it rewrites the lines around one this changes in `stopMarkers.ts`). Nothing was built or run: [R] is read in code, [E] is a guess.

Different from the task's words in one place: the platform trains stop at keeps its arrow and gets no sign while they turn farther on. Every other platform there gets one. See "Not asked for".

## The rule
**A lit sign means trains turn back there. A lit arrow means they stop there and go on.**
This already holds at a Terminal where trains stop on the way back: the arrow is lit and the signs are not [R]. So where they stop on the way out:
- **Lit:** the arrow of the platform they stop at, the same button as today. That keeps it recognisable.
- **Signs:** the station's other platforms, unlit. The arrows of trains coming back stand beside them, as now.
- **A click on a sign** moves the stop there and trains turn on it. A crossover is planned with the click where it takes one, or the click is refused with its reason. The first platform then has an unlit sign too, and a click on that lets trains turn on both (R93).
- **A click on the lit arrow** takes the stop off, as at any station.
- **A click on an arrow of trains coming back** moves the stop there, as now.

Why nothing simpler: a lit sign on the stop's own platform would say trains turn there when they don't, and a click that turns them there would leave it lit, so it would seem to do nothing. An unlit sign there leaves no button lit at the stop. Both an arrow and a sign on one platform need two buttons with the same side and platform, which is new state in the sim and the app.

## What is wrong now [R]
`TurnEnd::at` (`wasm/platforms.rs`) knows two ends: trains turn at the station, or they go past and stop on the way back (`past`). A stop on the way out with no list, whose trains turn farther on, is neither, so it gets no signs.
The review's suggested mend (accept any such stop on the arrival side) would break the case that works: where trains stop on the way back, asking for the other side would then also find an end, and signs would show on both sides. The way back has to be looked at too.

## Changes
1. `TurnEnd::at`: a third end. The stop is on the side asked for, the station has a Terminal, the line isn't on Exact stops, trains don't turn there, no waypoint lies past it, and **the other run comes back through the station by the other side**. `passed` already asks the same of a run's path, so it takes the run and the side as arguments. `past` becomes `!turned`, with `turned` as it is worked out there now (the stop has a list, or its trains turn here). That gives today's value in both old cases. It is not `!turns`: a stop with a list whose trains run on past it is an end they turn at, as now. A line of one lap has no other run, so nothing changes for it.
2. `TurnEnd::clicked`: "the click is one as at any station" holds for the stop's only platform when the stop is on the end's own side. That replaces `!past` in that one test: the same answer in both old cases, and in the new one the lit arrow takes the stop off.
3. `line_turn_signs`: where trains go past, a platform whose click isn't the end's (`clicked` gives none) gets no sign row. The app then draws the arrow it draws today. No new number goes to the app.
4. `guessPlat` in the app (how a click looks until the answer is in). Another lit button goes out when the click moves the stop and that button is on the same side **or the station has signs**, or when the click lights something and one of the two is a sign and the other an arrow. Without the signs condition, a move at an ordinary station between a line's ends would put out the other direction's platform. Today a sign and an arrow on the same side aren't compared, nor arrows on opposite sides, so the old arrow would stay lit for a moment.

Nothing else is needed [R]: `station_platforms`, `reach_row` and `plan_click` all go by `TurnEnd`. The click takes the path `past` already has: a list of that one platform, which makes trains turn there. A click on the arrow of trains coming back becomes the same kind of edit as from lit signs (`EditKind::Light`): it leaves the line running or is refused.
Exact stops: unchanged. Waypoints: an end with a waypoint past it still gets no signs, and waypoints have no platform buttons of this kind.

## What the player will see
At a Terminal where trains stop on the way out and turn farther on, the platform they stop at keeps its lit arrow, and the other platforms get turn back signs. Click a sign and trains turn there. No text is added: the hovers are the ones signs and arrows have. Stations that show signs today look and work the same.

## Not asked for
Settled by the orchestrator (top of this file), so no question is open: turning trains on the platform they stop at takes two clicks, another sign and then its own. A limit that stays: a Terminal with one platform gets no sign in this case, as today.

## Readers
| Thing | Places (`wasm/` in `sim/src/track/`) |
|---|---|
| `TurnEnd::at`, `of_stop`, `under` | `platforms.rs:97, 197, 208, 435, 1274, 1687, 1743, 1914, 1925, 1940`; `passed_end.rs:46` (Exact stops only, unchanged) |
| `past` | `clicked` only |
| `clicked` | `platforms.rs:441` (`several`, false without a list), `plan_click` |
| `line_turn_signs` | `clockQueries.ts:50`, `stopMarkers.ts` `platsFrom`; a platform without a row is an arrow there already |
| `guessPlat` | `stopMarkers.ts:1561` |

## Tests (one existing test extended, no new one)
`plats_tests` `an_arrow_stands_beside_the_signs` (run by `t6901_any_marks_the_platforms_it_uses`, a test of R93), from its last part, where no crossover is left before East:
- Set up with automatic crossovers off: Terminal off, click the platform whose track runs in, Terminal on. Premise: the stop is on the arrival side with no list, and trains turn past East.
- One lit button, that platform's, with no sign. One sign, on the other platform. Three buttons. The same after save and load.
- A click on the lit arrow takes the stop off. Undo.
- A click on the sign: refused with NeedCrossovers and nothing changed while automatic crossovers are off. With them on, trains turn on that platform and both signs are back. A click on the first platform's sign then lights both. Undo.
- The arrow of trains coming back: the hover says it moves the stop, and after the click only it is lit.
`stands_at_east` stays as it is (two signs, three buttons), since two other tests call it. The case with one sign is asserted in this test itself.

Already covered, and must stay as they are: signs on one side only where trains stop on the way back (`stands_at_east` in the same test); no signs with a waypoint past the end (`exact_tests` `passes_to_waypoint` and the tests that call it); none on a closed loop (`t7908_a_switch_leaves_ends_open`).
Expected results that change: none found by reading every test that reads signs. If one does, the builder lists it and stops.

Done:
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` passes.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app` passes.
- One game run with `node trainworld/checks/play.mjs`, as `guessPlat` has no test: a double track with three stations, its only crossover past the last one, automatic crossovers off. Click the last station's platform whose track runs in, then build a Terminal there. Screenshot: one lit arrow, one unlit sign, one unlit arrow. Turn automatic crossovers on and click the sign: the old arrow goes out at once, and the signs are as the answer has them after. If it doesn't reproduce in 2 runs, stop and report the shape you need.

## Edit time, derived state, rules, docs
Edit time: one more look along one path, only at a Terminal where trains don't turn. Derived state: none. Saves: no change.
Track rule rows: 0 added, 0 removed; R93 stays true as written. Goals: Track 6 holds (a clicked sign is a picked platform). None gets further away.
Docs: `docs/ui-building.md` "Platforms at a line's end", the rule above in two sentences. One raw changelog item: turn back signs also show at a Terminal where trains stop on the way out and turn farther on.

## Deletes
- `past` worked out from the stop's side. `guessPlat` keeps its same-side test, now with the signs condition beside it. Nothing else becomes unused.

## Production files
trainworld/sim/src/track/wasm/platforms.rs#TurnEnd#line_turn_signs
trainworld/sim/src/track/wasm/plats_tests.rs#an_arrow_stands_beside_the_signs
trainworld/app/src/map/stopMarkers.ts#guessPlat
trainworld/docs/ui-building.md
trainworld/changelog/next.json

Estimate: 50 minutes [E]; one landing. Builder: Gemini Neon (track work).

VERDICT: simplest
