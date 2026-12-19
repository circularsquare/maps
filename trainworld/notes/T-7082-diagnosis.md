# T-7082 diagnosis: train leaving Middleton's top platform swerves over the wrong crossover

**In plain words.** The sim runs line 19 correctly; the map draws the train wrongly. At a Terminal trains turn on both
platforms, but the sim sends the map one path per run, from the arrival platform (the bottom one here). For a train the
map puts on the other platform (the top one), the map makes up a crossover: it slides the train onto the path's track
over the 50 m past the platform end. Here the path then crosses back up on the real crossover, so the train does two:
the made-up swerve down and the real one up. A train on the top platform really goes straight out on the top track.
The line isn't drawn on the crossover because of T-7021 (12-18): crossovers beside a station are part of the double's
one wide stroke, whose middle is see-through close in, so both crossovers show bare grey. T-7021 chose that look.

## The scene (her save, reproduced at z17.8: artifacts/trainworld/scratch/d7082/middleton-z178.png)
- Line 19 is line id 18: Langley (210) - Throstle Terrace (215) - Middleton (209); both ends spread
  (`runRows.spreads = [true, true]`). Her picture is Middleton's east throat, nodes 211-212.
- Track 0 is north (top), track 1 south (bottom); UK keeps left. Run 0 (westbound) arrives on 169 track 1 (bottom).
- Run 1 (eastbound, the train in her picture) leaves from 169 track 1 (same track, which E30 / `end_turn` requires to
  spread), then takes crossover **172** (211 bottom to 212 top, the "/") onto 171 track 0. Crossover **176** ("\") is
  the scissors leg alt arrivals use (`EndAlt.legs`); no row uses it.
- Sim route: right, per E30 and D2 (turn on the arrival track, cross to the other running track). No route fault.

## Drawing fault (code)
- `terminalBays.ts` `assignBays` puts each train on OWN (the row's track) or OTHER (the partner); with `cross` false
  (always so when spreading, since T-7000 / 55a93b94f) the departing trip keeps that code.
- TRAIN_VS `acrossAt` (`rendererShaders.ts` ~1554) draws an OTHER train on the partner track and eases it to the row's
  track over `TURNBACK_M` (50 m) past the half platform (100 m): a fixed made-up crossover at the platform end. Twins:
  `terminalBays.ts` `acrossAt` (`networkEval.ts:321`, picking and following) and `trainGuard.ts:1190` (same 50 m).
- It ignores the real path the sim knows (`EndAlt.branch`, `EndAlt.legs`, `net/turn_end.rs`), so it is wrong whenever
  the departing row crosses in the throat itself: the normal two-way double (arrive on your running track, leave
  crossing to the other). Half the departures at every spreading double-track Terminal should swerve (Langley's 175
  too); OTHER arrivals look about right only because the real facing leg (176) starts at the platform end.

## Why the line isn't on the crossover
- `alt_ends_in` (`wasm/crossovers.rs`) adds LINE_ALT rows for the alt track (170 track 0) and the unused leg (176); run 0
  uses 170 track 1, run 1 uses 172. T-7021's `stroke_groups` folds both crossover singles into 170's one pair stroke
  (E19). Close in a pair stroke is a casing on each track with a see-through middle, so 172 and 176 show grey; T-7021's
  notes accepted it ("grey bare X rails show underneath"). Giving a used crossover its own coloured stroke is a look
  call for her (it reverses part of T-7021), not a data bug. (ui-map "Single-lead crossovers" still names
  `lineLeads`/`leadLane`, gone since T-5473: stale.)

## Rule and simplest fix
- Rule: a train is drawn along the tracks the sim runs it on. One on the partner platform follows the sim's partner
  path (alt track then straight on, or the scissors leg the sim names), never a crossover the map makes up.
- Simplest fix, store the path once: the sim already works out the partner path (`EndAlt.branch` with alt slots, and
  the leg). Send it per spreading end in `line_run_rows` (alt-in and alt-out rows); the train shader follows them for
  an OTHER train as it follows the back row (`rowAt` already switches rows); `acrossAt` and `TURNBACK_M` go from GLSL,
  TS and the guard. Middleton: alt-out 169 t0, 170 t0, joining the row on 171 t0; alt-in 171 t1, 176, 169 t0. About
  1 sim + 1 app landing. An app-only patch (skip the swerve when the row crosses in the throat) only repairs a guess.

## Open tasks
- None covers it (T-7025/27/28 stroke width and outline; T-7021 done, the cause of the grey; T-6900 riders band).
  T-7055 (TRAIN_VS bay maths shared with the TS twins) touches `acrossAt`: land T-7082 first or fold T-7055 into it.
