# T-8584: both turn back signs return when exact stops go off

By orch14 from the diagnosis of T-8371's builder (end of notes/T-8371.md). One landing, sim and one line of the app, about 40 minutes. For 0.6 if it lands tonight.

## What the player will see

Line A, B, C with a Terminal at C, both signs lit. Use exact stops, click the arrow, click it off again, turn exact stops off: both signs are lit again, as before. Today only one is, and the line fits fewer trains until the other is clicked.
Turning exact stops off lights a terminal's platforms only when the end has no list of its own. A single sign the player chose, with exact on and off and no arrow between, stays the only one. A single sign chosen before the arrow comes back as two: its choice was given up by the arrow click.

## The rule

Plan check 12-31: PASS WITH FIXES (notes/T-8584-check.md), all taken below.

An automatic end at a Terminal always has a platform list, given by the game when the player chose none. Today that holds when an end is new and when its station gets a Terminal; turning exact stops off is the third way an end becomes automatic. No row of docs/track-rules.md changes.

## The change

1. `platforms.rs`: a pure helper `second_platform(&self, l, r, lays) -> Option<u16>` (the free platform beside the end's own, from `free_platforms`), used by `second_platforms`, whose own test (`count_ones() < 2`), loop and results stay.
2. `lines.rs` `set_line_exact`, turning off, line with a path: for each of its two ends that stands at a Terminal, is automatic after the change and has `lit == 0`, light its own platform and the helper's (`lays = false`) directly on the line's data before the one `self.run(Op::Line ...)`. No sketch. One edit, one undo.
   `lit == 0`, never `< 2`: a list of one is the player's choice. No crossover is laid or charged. Trains that turn past the station get none (`free_platforms` returns None there). An end whose second platform has no way in and out keeps its one platform.
   `app/src/workers/editTraits.ts` `lineExact`: becomes `LINE_STOPS` (the second platform can shorten waits and fit more trains, so riders are worked out again and trains can be bought). Say in the report what turning exact stops on or off costs in work now.
3. Turning exact on, lines without a path, buses, cable cars and ends without a Terminal: unchanged.

## Test

In `an_arrow_at_a_terminal_is_a_stop_like_any` (`plats_tests.rs`, called from `t4773_...`; no new `#[test]`, R67 and R93 have their five). First show it fails on master.
- Both lit, exact on, arrow, arrow off, exact off: the same two platforms lit, the line runs, cash and the count of crossovers unchanged, one undo is back in exact.
- One sign chosen, exact on and off without the arrow: still that one alone.
- The arrow lit when exact goes off: still the arrow, no signs.

Then the modules touched, typecheck, `agent_cargo.py test --full` once at the end, `agent_cargo.py wasm` and then `edit-work.mjs <tree> --saves typical`. No game run by the builder: the orchestrator plays the steps on 8800 after the landing.

## Not in it

The waypoint and the arrow with a station farther on (T-8580, T-8583). The single $40.1M charge: say in the report if the code shows a way it can happen with the stop already off.

## Docs

`docs/track-and-service.md`, the sentence "A new end, and an automatic one whose station gets a terminal, is given its list by the game": add the end that becomes automatic when exact stops are turned off.
Changelog: none (the arrow and exact stops at terminals are new in 0.6).

## Production files

- `trainworld/sim/src/track/wasm/platforms.rs`
- `trainworld/sim/src/track/wasm/lines.rs`
- `trainworld/app/src/workers/editTraits.ts`
