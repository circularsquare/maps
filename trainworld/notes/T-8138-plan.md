# T-8138 plan: monorail cars hold 130 riders

New modes' plan (A4, agreed with Anita 12-24: "monorail seems fine, should be higher than tram") gives a monorail car 130 riders, 195 at
crush. No landing carried it, so it has a metro's 160 / 240. Found by the Modes window (T-8002) on 12-28.

- `MONORAIL.riders_scale` 1.0 -> 0.8125 in sim/src/track/params.rs. Nothing else sets it: if a second place does, it goes.
- Approved change of an expected result: the Monorail row in fleet_tests.rs, 160 / 240 -> 130 / 195.
- trackSpecs.ts is generated, never edited by hand; the wiki's page is built again. The Modes window, the inspector, crowding and running
  cost per rider follow by themselves: name any that doesn't.
- Only games with a monorail line change. One changelog item only if players have monorail today (they don't: it is new in 0.6), so none.
- After T-8002 and T-7999 are on master (both write trackSpecs.ts).

VERDICT: simplest

## Production files
- `trainworld/sim/src/track/params.rs#MONORAIL`
- `trainworld/app/src/game/trackSpecs.ts#*`
