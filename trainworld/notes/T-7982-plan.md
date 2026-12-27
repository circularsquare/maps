# T-7982: under the next rules trams, busways and monorail take shorter ramps

Landing 8's table half (notes/T-7581-plan.md, "The numbers", agreed 12-24; the tram curve half came with T-7694). Written 12-27 by reading, nothing run. The level's height stays 8 m here; its change to 6 m is one of 0.6's last landings.

## The rule

A kind's shortest ramp is a value in its row (`TrackSpec.ramp_floor`). The next rules' rows hold hers: tram, street tram and busway 75 m a level (today 80), monorail 86 m (today 100). Train and high-speed track stay at 120. The length the tools aim for (`ramp_aim`: 100 m, monorail 135) stays.

Every reader already asks the row (`kind.spec().ramp_floor`: geom.rs:511, validate.rs:148, wasm/bridges.rs:305, wasm/flyover.rs:479, wasm/rebuild.rs:147 and :620), so the change is four values.

What holds up a ramp's speed is its length: 0.8 km/h a metre, so 75 m is 60 km/h (64 today) and 86 m is 69 (80 today). Known and meant (hers, 12-24). A shorter floor refuses nothing that was accepted before.

**Until the level is 6 m high, grades read steeper than planned**: 75 m a level is 11% at 8 m and 8% at 6 m. Only under the next rules, and only until that landing.

## Steps

1. sim/src/track/params.rs: `ramp_floor` in `NEXT_TRACK_SPECS`: 75.0 in the street tram and tram rows, new rows for the busway (75.0) and monorail (86.0).
2. The app: read by search whether anything has a kind's shortest ramp by hand (`RampTooShort`'s text gets it from the simulation). If the generated trackSpecs.ts doesn't carry the number, nothing changes there.

Test: `t4484_on_sight_and_ramps_are_row_values` also runs under `next_rules_for_test()` with the four new values. No new test. `agent_cargo.py test --full`, and once with `--next`.

Saves: a piece keeps its own ramp length, and its floor is the smaller of that and its kind's (geom.rs `Ramps::of`), so a game made under the next rules with a 75 m ramp is one the today rules would refuse to edit; such a save is refused there already (T-7694). Derived state: none. Edit time: none. Published play: unchanged. Changelog: none now; it belongs to 0.6's text. Limits loosened: these three floors, which hold up nothing but a ramp's speed (T-2921, T-4484).

## Production files

- `trainworld/sim/src/track/params.rs#NEXT_TRACK_SPECS#t4484_on_sight_and_ramps_are_row_values`
- `trainworld/docs/track-and-service.md` (only if it says the next rules' numbers)

About 15 lines, 15 minutes and a test run. Any builder. After T-7959 (stored ramps), which moves the code around these readers; beside landing 4 it meets T-7929 only in params.rs, in other items. Cheapest folded into another simulation landing.
