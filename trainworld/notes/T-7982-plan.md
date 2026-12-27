# T-7982: under the next rules trams, busways and monorail take shorter ramps

Landing 8's table half (notes/T-7581-plan.md, "The numbers", agreed 12-24; the tram curve half came with T-7694). Written 12-27 by reading, nothing run; checked 12-27 (in notes/T-7980-check.md, pass with fixes), folded in. The level's height stays 8 m here; its change to 6 m is one of 0.6's last landings.

## The rule

A kind's shortest ramp is a value in its row (`TrackSpec.ramp_floor`). The next rules' rows hold hers: tram, street tram and busway 75 m a level (today 80), monorail 86 m (today 100). Train and high-speed track stay at 120. The length the tools aim for (`ramp_aim`: 100 m, monorail 135) stays.

Every reader already asks the row (`kind.spec().ramp_floor`: geom.rs:511, validate.rs:148, wasm/bridges.rs:305, wasm/flyover.rs:479, wasm/rebuild.rs:147 and :620), so the change is four values.

What holds up a ramp's speed is its length: 0.8 km/h a metre, so 75 m is 60 km/h (64 today) and 86 m is 69 (80 today). Known and meant (hers, 12-24). A shorter floor refuses nothing that was accepted before.

**Until the level is 6 m high, grades read steeper than planned**: 75 m a level is 11% at 8 m and 8% at 6 m. Only under the next rules, and only until that landing.

## Steps

1. sim/src/track/params.rs: `ramp_floor` in `NEXT_TRACK_SPECS`: 75.0 in the street tram and tram rows, new rows for the busway (75.0) and monorail (86.0).
2. The app needs nothing: trackSpecs.ts doesn't carry the number, and the refusal's text takes it from the simulation (`Geom:RampTooShort:<m>`, game/issues.ts:198).
3. **Four tests say today's floors and fail with `--next`.** Their today half runs under `live_rules_for_test()`, as `t7694`'s and fleet_tests.rs's do; no expected number changes:
   - params.rs `t4484_on_sight_and_ramps_are_row_values`, which also gets a second half under `next_rules_for_test()` with 75, 75, 75 and 86;
   - geom.rs `ramps_take_the_room_they_have_and_set_their_speed` (79 m of tram ramp refused, :1060);
   - wasm/ramp_speed_tests.rs `t4484_monorail_ramps_aim_for_135_m_down_to_100` (95 m refused, :61) and `a_short_ramp_is_steeper_and_slower_down_to_the_floor` (75 m refused, :108).

No new test. `agent_cargo.py test --full`, and once with `--next`.

Saves: after T-7959 a laid piece stores where its ramps are, so no ramp moves in any game. A save made under the next rules with a 75 m ramp is refused by published play at the door, as every next save is (T-7694). Derived state: none. Edit time: none. Published play: unchanged. Changelog: none now; it belongs to 0.6's text. Limits loosened: these three floors, which hold up nothing but a ramp's speed (T-2921, T-4484).

## Production files

- `trainworld/sim/src/track/params.rs#NEXT_TRACK_SPECS#t4484_on_sight_and_ramps_are_row_values`
- `trainworld/sim/src/track/geom.rs#ramps_take_the_room_they_have_and_set_their_speed`
- `trainworld/sim/src/track/wasm/ramp_speed_tests.rs#t4484_monorail_ramps_aim_for_135_m_down_to_100#a_short_ramp_is_steeper_and_slower_down_to_the_floor`
- `trainworld/docs/track-and-service.md` (only if it says the next rules' numbers)

About 30 lines, 20 minutes and a test run. Any builder. After T-7959 (stored ramps), which moves the code around these readers; beside landing 4 it meets T-7929 only in params.rs, in other items. Cheapest folded into another simulation landing.
