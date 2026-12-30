# T-8481: a station building can have up to 200 points

Anita, 12-30: "someone requests more than 24 points for a station building. like for shaping it. is there a good reason to limit this? if not
we can maybe juts raise it to like a couple hudnred".

Read: no reason found. T-2208's rules state 24 without one. The checks on an outline compare its points in pairs, once per edit.

## The change
1. `building.rs` `MAX_CORNERS` 24 -> 200. The wasm test that refuses the 25th point reads the constant.
2. `buildingFloors.ts`: the selected outline is drawn with at most as many corners as `SEL_MAX` = 32 (read); it must draw 200. If it is a shader array,
   use a way without a fixed list, or say in the report what the highest safe number is and use that everywhere.
3. The save block: check that the count is stored in a type that holds 200, and that a save with a 200 point building opens in the game again.
4. The refusal: "A station building has 3 to 24 points." -> "A station building has 3 to 200 points.", in every language.
5. Docs: track-and-service.md (two places), ui-inspectors.md (one), text-style.md's "(12-24)" is a date, leave it.

Moving a point of a 200 point building beside another one must feel as quick as now: count `shared_area`'s work once and give the number.

Changelog: "station buildings can have up to 200 points" (was 24).
Tests: typecheck, the building tests, one game picture of a selected building with about 60 points.

## Production files
- `trainworld/sim/src/track/building.rs`
- `trainworld/sim/src/track/wasm/buildings.rs`
- `trainworld/app/src/map/buildingFloors.ts`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-inspectors.md`

VERDICT: simplest
