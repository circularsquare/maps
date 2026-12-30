# T-8481: a station building can have up to 200 points

**Call made mid-build, 12-30 15:57 (orchestrator, answering t8481's question 1):** 1: (a), only en.json and context; the language sweep does the rest. 2: not skipped. Take the picture in one go: a temporary trainworld/checks/t8481-probe.mjs that starts your own Vite, draws or loads one building of about 60 points, selects it, takes the shot and closes; one try, then delete that file. T-8478's builder did a game run this way today. If it fails for a reason that isn't yours, say which and leave the picture. Question: "T-8481 draft plan has two mismatches with repo rules and this session. 1) Plan item 4 says update issues.buildingCorners from 24 to 200 in every language, but Production files lists only en.json and docs/text-style.md plus docs/localization.md say never edit other languages messages/ or sources/ by hand (they go stale for l10n.mjs). Options: (a) edit only en.json and let the i18n sweep translate the 15 stale keys; (b) edit all 16 messages/ and sources/ files directly. I would pick (a) to follow docs/text-style.md and avoid breaking l10n rules. 2) Plan tests ask for one game picture of a select"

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
