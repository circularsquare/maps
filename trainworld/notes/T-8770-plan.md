# T-8770 plan: monorail can go underground

**Call made mid-build, 01-02 02:11 (orchestrator, to monodeep):** I read your diff: good. Opus found one thing (artifacts/trainworld/review/monodeep-T-8770-code-written-20270102020916353186-opus.md, read it whole): the placing tag guesses the hill surcharge from the route's end levels and is wrong from ground to -2 or deeper and between levels. Fix it as it says: ground_metres takes the real track kind and returns the surcharge charged for the class it reports, the tag prints that, and the level test in placementTag goes. For every other kind of track the tag must say exactly what it says today: check that in the test (train, maglev, cable, at 0, +1, -1, -2 and on a ramp), and give any line that changes, old and new. Its tests first, see them fail. Then the whole list: check, the filtered tests, WASM, typecheck, gates, and one game look: a monorail line with a station at -1 in hilly ground, with a picture of the tag and one of the built station. No test --full.

Written 2027-01-01 against master 6f96ada10 and the tree sometracks (T-8607, not landed), by reading only.

Anita, 2027-01-01, about 22:00: "oh also we should probably let monorail go underground oops. turns out they do that a lot irl. can maybe
charge higher cost than normal trains for underground", then "actually maybe same cost as normal trains would be fine". This reverses her
earlier rule that below ground is a refusal for monorail (notes/T-4335-plan.md).

**Start after T-8607 has landed.** It changes the same lines of `rebuild_tests.rs`. Nothing else here waits.

## The model

What a kind of track may do and costs is its row in `params.rs`; every other place reads that row. So the change is the row.

**Invariant: below ground, monorail track and stations have the same levels and prices as train track. From ground level up, nothing about
monorail changes.** Nothing simpler works: the lowest level alone would leave tunnels at 75% of train track's price.

## What is settled

- **Levels:** the same as trains, down to -30. Nothing real speaks for another limit.
- **Track price below ground:** train track's, US$75M a km of double track at -1 and US$120M at -2. The row holds 0.75 of it today.
- **Hills at -1:** monorail pays half of what hills and mountains add. Trains pay that at -1 in full (deeper tunnels pay nothing). Left
  alone, a km at -1 in mountains would be US$187.5M for monorail and US$300M for trains. So the half applies from ground level up only,
  which needs one new field in the row.
- **Stations:** already train stations' price and upkeep at every level. Nothing to change. Platforms stay 40 to 120 m.
- **Track upkeep:** already train track's at every level. Nothing to change.
- **Ramps:** the same through the ground as above it: at least 86 m a level, 135 m where there is room. A ramp
  between 0 and -1 is charged at the dearer of its two levels, as all ramps are.
- **Cable car:** stays at +1 and up. It is then the only kind with a lowest level.
- **Maglev and rubber-tired metro:** both already go down to -30, like trains. Nothing to do.
- **Older games:** unchanged. They hold no monorail below ground, and no price from the ground up moves.
- **What is stored:** nothing changes. A piece already stores its level and its kind.
- **Older versions opening such a save:** published 0.6 refuses it as a save from a newer version, because master's save level is already
  above 0.6's (83 level files against 80). So no level file is added. **If this is ever taken into a 0.6.x update, add one:** without it, 0.6 would
  open the save, price that track lower, and refuse edits to it.

## Every place that keeps monorail up

| Place | Today | After |
|---|---|---|
| `params.rs` `MONORAIL_TRACK` | lowest level: ground | `Lv::MIN`, from `..REGULAR` |
| `params.rs` `MONORAIL_MULT` | 0.75 of train track below ground | train track's own figures below ground |
| `net/validate.rs` `check_edge`, `heights.rs` `issues` | refuses a lower level | reads the row: no code change |
| `app_tables.rs`, `trackSpecs.ts` | lowest level 0, no station price at -1 | regenerated |
| Level buttons and Any level (`ToolBar.tsx`, `widgets.tsx`) | lower levels hidden, no reason shown | shown: no code change |
| Shift+number keys (`main.ts`) | do nothing below ground | work: no code change |
| Picking Monorail while at -2 (`ui.ts` `setTrackType`) | moves the level to 0 | stays at -2: no code change |
| Station on open ground (`stationFree.ts` `piece`) | raised to 0 | at the level picked: no code change |
| Selection bar's level buttons (`blueprintPick.ts` `pickedState`, `rebuild.ts`) | no level below ground for a pick holding monorail | all levels: no code change |
| Rebuilding train track below ground as monorail (`wasm/rebuild.rs`) | refused, "Levels go from −30 to +30." | allowed. T-8607's rebuild of some tracks reads the same row |
| Ramp switch on, drawn across other track (`route.rs` `route_op_ramped`) | over, else flat | over, else under, else flat, as trains |
| Flat crossings (`params.rs` `crosses_flat`) | allowed with any track but a cable | same rule below ground |
| Road crossing tag (`trackTagRows.ts` `crossingCheapest`) | never says a tunnel is cheapest | can: no code change |
| Modes window (`modeFigures.ts`, `ModesSheet.tsx`) | -1 chip faint, no price at -1 | -1 chip lit, prices as Train's: no code change |
| Drawing (`strokeShaders.ts`, `gradeMarks.ts`) | level colours and tunnel portals are for every kind | works. The beam's dots stay: they show the type |
| Real-world network in the track tool (`trackKinds.ts`) | monorail snaps to none | same |
| Ready-made real networks (`pipeline/reallevels.py`) | real monorails at +1 | same ("Not asked for") |

## Changes

- `sim/src/track/params.rs`: drop `lowest_level` from `MONORAIL_TRACK`; build `MONORAIL_MULT` from train track's table with only ground and up
  changed; new `TrackSpec` field for the share of the hill surcharge paid below ground, by default the same as `terrain_mult`, and 1 for monorail.
- `sim/src/track/cost.rs`, the one place track is priced: take the share by level, inside the blend, so a level between 0 and -1 (Any level) blends it too.
- `sim/src/app_tables.rs`: write the new field. Then regenerate `trackSpecs.ts` with its own ignored test.
- `app/src/map/trackTagRows.ts` `placementTag` and `app/src/ui/Blueprint.tsx` `rowTip`: show the share of the level in hand. Both show today's
  half at every level, so at -1 they would disagree with the price charged.
- Docs: `track-and-service.md` "Construction prices" (one sentence); `ui-building.md` in the track bar's Monorail text and "Placing stations" (drop
  "at ground level or higher").
- Wiki: `levels-and-tunnels.md` "Other track", `picking-a-mode.md` Monorail, `upkeep.md` (only a cable pays no tunnel rate). Then `wiki_build.py`.

## Readers

| What | Where (file:line) | Owner after |
|---|---|---|
| `lowest_level` | app_tables.rs:70, :75; bin/realsave.rs:272; net/validate.rs:328 | params.rs |
| `lowestLevel` | blueprintPick.ts:579; modeFigures.ts:37, :86, :190; ui.ts:671, :812; main.ts:1041; stationFree.ts:102; trackSnap.ts:161; trackTagRows.ts:193; ToolBar.tsx:210, :230, :279 | trackSpecs.ts, generated |
| `level_mult` of a kind | cost.rs:747; upgrades.rs:67; app_tables.rs:77 | params.rs |
| `levelMult` | Blueprint.tsx:111; trackPrice.ts:22 | trackSpecs.ts, generated |
| `terrain_mult` | cost.rs:747; app_tables.rs:78 | params.rs |
| `terrain` of a kind | trackTagRows.ts:193 (ground level only, unchanged), :327; Blueprint.tsx:121 | trackSpecs.ts, generated |

## Deletes

- The monorail half of the test `t4483_monorail_starts_at_ground`. What is left tests the cable, under a name that says so.
- The "Monorail can't go underground" sentences in two wiki pages, and the lowest-level sentence about it in `ui-building.md`.
- Nothing else: the lowest-level code stays, since a cable car needs it.

## What the player will see

With Monorail picked, the levels below ground are in the bar and work, for track and for stations, at train track's price. Train track in a
tunnel can be rebuilt as monorail. The Modes window shows monorail's prices at -1. With the ramp switch on, monorail drawn over other track
where there is no room to go over now goes under if that fits, as trains do; it used to cross on the level.

## Strings

None new, none changed. "Levels go from −30 to +30." no longer comes up for monorail. Wiki text isn't listed for review.

**Changelog:** one raw item, area `track`: "monorail track and stations can go underground, at the same price as train track and stations there".

## Not asked for

- Real monorails in the ready-made city networks are all laid at +1. Where the real one runs in a tunnel, they could go there. That
  means making those networks again, so it would be its own task. Ask Anita: should real monorail tunnels be underground in the ready-made networks too?

## Edit time, derived state, rules, goals

- **Edit time:** none. **Derived state:** none. **Track rules:** 0 rows added, 0 removed.
- **Goals:** none further away. One refusal goes (Track 4 and 9 never listed it).

## Production files

- `trainworld/sim/src/track/params.rs#TrackSpec#MONORAIL_MULT#MONORAIL_TRACK#REGULAR#HIGH_SPEED_TRACK#STREET_TRAM_TRACK#TRAM_TRACK#BUSWAY_TRACK#t4483_monorail_prices_by_level_and_terrain#t4483_monorail_starts_at_ground`
- `trainworld/sim/src/track/cost.rs#track_cost_parts_span`
- `trainworld/sim/src/app_tables.rs#render_ts`
- `trainworld/sim/src/track/wasm/rebuild_tests.rs`
- `trainworld/app/src/game/trackSpecs.ts#*` (generated)
- `trainworld/app/src/game/trackKinds.test.ts`
- `trainworld/app/src/map/trackTagRows.ts#placementTag`
- `trainworld/app/src/ui/Blueprint.tsx#rowTip`
- `trainworld/docs/track-and-service.md`
- `trainworld/docs/ui-building.md`
- `trainworld/wiki/levels-and-tunnels.md`
- `trainworld/wiki/picking-a-mode.md`
- `trainworld/wiki/upkeep.md`
- `trainworld/notes/T-8770.md` (new)

## Checks

This plan ran nothing, so master's results aren't known. Run the tests below once on the untouched tree first; report any that fail there, and go on.

- **Rust tests**, all in existing ones, no new test:
  - `t4483_monorail_prices_by_level_and_terrain`: at -1, -2 and -5 monorail costs what train track does, on flat ground and in mountains; its
    figures from ground up are as they were; a ramp from 0 to -1 is charged at -1's price
  - the cable test: refused at 0, allowed at 1
  - `rebuild_tests.rs`, the row with train track at -1: **expected result changes** from refused to rebuilt. Approved by this plan. Its two other rows stay
  - `track_specs_file_is_current` passes after the file is regenerated
- **App test** `npm run test:ts --prefix trainworld/app src/game/trackKinds.test.ts`: **expected levels change** from -2, 0, 0, 0, -2 to
  -2, -2, 0, -2, -2 (start, Monorail, Tram, Monorail, Regular). Approved by this plan.
- **Typecheck**, by the runner's own route.
- **One game run** with `checks/play.mjs`, new sandbox city, after building the tree's WASM: with Monorail at -2, place a station on open ground, draw
  on from it up to +1, and construct. Both hold at their levels, and the tag's price at -2 equals the same piece as Regular. Rebuild a
  train tunnel as monorail. One screenshot of the map with the tunnel, its portal and the track bar; one of the Modes window.
- No benchmark, no standing check.

## Estimate

From the size of the work, not a matching landed task: about 50 minutes, 10 of them game checks. Builder: Gemini Neon, medium. The open
questions are answered here, and each result is a number or a screenshot.

VERDICT: simplest
