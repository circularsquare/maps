# T-8014: the new Train and High speed numbers

**Agreed while building (orchestrator, 12-27; wins over "no strings" below).** The hovers that name a train's top speed take it from the table instead of a number in the text: `trackInspector.speedHsr`, `lineInspector.fastTip` ({fast} and {speed}) and `lineInspector.normalTip` ({speed}), in every language, wording unchanged; High speed's own 320 comes from the table too, so miles and kilometers never mix. Twenty tests set up for today's speeds take `live_rules_for_test()`, their asserts unchanged; four of them carry a T-8024 comment.


New modes, landing 7 (notes/T-7581-plan.md). Written 12-27 by reading master 893600005; nothing was run. Under the next rules only. The cash rule for old games short of cars is T-8016 (notes/T-8016-plan.md) since the check of 12-27, and neither waits for the other.

Hers, 12-27, on T-7995's figures: "yeah just put them in. comparisons not very useful until everything (converting track to metro, new running costs, new demand to some extent) is swapepd out. so we can compare then and before then like u dont need approval at every step". T-8004 compares once all of it is in.

## Steps

1. **Numbers**, params.rs `NEXT_TRAIN_TYPES` only, as T-7995's tree had them:
   - `TrainSpec { top_kmh: 140.0, riders_scale: 0.9375, ..TRAIN }` (150 riders a car, 225 packed)
   - `TrainSpec { accel: 0.8, dwell_s: 60.0, riders_scale: 0.875, ..HIGH_SPEED }` (140 and 210)
   Then `agent_cargo.py test write_track_specs --ignored`, which writes `NEXT_CHANGES` in trackSpecs.ts. Every reader takes the row: riders a car by `accountCars` on the page and `riders_scale` in boarding, stops by `stands_of`, the picker's hovers by `TRAIN_TYPES`. No copy of 160 km/h or 30 s for trains was found outside the table. (`V_TOP` and regular track's 160 are the track's cap: they stay.)
2. **Docs**: the new numbers go where docs/track-and-service.md gives the next rules' tram and boat figures. The wiki's mode pages come with 0.6.

Not in here: the tram stop's price. It needs a column of `TrackSpec`, which T-7996 is changing now, so it is in T-7997's plan.

Derived state: none. Nothing saved. Edit time: unchanged.

## What it does to an old game

Lines keep their routes, headways and hand-set counts. Under the next rules slower trains need more cars on lines run by a headway; of 31 players' games 10 open short of cars today and 11 with these numbers. The next edit buys them, as now; with T-8016 the game buys them as it opens.

## Strings for Anita's review

None. Changelog: none now, the numbers get their items with 0.6.

## Test and run

- `agent_cargo.py test --full`: no expected result changes under today's rules.
- `agent_cargo.py test --full --next`, against master's own result of the same run. A test that fails there because it holds 160 km/h, 30 s or 240 riders for a train reads the figure from `TrainType::spec()` instead, or is about today's rules and takes `live_rules_for_test()`. List each.
- `npm run check --prefix trainworld/app`.
- One game run under `?channel=next`: the line panel's type hovers read 140 km/h and 150 riders for Train, 140 riders for High speed.
- Budget row: App logic, plus Rust tests. No benchmark and no figure run: T-7995 has the shift on both player saves, and T-8004 judges the rest.

## Production files

- `trainworld/sim/src/track/params.rs#TrainSpec` (its table for the next rules: the overlap tool counts a table under the item above it)
- `trainworld/app/src/game/trackSpecs.ts#NEXT_CHANGES`
- `trainworld/docs/track-and-service.md`

## Size and order

About 10 lines, 30 min with the tests, Sonnet. Beside T-7996 (other parts of params.rs and trackSpecs.ts) and T-7985. Before T-7998, T-7883 and T-7999, which add rows to `NEXT_TRAIN_TYPES`. Whichever of this and T-7996 lands second writes trackSpecs.ts again with the ignored test after its rebase.

**Done when** under the next rules a Train tops out at 140 km/h and a High speed train stands 60 s, and published trips and money are what they were.
