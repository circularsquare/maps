# T-8014: the new Train and High speed numbers, and cars missing from before never stop an edit

New modes, landing 7 (notes/T-7581-plan.md). Written 12-27 by reading master 893600005; nothing was run. Numbers under the next rules only; the cash rule in both.

Hers, 12-27, on T-7995's figures: "yeah just put them in. comparisons not very useful until everything (converting track to metro, new running costs, new demand to some extent) is swapepd out. so we can compare then and before then like u dont need approval at every step". T-8004 compares once all of it is in.
Hers, the same answer round, on old games that own too few cars: "doesnt really matter. it can just charge them money to be consistent idk. they can go negative? i think thats what we usuually do in cases like this?" So T-8005 (free cars and a line of text) is dropped.

## The rule

**An edit is refused for money only for what it costs itself. Cars the lines were missing before it are bought with it, whatever the cash, which may go below zero.**

It doesn't hold today. Placing or removing a station, deleting track, deleting or copying a line and editing a rail line's stops already work so (`pay_owed`, `unrefused` in wasm/edits.rs). Every other edit is refused when its own price **plus all missing cars** is over the cash: `commit_edit` and `step_paid` (world/history.rs) ask `need = charge + trains_to_buy`, and `trains_to_buy` counts every car missing, old ones too. The page asks the same before it sends a train count, a headway or a longer train (`carShortfall`, game/money.ts).
Unchanged: an edit whose own price or own cars are over the cash is refused as today, so nobody can run up any number of trains on no money.

## Steps

1. **Numbers**, params.rs `NEXT_TRAIN_TYPES` only, as T-7995's tree had them:
   - `TrainSpec { top_kmh: 140.0, riders_scale: 0.9375, ..TRAIN }` (150 riders a car, 225 packed)
   - `TrainSpec { accel: 0.8, dwell_s: 60.0, riders_scale: 0.875, ..HIGH_SPEED }` (140 and 210)
   Then `agent_cargo.py test write_track_specs --ignored`, which writes `NEXT_CHANGES` in trackSpecs.ts. Every reader takes the row: riders a car by `accountCars` on the page and `riders_scale` in boarding, stops by `stands_of`, the picker's hovers by `TRAIN_TYPES`. No copy of 160 km/h or 30 s for trains was found outside the table. (`V_TOP` and regular track's 160 are the track's cap: they stay.)
2. **The simulation**, world/history.rs. In `commit_edit` and `step_paid`, `before = extra(self)` is taken ahead of the edit, after `settle_owed_here`, and `added = (after - before).max(0.0)`. Refused when `charge + added` is over the cash, and that is the `need` a refusal names. What is paid stays as now: `charge + after`, or `charge + added` for edits off the history, which already take `before` (`prior`): the two become one.
   One more `cars_needed` for each such edit: a sum over the lines, no search. Not taken when the cash is infinite (a sandbox, `unrefused`), except for edits off the history, which need it for what they pay.
3. **The page**, game/money.ts: `carShortfall` compares only the cars the edit adds with the cash: `max(0, needed + more - owned) - max(0, needed - owned)`, times the price. `carsCost` stays the whole price, since that is what is paid and shown. `LongerPlatforms` (LineInspector.tsx) keeps showing its price with `carsCost` and refuses on the platforms plus the added cars. One function gives the added cars' price to both.
4. **Docs**: docs/track-and-service.md, "Blueprint, trains and running costs": the sentence "Any edit that makes them need more than are owned ... is refused with nothing changed if construction plus trains is more than the cash" and the one on hand-set counts ("refused with nothing changed if the cash is short"). The new numbers go where that file gives the next rules' tram and boat figures. The wiki's mode pages come with 0.6.

Not in here: the tram stop's price. It needs a column of `TrackSpec`, which T-7996 is changing now, so it is in T-7997's plan.

Derived state: none. Nothing saved. Edit time: the one sum in step 2.

## What it does to an old game

Lines keep their routes, headways and hand-set counts. Under the next rules slower trains need more cars on lines run by a headway; of 31 players' games 10 open short of cars today and 11 with these numbers. The next edit that pays buys them, as now, and is no longer refused for them.

## Strings for Anita's review

None new. "Not enough money to buy trains" (reused) now names the price of the edit's own cars.
Changelog: one item, `--area scheduling --fix`, for the cash rule, which today's players get too: "an old save that is missing trains no longer refuses your edits when you're low on cash, it buys the trains and the cash can go below zero". The numbers get their items with 0.6.

## Test and run

- Rust, one test (docs/track-and-service.md "Blueprint, trains and running costs"), in wasm/kept_tests.rs beside its refusal for money: a built line, the fleet set 3 cars short, cash 1. A paid edit whose own price fits goes through, the cash ends below zero, the fleet is whole. Then with cash below zero an edit that adds no car and builds nothing goes through, an edit adding trains is refused with nothing changed, and an undo goes through.
- `agent_cargo.py test --full`: no expected result changes under today's rules, except a test that asserts a refusal for cars missing from before, if there is one: name it in the report.
- `agent_cargo.py test --full --next`, against master's own result of the same run. A test that fails there because it holds 160 km/h, 30 s or 240 riders for a train reads the figure from `TrainType::spec()` instead, or is about today's rules and takes `live_rules_for_test()`. List each.
- `npm run check` and `npm run test:ts` with `--prefix trainworld/app`.
- One game run under `?channel=next`: the line panel's type hovers read 140 km/h and 150 riders for Train, 140 riders for High speed.
- Budget row: App logic, plus Rust tests. No benchmark and no figure run: T-7995 has the shift on both player saves, and T-8004 judges the rest.

## Production files

- `trainworld/sim/src/track/params.rs#TrainSpec` (its table for the next rules: the overlap tool counts a table under the item above it)
- `trainworld/sim/src/track/world/history.rs#commit_edit#step_paid`
- `trainworld/sim/src/track/wasm/kept_tests.rs`
- `trainworld/app/src/game/trackSpecs.ts#NEXT_CHANGES`
- `trainworld/app/src/game/money.ts#carsCost#carShortfall#trainShortfall`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#LongerPlatforms#use`
- `trainworld/docs/track-and-service.md`

## Size and order

About 70 lines, 45 min, Sonnet. Beside T-7996 (other parts of params.rs and trackSpecs.ts) and T-7985. Before T-7998, T-7883 and T-7999, which add rows to `NEXT_TRAIN_TYPES`. Whichever of this and T-7996 lands second writes trackSpecs.ts again with the ignored test after its rebase.

**Done when** under the next rules a Train tops out at 140 km/h and a High speed train stands 60 s, published trips and money are what they were, and no edit is refused for cars that were missing before it.
