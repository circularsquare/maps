# T-8016: an old game buys its missing cars when it opens

Written 12-27 by reading master; nothing was run. Checked 12-27 (notes/T-8016-check.md): the simplest model, its fixes are folded in. Split from T-8014, whose check (notes/T-8014-check.md) found holes in the first version. That version changed what every edit is charged. This one leaves edits alone.

Hers, 12-27, on old games that own too few cars: "doesnt really matter. it can just charge them money to be consistent idk. they can go negative? i think thats what we usuually do in cases like this?"

## The rule

**A game that opens short of cars, buses or boats buys them then, at the usual price, even if its cash goes below zero.** After that no game is short, so every edit is refused only for its own price, with no change to how edits are charged.

Why a game opens short: an update made its trains need longer for a round trip, and a line that keeps a headway then needs more trains. A game can't make itself short: notes/T-8005-check.md went through every path. Of 31 players' normal games, 10 open short today and 11 with T-8014's numbers (notes/T-7581-short-of-cars.md); none had less cash than the bill.

Today the next edit pays that bill, or is refused if the cash is short. So the money is the same, only earlier, and nothing is refused for it.

## What the check of T-8014 found, under this rule

1. **Cars of one kind on another kind's debt**: can't happen. Nothing is missing when the first edit comes, so an edit that switches a line to High speed is asked for all its new cars.
2. **"Expand all" stopping halfway**: its first edit no longer pays an old bill, so the check it makes before the first one covers them all. Below zero it is refused before the first. No change to it.
3. **Joined edits and edits off the undo history give missing cars free**: true on master, by the code. They pay only for the cars they add (world/history.rs `commit_edit`), then the fleet is filled to the whole need (`settle_with`, wasm/edits.rs). It only matters in a game that is short, and none is after this.
4. **The price shown**: always the edit's own, since nothing else is missing. Over the cash it is red and the edit is refused, as today.
5. Test commands name their files, below.

## Steps

1. **wasm/edits.rs**: the part of `pay_owed_step` that buys what the running lines lack (cash, `trains_bought`, `bought_fleets`, `fleet`) becomes a function both use. New on the interface: `buy_missing(paid: bool)`, which calls it for a game just opened; not paid, it only fills the fleet. It needs no line for the cost (`u32::MAX`).
   **wasm/saves.rs `load`**, beside `self.impact.clear()`: `trains_bought`, `bought_fleets`, `owed_pending` and `owed_from` are cleared. Today they stay, and a game only looked at is left without `settleOwedNow`, so its purchase would be booked in the next game opened.
2. **clockSaveOpen.ts `openSave`**: `a.buy_missing(paid)` after `set_cash` and `setMode`. Paid only in a normal game of the player's own: not in a sandbox, not in a new game from a real start (`fresh`), not in a shared game only looked at (`saves.loadingInto === ""`).
3. **clockMain.ts `restart`**: on a real load (`!reason`), before `loaded` is sent, `bookTrains(a.take_trains_bought(), true)`. That puts the cost in the day's ledger under trains, so the Money tab has it with the first state, and hands the purchase back instead of saying it. It goes on the `loaded` message as `bought`. The clock is set by then, which `bookTrains` needs.
4. **The notice, once the player can see it.** clockClient.ts keeps `bought` as it keeps `changes` (`pendingChanges`): dropped by every `loaded`, handed on with the first whole state, into a signal beside `loadChanges` (game/ui.ts). An effect in `ToolNotes` says it with `purchaseText` and clears it once the loading card is gone (`!loadingCardShown()`), no menu is open (`choosing`, `savesOpen`), and no question is open or about to be (`ask`, `legacyPromptPending`, `loadChanges`: a question takes the notice's place). Closing the card early is enough. Purchases by edits are said at once, as now.
5. **docs/track-and-service.md**, "Blueprint, trains and running costs": "Loaded fleets count as already paid" becomes this rule.

Nothing new is saved. The game isn't marked as changed: closed without a save it opens again from the same file with the same cash, and buys the same cars once more. No work per edit.

Both rule sets, so today's short games get it too.

## Strings for Anita's review

- "More trains bought for {price}." (reused, unchanged; trams, buses and boats have their own word)

Changelog: one item, `--area scheduling --fix`, for example "an old save that is short of trains now buys them when you open it, so they can't block your next edit". Draft.

## Test and run

- One Rust test in wasm/tests/fleet_tests.rs, citing docs/track-and-service.md, "Blueprint, trains and running costs": a built line, the fleet set 3 cars short, cash 1. `buy_missing(true)`: the fleet is what the line needs, the cash is 1 minus three cars, `take_trains_bought` gives that cost. Again: nothing changes. The same with spare cars of another kind, which stay. And a purchase not yet taken is gone after `load`.
- `agent_cargo.py test fleet_tests` and the tests of owed edits, whose code moved: `agent_cargo.py test owed`.
- `npm run check --prefix trainworld/app`. No unit test in TypeScript.
- One game run with `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7491/community/vtqzeg83-r1.save` (7 cars short, needs 1,099): it opens with 1,099 cars, the notice comes once, after the loading card is gone, the cash is lower by their price and the Money tab's day has it under trains. Saved and opened again: no notice, same cash.
- `node trainworld/checks/t1826-saves.mjs`, about six minutes, as loading is touched. If it fails in the tree, the builder runs it on master once and reports both.
- Budget row: App logic. No benchmark: `sendState` asks for the same sum right after.

## Production files

- `trainworld/sim/src/track/wasm/edits.rs#pay_owed_step` (and the new `buy_missing` below it)
- `trainworld/sim/src/track/wasm/saves.rs#load`
- `trainworld/sim/src/track/wasm/tests/fleet_tests.rs`
- `trainworld/app/src/workers/clockSaveOpen.ts#openSave`
- `trainworld/app/src/workers/clockMain.ts#restart#use`
- `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/app/src/workers/clockClient.ts#ClockClient#purchaseText#use`
- `trainworld/app/src/game/ui.ts#loadChanges`
- `trainworld/app/src/ui/ToolNotes.tsx#ToolNotes#use`
- `trainworld/docs/track-and-service.md`

## Size and order

About 60 lines, 55 min, Sonnet. Needs nothing, but not beside T-7985: both change `restart`, `FromClock`, `ClockClient` and `ToolNotes`. Whichever is ready first goes first. Before 0.6 at the latest; T-8014 doesn't wait for it.

**Done when** a game that opens short has its cars, has paid for them once, and no edit is refused for cars it didn't add.
