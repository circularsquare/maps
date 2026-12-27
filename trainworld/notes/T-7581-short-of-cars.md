# T-8005: old games short of cars, the rule

**Dropped 12-27.** Anita: "doesnt really matter. it can just charge them money to be consistent idk. they can go negative? i think thats what we usuually do in cases like this?" The game buys the missing cars as it opens and the cash may go below zero: notes/T-8016-plan.md. What follows is kept for its measurements.

For landing 7 (Train 140 km/h, High speed 60 s stops and slower starts). Drafted 12-27 on the orchestrator's ask, whose rule it is to settle (Anita, 12-24: "thats otuof scope just let main orchknow"). No code before Anita's yes; it goes to her with landing 7's figures, in one message. The orchestrator took the rule as written and filed it as T-8005 (12-27); checked 12-27 (notes/T-8005-check.md): the simplest model, its fixes are folded in.

## The rule

**A game that opens has the cars its lines need.** At every load, each kind of car, bus and boat the running lines need more of than the game owns is topped up, free. If any were given, one line says so. Nothing else changes: no cash, no line, no timetable.

## Why at every load, and not once at the change

- It needs no mark in the save and no "first time under the new rules".
- A game can't make itself short: every edit buys what it needs, and a save is written after that is settled (`saveBytes`, clockSaveOpen.ts). So a game that opens short was made short by an update, any update. The check went through every path (refused edits, undo, copies, sandbox, shared games) and found no way for a player to save a game short.
- That happens already. Of 31 normal games read, 10 open short **before** landing 7's numbers. The player's next edit is charged for it, or refused if cash is short. One rule covers those and every later change to trains.
- Nobody can make money of it: cars are never sold.

## What was measured

The 47 Community saves of level 34 and up under 420 KB that we hold (31 normal, 16 sandbox), read with the simulation alone under the next rules, before and after landing 7's numbers as built in T-7995's tree. No game was run. The typical save's need is the same as in the page (3,548 cars). Script and results: `short-of-cars/` in this session family's shared notes folder.

| | Before landing 7 | With it |
|---|---|---|
| Normal games short of cars | 10 of 31 | 11 of 31 |
| Largest shortfall, normal games | 218 cars, $545M | 919 cars, $3,446M (14% of its cars; cash $76,968M) |
| Next largest | $102M | $508M, $182M, $120M, $113M |
| Games that couldn't pay | none | none |

The heaviest against its cash: `u9c5z5y6`, $182M of $2,063M. The typical save is not short (36 spare cars). The big save was not read: one of its lines is set by a headway, at most 28 more cars, 4 spare (worked out from T-7995's JSON).

So the gift is small beside what these games have. What it saves the player from is a bill on an edit that has nothing to do with it. Small early games are few in this set, so "none couldn't pay" isn't proof for them.

**Trains running, before to after**, of 2,167 rail lines:
- 93 lines run more trains than before, given free. 875 lines are set by a headway.
- 8 lines run a train fewer, 5 of them in `msfexau5`. In three of those four games no line runs over 3% less often, so they keep their frequency with less waiting at the ends. The fourth (`2zx44bbq`, a sandbox) has 6 lines that run less often; whether its line is one of them wasn't read.
- 196 lines run over 3% less often. Those set by a train count keep their count, and each round trip takes longer. **The rule doesn't touch that**: the count is the player's own setting, and more trains would raise running costs they didn't choose. Its size goes to Anita with the figures.

## What the player sees

One notice after the load, only in a normal game of their own and only when something was given (new, by count):

- `Your lines needed 919 more cars, so you got them for free`
- `Your lines needed 1 more car, so you got it for free`
- with a bus or a boat among them, `vehicles` / `vehicle` in place of `cars` / `car`, for the whole count. Those are fleets 2, 3, 5, 6 and 7 of `FLEET_ROWS` (wasm/money.rs); trams and monorail trains are cars.

It waits until the game is ready, the loading card is gone (`!loadingCardShown()`) and no question is open: a notice stays 7 seconds, so one said at the load would be over before a big game is open. A game opened from a file says "Game loaded, day {day}." today; when cars were given, only the new notice is said.

No notice in a sandbox, where cars cost nothing that matters, in a new game from a real start, or in a shared game that is only looked at. The cars are given there all the same.

## With the Metro offer (T-7985)

The cars are given at the load, the question comes after it. So the number in the question is only what Metro adds, and that is the player's choice and theirs to pay.

## Steps

1. `openSave` (clockSaveOpen.ts, where `set_fleets` is): once the lines' own settings are in, the fleet is the larger of the saved count and `fleet_needed()`, kind by kind. For real starts too: they were made with the old numbers until landing 16. How many were given, and whether a bus or boat is among them, is kept for `restart`, in `mainState` beside `convertedOnLoad`.
2. `restart` (clockMain.ts) sends it on the `loaded` message, beside `changes`, only on a real load (not "rebuilt"), and clears it, as it does `convertedOnLoad`. It leaves it out for a sandbox (by the header's `mode`: `setMode` runs later than step 1), for a new game, and for a viewed one (`saves.loadingInto === ""`).
3. **The slot is written again**, or the notice would come at every open. slots.ts sets `saves.dirty` anew after the load, so the flag goes in through `saves.loadLowered`, which it reads each time: true when the load lowered counts or gave cars. It marks no edit, so a second tab and a newer account copy behave as now. Its comment says both; rename it `loadChanged`, as it no longer only lowers.
4. The page keeps what was given in a signal beside `loadChanges`; ToolNotes.tsx says it when the three conditions above hold. clockClient.ts leaves out "Game loaded" when there is something to say.
5. docs/track-and-service.md, "Trains": "Loaded fleets count as already paid" becomes this rule.

It isn't behind the next rules: today's short games are helped the day it lands. It can land alone, before 7. **No code before Anita's yes.**

## Size and proof

About 50 lines, 45 min, Sonnet. Budget row: App logic, plus the save check, as loading is touched.

- One game run with `C:/Users/anita/projects/maps/artifacts/trainworld/scratch/t7491/community/vtqzeg83-r1.save` (7 cars short today): it opens with 1,099 cars, its cash and ledger unchanged, and the notice comes once, after the loading card. A free edit after it costs nothing. Saved, and opened again: no notice, 1,099 cars.
- The typical save opens as before: no notice, nothing written that wasn't.
- `node trainworld/checks/t1826-saves.mjs`, in the tree and on master, both results in the report.
- `node trainworld/checks/i18n.mjs --no-scan`.
- Changelog: one item, `--area scheduling`, for example "old saves that are short of trains get the missing ones free when you open them". Draft; Anita words it.

## Production files

- `trainworld/app/src/workers/clockSaveOpen.ts#openSave`
- `trainworld/app/src/workers/clockMain.ts#*`
- `trainworld/app/src/workers/slots.ts#*`
- `trainworld/app/src/workers/protocolState.ts#*`
- `trainworld/app/src/workers/clockClient.ts#*`
- `trainworld/app/src/game/ui.ts#*`
- `trainworld/app/src/ui/ToolNotes.tsx#ToolNotes`
- `trainworld/app/src/i18n/messages/en.json#*`
- `trainworld/app/src/i18n/context.json#*`
- `trainworld/docs/track-and-service.md`
