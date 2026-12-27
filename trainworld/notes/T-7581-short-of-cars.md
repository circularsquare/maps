# T-8005: old games short of cars, the rule

For landing 7 (Train 140 km/h, High speed 60 s stops and slower starts). Drafted 12-27 on the orchestrator's ask, whose rule it is to settle (Anita, 12-24: "thats otuof scope just let main orchknow"). No code before Anita's yes; it goes to her with landing 7's figures, in one message. The orchestrator took the rule as written and filed it as T-8005 (12-27); in its plan check.

## The rule

**A game that opens has the cars its lines need.** At every load, each kind of car, bus and boat the running lines need more of than the game owns is topped up, free. If any were given, one line says so. Nothing else changes: no cash, no line, no timetable.

## Why at every load, and not once at the change

- It needs no mark in the save and no "first time under the new rules".
- A game can't make itself short: every edit buys what it needs, and a save is written after that is settled (`saveBytes`, clockSaveOpen.ts). So a game that opens short was made short by an update, any update.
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

One notice at load, only in a normal game of their own and only when something was given:

- (new) `Your lines needed {count} more cars, so you got them for free`; by count, and `vehicles` in place of `cars` if buses or boats are among them.

No notice in a sandbox, where cars cost nothing that matters, in a new game from a real start, or in a shared game that is only looked at.

## With the Metro offer (T-7985)

The cars are given at the load, the question comes after it. So the number in the question is only what Metro adds, and that is the player's choice and theirs to pay.

## Steps

1. `openSave` (clockSaveOpen.ts, where `set_fleets` is): once the lines' own settings are in, the fleet is the larger of the saved count and `fleet_needed()`, kind by kind. For real starts too: they were made with the old numbers until landing 16.
2. What was given goes to the page on the `loaded` message, beside `changes`; clockClient.ts says it.
3. The game counts as changed, so the next autosave keeps the cars and the notice comes once.
4. docs/track-and-service.md, "Trains": "Loaded fleets count as already paid" becomes this rule.

It isn't behind the next rules: today's short games are helped the day it lands. It can land alone, before 7.

About 30 lines, 35 min, Sonnet. Done when: `vtqzeg83-r1.save` (7 cars short today) opens with 1,099 cars, its cash unchanged and the notice once; a free edit after it costs nothing; saved and opened again, no notice; the typical save opens as before, no notice. One changelog item.

## Production files

- `trainworld/app/src/workers/clockSaveOpen.ts#openSave`
- `trainworld/app/src/workers/clock.worker.ts#*`
- `trainworld/app/src/workers/protocolState.ts#*`
- `trainworld/app/src/workers/clockClient.ts#*`
- `trainworld/app/src/i18n/messages/en.json#*`
- `trainworld/docs/track-and-service.md`
