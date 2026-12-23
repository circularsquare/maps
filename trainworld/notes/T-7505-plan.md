# T-7505: players can pause a city they built

**Settled (orchestrator, 12-22), over anything below:** put to Anita 12-22, nothing is built before her yes, and not before 0.5.1 is out. The check's six gaps are part of the work: paused cities stay in the Cities tab, a viewed paused city opens no trip data, `needed` and the early load filter too, all status readers, train purchase on resume, tests' places. A community save opens with its cities still paused. Paused cities don't count toward new achievements. Paused track stays loaded. Landing 3 compares against the same save unpaused in the same run, no fixed 1 GB.

## What a player sees

1. **Pause.** Each city with stations has a pause button on its row in the Cities tab, and "Pause city" in its city view.
2. **The question.** The game asks first and lists every line that will stop: "Pause Osaka? 14 lines stop, 3 of them also serve other cities." Lines that also serve other cities come first, with those cities named. The buttons are "Pause city" and "Cancel".
3. **At once.**
   - Trains on those lines disappear. The lines stay on the map, faded as stopped lines are today.
   - Track and stations stay where they are and can be clicked.
   - The city's row turns grey and says "Paused". Its lines say "Paused with Osaka".
   - Fares, running costs and upkeep stop from that moment. Nothing is refunded, and loans go on.
4. **Trips are calculated once more** without the city. Edits after that are quicker.
5. **Memory comes back after a reload.** A browser can't shrink a part of the game that is running, so a notice offers "Save and reload".
6. **Loading.** The city is still paused, and the game opens faster and smaller because the city's people are never loaded.
7. **Resume.** The same button says "Resume city". Trains return at once. Trips take as long as opening that city does now, and its lines earn nothing until they are calculated. If the player no longer owns enough trains, the missing ones are bought. Without the cash, the city stays paused and the game says how much is needed.

**Neighbouring cities change too.** If an Osaka-Kyoto line stops, Kyoto loses those riders. Kyoto stations near the border also stop drawing people who live on the Osaka side.

## The rule

**A line runs only if it is built and none of its stops is in a paused city; a paused city's stations and people take no part in trips, and its track, stations and bus roads cost nothing.**

Exceptions:
- Building in a paused city costs the normal price.
- Loans continue, and trains stay owned.
- Achievements already earned stay.
- Track over a border belongs to the city its middle is in, as upkeep is already divided.

## 1. The simplest model

**Stored once:** a list of paused city ids in the save, beside the sandbox border settings, which work the same way (a setting, outside undo). Nothing is stored per line or per station.

**One owner:** a small new file, `app/src/game/pausedCities.ts`, with one question: "is this place in a paused city?" It uses the existing city lookup (`zonePlace.ts:121`).

**The track model asks that question while it builds a line.** The design note would work out the paused lines outside and hand them in. I'd change that: such a list needs redoing after every edit, undo and load, and one missed redo leaves a train running. Asking at the moment a line is built removes that repair. Any edit that changes a line's stops already rebuilds the line. The model already calls out to the page's code this way for loading steps (`sim/src/progress.rs:90-105`).

**Who asks:**

| Place | What it does |
|---|---|
| The three line builders (`service/build.rs:576`, `:677`, `:726`) | `running` = built and not paused. Trains, cars needed, running costs, shared-track limits, fares and points already follow `running`. |
| The list sent for trips (`clockDemand.ts:436`) | Leaves out paused stations. Bus stops come only from running lines, so they follow. |
| Which cities open (`reachedSet`, `demandClientPacks.ts:373`) | Leaves out paused cities, even where a running station next door reaches in. |
| Stations announced early in a load (`clockSaveOpen.ts:346-355`) | Same filter. Without it, paused cities load anyway and the memory never comes back. |
| Memory check before opening a save (`memoryCheck.ts:104`) | Paused cities don't count toward "too big for this device". |
| Upkeep (`clockMoney.ts:221-226`) | Subtracts the paused cities' part. |
| Built-city counts (`worldTotals.ts:50`) | Paused cities don't count in totals or new achievements. |

The kept-trips key (`demandCache.ts:90`) and the "did stations change" check (`clockDemand.ts:807`) must also include the list, or old trips could be shown.

**Why none is forgotten:**
- The save field can't be added without listing it in both save readers; the typecheck refuses.
- A new line status, "paused", sits beside running, planned and broken. Without it a paused line would read as blueprint and show a Construct button (`clockSnapshot.ts:540`).

**Three traps for the builder:**
- In the rail builder, `running` also picks which track the route is read from (`build.rs:488`, `:506`, `:535`, `:572`). Split it: `built` for the route, `running` for trains. `capacity.rs:656` and `wasm/kept.rs:375` read it as "built" too.
- City outlines must be in before the network loads when the list isn't empty. If one fails, the nearest city centre stands in, and lines are asked again when it arrives (`onZonesIn`).
- `loadStopped.ts` would report paused lines as "stopped by the update" on an old save. It must skip them.

**Upkeep.** The game already works out each city's share. The total becomes the full total minus the paused shares, and the remaining shares are scaled back to 100%. One function does both, for the clock and the page. The money panel gets one "Paused cities" row with the amount saved. Station passages and buildings aren't placed by city today, so their cost is split in proportion.

**On the edge:** the track model calling out for each stop. Answers are cached and an empty list skips the call, so I expect the cost to be tiny. The work count in landing 1 confirms it.

## 2. What memory it gives back

Measured on the two big saves, keeping one city:

| | North America | Asia |
|---|---|---|
| Today | about 5.1 GB | about 5.2 GB |
| If only the trip workers shrink | about 3.75 GB | about 3.7 GB |
| Outside lines and stations deleted, track kept | about 2.7 GB | about 2.8 GB |
| Outside track deleted too | about 2.0 GB | about 2.1 GB |

- **Promise 3.7 GB.** A real pause may land lower, since stopped lines hold no trains or riders. It won't reach 2.7 GB for certain, because that test deleted the lines and stations.
- **Opening was 78-79% shorter in the deletion test** (North America 662 and 428 s to about 120 s; Asia 339 to 70 s, one reading each). Pausing should get much of that, but this is unmeasured.
- **Not loading paused track is not cheap.** It saves up to about 0.7 GB more. It needs a second home for that track in memory and in every save, rules for track crossing the border, checks against building over track that isn't there, and a separate drawing of it. A mistake there loses a player's track. I'd guess several landings of 60-140 minutes each. **I recommend no.**
- **A cheaper step to look at later:** stopped lines could skip their timetables. A lighter build exists (`stored_rail_stops`, `build.rs:475`), but its saving is unknown. Landing 3 decides.

## 3. Ways to gain by pausing

| Trick | Does it matter? | Answer |
|---|---|---|
| Score | No. The leaderboard keeps a game's latest figures, so pausing lowers them. | Nothing to add |
| Profit leaderboard | A little. Pausing a losing city raises profit, as deleting it does today. | Allow it; only running cities count |
| Skipping costly nights | No. Each resume recalculates trips with no fares meanwhile. | Settle money to the second before each change |
| Pausing while saving up | Little. The city earns nothing either. | Allow it |
| Bigger loan | Little. The limit reads the last 7 days' profit, so a losing city paused for a week raises it. | Allow it |
| Lending its trains to other lines | No. Missing trains are bought on resume. | Refuse the resume without cash |
| Achievements | Small. A profit goal gets easier, as deleting makes it now. | Earned ones stay; paused cities don't count toward new ones |

## 4. Edits while paused

- **Building in a paused city:** allowed at normal cost. New stations and lines there are paused. Blueprints still say planned. Trains are bought on resume.
- **Adding a stop there to a running line:** the whole line pauses, and a notice says so.
- **Removing its last paused stop:** the line runs again and buys any missing trains, as part of that edit's price.
- **Deleting:** works. When the last station goes, the city leaves the list. If undo brings the station back, the city is running.
- **Undo:** never undoes a pause. Undoing an edit gives the right answer because the line is rebuilt and asks again.
- **Share links and community saves:** the list travels with the save. An older version opening a community copy ignores it, so everything runs.
- **Older version opening the player's own save:** refused as "from a newer version", with nothing lost. The field is written only while something is paused, so other saves are unaffected.
- **City boundaries redrawn in an update:** the ids are mapped as the save's other city lists are (`currentZones`, `saveFile.ts:413`).

## 5. Landings, after 0.5.1

**Landing 1: pausing works. About 80-130 minutes.** Buttons, the question with its line list, the rule, save and load, trips, money, and the "Paused" labels.
- Production files:
  - `sim/src/track/`: `service.rs`, `service/build.rs`, `capacity.rs`, `wasm/kept.rs`, `wasm/service.rs`, and a small new `paused.rs`
  - `app/src/game/`: new `pausedCities.ts`, `types.ts`, `regionRules.ts`, `regionMoney.ts`, `worldTotals.ts`, `lineRunning.ts`, `memoryCheck.ts`, `sharedSave.ts`
  - `app/src/workers/`: `clock.worker.ts`, `editTraits.ts`, `clockState.ts`, `clockSaveOpen.ts`, `saveFile.ts`, `clockMoney.ts`, `clockDemand.ts`, `clockSnapshot.ts`, `loadStopped.ts`, `demandCache.ts`, `demandClientPacks.ts`, `bridge.ts`
  - `app/src/ui/`: `Cities.tsx`, `inspector/CityDetails.tsx`, and the English text file
- Rust tests:
  - A two-city line stops and returns with the same route and timetable.
  - A bus and a ferry do the same.
  - Adding then undoing a paused stop leaves the line running.
  - A paused line takes no room on shared track.
- App test: paused upkeep plus running upkeep equals the full upkeep.
- Checks: typecheck, full Rust suite, one game run (pause, save, reload, resume), `held-saves.mjs`, and one `edit-work.mjs` count. The orchestrator runs one trip-figure comparison on the real New York save with nothing paused; it must not change.

**Landing 2: the rest of the care. About 25-45 minutes.** The "Save and reload" offer, the notice when an edit pauses a line, the price on resume, and the "Paused cities" money row.
- Production files: `Cities.tsx`, `CityDetails.tsx`, the money panel, `editNote.ts`, the English text file.
- Checks: typecheck and one screenshot.

**Landing 3: measure. About 15-30 minutes, plus the runs.** The two big saves with all but one city paused, read for memory by part, and the budget's one New York `perf_bench` run. No production files. It ends with a yes or no on skipping timetables.

These are my estimates. The closest finished work, the sandbox border setting, took 26 minutes to build. Memory work has taken 14-77 minutes, and recent track work 47-136.

**Stop and report if:**
- Splitting `running` changes any route or trip figure with nothing paused.
- A paused city still opens after a reload.
- The work per edit grows with the size of the save.
- Dropping paused stations breaks a station group that spans a border.
- Landing 3 shows less than 1 GB back on the big saves.

## Strings (all new)

- "Pause city" / "Resume city" / "Cancel" (reused)
- "Pause {city}?"
- "{n} lines stop." / "{n} lines stop, {k} of them also serve other cities."
- "Paused"
- "Paused with {city}"
- "Paused cities" (money row)
- "{line} is paused because it now stops in {city}."
- "Resuming {city} needs {amount} for trains. You have {cash}."
- "Reload to free the memory {city} used." with "Save and reload" (reused)

## Docs

- SPEC section 11 (what a save holds)
- `docs/track-and-service.md` (when a line runs, upkeep), `docs/demand-runtime.md` (which cities open), `docs/ui-panels.md`, `docs/memory-breakdown.md`
- The wiki page on money
- DECISIONS.md: why the city list is stored and lines ask
- One changelog item
- An ack, since this adds a control

## Not checked

This plan comes from reading code. Nothing was built or run. The memory of a real pause, and the exact way a resume is refused for lack of cash, are still to be confirmed in landings 3 and 1.

**For you**

Questions
- When someone opens a community save that has paused cities, should they stay paused? I'd keep them paused, since the opener can resume them and it loads lighter.
- Should paused cities count toward new achievements, such as number of cities built? I'd say no, matching your rule for score.
- Is it fine to leave paused track loaded? Removing it would save up to about 0.7 GB more, but it's a large and risky project. I'd leave it.

VERDICT: PASS - simplest: one stored list of cities, and each line asks it when it is built
