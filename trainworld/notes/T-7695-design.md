**T-7695 — Quick riders during a long recalculation**

**[Inferred]** The simplest idea worth testing is to use the calculation already running for the city in view. I would keep its early rider count in the line panel alone. I would leave the game's actual figures untouched.

**[Inferred]** I wouldn't bring back the separate calculation that T-7656 deleted. Neither design below needs another worker pool.

### What a player waits for today

- **[Read]** The current big save is Arab Homeland, with 103 cities and 336 lines. The famous 19-second result was on a different save, Asia. `trainworld/notes/T-7590.md:22`, `trainworld/notes/T-4220.md:925-932`
- **[Read]** In one recent two-worker opening of Arab Homeland, the map's lines appeared at 34 seconds, Cairo's first estimates at 223, the loading card went at 572, and the first complete result arrived at 804. It was already out of date. The final arrived at 943 seconds. `trainworld/notes/T-7919.md:131-139`
- **[Read]** Those are opening times. I found no equivalent measurement of a held train edit on today's big save.

**[Read]** Suppose the player adds trains while a calculation is running.

- The page records the new service and which cities changed. A train-count change marks the city in view if the line stops there. `trainworld/app/src/workers/demandClient.ts:671-686`, `trainworld/app/src/workers/demandLodState.ts:282-303`
- If the whole calculation is under 40% done, the edit can stop it and start another. There is a limit on repeated restarts. The replacement can lose the quick local calculation. `trainworld/app/src/workers/demandClientSolve.ts:167-192`, `trainworld/docs/demand-runtime.md:711-721`
- Otherwise the newest edit waits. An edit during a local calculation can go sooner, at its local result. The game allows a chain of those for up to 60 seconds. `trainworld/docs/demand-runtime.md:698-709`
- After one quiet second, a held edit can start a separate calculation of the city in view. This already uses the newest network. Small devices, memory trouble and some other conditions rule it out. `trainworld/app/src/workers/demandAside.ts:29-47,82-95,127-130,252-281`
- That calculation knows nothing of the other cities' riders or the regional market. It updates city figures and bubbles, but deliberately leaves an existing line's rider count alone. The player sees the old count with a waiting label. `trainworld/app/src/workers/demandAside.ts:377-406`, `trainworld/app/src/ui/LinesTab.tsx:67-74,92-95`
- Once the older calculation finishes, the workers normally calculate the changed cities against everyone else's previous loads. Changed periods come first. Two rounds of crowding give early figures, then a third round and the check that riders fit on the trains. `trainworld/docs/demand-runtime.md:550-598`, `trainworld/app/src/workers/demandWorkerSolve.ts:439-448`
- An ordinary city edit finishes there. An intercity edit can need another whole calculation, normally after an eight-second gap. A quiet refresh revisits local figures after two minutes. `trainworld/docs/demand-runtime.md:600-602,636-655,684-694`

**[Inferred]** For an existing city line held halfway through a ten-minute calculation, that can mean roughly five minutes plus its own calculation before the player sees the change. The useful work already happening in the city is mostly invisible to them.

### Why the old feature disappeared

- **[Read]** The old worker took a copy of the figures on screen and recalculated up to five changed cities against it. Asia's Yamanote edit took 19.3 seconds against an estimated 299.2. Its count was 0.06% below the final. The edit itself moved riders by 0.6%. `trainworld/notes/T-4220.md:925-932`
- **[Read]** It needed a 30 MB copy on Asia, another 300–600 MB worker, substitutes for absent cities, a prediction of whether starting was worthwhile and two sets of figures on the page. On one New York setup it saved about a second. `trainworld/notes/T-7695.md:9-16`
- **[Read]** On November 30 the game began dividing cities among workers by default. No one worker could supply the complete copy. The old code explicitly refused that arrangement. `b35c2121f:trainworld/app/src/workers/demandAside.ts:116-117`, `trainworld/docs/demand-runtime.md:76-104`
- **[Read]** Commit `c7e3f8110` removed the unused calculation, including `trainworld/app/src/workers/demandShown.ts:1-388` and `trainworld/app/src/workers/demandWorkerAside.ts:1-280` in the preceding tree. About 1,900 lines went. `trainworld/ARCHIVE.md:630`

### Simplest design — show the city's own riders

**[Inferred]** When the existing city calculation answers, give the edited line a separately labelled estimate of riders from that city. Keep the previous full count visible until the usual calculation replaces it.

**[Inferred]** This answers “did my change attract riders here?” It cannot reliably answer “how many riders does this entire line have now?”

**[Read]** There is good reason for that distinction. An earlier version showed 50,400 instead of 67,800 in Salt Lake City, about 26% low. On Tokyo's Hikari, daily demand fell from 589,143 to 36,616 when only one city's riders were used. The game even paid the reduced income. `trainworld/notes/T-4220.md:185-186`, `trainworld/notes/T-2793.md:7-16`

**[Inferred]** The error against the whole line could therefore exceed 90%. I don't know the error for ordinary Cairo lines. Even the city subtotal is approximate because other riders aren't competing for space.

**[Inferred]** The additional state is one displayed count per relevant edited line, belonging to the existing city result. The city calculation currently filters those lines out before reading their figures. Its result and the waiting display are the places that change. `trainworld/app/src/workers/demandAside.ts:377-406`, `trainworld/app/src/ui/LinesTab.tsx:67-95`

**[Inferred]** No worker needs every city. The estimate never enters money, the clock or the shared demand figures. That avoids both the failure that disabled T-4220 and the older Hikari failure.

**[Inferred]** Worth considering as a smaller feature, but it doesn't fully meet Anita's goal of seeing the line's own total.

### Second design — keep the other riders in the count

**[Inferred]** Show one estimated daily total for the edited line. Take its previous total, subtract the city's previous contribution and add the city's newly calculated contribution.

**[Inferred]** The simplest place to know the previous contribution is where each city's answer is first counted. Keep that number once with the result. Don't try to reconstruct it later from stops, line lengths or which cities a line crosses.

**[Read]** The page currently has line totals and a breakdown by trip purpose. It can already identify longer trips and holidays. That breakdown doesn't identify the city supplying every rider. Even some intercity commuters count as work trips. `trainworld/app/src/game/demand.ts:93-119`, `trainworld/docs/demand-market.md:74-85`

**[Inferred]** This adds a small table of daily boardings by city and line to the displayed calculation, plus the temporary estimate. The relevant code is where workers collect population results, the page combines them, and the city result reaches the line display. `trainworld/app/src/workers/demandWorkerSolve.ts:439-448,890-931`, `trainworld/app/src/workers/demandClientPublish.ts:705-727`, `trainworld/app/src/workers/demandAside.ts:377-406`

**[Inferred]** Each worker supplies only the contributions it owns. No complete worker copy, replacement populations or second full result are needed.

**[Inferred]** The estimate misses changes in other cities and the effect of their crowding on this city. It can be badly wrong on a packed shared line, a new connection or a line whose through riders change routes.

**[Read]** The old calculation's 0.06% error is no promise here. It included other cities' crowding. An earlier attempt at reusing incomplete crowding information moved Japanese lines by 6–16%. `trainworld/notes/T-4220.md:65-67,925-932`

**[Inferred]** I would call this **on the edge**. A city contribution is a real piece of the answer that the game currently discards. Keeping it is simple in principle. Carrying it through every partial result, cached opening and replacement calculation could cost more than the display deserves.

### The one measurement that decides it

**[Inferred]** Measure the **share of held edits whose edited line shows a useful count within 20 seconds** on Arab Homeland, with Cores Auto.

**[Inferred]** Count a success only if the estimate is within 1% of the eventual daily count and gets the direction of the change right. Include unchanged counts, missing previews and restarts in the comparison. Judge both designs against the same edits, including busy shared lines.

**[Read]** The repository already asks for most lines to stay within 1%. The direction matters because the successful Yamanote edit itself changed riders by less than that. `trainworld/CLAUDE.md:150-154`, `trainworld/notes/T-4220.md:931-932`

**[Inferred]** If the city's first answer itself regularly misses 20 seconds, neither design is worth pursuing for this goal. If its count is good enough alone, choose the first. If keeping the other riders materially improves the success rate, the second earns consideration.

**[Inferred]** My recommendation today is to keep T-7695 open for that measurement. I wouldn't restore the deleted machinery or promise a twenty-second total on the evidence available.

**[Read]** Review only. No files changed, benchmarks run or game checks performed.
