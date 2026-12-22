# Pausing a city (T-5382): design to read, nothing built before 0.5.1

**Her calls, 12-22:** memory and long calculation time are what it should fix; paused cities stay paused when the game loads again, so loading is fast; resuming a city starts a new calculation of everything. The first two match this design. The memory it saves (8-17%, a guess) is small for what she wants, so the measurement also looks at not loading a paused city's track.

**In short.** Pausing works as "deleting temporarily" and can be built on what exists. It should shorten loading and the wait for trips a lot: at most about two thirds on the North America save and half on the Asia save. It saves less memory, roughly 8-17% of the whole game, because the track, the map and the clock still hold everything you built. It barely changes how fast a click shows up. I'd measure first (point 8), then decide.

"Measured" means a number in our notes. "Guess" is mine. I only read code and notes; I ran nothing.

## 1. The simplest model
**The rule: a line runs only if it is built and none of its stops is in a paused city, and stations in a paused city carry nobody.** The save stores one thing: the list of paused cities.

What already carries it:
- Every line has one "running" mark. Trains, trips, fares, running costs and room on shared track all follow it. A line that isn't fully built already has it off.
- Trips are worked out from one list of built stations and running lines. Leave the paused ones out and their city data closes, as after a delete.
- Each region's part of the upkeep is already known.

What is new:
- the list in the save, and the switch
- the paused test beside the running mark
- leaving paused stations out of the trips list
- keeping a paused city's data closed when a running station stands just over its border
- taking paused cities' part off the upkeep
- the look on the map, and the texts

Why nothing simpler works:
- **Setting trains to 0** keeps the stations in, so the city data stays open, and it loses your train counts.
- **Turning everything back to blueprint** loses what is built and paid for, and lines could be routed again.
- **The blueprint "disabled" switch** only works on things not yet built.
- **Freezing the last figures** (the older plan) needs a second kind of result that can go out of date.

## 2. What the player sees
1. In the Cities tab, each row gets a pause button. The city view has the same one: "Pause city" / "Resume city".
2. Pausing asks first, with what else stops: "Pause Osaka? 14 lines stop, 3 of them also serve Kyoto and Nagoya." Buttons: "Pause city", "Cancel".
3. On the map, its track, stations and stopped lines stay, drawn faded, with no trains. The row is greyed, says "Paused" and shows dashes for trips, profit and points.
4. A stopped line's panel says "Paused with Osaka".
5. After a pause, trips are calculated once for what is left. Pausing several cities while the game is paused should need only one calculation.
6. "Resume city" brings the lines back at once. Trips then take about as long as any big edit on that save: 5 to 7.5 minutes measured in November on the two big saves with one trip worker, about 3 minutes on North America with two. Today's build is probably quicker (guess). Its lines earn nothing until then.

## 3. Lines between a paused and a running city
| Choice | What a player would think |
|---|---|
| **The whole line pauses** | Clear, and the question lists it. Annoying when a small town stops a national line. |
| Only its open part runs | Nicest result. But where does it turn back, and with how many trains? The game would invent a line you never drew. |
| The city can't be paused | "Why not?" It would block pausing on exactly the big saves that need it. |

**Recommend: the whole line pauses.** To keep a long line, leave its small towns running or take those stops out.

How common they are: no note counts them. The Asia save has 221 lines over 160 cities and North America 175 over 163, so many cities probably have only a stop or two of a long line (guess). Our notes do say most of the Asia save's network is in the Tokyo city area and that lines cross city edges.

## 4. Money and scores
**Recommend: everything daily stops, nothing is refunded, and pausing is free.**
- Fares, running costs and upkeep stop. Upkeep is the part needing new code.
- Loan payments go on. Cars stay owned.
- Points, profit and leaderboards count running cities only. They already show current figures, so a listed score drops while a city is paused.
- Stars and achievements already earned stay. A paused city earns none.

Ways to cheat, all small:
- Pausing a city that loses money raises profit, and so the profit board and the loan limit. Deleting its lines does nearly the same today.
- Pausing every night avoids night costs, but each resume waits minutes for trips and earns nothing meanwhile.
- A paused city's cars could run elsewhere. Resuming then has to buy the missing ones, and is refused without the cash.

## 5. What it saves
"Extra" is how much more the big save uses than a save of its main city alone (measured 12-04, North America / Asia). These are different networks, so treat every saving as a ceiling.

| Memory | Extra, MB | With the other cities paused |
|---|---|---|
| Trip workers | 730 / 340 | Mostly saved: about 17% / 8% of the whole game (guess from measured parts) |
| Trip worker for the view | 302 / 135 | Mostly saved already by a change since |
| Clock | 378 / 322 | Mostly stays: it holds the track |
| Page | 160 / 272 | Mostly stays (guess) |
| Graphics | 105 / 139 | Stays |
| Other browser memory | 222 / 194 | Unknown |
| **Whole game** | **4,393 / 4,072 in total** | **about 3,650 / 3,750 (guess)** |

- **After a reload only:** trip workers never hand memory back while running. After a pause, the next city you build in reuses the space. The total falls only after "Save and reload".
- **Floor:** the Asia save opened with no trips at all still used 2.4 GB, against 4.8 GB and climbing with trips (measured, one core).

| Wait | Now | With the other cities paused |
|---|---|---|
| Loading to final figures | 270 / 316 s | 90 / 160 s at best: 67% / 49% off (measured on the city-alone saves; Tokyo's had one more worker) |
| Trips after an edit | 296-320 / 98-450 s (November, one worker) | Not measured. Probably a similar share off (guess) |
| A click showing up | 0.4-5.5 s | About the same: the whole network is still redrawn. Edits took 2-5 times as long while trips were being calculated, so that slow stretch gets shorter |
| Frames while panning | No good figure | A little better with fewer trains (guess) |

If the lag you mean is the click itself, pausing is the wrong fix. Redoing only what an edit touches (T-4097) is the right one.

## 6. What a city is, and borders
- A city is one row of the Cities tab. Each station belongs to one city, by the rule that list already uses.
- It can't be the group of cities joined by lines: on the big saves nearly everything is one group.
- **Two built cities that touch:** a line over the border pauses. Running stations near it stay open but get no riders from the paused side, even from homes across the street. Pausing half of a joined-up area lowers the other half's riders, so the question should name the neighbors that lose lines.
- Track over the border counts to the city its middle is in, as upkeep does now.

## 7. Edits, undo, saves
- **Editing in a paused city:** allowed, at normal cost. New stations there are paused too. A running line given a stop there pauses, and the game says so.
- **Undo:** pausing is a setting, like fare zones, so Ctrl+Z skips it. Undoing other edits works as usual.
- **Saving:** the list goes in the save. Loading never opens paused cities, so loading gets the full gain.
- **Older saves:** no list means nothing is paused. An older version opening a new save would probably run everything (guess; I didn't read the save format).
- **City borders** must be loaded before the first calculation, or a station could briefly count to the wrong city.

## 8. The one measurement first
On copies of the North America and Asia saves, delete every line and station outside New York and Tokyo, **keep the track**, and save. Then compare each copy with its full save: load time, memory after a reload, and one identical edit until trips are calculated. The existing memory check does most of this. Count the lines crossing city borders in the same run.

**Worth building if** loading and the edit's wait both fall by at least 40% on both saves (my proposed bar). If only memory falls, it isn't.

## 9. Size and questions
Minutes of one agent, all guesses; I didn't look up similar finished work.
1. The measurement: 60
2. The rule, the save, trips left out, upkeep: 150
3. The switch, the question, the faded map, the texts: 100
4. Scores, borders and resuming, checked on a big save: 75

It adds a control, so it also needs your ack.

**Questions for Anita**
- Does a line pause whole when any of its stops is in a paused city? I'd say yes.
- Does upkeep stop too? I'd say yes, since you said "deleting temporarily". Keeping it is slightly less work and removes the night trick.
- Can ranked games pause cities, with only running cities counted? I'd say yes.
- Should the measurement run after 0.5.1, with the older "keep last figures" plan on hold until then? I'd say yes.

## Where the sources disagree
- The 12-04 plan and the task list keep paused figures frozen. Your 12-22 answer replaces that, and this design follows your answer.
- Asia's trip workers: one in November, two on 12-04. Load times differ for the same reason (333 / 455 s then, 270 / 316 s later).
- Asia's city count is 160 in the memory notes and 123 in the notes on splitting work. I used 160.

## Code places
- Running mark: `sim/src/track/service/build.rs:572, 673, 722`. The pause goes here and stays out of `line_constructed` (`net/paths.rs:160`), which also picks whether a line is routed over blueprint track.
- Trips list: `app/src/workers/clockDemand.ts:425` (stations 435, lines 469). City data: `reachedSet`, `app/src/workers/demandClientPacks.ts:373`.
- Upkeep: `app/src/workers/clockMoney.ts:222, 359-407`, using `upkeepRegions`; shares from `upkeepSharesFor`, `app/src/game/regionRules.ts:186`.
- City of a station: `stationZone`, `app/src/game/zonePlace.ts`. List: `app/src/ui/Cities.tsx`. Line reason: `app/src/game/lineRunning.ts`.

VERDICT: simplest
