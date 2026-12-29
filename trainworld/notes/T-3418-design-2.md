# T-3418 — Travel time on the map

## For Anita

**What the player sees**

Add a clock button at the upper left, below the station ridership buttons. It opens two choices, **Travel time to here** and **Time to a stop**.

**Travel time to here**

Click anywhere to put down a pin. The map colours in as the game works out how long it takes to get there from everywhere. Click again to move the pin.

Include the walk to the station, waiting, riding, changing and the walk at the other end. Include walking the whole way for nearby places. Leave out driving the whole way so the player can see what their network achieves.

Use the daytime service, with an average wait. A full train making someone wait longer is left out.

The key runs from pale yellow through green and blue to deep purple, with marks at 15, 30, 45, 60, 90 and 120 minutes. Beyond two hours the purple gets darker.

Hover over a place to see “38 minutes to the pin.” Hover over somewhere unreachable to see “No route to the pin.”

**Why I would turn the journey around**

You asked for the time from a point to everywhere. The game already knows how to work out the time from everywhere to a point in one go. That makes moving the pin much cheaper.

For most ordinary two-way lines the pictures should look much alike. I checked the riding times on the two saves, at midday and at night. On the big save, 279 of the 322 two-way lines I could compare at midday took less than a minute longer in one direction than the other.

There are exceptions. The big save has two one-way circles running at midday. A place one stop away in one direction can be nearly three hours away in the other. A train can also stop somewhere on the way out and pass it on the way back.

I would call it **Travel time to here** throughout. Put the pin on a workplace to see where its workers could live, or on a station to see who can reach it.

**Time to a stop**

Choose **Train**, **Train and tram**, or **Train, tram and bus**. No pin needed.

Everywhere gets the expected time to reach a stop of those kinds. A bus to a railway station counts, as does walking or driving there. The clock stops on arrival, before waiting for the service the player picked.

If two buses go to different railway stations, someone can take whichever useful bus comes first.

Use the same colours with marks at 5, 10, 15, 20, 30 and 45 minutes.

Hover to see “12 minutes to a train stop” or “6 minutes to a train stop by car.”

**Both views**

Keep the lines, stations and place names visible over the colour. Hide the demand bubbles until the player closes the view.

Zoom out over several cities and keep the same key. A fast railway should leave a patch of green around a distant station even when the countryside between the cities is purple.

Use a finer picture close up and a coarser one farther out. Keep small areas around stations visible. Leave water clear, unreachable land grey, and places without enough map data uncoloured.

The approximation is that nearby places share a time. Close up, use the game's existing small areas. Farther out, colour larger squares, keeping the quickest reachable part of each. That makes small pockets of good service look a little larger.

**Two ways to build it**

The typical save has 6 cities and 50 lines. The big one has 103 cities and 336 lines. The networks measured for passenger calculations have 663 and 5,855 stations respectively.

| | Travel time to here | Travel time from here, as first proposed |
|---|---:|---:|
| Building work, my estimate, including both views | 9 to 12 hours | 10 to 13 hours |
| Searches for a complete first picture | Up to 8 | Up to 663 or 5,855 |
| Extra station times kept, typical | 2.7 KB | 2.7 KB |
| Extra station times kept, big | 23 KB | 23 KB |
| Searching, typical | About 0.2 to 1.6 milliseconds | About 0.13 seconds |
| Searching, big | About 2.5 to 20 milliseconds | About 15 seconds |
| Moving the pin | Search its nearby stops again | Search the network's destinations again |
| After changing service | Refresh the open picture | Refresh the open picture |

These are estimates of the searching alone, using the game's measured work and the speed of a free processor core. I am unsure how close they will be. Drawing, finding nearby stops and waiting for a busy worker come on top. The memory figures cover the retained times alone.

On a measured edit, the passenger figures took another 11.8 seconds on the typical save and 132 seconds on the big one. Neither design needs to hold the map still for that.

**I recommend Travel time to here.** Work out one picture when asked and do nothing while the view is closed. After an edit, keep the old colours with “Updating travel times” until their replacements arrive.

For time to a stop, work out all three choices together. That should take about 0.6 milliseconds of searching on the typical save and 7.5 milliseconds on the big one. Switching between them then needs no more route searches.

**Questions for you**

Would you be happy with travel time **to** the pin instead of **from** it?

Do you want the player's time to a stop view built alongside yours?

Should driving be included by default in that view? I would include it, with a switch to leave it out so players can see where a bus would help.

--- for the orchestrator

**Simplicity review**

The simplest model is one destination, the pin, using the existing rider search once per nearby destination station. Keep one minimum per origin station. For the stop view, give the same search a set of acceptable destinations.

No all-pairs table, saved accessibility data, inferred stop kinds, separate routing algorithm or repair after edits.

This changes the direction of Anita's request in `trainworld/TASKS.md:253–255`. Get her agreement first. The player's additional view also needs her word under `trainworld/CLAUDE.md:22–28`.

**What one search already answers**

Yes, for a destination station. `DestSearch::run_for(dst, false)` returns one strategy covering the reachable origins. `trainworld/sim/src/demand/kernel/search.rs:1375–1400,2152–2182`.

Reuse `walk_column` before discarding that strategy. It supplies real expected minutes including waits, rides, walks between stations and platform walks at changes. Apply the existing initial walk adjustment from `trainworld/sim/src/demand/kernel/search.rs:841–856,874–885,905–977`.

The search chooses passenger strategies using perceived costs. The displayed time is the real duration of those strategies. Fixed change penalties, fares and left-behind waits do not belong in the legend.

The first design's walking breakdown needs additional bookkeeping. `walk_column` returns total minutes. Leave the breakdown out.

For each station accessible from the pin, add its final walk to the resulting column and retain the minimum at every origin station. For each map cell, minimise its own access walk plus those station times, alongside walking directly. The existing quickest-pair calculation is `trainworld/sim/src/demand/trip.rs:107–119`.

The current cell holds six ordinary station candidates and two bus candidates. `trainworld/sim/src/demand/kernel.rs:26–27` and `trainworld/sim/src/demand/kernel/access.rs:87–95,315–317`. Hence zero to eight searches per pin using that access model.

One weighted search seeded with every final walk is **on the edge**. It would save at most seven searches, change how riders combine alternative destinations and require handling a station where carrying on beats walking directly to the pin. I would leave that out.

**Direction**

The graph stores separate return stops, running times, boarding and alighting permissions. `trainworld/sim/src/demand/kernel/search.rs:343–377,390–401,481–485`. One-way circles have no return service. `trainworld/docs/demand-kernel.md:105–115`.

I read the packed networks directly, comparing active, ordinary two-way lines with positive service at all stops and no continuation, summing corresponding end-to-end riding seconds.

| Save | Period | Within one minute | Largest difference |
|---|---|---:|---:|
| Typical | Midday | 44 of 46 | 21.25 min |
| Typical | Night | 15 of 15 | 0.14 min |
| Big | Midday | 279 of 322 | 8.17 min |
| Big | Night | 289 of 313 | 3.78 min |

Inputs are `artifacts/trainworld/scratch/t7842/typical-net.json:1` and `artifacts/trainworld/scratch/t7842/big-net.json:1`. Five-period layout in `trainworld/sim/src/demand/api/service.rs:550,569–588`, period order in `trainworld/app/src/game/periods.ts:19–25` and service encoding in `trainworld/sim/src/shared/mod.rs:88–101`.

The big network's lines 31 and 34, zero-based, have service in only one direction at midday, with circuits of about 199 and 182 minutes. Line 31 also runs that way at night.

Those figures compare riding times alone. I am unsure how close the complete pictures would be. Different waits, changes, access and alternative lines can amplify or erase the differences. Never label an inbound result outbound.

**Three searches for the stop choices**

Yes in principle, one per tier per network cluster. The existing public search takes one destination. `skims_for` with several marked destinations still loops over them. `trainworld/sim/src/demand/kernel/search.rs:821–846`.

Generalise the existing search to accept a set of terminal stations, each at zero minutes. Use the same terminal membership wherever it currently treats `dst` specially, including leaf chains, start walks, settle order and real minutes. `trainworld/sim/src/demand/kernel/search.rs:2117–2141,2152–2182,2245–2255,2884–2927,2966–2975,928–965`.

This answers expected time to **any** acceptable stop. It can pool departures reaching different stops. Three searches cannot promise the exact minimum of independently calculated destination columns or a single winning stop name. The existing pooling rule is `trainworld/docs/demand-kernel.md:112–122` and `trainworld/sim/src/demand/kernel/search.rs:3251–3262`.

Use stored line kinds and actual service at each directional stop. Include mixed stations and reverse platforms. Count stops where the requested service can be boarded. `trainworld/sim/src/demand/network.rs:38–48,117–125,150–156` and `trainworld/sim/src/demand/kernel/search.rs:371–377,481–485`.

Combine each result with walk and optional drive access, including direct access to a qualifying stop at zero further cost. The third tier needs no search where every accessible boarding station already qualifies. Ferry and cable services mean that cannot be assumed everywhere.

**Cost evidence**

`trainworld/checks/player-saves.json:2–12` and `trainworld/notes/T-7842.md:44–60,68–77` distinguish saved counts from measured demand networks.

`artifacts/trainworld/scratch/t7842/count-fig-tree3-typical.json:37–40` and `artifacts/trainworld/scratch/t7842/count-fig-tree3-big.json:37–40` give 15.60 and 1,765.49 billion instructions inside `Search::run`.

Divide by 15 period rounds, station count and 8 billion instructions per second from `artifacts/trainworld/scratch/t7842/count-figures.mjs:44–48` and `trainworld/notes/T-7777-plan.md:8`.

| Search work | Typical | Big |
|---|---:|---:|
| One destination | 0.196 ms | 2.513 ms |
| Eight destinations | 1.57 ms | 20.10 ms |
| Three destination sets, estimated | 0.59 ms | 7.54 ms |

These are proxies. Actual search counts, destination coverage and work per set differ. Graph preparation, strategy materialisation, real-minute calculation and cell processing are outside these figures.

Three tier minima take 8 KB and 70 KB at four bytes per station. Edit timings are from `trainworld/notes/T-7944.md:5–14`.

Use whole network clusters, as in `trainworld/app/src/workers/demandWorkerPlan.ts:118–140`. Keep the pin fixed in world coordinates. Reuse the existing query worker and version checks. Independent scheduling is on the edge until measured.

**Suggested landings**

* 60 min. Extract the shared real-minute column in `trainworld/sim/src/demand/kernel/search.rs:841–856`. Preserve existing results.
* 60 min. Add the pin calculation in a new `trainworld/sim/src/demand/travel_time.rs`. Check directed journeys against Trip Explorer.
* 90 min. Generalise terminal handling in the existing search. Check singleton equivalence, multiple destinations, leaf stations, loops and pooled departures.
* 60 min. Add the three stop choices. Check mixed stations, inactive services, asymmetric stops and direct access.
* 90 min. Share access calculations from `trainworld/sim/src/demand/kernel/access.rs:87–145,212–255` and `trainworld/sim/src/demand/kernel/subzones.rs:236–295`. Preserve water crossings and bus corridors.
* 75 min. Connect versioned requests, replacement and cancellation through `trainworld/app/src/workers/demandProtocol.ts:676–680` and `trainworld/app/src/workers/demandWorkerQuery.ts:349–376,469–499`.
* 75 min. Add the controls and pin interaction in `trainworld/app/src/ui/DemandSelector.tsx:27–45` and `trainworld/app/src/map/tools.ts:607–625`.
* 90 min. Draw the visible colour grid beneath the network in `trainworld/app/src/map/rendererDraw.ts:1164` and a new map layer. Check distant cities and missing coverage.
* 60 min. Finish the key, hover, updating state and documentation. Follow `trainworld/docs/ui-map.md:329–338` and `trainworld/docs/ui-demand-views.md:55–76`.
* 60 min. Verify both saves, measure searches and peak bytes, test an edit during calculation and compare representative journeys. Orchestrator to time first colour and completion.

Read-only review completed. I inspected the packed network data and existing instruction counts. No files changed and no new simulation benchmarks run.

VERDICT: FAIL - redo simpler: search towards the pin from its nearby stops, retain one time per origin station, and use one shared destination set per stop tier.
