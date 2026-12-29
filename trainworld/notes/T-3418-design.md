## For Anita

**What the player sees**

Add a clock button at the upper left, below the station ridership buttons. It opens two choices, **Travel time from here** and **Time to a stop**.

**Travel time from here**

Click anywhere to put down a pin. The map colours in as the game works out how long it takes to get everywhere from that point. Click again to move the pin.

Include the walk to the station, waiting, riding, changing and the walk at the other end. Include walking the whole way for nearby places. Leave out driving the whole way so the player can see what their network achieves.

Use the daytime service, with an average wait. A full train making someone wait longer is left out.

The key runs from pale yellow through green and blue to deep purple, with marks at 15, 30, 45, 60, 90 and 120 minutes. Beyond two hours the purple gets darker.

Hover over a place to see “38 minutes from here, including 9 minutes walking.” Hover over somewhere unreachable to see “No route from here.”

**Time to a stop**

Choose **Train**, **Train and tram**, or **Train, tram and bus**. No pin needed.

Everywhere gets the time to reach the quickest stop of those kinds. A bus to a railway station counts, as does walking or driving there. The clock stops on arrival, before waiting for the service the player picked.

Use the same colours with marks at 5, 10, 15, 20, 30 and 45 minutes.

Hover to see “12 minutes to Central by bus” or “6 minutes to Riverside by car.”

**Both views**

Keep the lines, stations and place names visible over the colour. Hide the demand bubbles until the player closes the view.

Zoom out over several cities and keep the same key. A fast railway should leave a patch of green around a distant station even when the countryside between the cities is purple.

Use a finer picture close up and a coarser one farther out. Keep small areas around stations visible. Leave water clear, unreachable land grey, and places without enough map data uncoloured.

The approximation is that nearby places share a time. Close up, use the game's existing small areas. Farther out, colour larger squares, keeping the quickest reachable part of each. That makes small pockets of good service look a little larger.

**Two ways to build it**

The typical save has 6 cities and 50 lines. The big one has 103 cities and 336 lines. The networks measured for passenger calculations have 663 and 5,855 stations respectively.

| | Work out one picture when asked | Keep every station's time to every other station |
|---|---|---|
| Building work, my estimate | 10 to 13 hours | 13 to 17 hours |
| Searches for a complete first picture | Up to 663 or 5,855 | Up to 663 or 5,855 |
| Extra station times kept, typical | 2.7 KB | 1.76 MB |
| Extra station times kept, big | 23 KB | 137 MB |
| First picture, typical | About 0.13 seconds of searching | About 0.13 seconds of searching |
| First picture, big | About 15 seconds of searching | About 15 seconds of searching |
| Moving the pin | Search again | No new route searches |
| After changing service | Refresh the open picture | Rebuild the table before using it again |

These are estimates of the searching alone, using the game's measured work and the speed of a free processor core. I am unsure how close they will be. Drawing, finding nearby stops and waiting for a busy worker come on top. The memory figures cover the retained times alone.

On a measured edit, the passenger figures took another 11.8 seconds on the typical save and 132 seconds on the big one. Neither design needs to hold the map still for that.

**I recommend working out one picture when asked.** Start with the visible destinations, show the finished parts as they arrive and do nothing while the view is closed. After an edit, keep the old colours with “Updating travel times” until their replacements arrive.

For time to a stop, work out all three choices together. Switching between them then needs no more route searches.

**Questions for you**

Do you want the player's time to a stop view built alongside yours?

Should driving be included by default in that view? I would include it, with a switch to leave it out so players can see where a bus would help.

--- for the orchestrator

**Simplicity review**

One existing reverse search per destination, one running minimum per required answer. No saved accessibility data, inferred stop kinds, new routing algorithm or repair after edits.

The direction matters. Reversing a journey from the pin gives the wrong answer on one way services. `trainworld/docs/demand-kernel.md:105–114`.

Trip Explorer dispatches local and regional queries in `trainworld/app/src/workers/demandWorkerQuery.ts:349–376`. Local searches are in `trainworld/sim/src/demand/trip.rs:700–718`, regional in `trainworld/sim/src/demand/intercity/market_trip.rs:257–270`.

Reuse `DestSearch` exactly as the demand worker does in `trainworld/sim/src/demand/intercity/pass.rs:46–65`. Stream destinations without retaining their strategies.

Reuse the real minute calculation and initial platform walk in `trainworld/sim/src/demand/kernel/search.rs:833–859,905–921`. The existing quickest pair calculation is `trainworld/sim/src/demand/trip.rs:107–119`. Generalised cost is unsuitable for the legend.

For the pin, minimise origin access plus each destination column, then add destination walks. For stop access, minimise each column into its qualifying tiers, including zero at the destination, then combine with walk and drive access.

Read stored service kinds and frequency from `trainworld/sim/src/demand/network.rs:38–48,122,154–159`. Count served stops only, including reverse platforms. Waypoints are never destinations.

Use whole network clusters, not only the focused city's subset. `trainworld/app/src/workers/demandWorkerPlan.ts:118–140`. Keep the pin fixed in world coordinates.

**Cost evidence**

`trainworld/checks/player-saves.json:2–12` and `trainworld/notes/T-7842.md:44–60,68–77` distinguish saved counts from the measured demand networks.

`artifacts/trainworld/scratch/t7842/count-fig-tree3-typical.json:40` and `artifacts/trainworld/scratch/t7842/count-fig-tree3-big.json:40` give 15.60 and 1,765.49 billion instructions inside the search routine.

Divide by 15 period rounds and 8 billion instructions per second from `artifacts/trainworld/scratch/t7842/count-figures.mjs:44–48` and `trainworld/notes/T-7777-plan.md:8`. This is a proxy, not a measured map pass. Search repetition and destination coverage differ.

Memory above uses four bytes per time. Three tier minima take 8 KB and 70 KB, before winning stop references, scratch space and drawing. The existing compressed representation could halve the full table.

Edit timings are from `trainworld/notes/T-7944.md:5–14`. The existing query queue can still delay colours. Independent scheduling is on the edge until measured because a separate worker could duplicate expensive network data.

**Suggested landings**

* 75 min. Extract the shared real minute column in `trainworld/sim/src/demand/kernel/search.rs:833–859`. Preserve existing results.
* 75 min. Add the pin reducer in a new `trainworld/sim/src/demand/travel_time.rs`. Check directed services against Trip Explorer.
* 75 min. Add the three stop minima there. Check mixed stations, inactive lines and transfers.
* 90 min. Share access calculations from `trainworld/sim/src/demand/kernel/access.rs:87–145,212–255` and `trainworld/sim/src/demand/kernel/subzones.rs:236–295`. Preserve water crossings and bus corridors.
* 75 min. Add versioned, interruptible requests through `trainworld/app/src/workers/demandProtocol.ts:676–680` and `trainworld/app/src/workers/demandWorkerQuery.ts:154,469–499`.
* 75 min. Connect cluster results, replacement and cancellation through `trainworld/app/src/workers/demandQueries.ts:1085` and `trainworld/app/src/workers/demandClient.ts:771`.
* 75 min. Add the controls and pin interaction in `trainworld/app/src/ui/DemandSelector.tsx:27–45` and `trainworld/app/src/map/tools.ts:607–625`.
* 90 min. Draw the visible colour grid beneath the network in `trainworld/app/src/map/rendererDraw.ts:1164` and a new map layer. Check distant cities and missing coverage.
* 75 min. Finish the key, hover, updating state and documentation. Follow `trainworld/docs/ui-map.md:329–338` and `trainworld/docs/ui-demand-views.md:55–76`.
* 60 min. Verify both saves, count searches and peak bytes, test an edit during calculation and compare representative journeys. Orchestrator to time first colour and completion.

Scope and approval come from `trainworld/TASKS.md:253–255` and `trainworld/CLAUDE.md:22–28`. No files changed or benchmarks run.

VERDICT: PASS
