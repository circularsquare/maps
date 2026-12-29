## A game about connecting cities

When starting a new game, you can choose to build only the railway between cities. Every city already takes care of getting people around town.

You could start with a fast train between Tokyo and Osaka. Do you stop at Nagoya, run a second express, or build a cheaper route inland? Would a second station in Osaka bring enough new passengers to pay for itself?

**The city gets people to your trains.** People can walk or take local transport to a station within 15 km. The farther they have to go, the less attractive your train becomes. The same applies at the other end.

You never have to build, pay for or schedule that local transport. It carries people to and from your stations. It cannot carry them between your trains.

You still choose stations, track, trains, fares and frequency. You still compete with driving and flying.

Keep today's long trips, including holidays, international travel and weekend tourism. Leave out commuting, shopping, school and other everyday trips, even when they cross a city boundary.

Keep today's gradual start for long trips between 25 and 50 km. A sufficiently long journey within a large metropolitan area still counts.

The fun is deciding **which cities deserve a direct train, which should become hubs, and when speed matters more than another stop.**

## Three ways to do it

**Leave the game as it is.**

People already get rides to and from lone intercity stations within 15 km. You can already play by building only long lines.

No work, no extra storage, no change in speed. The drawback is that local passengers still fill your trains and influence which lines make money.

**Offer a game with long trips only.**

Keep today's way of reaching stations. Treat the ride as the city's local transport. Remove the other kinds of passengers from this game.

I estimate three pieces of development work. One saved choice, no new city data and no additional routes to calculate.

On a measured Japanese network with 709 lines, long trips accounted for 54,206 of 113,665 regional rail journeys in one daytime period. The other 59,459 were commuters. Local journeys were additional.

That is a substantial change in what earns money. I don't know yet whether the starting budget and fares make a satisfying game.

It should require less calculation, but don't count on a dramatic speedup. On that Japanese network, regional travel already took about 75 to 80% of each round of calculating crowding.

**Give every city actual local lines.**

Players could see local trains and buses bringing passengers to their stations.

This also means creating, storing and running a local network everywhere, deciding its frequency and keeping it useful as players build stations.

A measured New York network alone had 109 rail lines and 22.5 million boardings a day. I have no reliable worldwide storage or development estimate. This is the most expensive and riskiest choice.

## My recommendation

**Build the second option if you want a different economic game.** The existing ride to a station is enough of a feeder. A second system for local transport would add little to the decisions the player makes.

Keep the ordinary game unchanged. Choose the kind of passengers once when starting a game, independently of whether money is limited. Existing saves stay ordinary.

If the aim is simply to let people build intercity rail without first building a metro, I would **build nothing**. The game already does that.

## Questions for Anita

Should this be a game about long journeys alone, or should people commuting between neighbouring towns also fill the trains?

Should players be free to build short connecting lines if they help long journeys, or do you want to forbid short lines altogether? I would allow them.

Would you want this available with limited money from the start, knowing that removing commuters could make the first railway much harder to afford?

--- for the orchestrator

**Simplicity verdict:** PASS for reusing access and selecting demand once. No station ownership by city, inferred line classification, generated feeders or repair after edits.

* Brief: `trainworld/TASKS.md:146–147`. The quoted original is absent from current `trainworld/TODO.md:1–34`. No separate task note is named or found.
* Existing feeder: `trainworld/sim/src/demand/intercity/setup.rs:422–425`, `trainworld/sim/src/demand/kernel.rs:417–418`, `trainworld/docs/regional.md:337–360`. Both ends already have rides. The 15 km limit is from grouped sites, not individual doors.
* Honest approximation: existing rides include parking and drop-off costs. They are not simulated municipal transit. `trainworld/docs/regional.md:343–350`. Keep the cost rule initially and describe it honestly.
* Station choice already retains eight candidates per zone end. `trainworld/sim/src/demand/intercity/api.rs:193–198`. Land restrictions remain. `trainworld/docs/regional.md:137–149`.
* Demand contract: `trainworld/SPEC.md:101–109,198–215`, `trainworld/sim/src/demand/intercity.rs:163–165`, `trainworld/wiki/read/between-cities.md:7–15,29–31`. Select existing long travel, including within-zone pairs. No new distance or city test.
* Japan figures are historical native measurements at free flow, not predicted results for this mode. `trainworld/notes/T-1650.md:1–5,12–18,35–42`. New York figures: `trainworld/notes/archive/t1500-1999/T-1880.md:23–34`.
* Measured source sizes below are current file lengths, not estimated patch sizes.
* Landing one: persist one independent demand choice. `trainworld/app/src/workers/saveFile.ts:418–424` (1,859 lines). Ordinary by absence. Preserve normal and sandbox money rules. No duplicated model or pack.
* Landing two: omit local passenger calculations and exclude crossing commutes and outings at composition, including corridor totals and inspection. `trainworld/sim/src/demand/intercity/build.rs:538–569`, `trainworld/sim/src/demand/intercity/market.rs:581–593` (876 lines), `trainworld/sim/src/demand/intercity.rs:258–277` (1,255 lines).
* Keep shared geography, access, routing, crowding and market loading. `trainworld/app/src/workers/demandClientPacks.ts:84–85` (1,449 lines). Do not assume local data packs can all be removed.
* Landing three: expose the choice and consistent passenger views. `trainworld/app/src/ui/NewGame.tsx:140–163,195–213` (275 lines). Verify fares, loads, trip explanations and save round trips.
* Blocker: the browser preference and memory recovery can disable all regional demand, leaving this game empty. `trainworld/app/src/game/ui.ts:397–413`, `trainworld/docs/ui-panels.md:778–786`. Require regional calculation for this choice and explain when loading cannot support it.
* Product blocker: Anita's demand and economy decisions. Technical uncertainty: actual speed, memory and viability of a first paid line. No measured mode results exist in this review.
* Acceptance: ordinary saves unchanged, no excluded journeys in counts or loads, one station at either end can attract riders, and a priced two-city service can be assessed before release.
* Read only. No files changed. No benchmarks or game checks run.
