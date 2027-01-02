# T-8735: the "Offline play" window, in pictures, and building past the edge

Design for landings 7 to 9 of `T-3853-plan.md`. Nothing is built. Anita likes the pictures; the name "Offline play" stays. Sizes: `T-8736-plan.md`.
Pictures: `C:\Users\anita\projects\maps\artifacts\trainworld\review\T-8735-1-picking.png`, `-2-downloading`, `-3-downloaded`, `-4-edge`, `-5-opening`,
`-sheet` (all five). 1 to 3 are a mock page on the game's own window parts and css; 4 and 5 are v0.6 with shade, red messages and button drawn on.
Sources: `artifacts/trainworld/scratch/placeswindow/`.
## Decisions on the window
- **Layout** as the Real world network window: list left, map right, Done top right. Pink = picked or downloading, teal = on the computer.
- **One main button**: Download, or Update for all places at once, since trip data must all come from one release. × drops a pick, the bin removes.
- **Downloads carry on** with the window closed, and by themselves when the internet is back. Removing asks under the row.
- **The button sits on the start menu and on New game**, because a first visit opens on New game.

## The edge: her answer
> "um, so an issue maybe with drawing track into nondownloaded zones is that im concerned it might refuse? but if theres nothing that like would refuse
> placement upon downloading the zone, its fine to be able to draw track into undownloaded zones and stop at contsruct yeah. or just not construct
> anything that has part in a undownloaded zone. and construct the rest, that does seem ideal."

Version A: draw anywhere, and Construct builds everything except what has a part in a zone that isn't downloaded.

### 1. Can a blueprint be refused after the download? Yes, for water only [all read in the code, not run]
What is known while drawing: zones within 4.5 km of a downloaded one come whole, water included (Johor Bahru does). Farther out there is only
`world.water`: sea and large lakes in cells of about 1.8 km. Rivers and small lakes count as land (`withMasks` works the edit out without the mask).

| Refusal | Asked while drawing without data? | At Construct after the download |
|---|---|---|
| Ground track over 100 m of water (`GroundOverWater`) | Against the coarse map; a river is taken as land | **Refused** |
| Ground station in water (`StationGroundOverWater`); viaduct or cut and cover over 30 km of it (`WaterTooLong`, very rare) | Same | **Refused** |
| No room for a bridge ramp | Only for water it knows | Not asked at Construct |
| Slopes, hills, roads under track | Not asked; they only set the price | Price only |
| Street tram | No street to follow; at most drawn as ordinary tram track | As track, above |
| Bus line, ferry, port | Refused while drawing where the map is missing | Nothing new |
| Buildings, depth of water | No rule uses them | Nothing new |
| Curves, ramps, crossings, platforms, room | Yes, needs no map | Same answer |

Why: Construct checks each piece again, and a fault a blueprint already had still counts once the piece is built (`same_fault`, `world/reroute.rs`).
**Smallest rule: water refuses track and stations when they are drawn or changed, never at Construct.** Construct says it is
Construct, and the check drops these three faults (`T-8773-plan.md`). A change in `same_fault` alone, as this note said first, would still refuse a built piece
that was dragged and waits to be constructed. No marker to save: drawing and dragging refuse known water, so only water learned later gets through.
It is priced as over water. The player sees flat track across a river, and can raise it. R120's wording changes to "refused when drawn".
Shipping all water in the app instead is too big: 325 MB zipped for 4,953 zones [measured].

### 2. Construct only part
Today Construct is all or nothing: too little money or one refused piece and nothing is built. It leaves out only disabled pieces, and those joined to a
disabled move. Landing 8 treats "not downloaded" as disabled, decided by place (`construct_ops_with_plan`), for every Construct button:

- **Track**: a piece (joint to joint) with any part outside is left out whole. What is built ends at the joint.
- **Station**: left out if any of its platform is outside, or if none of its track is built or being built. A station at the last joint is built.
- **A pending move** waits whole if any of it is outside. **A bus or ferry line** is one piece: any part outside, and it waits.
- **Train line** with a stop or track left out: stays planned with no trains until the rest is built, as a partly built line does today.
- **Price**: left-out pieces aren't in the total, as with disabled ones. Too little money for the rest still builds nothing.
- **Message**: some built: "Constructed for $303M. Johor Bahru isn't downloaded, so the blueprint there stays." Nothing built: "Johor Bahru isn't downloaded."

### Also for landing 8
- Decide by zone outline, never by missing map: with only Singapore's map pieces v0.6 constructed 11 km into Johor Bahru [seen].
  A place is there if its nearest zone within 40 km is downloaded; zones have gaps between them (Canada's cover 24% of its land).
- Construct waits for the water of every zone whose **box** is within 2 km, so a far zone with a big box could block it inside a downloaded place. Skip those.
- A missing mask is asked for again, after a second, at every preview. The app must answer "not downloaded" at once, or drawing there lags.
- Near coasts out there the coarse map can call land sea, so a ground station can be refused while drawing. One level up works.
- Outside gets the darker shade of countries not shown yet, by zone outline, also when in focus. A missing tile shows the coarser map, never blank.

## Open
- "All of" Canada or Australia leaves map gaps: zones cover about 24% and 16% of the land. Landing 5.
- Bus tool says "Too far from a road" where the map is missing. Saves that need places, a full disk, New game offline: not drawn.

## Strings
New: Offline play · Find a city or country · 41 regions · Include satellite images · 196 MB more · Free disk space · Download 361 MB · Download ·
84/205 MB · Waiting · Waiting for internet · Update available · Update 54 MB · Remove · Remove Japan? One saved game needs it for offline play. ·
Johor Bahru isn't downloaded. · Not downloaded. Newest, no Neon check yet: Johor Bahru isn't downloaded, so the blueprint there stays.
Reused: All of United States (`newGame.realWhole`) · About 2 min left (`loadBar.minutes`) · Keep (`startMenu.keepIt`) · Done (`toolNotes.done`) ·
Constructed for $303M. (`lineActions.constructed`)
