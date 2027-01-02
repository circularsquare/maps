# T-8735: the window for downloading places, in pictures

Design for landings 7 to 9 of `T-3853-plan.md`. Nothing is built. Waits for Anita's yes. Sizes are from `T-8736-plan.md`.
Pictures: `C:\Users\anita\projects\maps\artifacts\trainworld\review\`. Sources (mock page, scripts): `artifacts/trainworld/scratch/placeswindow/`.

## What each picture shows

| Picture | Shows | How real |
|---|---|---|
| `T-8735-1-picking.png` | Two places picked, with sizes, satellite tick, free disk space; below, a search with nothing downloaded | Mock page using the game's own window, search box, region map and css |
| `T-8735-2-downloading.png` | One downloading, one waiting, one done; below, the same after the internet went away | Same |
| `T-8735-3-downloaded.png` | Places on the computer, two with an update; below, removing Japan | Same |
| `T-8735-4-edge.png` | Singapore offline, building into Johor Bahru, versions A (pick) and B | v0.6 itself; the darker shade, the red messages and B's pointer are drawn on top |
| `T-8735-5-opening.png` | The button on the start menu and on New game | v0.6 itself, button added; the save card's memory line hidden |
| `T-8735-sheet.png` | All five stacked | |

## Decisions

- **Named "Offline play"**, button and window. "Places" or "Download places" could make players think they must download before playing.
- **Same layout as the Real world network window**: list left, map right, Done top right. Pink = picked or downloading, teal = on the computer.
- **One main button**: Download, or Update when there is newer data. × drops a pick or cancels a download; the bin removes a place.
- **One Update for all places.** Trip data changes with every release and must all come from one copy, so updating one place alone can't work.
- **Downloads carry on** with the window closed, and by themselves when the internet is back. No retry button. Losing the internet stops
  every download at once, so a running one and a stopped one are never side by side.
- **Removing asks under the row**, as saved games do, and mentions saved games that need the place.
- **The button sits on both screens**, because a first visit opens on New game and never sees the start menu.

## The edge: what really happens offline

- Trips to neighbour zones work: their trip data comes with the download. Long trips between two downloaded cities work too, since those
  tables ship in the app. No station can be built in a city that isn't downloaded.
- The neighbours' street map does not come, except map tiles that touch the zone. Tried with only Singapore's tiles: Johor Bahru shows in
  full at zoom 10.6, and at 12.4 the map goes blank along a straight tile edge. So the visible edge is square and moves with zoom.
- With only those tiles, **Construct built 11 km of track into Johor Bahru**. Near the edge it works, farther out it fails with
  "The roads here did not load. Try again." (seen in the T-8736 trial). Landing 8 needs its own check by zone; missing map isn't enough.
- **Both versions**: everything outside the downloaded places gets the darker shade used for countries not shown yet, following the zone
  outline, and stays shaded when it is the city in focus. A missing tile falls back to the coarser map, never blank.
- **Version A, pick**: blueprints can be drawn anywhere, and only Construct is refused. A plan survives until the place is downloaded.
- **Version B**: drawing stops at the edge. Found out sooner, but it adds a refusal to goals Track 4 and Track 9 in `GOALS.md`, which list
  the only cases where a drawn track or placed station is refused. Those are Anita's.

## Open

- **"All of" a country can leave gaps.** Zones cover about 24% of Canada's land and 16% of Australia's (66% India, 77% Brazil; about all of
  the US, Japan, France and the UK). Between cities there would be no map. Landing 5 has to add the land between, or the sizes are wrong.
- Track between two separately downloaded cities can't be constructed offline, by the same rule.
- What plays offline between a game update and pressing Update: landing 9.
- A saved game that needs places you don't have: landing 8, not drawn.
- Not enough disk: free space turns red and Download is off. Not drawn.
- New game while offline: cities not downloaded are greyed, hover "Not downloaded". Not drawn.
- The bus tool wrongly says "Too far from a road" where the map is missing. Same check as above should cover it.
- London's game data size is a guess. The Update size adds New York's 15 MB and about 39 MB worked out for Japan.

## Strings

New: Offline play · Find a city or country · 41 regions · Include satellite images · 196 MB more · Free disk space · Download 361 MB ·
Download · 84/205 MB · Waiting · Waiting for internet · Update available · Update 54 MB · Remove ·
Remove Japan? One saved game needs it for offline play. · Johor Bahru isn't downloaded. · Not downloaded

Reused: All of United States (`newGame.realWhole`) · About 2 min left (`loadBar.minutes`) · Keep (`startMenu.keepIt`) · Done (`toolNotes.done`)

Neon text check done: 21 rows, one changed (to "Update available"). It had a mild doubt that "Offline play" could read as a mode switch
on New game, hence the download icon.
