# Picking real networks on a map: design (2026-12-30)

Anita's ask, 12-30: a button in place of the dropdown, a small zoomable map to click regions on, Taipei or Taipei + Hsinchu
taken out of the built Taiwan network. Not a build plan. **Read** = from the code, **counted** = a script over the shipped
Taiwan build (`scratch/t8215c/fixed/tw_real.json`), **guess** = not measured. No game was run.

**Recommendation for 0.6: version B, in two landings. The map (A) lands first and can ship alone.**

## Did T-8215 turn this down?
Not on its merits. `T-8215-check.md` calls one whole-Taiwan entry "simplest" because it needs no picking window and no cut;
nobody had asked for either. `T-8215.md` section 6 already sketches a browser cut as the next step, with one open point:
train rates have to be settled again after a cut, and nobody has timed that. The preference no longer holds. The open point does.

## 1. The window
- Sandbox shows a button "Real world network". It opens a world map in a dialog: wheel or pinch zooms, drag pans.
- Regions with a network are coloured, picked ones stronger, the rest pale and not clickable. A click adds or removes one.
- Under the map: the picked regions by name (a hover alone fails on touch), "All of Taiwan", clear, done.
- Back on the sheet the button names the pick, and Start works as now.
- **Reuse (read):** `map/regionMap.ts` + `ui/RegionGoals.tsx`, the region goals map. It is a plain canvas with its own zoom,
  pan, outlines and hit test, needs no running game and no MapLibre map, and already sits in a dialog.
  `canvasGesture.ts` already has a `tap` handler. To do: colours passed in instead of goal shares, tap, starting view.
- **Not reusable as is:** the cities map (`map/cityPicks.ts`, `game/pickCities.ts`). It is drawn on the game's own map and
  lists cities built in the open game. Its name placement (`BoxGrid`) can be copied for labels.
- `realNetworks.json` rows need the list of regions each network covers. The builder writes it.
- Covered twice: today only Taipei and Kaohsiung (own networks, and in Taiwan). In A a click on them takes the city's own network,
  any other Taiwan region or "All of Taiwan" takes Taiwan. In B the country's network always wins, as she describes, and
  the two city entries go, after a check that the cut loses no line or station.
- Regions in different networks: until C, picking one replaces the pick.

## 2. The cut
**Rule: a line runs between its stops in the picked regions.** It ends at its last stop inside. A line left with one stop goes.
Keeping lines whole would bring in track and open regions the player didn't pick; dropping them would take away the main line.

Counted on Taiwan (53 lines, 507 stations, 10 regions with rail):

| Pick | stations | lines | whole | shortened | left out (one stop) | new line ends |
|---|---|---|---|---|---|---|
| Taipei | 209 | 31 | 18 | 13 | 1 | 5 |
| Taipei + Zhubei (holds Hsinchu) | 230 | 36 | 23 | 13 | 2 | 6 |
| Taipei + Kaohsiung (a gap) | 318 | 40, 3 split in two | 22 | 15 | 2 | 9 |
| the 8 western regions | 442 | 50 | 48 | 2 | 1 | 2 |

- All stations where any cut can fall: 52. So every possible new line end can be tried in advance.
- A gap splits some line in 807 of the 1,022 possible part picks, so the gap rule matters. Default: two lines, nothing between.
- **What the sim has (read):** taking a stop off a line lays a turnback at the new end (`toggle_stop`, `line_without`);
  `cycle_line` does it for a whole line, as the builder uses it; `delete_parts` removes many stations and tracks in one edit and
  reroutes. Deleting alone isn't enough: on built track it leaves a line that can't turn broken. So: shorten lines, lay turnbacks,
  then delete the rest.
- **Trains:** Taiwan's lines store a number of trains, not an interval. Uncut, a line a third as long would run about three times as often.
  The cut must keep the interval and work out the trains again, then settle rates.
- **Money and depots:** nothing to do. A new sandbox resets cash and ledgers, purchases aren't charged, and no depot is stored.
- **Names:** the names file matches lines by number and saved name, so names go on before the cut and a split line's second half copies them.
- **High speed stubs:** Taipei alone keeps eight high speed patterns of 2-4 stops. Pieces with the same stops become one line
  with their trains added up.
- **Where:** in the browser, on the downloaded file, before the game opens it, so the game still opens an ordinary save. The builder
  can't store every pick (1,023 for Taiwan at about 24 s each, about 7 hours, and far more for Japan), but it runs the same
  function over all 52 ends and names any with no room to turn, before shipping.
- **Seconds:** guess 2-10 s for Taiwan on top of opening. Measure this first; if it is over about 15 s, fall back to A2.

## 3. Joining networks
Not possible today. The nearest thing is "copy selection into another save" (`wasm/copy.rs`). It gives fresh ids, but everything arrives as
blueprint, flat crossings replace the real bridges, and it retries up to 32 times. Its core (`place_ids`) is a start.
- **Ids:** solved by the copy code. **Names:** two lines called "1" are fine to keep; the copy code's "1b" must be off.
- **Running side is one setting per game.** Paris keeps left, Madrid right. One network would have to be mirrored, turnbacks included.
  This is the hardest part. A first version can allow only networks on the same side.
- **Same track or lines in both:** small. City networks stop at their region's edge (+1 km), so neighbours share a few stations,
  and a line across the border is two pieces that don't connect.
- Saved rates don't survive a join, so it settles in full.

## 4. Size
| Game | lines | stations | time to trip figures |
|---|---|---|---|
| Taiwan | 53 | 507 | first picture 8.5 s, all figures 58 s (12-30, 1 core, busy machine) |
| Taipei alone | 18 | 253 | 31 s (November) |
| Osaka | 160 | 1,567 | 142 s (November) |
| Tokyo + Osaka (C) | about 290 | about 3,500 | guess 4-6 min |
| biggest player save | 336 | 5,855 | 7-12 min |

A cut only makes a game smaller than Taiwan. A join has no set limit; memory and the wait run out first. Warn, don't refuse.

## 5. Versions (Astra minutes; medians: UI 7, app 11, sim 18; T-8215's landings took 18-29, T-8248's 34 and 76)
- **A. The map picks one network.** One landing, 25-35 min. Low risk. Leaves out: parts of Taiwan.
- **A2. The rest of Taiwan is there but inactive.** A plus 15-20 min, using today's inactive cities. A line that touches an inactive
  region doesn't run, so Taipei runs 18 of 31 lines, without the Hsinchu - Keelung local or high speed. Fallback only.
- **B. A plus the cut.** Two more pieces: sim and builder check 50-70 min, app 20-30 min. Medium risk: new ends without room to turn, and
  the unmeasured seconds. Japan (T-8425) then needs no new window.
- **C. Several networks in one game.** After B, 90-150 min in two landings, same running side only. High risk. Most of T-750 (adding a
  network to a running game) would come with it.

Nothing in A or B is redone later: C only lifts "one network at a time", using the same window and the same region lists.
