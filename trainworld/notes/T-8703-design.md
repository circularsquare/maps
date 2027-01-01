# T-8703: station dots hide by how crowded the stations are (design)

**Replaced by `T-8703-plan.md`** (01-01), which adds the hubs and has the final counts. Kept for how the crowding rule was chosen.

2027-01-01. From reading the code and a script over two saves; nothing built, no game opened for it. Anita, 01-01: 0.6 losing dots is intentional, "but this is not really a good effect of it. it was so that we
dont show so many station dots in station crowded areas. we should maybe make it density sensitive."
Picture (straight lines between stops, drawn by the script): `C:\Users\anita\projects\maps\artifacts\trainworld\review\dots-by-crowding-vienna.png`. Top: T-8701. Bottom: this.

## The rule
1. Each station gets one number, its **hide zoom**: the zoom at which its 8th nearest station is 28 px away. Closer than that on the screen, the dot goes. Held between 9 and 12.8.
2. It is averaged once with its 8 nearest of the same kind, so an area goes together.
3. Train stations count only train stations; tram stops count both. So trams thin out first, and a tram network doesn't hide the metro's dots.
4. Stations within 200 m of each other count as one neighbor. Stations of one interchange and one kind share one hide zoom (the average), so they go together. The script doesn't do this last part.
5. The dot fades in over 0.15 zoom above its hide zoom. From zoom 13 every dot shows, below 9 none, as now.

**No flicker:** the number doesn't depend on the zoom, so each dot changes once on the way out. **Patchy:** a line that runs through the center loses its dots there and keeps them outside. That is what she asked for, and it
is the one thing to judge on the picture. More rounds of averaging made fewer breaks but took dots off lines with room: at 5 rounds 64 of Vienna's 219 train stations went more than 0.3 zoom sooner, at 1 round 6.

## With the size rule (T-8392, T-8701)
On top of it, with the size rule made simpler. A dot shows as the lower of the two:
- **Size:** one test for all dots, on the radius of a train station with several lines. At 85% size and over it hides nothing from zoom 9; at 70% all go below 9.3, at 50% below 10.2. Trams must use it too: with T-8701's
  own tram test, every tram stop would still go below zoom 10, crowded or not.
- **Crowding:** the Station size slider moves the hide zoom by log2 of the size: one zoom sooner at 50%, one later at 200%. So a smaller size still hides dots sooner, her ask of 12-29.

## Which dots show, Station size 100%
| Save | Zoom | Now: train, tram | T-8701: train, tram | This: train, tram | Lines that switch more than twice, now / this |
|---|---|---|---|---|---|
| Poland, 930 train, 111 tram | 9.07 | 233, 0 | 930, 0 | 930, 27 | 13 / 0 |
| | 9.5 | 930, 40 | 930, 0 | 930, 66 | 3 / 0 |
| | 10 | 930, 40 | 930, 0 | 930, 94 | 3 / 0 |
| Vienna, 219 train, 529 tram | 9.5 | 219, 138 | 219, 0 | 112, 17 | 17 / 0 |
| | 10 | 219, 138 | 219, 0 | 176, 51 | 17 / 0 |
| | 11 | 219, 529 | 219, 529 | 219, 305 | 0 / 5 |

"Switch": along the line the dots go from shown to hidden or back. T-8701 never switches. Tram here means a tram line stops there; the game goes by the station's own flag, so counts can differ a little.
8 neighbors and 28 px are picked by eye from six settings; the px is the one to turn if she wants more or fewer dots.

## What stays
- A selected or hovered station, and the stops of a selected or edited line, always show (`keptStations`).
- Clicks: a dot can be clicked from half shown, in the map, the delete tool and the move plan. All three ask one function, which now takes the station's hide zoom.
- A connector fades with its less visible end. Names, platforms (zoom 14), ferries and bus stops don't change. Hidden lines' stations still count, so hiding a line moves no other dot.

## Cost
- Per frame: two numbers sent, and one subtraction per dot where there is a table lookup now.
- The calculation: only when a station is added, removed, moved or changes kind, in idle time, with the old numbers until then (a new station shows). A plain script took 0.3 s for 10,472 stations (Vienna 14 times), too long for
  one go, so do it in slices or in a worker. Tighter code should be faster; not measured.
- Building beside a crowded area can fade neighbors by a little, only below zoom 13.

## Files
- `app/src/map/dotCrowding.ts` (new, about 60 lines): the hide zooms, with a test of its own.
- `app/src/map/stationGeometry.ts`: `dotFades` becomes one size fade, `dotRank` goes, `dotPickable` takes the hide zoom.
- `app/src/map/rendererDraw.ts#syncSelection`: no new buffer. `a_sel` is 0 for a plain station; it carries -(hide zoom - 9) / 10 there instead (0 to -0.38; hidden stays -1). `a_bflag.y` carries the higher hide zoom of the two ends in steps
  of 1/64 where the rank is now, 255 for always shown. Both already go through the culling copies.
- `app/src/map/rendererShaders.ts` (STATION_VS, BRIDGE_VS), `renderer.ts` (uniform lists, when to work it out), `rendererSelect.ts#dotShown`, `movePlan.ts#movePlanStationAt` (by station id).
- Tests: the cutoff table in `stationWidth.test.ts` (expected results change), `checks/station-geometry.mjs`. Docs: `docs/ui-map.md` Dots, `docs/ui-panels.md` Station size.
- About +90 lines, -15. After T-8701 has landed: same lines.
- Before landing: game pictures of Vienna at 9.5, 10 and 11, Poland at 9.07, and one slow zoom out on video or in steps of 0.1.

Scripts: `artifacts/trainworld/scratch/t8679/` (`st.mjs`, `dots.py`, `dots2.py 8 28 1`, `dotpic0.py`, `knn.mjs`).
