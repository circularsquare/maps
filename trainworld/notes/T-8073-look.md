# T-8073: a look at the 23 trial cities in the game (12-28)

Nothing changed or shipped. Saves: the newest trial builds (`scratch/t8073/realnet`, Sydney and Chicago `scratch/t8102/out/build2`), copied to
`artifacts/trainworld/scratch/t8073look/saves/`. No copy had `lineEnds` to pop; Sydney's and Chicago's were given the world stamp `ship` would give.
Pictures, light theme: `artifacts/trainworld/scratch/t8073/look/<id>-all.png` and `<id>-center.png`.

All 23 open, every line runs, no banners. "Real" colours, opening state and metro sides below are from the agent's own knowledge, not looked up:
check them before acting. Water crossings were judged at two zooms only; one missing bridge would not show.

## Common to many

- Each service pattern is its own line, so one name is listed several times; some pairs are identical (same ends, same stop count):
  mum Uran, nin 6, kua 7, wdc Silver, rio VLT 2, bue C and LBN, lis 28E, sydney T8.
- A route with no line name shows a train number or map-data id (ben, rom, riy), or a `→` route name (lis, rio).
- Airport shuttles, a zoo railway and two-station stubs of long-distance trains are lines.
- Commuter lines with no colour in the map data get one colour per pattern (jak, rom, mum H) or one for all (bue).
- One side per save, trams included. rom, lis, bru and sto were built left by their country (bue too, rightly).

## Table

Alerts are the game's Issues list at opening, clock stopped.

| City | Lines running | Alerts | Verdict | Why |
|---|---|---|---|---|
| bus | 6/6 | none | ready | |
| kao | 3/3 | none | ready | |
| kun | 7/7 | none | ready | |
| tas | 4/4 | none | ready | |
| ham | 25/25 | 1 near full | ready | regional trains end at the pack's edge |
| bar | 43/43 | 5 near full | ready | |
| ben | 8/8 | 1 crowding | small flaw | two suburban trains named 66585 and 66591; Pink line may not be open |
| nin | 10/10 | none | small flaw | line 6 listed twice |
| dua | 7/7 | none | small flaw | two airport shuttles with very long names |
| riy | 7/7 | none | small flaw | a university shuttle named r8857390; one station with no name |
| wdc | 20/20 | 1 near full | small flaw | Silver listed four times; one station with no name; airport train |
| mon | 12/12 | none | small flaw | a two-station Amtrak stub (Adirondack) |
| rio | 24/24 | 3 near full, 7 crowding | small flaw | the light rail's 1, 2 and 4 share names with metro lines |
| bue | 34/34 | 1 (kind not read) | small flaw | every commuter line the same light blue; a two-station university train |
| cic | 38/38 | 2 over capacity, 1 near full | small flaw | zoo railway and airport shuttle; the Loop's merges wait about 5 min |
| mum | 27/27 | none | not ready | metro line 1 green (real blue); line 4 drawn whole, I believe only part is open; suburban lines "C" x4 and two colours of H |
| kua | 14/14 | none | not ready | no KLIA Ekspres (the airport line is KLIA Transit twice); KTM line 1 orange (real blue); two shuttles with blank stations; a two-station ETS stub |
| jak | 17/17 | none | not ready | the Cikarang loop line is five colours (real one blue); Rangkasbitung purple (real green); check the metro (MRT) keeps left, the save keeps right |
| sto | 27/27 | 1 near full | not ready | the Blue line (10, 11) is drawn green, amber and brown; side to check (I believe metro and trams keep right) |
| syd | 22/22 | none | not ready | metro M1 ends at Sydenham: 10 stations opened after the map extract |
| rom | 47/47 | 2 near full | not ready | side to check (trams on the left); regional FL lines up to six colours each; two train numbers as names |
| lis | 28/28 | 1 near full | not ready | side to check (trams on the left) |
| bru | 38/38 | 2 near full | not ready | side to check (trams on the left); a two-stop piece of tram 81 |

Ready 6, small flaw 9, not ready 8. Each runs on the correct side except as said above.

## What each needs to ship

- Menu entry: an entry in `pipeline/realauto.json` with `"ship": true`, and `"left": true` where the metro keeps left (mum, ben, kua, syd, bue,
  and jak if confirmed); then `realauto.py ship`, which writes `realNetworks.json`, then world data.
- Side fix (rom, lis, bru, sto, jak): build again with the other side (`realside.py` handles only older save formats).
- Names in all languages: the new game sheet names a city through `tPlace`, as the start list does; which of the 23 lack a translation was not
  checked. Line and station names are the map data's (T-3836).
