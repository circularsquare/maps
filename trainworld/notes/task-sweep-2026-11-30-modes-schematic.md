# Task sweep: other modes, schematic layout, map look (agent p3-sweep, 2026-11-30)

Her call (11-30), after the edit-speed sweep: "ok lets do sweep". Rule applied: an open task says what the rest gives a
player, or it closes. Read the code, notes and archive each task names; no game runs, no code or data changes. Only
TASKS.md entries on these three lines changed, all through tasks.py.

## For Anita

- 45 tasks were open on these lines (P4 someday ones not counted). 37 are left: 8 closed, 5 of them old schematic
  follow-ups and 3 folded into the task that keeps their work.
- The 5 closed schematic tasks were measured on the layout before the rubber sheet (11-06). The stages they targeted
  (stage A, the city blocks) don't run any more, and the checks that measured them were retired 11-24.
- 24 of the 37 are the mode gear, monorail and cable cars, filed as 20 one-to-two-hour stages under 3 parents, plus
  maglev. That is 4 pieces of work, all designed with your 11-27 answers and waiting on solve speed and memory.
- Real schematic work left: busy hubs drawn clean and named (in the 11-12 New York shot Grand Central is a knot of pills
  with no name), bus routes in the layout (players ask), a finer grid for big rail-joined games, and two map-line stages
  from the track rework (T-4814, T-4816).
- Map look: 7 kept, all your ideas or player asks. The smallest is T-4850 (a size slider for station dots).

## The tasks

| id | title | verdict | why | what a player gets |
|---|---|---|---|---|
| T-2539 | Diagram rebuild moves more since T-2534 | closed | measured how far city stations moved past their block; the sheet layout has no blocks' stage (layout.ts runs it only without `o.sheet`), t2407 retired | nothing now |
| T-2425 | All Japan diagram has longer stretches | closed | the long stretches lay between blocks, set by the blocks' stage, gone since the sheet; t2289 retired | nothing now |
| T-2530 | Diagram B converges slower | closed | wrong-side pairs fixed by T-2293 (New York 33 to 2, Tokyo 22 to 2); the times were the old first layout's 30 B rounds from A; the sheet runs B as a short rebuild; sheet speed is T-2589 | done elsewhere |
| T-2259 | Separation can still fold a line | closed | with no pushes in A none of 40 layouts folded (notes/T-2255.md); the sheet layout runs no A; no fold reported since | likely nothing |
| T-2538 | Diagram routing loses crossings B kept | closed, too small | most crossings counted lost were a station drawn one early or late along the crossing line (notes/T-2534.md); old layout, check retired | a station one place off, rarely seen |
| T-2242 | Tokyo diagram close pairs | folded into T-2246 | the same lack of room at hubs | counted in T-2246 |
| T-2260 | Diagram hooks at four-way hubs | folded into T-2246 | hooks at the same hubs (Penn, Grand Central); its aim (moving A's pushes) went with the sheet | counted in T-2246 |
| T-2246 | Busy schematic hubs drawn clean and named (was: Room for names in the diagram layout) | kept, rewritten; **unsure it is still as bad**: second opinion | 11-12 shot on the sheet (artifacts/trainworld/schem2-after-nyc-game.png): Grand Central a knot of pills, unnamed; not looked at since T-2293 changed the separation | Grand Central, Penn, Times Sq and Shinjuku with no hooks or overlapping pills, named at the opening zoom |
| T-2529 | Parallel lines lose their direction in routing | kept unchanged; **unsure**, second opinion, I'd lean close | the routing still picks each piece's legs on its own, but the 62-70% figure is from the old layout and nobody has measured it on the sheet; no report | parallel lines (Manhattan's avenues) bending together, if it still shows |
| T-3947 | Schematic redraw that takes buses into account | kept | still true: buses are drawn over the rail layout, not laid out with it (T-3360); a player ask | bus-heavy games get a schematic that isn't spaghetti |
| T-3453 | Finer schematic grid near dense cities | kept, Goal added | T-3448 split far regions; one big rail-joined region (your North America save) still draws on the coarse grid | cities in a big rail-joined game drawn at the detail they get alone |
| T-4814 | Ribbons for every run's legs | kept, Goal added; T-4951 folded in | ready: T-4811 to T-4813 and T-3970 landed; legs only a return run or a pattern uses get no ribbon | lines sit side by side on every leg their trains use |
| T-4951 | Return run on by-track pieces from rows | folded into T-4814 | the last stroke reader of backTracks, which T-4814 removes; no save has such a piece | nothing alone |
| T-4816 | Trains at a loop terminal drawn straight off the platform | kept | still true (notes/T-4810.md); T-4811's runsOn flag it needed has landed | the train at a loop terminal stays on the curved platform |
| T-2201 | Maglev track kind | kept, Goal rewritten | your 11-03 note and 11-25 pad; nothing designed (research/late-game-spending.md C) | 500 km/h track so 400-1,000 km trips beat the plane |
| T-4334 | Choose which modes the construct panel shows | kept | designed 11-27; no `game/modes.ts` yet | new players see only the modes they want |
| T-4479 to T-4482 | The gear's 4 stages (G1-G4) | kept | parts of T-4334 (notes/T-4334.md section 4) | as T-4334 |
| T-4335 | Monorail as a mode | kept, Goal rewritten; Context says nudging landed (T-3742) | designed 11-27; players ask | monorail: own track ground to +3, 80 km/h, 30 m curves |
| T-4483 to T-4490 | Monorail's 8 stages (M1-M8) | kept | parts of T-4335 | as T-4335 |
| T-4336 | Cable cars | kept, Goal rewritten | designed 11-27 | cable car lines: straight spans, cabins of 10 every 12 s or more |
| T-4491 to T-4498 | Cable cars' 8 stages (C1-C8) | kept | parts of T-4336 | as T-4336 |
| T-4850 | Size slider for the station dots | kept | still true: Station circles' Size scales only the ridership circles; a player ask | bigger or smaller station dots |
| T-4328 | OpenFreeMap through our own address as a last route | kept, waiting; **second opinion** on when to close | no blocked-player report found since 0.4.6.1 (11-25); 0.4.7 and 0.4.7.1 out since | roads and water for players whose blocker refuses OpenFreeMap |
| T-3654 | Draw on the map for planning | kept, Goal rewritten | Discord ask, your "not high prio" | a hideable layer to sketch plans |
| T-3456 | Detailed crowding panel | kept, Context and Goal rewritten | the line panel's Traffic view already draws stops by load with a hover per stretch (T-1272); a click on a crowding mark opens nothing | a load panel from the crowding mark, weekdays and weekends |
| T-3417 | Pixel-art city map style | kept, Goal rewritten | your TODO idea, no player ask | an optional pixel-art map look |
| T-3418 | Isochrone map mode | kept, Goal rewritten | your TODO and a player's ask | travel time from a point, or to the nearest stop by tier |
| T-1776 | Train sounds when zoomed in | kept | station sounds exist (stationSound.ts), no train pass-by sound | soft pass-by and pull-away sounds close in |

Not swept: the P4 someday tasks on these lines (T-2292, T-2141, T-651, T-678, T-803, T-166, T-3858), which don't count as
open.

## For the orchestrator

- Priorities I'd move (hers to set): T-2201 maglev P3 to P4 (it follows about 26 hours of monorail and cable car stages
  and has no design); T-3417 pixel art P3 to P4 (an idea, no player ask); T-4850 P3 to P2 if a small player ask should go
  first (a slider beside Station circles' Size).
- Lines: T-4814 and T-4816 draw lines and trains on the map, not the schematic; track-rework fits them better. T-2201 fits
  track-speed, whose LINES.md text already names maglev.
- LINES.md: schematic-layout's text ("crossings and parallel lines lost, stations on the wrong side") now names work
  that is closed; "busy hubs, buses in the layout, big maps" would say what is left.
- If the board should be shorter: the 20 mode stages could fold into their 3 parents, the stage list kept in
  notes/T-4334.md section 4. I left them, since each lands on its own and T-4479 to T-4498 chain by {after:}.
- T-4479's {after:solve speed, memory and nudging}: nudging landed 11-27 (T-3742); the phrase could drop it.

Advisor: not called (bookkeeping, no design decision). Benchmarks and game checks: none.
