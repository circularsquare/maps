# T-7681 plan: a line says where its trains take a long detour, and one button looks for a shorter way

Revised 12-24 night after Anita's yes for 0.5.2: the line's view says a line goes a long way around, shows where trains can't switch tracks, and has the "Find a shorter way" button.
Figures are from probes in Node on master's track build of 17:39 (T-7618, T-7726, T-7672 in). Nothing was tried in the running game. Scripts and output: `artifacts/trainworld/scratch/t7681/`
(nout4 causes, nout6 and all/ same stops again, near/ crossovers tried, resetdiff.txt and near/d-* which stops change).

**Differs from what she has seen in one thing:** the button can also change which platform, track or direction a stop uses (11 of the 22 lines it helps). See "What else changes". The row stays grey, with no red or yellow sign.

## Model
**Invariant: a hop (between two neighbouring stops or waypoints of one run) is a detour when trains go over 1.5 times and over 2 km farther than the shortest way over track the line may use, one-way track kept.
One function answers it for one line; the row, the mark and the button read it.** Nothing is saved. Rail can't be shorter than the straight line, so most hops need no search.

**The button's one rule: set the line's stops again with new crossovers allowed. It is offered only when that makes the trip quicker and the detours over 2 km shorter in all, and it changes nothing until the player says yes.**

Track rule rows: **none added, changed or removed.** Kept: D1 (a crossover saves over 20 s), R63 (one the player removed isn't laid there again), R80 (where the game itself lays turnbacks; here the player approves the spot).

## The 26 lines on today's master
| What helps | Lines | |
|---|---|---|
| Setting the stops again, nothing built | S29 L25, C14 L60 | 2 |
| Setting them again with crossovers the game's own search finds | real-hon L34, L35, L45; S35 L64; C06 L428; S29 L54; bi25j8up L759; C19 L48; C13 L26 | 9 |
| A crossover the player's own tool takes near the blocked junction | C19 L19, L42; p8wmu5fz L31; ifh2gg37 L7; S36 L16; C16 L27; sb5dg8cm L20; ejzetvbe L35; C03 L260, L542 | 10 |
| Shorter, but a long detour stays: a station platform leaves no room | S29 L29 (back 737 to 646 km) | 1 |
| Nothing found | ifh2gg37 L1 (no room), S36 L3 (trains would have to turn around at the junction), C22 L61 and S35 L62 (one-sided platforms, T-7764) | 4 |

- Cleared by a plain reset only since T-7618: C06 L428, C13 L26, C19 L48, S29 L54, bi25j8up L759. "The tracks don't connect" was wrong for C16 L27, sb5dg8cm L20 and both C03 lines: a crossover beside the junction clears them.
- S36 L16 goes from 69.5 to 46.9 km and keeps a 6 km detour. C03 L260 goes from 202.6 to 90.6 km each way.
- Why the game's search misses 10 (read in the code, not traced per line): `join_room` measures one piece only, so a crossover that runs on over a plain joint is never tried, and none is laid to turn on away from a stop (`net/cycle.rs`, "not off a stub turn's wrong-way leg").
- Not tested: lines with picked platforms or waypoints. None of the 26 has one.

## Landing 1: the row and the mark (can start now; helps by itself)
The player learns that the line goes a long way around, where, and the spot to put a crossover.
1. `wasm/detour.rs`, new `line_detours`: each run's hops, cut at stops (`stop_places`) and waypoints; metres travelled from `Network::entry_runs`, the shortest metres, the way's points (`sample_path_points`) and the place.
   **Place:** the first junction on the shortest way that the track the train stands on doesn't lead past; with none, the stop it leaves. Buses, ferries, broken lines and circles set to run one way return nothing.
2. `net/aims.rs`, new `least_hop_m`: a search over `undirected_steps`, summing `entry_len`, on track the line sees (`edit_from(..).see`), of a kind it runs on, never against one-way track; it stops once the hop can't be a detour.
   **Stop rule:** if that step leaves out a way the router can take, report it; don't write a second walk. The limits 1.5 and 2 km are named once, in `wasm/detour.rs`.
3. `game/routeFaults.ts` asks for the marked line only, once per world version. `LineInspector`: under the title, one muted row per detour with where trains can't switch, and the existing locate button.
4. `map/routeMarks.ts`: a ring at the place, with a hover, while the line is open. Locate frames the way and draws it dotted. Shown with Track issues off too (its own signal, as `visibleFault` reads `flatMarks`).

## Landing 2: the button
1. **Looking.** When the worker has answered `line_detours` with a row, it looks for a shorter way in its spare time, one route a step (as `clockFollowUp.ts` steps its settling). Any edit or message goes first, and an edit ends the search. The button appears when a way is found, so **it is never there when it can't help**; the row and the ring stay either way.
2. **The search**, `wasm/detour.rs`, new `find_shorter_way`, all on a sketch that is taken back:
   a. `set_stops_data` with the line's own stops, then `commit_order`'s route: no stop is reordered; picked platforms, waypoints and stops the player made one-way (`RunStop::pin`, `one`) stay.
   b. Lay what the game's search finds (`lay_input`, `MidRun::Lay`), whatever Auto-build crossovers says.
   c. While a detour is left: at each junction the shortest way can't pass and at both its ends, the nearest spot along each double track, from either track, where `plan_manual_crossover` takes one. Skip `line_xo_drops`.
      Route the line over each alone (`route_cycle`), keep the best, go again. At most 16 spots a round, nearest first. **The player's own crossover tool and the game's own router: no second one.**
   d. Drop crossovers the result does without. Compare trip seconds and detour metres with the line as it is. Not better: no way found.
   The found way is a `CrossoverOffer` (specs may be empty) in its own slot, cleared by any edit (`note_model_change`).
3. **The press** opens the question the game already asks for a crossover, with the crossovers and the new way drawn: what is built, the time saved and the price, then any stop that changes. Build crossover (or Change route when nothing is built) / Keep this way.
   Yes sends new op `shorterWay {line}`, which applies the slot through `apply_offer_inner`; an empty or old slot is refused and the row asks again.
4. **Cost.** Looking and pressing cost nothing. The player pays each crossover's normal price, read in the question before saying yes; the two the game priced in the trials were $1.3M and $1.9M. From the panel it is paid at once. In Edit stops it is planned and paid on leaving, as any other
   (T-7727 C's "1 crossover planned, $X when you finish" once C is in). Too little money: it stays in blueprint with today's message.
5. **One undo.** Outside Edit stops `finalizeLineCrossovers` follows the yes. It gets `joined`, and the worker calls `join_edit(true)` before it, as `clockEdits.ts#joinAfter` does, so one Undo takes back route, stops, crossover and price.

## What else changes (for Anita)
Setting stops again lets the game choose platforms afresh, as every stop edit does today. Of the 22 lines: another platform at one or two stops on 8, another track at the same platform on 2, two stops served in the other direction on 1 (Ankara tram 9), nothing on 11.
Today's preview draws only the crossover. The question will draw the new way too and name those stops.
- Ask Anita: The button can also move trains to another platform at a stop or two, or serve a stop in the other direction; the question names those stops before you say yes, and platforms you picked yourself stay. OK?

## Order and shared files
Landing 1 needs only T-7735, which is in. Landing 2 goes after T-7447 (it changes the search and laying that step 2b uses) and doesn't wait for T-7727 B.
- **T-7727 B and C:** `wasm/detour.rs`, `wasm/crossovers.rs`, `net/aims.rs` (A, landed), `game/world.ts`, `clock.worker.ts`, `clockEdits.ts`, `editTraits.ts`, `protocolEdits.ts`, `protocolState.ts`, `en.json`, `context.json`, `track-and-service.md`. If B is second it carries `find_shorter_way` over when it drops `mid` and moves `apply_offer_inner`; if C is second, the search answers yes to its "may crossovers that only save time be laid".
- **T-7667:** `track-and-service.md` only. **T-7760:** no plan yet; it changes how a crossover is told from other track, so likely `wasm/crossovers.rs`. This plan adds no new test for that: it asks `is_crossover_single`.

## Strings (all of them, for her OK)
Landing 1, new:
1. Ask Anita: "{vehicle, select, tram {Trams} other {Trains}} go {real} from {from} to {to}. The shortest way is {short}." ("Trains go 66 km from Goromaru to Inuyama. The shortest way is 1.9 km.")
2. Ask Anita: "{vehicle, select, tram {Trams can't switch tracks near {station}} other {Trains can't switch tracks near {station}}}" (second line of the row; left out in landing 2 when the way found builds nothing)
3. Ask Anita: "{vehicle, select, tram {Trams can't switch tracks here} other {Trains can't switch tracks here}}" (hover on the ring)

Landing 2, new:
4. Ask Anita: "Find a shorter way" (button)
5. Ask Anita: "A new route would save {line} {time} here." (question when nothing is built)
6. Ask Anita: "Change route" (its yes)
7. Ask Anita: "{vehicle, select, tram {Trams} other {Trains}} will use another platform at {stations}." (added to the question; also for another track at the same platform)
8. Ask Anita: "{vehicle, select, tram {Trams} other {Trains}} will stop at {stations} in the other direction only." (added to the question)

Reused word for word: "{count, plural, one {A crossover} other {# crossovers}} would save {line} {time} here." and "... here ({price})." (`crossovers.detourPrompt`, `detourPromptPrice`), "Build crossover" / "Build crossovers", "Keep this way", "Show on the map".
Changelog (schematic): 1: "A line's view says when its trains go a long way around, and marks where they can't switch tracks". 2: "A line that goes a long way around has a button to find a shorter way".

## Not asked for (not in the build)
- A box that opens after an edit starts a detour. Her words were "maybe at that point say that theres a detour and offer to help somehow"; the open line's row now says it at that point. If complaints go on, the box is next, and it would replace `check_detour_offer`'s own older test, which stays as it is here.
- Letting every stop edit try the spots of step 2c.

## Readers
- `route_faults`: clockQueries.ts:46, clockClient.ts (`STOP_READS`: add the new query), protocolEdits.ts, game/routeFaults.ts. `visibleFault`, `showFault`: LineInspector.tsx, TroubleList.tsx, map/routeMarks.ts, main.ts.
- `CrossoverOffer`: detour.rs, crossovers.rs, kept.rs, vias.rs; in the app clock.worker.ts#readOffer, protocolState.ts, clockClient.ts, clockState.ts, game/world.ts#edit, game/crossoverOffer.ts. `finalizeLineCrossovers`: world.ts:211, 240, map/tools.ts:350, clockEdits.ts:504, map/buildSound.ts:64.

## Deletes
None: nothing here replaces old code. Net lines go up, about 250 for both.

## Edit time and derived state
No edit does more work. Landing 1: a few ms for one open line per world version. Landing 2: setting stops again took 13-75 ms on most of the 26 and 470 ms on the slowest, so by estimate a step is that long and a whole search about a second, longer on the largest saves, for a line with a detour only. The found way is held for one open line and dropped by any edit.

## Production files
Landing 1: `trainworld/sim/src/track/wasm/detour.rs#line_detours` (new), `trainworld/sim/src/track/wasm/gap_tests.rs`, `trainworld/sim/src/track/net/aims.rs#least_hop_m` (new), `trainworld/app/src/workers/clockQueries.ts`, `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/workers/clockClient.ts`,
`trainworld/app/src/game/routeFaults.ts#startRouteFaults#showDetourWay` (last new), `trainworld/app/src/map/routeMarks.ts#draw#at#hoverAt`, `trainworld/app/src/ui/inspector/LineInspector.tsx`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`,
`trainworld/docs/ui-inspectors.md` ("The line panel alerts only on what is certainly wrong" gains "A long detour is a grey row with no sign"), `trainworld/docs/ui-building.md` (the marks), `trainworld/docs/track-and-service.md`
Landing 2: `trainworld/sim/src/track/wasm/detour.rs#find_shorter_way` (new), `trainworld/sim/src/track/wasm/crossovers.rs#apply_offer_inner`, `trainworld/sim/src/track/wasm/kept.rs#note_model_change`, `trainworld/sim/src/track/wasm/gap_tests.rs`, `trainworld/app/src/workers/clockFollowUp.ts`, `trainworld/app/src/workers/clockQueries.ts`,
`trainworld/app/src/workers/clockEdits.ts#applyInner`, `trainworld/app/src/workers/editTraits.ts#TRAITS`, `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/workers/protocolState.ts`, `trainworld/app/src/workers/clock.worker.ts`, `trainworld/app/src/workers/clockClient.ts`, `trainworld/app/src/game/world.ts#edit`,
`trainworld/app/src/game/routeFaults.ts`, `trainworld/app/src/game/crossoverOffer.ts#showCrossoverOffer`, `trainworld/app/src/ui/inspector/LineInspector.tsx`, `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/docs/track-and-service.md` ("Crossover offers"), `trainworld/docs/code-map.md`

## Done
Both: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`. Tests go in `wasm/gap_tests.rs` (no rule row needed there); no existing test changes its result.
- **Landing 1**, on `detour_tests.rs`'s `trunk_with_detour_loop`: one detour naming W and B, both lengths, its place the one-sided junction; a waypoint on the loop clears it; a one-way circle gives none; shorter blueprint track doesn't count. `node trainworld/checks/play.mjs` on save C19, L19: 66 km, 1.9 km, one screenshot of row, ring and way.
- **Landing 2**: a reset that is enough finds a way with no crossover; a junction with too little room on its own piece gets one over the joint; a removed crossover's spot isn't used; picked platform, waypoint and one-way stop come through; no better way gives no offer and leaves the line as it was; an edit clears the slot; one undo after yes takes back both.
  `play.mjs` on C19 L19 from the panel: button, question, Build, Undo once; on S35 L62: row and ring, no button. **Stop rule:** if one of the 22 lines in the table's first four rows gets no button, report which before landing.

## Goals and estimate
Track 4 and 9: no refusal of an edit is added, and the button lays nothing before the player has read its price and said yes. S1 still untrue; this helps it. Landing 1 about 75 minutes, landing 2 about 110 (T-7675 79, T-7352 151, the last in the same offer code). Builder: Gemini Neon for 1, Opus for 2.

VERDICT: simplest. One measure, the question and tool that exist, no box. Leaving out step 2c would be less code and leave 10 of the 22 lines without help.
