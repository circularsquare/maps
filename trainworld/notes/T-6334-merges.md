# T-6334: where the game can handle two cases the same way (12-30)

**12-30, later:** merge 2 is off (T-8422, closed): one search would hold nine differences and slow a waypoint hover or save little. R53 stays.
**Merge 1 is off too:** Anita refused sliding a clicked station on 12-08 (a-2026-12-08-1: "drop the slide; a click that doesn't fit is refused with a reason"), and
`platform_shift` does none of what a cut needs (notes/T-6660-check.md). T-6660 is built alone, with R122.

Reading only, master at ed6dec7ed. Nothing built or run. [I] = my conclusion, not tried. Line counts are guesses. Paths under `trainworld/sim/src/track/`.

**Why not 118 yet.** Only T-7911 of the four has landed: it took D2 (c428247a8) and R48's "except" (35a29a950), 123 to 121.
T-8174 (R55), T-8176 (R77's "except") and T-8177 (R81's "except") have no plan yet. They take 1 each, so 118 still holds; with R121 and R122 that is 120, none to spare.

## Merges, best first (5 off in all: 120 to 115)

**1. Whatever you place goes to the nearest spot that fits (2 off: E14 goes, R122 is never needed)**
- R43 "A station click places the station at the clicked point on a track under the pointer, or is refused with its reason." E14 "A click whose platform would reach a loose track end, or up to 30 m past it, places an end station against that end." R122 (draft) "A branch, crossover or point clicked too close to a junction or track end goes on that junction or end, or to the nearest spot with room."
- One rule: "A station, branch, crossover or point goes where you click, up to 30 m past a track's end, or to the nearest spot with room, else it is refused." An end station against a loose end is then just the nearest spot. So is a junction for a branch.
- Player sees: a station clicked a little too close to a junction, ramp or station lands a little along the track, its platform still covering the click (so at most half its length away, as end stations do today). Today it is refused. End stations land where they do now [I].
- Code: `platform_shift` (`net/stations/shift.rs`, 202 lines) already finds the nearest place that fits, for a longer platform (E31). It would take a new station too, and a cut as a platform of length 0. Out: `bare_end_at`, `end_slide`, `EndSlide`, `anchor_clear_of` (`wasm/stations.rs`), the end case in `resolve_edge_pick` (`wasm/across.rs`): about 90 lines, 50 in [I]. Clicks past the end keep `danglingEndSnap`.
- Depends on T-8370, T-8183 part 2, then T-6660: build it as T-6660's shape, not after it. E31 stays for its second half (a shorter platform keeps the loose end).
- Risk: middling. The preview must show the moved spot (R36). Her 12-21 on stations over a crossover: "we can refuse it. dont want additional complexity." So a junction or crossover stays an obstacle, and it is worth it only if the code gets shorter.

**2. A waypoint's place is priced by the stops' own search (1 off: R53)**
- D4 "Clicking a station adds it where the round trip is quickest; adding one after a station or waypoint puts it right after that station or waypoint." R53 "A free click picks the quickest round trip (run 0 wins ties); one added from a waypoint row goes next in that hop, in the order trains pass them."
- D4 would say "a station or track". Trains passing waypoints in order is already in R25.
- Player sees: nothing, but for ties, which go the way stops' ties do.
- Code: `price_vias` (`wasm/vias.rs`, 165 lines) and `price_slots` (`wasm/slot_price.rs`, 167) do one job twice: lowest estimates first, a limit, existing track, then new crossovers. Waypoint places go to `choose_slots` as lines, which it already takes. About 150 lines out, 40 in [I].
- Depends on nothing open. Risk: speed. `price_vias` stops after 15 more places (T-8217) and the stops' search doesn't; count with `edit-work.mjs`. `left_out` compares stops only and has to compare waypoints too. If `price_vias` stays, R53 stays.

**3. Track takes its direction from what it joins, by one function (1 off: R65)**
- R68 "A track drawn from existing track takes the direction of the track it joins, at an end or a branch." R65 "Turning a two-way track one way takes its one-way end neighbours' agreed direction, else one direction along the stretch (automatic one-way direction or a-to-b)."
- One rule: "Track drawn, or turned one way, takes the direction of the track it joins at its start, else at its end, else the way it was drawn."
- Player sees: only where the two ends disagree, the first click on the arrow can point the other way than today. A second click turns it, as now.
- Code: `agreed_way` (`ways.rs`, 43 lines) and `carried_partner` with `carried_ways` (`net/conns.rs`, 55) become one. About 50 lines out [I]. Depends on T-8174 (a single stores its direction). Risk: low.

**4. A new loop always starts Both ways (1 off: R62's "unless")**
- R62 "New rail loops start Both ways unless existing track without new crossovers allows only one lap, then One way."
- Player sees: closing a loop on track that only goes one way around gives a broken line with today's message, "This loop's track only goes around one way. Set the line to One way to run it.", and its One way button. Today the game sets One way itself.
- Code: `close_way` and its 3 callers (`wasm/lines.rs`, `wasm/route_search.rs`), about 20 lines. Small. It fits her 12-28 "i'd rather just break it tbh" on E26, but the note of that answer says R62 stays. Worse for a new player: I would keep it in reserve.

## Look like two, are one in the code (the goal doesn't count these)
- R24 and R40: both say a train stands at the platform of the track it came in on. R74 and R97: one length, `run_out` (`loops.rs`). E9 and D3: one setting, `runs_once`.
- E5 and R88: the player already sees one thing, track gone takes off what stood on it. Joining `gone_ops`' 15 lines to the stops' removal saves little.

## R122 and R121, by the code
- **R122 with R5 (drawn ends): no.** R5 is where the rail is drawn (`end_eases`); R122 is where the piece is cut (`split_room`, `cut_spot`). **With the map's snapping: no.** That works in pixels, so zoomed in it doesn't reach 5 m. **With R43 and E14: yes**, merge 1.
- **R121 with D1 or R80: no.** R121 is a limit on every trip, laid or not (`Way::onto` in `stubturn.rs`, read by the search and the line check). D1 and R80 say when and where `net/propose.rs` lays a new crossover. R73 is its real neighbour (same stretch, `slow`), but it is a speed: it goes only if trains run at full speed there, and she approved the 40 km/h on 12-11.
