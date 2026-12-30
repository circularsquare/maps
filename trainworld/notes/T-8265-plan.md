# T-8265: a network can go all the way round the Earth

**Track lead, 12-29. The simpler rule is right, build it.** It replaces my two rules at the end of `T-4248-walk-gap.md`: any empty strip can take the cut, and whether riders walk over it is the ordinary 300 m rule.
- **60 m stays.** Platforms within 50 m of each other are one station (`complexes.rs` `PLATFORM_GAP_M`), so below that what counts as one station would depend on where the cut is. A smaller number would win about 10 m.
- **A passage over the last gap is refused: fine.** Up to 300 m riders walk by themselves, and a passage is allowed over every other gap.
- **T-8368 (walks measured at New York's latitude) lands before this one, not after.** Until then the walk between two 200 m platforms with a 60 m gap isn't there north of about 48 degrees: at 60 N the reach is really 198 m east-west. A ring through Canada or Siberia needs it. If T-8368 is turned down, this comes back to me.
- **The refusal needs other words.** "Track can't go all the way round the Earth." is wrong for a passage, a bus or a building, and wrong for a 55 m gap. Draft, one text for all, through the normal string review: "Leave a gap of at least {distance} somewhere on the way round the Earth." T-4248's landing 6 can take it too, with its own distance.
- **Goal Track 4** lists every reason to refuse track and doesn't have this one, so it needs a line and Anita's yes before the refusal ships. Draft: "it would leave no gap of at least 60 m anywhere on the way round the Earth". Ask her once, with this number and not T-4248's 6 km.
- **T-8266 comes straight after.** The room between 60 and 94 m is hard to hit by eye, so the changelog item for players waits for T-8266. It never puts its gap on the 180th meridian, where there is no walk.

12-29, from reading tree stack90 (T-4248's landings 1 to 5). Nothing was run. **S** = `trainworld/sim/src/track/`, **D** = `trainworld/sim/src/demand/`.

**Simpler than the settled size: two landings, about 150 lines, not three and 300 to 600.** Four things in T-4248-walk-gap.md fall away:
- *Looking for a gap with a station on each side.* Any empty strip can take the cut. Whether riders walk over it is the ordinary 300 m rule, which never asks where the cut is.
- *Hiding snap targets over the cut.* A piece that snaps to the far side is the piece that closes the ring, and its refusal says so.
- *The gap report.* A break is reported only when no track joins two stops. With the cut as the only gap, they are joined the other way round. With a second gap, the report finds that one, which is the one a player can close.
- *Parallel track and strokes.* A station looks 16 m to its side, neighbouring tracks chain at up to 20.5 m: under the 60 m strip. Two bundles of 8 or more tracks running north-south on both sides aren't spread as one, which is right.

**One thing is bigger than settled: above about 48 degrees north or south the walk isn't there today.** Trips between zones measure walks in one flat plane made for New York's latitude, where east-west metres are too long farther north. Two default stations end to end over the gap are 266 m apart; at 60 N the game reads 403 m, so no walk. By reading (`intercity/exports.rs` `plane`, `kernel/search.rs` `d2`). It also touches every game today: the 300 m reach east-west is really about 247 m in London and 396 m on the equator. Landing 2.
## Rule
The cut lies in an empty strip at least 60 m wide on the ground; what would leave the network no such strip anywhere is refused, and nothing else is.
## What a player does and sees
1. They build round the Earth. Nothing differs until the last opening, wherever it is.
2. They end the track at a station on each side, rail ends at least 60 m apart. Riders change on foot when the station centres are at most 300 m apart: with two 200 m platforms end to end, rail ends 60 to 94 m apart; with 100 m platforms, 60 to 194 m. No new object, price or mark.
3. A line to the second station takes the track the other way round the Earth, if it can. That is a legal line.
4. Refused, with the words T-4248's landing 6 gives the 180 refusal ("Track can't go all the way round the Earth."): a piece, bus route, building or passage over the last strip, or one that leaves it under 60 m. While another opening of 60 m or more is left anywhere, none of these is refused: the cut goes there. Joining the two stations into one: "Stations join within {distance}.", as today.

**Seen by a player and not asked for by Anita:** the 60 m minimum; no passage over the last gap; the refusal's words also for a bus, building or passage; landing 2's changed trips. No new text. The step from 60 to 94 m is narrow to hit by eye; T-8266 is what mends that.
## Landing 1: the cut takes a short gap. 80 min, Astra, Opus review (track rules, saves)
1. **S`net/seam.rs`.** `SEAM_CLEAR_M` = 30 ground m, `STATION_CLEAR_M` = 50 for a station's centre (half of `MERGE_M`, so no two stations over the cut are ever one complex, side by side included). `spans` and `op_spans` widen each thing by it, times `k_at` of its own y. `widest_gap` is unchanged: any width it finds of 1 m or more is a strip.
2. **`spans` also counts** each live passage (`links_live`) and the stop nodes of one joined station, so the cut never falls inside a complex; `op_spans` the same for `Op::Link` and `Op::Station`. That is why no complex code changes, and T-4248's landing 8 can still delete its `wrap_dx` calls.
3. **S`net/store.rs` `inside_world`** asks for the 30 m too while `seam_moves()`; S`net/validate.rs` `check_node_with` the 50 m at a station. Pole test and ferries (they may cross: S`ferry.rs` calls the plain test) as today.
4. **S`wasm/seam.rs` `make_room_for`.** Something that crosses may move the cut into any strip. Something that is only near it (`SEAM_REACH`) still needs 6 km (`SEAM_GAP`), or two short gaps would pass the cut back and forth, a whole reload each time. `refused_past_seam` returns the refused point widened by the clearance, so its second try sees the strip.
5. **S`wasm/seam.rs` `entered`.** When something crosses, no strip is left and the call was refused, `issues` becomes one `OutsideWorld`. That one place gives a bus and a building the right words, in place of "No track joins these stations in this order." and "A station building has 3 to 24 points."
6. **S`wasm/links.rs` `link_stations`** asks for room like any other call, and refuses with `OutsideWorld` if there is none. The app needs nothing: it shows the sim's refusal.
7. **S`net/seam.rs` `pick_seam`.** 180 if clear, else the widest strip, else the widest bare gap (a spread may have moved an end by centimetres since).

**Deleted:** the 6 km minimum for a crossing. **Not built:** a stored pair, a special station, a check after later edits.
**Tests**, rows in `merc_tests.rs` `seam_moves_only_for_what_it_would_part` (no new test, so no rule row): a ring closed to 70 m between stations is accepted, then saved, loaded, undone and redone the same (fails today: under 6 km); closed to 50 m, or wholly, by track, bus, building and passage: `OutsideWorld`; the same piece with a 500 m opening elsewhere is accepted; building near the cut with two short gaps doesn't move it; the two stations are two complexes, with the cut there and elsewhere; their places given to demand are the same bits with the cut in two places. **Game run, one:** a ring laid through `play.mjs`, the gap off 180: both sides drawn and clickable, a train on each side, riders changing. Screenshot.
## Landing 2: walks between stations are measured on the ground. 60 min, Astra, Opus review (demand)
1. **D`network.rs`.** `Network` gets each station's east-west factor (empty: 1, as in every city's own calculation) and one `step_m(a, b)`.
2. **D`kernel/search.rs`** `d2` and the walk from a stop use it, and the grid's radius grows by the largest factor. **D`api/service.rs` `merge_stations`** (100 m) and **D`busmerge.rs`** the same. **D`intercity/exports.rs` `set_network_ll_in`** fills it from the latitudes.
**Tests** in `kernel/tests.rs`, in the test M102 names: 266 m east-west at 60 N is a walk; 350 m on the equator isn't; a city's own calculation keeps its bits. This changes figures in existing games: more changes on foot north of New York, fewer south of it. The landing's figure diff gives the shift on both player saves; whether it goes in is the orchestrator's call. It needs nothing from T-4248 and can go first.
## Demand, saves, speed
- **Demand.** Stations reach it by longitude and latitude, so the pair is two neighbours like any other. No walk link is made, so none can appear elsewhere: only the 300 m rule and what players pay for. Exception, accepted: a gap on 180 itself has no walk (docs/world.md). It arises when nothing crosses 180.
- **Old saves.** Nothing new is stored, no save level. One with track within 30 m of 180, or a passage over it, is cut elsewhere on load, with the same figures.
- **Edits and hovers.** None away from the cut. Within 6 km of it, with network on both sides, a hover goes over all pieces once to find the gaps; T-4248 does that already, but a ring keeps doing it, since no 6 km gap is left. Count it with `edit-work.mjs`. A piece drawn over the cut moves it: a reload, about 2 s on a big network (T-4248-plan-2.md), each time it reaches past the middle of what is left, so up to 7 times from 10 km down to 100 m.
- **T-8266** isn't blocked: its pair is two ordinary stations with the 60 m opening.
## Docs
`track-rules.md`: no row changes. `demand-rules.md` M102: the code column. `world.md` "The seam" and "The plane's edges": the strip. Wiki: one paragraph in `wiki/tracks.md`; `waiting-and-changing.md` stays true. One changelog item per landing.
## Production files
- `trainworld/sim/src/track/net/seam.rs` (`spans`, `op_spans`, `pick_seam`)
- `trainworld/sim/src/track/net/store.rs` (`inside_world`)
- `trainworld/sim/src/track/net/validate.rs` (`check_node_with`)
- `trainworld/sim/src/track/ferry.rs` (the two `inside_world` calls)
- `trainworld/sim/src/track/wasm/seam.rs` (`make_room_for`, `refused_past_seam`, `entered`)
- `trainworld/sim/src/track/wasm/links.rs` (`link_stations`)
- `trainworld/sim/src/track/merc_tests.rs` (`seam_moves_only_for_what_it_would_part`)
- `trainworld/sim/src/demand/network.rs` (`Network`, `step_m`)
- `trainworld/sim/src/demand/kernel/search.rs`
- `trainworld/sim/src/demand/kernel/tests.rs`
- `trainworld/sim/src/demand/api/service.rs` (`merge_stations`, `Service::build`)
- `trainworld/sim/src/demand/api/pass.rs` (`period_net`)
- `trainworld/sim/src/demand/busmerge.rs`
- `trainworld/sim/src/demand/intercity/exports.rs` (`set_network_ll_in`)
- `trainworld/sim/src/demand/intercity/setup.rs` (`set_network_in`)
- `trainworld/docs/world.md`
- `trainworld/docs/demand-rules.md` (M102)
- `trainworld/wiki/tracks.md`
