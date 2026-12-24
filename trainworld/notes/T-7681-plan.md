# T-7681 plan: a line says where its trains take a long detour

Written 2026-12-24 against master 8b17a99db plus T-7618's tree (9cdb5e1d7, read with git). Read only; the figures come from throwaway probes on
T-7558's master WASM (`artifacts/trainworld/scratch/t7681/`: out4 causes, out5 stop off and on, out6 same stops again).

**Same as she asked, with three things to tell her.** (1) A one-click fix exists for a crossover only, and never for about half of the cases measured.
There the help is Undo, the way shown on the map, and the cause when known. (2) `docs/ui-inspectors.md` says the line panel never alerts on a running line's odd way
(her 12-18). Her 12-24 words ask for it in the line's view, so it is a quiet grey line, with no red or yellow sign. (3) The old question's "or 2 minutes" half goes.

Revised after the check (`notes/T-7681-check.md` section 6); where this differs from it is under "Not taken from the check".

## Model
**Invariant: a hop (between two neighbouring stops or waypoints of one run) is a detour when trains travel over 1.5 times and over 2 km farther on it than
the shortest way over track the line may use, one-way track kept. One function answers it for one line. The line's view, the question after an edit and the crossover offer all read it.**

- Nothing is stored. Storing it would need repair after every track edit, for one line somebody has open.
- Nothing simpler works. The offer's test today compares whole round trips and sees only what a crossover would fix, so it is silent on 13 of the 26.
  The router's own cost can't say it: the long way is its cheapest legal way.
- Track rule rows: **none added, changed or removed.** Read and kept: D1, R63, R80, and T-7618's R111 and R112. R112 names
  `t7352_no_offer_for_a_crossover_onto_blueprint_track`, which must keep its name and result.
- "Track the line may use" is built track for a running line, the same view its routing gets (`edit_from(..).see`).
- Rail can't be shorter than the straight line, so a hop within 1.5 times or 2 km of the straight line between its ends needs no search.

## What the 26 showed
| What helps | Lines |
|---|---|
| A crossover offer appears when a stop of the hop is taken off and put back, and accepting it works (6; S36 L3 keeps one of its three) | real-hon L35, S35 L64, S29 L54, C06 L428, bi25j8up L759, S36 L3 |
| Taking the stop off and putting it back is enough, the route was only old (7) | real-hon L34, L45, S29 L25, C13 L26, C14 L60, sb5dg8cm L20, ejzetvbe L35 |
| No offer (13) | C19 L19, L42, L48; p8wmu5fz L31; S36 L16; ifh2gg37 L1, L7; S35 L62; C22 L61; C16 L27; S29 L29; C03 L260, L542 |

- **Causes.** Needs a crossover, two shapes: a single joined to only one track of a double (C19 L19, ejzetvbe L35, C13 L26, bi25j8up, S29 L25, L54), or the train
  leaves the stop on the track for the other way (C19 L42, L48, S36 L16, S29 L29, C06 L428, C14 L60; likely p8wmu5fz L31, S35 L62, L64, C22 L61). Tracks that meet but don't connect that way:
  C03 both, C16 L27, sb5dg8cm. Unknown: ifh2gg37 both. One-way track never came out as a cause, since the shortest way already keeps to it.
- **Finding the place.** Follow the shortest way with the track the train really stands on. The first joint it can't pass is the place. On C19 L19 this gives the
  trace's own junction, 1.5 km from the stop. If it passes once the train may change track there, the cause is a crossover. If it can't pass on any track, the tracks don't connect.
  If no joint stops it, there is no place and no cause.
- **Not worth offering.** Stopping one way only (shift-click) helped just 2 of the 13 lines with no offer (C22 L61, and C19 L48 with Auto-build crossovers on). On most lines the detour stayed or moved to the next stop. None of the 26 has a picked platform or a waypoint,
  so "swap the platform" has no case.

## Before any code, once T-7618 has landed
Rerun the probes for the 26 lines on the new build: `hops.mjs` in `scratch/t7558b` for which lines still have a detour, then `probe4.mjs` (causes), `probe5.mjs` (stop off and on) and `probe6.mjs`
(same stops again) in `scratch/t7681`. They load `t7558b/wasm`, so point them at a copy of the new build and at new output folders. Put the new table in this plan.
**If a kind of help works on none of them, leave it out of the build**, with its strings, and say so in the report.

## Landing 1: the line's view says it (after T-7618)
1. `wasm/detour.rs`, new `line_detours`: for each run's hops (cut at stops with `stop_places`, and also at waypoints), metres travelled from `Network::entry_runs` (it cuts a
   turn partway along a piece, which whole piece lengths would overcount), the shortest metres, and for a detour its place and cause. Returns run, from, to, both lengths, cause, place.
   Buses, ferries, broken lines and circles set to run one way return nothing.
2. Shortest metres: new `least_hop_m` in `net/aims.rs`, a search over T-7618's `undirected_steps` (the shared step it already uses to aim the router), summing metres (`entry_len`).
   That step filters nothing by itself, so `least_hop_m` must: only track the line sees (`edit_from(..).see`, built only for a running line), only track of a kind the line runs on
   (the router's own test), and never a direction that none of the piece's tracks run. It may give up once it passes the length at which the hop stops being a detour. **Stop rule:** if that step leaves out a way the router can take, report it. Don't write a second walk.
3. The two limits, 1.5 and 2 km, are named once in `wasm/detour.rs`.
4. New WASM query `line_detours(line)`: the rows, each with its way as points from `sample_path_points`.
5. App: `game/routeFaults.ts` asks it beside `routeFaults` for the marked line only (`markedLine`: the line open or being edited), once per world version. `routeFaults` keeps its row shape.
6. `LineInspector`: one muted row per detour under the title, with the existing locate button. It frames the whole way.
7. `map/routeMarks.ts`: locate draws the way as the dotted line it already draws, on its own canvas, with a ring at the place. Clicking the ring dismisses it like the other marks.
   It goes when the line is closed. Pressing locate shows it with Track issues off too (`visibleFault` reads `flatMarks`, so the way needs its own signal). Don't use the renderer's `setHighlight`: `map/blueprintBox.ts` owns it and clears it.

## Landing 2: the edit says it (after landing 1)
1. `with_detour_offer` keeps the line's detours from before the edit in `OfferState::Detour`, as a short list (run, from, to, extra metres) in place of `before_hops`. Extra is travelled minus shortest.
2. When the worker first reads the answer, after the line is posted as today, it works them out again. **The edit made a detour when the sum of the extras grew by more than the same 2 km.**
   A stop added along a detour that was already there leaves the sum as it was, so nothing is asked.
3. The detour named is the one whose own extra grew most against the list, never the longest: a kept 5 km detour elsewhere on the line isn't blamed for a new 3 km one.
4. If the sum grew, the answer carries new field `detour` **in both kinds of box**: from, to, both lengths, cause, place and the way's points, so Show on the map draws at once without waiting for the line's view to ask.
   The crossover search then runs as today (`route_cycle`, `propose_cycle`, laid on a sketch through `PendingLineEdit::Detour`, which stays). `crossoverOffer` comes along when the sum is smaller on the
   sketch and it saves over 1 s, as today.
5. `world.ts` `edit`: with an offer, `showCrossoverOffer` (Build and Keep this way, and the crossover drawn, as today). Without one, new `showDetour` in `crossoverOffer.ts`: Undo, Show on the map (only with a known place), Keep this way.
6. **`finalizeLineCrossovers` is held back while either box is open.** Today `edit` sends it at once after a stop edit made outside Edit stops unless there is a `crossoverOffer`. It would close the
   box and sit on top of the stop edit, so Undo would take back the wrong thing. Treat `detour` as `crossoverOffer` is treated: no finalize after Undo, finalize after Keep this way or Show on the map.
7. Undo is the game's own undo, so it may only undo this edit: the next edit closes the box, and the box isn't opened if another edit is already waiting. The line's view still says it then.
8. A group edit or paste asks nothing, as today.

**With T-7618**, Auto-build crossovers on means a stop edit lays the crossover itself, so a detour that is left has none that fits and the box says so with Undo. The offer appears with it off, or on a waypoint edit.

**Not nagging.** Hops are cut at waypoints, so a way chosen with waypoints is never a detour. `Keep this way` needs no memory: the next edit compares with the line as it now is.
It is asked again only if a later edit adds another 2 km. The line's view keeps its grey row while it is true.

**One measure for two.** Lost with the old test, only with Auto-build crossovers off or on a waypoint edit: the offer of a crossover that saves 2 minutes or more without a detour of 2 km between
two stops, such as a slow turn past the last stop. How often that happens wasn't counted.

**Circles.** Of 432 circle lines, one was flagged, a one-way circle, and wrongly: its trains can't take the short way without running the other way around. Leave out circles set to run one way. Two-way circles use the same measure.

**Cost.** One line per edit and per world version, never all lines. The trace's search took 0.03 ms a hop in JavaScript (112,974 hops, worst save 0.4 ms), so a few ms for the longest lines.
The crossover search runs only when a detour appeared: 0-100 ms on most of the 26, up to 880 ms (C19 L19), after the line is on screen.

## What the player will see
Open a line whose trains go a very long way around. Under its name a grey line says how far trains go between which two stops, and how long the shortest way is.
If the game knows why, it says so. The target button beside it shows the way on the map and marks the spot. When you add a stop and the line starts going a long way around, a box says so right away.
If a crossover would fix it, the box offers to build it. If not, you can undo the stop, look at the spot on the map, or keep it. It won't ask again about a way you kept.

## Strings
New, with an example of how each reads:
- Line view: "{vehicle, select, tram {Trams} other {Trains}} go {real} from {from} to {to}. The shortest way is {short}." ("Trains go 66 km from Goromaru to Inuyama. The shortest way is 1.9 km.")
- Cause, in the line view, the box and the ring's hover: "{vehicle, select, tram {Trams} other {Trains}} need a crossover to take the shorter way." / "The tracks don't connect along the shorter way."
- Box, no crossover: "{line} now takes a {real} detour from {from} to {to}. The shortest way is {short}." ("Line 4 now takes a 66 km detour from Goromaru to Inuyama. The shortest way is 1.9 km.")
- Box, crossover offered: "{line} now takes a {real} detour from {from} to {to}. {count, plural, one {A crossover} other {# crossovers}} would save {time}." With a price: "... would save {time} ({price})."

Reused word for word: "Undo", "Keep this way", "Show on the map", "Build crossover(s)" (`crossovers.buildAction`). Removed: `crossovers.detourPrompt`, `crossovers.detourPromptPrice`.
Changelog (schematic): "A line's view says where its trains take a long detour, and adding a stop that causes one offers a crossover or an undo".

## Not taken from the check
- Its fix for the offer tests was to name them under R111 or R112. They don't prove those rules (when a new crossover is laid, and whether over unbuilt track), so all new tests go in `wasm/gap_tests.rs`.
- Its brackets, "(shortest way is ...)": the orchestrator's two sentences are used.

## Not asked for (not in the build unless Anita asks)
- Should the grey row have a "Find a shorter way" button that sets the line's stops again? It would have fixed 6 of the 26 (real-hon L34, L35, L45, S35 L64, S29 L25, C14 L60; four of those only with Auto-build crossovers on or an offer taken). I'd leave it out.

## Readers
- `with_detour_offer` (T-7618 tree): crossovers.rs:838, platforms.rs:1310, 1424, vias.rs:87, 126. Owner stays crossovers.rs.
- `snapshot_line_hops`: crossovers.rs:848, detour.rs:65, 92. `check_detour_offer`: crossovers.rs:1496, detour.rs:86, comment turns.rs:839 (master).
- `OfferState::Detour` (T-7618 tree): crossovers.rs:842, 1490, kept.rs:531. `before_hops` has no other reader.
- `DETOUR_LEN_RATIO`, `DETOUR_TIME_S`, `is_detour`, `hop_on_multi_track`, `station_multi_track`: detour.rs only.
- `crossoverOffer` in the app: workers/clock.worker.ts:763-795 (`readOffer`), clockClient.ts:34, 168, 589, 1350, clockState.ts:290, protocolState.ts:813, game/world.ts:49-52, 202-238, game/crossoverOffer.ts.
- `route_faults`: clockQueries.ts:46, clockClient.ts:87 (`STOP_READS`: add the new query there), protocolEdits.ts:594, game/routeFaults.ts, tests gap_tests.rs:44, pick_removal_tests.rs:127.
- `visibleFault`, `showFault`: LineInspector.tsx:902-915, TroubleList.tsx:19, 77, 83, 161, map/routeMarks.ts, main.ts:105.

## Deletes
- `DETOUR_TIME_S`, `is_detour`, `hop_on_multi_track`, `station_multi_track`, `snapshot_line_hops`, `split_run_hops`, `RunHop` (wasm/detour.rs), and `before_hops` in `OfferState::Detour`. `PendingLineEdit::Detour` stays: it applies an accepted offer.
- Strings `crossovers.detourPrompt`, `crossovers.detourPromptPrice`.

## Edit time and derived state
Two sums of one line per stop, platform or waypoint edit, a few ms together, one before the line is posted and one after. No derived state is kept.

## Production files
Landing 1:
- `trainworld/sim/src/track/wasm/detour.rs#line_detours` (new), `trainworld/sim/src/track/wasm/gap_tests.rs` (new tests)
- `trainworld/sim/src/track/net/aims.rs#least_hop_m` (new)
- `trainworld/app/src/workers/clockQueries.ts`, `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/workers/clockClient.ts` (one entry each)
- `trainworld/app/src/game/routeFaults.ts#startRouteFaults#showFault#visibleFault#showDetourWay` (last one new)
- `trainworld/app/src/map/routeMarks.ts#draw#hoverAt#at`
- `trainworld/app/src/ui/inspector/LineInspector.tsx` (t7671 also holds this file)
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-inspectors.md`: "The line panel alerts only on what is certainly wrong ..." gains "A long detour is a grey row with no sign (her 12-24)". `trainworld/docs/ui-building.md` (the marks), `trainworld/docs/track-and-service.md`.

Landing 2:
- `trainworld/sim/src/track/wasm/detour.rs#check_detour_offer`, `trainworld/sim/src/track/wasm/crossovers.rs#with_detour_offer#resolved_offer`, `trainworld/sim/src/track/wasm/kept.rs`, `trainworld/sim/src/track/wasm/gap_tests.rs`
- `trainworld/app/src/workers/clock.worker.ts`, `trainworld/app/src/workers/clockClient.ts`, `trainworld/app/src/workers/clockState.ts`, `trainworld/app/src/workers/protocolState.ts`
- `trainworld/app/src/game/world.ts#edit`, `trainworld/app/src/game/crossoverOffer.ts#showCrossoverOffer#showDetour` (last one new)
- `trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/docs/track-and-service.md` ("Crossover offers"), `trainworld/docs/code-map.md`

## Proof
Done command, both: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`.
New tests go in `wasm/gap_tests.rs`, which already tests the line view's marks and which the track rules gate doesn't ask a rule row for. In `detour_tests.rs` it would refuse them.
- **Landing 1**, from `detour_tests.rs`'s `trunk_with_detour_loop` (made visible to it if T-7618 hasn't) with `add_west_feeder_station`: the line has one detour naming W and B, both lengths match the drawn track, the cause is a crossover and
  the place is the one-sided join. Building the crossover clears it. A waypoint on the long loop clears it. A one-way circle returns nothing. Blueprint track that would be shorter doesn't make a running line's way a detour. Then `checks/play.mjs` on save C19: open L19, one screenshot of the row and the way.
  C19 L19 must give the trace's figures. **Stop rule:** if the count over the 26 differs from T-7558's other than one-way circles, report the lines.
- **Landing 2**, `detour_tests.rs`'s `t5055_detour_1_5x_length_offer_accept_and_decline` and `t5420_offer_with_two_crossovers_on_one_piece` keep their results. New: a second edit after declining asks nothing; an edit with no crossover that fits answers
  `detour` and no offer; with a kept detour on the line, a new one elsewhere is the one named. **Stop rule:** a test that loses its offer because it only met the 2-minute half is reported with its km, not changed. `checks/play.mjs`: from the line's panel, outside Edit stops, add a stop that causes a detour, screenshot, Undo once, the line is as before.
  Then `node trainworld/checks/edit-work.mjs <tree>` once.

## Goals and estimate
Track 4 and 9: no refusal is added and no track is laid that isn't laid today. Goal S1 still untrue (it covers every 0.4 line that stops running, held by its other tasks); landing 1 helps it.
Landing 1 about 70 minutes, landing 2 about 60 (T-6516 21, T-7675 79, T-7352 151, the last in this same offer code). Builder: Gemini Neon; Opus for landing 2 if T-7618's author isn't resumed. Landing 1 alone already meets the task's goal.

VERDICT: simplest. Landing 1 without landing 2 is simpler and misses the moment she described.
