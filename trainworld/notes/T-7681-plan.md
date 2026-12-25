# T-7681 landing 2: "Find a shorter route"

**Call made mid-build, 12-25 10:36 (orchestrator, to t7681):** Review of landing 1: the design is right, four faults to fix. The review is at C:/Users/anita/projects/maps/artifacts/trainworld/review/t7681-T-7681-code-written-20261225102921927475-neon.md. (1) A detour ring's hover skips the guards that at() has (linking, a node being dragged, a station under the pointer): one shared hit test for both kinds of ring, so a station under a ring keeps its own hover. (2) While editing stops, a detour ring shows the clickable pointer though a click does nothing: pointer only where a click dismisses something. (3) detour.rs matches waypoints to hops by index over two different stop lists, so a stop served one way shifts them and the wrong hop is silenced: use one list for both. (4) A hop from a station to itself reports 0 m: no row. Extend the existing t7681 test for 3 and 4, no new test. Then finish what you listed as left, except the rebase onto T-7736: rebase onto master as it is now (T-7800 and T-7744 are in), and if T-7736 lands first you rebase over it once more at the end. agent_cargo.py test --full, wasm, typecheck, the game check once, gates, then report ready to land.

**Call made mid-build, 12-25 10:41 (orchestrator, answering t7681's question 1):** Yes to all three. (1) A joint connects if moves_from finds a link either way, used only to say the tracks meet there; the walk itself stays forward. Then check the plan's seven places come out and none of the four lines that need no crossover gets a ring. (2) A plain click on a detour ring does nothing and leaves the line open; no pointer; a station under the ring still gets the click. (3) shortDistance. Question: "T-7681 C19 L19: only.mjs meets() checks the two pieces for a connection in either direction. out6/C19.txt shows n509 e499 to e497 has no forward move on any track, only the reverse link. My first implementation checks only forward moves, so would miss the required ring. I propose matching the approved probe by checking moves_from in both directions just for deciding if a joint connects, keeping the walk forward. Also the Select click falls through to selecting underlying track and closing the line. I propose consuming a plain click on a detour ring in selectAt after dismissAt without showing a"

**Call made mid-build, 12-25 11:15 (orchestrator, answering t7681's question 2):** The ledger answers again (checked just now): retry the normal command once. Leaving the lock alone was right. Question: "The full Rust suite passed. agent_cargo.py wasm waited for cores then failed before building because cores.json.lock has been held for 10 s. cores.py list got the same lock error. Can you check the shared ledger lock and tell me when to retry the normal command? I will leave the shared lock alone."

Landing 1 (the row and the ring) is its own plan, `notes/T-7681-plan-1.md`, and goes first. This is the button, for 0.5.2 (Anita's yes, 12-24), redone after `T-7681-check2.md`, with the fixes of `T-7681-check3.md` (PASS WITH FIXES) worked in.
Figures: probes in Node on the 17:39 build, not the running game. Scripts and output: `artifacts/trainworld/scratch/t7681/` (all/ and pay2.txt: stops set again; near/, use/ and geo.mjs: crossovers tried by hand; press.txt: the big save).

## Model
**One press tries the line's own stops once more, crossovers allowed, as a trial that is taken back. The question shows what that trial made. Yes puts in that same trial, never a new one.**
So the price, the crossovers and the stops in the question are the ones the player gets, also when nothing is built. This is what a hover on a stop already does: `TrackApi::dry` keeps the trial's finished edit in `stop_memo`, and any change to the network drops it.
Yes is one edit, crossovers built and paid for in it, so it all happens or none of it does.
It needs no new search, no crossover laying, no replay of crossovers, no `CrossoverOffer`, and nothing in the background. Track rule rows: none added, changed or removed; D1 and R63 hold because the search is the game's own.

## What it helps
| Of the 26 lines | |
|---|---|
| **11 helped by this landing.** Nothing built: S29 L25, C14 L60. Crossovers the game's own search finds: real-hon L34, L35, L45; S35 L64; C06 L428; S29 L54; bi25j8up L759; C19 L48; C13 L26 | "Find a shorter route" gives a question |
| **11 more have a crossover the player's own tool takes, which the game's search doesn't try**: C19 L19, L42; p8wmu5fz L31; ifh2gg37 L7; S36 L16; C16 L27; sb5dg8cm L20; ejzetvbe L35; C03 L260, L542; S29 L29 (partly) | "No shorter route found" |
| **4 have none**: ifh2gg37 L1, S36 L3, and T-7764's C22 L61, S35 L62 | "No shorter route found" |

**Why the search misses the 11 (traced for 10 of the 11, `use/`; S29 L29 wasn't).** My first plan said 10 need a crossover over several pieces, and the check took that from it. Only 3 do (C19 L19, C19 L42, ifh2gg37 L7). On 7 the train runs past the junction, reverses on open track and comes back over the new crossover, which the search never proposes away from a stop (C16 L27, sb5dg8cm L20, C03 L260 and L542, p8wmu5fz L31, ejzetvbe L35, C19 L42, which is also one of the 3). S36 L16 needs neither, and I don't know why the search misses it.
So lifting `join_room`'s one-piece limit would help 2 or 3 lines, and it would change what every stop edit lays. Left out.
**Not planned:** letting the search lay a crossover where a train reversed on open track, or placing one with the player's tool. Both turn trains around away from any stop, which R80 (a turnback goes near its platform) doesn't allow, so they need Anita's word on the rule first; the second is also a second way to place crossovers. The probes stay in `use/`.

## Build
1. **`wasm/detour.rs`, new `find_shorter_way(line)`**: `auto_crossovers` on, then `self.dry`, then `auto_crossovers` put back whatever came out (`dry` doesn't restore it). In the trial:
   a. the line's data with `d.runs` filled again by `autofill` from **its own `d.stops`**, then `commit_stop_edit`. Not `set_stops_data`: on a circle that goes through `edited_stops`, which may add stops or open the circle.
   b. **build the crossovers in the trial too**: those the line now uses that are blueprint on constructed track become built, as a second trial commit. One on blueprint track stays blueprint and costs nothing yet. Which to build, their edits and their summed price come from one helper, taken out of `finalize_line_crossovers`, which keeps using it and otherwise stays as it is.
   c. read what the question needs: `line_detours` and the trip's seconds (`cycle_cost`, as `check_detour_offer` takes them) before and after, the crossovers and their price, the new route's points, and the stops whose platform or direction changed (`line_visits` rows, before against after).
   d. **Better means** the trip is quicker and the detours are over 2 km shorter in all. Then, once `dry` has returned, the stop edit's op (`dry_single_op`, read before b) and b's edits go as one `Op::Batch`, with the placed crossovers and the price, in a new field of `StopMemo`, `shorter`. Else it answers "none".
2. **`shorter_way(line)`, the yes.** Takes `stop_memo.shorter` out and makes **one** `commit` of it with `EditMode::priced(price, price > 0)`, then `note_placed_turnbacks`. So the player pays exactly the price in the question, and if the cash is short nothing at all changes (any trains needed are in the same check). If the memo is gone, or for another line, it refuses and the app presses again by itself, so an old question is never applied.
3. **Undo.** With nothing built, the yes is one ordinary undo step. With a crossover paid for it is final and clears the undo steps, as Construct and every paid edit do today. The check proposed a recorded edit there: not taken, because undo never refunds construction (`step_paid`), so one Ctrl+Z would remove the crossover and keep the money.
4. **Worker:** query `shorterWay {line}` (the press) and op `shorterWay {line}` (the yes), which only calls `shorter_way` and answers with `crossovers` (built, cost). No `joinAfter`, no finalize. Its row in `TRAITS` is `BUILD`, **without `lineStops`**, or `world.ts#edit` would send a `finalizeLineCrossovers` after it. `world.ts#edit` says "Built 1 crossover for ..." for this op too.
   A press runs on the clock worker, which does one thing at a time, so edits and the clock wait for it (figures below).
5. **When the button is there:** a line with a detour row, outside Edit stops, whose stops the game placed by itself. **Not on an exact line, nor one with a waypoint, a picked platform or a stop the player made one-way**: those keep landing 1's row and ring only. So nothing the player set can move (her 12-09 rule for exact lines). None of the 26 has any of these.
6. **`LineInspector`:** the button under the detour row(s), one for the line. After "none" it is off and string 9 stands beside it until the world version changes. `showCrossoverOffer` draws the new route and asks. `setOfferPreview` takes ready polylines: today's offers still make theirs with `crossoverPolyline` (4 points a crossover), this one passes the route's points, one polyline a direction, straight to `strokesFromParts`. No separate crossover curves, since the route runs over them. No = nothing kept.

## One press, measured
`set_stops` with crossovers on, once each, big save: 166 stops (line 35, the most) 655 ms; 2,482 km (line 229, the longest) 156 ms; the 63-stop loop (line 272) 58 ms. On the 11 helped lines 54 to 503 ms. The machine was busy.
None of those three lines has a detour, so they show the cost of looking, not of laying. The game's own caps hold: 32 rounds of laying (`LAY_ROUNDS`) and the search's memory limit. It is one stop edit's work, on a click, and never runs otherwise.
**Stop rule:** on each helped line and on line 35, the builder runs a press and master's `set_stops` with crossovers on, one after the other in the same run. If a press is clearly slower than that stop edit on any line, report it before landing.
Price as the game sums it: nothing on 2 lines (S29 L25, C14 L60), $1.3M to $2.6M on 8, $5.2M on bi25j8up L759; one crossover each, two on S29 L54 and bi25j8up L759. Done twice from the same save, all 11 gave the same crossovers, price and route.

## What else changes, for Anita
Of the 11 lines: another platform at one or two stops on 4 (real-hon L34, C06 L428, bi25j8up L759, C19 L48), another track at the same platform on 2 (S29 L25, C13 L26), two stops served in the other direction on 1 (C14 L60, Ankara tram 9), nothing on 4.
- Settled (Anita, 12-24: yes to both): the button can also move trains to another platform at a stop or two, or serve a stop in the other direction only. The question names those stops before you say yes. Lines where you picked platforms, waypoints or exact stops don't get the button.

## Strings (all of them, for her OK)
"Route" throughout, since "way" read oddly to her in landing 1's row (12-24).
4. Anita's OK 12-24: "Find a shorter route" (button)
5. Anita's OK 12-24: "A shorter route would save {line} {time}." (question when nothing is built)
6. Anita's OK 12-24: "Use new route" (its yes)
7. Anita's OK 12-24: "{vehicle, select, tram {Trams} other {Trains}} will use another track at {stations}." (added to the question; for another platform, or another track at the same one)
8. Ask Anita: "{vehicle, select, tram {Trams} other {Trains}} will stop at {stations} only towards {stop}." (added to the question, once per direction; {stop} is the last stop that way. She asked what "the other direction" was relative to, 12-24; her OK to this wording 12-24)
9. Anita's OK 12-24: "No shorter route found" (beside the button, until the next edit)

Reused word for word: "{count, plural, one {A crossover} other {# crossovers}} would save {line} {time} here ({price}).", the same without a price where track isn't built yet, "Build crossover" / "Build crossovers", "Keep this way", "Built {count, plural, one {1 crossover} other {# crossovers}} for {price}". Changelog (schematic): "lines going the long way around have a button to find a shorter route".

## Order and shared files
After landing 1. It is the last landing of T-7681. It changes no search and no laying, so it no longer waits for T-7447, nor for T-7727 B. Shared with T-7727 B and C: `wasm/detour.rs`, `wasm/crossovers.rs`, `clock.worker.ts`, `clockEdits.ts`, `editTraits.ts`, `protocolEdits.ts`, `en.json`, `context.json`, `track-and-service.md`; B changes `commit_order`'s arguments, which this only calls through `commit_stop_edit`. T-7667: `track-and-service.md`. The old `check_detour_offer` stays; no box after an edit.

## Production files
`trainworld/sim/src/track/wasm/detour.rs#find_shorter_way#shorter_way` (new), `trainworld/sim/src/track/wasm/crossovers.rs#finalize_line_crossovers#crossovers_to_build` (second new), `trainworld/sim/src/track/world.rs#StopMemo`, `trainworld/sim/src/track/wasm/gap_tests.rs`, `trainworld/app/src/workers/clockQueries.ts`, `trainworld/app/src/workers/clockEdits.ts#applyInner`,
`trainworld/app/src/workers/editTraits.ts#TRAITS`, `trainworld/app/src/workers/protocolEdits.ts`, `trainworld/app/src/workers/clockClient.ts`, `trainworld/app/src/game/world.ts#edit`, `trainworld/app/src/game/routeFaults.ts`, `trainworld/app/src/game/crossoverOffer.ts#showCrossoverOffer#setOfferPreview`, `trainworld/app/src/ui/inspector/LineInspector.tsx`,
`trainworld/app/src/i18n/messages/en.json`, `trainworld/app/src/i18n/context.json`, `trainworld/docs/track-and-service.md` ("Crossover offers"), `trainworld/docs/code-map.md`

## Done
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`, then `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/gates.mjs --change feature`. No existing test changes its result.
- New tests in `wasm/gap_tests.rs`: a press leaves the network, cash and undo list as they were; yes gives the crossovers, built, and takes the price the press said and no more; with too little cash yes changes nothing (route, crossovers, cash, undo steps); a route with nothing built costs nothing and one undo takes it back; a paid yes can't be undone, as Construct; an edit in between makes yes refuse; no better way answers none; a circle keeps its stop list; an exact line, a waypoint, a picked platform and a one-way stop each give no button; a removed crossover's spot isn't used; `auto_crossovers` is as it was after a press, found or not.
- `node trainworld/checks/play.mjs` on save C19 (`artifacts/trainworld/scratch/t7363/community/w995skpk-r3.save`): line 48, button, question with price and stops, the new route drawn, Build, the crossover built and only its price gone. Line 19: "No shorter route found", and the button comes back after an edit.
- Save C14 (`artifacts/trainworld/scratch/t7363/community/s2ywbca9-r2.save`), line 60: question with no price, "Use new route", one Undo puts the route back.
- **Stop rule:** if one of the 11 lines gets no question, report which before landing. The saves' paths by name: `artifacts/trainworld/scratch/t7491/saves.json`; real-hon is `trainworld/data/packs/real/hon.save`.

## Goals and estimate
Track 4 and 9: no edit is refused more than before, and nothing is laid before the player has read its price. S1 still untrue; this helps it. No edit does more work. One kept value, in a memo every change already clears. Stops and waypoints: the press refills stops only, and a line with a waypoint has no button, so waypoints need no twin of this. Deletes: none; about 180 lines. About 90 minutes, Opus.

VERDICT: simplest. The hover's own trial, asked for by a click and put in whole by a yes.
