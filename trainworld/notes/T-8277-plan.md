# T-8277 plan: older games' lines that turn past their last stop

Read on 12-29: master and landing 6 of T-7911 (origin/claude/t-7911-m6, 5f2b463f9). Nothing was run. Figures are from `T-7751-count-l3-result.md`, counted 12-28 before T-7911.

## What is left of the 27 after landing 6: all 27
- By reading; not counted again. (T4B on the big save, whose crossover saved nothing, was never among the 27.)
- **Opening a save doesn't touch them, by design.** Only lines whose way there and back don't join get crossovers on loading (`mend_old_cycles`, `try_turns`); these all run. Landing 6 says it outright: `lit_turns` stops at `load_repair`. Landing 3's `light_old_ends` changes the list of platforms, no track.
- **What cures them today:** any edit of the line's stops, platforms or waypoints with Auto-build crossovers on (`lay_edit`). At a Terminal, a track edit nearby may do it too (`relay_broken`); the count doesn't say which of the 27 end at one.
- The offer the game has (`check_detour_offer`) comes only after a line's own edit, and from 120 s or 1.5 times the length. Three of the 27 reach 120 s: TX in New York (922 s, turns 17 km on), Yellow Line in Sao Paulo (181 s, 1.3 km), AX (164 s, 1 km).

## Worth doing? Not now: I would close it
- 27 of 869 lines, in 7 games, half of them in one. The usual gain is 65-105 s, about 3-4% of the round trip. What a player sees is trains running 50-225 m past the last stop.
- It dies out: in the three new-game scenes nothing was left to lay, and one stop edit cures an old line.
- **An offer that comes by itself is dear.** The cheap estimate can't be shown: it also promised a crossover in 75 rows where none could be laid or used. Only laying it on trial tells, up to 80 G on the big save, for each such line on opening or on each look at a panel.
- **An offer on a click is cheap, but often finds nothing:** 66 of those 75 rows turn past their last stop too, and would show the same button.
- Against closing: three players reported it, and it was brought back on 12-29 for that. If it stays, build the version below at P4. Whether to drop it is the track lead's call.

## The small version, if it is wanted
**The rule:** where a running line turns back past its last station, its panel says so and has a button that looks for a crossover. The offer is what a stop edit would lay (over 20 s saved, D1), and money is spent only on the card's Build button.
1. `wasm/crossovers.rs`: `offer_line_crossovers(line)` leaves the same question an edit leaves (`OfferState::Detour`), with no hops from before and a mark that the player asked. It changes nothing and makes no undo step.
2. `wasm/detour.rs` `check_detour_offer`: when asked, over 20 s saved on the trial laying replaces the 120 s and 1.5 times test. The rest stays: lay, measure, price, take off again.
3. App: an op `offerCrossovers`, answered as an edit that changed nothing (`noop`, no undo step). Today that branch of `clock.worker.ts` answers before the offer is read, so it must read it too. The card, preview, Build and undo are the existing ones. With no offer, `world.ts` shows a note.
4. `LineInspector.tsx`: a row under the long-detour rows, for each end whose stored reason is `END_WHY.past` (`endWhys`). No new query and nothing kept in sync. That reason is set only where the station has a second platform on that track.
- Stops and waypoints: a waypoint is never a line's end, so nothing there. Works with Auto-build crossovers off as well, where new games can have such lines too.
- **Strings, new, for review:** "Trains turn back past {station}." (trams: "Trams ..."); button "Look for a crossover"; note "No crossover here would save {line} more than 20 s." Reused: "A crossover would save {line} {time} here ({price}).", "Build crossover", "Keep this way".
- Same as before: all of `detour_tests.rs`, `t5415_tie_break_15s_25s`, and every edit's own offer. No expected result changes. One new test in `detour_tests.rs`: a line made with automatic crossovers off that turns past its stop: nothing without the click, an offer with it, built track and cash the same until accepted (D1; its row gets a sentence).
- Work: nothing at opening or in any edit. A click costs one search and laying, like the same line's stop edit.
- Proof: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test detour`, then `... agent_cargo.py wasm`, `npm run check --prefix trainworld/app`, `node trainworld/checks/i18n.mjs`, and one game run on player-big: line N6, click, card, build, undo.
- Docs: `track-and-service.md` "Crossover offers", `ui-panels.md`. Changelog, track: "a line whose trains turn back past its last station has a button to look for a crossover".
- About +70 production lines, 75 min, Astra. Waits for T-7911 landing 6 (same files) and her look at the strings.

## Production files (small version only)
- `trainworld/sim/src/track/wasm/crossovers.rs#offer_line_crossovers`
- `trainworld/sim/src/track/wasm/detour.rs#check_detour_offer`
- `trainworld/app/src/workers/clock.worker.ts#readOffer`
- `trainworld/app/src/workers/protocolEdits.ts#EditOp`
- `trainworld/app/src/workers/clockEdits.ts#offerCrossovers`
- `trainworld/app/src/workers/editTraits.ts#offerCrossovers`
- `trainworld/app/src/game/world.ts#edit`
- `trainworld/app/src/ui/inspector/LineInspector.tsx#LineInspector`
- `trainworld/app/src/i18n/messages/en.json#lineInspector`
