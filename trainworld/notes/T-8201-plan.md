# T-8201: a line with an end loop shows its real headway (track lead, 12-28; third version)

Anita, 12-28, on loop lines run both ways: "its obvious that its kinda just running the line twice. and it would be nice if we kinda hid that in 2 ways. first by making the headway halved [...]". Her other ask is T-8200 (`notes/T-8200-plan.md`), which lands first. [R] read. Nothing was run.

**A line's headway is the gap between its trains where they all run.** On a loop whose two sets share track in the same direction (`loop_meet`) that is the shared part, so 8 trains and a 60 minute lap read 7.5 min, not 15.
Version 1 converted in the panel (about ten places, `T-8200-check1.md`). Version 2 changed what divides the round trip in the sim (about as many, `T-8201-check1.md`). What both checks show: everything inside the sim works per set, and that is fine. So:
**The stored headway is the one shown; the sim reads it per set, through the one reader it already has.**
1. [R] Every read of a chosen headway inside the sim goes through `Network::auto_of` (`net/service.rs` ~191; `auto_at` calls it), or the weekend's reader (~245). Both give the per set headway: the stored one times 2 where the line's sets meet, else as stored. So `fleet_for`, `running_place`, `place_tph_in`, `snap_once`, `count_caps`, `pattern_tph`, `end_gap` and `round_trip_at` don't change.
2. Whether they meet is `LineSvc::loop_meet`, which `Network` can't see. One flag per line on `Network`, written where the service is built, before the counts are settled; not saved. A line that breaks keeps its last flag until it runs again.
3. **Writers** store what is shown: the player's edits as typed; `set_auto_of` halves what the sim settled per set (the snap to what the track allows).
4. **Out to the app**, in the sim's answer rows only: a rate used as a headway (`rows.tph`, `restTph`), the least headway the track allows (`row_limits`), and the trains first guessed for a typed headway (`row_headways`, `set_auto_headway`: use `fleet_for` with both ways around). One helper for the factor. Each reader of `rows.tph` in the app: say whether it wants the headway or the trains per direction (a tooltip "trains an hour each way" keeps the latter). The round trip, one lap's time and the average speed keep the real round trip; where the app itself divides the round trip by trains (`schedule.tsx`, `world.ts`) it takes the same factor from `LineStats`.
5. The nudge and the offset steps (`nudge.rs`, `OffsetCell`) stay per set: they shift one set's trains.
6. **Switching One way / Both ways** then keeps trains and headway on these lines, as a lap / headway is the count both times. A ring stays as today.
7. **Saves:** a new level. Below it, once after the services are built and before counts are settled (`rebuild_service`), every non-zero stored headway of a line whose sets meet is halved: day rows, extra periods, weekend ones, also on a line now set by trains. A broken line: an end loop run both ways by its stored kind. Pasting an old clip goes through the same step. An odd number of seconds: round to the side that keeps the line's trains; at least 1.
8. Held saves: trains the same before and after in every row of every line. **Stop and report** if more than rounding differs.
9. A new line, or one that gets such a loop later, keeps the headway it has: about half the trains it would get today.
10. On the loop itself trains come that often counting both ways around. The headway's hover says so on these lines only. Draft: "On the loop, trains alternate direction". On the string list for her.
Rings, buses, ferries: never meet, nothing changes. Exact schedules keep a count per set.
**First step:** list every direct use of `line_auto`, `line_x.auto` and `weekend_headways` that doesn't go through the two readers (saves, copy, undo, hashes are fine as stored). If one does arithmetic with it, move it to the reader.
**Test** (`docs/track-and-service.md` 6.3, headways): in `balloon_tests.rs`, extending the end loop test near 623: set by headway h, the gap at a shared stop is h; switched to one way and back, the same trains; a limit from the track shows as the shared gap; a ring as before. One game run on that shape drawn the player's way: the panel's figure against the station timetable's departures at a shared stop; if it doesn't reproduce in 2 runs, stop and report. `agent_cargo.py test --full`, typecheck. Budget row: sim. Opus, about two hours.

## Production files
sim/src/track/net/service.rs, sim/src/track/net.rs, sim/src/track/net/store.rs, sim/src/track/service/build.rs, sim/src/track/world/settle.rs, sim/src/track/world/load.rs, sim/src/track/save.rs, sim/src/track/wasm/schedule.rs, sim/src/track/wasm/service.rs, sim/src/track/wasm/saves.rs, sim/src/track/wasm/snapshot.rs, app/src/game/types.ts, app/src/game/world.ts, app/src/workers/stateRows.ts, app/src/workers/stateRowsParts.ts, app/src/workers/protocolState.ts, app/src/ui/inspector/schedule.tsx, app/src/i18n/messages/en.json, app/src/i18n/context.json, docs/track-and-service.md, wiki/scheduling.md

VERDICT: simplest (the headway means one thing for the player; the sim keeps its model and reads it through its one reader)
edit time: same
derived state: one flag per line on `Network` (its two sets meet), written where the service is built
visible: as asked; switching such a loop's direction keeps its trains and headway; a new one gets about half the trains
goals: none less true (Saves 1: old lines keep their trains)
