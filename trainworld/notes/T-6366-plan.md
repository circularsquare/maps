# T-6366 plan: lines over 5% longer after an old save converts get a row on the save update card

Written 12-14 against master bac5c0014, read only; nothing was run. Paths are under `trainworld/` unless they start with
`artifacts/`. Her 12-12: "flag any old line that comes out more than about 5% longer after a save is converted. can go in
the same like conversion flag thing. we can test our repository of player saves for data points too." The card is
T-6305's, landed as a404df26b. The row with a +% per line was in the ack she answered "yep" (a-2026-12-13-7).

## Simplest model and invariant
- **Invariant:** a running rail line is in the longer row exactly when one round trip of its trains is over 1.05 times the
  round trip its saved path gave in 0.4. The load works both lengths out from the save; nothing is stored in the save,
  and the app works nothing out.
- **Before, read at load:** a 0.4 save holds each line's outward path, piece by piece, and 0.4's own line length was the
  sum of those pieces (v0.4.7.4 `service.rs#build_run`). The load still has that path and the pieces' lengths right after
  its first derive, before any step changes a line. The same point already fills `load_routed`.
- **0.4's return was never saved.** 0.4 ran the outward path backward where every piece ran both ways and the return's
  stops were on it, and searched for a route otherwise (v0.4.7.4 `perdir.rs#back_run_of`). So:
  - outward path retraceable (the tracks of each piece on it, taken together, run both ways, and every stop is a node of
    the path): the return is as long as the outward run. Compare out plus back with out plus back. Testing only for a
    track running the other way would pass a one-way single that the path runs against. `partner_entry` is too strict
    here: the odd track of three has no partner, though 0.4 retraced such a piece;
  - not retraceable (one-way track, a stop only the return serves): 0.4's return is unknown. Compare the outward runs alone;
  - the save holds a return (a build after 0.4): use it.
  - Pieces are summed with `entry_len`, once each is known to be live, so a piece cut by a station counts only its part.
- **After:** the settled service's run lengths (`LineSvc.runs[r].len`) at the end of `load`, where `record_stopped` already
  reads `running`. Today's path entries can't be summed instead: a turn past a station uses only part of a piece
  (`shunt_window`), so a 300 m turn on a 5 km tail would count as 10 km.
- **Why nothing simpler:** the line panel's length is the outward run only, so a detour on the way back would be missed.
  Comparing inside the mend would miss lines that the load fill, `reroute_against_ways` or the relay moved.

## What counts as the same line
The line's id: a load never renumbers lines, and T-6305's rows rely on the same thing.
- **Stopped:** only in the stopped row. A line that isn't running has no length to compare.
- **Loses or gains a stop:** still the same line; whole round trips are compared, whatever the stops.
- **One way now** (a loop the load made one way, one that already was, a balloon): one lap against one lap (the outward
  runs), so losing the second lap is never a change in length. `record_longer` decides this by the service's `one_way`
  flag: such a line's second run is a copy of its first, not empty (service/build.rs). A loop the load made one way is in
  the one way row only, unless the lap itself grew over 5%, which is a second, separate fact.
- **Free crossovers or v0.4 turning:** may share a line with the longer row, as docs/ui-panels.md allows today ("A line
  can appear in more than one group"): one says what was laid, the other what it did to the trip.
- **Not compared:** buses, ferries, a line with no saved path or a saved path over a piece that is gone.

## One landing
The measuring step needs the same two lengths as the row, so they land together: the row is about 70 lines, and the
held-saves run is a temporary test over the same record. No split.

## Changes
- **sim/src/track/world.rs `TrackWorld`**: `load_lens`, beside `load_routed`: per line, the saved outward length and the
  return's where known.
- **sim/src/track/world/load.rs**: `loaded` starts it empty. `reload_with`, only when `load` and only if it is still empty
  (`pin_station_runs` reloads a second time), fills it after the first derive and before `home_saved`, through one new
  helper `saved_lens` in the same file, which holds the retrace rule above.
- **sim/src/track/wasm/mend.rs**: `MendOut` gains `longer` (line, growth in per mille). New `record_longer` beside
  `record_stopped` compares and keeps growth over the share, longest growth first, then line id. The share is one named
  constant whose comment names the string key that says "5%".
- **sim/src/track/wasm/saves.rs `load`**: calls `record_longer` right after `record_stopped`, under the same condition that
  fills `ran` (one shared bool, not the test written twice). `load_changes` emits kind 1 after the stopped lines; its doc
  comment stops calling kind 1 reserved.
- **app/src/game/ui.ts `AskRow`**: its `lines` may carry a short note after the name.
- **app/src/ui/ToolNotes.tsx**: `changeRows` reads the triple's third number and gets a case for kind 1 (icon `route`,
  which exists); `ConfirmationLines` draws the note after the name in the muted colour. The removal box's
  `{ line, text }` rows stay as they are.
- **app/src/i18n**: the key in en.json and its note in context.json. Other languages follow the translation pass, as
  T-6305's keys did.
- **docs/ui-panels.md "Save update card"**: the longer row in the order, and what it compares in one sentence.
- No change to the worker message, `clockMain`, `clockClient`, the level gate or checks: the triples already pass through.

## Strings (new, for her review; after Neon's text check in notes/T-6305-check.md)
- `toolNotes.changesLonger`: "{count, plural, one {# line is over 5% longer} other {# lines are over 5% longer}}"
  - reads "1 line is over 5% longer", "3 lines are over 5% longer". No period and no hover, like the stopped and crossover rows.
- After each line's name: "+7%", a whole percent from `tNumber` with a plus sign, no key.
- Unchanged: the lead "Your save was updated for v0.5. Trains need real track to turn back now.", the other rows, the buttons.

## What the player will see
When a 0.4 save opens, the card that already lists stopped lines, v0.4 turning, one way loops and free crossovers has one
more row, second from the top, under the stopped lines: the route icon, "3 lines are over 5% longer", then each line's chip
and name with "+12%" after it, longest growth first. The row is left out when no line grew that much. If it is the only
change, the card opens with just that row. A short line whose trains now turn around on track past its last station can be
listed, since its trains do run further. The map, the lines and the rest of the card stay as they are, and a v0.5 save
still opens with no card.

## Held saves (the data points)
- **Saves**, all from 0.4 or older, under `artifacts/trainworld/`. Community saves at level 41: Asahikawa days 212 and 324
  (`scratch/t6179/fetched/`), Korea day 1737 (`scratch/t6243/fetched/`), Singapore day 292 and world sandbox day 73
  (`feedback/discord/bug-reports/1581766209769054360-1-...`, `1579565518879457281-2-...`). Older: `t3939-standin-13zones`,
  `t921-montana-4lines`, `hongkong-tram-bus-day3`, `belgrade-df9whrkk-r1` (`perfbench/saves/`). Melbourne, Sao Paulo and
  boblovespi's saves were already converted, so they have no 0.4 length. `asianita-day568` is a stress save: left out.
- **Method:** the worker copies them into its scratch folder. A temporary ignored test loads each through `load_real`
  (`mend_tests.rs`) and prints per line: 0.4 length, length now, growth, outward alone or round trip, and the rows it is
  in; per save: rail lines, compared, over 5%, over 1%, compared on the outward run alone. It leaves the tree before
  the report; a copy stays in `artifacts/trainworld/scratch/t6366/`, as T-6337's probe did.
- **Check of the 0.4 figure:** `scratch/t6337/old.mjs` already loads these saves in v0.4.7.2's own sim. A copy in the
  worker's scratch prints each line's `lines_info` length and, where `line_back_path` isn't empty, the return's from
  `edges_info`. The two should give the same lines over 5%.
- **Record:** one table in notes/T-6366.md, and the totals in the report for Anita.

## Readers, from a search (file:line on master)
| Thing | Readers | Owner |
|---|---|---|
| `load_routed` (`load_lens` sits beside it) | world.rs:389; world/load.rs:17, :76; wasm/saves.rs:244; mend_tests.rs:180, :220 | world/load.rs |
| `reload_with(_, true)` | world/load.rs:18; wasm/saves.rs:186 | world/load.rs |
| `MendOut` | wasm.rs:288; mend.rs:11, :110-112, :147-155, :204, :216, :359; saves.rs:168, :177, :290-314; snapshot.rs:300; mend_tests.rs:160, :404-422, :482, :964, :1009, :1086-1093 | wasm/mend.rs |
| `load_changes` | clockMain.ts:796; mend_tests.rs:27, :122, :162, :165, :237, :388, :391 | wasm/saves.rs |
| `changes` triples | protocolState.ts:870; clockClient.ts:1030-1032, :1208; ui.ts:403; ToolNotes.tsx:240-246, :262-271; checks/lib.mjs:142, :146 | wasm/saves.rs |
| `AskRow` | ui.ts:385, :397; ToolNotes.tsx:4, :74-80, :240, :247 | game/ui.ts |
| `ConfirmationLines` | ToolNotes.tsx:33, :72, :80 | ToolNotes.tsx |

## Deletes
- The "reserved" note on `load_changes`. Nothing else: no code is replaced.

## Edit time, load time, derived state
- **Edit, preview, frame:** nothing. The fill is behind `load`, which edits never set.
- **Load:** one pass over each line's saved path and one comparison per line. No geometry is fitted again and no route is
  searched, so it should not show beside a repair that takes minutes.
- **Measured:** `t6179_day324_loads_in_time` on day-324, the tree and a master reference tree back to back in one session,
  by the orchestrator's builder (day-324 took 141-146 s in notes/T-6337.md). The repair load's own goal stays about 5
  minutes; Korea's load time is printed by the held-saves test.
- **Derived state: none.** `load_lens` is taken once per load, `longer` is written once; neither is saved or updated by edits.

## Tests and done commands
- **`t6366_longer_lines_are_listed`** (mend_tests.rs), on the fixture in `t6400_load_routed_line_gets_the_edit_crossovers`
  (stations at 2,500 and 5,500 m, the only crossovers 2 km past them, automatic crossovers off). It must show that line 0 is
  listed as kind 1 with the growth its run lengths give, that the untouched line 1 isn't, and that saved and loaded again
  nothing is listed. Share the fixture through a helper, not a copy.
- **`t6332_old_ring_on_one_way_track_loads_one_way`** (loop_way_tests.rs) also shows that the ring made one way is in kind 3
  and not in kind 1.
- **`t6305_partway_turn_that_loses_service_is_reported`** stays as it is: a stopped line is listed once.
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6366`, then `agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`; `npm run check --prefix trainworld/app`; `node trainworld/checks/i18n.mjs`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test <probe> --save <copy in scratch> --ignored --nocapture --secs 900`
- After the code is written, a fresh `codex_agent.py` run on the tree opens the held save with the most longer lines (day-212
  if it has any: it loads in 4 s): the card's row matches the `loaded` message's kind 1 triples, one screenshot at
  1400 px and one at 390x844.
- `node trainworld/checks/gates.mjs --change feature`
- Changelog (area track, `--note "extends c633"`): "The card for an old save also lists lines that came out over 5% longer."

## Stop rules
- An exact `load_changes` assertion (mend_tests.rs:237, :388) gains a kind 1 triple: stop and report the line's two lengths.
  If they are right the assertion is narrowed to the other kinds; the share is never raised to make it pass.
- A line is over 5% by the load's 0.4 length but not by v0.4.7.2's own, or the other way around: stop and name it.
- Day-324's load is slower than master's by more than two master runs in that session differ from each other: stop.
- The card's row and the `loaded` message disagree: stop.

## Not asked for (none of it is built)
- Should a line also be flagged at 500 m or 1% longer, as weik suggested? The held-saves table will show how many lines that adds.
- Should the line's own panel keep a note about the longer trip after the card is closed? The card shows only once.
- Should each line's hover in this row give both lengths ("18 km, was 16 km")?

## Production files
- trainworld/sim/src/track/world.rs#TrackWorld
- trainworld/sim/src/track/world/load.rs#loaded#reload_with#saved_lens
- trainworld/sim/src/track/wasm/mend.rs#MendOut#record_longer
- trainworld/sim/src/track/wasm/saves.rs#load#load_changes
- trainworld/sim/src/track/wasm/mend_tests.rs#t6366_longer_lines_are_listed#t6400_load_routed_line_gets_the_edit_crossovers
- trainworld/sim/src/track/wasm/loop_way_tests.rs#t6332_old_ring_on_one_way_track_loads_one_way
- trainworld/app/src/game/ui.ts#AskRow
- trainworld/app/src/ui/ToolNotes.tsx#ConfirmationLines#changeRows
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/ui-panels.md, trainworld/notes/T-6366.md

## Estimate and builder
T-6300 (a sim getter, a message field, a panel addition: +58 lines) took 16.6 min and T-6305's main run 15.0 min
(agent-tokens.jsonl). This is about 70 lines plus tests, a WASM build and about 15 min of held-saves loads: **about 60 min
of one agent. Builder: Gemini Neon** (nearly all the judgement is in `sim/`); the screenshots are the separate run above.

VERDICT: simplest
