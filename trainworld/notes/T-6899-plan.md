# T-6899 plan: converting a 0.4 save lists the stations that lost their passing tracks

**Call made mid-build, 12-17 21:30 (orchestrator, answering t6899's question 1):** That failure was your tree's copied registry.json (the main tree's uncommitted one: Toronto first, no nyc); I reset it to your tree's HEAD a few minutes ago. Stop your game and Vite, start them again (play.mjs start on Berlin), then reload the United Korea held save for the one screenshot. No probe in checks/ (one-off scripts go in artifacts/trainworld/scratch/t6899/). If it still fails after a clean restart, report with the page log's last lines. Question: "T-6899: play.mjs status reports :6150 nyc failed. Both reload of the United Korea held save (7 lost stations confirmed in WASM) and reload berlin immediately return startup load failed, its script did not arrive, started twice, 129 s. Can you restart the hosted game on Berlin or should I use a temporary checks/t6899-probe.mjs with lib/play against the hosted Vite for the one screenshot? I prefer the temporary check if Vite is still running."

**Call made mid-build, 12-17 21:32 (orchestrator, answering t6899's question 2):** Correction to my last answer: your run's rules allow your own browser check at the probe path it names (checks/t6899-probe.mjs), so yes: use it with lib/play.mjs against your hosted Vite (its registry.json is reset now), load Berlin then the United Korea held save, take the one screenshot, and delete the probe before you report. Question: "T-6899: my launch explicitly forbids play.mjs stop, start and serve because processes end with the call. Please restart my failed hosted game on Berlin from your side for :6150 so I can run play.mjs reload on United Korea. If you cannot restart it please advise an allowed way to get the screenshot."

**Call made mid-build, 12-17 21:44 (orchestrator, to t6899):** Neon code and text review: VERDICT PASS, TEXT ok (trainworld/notes/T-6899-review.md; fix any real non-blocking finding after checking it against the code). The Helsinki day-75/77 held-saves failure is a fault already on master (T-6930, being fixed separately), not yours: don't chase it. Left for you: the one screenshot of the update card on the United Korea held save (day 1737), using your temporary probe at the path your run names (your tree's registry.json is reset now; restart your Vite first), then delete the probe and report Fate: done with the screenshot path in artifacts/trainworld/review/t6899/.

**Call made mid-build, 12-17 22:15 (orchestrator, answering t6899's question 1):** Yes, inside your temporary probe only: treat the known opening I5 banner on that save the way play.mjs does (it is a master issue on that old save, not yours), still fail on any new banner, and log the dialog text and the conversion's station list. Don't change lib/play.mjs or any standing check. One retry; if the card still doesn't show, report with that log. Question: "United Korea day 1737 opened with I5 parted rails since opening, worst line 126 pieces 9664 to 9663. The temporary probe timed out waiting for 7 stations and lib/play failed on close because of that opening banner. May I match play.mjs handling of known opening banners while still failing on new ones, and retry the screenshot with logging of the actual dialog and conversion source? I recommend yes as the banner is unrelated to reporting."

Written against master 106373aba. Read only; nothing run. Findings behind it: notes/discord-passing-tracks-2026-12-17.md.
Builder: Astra (sim and app). One landing, about 45 min.

## Simplest model and invariant
- **Invariant:** after a load, every station that carried the old `PASSING` bit where it drew something (a piece of two
  or more tracks) either has real passing tracks or is named on the save update card. Nothing is dropped unseen.
- **Model:** `lay_old_passing` is the one place that knows which stations it could not lay, so it returns that list
  instead of a count. The load hands it to the save update card through the channel the card already reads
  (`TrackApi::load_changes`, a `[kind, id, value]` triple list), as one more kind. No new message, no new card.
- **Why nothing simpler:** the count alone can't name stations; working the list out again in the app would mean
  re-deriving which stations had the bit, which the load has already cleared.
- **Which card:** the brief's "Converting save from v0.4" card is the loading card, which is gone when the game opens.
  The list goes on the card that follows it, the save update card ("Your save was updated for v0.5."), which already
  lists lines that stopped or got free crossovers, so the player can find the stations after loading.
- **Not listed:** a station whose bit did nothing in 0.4: its piece has one track (as `loops::wants_loop`'s `single`
  reads it), it is on a passing loop (`loops::on_loop`, the loop `lay_old_loops` just laid stands in), or it already has
  passing tracks (`station_passing_state > 0`). This is the reading of the doc comment on `lay_old_passing` ("single
  track, where the bit did nothing"), decided once at the top of `lay_old_passing` before the bits go.
- **Track rules:** none added or removed. `docs/track-and-service.md` "Passing tracks" holds how they shorten; this only reports the stations where none fit.

## Changes
- **sim/src/track/passing.rs `lay_old_passing`:** returns `Vec<u32>`, the stations that had the bit (minus the "not
  listed" ones above) and got no passing tracks: all of them minus the stations the kept batch edit took (`batch`'s Ok
  list) and those `lay_one_passing` laid. So it covers both refusals in `passing_ops` and lines that would break. Sorted. The doc comment says what is returned. `passing_batch` and `lay_one_passing` unchanged.
- **sim/src/track/world.rs `TrackWorld`:** `load_no_passing: Vec<u32>` beside `load_routed`, a take-once handoff, same
  doc style. **world/load.rs `opened`** (struct literal) starts it empty; **`reload_with`** extends it with
  `lay_old_passing`'s list (extend, not replace: the second `reload_with` in `TrackApi::load` finds no bits and adds none).
- **sim/src/track/wasm/mend.rs `MendOut`:** `no_passing: Vec<u32>`, the stations, in id order.
- **sim/src/track/wasm/saves.rs `TrackApi::load`:** take `self.w.load_no_passing` into `self.mend.no_passing` beside
  the `load_routed` take. **`load_changes`:** after the line kinds, `[5, station, 0]` for each station still a station
  (`node_ok` and `is_station`); update the doc line ("kind 5: a station node, not a line"). Kinds 1 and 3 are unused;
  5 is new so a reader can't confuse it with an old meaning.
- **app/src/game/ui.ts `AskRow`:** `stations?: number[]` (track node numbers) beside `lines`.
- **app/src/ui/ToolNotes.tsx `changeRows`:** `case 5:` a row with the `station` icon, text `toolNotes.changesPassing`
  with the count, `stations` set and `lines` empty. **`Ask`:** a row with `stations` lists each by name, no chip, in the
  same `confirmation-lines` list markup as `ConfirmationLines` (one list component taking either, not a copy). Names:
  `stationsByNum(w)` then `stationNames(w)` by its id, as the stations list shows them. The row's React key becomes its
  kind or index, not its icon (two rows may share an icon later).
- **app/src/i18n/messages/en.json, context.json:** the new key (below).
- **docs/ui-panels.md "Save update card":** add "stations that lost their passing tracks" as the last group, listed by
  name; and check the sentence's "loops made one way": `changeRows` has no such group today (kinds 0, 2, 4), so drop it
  if that is so. **docs/track-and-service.md** (the `PASSING` bit paragraph, near `TrackWorld::lay_old_passing`): "where it
  fits" gains "; the stations where it doesn't are named on the save update card".
- Changelog: one item, area saves (or the closest), `--fix`: converting a v0.4 save now names the stations whose passing
  tracks couldn't be kept.

## Player text (new or changed, old -> new)
- (none) -> `toolNotes.changesPassing`: "{count, plural, one {# station lost its passing tracks} other {# stations lost their passing tracks}}"
  - context.json: "Heading above stations whose passing tracks from v0.4 couldn't be laid as real track when the save opened."
- Reused unchanged: `toolNotes.changesLead` "Your save was updated for v0.5. Trains need real track to turn back now."
  and `modal.close` "Close".

## What the player will see
Opening a v0.4 save where some stations' passing tracks can't be laid as real track: the save update card that
appears after loading has one more group at the bottom, "3 stations lost their passing tracks", with the three station
names under it. They can find those stations and add passing tracks again from the station's Passing tracks upgrade
(it may still refuse where there is no room). A save that keeps all of them shows no such group; a save where that is
the only change still shows the card, with the same lead line as today.

## Not asked for
- Should a click on a station name in that list fly the map to it? I'd like it (the line rows don't do this today, so it
  would be new for both). Out of this build until she says.
- When the card lists only stations, its lead's second sentence ("Trains need real track to turn back now.") is about
  turning back, not passing tracks. Keep the one lead for every case (my pick), or a shorter lead when no line changed?

## Readers, from a search
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `lay_old_passing` return | world/load.rs:132 (discards it today); overtake/tests.rs:517 (asserts 0) | passing.rs |
| `load_routed` (the new field sits beside it) | world.rs:390; world/load.rs:24, :84; wasm/saves.rs:241; mend_tests.rs:237 | world/load.rs |
| `MendOut` | wasm/mend.rs:11; wasm/saves.rs:177 (reset), :304-328 | wasm/mend.rs |
| `load_changes` | app/src/workers/clockMain.ts:821 (v0.4 source only); sim tests balloon_tests.rs:516, loop_way_tests.rs:49, :52, :57, mend_tests.rs:78, :190, :254 | wasm/saves.rs |
| `changes` in the loaded message | protocolState.ts:887; clockClient.ts:978, :1191; ui.ts:401 `loadChanges`; ToolNotes.tsx:262; checks/lib.mjs:146 (waits for it to be empty) | clockMain.ts |
| `AskRow` | ui.ts:383; ToolNotes.tsx:241-257, :74 | ui.ts |
The existing tests compare whole `load_changes` lists on saves with no passing bit, so they don't change.

## Deletes
- The discarded count at world/load.rs:132 (the call becomes the handoff's source).
- The stale "loops made one way" words in docs/ui-panels.md if `changeRows` confirms there is no such group.

## Edit time and derived state
- Load only, once per load, linear in stations carrying the old bit. Nothing per edit or preview.
- Derived state: one take-once handoff (`load_no_passing` into `MendOut.no_passing`), read once by the app after load,
  like `load_routed`. Nothing to keep in sync.

## Tests and done command
- **overtake/tests.rs `joint_station_with_uneven_layouts_refused_passing_tracks`:** the uneven joint station is returned
  (the list is that one station; the bit still cleared).
- **New `t6899_lost_passing_tracks_reach_the_update_card`** (overtake/tests.rs or a wasm test beside mend_tests.rs):
  the same refused station built on a TrackApi's world as the test above does, plus one station on single track with
  the bit; save and load through `TrackApi` the way `t6400_load_routed_line_gets_the_edit_crossovers`
  (mend_tests.rs:208) does. `load_changes()` holds `[5, refused, 0]` and nothing for the single-track station.
- Commands: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`; `npm run check --prefix trainworld/app`;
  `node trainworld/checks/held-saves.mjs` (the load path changes); `node trainworld/checks/gates.mjs --change fix`.
- **Game run (budget: app logic, typecheck plus 1 game run):** a held v0.4 save whose conversion drops at least one
  station (held-saves.mjs's list; the Rust load of each prints its count if needed), opened on the builder's own Vite,
  one screenshot of the card. If no held save drops a station, say so and skip the run; the Rust test covers the list.

## Production files
- trainworld/sim/src/track/passing.rs#lay_old_passing
- trainworld/sim/src/track/world.rs#TrackWorld
- trainworld/sim/src/track/world/load.rs#opened#reload_with
- trainworld/sim/src/track/wasm/mend.rs#MendOut
- trainworld/sim/src/track/wasm/saves.rs#load#load_changes
- trainworld/sim/src/track/overtake/tests.rs#joint_station_with_uneven_layouts_refused_passing_tracks#t6899_lost_passing_tracks_reach_the_update_card
- trainworld/app/src/game/ui.ts#AskRow
- trainworld/app/src/ui/ToolNotes.tsx#changeRows#Ask#ConfirmationLines
- trainworld/app/src/i18n/messages/en.json, trainworld/app/src/i18n/context.json
- trainworld/docs/ui-panels.md, trainworld/docs/track-and-service.md

## Goals
None made less true. Track 3 and 4 untouched: nothing is laid that wasn't before; this only reports what is refused.
Cousin left alone: `lay_old_loops` refusals leave the station's two platforms on single track and are retried on the
next load (save-upgrade-boundary-fable-review.md), so nothing is lost there.

## Estimate
About 45 min of Astra: about 60 lines sim, 40 app, two tests. Similar: T-6244 (the converting card's counts, sim and app,
+100/-28) took 75 + 11 min in two Sonnet runs; this is smaller and copies the `load_routed` handoff.

VERDICT: simplest
