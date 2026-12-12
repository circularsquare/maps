# T-6239 plan: Settings has a Redraw legacy stations button under Game

Written 12-11 against master bc153582a. For after the v0.5 beta. Nothing here was run. Paths are under `trainworld/`.

Her 12-11: "lets actually add a settings button under 'game' thats like 'redraw legacy stations' that just runs it
again", and "i often dont see it when opening community saves".

## Simplest model and invariant
- **One redraw, two doors.** The load question's Redraw all already runs the whole redraw: the `upgradeAllLegacyStations`
  edit (`upgrade_all_legacy_stations`, sim `track/wasm/stations.rs`: free, every legacy station with room, one undo
  step, returns upgraded and failed counts) and then the result notice. That body moves out of the question into one
  exported function, `redrawLegacyStations`, in `app/src/ui/ToolNotes.tsx`. The question's Redraw all and the new
  Settings button both call it. Nothing else changes in Rust, the worker or the save.
- **Invariant:** the Settings button shows exactly when the open game has a station with `legacy` set (read from
  `world.value.save.stations` at render, as the load question counts them), and pressing it does what Redraw all
  does. No stored flag decides whether the button shows.
- **The asked flag** (`legacyAsked` in the save) keeps one meaning: "this player has had the offer". The shared
  function calls `markLegacyAsked()` too (idempotent: the worker sets it only when unset), so a player who redrew from
  Settings in a Community view and then saved is not asked on the next open about the stations that had no room.
- **Why nothing simpler:** the redraw already exists; the only new thing is a second caller, and a shared function is
  the least that keeps one copy. Re-showing the load question from the button (same size of change) would add a
  confirm the station panel's own "Redraw legacy station layout" does not have; kept as the fallback if she wants
  the count shown before it runs.

## Decisions
- **No legacy stations: hidden, not disabled.** docs/ui-panels.md "Look": panels show what can change, no
  explanatory notes. The station panel's legacy button and Settings' own sandbox switch and Tutorial row are hidden
  where they do nothing. Disabled would need a hover string saying there are none, which tells the player nothing they
  can act on. The Game section only has this row in a loaded game (the `moneyState` branch of `GameMode`).
- **No confirm; Ctrl+Z undoes it.** The edit is free and is one undo step. The station panel's per-station redraw
  runs at once with no confirm (`upgradeLegacy` in `StationInspector.tsx`). Settings asks first only for what can't
  be undone (sandbox) or where one click has two meanings (Name new stations after their complex).
- **Community views and other games: works in all of them.** A viewed game "plays and edits as any game"
  (ui-panels.md "Community", View); the edit costs nothing, so the frozen money of a light view doesn't matter. There
  is no read-only game in trainworld. So the button shows in a view too, which is the answer to her confusion: the
  load question is skipped on views on purpose (T-5325: a view is offered it once saved and opened again), and the
  button is there whenever she wants it.
- **The load question stays as it is.** It is how a player who never opens Settings learns the redraw exists. The
  orchestrator tells her the T-5325 rule in plain words when reporting this landing.
- **Stations with no room stay legacy**, so after a partial redraw the button stays, and a second press says none had
  room. That is true and cheap; finding room without trying the redraw would be a second copy of the rule.

## Player text
| Key | Old | New |
|---|---|---|
| `settingsTab.redrawLegacy` (new, button) | none | Redraw legacy stations (hers, word for word) |
| `stationInspector.legacyLoadNone` (changed: a dash between phrases, and the button makes it common) | Could not redraw legacy stations — not enough room to widen the tracks. | Couldn't redraw any legacy stations. There isn't room to widen their tracks. |
| `stationInspector.legacyLoadDone` (reused) | Redrew {count, plural, one {# legacy station} other {# legacy stations}}. | same |
| `stationInspector.legacyLoadPartial` (reused) | Redrew {upgraded, plural, ...}; {failed, plural, one {# did not have room} other {# did not have room}}. | same |

No hover on the button (her 10-30 hover rules: when in doubt, no hover). `context.json`: a note for the new key
("Settings, Game: button, shown when the game has legacy stations; redraws them all at once"), and the three result
notes say "from the load prompt or Settings' Redraw legacy stations button". Changelog: one item, area settings
(a new control).

## What the player will see
1. She opens a game, or views a Community network, that has stations from before platforms took up space.
2. Settings, Game: under the Tutorial row (or under the mode in a sandbox), a button "Redraw legacy stations".
3. She presses it. The stations are redrawn at once, free, and the note at the map's lower left says "Redrew 583
   legacy stations." (or how many redrew and how many had no room).
4. If every one redrew, the button goes away. Ctrl+Z puts them all back in one step, and the button comes back.
5. A game with no legacy stations has no such row. The load question still comes up once per saved game, as now.

## Readers (grep, pasted)
| What | Reader | Owner |
|---|---|---|
| the redraw body (moves into `redrawLegacyStations`) | `app/src/ui/ToolNotes.tsx:233-242` (the question's `run`) | `ToolNotes.tsx#redrawLegacyStations` |
| `upgradeAllLegacyStations` op | `ToolNotes.tsx:234`; `workers/clockEdits.ts:277`; `workers/editTraits.ts:92`; `workers/protocolEdits.ts:182`; `map/buildSound.ts:62`; `game/invariants.test.ts:71` (all unchanged) | `clockEdits.ts` / `stations.rs:253 upgrade_all_legacy_stations` |
| `markLegacyAsked` | `ToolNotes.tsx:226` (question opens), new call in `redrawLegacyStations`; defined `workers/clockClient.ts:255`; handled `workers/clock.worker.ts:964-966` | `clock.worker.ts` `legacyAsked` |
| station `legacy` flag | `game/types.ts:89`; `ToolNotes.tsx:224,235`; `ui/inspector/StationInspector.tsx:286,292`; written by `workers/clockSnapshot.ts:426`; new read in `SettingsTab.tsx#GameMode` | the track model (`is_legacy_station`) |
| `legacyLoadDone/Partial/None` strings | `ToolNotes.tsx:238-240` only (moves into `redrawLegacyStations`) | `ToolNotes.tsx#redrawLegacyStations` |
| `legacyPromptPending`, `skipLegacyPrompt` | `clockClient.ts:1027,1205`; `clockMain.ts:797,801`; `checks/lib.mjs:139` | unchanged |

## Deletes
- The question's inline `run` body in `ToolNotes` (it becomes a call to `redrawLegacyStations`). Nothing else goes.

## Edit time
None. No worker or Rust change. `GameMode` does one `.some()` over the station rows per render; Settings already
re-renders on every world update (it reads `world.value` for the mode toggles), and only while the tab is open.

## Derived state
None. The button's visibility is read from the station rows each render.

## Production files
- `trainworld/app/src/ui/ToolNotes.tsx#ToolNotes#redrawLegacyStations` (new export; the question's `run` calls it)
- `trainworld/app/src/ui/SettingsTab.tsx#GameMode` (the row; imports `redrawLegacyStations`)
- `trainworld/app/src/i18n/messages/en.json` (new key, `legacyLoadNone` reworded)
- `trainworld/app/src/i18n/context.json` (new note, three notes updated)
- `trainworld/docs/ui-panels.md` (Settings, Game paragraph: one sentence for the button, in a game with legacy
  stations, the same free one-undo redraw as the question a saved game is asked once on load, not in a Community
  view)

## Done command and check
- Kind: feature. Budget row: App logic (typecheck + 1 game run).
- `npm run check --prefix trainworld/app`; `node trainworld/checks/gates.mjs --change feature`.
- One game run on the real save `T-007-real-nyc.save` (583 legacy stations at T-5325 on 12-03; the file is unchanged
  since 11-03), through `checks/play.mjs`: open it, answer Keep legacy, open Settings and see the row under Game
  (one screenshot), press it, read the notice (`tw.noticeLog`) and the legacy count after; Ctrl+Z and see the count
  back at 583 and the row back. Wait for `window.tw.world` before importing app modules (T-5325's probe gotcha).
- No unit test: nothing new is likely to break that the typecheck doesn't catch. No standing check.

## Estimate and builder
About 30 minutes: "App logic" agents' median is 18 minutes (`agent_tokens.py stats`), plus the NYC load for the
game run. Builder: Claude Opus (her brief); Sonnet would also do, since every call above is made.

VERDICT: simplest
