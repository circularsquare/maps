# T-8359 plan: the building settings reach the simulation in one message

Read from master on 12-29 (334951c3b); nothing was run. Source: notes/code-health-2026-12-29-game.md, finding 2.

**Worth doing for the four building settings, small. One table for every saved setting is dropped** (below).
**The rule afterwards:** the page's building settings (names of new stations, how far levels go, automatic crossovers, quad directions)
go to the clock worker together, in one message, when one of them changes and after each load.

## Claims checked
- `bindNew`, `levelReach`, `autoCrossovers` and `quadByDirection` are each a message kind, a row in the follow-up table, a handler, a
  post on change and a post in `loaded`: right, five places each.
- Not in the finding: two of them are posted on **any** display setting's change (track color, a folded row, the timetable's
  layout), because their effects read the whole `display` signal. Each such message runs a waiting edit's follow-up whole before
  anything else (`flush`). The work is only done earlier, so nobody will have noticed, but it is for nothing. Step 2 ends it.
- "`typesAsked` took 11 edits in 8 files": right, but most were its save field, its value on load and in a new game, and the
  prompt. One shared message would have saved three of them.
- **One `{ key, value }` message for `home`, `legacyAsked`, `typesAsked`, `hideLines` and `newHeadway`: dropped.** They have little in common.
  `home` is a name or none and marks the game unsaved. `legacyAsked` and `typesAsked` are set once, and `typesAsked` also saves at once.
  `hideLines` is a set and `newHeadway` three numbers, and both mark the game edited. A table needs a column for each difference, so the
  five handlers come back as five rows with looser types, and the save's header, load and new game code stay. That is moving code.

## Steps
1. protocolEdits.ts: `{ kind: "buildSettings" } & BuildSettings`, where `BuildSettings` is `{ bindNew: boolean; levelReach: number; autoCrossovers: boolean;
   quadByDirection: boolean }`, each field with the one line that says what it is. The four kinds go.
2. ui.ts: `autoCrossovers` and `quadByDirection` as `computed`, beside `levelReach`, so a reader hears only its own setting.
3. clockClient.ts: one function `buildSettings(): BuildSettings` reads the four `.value`s. The constructor has one
   `effect(() => this.post({ kind: "buildSettings", ...buildSettings() }))`; `loaded` posts the same. The four effects and four posts go.
4. clock.worker.ts: one handler calls the four setters (`set_bind_new`, `set_level_reach`, `set_auto_crossovers`, `set_quad_by_direction`), which stay as they are.
5. clockFollowUpOrder.ts: one row, `buildSettings: "flush"`, for the four.

A new building setting is then a field, a line in `buildSettings()`, a line in the handler and its setter. The typecheck refuses a field the page doesn't send.
The task's goal should read: "A new building setting is sent in one place".

## What must stay the same
| Case | Shown by |
|---|---|
| A setting reaches the game before the next edit; an edit's waiting work is finished first | `t5495-clock-msg-table.mjs`: the new kind is found in the protocol and must have a class |
| Sending a setting that didn't change does nothing | reading: three setters only store; `set_auto_crossovers` marks line edits changed only when the value differs |
| Each load, and a model rebuilt after a crash, gets all four | the game run below; `loaded` is sent for both |
| No game open yet: the message is dropped, the load sends it again | unchanged: `handleMessage` returns without a model |

## Proof
`npm run check --prefix trainworld/app`, `t5495-clock-msg-table.mjs`, and one `play.mjs` run on a new game: switch quad directions in Settings, draw four
tracks, reload, draw four more: both have the picked directions. In the same run a change of track color posts no `buildSettings`.
No timing run and no new check.

Lines, my estimate: clockClient.ts -4, clock.worker.ts -6, protocolEdits.ts -2, clockFollowUpOrder.ts -3, ui.ts +2: about 13 fewer. About 30 minutes. Astra.
Docs: ui-inspectors.md names `DisplaySettings.bindNew`, which stays: none. Player: notices nothing, no strings, no changelog line.
**Waits for nothing.** T-8334 changes other parts of clockClient.ts, T-7911's landing 6 and T-8272 none of these files. T-8360 edits other
parts of clock.worker.ts and clockFollowUpOrder.ts, so either order merges.

## After the check (this wins over the steps)

- `BuildSettings` is an `export interface`, as `RouteAsk` is, so that `t5495-clock-msg-table.mjs` reads its members. `display` in `clockClient.ts` goes if nothing uses it then.

## Production files
- `trainworld/app/src/workers/protocolEdits.ts`
- `trainworld/app/src/workers/clockClient.ts`
- `trainworld/app/src/workers/clock.worker.ts`
- `trainworld/app/src/workers/clockFollowUpOrder.ts`
- `trainworld/app/src/game/ui.ts`
