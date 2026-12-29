# Exact schedules say trams on tram lines (T-8123, 12-28)

**Call made mid-build, 12-29 00:49 (orchestrator, answering t8123's question 1):** Skip the rebase altogether: the landing settles that one prop. Go on and report as usual. Question: "T-8214 is still listed without taking and master LineInspector last changed by T-8117. agent-tree rebase commits dirty work as WIP and workers must leave edits uncommitted. Should I skip rebase if T-8214 is still absent at report time, or wait for a clean-tree rebase before editing? I prefer skipping if absent as the single prop addition is separate."

**Call made mid-build, 12-29 01:05 (orchestrator, to t8123):** Code review passes. Text review (artifacts/trainworld/review/t8123-neon-text.md): in schedulePanel.dailyFleet's tram arm, use the vehicle counter that schedule.vehicles already uses, in zh-Hans, zh-TW and ko (its section 2 has the three lines). Its section 3 names other texts in the same panels that still say train on a tram line: do those that take the same vehicle by the same rule and need no new key; leave any that a tram line can't reach, and say which. Messages and sources both, i18n checks, gates, Fate: done.

**Call made mid-build, 12-29 01:08 (orchestrator, answering t8123's question 1):** Agree: leave those three as they are, word the 15 others. Question: "Review section 3: joinAskGame covers every mode, and movedEarlier/Later gap fallback describes other lines whose mode is unknown (trams can share rail with trains). These do not take the same vehicle. I would leave those three unchanged per scope, word all 15 other line-specific keys including noTerminal (tram can end at a regular rail station). Agree, or use vehicle-neutral wording for those three?"

## Now [R]
- The simplest model is already there. `app/src/game/vehicle.ts:13` gets the noun from the line's stats. T-8117 keeps that in `.tw-trees/t8117/trainworld/app/src/game/vehicle.ts:14`.
- `notes/T-8117-plan.md:15–17,94–101` drops the ten Exact texts from the cabin work. `app/src/game/trackSpecs.ts:42–43,74–75` gives trams holdsTrack and cabins false.
- `app/src/ui/inspector/SchedulePanel.tsx` Board:140, ExactControls:289–293, LineBody:343 and SchedulePanel:432–441 use fixed words. So do `schedule.tsx` Schedule:313–321, `TrainTable.tsx` TrainTable:852–860 and `ExactStops.tsx` ExactStops:120–138 in that directory.
## The rule
Every one of those texts takes the line's vehicle. Keep all train wording and every existing key. No change to scheduling.
## Steps
1. Follow `.tw-trees/t8117/trainworld/app/src/game/vehicleKinds.ts:8–16` and `app/src/i18n/messages/en.json:1566`. Use `{vehicle, select, tram {...} other {...}}` around the whole message. Rail already has both kinds.
2. Pass vehicleOf(st) in Board, ExactControls, SchedulePanel and TrainTable, and the existing rv in LineBody. Cover both remove calls and the daily stepper label. Move Schedule's v above its early return. Give ExactStops the vehicle from `LineInspector.tsx:930` and keep openEndText first.
3. `app/src/i18n/messages/en.json:23,2234–2244,2250`. Change only train/trains to tram/trams in the tram arms of exactStops.anyTip and schedulePanel.exactTip, dailyTrains, dailyTrainsTip, dailyFleet, addTrain, removeTrain, leaveExactAsk, dropTrainChanges, waitEven. Keep capitalization, {wait} and the complete =0/one/other plural including #.
4. Update `app/src/i18n/context.json:23,2231,4232–4242`. Follow `docs/text-style.md:23–37` and `docs/localization.md:235–244`. After English review, batch each of the 15 languages with --keys and the ten full keys comma-separated, translate, merge, lint and review each tram arm. Keep its old train translation. No hand edits to translated files.
## Tests and changed results
- Extend `app/src/game/trainPicks.test.ts:5–13,30–34`. Format the ten English messages with IntlMessageFormat for tram and train, with wait and count supplied. Assert the full expected texts. Master gives Daily trains, Add train, Remove train, Trains use any platform here. Expect Daily trams, Add tram, Remove tram, Trams use any platform here. Fleet 0/1/2 gives No trams needed, 1 tram needed, 2 trams needed. Train expectations stay.
- In game check both line kinds, line summary, Exact hover and count, add, selected departure removal, leave confirmation, shared-stretch wait hover and an unrestricted exact end. Keep the specific end reason where present.
## Done when
From repo root run `npm run check --prefix trainworld/app`, `npm run test:ts --prefix trainworld/app src/game/trainPicks.test.ts`, `node trainworld/checks/i18n.mjs --vehicles`, `node trainworld/checks/i18n.mjs`, `node trainworld/checks/gates.mjs --change fix`. All pass and all ten keys are current in every language.
## Production files
- trainworld/app/src/ui/inspector/SchedulePanel.tsx#*
- trainworld/app/src/ui/inspector/schedule.tsx#Schedule
- trainworld/app/src/ui/inspector/TrainTable.tsx#TrainTable
- trainworld/app/src/ui/inspector/ExactStops.tsx#ExactStops
- trainworld/app/src/ui/inspector/LineInspector.tsx#*
- trainworld/app/src/game/trainPicks.test.ts#*
- trainworld/app/src/i18n/context.json#*
- trainworld/app/src/i18n/messages/en.json#*
- trainworld/app/src/i18n/messages/ar.json#*
- trainworld/app/src/i18n/messages/ca.json#*
- trainworld/app/src/i18n/messages/de.json#*
- trainworld/app/src/i18n/messages/es.json#*
- trainworld/app/src/i18n/messages/fr.json#*
- trainworld/app/src/i18n/messages/id.json#*
- trainworld/app/src/i18n/messages/it.json#*
- trainworld/app/src/i18n/messages/ja.json#*
- trainworld/app/src/i18n/messages/ko.json#*
- trainworld/app/src/i18n/messages/pl.json#*
- trainworld/app/src/i18n/messages/pt.json#*
- trainworld/app/src/i18n/messages/ru.json#*
- trainworld/app/src/i18n/messages/tr.json#*
- trainworld/app/src/i18n/messages/zh-Hans.json#*
- trainworld/app/src/i18n/messages/zh-TW.json#*
- trainworld/app/src/i18n/sources/ar.json#*
- trainworld/app/src/i18n/sources/ca.json#*
- trainworld/app/src/i18n/sources/de.json#*
- trainworld/app/src/i18n/sources/es.json#*
- trainworld/app/src/i18n/sources/fr.json#*
- trainworld/app/src/i18n/sources/id.json#*
- trainworld/app/src/i18n/sources/it.json#*
- trainworld/app/src/i18n/sources/ja.json#*
- trainworld/app/src/i18n/sources/ko.json#*
- trainworld/app/src/i18n/sources/pl.json#*
- trainworld/app/src/i18n/sources/pt.json#*
- trainworld/app/src/i18n/sources/ru.json#*
- trainworld/app/src/i18n/sources/tr.json#*
- trainworld/app/src/i18n/sources/zh-Hans.json#*
- trainworld/app/src/i18n/sources/zh-TW.json#*
VERDICT: simplest

**After the check (T-8123-check.md):** the game check uses a tram scene from docs/test-scenes.md; if a text doesn't show in 2 runs, stop and report the shape you need.
