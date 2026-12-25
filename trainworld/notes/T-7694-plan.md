# T-7694 plan: one switch hides the new modes until 0.6

Landing S of notes/T-7581-plan.md ("Hidden until 0.6"). Written 12-24 against master c9a60f42d (T-7691 is in). Nothing here was run.
Sim paths are under `trainworld/sim/src/track/`, app paths under `trainworld/app/src/`.

**Differs from the design in three places**
- The save's mark goes in the game header, not the network bytes: builds already published refuse it too, and the sim's save code isn't touched.
- The switch reuses the existing channel (`game/trackBuild.ts`), in place of the old `?track` build. That build is dead: no `tw/track` branch, no
  `tracksnap` checkout, no `trainworld-track` in served.json.
- One real new value goes in with it, so the switch can be seen working: tram track's smallest curve, 15 m (hers, 12-24; 18 today). It
  leaves landing 8, whose ramps and 6 m level stay there.

## Simplest model and the invariant

**Invariant**: a page has one channel (`live`, `beta` or `next`), chosen once as it starts. The channel `next` runs the new rules; every other runs
today's. Every number that differs is read through `TrackKind::spec()` and `TrainType::spec()`, or from the app's generated tables.

- **Address**: `http://localhost:8800/trainworld/?channel=next`, the same build and WASM as the ordinary page.
- **Why nothing simpler works**: hiding buttons leaves changed prices and speeds in players' games (her words cover both). A second build
  would need its own rebuild on 8800, and could be published by mistake.

**Where it is chosen.** `trackBuild.ts` holds one `channel` in place of `TRACK_BUILD` and `betaChannel`. The page works it out at import, from
the code that reads `?channel=beta` today. `trackStorage.ts`, main.ts's first import, imports it, so it is set before other modules load. A worker can't see
the page's address, so it gets the channel in its first message, as it gets `beta` now.

**In the sim.** `params.rs` gets one thread-local flag, today's rules by default, and `use_next_rules()`, exported to the app. The two `spec()`
functions read it. Thread-local because Rust tests run side by side in one process (geom.rs and bridge.rs already use one so). The flag stays on after
a crash recovery, since `newModel` (workers/clockPanic.ts) makes a new model in the same module.

**The second set, with no copy to keep in step.** Each inline row of `TRACK_SPECS` becomes a named const, as `REGULAR` is. `NEXT_TRACK_SPECS` and
`NEXT_TRAIN_TYPES` list the same consts; a changed row is written as only its changed fields over today's row (`..TRAM`). A row or field
added later is in both sets by itself. Today's rows stay one field a line, as `tools/wiki_build.py` needs.

**In the app.** `render_ts` (app_tables.rs) reads both tables directly and writes, beside today's rows, `NEXT_CHANGES`: only the fields that differ,
found by comparing the two. In a `next` thread, `setChannel` writes those fields over the rows of `TRACK_SPECS` and `TRAIN_TYPES` once. Rows stay the same
objects, so comparisons like `spec === TRACK_SPECS.tram` hold. The one test and one writer (`track_specs_file_is_current`, `write_track_specs`) cover it.

**Rule for later landings**: a changed number is a field in a `NEXT_` row; a hidden button asks `nextRules()`. No other test of the channel.

## Saves

| Save | Opened by | Result |
|---|---|---|
| today's | `next` | opens as a game of its own and takes the new numbers. The page has its own database (`anitabuilder-next`), so the original can't be written over |
| `next` | today's rules, this build or later | refused with the text a newer save gets (`clockWorker.newer`), file untouched |
| `next` | any build already published | refused the same way: `headerUnread` (workers/saveFile.ts) calls an unknown header field newer |
| `next` | 0.6 | opens |

- `header()` (workers/clockSaveOpen.ts) writes `rules: "next"` in a `next` game and nothing otherwise, so today's saves keep their bytes. No save level file.
- `isNewerSave` (saveFile.ts) gets one clause: marked `next` and this thread isn't. Files, slots, backups and account copies all pass there (`decodeSave`).
- `readChecked` (game/sharedSave.ts) has its own header read and drops unknown fields, so it refuses the mark there.
- **Nothing leaves the browser**: `apiChoice` (game/account.ts) returns null for `next`, as it does for the track build, so there is no account, board, community or shared
  game. A downloaded file is the only way out.
- She brings a game over by downloading it on the ordinary page and opening the file on the new one.

## How a release can't ship with it on

There is no build setting for it, so none can be left on. `next` comes only from the address, and only on localhost, 127.0.0.1 or a dev server
(the test `previewQuery` has today). The choice becomes a pure function, `channelFor`, with a unit test that anita.garden with
`?channel=next` is `live`. A 0.6 beta published before the deletion runs today's rules.

## How it is deleted at 0.6

One named task, for the orchestrator to file now ("Delete the rules switch"), after the last 0.6 landing: put each `NEXT_` field into today's row; delete both `NEXT_` tables, the flag,
`use_next_rules`, `NEXT_CHANGES`, the `next` channel and `--next`. Kept: reading `rules` in a header and ignoring it, so her `next` files open in 0.6. That task
also settles her games in `anitabuilder-next`: downloaded first, or moved in as a released beta's are (`betaSavesMoved`).

## Readers (searched 12-24)

| Thing | Readers | Change |
|---|---|---|
| `TRACK_SPECS`, `TRAIN_TYPES` (Rust) | params.rs:566, :716 (`spec()`); app_tables.rs through `spec()` | `spec()` picks the set; app_tables reads both |
| `TRAM_MIN_RADIUS` | params.rs:481, :504 (rows), :612 (`trace_radii`), :1035 (test) | `trace_radii` reads `spec().min_radius` |
| `min_radius` | about 30 places in the sim, all through `spec()` | none |
| `minRadius` (app) | game/issues.ts:20 | none |
| `TRACK_BUILD` | account.ts:103; buildInfo.ts:12; trackBuild.ts:20, :23, :39, :53, :57; trackStorage.ts:57; saveFile.ts:1227 | the channel is `next`; saveFile's line goes |
| `setBetaChannel`, `beta` in messages | clock.worker.ts:269; cacheWrite.worker.ts:8, :11, :12; clockClient.ts:487; demandClientCache.ts:394; protocolEdits.ts:422 | `setChannel`, `channel` |
| `BETA_BUILD`, `isBetaChannel` | account, accountGames, community, trackStorage, updates, cloud, saveFile, six ui files | none: both stay, read from the channel |
| track WASM starts | clock.worker.ts:285; realRoute.worker.ts:611; map/ghostLocal.ts:23 | call `use_next_rules()` when `next` |
| the same, reading neither table | map/busSpeeds.ts:12, :27; diagram.worker.ts:222; linePlaces.worker.ts | none |

- realRoute.worker starts its WASM at import (`apiReady`), and of the two places that start it only one sends an `init` (map/realSnap.ts:144; map/streetSnap.ts `router` sends
  none). So it gets a `channel` message of its own, posted by both right after they start the worker, and `apiReady` starts the WASM when that arrives.
- `pageWith` (clockSaves.ts) keeps `channel` over reloads: `CHOICE_PARAMS` doesn't list it.
- A plain `?next=` is already taken (real starts), hence `?channel=next`.

## The loosened limit

18 m was the curve every common low-floor tram takes (T-2997); the Combino takes 15. Only `next` loosens it. No track rule row is added, removed or reworded.

## What the player will see

Nothing. On 8800's new address, she sees a separate, empty saves list, "next: " before the tab title, and tram track that bends to 15 m. No strings to review
(the title is 8800 only) and no changelog item.

## Not asked for

Nothing.

## Edit time and derived state

One flag read per `spec()` call; no scan, no work per edit. Derived state: none. `NEXT_CHANGES` is generated and tested; the app's rows are filled once at start.

## Deletes

symbols: TRACK_BUILD, setBetaChannel, copyTrackGames, trackCopy, TRACK_COPIED, __TW_TRACK__, TRACK_PREFIX

Files: tools/ops/snaptrack.py and app/public/track.js, with its tag in app/index.html. `?track` and `?notrack` for play pings (game/playtime.ts) stay. Any
old `anitabuilder-track` database in her browser is left alone; no served page lists it today either.

## Production files

- trainworld/sim/src/track/params.rs#TRACK_SPECS#NEXT_TRACK_SPECS#NEXT_TRAIN_TYPES#use_next_rules#TrackKind#TrainType#kind_tests (new: NEXT_TRACK_SPECS, NEXT_TRAIN_TYPES, use_next_rules)
- trainworld/sim/src/app_tables.rs#render_ts
- trainworld/sim/src/track/wasm/tram_tests.rs#t7694_next_rules_take_a_15_m_tram_curve (new function)
- trainworld/app/src/game/trackSpecs.ts#*
- trainworld/app/src/game/trackBuild.ts#*
- trainworld/app/src/game/trackBuild.test.ts#* (new)
- trainworld/app/src/game/trackStorage.ts#*
- trainworld/app/src/game/buildInfo.ts#CHANNEL
- trainworld/app/src/game/account.ts#apiChoice
- trainworld/app/src/game/sharedSave.ts#readChecked
- trainworld/app/src/workers/saveFile.ts#SaveHeader#HEADER_FIELDS#isNewerSave#copyTrackGames#listSlots
- trainworld/app/src/workers/clockSaveOpen.ts#header
- trainworld/app/src/workers/clock.worker.ts#dispatch
- trainworld/app/src/workers/clockClient.ts#init
- trainworld/app/src/workers/protocolEdits.ts#ToClock
- trainworld/app/src/workers/cacheWrite.worker.ts#*
- trainworld/app/src/workers/demandClientCache.ts#postMessage
- trainworld/app/src/workers/realRoute.worker.ts#ToRouter#apiReady#handle
- trainworld/app/src/map/realSnap.ts#post
- trainworld/app/src/map/streetSnap.ts#router
- trainworld/app/src/map/ghostLocal.ts#warmGhostLocal
- trainworld/app/vite.config.ts#define
- trainworld/app/index.html
- trainworld/app/public/track.js
- trainworld/tools/ops/snaptrack.py
- trainworld/tools/agent_cargo.py
- trainworld/tools/test_agent_cargo.py
- trainworld/docs/architecture.md
- trainworld/docs/code-map.md
- trainworld/docs/track-and-service.md

## Tests

- `t7694_next_rules_take_a_15_m_tram_curve` (cites docs/track-and-service.md "Trains and lines"): one tram corner that needs a curve between 15 and 18 m is refused as
  `Geom:RadiusTooSmall` under today's rules and laid under the next. Build it the way `tram_between_rail` (same file) lays tram track. If no such corner
  comes out in 2 runs, stop and report the shape needed. The test turns the rules on through a guard that turns them off when dropped, since one-thread runs share the flag.
- `trackBuild.test.ts`: `channelFor` for the live site, localhost and a dev server, with and without `?channel=next` and `?channel=beta`; a header marked `next` is newer
  under `live` and not under `next`.
- **The whole Rust suite once with the switch on**: `agent_cargo.py test --full --next`, a new flag that sets an environment variable the flag's default reads in test builds only.
  `--next` must neither read nor write the `tw-sim-tested` stamp, or a `next` run would pass for the real one (one case in tools/test_agent_cargo.py). Tests that
  spell out 18 m may fail there: list them, change none. Any other failure: stop and report.
- With the switch off, no expected result changes.

## Done command

From the maps root, in the tree (allowlist asked for `test --full --next`, the unit test and `play.mjs start`: allowed for both workers):
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test write_track_specs --ignored`, then `test --full`, `test --full --next`, `wasm`
- `npm run test:ts --prefix trainworld/app src/game/trackBuild.test.ts`, the typecheck, `node trainworld/checks/gates.mjs`
- One game run on the tree's own Vite with `play.mjs start ... --query channel=next`: lay a tight tram corner, download the save, reload into the slot; then the ordinary page refuses that file
  and its saves list doesn't show the game. One screenshot.

Budget row: "App logic", plus the Rust tests. No benchmark. No existing game check is run by the worker; the landing runs held-saves.mjs if saveFile.ts calls for it.

## Beside the open work

- **T-7692** shares only params.rs, in other items (see its plan). **T-7595** waits for this.
- In trees now: t7784 has edits in params.rs, t7780 in agent_cargo.py and its test, t7762 in protocolEdits.ts, t5900 in clockClient.ts. Start after t7780 lands, or expect a rebase there.

## Estimate

90 minutes, one run. T-7691 took its builder 94 against a plan of 60; T-7482 (the beta's saves, the same app files) took 68. If it runs over, stop after the app
and sim work and leave `--next` as its own small task. Builder: Astra from 12-25 (Opus before), since it spans sim and app.

VERDICT: simplest
