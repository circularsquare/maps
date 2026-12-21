# T-7289 plan: delete the Equirect and Conic runtime frames

**Call made mid-build, 12-20 16:58 (orchestrator, answering t7289's question 1):** Accepted: play.mjs reload nyc with state.counts and page errors on your own Vite stands in for the missing boot-smoke, then the planned legacy reload comparison and gates. Question: "T-7289 plan names boot-smoke.mjs --city nyc but that file does not exist in this checkout (MODULE_NOT_FOUND before any test ran). I propose play.mjs reload nyc plus state.counts and page errors on our hosted game as equivalent boot coverage, then the planned legacy reload comparison and gates. Accept this replacement or mark left?"

**Call made mid-build, 12-20 16:58 (orchestrator, to t7289):** Don't edit app/src/game/registry.json: it is game data synced from world data's freezes (agent-tree refuses direct edits, and the next sync overwrites them). Restore it with agent-tree.mjs restore t7289 trainworld/app/src/game/registry.json. If the app must stop reading a frame field there, make the code ignore it, and say in your report which field the pipeline should stop writing; I pass that to world data.

**Call made mid-build, 12-20 17:12 (orchestrator, to t7289):** Neon review: FAIL, artifacts/trainworld/review/t7289-review.md (read it whole): the app diff is clean, but 5 check helpers/scripts still send Equirect stXY to the now Mercator-only demand worker, which breaks 9 demand-worker checks. Move those helpers to Mercator coordinates (one shared helper if they repeat the same conversion), run each of the 9 checks the review names, plus typecheck and gates, and report. Change no check's expected result; if one would have to change, stop and ask.

**Call made mid-build, 12-20 17:30 (orchestrator, answering t7289's question 1):** Yes: update the obsolete message parsing and input setup in those nine checks to the current protocol, keeping every result comparison, tolerance and coverage unchanged. List each check and what you changed in your report. Question: "T-066 now gets all seven expected purposes after sending view and serving attractions.json. Its packed layout assertion computes 217 vs actual 245 in NYC because it parses 31+4m floats while selectionMerge.ts reads 35+5m with no-route and inside legs. May I update obsolete message parsing and input setup in these nine checks to the current protocol, keeping every result comparison, tolerance and coverage unchanged? I recommend yes, otherwise leave this failing check."

**Call made mid-build, 12-20 23:09 (orchestrator, to t7289):** Your tree is mid-rebase onto master a356fcfbc: 06e046500 (T-7308, five unused checks deleted) meets your change in four files; the other files merged. Settle them this way. (1) app/src/game/frame.ts: keep your version (MERC_FRAME_KIND = 2 and FrameKind of equirect and merc, with your comment); master's side only dropped a mention of the deleted checks/t125-frame-check.mjs. (2) checks/t756-reach.mjs: stays deleted. (3) pipeline/frame_fixture.py: stays deleted, as in your change; master only trimmed its docstring. (4) checks/INDEX.md: take either side to clear the markers, then, once the rebase is through, rebuild it with trainworld/tools/checks_index.py; never merge it by hand. Then run: node trainworld/checks/agent-tree.mjs continue t7289. After that, search the tree for leftovers of the merge: conflict markers, anything on master since your old base that still uses the lcc frame, frame.fixture.json, frame_fixture.py or the frame checks, and fix what you find. If anything other than these four files needs a real choice, stop and report it. Heads-up, nothing to do: t7238 also changes the imports in app/src/workers/clockGround.ts and will meet yours when it lands. The machine is short of cores, so your builds may queue; that is expected.

**Call made mid-build, 12-20 23:24 (orchestrator, answering t7289's question 1):** It was contention, not your sandbox: another job was deleting the lock file at that moment (T-7321 fixes the message). You don't need that claim: checks_index.py uses about one core for 20 seconds, and only jobs over 2 cores claim. Run it now without one. The same goes for single-process pipeline tests. If agent_cargo.py ever stops with this message, run the identical command again, up to three times, before asking. Don't stop after WASM: carry on through the closing steps. Question: "Standalone venv/Scripts/python.exe cores.py claim 1 t7289 waited about 10 minutes for a core and then exited 1 saying cannot create cores.json.lock from inside the sandbox. I need it for checks_index.py and pipeline work. The separate agent_cargo.py wasm is waiting normally. Should I retry the identical standalone claim in case of transient contention, or stop after WASM?"

Neon check gaps folded in (orch 14 helper, 12-20).

Planner, 12-20, against master ece113e5c. Nothing here was run. Paths are under `trainworld/`.

**Differs from the task (9c):** the task says about 50 lines in store.rs, world_data.rs, cities.ts and frame.ts. Two
things the survey missed make it two landings:
- **The app treats the game's frame as something that changes between loads.** `setWorldFrame`, `worldFrameEpoch` and
  a `frame` field on eight worker messages exist only because a game could be equirect, lcc or merc. That is most of
  the app's runtime support, and it all goes in this landing.
- **Every Rust track test runs in Equirect.** `Network::new` (store.rs :46-51) makes an Equirect network, and
  `TrackApi::new` and `api_bare` call it. Moving about 150 test networks to Mercator can change test results, so it is
  its own landing (L2 below), filed as a new task.

## History (checked first)
- DECISIONS 2026-10-10 (Anita, T-125): "old saves stay unconverted in the old frame". She later reversed this:
  docs/world.md "Old saves" says "Anita decided to convert on load".
- Today every load converts: clockSaveOpen.ts `openSave` :338-341 calls `convert_save_frame` whenever
  `trackFrameKind` isn't merc, and keeps the old bytes under `old-frame-<slot>`.
- No ask or decision keeps a live game in either old frame. Nothing here waits for her.

## Simplest model and invariant
- **Invariant: the game's frame is one constant, Mercator. Equirect is only a demand pack's or the market's own frame.
  Lcc and equirect *networks* exist only inside save decoding, before `convert_frame` moves them.**
- So the app keeps one `Frame` for the game, made once from `NEW_GAME_FRAME`, and nothing passes the frame around or
  watches for it to change.
- **Why nothing simpler works:** `convert_frame` (sim/src/track/save/frame.rs) decodes the old network and fits its
  edges in the old frame (`fit_edge`, unscaled) to get the length ratios it rescales chainage by. So these stay:
  - the Rust `FrameKind::Equirect`/`Lcc` arithmetic and the unscaled `geom` path;
  - the frame field in the save format.

  App `equirect()` stays for pack and market frames (cities.ts :51, :77; walks.ts :202).
- **Track rules:** none touched. Adds 0 rows and removes 0 (docs/track-rules.md has no frame rows).

## Two landings
- **L1 = T-7289, "The app has one game frame".** App only. About 75-85 min, Claude Sonnet (deleting by a pattern;
  the typecheck finds every reader).
- **L2 = new task, "Track networks start in Mercator"** (line: cleanup, P3). Rust. About 60-90 min, Gemini Neon.
  - `Network::new` makes a Merc network. `TrackApi::load` converts any non-Merc network it decodes, so no live
    network is ever equirect or lcc.
  - `set_empty_frame` goes, with its two app callers (clockPanic.ts `newModel`, realRoute.worker.ts `apiReady`) and
    about 14 test callers.
  - `pack_mask_in` loses its Equirect branch (`GeoMask` serves every frame).
  - wasm/copy.rs :177 converts a pasted clip from another frame where today it refuses it.
  - regional_water_tests.rs is rewritten in Mercator.
  - **Its stop rule:** run the full suite. A test whose expected value changes beyond float noise is reported with
    expected and got (CLAUDE.md "A failing test"), not re-pinned.
  - Two calls go with it, listed under "Not asked for": realsave.rs :86 and bench.rs :54 build their networks in
    Equirect.

## Changes, L1
- **app/src/game/frame.ts**
  - `lcc`, `frameKindName` and `frameKindNumber` go. `FrameKind` becomes `"equirect" | "merc"`.
  - One const, `MERC_FRAME_KIND = 2` (the number `TrackApi` takes), replaces `frameKindNumber`.
  - The header comment says: pack and market frames are equirect, the game's is merc.
- **app/src/game/cities.ts**
  - `LEGACY_FRAME` and `Registry.legacyFrame` go. `world` is `makeFrame(NEW_GAME_FRAME)`, a const.
  - `setWorldFrame` and `worldFrameEpoch` go. `getWorldFrame` stays as the one accessor (about 15 readers).
- **app/src/game/registry.json:** the `legacyFrame` key goes. No pipeline script writes it (grep).
- **app/src/workers/clockState.ts:** `cs.frame` starts as the game frame. `syncFrame` and `frameSpec` go, and so does
  every call to them.
- **app/src/workers/saveFile.ts:** `trackFrameKind` becomes `isMercTrack(track): boolean`. Same bytes read.
- **app/src/workers/clockSaveOpen.ts**
  - `openSave` converts when `!isMercTrack`.
  - The stationsAhead frame from `st[0]` goes (`save_stations` still sends kind and origin first; skip them).
  - `busiestAnchorCell` takes no frame.
- **app/src/workers/clockGround.ts**
  - `masksBeforeLoad`: the swap of `cs.frame` to the new-game frame and back goes.
  - `masksForClip` checks `isMercTrack`.
- **app/src/workers/clockDemand.ts:** `groundK` is `mercK`, with no k = 1 branch. `buildSnapshot` sends no `frame`.
- **app/src/workers/realRoute.worker.ts:** `apiIn`, its `framed` map and the `trace` message's `frame` go.
  `traceLatest` uses the one `api`.
- **The `frame` field leaves these messages and their senders and receivers:**
  - protocolState.ts `ready`, `loaded` (five senders: clock.worker.ts :294, :370, :371, :451; clockMain.ts :828;
    clockSaveOpen.ts :508, :512) and `stationsAhead`;
  - protocolDemand.ts `NetworkSnapshot`;
  - demandProtocol.ts :33 and the `cells` message :389;
  - commutersProtocol.ts `cells`;
  - demandSums.ts `world` (:87).
  - Receivers use `getWorldFrame()`: clockClient.ts :1066, :1169, :1205; demandWorkerAside.ts :126;
    demandWorkerPlan.ts :40, :62; demandWorkerQuery.ts :227; commuters.worker.ts `setCells`; demandClusters.ts :205,
    :330, :499; demandClientCores.ts :446, :461, :474; demandClient.ts `stationsAhead`; demandClientPacks.ts
    `stationsAhead`; realms.ts `realmsAhead`; ui/locate.ts `fitAhead`.
  - `demandClusters`' `frameKey` goes, since the frame is the same for every cluster.
- **Epoch readers:** the `worldFrameEpoch` term goes from each, nothing else changes:
  - map/airportMarks.ts :169-170, map/attractionMarks.ts :247-248, map/cellLegs.ts :20, :34, :48;
  - map/commuterView.ts :192, :351, map/tools.ts :240, :260-262;
  - workers/demandClient.ts :250, workers/demandQueries.ts :217, :229, :484, :495, :504, :1257.
- **More `frame` callers in app/src** (the typecheck finds them; each loses the field or reads `getWorldFrame()`):
  - workers/demandCache.ts :175 (`svc.frame`), demandPack.ts :93, :146, demandLodState.ts :262 (`next.frame`);
  - demandClientPacks.ts :414-417 `nearOf` (besides `stationsAhead`); demandClientCores.ts :189, the `Service.frame` field;
  - demandQueries.ts `frameOf()` :83 and its uses :478, :1326: the helper goes, callers use `getWorldFrame()`;
  - realRoute.worker.ts :39 and :740, the `route` message's `frame` (besides `trace`), and its two senders:
    map/realSnap.ts :377 and map/streetSnap.ts :409 stop sending it;
  - main.ts :1006-1011, the `stationsAhead` plumbing; map/commuterView.ts :243, the `cells` sender;
  - game/coords.ts :2: the comment that names `setWorldFrame` is reworded.
- **demandQueries.ts `dropCells` (:484-515):** `:epoch` leaves the `otherCells` keys (:484, :495). `dropCells` :513 matches
  `k.slice(0, k.lastIndexOf(":")) === id`, which would then cut the id itself. It becomes `this.otherCells.delete(id)`.
  Without this, evicted cells stay in the map.
- **checks:**
  - **Readers outside t125 that break** (a grep of checks/ for every deleted name):
    - held-saves.mjs :219, :238, :251 and held-saves.test.mjs :179-181 import `trackFrameKind` and `frameKindNumber`.
      They use `isMercTrack` and `MERC_FRAME_KIND` (`convert` is `isMercTrack(track) ? null : MERC_FRAME_KIND`; the
      test asserts `isMercTrack` is a function and `MERC_FRAME_KIND` is an integer). The Done command needs this.
    - t4153-net.mjs :64, :97 imports and calls `syncFrame`. Both go (the frame is already the game frame).
    - diagram-saves.mjs :44-46 builds a `frameSpec` with `'lcc'` and calls `makeFrame`. With `lcc()` gone, `makeFrame` falls
      through to equirect for `SAVES.ne` (`T-125-northeast.save`). It converts a non-Merc save with
      `convert_save_frame(.., MERC_FRAME_KIND)` before `api.load`, and makes the frame from `NEW_GAME_FRAME`.
    - t3903-view-fields.mjs :24-51 drops its dead `frame` entries.
  - checks/t125-frame-check.mjs goes. It checks TS `lcc` against PROJ and the legacy conversions, and both are gone.
  - Its INDEX.md row goes, with app/src/game/frame.fixture.json and pipeline/frame_fixture.py. The Rust test
    `lcc_matches_proj` keeps its own `LCC_PROJ` table.
- **docs:**
  - docs/world.md :39-42: Equirect and Lcc stay only to read old saves.
  - :50: the identity remark goes.
  - :116-117: `isMercTrack`.
  - docs/code-map.md :284 and :599.

## Readers, from a search (one owner each)
- **`LEGACY_FRAME` (owner cities.ts):** cities.ts :49, :82; demandClientCores.ts :3, :446, :461, :474;
  checks/t125-frame-check.mjs :46, :69, :76.
- **`frameKindName`/`frameKindNumber` (owner frame.ts):** clockSaveOpen.ts :6, :339, :349; clockState.ts :6, :38;
  clockPanic.ts :6, :199; realRoute.worker.ts :23, :613, :630.
- **`setWorldFrame` (owner cities.ts):** clockClient.ts :1066, :1205; clockState.ts :40; demandWorkerAside.ts :126;
  demandWorkerPlan.ts :40, :62; demandWorkerQuery.ts :227.
- **`worldFrameEpoch` (owner cities.ts):** the epoch readers listed above.
- **`trackFrameKind` (owner saveFile.ts):** clockSaveOpen.ts :338; clockGround.ts :752, :774.
- **`"lcc"` kind:** only frame.ts :55, :87-108, :113, :117 and saveFile.ts :488, :490.
- **Kept:** `TrackApi.frame_kind()`, read by checks/diagram-saves.mjs :44 and t2217-buildings.mjs :23. Both handle any
  frame, and `frame_kind()` goes or stays with L2.
- **Check readers (grep of checks/):** `trackFrameKind` and `frameKindNumber`: held-saves.mjs :219, :238, :251,
  held-saves.test.mjs :179-181. `syncFrame`: t4153-net.mjs :64, :97. `'lcc'`/`makeFrame`: diagram-saves.mjs :45-46.
  No other check reads `worldFrameEpoch`, `setWorldFrame`, `LEGACY_FRAME` or `frameKindName` apart from t125.

## Deletes
- **L1, about -150 lines of code and +25:** `lcc()`, `frameKindName`, `frameKindNumber`, `LEGACY_FRAME`, `legacyFrame`,
  `setWorldFrame`, `worldFrameEpoch` and its readers, `syncFrame`, `frameSpec`, the per-frame `apiIn`, the
  `masksBeforeLoad` frame swap, `groundK`'s unscaled branch, and the `frame` field on eight messages.
- **Plus -179 lines of check, fixture and script:** t125-frame-check.mjs (85), frame.fixture.json (65), frame_fixture.py (29).
- **L2, about -100 and +30:**
  - `Network::new`'s Equirect default, `set_empty_frame`, `pack_mask_in`'s Equirect branch, copy.rs's refusal;
  - the Equirect/Lcc halves of regional_water_tests.rs;
  - the explicit `convert_save_frame(.., 2)` calls in tests and benches that `load` now does itself (about 12).
- **Stays on purpose:** Rust `FrameKind::Equirect`/`Lcc` and their arithmetic, `save::convert_frame`, the unscaled
  `geom` path, decode's TWT4/TWT5 magic, and app `equirect()`. Each one is either a demand pack's or the market's own
  frame, or is needed to convert an old save.

## What the player will see
Nothing. Old saves convert on load exactly as now (same `convert_save_frame` call, same `old-frame-<slot>` backup).
- No new text and no changelog item.
- One side effect: the first load no longer bumps `worldFrameEpoch`, so map caches aren't thrown away right after the
  first load.

## Not asked for (L2's two calls; to her through the orchestrator, not built until she says)
- **realsave.rs :86** builds the real networks (sandbox starts) in a local Equirect frame and converts them at :505.
  - Building them in Mercator directly would drop that frame from tools too, but every real start is rebuilt, its
    figures shift slightly, and held-saves pins are redone with the reason.
  - Or keep realsave's local frame as a build-time frame, like the packs'. I'd build in Mercator.
- **bench.rs :54:** the bench network moves to Mercator with L2, so perf ledger figures for it start a new baseline.

## Edit time and derived state
- **Edit time:** nothing added. One cache key is shorter (`demandClusters`), and the first load no longer bumps the epoch.
- **Derived state:** none. The game frame is a constant, not state.

## Production files (L1)
- app/src/game/frame.ts#FrameKind#makeFrame#lcc#frameKindName#frameKindNumber
- app/src/game/cities.ts#Registry#LEGACY_FRAME#world#worldFrameEpoch#setWorldFrame
- app/src/game/registry.json
- app/src/game/realms.ts#realmsAhead
- app/src/ui/locate.ts#fitAhead
- app/src/workers/clockState.ts#frameSpec#syncFrame
- app/src/workers/clockSaveOpen.ts#openSave#busiestAnchorCell
- app/src/workers/saveFile.ts#trackFrameKind
- app/src/workers/clockGround.ts#masksBeforeLoad#masksForClip
- app/src/workers/clockDemand.ts#groundK#buildSnapshot
- app/src/workers/clockPanic.ts#newModel
- app/src/workers/clock.worker.ts#*
- app/src/workers/clockMain.ts#*
- app/src/workers/clockClient.ts#*
- app/src/workers/realRoute.worker.ts#apiIn#traceLatest#apiReady
- app/src/workers/protocolState.ts#*
- app/src/workers/protocolDemand.ts#NetworkSnapshot
- app/src/workers/demandProtocol.ts#*
- app/src/workers/commutersProtocol.ts#*
- app/src/workers/commuters.worker.ts#setCells
- app/src/workers/demandSums.ts#*
- app/src/workers/demandClusters.ts#*
- app/src/workers/demandClientCores.ts#missingStationFootprints#serviceFromSnapshot#Service
- app/src/workers/demandClient.ts#stationsAhead
- app/src/workers/demandClientPacks.ts#stationsAhead#nearOf
- app/src/workers/demandCache.ts#*
- app/src/workers/demandPack.ts#*
- app/src/workers/demandLodState.ts#*
- app/src/workers/demandQueries.ts#*
- app/src/map/realSnap.ts#*
- app/src/map/streetSnap.ts#*
- app/src/main.ts#*
- app/src/game/coords.ts#*
- app/src/workers/demandWorkerAside.ts#*
- app/src/workers/demandWorkerPlan.ts#*
- app/src/workers/demandWorkerQuery.ts#*
- app/src/map/airportMarks.ts#*
- app/src/map/attractionMarks.ts#*
- app/src/map/cellLegs.ts#*
- app/src/map/commuterView.ts#*
- app/src/map/tools.ts#*
- checks/t125-frame-check.mjs, checks/INDEX.md
- checks/held-saves.mjs#*, checks/held-saves.test.mjs#*, checks/t4153-net.mjs#*, checks/diagram-saves.mjs#*, checks/t3903-view-fields.mjs#*
- app/src/game/frame.fixture.json, pipeline/frame_fixture.py
- docs/world.md, docs/code-map.md

## Done command, tests, fixture (L1)
- `npm run check --prefix trainworld/app`
- `node trainworld/checks/held-saves.mjs`: the change touches the load path. Every held save loads with its pinned routes.
- `node trainworld/checks/boot-smoke.mjs --city nyc`
- One game run with `node trainworld/checks/play.mjs`. Open `T-007-real-nyc.save` (legacy frame). It must:
  - load converted (the `loaded` message says `converted`);
  - show the same line count as master in the same run;
  - show stations in the same places on the map as master.
- `node trainworld/checks/gates.mjs --change delete`
- No new tests: the typecheck and the held saves are the proof.
- **Budget:** "App logic": typecheck plus 1 game run, no benchmarks.

## Goals
No refusal, rollback or undone edit is added, and no goal becomes less true. Old saves keep converting on load.

## Estimate
- **From similar deletion landings** (launches.jsonl to landings.jsonl):
  - T-7232, -332/+78: 44 min.
  - T-6827, -460/+84: 47 min.
  - T-7062, -169/+46: 33 min.
- **L1** touches about 35 files, more than those, but each edit is a one-line removal the typecheck points at: **75-85 min**.
- **L2:** **60-90 min.** The range is the test move, which can't be known before the suite runs.

VERDICT: simplest
