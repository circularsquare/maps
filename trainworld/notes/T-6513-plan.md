# T-6513 plan: a crash while only previewing track never stops the simulation

**Call made mid-build, 12-20 09:45 (orchestrator, to t6513):** Neon diagnosis in notes/T-6513.md 'Diagnosis 1' (your tree): your fix works; the check fails because the test's panicNow() uses set_node(0xffffffff), which grows memory until WASM runs out of memory. Add pub fn debug_panic(&mut self) { panic!(...) } to TrackApi like DemandApi::debug_panic, rebuild your tree's WASM with agent_cargo.py wasm, make panicNow() call it, keep everything else, then rerun typecheck, gates --change fix and checks/t1007-panic.mjs, and report Fate: done. Ask before you change a test's expected result or loosen a check.

**Call made mid-build, 12-20 10:21 (orchestrator, to t6513):** Diagnosis 2 (r-924db2f1, notes/T-6513.md lines 34-47): your code needs no change. C2/C4 of checks/t1007-panic.mjs fail because Phase C is stale on master since T-4214: edits carry gameStamp, rebuildModel bumps game, and C2 is sent with the old stamp when NYC's rebuild takes over 4 s, so the clock worker drops it with issues []. Fix Phase C: after C1's and C3's debugPanic, wait until the game stamp (or lastLoad) has advanced past its pre-panic value instead of settle(4000); keep every expected result as it is. Then rerun node trainworld/checks/t1007-panic.mjs, typecheck, gates.mjs --change fix, and report (Fate: done if it passes). Ask before changing any expected result.

**Call made mid-build, 12-20 10:52 (orchestrator, to t6513):** Diagnosis 3 (r-1aeafc4c): your stamp wait was a no-op. page.waitForFunction does not await its predicate, so an async predicate returns a truthy Promise at once. Fix in checks/t1007-panic.mjs: inside forcePanic's page.evaluate, import /src/workers/clockClient.ts once and stash window.__t1007Stamp = () => gameStamp.peek(); then page.waitForFunction((stamp) => window.__t1007Stamp() > stamp, before, { timeout: 120000 }). Keep every other change and every expected result. Rerun node trainworld/checks/t1007-panic.mjs, typecheck, gates.mjs --change fix, report. Ask before changing any expected result.

**Call made mid-build, 12-20 11:03 (orchestrator, to t6513):** Orchestrator 10: the stamp wait works now; C2 is refused PlatformRoom because Phase C places a 320 m station where it has no room. That's the fixture's setup, so fix the setup: pick a place on the NYC save where a station of that length fits, or a platform length that fits there, and keep every expected result of C2-C6 as it is. Rerun node trainworld/checks/t1007-panic.mjs, typecheck, gates.mjs --change fix, report. Ask before changing an expected result.

Read-only plan, 12-20, on master 511ab549c. Nothing was run. Paths are under `trainworld/app/src/workers/` unless
they say otherwise. Source: notes/player-bugs-2026-12-14.md part A ("Track ghosts: each queued preview that crashes
counts, so hovering one bad spot can use up all four with no click").

- **Goals made less true:** none.
- **Differs from her ask:** no ask of hers; this is the player bug's third fix as the sweep named it. One addition she
  didn't ask for: after a preview crash, ghosts show "Cannot be placed here." until the next edit (see "What the
  player will see"). A click still places track.

## Simplest model and invariant
- **Invariant: only a crash in a message that changes the game is counted against the repair limit; a crash while
  previewing is charged to the network it happened on, so each network gives previews at most one repair.**
  - "Previewing" is the existing class `jumpsAhead` (clockFollowUpOrder.ts `CLOCK_MSG_CLASS` "preview": route, edge,
    node and station previews, and the delete tool's removal questions). One list, already exhaustive by type.
  - "Network" is `cs.trackVersion`, which already moves on every edit (refused ones too), load, new game and side flip,
    and not on a repair (the rebuilt model holds the same network).
  - After a preview crash, every preview-class message at that same `trackVersion` is answered refused without
    touching the model. The first edit moves `trackVersion` and previews run again.
- **Why nothing simpler works:**
  - Not counting preview crashes alone: each pointer move over the bad spot (and the page asking a stationary ghost
    again, clock.worker.ts:199) crashes again, so crash, repair, crash loops with no deliberate act, each repair seconds
    long on a big save and each with a notice. The limit exists to stop exactly that loop.
  - Refusing previews alone (still counted): click, hover, click, hover near the bad spot makes a new network each
    time, so four preview crashes in a minute still stop the game.
  - Catching the panic in Rust: the WASM build aborts on panic; there is no unwind to catch.
  - A second model for previews: doubles memory on the saves that crash most.
- **Track rule rows:** none added or removed. This is the worker's crash handling, not a track rule.

## Places that change
- **clockPanic.ts**
  - `panicState`: one new field, the `trackVersion` previews are off at (-1 for none), with a one-line doc stating the
    invariant. Owner: `panicState`, which already owns the model-down flags.
  - `recover` and `repair` take whether this crash counts. An uncounted repair touches neither `panicTimes` nor
    `repairs`, so it can never reach `MAX_PANICS_PER_MINUTE` or `MAX_PANICS`. Everything else in the repair is the same.
  - `panicState` dev probe: a flag that makes the next preview panic (`panicNow`), beside `panicAfterEdit`.
- **clock.worker.ts**
  - `processMessage`: on a panic in a preview-class message (`jumpsAhead`), set previews off at the current
    `trackVersion` and call `recover` uncounted, with `MODEL_RESTORED` as now. Edits and the rest unchanged.
  - `dispatch`: next to the existing stale-preview return, a preview-class message while previews are off at the
    current `trackVersion` is answered with `failAnswer(msg, [])` (no issue code, so no "That edit failed" text), and
    the model is not called.
  - `handlePreviewTrack` (dev only): the probe flag panics once, as `panicAfterEdit` does after an edit.
  - `debugPanic` handler: a "preview" case sets the probe flag.
- **protocolEdits.ts**: `debugPanic`'s `when` gains "preview". **clockClient.ts** `debugPanic`: the same union.
- **docs/architecture.md** "A Rust panic in the track model": the sentence on the limit says a crash while previewing
  isn't counted, and previews are refused until the next edit after one; `debugPanic` lists "preview".

## Readers, from a search
- `MAX_PANICS_PER_MINUTE`, `MAX_PANICS`, `panicTimes`, `repairs`: clockPanic.ts:37-38, :147-148, :160, :315-319 only
  (owner clockPanic.ts).
- `recover` (owner clockPanic.ts:307): clock.worker.ts:245 (the only caller that can see a preview);
  clockFollowUp.ts:240, :304; clockInvariants.ts:104; clockSaveOpen.ts:507. These keep the default (counted).
- `repair` via `repairPending` (clockPanic.ts:333): clock.worker.ts:426, `panicLater` :343. Counted, unchanged.
- `jumpsAhead` (owner clockFollowUpOrder.ts:125): clock.worker.ts:434, :477; clockFollowUp.ts:14 re-export.
- `cs.trackVersion` (owner clockState.ts:424): written clock.worker.ts:486; read :491 (`routeKey`), clockDemand.ts:165-167.
- `failAnswer` (clock.worker.ts:494): answers preview, previewStation, query and the rest; already used with `[]` by
  the model-down branch (:457).
- Page side of a refused preview: trackDraw.ts:117-137 still sends the click's edit when the ghost is refused (only
  the sound and the onward chain are skipped); stationTool.ts:205 the same. trackDraw.ts:642 shows
  `trackTagRows.cannotPlace` for a refusal with no issues. The "recovered" handler (clockClient.ts:1083-1091) is
  unchanged: it logs, notes the trouble for diagnostics, breaks the run (T-4311) and shows the notice.
- `debugPanic`: protocolEdits.ts:513, clockClient.ts:1642, clock.worker.ts:1069, checks/t1007-panic.mjs.

## Deletes
- Nothing. (The count is narrowed, not replaced.)

## What the player will see
- Hovering track over a spot that crashes the simulation: one "The train simulation failed and was restored to your
  last edit." notice, the run being drawn ends as after any repair, and the simulation keeps running.
- Until the next edit, ghosts show refused with "Cannot be placed here.", wherever the pointer goes. Clicking still
  places track (the edit is tried as always), and that edit turns ghosts back on.
- A crash while placing track still counts as today: the fourth in a minute stops the game.
- No new player text (both lines are reused). Changelog: one raw item, area track, `--fix`: "Hovering track over a
  spot that crashed the simulation no longer stops the simulation after a few tries."

## Not asked for
- Should the refused ghost after a crash say something other than "Cannot be placed here."? Out of this build.
- A preview crash still breaks the track run being drawn (T-4311, so a rebuilt model never continues from a missing
  node). Worth keeping the run when the crash was only a preview? Out of this build.

## Edit time and derived state
- Edit time ok: one number compared per preview message; nothing on the edit path.
- Derived state: one number (the `trackVersion` previews are off at), set at a crash, read per preview, never
  repaired. It goes stale by design: any change of `trackVersion` ends it.

## Production files
- trainworld/app/src/workers/clockPanic.ts#panicState#recover#repair
- trainworld/app/src/workers/clock.worker.ts#processMessage#dispatch#handlePreviewTrack#failAnswer
- trainworld/app/src/workers/protocolEdits.ts (debugPanic message type)
- trainworld/app/src/workers/clockClient.ts#debugPanic
- trainworld/checks/t1007-panic.mjs
- trainworld/docs/architecture.md
- Not touched: app/src/i18n (en.json), app/src/workers/protocolState.ts.

## Done command, test, budget
- `npm run check --prefix trainworld/app`
- One game run: `BASE=http://localhost:<your port>/ node trainworld/checks/t1007-panic.mjs` (a new game, `?new=1`, its
  own route edits as phase A lays them). New phase between A7 and B, before the B limit test:
  - D1: four rounds of probe "preview", a route preview, then a route edit, inside a minute: each preview answers not
    ok, each round's edit places track, and the model is not down (no banner).
  - D2: after a preview crash, a second preview at the same network answers not ok with issues `[]` and adds no
    "Rust panic" console line (the model wasn't called).
  - D3: after the next route edit, a preview answers ok with points.
  - B1-B3 unchanged: edit and read panics still stop the model at the fourth. B3's "repairs attempted: 3" stays true,
    since the preview repairs are not counted.
- `node trainworld/checks/gates.mjs --change fix`
- Budget: App logic (typecheck plus one game run, the check above); no benchmarks, no Rust.
- Fixture: no track scene from docs/test-scenes.md applies (this is the page's worker, no sim test). t1007's own
  new-game route edits are the fixture, laid with the client's edit calls as its phase A already does.

## Builder and estimate
- Astra (app only). About 60 lines of code and check. Similar app fixes ran 8-15 min median for Astra at 30-90 lines
  (agent-tokens.jsonl joined to landings.jsonl), plus one t1007 run (about 2 min): **25-35 min**.
- Overlap: check the taking marks for clock.worker.ts and clockClient.ts at launch (t6492 and t7205 were building).

VERDICT: simplest
edit time ok
derived state: one number, the network previews are off at; ends at the next edit
visible: one restore notice per bad spot instead of a stopped game; ghosts refused until the next edit
