# T-7903 plan: agents play the game with fewer hand-written probes (parts 1 to 5)

**Call made mid-build, 12-26 11:47 (orchestrator, answering t7903's question 1):** No probe file, and no run of t3556-play from you. I run it myself on master and on your tree before the landing, once 0.5.2 is out. Build landing 1 and prove it with the plan's own small proof, through play.mjs as builders use it. If that needs a game and the cores are taken, leave the proof as 'left' in your report and don't wait for it. Question: "t3556-play needs a hosted Vite and defaults to 3 cores with no CLI override. No game is hosted and trusted commands must be standalone. May I create the disposable checks/t7903-probe.mjs before baseline to set TW_CORES_WANT=2, host local Vite and import unchanged t3556-play for both runs, building WASM if needed with the 2-core limit? I prefer this over an orchestrator-hosted run to keep both runs identical. I would record baseline atop the in-tree plan per Decision."

**Call made mid-build, 12-26 12:32 (orchestrator, to t7903):** The review of landing 1 has two small fixes, nothing else. (1) checks/lib/actions.mjs, act.tool's snap: an absent switch may only be skipped when turning off a known snap (a key or value of SNAPS). A typo such as snap: { street: false } must still fail with 'no switch "street" on the Track bar'. Add that case to play-calls.test.mjs. (2) checks/play.mjs, callTable's Proxy: 'get' answers undefined for 'then' and symbols only, so JSON.stringify on a returned state, see, act or wait asks for toJSON, throws outside serve()'s try/catch and stops the game server. Exempt 'toJSON' too, and stringify all four in the test. Then run play-calls.test.mjs and gates.mjs. No game runs: the orchestrator's landing agent makes the t3556-play runs. Report as before, fate: left: landings 2 to 4.

**Call made mid-build, 12-26 15:41 (orchestrator, to t7903):** Landing 1 is on master (f28628a0e): t3556-play passed on the tree, 382 s against 358 s on master. Your tree t7903 is new, cut from master, so your old files are gone from it because they are in master. Go on with landing 2 from the brief in trainworld/notes/T-7903.md. Write its short plan in that file first, then build. Leave the t3556-play run to the landing agent. Report 'Code written' when landing 2 is ready, with what is left for landings 3 and 4.

**Call made mid-build, 12-26 15:43 (orchestrator, answering t7903's question 1):** Yes, one live New York game, as the plan's proof for landing 2 wants: edit across, wait.settled, state.lines. TW_CORES_WANT=2 and your own Vite; the computer is nearly full, so wait your turn for the cores. One run; if your sandbox refuses it, don't try another way, report it and the landing agent does it. Later questions go to the new orchestrator, trainworld orchestrator 15. Question: "Landing 2 proof in T-7903-plan asks for one NYC game with edit across, wait.settled and state.lines. No game hosted, earlier tooling budget says no games. Should I use one disposable t7903-probe.mjs with TW_CORES_WANT=2 and local Vite plus runDo for this proof, or leave live proof to landing agent and add stub tests? I prefer one live proof if cores allow. CLAUDE.md is read-only so I will report the wording."

**Call made mid-build, 12-26 20:52 (orchestrator, answering t7903's question 1):** Set cs.edited at handleEdit's entry: one place that covers every edit, also border, borrow, repay and the early refusals. Keep finalizeBeforeSave and flipSide as the plan says. First check that nothing reaches apply() with a player's or agent's edit without passing handleEdit; if something does, tell me instead of adding a second place. Say in the report that this replaces the plan's apply(). Question: "Landing 3 draft says every edit including refused edits and settings passes apply(). In clock.worker.ts border, borrow and repay bypass it, as do early refusals for route, pasteClip, missing ground and undo. Should I set cs.edited at handleEdit entry instead of apply (preferred to cover every edit, panic replay already keeps the flag), or follow apply literally and exclude those cases? Both include finalizeBeforeSave and flipSide. Paused before edits per draft disagreement rule."

**Settled (orchestrator, 12-26):** `edit()` inside `do` is in landing 2. A save's own fault that shows up after `start` doesn't fail the call; the answer and `stop` print it. Landing 5 waits a few days after landing 2 is in use. Nothing lands before 0.5.2 is out. `t3556-play.mjs` is run by the orchestrator, on master and on the tree, before landing 1 goes in.

By reading master 72947ce7d; no game was run. Rough counts, by text match: `reads.mjs`, `banners.mjs` in `artifacts/trainworld/scratch/plan7903/`.

## For the orchestrator first
- **Most banner failures blame an agent for nothing it did.** About 139 of the 158 came in games whose call history shows no edit. The cause is in the
  app: a line layout arriving goes through `later()` (`clock.worker.ts` `placesCame`), and every follow-up ends in `checkEditInvariants()`, which
  marks the game as edited. A second full sweep drops the tag too. From then on the save's own faults say "found later", which fails every call, even
  with `--banner-task`. Part 3 is mainly this fix.
- **Reads are a smaller share than the task says.** 577 of 661 files hold page code, but much of it is each task's own (source modules, page elements,
  the renderer), which no general read replaces. By agent, of 137: fixed waits 103, line data 53, **raw edits sent from page code 40**, stations 29,
  the selection 17. So waits come before reads, and `edit()` joins them.
- Five landings, each its own launch with its own Files line as `--files`, one after another (1 to 4 all edit `checks/play.mjs`).
- Track rules: 0 added, 0 removed. Goals: none less true. What the player will see: nothing. No player text or changelog item.

## Invariant
**A play.mjs call fails only when what it asked for failed, or when something broke after the agent's first edit; and "settled" is read from the game,
never guessed with a time.** Everything stays in play.mjs and the lib behind it. No second tool.

## Landing 1 (part 5, and the name half of part 4): calls that fail for no reason. About 25 min, Sonnet or codex
Files: `checks/play.mjs#runDo`, `checks/lib/play.mjs#shot`, `checks/lib/actions.mjs#tool`, `checks/play-calls.test.mjs` (new).
- **`state` and `see` can be called.** 12 failures were `state("counts")` or `see("toolbar")`, the form lib/actions.mjs uses inside. In `do`, both
  forms run the same read. Every STATE and SEE read is there, `toScreen`, `toLngLat`, `mapIdle` and `bridge` included (`state.toScreen` failed 5
  times). `state(name, arg)` is `g.driver.state(name, arg)`, the read's own raw argument; `state.x(...)` uses the existing method first
  (`state.edgesFrom(5)` takes a number), then the read of that name.
- **An unknown name says what exists**: `no read state.camera; state has: counts, lines, ...`. The same for `act`, `see` and `wait`. If built with a
  Proxy, `then` and symbols must return undefined, or `await state` hangs.
- **A probe may declare its own `g`, `page` or `state`** (11 failures, "already been declared"): the body runs in its own block.
- **`shot("name")` adds `.png`** when the name has no .png, .jpg or .jpeg ending (34 failures).
- **A snap turned off that the bar doesn't have is already off** (8 failures: `snap: { streets: false }` on regular track, where only tram has that
  switch). Turning one on that isn't there still throws.
- **`wait.final()` timing out says why** (36 failures read only "Timeout exceeded"): the view's version and round, the newest solve's version, the
  status tag, and, when it waits for a solve newer than the edits, that none has come and `wait.final({ after: null })` takes the last one. Catch it
  in play.mjs. `demandFinal` in `checks/lib.mjs` stays as it is.
- Proof: `node --test trainworld/checks/play-calls.test.mjs`, on the call-table and file-name helpers with a stub driver.

## Landing 2 (part 2): one wait for "my last action has landed and is drawn". About 45 min, Sonnet or codex
Files: `app/src/main.ts` (the `window.tw` object), `app/src/workers/clockClient.ts` (one getter), `checks/lib/reads.mjs#STATE.settle`
(new), `checks/play.mjs#runDo#handle`, `CLAUDE.md` ("Working as an agent").
- **What the app already knows**, none of it on `window.tw` today:
  | Signal | Means |
  |---|---|
  | `anyPending()` (game/pending.ts) | an edit's map, panel or money part is not yet in what is shown; every edit passes `pendingSent`, a probe's `client.edit` too |
  | `client.pending.size` (private), `stopsQueued` (game/world.ts) | an edit has no answer yet; stop clicks waiting their turn |
  | `tools.clickOnWay()`, `tools.placing` | a map click not carried out yet, a track segment being placed |
  | `overlay.frames` | goes up with each map draw |
- **New `tw.unsettled()`**: the list of those still true, in words ("an edit not shown yet"). It only reads. `clockClient` gets a small public getter
  for its waiting count, so main.ts reads nothing private.
- **`wait.settled({ timeout })`**: `unsettled()` is empty and `!tw.map.isMoving()` (not `map.loaded()`, which missing base tiles can hold false); then
  `tw.map.triggerRepaint()`, which sets the overlay's camera and draws, and it waits for `frames` to go up and two animation frames to pass (panels
  draw in those); then `unsettled()` is read again, and it starts over if something new came (an edit can send a second one). Trips stay
  `wait.final()`'s. It answers `{ ms }`. A timeout names what it still waited for. With no network yet, `renderer.net` is empty and nothing draws:
  skip the frame count. A build without `tw.unsettled` gets an error saying to restart the Vite. No fallback to a fixed time.
- **`shot()` in `do` settles first**; `{ now: true }` takes the picture at once, for the moment in between. The lib's `shot` is unchanged.
- **`edit(op)` in `do`** is the existing `runEdit`, one item at a time, with `$node`, `$free`, `line` and `across` as in `edits`. It sets
  `editedAfter` as `edits` does, so a plain `wait.final()` waits for the right solve. Both go through one helper.
- Known limit until landing 5: a changed line is drawn on its track first and moves to its lane when the layout arrives.
- Proof: one game (`start nyc`), one `do`: `edit({ across: ... })`, `wait.settled()`, then `tw.unsettled()` is empty and `state.lines()` has the line.

## Landing 3 (part 3): only a new fault fails the call. About 35 min, Sonnet or codex
Files: `app/src/workers/clockState.ts#cs` (`edited`, new), `app/src/workers/clockEdits.ts#apply`, `app/src/workers/clockMain.ts#restart`,
`app/src/workers/clock.worker.ts#finalizeBeforeSave#flipSide`, `app/src/workers/clockInvariants.ts`, its test,
`checks/lib/reads.mjs#newBanners` (new), `checks/play.mjs#serve#client`, `checks/play-invariants.test.mjs`.
- **Why T-7149 made it strict** (notes/T-7138-diagnosis.md, notes/T-7149-plan.md): from 12-14 play.mjs printed a save's banners as "known invariant".
  Orchestrators waved them off ("predate the edit", T-7102) and nobody filed them, while Anita raised banners six times in two weeks. Most were real.
  What stays: a save's fault there at `start` or `reload` is refused until a task is named. One that shows later is printed, not refused (line 3), so
  the agent's report is what gets it filed.
- **The rule for the tag, in the app.** A break is the save's own ("since opening") only while no edit has been made since the game opened. From the
  first edit on, every break newly found is "found later". No set of lines, nothing worked out per line.
  - `cs.edited` is set at the top of `apply()`, which every edit goes through, refused ones and settings too, and in the two places that change track
    without it (`finalizeBeforeSave` past its early return, `flipSide`). A layout arriving or a looked-up name doesn't set it.
  - It is cleared in `restart()` only, beside `if (!reason) saves.edited = false`, so a rebuild after a panic keeps it. Set it in `flipSide` before
    its `restart`. (`saves.edited` itself won't do: each autosave clears it.)
  - `post` and `checkDrawn` tag with `!cs.edited`. Today's `opening` stays only as the first sweep's speed (50 lines a tick, not 1), renamed
    `fastSweep`; `checkEditInvariants` still turns it off. `editedGame` goes.
  - Cost, accepted: a save's fault first found after the agent's first edit fails the call. To tell whose it is, open the save again and look before
    editing (the how-to says so). About 139 of the 158 failures had no edit and are still fixed.
- **The rule for a call, in play.mjs:**
  - "found later": the call fails, as today, and so does each later call until a reload. The answer is still printed. `newBanners(texts)` picks these,
    for `do`, `sim` and `edits`.
  - "since opening": the call succeeds. Without `--banner-task`, the answer carries `saveFaults` once per fault, saying no open task names it and to
    put it in the report. The server keeps the list; its `stop` reply carries it and both of the client's `stop` prints show it. `stop` reads nothing
    new from the page, so a hung game still stops.
  - `start` and `reload` still refuse an opening fault without `--banner-task`: the filter keeps `uncoveredBanners` when `what === 'reload'`.
- Every standing check through `openGame`, and `edit_bench.mjs`, still fail on any banner at close: `failOnInvariant` is not touched.
- Proof: `clockInvariants.test.ts`: the drawn gap found once the layout arrives, after a `checkEditInvariants()` with no edit, is tagged opening (run
  on master first: it must fail); with `cs.edited` set, before the first sweep or after it, no break is. In `play-invariants.test.mjs`: `newBanners`
  drops only the opening ones.

## Landing 4 (part 1, and framing from part 4)

On master as T-8015 (288fb451d); its plan is notes/T-8015-plan.md. On 2027-01-03, a week after, count again with the script that plan names, before landing 5.

## Landing 5: settled includes the lines' lanes. About 40 min, codex or Opus
Files: `app/src/workers/linePlaces.ts#askPlaces`, `app/src/workers/clock.worker.ts#placesCame`, `app/src/workers/clockMain.ts`,
`app/src/workers/protocolState.ts`, `app/src/workers/clockClient.ts`, `app/src/main.ts`.
- The layout runs in its own worker, and the page can't tell one is owed. The state message says so (`askPlaces` already knows), and one small message
  clears it when a layout ends with nothing moved or fails; one that moved lines sends a state anyway. `tw.unsettled()` then lists "lines being laid
  out". No per-line work is added to an edit, and nothing waits on it but checks.
- Build it only if fixed waits before pictures of lines are still common a few days after landing 2. Proof: extend `linePlaces.test.ts`: owed after
  new rows, cleared after a pass that moves nothing and after one that fails.

## Who uses what changes, and must behave the same
| Thing | Users | Effect |
|---|---|---|
| `demandFinal`, `buildLine`, `acrossLine` (`checks/lib.mjs`) | **smoke.mjs**, t5382, t4055, t4509, t7650 | the file is not edited; smoke uses neither lib/play.mjs nor reads.mjs |
| `STATE.lines` | look.mjs:44 (num, name, `stops.length`, status), actions.mjs `newLine`, `openLine` | fields only added |
| `STATE.stations`, `selection` | t3556-play.mjs:122, 125; actions.mjs `placeStation`, `newLine`, `openLine` | unchanged |
| lib `shot`, `act.tool` | t3556, t4170, t4214, look, walk, edit_bench.mjs | only calls that threw before change |
| the break's `opening` flag | reads.mjs `formatInvariant`, InvariantPill.tsx:28, diag_report.mjs:36, edit_bench.mjs:155 | the words stay; the tag turns on the first edit alone, on Anita's own banner too |
| `play.mjs start`, `stop` output | tools/gemini_agent.py `open_game`, `close_game` | first lines unchanged |

Existing check to run in landings 1, 2 and 4: `t3556-play.mjs` (about 2 min). Run it once on master first and write the result here.

## Deletes, and the docs that name the old way
- Landing 2: the how-to's advice to reach through `page` for edits. CLAUDE.md line 85 (Playing the game) names `edit()`, and line 108 (Waiting) gives
  `wait.settled()` for an edit and `wait.final()` for trips.
- Landing 3: `editedGame` in clockInvariants.ts, replaced by `cs.edited`; the how-to's lines 20 to 22 on banners.
- Landing 4: the how-to's list of `act`, `see` and `state` calls is rewritten by question (read a line, a station; change something; wait; picture),
  shorter than today's. `docs/code-map.md` 538 to 540 stays true.

## Later, and not asked for
- Part 6 needs landings 2 and 4 (waits and reads on `window.tw`, no source modules); banners are off in a published build. `tw.display` (21 agents) is next by count.

VERDICT: simplest
