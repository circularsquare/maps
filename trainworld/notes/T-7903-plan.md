# T-7903 plan: agents play the game with fewer hand-written probes (parts 1 to 5)

**Settled (orchestrator, 12-26):** `edit()` inside `do` is in landing 2. A save's own fault that shows up after `start` doesn't fail the call; the answer and `stop` print it. Landing 5 waits a few days after landing 2 is in use. Nothing lands before 0.5.2 is out.

Planner plan7903, 12-26, by reading master 72947ce7d plus the main tree. No game was run. Paths are under `trainworld/`.
Nothing lands before 0.5.2 is out. Counts: `artifacts/trainworld/scratch/plan7903/reads.mjs` and `banners.mjs`, over the
track lead's `usage.json`; they match text, so read them as rough.

## For the orchestrator first
- **Most banner failures blame an agent for nothing it did.** About 139 of the 158 came in games whose call history shows no
  edit. The cause is in the app: a line layout arriving goes through `later()` (`clock.worker.ts` `placesCame`), and every
  follow-up ends in `checkEditInvariants()`, which marks the game as edited. A second full sweep drops the tag too. From then on
  the save's own faults say "found later", which fails every call, even with `--banner-task`. Part 3 is mainly this fix.
- **Reads are a smaller share than the task says.** 577 of 661 files hold page code, but much of it is each task's own (source
  modules, page elements, the renderer), which no general read replaces. By agent, of 137: fixed waits 103, line data 53,
  **raw edits sent from page code 40**, stations 29, the selection 17. So waits come before reads, and `edit()` joins them.
- Five landings, each its own launch with its own Files line as `--files`, one after another (1 to 4 all edit `checks/play.mjs`).
- Track rules: 0 added, 0 removed. Goals: none less true. What the player will see: nothing. No player text or changelog item.

## Invariant
**A play.mjs call fails only when what it asked for failed, or when the agent's own edits broke something; and "settled" is read
from the game, never guessed with a time.** Everything stays in play.mjs and the lib behind it. No second tool.

## Landing 1 (part 5, and the name half of part 4): calls that fail for no reason. About 25 min, Sonnet or codex
Files: `checks/play.mjs#runDo`, `checks/lib/play.mjs#shot`, `checks/lib/actions.mjs#tool`, `checks/play-calls.test.mjs` (new).
- **`state` and `see` can be called.** 12 failures were `state("counts")` or `see("toolbar")`, the form lib/actions.mjs uses
  inside. In `do`, both forms run the same read. Every STATE and SEE read is there, `toScreen`, `toLngLat`, `mapIdle` and `bridge`
  included (`state.toScreen` failed 5 times). The existing methods keep their arguments: `state.edgesFrom(5)` takes a number.
- **An unknown name says what exists**: `no read state.camera; state has: counts, lines, ...`. The same for `act`, `see` and `wait`.
  If built with a Proxy, `then` and symbols must return undefined, or `await state` hangs.
- **A probe may declare its own `g`, `page` or `state`** (11 failures, "already been declared"): the body runs in its own block.
- **`shot("name")` adds `.png`** when the name has no .png, .jpg or .jpeg ending (34 failures).
- **A snap turned off that the bar doesn't have is already off** (8 failures: `snap: { streets: false }` on regular track, where only
  tram has that switch). Turning one on that isn't there still throws.
- **`wait.final()` timing out says why** (36 failures read only "Timeout exceeded"): the view's version and round, the newest
  solve's version, the status tag, and, when it waits for a solve newer than the edits, that none has come and
  `wait.final({ after: null })` takes the last one. Catch it in play.mjs. `demandFinal` in `checks/lib.mjs` stays as it is.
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
- **New `tw.unsettled()`**: the list of those still true, in words ("an edit not shown yet"). It only reads. `clockClient` gets a
  small public getter for its waiting count, so main.ts reads nothing private.
- **`wait.settled({ timeout })`**: `unsettled()` is empty and the camera is still; then it asks for a redraw and waits for `frames`
  to go up and two animation frames to pass (panels draw in those); then `unsettled()` is read again, and it starts over if
  something new came (an edit can send a second one). Trips stay `wait.final()`'s. It answers `{ ms }`. A timeout names what it still waited for. With no
  network yet, `renderer.net` is empty and nothing draws: skip the frame count. A build without `tw.unsettled` gets an error
  saying to restart the Vite. No fallback to a fixed time.
- **`shot()` in `do` settles first**; `{ now: true }` takes the picture at once, for pictures of the moment in between. Only in play.mjs:
  the lib's `shot`, which standing checks call, is unchanged.
- **`edit(op)` in `do`** is the existing `runEdit`, one item at a time, with `$node`, `$free`, `line` and `across` as in `edits`. It sets
  `editedAfter` as `edits` does, so a plain `wait.final()` waits for the right solve. Both go through one helper.
- Known limit until landing 5: a changed line is drawn on its track first and moves to its lane when the layout arrives.
- Proof: one game (`start nyc`), one `do`: `edit({ across: ... })`, `wait.settled()`, then `tw.unsettled()` is empty and `state.lines()` has the line.

## Landing 3 (part 3): only a new fault fails the call. About 50 min, Opus or codex (the tag must not hide a real fault)
Files: `app/src/workers/clockInvariants.ts#post#checkDrawn#checkEditInvariants#sweepSome#noteEdited` (`noteEdited` new),
`app/src/workers/clock.worker.ts` (one call), `app/src/workers/clockInvariants.test.ts`, `checks/lib/reads.mjs#newBanners` (new),
`checks/play.mjs#serve#client`, `checks/play-invariants.test.mjs`.
- **Why T-7149 made it strict** (notes/T-7138-diagnosis.md, notes/T-7149-plan.md): from 12-14 play.mjs printed a save's banners as
  "known invariant". Orchestrators waved them off ("predate the edit", T-7102) and nobody filed them, while Anita raised banners
  six times in two weeks. Most were real. So what must stay: a save's fault can't pass without a task being named.
- **The rule for the tag, in the app.** A break is the save's own ("since opening") when no track edit has been made since the game
  opened, or when its line is on its first full check and no edit has changed that line. Anything else is "found later".
  - `noteEdited()` is called where the worker applies a track edit, beside that path's `markEdited()`. A layout arriving, a station's
    looked-up name and a setting don't count.
  - "First full check" is one set of line ids, filled when a game's first sweep starts. A line leaves it once checked with its
    layout in (or with no kept rows), or when it is among the sweep's `changed` lines after an edit. When `changed` is null after
    an edit, the set is emptied: what can't be told counts as new.
  - `checkEditInvariants` tags by "no edit yet" alone, since its lines are the edit's own.
  - Remaining hole, accepted: right after opening, an edit that breaks a neighbour line not yet checked is put on the save.
- **The rule for a call, in play.mjs:**
  - "found later": the call fails, as today, and so does each later call until a reload. The answer is still printed.
  - "since opening": the call succeeds. Without `--banner-task`, the answer carries `saveFaults` once per fault, saying no open task names it
    and to put it in the report. `stop` prints them again.
  - `start` and `reload` still refuse a fault they see on opening without `--banner-task` (`uncoveredBanners`, unchanged). That is the
    part of T-7149 that gets faults filed.
- Every standing check through `openGame`, and `edit_bench.mjs`, still fail on any banner at close: `failOnInvariant` is not touched.
- Proof: extend `clockInvariants.test.ts`: the drawn gap found once the layout arrives, with no edit, is tagged opening (on master it
  isn't: run that first, it must fail); after `noteEdited()` and a changed line, it is not.

## Landing 4 (part 1, and framing from part 4): one read for a line, one for a station. About 50 min, Sonnet or codex
Files: `checks/lib/reads.mjs#STATE.lines#STATE.line#STATE.station#STATE.frame`, `checks/lib/actions.mjs` (the `state` list),
`checks/play.mjs#runDo` (`shot`), `checks/play-calls.test.mjs`.
- **Today** `state.lines` gives num, id, name, stop ids, status, trains by level, exact, waypoints. Probes go to the page for stop
  names, the kind of line, riders, cars, why it is broken, and to filter. `state.stations` leaves out the lines that stop there
  and riders. `state.selection` gives only the kind and id, so the next step is always a hand-written lookup.
- **`state.lines({ name, status, mode })`** filters and adds `mode` (rail, hsr, tram, bus, ferry). Every field it has today stays, `stops`
  as numbers. It must accept null: the driver passes `null` when no argument is given, and `newLine` and `openLine` poll it that way.
- **`state.line(which)`**, `which` a num, id or name, or nothing for the selected line. What `lines` gives, plus:
  | Field | Source |
  |---|---|
  | stops: id, name, lng, lat | `save.stations`; a bus stop that is no station from `world.nodes`, name null |
  | letter, colour, lengthKm, cars, loop, oneWay, issue; per row: trains, trains an hour, round trip | `save.lines`, `lineStats` (`km`, ..., `rows`) |
  | riders: past 24 h, trains now, full now, left behind | `tw.today` (`LineToday`) |
  | riders a day in demand, and whether final | `twDemand.view().lines` |
- **`state.station(which)`**, `which` a num, id, name or [lng, lat] (the nearest), or nothing for the selected one: the row
  `state.stations` gives, plus level, kind (tram, port, brt), the lines stopping there (num, name), and boardings, alightings and
  transfers from `twDemand.view().stations`.
- A name held by several throws and lists their nums; an unknown one throws. Never a silent first match.
- **Alerts stay a panel read**: their text exists only in the line panel, and `act.openLine(name)` already returns it as `alerts`.
  `issue` and `status` say in data why a line doesn't run. The how-to names both.
- **`shot(name, { line })`, `{ station }` or `{ at: [lng, lat] }`, each with optional `zoom`**: moves the camera, settles, and takes the map area
  alone. A line is fitted to its stops with `map.cameraForBounds`, padding 60 and closest zoom 15, as the game's `locatePoints`
  does; a station or point defaults to zoom 16. The camera stays there.
- `state.selection()` is unchanged (`openLine` and t3556 read it). All sources are on `window.tw`, so 8800's build works too.
- Proof: one game on the typical save (`checks/player-saves.json`): `state.line()` after `act.openLine`, compared with `see.panel()` for the
  title and stop count, and one `shot({ line })` looked at.

## Landing 5: settled includes the lines' lanes. About 40 min, codex or Opus
Files: `app/src/workers/linePlaces.ts#askPlaces`, `app/src/workers/clock.worker.ts#placesCame`, `app/src/workers/clockMain.ts`,
`app/src/workers/protocolState.ts`, `app/src/workers/clockClient.ts`, `app/src/main.ts`.
- The layout runs in its own worker, and the page can't tell one is owed. The state message says so (`askPlaces` already knows), and
  one small message clears it when a layout ends with nothing moved or fails; one that moved lines sends a state anyway.
  `tw.unsettled()` then lists "lines being laid out". No per-line work is added to an edit, and nothing waits on it but checks.
- Build it only if fixed waits before pictures of lines are still common a few days after landing 2. Proof: extend `linePlaces.test.ts`: owed after new rows, cleared after a pass that moves nothing and after one that fails.

## Who uses what changes, and must behave the same
| Thing | Users | Effect |
|---|---|---|
| `demandFinal`, `buildLine`, `acrossLine` (`checks/lib.mjs`) | **smoke.mjs**, t5382, t4055, t4509, t7650 | the file is not edited; smoke uses neither lib/play.mjs nor reads.mjs |
| `STATE.lines` | look.mjs:44 (num, name, `stops.length`, status), actions.mjs `newLine`, `openLine` | fields only added |
| `STATE.stations`, `selection` | t3556-play.mjs:122, 125; actions.mjs `placeStation`, `newLine`, `openLine` | unchanged |
| lib `shot`, `act.tool` | t3556, t4170, t4214, look, walk, edit_bench.mjs | only calls that threw before change |
| the break's `opening` flag | reads.mjs `formatInvariant`, InvariantPill.tsx:28, diag_report.mjs:36, edit_bench.mjs:155 | the words stay; the tag becomes right, on Anita's own banner too |
| `play.mjs start`, `stop` output | tools/gemini_agent.py `open_game`, `close_game` | first lines unchanged |

Existing check to run in landings 1, 2 and 4: `t3556-play.mjs` (about 2 min). Run it once on master first and write the result here.
Edit time: landings 1 to 4 add nothing to an edit in a player's game; the sweep runs only on dev builds and 8800.

## Deletes, and the docs that name the old way
- Landing 2: the how-to's advice to reach through `page` for edits. CLAUDE.md line 85 (Playing the game) names `edit()`, and line 108
  (Waiting) gives `wait.settled()` for an edit and `wait.final()` for trips.
- Landing 3: `editedGame` in clockInvariants.ts, replaced by the edited flag and the set; the how-to's lines 20 to 22 on banners.
- Landing 4: the how-to's list of `act`, `see` and `state` calls is rewritten by question (read a line, a station; change something;
  wait; picture), shorter than today's. `docs/code-map.md` 538 to 540 stays true.
- `edits <file>` stays: it is the same helper as `edit()`, from a file.

## Later, and not asked for
- Part 6 needs landings 2 and 4 (waits and reads on `window.tw`, no source modules); banners are off in a published build.
- `edit()` in `do` is not in the five parts, but 40 of 137 agents wrote it by hand. Next by count, not planned: `tw.display`, 21 agents.

VERDICT: simplest
