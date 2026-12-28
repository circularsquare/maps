# T-7469 plan: the card lists lines that stopped while loading, for every save

**Call made mid-build, 12-28 12:50 (orchestrator, answering t7469's question 1):** No restart by me is needed: play.mjs start refreshes the dev server's modules by itself, but only while no game is open on the port. So in your tree run play.mjs stop --port 6109, then play.mjs start nyc --port 6109, check that http://localhost:6109/src/workers/clockSaveOpen.ts now has savedLines, and repeat your probe once. That retry is authorized. If stop or start is refused to you, hand back with Fate: left: the game check, and name the refused command. Question: "T-7469 browser setup: the probe on :6109 saw no running header, and play.mjs do confirmed the served clockSaveOpen.ts lacks savedLines despite the edited file on disk. dev-nowatch caches modules and reload keeps the cache. Can you refresh the hosted game and tell me when to retry once, or should I hand back for verification? I recommend a refresh and one retry because the game never reached the new code."

**Call made mid-build, 12-28 12:50 (orchestrator, answering t7469's question 2):** My mistake, keep to your brief. Hand back now with Fate: left: the game check. I resume you at once, and the runner then opens the game afresh on your present code. Question: "The launch brief explicitly prohibits me from running play.mjs stop or start and says use only do, sim, edits, reload or status. Can you run the stop and start on 6109 yourself and let me verify savedLines and repeat the probe once? Otherwise I will hand back the game check as left."

**Call made mid-build, 12-28 12:52 (orchestrator, to t7469):** The game on 6109 should now be freshly opened on your present code. First check that http://localhost:6109/src/workers/clockSaveOpen.ts has savedLines; if it doesn't, hand back at once and say so. Then repeat your probe once, finish the remaining checks, and report.

**Call made mid-build, 12-28 12:55 (orchestrator, answering t7469's question 1):** Yes, go ahead on 6103: that is your game now and it has savedLines. 6109 was the old one. Run the probe there, finish the remaining checks, and report. Question: "Resume says check :6109 and hand back if stale, but the new launch assigned :6103. The current hosted game on :6103 has savedLines confirmed via play.mjs, while the retired :6109 refuses connection. I recommend running the authorized probe once against :6103. Proceed there or hand back?"

**Call made mid-build, 12-28 13:02 (orchestrator, to t7469):** One more game run is authorized. Cause of the last miss: tw.ask.value doesn't exist; read the card from the page itself (its dialog text), never through tw.ask. Check on your own hosted game, whichever port this run gives you: (1) a save whose header says a line ran, opened where that line stops while loading: the card appears and names the line, with a picture; (2) save, reopen: no card. Then report with the picture's full path and Fate: done. The code review comes after that.

**Read notes/T-7469-check3.md with this plan (orchestrator, 12-28): its corrections and file list win over the text below.** The comparison already lives in the sim
(`load_changes`), so the work is: every save writes which lines ran, and every load hands that list over. Settled: the first line is 'Your save was updated. Trains need real track
to turn back.'; a v0.5 save without the list names no stopped lines on its first opening, the early betas of T-7570 included; no code for T-7554's one save. Community views keep
showing the card. T-7985 comes after this and puts its own rows on the same card: leave it one place to add them, build nothing for it. English only.

Written against master 3d409d020. Nothing was run, and this isn't saved to a file (this session is read-only). Paths are under `trainworld/app/src/` unless they start with `trainworld/`.

**Folded in 12-26 (T-7554, closed):** the card should also name qmdm82q3 L4, partly built. That 0.4 save has no record of which lines ran, so check first whether the rule here can cover it; one save, so no code only for it.

**Read first**
- **Goals:** no new refusal or rollback, and no goal gets less true. The task has no goal tag.
- **Older notes are out of date.** T-7455 (f7772cd2b, today) deleted the sim's `running_before_repairs`, `record_stopped` and `load_stopped`. The list is now made in the app by `stoppedOnLoad`, from the save's money record, for v0.4 saves only.
- **T-7429's note can't be reused.** `load_built` says whether a route was all built, not whether the line ran. It is also read after the network has been worked out under today's rules.
- **One gap in "every save":** v0.5 saves made before this update don't say which lines ran. The first time each one opens, the card can't name stopped lines, same as today. Every later save can. See "Question for Anita".

## 1. The model
**Invariant:** a line is on the card if the save says it was running and it isn't running once the save has loaded.

- Each save's header gets `running`: the ids of the lines running when it was written, numbered as the load will number them. It is always written, even when empty.
- `stoppedOnLoad` compares that list with `lines_info` once, for every save.
- A save without the list is converted as it opens:
  - **v0.4:** the lines its money record shows running in its last 7 days, as today.
  - **v0.5 before this update:** an empty list.
- After that there is one comparison and one card, whatever the save's age.

**Why nothing simpler works**
- **Money record for every save:** it would list a line the player broke or stopped in the past week, again on every load. The brief rules that out.
- **Working it out from the saved track:** a load judges the track by today's rules, so a line stopped by a rule change looks as if it never ran. That is the case this task is for.

**Track rules:** 0 rows added, 0 removed, 0 reworded.

## 2. Places that change
- **`workers/saveFile.ts`**
  - `SaveHeader` and `HEADER_FIELDS` get `running` (a list of numbers).
  - No save level file: `docs/architecture.md` and `save.rs` both say a new top-level field needs none, because older builds already refuse a field they don't know.
- **`game/sharedSave.ts#FIELDS`**: the same field, checked as a list of numbers. The type makes this required.
- **`workers/clockPanic.ts`**
  - `loadedLineIds` becomes `savedLines`. One read of `lines_info` gives both the id map and the running ids. A line's saved id is its row's position.
  - `Kept` and `modelNow` carry both, so a download from a stopped model has a list that matches its kept network.
  - If the read fails, both are absent, as the id map is today.
- **`workers/clockSaveOpen.ts`**
  - `header` writes `running`, from the live model or the kept copy.
  - `openSave` picks the list (the header's, else the conversion) after `loadLineDays`, and passes it to `restart`. A new game started from a real network passes none.
- **`workers/loadStopped.ts`**
  - `stoppedOnLoad` takes the rows and the ids that ran.
  - New `ranInV04` holds today's money-record rule. If the record is unusable, it returns every line that is running or broken now.
- **`workers/clockMain.ts#restart`**
  - Takes the list as an optional argument, and builds `changes` whenever it has one and the load goes into a slot.
  - New games, rebuilds after a crash and Community views pass none or have no slot, so they show no card, as today.
  - `source === "v0.4"` stays only for the legacy station redraw question, which is a separate feature.
- **`i18n/messages/en.json`, `i18n/context.json`**: the card's opening line.
- **`ui/ToolNotes.tsx`**: no change.

**Stop rules**
- An existing case in `loadStopped.test.ts` changes its expected list: stop and report.
- A save made and reopened on the same build lists a line that was running: report the line. Don't filter it out.

## 3. Readers
| Thing | Readers | Owner |
|---|---|---|
| `stoppedOnLoad` | clockMain.ts:32, :843; loadStopped.test.ts:5, :18 | loadStopped.ts |
| `loadedLineIds` | clockPanic.ts:49, :57; clockSaveOpen.ts:25, :37 | clockPanic.ts |
| `Kept.lineIds` | clockPanic.ts:41, :57, :267-270; clockSaveOpen.ts:37 | clockPanic.ts |
| `restart` | clock.worker.ts:1111; clockPanic.ts:288; clockSaveOpen.ts:399, :462 | clockMain.ts |
| `lineDays` (the map) | clockMain.ts:25, :843; clockSaveOpen.ts:23, :37; clockMoney.ts | clockMoney.ts |
| header field lists | saveFile.ts:109, :363; sharedSave.ts:55 | `SaveHeader` |
| `load_changes` (app) | clockMain.ts:843 | wasm/saves.rs |
| `loadChanges` | ui.ts:430; main.ts:28, :1153; ToolNotes.tsx:273, :280; clockClient.ts:1007, :1217; checks/lib.mjs:137-140 | ui.ts |
| `toolNotes.changesLead` | ToolNotes.tsx:285 | en.json |

- `saveNetKey` (demandCache.ts:90) reads named header fields only, so kept trips are still found.
- `copyFromShare` and `forShare` pass the field through. Someone opening a shared copy is told about lines that stopped since it was shared.

## 4. Deletes
- The v0.4-only condition on the card's `changes` in `restart`, and its `conversion` variable.
- The money-record rule inside `stoppedOnLoad`. It moves to the conversion.
- `loadedLineIds`, replaced by `savedLines`.
- The `ui-panels.md` sentence saying a v0.5 save skips the card.
- No second list or card remains. The v0.4 conversion stays as long as v0.4 saves open, since they can't say which lines ran.

## 5. What the player will see
When any save opens and a line that was running no longer is, the card that v0.4 saves get now appears and names it. A line that wasn't running when you saved is never listed for saves made from this update on. Once the game saves again, the card doesn't repeat. If nothing changed, there is no card.

The card's other two groups, free crossovers and lost passing tracks, now also show for a v0.5 save. This follows from having one card for every save. It should only happen for early v0.5 saves that still get those one-time repairs.

**Strings**

| Where | Old | New |
|---|---|---|
| Opening line | Your save was updated for v0.5. Trains need real track to turn back now. | Your save was updated. Trains need real track to turn back. |
| Stopped group (reused) | # line stopped running / # lines stopped running | same |
| Crossover group (reused) | # line got free crossovers / # lines got free crossovers | same |
| Station group (reused) | # station lost its passing tracks / # stations lost their passing tracks | same |
| Button (reused) | Close | same |

- Both opening sentences are true for every save. The second explains most v0.4 stops, but may not be why a v0.5 line stopped. The shorter choice is "Your save was updated."
- Other languages show the English opening line until the next translation batch.

**Changelog:** one `track --fix` item: "Opening a save now lists every line that stopped running while it loaded." Its note says it supersedes c995.

## Question for Anita (not built until she answers)
- The first time a v0.5 save from before this update opens, the game can't tell which lines were running. Should the card leave them out that once, or guess from the past week's money? The guess could name a line you broke yourself. I'd leave them out. This plan does that.

## Not asked for
- Should clicking a line on the card go to it on the map? Today the names aren't clickable.
- Should each stopped line show its reason, as the Issues list does?

## 6. Edit time
Unchanged. The crash copy already reads `lines_info` once per whole copy, and that same read now gives the running ids. Nothing is added to edits recorded without a whole copy, or to previews. A load adds one pass over the lines.

## 7. Derived state
None. The list is written with each save and used once as it opens. The crash copy's list is made with its network and replaced with it.

## 8. Production files

- `trainworld/app/src/workers/saveFile.ts#SaveHeader#HEADER_FIELDS`
- `trainworld/app/src/game/sharedSave.ts#FIELDS`
- `trainworld/app/src/workers/clockPanic.ts#Kept#loadedLineIds#savedLines#modelNow`
- `trainworld/app/src/workers/clockSaveOpen.ts#header#openSave`
- `trainworld/app/src/workers/clockMain.ts#restart`
- `trainworld/app/src/workers/protocolState.ts#FromClock`
- `trainworld/app/src/i18n/messages/en.json`
- `trainworld/app/src/i18n/context.json`
- `trainworld/docs/ui-panels.md`
- `trainworld/docs/architecture.md`
- `trainworld/changelog/next.json`

## 9. Tests and done
**`loadStopped.test.ts`** (extend it)
- Every present case goes through `ranInV04` and keeps its expected list. They pass on master today.
- New cases:
  - a line that ran when saved and is now broken is listed;
  - one now waiting on blueprint track is listed;
  - one not running when saved isn't listed, even with money from yesterday;
  - an empty list lists nothing.

**One game run**, from a scratchpad script on the worker's own Vite. Copy `acrossLine` (checks/lib.mjs) for the line and `craft` (checks/t1826-saves.mjs) for rewriting a save.
1. Build a line and save. The header lists it as running.
2. Delete a piece of its track so it stops, and save again. The header no longer lists it. Reopen that save: no card.
3. Put the first save's header on the second save's network and open it. The card names the line. Take one screenshot.
4. Let the game save, then reopen it: no card.

Step 3 has the real shape: the save says the line ran, and it doesn't run after loading. On master it shows no card. If it doesn't reproduce in 2 runs, stop and report the shape you need.

**Budget row:** App logic. No benchmarks. No Rust changes, so no WASM build and no `held-saves.mjs`: no track load code is touched.

**Done commands**
1. `npm run test:ts --prefix trainworld/app src/workers/loadStopped.test.ts`
2. `npm run check --prefix trainworld/app`
3. `node trainworld/checks/i18n.mjs`
4. `node trainworld/checks/gates.mjs --change feature`

**For the orchestrator**
- `docs/orchestrator/publish.md` says a new header field needs a save level file. `docs/architecture.md` and `save.rs` say a top-level one doesn't. The code matches the last two, so publish.md should be corrected.
- Checks that open an early v0.5 save without `dismissLoadDialogs` may now meet the card.

## 10. Estimate
**35-45 minutes**, one landing. T-7455's build of the same function took 26 minutes. T-6305, which first made the card, took 15 in its last run. This one adds the header field and a four-step game run.

**Builder:** Gemini Neon. The files are known and the open choices are settled here.

VERDICT: simplest
edit time ok
derived state: none
visible: the card for every save as asked; its crossover and passing track groups also show for early v0.5 saves
goals: none further away
gaps: one, v0.5 saves from before this update list no stopped lines the first time they open (question for Anita)

