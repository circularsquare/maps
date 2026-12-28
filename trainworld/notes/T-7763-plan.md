# T-7763 plan

**Call made mid-build, 12-28 10:23 (orchestrator, to t7763):** Opus reviewed your build: artifacts/trainworld/review/t7763-T-7763-code-written-opus.md. The model is right and the sim side holds; findings 1 to 6 and 8 are accepted, fix them all. Check each against the code first; if one is wrong, say so with the line. (1) No delete changes in this landing: send at only when stationUnder names the row's station, otherwise take the neighbouring row without the platform, and the red follows the same choice. (2) Keep the clicked point as lng/lat (or its fraction) from before any wait, in the click and in the hover's callback. (3) and (6) together: one loop in askSim.ts that hover and click both go through, one question in flight, the click a request nothing replaces; a stale answer is asked again; give up only on an empty or failed answer, a new game, or the tool put down. After a version change check the picked pieces still exist. The cache must not drop pieces a waiting click needs. (4) Leave delKey and hovered alone while the old red stays. (5) The test gets a long north-south piece compared with net.project, and for each one-track row with a station the planner is also called with that station. Any page test for the store goes beside the other app tests, small. (8) RemovalPlan.spans goes; the tests derive it from took. Finding 7: leave it, one line in your note. T-7748 uses askSim.ts next, so keep it free of anything about deleting. Then compile check, the nearest Rust test, typecheck, the new app test, gates, and one play.mjs run on a copy of the typical save: a delete on a piece with a station, one below zoom 9 with One track, and two deletes in quick succession. Leave test --full to GitHub. Write 'Code written' again, with what you did per finding.

**Call made mid-build, 12-28 10:54 (orchestrator, to t7763):** Second look by Opus: artifacts/trainworld/review/t7763-T-7763-fixes-opus.md. One fault to fix, by taking code out: fault A, a delete lost when the player switches tool right after the click. As it says: clear(), generation, the gen fields and the call in toolDelete.ts go; deleteClick reads gameStamp before the wait and stops if it changed; test 2 in askSim.test.ts goes with it, and in its place a test that a waiting click is answered after the hover's key is dropped. Check that nothing else relied on clear() (memory on leaving the tool: the version change and the 500 cap bound it). Fault B: only if it is a few lines (pick slot and edges again when the version changed), else one line in your note. Then askSim.test.ts, typecheck, gates, and one probe: click a piece, press another tool's key at once, the piece is deleted. No other runs. Fate: done.

**Call made mid-build, 12-28 14:59 (orchestrator, to t8133):** Review: FIX 1, 2: C:\Users\anita\projects\maps\artifacts\trainworld\review\t8133-T-8133-code-written-20261228145506729066-neon.md. First check each against the code; if one is wrong, say why instead of changing it. Settle both in the one place that decides (the sim's rows, not a second rule in the page), and add each to the existing test if it is a sim row. Section 5's three extras stay out. Then finish: tree WASM, typecheck, gates, and the one game probe for a hidden station (zoomed out, a stub too short to cut: nothing goes, today's tag), with a picture's full path. The full Rust run is GitHub's at the landing. Computer is full: at most 2 cores.

**Call made mid-build, 12-28 15:03 (orchestrator, answering t8133's question 1):** Yes, exactly that: release the hand claim and use the usual agent_cargo commands with the cores they are granted; 2 for your browser check. My '2 cores' only meant the browser part, sorry for the detour. Question: "Both review fixes verified and written. I started cores.py claim 2 t8133 per resume. agent_cargo.py:93 asks for 3 with min 2 and cores.py:605 records a manual claim under TW_CLAIM_PID only with a pool. TW_CORE_POOL is absent here so this hand claim will not enclose cargo. Can I release it and use the usual standalone agent_cargo commands with their automatic grants (possibly 3), limiting my own browser check to 2? I recommend that unless there is a supported way to cap cargo at 2."

**Call made before the build (12-28):** the store of answers (ask once per key and world version, one question in flight with the newest next, a click waits, nothing on an empty answer) goes in its own file, trainworld/app/src/map/askSim.ts, with the question passed in, instead of inside toolDelete.ts. T-7748 (bus stop hover) uses it next.

**From the check (12-28, notes/T-7763-check.md, PASS WITH FIXES); these count over the text below:**
- **The red never waits on track without a station inside the piece.** The whole piece is drawn red at once, as today, and the list's answer narrows it when it comes. Only the click waits for the list. So section 2's "one loss" goes; the old red staying until an answer is for pieces with a station inside.
- **One track through a station with several platforms:** the shared per-piece function gets the platform that goes along (station and slot), since today `track_plan` sketches `through_station`'s `pre` before `plan_removal` looks. Without it the row would keep the station's stub. The test has such a row.
- **Several pieces side by side:** the pick is the station's own track (`StationTrack`) only when every piece's row says nothing else goes, as `plan_removal` decides today over all pieces.
- **`heldAt`'s 1 m slack** becomes 1 / length, in fractions.
- Landing 2 is T-8133. Section 5's three extras stay out until Anita says yes.

**Worth doing, but as two landings.** T-7762 fixed the bug that started this. What is left still deletes the wrong thing in rare places (cases 1, 2, 4 and 5 below).
- **Landing 1 (T-7763):** the sim's list of stretches gives the red, the length and the parts a click names. No delete changes.
- **Landing 2 (needs its own id):** the same list says "station or track", and the page's measuring functions go. Five kinds of delete change, listed below.
- **Differs from the task text:** the list is not track-or-station alone. It also carries what goes, so the page's other delete question (`removalSpans`) goes too.

Everything here is from reading master at b43a4602c. I ran no game, build or test.

**The two it was to follow are finished** (ARCHIVE.md:440, 442).
- T-7762 (0acc4dd06) removed `partsOf`. It added `track_parts_at` and the `partsAt` question, asked while the pointer moves on a piece with a station inside.
- T-7667 changed when the passing tracks button refuses. It leaves nothing to wait for.

## 1. Model
**Invariant: a piece's stretches are cut in one place, the first step of `plan_removal`. The page only finds the pointer's stretch in that list.**
- `plan_removal` starts with a loop per piece that only reads the network: keep intervals, `removal_bounds`, sub-pieces. That loop becomes one function. The edit and the new read-only `TrackApi::delete_stretches(edges)` both call it.
- For each piece the list has rows for "all tracks" and, with 2 or more tracks, for each track alone. A row holds:
  - from and to
  - the station that keeps this place, or none
  - whether a one-track delete here takes that station's platform along (`through_station`'s rule)
  - the first and last part to name, or whole
  - what goes, and its metres
  - the refusal, where a cut can't be made (`split_joint`)
- A kept place between two stations changes over halfway between their middles.
- **Positions are fractions of the drawn line, not metres.** The sim's chainage is ground metres (`Piece::ground_s`). The page's `fractionAlong` measures the flat map. On a straight north-south piece at 50 degrees they differ by up to about 9 m over 20 km and 58 m over 50 km (L² tan(lat) / 8R).
- **Why nothing simpler works:**
  - Asking per point (today) costs a question per pointer move and still leaves the page choosing station or track.
  - Running the whole planner per row would sketch the splits for every row.
  - Sending the list with every edit would be whole-save work.
- **Track rules:** 0 rows added, 0 removed, `docs/track-rules.md` not touched. R88 and R36 already say this.

**What the page still decides, and why**
- What is drawn under the pointer: track stroke, station box, flyover, bus line, building. Only the page knows the pixels.
- Which track of a piece is nearest (`trackUnder`), and which pieces lie side by side there (`pickAt`).
- Hidden stations and levels. That is a view setting the sim doesn't have.
- All tracks or One track, Ctrl and Shift.

## 2. How the answer reaches the page
- **Asked** when the pointer first comes to a piece whose list isn't held. One question covers all the pieces side by side there. One is in flight at a time and the newest pointer goes next, as `nameParts` does now.
- **Keyed** by piece, for one `clickWorld().version`. A new version drops all lists. Put the lists down with the tool too, so another save never reads them.
- **Stale after** an edit, undo, redo, Construct or a blueprint switched on or off. Each changes the version: `buildWorld` in `clickMap.ts` adds a thousandth per waiting edit, and each new state raises the whole number. Moving the map's origin changes nothing, because positions are fractions.
- **An answer is kept only if the version is the same as when it was asked**, else it is asked again. The old red stays until then, as today.
- **A click waits for its list.** An empty or failed answer deletes nothing (T-7762's rule).
- **Cost against today:**

| | today | after |
|---|---|---|
| pointer moving along a piece with a station inside | `partsAt` again and again | nothing |
| each new pick near a station | `removalSpans`, sketching the splits | nothing |
| first time on such a piece, per version | both | one read, no sketch |
| first time on plain track, per version | nothing | one read |

- **The one loss:** on plain track the red now waits for one answer. While the worker is busy that can be noticeable. The question goes ahead of an edit's follow-up, as the two it replaces do.

## 3. Where the page and the sim disagree

| # | Where | Now | After | Delete changes? |
|---|---|---|---|---|
| 1 | On a platform where it runs over a joint into the next piece, box included | `onPlatform` and `anchorAt` know only the station's own piece. The red is further along, and that track goes. If the platform covers the whole piece, it is refused | The station is picked | **Yes** (L2) |
| 2 | On under 7 m of track between two cuts (planned branches can be 5 m apart), on a piece with a station | The sim refuses. `stationHolding` then takes the **first** station on the piece, however far away | Beside a station: that station. Between two branches: this bit and the next stretch go | **Yes** (L2) |
| 3 | Up to 7 m beside a station's stretch, where the sim moved a cut (staggered platforms, a ramp) | The red is not under the pointer, and that track goes | The station that keeps it | **Yes** (L2) |
| 4 | All tracks, on the track without a platform, station at a joint | Station. With the station inside a piece, that track alone | That track alone, in both | **Yes** (L2) |
| 5 | Zoomed out so stations aren't drawn, on a stub too short to cut | `stationHolding` doesn't check this, so the undrawn station goes | Nothing goes. The tag says why, with today's text | **Yes** (L2) |
| 6 | Long north-south pieces | The right track goes, but the red ends metres off | The red ends where the cut is | No (L1) |
| 7 | One track, on a platform past a joint | As case 1 | The station, as on the far side of a joint station today | **Yes** (L2, question 2) |

**The same before and after, but not consistent**
- A planned branch stops a delete only if a station stands inside the piece (`hasStation`; docs/ui-building.md:1050 says so). The exception moves into the sim as one line. Question 1 would remove it.
- All tracks, clicked away from a joint station with a platform on one track only: the bare track beside the platform goes too, but isn't red. `plan_removal` leaves it out of `spans`. Question 3.

## 4. What the player will see
- **Landing 1:** the same deletes. The red no longer changes late as the pointer passes a station. On long north-south track it ends in the right place. On plain track it appears after one answer.
- **Landing 2:** pointing at a platform always means that station, also past a joint. A delete never takes a station away from the pointer or one that isn't drawn. A bare track beside a one-sided platform goes alone at every station.
- No new strings. There is no price to change: a delete refunds nothing, and its tag, question and big-delete limit use the length from the list.

## 5. Not asked for (out of the build until yes)
1. Should a delete also stop at a planned branch when no station stands inside the piece? It would once the branch is constructed. I'd say yes: it removes the exception.
2. With One track on a platform past a joint, should only that platform and track go, as on the station's own piece? I'd say yes. It is a small change in `through_station`.
3. Should the red also cover the bare track beside a one-sided platform that an All tracks delete takes? I'd say yes.

## 6. Steps, landing 1
1. **`links.rs`:** move the per-piece loop out of `plan_removal`, and the rule for which sub-pieces are shown. No behaviour change; the suite passes before going on.
2. **`delete_stretches.rs` (new):** for each row, build the target the click would build (`track_parts_at`'s walk, then `through_station`), then call the shared function. Work out `pick_cuts` and `platforms_on` once per piece.
3. **Worker:** one question, `deleteStretches`, replaces `partsAt` and `removalSpans`, in the same "goes ahead of a follow-up" class.
4. **`toolDelete.ts`:** a small store of lists. `removalAt` takes parts, `at`, length and red from the row. `heldAt` and `stationHolding` stay and read the row.
5. **`remove.ts`:** `removeThing` for track is given the length and whether a station keeps some of the piece. Only `toolDelete.ts` calls it for track.
6. **`drawGone`:** trims by the row's fractions. Its branch for "the same track on the piece beyond" goes: `through_station` adds parts and never another piece. docs/ui-building.md:943 still claims it does, so correct that.
7. **`edit-steps.mjs`:** the `delete` trial previews with `removal_report`, which master has too.

**Landing 2:** `deletePick` keeps only the pixel picks, and the row decides station or track. One rule covers bare tracks: "all tracks" kept here but this track free means this track alone. A hidden station's row gives the stretch beside it. The case 2 merge is a few lines in `delete_stretches.rs`.

**Landing 2's files:** toolDelete.ts, remove.ts, delete_stretches.rs, the same Rust test, docs/ui-building.md, one changelog item. Its own task: see TASKS.md.

## 7. Readers (grep, comments left out) and the one owner

| What | Read at | Owner after |
|---|---|---|
| `anchorEnds`, `nearStation`, `plannedGoneM` | remove.ts:68, 235, 236; toolDelete.ts:445 | the list (L1) |
| `hasStation`, `inParts`, `withParts` | toolDelete.ts:269, 276, 281, 287, 377, 401, 523 | the list (L1) |
| `part_at` | clockQueries.ts:117; links.rs:116; pick_removal_tests.rs:375, 383 | the list (L1) |
| `track_parts_at` | clockQueries.ts:117; pick_removal_tests.rs:380, 391 | the list (L1) |
| `removal_spans` | clockEdits.ts:804; edit-steps.mjs:329; crossover_tests.rs:584, 616, 644; pick_removal_tests.rs:354, 376 | tests only (L1) |
| `station_track_removal_spans` | clockEdits.ts:803; oneway.rs:124 | tests only (L1) |
| `track_removal_spans` | none | gone (L1) |
| `removalSpansAnswer` | clockQueries.ts:115 | gone (L1) |
| `partsAt`, `removalSpans` names | clockFollowUpOrder.ts:70; protocolEdits.ts:657-658; t5495-clock-msg-table.mjs:127 | `deleteStretches` (L1) |
| `stationUnder` | toolDelete.ts:104, 105, 265, 334 | the list (L2) |
| `stationStub`, `anchorAt`, `onPlatform` | toolDelete.ts:173; 190; 79, 203 | the list (L2) |
| `bareTrackBesideAnchor`, `stationHolding`, `heldAt` | toolDelete.ts:262; 457; 346, 531 | the list (L2) |
| `anchorsOn` | remove.ts:67; toolDelete.ts:201, 230, 274, 309 | the list (L2) |

- `anchorsOn` in stationSnap.ts and stationTool.ts:1004, and `heldAt` in stopMarkers.ts, are other things with the same names.
- **Other tools don't read these, so none move.** Convert, Construct and selection take whole pieces (`pickAt`, `trackUnder`). The Select tool's Remove, box picks included, goes through `removePicked` with `take`, which removes stations as well. I found no drag in the delete tool. The hover's tag (`deleteTag`) and the touch bar read `delHover`, which stays.

## Deletes
- **Landing 1, app:** `anchorEnds`, `nearStation`, `plannedGoneM`, `hasStation`, `inParts`, `withParts`, the `answers` and `asking` maps, `removalSpansAnswer`, both old questions.
- **Landing 1, sim:** `part_at`, `track_parts_at` and `track_removal_spans`. `removal_spans` and `station_track_removal_spans` become test-only: they are what the list is compared with.
- **Landing 2, app:** `stationUnder`, `anchorAt`, `onPlatform`, `bareTrackBesideAnchor`, `stationHolding`, `heldAt`, `stationStub`, `anchorsOn`, `STATION_TRIM_MARGIN_M`, `STATION_TRIM_JOIN_M`.
- Saves are not affected.

## 8. Edit time and derived state
- **Nothing is added per edit.** Two whole-world jobs on the page go: `anchorEnds` builds a map of all track after an edit (L1), and `stationUnder` searches every piece at a track end (L2).
- **Per question:** one `pick_cuts` (a pass over the platforms; today's two questions make several), one `platforms_on` (a search bounded by platform reach), then at most (tracks + 1) x (a few rows per cut). No sketch, no loop over lines.
- **Derived state:** the page's lists, dropped as in section 2. They replace `answers`, which has the same key and lifetime.

## Production files
- `trainworld/app/src/map/toolDelete.ts#*`
- `trainworld/app/src/game/remove.ts#*`
- `trainworld/sim/src/track/wasm/delete_stretches.rs#*`

(Landing 2, T-8133.)

## 9. Files of landing 1 (on master)
- `trainworld/sim/src/track/wasm/delete_stretches.rs#*` (new)
- `trainworld/sim/src/track/wasm.rs#mod delete_stretches` (new line)
- `trainworld/sim/src/track/wasm/links.rs#plan_removal#removal_spans#track_parts_at`
- `trainworld/sim/src/track/wasm/oneway.rs#through_station#track_removal_spans#station_track_removal_spans`
- `trainworld/sim/src/track/wasm/rebuild.rs#part_at`
- `trainworld/sim/src/track/wasm/pick_removal_tests.rs#t7260_delete_past_platform_across_joint`
- `trainworld/app/src/workers/protocolEdits.ts#ClockQ`
- `trainworld/app/src/workers/clockQueries.ts#removalSpans#partsAt`
- `trainworld/app/src/workers/clockEdits.ts#removalSpansAnswer`
- `trainworld/app/src/workers/clockFollowUpOrder.ts#CLOCK_MSG_CLASS`
- `trainworld/app/src/map/toolDelete.ts#removalAt#hasStation#inParts#withParts#stationHolding#heldAt#deleteHoverNow#nameParts#hoverRemoval#showRemoval#drawGone#deleteClick`
- `trainworld/app/src/map/askSim.ts` (new)
- `trainworld/app/src/game/remove.ts#anchorEnds#nearStation#plannedGoneM#removeThing`
- `trainworld/checks/lib/edit-steps.mjs#runCity`
- `trainworld/checks/t5495-clock-msg-table.mjs#isRemoval`
- `trainworld/docs/ui-building.md`, "Deleting"
- `trainworld/docs/track-and-service.md`, the paragraph naming `part_at`


## 10. Tests and done
- **No new Rust test function.** R88 already names five. Extend `t7260_delete_past_platform_across_joint`, which uses the functions that go. It must show:
  - the rows cover each piece end to end
  - for every row, what goes equals what the planner gives for the click that row names
- **Scenes:** the ones in that test (platform over a joint both ways, planned branch with two platforms and with one), plus `double_line`, `four_track` and `joint_station` from `wasm/tests/scenes.rs`.
- **Landing 2** adds the station for cases 1 to 4 to that test. Hiding (case 5) is page code: one game probe.
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `node trainworld/checks/t5495-clock-msg-table.mjs`
  - `node trainworld/checks/edit-work.mjs <tree> --saves typical`
  - `node trainworld/checks/gates.mjs --change feature`, for the typecheck (the allowlist refuses `typecheck.mjs` to Gemini)
- **One game run** with `play.mjs`, on T-7762's scene (notes/T-7762.md). The red and tag at 700 m and the click match its "after" table in both modes. A pointer sweep along the piece posts one question.
- **Stop rules:** that sweep posts no more questions than master's in the same run. `edit-work` shows no edit above master's.
- **Master's results:** I have not run `t5495` or `edit-work`. Run `t5495` on master first.

## 11. Goals
None further away. Track 2 ("Laying or deleting a track only affects that track") gets truer with cases 2 and 5. Case 5 shows a refusal that already exists, where today an undrawn station is deleted.

## 12. Overlaps and order

| Work | Shares | Order |
|---|---|---|
| T-8115 (tw/t8115) | No file. It edits `platforms.rs`, whose `plan_removal_ops` a delete calls | Any |
| T-8054 (tw/t8054, b1e630a66) | No file landing 1 edits | Any |
| T-7999 (tw/t7999) | `protocolEdits.ts`, `clockEdits.ts`, `ui-building.md`, in other functions | After it: it is far larger |
| T-7302 (tw/t7302c) | No file. `drawGone` calls `drawnLines` and `strokesFromDrawn` in `trackStrokes.ts`, which it edits | After it if it is close; else whoever lands second runs the typecheck |

## 13. Estimate
- **Landing 1:** 80 to 90 minutes. **Landing 2:** about 60.
- **From** (notes/agent-tokens.jsonl): T-7762 took 123 minutes with its game probes (Opus, +102/-73 lines); T-7260 took 15 (Astra, sim only).
- **Lines, a guess:** about 220 app lines out and 90 in over both landings; about 130 Rust in and 50 out.
- **Builder:** Gemini Neon.

VERDICT: simplest

**Shared with T-7748 (bus stop hover):** the page's side could be one helper: ask once per thing and world version, keep the answer, drop it when the version moves, make a click wait for it, and do nothing on an empty answer. Positions as fractions of the drawn line may fit there too. The sim's side shares nothing.
