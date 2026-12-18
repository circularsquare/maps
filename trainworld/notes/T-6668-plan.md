# T-6668 plan: old saves load as they are (R76, then D6, go)

**Call made mid-build, 12-16 01:01 (orchestrator, to t6668):** Review findings: artifacts/trainworld/gemini/t6668-review.md (Neon). The failing test is a fixture fault, not the code: the saved ring still carried a return path, so it never ran under the old rules. Fix the setup as the review says (clear line_back for the line before a.save() in loop_way_tests.rs), keep the expectation [0]/[l] as planned, fix any other findings, then run your full tests (agent_cargo.py test --full) and report. A failing test: fix your own code or setup; ask before changing an expected result, loosening a check or changing a rule.

**Call made mid-build, 12-16 01:04 (orchestrator, answering t6668's question 1):** Leave them: they're not yours and not from your change. Name them in your report in one line (help.shiftTrack, help.autoClick, help.autoTrack missing context; trackPicture.makeAuto missing {key} in 15 languages) and carry on. Question: "T-6668: node trainworld/checks/i18n.mjs --no-scan fails only unrelated existing keys (missing context for help.shiftTrack, help.autoClick, help.autoTrack and missing {key} for trackPicture.makeAuto in 15 languages). My diff removes only toolNotes.changesOneWay. Should I leave those to their owner and report the existing fault, or change those translations here? I would leave to owner to avoid overlapping unrelated player text changes."

**Call made mid-build, 12-16 01:19 (orchestrator, to t6668):** The orchestrator ran the full Rust suite for you outside the sandbox (agent_cargo.py --tree t6668 test --full): 2126 passed, 0 failed, 49 ignored, your corrected test included. Its log: C:/Users/anita/AppData/Local/Temp/claude/s/091332276451/scratchpad/cargo6668.txt is not readable to you, so take this as the result. Don't rerun the suite. Finish the rest: agent_cargo.py wasm, typecheck, node trainworld/checks/held-saves.mjs (this changes how old saves load), the Korea conversion check, gates, then report with Fate. If a core wait blocks a command again, stop and name it.

**Call made mid-build, 12-17 15:22 (orchestrator, to t6668b):** Your plan is trainworld/notes/T-6668-plan-L2.md (landing 2: updates no longer retry old lines), with its check trainworld/notes/T-6668-L2-check.md. trainworld/notes/T-6668-plan.md is landing 1's, already landed: use it only for background. Its last section (task M) and landing 3 are not yours. Held-saves stop rule as the L2 plan says: any difference on the 12 saves at level 73 or below means stop and report.

**Call made mid-build, 12-17 15:47 (orchestrator, to t6668b):** FYI from the orchestrator: T-6834 landed on master (d28a68e67) and changed app/src/workers/protocolEdits.ts, which your tree also changes. Before you report, rebase your tree onto master with node trainworld/checks/agent-tree.mjs rebase t6668b (resolve conflicts, then agent-tree.mjs continue t6668b).

**Call made mid-build, 12-17 16:20 (orchestrator, to t6668b):** Orchestrator: Opus review PASS (artifacts/trainworld/claude/t6668b-review.md). I deleted app/src/game/legacyRetry.ts in your tree (staged). The 5 Helsinki L10 diffs fail on master too (not yours); your 28 level 80-93 diffs are the plan's expected ones and I'll pin them at landing. Run npm run check --prefix trainworld/app and gates.mjs --change delete once more, no other test runs, then report with Fate: done.

**Call made mid-build, 12-18 03:01 (orchestrator, to t6668c):** Opus review findings: artifacts/trainworld/claude-reviews/t6668c.md (FIX, 1 finding, no plan change). Fix it, then run the full Rust suite (agent_cargo.py test --full), npm run check, the gates, and the held-saves conversion check if your brief allows it (else say it is owed to landing), and report. List every in-game string removed, old text exactly as shown. A failing test: fix your own code and carry on; ask (question.py) before changing a test's expected result, loosening a check or changing a rule.

Candidate 7 of artifacts/trainworld/scratch/orchestrator/track-rules-trim/proposals.md, her 12-15 "yes, this sounds
great", which overrides her 12-12 yes on D6. Written against master fb25b7ccb. Paths are under
`trainworld/sim/src/track/` unless they start with `trainworld/`. Nothing here was run. This is a removal: no rule is
added and nothing new is open to the player.

**Too big for one landing. Three landings, by what goes:**
1. **T-6668 (this plan): old rings load as they are.** R76 and E26's old-save clause. About 35 min.
2. **New task: updates no longer retry old lines.** The retry half of D6. About 45 min. Outline below.
3. **New task: v0.4 turning goes.** D6 itself: legacy ends out of the router, the save, the mend and the app. About
   100 min; its planner may split it again. Outline below.
The task's Goal ("the repair code is gone") is true only after 3. T-6668 is retitled to landing 1; the orchestrator
files 2 and 3 with {goal:T8}, 3 {after} 2.

## Simplest model and invariant
- **Invariant:** loading a save converts it and never changes a line's settings to make it run. A line that can't run
  under today's rules shows broken, exactly as the same network would in a new game. Today two load repairs break
  that: a ring set both ways is quietly made One way (R76), and an end with no room for a crossover gets v0.4 turning
  and a retry on each update (D6).
- The load's free crossover mend (`mend_cycles`, laying real crossovers on built track for lines that ran before) is
  conversion, not a repair of settings: it stays in all three landings. Without it most old lines would break.
- Nothing simpler: these are deletions.

## Track rules (her 12-15 picks)
- **Landing 1: removed R76** ("A ring set both ways that can't run the other way is set One way when an older save
  loads, as R62 does (her 12-12).").
- **Landing 1: E26 changed**, its old-save clause gone (an "except" counts as a rule, GOALS T8). New wording, on top
  of T-6544's "ring" to "loop": "A loop set both ways whose return lap can't be routed shows as broken (`NoLapBack`),
  keeping its setting, not as a one-way loop." Her 12-15 yes named this clause; listed here as the close check wants.
  (T-6544 also rewords R76 to "A loop set both ways that can't run the other way is set One way when an older save
  loads, as R62 does (her 12-12)."; that is the row this landing deletes.)
- **Landing 2: D6 changed**, its retry clause gone: "Loaded lines without crossover space on built track turn at the
  last stop without added delay under an alert."
- **Landing 3: removed D6.**
- Added 0. Rows minus 1 now, minus 2 after landing 3. Goal T8 still untrue; held by the other T8 tasks.

## Landing 1: places that change
- **wasm/mend.rs**
  - `mend_old_cycles`: the `old` list (fed only to `one_way_old_rings`), the call, and adding its result to
    `mend.mended` and `mend.one_way` go, with the two comments about One way. `old_rule` goes too: with `old` gone it
    is read only in `old_rule || fails`, and its first term (`lenient && fails && ...`) already implies `fails`, so the
    crossover mend's pick is `fails || open_lap(l) || dropped`. Same lines picked as today.
  - `one_way_old_rings`: deleted.
  - `MendOut.one_way`: deleted.
- **wasm/saves.rs `load_changes`:** no kind 3 rows ("loops now run one way"). Such a ring that ran before the load is
  already reported by `record_stopped` as kind 0 ("lines stopped running").
- **wasm/lines.rs:** `close_way` keeps `pub(super)`: T-6544 adds a caller in wasm/route_search.rs `turn_data` (in
  its tree at route_search.rs:109). T-6544 also moves `one_way_old_rings` onto a new `lines.rs` `single_lap`; with
  `one_way_old_rings` gone, `close_way` is `single_lap`'s only caller, so `single_lap` becomes private (`fn`).
- **app/src/ui/ToolNotes.tsx `changeRows`:** case 3 goes.
- **i18n:** `node trainworld/checks/l10n.mjs drop toolNotes.changesOneWay`. (`issues.noLapBack` stays: issues.ts:87.)
- **Docs:** track-rules.md deletes R76 and rewrites E26 as above. docs/track-and-service.md: the sentence "After that
  search, an old ring still missing its return lap switches to One way if a single lap works on existing track (R76)."
  goes.

## Landing 1: readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `one_way_old_rings` | def wasm/mend.rs:165; only caller :149 | mend.rs |
| `MendOut.one_way` | wasm/mend.rs:15, :155-156; wasm/saves.rs:315 (`load_changes`) | mend.rs |
| `load_changes` | def wasm/saves.rs:309; app/src/workers/clockMain.ts:796 -> clockClient.ts:1048, :1227 (`loadChanges`) -> ui/ToolNotes.tsx:263, `changeRows` :240-257; mend_tests.rs:27, :122, :162, :165, :237, :388, :391 | saves.rs |
| `close_way` | def wasm/lines.rs:34; lines.rs:65, :97; wasm/mend.rs:173 (master); in t6544's tree also wasm/route_search.rs:109 (`turn_data`), and mend.rs:173 calls `single_lap` instead | lines.rs |
| `single_lap` (T-6544) | t6544's tree: def wasm/lines.rs:45; lines.rs:40 (`close_way`), wasm/mend.rs:173 (`one_way_old_rings`) | lines.rs |
| `toolNotes.changesOneWay` | ui/ToolNotes.tsx:254; i18n messages, sources, context.json | i18n |
| R76 / E26 text | docs/track-rules.md:156, :204; docs/track-and-service.md:405 | docs |
| ring tests | wasm/loop_way_tests.rs:29 `t6332_old_ring_on_one_way_track_loads_one_way`; wasm/mend_tests.rs:884 `t6332_korea_old_lines` (ignored, her Korea save, rings 125, 151, 152) | tests |

## Deletes (landing 1)
- R76 row; E26's clause "except when an older save loads (R76)".
- `one_way_old_rings`, `MendOut.one_way`, kind 3 of `load_changes`, ToolNotes case 3, `toolNotes.changesOneWay`.

## What the player will see (landing 1)
Only on a save from before full cycles or loops (v0.4 era): a ring set to run both ways, on track that only lets it go
around one way, loads set both ways and shows broken (no return lap), instead of being switched to One way. Set it to
One way, or lay track for the other way, and it runs. The load note lists it under "lines stopped running" when it ran
in the save; the "loops now run one way" line no longer appears. New games and current saves see nothing.
Changelog: one item (area track): "Old saves no longer switch two-way loops to one way when they load; a loop that
can't run both ways shows broken until you fix it." No new player text; one string goes.

## Not asked for
- None.

## Edit time and derived state
- Edit time ok: load-time only, and less of it; no per-edit work.
- Derived state: none.

## Production files (landing 1)
- trainworld/sim/src/track/wasm/mend.rs#MendOut#mend_old_cycles#one_way_old_rings
- trainworld/sim/src/track/wasm/saves.rs#load_changes
- trainworld/sim/src/track/wasm/lines.rs#single_lap
- trainworld/sim/src/track/wasm/loop_way_tests.rs#t6332_old_ring_on_one_way_track_loads_one_way
- trainworld/sim/src/track/wasm/mend_tests.rs#t6332_korea_old_lines
- trainworld/app/src/ui/ToolNotes.tsx#changeRows
- trainworld/app/src/i18n/ (through `l10n.mjs drop`)
- trainworld/docs/track-rules.md, trainworld/docs/track-and-service.md

## Tests (landing 1)
- **loop_way_tests.rs:** `t6332_old_ring_on_one_way_track_loads_one_way` becomes
  `t6668_old_ring_on_one_way_track_loads_broken`. Same triangle ring and the same four loads. At `LOOPS_LEVEL - 1` and
  `OLD_CYCLES`, as at `LEVEL` already: not One way, broken with `NoLapBack`, not in `load_mended`, and no kind 3 row in
  `load_changes`. `load_stopped` differs by level: at `LOOPS_LEVEL - 1` it stays empty (not lenient, so
  `ran_under_saved_rules` doesn't count the ring as running); at `OLD_CYCLES` it becomes `[l]`, since the lenient
  window counts a ring with no return as having run (mend.rs `ran_under_saved_rules`, `cycle_lenient &&
  no_return`), and `load_changes` has the kind 0 row for it. That `[l]` is the "lines stopped running" note promised
  under "What the player will see". If either level comes out otherwise, stop and report. The two current-level
  asserts stay. These expected values change because the plan removes R76; approved here.
- **mend_tests.rs `t6332_korea_old_lines`** (ignored): rings 125, 151, 152 expected broken with `NoLapBack` and not One
  way. It runs only with her Korea save (`T6179_SAVE`); if that isn't on the machine, say so in the report.
- Others that read `load_changes` assert kinds 0 and 4 only; unchanged.

## Done command (landing 1)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `npm run check --prefix trainworld/app`
- `node trainworld/checks/i18n.mjs --no-scan`
- `node trainworld/checks/held-saves.mjs` (mend.rs is on the load path). A held save's ring that ran One way after the
  R76 repair now stops: an accepted change. The worker reports which save and line; the orchestrator pins it with
  `--why "T-6668: her 12-15 yes, R76 removed; old rings load as saved"`. Any other line that differs: stop and report.
- `node trainworld/checks/gates.mjs --change delete`
- All allowed for Gemini and Claude (`tools/worker_allowlist.py`).

## Builder, estimate, overlap (landing 1)
- Gemini Neon. About **35 min**. Similar: T-6332 (+50/-17, launch to landing 89 min with a probe run first), T-6353
  (+70/-54, 40 min).
- **Overlap: t6544 (T-6544, "End loops run both ways again", in flight) rewrites `one_way_old_rings`** (to use
  `single_lap` and a route check) and edits loop_way_tests.rs, mend_tests.rs, mend.rs `cycle_line`. Launch landing 1
  after t6544 lands, so its edits to the deleted function are dropped cleanly. Checked in t6544's tree (12-15): it
  adds no reader of `one_way_old_rings` or `MendOut.one_way`, but does add `close_way` in `turn_data` and `single_lap`
  (both handled above); re-check once it lands. t6553 edits ToolNotes.tsx elsewhere (rebase only).

## Landing 2 outline: updates no longer retry old lines (new task, about 45 min)
- Goal for the task: a save loads the same on every update; a line broken in it stays broken until the player fixes
  it.
- Goes: the `retry` list in wasm/saves.rs `load` (broken lines on the first load in a newer update) and the
  `mend_old_cycles` parameter it feeds; `TrackApi.load_older` and `set_load_older_update` (wasm.rs, saves.rs;
  app/src/workers/clockGround.ts:762 and where `older` is worked out); `MendOut.retries`, `retry_legacy` (mend.rs),
  `load_retries` (snapshot.rs:286); app game/legacyRetry.ts (whole file), main.ts:103, clockClient.ts:1246,
  clockMain.ts:797-798 (`retryLegacy` field), protocolState.ts:880, protocolEdits.ts:257 (`retryLegacy` op),
  editTraits.ts:141, clockEdits.ts:476-477.
- Tests: mend_tests.rs `t6353_stopped_line_retried_once_per_update`, `t6299_retry_lays_the_crossover_once_room_is_made`,
  `t6299_retry_keeps_history_and_never_charges_for_auto_trains` go; the retry asserts at mend_tests.rs:162-165 go.
- D6 reworded as above. held-saves runs (saves.rs).

## Landing 3 outline: v0.4 turning goes (new task, about 100 min)
- Goal for the task: a train turns back only where track lets it (goal Track 3); an old save's line that needs v0.4
  turning gets a free crossover where one fits and otherwise shows broken.
- Goes: `LineData.legacy_ends`, `Network.line_legacy_ends` (net.rs, net/store.rs, net/edit.rs, runs.rs `legacy_kept`,
  wasm/copy.rs:373, every `LineData` literal); the router's legacy exits (`CycleInput.legacy`, `with_legacy`,
  `CycleRuns.legacy`, the `legacy` branch of `next` and `Successors.legacy` in net/cycle.rs); `legacy_turn` and the
  `ends` parameter of `line_gap` / `runs_gap` (invariants.rs, net/validate.rs:554, wasm/vias.rs:114, :276,
  world/load.rs:72, net/cycle.rs:228, :277); the trial sets (wasm/turns.rs `legacy_trials`, `try_turns`' sets,
  `write_cycle_runs`' `ends`, `lay_line`'s `ends`; mend.rs `mend_one` trials and `relay_load_lines` sets);
  `MendOut.legacy` and kind 2 of `load_changes`; the LLT1 writer (save/blocks/late.rs; the reader still skips the
  block in old saves; `LLT1_REVISION`). App: `legacyEnds` (game/types.ts:337, protocolState.ts:371, stateRowsParts.ts
  :135, :312, :675, clockSnapshot.ts:559, clockPatchLines.test.ts:65), the line panel alert (LineInspector.tsx:929-930),
  ToolNotes case 2, strings `lineInspector.legacyTurn`, `lineInspector.legacyTurnTip`, `toolNotes.changesTurning`.
- Not touched: LLG1 and "legacy stations" (the 0.4 station redraw offer), a different feature with the same word.
- About 25 tests across mend_tests, balloon_tests, load_timing_tests, cycle_tests, runs_tests and save/tests read
  legacy ends; the planner lists which go and which change.
- Check whether `toolNotes.changesLead` ("Trains need real track to turn back now.") still fits once nothing uses
  v0.4 turning; likely yes.

VERDICT: simplest
edit time ok
derived state: none
visible: as asked (old rings load broken; landings 2 and 3 as the candidate says)
limits: R76 removed; it held up "an old ring that could only run one way keeps running after load". It now loads broken
with its setting kept (E26). The layout: a ring set both ways on track with a one-way piece
