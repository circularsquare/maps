I couldn't save the plan file because Write is turned off in this session. The full plan is below, for the orchestrator to save as `trainworld/notes/T-5484-plan.md`. I ran no commands: it comes from reading master 4cd05a634, the t5680 tree, and the notes.

**Short version:** T-5484 is a parent. All nine of its stages are filed as their own tasks (T-5672 to T-5680), and eight have landed. Once T-5680 lands, T-5484 has no code left. What remains is closing it honestly, retiring its stale combined delete list (the `## Deletes` block in notes/T-5484.md, written before the split), and handing three loose ends to T-5687 and T-5863.

# T-5484 plan: what is left after T-5680 (parent close-out)

Paths are under `trainworld/sim/src/track/` unless they say otherwise. Line numbers marked (t5680) are from that tree. Nothing was built or run.

## Context
- **T-5484 is a parent.** The 12-07 split plan (artifacts/trainworld/review/track-split-plan-2026-12-07.md:179-193) cut it into nine stages, each filed as its own task. TASKS.md:652 already says "Closes when T-5680 lands."
  - Landed (ARCHIVE.md): T-5672, T-5673, T-5674, T-5675, T-5676, T-5677, T-5678, T-5679.
  - In flight: T-5680. Its plan is notes/T-5680-plan.md, and its check (notes/T-5680-check.md) passed.
- **Where each part of the Goal (TASKS.md:653) went:**
  - The `picks` and `plats` copies (and `ones`), `sync_views` and `tidy_picks`: T-5680.
  - `smart_picks`: T-5674. `autofill_with_path`: T-5673.
  - The `stops` copy stays by design: "The station list you see stays, but it is worked out from the runs in one place" (notes/T-5484-design.md:10). T-5680 makes `sync_stops` its only writer.
  - `way_stops` stays on purpose, with `way_runs`, `pick_for`, `sister_of`, `sister_pick` and `has_sister_pick` (T-5680-plan.md:149-151, :157). In the t5680 tree its only caller is save/migrate_runs.rs:159.
  - **"net <= -700" was not met.** landings.jsonl, non-test lines:

    | Stage | Net lines |
    |---|---|
    | T-5672 | +17 |
    | T-5673 | -8 |
    | T-5674 | +108 |
    | T-5675 | +17 |
    | T-5676 | -48 |
    | T-5677 | -19 |
    | T-5678 | -3 |
    | T-5679 | 0 |
    | Total so far | +64 |
    | T-5680 (planned) | about -40 to -60 |

    So T-5484 ends at about +5 to +25 net. The -700 target was set for the single combined plan before the split. Most of the extra lines are T-5674's single stand-in writer.

## 1. Simplest model and invariant
- **The model (true once T-5680 lands):**
  - A line's two runs are its only stored stop record. Everything else about stops is read from them.
  - During edits, only `autofill_in` decides where a run stands in for a stop (R44).
  - An older save's stand-ins are converted once, on load, by `migrate_runs`.
- **Invariant:**
  - Outside `migrate_runs`, only `autofill_in` decides a stand-in.
  - Stand-ins are read only from `line_runs`, plus the two read caches until T-5687.
- **Why nothing simpler works for the six functions that stay:**
  - **They are not derived state repaired after edits.**
    - They run once per load, only on lines a pre-72 save hands over through `load_table`, and on T-5533's lenient exact lines (migrate_runs.rs:184-195).
    - Every published build writes pre-72 saves (DECISIONS.md:452), and her Option A (DECISIONS.md:50) keeps their stand-ins.
  - **Converting through `autofill_in` would rebuild `way_runs` under another name.**
    - `autofill_in` takes its stand-in hint per run (`stored_stand_in(r, st)`, runs.rs:417-419). An old save stores picks per stop, with no run.
    - Putting each pick into the run whose heading it serves on the stored path is exactly what `way_runs` does (perdir.rs:612-664).
    - `derive_run_exact_stops` also still needs run 0's nodes to match the stored path (migrate_runs.rs:32-40).
  - **Dropping old picks and letting the load settle redo them would break players' lines.**
    - Where the stored path stops at the pick and never reaches the stop's own node, `match_run` fails (migrate_runs.rs:33-39).
    - The re-split in `settle_lines` finds no match either (runs.rs:405-408).
    - `stops_off_path` then routes the line again through its own node (world/load.rs:172-180).
    - The result is a new route or a broken line on each player's first load of 0.5, which goes against Option A.
- **On the edge:** move the six functions into save/migrate_runs.rs and make them private there, as `derive_run_exact_stops` already is.
  - Then the compiler would stop any edit path from calling `way_stops`, which today is a `pub fn` whose doc reads like the general rule.
  - It saves no lines and would cost a landing of about 30 minutes. T-5687 rewrites this code anyway (gap 1), so fold it in there.

## 2. Steps (orchestrator, at T-5680's landing; no worker run)
1. **Land T-5680 with `--task T-5680` only.** Don't pass T-5484 to `agent-tree.mjs finish`.
   - `finish` takes its Deletes block from the first `--task` whose notes have one (checks/agent-tree.mjs:1393-1396).
   - notes/T-5484.md:1-3 lists six names T-5680 keeps on purpose, plus `<= -700`, so that landing would fail.
2. **Fix docs/track-and-service.md**, in T-5680's docs step if its tree hasn't done it, otherwise in the landing commit:
   - **:1560** — replace "(T-4938: a stored pick naming a sister node of the same station overrides the stop's own node in `way_stops`)" with "(T-4938: the tap pins it, so it holds even where the stop's own node also serves that way)".
     - Why: after T-5680 the rule is the tap's pinned stand-in. `set_stop_pick` writes it (wasm/stopchip.rs:50-52, :64-66, called from wasm/standin.rs:14), and `autofill_in` keeps it through `pinned_in` (runs.rs:414-416, :477-478).
   - **:1624** — remove "(`plats`)", the same fix T-5680 makes at :1632-1633 (notes/T-5680-check.md:9).
3. **notes/T-5484.md:1-3:** replace the combined `## Deletes` block with this line, so no gate reads an out-of-date second copy:
   "Each stage's note holds its own Deletes block (T-5672 to T-5680); the list from before the split is in git history."
4. **Close T-5484:** run `tasks.py done T-5484 --rest T-5687,T-5863 --outcome "..."`, with `--dry-run` first.
   - This removes T-5484 from the `{after:}` tags of T-5475, T-5481, T-5486, T-5529, T-5532 and T-5537 (TASKS.md:645, :648, :654, :664, :733, :736).
   - T-5481 still waits on T-5532.
5. **docs/orchestrator.md:11:** take T-5484 out of the list of track tasks that run alone.

Suggested outcome text: "Nine stages landed (T-5672 to T-5680): a line's runs are its only stored stop record. ones, picks, plats, line_picks, sync_views, smart_picks, autofill_with_path and tidy_picks are gone. way_stops and five helpers stay, to convert older saves' stand-ins once on load (Option A). The -700 line target was not met: about +5 to +25 net."

## 3. Readers, from a search, with one owner each
- **The six kept functions. Owner: `migrate_runs`.** Lines are from the t5680 tree.
  - `way_stops`, perdir.rs:571. Called from save/migrate_runs.rs:159, which is reached from `derive_legacy_runs` :92 and then `migrate_runs` :195. It runs on lines from `load_table` (:193) and on T-5533's lenient exact lines (:186-190). Doc: docs/track-and-service.md:1560.
  - `way_runs`, perdir.rs:594, and `pick_for`, perdir.rs:773. Called only from `way_stops` (:572).
  - `sister_pick`, perdir.rs:582. Called from `way_runs` (:627, :634).
  - `sister_of`, perdir.rs:576. Called at :583 and :588.
  - `has_sister_pick`, perdir.rs:587. Called from `way_runs` (:595, :618) and from `stop_ways`, the stop chip (:656, :676; see gap 2).
  - Tests that cover them:
    - save/tests.rs:2209 `t5677_older_save_keeps_its_stops_through_load`;
    - save/tests.rs:2251 `t5677_frame_conversion_keeps_an_older_saves_stops`;
    - runs_tests.rs:362.
- **The `## Deletes` block in notes/T-5484.md.** After step 3, each stage's own note owns its block.
  - It is read only through checks/agent-tree.mjs:1395-1396 and checks/deletes.mjs:21-23, and only when T-5484 is passed as a `--task`.
- **Places that wait on "after T-5484":**
  - The six `{after:}` tags in step 4. Owner: `tasks.py done`.
  - docs/track-rules.md:96 and :101 `(target: T-5484)`. Owner: T-5680, docs step 15.
  - docs/track-rules.md:155, checks/agent-tree.mjs:615 and checks/track-rules.mjs:1. Owner: T-5863.
  - docs/orchestrator.md:11. Owner: the orchestrator (step 5).
  - docs/track-rules.md:3 and LINES.md:16 are history and stay.

## Deletes
No landing, so no block. Step 3 retires the combined block. These stay on purpose, to convert pre-72 saves' stand-ins: `way_stops`, `way_runs`, `pick_for`, `sister_of`, `sister_pick`, `has_sister_pick`.

## 5. What the player will see
Nothing. Closing T-5484 changes no code. Everything a player could notice landed with its stages, each with its own changelog call: T-5674's one stand-in rule and the 300 m stand-in dropped for new clicks, and T-5676's load pass. No strings and no changelog item.

## 6. Edit time
Nothing is added. There is no whole-world scan inside a loop over stops, pairs or lines, no skipped cache, and no whole-save work per edit or preview. The kept converter runs once per load.

## 7. Derived state
Nothing new. After T-5680:
- `line_ones` and `line_plats` stay as read caches with one writer. T-5687 deletes them.
- `stops` and `line_back.stops` are worked out from the runs, by design.

## 8. Production files
- docs/track-and-service.md (:1560, :1624), only if T-5680 doesn't fix them.
- notes/T-5484.md.
- docs/orchestrator.md.
- TASKS.md and ARCHIVE.md, through `tasks.py`.
- No code and no tests.

## 9. Done command, tests, fixtures
- Commands:
  - `venv/Scripts/python.exe trainworld/tools/tasks.py done T-5484 --rest T-5687,T-5863 --outcome "..." --dry-run`
  - the same without `--dry-run`
  - `tasks.py check`
- No new tests. The kept converter is covered by the three tests in section 3, and by `t5531_real_saves_hold_invariants`, which T-5680's gate runs.

## 10. Estimate and builder
- **Orchestrator bookkeeping, about 5-10 minutes. No worker.**
- If T-5687 takes on the move from section 1, it adds about 20-30 minutes to that Neon run. For comparison, T-5678, a similar mechanical change, took 60 minutes (+28/-31).

## Gaps, with owners
1. **T-5687 can't delete `StopRules.ones` and `.plats` the way its design says.**
   - The t5681 design (:115) deletes them "once no match_run caller passes them".
   - After T-5680, three callers outside the router still pass `ones` (t5680):
     - `autofill_in`: runs.rs:388, :401;
     - the older-save converter: migrate_runs.rs:21, :23, :54, :72, :103, :114, :129, :140, and perdir.rs:603, :611;
     - `stop_ways` and `stand_in`: perdir.rs:666, :673, :738.
   - T-5687's plan has to give them their own input, or keep `ones`.
2. **Two copies of "does a run stand in for this stop", with different scope.**
   - `stop_ways` shows the chip only when the stop is way-limited or a run stands at another node of the same station (perdir.rs:656, :676).
   - `autofill_in` counts any stand-in at all (runs.rs:464).
   - So a pinned stand-in at another station of the complex, on a stop that is no longer way-limited, gets no chip.
   - T-5687 rewrites `stop_ways` anyway and should fold both into one test read from the runs.
3. **Switching the track-rules check on still waits on "after T-5484".** Owner: T-5863, which is already `{after:T-5680}`.

No question for Anita.

VERDICT: simplest
edit time ok
derived state: none new (T-5680's two read caches go in T-5687)
visible: nothing
gaps: T-5687 must handle the three non-router callers of `StopRules.ones` and fold the chip's stand-in test; the -700 target was missed (about +5 to +25 net)
