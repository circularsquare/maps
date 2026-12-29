# T-7524 plan: the held saves check counts a single track's diagonal onto double track

**Call (track lead, 12-29, on `T-7524-trial.md`): the nine old saves stay as they are, nothing is converted, and the count isn't added. Close the task.** This wins over everything below.

- **Why not all of them:** 39 running lines would take other track. 26 would change platforms, 22 would leave the route they have, and five would take about 30 to 67 minutes longer a round trip. 14 crossovers worth $472M would appear unasked. That breaks goals Track 1 (placed track stays) and Track 6 (what you pick stays picked) to tidy a mark.
- **Why not only the unused ones:** a player would see some grey diagonals go. It needs a new save level and conversion code to keep for good, and it takes away ways a later line could use.
- **What stays untrue:** goal Track 7 (every crossover mark can be selected and deleted), for these diagonals in old saves. They are visible track and trains really run on them. Nobody has reported one. Drawing the single track again gives it today's join.
- **Why no count in the check:** it would list 343 accepted diagonals. The held saves only load, so they would never catch a fresh one from drawing. The rule for new track is R13, kept at laying (`pair_window`) and looked at after an edit by I6. That is from reading; `pair_window` only sees a branch when the track carrying on has as many tracks as the one joined.
- **Reopen if** a player reports such a diagonal, or one turns up on track drawn on a current build. Then fix the laying.

**Call made mid-build, 12-29 00:15 (orchestrator, answering t7524's question 1):** Yes: the normal filtered test with its own profile and automatic claim, one serial probe thread. The trial counts things, so the profile doesn't matter. Question: "Decision asks release and at most 2 cores. agent_cargo.py test forces profile agent opt-level 1 and claims WANT automatically, worker rules forbid release flags or raw cargo. Which authorized command should run this trial? I prefer the normal filtered test if you approve its profile and automatic claim, with one serial probe thread."

**Call made mid-build, 12-29 00:45 (orchestrator, answering t7524's question 2):** Yes, use R33's own order: sketch and relay the severed routes first, then apply_rerouted. It is what a real edit does, so it is the fair trial. Keep the first order's figures too, both go in the note side by side: per save, lines rerouted, longest detour, crossovers built and their cost, lines left without a route. One more filtered test with the same settings is fine; if you can, run all nine saves in it, so that it is the last. The rule itself stays the track lead's to choose. Question: "On game 324 apply_rerouted after pruning finds routes for all 35 affected lines on existing track, so relay_broken for remaining failures has nothing to lay, but some detour by 7 km. R33 station edits sketch and relay the severed routes before committing apply_rerouted. Should I use that exact order for the trial instead? I prefer that to test if built crossovers avoid these detours. It needs another filtered test with the same authorized settings."

**Call made mid-build, 12-29 01:04 (orchestrator, answering t7524's question 3):** Report step 1 complete, Fate: left for the conversion, and stop there: the track lead decides. Copy the note T-7524-trial.md with the figures per save (lines affected, rerouted, longest detour, platforms changed, picks missed, crossovers built and their price) to the scratch folder too, and save the probe as a patch there before you take it out of the tree. Question: "Neon checked the full T-7524 goal but the launch Decision authorizes only the read-only step 1 trial and the latest plan reserves conversion for the track lead. Trial complete: zero stopped, 26 of 39 affected lines change platform visits, 22 miss pins, two unused pieces share endpoints. Should I report step 1 complete and Fate left for conversion and check, or has the track lead authorized further work here? I recommend leaving the full task open for that decision."

**How such a join opens in an old save (track lead, 12-28). From reading and the count; nothing run. Not ready to build: step 1 first.**

The rule is R13's, no new one: **a single track joins one track of a piece that carries on; changing between that piece's own tracks takes a crossover, a piece you can select and delete.**
The 253 pairs of the count, by its own columns: 217 singles meet a rail and have diagonals besides (124 of them used by no line, 93 used); 36 meet no rail, so a diagonal is their only way in, all used. 228 of the 253 are in game day 324.

On load of a save from before the new level, at each such single:
1. **The join it keeps:** the track whose rail it meets. If it meets none: the track its lines use, the nearest one if they use several. That one stays drawn as a diagonal; it is the switch itself, not a crossover, and the check doesn't count it.
2. **Every other join of that single to that piece goes.** For the 124 nothing else happens.
3. **A line that ran over one that went** is routed again as after any edit, and gets the crossovers it needs the way R33 lays them (built, free, on the wider piece, or on the single's own side where that has room). It must run on, with the same stops and platforms.
4. **If it wouldn't,** that single keeps its joins as they are, and the check lists it. No line breaks and nobody is told to redraw.

**Step 1, before any of this is built, read only (a script on a copy, nothing lands):** do 1 to 3 on the nine saves in memory and count: lines that run on with no crossover; with one or more (how many); lines that would break; platforms or minutes that change. Rows at four track pieces: say which rails run on through the node, since a piece whose outer tracks end there doesn't "carry on" for them, and a single onto such a track is right as it is. Compare with the pinned routes of the held saves (T-6605).
- If few lines break: this plus the count's check is one landing, Opus, at a new save level.
- If many do, or crossovers pile up at throats: only 1 and 2 for joins no line uses, and I decide about the rest again.

P3. After the track work of this update.


Written 12-28 by reading master (b9da8547c). Nothing was run. Paths are under `trainworld/` unless whole.
**After the check (12-28, PASS WITH FIXES; this wins over the text below):** run the test as `node trainworld/checks/held-saves.test.mjs`, without `--test`. Its new comment cites docs/track-and-service.md "Where tracks are drawn".
**This plan is the count only**, a few lines in one check. Whether a save has such a link is not known until step 1 runs.

A "lead" is the 40 m diagonal the sim sends where two track ends that a train can move between don't meet (`Network::leads_at`).

## Did T-8019 remove the fault? No
- `sim/src/track/ends.rs#leads_at` chooses with `match (count(j) == 1, count(q) == 1)`. The arm `(true, false) => true` is a single onto a wider
  piece: it always gets a lead, exactly as before (`count(j) == 1` then `count(q) >= 2`). Only the last arm is new, single onto single.
- `docs/track-and-service.md` "Where tracks are drawn" keeps the rule for a double, with T-8019's sentence added after it.

## What is a fault and what isn't
The same doc paragraph already says when the lead is right: "drawn as a turnout lead, only where the double ends there (a passing loop's end);
where it carries on, the single meets one track."

| At the node | A lead from the single to the double | Counted |
|---|---|---|
| The double ends there | It is how the second track joins. There is no other track to choose | No |
| The double carries on past the node | It crosses the running tracks from one to the other, and there is no crossover piece to select or delete | **Yes** |

**What should already prevent it (read):** a branch beside a double that carries on may join one track only (`off_track_in`, `pair_window`; R13). Laying
applies it (`keep_on_track`), the after-edit check I6 reports it (`invariants.rs`), and loading drops extra joins (`drop_cross_pairs`).
**Where one could still be:** loading drops them only in saves from before joins were stored (level 94, `conns_old`); a join kept to one track whose
rail the single doesn't touch gets a lead too; and `pair_window` calls it a branch only when the track carrying on has as many tracks as the one joined.
So I expect few or none, but that is a guess.

## The rule
**Where a double carries on past a node, no lead runs onto it from a single.** One invariant, the doc's own sentence. No track rule row is added, changed or removed.

## The change
`checks/held-saves.mjs#diagonalLeads` (and export it for the test):
- Today it counts a lead when both pieces have 2 or more tracks. That stays.
- It also counts one from a single (`rows[i + 5]`, 1 track) onto a piece of 2 or more (`rows[i + 1]`) when that piece carries on at the node (`rows[i]`):
  another piece of 2 or more tracks ends at the node, or neither end of the piece is the node (a planned junction partway along it).
- Both facts are in `edges_info` already (`EDGE_COL.a`, `b`, `tracks`), read once into the map the function builds.
- The failure text stays "N diagonal links at nodes ...". These can't be approved by a pin, as today.

**Known limit:** a single that splits into two doubles on its far side also has "another double at the node", though nothing carries on. The check can't see
which side a piece is on. Step 1 shows whether a held save has one. If so, stop and report it: the side would then have to come from the sim.

## Rejected
- **Counting every lead from a single onto a double.** Passing loop ends are leads by design, so the check would fail on ordinary saves.
- **A new function in the sim** (`beside_through` knows the sides, and `leads_at` knows which ends have another join). More exact, but it needs a WASM build,
  the Rust suite and a new export, to answer a question that eight lines of the check can answer first.
- **Fixing the load first.** Nobody knows that there is anything to fix.
- **Single onto single** (T-8019's new leads): one merge is right and is not this task. In step 1 only, print the nodes where such a lead runs and four or more pieces
  meet: two singles side by side at one node could draw a false crossover the same way. Report the number, and don't leave the print in.

## Steps
1. Make the change. In the tree, run the whole set against master's own WASM, which has T-8019 (about 10 minutes, `docs/orchestrator/publish.md`):
   `node trainworld/checks/held-saves.mjs --new C:/Users/anita/projects/maps/trainworld/app/src/wasm/track`
2. **Finds none:** done. The check then guards it from now on: at save-loading landings (11 saves) and before each release (all).
3. **Finds some:** don't land and don't fix. A failing check on master would block every landing that touches save loading. Report a table: save, its level, node,
   single, double, whether the single also joins the double's other track, and whether a line's route takes that move. Then a fix task is filed and this change lands with it. What decides the fix:

| Found | Fix to plan |
|---|---|
| No line uses the move | Loading drops the extra join (`off_track_pairs` already names it), at a new save level. Nothing stops running |
| A line uses it | Loading lays a real crossover there, or moves the line to the joined track. Goal Saves 1 (lines keep running) decides, so Opus plans it |
| One join only, but the ends don't meet | Loading moves the single's end onto its track, as `meet_old_joins` does for wider pieces. That moves a placed rail, as T-6618 did with Anita's yes, so it goes to her |

## Result on master
Existing part of the check: 11 saves, 407 running lines, 0 failures (`--landing`, T-8019's note, 12-28). The whole set on today's master isn't recorded; step 1 is that run, and any
failure in it that isn't a new diagonal is master's.

## Test
`checks/held-saves.test.mjs`, one test of `diagonalLeads` with made-up rows: a loop end (0), a single onto a double that carries on (1), onto a planned junction partway (1),
two doubles (1, as today), single onto single (0). Under a second. `node --test trainworld/checks/held-saves.test.mjs`.

## What the player will see
Nothing. If the count finds one, the later fix removes a grey diagonal nobody can select or delete.

## The rest
- **Readers:** `diagonalLeads` is called once, by `extract` in the same file. `track_rows`' lead rows are read only there (the app takes leads from `rail_polylines`). Owner of what a lead is: `leads_at`.
- **Edit time:** none, no game code. **Derived state:** none. **Check time added:** none that shows, one pass over the lead rows.
- **Deletes:** nothing.
- **Goals:** Track 7, "Every crossover mark is a real crossover you can select and delete." If step 1 finds none, this shows it true for the held saves; otherwise still untrue, held by the fix task. None further away.
- **Changelog:** none.
- **Overlap:** no running tree changes these two files. T-8172 changes `leads_at` and the `Lead` struct, not the lead rows this reads. T-8185 is another fault (a station's sideways push).

## Production files
- trainworld/checks/held-saves.mjs#diagonalLeads
- trainworld/checks/held-saves.test.mjs

## Estimate
About 20 minutes, 10 of them the run. **Astra** (its tooling runs since 12-20: median 11 minutes, longest 43, `notes/agent-tokens.jsonl`; `landings.jsonl` holds no minutes).

VERDICT: simplest
