# T-7403 plan: locals move onto passing tracks built after them

**Call made 12-21 21:05 (orchestrator, on the finished build):** the lines that move in the 40 held saves and natteru's (notes/T-7403.md) are approved: each moved stop fits the rule, and no line changes length, stops or whether it runs. The few lines the step searches but leaves where they are (natteru's X1, X2, X6 and KSA1; New York's A in two saves; Shanghai line 19) don't block it: T-7416. What undoes the passing picks later in the load of a 0.4 save: T-7417.

**Call made mid-build, 12-21 19:28 (orchestrator, to t7403):** Construct can't be undone by the player (it clears the undo history), so "undo puts them back" is dropped from "What the player will see". The test takes the edit back by its own inverse, which is what the blueprint price quote does, and asks for the local's data exactly as before.

Written 12-21 against master 18c1a92c1, by reading only; no test or build was run. Paths are under `trainworld/sim/src/track/` unless they start with `trainworld/` or `artifacts/`.

**Read first**
- **One landing, 80-90 min.** No goal gets less true, and nothing waits for Anita.
- **Differs from the diagnosis (A.5 fix 2).** Drawing an express does not move locals, because R32 forbids it. The local moves when the passing tracks are constructed, so it is already out of the way.
- **One existing test's expected result changes.** This plan approves it (see Tests).

## Why Construct leaves a lone local today
- `require_through` came in 693aadca1 (T-3972, 12-01), after a review finding (`artifacts/trainworld/claude-reviews/passing-real-saves.md`, finding 2). Construct was moving a platform the player had picked, at a quad made with Add a track.
- **That reason is gone.** `outer_plat_ops` now moves a stop only where `end_pin` is `Pin::Auto`, so picks are safe without the flag.
- **The Add a track half is gone too.** `outer_for` finds a platform only where `passes_beside_track` holds. Loose-ended or full-length added tracks give none.
- **The flag contradicts the router.** A lone local drawn after the tracks goes to the passing track (`aimed_platform`: fewest users, then running side). Only the build order differs.

## Simplest model and invariant
- **Invariant: when passing tracks enter service, and once for older saves, an unpicked stop is on the passing track if its line is the only one there or a faster line shares the way, unless that faster line already runs on the passing track.**
- "Faster" is one ranking: a line passing without stopping, then fewest stops, then Fast trains. This is T-4858's rank with the passing line put first.
- **Stored once, as now:** each stop's `RunStop::place`. **One owner:** `outer_plat_ops`, run by the edit and by the load step. Its two branches and the flag become one condition.
- **Why the "faster line on the passing track" guard is needed:** at Construct the new track is empty, but in a save it may not be. An express drawn first can stop on the passing track with the local on the through track, and they pass today. Without the guard the load step would put both on one track.
- **Why not make a stored automatic platform count for nothing in the router:**
  - Construct only settles these lines (`Why::Settle`) and does not route them, so the change alone fixes nothing.
  - Any later edit of a line could then swap its platform as other lines come and go. That breaks "Ties keep what the line had".
- **Why not clear the platforms and let the router choose:** two locals would spread one to each track (her 1.5 s lean), and the express would be stuck behind the inner one. Today's step sends both out.
- **Track rules: rows added 0, removed 0, rewritten 0.** R33 already says a touched line is routed again. R33's check column gains the new test (4 to 5, the limit).

## Changes
- **passing.rs `outer_plat_ops`**
  - Drop the `require_through` parameter.
  - For each station and side, collect every line using it with its rank and the platform its track is at. For a passing line, read the platform with `arrive_place` from the path entry the function already finds. It may have none.
  - Move a stopping line out if it is the only user, or if it is slower than the fastest user and no fastest user is on the outer platform.
  - Two equally fast lines with nothing faster stay put, as today.
  - The doc comment states the invariant.
- **world.rs `Op::Outer`**: drop the `through` field and fix its comment. **passing.rs `passing_ops`** and **wasm/links.rs `construct_batch`** emit it without the field. The comment in `construct_batch` about lone lines goes.
- **world/reroute.rs `outer_stations`, `apply_rerouted_inner`**: one sorted station list in place of the pair, and one call in place of the loop.
- **wasm/saves.rs**
  - New `move_off_through_tracks`, run in `load` right after the T-7194 step, below the new level. The order matters: expresses must be on the through track first.
  - It derives anything pending, then calls `outer_plat_ops` for every station whose `station_passing_state` is 2.
  - Keep a line's op only where its pieces, order and directions are unchanged, in both runs. Then derive and run `undo_worse`, as T-7194 does.
  - The same-pieces test inside `reroute_off_passing_sides` becomes one helper that both steps use.
- **save.rs**: new `LOCALS_OUT_LEVEL` with its assert. It is 110 if nothing lands first (BASE 59 plus 50 files is 109 today). New file `trainworld/sim/save-levels/T-7403.level`, one line, no new bytes.
- **wasm/mend.rs `lines_before_repairs`**: the comment names the new step.
- **trainworld/docs/track-and-service.md**, Passing tracks bullet: the `outer_plat_ops` sentence states the invariant and the one-time load step.
- **trainworld/docs/track-rules.md**: R33 check column only.

## Readers, from a search (owner in bold)
- `outer_plat_ops` (**passing.rs:130**): world/reroute.rs:264; comments at world.rs:113 and docs/track-and-service.md:1072.
- `Op::Outer` (**world.rs:115**): made at passing.rs:87 and wasm/links.rs:229; read at world/reroute.rs:649, world/ops.rs:868, world/history.rs:1948 (the last two use `{ .. }` and need no edit).
- `outer_stations` (**world/reroute.rs:646**): world/reroute.rs:183, used at :263.
- `passing_ops` (**passing.rs:80**): passing.rs:331, :352; wasm/upgrades.rs:147, :297; wasm/spread_tests.rs:2610.
- `construct_batch` (**wasm/links.rs:206**): wasm/links.rs:190; wasm/money.rs:530, :602; wasm/spread_tests.rs:180. The quotes trial the same edit, and a platform move costs nothing, so prices agree.
- `piece_dir_seq` (**wasm/saves.rs:92**): wasm/saves.rs:151.
- `reroute_off_passing_sides` (**wasm/saves.rs:131**): wasm/saves.rs:355; comment at wasm/mend.rs:275.
- `THROUGH_TRACK_LEVEL` (**save.rs:482**): save.rs:483, wasm/saves.rs:352. The new constant is read the same way.
- Tests that construct passing tracks with lines there: overtake/tests.rs:447, :473, :570; wasm/passloop_tests.rs:443, :547; wasm/oneleg_tests.rs:283-299; wasm/template_tests.rs:84; wasm/tests/blueprint_tests.rs:167-197. Only overtake/tests.rs:473 asserts that a lone line stays.

## Deletes
- `require_through`, `Op::Outer`'s `through` field and the paired station lists.
- `outer_plat_ops`'s separate T-4858 branch.
- The half of `construct_preserves_lone_stopping_line_and_existing_picks` that expects a lone local to stay.
- No old path is kept: older saves convert once on load.

## What the player will see
When you construct passing tracks at a station, a local that stops there moves onto the passing track straight away, even if no express runs yet. An express drawn later gets past it. A platform you picked stays. Construct already lists lines whose stop moved, and undo puts them back.

The first time an older save loads, locals that hold up a faster line move onto the passing track. So does a line that is alone at such a station. Stops, route and trains stay the same. In natteru's save, Line 20 moves at all 24 stations and IC1 stops queueing behind it.

No new control or in-game text. Changelog (area track, `--fix`): "Trains stopping at a station with passing tracks use the passing track even if the line was drawn first, so expresses can pass. Older saves are updated when they load."

## Which saves' lines move, and why that is right
- **natteru's save (level 105):** Line 20 at 24 stations. At Ateeq Bin Abi Al Fadl it joins KSA2 on the passing track, because IC1 runs through there. KSA2 then can't pass Line 20 at that one station, but still can at the 12 others they share.
- **Held saves:** all 40 are below the new level (39 to 93), so all run the step. Reading can't tell which lines move; the worker lists them.
- **0.4 saves:** `lay_old_passing` already moves lone locals out while converting, so few or none should move there.
- **A lone local with nothing behind it also moves.** It isn't stuck today, but leaving it would strand the next express, and the Goal includes old saves. Both tracks take the same time, so its trips don't change.
- **Each moved line must fit one reason:** alone there, or a faster line shares the way.

## Not asked for (nothing here is built)
1. Should the update card list the lines that moved? She skipped this for T-7194; I'd skip it again.
2. **A gap this leaves:** a second local drawn after the tracks still takes the through track, because an automatic stop leans to the platform fewest lines use, and an express running through isn't counted. The express then queues behind it. The fix would move only the line being drawn, so R32 holds, but it changes her 1.5 s rule. File it beside T-7193?

## Edit time and load time
- **Edits:** only Construct or Passing tracks at such a station. Same scan as today, plus one route search per lone line moved, however many stations it moves at. Construct's price quote trials the same edit and pays the same. No whole-world scan in a loop.
- **Load, once per save:** a short walk per station. At each passing station, the paths of lines running through are read. Then one route search per moved line (one for Line 20's 48 stops).
- **Worst held case:** the Korea save, with 565 passing stations. The scan is large there but searches should be few. The worker reports stations scanned and lines searched.

## Derived state
None. The platform is stored on the stop, and nothing else must follow it.

## Production files
- trainworld/sim/src/track/passing.rs#outer_plat_ops#passing_ops
- trainworld/sim/src/track/world.rs#Op
- trainworld/sim/src/track/world/reroute.rs#outer_stations#apply_rerouted_inner
- trainworld/sim/src/track/wasm/links.rs#construct_batch
- trainworld/sim/src/track/wasm/saves.rs#load#reroute_off_passing_sides#move_off_through_tracks (last one new)
- trainworld/sim/src/track/wasm/mend.rs#lines_before_repairs
- trainworld/sim/src/track/save.rs#LOCALS_OUT_LEVEL (new)
- trainworld/sim/save-levels/T-7403.level (new)
- trainworld/sim/src/track/wasm/passloop_tests.rs#t7403_locals_use_passing_tracks_built_later (new)
- trainworld/sim/src/track/overtake/tests.rs#construct_preserves_lone_stopping_line_and_existing_picks
- trainworld/docs/track-and-service.md
- trainworld/docs/track-rules.md

## Tests and done command
- **New `t7403_locals_use_passing_tracks_built_later`** (row R33). Fixture: t7119's `straight_on` scene and `line` helper, right- and left-hand. It must show:
  - local drawn, passing tracks constructed, then express drawn: the local is on the passing track both ways and waits there, the express is on the through track, and both match the tracks-first order;
  - undoing Construct restores the local's paths and stops exactly;
  - old save: with the local's stop on the through platform and marked automatic, loading at `THROUGH_TRACK_LEVEL` moves it out, and loading at the current level leaves it;
  - the same stop left as a player's pick stays at both levels;
  - with the express's stored path forced onto the passing track (as t7194 does), loading at `THROUGH_TRACK_LEVEL` leaves the local where it is.
- **Changed expected result (approved here):** in `construct_preserves_lone_stopping_line_and_existing_picks`, the lone local at the second station was expected on its inner platform and is now expected on the passing one. The picked platform at the first station still stays. Rename the test to match.
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7403 -- --nocapture`, before the change (the first case must fail) and after
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then `node trainworld/checks/held-saves.mjs --new <tree>/trainworld/app/src/wasm/track`
  - `node trainworld/checks/gates.mjs --change fix`
- **Scratch test, removed at the end:** load natteru's save (`artifacts/trainworld/feedback/discord/bug-reports/1584529780903256125-1-*.save`) at its own level, with the new step off and on. Print IC1's and KSA2's time behind Line 20. Also print each held save's moved lines with station and reason.
- **Budget row:** "Trip figures, sim". The orchestrator's NYC figure diff at landing covers riders.
- **Stop and report if:**
  - IC1's time behind Line 20 is not lower with the step on than off, in the same run;
  - a moved line fits neither reason, or held-saves shows changed rail length, a stopped line or a changed stop count;
  - any other existing test's expected result would change;
  - the fixture doesn't reproduce in 2 runs (say what shape is needed).
- Held-save lines that only changed track inside a passing station are listed for the orchestrator to pin with "T-7403: moved to the passing track". The worker doesn't pin.

## Estimate
- About 60 lines changed or added in code, 25 removed, and a 100-line test.
- Similar: T-7194 (+86/-2, the same kind of load step) took 76 min from launch to landing; T-7119 (+32/-7) took about 100 min.
- **80-90 min, Gemini Neon.** If it runs over, land the Construct half first and the load step as its own task. They share only `outer_plat_ops`.
- **Overlap:** t7400 is open; check its diff for wasm/links.rs before launch. T-7193's plan edits the same function and must be rewritten after this lands.

edit time ok
derived state: none
visible: as asked
goals: none further away

VERDICT: simplest
