# T-7157 plan: the + adds a track along a picked stretch

**Call made mid-build, 12-19 14:08 (orchestrator, to t7157):** review findings: artifacts/trainworld/claude-reviews/t7157-code.md (FAIL on one case). Orchestrator call on its PLAN CHANGE: a stretch counts only pieces that run through each shared node (the sim's port-side test), so two branches leaving one junction on the same side are not a stretch and get no + (her approved: branching picks show none). Fix pickStretch to use that test, add a test with two same-side branches at a junction (no +, or refused), then run the plan's game run on her Warsaw save (double-click a single, + enabled, adding turns every traced piece from 1 track to 2) and save its screenshot and a result log in artifacts/trainworld/scratch/t7157/. Then full agent_cargo.py test, typecheck, gates, and report.

Rewritten 12-19 against master d187f5667, after her answer: she had double-clicked the single. She approved
a-2026-12-19-35: a + for any pick that forms one unbranched stretch. Paths are under `trainworld/` unless they say
otherwise. Nothing was run.

## Where things stand
- **A plain click already works.** One piece picked whole shows the track picture with a + above and below, single
  track included since T-7067 (`TrackPicture` `whole`).
- **The + already calls the right edit.** It runs `addTrackPicked([piece], side)`, then the `addTrack` op, then
  `TrackApi::add_track`, with `preview_add_track` for the hover. That edit already takes many pieces: "one more track on
  every piece of each picked segment", one undoable edit, with segments that can't take one skipped and named (T-6954,
  T-6962).
- **Why a double-click shows no + today:**
  - On single track the trace picks every piece whole. `pickPlace` is null for more than one piece, so there is no
    picture at all.
  - On double track the trace narrows the pick to one track. The picture shows, but `whole` needs a pick that isn't
    narrowed, so there is no +.
  - A Shift-click or box pick of several pieces has no picture, the same as a single's trace.
- **So the build reuses `add_track`.** The + sends every piece of the stretch in one call. A new edit for the whole
  stretch would repeat what `add_track_plan` already does per segment: the batch, the skips, the dry run.
- **The one wrong piece:** `add_track_plan` gives each later segment its side by heading
  (`same_way`: a-to-b bearings within a right angle of the first piece's). Along a stretch that bends back (a U, a
  horseshoe) that flips the new track to the other side halfway. Today's callers send one piece, so nobody has met
  this, but a stretch would.

## Simplest model and invariant
- **Invariant:** the + shows above and below exactly when the pick, ignoring which tracks it is narrowed to, is one
  place or one stretch: pieces joined end to end, each node shared by at most two of them, all connected, no station
  and no busway picked. A + on a stretch adds one track along every segment of it, on the same side of the stretch
  all the way.
- **Sides follow the walk, worked out per call from the picked pieces.** A segment's side passes through the node it
  shares with a segment already sided. Only a segment that shares no node with the others (callers that send scattered
  pieces: the checks and the fuzzer) keeps the side by heading.
- **Nothing is stored, and nothing simpler works.**
  - Remembering "this pick was a trace" would be derived state that the next edit has to repair.
  - The pieces themselves already say whether they form a stretch.
  - Leaving the heading rule in place would get the U wrong.
- **Track rules: 0 rows added, 0 removed.** R90 (how an added track lays) and R97 (where it stops) are unchanged.
  "The same side all along the stretch" is the only sane reading of "add a track on that side", so it is no new row.
  It goes into the Add a track paragraph of track-and-service.md, replacing the sentence there about sides.

## Goals
- No new refusal, rollback or undo. Segments that can't take a track are skipped and named, as today ("Added a track
  on {done} of {total} segments").
- Track 4's gap is unchanged: Add a track can still refuse a segment for "Crossover", "OneWay" or "Planned", which the
  goal's list doesn't name. This plan doesn't widen it.

## Changes
- **sim/src/track/wasm/crossings.rs `add_track_plan`:**
  - Build `lfts` by walking the segments from segment 0, using a map from each end node (`nodes[0]`, `nodes.last()`) to
    its segments.
  - A segment reached through a shared node gets the side carried through that node: the same side if the walk enters
    it at its `nodes[0]`, the other side if it enters at `nodes.last()`.
  - A segment that is never reached keeps today's `same_way` rule.
  - `same_way` stays, now only for that fallback. Its second reader, `rebuild.rs` (the side for passing cuts, "as Add a
    track picks it"), is left alone and named in the report: no player edit sends a track count to rebuild since T-7067
    (`rebuild.ts` sends `tracks: 0`).
- **app/src/game/blueprintPick.ts:**
  - New `pickStretch(p)`: the picked pieces with `p.edges[0]` first, or null. Null when the pick holds stations or a
    busway, when the pieces aren't connected through shared `a`/`b` nodes, or when a node is shared by three or more of
    them. It reads `edgeOf` per piece and one node count map, so the work is linear in the pick.
  - `pickPlace`: a whole pick of two or more pieces that is a stretch returns `[first piece]`, not null, so the picture
    draws the first piece's tracks. Every other branch is unchanged.
- **app/src/ui/TrackPicture.tsx `TrackPicture`:**
  - `whole` becomes "one place, or `pickStretch` is not null", with no busway, whether or not the pick is narrowed.
  - Where the pick is a stretch, each + sends the stretch, and its side is taken from `leftUp(stretch[0])` the way it is
    for one piece today. A one-place pick of several bundled pieces (a legacy pair) still sends only `[top]` or
    `[bottom]`.
  - `useAddTrack` and `addTrackPicked` are unchanged: they already take a list of pieces.
- **docs/track-and-service.md, "Add a track":** the sentence "Its side: ..." becomes: the side asked for, carried along
  the stretch through shared nodes, by heading only for a segment that touches none, else the roomier side.
- **docs/ui-building.md**, the selection bar's top row: the + shows for one whole place or one stretch (a double-click,
  or Shift-click or box pieces joined end to end) and adds a track along every segment of it.
- **Changelog** (`tools/changelog.py add`, area building): "The + beside the track picture also shows for a
  double-clicked track, or pieces picked end to end, and adds a track along all of them."

## Readers, from a search (each has one owner)
- **`pickPlace`** (owner blueprintPick.ts:703): app/src/ui/TrackPicture.tsx:65; app/src/ui/inspector/TrackInspector.tsx:117.
  The new branch only covers whole picks, and TrackInspector:117 is inside `OneTrackPanel`, which handles narrowed
  picks only, so it doesn't change.
- **`onePlace`** (blueprintPick.ts:692, unchanged): :707, :717, :740, :745.
- **`useAddTrack`** (owner TrackPicture.tsx:27, unchanged): TrackPicture.tsx:73-74; inspector/PlatformPicture.tsx:112.
- **`addTrackPicked`** (owner blueprintPick.ts:308, unchanged): TrackPicture.tsx:95.
- **`add_track_plan`** (owner crossings.rs:118): crossings.rs:54 (`add_track`), :66 (`preview_add_track`). Both get the
  same sides, so the preview and the edit still agree (R36).
- **`add_track` / `preview_add_track` callers:** app/src/workers/clockEdits.ts:254, :784; sim/src/bin/edit_fuzz.rs:341;
  sim/src/track/wasm/tests/scenes.rs:350; checks/t3166-quad.mjs:85, :89 (several pieces of one double, side 0);
  checks/t3093-single-track.mjs:54; checks/incremental-state-rows.mjs:255; tools/edit_bench.mjs:658; tests in
  invariants_tests.rs and addtrack_tests.rs. All of them send one piece, except t3166, which sends
  the pieces of one straight double. Their sides come out the same under the walk as under the heading rule.
- **`same_way`** (owner crossings.rs:315): crossings.rs:134; rebuild.rs:1173.
- **The bar reads the game run uses:** checks/lib/reads.mjs:110 (`addSide`); checks/lib/actions.mjs:399 (`act.addTrack`),
  :375-380 (`pressAt` with `double`).

## Deletes
- The `!picked` condition in `TrackPicture`'s `whole` test. That is the only line that goes.

## What the player will see
- Double-click a single or double track, or Shift-click or box-select pieces that join end to end, and the selection bar's
  track picture shows the first piece's tracks with a + above and below.
- Clicking a + adds one track along the whole stretch on that side, as blueprint (on built track too, paid on
  Construct), in one undoable edit.
- The hover gives the price and how many segments get a track ("Add a track on 3 segments for $40M (blueprint)"), and
  "Some cannot: ..." for the ones that can't take one.
- Scattered or branching picks show no +, as today.
- After a second click narrows a pick to one track, the + still shows. That is the same pick as a one-piece
  double-click, so it follows from her "any double-click".
- No new text: every string is one already in the game.

## Not asked for
- Should a stretch whose picked pieces stop and restart across a junction (two runs of the same line, with the bit
  through the junction not picked) count as one stretch? With this plan it doesn't: the pieces don't join, so there is
  no +.

## Edit time
- **The preview is the same work as the old Add a track button (removed in T-7067):** one batch dry run for the
  stretch's segments, at most one working and one waiting per button (T-6880), kept per version (T-6792).
- The new side walk is linear in segments, through a node map, with no whole-world scan. `pickStretch` is linear in the
  pick. `roomier_left`'s whole-world scan runs only for side 0, which the + never sends.

## Derived state
- None. Whether the pick is a stretch, and each segment's side, are worked out from the picked pieces on each render
  and each call.

## Production files
- sim/src/track/wasm/crossings.rs#add_track_plan
- sim/src/track/wasm/addtrack_tests.rs#t7157_a_bent_stretch_keeps_its_side (new)
- app/src/game/blueprintPick.ts#pickStretch#pickPlace
- app/src/ui/TrackPicture.tsx#TrackPicture
- docs/track-and-service.md, docs/ui-building.md

## Done command, tests and fixture
- **Commands:**
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test`
  - `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`
  - `npm run check --prefix trainworld/app`
  - `node trainworld/checks/gates.mjs --change feature`
- **Rust test `t7157_a_bent_stretch_keeps_its_side`:**
  - Fixture: build a U as `scenes.rs` `joint_station` does (`Build::chain_routes`, `piece_between`). The two arms are
    separate segments, joined through a junction at the bend.
  - `add_track` with every piece of the U and side 1 must add the new track on the same side of the walk on both arms,
    where the heading rule would flip it.
  - The preview's price must equal the edit's cost (R36).
  - The existing one-piece tests (`t6612`, `t4520`, the `joint_station` scene) must stay green unchanged.
- **One game run** on her save `C:\Users\anita\Downloads\trainsworld-warsaw-day-356.save`:
  - Double-click a single: `addSide` shows two enabled + buttons.
  - `act.addTrack({ side: 'top' })`: every traced piece goes from 1 track to 2, and the picture then shows two rows.
  - Shift-pick two pieces that don't touch: `addSide` is empty.
  - Stop rule: if the U can't be built from the scene helpers in 2 tries, stop and report the shape you need. Don't
    invent another map.

## Estimate and builder
- **Builder: Astra.** It changes both sim/ and app.
- **About 60-70 min.** The two last changes to `add_track_plan` took about 38 min each: T-6954 (+127/-37,
  launches.jsonl:1552, landings.jsonl:1105) and T-6962 (+163/-71, :1566, :1113). Add about 20 min for the app part and
  the game run, as T-6969 (TrackPicture, 38 min) suggests. Expect about +150/-10 lines.

VERDICT: simplest
