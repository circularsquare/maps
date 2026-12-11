# T-6118 plan: a single used one way isn't charged as shared

**Call made mid-build (12-11, orchestrator, from the Code-written review artifacts/trainworld/claude-reviews/t6118-code-written.md
and the first close check):** `loop_reach` reads keys off the hot edges, where `section_directed` had no usage and fell back
to the stored way, so incremental and full builds disagreed. Fix: `Capacity::hot_single_neighbours` (capacity/places.rs)
marks the edges next to rebuilt single-track sections hot on each incremental update, so those keys get real usage and
`section_directed` on real usage is the only rule. No cached read-back (`key_directed` is gone). Part of this landing.

Written 12-10 against master 938ebef7d. Paths are under `trainworld/sim/src/track/` unless they start otherwise. Cause:
notes/single-capacity-oneway-2026-12-10.md. Nothing here was run.

## Simplest model and invariant
- **Invariant (her rule, 12-10): a key is held by both directions together (single track) only when the running
  trains use it both ways, or shunt on it. A key every running train uses one way is held per direction, whatever
  its stored or set way and however many tracks its piece has.** Terminal throat used both ways stays held one way (T-5049, E7), as now.
- **One owner:** `throat.rs` `section_directed`. Its one-way branch today asks for `d_directed`, throat, or a 2+ track
  piece; it becomes "any known one-way use" (no SHUNT bit). The `dirs == 0` fallback (key not in this pass's uses:
  `d_directed` or throat) and the both-ways branch are unchanged.
- **One copy:** `capacity.rs` `build_sections`'s join test (`te`/`tf`, :563) is a second, different copy of "held one
  way" (`d_directed` and not used both ways), flagged in notes/T-5414.md item 3. It becomes `is_directed` of each key,
  the closure `build_sections` already builds over `section_directed` (:546). Then the join rule, the kind rule
  (:614), `loop_reach` (:635) and the T-3972 rejoin (:587) all read one answer.
- **Why nothing simpler works:** the uses are already computed (`use_dirs`, :529), so this is a deletion of a
  condition plus one call. Fixing only the kind rule would leave her single joined by the single-track join rule
  (stations cut it, a merge can't form) while its kind says Section: the same split T-5414 Q3 had to repair. Storing
  a way on the track (undoing her exact-stop flip) fixes only this save's shape, not a two-way single the player set
  and runs one way (her second alert, piece 870 beside double 868, is that shape).

## Changes
- **throat.rs `section_directed`:** with `dirs` naming one direction (bit 0 or bit 1, no `SHUNT`), return true. Keep
  the `SHUNT` branch first, then the both-ways / unknown-stub-leg branch, then `dirs == 0` falls back to
  `d_directed || throat`. Rewrite the doc comment: one-way use holds one way on any track (her 12-10), dropping the
  "2+ track piece" wording and its anchor-terminus example (now a case of the general rule).
- **capacity.rs `build_sections`:** `te`/`tf` become `is_directed(key_of(p))` / `is_directed(key_of(q))`. Drop the
  comment at :562 (the stub-turn case is now `section_directed`'s both-ways branch). Nothing else in the function
  changes.
- **Effects of the join change beyond her case** (both follow from one rule, both small, both make join and kind agree):
  - a key used both ways inside the terminal throat now joins only directed neighbours with the same users (before:
    it could join single-track neighbours across a plain two-ended node, then the "any key held both ways" rule made
    the whole section single);
  - a shunt's key on a set one-way track now joins as single track, not as directed.
- **Docs:**
  - docs/track-and-service.md "Resources and utilisation", the single-track bullet: "single track that runs one way
    (set, or by its run's joins, 6.1)" becomes "single track that every running train uses one way (whatever its set
    way: her 12-10), or set one way, or one way by its run's joins (6.1)".
  - docs/track-rules.md, ways table after D5: new row **R57** "A single track is shared by both directions only where
    trains run on it both ways; track every train uses one way is held per direction, whatever its way." rule;
    code `throat.rs` `section_directed`, `capacity.rs` `build_sections`; check the two tests below.
  - wiki/line-capacity.md "Single track", after "Single track that runs one way is counted like double track...":
    add "So is single track that every train happens to run the same way, even if it is set both ways." Then
    `python trainworld/tools/wiki_build.py`.
  - notes/T-5414.md item 3: mark done (T-6118).

## Readers (from grep), each with its owner
- **`section_directed`** (owner throat.rs): capacity.rs:20 (use), :546 (`is_directed`); stubturn_tests.rs:222, :289,
  :291, :294 pass `dirs` 3 or 0, so they don't move.
- **`is_directed`** (owner capacity.rs :546, over `section_directed`): :587 T-3972 rejoin, :614 `both_ways` (kind and
  `lead`), :635 `loop_reach`; after this, also :569 and :572 through `te`/`tf`.
- **`te`/`tf`** (capacity.rs:563): read at :569 (join) and :572 (rejoin gate). Becomes a call; no own rule.
- **`d_directed`** (owner derived.rs:267): callers capacity.rs:563 (goes) and throat.rs:31 (stays, `dirs == 0` only).
- **`use_dirs` / `use_dir`** (owner throat.rs): capacity.rs:529; stubturn_tests.rs:250-253. Unchanged.
- **`ResKind::SingleTrack` readers** follow the kind, no edit: capacity.rs:252, :341, :1772-1781 (lone train, one
  stream); spacing.rs:230; wasm/service.rs:640 `guard_singles` (the map's train guard: fewer stretches, none where
  trains run one way); world/settle.rs:1032; app capacityKinds.ts kind 1 (the "Single track at N%" alert).
- **Tests reading SingleTrack:** wasm/oneway_tests.rs:185-191 changes (below). These run two-way lines both ways and
  should not move: capacity/tests.rs:160, :187, :216, :251, :1055, :1097; derived_tests.rs:157; crossover_tests.rs:425;
  double_tests.rs:67, :79, :287, :298; onetrack_tests.rs:204-209, :338, :347; passloop_tests.rs:160.

## Deletes
- throat.rs: the `edge_tracks >= 2` condition and its `edge_ok` guard in the one-way branch; the doc comment's
  "any track of a 2+ track piece" sentence.
- capacity.rs: the inline `te`/`tf` expression (`d_directed && dirs & 3 != 3`) and the comment above it.
- notes/T-5414.md item 3 closes.

## Tests
1. **wasm/oneway_tests.rs `one_way_single_track_has_double_tracks_capacity_per_direction`** (existing, the triangle
   ring with a one-way circle line). Its first assert ("shared single track", :186) is exactly the case her rule
   reverses: it must now show no SingleTrack while the ring is still two-way. Then setting each edge one way as drawn
   must leave the track resources unchanged: the same Section kinds, their track edges and each user's occupancy,
   before and after. This is the proof that the join rule and the kind rule read one answer.
2. **wasm/mend_tests.rs, new ignored `t6118_her_single_used_one_way`** on her save (env `T6118_SAVE`, default
   `artifacts/trainworld/scratch/t6118/fetched/trainsworld-helsinki-day-106.save`, loaded with `load_real` as
   `t6098_bastioni_last_stop_round_trips` does). Must show: no SingleTrack resource has a key on pieces 859, 860 or
   861 (`cap.key_pieces`), and the resource that does is a Section. Print that resource's rho per period and whether
   any SingleTrack still covers piece 870. If piece ids differ after load, find the single by Toompuiestee's node.
- **Stop rule:** run test 2 on the unedited tree first. It must fail, printing a SingleTrack near 0.93. If it doesn't
  reproduce in 2 runs, stop and report what it finds. After the edit, run `--full`. Any other existing test whose
  expected numbers move: if every key of the moved resource is used one way by all its trains, or it is a throat or
  shunt key named under "Effects", update the expectation with a one-line reason; anything else, stop and report the
  test, what it expected and got, and your read.

## What the player will see
The "Single track at N% of capacity" alert goes away from single track that every train runs the same way: on her
lines 49 and 50 the 93% one at Toompuiestee, and likely the 90% one beside double 868. That track now holds each
train the way double track does, per direction (about 34 trains an hour each way at 80 km/h), instead of run time
plus 2 minutes with both directions counted together. Lines on such track wait less and may carry more riders. A
passing place the player built from two singles, one each way, counts each leg per direction too. Single track trains
run both ways is unchanged. No new player text. Changelog: one raw item, area track (or the closest), `--fix`:
"Single track that every train runs the same way is no longer counted as shared by both directions." Ack: this changes
a capacity rule players reason about, but it is her own rule from 12-10, so the orchestrator files it as an ack only
if it wants one.

## Edit time
No new work: `use_dirs` is already computed per `build_sections` call; `section_directed` gets cheaper (no throat
walk on one-way keys). No scan inside a loop, no cache skipped.

## Derived state
None. Capacity is rebuilt from the runs on each pass, as now.

## NYC figure diff at landing (the orchestrator's)
- **Should move, riders up or waits down:** lines on any 1-track piece that every running train on it uses one way:
  one-way circles or loops on single track, balloon loops on single track, a single used only by return runs (her
  case), each leg of a passing place built from two singles.
- **May move a little, either way:** single sections next to such a passing place (`loop_reach` now holds them from
  the passing station's stop, as for a real passing loop); lines turning at a short two-way stub within 450 m of a
  crossover; lines that shunt on a set one-way track.
- **Should not move:** lines only on double or wider track that share no section with the above. A line that moves
  with none of these shapes on its route is a surprise: report it.

## Production files
- trainworld/sim/src/track/throat.rs#section_directed
- trainworld/sim/src/track/capacity.rs#build_sections
- trainworld/sim/src/track/wasm/oneway_tests.rs#one_way_single_track_has_double_tracks_capacity_per_direction
- trainworld/sim/src/track/wasm/mend_tests.rs#t6118_her_single_used_one_way
- trainworld/docs/track-and-service.md, trainworld/docs/track-rules.md, trainworld/wiki/line-capacity.md (+ wiki/read/
  from the build), trainworld/notes/T-5414.md
- **Before launch (orchestrator):** copy `C:\Users\anita\Downloads\trainsworld-helsinki-day-106.save` to
  `artifacts/trainworld/scratch/t6118/fetched/` and add it to docs/test-scenes.md "Her saves" (lines 49 and 50, the
  single 859-860-861 every train uses one way, T-6118).
- **Overlap with open trees:** none in build_sections or throat.rs (t5900's capacity.rs diff is the old BRT-lane
  hotfix branch).

## Done command
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t6118_her_single_used_one_way -- --ignored --nocapture` (before and after the edit)
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (moves capacity: her 12-08)
- `python trainworld/tools/wiki_build.py`
- `node trainworld/checks/gates.mjs --change fix`
- No WASM, no typecheck (no app change). Budget row "Trip figures, sim": no figure diff in the tree.

## Estimate and builder
About 40 min: two small sim edits (about 15 lines), one test changed, one ignored real-save test modelled on
t6098's, three doc paragraphs, and a `--full` run. Similar: T-6082's builder (+44/-53, track-rework) took 23 min
(agent-tokens.jsonl); add the full suite and the before/after save run. Builder: **Gemini Neon** (track-rework line,
sim/src/track, the plan settles the calls; the stop rule covers the one judgement, which tests may move).

## Not in this task
The exact-stop flip that stays on double 862 slot 0 after the stop is corrected (`platforms.rs` `flex_way_ops_for`
only adds ways) is a second fault. With this fix it no longer costs capacity there, but it can still change routing.
Undoing it conflicts with T-6080's "the flipped track is set: a picked platform is a player act", so it is her call:
the orchestrator files it as an ask, not part of this landing.

VERDICT: simplest
