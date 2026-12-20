# T-7128 plan: a branch laid on a single changes no track's way

**Call made mid-build, 12-20 02:24 (orchestrator, to t7128):** Orchestrator: t7194 (T-7194) also edits sim/src/track/save.rs (a THROUGH_TRACK_LEVEL constant and a save-levels file). You keep save.rs and land first; t7194 rebases after you. Nothing to change on your side; just keep your save.rs edits to the constants and functions your plan names.

**Call made mid-build, 12-20 02:55 (orchestrator, to t7128):** Review findings: C:/Users/anita/projects/maps/trainworld/notes/T-7128-review.md (Opus, FAIL with one PLAN CHANGE). Mid-build calls, decided by the orchestrator: (1) old-save marking never takes a crossover leg as the through leg (crossover_across or is_crossover; on old saves the flag is set later, so use the geometric test); among the other legs it compares them a short way out (heading at the shorter of the leg's length and about 25 m), not at the node; on a remaining tie (a symmetric Y) it marks nothing. Put back your test's exact marks(c) == marks(a) assertion and add an old-save case with a branch off the middle of a single asserting the branch is the leg marked; a crossover-between-singles case too (the Berlin layout). (2) Store the branch bit whatever the track count, so widening and narrowing keep it. (4) Take the reviewer's simpler rule (leave existing marks alone; mark the new stroke's ends when both ends already there are unmarked) if, after reading the code, a stale mark can't change which leg is through; otherwise keep the clear and say why in your report. (5) Add tests for join and reverse mark handling, and make the fixture test fail when its fixture file is missing. Point 3 is stage 2's (T-7219), leave it. Then run your full tests (agent_cargo.py test), node trainworld/checks/held-saves.mjs (load path changed), npm run check, gates.mjs --change feature, and report. As always: ask before changing any test's expected result, loosening a check or changing a rule beyond these calls.

**Call made mid-build, 12-20 03:06 (orchestrator, to t7128):** Orchestrator, change of order: t7194 is ready and lands first (it takes save level 104 with save-levels/T-7194.level and THROUGH_TRACK_LEVEL in save.rs). Before you report, rebase on master (node trainworld/checks/agent-tree.mjs rebase t7128; resolved conflicts with agent-tree.mjs continue t7128), keep both changes in save.rs, and make sure your T-7128.level gives the next free level after master's at that point. Your BODY_LEVEL 17 is separate and unaffected.

Revised 12-20 by p7128 (read-only) against master 2f45ab049 (T-7112, T-7117, T-7176, T-7118, T-7209, T-7206 landed),
folding in her a-2026-12-19-48 answers. First written by p7117 on 12-19. Paths are under `trainworld/sim/src/track/`
unless they start with `app/` or `docs/`. Nothing here was run. **Two landings** (split below).

## For Anita first
- **Her answers (a-2026-12-19-48), folded in.** (a) "yeah no exception i think": a dead-end branch off a one-way
  single leaves the single one way. (b) "ok fine lets let it change. i just dont want people manually setting things
  and then having it auto change back." So old saves let automatic singles change on load, and a direction the player
  set is never changed by anything automatic: not on load, not by a later edit.
- **How the code tells set from automatic: a stored fact already.** A single's `TrackRec::way` is 0 for automatic,
  1, 2 or 3 when set; the automatic way lives apart in `edge_infer` and is the only thing derive writes. Nothing
  automatic overwrites a set single way (only her own running-side switch, `flip_right_hand`, turns set ones round).
  This plan writes neither, and closes the one leak: making a single two-way stores 0 when its run is already two-way
  by itself (blueprintPick.ts `oneWayPicked`), so a later change to the run's ends could turn it back one way. From
  stage 1 it stores 3, as making a 2+ track two-way already does.
- **Not fully hers on old saves.** A single she switched back to two-way while its run was two-way by itself was saved
  as 0, so the save can't tell it from one never touched; it goes one way on load with the rest (needs a branch that
  turned it two-way and a one-way-then-back toggle: rare). The only cure is pinning every such single, which (b) declined.
- **Goal T2 ("Laying or deleting a track only affects that track.") is truer, still not fully true.** After this,
  laying or deleting a branch, siding, bypass or crossover off a single changes no other track's way. Still left
  (today's gap too, from R55's "singles follow their ends", kept): extending or joining a single at its end, deleting
  what it ends at, or reversing the double it joins re-reads its automatic way. Her (b) approves automatic ways
  changing on load, not this edit-time gap; the plan doesn't make T2 less true, so landing needs no yes. To close T2,
  file a follow-up (storing every single's way, 4+ landings) or ask her if this gap matters.
- **9c:** this does what she asked. (b) answered the old-saves question, so it is read as load-time; laying a branch
  still changes no existing way, the task's goal.

## Why today's rule can't be patched
A branch partway along a single cuts its run at a new junction, which votes both ways unless the T-3672 group rule
(`run_group`, `group_ways`) applies, so a siding off a one-way single turns it two-way. Any rule blind to which leg is
the branch fails a common case ("a junction says nothing" breaks a two-way single to a terminus), and geometry can't
tell (a branch leaves tangent). The missing fact is history: which leg was laid as the branch.

## Simplest model and invariant
- **Invariant:** a single's automatic way is read from the two ends of the track it is part of, carrying on past every
  branch off it; a branch end is never one of them, and votes the way the track it leaves runs there. A set way is
  never written by anything automatic.
- **Store once:** each single-track end laid as a branch carries a stored mark (one bit per end, saved), written by the
  edit that lays it; nothing repairs it. `crossover_across` (T-7112) is the same fact found by shape; both feed one reader.
- **No cycle:** a branch end reads the track it leaves at the junction piece: its set way if set, else that track's
  *base* way (its own two ends, branch votes ignored). Base ways never read branch votes, so derive order doesn't
  matter and an edit and a reload agree. Limit: a branch off a branch reads its parent's base way, which may be
  two-way where the parent's only vote came from its own junction; only the newest track is affected.
- **Replaces** `run_group`, `group_ways`, `single_junction` (the T-3672 group rule). A bypass leg (branch ends at both
  ends) takes the single's way at both, as the group rule gave. `merged_leg` (T-3956, two singles from a double's two
  tracks merging) stays: at that node neither leg carries on, so the reader gives no through pair there.
- **Considered and rejected:** storing every single's way, as 2+ tracks do: T2 by construction, but singles stop
  following their ends; a bigger change to what she plays, 4+ landings, her call.

## Cases (way of the existing single after laying the branch; today -> planned)
| Layout | Today | Planned |
|---|---|---|
| One-way single, siding to a bare end | two-way | unchanged; siding one-way like the single |
| One-way single, branch to a terminus station | two-way | unchanged; branch two-way, its line wrong-way until she sets the single two-way (her (a)) |
| Bypass leg beside a side platform (T-3672) | group rule | unchanged single; leg takes its way |
| Two singles merged from a double (T-3956) | legs keep their tracks' ways | unchanged (`merged_leg` kept) |
| Crossover between two singles (T-7112) | unchanged, crossover two-way | unchanged; between same-way singles one-way |
| Any of these with the single's way set | unchanged | unchanged |
| Deleting a branch | can flip the single back | unchanged |

## Track rules (docs/track-rules.md): 0 added, 0 removed, 1 reworded
- **R55** old (17 words): "Track direction is player-set or automatic: singles follow their ends, and 2+ tracks keep
  their laid direction." New (30 words, at the cap): "Track direction is player-set and kept, or automatic: a single follows the
  two ends of the track it is part of, past any branch; 2+ tracks keep their laid direction." Differs from the
  wording in a-48 by "and kept" (her (b)); goes to her before stage 2. Code column adds the mark, `branch_through`,
  `base_way`, app/src/game/blueprintPick.ts `oneWayPicked`.
- The T-3672 group rule has no row; its paragraph in docs/track-and-service.md is rewritten shorter.

## Stage 1 (landing 1, about 85 min): store and write the mark, the toggle stores 3; nothing reads the mark yet
- **tracks.rs** `TrackRec`: a per-end branch mark beside `end` (single track only), living as `end` ids do: kept by a
  record copy, cleared by `cleared_at` (a split's new plain node), swapped by `reversed`; `Tracks::mark_branch`,
  `is_branch_end`. net/edit.rs `built_view` keeps it (it clears `end` ids, not this).
- **save.rs**, **save/encode.rs**, **save/decode.rs**: a new body level (17 today, after `XO_BODY_LEVEL`) and a join
  bit after the old OPEN bits, the pattern of `SET_BODY_LEVEL`/`SET_BIT`; the piece's `joined` test counts the mark.
- **world/reroute.rs** `end_ops` (the lay-time owner, reached from `lay_joins`): each end of a newly laid single
  stroke (`LaidEnds::runs`) at a node with 3+ ends is marked. Where that node had 2 ends before the lay (drawing from
  a plain joint), the two ends already there carry on and their marks are cleared, so a mark left stale by an earlier
  delete never survives. Drawing from or into the middle of a single splits it, giving fresh unmarked ends. The builder
  lists other paths that make a single junction (auto crossovers in wasm/turns.rs, wasm/crossings.rs, node merges) and
  says whether each goes through `end_ops`; crossovers are also found by shape.
- **Load, saves below the new level** (decode.rs, after the load's derive, beside `store_old_votes`): at each node of
  3+ single ends with none marked, mark the legs other than the straightest one on from the lone end across
  (ends.rs `straightest`). Written once, then stored. Never touches `TrackRec::way`.
- **app/src/game/blueprintPick.ts** `oneWayPicked`: making one-way singles two-way stores 3, never 0. "Use automatic
  way" (and Alt-click) stays the only way to store 0. docs/track-and-service.md, the switch sentence.
- Tests (wasm/oneway_tests.rs): a branch drawn off the middle of a single is marked at its junction end and only
  there; a branch drawn from a plain joint clears the two ends there; save and load keep the marks; an old fixture
  loads with marks at its junctions.

## Stage 2 (landing 2, about 90 min): ways read the mark (filed as its own task when stage 1 lands)
- **ways.rs**
  - `crossover_through` becomes `branch_through(n)`: at a 3+-end node of singles, the two unmarked ends across from
    each other when every other end is a branch end (marked, or a `crossover_across` piece's), none where `merged_leg`'s
    shape holds. Its shape test walks runs by 2-end nodes and crossovers only, so it can't recurse. `past_crossover`
    (via `way_step`, so `run_through` and `track_trace`) and `flip_reversals` call it. A set way's spread (T-7117)
    then carries past branches too unless `track_trace` keeps crossover-only steps: the builder keeps it crossover-only
    (question 1 below).
  - `end_vote`: a branch end votes `Joined` the way the track it leaves carries trains there (set way, else base way).
  - New `base_way(run)`: `run_way` with branch ends ignored.
  - `derive_ways_ignoring`: T-7112's one-hop seed pass widens from crossovers to every branch end at a re-derived run's nodes.
  - Delete `run_group`, `group_ways`, `single_junction`. `pin_station_runs` (saves at level 18 or below) and
    bundle_ways.rs `store_old_votes` (body levels 11-13) take each run by itself (`run_through`).
- **docs/track-and-service.md** ways paragraph; **docs/track-rules.md** R55; **wiki/** if a page states the rule.
- Tests on `split_singles_scene` (wasm/turns_tests.rs) and her fixtures (`load_t7112_fixture`, mend_tests.rs): lay a
  siding, a terminus branch and a bypass leg on a one-way single, and on one with its way set; every existing piece
  keeps its way, and deleting each changes nothing. `t7112_ways_after_an_edit_match_a_reload` gains a branch. The
  T-3672, T-3956, T-7112, T-7117 and T-7176 tests keep their expected results.

## Readers, from a search (master 2f45ab049)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `end_vote` | ways.rs:586 (`run_way`), :605 (`end_joined_away`), :735, :738 (`group_ways`) | ways.rs |
| `run_group` | ways.rs:255 (`pin_station_runs`), :516 (`derive_ways_ignoring`); bundle_ways.rs:213 | ways.rs |
| `group_ways` | ways.rs:517 | ways.rs |
| `single_junction` | ways.rs:618 (`merged_leg`), :654 (`run_group`), :697 (`group_ways`) | ways.rs |
| `crossover_through` | ways.rs:155 (`flip_reversals`), :423 (`past_crossover`), :640 (`single_junction`) | ways.rs |
| `past_crossover` / `way_step` | ways.rs:439 (`way_step`); :288 (`track_trace`), :457 (`run_through`) | ways.rs |
| `run_through` | ways.rs:628 (`merged_leg`), :646, :659 (`run_group`) (wasm/beside.rs:363 is its own) | ways.rs |
| `crossover_across` | ways.rs:159, :277, :290, :404, :447, :458; wasm/oneway_tests.rs:266, :267, :296 | ways.rs |
| `derive_ways(_ignoring)` | net/derive.rs:190; bundle_ways.rs:152, :206; ways.rs:487 | ways.rs |
| crossover flag | writes compile.rs:950, net/edit.rs:16, save/decode.rs:587, wasm/crossovers.rs:56; reads save/encode.rs:334, drawn.rs:288, wasm/polylines.rs:445, wasm/rebuild.rs:489 | tracks.rs |
| `end_ops` | world/reroute.rs:76 (`lay_joins`), world/ops.rs:321 (moves only, no strokes) | world/reroute.rs |
| set single way (`TrackRec::way`) | writes wasm/oneway.rs:408 (`oneway_plan`), :452 (`set_way`, from wasm/draw.rs:721 and wasm/links.rs:1290), ways.rs:262, bundle_ways.rs:239, world/load.rs:792; reads ways.rs:20 (`edge_way`), :171, :250; app/src/workers/stateRowsParts.ts:539, app/src/game/blueprintPick.ts:331, :397 | tracks.rs |
| `store_old_votes`, `pin_station_runs` calls | save/decode.rs:205; wasm/saves.rs:190 | bundle_ways.rs, ways.rs |

## Deletes
- Stage 2: `run_group`, `group_ways`, `single_junction` (about 110 lines) and the T-3672 group rule's paragraph text.
- Stage 2: `crossover_through` (renamed and widened, not kept beside the new one).
- Stage 1: the `e.autoWay ? 3 : 0` choice in `oneWayPicked`.

## What the player will see
Lay a siding, a branch, a bypass or a crossover on a single track, or delete one, and no other track changes its way.
The new track takes the way of the track it leaves, unless its own far end says otherwise. A branch to a terminus off a
one-way single leaves the single one way, so the branch's line comes back against it (a wrong-way turn, 40 km/h once
past 450 m, or "can't run") until the player sets the single to run both ways; that setting then stays. Making a
single two-way now always counts as set, so "Use automatic way" shows for it afterwards. Old saves: where a branch had
turned a single two-way by itself, it runs one way again on load (lines on it reroute through their same stops, or
show broken); singles whose way was set keep it. Changelog, one raw fix item: "Laying or deleting a branch no longer
changes the direction of the track it leaves."

## Not asked for (each waits for her)
1. Idea: with branches stored, a way set on a single could carry on past branches along the track it is part of
   (T-7117 stops at forks). Worth a task? I'd wait until someone asks.

## Edit time
No whole-world scan in a loop. `end_ops` looks at each laid stroke's two end nodes; `base_way` walks the run a branch
leaves, once per branch end of a touched run; the seed pass reaches branch ends at touched runs' nodes. The load step
runs once per old save.

## Derived state
None new: the mark and set ways are stored; automatic single ways stay derived, as today.

## Production files
- Stage 1: `trainworld/sim/src/track/tracks.rs#TrackRec#Tracks::mark_branch#Tracks::is_branch_end#Tracks::cleared_at#Tracks::reversed`,
  `trainworld/sim/src/track/save.rs#BODY_LEVEL` (new level and bit constants), `trainworld/sim/src/track/save/encode.rs#*`,
  `trainworld/sim/src/track/save/decode.rs#*`, `trainworld/sim/src/track/world/reroute.rs#end_ops`,
  `trainworld/sim/src/track/net/edit.rs#built_view`, `trainworld/app/src/game/blueprintPick.ts#oneWayPicked`,
  tests `trainworld/sim/src/track/wasm/oneway_tests.rs#t7128_*`; `trainworld/docs/track-and-service.md`
- Stage 2: `trainworld/sim/src/track/ways.rs#branch_through#past_crossover#way_step#flip_reversals#end_vote#base_way#run_way#derive_ways_ignoring#merged_leg#pin_station_runs#run_group#group_ways#single_junction`,
  `trainworld/sim/src/track/bundle_ways.rs#store_old_votes`, tests in `wasm/turns_tests.rs`, `wasm/mend_tests.rs`,
  `wasm/oneway_tests.rs`; `trainworld/docs/track-rules.md` (R55), `trainworld/docs/track-and-service.md`
- Overlap: T-7168's plan edits world/reroute.rs `lay_joins` (only if needed), next to `end_ops`; no shared function.

## Done command
- Each stage: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move), `agent_cargo.py wasm`,
  `node trainworld/checks/held-saves.mjs --new <tree>/trainworld/app/src/wasm/track` (load path changes),
  `node trainworld/checks/gates.mjs --change fix`; stage 1 adds `npm run check --prefix trainworld/app`.
- Stop rules: an existing test's expected result changes, or held-saves reports a change other than a single a branch
  had turned two-way by itself (its 7 failures from before T-7218 aside): stop and report the save, lines and pieces.
  No re-pin.

## Estimate and builder
Stage 1 about 85 min (a save bit and its level landed before: T-6611's crossover flag, 54 min for its Astra
builder; the app line is 5), stage 2 about 90 min (T-7112's ways round in the same file). **About 175 minutes in two
landings.** Builder: Gemini Neon (sim, track work). Stage 2 starts after her OK on R55.

VERDICT: simplest that keeps singles following their ends; simpler in rules (storing every single's way) exists but
changes more of what she plays and is hers to choose.

## Plan check fixes (notes/T-7128-check.md, build these)
Stage 1:
- **pipeline/readsave.py**: add `BRANCH_BODY_LEVEL = 17` and raise `MAX_BODY_LEVEL`, or `pipeline_readsave_supports_the_written_body_level` fails.
- **Old-save marking runs in `reload_with`, not decode.rs.** decode.rs does not derive for body levels 14-16, and deriving there would derive every save twice on load. decode.rs sets `net.unmarked_branches = level < BRANCH_BODY_LEVEL` (as `unmarked_crossovers`); `reload_with` (world/load.rs) marks once right after its `derive`.
- **Store the marks as `[bool; 2]` on `Tracks`**, beside `is_crossover`, copied in `built_view` (net/edit.rs), not as a `TrackRec` field: that avoids touching eight files of `TrackRec` literals.
Stage 2:
- **`end_vote` at a fork where one through end is set and the other automatic** reads the through end on the opposite side of the node from the branch end (the stem trains run through to and from the branch).
