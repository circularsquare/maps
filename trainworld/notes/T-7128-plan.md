# T-7128 plan (design round): a branch laid on a single changes no track's way

**Her answer, 12-19 ~22:30 (a-2026-12-19-48 b):** "7128: ok fine lets let it change. i just dont want people manually setting things and then having it auto change back." So on load, only a single that a branch turned two-way automatically goes back to one-way; a direction the player set manually is never changed. Before launch the plan must show how the code tells the two apart (a stored fact, not a guess), and say so in its own text.

Planner p7117, 12-19, read-only, against master 75807370b (T-7112 landed). Paths are under `trainworld/sim/src/track/`
unless they start otherwise. **Two landings, not one** (split below). Separate from T-7117 (its own plan, small, can
land first).

**For her before anything is built (a big design: it changes how a single's automatic way is decided).** Goal T2 says
"Laying or deleting a track only affects that track." Making it true has one visible cost, at a branch to a terminus
off a one-way single: see "What the player will see" and the first question.

## Why today's rule can't be patched
A single's automatic way comes from the votes at its run's two ends (`run_way`, `end_vote`). A branch laid partway
along a single cuts the run in two at a new junction. Runs meeting at a junction of singles are read together
(`run_group`, `group_ways`, T-3672), but only when every far end is a join that agrees; otherwise each run is read alone
and the junction end votes both ways. So a siding or a terminus branch off a one-way single turns that single two-way.

Every rule that doesn't know which leg is the branch fails a common case (worked through by hand):
- "a junction says both" (today): a one-way single gains a siding or terminus branch and turns two-way.
- "a junction says nothing": a single from a double to a terminus (two-way) gains a branch; the half next to the
  double turns one-way and the terminus line breaks.
- "carry votes across the junction": fails one of the two above, depending on whether the branch's end counts.

Geometry can't say it either: a branch leaves tangent (often on a transition curve), so at the node both legs have
the main's heading and curvature. The missing fact is history: which two ends were there before the branch.

## Simplest model and invariant
- **Invariant:** a single's automatic way is read from the two ends of the track it is part of, carrying on past
  every branch off it; a branch's end is never one of them. A branch's end at its junction votes the way the track it
  leaves runs there.
- **Store once:** each single-track end laid as a branch carries a stored mark (one bit per end, saved). The edit that
  lays the branch writes it; nothing repairs it. The track it leaves carries on between the two unmarked ends.
  `crossover_across` (T-7112) is the same idea found by shape: a crossover's two ends are branch ends. Both feed one
  reader.
- **No cycle:** a branch's vote reads the *base* way of the track it leaves (that track's own two ends, branch votes
  ignored). Base ways never read branch votes, so a run's way doesn't depend on derive order, and an edit and a reload
  agree (`t7112_ways_after_an_edit_match_a_reload` guards it).
- **What it replaces:** `run_group`, `group_ways` and `single_junction` (the T-3672 group rule). A bypass leg off a
  single (both ends branch ends) takes the single's way at both ends, so it runs the same way, as the group rule gave.
  `merged_leg` (T-3956: two singles from a double's two tracks merging) stays: at that junction neither leg is through
  and the trunk runs both ways, as today.
- **Considered and rejected:** storing every single's automatic way, as 2+ tracks already do (R55's second half). T2
  would hold by construction, but singles would stop following their ends: reversing a double, or joining a loose
  single later, would leave the singles' ways behind. That is a bigger change to what she plays, 4+ landings.

## Cases (way of the existing single after laying the branch; today -> planned)
| Layout | Today | Planned |
|---|---|---|
| One-way single, siding to a bare end | two-way | unchanged; siding one-way like the single |
| One-way single, branch to a terminus station | two-way | unchanged; branch two-way (see question 1) |
| Two-way single to a terminus, any branch | two-way | unchanged |
| Bypass leg beside a side platform (T-3672) | one-way if all far ends joined, else two-way | unchanged single; leg takes its way |
| Two singles merged from a double (T-3956) | legs keep their tracks' ways | unchanged (`merged_leg` kept) |
| Crossover between two singles (T-7112) | unchanged, crossover two-way | unchanged; crossover between same-way singles one-way |
| Deleting a branch | can flip the single back | unchanged |

## Track rules (docs/track-rules.md): 0 added, 0 removed, 1 reworded
- **R55** old: "Track direction is player-set or automatic: singles follow their ends, and 2+ tracks keep their laid
  direction." New: "Track direction is player-set or automatic: a single follows the two ends of the track it is part
  of, past any branch, and 2+ tracks keep their laid direction." (29 words.) Code column: the new mark and reader.
- The T-3672 group rule lives only in docs/track-and-service.md (no row); its paragraph there is rewritten shorter.

## Stage 1 (landing 1, about 80 min): store and write the mark; nothing reads it yet
- **tracks.rs** `Tracks` (beside the crossover flag, T-6611): a per-end branch mark on single track; `mark_branch`,
  `is_branch_end`. Kept by a record copy (splits, `built_view` in net/edit.rs), cleared where an end becomes a plain
  joint.
- **save.rs**, **save/decode.rs**: a new body level and join bit, the pattern of `SET_BODY_LEVEL`/`SET_BIT`.
- **world/reroute.rs** `end_ops` (the lay-time owner, R68): each end of a newly laid single stroke (`LaidEnds::runs`)
  that lands where single track now meets at 3+ ends is marked. Covers drawing from or into the middle of a single and
  from a joint. The builder lists any other path that makes a single junction (auto crossovers in wasm/turns.rs,
  wasm/crossings.rs) and says in the report whether it goes through `end_ops`; crossovers are also found by shape.
- **Load, saves below the new level** (save/decode.rs, beside `store_old_votes`): at each single junction with no
  mark, mark the leg least straight on from the lone end across (`ends.rs` `straightest`). Written once, then stored.
- Tests (wasm/oneway_tests.rs): a branch drawn off the middle of a single is marked at its junction end and only
  there; a save and load keeps the marks; an old fixture loads with one mark per junction.

## Stage 2 (landing 2, about 90 min): ways read the mark
- **ways.rs**
  - `crossover_through` becomes `branch_through(n)`: at a 3+-end node of singles, the two unmarked ends across from each
    other when every other end is a branch end (marked, or a `crossover_across` piece's). `past_crossover`,
    `run_through`, `flip_reversals` call it (T-7117's `single_step` too). T-7117's spread then still stops at forks:
    `single_step` passes only crossover ends unless she says otherwise (question 3).
  - `end_vote`: a branch end votes `Joined` the way the base way of the track it leaves carries trains there.
  - New `base_way(run)`: `run_way` with branch ends ignored.
  - `derive_ways_ignoring`: T-7112's one-hop seed pass widens from crossovers to every branch end at a re-derived run's
    nodes.
  - Delete `run_group`, `group_ways`, `single_junction`; `merged_leg` reads `branch_through` in place of
    `single_junction`. `pin_station_runs` and bundle_ways.rs's callers use the run and its branches.
- **docs/track-and-service.md** ways paragraph; **docs/track-rules.md** R55; **wiki/tracks.md** if it states the rule.
- Tests: on `split_singles_scene` (wasm/turns_tests.rs) and her fixtures (`load_t7112_fixture`): lay a siding, a
  terminus branch and a bypass leg on a one-way single; every existing piece keeps its way; deleting each restores
  nothing because nothing moved. `t7112_ways_after_an_edit_match_a_reload` extended with a branch. The T-3672 and
  T-3956 tests keep their expected results.

## Readers, from a search (master)
| Thing | Readers (file:line) | Owner |
|---|---|---|
| `end_vote` | ways.rs:580 (`run_way`), :599 (`end_joined_away`), :729, :732 (`group_ways`) | ways.rs |
| `run_group` | ways.rs:255 (`pin_station_runs`), :510 (`derive_ways_ignoring`); bundle_ways.rs:213 | ways.rs |
| `group_ways` | ways.rs:511 | ways.rs |
| `single_junction` | ways.rs:612 (`merged_leg`), :648 (`run_group`), :691 (`group_ways`) | ways.rs |
| `crossover_through` | ways.rs:155 (`flip_reversals`), :421 (`past_crossover`), :634 (`single_junction`) | ways.rs |
| `crossover_across` | ways.rs:159, :402, :435, :452; wasm/oneway_tests.rs:266, :267, :296 | ways.rs |
| `derive_ways(_ignoring)` | net/derive.rs:190; bundle_ways.rs:152, :206 | ways.rs |
| crossover flag (`mark_crossover`) | compile.rs:951; net/edit.rs:16; save/decode.rs:578; wasm/crossovers.rs:56 | tracks.rs |
| lay-time ways (`end_ops`) | world/ops.rs:320; world/reroute.rs:76 | world/reroute.rs |

## Deletes
- Stage 2: `run_group`, `group_ways`, `single_junction` (about 110 lines) and the T-3672 paragraph's group rule.
- Stage 2: `crossover_through` (renamed and widened, not kept beside the new one).

## What the player will see
Lay a siding, a branch, a bypass or a crossover on a single track, or delete one, and no other track changes its
way. The new track takes the way of the track it leaves, unless its own far end says otherwise. One case plays
differently: a branch to a terminus off a single that runs one way. Today the single turns two-way so trains can come
back from the terminus. With this, it stays one way, so the branch's line comes back against it: a wrong-way turn,
40 km/h once past 450 m, or "can't run" where that doesn't fit, until the player sets the single to run both ways.
Old saves: where a branch had turned a single two-way, the single runs one way again on load (lines on it reroute, or
show broken, through their same stops), unless she prefers them pinned (question 2). Changelog, one raw fix item:
"Laying or deleting a branch no longer changes the direction of the track it leaves."

## Not asked for (each waits for her)
1. A terminus branch off a one-way single keeps the single one way (above). OK, or should a terminus branch be the one
   exception? I'd keep it: an exception is the old bug back, and setting the single two-way is one click.
2. Old saves: let singles a branch turned two-way go back to one way on load (simpler, deletes code), or pin them
   two-way so old saves load exactly as before (keeps the old group rule as a load-only step)? I'd let them change.
3. Idea: with branches stored, a way set on a single could carry on past branches along the track it is part of
   (T-7117 stops at forks). Worth a task?

## Edit time
No whole-world scan in a loop. The mark is read at nodes runs already reach; `base_way` is `run_way` on the same run.
The seed pass grows from crossover ends to branch ends at touched runs' nodes: a few runs per edit. The load step
(stage 1) runs once per old save over its junctions.

## Derived state
None new: the mark is stored. Automatic single ways stay derived, as today.

## Production files
- Stage 1: `trainworld/sim/src/track/tracks.rs#Tracks#mark_branch#is_branch_end`,
  `trainworld/sim/src/track/save.rs#*` (level and bit constants, writer), `trainworld/sim/src/track/save/decode.rs#*`,
  `trainworld/sim/src/track/world/reroute.rs#end_ops`, `trainworld/sim/src/track/net/edit.rs#built_view`,
  `trainworld/sim/src/track/wasm/oneway_tests.rs#t7128_*`
- Stage 2: `trainworld/sim/src/track/ways.rs#branch_through#past_crossover#run_through#flip_reversals#end_vote#base_way#derive_ways_ignoring#merged_leg#pin_station_runs#run_group#group_ways#single_junction`,
  `trainworld/sim/src/track/bundle_ways.rs#*` (callers), tests in `wasm/turns_tests.rs`, `wasm/mend_tests.rs`,
  `wasm/oneway_tests.rs`; `trainworld/docs/track-rules.md` (R55), `trainworld/docs/track-and-service.md`

## Done command
- Each stage: `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full` (routes move), `agent_cargo.py
  wasm`, then `node trainworld/checks/held-saves.mjs --new <tree>/trainworld/app/src/wasm/track` (load path changes),
  `node trainworld/checks/gates.mjs --change fix`.
- Stop rules: an existing test's expected result changes, or held-saves reports a change other than a single a branch
  had turned two-way: stop and report the save, lines and pieces. No re-pin.

## Estimate and builder
Stage 1 about 80 min (a save bit and its level have landed before: T-6611's crossover flag), stage 2 about 90 min
(T-7112's ways round, same file, took about 90 with her saves). **About 170 minutes in two landings**, after her
answers to questions 1 and 2. Builder: Gemini Neon (sim, track work).

VERDICT: simplest that keeps singles following their ends; simpler in rules (storing every single's way) exists but
changes more of what she plays.
