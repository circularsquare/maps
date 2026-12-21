# T-7360 plan, landing 2 of 2: split singles from 0.4 keep their direction, and their lines keep running

**Call made mid-build, 12-21 12:13 (orchestrator, to t7360):** Your new test has failed three times on its setup, not on your fix. Start from the setup t7286_laying_oneway_single_links_to_carrying_track already uses and change one thing at a time, printing the edges and their directions once instead of guessing. If two more tries fail, cut the shape out of the Singapore save (L87) for the fixture instead. Good find on the 0.4 saves re-saved in the beta: put it in your report as its own task, with what it would take.

**Call made mid-build, 12-21 12:25 (orchestrator, to t7360):** The rerun cap on t7360_04_split_singles_keep_direction_and_spacing is right: stop rerunning it. Each of the five failures was in how the test lays its line, not in your fix, and each got further than the last. Carry on with the Singapore proof (t7350b_singapore_split_lines_run), which is the real evidence for Parts A and B, and the full held saves. A read-only helper is reading the small test now; I will send you its answer. Do not use the 90 minute reset to try again before that. If you finish everything else first, report with the small test named as what is left.

**Call made mid-build, 12-21 12:34 (orchestrator, to t7360):** The diagnosis of the small split test is in artifacts/trainworld/scratch/t7360/fetched/split-test-diagnosis.md. Short form: add_station_as takes a node and the test gives it piece ids, so Bot and Top sit on the wrong joints; build the setup the note gives in one go, with the level 42 control load, and print what it asks for on the first run. Also check its point 4 in your fix: store_04_split_ways drops the lists of pieces whose way changed but not of the pieces beside them, so a neighbour can keep track compiled for its old direction. Fix that if it holds up. This note is your diagnosis: write it in notes/T-7360.md as the new Before rerun section. If the test still fails after two runs, stop and report with what it printed.

**Call made mid-build, 12-21 13:44 (orchestrator, to t7360):** Opus review: artifacts/trainworld/review/t7360-opus-review-1335.md. Check each finding against the code. All three plan changes are accepted, because each brings Part A back to the plan's own invariant: a single keeps the direction 0.4 ran it in. Findings 1 and 2 as one rule, not two exceptions: a run gets its direction stored only when one of its own ends has an old side join AND 0.4 ran it one way; a run 0.4 left two-way (it meets a two-way run, a two-way crossover or a bare end at an all-single junction) stays automatic, and so do bypasses and crossovers. Keep the merged legs case (T-3956). Write the failing tests first: a split leg with a terminus spur, a leg with a siding with a bare end, a leg with a bypass whose running side is changed after loading. Finding 3: mark the paired single ends Join::Link after the last load repair; if any held save then changes, leave finding 3 out and say so in the report instead of working around it. Findings 4 and 5 as written. Then the 11 Singapore lines, the full suite, held-saves in full, gates, notes, and a report whose first line is Code written: only what changed since this review will be read again.

**Call made mid-build, 12-21 13:52 (orchestrator, to t7360):** From T-7381 planning, measured on the Singapore save, for findings 1 and 2: a run with an old side join at one of its own ends must mean a run as the game cuts them today, which carries on past marked branches. With 0.4 shorter runs only 7 of the 11 lines come back: L193 stays stopped, and L89, L194 and L195 lose stops. Your tests for the spur, the bare siding and the bypass still decide which of those runs stay automatic. Details: trainworld/notes/T-7381-plan.md in the main tree.

**Call made mid-build, 12-21 13:55 (orchestrator, to t7360):** T-7358 is landing now and also changes load in sim/src/track/wasm/saves.rs (it keeps old manual bus stops, save level 109). It lands first. Keep your change there small, and rebase at the end: node trainworld/checks/agent-tree.mjs rebase t7360, then continue t7360 after settling any conflict. T-7360 only acts on levels 19 to 41, so the two do not meet.

**Call made mid-build, 12-21 14:55 (orchestrator, to t7360):** The second Opus look (artifacts/trainworld/review/t7360-T-7360-code-written-20261221144819331300-opus.md) says FIX 1, 2. It is not a plan change. Finding 1, blocking: two_way_in_04 looks one junction away, but 0.4 judged the whole connected group of singles together (notes/T-3672.md lines 45-53; check this against that note first). Replace the one-level check with one group check: collect every run connected through all-single junctions, a run that ends at one included; leave out merged forks (T-3956) and do not walk on through a crossover; if any member is two-way or has a bare end, store nothing for the whole group. No extra branch beside the old check: the old check goes. Add both missed shapes (a connection ending on a leg that has a terminus spur, a spur or bare siding off a bypass) to t7360_04_split_with_spur_siding_and_bypass, failing before the fix. Also add one check there that saving and loading the converted game again changes nothing, since no test covers that. Finding 2: the comment on old_side_joins names both uses. Then rerun the 11 Singapore lines test, the full suite and held-saves --landing. The full 40 saves run is not needed again unless a direction changes in the 10. Report Code written.

**Call made mid-build, 12-21 15:25 (orchestrator, answering t7360's question 1):** Neither A nor B: A is a guess that fits Singapore, and the whole-group poison in the last review is not what 0.4 did. Use the 0.4 rule itself. It is in git: git show v0.4.7.4:trainworld/sim/src/track/lanes.rs, derive_ways with in_run, single_junction, run_group, group_ways and run_way (lines about 330 to 560). Two things differ from the code in your tree: (1) when group_ways finds no answer the runs are not all left two-way, each run is decided by its own ends (run_way); (2) which pieces count as crossovers is decided by in_run and single_junction there, not by crossover_across. Make store_04_split_ways compute exactly those ways, once, at load, from the old side joins, and store the result only where the plan says to store (your Part A limits stay). Port the rule faithfully with its order of tests, adapted only to how this tree names nodes, ends and joins, and delete what it replaces: the BFS, two_way_in_04, and tracks_vote or old_side_away where the ported rule covers them. One owner, no extra cases for Singapore. Then: the five cases of t7360_04_split_with_spur_siding_and_bypass, but correct any case whose expected ways differ from what 0.4 rule gives, and list each such change with old and new in the report (approved here for that test only, since it is new in this tree); the 11 Singapore lines; the full suite; held-saves --landing and, since directions can change, the full 40 saves. Stop and report before coding if the port would be over about 250 lines or needs something the load no longer has. Report Code written. Question: "Under the connected-group BFS in store_04_split_ways, t7360_04_split_with_spur_siding_and_bypass passes all 5 cases (including connection onto a spur leg, bare siding off a bypass, and save-and-reload), but t7350b_singapore_split_lines_run fails on L193 (11047 m vs pre-T-7286 9773 m; L194/L195/L201 also detour). Cause: in Singapore, the 39-single component of e11776 has 0 bare ends and 3 two-way 1-piece connectors between one-way legs (e11618 n11618-n11680, e11621 n11619-n11617, e11787 n11779-n11778); at least one has crossover_across == false so BFS walks into it, sees edge_way == 0 from disa"

**Call made mid-build, 12-21 16:02 (orchestrator, to t7360):** Review passed (C:\Users\anita\projects\maps\artifacts\trainworld\review\t7360-T-7360-code-written-20261221155414667437-opus.md). Finish the tests, notes and changelog.

**From the check (12-21, T-7360-check.md, passed with these fixes; they win over the steps below):** Part A also makes `ways.rs#end_joined_away` read `old_side_joins`. Part A acts only at levels 19 to 41 (`OLD_STATION_WAYS` < level <= `LEGACY_04_LEVEL`) and takes its flag once, so the second `reload_with` can't run it again. The flag "written by a 0.4 build" is one bool on `Network` set in `save/decode.rs` (net.rs and net/store.rs too); T-7350 reuses it. Part B needs a node with no stored pairs or end ids and neither single `Loose` or `Link`. If the probe gives row 3, stop and report before Part B.

After landing 1 (`T-7350-plan.md`). Paths are under `trainworld/sim/src/track/` unless noted. Nothing was built or run for this
plan. I read the raw bytes of the Singapore save and the held 0.4 saves with a throwaway reader, so the shapes below are what 0.4
wrote. What the game does with them is from the code.

## Why the lines stop

**L48 (day-324) is not this fault.** T-6668 removed v0.4 turning, and L48 has no room for a crossover at its end (`NoWayBack`, ends
630 and 1171). It was accepted as stopped on 12-18 under Anita's 2% bar (`notes/T-6668.md:51`, the pin in `held-saves/reference.json`).
It only passes a split. It leaves this task.

**L87, L102, L169 (Singapore) stop because T-7286 dropped the direction of split singles.** T-7286 landed 12-21 01:05, after beta
0.5.0.5 was published (12-20 21:42), so no player has this yet. It must be fixed before 0.5.1.

1. In 0.4 a double splits into two singles, each joined to its own side of the double. With no direction set, each single took the
   direction of the track it joined: one out, one back.
2. These lines have stops on both singles. The saved way out passes only its own single's stops. The rest are on the other one:
   L87 stop 11, L102 stop 11 (Pekan Kangar), L169 stops 11 to 13. All stand on singles with no direction set, whose far ends
   carry the saved side joins.
3. `perdir.rs#legs` lets a run skip a stop only on one-way track (`leg_stop`) or with a player's one-way mark.
4. Since T-7286, `ways.rs#end_vote` gives an old side join `Vote::Both`, so those singles load two-way. The stops are no longer
   skippable, `match_run` finds no match on the saved path, and `check_run` returns `StopsOffPath`, the measured issue.

**What reading doesn't settle.** Eight other lines have stops off their saved path on singles with no direction set (L89, L92,
L103, L154, L193, L194, L195, L201) and the probe did not list them as stopped. L154 and L201 have the same shape as L169. The load's line
repair may have found them another way. So step 1 is a probe.

**The pinch at a split is separate.** `pair_window` joins both singles to both tracks of the double, so `end_target` closes the double
to one point. It happens whether directions are set or not (day-212 has 39 such splits, day-324 178, sandbox day-73 17, all
with directions set; Singapore 31), and it stops nothing.

## Step 1: a 10-minute probe, before any code

Load `singapore-day-292_1.save` (level 41) in the WASM from just before T-7286 and in master's. Use a held copy if one matches
(`artifacts/trainworld/held-saves/wasm-*`), else build commit `71bc34da9^` in the tree. For the 11 lines above print: running
or its issue, stops per run, and the direction of the singles under the off-path stops. Then run the full `held-saves.mjs` on
master, which T-7286 never did.

| Result | Cause | Build |
|---|---|---|
| The three run before T-7286 and stop on master; their singles are one-way before, two-way after (expected) | Lost direction | Parts A and B |
| The three stop in both, with their singles one-way before | Something in the line repair | Part B only. Report the first load step after which `check_line` fails; stop there |
| The three stop in both, with their singles two-way before | The old direction rule needs more than the joins | Stop and report the votes at both ends of each single |
| The eight others run on master with fewer stops or a different route than before T-7286 | Same cause, hidden by the repair | Parts A and B; they join the done condition |

## The model

**Invariant: when a 0.4 save opens, a single joined to one side of a double keeps the direction 0.4 ran it in, stored on the track, and is
joined only to tracks it can run onto.**

Stored once at load, never worked out again. Nothing simpler works: leaving the singles two-way needs a separate guess at which
stops each run skips, and that guess is the direction.

### Part A: store the direction

- Only for saves at `LEGACY_04_LEVEL` (41) or lower, in `world/load.rs#reload_with`, **right after the first `derive`**, before
  `migrate_runs`, `merge_old_stations` and `lay_old_loops`. At that point the side-join list still matches the piece ids.
- `ways.rs#end_vote`: while that step runs, an `Auto` end with a saved side join votes with the way of the double's track on that
  side, as `join_away` did before T-7286 (`git show 71bc34da9^:trainworld/sim/src/track/ways.rs`). The existing solver then gives each
  run its 0.4 direction.
- Every single with no direction set (`oneway_of == 0`) whose worked-out direction is one-way gets it stored on its record. Then
  derive again. A run that comes out two-way stays automatic, so nothing is narrowed on a guess.
- A direction the player set is never touched.

### Part B: join each single to its own track

- In `world/load.rs#store_missing_ends`, before the ends are eased: at a node with exactly one double on one side and two singles on the
  other, where both singles are one-way and **each can run onto exactly one track of the double, and not the same one**, store the
  end ids and those two pairs.
- It reads directions, not the side-join list, so a list gone stale through a merge or a cut can't matter.
- The pairs left out are ones no train could use. So no route can change through the joins; only the drawing does: the double
  stays at its spacing and each single eases onto its own track.
- **A lone single meeting a double is never locked.** The double's other track would have no way on, and a two-way line would lose
  a direction. The two-singles test covers this.

### What T-7286 tells us

Its first try paired side-joined singles one to one and got 13 held-save failures. Each cause is avoided here:

| There | Here |
|---|---|
| Singles 0.4 ran both ways were cut to one track (New York L0, lost rail) | Two-way results are left alone; both New York day-1 saves are above level 41 |
| Ends became `Join::Link`, which moved day-212's line repair | Ends stay `Auto`; only ids and pairs are stored |
| Helsinki's end loop (node 315) kept another return | Helsinki saves are above level 41, so A doesn't run. B does reach it: watch L10 in day-5 and day-77 |

If Helsinki L10 changes, limit B to level 41 and lower as well and say so. Don't pin it.

### The stale side-join list

`old_side_joins` is keyed by piece and end. `merge_old_stations` and `Op::Split` move a piece's far end to another id and never update
it, so it can name the wrong end by the time `settle_old_joins` reads it. Neither part here depends on it after the first
derive. Its last reader, the `carries_on` lock in `pair_window`, stays as it is: São Paulo, boblovespi and day-212 need it.
For saves at 41 and lower the probe also counts entries whose end no longer lies at its node when `drop_cross_pairs` runs.
If that count isn't zero, report it as a follow-up with the lines it touches.

## Rules and goals

- Track rules: 0 rows added, 0 removed. Serves R9, R13, R68.
- Goals: none less true. Conversion only; no level change; saves above 41 load as now except the split drawing below level 73.
- Her 12-19 answer that automatic direction may change on load ("ok fine lets let it change", T-7128) was not about lines
  stopping. Storing 0.4's direction keeps her other half: a direction the player set never changes by itself.

## Readers, from a search

| Thing | Owner | Readers |
|---|---|---|
| `old_side_joins` | `net.rs:1483` | written `save/decode.rs:298, 499, 558`; read `net/conns.rs:352`; cleared `wasm/saves.rs:345`, `wasm/copy.rs:183`; tests `wasm/conns_tests.rs:735, 785` |
| `end_vote` | `ways.rs` | the run solver in `ways.rs` only |
| `pair_window` | `net/conns.rs:310` | `net/conns.rs` `beside_through`, `off_track`, `off_track_in`, `store_joins` (two places) |
| `store_missing_ends` | `world/load.rs:278` | `world/load.rs:224` |
| `leg_stop` | `perdir.rs:187` | `perdir.rs` `legs`, `can_one_stop`, `end_once` |

Pasting a blueprint clip from a 0.4 save (`wasm/copy.rs`) doesn't pass through `reload_with`, so its split singles stay two-way as now.

## Deletes

- Nothing old is replaced: T-7286 deleted the live Left/Right model and it stays deleted. The side vote runs only inside Part A's
  step and is off everywhere else.
- `pair_window`'s side lock goes when saves below level 94 stop needing it. Not in this landing.

## What the player will see

Opening a 0.4 save where a double splits into two singles: each single runs one way, as in 0.4, with its arrows showing it, and
lines with stops on both singles keep running. The double keeps its spacing up to the split and each single leaves from its own
track, where today both tracks close to one point. The direction then counts as set, so later edits don't change it; the player can
switch a single to two-way in the track picture.

Lines that found another route through two-way singles go back to their 0.4 route.

Not asked for: none. Saves already converted by 0.5 stay as they are, as in landing 1. Betas up to 0.5.0.5 kept 0.4's direction
as a worked-out one, so on master those singles load two-way too: the probe loads one such save (0.4 bytes saved again by
the older WASM) and reports whether its lines stop. If they do, that is a third landing; **don't publish 0.5.1 without that answer**.

## Edit time and derived state

- Edit time: none, load only. One pass over singles and one over nodes, once per load.
- Derived state: none added. Direction and pairs are stored on the track and node, where the game already keeps them.

## Production files

- `trainworld/sim/src/track/world/load.rs#reload_with#store_missing_ends`
- `trainworld/sim/src/track/ways.rs#end_vote` (and the storing step)
- `trainworld/sim/src/track/net/conns.rs` (one new function for Part B)
- `trainworld/sim/src/track/wasm/conns_tests.rs#*` (new tests only)
- `trainworld/sim/src/track/wasm/mend_tests.rs#t7350b_singapore_split_lines_run`
- `trainworld/docs/track-and-service.md` ("Single track meeting double track")
- One changelog item, area track, fix: "0.4 saves: single tracks off a double keep their direction"

## Tests

- **Singapore** (ignored, real save): L87, L102 and L169 run with every saved stop; the eight others run with the stops they had
  before T-7286. At `n8468` the double is 4 m wide at the node and each single meets its own track.
- **Synthetic, loaded at level 41**: double, two side-joined singles with no direction and a station on each, double. Both come out
  one-way and opposite, the line runs and serves each station once. The same with directions set: only the drawing changes.
- **Lone single** on a double, side-joined: both moves kept, the line runs both ways.
- `t7286_*`, `t7253_*` and `t7112_*` pass unedited.

## Done command

    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py test t7350b_singapore_split_lines_run -- --ignored --nocapture
    venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm
    node trainworld/checks/held-saves.mjs --landing --new trainworld/app/src/wasm/track
    node trainworld/checks/held-saves.mjs --new trainworld/app/src/wasm/track
    node trainworld/checks/gates.mjs --change fix

- Compare with master's full run from step 1. A route that moves back to the pinned reference is a fix. Any other change master
  doesn't have: stop and report, don't pin.
- The orchestrator adds the Singapore save to the held saves and to `held-saves.mjs` `LANDING`. It was in neither, which is why T-7286
  passed.

## Estimate and builder

Probe 10-15 minutes, then 80-100. Gemini Neon for the build. If the probe gives the second or third row, hand the cause to Opus before
building Part A.

VERDICT: simplest, if the probe gives the first row. If it gives another, Part B alone is the simpler landing.
