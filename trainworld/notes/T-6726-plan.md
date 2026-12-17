# T-6726 plan: one function stores a join with its ramp, or refuses

**Call made mid-build, 12-16 23:49 (orchestrator, to t6726):** review findings: trainworld/notes/T-6726-review.md (Neon, VERDICT: FIX 1). Fix it, then run your full tests (agent_cargo.py test --full), the held-save check (node trainworld/checks/held-saves.mjs, since the change touches load and joins), and report. The general rule holds: ask before you change a test's expected result, loosen or skip a check, or change a rule; everything else you fix and carry on.

**Call made mid-build, 12-16 23:50 (orchestrator, to t6726):** The review file is in the main tree, not yours: C:/Users/anita/projects/maps/trainworld/notes/T-6726-review.md

**Call made mid-build, 12-17 00:06 (orchestrator, answering t6726's question 1):** Continue with the full and held-saves checks and leave that test's expectation unchanged. I'm running t6518_held_saves_keep_station_pushes on master now and will tell you whether it already fails there. Report the failure with the rest if I haven't answered by then. Question: "T-6726 named test t6518_held_saves_keep_station_pushes fails Helsinki day 50 level 68 repaired piece 425 key 0 moved 1.819 mm vs under 1 mm after split 64-303 to 64-524, eases empty. Original brief says stop on named failure, resume says fix and carry on. Can you compare this test on master while I continue full and held-saves checks, or should I stop here? I recommend compare and continue with unchanged expectations since the split projection may already fail on master."

**Call made mid-build, 12-17 00:22 (orchestrator, to t6726):** t6518_held_saves_keep_station_pushes fails on master too, identically (Helsinki day 50, level 68, repaired piece 425 key 0 moved 1.819 mm, span 64-303 -> 64-524). Not yours: leave its expectation unchanged, name it in your report as failing on master, and carry on.

**Call made mid-build, 12-17 00:49 (orchestrator, to t6726):** Anita's call 12-17: the join refusal may land, but only as a known gap against her goal Track 4, never written as a rule. One change: in trainworld/docs/track-and-service.md, replace 'If both pieces have at least two tracks, the rails must meet within LEAD_M (0.5 m) or the edit is refused.' with a sentence that states the rule and the gap: a join's rails meet within LEAD_M (0.5 m); where a join between multi-track pieces can't yet be laid that way, the edit is refused for now, a known gap against Track 4 that T-6779 closes. Rename the test t6726_a_join_stored_without_its_ramp_is_refused so it doesn't read as a rule (for example t6726_join_apart_gap_rolls_back, and update R9's Check cell). No other changes; rerun only the gates (node trainworld/checks/gates.mjs --change refactor) and that one test, and report with Fate.

Read-only plan, 12-16, on master e58cf8b3c (T-6718, T-6625 and T-6762 landed). **Replaces the older T-6726 plan** (a
check after every edit plus a mend on every load); notes/T-6726-check.md checked that older plan and no longer applies.
Written after her "ok cool!" to the track review's reshape (notes/track-review-2026-12-16.md) and her same-evening
rule, only what makes the code simpler. Paths under `trainworld/sim/src/track/`. Nothing here was run.

## Simplest model and invariant
**Invariant: a join between two pieces of 2+ tracks is stored in the same step as the ramp that makes its rails meet
within `LEAD_M` (0.5 m), or the edit is refused.** A single's lead onto a wider piece stays drawn on purpose (R9).
- **One writer of pairs already exists:** `Network::set_conns`. It now also reports the pairs it adds
  (`Touch.joined`, node and the two end ids), so no producer has to remember to say it made a join.
- **One maker of ramps already exists:** `TrackWorld::end_ops` -> `Network::end_eases`. It now fails loudly instead of
  dropping a ramp that doesn't fit.
- **New `TrackWorld::lay_joins` (world/reroute.rs) is the one step that puts them together:** store joins for
  un-id'd ends at the given nodes, store the ramps of the laid ends, then refuse (`Issue::JoinApart { node }`) if a
  batch failed, a ramp didn't fit, or any pair in `t.joined` between two 2+ pieces is still over `LEAD_M` apart
  (`rail_gap_at_join`, the helper `stale_ends` uses). Every edit's join-then-ramp sequence calls it; the copies go.
- **Why this and not less:** without `Touch.joined` the step can only trust each producer's `Op::Laid` mark, which is
  the "counts on geometry by construction" gap the fake-hops note found. Without the gap test there is nothing to
  refuse on. Without the shared step the sequence stays copied in three places. The test is not an after-check over
  touched nodes: it reads only the pairs this edit stored, inside the function that stored them.
- **Old saves:** their fake hops stay as saved (brief, her T-6618 call). Load does no mend and no new pass.
  `settle_old_joins` keeps only pairs the save had. Load conversions that lay track (`lay_old_loops`,
  `lay_old_passing`) go through `apply_rerouted`, which ignores the issue channel as it does today.

## The writers of a join (grep `Op::Conns|set_conns(`) and what happens to each
| Writer | Today | After |
|---|---|---|
| `world/reroute.rs` `apply_rerouted_inner` (store_joins batch, end_ops batch, both under `if let Ok`) | a failed batch is skipped silently | one `lay_joins` call; its Err goes into the issue channel, so `apply_checked_core` refuses and rolls back |
| Op::Conns producers in edits: addtrack.rs:617, wasm/copy.rs:333, crossings.rs:392, crossovers.rs:732 1096 1513, flyover.rs:302 316, oneway.rs:378, rebuild.rs:42 (pick_pairs, links.rs:1313, rebuild.rs:1623) 821 823, route.rs:1057 1827 1951 2116 2187 2272 2357 2462, world/ops.rs:867 (split at a blueprint node), loops.rs:430 via stations.rs `with_loops` | eased only where the producer marked the end laid | unchanged code; every pair they add lands in `t.joined` and is eased or refused by `lay_joins` |
| `ends.rs` `end_eases` dropping a piece's ramps when `fits` fails | silent | `fits` moves to `end_ops`, which returns `Err(JoinApart)`; `store_missing_ends` (load) filters with `fits` as before |
| `world/ops.rs` `apply_spread_updates`: covered ramps (`.ok()`) and the `stale_ends` block (`if let Ok`) | silent | covered: Err pushed to `spread_issues`; stale: `lay_joins` with no nodes, Err pushed to `spread_issues` |
| `wasm/mend.rs` `mend_one` (its own store_joins + end_ops, `let _ =`) | silent | `lay_joins` (nodes empty while `conns_old`, as now); an Err unsketches it and takes the not-kept path |
| `world/history.rs` `sketch_ended` (a refused preview's ghost) | `if let Ok` | `lay_joins`, Err ignored on purpose (the ghost of a refusal) |
| `loops.rs` `loop_link_ops` at load (`lay_old_loops`, `let _ =`) | re-pairs unramped | unchanged: below level 94 it names the save's own Auto pairs; its re-pairs only touch loops the same load laid and eased |
| `net/conns.rs` `settle_old_joins` step 3 (load/paste below level 94) | pairs leftovers nearest first at any gap, possibly a pair the save never had | candidates limited to `old_set` (the save's own pairs): it never makes a new pair |
| `save/decode.rs:592, 657`; `drop_cross_pairs` | saved pairs as they are; drops pairs | unchanged (as saved) |
| `world/history.rs` undo/redo | replays stored pairs and ramps exactly | unchanged (`rerouted` false, no `lay_joins`) |

## Deletes
- `apply_rerouted_inner`'s two join/ramp blocks (store_joins batch and end_ops batch with their `if let Ok`).
- `mend_one`'s copy of the same sequence and its two `let _ = sketch(...)`.
- `apply_spread_updates`' `stale_ends` apply block (`if let Ok`), and the `.ok()` on the covered ramps.
- `sketch_ended`'s own end_ops block.
- `fits` from `end_eases` (it moves to `end_ops`).
- `settle_old_joins` step 3's freedom to pair ends the save never paired.
- The superseded plan pieces: `apart_joins`, the validate arm, the load pass `meet_apart_joins`, `MendOut.dropped_joins`,
  held-saves' apart count. None was built.

## Lines (estimate)
Production about +70 / -51: lay_joins about 20, apply_rerouted_inner -29 +10, mend_one -12 +7, ops.rs -9 +6,
`Touch.joined` and `set_conns` 4, gap helper 10, Issue and its three node-issue lists 4, app and i18n 3, end_ops 3.
The new test about +40. **Not net negative**, because the refusal is new behaviour (the Issue, its string, set_conns'
report and the gap test, about 35 lines); what it deletes is the three copies of join-then-ramp and the silent
fallbacks. If the builder lands over +80 production lines, it says where.

## Rule rows (docs/track-rules.md): 106 before, 106 after (0 added, 0 removed)
- **R9** (text unchanged, "Tracks meet end to end at nodes, and trains take only the moves stored there."): Code adds
  `world/reroute.rs` `lay_joins`; Check adds `wasm/conns_tests.rs` `t6726_a_join_stored_without_its_ramp_is_refused`.
  Meeting end to end is the rule; this landing makes the code hold it.
- **R13** (text unchanged): Code cell `world/reroute.rs` `apply_rerouted_inner` becomes `lay_joins`.
- docs/track-and-service.md, the joins paragraph (around "Every joint stores its track-end ids"): the stores happen in
  `lay_joins` (edits and `mend_one`) with the ramp that makes joined rails of two 2+ pieces meet within `LEAD_M`, else
  the edit is refused; `settle_old_joins` keeps only the save's own pairs. "Load preserves one-to-one hand links ...
  diagonal lead" stays true.

## Changes by file and function
- **From the plan check (notes/T-6726-check.md, PASS WITH FIXES):** `net/derive.rs` `Touch::is_empty` destructures `Touch` with no `..`, so it reads the new `joined` field too (empty only when `joined` is empty). In `wasm/mend.rs` `mend_one`, `lay_joins` runs before `laid.sketched.clear()`, and on `Err` it unsketches its own inverse before `unlay_to`, so the not-kept path leaks no sketched track.
- **net.rs** `Touch`: `joined: Vec<[u32; 3]>` (node, end id, end id). `Issue::JoinApart { node }`.
- **net/conns.rs** `set_conns`: push each pair in the new list and not the old into `touch.joined`.
  `settle_old_joins`: step 3's candidates also need `old_set` to hold the pair; its doc line says so.
- **ends.rs**: `end_eases` drops `&& fits(&recs)`. New `Network::apart_join(&self, joined: &[[u32; 3]]) -> Option<u32>`
  beside `rail_gap_at_join`: the first node where a listed pair, both ends still at that node and both pieces of 2+
  tracks, has `rail_gap_at_join` over `LEAD_M`.
- **world/reroute.rs**: new `lay_joins(nodes, laid, watch, note, inv, t, der) -> Result<(), Vec<Issue>>` in the
  accumulator style `close_ops` and `apply_spread_updates` already use; `apply_rerouted_inner` calls it where the two
  blocks were (same `conns_old` gate for the nodes), keeps one `issues` vec (renamed from `spread_issues`) that the
  spread step extends; `end_ops` returns `Result<Vec<Op>, Issue>` (a piece over `fits`: `JoinApart` at its first
  owed end's node); `merge_derived` merges `joined`.
- **world/history.rs** `apply_checked_core` (the renamed fourth field), `sketch_ended`, `recheck_issues` (node list).
- **world/ops.rs** `apply_spread_updates`: covered and stale ramps as in the table.
- **world/load.rs** `store_missing_ends`: keep only `fits` lists. **wasm/mend.rs** `mend_one`.
- **wasm/copy.rs** `named`, **wasm/rebuild.rs** `culprits`: `JoinApart { node }` beside `BranchNoRoom { node }`.
- **app** issues.ts `TEXT` `JoinApart`; i18n messages/en.json and context.json beside `issues.branchNoRoom`.

## Readers (owner first; master e58cf8b3c)
```
set_conns         net/conns.rs:180  world/ops.rs:657  save/decode.rs:592 657  net/conns.rs:774 799 898
Touch             net.rs:1053  net/derive.rs:43 take_touch (Default clears joined)  world/reroute.rs:739 merge_derived
end_ops           world/reroute.rs:406  reroute.rs:120  world/ops.rs:284 397  wasm/mend.rs:253  world/history.rs:468
end_eases         ends.rs:302  reroute.rs:417  world/load.rs:239  tests (calls only): save/tests.rs:1977
                  offset_tests.rs:680 2466 2531 2564 2608  spread_tests.rs:1941 2021 2067 4173
store_joins_ops   world/reroute.rs:36  reroute.rs:109  wasm/mend.rs:247  bench.rs:168  passloop_tests.rs:72
spread_issues     world/reroute.rs:160 258  world/history.rs:1195 1197 1207  reroute.rs:31 (ignored: load)
settle_old_joins  net/conns.rs:783  wasm/saves.rs:258  wasm/copy.rs:168
loop_link_ops     loops.rs:354  loops.rs:559 (load)  wasm/stations.rs:947 (edit)
node-issue lists  wasm/copy.rs:81 named  wasm/rebuild.rs:900 culprits  world/history.rs:395 recheck_issues
```

## What the player will see
Nothing in normal play. An edit that would store a join between multi-track pieces whose rails end apart is refused
with "These tracks wouldn't line up here. Try joining them at another spot" (new string; drafted in the 12-16 ask
a-2026-12-16-26, not yet acknowledged). Expected rare to never: a track already holding 16 bends, or a code path that
pairs track without laying its ends (the full run shows any). Old saves load as before; where an old fan on a save
below level 94 was narrowed onto a pair the save never had, that join is gone and a line over it shows as broken (held
saves count it). No changelog item unless the run shows a refusal a player would meet.

## Not asked for
- Mending old saves' fake hops on load (her 12-16 14:47 answer to T-6618 picked it, option A; the brief and the task
  now say as saved). Mend them, or leave them as saved? I'd leave them: it adds a load step, and T-6668 is cutting those.
- Idea: a reshape of a 2+ piece inside a fan with a piece of another track count keeps today's behaviour (that join is
  not new, so it isn't tested). Worth a follow-up only if a player meets one; I'd not file it.

## Edit time
No whole-world scan. The gap test reads only the pairs the edit stored (a few per edit); `set_conns` already diffs old
and new. No cache skipped; nothing added to loads beyond one `contains` per step-3 candidate.

## Derived state
None. `Touch.joined` lives for one edit, taken with the touch. Ramps are stored `TrackEase` records, as now.

## Production files
```
trainworld/sim/src/track/net.rs#Touch#Issue
trainworld/sim/src/track/net/conns.rs#set_conns#settle_old_joins
trainworld/sim/src/track/ends.rs#end_eases#apart_join
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner#lay_joins#end_ops#merge_derived
trainworld/sim/src/track/world/history.rs#apply_checked_core#sketch_ended#recheck_issues
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/sim/src/track/world/load.rs#store_missing_ends
trainworld/sim/src/track/wasm/mend.rs#mend_one
trainworld/sim/src/track/net/derive.rs#Touch::is_empty
trainworld/sim/src/track/wasm/copy.rs#named
trainworld/sim/src/track/wasm/rebuild.rs#culprits
trainworld/app/src/game/issues.ts#TEXT
```
Other: app/src/i18n/messages/en.json, app/src/i18n/context.json, docs/track-rules.md (R9, R13 cells),
docs/track-and-service.md (joins paragraph), sim/src/track/wasm/conns_tests.rs (the test).

## Tests and done command
- **New, fails on master first:** `t6726_a_join_stored_without_its_ramp_is_refused` (wasm/conns_tests.rs). Copy the
  fixture of `t6150_a_wider_end_meets_a_narrower_one_in_a_fan` there (a joint between two 2+ pieces laid the game's way).
  Then one checked edit, an `Op::Conns` adding a pair whose rails end a track apart, no laid mark (standing for any
  producer that forgets): master accepts it, the tree refuses `JoinApart` and the node's pairs are unchanged. This is
  the invariant's own test, written after the fix. The `fits` and failed-batch paths can't be reached the game's way:
  no test.
- **Run:** `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test --full`; `-- --ignored` for
  t6431_boblovespi_joins_meet, t6518_held_saves_keep_station_pushes, t6580_held_saves_keep_linked_ends;
  `agent_cargo.py wasm`; `node trainworld/checks/held-saves.mjs` (step 3 is on the load path); `npm run check --prefix
  trainworld/app`; `node trainworld/checks/gates.mjs --change fix`. Budget row "Trip figures, sim".
- **Stop rules:** pass count against master's in the same run.
  - A test laid the game's way now refused `JoinApart`: that producer pairs 2+ track without laying its ends. Add the
    laid mark in the producer if it is under about 15 minutes; else stop and report producer, test, node and gap.
  - A test that expects an apart pair accepted, or any other expected-result change: stop and ask.
  - held-saves.mjs shows a line change: if step 3's `old_set` clause causes it, take the clause out and report save,
    line and node (her call); otherwise stop and report. Never re-pin.

## Estimate and builder
Astra (gpt-6.3-astra). Similar: T-6625 (delete, +22/-68) 38 min of Astra, about 90 min to landing; T-6762 (fix in
ends.rs and ops.rs, +123/-52) 43 min, 75 to landing; T-6718 26 min. Code 35, test 10, runs 25: **about 70 min, one
landing.** Ack: file one ("a new refusal on what track can be laid", CLAUDE.md), expected never met in play.

**For the orchestrator:** the task's Goal ("every load reports") is from the older plan. New Goal: "No edit can store
a join between pieces of 2+ tracks whose rails end over 0.5 m apart; old saves keep theirs as saved." T-6618 then closes
as saved, which leaves goal T3 with no holder (`tasks.py check` will list it).

VERDICT: simplest
