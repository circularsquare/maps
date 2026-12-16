# T-6726 plan: no edit or load leaves a join with rails apart

Read-only plan, 12-16, on master 221edc0a8, after her 12-16 direction: "just remove them entirely, have everything
break, and then fix the broken cases... i'm fine with mending these actually for old saves." Revised after Neon's
check (notes/T-6726-check.md): load-invariants.mjs dropped, the dropped-join report moved to `MendOut`, held-saves
trigger, merge order with T-6718 and T-6625, and the rule rows folded (0 added). Absorbs T-6618 (its option A, the load
ease, is now her choice; T-6618 closes with this). Paths under `trainworld/sim/src/track/`. Nothing here was run.

## Simplest model and invariant
**Invariant (R9, reworded): rails of joined pieces of 2+ tracks meet within `LEAD_M` (0.5 m).** A single's lead onto
a wider piece stays drawn on purpose. One owner of the test, new `Network::apart_joins(n)` in net/conns.rs (T-6718
deletes `non_meeting_multi_joins`; this is its body without the "2+ joins at one end" condition and without the
co-located fan-in exemption: the load ease converges those rails onto the one they join, so no exception is left).
Two callers, one per way state enters the network:
- **Edits: `check_node_with` (net/validate.rs).** Not a new check at the end of `apply_rerouted_inner`: every checked
  edit (commit, commit_local, trial, dry_apply, checked sketch) already ends in `TrackWorld::check` -> `validate` on
  `der.nodes`, which holds every end node of a re-derived piece (derive.rs:144), after joins and ramps are stored. It
  refuses only what the edit adds (`same_issue`), rolls back, and keeps previews in step (R36).
- **Loads: one pass at the end of `TrackApi::load`** (`Network::meet_apart_joins`), and in `paste` for old clips.
  Load-time `apply_rerouted` calls (lay_old_loops, lay_old_passing) and `mend_one` run before it, so it covers them.
- Undo and redo replay states that passed. `set_conns` can't hold the check: ramps are stored after joins in one edit.
- I6's non-meeting arm is gone with T-6718; the refusal is what replaces it.

**Silent paths made loud at the source** (the refusal is a backstop, never the normal path):
1. `end_eases` drops a piece's ramps when they don't fit (`fits`, ends.rs:415). It returns `Eases { recs, full }`;
   `full` lists `(piece, node)` it could not store. `end_ops` returns `Result<Vec<Op>, Issue>`, Err
   `Issue::JoinApart { node }` for the first `full`.
2. `if let Ok` on the store_joins and end_ops batches (reroute.rs:110, 121) and world/ops.rs:362: an Err (or end_ops'
   Err) goes into the issues `apply_rerouted_inner` already returns (`spread_issues`, renamed `issues`), which
   `apply_checked_core` refuses and rolls back. Read from code these batches can't fail today (Op::Edge from the live
   piece's own data), so this costs no behaviour. The other `if let Ok` there don't touch joins: unchanged.
3. wasm/mend.rs:251, 257 (`let _ = sketch(...)`): an Err unlays the mend (`unlay_to`, keep false).
4. loops.rs:563 `let _ =` on `loop_link_ops` (load only): `debug_assert!` on Err; its unramped re-pairs are what the
   load pass eases. history.rs:470 `sketch_ended` (a refused preview's ghost) stays silent on purpose.
5. `settle_old_joins` step 3 (conns.rs:884-903) pairs leftovers nearest first at any gap: it keeps only the save's own
   pairs (`old_set`), one per end, nearest first, non-crossing; it never makes a new pair. The load pass eases them.

## Old saves: mend on load (`Network::meet_apart_joins`, ends.rs)
Every node with 2+ ports: `apart_joins(n)`; for each pair, both rail ends as `LaidEnds::tracks`; one
`end_eases(Drawn)` (eases the end with more room first, the other then meets; ramps follow R89: room, or the radius
floor). Store with `set_eases`, touch, derive. Then `apart_joins` again on those nodes: a pair still apart (no target,
or `full`) is dropped (`set_conns`). Returns `(changed nodes, dropped nodes)`. In saves.rs after the `conns_old`
settle block (:265): `broken_by_joins` takes `impl FnOnce(&mut Network) -> Vec<u32>` instead of a `fn` (existing
callers unchanged), the closure keeps the dropped nodes, and load stores them in `self.mend.dropped_joins` (new field
on `MendOut`, wasm/mend.rs:11, beside `stopped_links`). Lines it breaks go to `mend_old_cycles(false, ..)` as settle's
do (crossovers, else stopped). Runs on every load, no save level and no flag: a save from this build has none, so it
is a scan with no writes; 0.5.0.3/0.5.0.4 saves (level 94+) are covered.

## Which player edits get refused, and the text
From code no edit path on master is known to leave one (fake-hops note). Candidates the refusal would catch:
- a track already holding 16 stored bends (`MAX_RECS`) with none at the end being eased: rare, long merged pieces;
- an edit joining existing 2+ track without marking it laid (rebuild.rs `keep_rebuild_conns` :617, oneway.rs:353,
  crossovers split halves, links.rs:1339): meet by construction today;
- a station push on a joint that met within 0.5 m but not 1 mm (`meeting_pairs` uses `MEET_M`, ends.rs:120);
- **after T-6718:** Add a track beside a single that fans onto a double keeps both of the old track's joins, and one
  of them is then a track apart. This one is common and is a conflict between her two rules: see Ask below.
How often otherwise: expected never; landing 1's full run counts them. New string, `issues.joinApart`
(Rust `Issue::JoinApart`, app/src/game/issues.ts): "These tracks wouldn't line up here. Try joining them at another spot"

**Settled (her 12-16, a-2026-12-16-26):** no conflict: "adding a track shoudl change no other track's joins ... adding a
track should justadd another track beside. there should be no fake hops added." So Add a track beside a single that
fans onto a double keeps the old track's joins exactly and gives the new track only joins it lines up with. First check
with the real geometry whether the old fan join really ends up a track apart (the plan's claim above was not drawn): if
it does not, nothing to do; if some layout truly can't keep both rules, stop and report that layout with a screenshot.

## "Have everything break, then fix": how the builder sorts failures
Run, in the tree, with both halves in: `agent_cargo.py test --full`; the ignored real-save tests under Tests;
`checks/held-saves.mjs`. For each failure write one row to notes/T-6726-failures.md: test or save, node, pieces and
counts, gap, and the cause from this list:
- **A. A game-laid edit now refused (`JoinApart`).** Cause is one of the candidates above: fix in landing 1 if under
  about 20 min each (widen `meeting_pairs` to `LEAD_M`; add `Op::Laid` where an edit joins 2+ track unmarked; the
  T-6718 fan per her answer). Bigger: stop and report; the orchestrator files a task that lands first. Never loosen.
- **B. Fixture built by hand** (`Op::Conns` or rails placed directly): change its setup to lay track the game's way.
- **C. A held save still has an apart join after load**: bug in the pass, fix in landing 1.
- **D. A held save's line stops or reroutes** (a dropped join): expected only where no ease fits; report save, line,
  node, gap. An accepted route change is pinned in held-saves with its reason, after the orchestrator's OK.
- **E. A test expecting old behaviour** (step 3 pairing across a gap; "existing lead gaps stay open"; a co-located
  fan-in kept apart): an expected-result change: stop and report with what it expected and got.
Nothing lands with a failure.

## Rule rows (docs/track-rules.md): 108 rows before, 108 after (0 added, 0 removed)
- **R9, reworded** (29 words; the branch example goes, R69 and R84 cover branches).
  Old: "Tracks meet end to end at nodes (or blueprint nodes), and a train may take only the moves stored at a node,
  such as either track at a branch."
  New (orch 10, 12-16, pending her OK in a-2026-12-16-28; she found the 0.5 m clause obvious): "Tracks meet end to
  end at nodes, and trains take only the moves stored there." Meeting end to end already rules out a fake hop; the
  0.5 m tolerance (`LEAD_M`) goes in docs/track-and-service.md, not the rule.
  Code adds `net/conns.rs` `apart_joins`, `net/validate.rs` `check_node_with`, `ends.rs` `end_eases`. Check adds
  `wasm/offset_tests.rs` `t6726_full_ramps_refuse`. R9, not R13: R13 is at 28 words and needs the "2+ track pieces"
  condition too (singles' leads are drawn on purpose), which can't fit; R9 already owns "meet end to end" and `leads_at`.
- **R13, Code cell only, text unchanged:** "Crossovers are deletable pieces, joins are stored at laying and survive track
  additions and deletions, and new tracks fan onto a lone loose end beside a through track." Code drops
  `non_meeting_multi_joins` (T-6718 does this; if T-6726 lands first, it does).
- **D6, Code and Check cells only, text unchanged:** "Loaded lines without crossover space on built track turn at the
  last stop without added delay under an alert, and each new update retries stopped lines and legacy turns once."
  Code adds `ends.rs` `meet_apart_joins` (the joins it drops send lines to D6's mend). Check adds `wasm/mend_tests.rs`
  `t6618_old_saves_draw_no_diagonal_links`.
- The load ease itself is written where the other load conversions are, docs/track-and-service.md (no row): line
  1180-1181 "Load preserves one-to-one hand links, including crossover hosts, even when the rails need a diagonal
  lead." -> "Load keeps one-to-one hand links, crossover hosts included; where joined rails of two pieces of 2+ tracks
  end over `LEAD_M` apart, one end is eased onto the other once, or the join is dropped where no ease fits
  (`meet_apart_joins`)." And the `non_meeting_multi_joins` clause (1188-1190, if T-6718 left any) -> "between two 2+
  pieces no join's rails end over `LEAD_M` apart (`apart_joins`; an edit leaving one is refused, R9)."

## Changes by file and function
- **net/conns.rs**: new `apart_joins`; `settle_old_joins` step 3 from `old_set` only (`co_located_fan_in` stays for
  its step 1).
- **net.rs** `Issue::JoinApart { node }`. Node-issue lists: wasm/copy.rs `named` :88, wasm/rebuild.rs `culprits` :894,
  world/history.rs `recheck_issues` :401 (three existing hand copies; named for the code health review).
- **net/validate.rs** `check_node_with`: `JoinApart` when `apart_joins(n)` is non-empty.
- **ends.rs**: `end_eases` -> `Eases { recs, full }`; new `meet_apart_joins`.
- **world/reroute.rs** `apply_rerouted_inner` (the two batches, issues channel), `end_ops` (Result).
- **world/history.rs** `apply_checked_core` (renamed field), `sketch_ended` (`.unwrap_or_default()` on end_ops).
- **world/ops.rs** `apply_spread_updates` :360-366: end_ops Err or batch Err pushed to `spread_issues`.
- **world/load.rs** `store_missing_ends` :221: `.recs`. **wasm/mend.rs** `MendOut.dropped_joins`, `mend_one`.
  **loops.rs** `lay_old_loops`.
- **wasm/saves.rs** `load` (the pass), `broken_by_joins` (closure), getters `load_dropped_joins()` and `apart_joins()`
  (whole-network list, for checks only). **wasm/copy.rs** `paste`: `meet_apart_joins` after the `conns_old` block.
  **wasm.rs**: nothing (`issue_kind`'s default arm gives "JoinApart").
- **app**: issues.ts `JoinApart`; i18n en.json and context.json as the last issue string added (grep
  `issues.branchNoRoom`).
- **checks/held-saves.mjs**: `extract` fails a save with any `apart_joins()` node after load and prints
  `load_dropped_joins()`; `loadName` (:17) gains `meet_apart_joins|apart_joins`, since ends.rs and net/conns.rs are
  outside `loadPath` (:16).

## Readers (owner first; line numbers on master, before T-6718)
```
non_meeting_multi_joins  conns.rs:563 (T-6718 deletes it and turns its test asserts into off_track_pairs)
co_located_fan_in        conns.rs:553  settle_old_joins :858 (stays)
end_eases   ends.rs:302  reroute.rs:416  world/load.rs:221  save/tests.rs:1977  offset_tests.rs:680 2354 2419 2452 2501
            spread_tests.rs:1812 1892 1938 4044  (tests: `.recs`, no expectation change)
end_ops     reroute.rs:405  reroute.rs:119  world/ops.rs:360  wasm/mend.rs:255  world/history.rs:468
settle_old_joins  conns.rs:798  wasm/saves.rs:258  wasm/copy.rs:168
broken_by_joins   wasm/saves.rs:121 (owner)  :215 :258
spread_issues (4th field)  reroute.rs:49 257  history.rs:1195 1198  reroute.rs:31 (ignored, load)
check_node_with  validate.rs:160 167 197    Issue node lists  copy.rs:88  rebuild.rs:894  history.rs:401
MendOut     wasm/mend.rs:11 (owner)  wasm/saves.rs:182 (reset per load)
```

## Deletes
`settle_old_joins` step 3's new pairs; the co-located fan-in exemption from the edit and load test; the "existing lead
gaps stay open" comment (ends.rs:125); T-6618's plan (`meet_old_leads`, `leads_old`, `MEETING_JOINS_LEVEL`) is not
built: the unconditional pass replaces it. `stale_ends` stays.

## What the player will see
- Edits: a refusal, "These tracks wouldn't line up here. Try joining them at another spot", where an edit would leave
  joined multi-track pieces with rails apart. Rare to never, apart from the T-6718 fan, which her answer settles.
- Old saves: a thin diagonal link between two double or quad pieces becomes a short bend near the joint, on the end
  with more room (4 places in her held saves: Helsinki days 95 and 97, boblovespi's New York days 506 and 511; lines
  36, 23, 91 and 1 run along it). Where no bend fits, the join goes: tracks end there, and a line over it gets
  crossovers laid on load or shows as broken (D6). Changelog: one item, track, `--fix`.
- A big design by CLAUDE.md's test (a new refusal on what track can be laid): file the ack.

## Edit time and derived state
Edit: one `apart_joins` per node in `der.nodes`, already validated per node: a few pairs, no whole-world scan. Load:
one scan of nodes with 2+ ports, `end_eases` on the few found (about 4 per held save), a derive of those pieces.
**Derived state: none.** Ramps are stored `TrackEase` records, saved; `MendOut.dropped_joins` is the last load's report.

## Production files
```
trainworld/sim/src/track/net/conns.rs#apart_joins#settle_old_joins
trainworld/sim/src/track/net.rs#Issue
trainworld/sim/src/track/net/validate.rs#check_node_with
trainworld/sim/src/track/ends.rs#end_eases#meet_apart_joins
trainworld/sim/src/track/world/reroute.rs#apply_rerouted_inner#end_ops
trainworld/sim/src/track/world/history.rs#apply_checked_core#sketch_ended#recheck_issues
trainworld/sim/src/track/world/ops.rs#apply_spread_updates
trainworld/sim/src/track/world/load.rs#store_missing_ends
trainworld/sim/src/track/wasm/mend.rs#MendOut#mend_one
trainworld/sim/src/track/loops.rs#lay_old_loops
trainworld/sim/src/track/wasm/saves.rs#load#broken_by_joins
trainworld/sim/src/track/wasm/copy.rs#paste#named
trainworld/sim/src/track/wasm/rebuild.rs#culprits
trainworld/app/src/game/issues.ts#TEXT
```
Other: i18n en.json and context.json, checks/held-saves.mjs (`extract`, `loadName`), docs/track-rules.md,
docs/track-and-service.md, the test files below.

## Tests
- **New, fail on master first:** `t6618_old_saves_draw_no_diagonal_links` (wasm/mend_tests.rs, ignored, `--save`,
  Helsinki 95 and 97, boblovespi 511): no `apart_joins` node and no lead between two 2+ pieces after load; 12 on
  master. `t6726_full_ramps_refuse` (wasm/offset_tests.rs): a track holding `MAX_RECS` ramps, a double drawn onto its
  end; master accepts with a diagonal, the tree refuses `JoinApart`. Built the game's way (joined pieces) if that works
  in 2 tries, else `end_eases` reports `full` directly (a unit test, said so). The `if let Ok` batches and
  `loop_link_ops` can't be made to fail the game's way: no test.
- **Expected changes:** `t6518_held_saves_keep_station_pushes`' eases assert (wasm/mend_tests.rs:914) skips ends whose
  joined rails now meet and were over `LEAD_M` apart as saved. Any test asserting step 3's cross-gap pairing or a kept
  co-located fan-in (none found by grep; class E if one shows up).
- **Calls only:** the 13 test `end_eases` sites.
- **Run:** `agent_cargo.py test --full`; `-- --ignored` for t6618 (3 saves), t6518, t6580_held_saves_keep_linked_ends,
  t6431_boblovespi_joins_meet, t6098_bastioni_last_stop_round_trips, t6111_her_day105_crossover_nodes,
  t6551_her_berlin_save_node1; `agent_cargo.py wasm`; held-saves.mjs (0 failures, 0 apart joins); `npm run check`;
  `gates.mjs --change fix`. Budget row "Loading, memory": ask for 1 perf_bench NYC run (the load pass).

## Order with other plans
- **T-6718 first** (in flight: deletes `non_meeting_multi_joins`, makes a kept single's fan valid at a plain joint).
  T-6726 then adds `apart_joins` fresh and meets the fan conflict above; her answer goes in before the builder starts.
- **T-6625** (not running) removes `EndFrame` from `end_eases`/`end_ops` and tightens t6518's `repaired` stage
  (mend_tests.rs:928): whichever lands second rebases those signatures and t6518 in one call.
- **T-6603 and T-6617** (load path; T-6617 lays Polska's passing tracks on load) first, so held-saves sees their load.

## Estimate and builder
Astra (gpt-6.3-astra). Similar: T-6580 31 min, T-6611 54, T-6604 82. Check and issue 15, loud sources 20, load pass
and settle 20, held-saves 10, tests 15, runs 20: **about 100 min, plus fixes from the failure list**. Her direction puts
the check and the mend in one breaking run, so one landing in two runs of the same builder: run 1 builds and writes
notes/T-6726-failures.md (about 80 min, stops there if anything is class A-big, D or E); run 2, resumed, fixes A-small,
B, C (about 20-40 min).

VERDICT: simplest (the edit check sits in the existing validate refusal, not a new end-of-edit check)
