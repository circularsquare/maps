# T-5583 audit check (Neon's t5583-audit.md, 5 FAIL/NOTE items)

Base: the tree's HEAD is 8934ffe40 = merge-base with master. Master has since moved on (T-5585, T-5561, T-5576), so
`git diff master` also shows master's later CSS/tools/notes changes reversed. The tree's own change is `git diff HEAD`.

## 1. flip_b skips by-track node stations (ops.rs:852): real, pre-existing on master
- `let flip_b = n.is_station(b_node) && !n.by_track(b_node) && {...}`. The exclusion was copied from run2-parked-sim.patch:674.
- By-track runs still compare sides: invariants.rs:216 `side == Some(s.side) && (s.place.is_none() || !self.by_track(arr) || place() == s.place)`.
- Flipping the side is not enough there. `axis_swap` (stations.rs:532) maps a `PlatformAt::Slot(s)` through
  `as_is = (p.side[k] == 1) == (p.end[k] & 1 == 0)`, so when the axis flips, each Slot platform names the mirrored track.
  The run's `place` (the key) still matches the record, but the record now stands on another track. The patch skipped
  this case and did not fix it. On master no split remaps anything, so the by-track case is broken there too.
- Player shape: a station at a node whose platforms name their tracks, and a split (a junction drawn off, a crossover)
  on the lowest-numbered piece arriving at its b end, so that the lowest end becomes a higher id from the other direction.
- Fix (separate bug): one rule, "a split that flips a station node's axis mirrors everything stored in that axis".
  Swap the runs' sides as now, and also turn each `PlatformAt::Slot(s)` into `count-1-s` (`axis_swap` before/after) in
  the same Op batch. The `!by_track` guard then goes.

## 2. stale node_ports.side within an Op::Batch (ops.rs:855): real read of stale data; no wrong case found by hand
- net.rs `Ports::add`/`remove` shift `end` but not `side`/`rank`, and derive runs once after the whole op
  (history.rs:1053), so a second Split in a batch (crossovers.rs:792, links.rs:1117, rebuild.rs) reads underived sides.
- Ends stay sorted, so the min after renaming is index 0, or index 1 when `old` sits at index 0. The stale `side[0]` stays 1
  (= the lowest end's side in any derived frame). By hand, the 2-split crossover batch on 2- and 3-port station nodes
  still gives the right answer, recycled ids (`lowest_free`) included.
  A wrong case needs several b ends at one station node renamed in one batch with index shifts (≥3 ports).
- Would settle it: a sim test laying a crossover (`plan_crossover`) next to a 3-port junction station, with recycled
  edge ids, checking `stops_off_path` afterwards.
- Fix (separate, low priority): `Ports::add`/`remove` move `side`/`rank` with `end`, and the test compares relatively
  (`p.side[k_new] != p.side[k_old]`), not against 0.

## 3. `changed` short-circuit (impact.rs:263): real; residual of a master bug, but the rule this change states
- `if changed || why != Why::Kept || !net.stops_off_path(l) { ... continue; }`: `stops_off_path` reads the stored
  runs, not the settled `d.runs`. settle_auto (runs.rs:487) leaves an Auto stop with no `stop_point` untouched. So if any
  other stop settles (`changed`), the off-path stop is saved as it is. On master the Kept arm always `continue`d.
- Player shape: one edit that drops stop B's platform on the line's track and also renumbers or moves stop A's settled
  side/place on the same line, e.g. a track-count change on a piece through two of its stations.
- Fix (here): decide on the settled runs. Factor the I2 loop of `line_breaks` into `runs_off_path(runs, paths)`, and use
  `why != Why::Kept || !net.runs_off_path(&d.runs, [&d.path, &bp])`, dropping `changed` from the test.

## 4. Pinned/Exact off path; dropped Op::Back; old-save I2 lines rerouted: partly real
- (a) Real, introduced here. On fall-through the `else if back != net.line_back[l] { Op::Back }` is skipped. If
  `route_cycle` then fails, `else { continue }` (impact.rs ~284) emits nothing. `back` differs only for an `unkept` line
  (line_back None, `back_to_keep` Some), so the kept return is not restored. On master the Kept arm always pushed it.
  Fix (here): push the kept `Op::Back` whenever `!changed`, before deciding to reroute. A later Op::Line/Op::Back from
  the reroute overrides it.
- (b) Real behaviour change, beyond what the notes claim ("an Auto stop whose platform went"). `stops_off_path` is
  any I2 break (pinned, first-stop side, exact). `cycle_lenient` itself is closed at load (mend.rs:63). But T-5533
  (migrate_runs.rs:179) deliberately keeps exact old-save lines with stops off path, and any edit that touches one now
  marks it Kept, so it reroutes. Its exact path is replaced by route_cycle's, with a Rerouted row.
  Player shape: load an old save with such an exact line, then edit a track or station on it.
  Here: either narrow the trigger to non-exact lines, or state in the notes that every I2 break on a touched line
  reroutes. A rule question for Anita.
- "Why::Edited skips fallback": not changed (`why != Kept` continues, as on master).

## 5. "unclaimed" I3 piece_shape / I4 world key: wrong as "unclaimed"
- Both are in T-5583.md's Rule section. `ON` is a runtime cell set by wasm/invariants.rs:12 (8800/dev), so they run
  there, but only change which I3/I4 breaks get noted, never game state. T-5583.md's "every hook is a no-op" holds for
  `cargo test` only. It should say so.

## Why the tests missed 1/3/4
No test was added for flip_b or the Kept repair (invariants_tests.rs adds only hooks). The hooks that would assert
I2 after each edit are off (`ON` false in tests until T-5490 Stage B), so the full suite passing says nothing about
I2 holding. With no I2 assert running, none of the shapes above (by-track flip, a 2-stop settle, unkept + no route,
T-5533 exact) is exercised.

## Overlap with widen-end-shapes
Not checked: `git -C .../widen-end-shapes diff --stat master` and `git worktree list` were denied by permissions.
This tree's production sim files: world/ops.rs, world/impact.rs, world/history.rs, world/load.rs, world.rs,
invariants.rs, bench.rs.
