# T-5667 design round: one stored loop kind, then the writer (read-only, 2026-12-08)
Master efd89c4a2 (T-5662 landed after tree t5667's base 773ece2ed). Tree read by git diff only; nothing built or run. Advisor not called.
## 1. The model
**Master today:** `LineData::balloon: bool` (net.rs:607), stored as `Network::line_balloon: Vec<bool>` (net.rs:1277) by `set_line`
(edit.rs:436, closed rail lists only), saved as the `LBL1` list (encode.rs:1245, decode.rs:1276, BALLOON_LEVEL 78); readers
use `stops_loop_kind(stops, balloon)` (net.rs:1507). In flight the bool means three things: the stored kind, "not labelled
yet" (`commit_line` clears it, platforms.rs:559-564; `label_new_loop` sets it, lines.rs:28) and `turn_end`'s hint (lines.rs:834).
**The tree** kept the bool and worked out "is the stored kind settled" from geometry (`keeps_loop`: live pieces, closing lap):
derived state repaired after edits, wrong after a cut (a ring searched in Either and relabelled a balloon, rereview finding 4).
**Rule:** a closed rail line's loop kind is set once, by the player's act (`turn_end`, `branch_end`) or by the first lap 0 that
closes (`cycle_gap` None); nothing else changes it while its first stop stays. Moving the first stop unsets it.
**Simplest model: the reviewer's.** Store `LoopKind` (the existing enum, net.rs:1497) for the bool; on a closed list None means
"not set yet". Two values can't hold that state, and it is real beyond one function: (a) within one edit, between the sketched
line op and `write_cycle_runs` after `lay_line` (turns.rs:337), where old and new stops are already equal; (b) across a save when
no lap closes yet (path empty, or turnbacks off and a stop-to-stop lap). Telling a fresh close from the stops alone (my first
candidate) fails both, so nothing simpler. Refinement: readers keep `line_balloon(l)` (validate.rs:613, now `kind == Balloon`)
and `stops_loop_kind`, so an unset loop runs as a circle, as master's `false` does, and no reader changes meaning.

## 2. Owner, writers, readers after the change (master lines)
- **Owner:** `Network::line_kind: Vec<LoopKind>` (renames line_balloon), written by `set_line` only (edit.rs:436: the kind for a
  closed rail list, else None; :477), plus store.rs:520 push, decode (LBL1 :1281, new block) and the old-save fill derive.rs:286-294.
- **In-flight writers:** `commit_line` platforms.rs:559-564 (None when the first stop moves; the "opens" half goes, an open list
  already reads back None, store.rs:637); `turn_end` lines.rs:834; `branch_end` edit.rs:383; `apply_runs` cycle.rs:118 (fills
  only while None, only from a closing lap 0); constructors (lines.rs:44, bench.rs:213, bus.rs, ferry.rs, decode.rs, realsave.rs).
- **Readers:** `CycleInput::of` cycle.rs:55/112 (Balloon, Circle, Either for None). Via `line_balloon`/`d.balloon()`, one token
  each: invariants.rs:145/193, validate.rs:416/463/621/693, paths.rs:291 (+ `runs_once` :479 in B), perdir.rs:1053, platgoal.rs:567,
  build.rs:339, route_search.rs:285/330/401/776, polylines.rs:323, impact.rs:74/278, passing.rs:449, onetrack.rs:261,
  lines.rs:147, platforms.rs:768-830, edit.rs:310, encode.rs:1246.

## 3. Save format
Changes. LBL1 keeps its meaning. New trailing block (say `LKU1`: closed rail lines with kind not set, count then line index,
as LBL1) and `sim/save-levels/T-5667.level` (next free level, 79 unless taken). Decode: closed rail list Circle, LBL1 Balloon,
LKU1 None. Old saves: below 78 fill from `lap_kind` as now; 78 to the new level load as now (no LKU1, nothing unset); no new
load pass. Without the block an unset loop comes back from a save as a circle and stops searching Either: a quiet divergence.

## 4. Tree t5667: keep, drop, add (tree lines)
- **Keep:** `runs_gap`; `partway_reversals`, `open_end_turns`, `runs_partway_reversals` and `lap_price` on them; `route`'s L5 search;
  `write_on_track`; per-kind `runs_join`, `line_turns`, `terminal_alt_ends`, `write_cycle_runs`, `runs_once`; every edit path
  through the writer; `route_on_track`'s `fits`; the four deletes; the switched-on tests, `teardrop_tail` case, D3/E10/E12.
- **Drop:** `keeps_loop` (validate.rs:691-705) and its calls (cycle.rs:58, :149, platforms.rs:536); `of`'s mode ladder (a match);
  `of`'s `no_partway` block (cycle.rs:66-84) becomes "kind set and `partway_reversals(r0, d.path, kind)` == 0", no second branch;
  `apply_runs`' relabel and lap-1 clear (cycle.rs:149-156) become the fill; the `on_track` wrapper (cycle.rs:203-211): one
  writer, load.rs:609 and saves.rs:76 call it (T-5662 has landed).
- **Add (B):** a balloon stores no lap 1: `set_line` drops `back` and `runs[1]` for a Balloon (edit.rs:395), and T-5662's load
  fill skips balloons (perdir.rs:1123-1124), the only other `line_back` writer besides decode.
- **Left, to file:** `branch_end` (edit.rs:303-321, :373-384) still relabels at store time. B also fixes rereview findings 2, 7.

## 5. Net production lines
Tree +79 (225/146). B drops about 50 (keeps_loop 16, no_partway 14, mode 4, apply_runs 7, on_track 9), adds about 5: about
+35. A about +25 (save block 16, getter 4, type and fill 5). Total about +60. The plan's -40 counted its four deletes (about
45 lines) but not its own additions (one reversal count, L5 search, per-kind run ends, runs_gap): never reachable. Cap A at
+30, B at +40; each report says why.

## 6. Split: two landings, A then B
- **A (about 45 min), the stored kind:** field and vec to `LoopKind`, getter, `set_line`, LKU1 encode/decode, T-5667.level,
  `commit_line` None on a first-stop move only, `label_new_loop` fills only while None, `of` searches Either for None. Master
  keeps working: same kinds as today, except fresh closes that fall past `route_simple` now search Either (wanted). Tests: a
  save round trip with an unset loop; a cut ring keeps Circle. Save checks run.
- **B (about 75 min), the writer:** tree t5667 rebased on A and T-5662, section 4 applied. One landing: about 120 min.
