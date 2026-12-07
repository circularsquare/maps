# T-5600 design: a station's direction that piece numbering cannot turn

## The problem in plain words

A station on a node names its two sides (A and B) and counts its platform slots from the left looking along one
direction, its axis. Today that axis is the outward heading of the node's lowest-numbered track end
(`net/derive.rs` `derive_node`, `out_th[0]`). Splitting, adding, deleting or recycling a piece renumbers ends, so the
lowest end can switch to the other side and the whole station turns around. Stored things that name sides and slots
then point at the wrong tracks: `PlatformAt::Slot` and each `RunStop`'s `side` and `place`. T-5591 mirrors these after
a single `Op::Split` (`world/ops.rs` 848-860, 876-885, 910, 921-926). The audit found four other paths that don't
(multi-split batches with stale `Ports::side`, `unjoin_near_after`, `Op::DeleteEdge`, a raw `Op::Edge` with a lower id),
and every new edit path would need its own mirror. The fix is to make the axis something no renumbering can change.

Rule to hold: **a station's axis, sides and slots depend only on where its tracks run, never on edge ids.**

## Option A: a fixed compass rule (recommended)

The axis is the end heading or its reverse, whichever points east (north for a track running exactly north-south).
That is the rule `one_for_travel` already uses for platform faces (`FACE_LEFT`) and a legacy station's `one`. It
becomes one shared rule for all three.
- Data: none new. No fields change on Network, Tracks/TrackRec, LineSvc or Cycle. `node_heading` and `Ports::side`
  stay derived. Only the rule that derives them changes.
- Save: old saves load. A one-time load step (decode, behind a save-level bump) mirrors `Slot`s and run sides and
  places at stations whose old axis pointed west, using the same mapping as T-5591's `mirror`. New saves need no step.
- Files: about 5 (derive.rs, ops.rs, net/stations.rs, save/decode.rs, plus one test that splits, deletes and
  recycles ends under a pinned stop and expects nothing to move).
- Deletes: all of T-5591's mirror in ops.rs (`flip_b`, `b_slots`, `mirror`, `flips_here`, about 40 lines).
  `axis_along_heading` is then always true, so it goes, and `one_for_side`, `one_side` and `station_one`'s branch
  simplify (9 call sites). The four audit paths need no code: they stop being bugs.
- Risk: any rule with no stored state has a turning point, and here it is due north-south. A station whose own track
  is reshaped across exactly north-south (a bend-point drag, a node drag or the move tool) still turns around. Track
  drawing has no angle snapping, so this needs a real reshape through that exact bearing, which is much rarer than
  today's renumbering flips. Platform faces already behave this way. If it matters, the reshape tools can mirror
  there: one place, versus every edit that renumbers ends today.
- T-5592 (stale `side` after `Ports::add`/`remove`): its only reader in the middle of a batch is the mirror, which this
  deletes. Also shift `side` and `rank` along with `end` in `add`/`remove` (3 lines, `track/net.rs` 115-132), so no
  later reader in the middle of a batch can hit it.

## Option B: store the axis bearing with the station's platforms

`PlatformsAt` gains `axis: Option<f32>`, the bearing set when the first `Slot` platform is placed. `derive_node` takes
whichever of the end heading and its reverse lies within 90 degrees of the stored bearing.
- Data: a new stored field inside `StationData::at`, not a Network field itself. `Op::Station` already carries it, so
  undo is exact.
- Save: a new optional value written beside `at` (save-level bump). An old save without it fills it from today's
  lowest-end rule, so nothing moves on load.
- Files: about 8 (net.rs, derive.rs, stations.rs, encode/decode, ops.rs, and the 15 places outside tests that build
  `PlatformsAt(...)`, in 19 files counting tests).
- Deletes: the same mirror code as A, but `axis_along_heading` stays, so less goes.
- Risk: no flip from any edit, rotation included. But it adds stored state that every path creating or merging
  station platforms must set, and getting that wrong is a new bug class. Two axis rules live on: the stored one for
  slots and the compass one for faces.

## Option C: key the axis to a stable track

Store the key and direction of the track that defines side B. It is rejected: deleting that track needs a fallback
rule, and the fallback brings the per-edit mirror back.

## Recommendation

A. It is the simplest rule, adds no state, and deletes the most (the T-5591 mirror and the heading-versus-axis
conversion). Stations then share platform faces' axis, which removes a second copy of the rule. Its one leftover case,
a reshape across exact north-south, is narrow, and faces already accept it. Choose B only if Anita wants zero flips
under reshapes too.

## Code places for A
- `net/derive.rs` 322: `let h = if one_for_travel(out_th[0]) == 1 { out_th[0] } else { out_th[0] + PI };`.
  The side test at 330 and rank order at 340 stay as they are.
- `world/ops.rs` 848-860, 876-885, 910, 916-926: delete. Then simplify the line loop's `flips_here` guard.
- `net/stations.rs` 698-711: drop `axis_along_heading`, and `one_for_side(n, side)` becomes `if side == 0 { 1 } else { 2 }`.
  Callers at 216, 707 and in `wasm/` follow.
- `save/decode.rs`: below the new level, run one pass after the network is built and derived. For each by-track
  station whose lowest-end heading fails `one_for_travel`, mirror `Slot`s and runs as `ops.rs` 860 and 921-925 do.
- `track/net.rs` `Ports::add`/`remove`: move `side` and `rank` along with `end`.
