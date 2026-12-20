**T-7175 review: the + lays track along the platform box, Shift-click keeps the old add**

The model is the simplest one that works: it reuses the cut-and-lay path Passing tracks already uses (`station_add_ops`). One piece is on the edge: the `ring_split` reversal at `addtrack.rs:565-576` reorders parts that come out of the span list. It is small and only touches loops, so I'm not asking for it to be redone.

I found two real bugs and one fallback that doesn't match the delete path.

### Findings

**1. Important: a short window on the next piece spreads over that whole piece.** `trainworld/sim/src/track/addtrack.rs:489-499` and `:539-540`.
- A hop is a piece past a plain joint that the platform runs onto. The walk adds one whenever the joint is nearer the station's middle than `platform_clear`, which is half the platform plus 1 m (`stations.rs:1061`, `:1301`). That hop's window is `(0, out - covered)`.
- `merge_windows`/`snap_window` (`loops.rs:293`) only move `a` toward 0 and `b` toward the piece's far end. A `b` less than 7 m from the piece's start is left where it is.
- Example: a 200 m anchor with a plain joint 100.5 m from its middle. `check_anchor` allows this, since the walk continues across the joint.
  - The hop window is (0, 3.5).
  - `split_plan(e, 3.5)` refuses, because it is under `SPLIT_ROOM` of 5 m (`paths.rs:575`).
  - So `b` becomes `len`, and the new track runs along the whole next piece, possibly to the next junction. That is the behaviour she asked to stop.
- Any joint from about 1 m before to 1 m past a platform end does this. A joint 1-3 m inside the platform instead cuts a 5-7 m sliver piece, which goes against the plan's "a cut within `CUT_ROOM_M` of a piece end goes to that end". The same applies mirrored for hops entered at their b end.
- Fix, within the plan: move a cut within `CUT_ROOM_M` of either end to the nearer end.
  - Drop a window that shrinks to nothing; don't push it as an empty window. `station_add_ops:571` treats "no parts" as the whole piece.
  - No test covers a hop that starts away from the middle. `t7175_node_station_box_joins_its_halves` is really an anchor sitting on the joint (covered = 0), per `notes/T-7175.md`, so it is also misnamed.

**2. Important (check 5): every preview scans the whole world twice and leaves lines marked changed.**
- `station_add_ops` (`addtrack.rs:582-603`) makes its temporary split, and undoes it, with `apply_and_derive`. That is the full derive with notes on.
- That derive's `back_watch` runs the whole-world `any_one_way` scan (`derive.rs:69-76`, `paths.rs:343-364`): every edge, every node, and every line's return path.
- `preview_add_platform_track` (`wasm/crossings.rs:115-133`) goes through this for both + buttons on every panel open and every world version.
- It also calls `svc.note_changed` on the piece's lines (`world/history.rs:1724-1729`). Lines are marked changed by a hover alone, so the next state read reads them again.
- Before this change `station_add_ops` was only reached from edits.
- Fix: make the temporary split with `w.sketch` / `w.unsketch`, as `passing_plan` does (`wasm/upgrades.rs:285`, `:305`), or with `apply_and_derive_trial`. Passing-tracks edits would get faster too.

**3. PLAN CHANGE: a cut `split_plan` refuses (on a ramp) goes straight out to the piece end.** `addtrack.rs:539-540`.
- The delete path's `adjust_cut` (`wasm/links.rs:1539-1557`) first tries 1, 2 and 2.5 m either side and keeps a stub of about 4 m.
- So with a box end on a slope, the + lays track to the piece end, which can be the whole segment, while delete trims to about 4 m.
- Her 12-19 call was that the end should be "whatever happens if u remove the track past the station". The 4 m value matches, but the cut placement doesn't.
- Suggested fix: one shared cut chooser (`adjust_cut`) for both, falling back to the piece end only when no nudge splits. This changes a fallback the plan specifies, hence PLAN CHANGE.

**4. Nit: refusals copied, not invented.** `addtrack.rs:531` copies `segment_ops`' `MAX_TRACKS` and busway refusals (`crossings.rs:452-458`). `MAX_TRACKS` is also already enforced by `add_tracks_on` (`addtrack.rs:102`). Worth naming for the one-copy rule.

**5. Nit: the box length is written three ways.**
- `platform_windows` uses `platform_reach + STATION_TRIM_MARGIN_M`.
- `links.rs:1417` and `:1450` use `platform_len / 2 + STATION_TRIM_MARGIN_M` for anchors.
- They give the same number today (`stations.rs:1065-1074`). A single `Network::station_box_reach(n)` would keep check 1 true by construction.

**6. Minor: Shift-click is blocked whenever the box preview refuses.** `PlatformPicture.tsx:113-118`: `disabled={!a.ok}` uses the box preview. If the temporary split refuses, the old whole-segment add can't be reached either.

**7. Test gaps:**
- No undo test. The undo mechanism is the one passing tracks already use, and their undo has tests.
- No preview-equals-edit check on a real two-port node station.

### By check

1. One copy of the box length: PASS. `STATION_TRIM_MARGIN_M` has one home, and the values match the delete path. Findings 3 and 5 are about the cut and the formula, not the constant.
2. `platform_windows`: FAIL, because of finding 1.
   - The refusal list matches `segment_ops`, so nothing is invented.
   - The side is right: the picture's piece (`platpic.rs:388-397`: `slot_place`, else the first port) is the piece the sim takes as its reference.
   - Each hop's `flip` and the node case's `w0 == w1` feed `left != rev` correctly.
3. Price and preview: PASS.
   - Both go through `platform_track_plan`; the preview uses `trial`, the edit uses `run`.
   - The fresh ids are released after the preview and after a refused edit.
   - The test asserts that the preview price equals the edit's cost.
4. T-7118: PASS, no conflict on rebase or in behaviour.
   - No shared code: T-7118 changes `lay_joins`, `conns.rs` and `invariants.rs`. In docs, its R9/R90 rows are separate hunks from the new R107 row, and the "Add a track" paragraph is unchanged in t7118.
   - The new outer ends are listed in `LaidEnds.tracks` (`addtrack.rs:742-751`), so T-7118's same-edit skip (t7118 `reroute.rs:102-106`) leaves them loose.
   - Later, `meet_pairs` only pairs unpaired multi-track rails within 0.5 m, and there are none at a fresh cut.
   - The new track's ends inside the box are Auto, not loose. If `store_joins` ever misses one, T-7118 pairs it, which is what we want.
5. Edit time: FAIL, because of finding 2.
6. Shift-click: PASS. It sends exactly the old `{op: "addTrack", edges: [piece], side}`, and `clockEdits.ts:258` sends that to `add_track`.

VERDICT: FAIL. Hop windows under 7 m spread over the whole next piece (`addtrack.rs:539-540`), and the preview runs whole-world scans and leaves lines marked changed (`addtrack.rs:584`). PLAN CHANGE: a box end on a ramp should take the delete path's nudged cut (`adjust_cut`) before falling back to the piece end.
