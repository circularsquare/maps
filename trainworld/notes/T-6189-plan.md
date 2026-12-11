# T-6189 plan: a double branches off any adjacent pair of quad tracks (with T-6188)

Written 12-11 against master b1f469016 by a read-only planner, with tree t6150's diff read. Paths are under
`trainworld/sim/src/track/` unless they start with `app/` or `docs/`. Nothing here was run. One landing with T-6188
(notes/T-6188-plan.md, the copy half). Revised after the Neon check (notes/T-6189-check.md, item 5: four fixes folded).

**Builds after T-6150 and T-6183 land**, so the file:line references in the readers table may have moved: the builder
rebases first, then re-finds each reader by name.

## What limits a mid-piece branch today
- **The app sends no track pick for a mid-piece hit of 2+ tracks.** trackSnap.ts's edge loop builds `pick` only when
  `singleTrackDraw`; the end case (`pointerJoin`, T-5255) picks the `k`-wide window nearest the pointer and shows
  dots, but only on node hits. toolMarks.ts draws `hTrack.dots` only for `kind === "node"`.
- **The sim never asks which tracks were meant.** A mid-piece branch splits the piece, so `bundle_ends` skips it
  (`!r.ops.is_empty()`), and `pair_route_ends` pairs it with `nearest_pairs`, which puts the drawn tracks over the
  middle of the tracks across, moved toward the side the stroke bends 200 m out (`lean`). Straight: the middle pair.
- **Its geometry starts on the middle.** `end_target_offs` has no case for a split of a wider piece, so
  `route_end_targets` gives no shift and the ghost leaves from the quad's centre line.
- **On master each new track also pairs with two quad tracks** (nearest leaving and nearest arriving); T-6150 replaces
  that with the single nearest track. That plus the middle start is what she sees as "only the middle".
- `branch_end`'s `branch_slots` (station clearance only) reads a pick only on a dead-straight stroke and treats `key`
  as the window's first slot, while the app's pick names the middle (`slot`, `slot2`).

## Simplest model and invariant
- **Invariant:** a route of `k` tracks branched mid-way off a wider piece joins, one to one in order, the `k` adjacent
  tracks the pointer picked (any window: middle, either side, or in between), starts on their rails, and takes their
  ways (R68). With nothing picked (tracks drawn as one at that zoom), it keeps today's rule: the middle, moved to the
  side it bends to.
- **Model: the pick names a window once, and every step reads that window.** One helper turns a `TrackPick` into the
  `k` slots it names; the app's end and mid-piece hovers share one window picker. The pairing keeps its one rule:
  `pair_route_ends` hands `nearest_pairs` only the picked window's ends across, so its existing same-count rule pairs
  them one to one in lateral order, whatever the drawn double's spacing. `nearest_pairs` itself is unchanged.
- **Nothing simpler:** sending the edge hit through `bundle_pick` would need the split node before it exists
  (`bundle_pick` reads node ports; the split is only in the sketch). Moving the drawn group onto an `aim` inside
  `nearest_pairs` (the first draft) overshoots when the double is wider spaced than the quad (12-16 m off 4 m).

## Changes
**App**
- **app/src/map/trackSnap.ts**
  - New `nearestWindow` (from `pointerJoin`'s window loop): of points in slot order, the start of the `k`-wide run whose
    middle is nearest the pointer; and `windowPick` (from `pointerJoin`'s pick lines): `slot` + `slot2` for even `k`,
    middle `slot` for odd. `pointerJoin` calls both (no behaviour change at ends).
  - The track tool's edge loop: when not single-track, `k >= 2`, the piece has more than `k` tracks and `railHit` tells
    the tracks apart (`!r.same`), take each track's nearest point (`slotLines`, `nearestPoint`), pick the window with
    `nearestWindow`, and give the hit `pick` (chainage from `fractionAlong`, as the single-track pick) and `dots`.
- **app/src/map/toolParts.ts `Snap`:** the edge kind gets `dots?`.
- **app/src/map/toolMarks.ts** (the T-5255 dots block): show `hTrack.dots` for edge hits too. An edge `Snap` has no
  `.node`, so the "preview dots already shown at the start node" test stays guarded by `hTrack.kind === "node"` before
  it reads `endNode(tk.start.end) === hTrack.node`.
- Nothing else in the app: `routePick` (trackDraw.ts) and clockEdits.ts already pass any hit's pick, `slot2` included,
  to `set_route_pick`.

**Sim**
- **wasm/draw.rs**
  - New `pick_window(net, pk, e, k)`: the `k` adjacent slots of piece `e` the pick names (around `key`/`key2` for even
    `k`, `key2` required and adjacent; centred on `key` for odd `k`; clamped to the piece), None when `pk` is on
    another piece or names no window.
  - `branch_end` `branch_slots`, `k >= 2`: `pick_window` first; else the side `toward` lies, as now; the
    straight-only pick case goes.
- **net/conns.rs `nearest_pairs`: unchanged** (so no overlap with T-6150's edit there).
- **wasm/route.rs**
  - `pair_route_ends`: `Meet` gets `window: Option<Vec<usize>>`. For a split meet with `k >= 2`, before the sketch,
    find the split piece with `Self::split_orig(net, r, <the other end's Resolved>)` (not `r.ops`'s `Op::Split.edge`,
    so a route splitting the same quad at both ends still matches `self.pick_at[k]` against the pre-edit piece), then
    `window = pick_window(net, pick_at[k], piece, k)`. After the sketch, when `m.split` and a window is set, drop from
    the ends handed to `nearest_pairs` the across ends (not drawn, side opposite the drawn ends) whose slot is outside
    the window. `nearest_pairs`'s same-count rule then pairs drawn and picked tracks one to one in lateral order, for
    any spacing. The split halves' slot-to-slot pairs are added before, from the full list, as now.
  - `end_target_offs`, `k >= 2` on a split (`split_orig`): with `pick_window`, the window tracks' unpushed offsets at the
    split, turned to the leaving frame the way the same-count case already does (one block for both: "the tracks met
    across: the picked window, else a same-count piece").
- **wasm/conns_tests.rs:** new `t6188_t6189_branch_joins_picked_pair_and_copies_its_ways`, for right- and left-hand,
  stroke bending each way, and each window (0,1), (1,2), (2,3) picked with `set_route_pick([q, s0, 1000, s1, -1, ...])`:
  - the double's two tracks pair with exactly the picked two of the quad half behind the branch, in order, and no other;
  - the two quad halves still carry on slot to slot;
  - for bend-side windows, the branch's two moves don't cross each other, every crossing pair at the node is a branch
    move against the outer picked slot's through move, and no unpicked slot's through move is crossed;
  - the double starts on the picked rails (each laid end within `MEET_M` of its partner's rail at the node);
  - T-6188's ways asserts (its plan);
  - with no pick, the pairs equal what `nearest_pairs` gives today (lean), so unpicked branches are unchanged;
  - one window with the double drawn at 16 m pitch off the 4 m quad (`set_route_pitch`, as T-5255's 16 m case): still
    the picked two, in order.
- **Docs:** docs/track-and-service.md, the mid-piece pairing paragraph before "Into a wider end": a picked window wins.
  docs/track-rules.md: **R69 already exists** (line 85): update it in place: Code `wasm/route.rs` `pair_route_ends`,
  `wasm/draw.rs` `pick_window`, `branch_end`, `app/src/map/trackSnap.ts` `snap`; Check the new test; drop
  "(target: T-6189)".

## Readers, from a search
| Thing | Reader (file:line) | Owner |
|---|---|---|
| `nearest_pairs` input (ends list) | wasm/route.rs:1993-1994 (only caller) | wasm/route.rs `pair_route_ends` |
| `Meet` | wasm/route.rs:1926-1931, :1967, :1977-1994 | wasm/route.rs `pair_route_ends` |
| `split_orig` | wasm/route.rs:1535-1544, :1797 (`end_target_offs`) | wasm/route.rs |
| `pick_at` | wasm/route.rs:699, :701 (`branch_end`, preview), :1127-1128, :1747 (`route_end_targets`), :2075 (`bundle_ends`) | wasm/draw.rs `set_route_pick` (:357-383) |
| pick `key2` | wasm/draw.rs:765 (`pick_aim_at_node`), :779 (`end_pick`); route.rs:2623-2627 (test-only `test_pick_from_point`; its edge case gives no `key2`, so even-`k` tests using `set_route_join` mid-piece keep the lean rule) | wasm.rs `TrackPick` |
| `branch_slots` pick case | wasm/draw.rs:955-966 | wasm/draw.rs `branch_end` |
| `end_target_offs` | wasm/route.rs:1748, :1750 | wasm/route.rs |
| window loop / pick | app trackSnap.ts:464-480 (`pointerJoin`) | trackSnap.ts |
| edge-hit pick | app trackSnap.ts:120; trackDraw.ts:57, :291-295; clockEdits.ts:845-846 | trackSnap.ts |
| hover dots | app toolMarks.ts:144-146; trackSnap.ts:268 (`withJoin`) | toolMarks.ts |

## Deletes
```
- wasm/draw.rs branch_end branch_slots: the straight-only pick case that read key as the window's first slot
- app/src/map/trackSnap.ts pointerJoin: its inline window loop and pick lines (moved into nearestWindow / windowPick)
```

## What the player will see
Drawing double track and hovering a quad mid-way, zoomed in enough to see its tracks, shows two yellow dots on the two
adjacent tracks nearest the pointer, as at a quad's end: the middle two, either side two. Clicking branches off those
two, the ghost leaving from their rails, and the new double runs their directions (off a side pair both tracks one
way). Zoomed out, where the tracks are drawn as one, nothing changes. A triple works the same. No new text.
Changelog, one item (area track): "A double can branch off any two side-by-side tracks of a quad: hover a pair to pick
it, and the branch runs their directions." Both are her asks, so no ack.

## Edit time and derived state
- **Edit time ok.** Hover: one nearest-point pass over the hovered piece's tracks (4-6 lines), only for that piece.
  Draw: `pick_window` is constant time; the window filter is one pass over the node's ends, already listed by
  `meet_ends`.
- **Derived state: none.** The pick lives for one stroke (`route_pick`, "used once"); pairs and ways are stored at lay.

## Production files
- `trainworld/app/src/map/trackSnap.ts#snap#pointerJoin#nearestWindow#windowPick`
- `trainworld/app/src/map/toolParts.ts#Snap`
- `trainworld/app/src/map/toolMarks.ts#placeMarks`
- `trainworld/sim/src/track/wasm/draw.rs#branch_end#pick_window`
- `trainworld/sim/src/track/wasm/route.rs#pair_route_ends#end_target_offs`
- `trainworld/sim/src/track/net/conns.rs#carried_partner#carried_ways`
- `trainworld/sim/src/track/wasm/conns_tests.rs#t6188_t6189_branch_joins_picked_pair_and_copies_its_ways`
- `trainworld/sim/src/track/wasm/bundle_ways_tests.rs#t6080_carried_ways_continuations_splits_branches_and_single`
- `trainworld/docs/track-and-service.md`, `trainworld/docs/track-rules.md`

## Done command and tests
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py test` (no `--full`: lines' routes and capacity don't move;
  only how new track is laid)
- `npm run check --prefix trainworld/app`
- `venv/Scripts/python.exe trainworld/tools/agent_cargo.py wasm`, then one game run (`node trainworld/checks/play.mjs`):
  a default quad, double track, hover each side pair mid-way, screenshot the two dots and the laid branch with its
  arrows, into `artifacts/trainworld/t6189/`
- `node trainworld/checks/gates.mjs --change feature`
- **Fixture:** conns_tests.rs `t3969_branch_off_aabb_quad_flies_over` (quad 0 to 6000 m, branch from
  `[2.0, q, 1000.0, 0, 0]` to `free(3500, side * 1500)`), its helpers `mates`, `id_of`, `pieces_at`; pick format as
  bundle_ways_tests.rs:678. Ramps off.
- **Stop rules:** step 1 is the new test on the tree before any change: the side-window asserts must fail and the
  untouched-middle ways assert must pass; otherwise stop and report. A first unexpected failure after the change:
  stop and ask (CLAUDE.md).
- Budget: "App logic" plus Rust tests; no benchmarks, no NYC figure diff (laying only).

## Overlap and order
- **Builds after T-6150 and T-6183 land; the builder rebases first** and re-finds every reader above by name, since
  their file:line references will have moved.
- **Tree t6150 (T-6150).** It edits `nearest_pairs` (single nearest by position, no leave/arrive) and `branch_end`'s
  `branch_slots` (drops the extra opposite-way slot); this plan builds on both but no longer edits `nearest_pairs`. It
  does not touch `carried_partner`/`carried_ways`.
- **T-6183** (queued after T-6150) declares `draw.rs#branch_end`: this launches after it lands, never beside it.
- **Tree t6163:** no overlap (ribbonSlots.ts only).
- t6179 declares `wasm.rs#*`; this plan keeps `pick_window` in draw.rs so `TrackPick` (wasm.rs) is untouched.

## Estimate
- Similar finished work: T-6081 (pairing at a node, 250+112 lines), T-6146 (232+89), T-5255 itself (the end pick,
  app and sim).
- This part about 180 changed lines: **70-85 min**; with T-6188's half **about 100-115 min, about 220 lines**, inside
  one run. Builder: Gemini Neon.

## Landing
One landing for T-6188 and T-6189: same files (net/conns.rs, one shared test), one rule shape (a branch takes the
tracks it is picked from, and their ways), and each alone leaves a visible hole (T-6189 alone lays a side-pair branch
with one track head-on into its partner; T-6188 alone shows nothing on an untouched quad). {after:T-6150}, and after
T-6183.

VERDICT: simplest
