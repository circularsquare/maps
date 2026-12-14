**For Anita, in plain words**

The click itself is read correctly: the game knows you pointed at the east track's end. The trouble comes after. The click is passed on as "this joint, and as a hint, this track", and about eight later steps each work out again which track to use from the shape of the track around the joint. Each has its own fallback when the hint doesn't fit.
At Nisu the step that goes wrong is the one that keeps branches away from platforms. A double needs two tracks and only one loose track was there, so the game treated your click as a branch at a joint beside a platform and moved the start about 5 m up the track that carries on from that joint. That is the west track, and nothing after that remembers the east one.
Each earlier fix taught one step one more shape. None made the clicked track a fixed fact.
The fix: record the clicked track end once, and every step either uses it or refuses the draw. Built track does the same as the ghost, since both come from one calculation.

Nothing was run and the save was not opened. The Nisu layout below is read from the two screenshots, so the builder should confirm it with one read of the save first.

## 1. The mechanism, click to laid track

Paths: `app/` is `trainworld/app/src/map/`, `sim/` is `trainworld/sim/src/track/`.

| Step | Where | Clicked track | Condition |
|---|---|---|---|
| Node hit | `app/trackSnap.ts:51-77` `snap` | keeps | node whose nearest drawn track end is closest, within 12 px |
| Pick built, 2+ tracks | `app/trackSnap.ts:441-500` `pointerJoin` | keeps or drops | 2+ pieces at node, none wider than drawn: nearest end, `slot2` only if the next nearest is its neighbour on the same piece (451-476). One piece of exactly k tracks: no pick, a dot only (487-495). Within 3 px of the node with tracks drawn as one: nothing (470, 484) |
| Pick built, 1 track | `app/trackSnap.ts:311-376` `pickNodeTrack` | keeps or drops | no pick where only singles meet (344-359) or rails coincide (374) |
| Sent | `app/trackDraw.ts:282-296` `routeReq`, `joinReq` | hint | node id plus optional `{piece, slot, s, slot2}`; no side |
| Received | `sim/wasm/draw.rs:391-417` `set_route_pick` | hint | dropped silently if piece or slot is invalid |
| Carry on or branch | `sim/wasm/draw.rs:993-1012` `joins_only_loose_tracks`, `sim/net/conns.rs:652-678` | ignores | piece across has k tracks or fewer: takes the whole piece, pick unread |
| Slide off platform | `sim/wasm/draw.rs:1041-1257` `branch_end` | overrides | plain two-piece joint (1049, 1194-1222), station node (1131-1147: first port on the pointer's side) or a point within platform reach + 5 m: start moves along the continuing track |
| Near a piece end | `sim/wasm/draw.rs:1264`, `1308`; `sim/wasm/stroke.rs:523-531` | can move | within 5 m of a piece end: onto the joint or 5.1 m in |
| Sideways place | `sim/wasm/route.rs:1713-1818` `end_target_offs` | ladder | link pick, single pick, bundle pick, `pick_window` (only if the pick names the split piece, 1786), same-count piece (1787), wider piece's window with most non-loose tracks (1794), narrower piece's middle (1811) |
| Single target | `sim/wasm/route.rs:1534-1672` `single_track_pick` | keeps with pick | else side by bend or running side (1558-1567), or lateral nearest (1512-1527) |
| Joining | `sim/wasm/route.rs:1878`, `2027`, `1902`; `sim/net/conns.rs:757-820` | re-derives | `link_ends` for 1 track only; `bundle_ends` asks `bundle_pick` again; `bundle_widen` skips loose tracks (789); `pair_route_ends` pairs by lateral nearest |
| Direction, easing | `carried_partner`, `end_eases` | follow the join | read whatever was joined above |
| Ghost and edit | `sim/wasm/draw.rs:158`, `589` | same | the page's own first ghost starts at the node centre until the answer lands (`app/trackDraw.ts:400-406`) |

## 2. What goes wrong at Nisu (inferred)

- The screenshots show two planned joints about 3.5 m apart at the north end, and a third marker about 5 m further up the north double once the ghost is shown.
- Inferred layout: the east track is a track of the two-track station piece, loose at this end. The west track carries on through a plain two-piece joint into the double from the north.
- App: correct. It hits that joint and sends the east track (`trackSnap.ts:471-474`).
- `joins_only_loose_tracks` asks for a 2-wide set on a 2-track piece and gets both tracks. West has a partner, so the answer is "not carrying on" (`draw.rs:1011`).
- The joint is plain and a platform is within its reach + 5 m. `branch_end` slides the start along the platform's walk onto the north double, clamped 5.1 m in (`draw.rs:1217-1221`, `1234-1240`).
- The pick now names another piece. `pick_window` returns nothing and the same-count rule centres the new double on the north double (`route.rs:1786-1787`).
- Exact condition: tracks drawn > loose tracks at the clicked joint, the joint has exactly two pieces, and a platform is within reach + 5 m.
- Away from a platform the same joint lays the double centred on the station piece: east carries on, and the second track branches off west.
- The laid track matches the ghost: `add_route` and `preview_route` run the same `route_op` on the same request.

## 3. Why each earlier fix left it open

| Fix | What it covered | Why not this |
|---|---|---|
| T-3190, T-5408, T-5185, T-5231 | app picking, single track tool | app only; the 2-track path is `pointerJoin` |
| T-3709 | a check's expectation | no code rule |
| T-4067 | `link_pick` | one track drawn only (`route.rs:1459`) |
| T-4691 | which track a platform takes | station tool |
| T-5400 | `route_end_targets`, sideways place | runs after the start has moved; falls back by track count |
| T-5172 | pick sent with the request | optional hint, each reader free to ignore |
| T-4674, T-5255, T-6189 | piece wider than drawn | `bundle_pick` returns nothing or the whole piece when it is not wider |
| T-6081 | loose node of several pieces | returns nothing at a two-sided joint (`conns.rs:597`) |
| T-6115, T-6183, T-6197 | fewer tracks than the end has loose | needs every track of the set loose |
| T-6394 to T-6397, T-6417, T-6433, T-6452 | curve shape, ghost display | not which track |

Shared reason: the clicked track is a hint, and the target is derived again in about eight places from geometry, counts and loose flags. Each fix added one shape to one of them.

VERDICT: FAIL - redo simpler: name the clicked track end once in the request and carry it; delete the re-derivations.

## 4. The simplest model

- **Invariant:** a draw that starts or ends on existing track lays a track whose end sits on the clicked track end as drawn (1 mm) and is joined to it, ghost and edit alike, or it is refused with a reason. No step may use another track.
- **Stored:** one `Anchor {piece, track key, end or chainage}` per route end, made once at the top of `route_op_as`. It comes from the pick, which the app always sends for an end on track. Zoomed out with rails drawn as one, the one resolver chooses by the route's side, once.
- **Later steps may decide only:** where the other k-1 new tracks go. A k-track draw is k single draws. Track 0's anchor is the click. Each other track takes the next free (loose) track end beside it in lateral order (R57, R66). When none is left, see section 6.
- **A slide off a platform** keeps the anchor's track (followed across joints by its stored partner) or refuses. An anchor on a loose end is never a branch, so it never slides.
- **Deleted:**
  - `joins_only_loose_tracks`
  - the ladder in `end_target_offs`
  - `carry_pick_across`'s lateral fallback
  - `link_pick`'s heading search
  - `bundle_pick`'s aim, lean and index windows when an anchor exists
  - `bundle_widen`'s loose filter
  - the three no-pick branches in `pointerJoin` and `pickNodeTrack`
  - the T-3190 block (`trackSnap.ts:80-97`)

## 5. Every start or end on track

| Where | 1 track | 2 tracks | 4 tracks |
|---|---|---|---|
| Loose end, single piece | carries on | centred on it, both join | centred, carry on (`bundle_widen`) |
| Loose end, double, both loose | pointer's track | one to one | centred on the pair |
| One loose track beside a joined one (Nisu) | clicked track | **breaks**: slides near a platform; elsewhere centred on the piece | **breaks**: same slide; elsewhere `bundle_widen` skips the loose track (inferred) |
| Middle of a single | branch at click | branch | branch |
| Middle of a double | picked track; no pick: route's side | one to one branch | centred |
| Middle of a quad | picked track | picked pair; **breaks** when slid onto another piece: outer pair on the pointer's side (`draw.rs:1059-1073`) | one to one |
| Dead-end station end | picked track (T-6197) | carry on | carry on or widen |
| Through station node | **breaks** with several pieces on one side: first port (`draw.rs:1138`) | same | same |
| Under or near a platform | slides along its piece; **breaks** if the slide crosses a joint | same | same |
| Joint of several pieces | pick, else own side | loose node: around the named end; two-sided joint: same-count piece, pick unread (on the edge) | same |
| Tram street | same code (`streetReq`) | same breaks | same |
| Ending on track | same steps with the second pick, plus a bare end reached from its own side moving 5.1 m in (a stated rule) | same | same |

## 6. No track for the second one to meet

- The docs imply it: tracks are units and the piece is only storage (R1), the new track starts at the clicked end (R5), and a wider end meets a narrower one in a fan (R13).
- A lone single's loose end already does this today: the double is centred on it and both tracks join it. The same track saved as part of a double should do the same.
- It changes what she gets at a station end, so it is hers to confirm.

Ask Anita: When you draw a double from one loose track end and the track beside it is already joined, should both new tracks come from the track you clicked (as when that track stands alone), or should the second one branch off the neighbour? Recommended: both from the clicked track.

## 7. Cost

Three landings, about 150 to 180 agent minutes. Similar tasks ran 9 to 21 min for a plan (T-6394, T-6081, T-6150, T-6197) and 6 to 27 min for a build (T-6146, T-6197), at +96 to +250 lines.

1. **Sim, fixes Nisu, about 60 to 75 min, Opus.** `Anchor` in `wasm/route.rs` `route_op_as`, read by `end_target_offs`, `bundle_ends`, `pair_route_ends`, `link_ends`; `wasm/draw.rs` `branch_end`; `net/conns.rs` `bundle_pick`. Includes the test and fixture.
2. **App, about 40 min, Sonnet.** `trackSnap.ts` `pointerJoin`, `pickNodeTrack`, `snap` always send a pick; `trackDraw.ts` `joinReq`.
3. **Deletions from section 4, about 60 min, Opus, full suite.**

- Beside T-6467: yes for landings 1 and 2. It shares `wasm/route.rs` but works in `drawn_crossover`; the second to land rebases. Run landing 3 after it, since `bundle_pick` and `resolve` call `is_crossover_port`.
- Beside T-6472: yes. Its plan names `net/spread.rs`, `world/ops.rs`, `wasm/across.rs`, `world/history.rs`, none touched here.

## 8. Test

- **Generated, written after landing 1**, in `sim/wasm/anchor_tests.rs`: `t6476_a_draw_from_a_track_end_joins_that_end`.
  - Cases: piece width 1 to 4; each end track loose or joined to a continuing piece; with and without an island platform ending at the joint; each loose track clicked; 1, 2 and 4 tracks drawn; pointer straight on, 30 degrees left and right; as start and as end.
  - Asserts: ok or refused with an issue; a new track end within 1 mm of the clicked end's `track_pos_at`; `joined_ends` of the clicked end holds a route track; `assert_rails_kept`; the preview's start equals the laid start.
- **Nisu fixture:** load `artifacts/trainworld/scratch/t6473/fetched/trainsworld-helsinki-day-121.save`, as `wasm/mend_tests.rs` `t6141_her_tallinn_badges` loads her Tallinn save. Find Nisu's north joint and its loose track, and preview a double from it to a point 90 m north-northeast with the pick on that track. Before the fix it should show the start on another node; after, it holds the invariant.

VERDICT: simplest
